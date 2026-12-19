"""
本文件用于提供“专题追踪”相关 API：专题列表、专题详情（时间轴/完整记录/来源新闻）。
主要函数:
- `get_topics`: 获取专题列表
- `get_topic_detail`: 获取专题详情
"""

from collections import Counter, defaultdict
from datetime import datetime, time, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status, BackgroundTasks
from sqlalchemy import desc, select, asc, func, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.core.exceptions import AIConfigurationError
from app.core.logger import logger
from app.core.database import get_db
from app.api.deps import verify_admin_access
from app.models.news import News
from app.models.topic import Topic, TopicTimelineItem
from app.services.ai_service import ai_service
from app.services.task_manager import task_manager
from app.services.topic_service import topic_service
from app.utils.tools import normalize_regions_to_countries

router = APIRouter(prefix="/api", tags=["topics"])


from pydantic import BaseModel

class TopicCreate(BaseModel):
    name: str

class TopicUpdate(BaseModel):
    name: str


def _collect_timeline_news_ids(items: List[TopicTimelineItem]) -> set[int]:
    """
    输入:
    - `items`: 专题时间轴条目

    输出:
    - 时间轴关联到的新闻 ID 集合

    作用:
    - 兼容旧字段 news_id 和新字段 sources，供详情和趋势接口复用。
    """

    news_ids: set[int] = set()
    for item in items:
        if item.news_id:
            news_ids.add(item.news_id)
        if item.sources:
            for source in item.sources:
                if isinstance(source, dict) and source.get("id"):
                    try:
                        news_ids.add(int(source["id"]))
                    except (TypeError, ValueError):
                        continue
    return news_ids


def _date_range(start: datetime, end: datetime) -> list[str]:
    days = max(1, min((end.date() - start.date()).days + 1, 120))
    return [(start.date() + timedelta(days=i)).isoformat() for i in range(days)]


def _apply_topic_filters(
    stmt,
    *,
    date: str = "all",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_heat: Optional[float] = 0,
    updated_expr: Optional[Any] = None,
):
    updated_field = updated_expr if updated_expr is not None else Topic.updated_time
    now = datetime.now()
    if start_date or end_date:
        try:
            if start_date:
                s_date = datetime.strptime(start_date, "%Y-%m-%d").date()
                stmt = stmt.where(updated_field >= datetime.combine(s_date, time.min))
            if end_date:
                e_date = datetime.strptime(end_date, "%Y-%m-%d").date()
                stmt = stmt.where(updated_field <= datetime.combine(e_date, time.max))
        except ValueError:
            pass
    else:
        try:
            if date == "today":
                stmt = stmt.where(updated_field >= datetime.combine(now.date(), time.min))
            elif date == "24h":
                stmt = stmt.where(updated_field >= now - timedelta(hours=24))
            elif date == "3d":
                stmt = stmt.where(updated_field >= now - timedelta(days=3))
            elif date == "7d":
                stmt = stmt.where(updated_field >= now - timedelta(days=7))
            elif date == "week":
                start = now - timedelta(days=now.weekday())
                stmt = stmt.where(updated_field >= datetime.combine(start.date(), time.min))
            elif date == "month":
                stmt = stmt.where(updated_field >= datetime.combine(now.replace(day=1).date(), time.min))
            elif date == "year":
                stmt = stmt.where(updated_field >= datetime(now.year, 1, 1))
            elif date == "all":
                pass
            elif date:
                target_date = datetime.strptime(date, "%Y-%m-%d").date()
                stmt = stmt.where(
                    updated_field >= datetime.combine(target_date, time.min),
                    updated_field <= datetime.combine(target_date, time.max),
                )
        except ValueError:
            pass

    if min_heat is not None and min_heat > 0:
        stmt = stmt.where(Topic.heat_score >= min_heat)

    return stmt


async def _topic_ids_by_news_filters(
    db: AsyncSession,
    *,
    category: Optional[str] = None,
    source: Optional[str] = None,
    region: Optional[str] = None,
) -> set[int] | None:
    all_values = {"all", "全部"}
    categories = [c.strip() for c in (category or "").split(",") if c.strip() and c.strip() not in all_values]
    source_filters = [s.strip() for s in (source or "").split(",") if s.strip() and s.strip() not in all_values]
    normalized_region = normalize_regions_to_countries(region) if region and region not in all_values else ""
    regions = [
        r.strip()
        for r in normalized_region.split(",")
        if r.strip() and r.strip() not in {"其他", "其它", "全球"}
    ]

    if not categories and not source_filters and not regions:
        return None

    timeline_rows = (await db.execute(select(TopicTimelineItem.topic_id, TopicTimelineItem.news_id, TopicTimelineItem.sources))).all()
    direct_news_ids: set[int] = set()
    source_news_ids: set[int] = set()
    source_topic_pairs: list[tuple[int, int]] = []
    direct_topic_pairs: list[tuple[int, int]] = []

    for topic_id, news_id, timeline_sources in timeline_rows:
        if news_id:
            try:
                nid = int(news_id)
                direct_news_ids.add(nid)
                direct_topic_pairs.append((topic_id, nid))
            except (TypeError, ValueError):
                pass
        if isinstance(timeline_sources, list):
            for timeline_source in timeline_sources:
                if not isinstance(timeline_source, dict) or not timeline_source.get("id"):
                    continue
                try:
                    nid = int(timeline_source["id"])
                    source_news_ids.add(nid)
                    source_topic_pairs.append((topic_id, nid))
                except (TypeError, ValueError):
                    continue

    all_news_ids = direct_news_ids | source_news_ids
    if not all_news_ids:
        return set()

    news_stmt = select(News.id).where(News.id.in_(all_news_ids))
    if categories:
        news_stmt = news_stmt.where(News.category.in_(categories))
    if source_filters:
        news_stmt = news_stmt.where(News.source.in_(source_filters))
    if regions:
        news_stmt = news_stmt.where(or_(*[News.region.ilike(f"%{item}%") for item in regions]))

    rows = (await db.execute(news_stmt)).scalars().all()
    matched_news_ids = {int(nid) for nid in rows}
    matched_topic_ids = {
        int(topic_id)
        for topic_id, news_id in direct_topic_pairs + source_topic_pairs
        if int(news_id) in matched_news_ids
    }
    return matched_topic_ids


def _order_topics(stmt, sort_by: str, updated_expr: Optional[Any] = None):
    updated_field = updated_expr if updated_expr is not None else Topic.updated_time
    if sort_by == "heat":
        return stmt.order_by(desc(Topic.heat_score), desc(updated_field), desc(Topic.id))
    return stmt.order_by(desc(updated_field), desc(Topic.heat_score), desc(Topic.id))


def _serialize_topic(t: Topic, effective_updated_time: Optional[datetime] = None) -> Dict:
    updated_time = effective_updated_time or t.updated_time
    return {
        "id": t.id,
        "name": t.name,
        "summary": t.summary,
        "start_time": t.start_time.isoformat() if t.start_time else None,
        "updated_time": updated_time.isoformat() if updated_time else None,
        "heat_score": float(t.heat_score or 0.0),
    }

@router.post("/topics/manual_create")
async def manual_create_topic(
    payload: TopicCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(verify_admin_access)
) -> Dict:
    """
    手动创建专题并触发扫描（仅管理员）
    """
    if not payload.name.strip():
        raise HTTPException(status_code=400, detail="专题名称不能为空")
        
    try:
        # 创建专题但不立即扫描，避免阻塞接口
        topic = await topic_service.create_manual_topic(db, payload.name.strip(), trigger_scan=False)
        
        # 显式提交事务，确保后台任务能读到最新数据
        await db.commit()
        await db.refresh(topic)
        
        # 通过 task_manager 按 topic_id 互斥触发后台扫描，防止并发修改同一专题时间轴
        await task_manager.start_background(
            f"topic_scan:{topic.id}",
            lambda tid=topic.id: topic_service.run_topic_scan_in_background(tid, include_used=True),
            progress=f"专题 #{topic.id} 扫描匹配中",
        )
        
    except ValueError as e:
        await db.rollback()
        raise HTTPException(status_code=400, detail=str(e))
    
    return {
        "message": "专题创建成功，系统正在后台扫描匹配相关新闻...",
        "topic": {
            "id": topic.id,
            "name": topic.name,
            "status": topic.status
        }
    }

@router.patch("/topics/{topic_id}")
async def update_topic(
    topic_id: int,
    payload: TopicUpdate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(verify_admin_access)
) -> Dict:
    """
    更新专题名称（仅管理员）
    """
    if not payload.name.strip():
        raise HTTPException(status_code=400, detail="专题名称不能为空")
        
    try:
        # 更新名称但不立即扫描
        topic = await topic_service.update_topic_name(db, topic_id, payload.name.strip(), trigger_scan=False)
        
        # 显式提交事务，确保后台任务能读到最新数据
        await db.commit()
        await db.refresh(topic)
        
        # 通过 task_manager 按 topic_id 互斥触发后台扫描，防止并发修改同一专题时间轴
        await task_manager.start_background(
            f"topic_scan:{topic.id}",
            lambda tid=topic.id: topic_service.run_topic_scan_in_background(tid, include_used=True),
            progress=f"专题 #{topic.id} 扫描匹配中",
        )
        
    except ValueError as e:
        await db.rollback()
        raise HTTPException(status_code=400, detail=str(e))
        
    return {
        "message": "专题名称已更新，系统正在后台重新扫描匹配相关新闻...",
        "topic": {
            "id": topic.id,
            "name": topic.name
        }
    }


@router.get("/topics/list")
async def get_topics_list(
    q: str = "",
    page: int = 1,
    size: int = 20,
    date: str = "all",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sort_by: str = "updated",
    min_heat: Optional[float] = 0,
    category: Optional[str] = None,
    source: Optional[str] = None,
    region: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
) -> Dict:
    page = max(1, page)
    size = max(1, min(size, 50))
    offset = (page - 1) * size
    query_text = (q or "").strip()

    activity_subq = (
        select(
            TopicTimelineItem.topic_id,
            func.max(TopicTimelineItem.created_at).label("last_activity_time"),
        )
        .group_by(TopicTimelineItem.topic_id)
        .subquery()
    )
    effective_updated_expr = func.coalesce(activity_subq.c.last_activity_time, Topic.updated_time)
    stmt = _apply_topic_filters(
        select(Topic, effective_updated_expr.label("effective_updated_time"))
        .options(defer(Topic.record))
        .outerjoin(activity_subq, activity_subq.c.topic_id == Topic.id)
        .where(Topic.status == "active"),
        date=date,
        start_date=start_date,
        end_date=end_date,
        min_heat=min_heat,
        updated_expr=effective_updated_expr,
    )

    matched_topic_ids = await _topic_ids_by_news_filters(db, category=category, source=source, region=region)
    if matched_topic_ids is not None:
        if not matched_topic_ids:
            return {"total": 0, "items": [], "page": page, "size": size}
        stmt = stmt.where(Topic.id.in_(matched_topic_ids))

    if query_text:
        candidate_stmt = _order_topics(stmt, sort_by, effective_updated_expr).limit(1000)
        candidate_rows = (await db.execute(candidate_stmt)).all()

        try:
            q_emb_list = await ai_service.get_embeddings([query_text])
            q_vec = q_emb_list[0] if q_emb_list and q_emb_list[0] else []
        except AIConfigurationError as e:
            logger.warning(f"/api/topics/list 语义搜索不可用，退回模糊搜索: {e}")
            q_vec = []

        scored_topics = []
        lowered_q = query_text.lower()
        for topic, effective_updated_time in candidate_rows:
            score = 0.0
            haystack = f"{topic.name or ''} {topic.summary or ''}".lower()
            if lowered_q in haystack:
                score += 0.6
            if q_vec and topic.embedding and len(topic.embedding) == len(q_vec):
                score += topic_service._cosine_similarity(q_vec, list(topic.embedding))
            if score > 0.2:
                scored_topics.append((score, topic, effective_updated_time))

        scored_topics.sort(
            key=lambda row: (
                row[0],
                float(row[1].heat_score or 0.0),
                row[2] or row[1].updated_time or datetime.min,
            ),
            reverse=True,
        )
        total = len(scored_topics)
        items = [(topic, effective_updated_time) for _, topic, effective_updated_time in scored_topics[offset : offset + size]]
    else:
        ordered_stmt = _order_topics(stmt.options(defer(Topic.embedding)), sort_by, effective_updated_expr)
        total = (await db.execute(select(func.count()).select_from(stmt.order_by(None).subquery()))).scalar_one()
        items = (await db.execute(ordered_stmt.offset(offset).limit(size))).all()
    
    return {
        "total": total,
        "items": [_serialize_topic(t, effective_updated_time) for t, effective_updated_time in items],
        "page": page,
        "size": size
    }

@router.delete("/topics/{topic_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_topic(
    topic_id: int,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(verify_admin_access)
):
    """
    删除专题（仅管理员）
    """
    topic = (await db.execute(select(Topic).where(Topic.id == topic_id))).scalar_one_or_none()
    if not topic:
        raise HTTPException(status_code=404, detail="专题不存在")
        
    await db.delete(topic)
    await db.commit()
    return None


@router.get("/topics/{topic_id}")
async def get_topic_detail(
    topic_id: int, 
    sort: str = Query("desc", pattern="^(asc|desc)$"),
    db: AsyncSession = Depends(get_db)
) -> Dict:
    topic = (await db.execute(select(Topic).where(Topic.id == topic_id))).scalar_one_or_none()
    if not topic:
        raise HTTPException(status_code=404, detail="专题不存在")

    # 默认按时间倒序排列，优先展示最新节点
    sort_func = asc if sort == "asc" else desc
    items_stmt = (
        select(TopicTimelineItem)
        .where(TopicTimelineItem.topic_id == topic_id)
        .order_by(sort_func(TopicTimelineItem.event_time))
        .limit(200)
    )
    items = (await db.execute(items_stmt)).scalars().all()

    # 收集所有相关的新闻 ID，包括旧的 news_id 和新的 sources 字段
    news_ids = _collect_timeline_news_ids(items)

    news_cards: List[Dict] = []
    if news_ids:
        news_stmt = (
            select(News)
            .options(defer(News.content), defer(News.embedding))
            .where(News.id.in_(list(news_ids)))
            .order_by(desc(News.publish_date))
        )
        news_list = (await db.execute(news_stmt)).scalars().all()
        
        for n in news_list:
            news_cards.append(
                {
                    "id": n.id,
                    "title": n.title,
                    "url": n.url,
                    "source": n.source,
                    "time": n.publish_date.isoformat() if n.publish_date else None,
                    "heat": float(n.heat_score or 0.0),
                    "summary": n.summary,
                    "sources": n.sources,
                    "category": n.category,
                    "region": n.region,
                    "sentiment_label": n.sentiment_label,
                    "sentiment_score": float(n.sentiment_score or 0.0),
                }
            )

    timeline: List[Dict] = []
    for it in items:
        timeline.append(
            {
                "id": it.id,
                "time": it.event_time.isoformat() if it.event_time else None,
                "content": it.content,
                "news_id": it.news_id,
                "news_title": it.news_title,
                "source_name": it.source_name,
                "source_url": it.source_url,
                "sources": it.sources,
            }
        )

    return {
        "topic": {
            "id": topic.id,
            "name": topic.name,
            "summary": topic.summary,
            "record": topic.record,
            "start_time": topic.start_time.isoformat() if topic.start_time else None,
            "updated_time": topic.updated_time.isoformat() if topic.updated_time else None,
            "heat_score": float(topic.heat_score or 0.0),
        },
        "timeline": timeline,
        "news": news_cards,
    }


@router.get("/topics/{topic_id}/trends")
async def get_topic_trends(topic_id: int, db: AsyncSession = Depends(get_db)) -> Dict:
    """
    输入:
    - `topic_id`: 专题 ID

    输出:
    - 专题趋势仪表盘数据

    作用:
    - 聚合专题相关新闻的热度、数量、情感、来源和关键词变化。
    """

    topic = (await db.execute(select(Topic).where(Topic.id == topic_id))).scalar_one_or_none()
    if not topic:
        raise HTTPException(status_code=404, detail="专题不存在")

    timeline_items = (
        await db.execute(
            select(TopicTimelineItem)
            .where(TopicTimelineItem.topic_id == topic_id)
            .order_by(asc(TopicTimelineItem.event_time))
            .limit(500)
        )
    ).scalars().all()

    news_ids = _collect_timeline_news_ids(timeline_items)
    news_list: List[News] = []
    if news_ids:
        news_list = (
            await db.execute(
                select(News)
                .options(defer(News.content), defer(News.embedding))
                .where(News.id.in_(list(news_ids)))
                .order_by(asc(News.publish_date))
            )
        ).scalars().all()

    if news_list:
        min_time = min((n.publish_date for n in news_list if n.publish_date), default=topic.start_time or datetime.now())
        max_time = max((n.publish_date for n in news_list if n.publish_date), default=topic.updated_time or datetime.now())
    else:
        min_time = topic.start_time or datetime.now()
        max_time = topic.updated_time or min_time

    labels = _date_range(min_time, max_time)
    daily = {
        label: {
            "news_count": 0,
            "heat": 0.0,
            "sentiment_total": 0.0,
            "sentiment_count": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
        }
        for label in labels
    }

    source_counter: Counter[str] = Counter()
    keyword_counter: Counter[str] = Counter()
    source_daily: dict[str, Counter[str]] = defaultdict(Counter)
    keyword_daily: dict[str, Counter[str]] = defaultdict(Counter)

    for item in news_list:
        if not item.publish_date:
            continue
        day = item.publish_date.date().isoformat()
        if day not in daily:
            daily[day] = {
                "news_count": 0,
                "heat": 0.0,
                "sentiment_total": 0.0,
                "sentiment_count": 0,
                "positive": 0,
                "neutral": 0,
                "negative": 0,
            }
            labels.append(day)
        bucket = daily[day]
        bucket["news_count"] += 1
        bucket["heat"] += float(item.heat_score or 0.0)
        if item.sentiment_score is not None:
            bucket["sentiment_total"] += float(item.sentiment_score or 0.0)
            bucket["sentiment_count"] += 1

        label = (item.sentiment_label or "中立").strip()
        if label == "正面":
            bucket["positive"] += 1
        elif label == "负面":
            bucket["negative"] += 1
        else:
            bucket["neutral"] += 1

        source = item.source or "未知来源"
        source_counter[source] += 1
        source_daily[source][day] += 1

        for kw in (item.keywords or []):
            if isinstance(kw, str) and kw.strip():
                key = kw.strip()
                keyword_counter[key] += 1
                keyword_daily[key][day] += 1

    labels = sorted(set(labels))
    avg_sentiment = []
    for label in labels:
        bucket = daily[label]
        if bucket["sentiment_count"]:
            avg_sentiment.append(round(bucket["sentiment_total"] / bucket["sentiment_count"], 2))
        else:
            avg_sentiment.append(None)

    top_sources = source_counter.most_common(8)
    top_keywords = keyword_counter.most_common(8)

    source_series = [
        {"name": name, "type": "line", "smooth": True, "data": [source_daily[name].get(label, 0) for label in labels]}
        for name, _ in top_sources[:5]
    ]
    keyword_series = [
        {"name": name, "type": "line", "smooth": True, "data": [keyword_daily[name].get(label, 0) for label in labels]}
        for name, _ in top_keywords[:5]
    ]

    peak_day = None
    if labels:
        peak_day = max(labels, key=lambda label: (daily[label]["heat"], daily[label]["news_count"]))

    return {
        "topic": {
            "id": topic.id,
            "name": topic.name,
            "heat_score": float(topic.heat_score or 0.0),
            "start_time": topic.start_time.isoformat() if topic.start_time else None,
            "updated_time": topic.updated_time.isoformat() if topic.updated_time else None,
        },
        "metrics": {
            "news_count": len(news_list),
            "timeline_count": len(timeline_items),
            "source_count": len(source_counter),
            "keyword_count": len(keyword_counter),
            "total_heat": round(sum(float(n.heat_score or 0.0) for n in news_list), 2),
            "avg_sentiment": round(
                sum(float(n.sentiment_score or 0.0) for n in news_list if n.sentiment_score is not None)
                / max(1, len([n for n in news_list if n.sentiment_score is not None])),
                2,
            ),
            "peak_day": peak_day,
        },
        "dates": labels,
        "series": {
            "news_count": [daily[label]["news_count"] for label in labels],
            "heat": [round(daily[label]["heat"], 2) for label in labels],
            "avg_sentiment": avg_sentiment,
            "positive": [daily[label]["positive"] for label in labels],
            "neutral": [daily[label]["neutral"] for label in labels],
            "negative": [daily[label]["negative"] for label in labels],
            "source": source_series,
            "keyword": keyword_series,
        },
        "rankings": {
            "sources": [{"name": name, "value": count} for name, count in top_sources],
            "keywords": [{"name": name, "value": count} for name, count in top_keywords],
        },
    }


@router.post("/topics/{topic_id}/regenerate_overview", dependencies=[Depends(verify_admin_access)])
async def regenerate_topic_overview(topic_id: int, db: AsyncSession = Depends(get_db)) -> Dict:
    """
    手动触发重新生成专题综述（仅管理员）
    """
    new_record = await topic_service.regenerate_topic_overview_action(db, topic_id)
    if new_record is None:
        raise HTTPException(status_code=404, detail="专题不存在或生成失败")
    
    return {"message": "专题综述生成成功", "record": new_record}


@router.post("/topics/{topic_id}/timeline/{item_id}/refresh_summary", dependencies=[Depends(verify_admin_access)])
async def refresh_timeline_item_summary(
    topic_id: int,
    item_id: int,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """
    输入:
    - `topic_id`: 专题 ID
    - `item_id`: 时间轴节点 ID

    输出:
    - 刷新后的时间轴节点

    作用:
    - 用户在专题详情页手动刷新单个时间轴节点摘要。
    """

    item = await topic_service.regenerate_timeline_item_summary_action(db, topic_id, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="时间轴节点不存在、无关联新闻或生成失败")

    return {"message": "时间轴节点摘要刷新成功", "item": item}
