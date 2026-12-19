"""
本文件用于生成舆情报告（全局/关键词），并提供报告缓存、历史记录与图表数据聚合能力。
主要类/对象:
- `ReportService`: 报告生成与缓存服务
- `report_service`: 全局服务单例
"""

import gc
import asyncio
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from time import monotonic
from typing import Any, Dict, List, Optional, Tuple, AsyncIterator

import numpy as np
from sqlalchemy import Float, and_, case, cast, delete, desc, extract, func, literal, or_, select, true
from sqlalchemy.orm import defer
from sqlalchemy.dialects.postgresql import JSONB

from app.core.database import AsyncSessionLocal
from app.core.config import get_settings
from app.core.exceptions import AIConfigurationError, AIServiceUnavailableError
from app.core.logger import logger
from app.core.prompts import prompt_manager
from app.models.news import News
from app.models.report import ReportCache
from app.utils.news_ranking import get_news_field, normalize_datetime, sort_news_by_composite_score
from app.utils.report_prompt_builder import (
    build_report_ai_prompts,
    build_report_scope_label,
    build_report_stats_summary,
    format_report_news_samples,
    resolve_report_time_label,
)
from app.services.report_chart_queries import (
    query_sentiment_chart,
    query_source_chart,
    query_word_cloud_chart,
)

settings = get_settings()
from app.services.ai_service import ai_service


class ReportService:
    """
    输入:
    - 数据库中的新闻数据与分析条件（时间/分类/地区/来源等）

    输出:
    - 报告结构化数据与历史缓存记录

    作用:
    - 生成舆情分析报告（全局/关键词），并写入数据库缓存供前端展示
    """

    def __init__(self) -> None:
        self._chart_cache: Dict[Tuple[Any, ...], Tuple[float, Any]] = {}
        self._global_cache: Optional[Tuple[float, str, Dict[str, Any]]] = None
        self._stream_locks: Dict[int, asyncio.Lock] = {}

    def _get_stream_lock(self, report_id: int) -> asyncio.Lock:
        if len(self._stream_locks) > 256:
            idle_ids = [rid for rid, lock in self._stream_locks.items() if not lock.locked()]
            for rid in idle_ids[:128]:
                self._stream_locks.pop(rid, None)
        return self._stream_locks.setdefault(int(report_id), asyncio.Lock())

    @property
    def _is_postgresql(self) -> bool:
        return (get_settings().DATABASE_URL or "").lower().startswith(("postgresql", "postgres"))

    def clear_local_cache(self) -> None:
        """
        清空本地内存缓存
        """
        self._chart_cache.clear()
        self._global_cache = None
        
    def _cleanup_chart_cache(self) -> None:
        """
        清理图表缓存：优先移除过期项，若仍超限则移除最早的项
        """
        now = monotonic()
        # 1. 移除超过 300s 的老旧缓存
        keys_to_remove = [k for k, v in self._chart_cache.items() if now - v[0] > 300]
        for k in keys_to_remove:
            self._chart_cache.pop(k, None)

        # 2. 若仍超限，保留最新的 128 条
        if len(self._chart_cache) > 256:
            sorted_items = sorted(self._chart_cache.items(), key=lambda x: x[1][0])
            self._chart_cache = dict(sorted_items[-128:])

    def _serialize_report_news_item(self, item: Any) -> Dict[str, Any]:
        """
        输入:
        - `item`: News ORM 对象或包含新闻字段的字典/映射

        输出:
        - 报告页热门新闻卡片使用的字典

        作用:
        - 统一报告生成和图表列表的新闻字段口径。
        """

        publish_date = get_news_field(item, "publish_date")
        return {
            "id": int(get_news_field(item, "id", 0) or 0),
            "title": get_news_field(item, "title"),
            "url": get_news_field(item, "url"),
            "source": get_news_field(item, "source"),
            "heat": get_news_field(item, "heat_score"),
            "time": publish_date.isoformat() if publish_date else None,
            "summary": get_news_field(item, "summary"),
            "sources": get_news_field(item, "sources"),
            "category": get_news_field(item, "category"),
            "region": get_news_field(item, "region"),
            "sentiment_label": get_news_field(item, "sentiment_label"),
            "sentiment_score": get_news_field(item, "sentiment_score"),
        }

    async def _get_ranked_report_news(
        self,
        filters: List[Any],
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        输入:
        - `filters`: SQLAlchemy 查询过滤条件
        - `limit`: 返回数量
        - `offset`: 跳过数量

        输出:
        - 按“热度 40% + 时间 60%”排序后的新闻列表

        作用:
        - 在数据库侧按当前筛选集归一化热度和时间后分页排序，避免新新闻因热度偏低被排到末尾。
        """

        safe_limit = min(max(int(limit or 50), 1), 200)
        safe_offset = max(int(offset or 0), 0)

        def base_select() -> Any:
            """
            输入:
            - 无

            输出:
            - 包含报告列表所需字段的 SQLAlchemy 查询

            作用:
            - 复用字段选择，保持主查询和兼容兜底查询一致。
            """

            stmt = (
                select(
                    News.id,
                    News.title,
                    News.url,
                    News.source,
                    News.heat_score,
                    News.publish_date,
                    News.summary,
                    News.sources,
                    News.category,
                    News.region,
                    News.sentiment_label,
                    News.sentiment_score,
                )
                .select_from(News)
            )
            if filters:
                stmt = stmt.where(and_(*filters))
            return stmt

        async with AsyncSessionLocal() as db:
            stats_stmt = select(
                func.min(News.heat_score),
                func.max(News.heat_score),
                func.min(News.publish_date),
                func.max(News.publish_date),
            )
            if filters:
                stats_stmt = stats_stmt.where(and_(*filters))
            min_heat, max_heat, min_date, max_date = (await db.execute(stats_stmt)).one()

            min_heat_value = float(min_heat or 0.0)
            max_heat_value = float(max_heat or 0.0)
            heat_expr = literal(1.0)
            if max_heat_value > min_heat_value:
                heat_expr = (
                    (func.coalesce(News.heat_score, 0.0) - min_heat_value)
                    / (max_heat_value - min_heat_value)
                )

            min_dt = normalize_datetime(min_date)
            max_dt = normalize_datetime(max_date)
            min_ts = min_dt.timestamp() if min_dt else 0.0
            max_ts = max_dt.timestamp() if max_dt else 0.0
            time_expr = literal(1.0)
            if max_ts > min_ts:
                if self._is_postgresql:
                    epoch_expr = extract("epoch", News.publish_date)
                else:
                    epoch_expr = cast(func.strftime("%s", News.publish_date), Float)
                time_expr = (func.coalesce(epoch_expr, min_ts) - min_ts) / (max_ts - min_ts)

            composite_expr = (heat_expr * 0.4 + time_expr * 0.6).label("composite_score")
            stmt = (
                select(
                    News.id,
                    News.title,
                    News.url,
                    News.source,
                    News.heat_score,
                    News.publish_date,
                    News.summary,
                    News.sources,
                    News.category,
                    News.region,
                    News.sentiment_label,
                    News.sentiment_score,
                )
                .select_from(News)
                .order_by(desc(composite_expr), desc(News.publish_date), desc(News.heat_score))
                .offset(safe_offset)
                .limit(safe_limit)
            )
            if filters:
                stmt = stmt.where(and_(*filters))
            try:
                rows = [dict(row) for row in (await db.execute(stmt)).mappings().all()]
            except Exception as exc:
                logger.warning(f"综合分 SQL 排序失败，改用 Python 兜底排序: {exc}")
                fallback_limit = min(max((safe_limit + safe_offset) * 4, 200), 3000)
                heat_stmt = base_select().order_by(desc(News.heat_score), desc(News.publish_date)).limit(fallback_limit)
                time_stmt = base_select().order_by(desc(News.publish_date), desc(News.heat_score)).limit(fallback_limit)
                heat_rows = [dict(row) for row in (await db.execute(heat_stmt)).mappings().all()]
                time_rows = [dict(row) for row in (await db.execute(time_stmt)).mappings().all()]
                merged: Dict[int, Dict[str, Any]] = {}
                for item in heat_rows + time_rows:
                    news_id = int(item.get("id") or 0)
                    if news_id:
                        merged[news_id] = item
                rows = sort_news_by_composite_score(merged.values())[safe_offset:safe_offset + safe_limit]

        return [self._serialize_report_news_item(item) for item in rows]

    def _build_news_filters(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
        source: Optional[str] = None,
        news_ids: Optional[List[int]] = None,
    ) -> List[Any]:
        filters: List[Any] = []
        if news_ids:
            filters.append(News.id.in_(news_ids))
        if keyword:
            # 移除 `|及|与` 避免误拆“埃及/参与”，多词默认使用 AND 提高专题/报告精准度
            parts = re.split(r"[\s,，、/|;；]+", keyword)
            terms = [p.strip() for p in parts if p and p.strip()]
            if len(terms) > 1:
                term_filters = [
                    or_(News.title.ilike(f"%{t}%"), News.summary.ilike(f"%{t}%"))
                    for t in terms
                ]
                filters.append(and_(*term_filters))
            elif terms:
                t = terms[0]
                filters.append(or_(News.title.ilike(f"%{t}%"), News.summary.ilike(f"%{t}%")))
        if category and category != "all":
            if "," in category:
                filters.append(News.category.in_(category.split(",")))
            else:
                filters.append(News.category == category)
        if region and region != "all":
            selected_regions = region.split(",")
            region_conditions = [News.region.ilike(f"%{r}%") for r in selected_regions]
            filters.append(or_(*region_conditions))
        if source and source != "all":
            if "," in source:
                filters.append(News.source.in_(source.split(",")))
            else:
                filters.append(News.source == source)
        if start_date:
            try:
                s_dt = datetime.strptime(start_date, "%Y-%m-%d")
                filters.append(News.publish_date >= s_dt)
            except Exception:
                pass
        if end_date:
            try:
                e_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
                filters.append(News.publish_date < e_dt)
            except Exception:
                pass
        return filters

    async def _get_word_cloud_chart_data(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        filters = self._build_news_filters(
            keyword=keyword, start_date=start_date, end_date=end_date, category=category, region=region, source=None
        )
        return await query_word_cloud_chart(
            filters, is_postgresql=self._is_postgresql, category=category, start_date=start_date, end_date=end_date
        )

    async def _get_source_chart_data(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        filters = self._build_news_filters(
            keyword=keyword, start_date=start_date, end_date=end_date, category=category, region=region, source=None
        )
        return await query_source_chart(filters, category=category, start_date=start_date, end_date=end_date)

    async def _get_sentiment_chart_data(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
    ) -> Dict[str, Any]:
        filters = self._build_news_filters(
            keyword=keyword, start_date=start_date, end_date=end_date, category=category, region=region, source=None
        )
        return await query_sentiment_chart(
            filters, is_postgresql=self._is_postgresql, category=category, start_date=start_date, end_date=end_date
        )

    async def _get_list_chart_data(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
        source: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        t0 = monotonic()
        filters = self._build_news_filters(
            keyword=keyword, start_date=start_date, end_date=end_date, category=category, region=region, source=source
        )
        data = await self._get_ranked_report_news(filters, limit=limit, offset=offset)
        elapsed = monotonic() - t0
        if elapsed > 0.5:
            logger.info(
                f"chart-data list 慢查询: {elapsed:.2f}s | items={len(data)} | offset={offset} | category={category or ''}"
            )
        return data

    async def generate_and_cache_global_report(self, period: str = "weekly") -> None:
        """生成指定周期的全局报告并写入缓存。"""
        logger.info(f"📊 开始生成全局大盘报告缓存 ({period})...")
        try:
            today = datetime.now()
            end_date_str = today.strftime("%Y-%m-%d")

            if period == "daily":
                start_date_str = today.strftime("%Y-%m-%d")
                # Add 6 days lookback for trend chart in daily report
                data = await self._generate_analysis_data(
                    keyword="", 
                    start_date=start_date_str, 
                    end_date=end_date_str, 
                    generate_ai=True,
                    trend_lookback_days=6
                )
            elif period == "monthly":
                start_date_str = today.replace(day=1).strftime("%Y-%m-%d")
                data = await self._generate_analysis_data(
                    keyword="", start_date=start_date_str, end_date=end_date_str, generate_ai=True
                )
            else:
                start_date_str = (today - timedelta(days=6)).strftime("%Y-%m-%d")
                data = await self._generate_analysis_data(
                    keyword="", start_date=start_date_str, end_date=end_date_str, generate_ai=True
                )

            await self.save_report_cache("global", period, data)
            logger.info(f"✅ 全局报告缓存 ({period}) 已更新")
        except Exception as e:
            logger.error(f"❌ 生成报告缓存失败: {e}")

    async def save_report_cache(self, r_type: str, keyword: str, data: Dict[str, Any]) -> Optional[int]:
        """写入报告缓存，并对数量与同日重复缓存进行控制，同时失效全局内存缓存。"""
        async with AsyncSessionLocal() as db:
            if r_type == "global":
                today_start = datetime.combine(datetime.now().date(), datetime.min.time())
                await db.execute(
                    delete(ReportCache).where(
                        ReportCache.report_type == "global",
                        ReportCache.keyword == keyword,
                        ReportCache.created_at >= today_start,
                    )
                )

            if r_type == "keyword" and keyword:
                stmt = (
                    select(ReportCache.id)
                    .where(ReportCache.report_type == "keyword", ReportCache.keyword == keyword)
                    .order_by(desc(ReportCache.created_at))
                )
                result = await db.execute(stmt)
                ids = result.scalars().all()

                if len(ids) >= 10:
                    ids_to_delete = ids[9:]
                    await db.execute(delete(ReportCache).where(ReportCache.id.in_(ids_to_delete)))

            cache = ReportCache(report_type=r_type, keyword=keyword, data=data, created_at=datetime.now())
            db.add(cache)
            await db.commit()
            await db.refresh(cache)
            if r_type == "global":
                self._global_cache = None
            return int(cache.id)

    async def get_recent_reports(self, limit: int = 10, keyword: Optional[str] = None) -> List[Dict[str, Any]]:
        """仅查询报告元数据列，不拉取大体积 `ReportCache.data` JSON。"""
        async with AsyncSessionLocal() as db:
            stmt = select(ReportCache.id, ReportCache.keyword, ReportCache.created_at).where(
                ReportCache.report_type == "keyword"
            )
            if keyword:
                stmt = stmt.where(ReportCache.keyword == keyword)
            stmt = stmt.order_by(desc(ReportCache.created_at)).limit(limit * 5)
            rows = (await db.execute(stmt)).all()

            if keyword:
                return [
                    {
                        "keyword": r_kw,
                        "date": r_created.strftime("%Y-%m-%d %H:%M"),
                        "created_at": r_created.isoformat(),
                        "id": r_id,
                    }
                    for r_id, r_kw, r_created in rows[:limit]
                    if r_kw
                ]

            seen = set()
            recent = []
            for r_id, r_kw, r_created in rows:
                if r_kw and r_kw not in seen:
                    recent.append(
                        {
                            "keyword": r_kw,
                            "date": r_created.strftime("%Y-%m-%d %H:%M"),
                            "created_at": r_created.isoformat(),
                            "id": r_id,
                        }
                    )
                    seen.add(r_kw)
                    if len(recent) >= limit:
                        break
            return recent

    async def get_report_history(self, keyword: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """查询关键词报告历史（仅选元数据列）。"""
        async with AsyncSessionLocal() as db:
            stmt = (
                select(ReportCache.id, ReportCache.keyword, ReportCache.created_at)
                .where(ReportCache.report_type == "keyword", ReportCache.keyword == keyword)
                .order_by(desc(ReportCache.created_at))
            )
            if limit:
                stmt = stmt.limit(limit)
            rows = (await db.execute(stmt)).all()
            return [
                {
                    "id": r_id,
                    "date": r_created.strftime("%Y-%m-%d %H:%M"),
                    "created_at": r_created.isoformat(),
                    "keyword": r_kw,
                }
                for r_id, r_kw, r_created in rows
            ]

    async def get_global_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """查询全局报告历史（仅选元数据列）。"""
        async with AsyncSessionLocal() as db:
            stmt = (
                select(ReportCache.id, ReportCache.keyword, ReportCache.created_at)
                .where(ReportCache.report_type == "global")
                .order_by(desc(ReportCache.created_at))
                .limit(limit or 100)
            )
            rows = (await db.execute(stmt)).all()
            return [
                {
                    "id": r_id,
                    "date": r_created.strftime("%Y-%m-%d %H:%M"),
                    "created_at": r_created.isoformat(),
                    "type": r_kw or "weekly",
                }
                for r_id, r_kw, r_created in rows
            ]

    async def delete_report_cache(self, report_id: int) -> bool:
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(ReportCache).where(ReportCache.id == report_id))
            cached = result.scalar_one_or_none()
            if not cached:
                return False
            is_global = cached.report_type == "global"
            await db.delete(cached)
            await db.commit()
            if is_global:
                self._global_cache = None
            return True

    async def find_latest_report_id(self, keyword: str = "") -> Optional[int]:
        async with AsyncSessionLocal() as db:
            if keyword:
                stmt = select(ReportCache.id).where(ReportCache.report_type == "keyword", ReportCache.keyword == keyword)
            else:
                stmt = select(ReportCache.id).where(ReportCache.report_type == "global")
            stmt = stmt.order_by(desc(ReportCache.created_at)).limit(1)
            result = await db.execute(stmt)
            return result.scalar_one_or_none()

    async def _prepare_report_ai_prompt(
        self,
        db: AsyncSessionLocal,
        *,
        report_type: str,
        cached_keyword: str,
        data: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[str], int]:
        """统一加载报告对应的 AI 样本与提示词，确保日期/筛选/统计口径与图表完全一致。"""
        params = dict(data.get("params") or {})
        keyword = (params.get("keyword") or cached_keyword or "") if report_type == "keyword" else ""
        start_date = params.get("start_date")
        end_date = params.get("end_date")
        category = params.get("category")
        region = params.get("region")
        source = params.get("source")
        news_ids = params.get("news_ids")

        ai_filters = self._build_news_filters(
            keyword=keyword,
            start_date=start_date,
            end_date=end_date,
            category=category,
            region=region,
            source=source,
            news_ids=news_ids,
        )
        ai_stmt = (
            select(
                News.title,
                func.substr(News.content, 1, 1000).label("content"),
                News.summary,
                News.heat_score,
                News.source,
                News.url,
                News.publish_date,
            )
            .select_from(News)
            .order_by(desc(News.heat_score), desc(News.publish_date))
            .limit(100)
        )
        if ai_filters:
            ai_stmt = ai_stmt.where(and_(*ai_filters))
        ai_rows = (await db.execute(ai_stmt)).all()
        if not ai_rows:
            return None, None, 0

        scope_str = build_report_scope_label(keyword=keyword, category=category, region=region, source=source)
        time_range_label = resolve_report_time_label(
            start_date=start_date,
            end_date=end_date,
            summary_time_range=(data.get("summary") or {}).get("time_range"),
            sample_dates=(row[6] for row in ai_rows),
        )
        stats_summary = build_report_stats_summary(data, sample_count=len(ai_rows))
        news_lines = format_report_news_samples(ai_rows)
        sys_prompt, usr_prompt = build_report_ai_prompts(
            keyword=keyword,
            time_range_label=time_range_label,
            scope_str=scope_str,
            stats_summary=stats_summary,
            news_lines=news_lines,
            sample_count=len(ai_rows),
        )
        return sys_prompt, usr_prompt, len(ai_rows)

    async def _update_report_ai_state(self, report_id: int, *, status: str, analysis: Optional[str] = None) -> None:
        """短事务更新报告 AI 状态与正文，不在流式生成期间长期占用数据库连接池。"""
        async with AsyncSessionLocal() as db:
            cached = (await db.execute(select(ReportCache).where(ReportCache.id == report_id))).scalar_one_or_none()
            if not cached:
                return
            current_data = dict(cached.data or {})
            current_data["ai_status"] = status
            if analysis is not None:
                current_data["ai_analysis"] = analysis
            cached.data = current_data
            await db.commit()
            if cached.report_type == "global":
                self._global_cache = None

    async def stream_ai_analysis(self, report_id: int) -> AsyncIterator[str]:
        """
        流式生成报告 AI 综述：
        1. 使用按 `report_id` 粒度的锁防并发覆盖；
        2. 短事务读取素材后立即关闭 DB 会话，SSE 期间零连接池占用；
        3. 仅在流式正常完成且内容有效时置 `done`，中断/取消置 `interrupted` 绝不固化残缺文本。
        """
        logger.info(f"🔄 stream_ai_analysis 进入: report_id={report_id}")
        lock = self._get_stream_lock(report_id)
        async with lock:
            # 1. 短事务读取状态与构造 Prompt
            async with AsyncSessionLocal() as db:
                cached = (await db.execute(select(ReportCache).where(ReportCache.id == report_id))).scalar_one_or_none()
                if not cached:
                    logger.warning(f"⚠️ 报告未找到: report_id={report_id}")
                    yield "报告未找到"
                    return

                data = dict(cached.data or {})
                ai_status = data.get("ai_status")
                ai_analysis = data.get("ai_analysis")
                logger.info(f"ℹ️ 报告状态: id={report_id} status={ai_status} len={len(ai_analysis or '')}")

                if ai_status == "done" and ai_analysis:
                    yield ai_analysis
                    return

                sys_prompt, usr_prompt, sample_count = await self._prepare_report_ai_prompt(
                    db,
                    report_type=cached.report_type,
                    cached_keyword=cached.keyword or "",
                    data=data,
                )
                if sample_count == 0 or not usr_prompt:
                    msg = "未找到相关数据，无法进行分析。"
                    data["ai_status"] = "done"
                    data["ai_analysis"] = msg
                    cached.data = data
                    await db.commit()
                    yield msg
                    return

                data["ai_status"] = "running"
                cached.data = data
                await db.commit()

            # 2. 脱离数据库连接执行流式生成
            full_text = ""
            last_flush = monotonic()
            completed_normally = False
            try:
                async for chunk in ai_service.stream_completion(usr_prompt, system_prompt=sys_prompt or "", route_key="REPORT"):
                    full_text += chunk
                    yield chunk

                    if len(full_text) > 100000:
                        yield "\n[系统提示: 生成内容过长，已截断]"
                        break

                    now = monotonic()
                    if (now - last_flush) >= 2.5:
                        await self._update_report_ai_state(report_id, status="running", analysis=full_text)
                        last_flush = now

                if full_text.strip() and not full_text.strip().startswith("AI 服务暂时不可用"):
                    completed_normally = True
                    await self._update_report_ai_state(report_id, status="done", analysis=full_text.strip())
                else:
                    await self._update_report_ai_state(report_id, status="error", analysis="")
                    yield "\n[AI 生成失败，请稍后重试]"
            except asyncio.CancelledError:
                logger.warning(f"⚠️ 报告流被客户端取消或服务中断: report_id={report_id}")
                await self._update_report_ai_state(report_id, status="interrupted", analysis=full_text.strip())
                raise
            except Exception as e:
                logger.error(f"AI Stream failed: {e}")
                yield "\n[AI 生成失败，请检查模型配置后重试]"
                await self._update_report_ai_state(report_id, status="error", analysis=full_text.strip())
            finally:
                if not completed_normally:
                    try:
                        async with AsyncSessionLocal() as check_db:
                            row = (await check_db.execute(select(ReportCache).where(ReportCache.id == report_id))).scalar_one_or_none()
                            if row and (row.data or {}).get("ai_status") == "running":
                                updated = dict(row.data or {})
                                updated["ai_status"] = "interrupted"
                                row.data = updated
                                await check_db.commit()
                    except Exception as e:
                        logger.error(f"Error cleaning interrupted report status: {e}")

    async def generate_report_and_stream_ai(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
        *,
        trigger_background_ai: bool = False,
    ) -> Optional[int]:
        logger.info(f"📄 后台生成报告开始: keyword={keyword or '-'}")
        data = await self._generate_analysis_data(
            keyword=keyword,
            start_date=start_date,
            end_date=end_date,
            category=category,
            region=region,
            source=source,
            limit=limit,
            generate_ai=False,
        )

        news_count = data.get("summary", {}).get("total", 0)
        if news_count == 0:
            data["ai_analysis"] = "未找到相关新闻，无法进行 AI 综述。"
            data["ai_status"] = "done"
            logger.info(f"📄 无新闻，跳过 AI 综述: keyword={keyword or '-'}")
        else:
            data["ai_analysis"] = ""
            data["ai_status"] = "pending"

        if keyword:
            report_id = await self.save_report_cache("keyword", keyword, data)
        else:
            report_id = await self.save_report_cache("global", "weekly", data)

        if not report_id:
            logger.warning("⚠️ 报告缓存写入失败，后台任务结束")
            return None

        logger.info(f"📄 报告缓存已写入: id={report_id} keyword={keyword or '-'}")
        if trigger_background_ai and news_count > 0:
            asyncio.create_task(self._stream_ai_analysis_to_cache(report_id))

        logger.info(f"📄 后台生成报告结束: id={report_id} keyword={keyword or '-'}")
        return report_id

    async def _stream_ai_analysis_to_cache(self, report_id: int) -> None:
        """后台流式写入缓存（短事务 + 锁保护，不长占连接池）。"""
        lock = self._get_stream_lock(report_id)
        async with lock:
            async with AsyncSessionLocal() as db:
                cached = (await db.execute(select(ReportCache).where(ReportCache.id == report_id))).scalar_one_or_none()
                if not cached:
                    return
                data = dict(cached.data or {})
                if data.get("ai_status") == "done" and data.get("ai_analysis"):
                    return
                sys_prompt, usr_prompt, sample_count = await self._prepare_report_ai_prompt(
                    db,
                    report_type=cached.report_type,
                    cached_keyword=cached.keyword or "",
                    data=data,
                )
                if sample_count == 0 or not usr_prompt:
                    data["ai_status"] = "done"
                    data["ai_analysis"] = "未找到相关数据，无法进行分析。"
                    cached.data = data
                    await db.commit()
                    return
                data["ai_status"] = "running"
                data["ai_analysis"] = ""
                cached.data = data
                await db.commit()

            full_text = ""
            last_flush = monotonic()
            last_len = 0
            try:
                async for chunk in ai_service.stream_completion(usr_prompt, system_prompt=sys_prompt or "", route_key="REPORT"):
                    full_text += chunk
                    if len(full_text) > 100000:
                        full_text += "\n[截断]"
                        break
                    now = monotonic()
                    if (now - last_flush) >= 2.5 and (len(full_text) - last_len) >= 160:
                        await self._update_report_ai_state(report_id, status="running", analysis=full_text)
                        last_flush = now
                        last_len = len(full_text)

                if not full_text.strip():
                    fallback = await ai_service.chat_completion(usr_prompt, system_prompt=sys_prompt or "", route_key="REPORT")
                    full_text = (fallback or "").strip()

                if full_text.strip():
                    await self._update_report_ai_state(report_id, status="done", analysis=full_text.strip())
                else:
                    await self._update_report_ai_state(report_id, status="error", analysis="")
            except Exception as e:
                logger.error(f"后台 AI 综述生成失败 (report_id={report_id}): {e}")
                await self._update_report_ai_state(report_id, status="error", analysis=full_text.strip())

    async def load_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        """
        输入:
        - `report_id`: 报告缓存 ID

        输出:
        - 报告结构化数据；不存在返回 None

        作用:
        - 读取指定历史报告缓存供前端渲染
        """
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(ReportCache).where(ReportCache.id == report_id))
            cached = result.scalar_one_or_none()
            if cached:
                data = dict(cached.data)
                data["id"] = cached.id
                if cached.report_type == "global":
                    data["period"] = cached.keyword or "weekly"
                return data
            return None


    async def get_analysis_data(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
        generate_ai: bool = False,
        use_cache: bool = True,
        news_ids: Optional[List[int]] = None,
        save_cache: bool = True,
    ) -> Dict[str, Any]:
        """对外提供统一报告数据入口，并在条件允许时命中缓存提升性能。"""

        if use_cache and not keyword and not start_date and not end_date and not category and not region and not source and not news_ids:
            now_ts = monotonic()
            if self._global_cache and (now_ts - self._global_cache[0]) <= 15:
                return self._global_cache[2]

            try:
                async with AsyncSessionLocal() as db:
                    t0 = monotonic()
                    stmt = (
                        select(ReportCache.id, ReportCache.keyword, ReportCache.data)
                        .where(ReportCache.report_type == "global", ReportCache.keyword == "daily")
                        .order_by(desc(ReportCache.created_at))
                        .limit(1)
                    )
                    result = await db.execute(stmt)
                    row = result.first()

                    if not row:
                        stmt = (
                            select(ReportCache.id, ReportCache.keyword, ReportCache.data)
                            .where(ReportCache.report_type == "global")
                            .order_by(desc(ReportCache.created_at))
                            .limit(1)
                        )
                        result = await db.execute(stmt)
                        row = result.first()

                    if row:
                        rid, kw, data = row
                        data = dict(data)
                        data["id"] = rid
                        elapsed_ms = int((monotonic() - t0) * 1000)
                        logger.info(f"📖 读取全局报告数据库缓存 ({kw or '未知'}) {elapsed_ms}ms")
                        self._global_cache = (monotonic(), str(kw or ""), data)
                        return data
            except Exception as e:
                logger.warning(f"读取全局报告缓存失败，回退实时计算: {e}")

        data = await self._generate_analysis_data(
            keyword,
            start_date,
            end_date,
            category,
            region,
            source,
            limit,
            generate_ai,
            news_ids=news_ids,
        )

        if keyword and save_cache:
            report_id = await self.save_report_cache("keyword", keyword, data)
            if report_id:
                data["id"] = report_id

        return data

    async def _generate_analysis_data(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        region: Optional[str] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
        generate_ai: bool = False,
        trend_lookback_days: int = 0, # New parameter
        news_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        输入:
        - `keyword`: 关键词过滤
        - `start_date`/`end_date`: 起止日期过滤
        - `category`/`region`/`source`: 维度过滤
        - `limit`: 数据量上限
        - `generate_ai`: 是否生成 AI 分析文字

        输出:
        - 报告结构化数据（摘要、趋势、来源、词云、情绪分布、Top 新闻等）

        作用:
        - 在数据库中按条件查询新闻，并聚合计算各类统计指标
        """
        
        # 统一返回空数据的闭包函数
        def empty_result(msg: str = "数据库连接不可用"):
             return {
                "params": {
                    "keyword": keyword,
                    "start_date": start_date,
                    "end_date": end_date,
                    "category": category,
                    "region": region,
                    "source": source,
                    "limit": limit
                },
                "summary": {"total": 0, "avg_heat": 0, "max_heat": 0, "sentiment_idx": 0, "risk_count": 0, "time_range": "-"},
                    "charts": {
                        "trend": {},
                        "source": {},
                        "word_cloud": [],
                        "sentiment_dist": [],
                        "neg_keywords": [],
                        "pos_keywords": [],
                        "correlation": [],
                        "freq_trend": [],
                        "sentiment_trend": [],
                    },
                    "top_news": [],
                    "ai_analysis": f"{msg}，无法进行分析。",
                }

        if news_ids is not None and not news_ids:
            return empty_result(msg="未找到相关数据")
        async with AsyncSessionLocal() as db:
            filters = self._build_news_filters(
                keyword=keyword,
                start_date=start_date,
                end_date=end_date,
                category=category,
                region=region,
                source=source,
                news_ids=news_ids,
            )

            count_stmt = select(func.count()).select_from(News)
            if filters:
                count_stmt = count_stmt.where(and_(*filters))

            real_total_count = await db.scalar(count_stmt) or 0
            
            if real_total_count == 0:
                return empty_result(msg="未找到相关数据")

            # 2. 统计指标 (聚合查询，不加载对象)
            stats_stmt = select(
                func.avg(News.heat_score),
                func.max(News.heat_score),
                func.min(News.publish_date),
                func.max(News.publish_date)
            )
            if filters:
                stats_stmt = stats_stmt.where(and_(*filters))
            
            stats_res = await db.execute(stats_stmt)
            avg_heat, max_heat, min_date, max_date = stats_res.one()
            avg_heat = float(avg_heat or 0)
            max_heat = float(max_heat or 0)
            time_range = f"{(min_date or datetime.now()).strftime('%Y-%m-%d')} ~ {(max_date or datetime.now()).strftime('%Y-%m-%d')}"

            # 3. 情感分布 (同时统计非空 sentiment_score 数量以精确计算均分)
            sentiment_stmt = (
                select(
                    News.sentiment_label,
                    func.count(),
                    func.avg(News.sentiment_score),
                    func.count(News.sentiment_score),
                )
                .group_by(News.sentiment_label)
            )
            if filters:
                sentiment_stmt = sentiment_stmt.where(and_(*filters))
            
            sent_res = await db.execute(sentiment_stmt)
            sent_rows = sent_res.all()
            
            sentiment_counts = {"正面": 0, "中立": 0, "负面": 0}
            total_score_sum = 0.0
            total_score_count = 0
            
            for label, count, avg_score, score_cnt in sent_rows:
                l_str = label if label in sentiment_counts else "中立"
                sentiment_counts[l_str] += int(count or 0)
                if avg_score is not None and score_cnt:
                    total_score_sum += float(avg_score) * int(score_cnt)
                    total_score_count += int(score_cnt)

            sentiment_idx = (total_score_sum / total_score_count) if total_score_count else 50.0
            risk_count = sentiment_counts["负面"]

            sentiment_dist = [
                {"name": "正面", "value": sentiment_counts["正面"]},
                {"name": "中立", "value": sentiment_counts["中立"]},
                {"name": "负面", "value": sentiment_counts["负面"]},
            ]

            # -------------------------------------------------------------------------
            # 4. 来源分布 (Top 10 聚合)
            # -------------------------------------------------------------------------
            source_stmt = (
                select(News.source, func.count().label("cnt"))
                .group_by(News.source)
                .order_by(desc("cnt"))
                .limit(10)
            )
            if filters:
                source_stmt = source_stmt.where(and_(*filters))
            
            source_res = await db.execute(source_stmt)
            chart_source = [{"name": str(src), "value": cnt} for src, cnt in source_res.all() if src]

            # -------------------------------------------------------------------------
            # 5. 趋势图 (聚合查询)
            # -------------------------------------------------------------------------
            # 如果有 trend_lookback_days，我们需要扩展时间范围查询趋势
            # 但为了简化，我们先用 filters 的范围，如果需要扩展，需重新构建 filters
            
            trend_map = defaultdict(lambda: {"count": 0, "heat_sum": 0.0, "categories": Counter()})
            
            # 使用 cast(News.publish_date, Date) 在某些 DB 可能不兼容，但在 PG/SQLite 通常可行
            # 或者直接取 publish_date 并在 Python 端截取日期（聚合后的数据量较小）
            # 这里为了通用性，我们按天聚合
            # 注意：SQLite 不支持 cast(..., Date) 同样语法，Postgres 支持
            # 我们假设环境是 Postgres (TrendSonar 看起来像) 或者兼容
            
            # 尝试使用 func.date_trunc('day', News.publish_date) for PG, or just fetch date
            # 安全起见，我们拉取 (date, category, heat, count) 聚合
            # 但 func.date(...) 依赖方言。
            # 既然已经优化了，我们可以稍微拉取多一点数据：(publish_date, category, heat_score) 
            # 但还是不拉取全量。
            
            # 更好方案：按天分组
            # 针对不同数据库，日期截断写法不同。为了兼容性，我们可以在 Python 做日期聚合，
            # 但只拉取 (publish_date, heat_score, category)，不拉取其他字段。
            
            # 确定趋势查询的时间范围
            trend_filters = list(filters)
            if trend_lookback_days > 0 and start_date:
                # 移除原有的日期 filter，添加新的
                trend_start = (datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=trend_lookback_days)).strftime("%Y-%m-%d")
                # 重新构建时间 filter (比较麻烦，因为 filters 是 list)
                # 简单起见，我们单独构建 trend_stmt
                trend_range_filters = self._build_news_filters(
                     keyword=keyword,
                     start_date=trend_start,
                     end_date=end_date,
                     category=category,
                     region=region,
                     source=source,
                     news_ids=news_ids,
                )
                trend_filters = trend_range_filters

            trend_stmt = select(
                News.publish_date, 
                News.heat_score, 
                News.category
            ).order_by(News.publish_date)
            
            if trend_filters:
                trend_stmt = trend_stmt.where(and_(*trend_filters))
                
            # 这里如果不做 SQL group by，数据量可能还是很大 (比如 10万条记录的日期和热度)
            # 10万条 (date, float, str) 大概占用 100,000 * (10+8+10) bytes ≈ 3MB，完全可接受。
            # 比加载 10万个对象 (几百 MB) 小得多。
            
            trend_res = await db.execute(trend_stmt)
            trend_rows = trend_res.all()
            
            for pub_date, heat, cat in trend_rows:
                if not pub_date: continue
                d_str = pub_date.strftime("%Y-%m-%d")
                trend_map[d_str]["count"] += 1
                trend_map[d_str]["heat_sum"] += (heat or 0.0)
                trend_map[d_str]["categories"][cat or "其他"] += 1

            sorted_dates = sorted(trend_map.keys())
            category_names = set()
            for d in sorted_dates:
                category_names.update(trend_map[d]["categories"].keys())
            category_series = [
                {"name": cat, "type": "bar", "stack": "文章数", "data": [trend_map[d]["categories"][cat] for d in sorted_dates]}
                for cat in sorted(category_names)
            ]

            chart_trend = {
                "dates": sorted_dates,
                "counts": [trend_map[d]["count"] for d in sorted_dates],
                "avg_heats": [
                    (trend_map[d]["heat_sum"] / trend_map[d]["count"]) if trend_map[d]["count"] else 0 for d in sorted_dates
                ],
                "category_series": category_series,
            }

            # -------------------------------------------------------------------------
            # 6. 关键词/共现/每日情感 (采样 Top 2000)
            # -------------------------------------------------------------------------
            # 为了计算词云、共现和每日情感趋势（需要关键词和情感明细），我们只取热度最高的 2000 条
            sample_limit = 2000
            sample_stmt = (
                select(News.keywords, News.sentiment_label, News.sentiment_score, News.publish_date)
                .order_by(desc(News.heat_score))
                .limit(sample_limit)
            )
            if filters:
                sample_stmt = sample_stmt.where(and_(*filters))
                
            sample_res = await db.execute(sample_stmt)
            sample_rows = sample_res.all()

            all_keywords = []
            negative_keywords = []
            positive_keywords = []
            co_occurrence = defaultdict(int)
            keyword_freq = defaultdict(int)
            daily_kw_freq = defaultdict(Counter)
            # 重新计算 daily_sentiment 用于趋势图 (基于采样，或者我们可以再做一个 SQL 聚合，
            # 但为了趋势图的平滑性，采样 Top 2000 可能也够了，不过为了准确，最好用 SQL)
            
            # 让我们用 SQL 聚合每日情感，以保证准确性 (step 3 已经是聚合了，但那是总的，我们需要每日的)
            # daily_sentiment_stmt = select(date, label, count, sum(score))...
            # 为了避免复杂 SQL，这里先用采样数据近似每日情感趋势，或者接受采样误差。
            # 考虑到性能，采样 2000 条热点新闻的情感趋势通常能代表整体趋势。
            
            daily_sentiment = defaultdict(lambda: {"正面": 0, "中立": 0, "负面": 0, "score_sum": 0.0, "score_count": 0})

            for kws, label, score, pub_date in sample_rows:
                if not pub_date: continue
                day = pub_date.strftime("%Y-%m-%d")
                
                # 统计每日情感 (Sampled)
                l_str = label if label in ["正面", "中立", "负面"] else "中立"
                daily_sentiment[day][l_str] += 1
                if score is not None:
                    daily_sentiment[day]["score_sum"] += float(score)
                    daily_sentiment[day]["score_count"] += 1
                
                # 统计关键词
                if kws and isinstance(kws, list):
                    valid_kws = [
                        k.strip() for k in kws
                        if k and k.strip() and k.strip().lower() not in {"无内容", "null", "空", "none", ""}
                    ]
                    all_keywords.extend(valid_kws)
                    if l_str == "负面":
                        negative_keywords.extend(valid_kws)
                    if l_str == "正面":
                        positive_keywords.extend(valid_kws)
                    
                    unique_kws = list(set(valid_kws))
                    daily_kw_freq[day].update(unique_kws)
                    for kw in unique_kws:
                        keyword_freq[kw] += 1
                    for i in range(len(unique_kws)):
                        for j in range(i + 1, len(unique_kws)):
                            pair = tuple(sorted((unique_kws[i], unique_kws[j])))
                            co_occurrence[pair] += 1

            word_counts = Counter(all_keywords)
            word_cloud = [{"name": k, "value": v} for k, v in word_counts.most_common(50)]
            neg_keywords = [k for k, _ in Counter(negative_keywords).most_common(10)]
            pos_keywords = [k for k, _ in Counter(positive_keywords).most_common(10)]

            top_pairs = sorted(co_occurrence.items(), key=lambda x: x[1], reverse=True)[:80]
            node_names = set()
            links = []
            for (a, b), cnt in top_pairs:
                node_names.add(a)
                node_names.add(b)
                links.append({"source": a, "target": b, "value": cnt})
            nodes = [
                {"name": kw, "value": int(keyword_freq.get(kw, 0)), "symbolSize": min(60, 10 + int(keyword_freq.get(kw, 0)) * 2)}
                for kw in node_names
            ]
            correlation = {"nodes": nodes, "links": links}

            top_keywords = [k for k, _ in sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)[:8]]
            freq_trend = {
                "dates": sorted_dates,
                "series": [{"name": kw, "type": "line", "smooth": True, "showSymbol": False, "data": [daily_kw_freq[d][kw] for d in sorted_dates]} for kw in top_keywords],
            }

            # 修正每日情感趋势数据 (对齐 sorted_dates)
            sentiment_trend = {
                "dates": sorted_dates,
                "series": [
                    {"name": "正面", "type": "bar", "stack": "情感", "data": [daily_sentiment[d]["正面"] for d in sorted_dates]},
                    {"name": "中立", "type": "bar", "stack": "情感", "data": [daily_sentiment[d]["中立"] for d in sorted_dates]},
                    {"name": "负面", "type": "bar", "stack": "情感", "data": [daily_sentiment[d]["负面"] for d in sorted_dates]},
                    {
                        "name": "平均情感分",
                        "type": "line",
                        "yAxisIndex": 1,
                        "smooth": True,
                        "showSymbol": False,
                        "data": [
                            (daily_sentiment[d]["score_sum"] / daily_sentiment[d]["score_count"]) if daily_sentiment[d]["score_count"] else 50
                            for d in sorted_dates
                        ],
                    },
                ],
            }

            # -------------------------------------------------------------------------
            # 7. Top News (综合分排序，默认缓存至少 Top 50)
            # -------------------------------------------------------------------------
            requested_limit = int(limit or 0)
            top_news_limit = min(max(requested_limit if requested_limit > 0 else 50, 50), 200)
            top_news = await self._get_ranked_report_news(filters, limit=top_news_limit, offset=0)



            ai_analysis = ""
            if generate_ai:
                try:
                    scope_parts = []
                    if keyword:
                        scope_parts.append(f"关键词={keyword}")
                    scope_str = build_report_scope_label(keyword=keyword, category=category, region=region, source=source)
                    ai_filters = self._build_news_filters(
                        keyword=keyword,
                        start_date=start_date,
                        end_date=end_date,
                        category=category,
                        region=region,
                        source=source,
                        news_ids=news_ids,
                    )

                    ai_stmt = (
                        select(
                            News.title,
                            func.substr(News.content, 1, 1000).label("content"),
                            News.summary,
                            News.heat_score,
                            News.source,
                            News.url,
                            News.publish_date,
                        )
                        .select_from(News)
                        .order_by(desc(News.heat_score), desc(News.publish_date))
                        .limit(100)
                    )
                    if ai_filters:
                        ai_stmt = ai_stmt.where(and_(*ai_filters))

                    ai_rows = (await db.execute(ai_stmt)).all()
                    time_range_label = resolve_report_time_label(
                        start_date=start_date,
                        end_date=end_date,
                        summary_time_range=time_range,
                        sample_dates=(row[6] for row in ai_rows),
                    )
                    partial_report = {
                        "summary": {
                            "total": int(real_total_count or 0),
                            "avg_heat": float(avg_heat),
                            "sentiment_idx": float(sentiment_idx),
                            "risk_count": int(risk_count),
                            "time_range": time_range,
                        },
                        "charts": {
                            "sentiment_dist": sentiment_dist,
                            "source": chart_source,
                        },
                    }
                    stats_summary = build_report_stats_summary(partial_report, sample_count=len(ai_rows))
                    news_lines = format_report_news_samples(ai_rows)
                    sys_prompt, usr_prompt = build_report_ai_prompts(
                        keyword=keyword,
                        time_range_label=time_range_label,
                        scope_str=scope_str,
                        stats_summary=stats_summary,
                        news_lines=news_lines,
                        sample_count=len(ai_rows),
                    )
                    ai_result_text = await ai_service.chat_completion(
                        usr_prompt,
                        system_prompt=sys_prompt,
                        route_key="REPORT",
                    )
                    ai_analysis = ai_result_text if ai_result_text else "AI 分析失败"
                except Exception as e:
                    logger.error(f"AI分析失败: {e}")
                    ai_analysis = "AI 分析失败"
            else:
                ai_analysis = "未开启 AI 分析"

            result_data = {
                "params": {
                    "keyword": keyword,
                    "start_date": start_date,
                    "end_date": end_date,
                    "category": category,
                    "region": region,
                    "source": source,
                    "limit": limit,
                    "news_ids": news_ids,
                },
                "summary": {
                    "total": int(real_total_count or 0),
                    "avg_heat": float(avg_heat),
                    "max_heat": float(max_heat),
                    "sentiment_idx": float(sentiment_idx),
                    "risk_count": int(risk_count),
                    "time_range": time_range,
                },
                "charts": {
                    "trend": chart_trend,
                    "source": chart_source,
                    "word_cloud": word_cloud,
                    "sentiment_dist": sentiment_dist,
                    "neg_keywords": neg_keywords,
                    "pos_keywords": pos_keywords,
                    "correlation": correlation,
                    "freq_trend": freq_trend,
                    "sentiment_trend": sentiment_trend,
                },
                "top_news": top_news,
                "ai_analysis": ai_analysis,
            }
            
            # 显式释放内存，防止大量 News 对象滞留
            if 'news_list' in locals():
                del news_list
            gc.collect()
            
            return result_data

    async def get_chart_data(
        self,
        type: str,
        category: Optional[str] = None,
        region: Optional[str] = None,
        source: Optional[str] = None,
        q: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        """
        输入:
        - `type`: 图表类型
        - `category`/`region`/`source`: 过滤条件
        - `q`: 关键词
        - `start_date`/`end_date`: 起止日期

        输出:
        - 对应图表的数据结构

        作用:
        - 为前端按需刷新单一图表提供数据裁剪
        """

        if type == "source":
            cache_key = ("source", q or "", start_date or "", end_date or "", category or "", region or "")
            cached = self._chart_cache.get(cache_key)
            if cached and (monotonic() - cached[0]) < 30:
                return cached[1]

            data = await self._get_source_chart_data(
                keyword=q,
                start_date=start_date,
                end_date=end_date,
                category=category,
                region=region,
            )
            self._chart_cache[cache_key] = (monotonic(), data)
            self._cleanup_chart_cache()
            return data

        if type == "sentiment":
            cache_key = ("sentiment", q or "", start_date or "", end_date or "", category or "", region or "")
            cached = self._chart_cache.get(cache_key)
            if cached and (monotonic() - cached[0]) < 30:
                return cached[1]

            data = await self._get_sentiment_chart_data(
                keyword=q,
                start_date=start_date,
                end_date=end_date,
                category=category,
                region=region,
            )
            self._chart_cache[cache_key] = (monotonic(), data)
            self._cleanup_chart_cache()
            return data

        if type == "list":
            cache_key = ("list", q or "", start_date or "", end_date or "", category or "", region or "", source or "", limit, offset)
            cached = self._chart_cache.get(cache_key)
            if cached and (monotonic() - cached[0]) < 15:
                return cached[1]

            data = await self._get_list_chart_data(
                keyword=q,
                start_date=start_date,
                end_date=end_date,
                category=category,
                region=region,
                source=source,
                limit=limit,
                offset=offset,
            )
            self._chart_cache[cache_key] = (monotonic(), data)
            self._cleanup_chart_cache()
            return data

        if type == "word_cloud":
            cache_key = ("word_cloud", q or "", start_date or "", end_date or "", category or "", region or "")
            cached = self._chart_cache.get(cache_key)
            if cached and (monotonic() - cached[0]) < 30:
                return cached[1]

            data = await self._get_word_cloud_chart_data(
                keyword=q,
                start_date=start_date,
                end_date=end_date,
                category=category,
                region=region,
            )
            self._chart_cache[cache_key] = (monotonic(), data)
            self._cleanup_chart_cache()
            return data

        data = await self.get_analysis_data(
            keyword=q,
            start_date=start_date,
            end_date=end_date,
            category=category,
            region=region,
            source=source,
            limit=None,
            generate_ai=False,
            use_cache=False,
            save_cache=False,
        )

        charts = data.get("charts", {})
        return charts.get(type, {})


report_service = ReportService()
