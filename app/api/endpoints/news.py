"""
本文件用于提供新闻数据相关 API：筛选项、列表查询、摘要生成与图片导出等。
主要函数:
- `get_sources`: 获取来源列表
- `get_categories`: 获取分类列表
- `get_regions`: 获取地区列表
"""

import asyncio
import io
import os
import time as perf_time
from datetime import datetime, time, timedelta
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.core.database import AsyncSessionLocal, get_db
from app.core.logger import logger
from app.models.news import News
from app.services.admin_service import is_admin_request
from app.services.ai_service import ai_service
from app.services.crawler_service import crawler_service
from app.services.news_title_service import refine_news_title_if_needed
from app.services.similar_news_service import find_similar_news
from app.utils.news_query import build_news_query_filters, serialize_news_item
from app.utils.news_search import semantic_news_search
from app.utils.rate_limit import enforce_rate_limit
from app.utils.summary_material import build_summary_generation_input, get_existing_summary_material
from app.utils.ttl_cache import TtlMemoryCache
from app.utils.tools import normalize_regions_to_countries

router = APIRouter(prefix="/api", tags=["news"])
_FILTER_CACHE_TTL_SECONDS = 300
_FILTER_CACHE: dict[str, dict[str, Any]] = {}
_NEWS_SEARCH_CACHE_TTL_SECONDS = 90
_NEWS_SEARCH_CACHE = TtlMemoryCache[dict[str, Any]](
    ttl_seconds=_NEWS_SEARCH_CACHE_TTL_SECONDS,
    max_size=128,
)
_SIMILAR_NEWS_CACHE_TTL_SECONDS = 300
_SIMILAR_NEWS_CACHE = TtlMemoryCache[dict[str, Any]](
    ttl_seconds=_SIMILAR_NEWS_CACHE_TTL_SECONDS,
    max_size=256,
)


def clear_news_api_caches() -> None:
    """清理新闻筛选项、搜索结果与相似新闻进程内缓存，防止流水线入库后长期展示旧数据。"""
    _FILTER_CACHE.clear()
    _NEWS_SEARCH_CACHE.clear()
    _SIMILAR_NEWS_CACHE.clear()


def _clean_cache_part(value: Any) -> str:
    """
    输入:
    - `value`: 可选查询参数

    输出:
    - 适合作为缓存键的规范化字符串

    作用:
    - 统一清洗新闻搜索缓存参数，减少空白、大小写造成的重复缓存。
    """

    return str(value or "").strip().lower()


def _news_search_cache_key(
    *,
    q: str,
    page: int,
    page_size: int,
    date: str,
    start_date: Optional[str],
    end_date: Optional[str],
    sort_by: str,
    category: Optional[str],
    region: Optional[str],
    source: Optional[str],
) -> tuple[str, int, int, str, str, str, str, str, str, str]:
    """
    输入:
    - 首页新闻搜索接口的完整筛选与分页参数

    输出:
    - 稳定的缓存键元组

    作用:
    - 为同一搜索页短期复用序列化结果，降低重复请求的数据库和向量计算成本。
    """

    return (
        _clean_cache_part(q),
        page,
        page_size,
        _clean_cache_part(date),
        _clean_cache_part(start_date),
        _clean_cache_part(end_date),
        _clean_cache_part(sort_by),
        _clean_cache_part(category),
        _clean_cache_part(region),
        _clean_cache_part(source),
    )


def _get_filter_cache(key: str) -> Optional[list[str]]:
    """
    输入:
    - `key`: 缓存键名

    输出:
    - 命中的字符串列表或 None

    作用:
    - 为新闻筛选项接口提供短 TTL 内存缓存，减少重复 distinct 查询
    """

    item = _FILTER_CACHE.get(key)
    if not item:
        return None
    if perf_time.monotonic() - item["created_at"] > _FILTER_CACHE_TTL_SECONDS:
        _FILTER_CACHE.pop(key, None)
        return None
    return item["value"]


def _set_filter_cache(key: str, value: list[str]) -> list[str]:
    """
    输入:
    - `key`: 缓存键名
    - `value`: 需要缓存的字符串列表

    输出:
    - 原始字符串列表

    作用:
    - 写入新闻筛选项短 TTL 内存缓存
    """

    _FILTER_CACHE[key] = {"created_at": perf_time.monotonic(), "value": value}
    return value


def _normalize_source_item(source: dict[str, Any]) -> dict[str, Any]:
    """
    输入:
    - `source`: 聚合来源中的原始字典

    输出:
    - 面向详情页展示的来源对象

    作用:
    - 兼容历史来源字段差异，避免前端反复判断 name/title/url/id。
    """

    return {
        "id": source.get("id"),
        "name": source.get("name") or source.get("source") or "未知来源",
        "title": source.get("title") or "",
        "url": source.get("url") or "",
    }


@router.get("/sources")
async def get_sources(db: AsyncSession = Depends(get_db)):
    """
    输入:
    - `db`: 数据库会话（依赖注入）

    输出:
    - 来源列表（去重并排序）

    作用:
    - 为前端筛选器提供可用新闻来源集合
    """

    cached = _get_filter_cache("sources")
    if cached is not None:
        return cached

    result = await db.execute(select(News.source).distinct())
    sources = result.scalars().all()
    return _set_filter_cache("sources", sorted([s for s in sources if s]))


@router.get("/categories")
async def get_categories(db: AsyncSession = Depends(get_db)):
    """
    输入:
    - `db`: 数据库会话（依赖注入）

    输出:
    - 分类列表（去重并排序）

    作用:
    - 为前端筛选器提供可用新闻分类集合
    """

    cached = _get_filter_cache("categories")
    if cached is not None:
        return cached

    result = await db.execute(select(News.category).distinct())
    categories = result.scalars().all()
    return _set_filter_cache("categories", sorted([c for c in categories if c]))


@router.get("/regions")
async def get_regions(db: AsyncSession = Depends(get_db)):
    """
    输入:
    - `db`: 数据库会话（依赖注入）

    输出:
    - 地区列表（按逗号拆分、去重并排序）

    作用:
    - 为前端筛选器提供可用新闻地区集合
    """

    cached = _get_filter_cache("regions")
    if cached is not None:
        return cached

    result = await db.execute(select(News.region).distinct())
    raw_regions = result.scalars().all()

    unique_regions = set()
    for r in raw_regions:
        if r:
            parts = [p.strip() for p in r.split(",")]
            for p in parts:
                normalized = normalize_regions_to_countries(p)
                if normalized in {"其他", "全球"}:
                    continue
                for c in normalized.split(","):
                    if c:
                        unique_regions.add(c)

    valid_regions = [r for r in unique_regions if r and r.lower() not in ["", "null", "其他", "全球"]]
    return _set_filter_cache("regions", sorted(valid_regions))


@router.get("/news")
async def get_news(
    q: str = "",
    page: int = 1,
    page_size: Optional[int] = None,
    date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sort_by: str = "heat",
    category: Optional[str] = None,
    region: Optional[str] = None,
    source: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """
    输入:
    - `q`: 搜索关键词（支持标题包含与向量相似度加权）
    - `page`: 页码
    - `date`: 快捷时间范围（24h/3d/7d/week/month/year/all 或 YYYY-MM-DD）；关键词搜索未传时默认 all
    - `start_date`/`end_date`: 自定义起止日期（YYYY-MM-DD）
    - `sort_by`: 排序方式（heat/date）
    - `category`/`region`/`source`: 筛选条件
    - `db`: 数据库会话（依赖注入）

    输出:
    - 新闻列表与页码信息

    作用:
    - 提供新闻列表查询接口，支持筛选、排序与语义检索
    """

    has_query = bool((q or "").strip())
    effective_date = date or ("all" if has_query else "24h")
    page_size = page_size or (10 if has_query else 20)
    page_size = max(1, min(page_size, 50))
    max_page = 500 if effective_date == "all" else 1000
    page = max(1, min(page, max_page))
    offset = (page - 1) * page_size

    stmt = build_news_query_filters(
        select(News),
        date=effective_date,
        start_date=start_date,
        end_date=end_date,
        category=category,
        region=region,
        source=source,
    )

    if has_query:
        cache_key = _news_search_cache_key(
            q=q or "",
            page=page,
            page_size=page_size,
            date=effective_date,
            start_date=start_date,
            end_date=end_date,
            sort_by=sort_by,
            category=category,
            region=region,
            source=source,
        )
        cached = _NEWS_SEARCH_CACHE.get(cache_key)
        if cached is not None:
            return {**cached, "cached": True}

        first_pages = page <= 3
        search_result = await semantic_news_search(
            db,
            stmt,
            q,
            offset=offset,
            limit=page_size,
            candidate_limit=1200 if first_pages else 2000,
            min_score=0.2,
            log_prefix="/api/news",
            max_core_terms=6 if first_pages else 10,
            per_term_candidate_limit=90 if first_pages else None,
            min_text_candidate_limit=80,
        )
        data = [serialize_news_item(n) for _, n in search_result.items]
        logger.info(
            f"/api/news 搜索完成: q={q}, matched={search_result.total}, "
            f"embedding={search_result.used_embedding}, elapsed={search_result.elapsed_ms:.1f}ms"
        )
        payload = {"data": data, "page": page}
        _NEWS_SEARCH_CACHE.set(cache_key, payload)
        return payload

    if sort_by == "heat":
        stmt = stmt.options(defer(News.content), defer(News.embedding)).order_by(
            desc(News.heat_score), desc(News.publish_date)
        )
    else:
        stmt = stmt.options(defer(News.content), defer(News.embedding)).order_by(desc(News.publish_date))

    result = await db.execute(stmt.offset(offset).limit(page_size))
    data = [serialize_news_item(n) for n in result.scalars().all()]
    return {"data": data, "page": page}


@router.get("/news/top")
async def get_top_news(
    limit: int = Query(10, ge=1, le=200),
    date: str = "24h",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sort_by: str = "heat",
    category: Optional[str] = None,
    region: Optional[str] = None,
    source: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """
    输入:
    - `limit`: 返回条数上限
    - `date`: 快捷时间范围（24h/3d/7d/week/month/year/all 或 YYYY-MM-DD）
    - `start_date`/`end_date`: 自定义起止日期（YYYY-MM-DD）
    - `sort_by`: 排序方式（heat/date）
    - `category`/`region`/`source`: 筛选条件
    - `db`: 数据库会话（依赖注入）

    输出:
    - TopN 新闻列表

    作用:
    - 获取指定时间范围内热度最高的新闻 TopN
    """

    stmt = build_news_query_filters(
        select(News).options(defer(News.content), defer(News.embedding)),
        date=date,
        start_date=start_date,
        end_date=end_date,
        category=category,
        region=region,
        source=source,
    )

    if sort_by == "date":
        stmt = stmt.order_by(desc(News.publish_date))
    else:
        stmt = stmt.order_by(desc(News.heat_score), desc(News.publish_date))

    result = await db.execute(stmt.limit(limit))
    data = [serialize_news_item(n) for n in result.scalars().all()]
    return {"data": data, "limit": limit}


@router.get("/news/{news_id}")
async def get_news_detail(news_id: int, db: AsyncSession = Depends(get_db)):
    """
    输入:
    - `news_id`: 新闻 ID
    - `db`: 数据库会话

    输出:
    - 新闻详情、关联报道、相似新闻、相关专题和内容状态

    作用:
    - 为首页新闻详情弹层提供可复核的完整上下文。
    """

    news = await db.get(
        News,
        news_id,
        options=[defer(News.content), defer(News.embedding)],
    )
    if not news:
        raise HTTPException(status_code=404, detail="新闻不存在")

    related_sources = [_normalize_source_item(s) for s in (news.sources or []) if isinstance(s, dict)]
    if not any(s.get("url") == news.url for s in related_sources):
        related_sources.insert(
            0,
            {
                "id": news.id,
                "name": news.source or "主报道",
                "title": news.title or "",
                "url": news.url or "",
            },
        )

    return {
        "news": {
            **serialize_news_item(news),
            "is_ai_summary": bool(news.is_ai_summary),
            "crawled_at": news.crawled_at.isoformat() if news.crawled_at else None,
            "keywords": news.keywords or [],
            "entities": news.entities or [],
        },
        "related_sources": related_sources,
        "similar_news": [],
        "similar_news_deferred": True,
        "topics": [],
        "content_status": {
            "has_summary": bool(news.summary),
            "related_source_count": len(related_sources),
        },
    }


@router.get("/news/{news_id}/similar")
async def get_similar_news(news_id: int, db: AsyncSession = Depends(get_db)):
    """
    输入:
    - `news_id`: 当前新闻 ID
    - `db`: 数据库会话

    输出:
    - 与当前新闻可能属于同一事件链的相似报道列表

    作用:
    - 复用首页搜索的召回和排序逻辑，并使用当前新闻向量提升相似报道查询速度与精度。
    """

    news = await db.get(
        News,
        news_id,
        options=[defer(News.content), defer(News.embedding)],
    )
    if not news:
        raise HTTPException(status_code=404, detail="新闻不存在")

    cache_key = (news_id, 10)
    cached = _SIMILAR_NEWS_CACHE.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    search_result = await find_similar_news(db, news, limit=10)

    similar_items = []
    for score, item in search_result.items:
        payload = serialize_news_item(item)
        payload["similarity_score"] = round(float(score), 4)
        similar_items.append(payload)

    payload = {"data": similar_items}
    _SIMILAR_NEWS_CACHE.set(cache_key, payload)
    return payload


@router.post("/generate_summary/{news_id}")
async def api_generate_summary(news_id: int, request: Request):
    """
    输入:
    - `news_id`: 新闻 ID
    - `request`: 请求对象（用于鉴权与限流）

    输出:
    - 生成的摘要文本

    作用:
    - 以短事务读出新闻后释放 DB 连接，再执行正文补抓与 AI 摘要生成，最后短事务写回，
      避免跨网络/Playwright 长占数据库连接；访客受速率限制且仅可为尚无 AI 摘要的新闻生成。
    """

    enforce_rate_limit(request, scope="generate_summary", limit=10, window_seconds=300)
    is_admin = is_admin_request(request)

    # 1. 短事务读取基础数据
    async with AsyncSessionLocal() as read_db:
        news = await read_db.get(News, news_id)
        if not news:
            raise HTTPException(status_code=404, detail="新闻不存在")
        if news.is_ai_summary and (news.summary or "").strip() and not is_admin:
            return {"summary": news.summary, "cached": True}

        news_title = news.title or ""
        news_url = news.url or ""
        original_summary = (news.summary or "").strip()
        main_content = (news.content or "").strip()
        news_sources = list(news.sources or [])

    # 2. 脱离数据库会话执行抓取与 AI 调用
    full_content = ""
    fetched_main_content = ""
    summary_material = get_existing_summary_material(original_summary)
    if not main_content and not summary_material and news_url:
        fetched_main_content = await crawler_service.crawl_content(news_url, enforce_public_url=True) or ""
        main_content = fetched_main_content

    main_input = build_summary_generation_input(
        content=main_content,
        original_summary=original_summary,
    )
    if not main_input:
        return {"summary": "抓取失败，内容过短"}

    full_content += f"【主报道】{news_title}\n{main_input}\n\n"

    if len(news_sources) > 1:
        for src in news_sources[:6]:
            src_url = (src or {}).get("url") or ""
            if not src_url or src_url == news_url:
                continue
            sub_content = await crawler_service.crawl_content(src_url, enforce_public_url=True)
            if sub_content:
                full_content += f"【关联报道: {src.get('name')}】\n{sub_content}\n\n"
                if len(full_content) > 100000:
                    full_content = full_content[:100000] + "\n...(截断)..."
                    break

    summary = await ai_service.generate_summary(news_title, full_content)
    if not summary or summary.startswith("AI 服务暂时不可用"):
        raise HTTPException(status_code=503, detail="AI 摘要服务暂时不可用，请稍后重试")

    new_embedding = None
    try:
        txt_to_embed = f"{news_title} {summary}".strip()
        embs = await ai_service.get_embeddings([txt_to_embed])
        if embs and embs[0]:
            new_embedding = embs[0]
    except Exception:
        pass

    # 3. 短事务回写结果
    async with AsyncSessionLocal() as write_db:
        news_row = await write_db.get(News, news_id)
        if not news_row:
            raise HTTPException(status_code=404, detail="新闻不存在")
        if fetched_main_content:
            news_row.content = fetched_main_content
        news_row.summary = summary
        news_row.is_ai_summary = True
        await refine_news_title_if_needed(news_row, summary=summary, content=full_content, ai=ai_service)
        if new_embedding is not None:
            news_row.embedding = new_embedding
        write_db.add(news_row)
        await write_db.commit()

    _SIMILAR_NEWS_CACHE.delete((news_id, 10))
    _NEWS_SEARCH_CACHE.clear()
    return {"summary": summary}


@router.get("/news_image")
async def generate_news_image(date: str, db: AsyncSession = Depends(get_db)):
    """
    输入:
    - `date`: 时间范围（24h/3d/7d/week/month/year/all 或 YYYY-MM-DD）
    - `db`: 数据库会话（依赖注入）

    输出:
    - PNG 图片二进制流

    作用:
    - 生成 Top 热点新闻海报图片，便于分享与外部展示
    """

    try:
        now = datetime.now()
        title_suffix = ""
        start = None
        end = None

        if date == "24h":
            start = now - timedelta(hours=24)
            end = now
            title_suffix = "24小时热点"
        elif date == "3d":
            start = now - timedelta(days=3)
            end = now
            title_suffix = "3天内热点"
        elif date == "7d":
            start = now - timedelta(days=7)
            end = now
            title_suffix = "7天内热点"
        elif date == "week":
            start = now - timedelta(days=now.weekday())
            start = datetime.combine(start.date(), time.min)
            end = now
            title_suffix = "本周热点"
        elif date == "month":
            start = now.replace(day=1)
            start = datetime.combine(start.date(), time.min)
            end = now
            title_suffix = "本月热点"
        elif date == "year":
            start = now.replace(month=1, day=1)
            start = datetime.combine(start.date(), time.min)
            end = now
            title_suffix = "今年热点"
        elif date == "all":
            start = datetime.min
            end = now
            title_suffix = "历史热点"
        else:
            target_date = datetime.strptime(date, "%Y-%m-%d").date()
            start = datetime.combine(target_date, time.min)
            end = datetime.combine(target_date, time.max)
            title_suffix = f"{date} 热点速览"
    except ValueError as e:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD or 24h/3d/7d/week/month/year/all") from e

    stmt = (
        select(News)
        .options(defer(News.content), defer(News.embedding))
        .where(News.publish_date >= start, News.publish_date <= end)
        .order_by(desc(News.heat_score))
        .limit(20)
    )
    result = await db.execute(stmt)
    news_list = result.scalars().all()

    if not news_list:
        raise HTTPException(status_code=404, detail="No news found for this date")

    serialized_items = [
        {
            "title": (n.title or "").replace("\n", "。").replace("\r", ""),
            "summary": (n.summary or "暂无摘要").replace("\n", "。").replace("\r", ""),
            "pub_time": n.publish_date.strftime("%m-%d %H:%M") if n.publish_date else "--",
            "related_count": len(n.sources) if isinstance(n.sources, list) else 1,
            "heat": float(n.heat_score or 0.0),
        }
        for n in news_list
    ]

    def _render_poster_sync() -> bytes:
        try:
            font_path = "simhei.ttf" if os.name == "nt" else "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
            if not os.path.exists(font_path) and os.name != "nt":
                for p in ("./font.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
                    if os.path.exists(p):
                        font_path = p
                        break
            if os.path.exists("font.ttf"):
                font_path = "font.ttf"

            title_font = ImageFont.truetype(font_path, 40)
            news_title_font = ImageFont.truetype(font_path, 30)
            summary_font = ImageFont.truetype(font_path, 24)
            meta_font = ImageFont.truetype(font_path, 20)
        except Exception:
            title_font = ImageFont.load_default()
            news_title_font = ImageFont.load_default()
            summary_font = ImageFont.load_default()
            meta_font = ImageFont.load_default()

        width = 900
        padding = 50
        header_height = 140

        def _measure_char(ch: str, font: ImageFont.ImageFont) -> float:
            if hasattr(font, "getlength"):
                return float(font.getlength(ch))
            bbox = font.getbbox(ch)
            return float(bbox[2] - bbox[0])

        def wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
            lines: list[str] = []
            if not text:
                return lines
            current_line: list[str] = []
            current_w = 0.0
            for char in text:
                cw = _measure_char(char, font)
                if current_line and current_w + cw > max_width:
                    lines.append("".join(current_line))
                    current_line = [char]
                    current_w = cw
                else:
                    current_line.append(char)
                    current_w += cw
            if current_line:
                lines.append("".join(current_line))
            return lines

        layout_items = []
        total_height = header_height + 20
        content_width = width - padding * 2 - 40

        for item in serialized_items:
            title_lines = wrap_text(item["title"], news_title_font, content_width)
            summary_lines = wrap_text(item["summary"], summary_font, content_width)
            item_h = 30 + len(title_lines) * 40 + 20 + len(summary_lines) * 32 + 60
            layout_items.append({"item": item, "title_lines": title_lines, "summary_lines": summary_lines, "height": item_h})
            total_height += item_h + 20

        image = Image.new("RGB", (width, total_height), color="#f3f4f6")
        draw = ImageDraw.Draw(image)
        draw.rectangle([(0, 0), (width, header_height)], fill="#ffffff")
        draw.text((padding, 50), f"TrendSonar - {title_suffix}", font=title_font, fill="#1f2937")

        y = header_height + 20
        for block in layout_items:
            info = block["item"]
            card_h = block["height"]
            draw.rectangle([(padding, y), (width - padding, y + card_h)], fill="#ffffff", outline="#e5e7eb", width=1)

            ty = y + 30
            for line in block["title_lines"]:
                draw.text((padding + 20, ty), line, font=news_title_font, fill="#111827")
                ty += 40

            sy = ty + 10
            for line in block["summary_lines"]:
                draw.text((padding + 20, sy), line, font=summary_font, fill="#4b5563")
                sy += 32

            meta_y = y + card_h - 40
            meta_text = f"时间: {info['pub_time']}   |   热度: {info['heat']:.1f}   |   相关报道: {info['related_count']}"
            draw.text((padding + 20, meta_y), meta_text, font=meta_font, fill="#ef4444")
            y += card_h + 20

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    img_bytes = await asyncio.to_thread(_render_poster_sync)
    return Response(content=img_bytes, media_type="image/png")
