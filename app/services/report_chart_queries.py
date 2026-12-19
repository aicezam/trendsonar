"""
本文件用于承接报告页的图表聚合 SQL 查询（词云、来源、情感分布及 SQLite Python 回退），
将大数据聚合职责从 `report_service.py` 解耦，保持单文件精简与可维护性。
主要函数:
- `query_word_cloud_chart`: 关键词词云聚合查询（PG JSONB 加速 + SQLite 回退）
- `query_source_chart`: 报道来源 Top10 聚合查询
- `query_sentiment_chart`: 情感分布及正负面高频关键词聚合查询
"""

from __future__ import annotations

from collections import Counter
from time import monotonic
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import and_, case, cast, desc, func, literal, select, true
from sqlalchemy.dialects.postgresql import JSONB

from app.core.database import AsyncSessionLocal
from app.core.logger import logger
from app.models.news import News

_IGNORED_KEYWORDS = {"无内容", "无关键词", "分析失败", "null", "空", "none", ""}


async def _query_word_cloud_python(filters: List[Any]) -> Tuple[List[Dict[str, Any]], int]:
    async with AsyncSessionLocal() as db:
        stmt = select(News.keywords).select_from(News)
        if filters:
            stmt = stmt.where(and_(*filters))
        stmt = stmt.order_by(desc(News.heat_score)).limit(5000)
        keywords_values = (await db.execute(stmt)).scalars().all()

    all_keywords: List[str] = []
    for kws in keywords_values:
        if not kws or not isinstance(kws, list):
            continue
        all_keywords.extend(
            k.strip()
            for k in kws
            if k and isinstance(k, str) and k.strip() and k.strip().lower() not in _IGNORED_KEYWORDS
        )

    word_counts = Counter(all_keywords)
    return [{"name": k, "value": v} for k, v in word_counts.most_common(50)], len(keywords_values)


async def _query_sentiment_python(filters: List[Any]) -> Tuple[Dict[str, Any], int]:
    async with AsyncSessionLocal() as db:
        stmt = select(News.sentiment_label, News.keywords).select_from(News)
        if filters:
            stmt = stmt.where(and_(*filters))
        stmt = stmt.order_by(desc(News.heat_score)).limit(5000)
        rows = (await db.execute(stmt)).all()

    sentiment_counts = {"正面": 0, "中立": 0, "负面": 0}
    negative_keywords: List[str] = []
    positive_keywords: List[str] = []
    for label, kws in rows:
        label_str = label if label in sentiment_counts else "中立"
        sentiment_counts[label_str] += 1
        if label_str in {"正面", "负面"} and kws and isinstance(kws, list):
            valid_kws = [
                k.strip()
                for k in kws
                if k and isinstance(k, str) and k.strip() and k.strip().lower() not in _IGNORED_KEYWORDS
            ]
            if label_str == "负面":
                negative_keywords.extend(valid_kws)
            else:
                positive_keywords.extend(valid_kws)

    sentiment_dist = [
        {"name": "正面", "value": sentiment_counts["正面"]},
        {"name": "中立", "value": sentiment_counts["中立"]},
        {"name": "负面", "value": sentiment_counts["负面"]},
    ]
    return {
        "sentiment_dist": sentiment_dist,
        "neg_keywords": [k for k, _ in Counter(negative_keywords).most_common(10)],
        "pos_keywords": [k for k, _ in Counter(positive_keywords).most_common(10)],
    }, len(rows)


async def query_word_cloud_chart(
    filters: List[Any],
    *,
    is_postgresql: bool,
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """查询词云 Top50 关键词分布。"""
    t0 = monotonic()
    if not is_postgresql:
        data, row_count = await _query_word_cloud_python(filters)
        if monotonic() - t0 > 0.5:
            logger.info(f"图表数据(词云)慢查询: {monotonic() - t0:.2f}s | 行数={row_count} | 分类={category or ''}")
        return data

    try:
        jsonb_keywords = case(
            (func.jsonb_typeof(cast(News.keywords, JSONB)) == "array", cast(News.keywords, JSONB)),
            else_=cast(literal("[]"), JSONB),
        )
        kw = func.jsonb_array_elements_text(jsonb_keywords).table_valued("value").alias("kw")

        async with AsyncSessionLocal() as db:
            stmt = select(kw.c.value.label("name"), func.count().label("value")).select_from(News).join(kw, true())
            if filters:
                stmt = stmt.where(and_(*filters))
            stmt = stmt.where(func.length(func.trim(kw.c.value)) > 0)
            stmt = stmt.where(func.lower(func.trim(kw.c.value)).notin_(list(_IGNORED_KEYWORDS)))
            stmt = stmt.group_by(kw.c.value).order_by(desc("value")).limit(50)
            rows = (await db.execute(stmt)).all()
        return [{"name": str(name), "value": int(value)} for name, value in rows]
    except Exception:
        data, _ = await _query_word_cloud_python(filters)
        return data


async def query_source_chart(
    filters: List[Any],
    *,
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """查询新闻来源 Top10 分布。"""
    t0 = monotonic()
    async with AsyncSessionLocal() as db:
        stmt = select(News.source.label("name"), func.count().label("value")).select_from(News)
        if filters:
            stmt = stmt.where(and_(*filters))
        stmt = stmt.where(func.length(func.trim(News.source)) > 0)
        stmt = stmt.group_by(News.source).order_by(desc("value")).limit(10)
        rows = (await db.execute(stmt)).all()
    if monotonic() - t0 > 0.5:
        logger.info(f"图表数据(来源)慢查询: {monotonic() - t0:.2f}s | 分类={category or ''} | 范围={start_date or ''}~{end_date or ''}")
    return [{"name": str(name), "value": int(value)} for name, value in rows]


async def query_sentiment_chart(
    filters: List[Any],
    *,
    is_postgresql: bool,
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """查询情感分布与正负面高频关键词 Top10。"""
    if not is_postgresql:
        data, _ = await _query_sentiment_python(filters)
        return data

    label_expr = case(
        (News.sentiment_label.in_(["正面", "中立", "负面"]), News.sentiment_label),
        else_=literal("中立"),
    ).label("name")

    try:
        jsonb_keywords = case(
            (func.jsonb_typeof(cast(News.keywords, JSONB)) == "array", cast(News.keywords, JSONB)),
            else_=cast(literal("[]"), JSONB),
        )
        kw = func.jsonb_array_elements_text(jsonb_keywords).table_valued("value").alias("kw")

        async with AsyncSessionLocal() as db:
            stmt_dist = select(label_expr, func.count().label("value")).select_from(News)
            if filters:
                stmt_dist = stmt_dist.where(and_(*filters))
            dist_rows = (await db.execute(stmt_dist.group_by(label_expr))).all()

            def _kw_stmt(sentiment_label: str):
                s = select(kw.c.value.label("name"), func.count().label("value")).select_from(News).join(kw, true())
                if filters:
                    s = s.where(and_(*filters))
                return (
                    s.where(News.sentiment_label == sentiment_label)
                    .where(func.length(func.trim(kw.c.value)) > 0)
                    .where(func.lower(func.trim(kw.c.value)).notin_(list(_IGNORED_KEYWORDS)))
                    .group_by(kw.c.value)
                    .order_by(desc("value"))
                    .limit(10)
                )

            neg_rows = (await db.execute(_kw_stmt("负面"))).all()
            pos_rows = (await db.execute(_kw_stmt("正面"))).all()

        dist_map = {str(name): int(value) for name, value in dist_rows}
        return {
            "sentiment_dist": [
                {"name": "正面", "value": int(dist_map.get("正面", 0))},
                {"name": "中立", "value": int(dist_map.get("中立", 0))},
                {"name": "负面", "value": int(dist_map.get("负面", 0))},
            ],
            "neg_keywords": [str(name) for name, _ in neg_rows],
            "pos_keywords": [str(name) for name, _ in pos_rows],
        }
    except Exception:
        data, _ = await _query_sentiment_python(filters)
        return data
