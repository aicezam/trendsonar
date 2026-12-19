"""
本文件用于统一构建深度舆情报告（全局/关键词）的样本格式化与 AI 提示词，
确保统计摘要、时间范围、筛选条件与图表口径完全一致，并消除 `report_service.py` 中的三份重复实现。
主要函数:
- `build_report_scope_label`: 生成筛选范围说明
- `build_report_stats_summary`: 将数据库聚合统计转为结构化摘要文本，注入 Prompt 防幻觉
- `format_report_news_samples`: 优先取清洗后的 AI 摘要格式化新闻样本（去除无用链接节省 Token）
- `build_report_ai_prompts`: 返回 `(system_prompt, user_prompt)` 元组
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.core.prompts import prompt_manager
from app.utils.tools import clean_html_tags


def compact_report_text(text: Any, max_len: int = 240) -> str:
    """清洗 HTML 并压缩空白后截断，避免原始正文废话占用上下文。"""
    cleaned = clean_html_tags(str(text or "")).replace("\r", " ").replace("\n", " ").strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "…"
    return cleaned


def build_report_scope_label(
    *,
    keyword: str = "",
    category: Optional[str] = None,
    region: Optional[str] = None,
    source: Optional[str] = None,
) -> str:
    """构造人类可读的筛选条件说明。"""
    parts: List[str] = []
    if keyword:
        parts.append(f"关键词={keyword}")
    if category and category != "all":
        parts.append(f"领域={category}")
    if region and region != "all":
        parts.append(f"地区={region}")
    if source and source != "all":
        parts.append(f"来源={source}")
    return "；".join(parts) if parts else "全量样本"


def resolve_report_time_label(
    *,
    start_date: Optional[str],
    end_date: Optional[str],
    summary_time_range: Optional[str] = None,
    sample_dates: Optional[Iterable[Optional[datetime]]] = None,
) -> str:
    """
    输入:
    - `start_date`/`end_date`: 显式筛选日期
    - `summary_time_range`: 报告统计摘要中已算出的时间跨度
    - `sample_dates`: 实际入模样本的发布时间序列

    输出:
    - 与统计图表口径一致的时间范围标签（避免无日期参数时强行坍缩为单日）
    """

    if start_date and end_date:
        return f"{start_date} 至 {end_date}" if start_date != end_date else end_date
    if start_date:
        return f"{start_date} 至 {datetime.now().strftime('%Y-%m-%d')}"
    if end_date:
        return f"截至 {end_date}"
    if summary_time_range and str(summary_time_range).strip() not in {"", "-"}:
        return str(summary_time_range).strip()

    valid_dates = [dt for dt in (sample_dates or []) if isinstance(dt, datetime)]
    if valid_dates:
        min_s = min(valid_dates).strftime("%Y-%m-%d")
        max_s = max(valid_dates).strftime("%Y-%m-%d")
        return f"{min_s} 至 {max_s}" if min_s != max_s else max_s
    return datetime.now().strftime("%Y-%m-%d")


def build_report_stats_summary(report_data: Dict[str, Any], *, sample_count: int) -> str:
    """将报告聚合出的总量、情感占比、均分与 Top 来源整理成紧凑统计块，供 LLM 严格对齐图表数据。"""
    summary = report_data.get("summary") or {}
    charts = report_data.get("charts") or {}

    total = int(summary.get("total") or 0)
    avg_heat = float(summary.get("avg_heat") or 0.0)
    sentiment_idx = float(summary.get("sentiment_idx") or 50.0)
    risk_count = int(summary.get("risk_count") or 0)
    time_range = str(summary.get("time_range") or "-")

    dist_items = charts.get("sentiment_dist") or []
    dist_map = {str(item.get("name")): int(item.get("value") or 0) for item in dist_items if isinstance(item, dict)}
    pos_cnt = dist_map.get("正面", 0)
    neu_cnt = dist_map.get("中立", 0)
    neg_cnt = dist_map.get("负面", risk_count)
    denom = max(1, pos_cnt + neu_cnt + neg_cnt)

    top_sources = [
        f"{item.get('name')}({item.get('value')})"
        for item in (charts.get("source") or [])[:6]
        if isinstance(item, dict) and item.get("name")
    ]
    source_line = "、".join(top_sources) if top_sources else "暂无"

    return (
        f"- 统计总新闻量：{total} 条（入模精选样本：{sample_count} 条）\n"
        f"- 覆盖时间范围：{time_range}\n"
        f"- 情感分布：正面 {pos_cnt} 条（{pos_cnt * 100 / denom:.1f}%）、"
        f"中立 {neu_cnt} 条（{neu_cnt * 100 / denom:.1f}%）、"
        f"负面 {neg_cnt} 条（{neg_cnt * 100 / denom:.1f}%），综合情感指数 {sentiment_idx:.1f}/100\n"
        f"- 平均热度：{avg_heat:.1f}，主要报道来源：{source_line}"
    )


def format_report_news_samples(rows: Iterable[Tuple[Any, ...]]) -> str:
    """
    输入:
    - `rows`: `(title, content, summary, heat, source, url, publish_date)` 序列

    输出:
    - 清洗紧凑后的新闻样本块

    作用:
    - 优先使用高质量 AI `summary`（回退清洗后的 `content`），移除 Prompt 不使用的冗余 URL 腾出上下文空间。
    """

    lines: List[str] = []
    for idx, row in enumerate(rows, start=1):
        title, content, summary, heat, src, _url, pub_dt = row
        # 优先使用高信息密度摘要，仅当摘要缺失时回退原始正文
        body_source = summary if (summary and str(summary).strip()) else content
        body_str = compact_report_text(body_source, 280)
        title_str = compact_report_text(title, 90)
        src_str = compact_report_text(src, 30)
        time_str = pub_dt.strftime("%Y-%m-%d %H:%M") if isinstance(pub_dt, datetime) else ""
        lines.append(
            f"{idx}. [热度:{float(heat or 0):.1f}] [{src_str}] {title_str}\n"
            f"   时间: {time_str}\n"
            f"   摘要: {body_str}"
        )
    return "\n\n".join(lines) if lines else "无可用新闻样本"


def build_report_ai_prompts(
    *,
    keyword: str,
    time_range_label: str,
    scope_str: str,
    stats_summary: str,
    news_lines: str,
    sample_count: int,
) -> Tuple[str, str]:
    """根据关键词或全局报告场景分别渲染 `(system_prompt, user_prompt)`。"""
    key = "report_keyword_analysis" if keyword else "report_global_analysis"
    system_prompt = prompt_manager.get_system_prompt(key)
    user_prompt = prompt_manager.get_user_prompt(
        key,
        keyword=keyword,
        time_range_label=time_range_label,
        scope_str=scope_str,
        stats_summary=stats_summary,
        news_lines=news_lines,
        sample_count=sample_count,
    )
    return system_prompt, user_prompt
