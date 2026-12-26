"""
本文件用于从原始 HTML 高精度抽取新闻正文，并对 AI 列表提取输入做 DOM 瘦身。
主要函数/类:
- `ExtractedArticle`: 正文抽取结果（含抽取方式与清洗后正文）
- `is_blocked_or_interstitial_content`: 识别反爬挑战页、登录墙与软 404
- `extract_article_content`: 按 JSON-LD/SSR -> Trafilatura -> BS4 语义兜底顺序抽取正文并做质量校验
- `compact_html_for_ai_extraction`: 为 AI 兜底列表提取压缩 HTML，去除脚本样式与导航噪音
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import trafilatura
from bs4 import BeautifulSoup

from app.utils.tools import clean_html_tags

INTERSTITIAL_PATTERNS = (
    "checking your browser",
    "just a moment...",
    "enable javascript and cookies to continue",
    "attention required! | cloudflare",
    "access denied",
    "please verify you are a human",
    "人机验证",
    "请完成安全验证",
    "请先登录后查看",
    "登录后查看全文",
    "您访问的页面不存在",
    "抱歉，您访问的页面找不到了",
    "您当前请求存在异常",
    "暂时限制本次访问",
    "系统监测到您的网络环境存在异常",
    "访问过于频繁",
)

BLOCKED_URL_HINTS = ("/login", "/signin", "/captcha", "/verify", "passport.weibo.com", "/newlogin")

ARTICLE_SELECTORS = (
    "article",
    "main",
    "[role='main']",
    ".article",
    ".article-content",
    ".article_content",
    ".post-content",
    ".post_content",
    ".entry-content",
    ".content",
    ".main-content",
    ".news-content",
    ".rich_media_content",
    "#article",
    "#content",
)

CONTENT_DROP_SELECTORS = (
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "form",
    "input",
    "button",
    "nav",
    "header",
    "footer",
    "aside",
    "menu",
    ".nav",
    ".navbar",
    ".footer",
    ".header",
    ".sidebar",
    ".advertisement",
    ".ads",
    ".share",
    ".related",
    ".recommend",
    ".comment",
)

_SSR_BODY_KEYS = ("articleBody", "article_body", "articleContent", "contentText", "bodyText")
_JSON_LD_ARTICLE_TYPES = {
    "article",
    "newsarticle",
    "blogposting",
    "reportagenewsarticle",
    "analysisnewsarticle",
    "opinionnewsarticle",
}


@dataclass(frozen=True)
class ExtractedArticle:
    """正文抽取结构化结果，记录最终正文与命中的提取策略以便溯源与观测。"""

    text: str
    method: str


def is_blocked_or_interstitial_content(text: Optional[str], final_url: str = "") -> bool:
    """
    输入:
    - `text`: 待校验的正文文本
    - `final_url`: 最终落地页 URL

    输出:
    - True 表示命中登录墙、人机挑战或软 404；False 表示可放行

    作用:
    - 防止 Cloudflare 挑战页、验证码或登录提示文本被当作新闻正文入库。
    """
    lower_url = (final_url or "").lower()
    if any(hint in lower_url for hint in BLOCKED_URL_HINTS):
        return True
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    lower_text = cleaned.lower()
    if len(cleaned) < 600 and any(pat in lower_text for pat in INTERSTITIAL_PATTERNS):
        return True
    return False


def normalize_article_text(
    text: Optional[str],
    *,
    max_length: int = 60000,
    min_length: int = 50,
) -> Optional[str]:
    """
    输入:
    - `text`: 原始抽取文本
    - `max_length`: 最大保留长度
    - `min_length`: 有效正文最小长度阈值

    输出:
    - 清洗并规范化标点空白后的正文；不足阈值时返回 None

    作用:
    - 统一去除残余 HTML 标签、修正中文标点多余空格并截断超长文本。
    """
    if not text:
        return None
    cleaned = clean_html_tags(str(text))
    cleaned = re.sub(r"(\S)\s+([，。！？；：、）】》])", r"\1\2", cleaned)
    cleaned = re.sub(r"([（【《])\s+(\S)", r"\1\2", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) < max(10, min_length):
        return None
    return cleaned[:max_length]


def _passes_quality_gate(text: str, final_url: str = "") -> bool:
    """
    输入:
    - `text`: 规范化后的候选正文
    - `final_url`: 页面最终 URL

    输出:
    - True 表示通过质量闸门

    作用:
    - 拦截反爬页、纯符号噪音或高度重复的导航/页脚串，避免脏正文污染摘要与向量聚类。
    """
    if is_blocked_or_interstitial_content(text, final_url):
        return False

    # 有效语言字符（中文字或字母数字）占比过低时判定为乱码/装饰符号噪音
    meaningful = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text)
    if len(meaningful) / max(1, len(text)) < 0.35:
        return False

    # 检测大量重复短词（典型导航菜单或页脚循环）
    tokens = text.split()
    if len(tokens) >= 20:
        unique_ratio = len(set(tokens)) / len(tokens)
        if unique_ratio < 0.25:
            return False
    return True


def _iter_json_ld_nodes(payload: Any) -> Iterable[dict[str, Any]]:
    """递归遍历 JSON-LD 对象与 `@graph` 列表，产出全部字典节点。"""
    if isinstance(payload, dict):
        yield payload
        graph = payload.get("@graph")
        if graph:
            yield from _iter_json_ld_nodes(graph)
    elif isinstance(payload, list):
        for item in payload:
            yield from _iter_json_ld_nodes(item)


def _node_is_article_type(node: dict[str, Any]) -> bool:
    raw_type = node.get("@type")
    if isinstance(raw_type, str):
        return raw_type.strip().lower() in _JSON_LD_ARTICLE_TYPES
    if isinstance(raw_type, list):
        return any(str(t).strip().lower() in _JSON_LD_ARTICLE_TYPES for t in raw_type)
    return False


def _find_ssr_body_candidates(obj: Any, out: list[str], depth: int = 0) -> None:
    """在 Next.js/SSR JSON 对象中有限深度查找高置信正文键，避免遍历过深影响性能。"""
    if depth > 7 or len(out) >= 5:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in _SSR_BODY_KEYS and isinstance(value, str) and len(value.strip()) >= 80:
                out.append(value)
            elif isinstance(value, (dict, list)):
                _find_ssr_body_candidates(value, out, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:20]:
            if isinstance(item, (dict, list)):
                _find_ssr_body_candidates(item, out, depth + 1)


def extract_structured_article(html: str, *, min_length: int = 50, final_url: str = "") -> Optional[ExtractedArticle]:
    """
    输入:
    - `html`: 页面原始 HTML
    - `min_length`: 有效正文最小长度
    - `final_url`: 最终页面 URL

    输出:
    - 命中的 `ExtractedArticle`（method 为 `json_ld` 或 `ssr_json`），未命中返回 None

    作用:
    - 优先读取页面内嵌结构化数据（JSON-LD `articleBody` 与 Next.js SSR JSON），实现零噪音高精度提取。
    """
    if not html or ("ld+json" not in html.lower() and "__next_data__" not in html.lower()):
        return None

    soup = BeautifulSoup(html, "lxml")

    # 1. JSON-LD NewsArticle / Article 的 articleBody
    best_json_ld = ""
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw or len(raw) > 512 * 1024:
            continue
        try:
            parsed = json.loads(raw)
        except Exception:
            continue
        for node in _iter_json_ld_nodes(parsed):
            if not _node_is_article_type(node):
                continue
            body = node.get("articleBody")
            if isinstance(body, str) and len(body) > len(best_json_ld):
                best_json_ld = body

    if best_json_ld:
        normalized = normalize_article_text(best_json_ld, min_length=min_length)
        if normalized and _passes_quality_gate(normalized, final_url):
            return ExtractedArticle(text=normalized, method="json_ld")

    # 2. Next.js SSR 内嵌 JSON（#__NEXT_DATA__）
    next_script = soup.find("script", id="__NEXT_DATA__")
    if next_script is not None:
        raw_next = (next_script.string or next_script.get_text() or "").strip()
        if raw_next and len(raw_next) <= 1024 * 1024:
            try:
                parsed_next = json.loads(raw_next)
                candidates: list[str] = []
                _find_ssr_body_candidates(parsed_next, candidates)
                if candidates:
                    best_ssr = max(candidates, key=len)
                    normalized = normalize_article_text(best_ssr, min_length=min_length)
                    if normalized and _passes_quality_gate(normalized, final_url):
                        return ExtractedArticle(text=normalized, method="ssr_json")
            except Exception:
                pass

    return None


def extract_with_trafilatura(
    html: str,
    *,
    url: str = "",
    min_length: int = 50,
) -> Optional[ExtractedArticle]:
    """
    输入:
    - `html`: 页面 HTML 字符串
    - `url`: 页面 URL（用于辅助去噪与相对信息判断）
    - `min_length`: 最小正文长度

    输出:
    - 命中的 `ExtractedArticle(method="trafilatura")`，失败返回 None

    作用:
    - 使用 Trafilatura 基于文本密度与 DOM 剪枝抽取中英文新闻正文，自动过滤侧边栏、推荐与评论区。
    """
    if not html:
        return None
    try:
        extracted = trafilatura.extract(
            html,
            url=url or None,
            include_comments=False,
            include_tables=True,
            include_images=False,
            include_links=False,
            deduplicate=True,
        )
    except Exception:
        return None

    normalized = normalize_article_text(extracted, min_length=min_length)
    if normalized and _passes_quality_gate(normalized, url):
        return ExtractedArticle(text=normalized, method="trafilatura")
    return None


def extract_with_bs4_fallback(
    html: str,
    *,
    url: str = "",
    min_length: int = 50,
) -> Optional[ExtractedArticle]:
    """
    输入:
    - `html`: 页面 HTML 字符串
    - `url`: 页面 URL
    - `min_length`: 最小正文长度

    输出:
    - 命中的 `ExtractedArticle(method="bs4_fallback")`，失败返回 None

    作用:
    - 仅在 JSON-LD 与 Trafilatura 均未提取出内容时作为轻量语义兜底，适配极简或非标准 HTML 页面。
    """
    if not html:
        return None
    soup = BeautifulSoup(html, "lxml")
    for selector in CONTENT_DROP_SELECTORS:
        for tag in soup.select(selector):
            tag.decompose()

    candidates: list[tuple[int, str]] = []
    seen: set[int] = set()
    for selector in ARTICLE_SELECTORS:
        for node in soup.select(selector):
            node_id = id(node)
            if node_id in seen:
                continue
            seen.add(node_id)
            text = node.get_text(separator="\n", strip=True)
            text_len = len(clean_html_tags(text))
            if text_len >= min_length:
                candidates.append((text_len, text))

    if not candidates and soup.body:
        text = soup.body.get_text(separator="\n", strip=True)
        text_len = len(clean_html_tags(text))
        if text_len >= min_length:
            candidates.append((text_len, text))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    normalized = normalize_article_text(candidates[0][1], min_length=min_length)
    if normalized and _passes_quality_gate(normalized, url):
        return ExtractedArticle(text=normalized, method="bs4_fallback")
    return None


def extract_article_content(
    html: str,
    *,
    url: str = "",
    min_length: int = 50,
) -> Optional[ExtractedArticle]:
    """
    输入:
    - `html`: 页面原始 HTML
    - `url`: 页面最终 URL
    - `min_length`: 最小有效正文长度

    输出:
    - `ExtractedArticle` 或 None

    作用:
    - 统一编排「JSON-LD/SSR -> Trafilatura -> BS4 语义兜底」三级抽取管线并执行质量闸门。
    """
    if not html or not html.strip():
        return None

    structured = extract_structured_article(html, min_length=min_length, final_url=url)
    if structured is not None:
        return structured

    trafilatura_res = extract_with_trafilatura(html, url=url, min_length=min_length)
    if trafilatura_res is not None:
        return trafilatura_res

    return extract_with_bs4_fallback(html, url=url, min_length=min_length)


def compact_html_for_ai_extraction(html: str, *, max_chars: int = 12000) -> str:
    """
    输入:
    - `html`: 常规解析失败的新闻列表页原始 HTML
    - `max_chars`: 返回给 LLM 的最大字符数

    输出:
    - 剥离脚本/样式/导航噪音后的紧凑链接与文本摘要

    作用:
    - 避免把 `<head>`、JS/CSS 代码直接塞给 LLM，显著降低 Token 消耗并提升新闻列表提取准确率。
    """
    if not html:
        return ""
    try:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "svg", "canvas", "iframe", "head", "nav", "footer"]):
            tag.decompose()

        lines: list[str] = []
        seen_links: set[tuple[str, str]] = set()
        for anchor in soup.find_all("a", href=True):
            href = str(anchor.get("href") or "").strip()
            title = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
            if not title or len(title) < 6 or not href or href.startswith(("javascript:", "#", "mailto:")):
                continue
            key = (title, href)
            if key in seen_links:
                continue
            seen_links.add(key)
            lines.append(f"- [{title}]({href})")
            if sum(len(x) + 1 for x in lines) >= max_chars:
                break

        if len(lines) >= 3:
            return "\n".join(lines)[:max_chars]

        plain = re.sub(r"\s+", " ", soup.get_text("\n", strip=True)).strip()
        return plain[:max_chars] if plain else html[:max_chars]
    except Exception:
        return html[:max_chars]
