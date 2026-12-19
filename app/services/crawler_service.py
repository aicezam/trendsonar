"""
本文件用于实现全网抓取与解析逻辑，包括 RSS/HTML 解析、内容抓取与入库等流程。
主要类/对象:
- `CrawlerService`: 抓取服务实现
- `crawler_service`: 全局服务单例
"""

import asyncio
import email.utils
import inspect
import json
import logging
import contextlib
import io
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import aiohttp
from bs4 import BeautifulSoup
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.core.config import BASE_DIR, get_settings
from app.core.database import AsyncSessionLocal
from app.core.exceptions import AIConfigurationError, AIServiceUnavailableError
from app.core.logger import setup_logger
from app.models.news import News
from app.services.admin_service import save_config_yaml_text
from app.services.ai_service import ai_service
from app.services.concurrency_service import concurrency_service
from app.services.source_health_service import source_health_service
from app.utils.agent_web import ensure_public_web_url, read_limited_bytes, validate_http_url
from app.utils.json_news_payload import (
    ensure_unique_json_item_links,
    extract_json_news_items,
    normalize_json_news_item,
    parse_json_datetime,
)
from app.utils.tools import clean_html_tags

settings = get_settings()
logger = setup_logger("CrawlerService")

MAX_SOURCE_FEED_BYTES = 5 * 1024 * 1024
MAX_WEIBO_HTML_BYTES = 2 * 1024 * 1024
TRACKING_QUERY_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "spm", "spm_id_from", "from", "from_source", "share_token", "vd_source",
    "fbclid", "gclid", "mc_cid", "mc_eid",
}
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
)
BLOCKED_URL_HINTS = ("/login", "/signin", "/captcha", "/verify", "passport.weibo.com", "/newlogin")

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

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

CRAWL4AI_EXCLUDED_TAGS = [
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
]

MAX_LIGHT_HTML_BYTES = 2 * 1024 * 1024
MIN_CONTENT_LENGTH = 50


class CrawlerService:
    """
    输入:
    - `news_sources.json` 中的新闻源配置

    输出:
    - 抓取到的新闻元信息列表，并入库为 `News` 记录

    作用:
    - 负责从 RSS/API/网页等来源抓取新闻，并将结果写入数据库
    """

    def __init__(self) -> None:
        """初始化新闻源配置文件名与共享 HTTP 会话句柄。"""

        self.sources_file = "news_sources.json"
        self._http_session: Optional[aiohttp.ClientSession] = None

    async def _get_http_session(self) -> aiohttp.ClientSession:
        """复用带连接池与单域名并发上限的共享 aiohttp 会话，减少 TLS 握手与 socket 消耗。"""
        if self._http_session is None or self._http_session.closed:
            connector = aiohttp.TCPConnector(limit=50, limit_per_host=4, ttl_dns_cache=300)
            self._http_session = aiohttp.ClientSession(connector=connector, headers=self._default_headers())
        return self._http_session

    async def close_http_session(self) -> None:
        """应用退出时优雅关闭共享 HTTP 会话。"""
        if self._http_session is not None and not self._http_session.closed:
            await self._http_session.close()
        self._http_session = None

    def _default_headers(self, **overrides: str) -> Dict[str, str]:
        headers = dict(DEFAULT_HEADERS)
        headers.update({k: v for k, v in overrides.items() if v is not None})
        return headers

    def feed_fetch_headers(self, **overrides: str) -> Dict[str, str]:
        """
        输入:
        - `overrides`: 可选覆盖请求头键值对

        输出:
        - 面向 RSS/Atom/JSON 订阅源的标准请求头字典

        作用:
        - 使用诚实的订阅客户端 UA 与 XML/JSON Accept 头，避免伪装 Chrome UA 却无浏览器 TLS 指纹时被 Akamai/Cloudflare WAF 误拦（如 403/假 404）。
        """
        current = get_settings()
        ua = f"{current.APP_NAME}/{current.VERSION} (+https://github.com/aicezam/trendsonar)"
        headers = {
            "User-Agent": ua,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, application/json, text/xml;q=0.9, */*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        headers.update({k: v for k, v in overrides.items() if v is not None})
        return headers

    def _alternate_feed_headers(self, session: aiohttp.ClientSession) -> Dict[str, str]:
        """根据当前会话 UA 选择相反策略（RSS UA <-> 浏览器 UA）用于 403/404/406 单次回退重试。"""
        session_headers = getattr(session, "headers", None) or {}
        current_ua = str(session_headers.get("User-Agent") or "")
        if "Mozilla/5.0" in current_ua:
            return self.feed_fetch_headers()
        return self._default_headers()

    def _decode_response_body(self, body: bytes, content_type: str = "") -> str:
        """优先严格 UTF-8 解码，忽略误导性 iso-8859-1，再识别 HTML/XML 编码声明与 GB18030。"""
        encodings: List[str] = []
        charset_match = re.search(r"charset=[\"']?([\w.-]+)", content_type or "", flags=re.I)
        if charset_match:
            declared = charset_match.group(1).strip().lower()
            if declared not in {"iso-8859-1", "latin-1", "latin1"}:
                encodings.append(declared)

        head_ascii = body[:2048].decode("ascii", errors="ignore")
        meta_match = re.search(r"(?:charset|encoding)\s*=\s*[\"']?([\w.-]+)", head_ascii, flags=re.I)
        if meta_match:
            meta_enc = meta_match.group(1).strip().lower()
            if meta_enc not in {"iso-8859-1", "latin-1", "latin1"} and meta_enc not in encodings:
                encodings.append(meta_enc)

        for fallback in ("utf-8", "gb18030"):
            if fallback not in encodings:
                encodings.append(fallback)

        for encoding in encodings:
            try:
                return body.decode(encoding)
            except (LookupError, UnicodeDecodeError):
                continue
        return body.decode("utf-8", errors="replace")

    def _normalize_news_url(self, raw_url: Optional[str], base_url: str = "") -> Optional[str]:
        """规范化新闻 URL：补全相对路径、校验 http/https、主机名小写并移除常见追踪参数。"""
        text = str(raw_url or "").strip()
        if not text:
            return None
        if base_url and not text.lower().startswith(("http://", "https://")):
            text = urljoin(base_url, text)
        try:
            clean = validate_http_url(text)
        except ValueError:
            return None

        parsed = urlparse(clean)
        filtered_query = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_PARAMS
        ]
        fragment = parsed.fragment if parsed.fragment.startswith("ts-news=") else ""
        netloc = parsed.netloc.lower()
        return urlunparse((
            parsed.scheme.lower(),
            netloc,
            parsed.path or "/",
            parsed.params,
            urlencode(filtered_query, doseq=True),
            fragment,
        ))

    def _is_blocked_or_interstitial_content(self, text: Optional[str], final_url: str = "") -> bool:
        """检测 Cloudflare 挑战页、验证码、登录墙或软 404，防止垃圾拦截文案当作正文入库。"""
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

    def _content_min_length(self) -> int:
        """
        输入:
        - 无

        输出:
        - 当前配置下可接受的正文最小长度

        作用:
        - 允许线上按站点特性调低动态页短文本的有效阈值，避免过早判空。
        """

        return max(10, int(getattr(settings, "CRAWLER_CONTENT_MIN_LENGTH", MIN_CONTENT_LENGTH) or MIN_CONTENT_LENGTH))

    def _source_fetch_timeout(self) -> aiohttp.ClientTimeout:
        """
        输入:
        - 无

        输出:
        - 新闻源列表请求超时配置

        作用:
        - 新闻源聚合接口和 RSSHub 可能响应较慢，使用统一配置避免固定 20 秒导致误判抓取失败。
        """

        timeout_seconds = max(20.0, float(getattr(settings, "CRAWLER_FETCH_TIMEOUT_SECONDS", 45.0) or 45.0))
        return aiohttp.ClientTimeout(total=timeout_seconds)

    def _normalize_content_text(
        self,
        text: str,
        max_length: int = 60000,
        min_length: Optional[int] = None,
    ) -> Optional[str]:
        if min_length is None:
            min_length = self._content_min_length()
        cleaned = clean_html_tags(text)
        cleaned = re.sub(r"(\S)\s+([，。！？；：、）】》])", r"\1\2", cleaned)
        cleaned = re.sub(r"([（【《])\s+(\S)", r"\1\2", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if len(cleaned) < min_length:
            return None
        return cleaned[:max_length]

    def _extract_article_text(self, html: str) -> Optional[str]:
        soup = BeautifulSoup(html, "html.parser")

        for selector in CONTENT_DROP_SELECTORS:
            for tag in soup.select(selector):
                tag.decompose()

        candidates = []
        seen = set()
        for selector in ARTICLE_SELECTORS:
            for node in soup.select(selector):
                node_id = id(node)
                if node_id in seen:
                    continue
                seen.add(node_id)
                text = node.get_text(separator="\n", strip=True)
                text_len = len(clean_html_tags(text))
                if text_len >= MIN_CONTENT_LENGTH:
                    candidates.append((text_len, text))

        if not candidates and soup.body:
            text = soup.body.get_text(separator="\n", strip=True)
            text_len = len(clean_html_tags(text))
            if text_len >= MIN_CONTENT_LENGTH:
                candidates.append((text_len, text))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        return self._normalize_content_text(candidates[0][1])

    async def crawl_content_light(
        self,
        target_url: str,
        *,
        enforce_public_url: bool = False,
        timeout_seconds: float = 12.0,
    ) -> Optional[str]:
        """
        以 HTTP + HTML 解析方式优先抓正文，避免大多数静态新闻页启动浏览器；
        开启 `enforce_public_url` 时手工逐跳校验重定向目标 IP，防止 302 SSRF 绕过。
        """
        try:
            current_url = validate_http_url(target_url)
            if enforce_public_url:
                current_url = await ensure_public_web_url(current_url)

            session = await self._get_http_session()
            timeout = aiohttp.ClientTimeout(total=max(4.0, timeout_seconds), sock_connect=6.0, sock_read=10.0)

            for _ in range(5):
                async with session.get(current_url, allow_redirects=False, timeout=timeout) as resp:
                    if resp.status in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("Location")
                        if not location:
                            return None
                        next_url = validate_http_url(urljoin(current_url, location))
                        if enforce_public_url:
                            next_url = await ensure_public_web_url(next_url)
                        current_url = next_url
                        continue

                    if resp.status != 200:
                        return None

                    content_type = resp.headers.get("Content-Type", "")
                    if content_type and not any(t in content_type.lower() for t in ("html", "xml", "text")):
                        return None

                    body = await read_limited_bytes(resp, MAX_LIGHT_HTML_BYTES + 1)
                    if len(body) > MAX_LIGHT_HTML_BYTES:
                        logger.debug(f"   ⚠️ [轻量抓取] 页面过大，回退浏览器: {current_url}")
                        return None

                    html = self._decode_response_body(body, content_type)
                    extracted = self._extract_article_text(html)
                    if self._is_blocked_or_interstitial_content(extracted, str(resp.url)):
                        logger.debug(f"   ⚠️ [轻量抓取] 命中拦截页/登录墙，跳过正文: {current_url}")
                        return None
                    return extracted
            return None
        except Exception as e:
            logger.debug(f"   ⚠️ [轻量抓取] 失败，回退浏览器: {target_url} ({e})")
            return None

    def _make_browser_config(self):
        from crawl4ai import BrowserConfig

        current_settings = get_settings()
        log_level = getattr(logging, (current_settings.LOG_LEVEL or "").upper(), logging.INFO)
        is_verbose = log_level == logging.DEBUG
        return self._build_supported_config(
            BrowserConfig,
            {
                "headless": True,
                "verbose": is_verbose,
                "text_mode": True,
                "light_mode": True,
            },
        )

    def _browser_page_timeout_ms(self, wait_seconds: float = 0.0, *, remaining_seconds: Optional[float] = None) -> int:
        """让每个抓取阶段的导航超时受总预算约束，避免四阶段串行超时触发外层强制取消泄漏 Chromium。"""

        current_settings = get_settings()
        configured_timeout = max(8000, int(getattr(current_settings, "CRAWLER_PAGE_TIMEOUT_MS", 60000) or 60000))
        fetch_timeout = float(getattr(current_settings, "CRAWLER_FETCH_TIMEOUT_SECONDS", 45.0) or 45.0)
        budget = remaining_seconds if remaining_seconds is not None else min(fetch_timeout, 20.0)
        if budget <= 0:
            return 5000

        reserved_seconds = max(2.0, wait_seconds + 2.0)
        capped_seconds = max(4.0, budget - reserved_seconds)
        return min(configured_timeout, int(capped_seconds * 1000))

    def _make_run_config(self, *, dynamic_wait: bool = False, remaining_seconds: Optional[float] = None):
        """构造当前 crawl4ai 版本支持的运行配置（启用正文剪枝过滤器）。"""

        from crawl4ai import CacheMode, CrawlerRunConfig

        current_settings = get_settings()
        log_level = getattr(logging, (current_settings.LOG_LEVEL or "").upper(), logging.INFO)
        is_verbose = log_level == logging.DEBUG
        fast_wait = max(0.0, float(getattr(current_settings, "CRAWLER_FAST_WAIT_SECONDS", 1.5) or 0.0))
        dynamic_wait_seconds = max(fast_wait, float(getattr(current_settings, "CRAWLER_DYNAMIC_WAIT_SECONDS", 6.0) or 6.0))
        wait_seconds = min(dynamic_wait_seconds, 4.0) if dynamic_wait else fast_wait
        page_timeout = self._browser_page_timeout_ms(wait_seconds, remaining_seconds=remaining_seconds)

        extra_cfg: Dict[str, Any] = {}
        try:
            from crawl4ai.content_filter_strategy import PruningContentFilter
            from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

            extra_cfg["markdown_generator"] = DefaultMarkdownGenerator(
                content_filter=PruningContentFilter(threshold=0.45, threshold_type="fixed", min_word_threshold=10)
            )
        except Exception:
            pass

        return self._build_supported_config(
            CrawlerRunConfig,
            {
                "cache_mode": CacheMode.BYPASS,
                "verbose": is_verbose,
                "only_text": True,
                "excluded_tags": CRAWL4AI_EXCLUDED_TAGS,
                "remove_forms": True,
                "exclude_external_images": True,
                "exclude_all_images": True,
                "exclude_external_links": True,
                "exclude_social_media_links": True,
                "wait_until": "domcontentloaded",
                "page_timeout": page_timeout,
                "delay_before_return_html": wait_seconds,
                "scan_full_page": dynamic_wait,
                "wait_for_images": False,
                "screenshot": False,
                "pdf": False,
                **extra_cfg,
            },
        )

    def _extract_crawl4ai_markdown(self, result, *, min_length: Optional[int] = None) -> Optional[str]:
        if not result or not result.markdown:
            return None
        final_url = str(getattr(result, "url", "") or "")
        candidate_text = None
        if hasattr(result.markdown, "fit_markdown") and getattr(result.markdown, "fit_markdown", None):
            candidate_text = self._normalize_content_text(result.markdown.fit_markdown, min_length=min_length)
        if not candidate_text and hasattr(result.markdown, "raw_markdown"):
            candidate_text = self._normalize_content_text(result.markdown.raw_markdown, min_length=min_length)
        if not candidate_text and isinstance(result.markdown, str):
            candidate_text = self._normalize_content_text(result.markdown, min_length=min_length)
        if candidate_text and self._is_blocked_or_interstitial_content(candidate_text, final_url):
            return None
        return candidate_text

    async def _crawl_content_with_playwright(
        self,
        target_url: str,
        *,
        enforce_public_url: bool = False,
        remaining_seconds: Optional[float] = None,
    ) -> Optional[str]:
        """Playwright 兜底抓取路径，使用隔离清理和 `asyncio.shield` 防止异常/取消时泄漏 Chromium 进程。"""

        try:
            safe_url = validate_http_url(target_url)
            if enforce_public_url:
                safe_url = await ensure_public_web_url(safe_url)

            from playwright.async_api import async_playwright

            current_settings = get_settings()
            wait_seconds = min(
                4.0,
                max(1.0, float(getattr(current_settings, "CRAWLER_DYNAMIC_WAIT_SECONDS", 6.0) or 6.0)),
            )
            timeout_ms = self._browser_page_timeout_ms(wait_seconds, remaining_seconds=remaining_seconds)

            async with async_playwright() as playwright:
                browser = None
                context = None
                try:
                    browser = await playwright.chromium.launch(headless=True)
                    context = await browser.new_context(
                        user_agent=DEFAULT_HEADERS["User-Agent"],
                        locale="zh-CN",
                        extra_http_headers={
                            "Accept": DEFAULT_HEADERS["Accept"],
                            "Accept-Language": DEFAULT_HEADERS["Accept-Language"],
                        },
                    )
                    page = await context.new_page()
                    if enforce_public_url:
                        async def _guard_route(route):
                            req_url = route.request.url
                            try:
                                await ensure_public_web_url(req_url)
                                await route.continue_()
                            except Exception:
                                await route.abort("blockedbyclient")

                        await page.route("**/*", _guard_route)

                    await page.goto(safe_url, wait_until="domcontentloaded", timeout=timeout_ms)
                    await page.wait_for_timeout(int(wait_seconds * 1000))
                    html = await page.content()
                    extracted = self._extract_article_text(html)
                    if self._is_blocked_or_interstitial_content(extracted, page.url):
                        return None
                    return extracted
                finally:
                    if context is not None:
                        try:
                            await asyncio.shield(asyncio.wait_for(context.close(), timeout=5.0))
                        except Exception:
                            pass
                    if browser is not None:
                        try:
                            await asyncio.shield(asyncio.wait_for(browser.close(), timeout=5.0))
                        except Exception:
                            pass
        except Exception as e:
            logger.debug(f"   ⚠️ [Playwright兜底] 抓取失败: {target_url} ({e})")
            return None

    def _build_supported_config(self, config_cls, values: Dict[str, Any]):
        """
        Crawl4AI 配置项在不同版本间会变化，只传当前构造器支持的参数。
        """
        try:
            signature = inspect.signature(config_cls)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values()
            )
            if not accepts_kwargs:
                values = {k: v for k, v in values.items() if k in signature.parameters}
        except (TypeError, ValueError):
            pass
        return config_cls(**values)

    def _get_sources_path_candidates(self) -> List[Path]:
        """
        输入:
        - 无

        输出:
        - 可能的新闻源配置文件路径列表（按优先级）

        作用:
        - 兼容 `data/` 与项目根目录两种放置方式
        """

        return [
            BASE_DIR / "data" / self.sources_file,
            BASE_DIR / self.sources_file,
        ]

    def load_sources(self) -> List[Dict[str, Any]]:
        """
        输入:
        - 无

        输出:
        - 新闻源配置列表（每项包含 name/weight/address）

        作用:
        - 从配置文件读取新闻源，为抓取流程提供输入
        """

        try:
            path = None
            for candidate in self._get_sources_path_candidates():
                if candidate.exists():
                    path = candidate
                    break

            if path is None:
                logger.warning("未找到新闻源文件")
                return []

            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"加载新闻源失败: {e}")
            return []

    def _clean_summary(self, summary: Optional[str]) -> Optional[str]:
        """
        输入:
        - `summary`: 原始摘要（可能包含 HTML）

        输出:
        - 清洗后的摘要

        作用:
        - 移除无法访问的内部图片链接
        """
        if not summary:
            return summary
            
        # 优先使用 clean_html_tags 进行彻底清洗
        return clean_html_tags(summary)


    def _process_meta(
        self,
        source_name: str,
        weight: float,
        title: Optional[str],
        url: Optional[str],
        pub_date: datetime,
        summary: Optional[str] = None,
        content: Optional[str] = None,
        heat: Optional[float] = None,
        original_url: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        输入:
        - `source_name`: 来源名称
        - `weight`: 来源权重
        - `title`: 标题
        - `url`: 链接
        - `pub_date`: 发布时间
        - `summary`: 摘要（可选）
        - `content`: 可直接作为正文素材的内容（可选）
        - `heat`: 条目级热度（可选）
        - `original_url`: 来源原始链接（可选）

        输出:
        - 清洗后的新闻元信息字典；不合规时返回 None

        作用:
        - 统一做空值、域名黑名单过滤与字段标准化
        """

        cleaned_title = clean_html_tags(str(title or "")).strip()
        if not url or not cleaned_title:
            return None
        normalized_url = self._normalize_news_url(url)
        if not normalized_url:
            return None

        parsed_host = (urlparse(normalized_url).hostname or "").lower()
        for domain in get_settings().IGNORED_DOMAINS:
            d = str(domain or "").strip().lower().lstrip(".")
            if d and (parsed_host == d or parsed_host.endswith("." + d)):
                return None

        # 清洗来源自带文本中的坏链与双重转义 HTML
        cleaned_summary = self._clean_summary(summary)
        cleaned_content = self._clean_summary(content)
        normalized_orig = self._normalize_news_url(original_url) or normalized_url

        if isinstance(pub_date, datetime) and pub_date.tzinfo is not None:
            pub_date = pub_date.astimezone().replace(tzinfo=None)
        elif not isinstance(pub_date, datetime):
            pub_date = datetime.now()
        if pub_date > datetime.now() + timedelta(minutes=10):
            pub_date = datetime.now()

        return {
            "title": cleaned_title,
            "url": normalized_url,
            "source": source_name,
            "publish_date": pub_date,
            "heat": heat if heat is not None else weight,
            "summary": cleaned_summary,
            "content": cleaned_content,
            "original_url": normalized_orig,
        }

    async def fetch_and_parse(
        self,
        session: aiohttp.ClientSession,
        source: Dict[str, Any],
        prefix: str = "",
        *,
        record_health: bool = True,
    ) -> List[Dict[str, Any]]:
        """兼容 JSON API、RSS/XML 与 AI 兜底解析；支持 `record_health=False` 避免测试污染生产健康状态。"""

        url = source.get("address")
        name = source.get("name")
        weight = source.get("weight", 1.0)
        source_key = str(url or name or "")

        log_prefix = f"   {prefix}" if prefix else ""
        logger.debug(f"{log_prefix} 正在抓取: {name} ({url})")

        def _record(count: int, ok: bool, error: Optional[str] = None) -> None:
            if record_health:
                source_health_service.record_fetch_result(
                    source_key,
                    name=str(name or ""),
                    count=count,
                    ok=ok,
                    error=error,
                )

        try:
            timeout = self._source_fetch_timeout()
            status_code = 0
            content_type = ""
            raw_bytes = b""

            async with session.get(url, timeout=timeout) as resp:
                status_code = resp.status
                if status_code == 200:
                    content_type = resp.headers.get("Content-Type", "").lower()
                    raw_bytes = await read_limited_bytes(resp, MAX_SOURCE_FEED_BYTES)

            # 对部分依赖特定 UA 的站点，在 403/404/406 时用备选 UA profile 单次回退重试
            if status_code in (403, 404, 406):
                alt_headers = self._alternate_feed_headers(session)
                async with session.get(url, timeout=timeout, headers=alt_headers) as retry_resp:
                    status_code = retry_resp.status
                    if status_code == 200:
                        content_type = retry_resp.headers.get("Content-Type", "").lower()
                        raw_bytes = await read_limited_bytes(retry_resp, MAX_SOURCE_FEED_BYTES)

            if status_code != 200:
                logger.error(f"抓取失败 {name}: HTTP {status_code}")
                _record(0, False, f"HTTP {status_code}")
                return []

            text = self._decode_response_body(raw_bytes, content_type)

            items = []
            parsed_as_json = False

            if "json" in content_type or text.lstrip().startswith(("{", "[")):
                try:
                    data = json.loads(text)
                    parsed_as_json = True
                    raw_items = extract_json_news_items(data)

                    normalized_items = [
                        item for raw_item in raw_items if (item := normalize_json_news_item(raw_item))
                    ]

                    for item in ensure_unique_json_item_links(normalized_items):
                        item_link = urljoin(str(url or ""), item.get("link") or "")
                        item_orig = urljoin(str(url or ""), item.get("original_link") or item_link)
                        p = self._process_meta(
                            name,
                            weight,
                            item.get("title"),
                            item_link,
                            item.get("publish_date", datetime.now()),
                            summary=item.get("summary"),
                            content=item.get("content"),
                            original_url=item_orig,
                        )
                        if p:
                            items.append(p)
                except Exception as e:
                    if "json" in content_type:
                        logger.warning(f"JSON解析失败 {name}: {e}")

            if not items and not parsed_as_json:
                try:
                    features = "xml"
                    try:
                        import lxml  # noqa: F401

                        features = "lxml-xml"
                    except ImportError:
                        pass

                    soup = BeautifulSoup(text, features)
                    rss_items = soup.find_all("item") or soup.find_all("entry")
                    if rss_items:
                        for item in rss_items:
                            title_elem = item.find("title")
                            title = title_elem.text if title_elem else ""

                            link = ""
                            link_elems = item.find_all("link")
                            for le in link_elems:
                                rel = (le.get("rel") or "")
                                if isinstance(rel, list):
                                    rel = " ".join(rel)
                                href = (le.get("href") or "").strip()
                                if href and (not rel or "alternate" in rel.lower()):
                                    link = href
                                    break
                            if not link and link_elems:
                                link = (link_elems[0].text or "").strip() or (link_elems[0].get("href") or "").strip()
                            if link:
                                link = urljoin(str(url or ""), link)

                            desc_elem = item.find("content:encoded") or item.find("content")
                            if not desc_elem:
                                desc_elem = item.find("description") or item.find("summary")

                            summary = desc_elem.text if desc_elem else ""
                            content = summary

                            pub_date = datetime.now()
                            date_elem = (
                                item.find("pubDate")
                                or item.find("published")
                                or item.find("dc:date")
                                or item.find("updated")
                            )
                            if date_elem and date_elem.text:
                                parsed_dt = parse_json_datetime(date_elem.text.strip())
                                if parsed_dt is not None:
                                    pub_date = parsed_dt

                            p = self._process_meta(name, weight, title, link, pub_date, summary, content=content)
                            if p:
                                items.append(p)
                        if items:
                            _record(len(items), True, None)
                            return items
                except Exception as e:
                    logger.warning(f"RSS/XML解析失败 {name}: {e}")

            if not items and not parsed_as_json and not self._is_blocked_or_interstitial_content(text, str(url or "")):
                logger.info(f"常规解析失败，尝试 AI 提取: {name}")
                extracted_items = await ai_service.extract_news_info(text[:12000])
                for item in extracted_items:
                    raw_link = urljoin(str(url or ""), item.get("link") or "") if item.get("link") else ""
                    p = self._process_meta(
                        name, weight, item.get("title"), raw_link, datetime.now(), item.get("summary")
                    )
                    if p:
                        items.append(p)

            _record(len(items), bool(items), None if items else "未提取到新闻条目")
            return items

        except (AIConfigurationError, AIServiceUnavailableError):
            raise
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            logger.error(f"抓取异常 {name}: {err_msg}")
            _record(0, False, err_msg)
            return []

    async def fetch_all_sources(self) -> List[Dict[str, Any]]:
        """并发抓取配置源；跳过熔断冷却源、限制单域名并发并隔离单源异常。"""

        logger.info("🕷️ 开始全网抓取 (基于配置源)...")
        sources = self.load_sources()
        if not sources:
            logger.warning("没有加载到任何新闻源，请检查 news_sources.json")
            return []

        all_news: List[Dict[str, Any]] = []

        headers = self.feed_fetch_headers()

        connector = aiohttp.TCPConnector(limit=50, limit_per_host=3, ttl_dns_cache=300)
        async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
            tasks = []
            enabled_sources = [src for src in sources if src.get("enabled", True)]
            total_sources = len(enabled_sources)

            async def fetch_wrapper(idx: int, src: Dict[str, Any]):
                src_key = str(src.get("address") or src.get("name") or "")
                skip, cooldown_until = source_health_service.should_skip_source(src_key)
                if skip:
                    logger.info(f"   ⏭️ ({idx}/{total_sources}) 跳过冷却中新闻源: {src.get('name')} (至 {cooldown_until})")
                    return []
                return await self.fetch_and_parse(session, src, prefix=f"({idx}/{total_sources})")

            for i, src in enumerate(enabled_sources, 1):
                tasks.append(fetch_wrapper(i, src))

            results = await asyncio.gather(*tasks, return_exceptions=True)
            for idx, res in enumerate(results):
                if isinstance(res, Exception):
                    src_name = enabled_sources[idx].get("name") if idx < len(enabled_sources) else "未知源"
                    logger.warning(f"   ⚠️ 新闻源抓取异常已隔离 ({src_name}): {res}")
                    continue
                all_news.extend(res)

        return all_news

    async def save_raw_news(self, news_list: List[Dict[str, Any]]) -> None:
        """
        输入:
        - `news_list`: 抓取到的新闻元信息列表

        输出:
        - 无

        作用:
        - 按关键词过滤/去重后，将新闻写入数据库，并保证 URL 唯一
        """

        if not news_list:
            return

        follow_keywords = settings.FOLLOW_KEYWORDS
        final_list = news_list

        if follow_keywords:
            keywords = [k.strip() for k in follow_keywords.split(",") if k.strip()]
            if keywords:
                logger.info(f"🔍 开始关键词过滤 (关键词: {keywords})")

                titles = [item["title"] for item in news_list]
                try:
                    title_embeddings = await ai_service.get_embeddings(titles)
                    keyword_embeddings = await ai_service.get_embeddings(keywords)

                    if title_embeddings and keyword_embeddings:
                        filtered_list = []
                        import numpy as np

                        kw_vecs = np.array(keyword_embeddings)
                        kw_norms = np.linalg.norm(kw_vecs, axis=1, keepdims=True)
                        kw_vecs_norm = kw_vecs / (kw_norms + 1e-9)

                        for i, item in enumerate(news_list):
                            if not title_embeddings[i]:
                                continue

                            t_vec = np.array(title_embeddings[i])
                            t_norm = np.linalg.norm(t_vec)
                            if t_norm == 0:
                                continue
                            t_vec_norm = t_vec / t_norm

                            sims = np.dot(t_vec_norm, kw_vecs_norm.T)
                            max_sim = float(np.max(sims))

                            if max_sim >= settings.FOLLOW_KEYWORDS_THRESHOLD:
                                filtered_list.append(item)

                        logger.info(f"✅ 过滤完成: {len(news_list)} -> {len(filtered_list)}")
                        final_list = filtered_list
                    else:
                        logger.warning("⚠️ 向量计算失败，跳过关键词过滤")
                except Exception as e:
                    logger.error(f"❌ 关键词过滤异常: {e}")

        # 先在批次内按 url 和 (title, source) 去重，避免同批重复记录入库
        deduped_batch: List[Dict[str, Any]] = []
        batch_seen_urls: set[str] = set()
        batch_seen_pairs: set[tuple[str, str]] = set()
        for item in final_list:
            u = item["url"]
            pair = (item["title"], item["source"])
            if u in batch_seen_urls or pair in batch_seen_pairs:
                continue
            batch_seen_urls.add(u)
            batch_seen_pairs.add(pair)
            deduped_batch.append(item)
        final_list = deduped_batch

        urls = [item["url"] for item in final_list]
        existing_urls: set[str] = set()
        if urls:
            async with AsyncSessionLocal() as db:
                for i in range(0, len(urls), 500):
                    chunk = urls[i : i + 500]
                    result = await db.execute(select(News.url).where(News.url.in_(chunk)))
                    existing_urls.update(result.scalars())

        final_list = [item for item in final_list if item["url"] not in existing_urls]

        titles = [item["title"] for item in final_list]
        existing_pairs: set[tuple[str, str]] = set()
        if titles:
            async with AsyncSessionLocal() as db:
                for i in range(0, len(titles), 500):
                    chunk = titles[i : i + 500]
                    result = await db.execute(select(News.title, News.source).where(News.title.in_(chunk)))
                    for row in result:
                        existing_pairs.add((row.title, row.source))

        original_count = len(final_list)
        final_list = [item for item in final_list if (item["title"], item["source"]) not in existing_pairs]
        skipped_by_title = original_count - len(final_list)
        if skipped_by_title > 0:
            logger.debug(f"   🚫 因标题和来源重复跳过 {skipped_by_title} 条")

        if follow_keywords and final_list:
            analysis_items = [
                {
                    "id": idx,
                    "title": item.get("title", ""),
                    "summary": item.get("summary") or item.get("content") or "",
                }
                for idx, item in enumerate(final_list)
            ]
            try:
                logger.info(f"🧠 开始 AI 关注范围过滤 (待判断: {len(final_list)} 条)")
                analysis_results = await ai_service.batch_analyze_sentiment(
                    analysis_items,
                    follow_keywords=follow_keywords,
                )
                if analysis_results:
                    filtered_list = []
                    skipped_by_ai = 0
                    for idx, item in enumerate(final_list):
                        result = analysis_results.get(idx)
                        if result and result.get("follow_match") is False:
                            skipped_by_ai += 1
                            continue
                        if result:
                            item["sentiment_label"] = result.get("label", item.get("sentiment_label", "中立"))
                            item["sentiment_score"] = result.get("score", item.get("sentiment_score", 50.0))
                            item["category"] = result.get("category", item.get("category", "其他"))
                            item["region"] = result.get("region", item.get("region", "全球"))
                            item["keywords"] = result.get("keywords", item.get("keywords", []))
                            item["entities"] = result.get("entities", item.get("entities", []))
                        filtered_list.append(item)
                    final_list = filtered_list
                    logger.info(f"✅ AI 关注范围过滤完成: 跳过 {skipped_by_ai} 条，保留 {len(final_list)} 条")
                else:
                    logger.warning("⚠️ AI 关注范围过滤未返回结果，保留向量过滤后的候选新闻")
            except AIServiceUnavailableError:
                raise
            except Exception as e:
                logger.error(f"❌ AI 关注范围过滤异常，保留候选新闻: {e}")

        async with AsyncSessionLocal() as db:
            is_sqlite = db.bind is not None and db.bind.dialect.name == "sqlite"
            insert_fn = sqlite_insert if is_sqlite else pg_insert
            count = 0
            for item in final_list:
                pub_dt = item["publish_date"]
                if isinstance(pub_dt, datetime) and pub_dt.tzinfo is not None:
                    pub_dt = pub_dt.astimezone().replace(tzinfo=None)
                stmt = insert_fn(News).values(
                    url=item["url"],
                    title=item["title"],
                    source=item["source"],
                    publish_date=pub_dt,
                    heat_score=item["heat"],
                    summary=item.get("summary", ""),
                    content=item.get("content", ""),
                    sources=[{"name": item["source"], "url": item.get("original_url", item["url"])}],
                    sentiment_score=item.get("sentiment_score", 50.0),
                    sentiment_label=item.get("sentiment_label", "中立"),
                    category=item.get("category", "其他"),
                    region=item.get("region", "全球"),
                    keywords=item.get("keywords", []),
                    entities=item.get("entities", []),
                )

                stmt = stmt.on_conflict_do_nothing(index_elements=["url"])
                res = await db.execute(stmt)
                if res.rowcount > 0:
                    count += 1
            await db.commit()
            logger.info(f"📥 入库新增 {count} 条")

    def _is_weibo_url(self, url: str) -> bool:
        """严格校验 hostname 为 weibo.com / weibo.cn 及其子域且不含 userinfo，防止 Cookie 泄露给外部伪造域名。"""
        parsed = urlparse(str(url or "").strip())
        if parsed.scheme.lower() not in {"http", "https"}:
            return False
        if parsed.username or parsed.password:
            return False
        host = (parsed.hostname or "").lower()
        return host in {"weibo.com", "weibo.cn"} or host.endswith(".weibo.com") or host.endswith(".weibo.cn")

    def _parse_cookie_header(self, cookie_str: str) -> Dict[str, str]:
        cookies: Dict[str, str] = {}
        for part in (cookie_str or "").split(";"):
            if "=" not in part:
                continue
            name, value = part.split("=", 1)
            name = name.strip()
            value = value.strip()
            if name:
                cookies[name] = value
        return cookies

    def _format_cookie_header(self, cookies: Dict[str, str]) -> str:
        return "; ".join(f"{name}={value}" for name, value in cookies.items() if name and value)

    def _save_weibo_cookie(self, cookie_str: str) -> None:
        from app.core.config import CONFIG_PATH

        raw_text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""
        cookie_line = f"WEIBO_COOKIE: {json.dumps(cookie_str, ensure_ascii=False)}"

        if raw_text.lstrip().startswith("{"):
            data = json.loads(raw_text or "{}")
            data["WEIBO_COOKIE"] = cookie_str
            save_config_yaml_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            return

        if re.search(r"(?m)^WEIBO_COOKIE\s*:", raw_text):
            raw_text = re.sub(r"(?m)^WEIBO_COOKIE\s*:.*$", cookie_line, raw_text, count=1)
        else:
            raw_text = raw_text.rstrip() + "\n\n" + cookie_line + "\n"
        save_config_yaml_text(raw_text)

    def _merge_and_save_weibo_cookies(self, response_cookies) -> None:
        current_settings = get_settings()
        current_cookie = (current_settings.WEIBO_COOKIE or "").strip()
        if not current_cookie or current_cookie.startswith("Example:"):
            return

        merged = self._parse_cookie_header(current_cookie)
        changed = False
        for cookie in response_cookies.values():
            name = getattr(cookie, "key", None)
            value = getattr(cookie, "value", None)
            if not name or not value:
                continue
            if merged.get(name) != value:
                merged[name] = value
                changed = True

        if not changed:
            return

        new_cookie = self._format_cookie_header(merged)
        if not new_cookie:
            return

        try:
            self._save_weibo_cookie(new_cookie)
            current_settings.WEIBO_COOKIE = new_cookie
            logger.info("💾 [微博抓取] 已根据成功响应更新 WEIBO_COOKIE")
        except Exception as e:
            logger.warning(f"   ⚠️ [微博抓取] 更新 WEIBO_COOKIE 失败: {e}")

    async def crawl_weibo_content(self, session: aiohttp.ClientSession, url: str) -> Optional[str]:
        return await self.crawl_weibo_simple(session, url)

    async def crawl_weibo_simple(self, session: aiohttp.ClientSession, url: str, retry: bool = True) -> Optional[str]:
        """以轻量方式抓取微博内容，严格限制跳转域与响应体大小，防止 Cookie 外泄与 OOM。"""

        if not self._is_weibo_url(url):
            return None

        cookie = (get_settings().WEIBO_COOKIE or "").strip()
        if not cookie or cookie.startswith("Example:"):
            logger.warning("   ⚠️ [微博抓取] 未配置有效 WEIBO_COOKIE，请在管理页填写登录后的完整 Cookie")
            return None

        headers = self._default_headers(
            Accept="text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            Cookie=cookie,
        )
        timeout = aiohttp.ClientTimeout(total=20, sock_connect=8, sock_read=12)

        logger.debug(f"   🔍 [微博抓取] 正在抓取: {url}")
        try:
            current_url = url
            for _ in range(4):
                async with session.get(current_url, headers=headers, timeout=timeout, allow_redirects=False) as resp:
                    if resp.status in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("Location")
                        if not location:
                            return None
                        next_url = urljoin(current_url, location)
                        if not self._is_weibo_url(next_url):
                            logger.warning(f"   ⚠️ [微博抓取] 拒绝跨域名重定向以保护 Cookie: {next_url}")
                            return None
                        current_url = next_url
                        continue

                    final_url = str(resp.url)
                    if resp.status != 200:
                        logger.error(f"   ❌ [微博抓取] HTTP {resp.status}")
                        return None

                    if "passport.weibo.com" in final_url or "/newlogin" in final_url:
                        logger.warning("   ⚠️ [微博抓取] 跳转到微博登录入口，请更新 WEIBO_COOKIE")
                        return None

                    content_bytes = await read_limited_bytes(resp, MAX_WEIBO_HTML_BYTES)
                    html = self._decode_response_body(content_bytes, resp.headers.get("Content-Type", ""))

                    if "Sina Visitor System" in html or "访问受限" in html:
                        logger.warning("   ⚠️ [微博抓取] 触发访客/访问限制页面，请更新 WEIBO_COOKIE")
                        return None

                    soup = BeautifulSoup(html, "html.parser")
                    cards = soup.select("div.card-wrap")
                    content_list = []

                    for card in cards:
                        txt_p = card.select_one("p.txt")
                        if txt_p:
                            text = txt_p.get_text(separator=" ", strip=True)
                            content_list.append(text)

                    if not content_list:
                        logger.warning("   ⚠️ [微博抓取] 未找到微博卡片，请检查 WEIBO_COOKIE 是否有效")
                        return None

                    self._merge_and_save_weibo_cookies(resp.cookies)
                    logger.debug(f"   ✅ [微博抓取] 抓取到 {len(content_list)} 条微博")
                    return "\n\n".join(content_list)
            return None

        except Exception as e:
            logger.error(f"   ❌ [微博抓取] 异常: {e}")
            return None

    @contextlib.asynccontextmanager
    async def make_crawler(self):
        """
        创建并管理爬虫实例的生命周期，支持批量复用；
        将 `yield` 置于初始化 `try...except` 之外，避免捕获调用方异常后触发二次 `yield` 的 RuntimeError。
        """
        crawler_cm = None
        crawler = None
        try:
            from crawl4ai import AsyncWebCrawler

            browser_conf = self._make_browser_config()
            crawler_cm = AsyncWebCrawler(config=browser_conf)
            crawler = await crawler_cm.__aenter__()
        except Exception as e:
            logger.error(f"❌ 爬虫初始化失败: {e}")
            crawler = None
            crawler_cm = None

        try:
            yield crawler
        finally:
            if crawler_cm is not None:
                try:
                    await asyncio.shield(asyncio.wait_for(crawler_cm.__aexit__(None, None, None), timeout=8.0))
                except Exception:
                    pass

    async def crawl_content_with_instance(self, target_url: str, crawler, *, enforce_public_url: bool = False) -> Optional[str]:
        """使用复用的爬虫实例抓取内容，并在入口强制校验 URL 协议与总超时预算。"""
        if not crawler or enforce_public_url:
            return await self.crawl_content(target_url, enforce_public_url=enforce_public_url)

        async def do_crawl() -> Optional[str]:
            try:
                safe_url = validate_http_url(target_url)
            except ValueError as e:
                logger.warning(f"拒绝抓取非法 URL ({target_url}): {e}")
                return None

            logger.debug(f"抓取新闻 (复用实例): {safe_url}")

            if self._is_weibo_url(safe_url):
                try:
                    session = await self._get_http_session()
                    return await self.crawl_weibo_content(session, safe_url)
                except Exception as e:
                    logger.error(f"❌ 微博抓取失败: {e}")
                    return None

            total_budget = max(15.0, float(getattr(get_settings(), "CRAWLER_FETCH_TIMEOUT_SECONDS", 45.0) or 45.0) - 3.0)
            deadline = time.monotonic() + total_budget

            light_content = await self.crawl_content_light(safe_url, timeout_seconds=min(10.0, total_budget * 0.3))
            if light_content:
                return light_content

            try:
                rem = deadline - time.monotonic()
                if rem > 5.0:
                    run_conf = self._make_run_config(dynamic_wait=False, remaining_seconds=min(rem * 0.55, 16.0))
                    result = await crawler.arun(url=safe_url, config=run_conf)
                    content = self._extract_crawl4ai_markdown(result)
                    if content:
                        return content

                rem_dyn = deadline - time.monotonic()
                if rem_dyn > 6.0:
                    logger.debug(f"   ⚠️ [浏览器抓取] 快速模式未获得正文，切换动态等待: {safe_url}")
                    dynamic_run_conf = self._make_run_config(dynamic_wait=True, remaining_seconds=min(rem_dyn * 0.6, 15.0))
                    dynamic_result = await crawler.arun(url=safe_url, config=dynamic_run_conf)
                    content = self._extract_crawl4ai_markdown(dynamic_result)
                    if content:
                        return content
            except Exception as e:
                logger.error(f"❌ 抓取失败: {e}")

            rem_pw = deadline - time.monotonic()
            if rem_pw <= 4.0:
                return None
            logger.debug(f"   ⚠️ [浏览器抓取] crawl4ai 未获得正文，切换 Playwright 兜底: {safe_url}")
            return await self._crawl_content_with_playwright(safe_url, remaining_seconds=rem_pw)

        return await concurrency_service.run_crawler(do_crawl)

    async def crawl_content(self, target_url: str, *, enforce_public_url: bool = False) -> Optional[str]:
        """
        输入:
        - `target_url`: 目标页面 URL
        - `enforce_public_url`: 是否强制校验公网地址并拦截重定向/子请求 SSRF

        输出:
        - 页面正文/Markdown 文本；失败返回 None

        作用:
        - 使用统一总超时预算串行执行 轻量 HTTP -> Crawl4AI -> Playwright 兜底，
          确保释放 Crawl4AI 后再启动 Playwright（避免嵌套双 Chromium 泄漏），并在入口强制仅放行 http/https 协议。
        """
        async def do_crawl() -> Optional[str]:
            try:
                safe_url = validate_http_url(target_url)
                if enforce_public_url:
                    safe_url = await ensure_public_web_url(safe_url)
            except ValueError as e:
                logger.warning(f"拒绝抓取非法 URL ({target_url}): {e}")
                return None

            logger.debug(f"抓取新闻: {safe_url}")

            if self._is_weibo_url(safe_url):
                try:
                    session = await self._get_http_session()
                    return await self.crawl_weibo_content(session, safe_url)
                except Exception as e:
                    logger.error(f"❌ 微博抓取失败: {e}")
                    return None

            total_budget = max(15.0, float(getattr(get_settings(), "CRAWLER_FETCH_TIMEOUT_SECONDS", 45.0) or 45.0) - 3.0)
            deadline = time.monotonic() + total_budget

            light_budget = min(10.0, max(4.0, deadline - time.monotonic()))
            light_content = await self.crawl_content_light(
                safe_url,
                enforce_public_url=enforce_public_url,
                timeout_seconds=light_budget,
            )
            if light_content:
                return light_content

            if enforce_public_url:
                rem = deadline - time.monotonic()
                if rem <= 4.0:
                    return None
                return await self._crawl_content_with_playwright(
                    safe_url,
                    enforce_public_url=True,
                    remaining_seconds=rem,
                )

            try:
                from crawl4ai import AsyncWebCrawler

                rem = deadline - time.monotonic()
                if rem > 5.0:
                    browser_conf = self._make_browser_config()
                    run_conf = self._make_run_config(dynamic_wait=False, remaining_seconds=min(rem * 0.55, 16.0))

                    async with AsyncWebCrawler(config=browser_conf) as crawler:
                        result = await crawler.arun(url=safe_url, config=run_conf)
                        content = self._extract_crawl4ai_markdown(result)
                        if content:
                            return content

                        rem_after_fast = deadline - time.monotonic()
                        if rem_after_fast > 6.0:
                            logger.debug(f"   ⚠️ [浏览器抓取] 快速模式未获得正文，切换动态等待: {safe_url}")
                            dynamic_run_conf = self._make_run_config(
                                dynamic_wait=True,
                                remaining_seconds=min(rem_after_fast * 0.6, 15.0),
                            )
                            dynamic_result = await crawler.arun(url=safe_url, config=dynamic_run_conf)
                            content = self._extract_crawl4ai_markdown(dynamic_result)
                            if content:
                                return content
            except Exception as e:
                logger.error(f"❌ 抓取失败: {e}")

            rem_pw = deadline - time.monotonic()
            if rem_pw <= 4.0:
                return None
            logger.debug(f"   ⚠️ [浏览器抓取] crawl4ai 未获得正文，切换 Playwright 兜底: {safe_url}")
            return await self._crawl_content_with_playwright(
                safe_url,
                enforce_public_url=enforce_public_url,
                remaining_seconds=rem_pw,
            )

        return await concurrency_service.run_crawler(do_crawl)


crawler_service = CrawlerService()
