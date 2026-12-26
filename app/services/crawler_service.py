"""
本文件用于实现全网新闻源抓取、正文抽取与入库流程。
核心分层架构:
1. 列表层：`aiohttp` 共享连接池 + `ETag / Last-Modified` 304 条件缓存 + 源健康熔断 + 精简 DOM 的 AI 兜底提取；
2. 静态正文层：`curl_cffi`（模拟浏览器 TLS/JA3 指纹）+ `JSON-LD / SSR JSON -> Trafilatura -> BS4` 高精度正文抽取与质量闸门；
3. 动态正文层：进程内单一复用 `PlaywrightBrowserPool`（懒启动、空闲回收、拦截图片/字体/样式、单次加载快慢双阶段提取）+ `DomainStrategyCache` 域名级路由缓存。

主要类/对象:
- `CrawlerService`: 抓取服务实现
- `crawler_service`: 全局服务单例
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import aiohttp
from bs4 import BeautifulSoup
from curl_cffi.requests import AsyncSession as CurlAsyncSession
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
from app.services.article_extractor import (
    ExtractedArticle,
    compact_html_for_ai_extraction,
    extract_article_content,
    is_blocked_or_interstitial_content,
    normalize_article_text,
)
from app.services.browser_pool import browser_pool, domain_strategy_cache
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
MAX_LIGHT_HTML_BYTES = 2 * 1024 * 1024
MIN_CONTENT_LENGTH = 50
MAX_FEED_HTTP_CACHE_ENTRIES = 256

TRACKING_QUERY_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "spm", "spm_id_from", "from", "from_source", "share_token", "vd_source",
    "fbclid", "gclid", "mc_cid", "mc_eid",
}

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


class CrawlerService:
    """
    输入:
    - `news_sources.json` 中的新闻源配置或目标新闻 URL

    输出:
    - 抓取到的新闻元信息列表、清洗后的新闻正文或入库后的 `News` 记录

    作用:
    - 统一管理新闻源抓取（RSS/JSON/AI 兜底）、正文补抓（curl_cffi+Trafilatura -> 复用 Playwright）与去重入库。
    """

    def __init__(self) -> None:
        """初始化新闻源配置文件名、共享 HTTP/curl_cffi 会话句柄及源条件请求缓存。"""
        self.sources_file = "news_sources.json"
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._feed_session: Optional[aiohttp.ClientSession] = None
        self._curl_session: Optional[CurlAsyncSession] = None
        self._feed_http_cache: Dict[str, Dict[str, str]] = {}

    async def _get_http_session(self) -> aiohttp.ClientSession:
        """复用带连接池与单域名并发上限的共享 aiohttp 会话（用于微博及常规 HTTP 请求）。"""
        if self._http_session is None or self._http_session.closed:
            connector = aiohttp.TCPConnector(limit=50, limit_per_host=4, ttl_dns_cache=300)
            self._http_session = aiohttp.ClientSession(connector=connector, headers=self._default_headers())
        return self._http_session

    async def _get_feed_session(self) -> aiohttp.ClientSession:
        """复用专门面向 RSS/Atom/JSON 订阅源的 aiohttp 会话，减少每轮新建连接池开销。"""
        if self._feed_session is None or self._feed_session.closed:
            connector = aiohttp.TCPConnector(limit=50, limit_per_host=3, ttl_dns_cache=300)
            self._feed_session = aiohttp.ClientSession(connector=connector, headers=self.feed_fetch_headers())
        return self._feed_session

    async def _get_curl_session(self) -> CurlAsyncSession:
        """复用模拟真实 Chrome TLS/JA3 指纹的 curl_cffi 异步会话，提升静态正文直取成功率。"""
        if self._curl_session is None:
            self._curl_session = CurlAsyncSession(impersonate="chrome", max_clients=20)
        return self._curl_session

    async def close_http_session(self) -> None:
        """关闭全部 HTTP 客户端会话。"""
        for attr in ("_http_session", "_feed_session"):
            sess = getattr(self, attr, None)
            if sess is not None and not sess.closed:
                try:
                    await sess.close()
                except Exception:
                    pass
            setattr(self, attr, None)
        if self._curl_session is not None:
            try:
                await self._curl_session.close()
            except Exception:
                pass
            self._curl_session = None

    async def close(self) -> None:
        """应用退出时统一关闭全部网络会话与复用 Playwright 浏览器池。"""
        await self.close_http_session()
        await browser_pool.close()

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
        - 使用诚实的订阅客户端 UA 与 XML/JSON Accept 头，避免无浏览器 TLS 指纹伪装 Chrome UA 时被 WAF 误拦。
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
        return is_blocked_or_interstitial_content(text, final_url)

    def _content_min_length(self) -> int:
        """读取当前配置下可接受的正文最小长度阈值。"""
        return max(10, int(getattr(get_settings(), "CRAWLER_CONTENT_MIN_LENGTH", MIN_CONTENT_LENGTH) or MIN_CONTENT_LENGTH))

    def _source_fetch_timeout(self) -> aiohttp.ClientTimeout:
        """返回新闻源列表请求超时配置。"""
        timeout_seconds = max(20.0, float(getattr(get_settings(), "CRAWLER_FETCH_TIMEOUT_SECONDS", 45.0) or 45.0))
        return aiohttp.ClientTimeout(total=timeout_seconds)

    def _normalize_content_text(
        self,
        text: str,
        max_length: int = 60000,
        min_length: Optional[int] = None,
    ) -> Optional[str]:
        if min_length is None:
            min_length = self._content_min_length()
        return normalize_article_text(text, max_length=max_length, min_length=min_length)

    def _extract_article_text(self, html: str, url: str = "") -> Optional[str]:
        """统一使用 JSON-LD/SSR -> Trafilatura -> BS4 语义兜底管线抽取正文。"""
        extracted = extract_article_content(html, url=url, min_length=self._content_min_length())
        return extracted.text if extracted is not None else None

    async def _fetch_light_bytes_curl(
        self,
        target_url: str,
        *,
        enforce_public_url: bool = False,
        timeout_seconds: float = 12.0,
    ) -> Optional[tuple[bytes, str, str]]:
        """
        输入:
        - `target_url`: 已校验 http/https 的目标地址
        - `enforce_public_url`: 是否在每一跳重定向强制做公网 SSRF 校验
        - `timeout_seconds`: 单次请求超时秒数

        输出:
        - `(body_bytes, content_type, final_url)`；失败、非 200 或超限返回 None

        作用:
        - 使用 `curl_cffi` 模拟真实 Chrome TLS 指纹流式抓取 HTML，绕过多数基础 WAF 403 且严格限制响应体大小防 OOM。
        """
        current_url = target_url
        session = await self._get_curl_session()
        headers = {
            "Accept": DEFAULT_HEADERS["Accept"],
            "Accept-Language": DEFAULT_HEADERS["Accept-Language"],
        }

        for _ in range(5):
            resp = await session.get(
                current_url,
                headers=headers,
                allow_redirects=False,
                timeout=max(4.0, timeout_seconds),
                stream=True,
            )
            try:
                status = int(getattr(resp, "status_code", 0) or 0)
                if status in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("Location") or resp.headers.get("location")
                    if not location:
                        return None
                    next_url = validate_http_url(urljoin(current_url, str(location)))
                    if enforce_public_url:
                        next_url = await ensure_public_web_url(next_url)
                    current_url = next_url
                    continue

                if status != 200:
                    return None

                content_type = str(resp.headers.get("Content-Type") or resp.headers.get("content-type") or "")
                if content_type and not any(t in content_type.lower() for t in ("html", "xml", "text", "json")):
                    return None

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_content():
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_LIGHT_HTML_BYTES:
                        logger.debug(f"   ⚠️ [轻量抓取] 页面过大，回退浏览器: {current_url}")
                        return None
                    chunks.append(chunk)

                final_url = str(getattr(resp, "url", "") or current_url)
                return b"".join(chunks), content_type, final_url
            finally:
                try:
                    await resp.aclose()
                except Exception:
                    pass
        return None

    async def crawl_content_light(
        self,
        target_url: str,
        *,
        enforce_public_url: bool = False,
        timeout_seconds: float = 12.0,
    ) -> Optional[str]:
        """
        输入:
        - `target_url`: 新闻文章 URL
        - `enforce_public_url`: 是否强制校验公网 IP 防 SSRF
        - `timeout_seconds`: 超时秒数

        输出:
        - 清洗后的正文文本；未命中、被拦截或失败返回 None

        作用:
        - 优先使用 `curl_cffi`（Chrome TLS 指纹）抓 HTML 并交由 `JSON-LD/SSR -> Trafilatura -> BS4` 抽取正文，
          将绝大多数静态新闻拦截在浏览器层之外，大幅节省 CPU/内存并提高抽取准确率。
        """
        try:
            current_url = validate_http_url(target_url)
            if enforce_public_url:
                current_url = await ensure_public_web_url(current_url)

            fetched = await self._fetch_light_bytes_curl(
                current_url,
                enforce_public_url=enforce_public_url,
                timeout_seconds=timeout_seconds,
            )
            if fetched is None:
                return None

            body, content_type, final_url = fetched
            html = self._decode_response_body(body, content_type)
            extracted = extract_article_content(html, url=final_url, min_length=self._content_min_length())
            if extracted is None:
                return None
            logger.debug(f"   ⚡ [静态直取:{extracted.method}] 命中正文 ({len(extracted.text)}字): {final_url}")
            return extracted.text
        except Exception as e:
            logger.debug(f"   ⚠️ [轻量抓取] 失败，回退浏览器: {target_url} ({e})")
            return None

    def _get_sources_path_candidates(self) -> List[Path]:
        """兼容 `data/` 与项目根目录两种新闻源配置放置方式。"""
        return [
            BASE_DIR / "data" / self.sources_file,
            BASE_DIR / self.sources_file,
        ]

    def load_sources(self) -> List[Dict[str, Any]]:
        """从配置文件读取新闻源列表（每项包含 name/weight/address/enabled）。"""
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
        if not summary:
            return summary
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
        """统一做空值、域名黑名单过滤、URL 规范化与发布时间字段标准化。"""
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

    def _remember_feed_http_cache(self, url: str, headers: Any) -> None:
        """缓存新闻源响应的 ETag / Last-Modified，用于下一轮条件请求跳过未更新源。"""
        if not url or not headers:
            return
        etag = str(headers.get("ETag") or headers.get("etag") or "").strip()
        last_mod = str(headers.get("Last-Modified") or headers.get("last-modified") or "").strip()
        if not etag and not last_mod:
            return
        if len(self._feed_http_cache) >= MAX_FEED_HTTP_CACHE_ENTRIES and url not in self._feed_http_cache:
            oldest_key = next(iter(self._feed_http_cache))
            self._feed_http_cache.pop(oldest_key, None)
        self._feed_http_cache[url] = {"etag": etag, "last_modified": last_mod}

    async def fetch_and_parse(
        self,
        session: aiohttp.ClientSession,
        source: Dict[str, Any],
        prefix: str = "",
        *,
        record_health: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        输入:
        - `session`: aiohttp 会话
        - `source`: 新闻源配置字典
        - `prefix`: 日志序号前缀
        - `record_health`: 是否记录健康状态并启用 HTTP 304 条件缓存（测试源时传 False 强制拉取）

        输出:
        - 标准化后的新闻元信息列表

        作用:
        - 兼容 JSON API、RSS/XML 与 DOM 瘦身后的 AI 兜底解析；支持 ETag/Last-Modified 304 跳过未变化订阅源。
        """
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
            resp_headers: Any = None

            cond_headers: Dict[str, str] = {}
            if record_health and url:
                cached_meta = self._feed_http_cache.get(str(url))
                if cached_meta:
                    if cached_meta.get("etag"):
                        cond_headers["If-None-Match"] = cached_meta["etag"]
                    if cached_meta.get("last_modified"):
                        cond_headers["If-Modified-Since"] = cached_meta["last_modified"]

            get_kwargs: Dict[str, Any] = {"timeout": timeout}
            if cond_headers:
                get_kwargs["headers"] = cond_headers

            async with session.get(url, **get_kwargs) as resp:
                status_code = resp.status
                resp_headers = getattr(resp, "headers", None)
                if status_code == 304:
                    logger.debug(f"{log_prefix} ♻️ 新闻源未更新 (304 Not Modified): {name}")
                    _record(0, True, None)
                    return []
                if status_code == 200:
                    content_type = (resp_headers.get("Content-Type", "") if resp_headers else "").lower()
                    raw_bytes = await read_limited_bytes(resp, MAX_SOURCE_FEED_BYTES)

            # 对部分依赖特定 UA 的站点，在 403/404/406 时用备选 UA profile 单次回退重试
            if status_code in (403, 404, 406):
                alt_headers = self._alternate_feed_headers(session)
                async with session.get(url, timeout=timeout, headers=alt_headers) as retry_resp:
                    status_code = retry_resp.status
                    resp_headers = getattr(retry_resp, "headers", None)
                    if status_code == 200:
                        content_type = (resp_headers.get("Content-Type", "") if resp_headers else "").lower()
                        raw_bytes = await read_limited_bytes(retry_resp, MAX_SOURCE_FEED_BYTES)

            if status_code != 200:
                logger.error(f"抓取失败 {name}: HTTP {status_code}")
                _record(0, False, f"HTTP {status_code}")
                return []

            if record_health and url and resp_headers:
                self._remember_feed_http_cache(str(url), resp_headers)

            text = self._decode_response_body(raw_bytes, content_type)

            items: List[Dict[str, Any]] = []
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
                                rel = le.get("rel") or ""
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
                compact_payload = compact_html_for_ai_extraction(text, max_chars=12000)
                extracted_items = await ai_service.extract_news_info(compact_payload)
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
        """复用共享订阅源连接池并发抓取配置源；跳过熔断冷却源并隔离单源异常。"""
        logger.info("🕷️ 开始全网抓取 (基于配置源)...")
        sources = self.load_sources()
        if not sources:
            logger.warning("没有加载到任何新闻源，请检查 news_sources.json")
            return []

        all_news: List[Dict[str, Any]] = []
        session = await self._get_feed_session()
        enabled_sources = [src for src in sources if src.get("enabled", True)]
        total_sources = len(enabled_sources)

        async def fetch_wrapper(idx: int, src: Dict[str, Any]):
            src_key = str(src.get("address") or src.get("name") or "")
            skip, cooldown_until = source_health_service.should_skip_source(src_key)
            if skip:
                logger.info(f"   ⏭️ ({idx}/{total_sources}) 跳过冷却中新闻源: {src.get('name')} (至 {cooldown_until})")
                return []
            return await self.fetch_and_parse(session, src, prefix=f"({idx}/{total_sources})")

        tasks = [fetch_wrapper(i, src) for i, src in enumerate(enabled_sources, 1)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for idx, res in enumerate(results):
            if isinstance(res, Exception):
                src_name = enabled_sources[idx].get("name") if idx < len(enabled_sources) else "未知源"
                logger.warning(f"   ⚠️ 新闻源抓取异常已隔离 ({src_name}): {res}")
                continue
            all_news.extend(res)

        return all_news

    async def save_raw_news(self, news_list: List[Dict[str, Any]]) -> None:
        """按关键词过滤/去重后，将新闻写入数据库，并保证 URL 唯一。"""
        if not news_list:
            return

        current_settings = get_settings()
        follow_keywords = current_settings.FOLLOW_KEYWORDS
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

                            if max_sim >= current_settings.FOLLOW_KEYWORDS_THRESHOLD:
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

                    soup = BeautifulSoup(html, "lxml")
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

    async def _fetch_with_browser_pool(
        self,
        safe_url: str,
        *,
        enforce_public_url: bool = False,
        remaining_seconds: Optional[float] = None,
    ) -> Optional[ExtractedArticle]:
        """调用复用 Playwright 浏览器池在单次加载内完成快慢双阶段正文抽取。"""
        return await browser_pool.fetch_article(
            safe_url,
            enforce_public_url=enforce_public_url,
            remaining_seconds=remaining_seconds,
            min_length=self._content_min_length(),
        )

    async def crawl_content(
        self,
        target_url: str,
        *,
        enforce_public_url: bool = False,
        bypass_strategy_cache: bool = False,
    ) -> Optional[str]:
        """
        输入:
        - `target_url`: 目标页面 URL
        - `enforce_public_url`: 是否强制校验公网地址并拦截重定向/子请求 SSRF
        - `bypass_strategy_cache`: 是否忽略域名冷却/路由缓存（用于手动或重试强制刷新）

        输出:
        - 清洗后的正文文本；失败返回 None

        作用:
        - 统一编排「域名策略路由 -> curl_cffi+Trafilatura 静态直取 -> 复用 Playwright 单次加载双阶段提取」，
          避免重复冷启双浏览器与无效反爬重试，降低资源消耗并提高抽取准确率。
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

            strategy = "unknown" if bypass_strategy_cache else domain_strategy_cache.get_mode(safe_url)
            if strategy == "blocked":
                logger.debug(f"   ⏭️ [域名冷却] 跳过近期持续拦截域名: {safe_url}")
                return None

            total_budget = max(
                15.0,
                float(getattr(get_settings(), "CRAWLER_FETCH_TIMEOUT_SECONDS", 45.0) or 45.0) - 3.0,
            )
            deadline = time.monotonic() + total_budget

            tried_http = False
            if strategy != "browser_required":
                tried_http = True
                light_budget = min(12.0, max(4.0, deadline - time.monotonic()))
                light_content = await self.crawl_content_light(
                    safe_url,
                    enforce_public_url=enforce_public_url,
                    timeout_seconds=light_budget,
                )
                if light_content:
                    domain_strategy_cache.record_http_success(safe_url)
                    return light_content
                domain_strategy_cache.record_http_miss(safe_url)

            rem = deadline - time.monotonic()
            if rem <= 3.5:
                return None

            article = await self._fetch_with_browser_pool(
                safe_url,
                enforce_public_url=enforce_public_url,
                remaining_seconds=rem,
            )
            if article is not None:
                domain_strategy_cache.record_browser_success(safe_url, after_http_miss=tried_http)
                logger.debug(f"   🌐 [浏览器池:{article.method}] 命中正文 ({len(article.text)}字): {safe_url}")
                return article.text

            domain_strategy_cache.record_blocked_or_empty(safe_url)
            return None

        return await concurrency_service.run_crawler(do_crawl)


crawler_service = CrawlerService()
