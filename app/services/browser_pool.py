"""
本文件提供进程内可复用的单一 Playwright 浏览器池与域名级抓取策略缓存。
主要类/对象:
- `DomainStrategyCache`: 按域名记忆静态可用/需浏览器渲染/反爬冷却状态，减少无效重试
- `PlaywrightBrowserPool`: 懒启动、空闲自动回收、拦截重型静态资源并在单次加载内完成快慢双阶段提取
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Optional
from urllib.parse import urlparse

from app.core.config import get_settings
from app.core.logger import setup_logger
from app.services.article_extractor import (
    ExtractedArticle,
    extract_article_content,
    is_blocked_or_interstitial_content,
)
from app.utils.agent_web import ensure_public_web_url, validate_http_url

logger = setup_logger("BrowserPool")

_BLOCKED_RESOURCE_TYPES = frozenset({"image", "media", "font", "stylesheet"})
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


@dataclass
class _DomainState:
    http_fail_streak: int = 0
    browser_success_after_http_fail: int = 0
    blocked_streak: int = 0
    mode: str = "unknown"  # unknown | http_ok | browser_required | blocked
    expires_at: float = 0.0


class DomainStrategyCache:
    """
    输入:
    - `max_domains`: 缓存域名数量上限
    - `ttl_seconds`: 单条域名策略有效期（默认 30 分钟）

    输出:
    - 域名路由决策（`unknown` / `http_ok` / `browser_required` / `blocked`）

    作用:
    - 避免已知必须 JS 渲染的域名重复经历 HTTP 失败等待，也避免持续反爬拦截的域名反复拉起浏览器耗尽超时。
    """

    def __init__(self, *, max_domains: int = 512, ttl_seconds: float = 1800.0) -> None:
        self._max_domains = max(32, max_domains)
        self._ttl_seconds = max(60.0, ttl_seconds)
        self._entries: OrderedDict[str, _DomainState] = OrderedDict()

    @staticmethod
    def extract_host(url: str) -> str:
        return (urlparse(str(url or "")).hostname or "").lower()

    def _get_valid(self, host: str) -> Optional[_DomainState]:
        if not host:
            return None
        state = self._entries.get(host)
        if state is None:
            return None
        if state.expires_at and time.monotonic() > state.expires_at:
            self._entries.pop(host, None)
            return None
        self._entries.move_to_end(host)
        return state

    def _upsert(self, host: str) -> _DomainState:
        state = self._get_valid(host)
        if state is None:
            state = _DomainState(expires_at=time.monotonic() + self._ttl_seconds)
            self._entries[host] = state
            while len(self._entries) > self._max_domains:
                self._entries.popitem(last=False)
        else:
            state.expires_at = time.monotonic() + self._ttl_seconds
        return state

    def get_mode(self, url: str) -> str:
        host = self.extract_host(url)
        state = self._get_valid(host)
        return state.mode if state is not None else "unknown"

    def record_http_success(self, url: str) -> None:
        host = self.extract_host(url)
        if not host:
            return
        state = self._upsert(host)
        state.http_fail_streak = 0
        state.blocked_streak = 0
        state.mode = "http_ok"

    def record_http_miss(self, url: str) -> None:
        host = self.extract_host(url)
        if not host:
            return
        state = self._upsert(host)
        state.http_fail_streak += 1

    def record_browser_success(self, url: str, *, after_http_miss: bool = False) -> None:
        host = self.extract_host(url)
        if not host:
            return
        state = self._upsert(host)
        state.blocked_streak = 0
        if after_http_miss:
            state.browser_success_after_http_fail += 1
            if state.browser_success_after_http_fail >= 2:
                state.mode = "browser_required"

    def record_blocked_or_empty(self, url: str) -> None:
        host = self.extract_host(url)
        if not host:
            return
        state = self._upsert(host)
        state.blocked_streak += 1
        if state.blocked_streak >= 3:
            state.mode = "blocked"
            state.expires_at = time.monotonic() + self._ttl_seconds

    def clear(self) -> None:
        self._entries.clear()


class PlaywrightBrowserPool:
    """
    输入:
    - `idle_ttl_seconds`: 浏览器空闲自动关闭时间（默认 120 秒）

    输出:
    - 提供复用的单 Chromium 浏览器抓取能力

    作用:
    - 用单一懒启动、空闲回收的 Chromium 实例替代每次请求冷启双浏览器，大幅降低内存峰值与抓取耗时。
    """

    def __init__(self, *, idle_ttl_seconds: float = 120.0) -> None:
        self._idle_ttl = max(30.0, idle_ttl_seconds)
        self._lock = asyncio.Lock()
        self._playwright = None
        self._browser = None
        self._active_pages = 0
        self._last_used_at = 0.0
        self._reaper_task: Optional[asyncio.Task] = None

    async def _ensure_browser(self):
        async with self._lock:
            if self._browser is not None:
                try:
                    if self._browser.is_connected():
                        self._last_used_at = time.monotonic()
                        return self._browser
                except Exception:
                    pass
                await self._close_unlocked()

            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    "--no-sandbox",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            self._last_used_at = time.monotonic()
            self._ensure_reaper_unlocked()
            logger.info("🌐 已启动复用 Playwright Chromium 实例")
            return self._browser

    def _ensure_reaper_unlocked(self) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        self._reaper_task = asyncio.create_task(self._idle_reaper_loop())

    async def _idle_reaper_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(30.0)
                async with self._lock:
                    if self._browser is None:
                        return
                    if self._active_pages == 0 and (time.monotonic() - self._last_used_at) >= self._idle_ttl:
                        logger.info("🧹 Playwright 浏览器空闲超时，自动回收释放内存")
                        await self._close_unlocked()
                        return
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.debug(f"Playwright 空闲回收协程异常: {e}")

    async def _close_unlocked(self) -> None:
        browser = self._browser
        playwright = self._playwright
        self._browser = None
        self._playwright = None
        if browser is not None:
            try:
                await asyncio.shield(asyncio.wait_for(browser.close(), timeout=6.0))
            except Exception:
                pass
        if playwright is not None:
            try:
                await asyncio.shield(asyncio.wait_for(playwright.stop(), timeout=6.0))
            except Exception:
                pass

    async def close(self) -> None:
        """应用退出或主动复位时安全关闭浏览器与回收协程。"""
        reaper = self._reaper_task
        self._reaper_task = None
        if reaper is not None and not reaper.done():
            reaper.cancel()
        async with self._lock:
            await self._close_unlocked()

    async def fetch_article(
        self,
        target_url: str,
        *,
        enforce_public_url: bool = False,
        remaining_seconds: Optional[float] = None,
        min_length: int = 50,
    ) -> Optional[ExtractedArticle]:
        """
        输入:
        - `target_url`: 目标文章 URL
        - `enforce_public_url`: 是否开启公网 SSRF 逐请求拦截
        - `remaining_seconds`: 当前抓取剩余时间预算（秒）
        - `min_length`: 最小正文有效长度

        输出:
        - `ExtractedArticle` 或 None

        作用:
        - 复用单 Chromium 实例创建隔离 Context，拦截图片/字体/样式等静态资源，
          并在**单次页面导航内**先快速抽取，若不足再等待动态渲染并滚动后二次抽取，彻底避免重复加载。
        """
        safe_url = validate_http_url(target_url)
        if enforce_public_url:
            safe_url = await ensure_public_web_url(safe_url)

        current_settings = get_settings()
        fast_wait = max(0.3, min(3.0, float(getattr(current_settings, "CRAWLER_FAST_WAIT_SECONDS", 1.5) or 1.5)))
        dynamic_wait = max(
            fast_wait,
            min(6.0, float(getattr(current_settings, "CRAWLER_DYNAMIC_WAIT_SECONDS", 6.0) or 6.0)),
        )
        configured_timeout = max(8000, int(getattr(current_settings, "CRAWLER_PAGE_TIMEOUT_MS", 60000) or 60000))
        budget = remaining_seconds if remaining_seconds is not None else 25.0
        if budget <= 3.0:
            return None

        deadline = time.monotonic() + budget
        nav_timeout_ms = min(configured_timeout, max(4000, int((budget - fast_wait - 2.0) * 1000)))

        browser = await self._ensure_browser()
        context = None
        self._active_pages += 1
        try:
            context = await browser.new_context(
                user_agent=_BROWSER_HEADERS["User-Agent"],
                locale="zh-CN",
                extra_http_headers={
                    "Accept": _BROWSER_HEADERS["Accept"],
                    "Accept-Language": _BROWSER_HEADERS["Accept-Language"],
                },
            )
            page = await context.new_page()

            async def _route_handler(route) -> None:
                req = route.request
                if req.resource_type in _BLOCKED_RESOURCE_TYPES:
                    await route.abort("blockedbyclient")
                    return
                if enforce_public_url:
                    try:
                        await ensure_public_web_url(req.url)
                    except Exception:
                        await route.abort("blockedbyclient")
                        return
                await route.continue_()

            await page.route("**/*", _route_handler)

            await page.goto(safe_url, wait_until="domcontentloaded", timeout=nav_timeout_ms)
            await page.wait_for_timeout(int(fast_wait * 1000))

            # 第一阶段：快速抽取（单次加载内直接复用）
            html = await page.content()
            final_url = page.url or safe_url
            extracted = extract_article_content(html, url=final_url, min_length=min_length)
            if extracted is not None:
                return ExtractedArticle(text=extracted.text, method=f"playwright:{extracted.method}")

            # 若第一阶段已明确落在登录墙或拦截页，直接放弃，不浪费动态等待时间
            if is_blocked_or_interstitial_content("", final_url):
                return None

            # 第二阶段：同一页面内补等动态脚本与轻度滚动，避免二次 goto
            extra_wait = max(0.0, dynamic_wait - fast_wait)
            rem = deadline - time.monotonic()
            if extra_wait > 0.2 and rem > 2.5:
                actual_wait = min(extra_wait, rem - 1.5)
                try:
                    await page.evaluate("window.scrollTo(0, Math.min(document.body.scrollHeight, 1200))")
                except Exception:
                    pass
                await page.wait_for_timeout(int(actual_wait * 1000))
                html_dyn = await page.content()
                final_url_dyn = page.url or safe_url
                extracted_dyn = extract_article_content(html_dyn, url=final_url_dyn, min_length=min_length)
                if extracted_dyn is not None:
                    return ExtractedArticle(text=extracted_dyn.text, method=f"playwright_dyn:{extracted_dyn.method}")

            return None
        except Exception as e:
            logger.debug(f"   ⚠️ [Playwright池] 抓取失败: {target_url} ({e})")
            return None
        finally:
            self._active_pages = max(0, self._active_pages - 1)
            self._last_used_at = time.monotonic()
            if context is not None:
                try:
                    await asyncio.shield(asyncio.wait_for(context.close(), timeout=5.0))
                except Exception:
                    pass


domain_strategy_cache = DomainStrategyCache()
browser_pool = PlaywrightBrowserPool()
