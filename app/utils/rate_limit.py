"""
本文件提供轻量级进程内滑动窗口限流器，用于保护公开可触发高成本 AI/抓取任务的接口。
主要类与函数:
- `SlidingWindowRateLimiter`: 带容量上限与过期淘汰的滑动窗口限流器
- `enforce_rate_limit`: 在 FastAPI 路由中校验客户端请求速率，超限时抛出 429 异常
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict

from fastapi import HTTPException, Request, status

from app.services.admin_service import get_admin_client_key, is_admin_request


class SlidingWindowRateLimiter:
    """
    输入:
    - `max_keys`: 内存最多保留的客户端键数量（超出时清理过期键并按 FIFO 淘汰）

    输出:
    - 线程安全的限流器实例

    作用:
    - 限制未认证客户端高频触发高成本 AI 生成、网页抓取或生图接口，防止额度耗尽与 DoS
    """

    def __init__(self, max_keys: int = 2000) -> None:
        self._max_keys = max(100, int(max_keys))
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def _prune_expired(self, now: float, max_window: float) -> None:
        expired = [
            key
            for key, bucket in self._buckets.items()
            if not bucket or (now - bucket[-1]) > max_window
        ]
        for key in expired:
            self._buckets.pop(key, None)

        while len(self._buckets) >= self._max_keys:
            oldest_key = next(iter(self._buckets))
            self._buckets.pop(oldest_key, None)

    def allow(self, key: str, *, limit: int, window_seconds: int) -> bool:
        """
        输入:
        - `key`: 限流键（如 `scope:client_ip`）
        - `limit`: 窗口期内允许的最大请求数
        - `window_seconds`: 统计窗口秒数

        输出:
        - 是否放行本次请求

        作用:
        - 原子检查并记录一次访问时间戳，超过上限时返回 False
        """

        now = time.monotonic()
        with self._lock:
            if len(self._buckets) >= self._max_keys and key not in self._buckets:
                self._prune_expired(now, float(window_seconds))

            bucket = self._buckets.setdefault(key, deque())
            cutoff = now - float(window_seconds)
            while bucket and bucket[0] < cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                return False

            bucket.append(now)
            return True

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


def enforce_rate_limit(
    request: Request,
    *,
    scope: str,
    limit: int,
    window_seconds: int,
    bypass_admin: bool = True,
) -> None:
    """
    输入:
    - `request`: FastAPI 请求对象
    - `scope`: 业务限流命名空间（如 `generate_summary`、`agent_chat`）
    - `limit`: 窗口期内允许的最大请求数
    - `window_seconds`: 窗口期秒数
    - `bypass_admin`: 已登录管理员是否豁免限流

    输出:
    - 无；超限时抛出 `HTTPException(429)`

    作用:
    - 统一为公开高成本接口提供抗刷与防滥用保护
    """

    if bypass_admin and is_admin_request(request):
        return

    client_key = get_admin_client_key(request)
    if not rate_limiter.allow(f"{scope}:{client_key}", limit=limit, window_seconds=window_seconds):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="请求过于频繁，请稍后再试",
        )
