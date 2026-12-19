# 本文件用于提供异步重试工具，集中处理外部服务短暂不可用的补救逻辑。

from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable, Optional, Tuple, Type, TypeVar

from app.core.logger import setup_logger

logger = setup_logger("RetryUtils")

T = TypeVar("T")


class NonRetryableError(Exception):
    """标识永久性失败（如 404/403/登录墙/配置缺失/非法 URL），触发后立即终止重试。"""


async def retry_async_result(
    func: Callable[[], Awaitable[Optional[T]]],
    *,
    attempts: int = 2,
    delay_seconds: float = 3.0,
    per_attempt_timeout_seconds: Optional[float] = None,
    min_valid_length: int = 1,
    label: str = "异步任务",
    before_retry: Optional[Callable[[int], Awaitable[None]]] = None,
    non_retryable_exceptions: Tuple[Type[BaseException], ...] = (NonRetryableError, ValueError),
    use_backoff: bool = False,
) -> Optional[T]:
    """
    输入:
    - `func`: 返回可选结果的异步函数
    - `attempts`: 最大尝试次数
    - `delay_seconds`: 失败后基础等待秒数
    - `per_attempt_timeout_seconds`: 单次尝试硬超时秒数
    - `min_valid_length`: 字符串结果的最小有效长度
    - `label`: 日志标签
    - `before_retry`: 每次重试前执行的异步钩子，参数为下一次尝试序号
    - `non_retryable_exceptions`: 不可重试异常类型元组
    - `use_backoff`: 是否对重试延迟施加指数退避与抖动

    输出:
    - 第一个有效结果；全部失败时返回 None

    作用:
    - 对正文抓取等外部 I/O 做受控重试，遇到永久错误立即中止，避免无效阻塞和重试风暴。
    """

    total_attempts = max(1, attempts)
    for attempt in range(total_attempts):
        try:
            if per_attempt_timeout_seconds and per_attempt_timeout_seconds > 0:
                result = await asyncio.wait_for(func(), timeout=per_attempt_timeout_seconds)
            else:
                result = await func()
            if isinstance(result, str):
                if len(result.strip()) >= min_valid_length:
                    return result
            elif result is not None:
                return result
        except non_retryable_exceptions as exc:
            logger.warning(f"{label}遇到不可重试错误，直接跳过: {exc}")
            return None
        except asyncio.TimeoutError:
            logger.warning(f"{label}第 {attempt + 1}/{total_attempts} 次超时: 超过 {per_attempt_timeout_seconds:g} 秒")
        except Exception as exc:
            logger.warning(f"{label}第 {attempt + 1}/{total_attempts} 次失败: {exc}")

        if attempt < total_attempts - 1:
            wait_seconds = delay_seconds
            if use_backoff and delay_seconds > 0:
                wait_seconds = min(delay_seconds * (2 ** attempt) * random.uniform(0.85, 1.15), 60.0)
            logger.info(f"{label}将在 {wait_seconds:g} 秒后重试一次")
            if before_retry is not None:
                try:
                    await before_retry(attempt + 2)
                except Exception as exc:
                    logger.warning(f"{label}重试前钩子执行失败: {exc}")
            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)

    logger.warning(f"{label}已尝试 {total_attempts} 次仍未获得有效结果，跳过")
    return None
