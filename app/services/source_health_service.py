"""
本文件用于记录新闻源抓取和测试健康状态，并提供熔断退避判断，便于管理后台展示最近一次加载、失败原因和测试结果。
主要类/对象:
- `SourceHealthService`: 带内存缓存、线程锁、原子写盘与熔断退避的新闻源健康状态服务
- `source_health_service`: 服务单例
"""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import BASE_DIR
from app.core.logger import logger

_CIRCUIT_OPEN_THRESHOLD = 5
_CIRCUIT_BASE_COOLDOWN_MINUTES = 30
_CIRCUIT_MAX_COOLDOWN_MINUTES = 360


class SourceHealthService:
    """
    输入:
    - 新闻源状态文件路径

    输出:
    - 新闻源健康状态快照与熔断放行决策

    作用:
    - 使用内存缓存 + 线程锁 + 临时文件原子替换维护 `source_health.json`，避免并发读写损坏或清空数据，
      并对连续失败的新闻源实施指数冷却退避。
    """

    def __init__(self) -> None:
        self.path = BASE_DIR / "data" / "source_health.json"
        self._lock = threading.Lock()
        self._cache: Optional[Dict[str, Any]] = None
        self._loaded_mtime: Optional[float] = None
        self._corrupted_file_detected: bool = False

    def _load_unlocked(self) -> Dict[str, Any]:
        if not self.path.exists():
            self._cache = {}
            self._loaded_mtime = None
            self._corrupted_file_detected = False
            return self._cache

        try:
            current_mtime = self.path.stat().st_mtime
        except OSError:
            current_mtime = None

        if self._cache is not None and current_mtime == self._loaded_mtime:
            return self._cache

        try:
            raw_text = self.path.read_text(encoding="utf-8") or "{}"
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("source_health.json 顶层不是 JSON 对象")
            self._cache = parsed
            self._loaded_mtime = current_mtime
            self._corrupted_file_detected = False
            return self._cache
        except Exception as e:
            logger.error(f"读取新闻源健康状态失败（已保留备份，不会覆盖清空）: {e}")
            self._corrupted_file_detected = True
            try:
                backup = self.path.with_suffix(f".corrupted.{int(time.time())}.json")
                if not backup.exists():
                    backup.write_bytes(self.path.read_bytes())
            except Exception:
                pass
            if self._cache is None:
                self._cache = {}
            return self._cache

    def _save_unlocked(self, data: Dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_name(f".{self.path.name}.{os.getpid()}.{time.time_ns()}.tmp")
            payload = json.dumps(data, ensure_ascii=False, indent=2)
            with tmp_path.open("w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
            self._cache = data
            try:
                self._loaded_mtime = self.path.stat().st_mtime
            except OSError:
                self._loaded_mtime = None
            self._corrupted_file_detected = False
        except Exception as e:
            logger.error(f"保存新闻源健康状态失败: {e}")
            try:
                if "tmp_path" in locals() and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    def get_status(self, key: str) -> Dict[str, Any]:
        """查询单个新闻源的健康状态快照。"""
        with self._lock:
            return copy.deepcopy(self._load_unlocked().get(key, {}))

    def get_all_statuses(self) -> Dict[str, Any]:
        """批量查询所有新闻源的健康状态快照。"""
        with self._lock:
            return copy.deepcopy(self._load_unlocked())

    def should_skip_source(self, key: str, *, now: Optional[datetime] = None) -> tuple[bool, Optional[str]]:
        """
        输入:
        - `key`: 新闻源唯一键
        - `now`: 当前时间（可选，便于单元测试）

        输出:
        - `(是否跳过抓取, 冷却截止时间说明)`

        作用:
        - 对连续失败达到阈值的失效新闻源实施指数冷却退避（30m -> 60m -> 120m -> 240m -> 360m），
          到点后自动半开放行一次探测，避免死源每轮拖慢全网抓取。
        """

        current = now or datetime.now()
        with self._lock:
            item = self._load_unlocked().get(key) or {}
        cooldown_until_raw = item.get("cooldown_until")
        if not cooldown_until_raw:
            return False, None
        try:
            cooldown_until = datetime.fromisoformat(str(cooldown_until_raw))
        except ValueError:
            return False, None
        if current < cooldown_until:
            return True, cooldown_until.isoformat(timespec="seconds")
        return False, None

    def record_fetch_result(
        self,
        key: str,
        *,
        name: str,
        count: int,
        ok: bool,
        error: Optional[str] = None,
    ) -> None:
        """
        输入:
        - `key`: 新闻源唯一键
        - `name`: 新闻源名称
        - `count`: 本次抓取数量
        - `ok`: 是否成功
        - `error`: 失败原因

        输出:
        - 无

        作用:
        - 记录自动或手动抓取结果，并在连续失败达到阈值时计算下一次退避冷却时间。
        """

        with self._lock:
            data = self._load_unlocked()
            item = dict(data.get(key) or {})
            now_dt = datetime.now()
            now_iso = now_dt.isoformat()
            failure_count = int(item.get("failure_count") or 0)
            cooldown_until: Optional[str] = None
            if ok:
                failure_count = 0
            else:
                failure_count += 1
                if failure_count >= _CIRCUIT_OPEN_THRESHOLD:
                    step = min(failure_count - _CIRCUIT_OPEN_THRESHOLD, 4)
                    cooldown_minutes = min(_CIRCUIT_BASE_COOLDOWN_MINUTES * (2 ** step), _CIRCUIT_MAX_COOLDOWN_MINUTES)
                    cooldown_until = (now_dt + timedelta(minutes=cooldown_minutes)).isoformat()

            item.update(
                {
                    "name": name,
                    "last_fetch_at": now_iso,
                    "last_fetch_count": count,
                    "last_fetch_status": "success" if ok else "failed",
                    "failure_count": failure_count,
                    "last_error": error,
                    "cooldown_until": cooldown_until,
                }
            )
            data[key] = item
            self._save_unlocked(data)

    def record_test_result(
        self,
        key: str,
        *,
        name: str,
        count: int,
        ok: bool,
        error: Optional[str] = None,
    ) -> None:
        """记录管理后台手动测试新闻源的结果，不干扰自动抓取的失败计数与熔断状态。"""
        with self._lock:
            data = self._load_unlocked()
            item = dict(data.get(key) or {})
            item.update(
                {
                    "name": name,
                    "last_test_at": datetime.now().isoformat(),
                    "last_test_count": count,
                    "last_test_status": "success" if ok else "failed",
                    "last_test_error": error,
                }
            )
            data[key] = item
            self._save_unlocked(data)


source_health_service = SourceHealthService()
