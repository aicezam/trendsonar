"""
本文件用于执行管理端配置的自定义 HTTP 智能体工具，并提供模板渲染、SSRF 校验与响应裁剪。
主要函数:
- `execute_custom_http_tool`: 安全执行单个自定义 HTTP 工具并返回受控结果
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any, Dict, Optional
from urllib.parse import quote, urljoin, urlparse

import aiohttp

from app.core.logger import setup_logger
from app.utils.agent_tool_config import load_custom_agent_tools
from app.utils.agent_web import ensure_public_web_url, read_limited_bytes

logger = setup_logger("AgentCustomTool")

CUSTOM_TOOL_TIMEOUT_SECONDS = 20
CUSTOM_TOOL_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
CUSTOM_TOOL_MAX_RESPONSE_CHARS = 12000
CUSTOM_TOOL_MAX_FIELD_CHARS = 1500
CUSTOM_TOOL_MAX_OBJECT_KEYS = 80
CUSTOM_TOOL_MAX_ITEMS = 20


def _safe_limit(value: Any, *, default: int, minimum: int = 1, maximum: int = 100) -> int:
    """
    输入:
    - `value`: 原始数量配置或入参
    - `default`/`minimum`/`maximum`: 默认值与上下界

    输出:
    - 经过范围裁剪后的整数

    作用:
    - 约束自定义工具超时和条目返回数量。
    """

    try:
        raw = int(value or default)
    except (TypeError, ValueError):
        raw = default
    return max(minimum, min(raw, maximum))


def _render_template_value(value: Any, args: Dict[str, Any]) -> Any:
    """
    输入:
    - `value`: 自定义工具执行器中的模板值
    - `args`: 工具调用参数

    输出:
    - 用参数替换后的值

    作用:
    - 支持在 URL、查询参数、请求体和请求头中使用 `{name}` 形式引用工具入参。
    """

    if isinstance(value, str):
        try:
            template_args = defaultdict(str, {key: "" if val is None else val for key, val in args.items()})
            return value.format_map(template_args)
        except Exception:
            return value
    if isinstance(value, list):
        return [_render_template_value(item, args) for item in value]
    if isinstance(value, dict):
        return {str(key): _render_template_value(item, args) for key, item in value.items()}
    return value


def _drop_empty_values(data: Any) -> Any:
    """
    输入:
    - `data`: 字典、列表或普通值

    输出:
    - 删除空字符串和空值后的结构

    作用:
    - 避免把可选参数的空值发送给外部 HTTP 接口。
    """

    if isinstance(data, dict):
        return {
            key: _drop_empty_values(value)
            for key, value in data.items()
            if value not in (None, "")
        }
    if isinstance(data, list):
        return [_drop_empty_values(item) for item in data if item not in (None, "")]
    return data


async def ensure_safe_custom_tool_url(url: str, *, template_url: str = "") -> str:
    """
    输入:
    - `url`: 模板渲染后的完整 URL
    - `template_url`: 原始 URL 模板

    输出:
    - 校验通过的公开 HTTP(S) URL

    作用:
    - 复用 `ensure_public_web_url`（支持 `SSRF_ALLOWLIST`）拦截内网/回环/云元数据地址，
      并确保 URL 模板渲染后主机名未被 LLM 参数覆盖篡改。
    """

    clean_url = await ensure_public_web_url(url, respect_allowlist=True)
    if template_url:
        raw_parsed = urlparse(str(template_url).strip())
        final_parsed = urlparse(clean_url)
        if (
            raw_parsed.hostname
            and "{" not in raw_parsed.hostname
            and raw_parsed.hostname.lower() != (final_parsed.hostname or "").lower()
        ):
            raise ValueError("不允许通过参数篡改自定义工具的目标主机")
    return clean_url


def _extract_result_path(data: Any, path: str) -> Any:
    """
    输入:
    - `data`: HTTP 响应 JSON
    - `path`: 点号分隔路径，例如 `results`

    输出:
    - 路径对应的数据，路径不存在时返回原数据

    作用:
    - 让自定义工具可以从外部接口响应中截取主要结果数组。
    """

    current = data
    for part in [item for item in str(path or "").split(".") if item]:
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return data
        else:
            return data
        if current is None:
            return data
    return current


def _compact_custom_tool_result(
    data: Any,
    *,
    result_path: str = "",
    item_fields: Optional[list[str]] = None,
    limit: int = 10,
) -> Any:
    """
    输入:
    - `data`: 外部 HTTP 接口响应
    - `result_path`: 可选结果路径
    - `item_fields`: 可选字段白名单
    - `limit`: 数组返回上限

    输出:
    - 控制体积后的工具结果

    作用:
    - 减少自定义工具返回给智能体的 token 体积。
    """

    def truncate_value(value: Any) -> Any:
        if isinstance(value, str):
            return value[:CUSTOM_TOOL_MAX_FIELD_CHARS] if len(value) > CUSTOM_TOOL_MAX_FIELD_CHARS else value
        if isinstance(value, list):
            return [truncate_value(item) for item in value[:safe_limit]]
        if isinstance(value, dict):
            return {
                str(key): truncate_value(item)
                for key, item in list(value.items())[:CUSTOM_TOOL_MAX_OBJECT_KEYS]
            }
        return value

    selected = _extract_result_path(data, result_path) if result_path else data
    safe_limit = _safe_limit(limit, default=10, maximum=CUSTOM_TOOL_MAX_ITEMS)
    fields = [str(field) for field in (item_fields or []) if str(field).strip()]
    if isinstance(selected, list):
        rows = selected[:safe_limit]
        if fields:
            return [
                {field: truncate_value(item.get(field)) for field in fields if isinstance(item, dict) and field in item}
                if isinstance(item, dict)
                else truncate_value(item)
                for item in rows
            ]
        return truncate_value(rows)
    if isinstance(selected, dict) and fields:
        return {field: truncate_value(selected.get(field)) for field in fields if field in selected}
    return truncate_value(selected)


def _build_custom_tool_args(tool: Dict[str, Any], args: Dict[str, Any]) -> Dict[str, Any]:
    """
    输入:
    - `tool`: 自定义工具配置
    - `args`: 调用方显式传入的参数

    输出:
    - 已合并参数默认值的调用参数

    作用:
    - 让管理端配置的参数默认值在智能体调用时同样生效，避免 URL 模板缺少必填默认参数。
    """

    parameters = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {}
    defaults = {
        key: meta.get("default")
        for key, meta in parameters.items()
        if isinstance(meta, dict) and "default" in meta
    }
    merged = dict(defaults)
    if isinstance(args, dict):
        merged.update(args)
    return merged


async def execute_custom_http_tool(*, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """
    输入:
    - `tool_name`: 自定义工具名称
    - `args`: 智能体或管理端传入的工具参数

    输出:
    - 外部 HTTP 工具执行结果字典

    作用:
    - 在 URL 参数编码、SSRF 防护、重定向逐跳校验与响应体积上限保护下执行自定义 HTTP 工具。
    """

    clean_name = str(tool_name or "").strip()
    tool = next((item for item in load_custom_agent_tools() if item.get("name") == clean_name), None)
    if not tool:
        return {"ok": False, "message": "自定义工具不存在"}
    if tool.get("enabled") is False:
        return {"ok": False, "message": "自定义工具已停用"}

    executor = tool.get("executor") if isinstance(tool.get("executor"), dict) else {}
    if not executor:
        return {"ok": False, "message": "自定义工具缺少 executor 执行器配置"}
    executor_type = str(executor.get("type") or "http").strip().lower()
    if executor_type != "http":
        return {"ok": False, "message": f"暂不支持的自定义工具执行器类型: {executor_type}"}

    method = str(executor.get("method") or "GET").strip().upper()
    if method not in {"GET", "POST"}:
        return {"ok": False, "message": "自定义 HTTP 工具只支持 GET/POST"}

    raw_args = _build_custom_tool_args(tool, args if isinstance(args, dict) else {})
    url_encoded_args = {k: quote(str(v), safe="") if v is not None else "" for k, v in raw_args.items()}
    template_url = str(executor.get("url") or "")
    rendered_url = _render_template_value(template_url, url_encoded_args)
    try:
        url = await ensure_safe_custom_tool_url(str(rendered_url), template_url=template_url)
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}

    query_params = _drop_empty_values(_render_template_value(executor.get("query") or {}, raw_args))
    headers = _drop_empty_values(_render_template_value(executor.get("headers") or {}, raw_args))
    body = _drop_empty_values(_render_template_value(executor.get("body") or {}, raw_args))
    result_path = str(executor.get("result_path") or "")
    item_fields = executor.get("item_fields") if isinstance(executor.get("item_fields"), list) else []
    limit_value = raw_args.get("limit") or executor.get("limit") or 10
    timeout_seconds = _safe_limit(
        executor.get("timeout", CUSTOM_TOOL_TIMEOUT_SECONDS),
        default=CUSTOM_TOOL_TIMEOUT_SECONDS,
        maximum=60,
    )

    started = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=timeout_seconds, sock_connect=10, sock_read=timeout_seconds)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            current_url = url
            resp_status = 0
            raw_bytes = b""
            resp_charset = "utf-8"
            for _ in range(4):
                if method == "POST":
                    response_ctx = session.post(
                        current_url,
                        params=query_params,
                        json=body or None,
                        headers=headers or None,
                        allow_redirects=False,
                    )
                else:
                    response_ctx = session.get(
                        current_url,
                        params=query_params,
                        headers=headers or None,
                        allow_redirects=False,
                    )
                async with response_ctx as resp:
                    if resp.status in {301, 302, 303, 307, 308} and resp.headers.get("Location"):
                        next_url = urljoin(current_url, resp.headers["Location"])
                        current_url = await ensure_safe_custom_tool_url(next_url)
                        query_params = {}
                        continue
                    resp_status = resp.status
                    resp_charset = resp.charset or "utf-8"
                    raw_bytes = await read_limited_bytes(resp, CUSTOM_TOOL_MAX_RESPONSE_BYTES)
                    break

            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            text = raw_bytes.decode(resp_charset, errors="replace")
            try:
                payload: Any = json.loads(text)
            except Exception:
                payload = text[:CUSTOM_TOOL_MAX_RESPONSE_CHARS]
            compact = _compact_custom_tool_result(
                payload,
                result_path=result_path,
                item_fields=item_fields,
                limit=_safe_limit(limit_value, default=10, maximum=CUSTOM_TOOL_MAX_ITEMS),
            )
            serialized = json.dumps(compact, ensure_ascii=False, default=str)
            if len(serialized) > CUSTOM_TOOL_MAX_RESPONSE_CHARS:
                compact = serialized[:CUSTOM_TOOL_MAX_RESPONSE_CHARS] + "...(已截断)"
            return {
                "ok": 200 <= resp_status < 300,
                "tool": clean_name,
                "status": resp_status,
                "elapsed_ms": elapsed_ms,
                "items": compact if isinstance(compact, list) else None,
                "data": None if isinstance(compact, list) else compact,
            }
    except Exception as exc:
        logger.warning(f"自定义工具执行失败: tool={clean_name}, url={url}, error={exc}")
        return {"ok": False, "tool": clean_name, "message": "外部工具请求失败，请检查配置"}
