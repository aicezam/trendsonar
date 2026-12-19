"""
本文件提供大模型结构化 JSON 输出的健壮提取、布尔解析与字段归一化工具，
用于统一替代各业务方法中的脆弱字符串切片与 `bool("false") == True` 陷阱。
主要函数:
- `parse_bool_value`: 安全解析多种中英文布尔表示
- `extract_json_value`: 不依赖 Markdown 代码块围栏，从 LLM 输出中提取并校验目标类型的 JSON 对象/数组
- `normalize_sentiment_result`: 校验并规范化单条情感分析结果
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union


_TRUE_STRINGS = {"true", "1", "yes", "y", "是", "通过", "有效", "匹配", "重复"}
_FALSE_STRINGS = {"false", "0", "no", "n", "否", "拒绝", "无效", "不匹配", "不重复"}
_VALID_SENTIMENT_LABELS = {"正面", "中立", "负面"}


def parse_bool_value(value: Any, *, default: bool = False) -> bool:
    """
    输入:
    - `value`: LLM 返回的任意候选布尔值（bool/int/float/str）
    - `default`: 无法识别时的安全默认值（建议严格采用 fail-closed 即 False）

    输出:
    - 规范化后的布尔结果

    作用:
    - 避免 Python 原生 `bool("false") == True` 导致聚类误合并、专题误匹配或低质放行。
    """

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
    return default


def extract_json_value(
    raw: Optional[str],
    expected_type: Union[Type[dict], Type[list], Tuple[Type[Any], ...]],
) -> Optional[Any]:
    """
    输入:
    - `raw`: 模型返回的原始文本（可能含说明文字或 ```json 围栏）
    - `expected_type`: 期望顶层类型（如 `dict` 或 `list`）

    输出:
    - 解析成功且类型匹配的 Python 对象；否则返回 None

    作用:
    - 不依赖输出是否包含 ` ``` `，优先尝试整体解析，再按括号边界与 `JSONDecoder.raw_decode`
      安全定位首个合法 JSON 对象/数组，兼容中文前缀与尾注。
    """

    text = str(raw or "").strip()
    if not text:
        return None

    cleaned = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    # 1. 直接整体解析
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, expected_type):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. 使用 JSONDecoder 从合法起始字符扫描提取首个完整 JSON 值
    open_chars = []
    if expected_type is dict or (isinstance(expected_type, tuple) and dict in expected_type):
        open_chars.append("{")
    if expected_type is list or (isinstance(expected_type, tuple) and list in expected_type):
        open_chars.append("[")
    if not open_chars:
        open_chars = ["{", "["]

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch not in open_chars:
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, expected_type):
                return obj
        except json.JSONDecodeError:
            continue

    # 3. 兜底按最外层括号截取并兼容 Python 风格 True/False
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        if open_ch not in open_chars:
            continue
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            snippet = cleaned[start : end + 1]
            for candidate in (
                snippet,
                snippet.replace(": True", ": true").replace(": False", ": false")
                .replace("[True", "[true").replace("[False", "[false")
                .replace(", True", ", true").replace(", False", ", false"),
            ):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, expected_type):
                        return parsed
                except json.JSONDecodeError:
                    continue
    return None


def _clean_str_list(value: Any, *, max_items: int = 8) -> List[str]:
    if not isinstance(value, list):
        return []
    result: List[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item or "").strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
            if len(result) >= max_items:
                break
    return result


def normalize_sentiment_result(
    data: Any,
    *,
    normalize_category: Callable[[str], str],
    normalize_region: Callable[[Any], str],
) -> Optional[Dict[str, Any]]:
    """
    输入:
    - `data`: LLM 返回的单条情感 JSON 字典
    - `normalize_category`: 分类归一化函数
    - `normalize_region`: 地区归一化函数

    输出:
    - 字段类型和范围均合法的规范字典；输入不合法时返回 None
    """

    if not isinstance(data, dict):
        return None
    if "score" not in data or "label" not in data:
        return None

    try:
        score = float(data["score"])
    except (TypeError, ValueError):
        return None
    score = max(0.0, min(100.0, score))

    label = str(data.get("label") or "").strip()
    if label not in _VALID_SENTIMENT_LABELS:
        if score <= 39:
            label = "负面"
        elif score >= 61:
            label = "正面"
        else:
            label = "中立"

    region = normalize_region(data.get("region"))
    if not region or region in {"其他", "未知"}:
        region = "全球"

    return {
        "score": score,
        "label": label,
        "category": normalize_category(str(data.get("category") or "")),
        "region": region,
        "keywords": _clean_str_list(data.get("keywords"), max_items=6),
        "entities": _clean_str_list(data.get("entities"), max_items=8),
    }
