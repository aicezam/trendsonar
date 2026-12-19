"""
本文件用于提供通用工具函数，当前主要用于解析自然语言中的时间范围提示。
主要函数:
- `parse_query_time_range`: 从问句解析 `(start, end)` 时间范围
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional, Tuple


def clean_html_tags(text: str) -> str:
    """
    输入:
    - `text`: 原始 RSS/HTML/Markdown 文本

    输出:
    - 去除标签、脚本样式、Markdown 链接及裸 URL 后的纯文本

    作用:
    - 先解码双重转义 HTML 实体再移除标签，防止 `&lt;p&gt;&lt;img ...&gt;` 形式的内容泄露原生 HTML 标签，
      同时使用更精确的 HTML 标签匹配避免误删数学比较表达式（如 `a < b 且 c > d`）。
    """
    if not text:
        return ""

    import html

    # 1. 先解码可能被双重转义的 HTML 实体（最多两轮）
    clean = html.unescape(str(text))
    if "&lt;" in clean or "&gt;" in clean:
        clean = html.unescape(clean)

    # 2. 移除脚本和样式内容
    clean = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", clean, flags=re.IGNORECASE | re.DOTALL)

    # 3. 移除 Markdown 图片与链接（支持 URL 内含单层括号如维基百科）
    clean = re.sub(r"!\[[^\]]*\]\((?:[^()]+|\([^()]*\))*\)", " ", clean)
    clean = re.sub(r"\[([^\]]+)\]\((?:[^()]+|\([^()]*\))*\)", r"\1", clean)

    # 4. 仅移除合法 HTML 标签和注释，避免误删正文中的 `<` / `>` 比较符
    clean = re.sub(r"<!--.*?-->", " ", clean, flags=re.DOTALL)
    clean = re.sub(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s+[^<>]*?)?/?>", " ", clean)
    clean = re.sub(r"</?[a-zA-Z][a-zA-Z0-9:-]*[^>]*$", "", clean)

    # 5. 移除裸露 URL
    clean = re.sub(r"https?://[^\s<>\"'\]\)]+", "", clean)

    # 6. 再次解码残留实体并压缩空白
    clean = html.unescape(clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean



def parse_query_time_range(query: str) -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    输入:
    - `query`: 用户自然语言问题（可包含“今天/昨天/本周/本月/今年/最近”等时间提示）

    输出:
    - `(start, end)` 时间范围；为空表示不限制

    作用:
    - 从问句中解析时间范围，用于对新闻候选集进行时间过滤
    """

    now = datetime.now()
    today = datetime.combine(now.date(), time.min)

    if "所有时间" in query or "全部时间" in query:
        return None, None

    if "今年" in query:
        return today.replace(month=1, day=1), None

    if "前天" in query:
        return today - timedelta(days=2), today - timedelta(days=1)

    if "昨天" in query:
        return today - timedelta(days=1), today

    if "今天" in query or "今日" in query:
        return today, None

    if "本周" in query:
        return today - timedelta(days=today.weekday()), None

    if "本月" in query:
        return today.replace(day=1), None

    if "最近" in query or "近几天" in query:
        return today - timedelta(days=7), None

    return today - timedelta(days=30), None


_COUNTRY_ALIASES = {
    "中华人民共和国": "中国",
    "中国大陆": "中国",
    "中国内地": "中国",
    "china": "中国",
    "美国": "美国",
    "美利坚合众国": "美国",
    "usa": "美国",
    "u.s.a.": "美国",
    "united states": "美国",
    "united states of america": "美国",
    "日本": "日本",
    "japan": "日本",
    "韩国": "韩国",
    "南韩": "韩国",
    "korea": "韩国",
    "俄罗斯": "俄罗斯",
    "俄国": "俄罗斯",
    "russia": "俄罗斯",
    "英国": "英国",
    "uk": "英国",
    "united kingdom": "英国",
    "法国": "法国",
    "france": "法国",
    "德国": "德国",
    "germany": "德国",
    "印度": "印度",
    "india": "印度",
    "加拿大": "加拿大",
    "canada": "加拿大",
    "澳大利亚": "澳大利亚",
    "australia": "澳大利亚",
    "意大利": "意大利",
    "italy": "意大利",
    "西班牙": "西班牙",
    "spain": "西班牙",
    "乌克兰": "乌克兰",
    "ukraine": "乌克兰",
    "以色列": "以色列",
    "israel": "以色列",
    "伊朗": "伊朗",
    "iran": "伊朗",
    "土耳其": "土耳其",
    "turkey": "土耳其",
    "巴西": "巴西",
    "brazil": "巴西",
    "墨西哥": "墨西哥",
    "mexico": "墨西哥",
    "新加坡": "新加坡",
    "singapore": "新加坡",
    "马来西亚": "马来西亚",
    "malaysia": "马来西亚",
    "印度尼西亚": "印度尼西亚",
    "印尼": "印度尼西亚",
    "indonesia": "印度尼西亚",
    "泰国": "泰国",
    "thailand": "泰国",
    "越南": "越南",
    "vietnam": "越南",
    "菲律宾": "菲律宾",
    "philippines": "菲律宾",
    "阿联酋": "阿联酋",
    "阿拉伯联合酋长国": "阿联酋",
    "uae": "阿联酋",
    "沙特": "沙特",
    "沙特阿拉伯": "沙特",
    "saudi": "沙特",
    "南非": "南非",
    "south africa": "南非",
    "埃及": "埃及",
    "egypt": "埃及",
    "全球": "全球",
    "世界": "全球",
}

_CHINA_SUBREGION_KEYWORDS = (
    "省",
    "市",
    "区",
    "县",
    "州",
    "旗",
    "盟",
    "乡",
    "镇",
    "村",
    "自治区",
    "特别行政区",
)

_CHINA_SUBREGIONS_EXACT = {
    "北京",
    "上海",
    "天津",
    "重庆",
    "河北",
    "山西",
    "辽宁",
    "吉林",
    "黑龙江",
    "江苏",
    "浙江",
    "安徽",
    "福建",
    "江西",
    "山东",
    "河南",
    "湖北",
    "湖南",
    "广东",
    "海南",
    "四川",
    "贵州",
    "云南",
    "陕西",
    "甘肃",
    "青海",
    "台湾",
    "内蒙古",
    "广西",
    "西藏",
    "宁夏",
    "新疆",
    "香港",
    "澳门",
}

_MACRO_REGION_KEYWORDS = (
    "东亚",
    "东南亚",
    "南亚",
    "西亚",
    "中亚",
    "北美",
    "南美",
    "欧洲",
    "非洲",
    "中东",
    "拉美",
    "亚太",
)


def normalize_regions_to_countries(region_text: Optional[str]) -> str:
    if not region_text:
        return "其他"

    tokens = [t.strip() for t in str(region_text).replace("，", ",").split(",") if t.strip()]
    if not tokens:
        return "其他"

    countries = []
    seen = set()

    for raw in tokens:
        key = raw.strip()
        low = key.lower()
        mapped = _COUNTRY_ALIASES.get(low) or _COUNTRY_ALIASES.get(key) or _COUNTRY_ALIASES.get(low.replace(".", ""))
        if mapped:
            if mapped not in seen:
                countries.append(mapped)
                seen.add(mapped)
            continue

        if any(k in key for k in _MACRO_REGION_KEYWORDS):
            continue

        if "中国" in key:
            if "中国" not in seen:
                countries.append("中国")
                seen.add("中国")
            continue

        if key in _CHINA_SUBREGIONS_EXACT:
            if "中国" not in seen:
                countries.append("中国")
                seen.add("中国")
            continue

        if any(k in key for k in _CHINA_SUBREGION_KEYWORDS):
            if "中国" not in seen:
                countries.append("中国")
                seen.add("中国")
            continue

    if not countries:
        return "其他"
    return ",".join(countries)
