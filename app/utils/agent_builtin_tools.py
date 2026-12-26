"""
本文件存放智能体内置工具元数据定义，供管理端展示、测试表单渲染及 Agent 工具服务共享。
"""

from __future__ import annotations

from typing import Any

BUILTIN_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_top_news",
        "title": "热点新闻查询",
        "description": "查询指定时间范围内的热点新闻 TopN，只返回新闻 ID 和标题。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "limit": {"type": "integer", "default": 20, "description": "返回数量，默认 20。"},
            "date": {
                "type": "string",
                "default": "24h",
                "description": "today/24h/3d/7d/30d/week/month/year/all；30d 是滚动最近30天，month 是本月。",
            },
            "sort_by": {"type": "string", "default": "heat", "description": "heat 或 date。"},
            "category": {"type": "string", "default": "", "description": "可选分类。"},
            "region": {"type": "string", "default": "", "description": "可选地区。"},
            "source": {"type": "string", "default": "", "description": "可选来源。"},
        },
    },
    {
        "name": "search_news",
        "title": "关键词新闻搜索",
        "description": "按多个关键词语义召回新闻，只返回新闻 ID 和标题。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "q": {"type": "string", "default": "", "description": "搜索关键词，可包含多个词或自然语言查询。"},
            "limit": {"type": "integer", "default": 100, "description": "返回数量，默认 100；宽泛枚举或查漏可提高到 300。"},
            "date": {"type": "string", "default": "all", "description": "时间范围；最近一个月请用 30d，本月请用 month。"},
            "sort_by": {"type": "string", "default": "heat", "description": "heat 或 date。"},
        },
    },
    {
        "name": "get_news_detail",
        "title": "新闻详情读取",
        "description": "读取一个或多个新闻 ID 的详情、摘要、来源、关键词和实体。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "news_id": {"type": "integer", "default": 0, "description": "单个新闻 ID。"},
            "news_ids": {"type": "array", "default": [], "description": "多个新闻 ID，一次最多 30 个。"},
        },
    },
    {
        "name": "list_topics",
        "title": "专题列表查询",
        "description": "查询已有活跃专题。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "q": {"type": "string", "default": "", "description": "专题关键词。"},
            "limit": {"type": "integer", "default": 20, "description": "返回数量。"},
            "date": {"type": "string", "default": "all", "description": "时间范围（today/24h/3d/7d/30d/week/month/year/all）。"},
            "sort_by": {"type": "string", "default": "updated", "description": "updated 或 heat。"},
        },
    },
    {
        "name": "get_topic_detail",
        "title": "专题详情读取",
        "description": "读取指定专题 ID 的详情、时间轴和相关新闻。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "topic_id": {"type": "integer", "default": 0, "description": "专题 ID。"},
            "timeline_limit": {"type": "integer", "default": 30, "description": "时间轴节点数量。"},
        },
    },
    {
        "name": "get_report_analysis",
        "title": "报告分析数据",
        "description": "获取报告摘要、图表、词云和 Top 新闻。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "q": {"type": "string", "default": "", "description": "关键词，留空为全局。"},
            "limit": {"type": "integer", "default": 50, "description": "分析样本数量。"},
            "generate_ai": {"type": "boolean", "default": False, "description": "测试时建议保持 false。"},
        },
    },
    {
        "name": "create_keyword_report",
        "title": "创建关键词报告",
        "description": "生成指定关键词的报告缓存，属于写操作。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": False,
        "parameters": {"keyword": {"type": "string", "default": "", "description": "报告关键词。"}},
    },
    {
        "name": "create_event_topic",
        "title": "创建事件专题",
        "description": "创建某个新闻事件专题，属于写操作。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": False,
        "parameters": {"name": {"type": "string", "default": "", "description": "专题名称。"}},
    },
    {
        "name": "get_term_analysis",
        "title": "词项分析",
        "description": "查询关键词或实体的趋势、相关新闻、情感和共现词。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "term": {"type": "string", "default": "", "description": "词项名称。"},
            "range": {"type": "string", "default": "year", "description": "30d/year/all。"},
        },
    },
    {
        "name": "web_search",
        "title": "网页搜索",
        "description": "查询公开网页搜索结果，只返回标题、URL 和简短摘要；适合补充站外资料。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "q": {"type": "string", "default": "TrendSonar 新闻", "description": "搜索关键词或自然语言问题。"},
            "limit": {"type": "integer", "default": 5, "description": "返回数量，最多 10。"},
        },
    },
    {
        "name": "web_crawl_page",
        "title": "网页正文抓取",
        "description": "使用 curl_cffi + Trafilatura 静态直取与复用 Playwright 浏览器池兜底读取公开网页正文。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "url": {"type": "string", "default": "https://example.com", "description": "公开 http/https 页面地址。"},
            "max_chars": {"type": "integer", "default": 8000, "description": "返回正文最大字符数，最多 12000。"},
        },
    },
    {
        "name": "generate_news_image",
        "title": "新闻图片生成",
        "description": "将新闻 ID 或文字摘要渲染为 PNG 图片卡片，并返回可访问 URL。",
        "kind": "builtin",
        "enabled": True,
        "safe_to_test": True,
        "parameters": {
            "news_id": {"type": "integer", "default": 0, "description": "可选新闻 ID，传入后自动读取标题、摘要、来源和时间。"},
            "title": {"type": "string", "default": "TrendSonar 新闻图片", "description": "未传 news_id 时使用的图片标题。"},
            "body": {"type": "string", "default": "这里是一段新闻摘要，可由智能体根据上下文生成。", "description": "未传 news_id 时使用的正文。"},
            "source": {"type": "string", "default": "TrendSonar", "description": "来源。"},
            "time_label": {"type": "string", "default": "", "description": "时间标签。"},
            "theme": {"type": "string", "default": "default", "description": "default/dark/warm。"},
        },
    },
]
