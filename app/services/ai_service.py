"""
本文件用于封装与外部 AI 服务的交互，包括对话、摘要、分析与向量化等能力。
主要类/对象:
- `AIService`: AI 能力封装（主/备模型切换、并发控制、失败降级）
- `ai_service`: 全局服务单例
"""

import asyncio
import json
import re
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Tuple

import aiohttp
from openai import AsyncOpenAI, APIStatusError, RateLimitError, APIConnectionError

from app.core.config import get_settings
from app.core.logger import setup_logger
from app.core.exceptions import AIConfigurationError, AIServiceUnavailableError
from app.core.prompts import prompt_manager
from app.services.ai_topic_mixin import AITopicMixin
from app.services.concurrency_service import concurrency_service
from app.utils.ai_json import extract_json_value, normalize_sentiment_result, parse_bool_value
from app.utils.title_tools import normalize_refined_title, should_refine_title
from app.utils.tools import normalize_regions_to_countries

settings = get_settings()
logger = setup_logger("AIService")
AI_TASK_RETRY_DELAYS = (30, 120, 300)
_ai_task_retry_enabled: ContextVar[bool] = ContextVar("ai_task_retry_enabled", default=False)
_ai_task_retry_label: ContextVar[str] = ContextVar("ai_task_retry_label", default="后台任务")


class AIService(AITopicMixin):
    """
    输入:
    - AI 配置（主/备模型、并发限制、Embedding 配置）

    输出:
    - 大模型对话/摘要/分析结果，以及向量化结果

    作用:
    - 封装与外部 AI 服务的交互，提供统一、可降级的调用入口
    """

    def __init__(self) -> None:
        """
        输入:
        - 无

        输出:
        - 无

        作用:
        - 初始化主/备通道并发控制信号量
        """

        self.main_sem = asyncio.Semaphore(settings.MAIN_AI_CONCURRENCY)
        self.backup_sem = asyncio.Semaphore(settings.BACKUP_AI_CONCURRENCY)
        self._last_embedding_error_signature = ""
        self._last_embedding_error_at = 0.0
        self._suppressed_embedding_errors = 0

    def _log_embedding_error(self, message: str, *, status: int | None = None, body: str = "") -> None:
        signature = f"{status}:{body[:160]}"
        now = monotonic()
        if signature == self._last_embedding_error_signature and now - self._last_embedding_error_at < 60:
            self._suppressed_embedding_errors += 1
            return
        if self._suppressed_embedding_errors:
            logger.warning(f"向量 API 同类错误已抑制 {self._suppressed_embedding_errors} 次")
            self._suppressed_embedding_errors = 0
        self._last_embedding_error_signature = signature
        self._last_embedding_error_at = now
        logger.error(message)

    @contextmanager
    def task_retry_scope(self, label: str = "后台任务") -> Iterator[None]:
        """
        输入:
        - `label`: 当前后台任务名称，用于日志与错误信息

        输出:
        - 上下文管理器

        作用:
        - 在后台任务范围内启用 AI 不可用时的长退避重试，避免交互接口被长时间阻塞。
        """

        enabled_token = _ai_task_retry_enabled.set(True)
        label_token = _ai_task_retry_label.set(label)
        try:
            yield
        finally:
            _ai_task_retry_label.reset(label_token)
            _ai_task_retry_enabled.reset(enabled_token)

    def _mark_llm_failure(
        self,
        failure_state: Optional[Dict[str, str]],
        kind: str,
        detail: str = "",
    ) -> None:
        """
        输入:
        - `failure_state`: 调用方传入的失败状态字典
        - `kind`: 失败类型
        - `detail`: 失败详情

        输出:
        - 无

        作用:
        - 让路由层区分 AI 不可用、空响应与请求被拒绝，避免误触发长退避。
        """

        if failure_state is not None:
            failure_state["kind"] = kind
            failure_state["detail"] = detail

    def reload_config(self) -> None:
        """
        输入:
        - 无

        输出:
        - 无

        作用:
        - 重新加载全局配置（用于配置更新后刷新本地引用）
        """
        global settings
        from app.core.config import get_settings
        settings = get_settings()
        
        # 重新初始化信号量（并发配置可能改变）
        self.main_sem = asyncio.Semaphore(settings.MAIN_AI_CONCURRENCY)
        self.backup_sem = asyncio.Semaphore(settings.BACKUP_AI_CONCURRENCY)
        logger.info("🔄 AIService 配置已刷新")

    def _has_main_llm(self) -> bool:
        return bool((settings.MAIN_AI_API_KEY or "").strip()) and bool((settings.MAIN_AI_BASE_URL or "").strip()) and bool((settings.MAIN_AI_MODEL or "").strip())

    def _has_backup_llm(self) -> bool:
        return bool((settings.BACKUP_AI_API_KEY or "").strip()) and bool((settings.BACKUP_AI_BASE_URL or "").strip()) and bool((settings.BACKUP_AI_MODEL or "").strip())

    def _has_embedding(self) -> bool:
        return bool((settings.SILICONFLOW_API_KEY or "").strip()) and bool((settings.SILICONFLOW_BASE_URL or "").strip()) and bool((settings.EMBEDDING_MODEL or "").strip())

    def _ai_default_headers(self) -> Optional[Dict[str, str]]:
        user_agent = str(settings.AI_USER_AGENT or "").strip()
        if not user_agent:
            return None
        return {"User-Agent": user_agent}

    def _build_chat_messages(self, prompt: str, system: str = "") -> List[Dict[str, str]]:
        user_content = str(prompt or "").strip()
        if not user_content:
            raise ValueError("AI 请求内容为空")
        messages: List[Dict[str, str]] = []
        system_content = str(system or "").strip()
        if system_content:
            messages.append({"role": "system", "content": system_content})
        messages.append({"role": "user", "content": user_content})
        return messages

    def _iter_llm_routes(self, prefer_backup: bool) -> List[Dict[str, str]]:
        routes: List[Dict[str, str]] = []
        if prefer_backup:
            if self._has_backup_llm():
                routes.append(
                    {
                        "base_url": str(settings.BACKUP_AI_BASE_URL),
                        "api_key": str(settings.BACKUP_AI_API_KEY),
                        "model": str(settings.BACKUP_AI_MODEL),
                        "type": "backup",
                    }
                )
            if self._has_main_llm():
                routes.append(
                    {
                        "base_url": str(settings.MAIN_AI_BASE_URL),
                        "api_key": str(settings.MAIN_AI_API_KEY),
                        "model": str(settings.MAIN_AI_MODEL),
                        "type": "main",
                    }
                )
            return routes

        if self._has_main_llm():
            routes.append(
                {
                    "base_url": str(settings.MAIN_AI_BASE_URL),
                    "api_key": str(settings.MAIN_AI_API_KEY),
                    "model": str(settings.MAIN_AI_MODEL),
                    "type": "main",
                }
            )
        if self._has_backup_llm():
            routes.append(
                {
                    "base_url": str(settings.BACKUP_AI_BASE_URL),
                    "api_key": str(settings.BACKUP_AI_API_KEY),
                    "model": str(settings.BACKUP_AI_MODEL),
                    "type": "backup",
                }
            )
        return routes

    async def _call_llm(
        self,
        client: AsyncOpenAI,
        model: str,
        prompt: str,
        system: str = "",
        semaphore: asyncio.Semaphore | None = None,
        failure_state: Optional[Dict[str, str]] = None,
        temperature: float = 0.6,
    ) -> Optional[str]:
        """
        输入:
        - `client`: OpenAI 兼容客户端
        - `model`: 模型名称
        - `prompt`: 用户提示词
        - `system`: 系统提示词
        - `semaphore`: 并发控制（可选）
        - `failure_state`: 可选失败状态容器

        输出:
        - 模型返回文本；失败返回 None

        作用:
        - 统一封装 LLM 调用、并发控制与异常分类；长退避由路由层统一处理
        """

        try:
            extra_body = {}
            if "modelscope" in str(client.base_url):
                extra_body["enable_thinking"] = False

            if semaphore is None:
                if str(settings.MAIN_AI_BASE_URL) in str(client.base_url):
                    semaphore = self.main_sem
                elif str(settings.BACKUP_AI_BASE_URL) in str(client.base_url):
                    semaphore = self.backup_sem

            # 调试日志：记录提示词
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"🔵 [LLM 请求] 模型: {model}\n系统提示词: {system}\n用户提示词: {prompt[:2000]}...")

            messages = self._build_chat_messages(prompt, system)

            async def do_call():
                return await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    timeout=120,
                    extra_body=extra_body if extra_body else None,
                )

            try:
                if semaphore:
                    async with semaphore:
                        response = await concurrency_service.run_llm(do_call)
                else:
                    response = await concurrency_service.run_llm(do_call)

                content = response.choices[0].message.content
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"🟢 [LLM 响应] 模型: {model}\n内容: {(content or '')[:2000]}...")

                if not content:
                    logger.warning(f"⚠️ AI 返回内容为空 ({model})")
                    self._mark_llm_failure(failure_state, "empty", f"{model} 返回空内容")
                    return None

                return content

            except (RateLimitError, APIConnectionError) as e:
                self._mark_llm_failure(failure_state, "unavailable", str(e))
                logger.warning(f"⚠️ AI 调用受限或网络波动 ({model}): {e}")
                return None

            except APIStatusError as e:
                # 401: API Key 无效 - 致命错误
                if e.status_code == 401:
                    logger.error(f"❌ AI 认证失败 (401) - API Key 无效 ({model}): {e}")
                    raise AIConfigurationError(f"AI API Key 无效 ({model})")

                # 400 Bad Request 通常意味着内容过滤或参数无效，不按服务不可用处理。
                if e.status_code == 400:
                    self._mark_llm_failure(failure_state, "rejected", str(e))
                    logger.warning(f"❌ AI 请求被拒绝 (400) - 可能触发敏感词过滤 ({model}): {e}")
                    return None

                if e.status_code >= 500:
                    self._mark_llm_failure(failure_state, "unavailable", str(e))
                    logger.warning(f"⚠️ AI 服务端错误 ({model}): {e}")
                    return None

                self._mark_llm_failure(failure_state, "error", str(e))
                logger.error(f"❌ AI 状态异常 ({model}): {e}")
                return None

        except AIConfigurationError:
            raise
        except Exception as e:
            self._mark_llm_failure(failure_state, "unavailable", str(e))
            logger.error(f"❌ AI 调用异常 ({model}): {e}")
            return None

    async def chat_completion(
        self,
        prompt: str,
        system_prompt: str = "",
        route_key: str = None,
        *,
        temperature: float = 0.4,
    ) -> Optional[str]:
        """执行对话补全；所有路由失败时返回 None，避免将错误文案写入数据库。"""
        prefer_backup = self._get_prefer_backup(route_key) if route_key else False
        return await self._call_llm_with_routes(
            prompt,
            system_prompt,
            prefer_backup=prefer_backup,
            temperature=temperature,
        )

    async def stream_completion(
        self,
        prompt: str,
        system_prompt: str = "",
        route_key: Optional[str] = None,
        *,
        temperature: float = 0.45,
    ) -> AsyncIterator[str]:
        """流式补全；无配置或全路由失败时显式抛出异常，避免将报错文案落库为正常正文。"""
        if not str(prompt or "").strip():
            raise ValueError("AI 请求内容为空")

        prefer_backup = self._get_prefer_backup(route_key) if route_key else False
        routes = self._iter_llm_routes(prefer_backup)
        if not routes:
            raise AIConfigurationError("AI 服务未配置，请先在管理页完善 AI 配置")

        last_error: Optional[Exception] = None

        for idx, route in enumerate(routes):
            yielded_any = False
            try:
                async with AsyncOpenAI(api_key=route["api_key"], base_url=route["base_url"], default_headers=self._ai_default_headers()) as client:
                    extra_body = {}
                    if "modelscope" in str(client.base_url):
                        extra_body["enable_thinking"] = False

                    stream = await client.chat.completions.create(
                        model=route["model"],
                        messages=self._build_chat_messages(prompt, system_prompt),
                        stream=True,
                        temperature=temperature,
                        timeout=120,
                        extra_body=extra_body if extra_body else None,
                    )

                    async for chunk in stream:
                        if not chunk.choices:
                            continue
                        content = chunk.choices[0].delta.content
                        if content:
                            yielded_any = True
                            yield content
                    if yielded_any:
                        return
                    raise RuntimeError(f"模型 {route['model']} 返回空流")
            except Exception as e:
                last_error = e
                logger.error(f"流式补全路由失败: {e}")
                if yielded_any:
                    raise AIServiceUnavailableError(f"流式输出中途中断: {e}") from e
                if idx < len(routes) - 1:
                    next_route = routes[idx + 1]
                    logger.warning(
                        f"⚠️ 流式路由 {route['model']} ({route['type']}) 失败，切换到 -> {next_route['model']} ({next_route['type']})"
                    )

        raise AIServiceUnavailableError(f"所有可用 AI 流式路由均失败: {last_error}")

    async def batch_evaluate_topic_quality(self, topics: List[Dict[str, str]], existing_topics: List[Dict[str, str]] = None) -> List[Dict[str, str]]:
        """
        输入:
        - topics: 专题列表 [{"name":..., "description":...}]
        - existing_topics: 现有专题列表 [{"name":..., "description":...}] （可选）

        输出:
        - 经过筛选的有效专题列表

        作用:
        - 批量评估专题质量，过滤掉过于宽泛、非具体事件、或纯粹行业趋势的专题
        - 检查是否与现有专题重复或属于现有专题的延伸
        """
        if not topics:
            return []

        logger.info(f"🤖 批量评估专题质量: {len(topics)} 个")
        
        existing_info = ""
        if existing_topics:
            # 限制现有专题数量以防止 Prompt 过长，取最近 50 个即可（假设按时间倒序或相关性排序）
            # 这里调用者传入的通常是 active 专题，数量可能较多，截取一下比较安全
            limit_existing = existing_topics[:50]
            existing_info = "【已存在的专题列表（用于查重和判断延伸关系）】:\n"
            for t in limit_existing:
                existing_info += f"- {t.get('name')}: {t.get('description')}\n"
            existing_info += "\n"

        # 获取质量等级，默认为 3
        quality_level = getattr(settings, "TOPIC_QUALITY_LEVEL", 3)
        logger.info(f"🔍 专题审核质量等级: {quality_level}")

        # 默认使用等级 3
        criteria_text = prompt_manager.get_user_prompt(f"topic_quality_criteria_{quality_level}")
        if not criteria_text:
             criteria_text = prompt_manager.get_user_prompt("topic_quality_criteria_3")

        # 构建禁止项
        forbidden_common = prompt_manager.get_user_prompt("topic_quality_forbidden_common")
        forbidden_strict = prompt_manager.get_user_prompt("topic_quality_forbidden_strict")
        forbidden_loose = prompt_manager.get_user_prompt("topic_quality_forbidden_loose")

        if quality_level >= 3:
            forbidden_text = forbidden_strict + "\n" + forbidden_common
        else:
            forbidden_text = forbidden_loose + "\n" + forbidden_common

        system_prompt = prompt_manager.get_system_prompt(
            "topic_quality_eval_base",
            quality_level=quality_level,
            criteria_text=criteria_text,
            forbidden_text=forbidden_text
        )
        
        topics_text = ""
        for i, t in enumerate(topics):
            topics_text += f"[{i}] 名称：{t.get('name')}\n    描述：{t.get('description')}\n\n"

        user_prompt = prompt_manager.get_user_prompt(
            "topic_quality_eval_base",
            existing_info=existing_info,
            topics_text=topics_text
        )
            
        prefer_backup = self._get_prefer_backup("TOPIC_EVAL")
        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=prefer_backup,
            stop_on_unavailable=False,
        )
        
        if not res:
            logger.warning("⚠️ 专题质量评估失败（fail-closed），本批不放行")
            return []

        try:
            results = extract_json_value(res, list)
            if not isinstance(results, list):
                logger.warning("   ⚠️ 质量评估返回格式异常（fail-closed），本批不放行")
                return []

            valid_topics = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                is_valid = parse_bool_value(item.get("valid"), default=False)
                reason = item.get("reason", "无理由")

                if isinstance(idx, int) and 0 <= idx < len(topics):
                    topic_name = topics[idx].get("name")
                    if is_valid:
                        logger.info(f"   ✅ [通过] {topic_name}: {reason}")
                        valid_topics.append(topics[idx])
                    else:
                        logger.info(f"   ❌ [拒绝] {topic_name}: {reason}")

            if len(valid_topics) < len(topics):
                removed_count = len(topics) - len(valid_topics)
                logger.info(f"🗑️ 过滤掉了 {removed_count} 个宽泛/低质量专题")

            return valid_topics

        except AIConfigurationError:
            raise
        except Exception as e:
            logger.error(f"❌ 解析质量评估结果失败（fail-closed）: {e}\nRaw: {res}")
            return []

    async def propose_topics_from_titles(self, titles: List[str]) -> List[Dict[str, str]]:
        """
        输入:
        - `titles`: 新闻标题列表
        
        输出:
        - 提炼出的专题列表 [{"name": "...", "description": "..."}, ...]
        
        作用:
        - 从大量标题中聚合出核心专题
        """
        if not titles:
            return []
            
        system_prompt = prompt_manager.get_system_prompt("topic_propose")
        
        # 限制数量以防超长
        limit_n = settings.TOPIC_AGGREGATION_TOP_N
        titles_subset = titles[:limit_n]
        titles_str = "\n".join([f"- {t}" for t in titles_subset])
        
        # 动态获取专题数量范围
        count_range = settings.TOPIC_GENERATION_COUNT or "1-5"
        min_count, max_count = 1, 5
        try:
            parts = count_range.split("-")
            if len(parts) == 2:
                min_count = int(parts[0].strip())
                max_count = int(parts[1].strip())
        except Exception:
            pass

        # 获取质量等级，默认为 3
        quality_level = getattr(settings, "TOPIC_QUALITY_LEVEL", 3)
        logger.info(f"🔍 专题生成质量等级: {quality_level}")

        criteria_desc = prompt_manager.get_user_prompt(f"topic_propose_criteria_{quality_level}")
        if not criteria_desc:
            criteria_desc = prompt_manager.get_user_prompt("topic_propose_criteria_3")

        prompt = prompt_manager.get_user_prompt(
            "topic_propose_user",
            min_count=min_count,
            max_count=max_count,
            criteria_desc=criteria_desc,
            titles_str=titles_str
        )
        logger.info(f"🤖 正在从 {len(titles_subset)} 条标题中提炼专题...")
        prefer_backup = self._get_prefer_backup("TOPIC_NAME")
        res = await self._call_llm_with_routes(prompt, system_prompt, prefer_backup=prefer_backup)
        
        try:
            if not res:
                return []
            cleaned = res.replace("```json", "").replace("```", "").strip()
            
            # 尝试修复常见的 JSON 格式错误（如尾部逗号、未转义引号等）
            # 这里先简单尝试直接解析
            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError:
                # 假如解析失败，尝试用正则提取
                import re
                pattern = r'\{\s*"name"\s*:\s*"(.*?)"\s*,\s*"description"\s*:\s*"(.*?)"\s*\}'
                matches = re.findall(pattern, cleaned, re.DOTALL)
                if matches:
                    data = [{"name": m[0], "description": m[1]} for m in matches]
                else:
                    # 再次尝试，可能是单引号或其他格式
                    raise 

            if isinstance(data, list):
                valid_data = []
                for item in data:
                    if isinstance(item, dict) and "name" in item and "description" in item:
                        valid_data.append(item)
                
                # 再次强制截断，防止 AI 返回过多
                if len(valid_data) > max_count:
                    logger.warning(f"⚠️ AI 返回专题数量 ({len(valid_data)}) 超过限制 ({max_count})，已强制截断")
                    valid_data = valid_data[:max_count]
                
                logger.info(f"✅ AI 提炼出 {len(valid_data)} 个潜在专题")
                return valid_data
            return []
        except AIConfigurationError:
            raise
        except Exception as e:
            logger.error(f"❌ 解析专题提炼结果失败: {e}\nRaw: {res}")
            return []

    async def extract_news_info(self, content: str) -> List[Dict[str, Any]]:
        """
        输入:
        - `content`: 原始页面内容（HTML/XML/文本）

        输出:
        - 新闻条目列表（title/link/summary）

        作用:
        - 当常规 RSS/API 解析失败时，使用大模型从内容中抽取新闻条目
        """

        system_prompt = prompt_manager.get_system_prompt("news_extract_info")
        user_prompt = prompt_manager.get_user_prompt("news_extract_info", content=content[:20000])

        if not (self._has_main_llm() or self._has_backup_llm()):
            return []

        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=self._get_prefer_backup("SUMMARY"),
            temperature=0.1,
        )
        if not res:
            return []

        try:
            data = extract_json_value(res, dict)
            items = data.get("items", []) if isinstance(data, dict) else []
            return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
        except AIConfigurationError:
            raise
        except Exception as e:
            logger.warning(f"AI提取结果解析失败: {e}")
            return []

    def _normalize_category(self, raw_category: str) -> str:
        """
        输入:
        - `raw_category`: 模型输出的原始分类

        输出:
        - 规范化后的分类名称（落到 `settings.NEWS_CATEGORIES` 之一）

        作用:
        - 将模型可能出现的近似分类映射为系统内置分类，减少脏数据
        """

        if not raw_category:
            return "其他"
        if raw_category in settings.NEWS_CATEGORIES:
            return raw_category
        for cat in settings.NEWS_CATEGORIES:
            if raw_category in cat or cat in raw_category:
                return cat
        return "其他"

    def _format_category_options(self) -> str:
        """
        输入:
        - 运行时配置中的新闻分类与分类描述

        输出:
        - 供提示词使用的分类名称与说明文本

        作用:
        - 在不改变数据库分类字段的前提下，为 AI 分类提供更精细的判定依据
        """

        descriptions = settings.NEWS_CATEGORY_DESCRIPTIONS or {}
        lines = []
        for category in settings.NEWS_CATEGORIES:
            description = descriptions.get(category)
            if description:
                lines.append(f"{category}：{description}")
            else:
                lines.append(category)
        return "\n".join(lines)

    def _parse_bool_value(self, value: Any, default: bool = True) -> bool:
        """
        输入:
        - `value`: AI 返回的布尔类字段
        - `default`: 无法判断时的默认值

        输出:
        - 标准布尔值

        作用:
        - 兼容模型输出 true/false、是/否、1/0 等不同写法
        """

        if isinstance(value, bool):
            return value
        if value is None:
            return default
        text = str(value).strip().lower()
        if text in {"true", "1", "yes", "y", "是", "符合", "匹配", "相关"}:
            return True
        if text in {"false", "0", "no", "n", "否", "不符合", "不匹配", "无关"}:
            return False
        return default

    def _append_follow_keywords_instruction(self, system_prompt: str, follow_keywords: str = "") -> str:
        """
        输入:
        - `system_prompt`: 原始情感分析系统提示词
        - `follow_keywords`: 用户配置的关注关键词

        输出:
        - 附加关注范围判断要求后的提示词

        作用:
        - 在情感分析同一次调用中判断新闻是否属于用户关注范围
        """

        keywords = [item.strip() for item in (follow_keywords or "").split(",") if item.strip()]
        if not keywords:
            return system_prompt
        keywords_text = "、".join(keywords)
        return (
            f"{system_prompt}\n\n"
            "关注范围额外判断：\n"
            f"- 用户配置的 FOLLOW_KEYWORDS 为：{keywords_text}\n"
            "- 请判断每条新闻的核心事件是否与上述关注范围语义一致。\n"
            "- 只有新闻主要讨论这些关键词对应的行业、主题、机构、产品、政策或事件时，follow_match 才返回 true。\n"
            "- 只是偶然提到关键词、广告、无实际关联、主体不相关或主题明显偏离时，follow_match 返回 false。\n"
            "- 输出 JSON 必须额外包含布尔字段 follow_match。"
        )

    async def analyze_sentiment(self, title: str, content: str = "") -> Dict:
        """
        输入:
        - `title`: 新闻标题
        - `content`: 新闻摘要或正文（可选）

        输出:
        - 情感分析结果（score/label/category/region/keywords/entities）

        作用:
        - 对单条新闻进行深度舆情分析，主通道失败时降级到备用通道
        """

        categories_str = self._format_category_options()
        system_prompt = prompt_manager.get_system_prompt("sentiment_analysis_single", categories_str=categories_str)
        user_prompt = prompt_manager.get_user_prompt("sentiment_analysis_single", title=title, content=content[:1000])

        prefer_backup = self._get_prefer_backup("SENTIMENT")
        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=prefer_backup,
            temperature=0.1,
        )
        if res:
            try:
                data = extract_json_value(res, dict)
                normalized = normalize_sentiment_result(
                    data,
                    normalize_category=self._normalize_category,
                    normalize_region=normalize_regions_to_countries,
                )
                if normalized is not None:
                    return normalized
            except AIConfigurationError:
                raise
            except Exception as e:
                logger.warning(f"单条情感分析 JSON 解析失败: {e}")

        # 失败返回 None，避免伪造中立/其他数据写入数据库
        return None

    async def batch_analyze_sentiment(self, news_items: List[Dict], follow_keywords: str = "") -> Dict[int, Dict]:
        """批量情感与分类分析（结构化校验 + fail-closed 关注词判定）。"""

        if not news_items:
            return {}

        categories_str = self._format_category_options()
        system_prompt = prompt_manager.get_system_prompt("sentiment_analysis_batch", categories_str=categories_str)
        system_prompt = self._append_follow_keywords_instruction(system_prompt, follow_keywords)

        items_text = ""
        for item in news_items:
            title = str(item.get("title") or "").strip()
            summary = str(item.get("summary") or item.get("content") or "").strip()
            items_text += f"[ID:{item['id']}] {title}"
            if summary:
                items_text += f"\n摘要：{summary[:300]}"
            items_text += "\n"
        user_prompt = prompt_manager.get_user_prompt("sentiment_analysis_batch", items_text=items_text)

        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=self._get_prefer_backup("SENTIMENT"),
            temperature=0.1,
        )

        if not res:
            return {}

        try:
            results_list = extract_json_value(res, list)
            result_map: Dict[int, Dict] = {}
            if isinstance(results_list, list):
                for item in results_list:
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    try:
                        item_id = int(item["id"])
                    except (TypeError, ValueError):
                        continue
                    normalized = normalize_sentiment_result(
                        item,
                        normalize_category=self._normalize_category,
                        normalize_region=normalize_regions_to_countries,
                    )
                    if normalized is None:
                        continue
                    if follow_keywords:
                        normalized["follow_match"] = parse_bool_value(item.get("follow_match"), default=False)
                    normalized["id"] = item_id
                    result_map[item_id] = normalized
            return result_map

        except AIConfigurationError:
            raise
        except Exception as e:
            logger.error(f"批量情感分析失败: {e}")
            return {}

    def _get_prefer_backup(self, route_key: str) -> bool:
        """根据配置键获取是否优先使用备用 AI"""
        route_value = settings.AI_ROUTE.get(route_key, "main").lower()
        return route_value == "backup"

    async def generate_summary(self, title: str, content: str, max_words: Optional[int] = None) -> Optional[str]:
        """
        输入:
        - `title`: 新闻标题
        - `content`: 新闻正文
        - `max_words`: 最大字数限制 (可选，默认使用配置)

        输出:
        - 摘要文本 (如果失败返回 None)

        作用:
        - 使用 LLM 生成高质量新闻摘要，支持主备切换
        """
        if not content:
            return None
            
        # 使用配置的默认长度
        if max_words is None:
            max_words = getattr(settings, "SUMMARY_OUTPUT_LENGTH", 300)
            
        # 截取输入内容
        input_limit = getattr(settings, "SUMMARY_INPUT_MAX_LENGTH", 5000)
        if input_limit > 0 and len(content) > input_limit:
            content = content[:input_limit] + "\n...(已截断)"

        system_prompt = prompt_manager.get_system_prompt("summary_generation", max_words=max_words)
        user_prompt = prompt_manager.get_user_prompt("summary_generation", title=title, content=content)

        prefer_backup = self._get_prefer_backup("SUMMARY")
        return await self._call_llm_with_routes(user_prompt, system_prompt, prefer_backup=prefer_backup)

    async def refine_title(self, title: str, summary: str = "", content: str = "", max_chars: int = 20) -> Optional[str]:
        """
        输入:
        - `title`: 原始新闻标题
        - `summary`: 已生成摘要或已有摘要
        - `content`: 新闻正文素材
        - `max_chars`: 精简后标题最大字数

        输出:
        - 精简后的标题；无需精简或失败时返回 None

        作用:
        - 在摘要生成流程中，将超过 30 字的长标题压缩为适合列表展示的短标题。
        """

        if not should_refine_title(title):
            return None

        material = (summary or content or "").strip()
        system_prompt = prompt_manager.get_system_prompt("title_refinement", max_chars=max_chars)
        user_prompt = prompt_manager.get_user_prompt(
            "title_refinement",
            title=title,
            summary=material[:800],
        )
        if not user_prompt:
            return None

        prefer_backup = self._get_prefer_backup("SUMMARY")
        res = await self._call_llm_with_routes(user_prompt, system_prompt, prefer_backup=prefer_backup)
        refined = normalize_refined_title(res or "", max_chars=max_chars)
        if not refined or refined == title:
            return None
        return refined

    async def _call_llm_with_routes(
        self,
        user_prompt: str,
        system_prompt: str,
        prefer_backup: Optional[bool] = None,
        stop_on_unavailable: Optional[bool] = None,
        temperature: float = 0.6,
    ) -> Optional[str]:
        """
        输入:
        - `user_prompt`: 用户提示词
        - `system_prompt`: 系统提示词
        - `prefer_backup`: 是否优先备用通道
        - `stop_on_unavailable`: AI 不可用时是否长退避并最终抛错

        输出:
        - 模型返回文本；失败返回 None 或在任务模式下抛出 AIServiceUnavailableError

        作用:
        - 按主备路由调用模型，并在后台任务模式下执行 30 秒、2 分钟、5 分钟退避重试。
        """

        prefer = False if prefer_backup is None else prefer_backup
        should_stop = _ai_task_retry_enabled.get() if stop_on_unavailable is None else stop_on_unavailable
        task_label = _ai_task_retry_label.get()

        async def call_routes_once() -> Tuple[Optional[str], bool, str]:
            """
            输入:
            - 无，闭包读取提示词和路由配置

            输出:
            - `(返回文本, 是否仅因不可用失败, 失败详情)`

            作用:
            - 完整尝试一轮主备路由，让外层决定是否进入长退避。
            """

            routes = self._iter_llm_routes(prefer)
            if not routes:
                return None, True, "未配置可用 AI 路由"

            failure_kinds: List[str] = []
            failure_details: List[str] = []
            for i, route in enumerate(routes):
                failure_state: Dict[str, str] = {}
                # 使用 async with 确保 client 资源释放
                async with AsyncOpenAI(api_key=route["api_key"], base_url=route["base_url"], default_headers=self._ai_default_headers()) as client:
                    res = await self._call_llm(
                        client,
                        route["model"],
                        user_prompt,
                        system_prompt,
                        failure_state=failure_state,
                        temperature=temperature,
                    )

                if res:
                    return res, False, ""

                failure_kind = failure_state.get("kind", "unknown")
                failure_kinds.append(failure_kind)
                if failure_state.get("detail"):
                    failure_details.append(f"{route['model']}:{failure_state['detail']}")

                # 如果运行到这里，说明当前路由失败或返回空内容
                if i < len(routes) - 1:
                    next_route = routes[i + 1]
                    logger.warning(f"⚠️ 路由 {route['model']} ({route['type']}) 调用失败或返回空，尝试切换到 -> {next_route['model']} ({next_route['type']})")
                else:
                    logger.error("❌ 所有可用 AI 路由均调用失败")

            unavailable_only = bool(failure_kinds) and all(kind == "unavailable" for kind in failure_kinds)
            return None, unavailable_only, "; ".join(failure_details[-3:])

        attempts = len(AI_TASK_RETRY_DELAYS) + 1 if should_stop else 1
        last_detail = ""
        for attempt in range(attempts):
            res, unavailable_only, detail = await call_routes_once()
            if res:
                return res

            last_detail = detail or last_detail
            if not should_stop or not unavailable_only:
                return None

            if attempt < len(AI_TASK_RETRY_DELAYS):
                wait_seconds = AI_TASK_RETRY_DELAYS[attempt]
                logger.warning(
                    f"⚠️ AI 服务暂时不可用，{task_label} 暂停 {wait_seconds} 秒后重试 "
                    f"({attempt + 1}/{len(AI_TASK_RETRY_DELAYS)})"
                )
                await asyncio.sleep(wait_seconds)

        raise AIServiceUnavailableError(f"AI 服务在 3 次退避重试后仍不可用，停止本次{task_label}。{last_detail}")
        return None

    async def stream_chat(self, query: str, context: str, model_type: str = "main") -> AsyncIterator[str]:
        """
        输入:
        - `query`: 用户问题
        - `context`: 相关新闻上下文
        - `model_type`: 使用主/备通道（main/backup）

        输出:
        - SSE 可迭代的增量文本片段

        作用:
        - 以流式方式与模型对话，适配前端实时展示
        """
        # 如果请求使用 main 通道，则进一步检查配置路由是否指定了优先备用
        if model_type == "main":
            if self._get_prefer_backup("CHAT"):
                model_type = "backup"

        api_key = settings.MAIN_AI_API_KEY
        base_url = settings.MAIN_AI_BASE_URL
        model = settings.MAIN_AI_MODEL

        if model_type == "backup":
            api_key = settings.BACKUP_AI_API_KEY
            base_url = settings.BACKUP_AI_BASE_URL
            model = settings.BACKUP_AI_MODEL

        system_prompt = prompt_manager.get_system_prompt("chat_stream")
        user_prompt = prompt_manager.get_user_prompt("chat_stream", context=context, query=query)

        try:
            # 使用 async with 确保资源释放
            async with AsyncOpenAI(api_key=api_key, base_url=base_url, default_headers=self._ai_default_headers()) as client:
                extra_body = {}
                if "modelscope" in str(client.base_url):
                    extra_body["enable_thinking"] = False

                logger.info(f"开始流式对话请求: model={model}, stream=True")
                stream = await client.chat.completions.create(
                    model=model,
                    messages=self._build_chat_messages(user_prompt, system_prompt),
                    stream=True,
                    temperature=0.7,
                    timeout=60,
                    extra_body=extra_body if extra_body else None,
                )
                logger.info("流式请求已建立，开始读取 chunks")
                chunk_count = 0
                async for chunk in stream:
                    logger.debug(f"收到原始块: {chunk}")
                    if not chunk.choices:
                        logger.debug(f"块中无选项: {chunk}")
                        continue
                    content = chunk.choices[0].delta.content
                    if content:
                        chunk_count += 1
                        # logger.debug(f"生成内容: {content!r}")
                        yield content
                    else:
                        logger.debug(f"块内容为空: {chunk}")
                logger.info(f"流式传输结束, 共发送 {chunk_count} 个 chunks")
        except Exception as e:
            logger.error(f"聊天流错误: {e}", exc_info=True)
            yield f"错误: {str(e)}"

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        输入:
        - `texts`: 待向量化文本列表

        输出:
        - 向量列表（与输入一一对应；失败时返回空向量）

        作用:
        - 调用 embedding 服务生成向量，用于语义检索与聚类
        """

        if not texts:
            return []
        if not self._has_embedding():
            return [[] for _ in texts]
        cleaned_texts = [str(t or "").replace("\n", " ").strip()[:1000] for t in texts]

        url = f"{settings.SILICONFLOW_BASE_URL.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {settings.SILICONFLOW_API_KEY}",
            "Content-Type": "application/json",
        }
        ai_headers = self._ai_default_headers()
        if ai_headers:
            headers.update(ai_headers)

        all_embeddings: List[List[float]] = [[] for _ in cleaned_texts]
        indexed_texts = [(idx, text) for idx, text in enumerate(cleaned_texts) if text]
        if not indexed_texts:
            return all_embeddings

        batch_size = 20

        for i in range(0, len(indexed_texts), batch_size):
            batch_items = indexed_texts[i : i + batch_size]
            batch_indices = [idx for idx, _ in batch_items]
            batch = [text for _, text in batch_items]
            payload = {
                "model": settings.EMBEDDING_MODEL,
                "input": batch,
                "encoding_format": "float",
            }
            try:
                async def do_embedding_request() -> Any:
                    async with aiohttp.ClientSession() as session:
                        async with session.post(url, headers=headers, json=payload, timeout=30) as resp:
                            if resp.status == 200:
                                data = await resp.json(content_type=None)
                                rows = data.get("data") if isinstance(data, dict) else None
                                if not isinstance(rows, list):
                                    self._log_embedding_error(
                                        f"❌ 向量 API 响应格式异常: status=200, model={settings.EMBEDDING_MODEL}, "
                                        f"batch={len(batch)}, body={json.dumps(data, ensure_ascii=False)[:500]}",
                                        status=200,
                                        body=json.dumps(data, ensure_ascii=False),
                                    )
                                    return [[] for _ in batch]
                                batch_res = sorted(rows, key=lambda x: x.get("index", 0))
                                embeddings = []
                                for item in batch_res:
                                    emb = item.get("embedding") if isinstance(item, dict) else None
                                    embeddings.append(emb if isinstance(emb, list) else [])
                                if len(embeddings) != len(batch):
                                    self._log_embedding_error(
                                        f"❌ 向量 API 返回数量异常: expected={len(batch)}, got={len(embeddings)}, "
                                        f"model={settings.EMBEDDING_MODEL}",
                                        status=200,
                                        body=f"count:{len(embeddings)}",
                                    )
                                return embeddings[:len(batch)] + [[] for _ in range(max(0, len(batch) - len(embeddings)))]
                            if resp.status == 401:
                                error_text = await resp.text()
                                logger.error(f"❌ 向量 API 认证失败 (401): {error_text}")
                                raise AIConfigurationError("Embedding API Key 无效")
                            error_text = await resp.text()
                            self._log_embedding_error(
                                f"❌ 向量 API 错误: status={resp.status}, model={settings.EMBEDDING_MODEL}, "
                                f"batch={len(batch)}, input_chars={sum(len(x) for x in batch)}, body={error_text[:500]}",
                                status=resp.status,
                                body=error_text,
                            )
                            return [[] for _ in batch]

                batch_embeddings = await concurrency_service.run_embedding(do_embedding_request)
                for idx, emb in zip(batch_indices, batch_embeddings):
                    all_embeddings[idx] = emb
            except AIConfigurationError:
                raise
            except Exception as e:
                logger.error(f"❌ 向量网络错误: {e}")
                for idx in batch_indices:
                    all_embeddings[idx] = []
        return all_embeddings

    async def verify_cluster_batch(self, pairs: List[Dict[str, str]]) -> List[bool]:
        """
        输入:
        - `pairs`: 待核验新闻对列表（leader/candidate 标题）

        输出:
        - 布尔列表（与输入顺序一致，表示是否同一事件）

        作用:
        - 使用大模型对相似候选进行批量核验，减少误合并
        """

        if not pairs:
            return []
        if not (self._has_main_llm() or self._has_backup_llm()):
            return [False] * len(pairs)

        system_prompt = prompt_manager.get_system_prompt("cluster_verification_batch")

        pairs_text = ""
        for i, p in enumerate(pairs):
            pairs_text += f"{i + 1}. [{p['leader']}] vs [{p['candidate']}]\n"
            
        user_content = prompt_manager.get_user_prompt("cluster_verification_batch", pairs_text=pairs_text)

        res = await self._call_llm_with_routes(
            user_content,
            system_prompt,
            prefer_backup=self._get_prefer_backup("CLUSTERING"),
        )
        if not res:
            logger.error("❌ 所有通道核验均失败，跳过本批次")
            return [False] * len(pairs)

        try:
            clean_res = res.strip()
            if clean_res.startswith("```"):
                start = clean_res.find("[")
                end = clean_res.rfind("]")
                if start != -1 and end != -1:
                    clean_res = clean_res[start : end + 1]
            else:
                start = clean_res.find("[")
                end = clean_res.rfind("]")
                if start != -1 and end != -1:
                    clean_res = clean_res[start : end + 1]

            # 尝试修复 Python 风格的布尔值
            clean_res = clean_res.replace("True", "true").replace("False", "false")

            results = extract_json_value(res, list)
            if results is None:
                bool_matches = re.findall(r'\b(true|false)\b', res, re.IGNORECASE)
                if len(bool_matches) == len(pairs):
                    results = [b.lower() == 'true' for b in bool_matches]

            if isinstance(results, list) and len(results) == len(pairs):
                return [parse_bool_value(x, default=False) for x in results]

            logger.error(f"❌ 批量核验返回格式错误: {results} (预期长度: {len(pairs)})")
        except AIConfigurationError:
            raise
        except Exception as e:
            logger.error(f"❌ 批量核验异常: {e}")

        return [False] * len(pairs)


ai_service = AIService()
