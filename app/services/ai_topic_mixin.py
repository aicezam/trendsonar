"""
本文件封装专题相关的 AI 推理与总结能力，作为 `AIService` 的 Mixin 模块。
主要类:
- `AITopicMixin`: 提供候选专题审核、专题新闻匹配核验、时间轴合成与局部刷新、专题去重、初始摘要及深度综述等方法。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.core.exceptions import AIConfigurationError
from app.core.logger import setup_logger
from app.core.prompts import prompt_manager
from app.utils.ai_json import extract_json_value, parse_bool_value

logger = setup_logger("AIService")


class AITopicMixin:
    """
    输入:
    - 依赖宿主 `AIService` 提供的 `_has_main_llm`、`_has_backup_llm`、`_get_prefer_backup`、`_call_llm_with_routes`

    输出:
    - 专题审核、匹配、时间轴合成与综述结果

    作用:
    - 将专题相关的提示词编排和响应解析从 `ai_service.py` 拆分，保持单文件职责清晰且篇幅受控。
    """

    def _extract_json_array_text(self, text: str) -> str:
        """
        输入:
        - `text`: 大模型返回文本

        输出:
        - 尽量提取出的 JSON 数组文本

        作用:
        - 兼容模型偶尔包裹 Markdown 或解释文字的情况。
        """

        clean = str(text or "").replace("```json", "").replace("```", "").strip()
        start = clean.find("[")
        end = clean.rfind("]")
        if start != -1 and end != -1 and end > start:
            return clean[start : end + 1]
        return clean

    async def evaluate_topic_candidates(
        self,
        candidates: List[Dict[str, Any]],
        existing_topics: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        输入:
        - `candidates`: 程序聚类出的候选事件证据包
        - `existing_topics`: 现有活跃专题列表

        输出:
        - 审核决策列表，包含 create/merge/reject

        作用:
        - 只让大模型审核高价值候选簇，避免从大量标题中自由生成专题。
        """

        if not candidates:
            return []
        if not (self._has_main_llm() or self._has_backup_llm()):
            logger.warning("⚠️ 未配置 LLM，候选专题审核跳过")
            return []

        batch_size = max(1, getattr(get_settings(), "TOPIC_DISCOVERY_AI_BATCH_SIZE", 15))
        existing_topics = existing_topics or []
        limited_existing = [
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "summary": str(item.get("summary") or item.get("description") or "")[:180],
            }
            for item in existing_topics[:50]
        ]
        existing_topics_text = json.dumps(limited_existing, ensure_ascii=False, default=str)
        # 该提示词不需要变量插值，直接读取原文可兼容已缓存的历史提示词。
        system_prompt = prompt_manager.get_prompt("topic_candidate_evaluation").get("system_prompt", "")
        prefer_backup = self._get_prefer_backup("TOPIC_EVAL")

        decisions: List[Dict[str, Any]] = []
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            candidates_text = json.dumps(batch, ensure_ascii=False, default=str)
            user_prompt = prompt_manager.get_user_prompt(
                "topic_candidate_evaluation",
                existing_topics_text=existing_topics_text,
                candidates_text=candidates_text,
            )
            logger.info(f"🤖 审核候选专题事件簇: {len(batch)} 个")
            res = await self._call_llm_with_routes(
                user_prompt,
                system_prompt,
                prefer_backup=prefer_backup,
                temperature=0.1,
            )
            if not res:
                logger.warning("⚠️ 候选专题审核失败，本批次默认不放行")
                continue

            try:
                results = extract_json_value(res, list)
            except AIConfigurationError:
                raise
            except Exception as e:
                logger.error(f"❌ 候选专题审核解析失败: {e}\nRaw: {res}")
                continue

            if not isinstance(results, list):
                logger.warning("⚠️ 候选专题审核返回结构不是数组，本批次跳过")
                continue

            for item in results:
                if not isinstance(item, dict):
                    continue
                cluster_id = str(item.get("cluster_id") or "").strip()
                decision = str(item.get("decision") or "reject").strip().lower()
                if decision not in {"create", "merge", "reject"}:
                    decision = "reject"
                existing_topic_id = item.get("existing_topic_id")
                try:
                    existing_topic_id = int(existing_topic_id) if existing_topic_id is not None else None
                except (TypeError, ValueError):
                    existing_topic_id = None
                decisions.append(
                    {
                        "cluster_id": cluster_id,
                        "decision": decision,
                        "name": str(item.get("name") or "").strip()[:80],
                        "summary": str(item.get("summary") or "").strip()[:600],
                        "existing_topic_id": existing_topic_id,
                        "reason": str(item.get("reason") or "").strip()[:300],
                    }
                )

        return decisions

    async def verify_topic_match_batch(self, tasks: List[Dict[str, str]]) -> List[Tuple[bool, str]]:
        """
        输入:
        - `tasks`: 任务列表，包含 `{"topic_name": ..., "topic_summary": ..., "news_title": ..., "news_summary": ...}`

        输出:
        - 结果列表，包含 `(是否匹配, 理由)`

        作用:
        - 批量核验候选新闻是否属于同一专题事件，失败时 fail-closed 返回 False。
        """

        if not tasks:
            return []

        logger.info(f"🤖 批量核验专题匹配: {len(tasks)} 组")
        for i, t in enumerate(tasks[:3]):
            logger.info(f"   [{i}] 专题: {t['topic_name']} <-> 新闻: {t['news_title']}")

        system_prompt = prompt_manager.get_system_prompt("topic_match_batch")

        tasks_text = ""
        for idx, task in enumerate(tasks):
            tasks_text += (
                f"--- 第 {idx+1} 组 ---\n"
                f"【专题】{task['topic_name']}\n"
                f"【专题概览】{(task['topic_summary'] or '')[:300]}\n"
                f"【新闻标题】{task['news_title']}\n"
                f"【新闻摘要】{(task['news_summary'] or '')[:300]}\n"
            )

        user_prompt = prompt_manager.get_user_prompt("topic_match_batch", tasks_text=tasks_text)

        prefer_backup = self._get_prefer_backup("TOPIC_MATCH")
        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=prefer_backup,
            temperature=0.1,
        )
        if not res:
            return [(False, "AI调用失败")] * len(tasks)

        try:
            results = extract_json_value(res, list)
            output: List[Tuple[bool, str]] = []
            if isinstance(results, list):
                for item in results:
                    if not isinstance(item, dict):
                        output.append((False, "条目格式异常"))
                        continue
                    is_match = parse_bool_value(item.get("match"), default=False)
                    reason = str(item.get("reason") or "无理由")
                    output.append((is_match, reason))

                if len(output) < len(tasks):
                    output.extend([(False, "返回数量不足")] * (len(tasks) - len(output)))

                return output[: len(tasks)]
        except AIConfigurationError:
            raise
        except Exception as e:
            logger.error(f"批量专题核验解析失败: {e}")

        return [(False, "解析异常")] * len(tasks)

    async def generate_daily_timeline_events(
        self,
        date_str: str,
        news_items: List[Dict[str, Any]],
        topic_name: Optional[str] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        输入:
        - `date_str`: 日期字符串
        - `news_items`: 当日候选新闻列表
        - `topic_name`: 可选专题名称

        输出:
        - 合成后的时间轴事件列表；AI 判定全部无关返回 `[]`，调用或解析失败返回 `None`

        作用:
        - 将专题当日多条新闻提炼为关键进展节点，避免调用失败与“无相关进展”混淆。
        """

        if not news_items:
            return []

        logger.info(f"🤖 正在为 {date_str} 合成时间轴事件 (共 {len(news_items)} 条新闻)...")

        focus_instruction = ""
        if topic_name:
            focus_instruction = prompt_manager.get_user_prompt("topic_timeline_focus", topic_name=topic_name)

        max_events = max(1, int(getattr(get_settings(), "TOPIC_TIMELINE_MAX_EVENTS_PER_DAY", 4) or 4))
        system_prompt = prompt_manager.get_system_prompt(
            "topic_timeline_generation",
            focus_instruction=focus_instruction,
            max_events=max_events,
        )

        topic_focus = f"专题名称：{topic_name}\n" if topic_name else ""
        news_list = ""
        for item in news_items:
            news_list += f"[ID: {item['id']}] {item['title']}\n摘要: {(item['summary'] or '')[:140]}\n\n"

        user_prompt = prompt_manager.get_user_prompt(
            "topic_timeline_generation",
            date_str=date_str,
            topic_focus=topic_focus,
            news_list=news_list,
        )

        prefer_backup = self._get_prefer_backup("TOPIC_TIMELINE")
        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=prefer_backup,
            temperature=0.2,
        )

        if not res:
            return None

        try:
            events = extract_json_value(res, list)
            if not isinstance(events, list):
                logger.error(f"❌ 时间轴合成返回非数组结构\nRaw: {res}")
                return None
            return [ev for ev in events if isinstance(ev, dict)]
        except AIConfigurationError:
            raise
        except Exception as e:
            logger.error(f"❌ 解析时间轴合成结果失败: {e}\nRaw: {res}")
            return None

    async def regenerate_timeline_item_summary(
        self,
        topic_name: str,
        event_time: str,
        current_content: str,
        news_items: List[Dict[str, Any]],
    ) -> Optional[str]:
        """
        输入:
        - `topic_name`: 专题名称
        - `event_time`: 时间轴节点时间
        - `current_content`: 当前节点摘要
        - `news_items`: 节点关联新闻，包含标题、摘要、来源等

        输出:
        - 新的时间轴节点摘要；生成失败返回 None

        作用:
        - 针对单个时间轴节点重新生成更清晰的摘要，供详情页局部刷新使用。
        """

        if not news_items:
            return None

        news_lines: List[str] = []
        for idx, item in enumerate(news_items[:8], start=1):
            title = str(item.get("title") or "").strip()
            source = str(item.get("source") or "").strip()
            summary = str(item.get("summary") or item.get("content") or "").replace("\n", " ").strip()
            news_lines.append(f"{idx}. 标题：{title}\n来源：{source or '未知来源'}\n摘要：{summary[:260]}")

        system_prompt = prompt_manager.get_system_prompt("topic_timeline_item_refresh")
        user_prompt = prompt_manager.get_user_prompt(
            "topic_timeline_item_refresh",
            topic_name=topic_name,
            event_time=event_time,
            current_content=(current_content or "")[:600],
            news_list="\n\n".join(news_lines),
        )

        prefer_backup = self._get_prefer_backup("TOPIC_TIMELINE")
        res = await self._call_llm_with_routes(user_prompt, system_prompt, prefer_backup=prefer_backup)
        if not res:
            return None

        return res.replace("```", "").strip().strip('"').strip()

    async def check_topic_duplicate(
        self,
        new_name: str,
        new_desc: str,
        existing_name: str,
        existing_desc: str,
    ) -> Tuple[bool, str]:
        """
        输入:
        - `new_name`/`new_desc`: 待创建专题名称与摘要
        - `existing_name`/`existing_desc`: 已有专题名称与摘要

        输出:
        - `(是否重复, 判定理由)`

        作用:
        - 判断两个专题是否实质上指向同一个事件，避免重复立项。
        """

        system_prompt = prompt_manager.get_system_prompt("topic_duplicate_check")
        user_prompt = prompt_manager.get_user_prompt(
            "topic_duplicate_check",
            new_name=new_name,
            new_desc=new_desc[:500],
            existing_name=existing_name,
            existing_desc=existing_desc[:500],
        )

        prefer_backup = self._get_prefer_backup("TOPIC_MATCH")
        res = await self._call_llm_with_routes(
            user_prompt,
            system_prompt,
            prefer_backup=prefer_backup,
            temperature=0.1,
        )
        if not res:
            return False, "AI调用失败"

        try:
            data = extract_json_value(res, dict)
            if isinstance(data, dict):
                return parse_bool_value(data.get("duplicate"), default=False), str(data.get("reason") or "无理由")
            return False, "解析失败"
        except Exception:
            return False, "解析失败"

    async def generate_topic_initial_summary(self, topic_name: str, news_list: List[Dict[str, str]]) -> str:
        """
        输入:
        - `topic_name`: 专题名称
        - `news_list`: 新闻列表 [{"title": "...", "content": "..."}, ...]

        输出:
        - 专题初始事实摘要（纯文本）

        作用:
        - 生成基于事实的快速摘要，用于专题审核与去重。
        """

        if not news_list:
            return ""

        logger.info(f"🤖 生成专题初始摘要: {topic_name} ({len(news_list)} 条新闻)")

        input_text = ""
        for i, item in enumerate(news_list[:15]):
            t = (item.get("title") or "").replace("\n", " ")
            c = (item.get("summary") or item.get("content") or "")[:200].replace("\n", " ")
            input_text += f"[{i+1}] {t}\n   内容: {c}\n\n"

        system_prompt = prompt_manager.get_system_prompt("topic_initial_summary")
        user_prompt = prompt_manager.get_user_prompt(
            "topic_initial_summary",
            topic_name=topic_name,
            input_text=input_text,
        )

        prefer_backup = self._get_prefer_backup("TOPIC_INITIAL_SUMMARY")
        res = await self._call_llm_with_routes(user_prompt, system_prompt, prefer_backup=prefer_backup)
        if res:
            return res.strip()
        return ""

    async def generate_topic_overview(self, topic_name: str, news_list: List[Dict[str, str]]) -> str:
        """
        输入:
        - `topic_name`: 专题名称
        - `news_list`: 新闻列表 [{"title": "...", "content": "..."}, ...]

        输出:
        - 专题多维度综述（纯文本）

        作用:
        - 从“事件背景”、“发展过程”、“各方观点”、“未来展望”等维度对专题进行深度总结。
        """

        if not news_list:
            return ""

        logger.info(f"🤖 生成专题综述: {topic_name} ({len(news_list)} 条新闻)")

        input_text = ""
        for i, item in enumerate(news_list[:30]):
            t = (item.get("title") or "").replace("\n", " ")
            c = (item.get("summary") or item.get("content") or "")[:200].replace("\n", " ")
            input_text += f"[{i+1}] {t}\n   摘要: {c}\n\n"

        system_prompt = prompt_manager.get_system_prompt("topic_overview")
        user_prompt = prompt_manager.get_user_prompt(
            "topic_overview",
            topic_name=topic_name,
            input_text=input_text,
        )

        prefer_backup = self._get_prefer_backup("TOPIC_OVERVIEW")
        res = await self._call_llm_with_routes(user_prompt, system_prompt, prefer_backup=prefer_backup)
        if res:
            return res.strip()
        return ""
