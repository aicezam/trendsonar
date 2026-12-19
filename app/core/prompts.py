import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional
from app.core.config import BASE_DIR, get_settings
from app.core.logger import logger

DATA_DIR = BASE_DIR / "data"
PROMPTS_FILE = DATA_DIR / "prompts.json"
DEFAULTS_FILE = Path(__file__).parent / "prompts_defaults.json"
_PLACEHOLDER_RE = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})")
_EDITABLE_PROMPT_FIELDS = {"system_prompt", "user_prompt"}


def render_prompt_template(raw: str, kwargs: Dict[str, Any], *, prompt_key: str = "") -> str:
    """
    输入:
    - `raw`: 提示词原始模板文本
    - `kwargs`: 模板替换参数字典
    - `prompt_key`: 提示词标识（仅用于告警日志）

    输出:
    - 安全渲染后的提示词文本

    作用:
    - 仅替换单层命名占位符 `{var}`，避免模板中的 JSON 花括号 `{...}` 或 `{{...}}` 引发
      `str.format` 崩溃，也不因缺少单个可选变量导致全部有效变量退化为未替换文本。
    """

    if not raw:
        return ""

    missing_keys: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in kwargs:
            val = kwargs[name]
            return "" if val is None else str(val)
        missing_keys.append(name)
        return match.group(0)

    rendered = _PLACEHOLDER_RE.sub(_replace, raw)
    # 还原历史模板中为兼容 str.format 转义的双花括号
    rendered = rendered.replace("{{", "{").replace("}}", "}")
    if missing_keys:
        logger.warning(f"提示词模板渲染缺少变量 key={prompt_key}, missing={sorted(set(missing_keys))}")
    return rendered

class PromptManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._prompts: Dict[str, Dict[str, str]] = {}
        self.load_prompts()

    def _load_defaults(self) -> Dict[str, Dict[str, str]]:
        """从 JSON 文件加载默认提示词"""
        try:
            if not DEFAULTS_FILE.exists():
                logger.warning(f"默认提示词文件不存在: {DEFAULTS_FILE}")
                return {}
            with open(DEFAULTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"加载默认提示词失败: {e}")
            return {}

    def load_prompts(self):
        """加载提示词，如果文件不存在则创建默认文件"""
        defaults = self._load_defaults()

        if not PROMPTS_FILE.exists():
            if defaults:
                self._save_prompts(defaults)
                self._prompts = defaults
            else:
                self._prompts = {}
        else:
            try:
                with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
                    user_prompts = json.load(f)
                
                # 以默认配置为基础，合并用户配置
                # 1. 复制默认配置作为起点 (包含所有系统定义的 key)
                final_prompts = defaults.copy()
                
                modified = False
                
                # 2. 遍历用户配置，覆盖默认值
                deprecated_keys = ["report_brief_keyword", "report_brief_global"]
                
                for key, user_val in user_prompts.items():
                    # 跳过废弃的 key
                    if key in deprecated_keys:
                        modified = True
                        continue
                        
                    if key in final_prompts:
                        # 如果 key 是系统定义的，使用用户的配置覆盖
                        # 但强制同步 group 字段（确保分组最新）
                        default_group = final_prompts[key].get("group")
                        if user_val.get("group") != default_group:
                            user_val["group"] = default_group
                            modified = True
                        
                        final_prompts[key] = user_val
                    else:
                        # 用户文件中有，但默认配置中没有的 key
                        # 可能是用户自定义的，保留它
                        final_prompts[key] = user_val

                # 3. 检查是否有新增加的默认 key (user_prompts 中缺失的)
                for key in defaults:
                    if key not in user_prompts:
                        modified = True
                
                self._prompts = final_prompts
                
                if modified:
                    self._save_prompts(self._prompts)

            except Exception as e:
                logger.error(f"加载提示词文件失败: {e}，将使用默认提示词")
                self._prompts = defaults

    def _save_prompts(self, prompts: Dict[str, Dict[str, str]]):
        """以临时文件原子方式保存提示词到磁盘，防止并发写入损坏文件"""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = PROMPTS_FILE.with_name(f".{PROMPTS_FILE.name}.{os.getpid()}.{time.time_ns()}.tmp")
        with self._lock:
            try:
                tmp_path.write_text(json.dumps(prompts, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp_path, PROMPTS_FILE)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

    def get_prompt(self, key: str) -> Dict[str, str]:
        """获取指定 key 的提示词配置"""
        return self._prompts.get(key, {})

    def get_system_prompt(self, key: str, **kwargs) -> str:
        """获取格式化后的 system prompt"""
        p = self.get_prompt(key)
        raw = p.get("system_prompt", "")
        if not raw:
            return ""
        return render_prompt_template(raw, kwargs, prompt_key=f"{key}.system")

    def get_user_prompt(self, key: str, **kwargs) -> str:
        """获取格式化后的 user prompt"""
        p = self.get_prompt(key)
        raw = p.get("user_prompt", "")
        if not raw:
            return ""
        return render_prompt_template(raw, kwargs, prompt_key=f"{key}.user")

    def update_prompt(self, key: str, data: Dict[str, Any]):
        """更新提示词配置，仅允许修改白名单字段（system_prompt / user_prompt）"""
        if key not in self._prompts:
            raise KeyError(f"Prompt key not found: {key}")
        filtered = {
            field: str(value)
            for field, value in (data or {}).items()
            if field in _EDITABLE_PROMPT_FIELDS and value is not None
        }
        if not filtered:
            return
        self._prompts[key].update(filtered)
        self._save_prompts(self._prompts)

    def get_all_prompts(self) -> Dict[str, Dict[str, str]]:
        """获取所有提示词"""
        return self._prompts

# 全局单例
prompt_manager = PromptManager()
