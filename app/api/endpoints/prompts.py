"""
本文件用于提供管理后台提示词查询与编辑接口，全部路由受管理员会话鉴权保护。
主要对象与函数:
- `PromptUpdatePayload`: 严格校验允许修改的提示词字段（仅 `system_prompt` / `user_prompt`）
- `get_prompts`: 获取全部提示词配置
- `update_prompt`: 更新指定提示词的模板内容
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.api.deps import verify_admin_access
from app.core.prompts import prompt_manager

router = APIRouter(
    prefix="/api",
    tags=["prompts"],
    dependencies=[Depends(verify_admin_access)],
)


class PromptUpdatePayload(BaseModel):
    """限制仅允许修改提示词正文，禁止覆盖标题、分组和说明等展示元数据。"""

    model_config = ConfigDict(extra="ignore")

    system_prompt: Optional[str] = Field(default=None, max_length=20000)
    user_prompt: Optional[str] = Field(default=None, max_length=20000)


@router.get("/system/prompts", response_model=Dict[str, Any])
async def get_prompts():
    """
    输入:
    - 无（需管理员会话鉴权）

    输出:
    - 全量提示词字典

    作用:
    - 为管理后台提示词编辑页提供当前配置
    """
    return prompt_manager.get_all_prompts()


@router.post("/system/prompts/{key}")
async def update_prompt(key: str, payload: PromptUpdatePayload):
    """
    输入:
    - `key`: 提示词键名
    - `payload`: 仅包含 `system_prompt` / `user_prompt` 的更新请求体

    输出:
    - 更新后的提示词配置

    作用:
    - 安全更新指定提示词配置并持久化到 `data/prompts.json`
    """
    prompts = prompt_manager.get_all_prompts()
    if key not in prompts:
        raise HTTPException(status_code=404, detail="Prompt key not found")

    update_data = payload.model_dump(exclude_none=True)
    if not update_data:
        raise HTTPException(status_code=400, detail="至少需要提供 system_prompt 或 user_prompt")

    prompt_manager.update_prompt(key, update_data)
    return {"status": "success", "data": prompt_manager.get_prompt(key)}
