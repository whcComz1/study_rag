"""
LLM 大语言模型服务
使用 OpenAI 兼容接口调用通义千问等模型
"""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from backend.config import API_KEY, BASE_URL, LLM_MODEL, LLM_TEMPERATURE


class LLMService:
    """
    LLM 问答服务类
    负责调用大语言模型生成回答
    """
    def __init__(self) -> None:
        # 初始化 ChatOpenAI 客户端（兼容 OpenAI API 格式）
        # 实际调用的是阿里百炼的 qwen-plus 模型
        self.model = ChatOpenAI(
            api_key=API_KEY,  # API 密钥
            base_url=BASE_URL,  # API 基础 URL
            model=LLM_MODEL,  # 模型名称（如 qwen-plus）
            temperature=LLM_TEMPERATURE,  # 温度参数，控制回答的随机性（0-1）
        )

    def ask(self, system_prompt: str, user_prompt: str) -> str:
        """
        调用 LLM 生成回答
        
        Args:
            system_prompt: 系统提示词（定义 AI 角色和规则）
            user_prompt: 用户提示词（包含问题和参考资料）
            
        Returns:
            LLM 生成的回答文本
        """
        # 构造消息列表：系统消息 + 用户消息
        response = self.model.invoke(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        return response.content