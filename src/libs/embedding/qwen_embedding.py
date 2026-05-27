"""Qwen (Alibaba Cloud DashScope) Embedding implementation.

Qwen Embedding uses an OpenAI-compatible API endpoint.
This provider subclasses OpenAIEmbedding with the Qwen-specific base URL.

https://help.aliyun.com/zh/model-studio/developer-reference/use-qwen-by-calling-api
"""

from __future__ import annotations

from typing import Any, Optional

from src.libs.embedding.openai_embedding import OpenAIEmbedding


class QwenEmbedding(OpenAIEmbedding):
    """Qwen Embedding provider implementation.
    
    Uses the OpenAI-compatible DashScope API endpoint.
    Supports text-embedding-v3 and other Qwen embedding models.
    
    Attributes:
        DEFAULT_BASE_URL: DashScope OpenAI-compatible endpoint.
    
    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> embedding = QwenEmbedding(settings)
        >>> vectors = embedding.embed(["hello world"])
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Qwen Embedding provider.
        
        Args:
            settings: Application settings containing Embedding configuration.
            api_key: Optional API key override. Falls back to settings or
                     DASHSCOPE_API_KEY env var.
            base_url: Optional base URL override. Defaults to DashScope endpoint.
            **kwargs: Additional configuration overrides.
        """
        super().__init__(settings, api_key=api_key, base_url=base_url, **kwargs)
        # Fall back to DASHSCOPE_API_KEY env var if api_key is still empty
        if not self.api_key:
            import os
            self.api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("QWEN_API_KEY")
