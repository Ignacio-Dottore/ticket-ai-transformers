"""
RAG (Retrieval-Augmented Generation) Module

Combines hybrid search with LLM generation for question answering.
"""

from .pipeline import RAGPipeline, RAGConfig, RAGResponse
from .context_builder import RAGContextBuilder, ContextConfig
from .llm_client import create_llm_client, LLMConfig, LLMProvider
from .prompts import PromptType, get_prompt_template, auto_select_prompt_type

__all__ = [
    "RAGPipeline",
    "RAGConfig",
    "RAGResponse",
    "RAGContextBuilder",
    "ContextConfig",
    "create_llm_client",
    "LLMConfig",
    "LLMProvider",
    "PromptType",
    "get_prompt_template",
    "auto_select_prompt_type",
]
