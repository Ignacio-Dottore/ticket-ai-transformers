"""
LLM Client Module

Unified interface for different LLM providers (OpenAI, Anthropic, local models).
Supports streaming, retries, and error handling.
"""

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Iterator
from enum import Enum

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"  # For local models via Ollama
    LOCAL = "local"  # For local models via transformers


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    provider: LLMProvider = LLMProvider.OPENAI
    model: str = "gpt-5-mini"  # or claude-3-5-sonnet-20241022, etc.
    temperature: float = 0.1  # Low for factual answers
    max_tokens: int = 1000
    api_key: Optional[str] = None  # Will use env var if not provided
    streaming: bool = False
    timeout: int = 60  # seconds


class BaseLLMClient(ABC):
    """Base class for LLM clients."""

    def __init__(self, config: LLMConfig):
        self.config = config

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate response from prompt."""
        pass

    @abstractmethod
    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Generate streaming response from prompt."""
        pass


class OpenAIClient(BaseLLMClient):
    """OpenAI API client."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI library not installed. Install with: pip install openai"
            )

        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY env var or pass api_key"
            )

        self.client = OpenAI(api_key=api_key, timeout=config.timeout)
        logger.info(f"Initialized OpenAI client with model: {config.model}")

    def generate(self, prompt: str) -> str:
        """Generate response using OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Generate streaming response using OpenAI API."""
        try:
            stream = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"OpenAI streaming error: {e}")
            raise


class AnthropicClient(BaseLLMClient):
    """Anthropic (Claude) API client."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError(
                "Anthropic library not installed. Install with: pip install anthropic"
            )

        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "Anthropic API key not found. Set ANTHROPIC_API_KEY env var or pass api_key"
            )

        self.client = Anthropic(api_key=api_key, timeout=config.timeout)
        logger.info(f"Initialized Anthropic client with model: {config.model}")

    def generate(self, prompt: str) -> str:
        """Generate response using Anthropic API."""
        try:
            response = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )
            return response.content[0].text

        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Generate streaming response using Anthropic API."""
        try:
            with self.client.messages.stream(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ],
            ) as stream:
                for text in stream.text_stream:
                    yield text

        except Exception as e:
            logger.error(f"Anthropic streaming error: {e}")
            raise


class OllamaClient(BaseLLMClient):
    """Ollama client using OpenAI-compatible API."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI library not installed. Install with: pip install openai"
            )

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.client = OpenAI(base_url=base_url, api_key="ollama", timeout=config.timeout)
        logger.info(f"Initialized Ollama client with model: {config.model} at {base_url}")

    def generate(self, prompt: str) -> str:
        """Generate response using Ollama."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            raise

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Generate streaming response using Ollama."""
        try:
            stream = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"Ollama streaming error: {e}")
            raise


class LocalLLMClient(BaseLLMClient):
    """Local model client using transformers."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)

        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            import torch
        except ImportError:
            raise ImportError(
                "Transformers not installed. Install with: pip install transformers torch"
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading local model {config.model} on {device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(config.model)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )

        self.pipeline = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device,
        )

        logger.info(f"Local model loaded successfully on {device}")

    def generate(self, prompt: str) -> str:
        """Generate response using local model."""
        try:
            outputs = self.pipeline(
                prompt,
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                do_sample=True,
                return_full_text=False,
            )
            return outputs[0]['generated_text']

        except Exception as e:
            logger.error(f"Local model error: {e}")
            raise

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Streaming not implemented for local models yet."""
        # For simplicity, just yield the full response
        response = self.generate(prompt)
        yield response


def create_llm_client(config: LLMConfig) -> BaseLLMClient:
    """
    Factory function to create appropriate LLM client.

    Args:
        config: LLM configuration

    Returns:
        Initialized LLM client
    """
    if config.provider == LLMProvider.OPENAI:
        return OpenAIClient(config)
    elif config.provider == LLMProvider.ANTHROPIC:
        return AnthropicClient(config)
    elif config.provider == LLMProvider.OLLAMA:
        return OllamaClient(config)
    elif config.provider == LLMProvider.LOCAL:
        return LocalLLMClient(config)
    else:
        raise ValueError(f"Unknown LLM provider: {config.provider}")
