"""
OpenRouter Provider

Supports DeepSeek R1, Llama 4, Qwen3, and many open models.
Rate Limits: 20 RPM, 50 req/day (↑1K with $10 balance)
Best for: Model comparison, unified API access
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class OpenRouterProvider(BaseProvider):
    """OpenRouter provider for unified access to multiple models."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/codex-cli",
            "X-Title": "Codex CLI"
        })

    def _default_base_url(self) -> str:
        return "https://openrouter.ai/api/v1"

    def get_provider_name(self) -> str:
        return "OpenRouter"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available OpenRouter models."""
        return [
            {"id": "deepseek/deepseek-r1", "name": "DeepSeek R1", "context_window": 64000},
            {"id": "meta-llama/llama-4-scout", "name": "Llama 4 Scout", "context_window": 128000},
            {"id": "qwen/qwen-3-32b", "name": "Qwen3 32B", "context_window": 128000},
            {"id": "qwen/qwen-3-72b", "name": "Qwen3 72B", "context_window": 128000},
            {"id": "meta-llama/llama-3.3-70b-instruct", "name": "Llama 3.3 70B", "context_window": 128000},
            {"id": "anthropic/claude-3.5-sonnet", "name": "Claude 3.5 Sonnet", "context_window": 200000},
            {"id": "google/gemini-pro-1.5", "name": "Gemini Pro 1.5", "context_window": 2000000},
            {"id": "mistralai/mistral-large", "name": "Mistral Large", "context_window": 128000},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using OpenRouter API."""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            **kwargs
        }

        response = self.session.post(url, json=payload)
        response.raise_for_status()
        result = response.json()

        # Extract text from response
        text = ""
        if "choices" in result and len(result["choices"]) > 0:
            text = result["choices"][0].get("message", {}).get("content", "")

        return {
            "provider": self.get_provider_name(),
            "model": model,
            "text": text,
            "raw_response": result,
            "usage": result.get("usage", {})
        }

    def stream_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ):
        """Stream completion using OpenRouter API."""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            **kwargs
        }

        response = self.session.post(url, json=payload, stream=True)
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith("data: "):
                    yield line_str[6:]

    def get_rate_limits(self) -> Dict[str, Any]:
        """Return rate limit information for OpenRouter."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "20",
            "daily_requests": "50 (↑1K with $10 balance)",
            "best_for": "Model comparison, unified API access"
        }
