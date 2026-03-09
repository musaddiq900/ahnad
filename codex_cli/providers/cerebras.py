"""
Cerebras Provider

Supports Llama 3.3 70B, Qwen3 32B/235B models.
Rate Limits: 30 RPM, 1M tokens/day
Best for: Agentic workflows, ultra-fast inference
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class CerebrasProvider(BaseProvider):
    """Cerebras provider for ultra-fast inference."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://api.cerebras.ai/v1"

    def get_provider_name(self) -> str:
        return "Cerebras"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Cerebras models."""
        return [
            {"id": "llama-3.3-70b", "name": "Llama 3.3 70B", "context_window": 128000},
            {"id": "qwen-3-32b", "name": "Qwen3 32B", "context_window": 128000},
            {"id": "qwen-3-235b", "name": "Qwen3 235B", "context_window": 128000},
            {"id": "llama-3.1-8b", "name": "Llama 3.1 8B", "context_window": 128000},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using Cerebras API."""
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
        """Stream completion using Cerebras API."""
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
        """Return rate limit information for Cerebras."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "30",
            "daily_tokens": "1M",
            "best_for": "Agentic workflows, ultra-fast inference"
        }
