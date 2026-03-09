"""
Groq Provider

Supports Llama 3.3 70B, Llama 4 Scout, Qwen3 models.
Rate Limits: 30 RPM, 1K req/day (70B models)
Best for: Speed-critical apps (300+ tokens/sec)
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class GroqProvider(BaseProvider):
    """Groq provider for ultra-fast inference models."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://api.groq.com/openai/v1"

    def get_provider_name(self) -> str:
        return "Groq"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Groq models."""
        return [
            {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B", "context_window": 128000},
            {"id": "llama-4-scout", "name": "Llama 4 Scout", "context_window": 128000},
            {"id": "qwen-3-32b", "name": "Qwen3 32B", "context_window": 128000},
            {"id": "qwen-3-72b", "name": "Qwen3 72B", "context_window": 128000},
            {"id": "mixtral-8x7b", "name": "Mixtral 8x7B", "context_window": 32000},
            {"id": "gemma2-9b-it", "name": "Gemma2 9B", "context_window": 8192},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using Groq API."""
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
        """Stream completion using Groq API."""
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
        """Return rate limit information for Groq."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "30",
            "daily_requests": "1K (70B models)",
            "best_for": "Speed-critical apps (300+ tokens/sec)"
        }
