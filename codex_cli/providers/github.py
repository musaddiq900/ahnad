"""
GitHub Models Provider

Supports GPT-4o, o3, DeepSeek-R1, Grok-3 models.
Rate Limits: 10-15 RPM, 50-150 req/day
Best for: Quick testing, GitHub ecosystem integration
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class GitHubProvider(BaseProvider):
    """GitHub Models provider for GitHub ecosystem integration."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://models.github.ai/v1"

    def get_provider_name(self) -> str:
        return "GitHub Models"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available GitHub Models."""
        return [
            {"id": "gpt-4o", "name": "GPT-4o", "context_window": 128000},
            {"id": "o3-mini", "name": "o3 Mini", "context_window": 200000},
            {"id": "deepseek-r1", "name": "DeepSeek-R1", "context_window": 64000},
            {"id": "grok-3", "name": "Grok-3", "context_window": 128000},
            {"id": "phi-3-medium", "name": "Phi-3 Medium", "context_window": 128000},
            {"id": "mistral-large", "name": "Mistral Large", "context_window": 128000},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using GitHub Models API."""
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
        """Stream completion using GitHub Models API."""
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
        """Return rate limit information for GitHub Models."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "10-15",
            "daily_requests": "50-150",
            "best_for": "Quick testing, GitHub ecosystem integration"
        }
