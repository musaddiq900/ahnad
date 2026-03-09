"""
Mistral AI Provider

Supports Mistral Large/Small, Codestral models.
Rate Limits: 2 RPM, 1B tokens/month
Best for: Code generation, European data residency
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class MistralProvider(BaseProvider):
    """Mistral AI provider for code and general models."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://api.mistral.ai/v1"

    def get_provider_name(self) -> str:
        return "Mistral AI"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Mistral models."""
        return [
            {"id": "mistral-large-latest", "name": "Mistral Large", "context_window": 128000},
            {"id": "mistral-small-latest", "name": "Mistral Small", "context_window": 32000},
            {"id": "codestral-latest", "name": "Codestral", "context_window": 32000},
            {"id": "mistral-embed", "name": "Mistral Embed", "context_window": 8192},
            {"id": "pixtral-large-latest", "name": "Pixtral Large", "context_window": 128000},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using Mistral AI API."""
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
        """Stream completion using Mistral AI API."""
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
        """Return rate limit information for Mistral AI."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "2",
            "monthly_tokens": "1B",
            "best_for": "Code generation, European data residency"
        }
