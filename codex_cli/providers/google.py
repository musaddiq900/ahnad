"""
Google AI Studio Provider

Supports Gemini 2.5 Pro/Flash, Gemma 3 models.
Rate Limits: 5-15 RPM, 250K TPM, 250K tokens/day
Best for: Prototyping, multimodal apps, long-context tasks
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class GoogleProvider(BaseProvider):
    """Google AI Studio provider for Gemini and Gemma models."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json"
        })

    def _default_base_url(self) -> str:
        return "https://generativelanguage.googleapis.com/v1beta"

    def get_provider_name(self) -> str:
        return "Google AI Studio"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Google models."""
        return [
            {"id": "gemini-2.5-pro", "name": "Gemini 2.5 Pro", "context_window": 2000000},
            {"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash", "context_window": 1000000},
            {"id": "gemma-3-27b", "name": "Gemma 3 27B", "context_window": 128000},
            {"id": "gemma-3-12b", "name": "Gemma 3 12B", "context_window": 128000},
            {"id": "gemma-3-4b", "name": "Gemma 3 4B", "context_window": 128000},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using Google AI Studio API."""
        url = f"{self.base_url}/models/{model}:generateContent"
        
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
                **kwargs
            }
        }

        params = {"key": self.api_key}
        
        response = self.session.post(url, json=payload, params=params)
        response.raise_for_status()
        result = response.json()

        # Extract text from response
        text = ""
        if "candidates" in result and len(result["candidates"]) > 0:
            content = result["candidates"][0].get("content", {})
            parts = content.get("parts", [])
            if parts:
                text = parts[0].get("text", "")

        return {
            "provider": self.get_provider_name(),
            "model": model,
            "text": text,
            "raw_response": result,
            "usage": result.get("usageMetadata", {})
        }

    def stream_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ):
        """Stream completion using Google AI Studio API."""
        url = f"{self.base_url}/models/{model}:streamGenerateContent"
        
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
                **kwargs
            }
        }

        params = {"key": self.api_key, "alt": "sse"}
        
        response = self.session.post(url, json=payload, params=params, stream=True)
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                yield line.decode('utf-8')

    def get_rate_limits(self) -> Dict[str, Any]:
        """Return rate limit information for Google AI Studio."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "5-15",
            "tpm": "250K",
            "daily_tokens": "250K",
            "best_for": "Prototyping, multimodal apps, long-context tasks"
        }
