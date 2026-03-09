"""
Cohere Provider

Supports Command R+, Embed 4, Rerank 3.5 models.
Rate Limits: 20 RPM, 1K req/month
Best for: RAG pipelines, search & retrieval
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class CohereProvider(BaseProvider):
    """Cohere provider for RAG and enterprise models."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://api.cohere.com/v1"

    def get_provider_name(self) -> str:
        return "Cohere"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Cohere models."""
        return [
            {"id": "command-r-plus", "name": "Command R+", "context_window": 128000},
            {"id": "command-r", "name": "Command R", "context_window": 128000},
            {"id": "embed-english-v3.0", "name": "Embed English v3.0", "context_window": 512},
            {"id": "embed-multilingual-v3.0", "name": "Embed Multilingual v3.0", "context_window": 512},
            {"id": "rerank-english-v3.0", "name": "Rerank English v3.0", "context_window": 4096},
            {"id": "rerank-multilingual-v3.0", "name": "Rerank Multilingual v3.0", "context_window": 4096},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using Cohere API."""
        url = f"{self.base_url}/chat"
        
        payload = {
            "model": model,
            "message": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **kwargs
        }

        response = self.session.post(url, json=payload)
        response.raise_for_status()
        result = response.json()

        # Extract text from response
        text = result.get("text", "")

        return {
            "provider": self.get_provider_name(),
            "model": model,
            "text": text,
            "raw_response": result,
            "usage": result.get("meta", {}).get("tokens", {})
        }

    def stream_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ):
        """Stream completion using Cohere API."""
        url = f"{self.base_url}/chat"
        
        payload = {
            "model": model,
            "message": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            **kwargs
        }

        response = self.session.post(url, json=payload, stream=True)
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                yield line.decode('utf-8')

    def get_rate_limits(self) -> Dict[str, Any]:
        """Return rate limit information for Cohere."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "20",
            "monthly_requests": "1K",
            "best_for": "RAG pipelines, search & retrieval"
        }
