"""
Cloudflare Workers AI Provider

Supports Llama 3.2, Mistral 7B, FLUX.2 models.
Rate Limits: 10K neurons/day
Best for: Edge deployment, global low-latency apps
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class CloudflareProvider(BaseProvider):
    """Cloudflare Workers AI provider for edge inference."""

    def __init__(self, api_key: str, base_url: Optional[str] = None, account_id: Optional[str] = None):
        self.account_id = account_id
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run" if self.account_id else ""

    def get_provider_name(self) -> str:
        return "Cloudflare Workers AI"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Cloudflare models."""
        return [
            {"id": "@cf/meta/llama-3.2-1b-instruct", "name": "Llama 3.2 1B", "context_window": 8192},
            {"id": "@cf/meta/llama-3.2-3b-instruct", "name": "Llama 3.2 3B", "context_window": 8192},
            {"id": "@cf/mistral/mistral-7b-instruct-v0.1", "name": "Mistral 7B", "context_window": 8192},
            {"id": "@cf/meta/llama-3-8b-instruct", "name": "Llama 3 8B", "context_window": 8192},
            {"id": "@cf/black-forest-labs/flux-1-schnell", "name": "FLUX.2 Schnell", "context_window": 1024},
            {"id": "@cf/qwen/qwen1.5-7b-chat-awq", "name": "Qwen1.5 7B", "context_window": 8192},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using Cloudflare Workers AI API."""
        if not self.account_id:
            raise ValueError("Account ID is required for Cloudflare Workers AI")
            
        url = f"{self.base_url}/{model}"
        
        payload = {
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
        if "result" in result:
            text = result["result"].get("response", "")
            if not text and "messages" in result["result"]:
                messages = result["result"]["messages"]
                if messages:
                    text = messages[-1].get("content", "")

        return {
            "provider": self.get_provider_name(),
            "model": model,
            "text": text,
            "raw_response": result,
        }

    def stream_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ):
        """Stream completion using Cloudflare Workers AI API."""
        if not self.account_id:
            raise ValueError("Account ID is required for Cloudflare Workers AI")
            
        url = f"{self.base_url}/{model}"
        
        payload = {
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
                yield line.decode('utf-8')

    def get_rate_limits(self) -> Dict[str, Any]:
        """Return rate limit information for Cloudflare Workers AI."""
        return {
            "provider": self.get_provider_name(),
            "daily_neurons": "10K",
            "best_for": "Edge deployment, global low-latency apps"
        }
