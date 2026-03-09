"""
NVIDIA NIM Provider

Supports DeepSeek R1, Llama, Kimi K2.5 models.
Rate Limits: 40 RPM, 1K credits on signup
Best for: Enterprise evaluation, self-hosted planning
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class NVIDIAProvider(BaseProvider):
    """NVIDIA NIM provider for enterprise AI inference."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://integrate.api.nvidia.com/v1"

    def get_provider_name(self) -> str:
        return "NVIDIA NIM"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available NVIDIA NIM models."""
        return [
            {"id": "deepseek-ai/deepseek-r1", "name": "DeepSeek R1", "context_window": 64000},
            {"id": "meta/llama-3.3-70b-instruct", "name": "Llama 3.3 70B", "context_window": 128000},
            {"id": "meta/llama-3.1-405b-instruct", "name": "Llama 3.1 405B", "context_window": 128000},
            {"id": "moonshotai/kimi-k2-instruct", "name": "Kimi K2.5", "context_window": 256000},
            {"id": "qwen/qwen-3-32b", "name": "Qwen3 32B", "context_window": 128000},
            {"id": "google/gemma-3-27b-it", "name": "Gemma 3 27B", "context_window": 128000},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using NVIDIA NIM API."""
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
        """Stream completion using NVIDIA NIM API."""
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
        """Return rate limit information for NVIDIA NIM."""
        return {
            "provider": self.get_provider_name(),
            "rpm": "40",
            "signup_credits": "1K",
            "best_for": "Enterprise evaluation, self-hosted planning"
        }
