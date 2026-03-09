"""
HuggingFace Provider

Supports 300+ community models.
Rate Limits: Small monthly credits, cold starts
Best for: Specialized/niche models, research
"""

import requests
from typing import Optional, Dict, Any, List

from .base import BaseProvider


class HuggingFaceProvider(BaseProvider):
    """HuggingFace provider for community models."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        super().__init__(api_key, base_url)
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _default_base_url(self) -> str:
        return "https://api-inference.huggingface.co/models"

    def get_provider_name(self) -> str:
        return "HuggingFace"

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of popular HuggingFace models."""
        return [
            {"id": "meta-llama/Llama-3.3-70B-Instruct", "name": "Llama 3.3 70B Instruct", "context_window": 128000},
            {"id": "Qwen/Qwen3-32B", "name": "Qwen3 32B", "context_window": 128000},
            {"id": "mistralai/Mistral-Large-Instruct-2407", "name": "Mistral Large", "context_window": 128000},
            {"id": "google/gemma-3-27b-it", "name": "Gemma 3 27B", "context_window": 128000},
            {"id": "deepseek-ai/DeepSeek-R1", "name": "DeepSeek R1", "context_window": 64000},
            {"id": "CohereForAI/c4ai-command-r-plus", "name": "Command R+", "context_window": 128000},
            {"id": "microsoft/Phi-3-medium-128k-instruct", "name": "Phi-3 Medium", "context_window": 128000},
            {"id": "stabilityai/stable-diffusion-xl-base-1.0", "name": "SDXL 1.0", "task": "text-to-image"},
        ]

    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate completion using HuggingFace Inference API."""
        url = f"{self.base_url}/{model}"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                **kwargs
            }
        }

        response = self.session.post(url, json=payload)
        response.raise_for_status()
        result = response.json()

        # Extract text from response (different formats depending on model)
        text = ""
        if isinstance(result, list) and len(result) > 0:
            if isinstance(result[0], dict):
                text = result[0].get("generated_text", "")
            elif isinstance(result[0], list) and len(result[0]) > 0:
                text = result[0][0].get("generated_text", "")
        elif isinstance(result, dict):
            text = result.get("generated_text", "")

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
        """Stream completion using HuggingFace API (limited support)."""
        # HuggingFace Inference API doesn't support streaming directly
        # Return the full response as a single chunk
        result = self.generate_completion(prompt, model, max_tokens, temperature, **kwargs)
        yield result["text"]

    def get_rate_limits(self) -> Dict[str, Any]:
        """Return rate limit information for HuggingFace."""
        return {
            "provider": self.get_provider_name(),
            "credits": "Small monthly credits",
            "note": "Cold starts may occur for less popular models",
            "best_for": "Specialized/niche models, research"
        }
