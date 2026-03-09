"""
Multi-LLM Provider CLI Tool

A command-line interface for interacting with multiple LLM providers
similar to OpenAI Codex, supporting various AI model APIs.
"""

from .providers.base import BaseProvider
from .providers.google import GoogleProvider
from .providers.groq import GroqProvider
from .providers.openrouter import OpenRouterProvider
from .providers.mistral import MistralProvider
from .providers.cerebras import CerebrasProvider
from .providers.cohere import CohereProvider
from .providers.cloudflare import CloudflareProvider
from .providers.github import GitHubProvider
from .providers.nvidia import NVIDIAProvider
from .providers.huggingface import HuggingFaceProvider

__version__ = "0.1.0"
__all__ = [
    "BaseProvider",
    "GoogleProvider",
    "GroqProvider",
    "OpenRouterProvider",
    "MistralProvider",
    "CerebrasProvider",
    "CohereProvider",
    "CloudflareProvider",
    "GitHubProvider",
    "NVIDIAProvider",
    "HuggingFaceProvider",
]
