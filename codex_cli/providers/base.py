"""
Base Provider Interface

Abstract base class for all LLM providers.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List


class BaseProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        """
        Initialize the provider.

        Args:
            api_key: API key for authentication
            base_url: Optional custom base URL for the API
        """
        self.api_key = api_key
        self.base_url = base_url or self._default_base_url()
        self.session = None

    @abstractmethod
    def _default_base_url(self) -> str:
        """Return the default base URL for this provider."""
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return the name of the provider."""
        pass

    @abstractmethod
    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available models for this provider."""
        pass

    @abstractmethod
    def generate_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a completion from the model.

        Args:
            prompt: The input prompt
            model: Model identifier to use
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional provider-specific parameters

        Returns:
            Dictionary containing the response and metadata
        """
        pass

    @abstractmethod
    def stream_completion(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ):
        """
        Stream a completion from the model.

        Args:
            prompt: The input prompt
            model: Model identifier to use
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional provider-specific parameters

        Yields:
            Chunks of the response
        """
        pass

    def validate_api_key(self) -> bool:
        """Validate the API key by making a test request."""
        try:
            models = self.get_available_models()
            return True
        except Exception:
            return False

    def get_rate_limits(self) -> Dict[str, Any]:
        """Return rate limit information for this provider."""
        return {
            "provider": self.get_provider_name(),
            "note": "Check provider documentation for current limits"
        }
