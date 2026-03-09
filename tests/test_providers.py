"""
Tests for Codex CLI providers.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock


class TestBaseProvider:
    """Test the base provider interface."""

    def test_base_provider_is_abstract(self):
        """BaseProvider should be abstract and cannot be instantiated directly."""
        from src.providers.base import BaseProvider
        
        with pytest.raises(TypeError):
            BaseProvider(api_key="test")


class TestGoogleProvider:
    """Test Google AI Studio provider."""

    def test_provider_name(self):
        from src.providers.google import GoogleProvider
        
        provider = GoogleProvider(api_key="test_key")
        assert provider.get_provider_name() == "Google AI Studio"

    def test_default_base_url(self):
        from src.providers.google import GoogleProvider
        
        provider = GoogleProvider(api_key="test_key")
        assert "generativelanguage.googleapis.com" in provider.base_url

    def test_get_available_models(self):
        from src.providers.google import GoogleProvider
        
        provider = GoogleProvider(api_key="test_key")
        models = provider.get_available_models()
        
        assert len(models) > 0
        model_ids = [m["id"] for m in models]
        assert any("gemini" in mid.lower() for mid in model_ids)

    def test_rate_limits(self):
        from src.providers.google import GoogleProvider
        
        provider = GoogleProvider(api_key="test_key")
        limits = provider.get_rate_limits()
        
        assert limits["provider"] == "Google AI Studio"
        assert "rpm" in limits
        assert "best_for" in limits


class TestGroqProvider:
    """Test Groq provider."""

    def test_provider_name(self):
        from src.providers.groq import GroqProvider
        
        provider = GroqProvider(api_key="test_key")
        assert provider.get_provider_name() == "Groq"

    def test_get_available_models(self):
        from src.providers.groq import GroqProvider
        
        provider = GroqProvider(api_key="test_key")
        models = provider.get_available_models()
        
        assert len(models) > 0
        model_ids = [m["id"] for m in models]
        assert any("llama" in mid.lower() for mid in model_ids)


class TestOpenRouterProvider:
    """Test OpenRouter provider."""

    def test_provider_name(self):
        from src.providers.openrouter import OpenRouterProvider
        
        provider = OpenRouterProvider(api_key="test_key")
        assert provider.get_provider_name() == "OpenRouter"

    def test_get_available_models(self):
        from src.providers.openrouter import OpenRouterProvider
        
        provider = OpenRouterProvider(api_key="test_key")
        models = provider.get_available_models()
        
        assert len(models) > 0


class TestMistralProvider:
    """Test Mistral AI provider."""

    def test_provider_name(self):
        from src.providers.mistral import MistralProvider
        
        provider = MistralProvider(api_key="test_key")
        assert provider.get_provider_name() == "Mistral AI"

    def test_codestral_model_available(self):
        from src.providers.mistral import MistralProvider
        
        provider = MistralProvider(api_key="test_key")
        models = provider.get_available_models()
        
        model_ids = [m["id"] for m in models]
        assert any("codestral" in mid.lower() for mid in model_ids)


class TestCerebrasProvider:
    """Test Cerebras provider."""

    def test_provider_name(self):
        from src.providers.cerebras import CerebrasProvider
        
        provider = CerebrasProvider(api_key="test_key")
        assert provider.get_provider_name() == "Cerebras"


class TestCohereProvider:
    """Test Cohere provider."""

    def test_provider_name(self):
        from src.providers.cohere import CohereProvider
        
        provider = CohereProvider(api_key="test_key")
        assert provider.get_provider_name() == "Cohere"

    def test_command_r_model_available(self):
        from src.providers.cohere import CohereProvider
        
        provider = CohereProvider(api_key="test_key")
        models = provider.get_available_models()
        
        model_ids = [m["id"] for m in models]
        assert any("command-r" in mid.lower() for mid in model_ids)


class TestCloudflareProvider:
    """Test Cloudflare Workers AI provider."""

    def test_provider_name(self):
        from src.providers.cloudflare import CloudflareProvider
        
        provider = CloudflareProvider(api_key="test_key", account_id="test_account")
        assert provider.get_provider_name() == "Cloudflare Workers AI"

    def test_requires_account_id(self):
        from src.providers.cloudflare import CloudflareProvider
        
        provider = CloudflareProvider(api_key="test_key")
        # Should not raise on init, but generate_completion should fail
        with pytest.raises(ValueError):
            provider.generate_completion(
                prompt="test",
                model="@cf/meta/llama-3.2-1b-instruct"
            )


class TestGitHubProvider:
    """Test GitHub Models provider."""

    def test_provider_name(self):
        from src.providers.github import GitHubProvider
        
        provider = GitHubProvider(api_key="test_key")
        assert provider.get_provider_name() == "GitHub Models"


class TestNVIDIAProvider:
    """Test NVIDIA NIM provider."""

    def test_provider_name(self):
        from src.providers.nvidia import NVIDIAProvider
        
        provider = NVIDIAProvider(api_key="test_key")
        assert provider.get_provider_name() == "NVIDIA NIM"


class TestHuggingFaceProvider:
    """Test HuggingFace provider."""

    def test_provider_name(self):
        from src.providers.huggingface import HuggingFaceProvider
        
        provider = HuggingFaceProvider(api_key="test_key")
        assert provider.get_provider_name() == "HuggingFace"

    def test_community_models_available(self):
        from src.providers.huggingface import HuggingFaceProvider
        
        provider = HuggingFaceProvider(api_key="test_key")
        models = provider.get_available_models()
        
        assert len(models) > 0


# Integration-style tests (mocked API calls)
class TestProviderGeneration:
    """Test generation methods with mocked responses."""

    @patch('src.providers.groq.requests.Session.post')
    def test_groq_generate_completion(self, mock_post):
        from src.providers.groq import GroqProvider
        
        # Mock response
        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Hello, world!"}}],
            "usage": {"total_tokens": 10}
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        provider = GroqProvider(api_key="test_key")
        result = provider.generate_completion(
            prompt="Say hello",
            model="llama-3.3-70b-versatile"
        )
        
        assert result["text"] == "Hello, world!"
        assert result["provider"] == "Groq"

    @patch('src.providers.google.requests.Session.post')
    def test_google_generate_completion(self, mock_post):
        from src.providers.google import GoogleProvider
        
        # Mock response
        mock_response = Mock()
        mock_response.json.return_value = {
            "candidates": [{
                "content": {
                    "parts": [{"text": "This is a response from Gemini"}]
                }
            }],
            "usageMetadata": {"totalTokenCount": 20}
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        provider = GoogleProvider(api_key="test_key")
        result = provider.generate_completion(
            prompt="Test prompt",
            model="gemini-2.5-pro"
        )
        
        assert result["text"] == "This is a response from Gemini"
        assert result["provider"] == "Google AI Studio"
