# Codex CLI - Multi-LLM Provider Command Line Tool

A powerful CLI tool for interacting with multiple LLM providers, similar to OpenAI Codex. This tool provides a unified interface to access various AI models from different providers.

## Features

- **Multi-Provider Support**: Access 10+ LLM providers through a single CLI
- **Unified API**: Consistent interface across all providers
- **Interactive Chat**: Real-time chat sessions with any model
- **Text Generation**: Generate code, text, and more
- **Rate Limit Info**: View rate limits for each provider
- **Rich Output**: Beautiful terminal output with syntax highlighting

## Supported Providers

| Provider | Best Models | Key Limits | Best For |
|----------|-------------|------------|----------|
| Google AI Studio | Gemini 2.5 Pro/Flash, Gemma 3 | 5-15 RPM, 250K TPM, 250K tokens/day | Prototyping, multimodal apps, long-context tasks |
| Groq | Llama 3.3 70B, Llama 4 Scout, Qwen3 | 30 RPM, 1K req/day (70B models) | Speed-critical apps (300+ tokens/sec) |
| OpenRouter | DeepSeek R1, Llama 4, Qwen3, many open models | 20 RPM, 50 req/day (↑1K with $10 balance) | Model comparison, unified API access |
| Mistral AI | Mistral Large/Small, Codestral | 2 RPM, 1B tokens/month | Code generation, European data residency |
| Cerebras | Llama 3.3 70B, Qwen3 32B/235B | 30 RPM, 1M tokens/day | Agentic workflows, ultra-fast inference |
| Cohere | Command R+, Embed 4, Rerank 3.5 | 20 RPM, 1K req/month | RAG pipelines, search & retrieval |
| Cloudflare Workers AI | Llama 3.2, Mistral 7B, FLUX.2 | 10K neurons/day | Edge deployment, global low-latency apps |
| GitHub Models | GPT-4o, o3, DeepSeek-R1, Grok-3 | 10-15 RPM, 50-150 req/day | Quick testing, GitHub ecosystem integration |
| NVIDIA NIM | DeepSeek R1, Llama, Kimi K2.5 | 40 RPM, 1K credits on signup | Enterprise evaluation, self-hosted planning |
| HuggingFace | 300+ community models | Small monthly credits, cold starts | Specialized/niche models, research |

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/yourusername/codex-cli.git
cd codex-cli

# Install dependencies
pip install -e .

# Or install with dev dependencies
pip install -e ".[dev]"
```

### Using pip

```bash
pip install codex-cli
```

## Configuration

Set up your API keys using environment variables or a `.env` file:

```bash
# Create a .env file
cp .env.example .env

# Edit .env and add your API keys
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
MISTRAL_API_KEY=your_mistral_api_key
CEREBRAS_API_KEY=your_cerebras_api_key
COHERE_API_KEY=your_cohere_api_key
CLOUDFLARE_API_KEY=your_cloudflare_api_key
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id
GITHUB_TOKEN=your_github_token
NVIDIA_API_KEY=your_nvidia_api_key
HUGGINGFACE_TOKEN=your_huggingface_token
```

Or use the CLI config command:

```bash
codex-cli config --show
```

## Usage

### List All Providers

```bash
codex-cli list-providers
```

### List Available Models for a Provider

```bash
codex-cli models --provider google
codex-cli models --provider groq
codex-cli models -p openrouter
```

### Generate Text

```bash
# Basic generation
codex-cli generate --provider groq --model llama-3.3-70b "Write a Python function to calculate fibonacci"

# With custom parameters
codex-cli generate -p google -m gemini-2.5-pro --max-tokens 2048 --temperature 0.5 "Explain quantum computing"

# Save output to file
codex-cli generate -p openrouter -m deepseek/deepseek-r1 -o output.txt "Write a story about AI"
```

### Interactive Chat

```bash
# Start a chat session
codex-cli chat --provider groq --model llama-3.3-70b

# Chat with different model
codex-cli chat -p google -m gemini-2.5-flash
```

### View Rate Limits

```bash
codex-cli rate-limits --provider google
codex-cli rate-limits -p groq
```

### Manage Configuration

```bash
# Show current configuration
codex-cli config --show

# Set environment variables for current session
codex-cli config --set-env GROQ_API_KEY your_key_here
```

## Examples

### Code Generation with Groq

```bash
codex-cli generate -p groq -m llama-3.3-70b "Write a REST API endpoint in Flask for user authentication"
```

### Long Document Analysis with Google

```bash
codex-cli generate -p google -m gemini-2.5-pro --max-tokens 4096 "Summarize this document: [paste long text]"
```

### Model Comparison with OpenRouter

```bash
# Test the same prompt with different models
codex-cli generate -p openrouter -m deepseek/deepseek-r1 "What is the meaning of life?"
codex-cli generate -p openrouter -m meta-llama/llama-3.3-70b-instruct "What is the meaning of life?"
```

### Fast Inference with Cerebras

```bash
codex-cli generate -p cerebras -m llama-3.3-70b "Quick response needed: What is 2+2?"
```

## Programmatic Usage

You can also use the providers directly in your Python code:

```python
from src.providers.groq import GroqProvider

# Initialize provider
provider = GroqProvider(api_key="your_api_key")

# Generate completion
result = provider.generate_completion(
    prompt="Write a hello world program",
    model="llama-3.3-70b-versatile",
    max_tokens=100
)

print(result["text"])

# Stream completion
for chunk in provider.stream_completion(
    prompt="Tell me a story",
    model="llama-3.3-70b-versatile"
):
    print(chunk, end="")
```

## Development

### Running Tests

```bash
pytest tests/
pytest tests/ --cov=src
```

### Code Formatting

```bash
black src/ tests/
flake8 src/ tests/
```

## Project Structure

```
codex-cli/
├── src/
│   ├── __init__.py
│   ├── cli.py              # Main CLI implementation
│   └── providers/
│       ├── __init__.py
│       ├── base.py         # Base provider interface
│       ├── google.py       # Google AI Studio provider
│       ├── groq.py         # Groq provider
│       ├── openrouter.py   # OpenRouter provider
│       ├── mistral.py      # Mistral AI provider
│       ├── cerebras.py     # Cerebras provider
│       ├── cohere.py       # Cohere provider
│       ├── cloudflare.py   # Cloudflare Workers AI provider
│       ├── github.py       # GitHub Models provider
│       ├── nvidia.py       # NVIDIA NIM provider
│       └── huggingface.py  # HuggingFace provider
├── tests/
├── pyproject.toml
├── README.md
└── .env.example
```

## License

MIT License - See LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Acknowledgments

- Inspired by [OpenAI Codex](https://github.com/openai/codex)
- Thanks to all the LLM providers for their excellent APIs
