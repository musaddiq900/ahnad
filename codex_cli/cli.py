"""
Codex CLI - Main Command Line Interface

A CLI tool for interacting with multiple LLM providers.
"""

import os
import sys
import json
from typing import Optional, Dict, Any

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

console = Console()


def get_provider(provider_name: str, api_key: Optional[str] = None):
    """Get a provider instance by name."""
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

    # Get API key from parameter or environment variable
    if not api_key:
        env_var_map = {
            "google": "GOOGLE_API_KEY",
            "groq": "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "mistral": "MISTRAL_API_KEY",
            "cerebras": "CEREBRAS_API_KEY",
            "cohere": "COHERE_API_KEY",
            "cloudflare": "CLOUDFLARE_API_KEY",
            "github": "GITHUB_TOKEN",
            "nvidia": "NVIDIA_API_KEY",
            "huggingface": "HUGGINGFACE_TOKEN",
        }
        env_var = env_var_map.get(provider_name.lower())
        if env_var:
            api_key = os.getenv(env_var)

    if not api_key:
        console.print(f"[red]Error:[/red] No API key provided for {provider_name}")
        console.print(f"Set the {env_var} environment variable or use --api-key option")
        sys.exit(1)

    providers = {
        "google": lambda: GoogleProvider(api_key),
        "groq": lambda: GroqProvider(api_key),
        "openrouter": lambda: OpenRouterProvider(api_key),
        "mistral": lambda: MistralProvider(api_key),
        "cerebras": lambda: CerebrasProvider(api_key),
        "cohere": lambda: CohereProvider(api_key),
        "cloudflare": lambda: CloudflareProvider(api_key, account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID")),
        "github": lambda: GitHubProvider(api_key),
        "nvidia": lambda: NVIDIAProvider(api_key),
        "huggingface": lambda: HuggingFaceProvider(api_key),
    }

    provider_lower = provider_name.lower()
    if provider_lower not in providers:
        console.print(f"[red]Error:[/red] Unknown provider: {provider_name}")
        console.print(f"Available providers: {', '.join(providers.keys())}")
        sys.exit(1)

    return providers[provider_lower]()


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """
    Codex CLI - Multi-LLM Provider Command Line Tool
    
    A powerful CLI for interacting with various LLM providers including
    Google AI Studio, Groq, OpenRouter, Mistral AI, and more.
    
    Examples:
        codex-cli list-providers
        codex-cli models --provider google
        codex-cli generate --provider groq --model llama-3.3-70b "Write a function"
        codex-cli chat --provider openrouter
    """
    pass


@cli.command("list-providers")
def list_providers():
    """List all available LLM providers with their rate limits."""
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

    table = Table(title="Available LLM Providers", show_lines=True)
    table.add_column("Provider", style="cyan")
    table.add_column("Best Models", style="green")
    table.add_column("Key Limits", style="yellow")
    table.add_column("Best For", style="magenta")

    providers_info = [
        ("Google AI Studio", "Gemini 2.5 Pro/Flash, Gemma 3", "5-15 RPM, 250K TPM", "Prototyping, multimodal"),
        ("Groq", "Llama 3.3 70B, Llama 4 Scout", "30 RPM, 1K req/day", "Speed-critical apps"),
        ("OpenRouter", "DeepSeek R1, Llama 4, Qwen3", "20 RPM, 50 req/day", "Model comparison"),
        ("Mistral AI", "Mistral Large/Small, Codestral", "2 RPM, 1B tokens/month", "Code generation"),
        ("Cerebras", "Llama 3.3 70B, Qwen3 32B/235B", "30 RPM, 1M tokens/day", "Agentic workflows"),
        ("Cohere", "Command R+, Embed 4, Rerank 3.5", "20 RPM, 1K req/month", "RAG pipelines"),
        ("Cloudflare Workers AI", "Llama 3.2, Mistral 7B, FLUX.2", "10K neurons/day", "Edge deployment"),
        ("GitHub Models", "GPT-4o, o3, DeepSeek-R1, Grok-3", "10-15 RPM, 50-150 req/day", "GitHub integration"),
        ("NVIDIA NIM", "DeepSeek R1, Llama, Kimi K2.5", "40 RPM, 1K credits", "Enterprise evaluation"),
        ("HuggingFace", "300+ community models", "Monthly credits", "Specialized models"),
    ]

    for provider, models, limits, best_for in providers_info:
        table.add_row(provider, models, limits, best_for)

    console.print(table)


@cli.command("models")
@click.option("--provider", "-p", required=True, help="Provider name (google, groq, openrouter, etc.)")
@click.option("--api-key", "-k", default=None, help="API key (or set environment variable)")
def list_models(provider: str, api_key: Optional[str]):
    """List available models for a specific provider."""
    provider_instance = get_provider(provider, api_key)
    
    console.print(f"\n[cyan]Models for {provider_instance.get_provider_name()}:[/cyan]\n")
    
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Model ID", style="white")
    table.add_column("Name", style="green")
    table.add_column("Context Window", style="yellow")
    
    models = provider_instance.get_available_models()
    for model in models:
        context = model.get("context_window", "N/A")
        table.add_row(model["id"], model["name"], str(context))
    
    console.print(table)


@cli.command("generate")
@click.option("--provider", "-p", required=True, help="Provider name")
@click.option("--model", "-m", required=True, help="Model identifier")
@click.option("--max-tokens", "-t", default=1024, help="Maximum tokens to generate")
@click.option("--temperature", "-temp", default=0.7, help="Sampling temperature")
@click.option("--api-key", "-k", default=None, help="API key")
@click.option("--output", "-o", default=None, help="Output file path")
@click.argument("prompt")
def generate(
    provider: str,
    model: str,
    max_tokens: int,
    temperature: float,
    api_key: Optional[str],
    output: Optional[str],
    prompt: str
):
    """Generate text completion using specified provider and model."""
    provider_instance = get_provider(provider, api_key)
    
    console.print(f"\n[cyan]Generating with {provider_instance.get_provider_name()} ({model})...[/cyan]\n")
    
    try:
        result = provider_instance.generate_completion(
            prompt=prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        text = result["text"]
        
        # Display result
        console.print(Panel(Markdown(text), title="Response", border_style="green"))
        
        # Save to file if requested
        if output:
            with open(output, "w") as f:
                f.write(text)
            console.print(f"\n[green]Response saved to {output}[/green]")
            
        # Show usage info
        if "usage" in result and result["usage"]:
            usage = result["usage"]
            console.print(f"\n[yellow]Usage:[/yellow] {json.dumps(usage, indent=2)}")
            
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        sys.exit(1)


@cli.command("chat")
@click.option("--provider", "-p", required=True, help="Provider name")
@click.option("--model", "-m", required=True, help="Model identifier")
@click.option("--api-key", "-k", default=None, help="API key")
def chat(provider: str, model: str, api_key: Optional[str]):
    """Start an interactive chat session with the specified model."""
    provider_instance = get_provider(provider, api_key)
    
    console.print(f"\n[cyan]Starting chat with {provider_instance.get_provider_name()} ({model})[/cyan]")
    console.print("[dim]Type 'exit' or 'quit' to end the session[/dim]\n")
    
    messages = []
    
    while True:
        try:
            user_input = click.prompt(click.style("You", fg="blue", bold=True))
            
            if user_input.lower() in ["exit", "quit", "/quit", "/exit"]:
                console.print("[yellow]Goodbye![/yellow]")
                break
            
            if not user_input.strip():
                continue
            
            # Generate response
            result = provider_instance.generate_completion(
                prompt=user_input,
                model=model,
                max_tokens=1024,
                temperature=0.7
            )
            
            text = result["text"]
            console.print(Panel(text, title=f"{provider_instance.get_provider_name()}", border_style="green"))
            
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
        except Exception as e:
            console.print(f"[red]Error:[/red] {str(e)}")
            break


@cli.command("config")
@click.option("--set-env", "-s", nargs=2, multiple=True, help="Set an environment variable")
@click.option("--show", is_flag=True, help="Show current configuration")
def config(set_env, show):
    """Manage CLI configuration."""
    env_file = ".env"
    
    if show:
        console.print("\n[cyan]Current Configuration:[/cyan]\n")
        
        env_vars = [
            "GOOGLE_API_KEY",
            "GROQ_API_KEY",
            "OPENROUTER_API_KEY",
            "MISTRAL_API_KEY",
            "CEREBRAS_API_KEY",
            "COHERE_API_KEY",
            "CLOUDFLARE_API_KEY",
            "CLOUDFLARE_ACCOUNT_ID",
            "GITHUB_TOKEN",
            "NVIDIA_API_KEY",
            "HUGGINGFACE_TOKEN",
        ]
        
        for var in env_vars:
            value = os.getenv(var)
            if value:
                masked = value[:4] + "..." if len(value) > 4 else "***"
                console.print(f"[green]{var}[/green]: {masked}")
            else:
                console.print(f"[red]{var}[/red]: Not set")
        
        return
    
    if set_env:
        for key, value in set_env:
            os.environ[key] = value
            console.print(f"[green]Set {key} in current session[/green]")
        
        # Optionally write to .env file
        if click.confirm("Would you like to save these to a .env file?"):
            with open(env_file, "a") as f:
                for key, value in set_env:
                    f.write(f"{key}={value}\n")
            console.print(f"[green]Configuration saved to {env_file}[/green]")


@cli.command("rate-limits")
@click.option("--provider", "-p", required=True, help="Provider name")
@click.option("--api-key", "-k", default=None, help="API key")
def rate_limits(provider: str, api_key: Optional[str]):
    """Display rate limit information for a provider."""
    provider_instance = get_provider(provider, api_key)
    
    limits = provider_instance.get_rate_limits()
    
    console.print(f"\n[cyan]Rate Limits for {limits['provider']}:[/cyan]\n")
    
    table = Table(show_header=False)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    
    for key, value in limits.items():
        if key != "provider":
            table.add_row(key.replace("_", " ").title(), str(value))
    
    console.print(table)


def main():
    """Main entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
