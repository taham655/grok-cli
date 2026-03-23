"""CLI entry point for grok-cli."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Fix SSL certificate verification on macOS by using system trust store
import truststore
truststore.inject_into_ssl()

from .config import AgentConfig
from .interactive import repl


CONFIG_DIR = Path.home() / ".config" / "grok-cli"
ENV_FILE = CONFIG_DIR / ".env"


def ensure_api_key() -> bool:
    """Ensure OPENROUTER_API_KEY is set, prompting user if needed."""
    # Check if already set in environment
    if os.getenv("OPENROUTER_API_KEY"):
        return True

    # Check if saved in config file
    if ENV_FILE.exists():
        try:
            content = ENV_FILE.read_text()
            for line in content.splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if key:
                        os.environ["OPENROUTER_API_KEY"] = key
                        return True
        except Exception:
            pass

    # Prompt user for API key
    print()
    print("\033[1;33m🔑 OpenRouter API Key Required\033[0m")
    print()
    print("\033[2mGet your API key from: https://openrouter.ai/keys\033[0m")
    print()

    try:
        api_key = input("\033[1mEnter your OpenRouter API key: \033[0m").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    if not api_key:
        print("\033[91mNo API key provided.\033[0m")
        return False

    # Save to config file
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        ENV_FILE.write_text(f'OPENROUTER_API_KEY="{api_key}"\n')
        print(f"\033[92m✓ API key saved to {ENV_FILE}\033[0m")
        print()
    except Exception as e:
        print(f"\033[93m⚠ Could not save API key: {e}\033[0m")
        print("\033[2mYou'll need to enter it again next time.\033[0m")
        print()

    os.environ["OPENROUTER_API_KEY"] = api_key
    return True


def main() -> None:
    """Main entry point for the grok-cli command."""
    # Ensure API key is configured
    if not ensure_api_key():
        sys.exit(1)

    config = AgentConfig.from_env()

    try:
        asyncio.run(repl(config))
    except KeyboardInterrupt:
        print()
        sys.exit(0)


if __name__ == "__main__":
    main()
