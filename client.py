"""Stage 5: call the fine-tuned model through the standard OpenAI client.

    python client.py "Solve x^5 + 3x^4 - 10 = 3."
    python client.py --stream "Explain LoRA in two sentences."
    python client.py --base-url http://<pod-ip>:30002/v1 "hello"

Because SGLang exposes an OpenAI-compatible API, nothing model-specific is
needed here: point `OpenAI(base_url=...)` at the server and send chat
completions exactly as you would to a hosted model. The API key is ignored
by SGLang (unless you started it with --api-key) but the client requires a
non-empty string, so a placeholder is used.

The served model id is discovered from `/v1/models` so the script keeps
working whatever --served-model-name serve.sh was started with.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from config import CONFIG

DEFAULT_SYSTEM = (
    "reasoning language: English\n\n"
    "You are a helpful assistant that can solve mathematical problems."
)


def build_messages(prompt: str, system: str | None = DEFAULT_SYSTEM) -> list[dict[str, str]]:
    """Assemble the chat payload; the system turn is optional."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def make_client(base_url: str, api_key: str | None = None):
    """Create an OpenAI client that talks to the local SGLang server."""
    from openai import OpenAI

    return OpenAI(
        base_url=base_url,
        api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
    )


def discover_model(client: Any, preferred: str | None = None) -> str:
    """Return the model id to send; prefer an explicit name, else the first served."""
    if preferred:
        return preferred
    models = list(client.models.list())
    if not models:
        raise RuntimeError("server reports no models -- is SGLang fully started?")
    return models[0].id


def ask(client: Any, model: str, messages: list[dict[str, str]],
        max_tokens: int = 512, temperature: float = 0.7, stream: bool = False) -> str:
    """Send a chat completion and return the assistant text (printing if streaming)."""
    if not stream:
        response = client.chat.completions.create(
            model=model, messages=messages,
            max_tokens=max_tokens, temperature=temperature,
        )
        return response.choices[0].message.content or ""

    chunks: list[str] = []
    for event in client.chat.completions.create(
        model=model, messages=messages,
        max_tokens=max_tokens, temperature=temperature, stream=True,
    ):
        delta = event.choices[0].delta.content if event.choices else None
        if delta:
            chunks.append(delta)
            print(delta, end="", flush=True)
    print()
    return "".join(chunks)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the SGLang-served model.")
    parser.add_argument("prompt", nargs="?", default="Solve x^5 + 3x^4 - 10 = 3.")
    parser.add_argument("--base-url", default=os.environ.get("SGLANG_BASE_URL", CONFIG.serve.base_url))
    parser.add_argument("--model", default=None,
                        help="served model id (default: first entry of /v1/models)")
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--no-system", action="store_true", help="omit the system turn")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--stream", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client = make_client(args.base_url)
    model = discover_model(client, args.model)
    messages = build_messages(args.prompt, None if args.no_system else args.system)
    print(f"[{args.base_url}] model={model}")
    answer = ask(client, model, messages, args.max_tokens, args.temperature, args.stream)
    if not args.stream:
        print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
