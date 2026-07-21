"""LLM access. Primary: Anthropic SDK. Fallback: local `claude` CLI, so the pipeline
also runs inside a Claude Code session without a separate API key."""

import json
import os
import re
import shutil
import subprocess

MODEL = os.environ.get("CLIPFARM_MODEL", "claude-opus-4-8")


def complete(prompt: str, max_tokens: int = 8000) -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic

        client = anthropic.Anthropic()
        with client.messages.stream(
            model=MODEL, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            response = stream.get_final_message()
        return "".join(b.text for b in response.content if b.type == "text")

    if shutil.which("claude"):
        proc = subprocess.run(
            ["claude", "-p", prompt, "--output-format", "text"],
            capture_output=True, text=True, timeout=1200,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI failed:\n{proc.stderr[-1000:]}")
        return proc.stdout

    raise RuntimeError(
        "No LLM available: set ANTHROPIC_API_KEY or install the claude CLI."
    )


def extract_json_array(text: str) -> list:
    """Pull the first JSON array out of a model response (tolerates prose/fences)."""
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError(f"No JSON array in LLM response:\n{text[:500]}")
    return json.loads(m.group(0))
