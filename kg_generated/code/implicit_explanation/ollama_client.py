"""Ollama-backed generation client with top-k logprob entropy.

Same ``Generation``/``.generate(prompt, max_tokens)`` interface as
``TransformersClient``, so ``EntropyGuidedExplainer`` works unmodified with
either backend. This lets a model already managed by Ollama (e.g.
``gemma4:latest``, the same model ``build_concept_kg.py`` uses) drive the
held-out entropy-guided explainer too, without needing to separately load a
Hugging Face checkpoint or deal with Gemma 4's multimodal model class in
Transformers.

Requires:
* Ollama server >= 0.12.11 (earlier versions do not return logprobs at all).
* The native ``ollama`` Python client's ``chat()`` (NOT the OpenAI-compatible
  ``/v1/chat/completions`` endpoint, which does not expose logprobs as of
  this writing).
* An ``ollama`` package version that accepts ``logprobs=`` / ``top_logprobs=``
  on ``chat()`` -- upgrade with ``pip install -U ollama`` if you get a
  ``TypeError`` about an unexpected keyword argument.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .entropy import token_entropy_from_logprobs
from .transformers_client import Generation

# Ollama's native API caps top_logprobs at 20 candidates per step.
_MAX_TOP_LOGPROBS = 20

_FAILURE_LOG = Path("ollama_failures.jsonl")


def _dump_failure(model: str, prompt: str, response: Any) -> None:
    """Append the exact prompt and raw response that produced empty content,
    so a real failing case can be inspected/reproduced offline instead of
    only ever seeing it through a downstream ValueError with no context."""
    try:
        message = _get(response, "message")
        record = {
            "model": model,
            "prompt": prompt,
            "message_content": _get(message, "content"),
            "message_thinking": _get(message, "thinking"),
            "done_reason": _get(response, "done_reason"),
            "eval_count": _get(response, "eval_count"),
            "prompt_eval_count": _get(response, "prompt_eval_count"),
        }
        with _FAILURE_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # Never let the diagnostic dump itself hide/replace the real error.
        pass


class OllamaEntropyClient:
    """Deterministic Ollama chat client used by the held-out evaluator."""

    def __init__(
        self,
        model: str,
        top_logprobs: int = _MAX_TOP_LOGPROBS,
        max_new_tokens: int = 350,
        host: str | None = None,
    ):
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError(
                "Install the `ollama` Python package (pip install -U ollama) to use "
                "OllamaEntropyClient."
            ) from exc
        if top_logprobs < 1 or top_logprobs > _MAX_TOP_LOGPROBS:
            raise ValueError(f"--top-logprobs must be between 1 and {_MAX_TOP_LOGPROBS}.")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1.")
        self.model = model
        self.top_logprobs = top_logprobs
        self.max_new_tokens = max_new_tokens
        self._client = ollama.Client(host=host) if host else ollama

    def generate(self, prompt: str, max_tokens: int | None = None) -> Generation:
        # Per-call prompt limits (e.g. short fact selection) can lower, but
        # never circumvent, the CLI-configured global generation cap.
        new_tokens = self.max_new_tokens if max_tokens is None else min(max_tokens, self.max_new_tokens)
        if new_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        # Hybrid "thinking" models (Qwen3, gpt-oss, deepseek-r1, ...) reason
        # in a separate channel before writing the actual answer. With a
        # small num_predict (the whole point of the token-budget caps used
        # throughout this pipeline), the model can spend its entire budget
        # on that hidden reasoning and never get to emit any answer text --
        # message.content then comes back empty, which used to surface as
        # a confusing "generated no usable text" error on every other row.
        # think=False (API-level) disables that reasoning channel so the
        # budget goes straight to the answer we actually score. This only
        # works if BOTH the Ollama server version and the locally pulled
        # model's own template honor it -- some combinations silently
        # ignore the flag. As a second, more robust safety net for Qwen3
        # specifically, also append the literal "/no_think" directive to
        # the prompt text itself: Qwen3 was instruction-tuned to recognize
        # this suffix and skip its own reasoning step regardless of what
        # the serving layer does or doesn't wire up.
        content = prompt
        if "qwen" in self.model.lower():
            content = f"{prompt}\n/no_think"
        try:
            response = self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                format="json",
                logprobs=True,
                top_logprobs=self.top_logprobs,
                think=False,
                # Greedy/deterministic, matching TransformersClient's do_sample=False.
                options={"temperature": 0, "num_predict": new_tokens},
            )
        except TypeError as exc:
            # Older ollama-python versions don't accept think= at all (or,
            # separately, logprobs=/top_logprobs=) on chat(). Retry once
            # without think= so a model that doesn't support/need it still
            # works; if it still fails, the message below covers both cases.
            try:
                response = self._client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": content}],
                    format="json",
                    logprobs=True,
                    top_logprobs=self.top_logprobs,
                    options={"temperature": 0, "num_predict": new_tokens},
                )
            except TypeError:
                raise RuntimeError(
                    "This ollama package version does not accept logprobs=/top_logprobs= "
                    "and/or think= on chat(). Upgrade with: pip install -U ollama (and "
                    "ensure the Ollama server itself is >= 0.12.11)."
                ) from exc

        message = _get(response, "message")
        text = str(_get(message, "content", default="")).strip()
        if not text:
            _dump_failure(self.model, content, response)
            raise ValueError(
                "The Ollama model generated no usable text (empty response content). "
                "The exact prompt and raw response that triggered this were appended to "
                "ollama_failures.jsonl in the current directory for inspection. "
                "If this is a 'thinking' model (Qwen3, gpt-oss, deepseek-r1, ...), it may "
                "have used its whole token budget on internal reasoning before writing an "
                "answer -- try raising --max-new-tokens, or confirm your ollama package "
                "is new enough to support think=False (pip install -U ollama)."
            )

        raw_logprobs = _get(response, "logprobs")
        if not raw_logprobs:
            raise RuntimeError(
                "Ollama returned no logprobs for this response. This requires an Ollama "
                "server >= 0.12.11 and the native chat API (which is what this client "
                "uses, not the OpenAI-compatible /v1/chat/completions endpoint). Upgrade "
                "Ollama if you are on an older version, and confirm the model itself "
                "supports logprobs."
            )
        entropy = token_entropy_from_logprobs(_as_logprob_entries(raw_logprobs))
        return Generation(text, entropy)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dict or an attribute-style response object.

    ollama-python has returned both shapes across versions.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_logprob_entries(raw_logprobs: Any) -> list[dict[str, Any]]:
    """Adapt Ollama's per-step logprob entries into the shape
    ``entropy.token_entropy_from_logprobs`` expects: a list of
    ``{"top_logprobs": [{"logprob": ...}, ...]}`` dicts."""
    entries: list[dict[str, Any]] = []
    for entry in raw_logprobs:
        candidates = _get(entry, "top_logprobs") or []
        logprobs = [{"logprob": _get(candidate, "logprob")} for candidate in candidates]
        logprobs = [c for c in logprobs if c["logprob"] is not None]
        entries.append({"top_logprobs": logprobs})
    return entries
