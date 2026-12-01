"""Small Ollama client for JSON-only concept-KG prompts."""

from __future__ import annotations



class OllamaChat:
    def __init__(self, model: str):
        self.model = model

    def send_prompt(self, prompt: str) -> str | None:
        try:
            import ollama
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format="json",
            )
            # ollama-python may return either a dict or an object depending on
            # the installed version.
            if isinstance(response, dict):
                return str(response.get("message", {}).get("content", "")).strip()
            return str(response.message.content).strip()
        except Exception as exc:
            print(f"[Ollama] Model call failed: {type(exc).__name__}: {exc}")
            return None
