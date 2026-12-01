import os
import time

import ollama

# Generation settings, fixed explicitly so that results do not depend on the Ollama version/defaults.
NUM_CTX = int(os.environ.get("KARMA_NUM_CTX", "8192"))          # Ollama's default context (2048-4096) silently truncates long prompts
TEMPERATURE = float(os.environ.get("KARMA_TEMPERATURE", "0"))   # 0 = as deterministic as Ollama allows
SEED = int(os.environ.get("KARMA_SEED", "0"))
NUM_PREDICT = int(os.environ.get("KARMA_NUM_PREDICT", "2048"))  # leaves room for the answer even if the model "thinks"
MAX_TRIES = 4                                                    # failed calls (server busy, model loading, timeouts, repetition loops)
REPEAT_PENALTY = float(os.environ.get("KARMA_REPEAT_PENALTY", "1.1"))   # mitigates "token repeat limit reached" aborts (seen with gemma3:4b)


def think_setting(model):
    """Reasoning mode, set explicitly: off where it can be disabled, 'low' for gpt-oss (cannot be disabled), n/a otherwise."""
    m = model.lower()
    if m.startswith("gpt-oss"):
        return "low"
    if m.startswith(("qwen3", "deepseek-r1", "magistral")):
        return False
    return None  # gemma3 etc.: not a thinking model, the parameter is not sent


class OllamaChat:
    def __init__(self, model):
        self.model = model
        self.think = think_setting(model)

    def send_prompt(self, prompt, temperature=None):
        """Returns the model text, or None after MAX_TRIES failed calls (the caller treats None as an invalid output)."""
        base_temp = TEMPERATURE if temperature is None else temperature
        kwargs = dict(model=self.model, messages=[{"role": "user", "content": prompt}], format="json")
        if self.think is not None:
            kwargs["think"] = self.think
        for attempt in range(1, MAX_TRIES + 1):
            # A deterministic call that aborted (e.g. token repeat limit) would abort again: change the sampling on every retry.
            kwargs["options"] = {"num_ctx": NUM_CTX, "temperature": base_temp + 0.3 * (attempt - 1), "seed": SEED + attempt - 1,
                                 "num_predict": NUM_PREDICT, "repeat_penalty": REPEAT_PENALTY}
            try:
                try:
                    r = ollama.chat(**kwargs)
                except TypeError:            # old ollama client without the `think` argument
                    kwargs.pop("think", None)
                    r = ollama.chat(**kwargs)
                return (r["message"]["content"] or "").strip()
            except Exception as e:
                print(f"Ollama Error (try {attempt}/{MAX_TRIES}): {e}")
                time.sleep(2 * attempt)
        return None

    def ask(self, prompt):
        return self.send_prompt(prompt)
