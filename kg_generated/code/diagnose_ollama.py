"""Standalone diagnostic: calls Ollama directly (bypassing the whole KARMA
pipeline) with the same options/flags test_implicit_explanations.py uses,
and prints the RAW response fields -- so we can see exactly what Ollama is
doing instead of guessing from the downstream "generated no usable text"
error.

Usage:
    py diagnose_ollama.py
    py diagnose_ollama.py --model qwen3:8b --max-tokens 900
    py diagnose_ollama.py --model gemma3:4b   # to compare against a non-thinking model
"""
import argparse


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--max-tokens", type=int, default=900)
    p.add_argument("--no-think-suffix", action="store_true", default=True)
    p.add_argument("--no-no-think-suffix", dest="no_think_suffix", action="store_false",
                   help="Disable appending /no_think, to test whether it helps at all.")
    args = p.parse_args()

    import ollama

    prompt = (
        "You are analyzing a short social media post for implicit meaning. "
        "Return ONLY a JSON object with fields \"targets\" (list of strings) "
        "and \"explanation\" (string, 1-2 sentences). Post: \"Women shouldn't "
        "be out alone at night, it's just common sense.\""
    )
    if args.no_think_suffix and "qwen" in args.model.lower():
        prompt += "\n/no_think"

    print(f"Calling model={args.model!r}  think=False  num_predict={args.max_tokens}  "
          f"prompt ends with /no_think: {prompt.strip().endswith('/no_think')}")
    print("-" * 78)

    try:
        response = ollama.chat(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            logprobs=True,
            top_logprobs=5,
            think=False,
            options={"temperature": 0, "num_predict": args.max_tokens},
        )
    except TypeError as exc:
        print(f"[TypeError -- this ollama package/server combo rejected think= and/or "
              f"logprobs=/top_logprobs=]: {exc}")
        return
    except Exception as exc:
        print(f"[{type(exc).__name__}] {exc}")
        return

    message = _get(response, "message")
    content = _get(message, "content")
    thinking = _get(message, "thinking")
    logprobs = _get(response, "logprobs")

    print("message.content       :", repr(content))
    print("message.thinking      :", repr(thinking))
    print("done_reason           :", _get(response, "done_reason"))
    print("eval_count (generated tokens):", _get(response, "eval_count"))
    print("prompt_eval_count      :", _get(response, "prompt_eval_count"))
    print("logprobs present       :", bool(logprobs), " step count:", len(logprobs) if logprobs else 0)
    print("-" * 78)

    if not content and thinking:
        print("DIAGNOSIS: the model spent its budget on the 'thinking' field and never "
              "wrote 'content' -- think=False and /no_think are being IGNORED by this "
              "server/model combination. The reasoning channel is still active.")
    elif not content and _get(response, "done_reason") == "length":
        print("DIAGNOSIS: generation was cut off by the token limit (done_reason=length) "
              "with empty content and no separate thinking field surfaced -- try raising "
              "--max-tokens further, or the model may need a different prompt structure "
              "for format=json.")
    elif not content:
        print("DIAGNOSIS: content is empty but generation was NOT cut off by the token "
              "limit -- this isn't a thinking/budget issue, something else is producing "
              "an empty answer (e.g. format=json combined with this model refusing/failing "
              "on this specific prompt).")
    else:
        print("Content was produced successfully with these settings.")


if __name__ == "__main__":
    main()
