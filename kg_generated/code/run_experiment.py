"""ONE self-contained script: run the full multi-model x multi-dataset
experiment from scratch, with no dependency on implicit_explanation/ollama_client.py.

Why this exists: repeated attempts to hand-deliver a fixed
implicit_explanation/ollama_client.py to this machine kept landing as a
stale file (verified: LastWriteTime stuck at an old date), so the
"thinking model returns empty text" bug kept resurfacing no matter how many
times that file was resent. This script defines its own corrected Ollama
client INLINE, right here, so there is nothing else to keep in sync -- this
one file is the whole fix.

It also loads the knowledge graph, the retriever, and each model exactly
ONCE per model (not once per 10-row chunk like the old subprocess-based
run_all_experiments.py did), which is both faster and avoids reinitializing
anything between chunks.

Prerequisite: run prepare_test_splits.py first to produce the per-dataset
CSVs in data/test_splits (see that script's own docstring).

Usage:
    py run_experiment.py
    py run_experiment.py --target-per-dataset 200 --chunk-size 10
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

# Datasets written entirely in Italian. Known in advance (not detected per
# row) -- explainer.py's explain() takes a language="it"/"en" flag and
# writes the WHOLE prompt in that language, rather than trying to have one
# English prompt detect TEXT's language and switch per row (that was tried
# two different ways -- a verbal rule, then worked JSON examples for both
# languages -- and neither was followed reliably even by qwen3, confirmed
# directly via live terminal samples of fresh generations).
ITALIAN_DATASETS = {"test_open_stereotypes_corpusoriginal", "test_dataset_women_implied"}


def _dataset_language(dataset_label: str) -> str:
    return "it" if dataset_label in ITALIAN_DATASETS else "en"


# --- inline corrected Ollama client -----------------------------------
# Deliberately NOT imported from implicit_explanation/ollama_client.py --
# see the module docstring above for why. This class is self-sufficient.


class _Generation:
    def __init__(self, text: str, entropy: dict):
        self.text = text
        self.entropy = entropy


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class FixedOllamaClient:
    """Same interface as OllamaEntropyClient, with both thinking-suppression
    safety nets (API-level think=False, and the /no_think prompt suffix for
    Qwen3) baked in directly, plus a failure dump for real debugging."""

    def __init__(self, model: str, top_logprobs: int = 20, max_new_tokens: int = 900, host: str | None = None):
        import ollama
        self.model = model
        self.top_logprobs = top_logprobs
        self.max_new_tokens = max_new_tokens
        self._client = ollama.Client(host=host) if host else ollama

    def _chat_once(self, content: str, new_tokens: int, options: dict) -> Any:
        is_gpt_oss = "gpt-oss" in self.model.lower()
        messages = []
        if is_gpt_oss:
            # gpt-oss's harmony chat format recognizes this system-level
            # directive to curb reasoning verbosity. Needed for a different
            # reason than the original (abandoned) attempt to fix empty
            # content: without it, gpt-oss's free-form "analysis" channel
            # preamble blows through the small, fixed token budgets used by
            # explainer.py's smaller sub-calls (e.g. _score_candidates'
            # ~220-450 token cap for scoring KG candidates), truncating
            # before the actual JSON is ever reached -- so _json() finds
            # nothing, scoring silently returns [], and every row stalls at
            # depth=0/facts=0. Confirmed directly against this server's
            # exploration traces. format="json" stays OFF for gpt-oss
            # regardless (see below) -- that was the real empty-content bug.
            messages.append({"role": "system", "content": "Reasoning: low"})
        messages.append({"role": "user", "content": content})
        kwargs = dict(
            model=self.model,
            messages=messages,
            logprobs=True,
            top_logprobs=self.top_logprobs,
            options=options,
        )
        if not is_gpt_oss:
            # Grammar-constrained JSON decoding ("format=json") forces the
            # FIRST generated token to already be valid JSON. For harmony-
            # format models (gpt-oss), the chat template still opens with
            # harmony channel markers (e.g. "<|channel|>analysis<|message|>")
            # before any real content -- diagnosed directly against this
            # server: with format="json" the model's responses collapsed to
            # ~6-138 eval_count and done_reason="stop", i.e. it was stopping
            # almost immediately, NOT running out of token budget on hidden
            # reasoning as originally assumed. The JSON grammar has no valid
            # continuation once the model tries to emit a channel marker, so
            # it dead-ends into an immediate stop. Dropping format="json"
            # for gpt-oss lets it generate its normal (harmony-tagged)
            # free-form text; explainer.py's _json() helper already scans
            # the raw text for the first balanced {...} object regardless of
            # whatever surrounds it, so no downstream parsing change is
            # needed. Non-gpt-oss models keep format="json" as before.
            kwargs["format"] = "json"
        try:
            return self._client.chat(think=False, **kwargs)
        except TypeError:
            return self._client.chat(**kwargs)

    def generate(self, prompt: str, max_tokens: int | None = None,
                 temperature: float | None = None, seed: int | None = None) -> _Generation:
        from implicit_explanation.entropy import token_entropy_from_logprobs

        new_tokens = self.max_new_tokens if max_tokens is None else min(max_tokens, self.max_new_tokens)
        if "gpt-oss" in self.model.lower():
            # Confirmed directly against this server's exploration traces:
            # explainer.py's smaller sub-calls (e.g. _score_candidates'
            # ~220-450 token cap for scoring KG candidates) were coming back
            # with EVERY candidate_scores entry null -- not low scores, no
            # scores at all -- while candidate_triples was populated fine
            # (retrieval itself is NOT the problem; it's shared across all
            # models and works). That means gpt-oss's response was being
            # truncated by num_predict before it ever reached the JSON, even
            # with the "Reasoning: low" directive (see _chat_once) cutting
            # its hidden reasoning down -- "down" is evidently still more
            # than 220-450 tokens' worth for this model/server. Floor the
            # budget here, in generate() itself, so EVERY call site in
            # explainer.py (_score_candidates, naming, refine, not just the
            # ~900-token _initial call) gets enough room regardless of what
            # that call site asked for. 1500 is a deliberately moderate
            # floor, not the earlier blind 3000 -- raise it further if
            # candidate_scores still comes back null at this value.
            new_tokens = max(new_tokens, 1500)
        if new_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")

        content = prompt
        if "qwen" in self.model.lower():
            # Qwen3 was instruction-tuned to recognize this literal suffix
            # and skip its own reasoning channel, regardless of what the
            # serving layer does or doesn't wire up for think=.
            content = f"{prompt}\n/no_think"

        # Temperature is ALWAYS 0 (fully greedy/deterministic) -- by design,
        # never varied, matching the rest of this pipeline. A caller may
        # still pass temperature=/seed= explicitly if it really wants to
        # override this, but nothing in this codebase does, on purpose.
        options = {"num_predict": new_tokens, "temperature": 0 if temperature is None else temperature}
        if seed is not None:
            options["seed"] = seed

        try:
            response = self._chat_once(content, new_tokens, options)
        except Exception as exc:
            if _is_repeat_abort(exc):
                raise ValueError(
                    "Ollama aborted this generation for repeating tokens (token repeat limit reached). "
                    "Skipping this row."
                ) from exc
            raise

        message = _get(response, "message")
        text = str(_get(message, "content", default="")).strip()
        if not text:
            _dump_failure(self.model, content, response)
            raise ValueError(
                "The Ollama model generated no usable text (empty response content). The prompt/raw "
                "response was appended to ollama_failures.jsonl."
            )

        raw_logprobs = _get(response, "logprobs")
        if not raw_logprobs:
            raise RuntimeError(
                "Ollama returned no logprobs for this response. Requires Ollama server "
                ">= 0.12.11 and a model that supports logprobs."
            )
        entries = []
        for entry in raw_logprobs:
            candidates = _get(entry, "top_logprobs") or []
            lp = [{"logprob": _get(c, "logprob")} for c in candidates]
            lp = [c for c in lp if c["logprob"] is not None]
            entries.append({"top_logprobs": lp})
        entropy = token_entropy_from_logprobs(entries)
        return _Generation(text, entropy)


def _is_repeat_abort(exc: Exception) -> bool:
    """True for Ollama's own repetition-guard abort (a 500 ResponseError
    with 'token repeat limit reached' / 'prediction aborted' in the message)
    -- distinct from the empty-content thinking-model bug this client also
    guards against."""
    text = str(exc).lower()
    return "token repeat limit" in text or "prediction aborted" in text


def _dump_failure(model: str, prompt: str, response: Any) -> None:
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
        with Path("ollama_failures.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


# --- the rest reuses the project's existing, already-correct modules ---
from implicit_explanation.retrieval import ConceptGraph, BertBaseRetriever  # noqa: E402
from implicit_explanation.explainer import EntropyGuidedExplainer  # noqa: E402

MODELS = [
    ("qwen3-8b", "qwen3:8b"),
    ("gemma3-4b", "gemma3:4b"),
    ("gpt-oss-20b", "gpt-oss:20b"),
]


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(str(json.loads(line)["id"]))
        except (ValueError, KeyError):
            pass
    return done


def failed_ids(out_path: Path) -> set[str]:
    """ids that permanently failed on a previous run (see the .failed.jsonl
    sidecar written below) -- excluded from future rounds' todo list so a
    row that deterministically fails every time (e.g. Ollama's repeat-abort
    even after the in-client retry) doesn't get retried forever and stall
    the whole dataset's rotation."""
    fail_path = out_path.with_suffix(out_path.suffix + ".failed.jsonl")
    if not fail_path.exists():
        return set()
    failed: set[str] = set()
    for line in fail_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            failed.add(str(json.loads(line)["id"]))
        except (ValueError, KeyError):
            pass
    return failed


def load_rows(csv_path: Path, text_col: str = "text", id_col: str = "unique_id") -> list[tuple[str, str]]:
    rows = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            text = (row.get(text_col) or "").strip()
            rid = (row.get(id_col) or str(i)).strip()
            if text:
                rows.append((rid, text))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph", default="data/concept_kg_general.json")
    p.add_argument("--splits-dir", default="data/test_splits")
    p.add_argument("--results-dir", default="data/results")
    p.add_argument("--bert-model", default="bert-base-multilingual-cased")
    p.add_argument("--always-retrieve", action="store_true", default=True,
                    help="Default: always attempt KG retrieval for every row, regardless of the "
                         "draft's confidence (a fixed internal threshold of 1.01 forces this -- "
                         "confidence can never reach 1.01, so the retrieval loop always runs up to "
                         "--max-depth, or stops earlier only when no useful facts are found). This "
                         "records every step (draft AND retrieval-augmented) for every row, so a "
                         "separate script (select_by_threshold.py) can decide AFTERWARDS, for any "
                         "--confidence-threshold you like, which step's explanation to actually use "
                         "for a given row -- without re-running the model at all.")
    p.add_argument("--confidence-threshold", type=float, default=None,
                    help="Advanced: override the fixed 1.01 with your own threshold, restoring the "
                         "old behavior where the confidence measured DURING generation gates whether "
                         "retrieval is attempted for a given row. Not recommended together with "
                         "select_by_threshold.py, since rows above your threshold will have no "
                         "retrieval step recorded at all for that later script to select from.")
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--max-initial-attempts", type=int, default=5,
                    help="How many times to re-ask for a valid {explanation, targets} JSON draft "
                         "before giving up on a row entirely (default: %(default)s -- a first, cautious "
                         "step up from the old fixed 3; raise it further, e.g. 20 or 200, once you've "
                         "seen how much this recovers). Every attempt uses temperature=0 (always -- "
                         "never varied); only the prompt WORDING differs attempt to attempt (see "
                         "explainer.py's _initial_prompt). Which attempt succeeded is saved per row as "
                         "steps[0].initial_attempt in the output.")
    p.add_argument("--target-per-dataset", type=int, default=1500)
    p.add_argument("--chunk-size", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=900)
    p.add_argument("--text-column", default="text")
    p.add_argument("--id-column", default="unique_id")
    args = p.parse_args()

    splits_dir = Path(args.splits_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    split_files = sorted(splits_dir.glob("*.csv"))
    if not split_files:
        sys.exit(f"No dataset splits found in {splits_dir} -- run prepare_test_splits.py first.")

    print("Loading knowledge graph and retriever (once for this whole run)...")
    graph = ConceptGraph(args.graph)
    retriever = BertBaseRetriever(graph, args.bert_model)
    print(f"Loaded {len(graph.triples):,} triples and {len(graph.nodes):,} concepts.")

    dataset_rows = {sp: load_rows(sp, args.text_column, args.id_column) for sp in split_files}
    dataset_targets = {sp: min(args.target_per_dataset, len(rows)) for sp, rows in dataset_rows.items()}

    # 1.01 is unreachable by a real confidence (always in [0, 1]), so the
    # while-loop in explain() that gates KG retrieval never exits early on
    # confidence -- every row gets retrieval attempted up to --max-depth
    # (or stops earlier only when a round finds no useful facts, which is a
    # real signal, not a threshold artifact). This means EVERY row's output
    # has both the graph-free draft (steps[0]) and however far retrieval
    # actually got (steps[-1]) recorded -- select_by_threshold.py can then
    # replay any --confidence-threshold you want against that afterwards,
    # with no model calls at all.
    threshold = args.confidence_threshold if args.confidence_threshold is not None else 1.01

    for label, model_id in MODELS:
        print(f"\n########## MODEL: {label} ({model_id}) ##########")
        client = FixedOllamaClient(model_id, max_new_tokens=args.max_new_tokens)
        explainer = EntropyGuidedExplainer(client, retriever, threshold, 8, max_depth=args.max_depth,
                                            max_initial_attempts=args.max_initial_attempts)

        out_paths = {sp: results_dir / f"{label}_{sp.stem}.jsonl" for sp in split_files}
        active = list(split_files)
        while active:
            still_active = []
            for sp in active:
                out_path = out_paths[sp]
                target = dataset_targets[sp]
                done_ids = existing_ids(out_path)
                skip_ids = failed_ids(out_path)
                if len(done_ids) >= target:
                    print(f"  [{label}] {sp.stem}: {len(done_ids)}/{target} -- done, dropping from rotation.")
                    continue
                rows = dataset_rows[sp]
                todo = [(rid, text) for rid, text in rows if rid not in done_ids and rid not in skip_ids]
                todo = todo[:max(0, min(args.chunk_size, target - len(done_ids)))]
                print(f"  [{label}] {sp.stem}: {len(done_ids)}/{target} done "
                      f"({len(skip_ids)} permanently failed, excluded) -- processing {len(todo)} more...")
                made_progress = False
                trace_path = out_path.with_suffix(out_path.suffix + ".exploration.jsonl")
                fail_path = out_path.with_suffix(out_path.suffix + ".failed.jsonl")
                language = _dataset_language(sp.stem)
                with out_path.open("a", encoding="utf-8") as f, \
                        trace_path.open("a", encoding="utf-8") as trace_f, \
                        fail_path.open("a", encoding="utf-8") as fail_f:
                    for row_num, (rid, text) in enumerate(todo, start=1):
                        try:
                            result = explainer.explain(text, language)
                        except Exception as exc:
                            print(f"    [SKIP] id={rid}: {type(exc).__name__}: {exc}")
                            fail_f.write(json.dumps(
                                {"id": rid, "error": f"{type(exc).__name__}: {exc}", "input_text": text},
                                ensure_ascii=False,
                            ) + "\n")
                            fail_f.flush()
                            # This id is now permanently excluded from future rounds
                            # (via failed_ids()) -- still counts as progress since the
                            # dataset's backlog genuinely shrank, even though no result
                            # was produced. Without this, a deterministically-failing
                            # row (temperature=0 -> identical failure every retry) would
                            # be re-attempted at the front of every future round forever.
                            made_progress = True
                            continue
                        item = {
                            "id": rid,
                            "steps": [dict(s) for s in result.steps],
                            "depth_reached": result.depth_reached,
                            "input_text": text,
                        }
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        f.flush()
                        # Full process trace -- every candidate triple considered at
                        # every depth, its 0-5 usefulness score, whether it was
                        # selected, and why the elaboration was accepted/rejected.
                        # Written alongside the main output, same as
                        # test_implicit_explanations.py used to, so
                        # inspect_results.py works unchanged against this file.
                        trace = {
                            "id": rid,
                            "implicit_explanation": result.explanation,
                            "targets": result.targets,
                            "confidence": result.confidence,
                            "normalized_entropy": result.normalized_entropy,
                            "depth_reached": result.depth_reached,
                            "exploration": result.exploration,
                        }
                        trace_f.write(json.dumps(trace, ensure_ascii=False) + "\n")
                        trace_f.flush()
                        made_progress = True
                        print(f"    [OK] id={rid}: confidence={result.confidence:.3f} "
                              f"depth={result.depth_reached} facts={len(result.retrieved_triples)}")
                        # Full-text sample every 5th row, printed directly to the
                        # terminal -- lets you eyeball language/quality live
                        # instead of only inspecting the .jsonl files afterward.
                        if row_num % 5 == 0:
                            print(f"    [SAMPLE] input_text: {text!r}")
                            print(f"    [SAMPLE] explanation: {result.explanation!r}")
                if made_progress:
                    still_active.append(sp)
                else:
                    print(f"    [WARN] no progress this round for {sp.stem} -- dropping from this model's rotation.")
            active = still_active
        print(f"########## MODEL {label} FINISHED ##########")

    print("\nAll models processed.")


if __name__ == "__main__":
    main()
