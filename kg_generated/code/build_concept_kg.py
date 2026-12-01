#!/usr/bin/env python3
"""Create an open concept KG and persist only normalized triples.

Examples:
  python build_concept_kg.py --text "Sono contento che i barconi siano affondati"
  python build_concept_kg.py --input posts.txt --output data/concept_kg.json
  python build_concept_kg.py --csv data/posts.csv --text-column text --limit 100
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import sys
from pathlib import Path

from concept_kg.pipeline import ConceptKGBuilder, Triple, TripleStore
from llm.ollama_client import OllamaChat


def print_triples(title: str, triples: object) -> None:
    print(f"\n{'=' * 72}\n{title}")
    if isinstance(triples, str):
        print(triples)
    else:
        rows = list(triples)  # type: ignore[arg-type]
        if not rows:
            print("(no triples)")
        for subject, relation, obj in rows:
            print(f"  ({subject}) --[{relation}]--> ({obj})")
    sys.stdout.flush()


def report_event(name: str, value: object) -> None:
    """Display each build stage while handling non-triple status events."""
    if name == "explanation_retry":
        print(f"[INFO] Explanation response was unusable; retrying explanation (attempt {value}/3).")
        sys.stdout.flush()
        return
    titles = {
        "explanation": "GENERATED EXPLANATION",
        "initial_triples": "INITIAL TRIPLES",
        "normalized_triples": "NORMALIZED TRIPLES",
    }
    title = titles.get(name, f"ADDED TRIPLES — ROUND {name.split('_')[-1]}")
    print_triples(title, value)


def read_texts(args: argparse.Namespace) -> list[str]:
    if args.text:
        return [args.text]
    if args.input:
        return [line.strip() for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    with Path(args.csv).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or args.text_column not in reader.fieldnames:
            raise ValueError(f"CSV column {args.text_column!r} was not found. Available: {reader.fieldnames}")
        return [row.get(args.text_column, "").strip() for row in reader if row.get(args.text_column, "").strip()]


def source_fingerprint(args: argparse.Namespace, texts: list[str]) -> str:
    """Identify the exact ordered source without writing source text to progress."""
    digest = hashlib.sha256()
    digest.update((args.text_column if args.csv else "text").encode("utf-8"))
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_progress(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read progress file {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("next_row"), int):
        raise ValueError(f"Progress file {path} is invalid.")
    return data


def save_progress(path: Path, fingerprint: str, next_row: int, total_rows: int) -> None:
    """Persist resumability metadata separately; the graph file remains triples only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_fingerprint": fingerprint,
        "next_row": next_row,
        "total_rows": total_rows,
        "completed": next_row >= total_rows,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_one_text(
    model: str,
    text: str,
    existing_triples: list[Triple],
    rounds: int,
    max_new_triples: int,
):
    """Build one row in an isolated worker and retain its display events."""
    events: list[tuple[str, object]] = []
    builder = ConceptKGBuilder(
        OllamaChat(model),
        expansion_rounds=rounds,
        max_triples_per_round=max_new_triples,
        on_event=lambda name, value: events.append((name, value)),
    )
    return builder.build(text, existing_triples=existing_triples), events


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an open, normalized concept KG from text.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="One text to process.")
    source.add_argument("--input", help="UTF-8 text file: one message per line.")
    source.add_argument("--csv", help="CSV input file.")
    parser.add_argument("--text-column", default="text", help="Text column when using --csv (default: text).")
    parser.add_argument("--output", default="data/concept_kg.json", help="Final graph file (default: data/concept_kg.json).")
    parser.add_argument("--model", default="gemma4:latest", help="Installed Ollama model.")
    parser.add_argument("--rounds", type=int, default=1, help="Maximum concept-expansion rounds (default: 1).")
    parser.add_argument("--workers", type=int, default=1, help="Independent texts to process concurrently (default: 1; try 2 first).")
    parser.add_argument("--checkpoint-every", type=int, default=100, help="Persist the graph and checkpoint after this many successful texts (default: 100).")
    parser.add_argument("--max-new-triples", type=int, default=12, help="Maximum new triples in each round (default: 12).")
    parser.add_argument("--limit", type=int, help="Maximum source rows to process in this run; use it to make batches.")
    parser.add_argument("--start-row", type=int, default=0, help="Zero-based source row at which a new batch starts (default: 0).")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Deprecated: resuming is automatic when a matching progress file exists.",
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Deprecated: model errors and invalid JSON are skipped automatically.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop on the first model error instead of skipping it (default: skip and continue).",
    )
    parser.add_argument("--progress-file", help="Checkpoint path (default: OUTPUT.progress.json).")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.start_row < 0:
        parser.error("--start-row cannot be negative.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1.")
    if (args.resume or args.skip_errors) and args.stop_on_error:
        parser.error("--stop-on-error cannot be combined with --resume or --skip-errors.")
    if args.start_row and args.resume:
        parser.error("Use either --resume or --start-row, not both.")

    try:
        texts = read_texts(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not texts:
        parser.error("The selected source contains no non-empty texts.")

    output_path = Path(args.output)
    progress_path = Path(args.progress_file) if args.progress_file else Path(f"{args.output}.progress.json")
    fingerprint = source_fingerprint(args, texts)
    start = args.start_row
    # Resume automatically whenever the normal checkpoint file exists. A manual
    # --start-row always selects a deliberate new range instead.
    if not args.start_row and progress_path.exists():
        try:
            progress = load_progress(progress_path)
        except ValueError as exc:
            parser.error(str(exc))
        if progress.get("source_fingerprint") != fingerprint:
            parser.error("The progress file belongs to a different source or source order. Use --start-row to deliberately start a new range, or use the matching source.")
        start = int(progress["next_row"])
        print(f"AUTO-RESUME: continuing from checkpoint at row {start}/{len(texts)}.")
    elif args.resume:
        # Kept only for compatibility with old commands; absence of a checkpoint
        # simply starts a fresh run.
        print("No progress file found; starting from the beginning.")

    if start >= len(texts):
        print(f"Nothing to process: checkpoint is at row {start}/{len(texts)}.")
        return 0
    end = min(len(texts), start + args.limit) if args.limit else len(texts)

    store = TripleStore(output_path)
    graph: list[Triple] = store.load()
    print(f"Current graph: {len(graph)} triples in {output_path}")
    print(f"PROCESSING BATCH: rows {start + 1}-{end} of {len(texts)}")
    print(f"WORKERS: {args.workers} (results are committed in source order)")
    print(f"CHECKPOINT: every {args.checkpoint_every} processed texts")
    print("MODEL ERRORS: invalid JSON and other model failures are skipped automatically")
    print(f"PROGRESS FILE: {progress_path}")

    # Work can run concurrently, but results are committed in source order.
    # Only checkpointed rows are persisted; an interruption can redo at most one
    # checkpoint interval, never skip a source row.
    futures: dict[int, Future] = {}
    pending_triples: list[Triple] = []
    next_to_submit = start
    next_to_commit = start
    last_checkpoint = start
    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="kg-row") as executor:
        while next_to_submit < end and len(futures) < args.workers:
            futures[next_to_submit] = executor.submit(
                build_one_text, args.model, texts[next_to_submit], list(graph),
                args.rounds, args.max_new_triples,
            )
            next_to_submit += 1

        while next_to_commit < end:
            future = futures.pop(next_to_commit)
            try:
                result, events = future.result()
            except Exception as exc:
                failed_row = next_to_commit + 1
                if args.stop_on_error:
                    for pending in futures.values():
                        pending.cancel()
                    # Preserve the prior checkpoint so --resume retries this whole
                    # not-yet-persisted interval, including the failed row.
                    save_progress(progress_path, fingerprint, last_checkpoint, len(texts))
                    print(f"[ERROR] Text {failed_row} was not saved. Resume will retry it: {type(exc).__name__}: {exc}", file=sys.stderr)
                    return 1
                # Do not persist source text or error details. The row number in
                # console output lets an operator deliberately revisit it later.
                print(
                    f"[SKIPPED] Text {failed_row}/{len(texts)} failed and was skipped: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                next_to_commit += 1
            else:
                print(f"\n{'#' * 72}\nTEXT {next_to_commit + 1}/{len(texts)}\n{texts[next_to_commit]}")
                for name, value in events:
                    report_event(name, value)
                pending_triples.extend(result.normalized_triples)
                next_to_commit += 1

            checkpoint_due = (next_to_commit - last_checkpoint >= args.checkpoint_every or next_to_commit == end)
            if checkpoint_due:
                graph = store.save([*graph, *pending_triples])
                pending_triples.clear()
                save_progress(progress_path, fingerprint, next_to_commit, len(texts))
                last_checkpoint = next_to_commit
                print(f"\nCHECKPOINT SAVED: {len(graph)} total triples through text {next_to_commit}.")
            else:
                remaining = args.checkpoint_every - (next_to_commit - last_checkpoint)
                print(f"\nIN MEMORY: checkpoint in {remaining} processed text(s).")

            if next_to_submit < end:
                futures[next_to_submit] = executor.submit(
                    build_one_text, args.model, texts[next_to_submit], list(graph),
                    args.rounds, args.max_new_triples,
                )
                next_to_submit += 1

    if end < len(texts):
        print(f"\nBATCH COMPLETE: run the same command again to continue automatically at row {end + 1}.")
    else:
        print("\nDATASET COMPLETE: all selected rows have been processed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
