#!/usr/bin/env python3
"""Create privacy-friendly descriptive statistics for one or more CSV datasets.

The report contains counts only: it never exports the text of examples.
It uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

TEXT_CANDIDATES = ("text", "message", "content", "post", "sentence")
LANGUAGE_CANDIDATES = ("lingua", "language", "lang")
DATASET_CANDIDATES = ("dataset_name", "dataset", "source_dataset", "corpus", "source")
DEFAULT_CATEGORY_COLUMNS = ("lingua", "dataset_name", "target", "stereotype")


def nonempty(value: str | None) -> bool:
    return bool((value or "").strip())


def first_present(fieldnames: Iterable[str], candidates: Iterable[str]) -> str | None:
    lookup = {field.strip().lower(): field for field in fieldnames if field}
    return next((lookup[name] for name in candidates if name in lookup), None)


def normalise(value: str | None, missing_label: str = "<missing>") -> str:
    value = (value or "").strip()
    return value if value else missing_label


def open_csv(path: Path):
    # utf-8-sig also handles UTF-8 files exported by Excel; latin-1 is a safe fallback.
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            handle = path.open("r", encoding=encoding, newline="")
            sample = handle.read(8192)
            handle.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel
            return handle, dialect, encoding
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not decode {path}")


def sorted_counts(counter: Counter) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0].casefold())))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarise CSV datasets by language, dataset type, and categorical fields."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", nargs="+", type=Path, help="One or more CSV files.")
    source.add_argument("--directory", type=Path, help="Directory to scan recursively for CSV files.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/dataset_statistics"))
    parser.add_argument("--text-column", help="Text column. Auto-detected by default.")
    parser.add_argument(
        "--category-columns",
        nargs="*",
        default=list(DEFAULT_CATEGORY_COLUMNS),
        help="Categorical columns to count (default: lingua dataset_name target stereotype).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = args.csv if args.csv else sorted(args.directory.rglob("*.csv"))
    paths = [path for path in paths if path.is_file()]
    if not paths:
        print("ERROR: No CSV files were found.", file=sys.stderr)
        return 2

    aggregate = {
        "rows_total": 0,
        "rows_with_nonempty_text": 0,
        "rows_with_empty_text": 0,
        "files": [],
        "categorical_counts": defaultdict(Counter),
        "language_by_dataset": defaultdict(Counter),
    }

    for path in paths:
        try:
            handle, dialect, encoding = open_csv(path)
            with handle:
                reader = csv.DictReader(handle, dialect=dialect)
                fields = reader.fieldnames or []
                if not fields:
                    raise ValueError("CSV has no header row")
                text_column = args.text_column or first_present(fields, TEXT_CANDIDATES)
                language_column = first_present(fields, LANGUAGE_CANDIDATES)
                dataset_column = first_present(fields, DATASET_CANDIDATES)
                category_columns = [
                    first_present(fields, [name.lower()]) for name in args.category_columns
                ]
                category_columns = [name for name in category_columns if name]

                file_total = file_nonempty = 0
                for row in reader:
                    file_total += 1
                    has_text = nonempty(row.get(text_column)) if text_column else True
                    file_nonempty += int(has_text)
                    aggregate["rows_total"] += 1
                    aggregate["rows_with_nonempty_text"] += int(has_text)
                    for column in category_columns:
                        aggregate["categorical_counts"][column][normalise(row.get(column))] += 1
                    if language_column and dataset_column:
                        language = normalise(row.get(language_column))
                        dataset = normalise(row.get(dataset_column))
                        aggregate["language_by_dataset"][language][dataset] += 1

                aggregate["files"].append({
                    "file": str(path), "encoding": encoding, "rows_total": file_total,
                    "rows_with_nonempty_text": file_nonempty,
                    "rows_with_empty_text": file_total - file_nonempty,
                    "columns": fields, "text_column": text_column,
                    "language_column": language_column, "dataset_column": dataset_column,
                })
        except Exception as exc:
            print(f"ERROR: Could not process {path}: {exc}", file=sys.stderr)
            return 1

    aggregate["rows_with_empty_text"] = aggregate["rows_total"] - aggregate["rows_with_nonempty_text"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "files_processed": len(aggregate["files"]),
            "rows_total": aggregate["rows_total"],
            "rows_with_nonempty_text": aggregate["rows_with_nonempty_text"],
            "rows_with_empty_text": aggregate["rows_with_empty_text"],
        },
        "files": aggregate["files"],
        "categorical_counts": {
            column: sorted_counts(counts)
            for column, counts in sorted(aggregate["categorical_counts"].items())
        },
        "language_by_dataset": {
            language: sorted_counts(datasets)
            for language, datasets in sorted(aggregate["language_by_dataset"].items())
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "dataset_statistics.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    counts_path = args.output_dir / "categorical_counts.csv"
    with counts_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "value", "count"])
        for column, counts in report["categorical_counts"].items():
            for value, count in counts.items():
                writer.writerow([column, value, count])

    cross_path = args.output_dir / "language_by_dataset.csv"
    with cross_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["language", "dataset", "count"])
        for language, datasets in report["language_by_dataset"].items():
            for dataset, count in datasets.items():
                writer.writerow([language, dataset, count])

    print("DATASET STATISTICS COMPLETE")
    print(f"Files processed: {report['summary']['files_processed']}")
    print(f"Total rows: {report['summary']['rows_total']}")
    print(f"Non-empty text rows: {report['summary']['rows_with_nonempty_text']}")
    print(f"Empty text rows: {report['summary']['rows_with_empty_text']}")
    for column, counts in report["categorical_counts"].items():
        print(f"\n{column.upper()}:")
        for value, count in counts.items():
            print(f"  {value}: {count}")
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved counts CSV: {counts_path}")
    print(f"Saved language-by-dataset CSV: {cross_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
