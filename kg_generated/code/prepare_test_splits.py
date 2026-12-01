"""Split the test CSV into one shuffled file per source dataset.

Why this exists: dataset_split_test.csv is NOT interleaved -- rows are
grouped by 'dataset_name' in blocks (verified on a real 19,007-row file:
the first ~2,464 rows were 98.8% 'implicit_hate_v1_stg3_posts' and 0%
'SBIC_combned_filtered', even though the latter is 75% of the whole file).
Any partial run (--limit, or one that gets interrupted) is therefore
biased toward whichever source happens to sit at the front of the file,
not representative of the dataset as a whole.

This script:
  1. Groups rows by --dataset-column (default 'dataset_name').
  2. Shuffles each group independently with a fixed seed (reproducible).
  3. Optionally caps each group at --sample-per-dataset rows, for a quick
     balanced multi-model/multi-dataset comparison instead of a full run.
  4. Writes one CSV per source to --output-dir, named test_<dataset_name>.csv,
     ready to be handed individually to test_implicit_explanations.py --
     e.g. so run_all_experiments.sh can run every source in parallel.

Usage:
    python prepare_test_splits.py --input data/dataset_split_test.csv --output-dir data/test_splits --seed 42

    # Capped at 500 rows per source, for a fast multi-model comparison:
    python prepare_test_splits.py --input data/dataset_split_test.csv --output-dir data/test_splits --seed 42 --sample-per-dataset 500
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def load_grouped_rows(input_csv: str, dataset_column: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    with open(input_csv, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None or dataset_column not in fieldnames:
            raise SystemExit(f"Column '{dataset_column}' not found in {input_csv}. "
                              f"Columns present: {fieldnames}")
        for row in reader:
            groups[row.get(dataset_column, "") or "(unknown)"].append(row)
    return groups, fieldnames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="e.g. data/dataset_split_test.csv")
    p.add_argument("--output-dir", required=True, help="e.g. data/test_splits")
    p.add_argument("--dataset-column", default="dataset_name")
    p.add_argument("--seed", type=int, default=42, help="Fixed seed so the shuffle is reproducible.")
    p.add_argument("--sample-per-dataset", type=int,
                    help="Cap each source at this many rows after shuffling (for a fast comparison run). "
                         "Omit to keep every row, just shuffled.")
    args = p.parse_args()

    groups, fieldnames = load_grouped_rows(args.input, args.dataset_column)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    print(f"Loaded {sum(len(v) for v in groups.values())} rows across {len(groups)} source dataset(s) "
          f"from {args.input}:")
    total_written = 0
    for name, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        shuffled = rows[:]
        rng.shuffle(shuffled)
        if args.sample_per_dataset is not None:
            shuffled = shuffled[:args.sample_per_dataset]
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        out_path = out_dir / f"test_{safe_name}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(shuffled)
        total_written += len(shuffled)
        print(f"  {name}: {len(rows)} row(s) available -> {len(shuffled)} written -> {out_path}")

    print(f"\nTotal rows written: {total_written} (seed={args.seed}"
          f"{', capped at ' + str(args.sample_per_dataset) + '/source' if args.sample_per_dataset else ''})")


if __name__ == "__main__":
    main()
