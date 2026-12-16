#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path


def get_level(value):
    index = min(int(value * 10), 9)
    return index / 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, default=Path('most_frequently_active_feature_sequences'))
    parser.add_argument("--feature-id", default="14449")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    splits = ["train", "val", "test"]
    rows = []

    for split in splits:
        path = args.root / split / f"{args.feature_id}.txt"
        if not path.exists():
            print(f"missing: {path}")
            continue

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue

                activation = float(parts[0])
                sequence = "".join(parts[1:])

                rows.append(
                    {
                        "split": split,
                        "sequence": sequence,
                        "raw_activation": activation,
                    }
                )

    if not rows:
        print("no rows found")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    min_activation = min(row["raw_activation"] for row in rows)
    max_activation = max(row["raw_activation"] for row in rows)
    value_range = max_activation - min_activation

    for row in rows:
        if value_range == 0:
            normalized = 1.0
        else:
            normalized = (row["raw_activation"] - min_activation) / value_range

        row["activation_level"] = get_level(normalized)

    compact_path = args.output_dir / f"feature_{args.feature_id}_sequence_activation_levels.csv"

    with compact_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "sequence", "activation_level"],
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    "split": row["split"],
                    "sequence": row["sequence"],
                    "activation_level": f"{row['activation_level']:.1f}",
                }
            )

    empty_val_test_path = args.output_dir / f"feature_{args.feature_id}_train_filled_val_test_empty_activation_levels.csv"

    with empty_val_test_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "sequence", "activation_level"],
        )
        writer.writeheader()

        for row in rows:
            activation_level = ""
            if row["split"] == "train":
                activation_level = f"{row['activation_level']:.1f}"

            writer.writerow(
                {
                    "split": row["split"],
                    "sequence": row["sequence"],
                    "activation_level": activation_level,
                }
            )

    print(f"wrote: {compact_path}")
    print(f"wrote: {empty_val_test_path}")


if __name__ == "__main__":
    main()
