#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path


def read_feature_ids(root):
    split_ids = {}
    for split in ["train", "val", "test"]:
        folder = root / split
        split_ids[split] = {path.stem for path in folder.glob("*.txt")}
    return split_ids


def check_feature_ids_match(split_ids):
    train_ids = split_ids["train"]
    val_ids = split_ids["val"]
    test_ids = split_ids["test"]

    if train_ids == val_ids == test_ids:
        return True

    for split, feature_ids in split_ids.items():
        print(f"{split}: {len(feature_ids)} feature ids")

    all_ids = train_ids | val_ids | test_ids
    for split, feature_ids in split_ids.items():
        missing = sorted(all_ids - feature_ids)
        if missing:
            print(f"missing from {split}: {', '.join(missing[:20])}")
            if len(missing) > 20:
                print(f"... and {len(missing) - 20} more")

    return False


def read_rows(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            rows.append(
                {
                    "activation": float(parts[0]),
                    "sequence": "".join(parts[1:]),
                }
            )

    return rows


def activation_level(activation, minimum, maximum):
    if maximum == minimum:
        normalized = 1.0
    else:
        normalized = (activation - minimum) / (maximum - minimum)

#    normalized = min(1.0, max(0.0, normalized))
#    return min(int(normalized * 10), 9) / 10
    return normalized

def write_row(writer, feature_id, split, sequence, activation_level_value):
    writer.writerow(
        {
            "feature_id": feature_id,
            "split": split,
            "sequence": sequence,
            "activation_level": activation_level_value,
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    split_ids = read_feature_ids(args.root)

    if not check_feature_ids_match(split_ids):
        print("stopping: train, val, and test must contain the same feature ids")
        return

    feature_ids = split_ids["train"]
    feature_ids = sorted(feature_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_path = args.output_dir / "feature_activation_train_val_cont.csv"
    test_sequences_path = args.output_dir / "feature_activation_test_sequences_cont.csv"
    test_labels_path = args.output_dir / "feature_activation_test_labels_cont.csv"

    fieldnames = ["feature_id", "split", "sequence", "activation_level"]

    with training_path.open("w", encoding="utf-8", newline="") as train_file, \
        test_sequences_path.open("w", encoding="utf-8", newline="") as test_sequence_file, \
        test_labels_path.open("w", encoding="utf-8", newline="") as test_label_file:

        train_writer = csv.DictWriter(train_file, fieldnames=fieldnames)
        test_sequence_writer = csv.DictWriter(test_sequence_file, fieldnames=fieldnames)
        test_label_writer = csv.DictWriter(test_label_file, fieldnames=fieldnames)

        train_writer.writeheader()
        test_sequence_writer.writeheader()
        test_label_writer.writeheader()

        for feature_id in feature_ids:
            split_rows = {}

            for split in ["train", "val", "test"]:
                path = args.root / split / f"{feature_id}.txt"
                split_rows[split] = read_rows(path)

            train_val_rows = split_rows["train"] + split_rows["val"]
            if not train_val_rows:
                continue

            minimum = min(row["activation"] for row in train_val_rows)
            maximum = max(row["activation"] for row in train_val_rows)

            for split in ["train", "val"]:
                for row in split_rows[split]:
                    level = activation_level(row["activation"], minimum, maximum)
                    write_row(
                        train_writer,
                        feature_id,
                        split,
                        row["sequence"],
                        level,
                    )

            for row in split_rows["test"]:
                level = activation_level(row["activation"], minimum, maximum)

                write_row(
                    test_sequence_writer,
                    feature_id,
                    "test",
                    row["sequence"],
                    "",
                )
                write_row(
                    test_label_writer,
                    feature_id,
                    "test",
                    row["sequence"],
                    level,
                )

    print(f"features: {len(feature_ids)}")
    print(f"wrote: {training_path}")
    print(f"wrote: {test_sequences_path}")
    print(f"wrote: {test_labels_path}")


if __name__ == "__main__":
    main()
