#!/usr/bin/env python3

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA_ORDER)
HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
GROUPS = [
    set("DE"), set("KRH"), set("DEKRH"), set("STNQ"), set("AVLIM"),
    set("FWY"), set("AGST"), set("AGS"), set("CM"), set("C"),
    set("G"), set("P"),
]
PROPERTY_GROUPS = {
    "acidic D/E fraction": set("DE"),
    "basic K/R/H fraction": set("KRH"),
    "polar S/T/N/Q fraction": set("STNQ"),
    "hydrophobic A/V/L/I/M fraction": set("AVLIM"),
    "aromatic F/W/Y fraction": set("FWY"),
    "cysteine fraction": set("C"),
    "glycine fraction": set("G"),
    "proline fraction": set("P"),
}


def grouped_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        current_id = None
        rows = []
        for row in reader:
            feature_id = row["feature_id"]
            if current_id is not None and feature_id != current_id:
                yield current_id, rows
                rows = []
            current_id = feature_id
            rows.append(row)
        if current_id is not None:
            yield current_id, rows


def kmers(sequence, k):
    if len(sequence) < k:
        return {sequence}
    return {sequence[i:i + k] for i in range(len(sequence) - k + 1)}


def train_motif(rows, k, min_count):
    base = sum(float(row["activation_level"]) for row in rows) / len(rows)
    counts = defaultdict(int)
    sums = defaultdict(float)

    for row in rows:
        level = float(row["activation_level"])
        for motif in kmers(row["sequence"], k):
            counts[motif] += 1
            sums[motif] += level

    enrichment = {}
    for motif, count in counts.items():
        if count >= min_count:
            enrichment[motif] = (sums[motif] / count) - base

    return {"k": k, "base": base, "enrichment": enrichment}


def motif_text(model, reverse=False):
    items = sorted(
        model["enrichment"].items(),
        key=lambda item: item[1],
        reverse=reverse,
    )[:6]
    if not items:
        return "none"
    return ", ".join(f"{motif}({score:+.2f})" for motif, score in items)


def score_motif(sequence, model):
    scores = [
        model["enrichment"][motif]
        for motif in kmers(sequence, model["k"])
        if motif in model["enrichment"]
    ]
    if not scores:
        return model["base"]
    scores = sorted(scores, key=abs, reverse=True)[:8]
    return model["base"] + sum(scores) / len(scores)


def hydrophobic_moment(sequence, angle_degrees):
    residues = [aa for aa in sequence if aa in HYDROPATHY]
    if not residues:
        return 0.0
    angle = math.radians(angle_degrees)
    x = 0.0
    y = 0.0
    for i, aa in enumerate(residues):
        h = HYDROPATHY[aa]
        x += h * math.cos(i * angle)
        y += h * math.sin(i * angle)
    return math.sqrt(x * x + y * y) / len(residues)


def sequence_features(sequence):
    residues = [aa for aa in sequence if aa in AA_SET]
    length = len(residues) or 1
    counts = {aa: residues.count(aa) for aa in AA_ORDER}

    features = [
        math.log1p(len(sequence)),
        sum(HYDROPATHY[aa] * counts[aa] for aa in AA_ORDER) / length,
        hydrophobic_moment(sequence, 100.0),
        hydrophobic_moment(sequence, 180.0),
        (counts["K"] + counts["R"] + counts["H"] - counts["D"] - counts["E"]) / length,
    ]

    for group in GROUPS:
        features.append(sum(counts[aa] for aa in group) / length)

    for aa in AA_ORDER:
        features.append(counts[aa] / length)

    return features


def simple_properties(sequence):
    residues = [aa for aa in sequence if aa in AA_SET]
    length = len(residues) or 1
    counts = {aa: residues.count(aa) for aa in AA_ORDER}
    values = {
        "length": len(sequence),
        "average hydrophobicity": sum(HYDROPATHY[aa] * counts[aa] for aa in AA_ORDER) / length,
        "alpha hydrophobic moment": hydrophobic_moment(sequence, 100.0),
        "beta hydrophobic moment": hydrophobic_moment(sequence, 180.0),
        "net charge per residue": (counts["K"] + counts["R"] + counts["H"] - counts["D"] - counts["E"]) / length,
    }
    for name, group in PROPERTY_GROUPS.items():
        values[name] = sum(counts[aa] for aa in group) / length
    return values


def physicochemical_contrast(rows):
    sorted_rows = sorted(rows, key=lambda row: float(row["activation_level"]))
    n = max(1, int(len(sorted_rows) * 0.20))
    low_rows = sorted_rows[:n]
    high_rows = sorted_rows[-n:]

    keys = list(simple_properties(high_rows[0]["sequence"]).keys())
    high = {key: 0.0 for key in keys}
    low = {key: 0.0 for key in keys}

    for row in high_rows:
        props = simple_properties(row["sequence"])
        for key in keys:
            high[key] += props[key]
    for row in low_rows:
        props = simple_properties(row["sequence"])
        for key in keys:
            low[key] += props[key]

    for key in keys:
        high[key] /= len(high_rows)
        low[key] /= len(low_rows)

    diffs = []
    for key in keys:
        diff = high[key] - low[key]
        scaled = diff / 20 if key == "length" else diff
        diffs.append((key, diff, abs(scaled), high[key], low[key]))
    diffs.sort(key=lambda item: item[2], reverse=True)

    pieces = []
    for key, diff, magnitude, high_value, low_value in diffs[:5]:
        direction = "higher" if diff > 0 else "lower"
        if key == "length":
            pieces.append(f"{direction} {key} ({high_value:.1f} vs {low_value:.1f})")
        else:
            pieces.append(f"{direction} {key} ({high_value:.3f} vs {low_value:.3f})")
    return "; ".join(pieces)


def train_ridge(rows, ridge):
    x = np.array([sequence_features(row["sequence"]) for row in rows], dtype=float)
    y = np.array([float(row["activation_level"]) for row in rows], dtype=float)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    x = (x - mean) / std
    x = np.column_stack([np.ones(len(x)), x])

    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return {"mean": mean, "std": std, "weights": weights}


def score_ridge(rows, model):
    x = np.array([sequence_features(row["sequence"]) for row in rows], dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.column_stack([np.ones(len(x)), x])
    return list(x @ model["weights"])


def levels_from_ranking(scores, reference_levels):
    sorted_reference = sorted(reference_levels)
    ranked_indexes = sorted(range(len(scores)), key=lambda i: scores[i])
    levels = [None] * len(scores)

    for rank, index in enumerate(ranked_indexes):
        ref_index = int((rank + 0.5) * len(sorted_reference) / len(scores))
        ref_index = min(ref_index, len(sorted_reference) - 1)
        levels[index] = sorted_reference[ref_index]

    return levels


def pearson(xs, ys):
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sx2 = sum(x * x for x in xs)
    sy2 = sum(y * y for y in ys)
    sxy = sum(x * y for x, y in zip(xs, ys))
    denom = math.sqrt((n * sx2 - sx * sx) * (n * sy2 - sy * sy))
    if denom == 0:
        return None
    return (n * sxy - sx * sy) / denom


def draw_histogram(correlations, output_file):
    values = sorted(correlations)
    bins = 35
    x_min, x_max = -0.05, 1.0
    counts = [0] * bins
    for value in values:
        index = int((value - x_min) / (x_max - x_min) * bins)
        index = min(max(index, 0), bins - 1)
        counts[index] += 1

    width, height = 1400, 850
    left, right, top, bottom = 115, 60, 105, 125
    plot_w = width - left - right
    plot_h = height - top - bottom
    x0, y0 = left, top + plot_h
    x1, y1 = left + plot_w, top
    max_count = max(counts)

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("arial.ttf", 34)
        font = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        title_font = font = small = ImageFont.load_default()

    mean_value = sum(values) / len(values)
    median_value = values[len(values) // 2]

    draw.text((left, 30), "Per-feature Pearson correlation distribution", fill="#1f2933", font=title_font)
    draw.line((x0, y0, x1, y0), fill="#1f2933", width=3)
    draw.line((x0, y0, x0, y1), fill="#1f2933", width=3)

    step = max(1, round(max_count / 6 / 10) * 10)
    for tick in range(0, max_count + step, step):
        if tick > max_count:
            tick = max_count
        y = y0 - (tick / max_count) * plot_h
        draw.line((x0, y, x1, y), fill="#e6e8eb", width=1)
        draw.text((30, y - 12), str(tick), fill="#1f2933", font=small)
        if tick == max_count:
            break

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        x = x0 + ((tick - x_min) / (x_max - x_min)) * plot_w
        draw.line((x, y0, x, y0 + 8), fill="#1f2933", width=2)
        draw.text((x - 24, y0 + 18), f"{tick:.2f}", fill="#1f2933", font=small)

    bar_w = plot_w / bins
    for i, count in enumerate(counts):
        x_left = x0 + i * bar_w + 1
        x_right = x0 + (i + 1) * bar_w - 1
        bar_h = (count / max_count) * plot_h
        draw.rectangle((x_left, y0 - bar_h, x_right, y0), fill="#2f6f8f")

    for value, color, label, y_text in [
        (mean_value, "#c0392b", f"mean = {mean_value:.3f}", top + 20),
        (median_value, "#2c3e50", f"median = {median_value:.3f}", top + 52),
    ]:
        x = x0 + ((value - x_min) / (x_max - x_min)) * plot_w
        draw.line((x, y0, x, y1), fill=color, width=4)
        draw.text((x + 8, y_text), label, fill=color, font=font)

    draw.text((left + plot_w / 2 - 115, height - 64), "Pearson correlation", fill="#1f2933", font=font)
    draw.text((18, top - 36), "Features", fill="#1f2933", font=font)
    draw.text((left, height - 32), f"n = {len(values)} features with defined correlation", fill="#52616b", font=small)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-val-file", type=Path, required=True)
    parser.add_argument("--test-sequence-file", type=Path, required=True)
    parser.add_argument("--test-label-file", type=Path, required=True)
    parser.add_argument("--prediction-file", type=Path, required=True)
    parser.add_argument("--feature-correlation-file", type=Path)
    parser.add_argument("--histogram-file", type=Path, required=True)
    parser.add_argument("--explanation-file", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=5, required=True)
    parser.add_argument("--ridge", type=float, default=10.0, required=True)
    args = parser.parse_args()

    if args.feature_correlation_file is None:
        args.feature_correlation_file = args.prediction_file.with_name("minimal_feature_correlations.csv")
    if args.histogram_file is None:
        args.histogram_file = args.prediction_file.with_name("minimal_feature_correlation_histogram.png")
    if args.explanation_file is None:
        args.explanation_file = args.prediction_file.with_name("minimal_feature_explanations.csv")

    train_groups = grouped_rows(args.train_val_file)
    test_groups = grouped_rows(args.test_sequence_file)
    label_groups = grouped_rows(args.test_label_file)

    all_pred = []
    all_true = []
    per_feature_corrs = []
    correlation_rows = []
    explanation_rows = []

    args.prediction_file.parent.mkdir(parents=True, exist_ok=True)
    with args.prediction_file.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=["feature_id", "split", "sequence", "activation_level"],
        )
        writer.writeheader()

        feature_count = 0
        for (fid, train_rows), (test_fid, test_rows), (label_fid, label_rows) in zip(
            train_groups, test_groups, label_groups
        ):
            if fid != test_fid or fid != label_fid:
                raise ValueError(f"feature mismatch: {fid}, {test_fid}, {label_fid}")

            reference = [float(row["activation_level"]) for row in train_rows]
            actual = [float(row["activation_level"]) for row in label_rows]

            motif_predictions = []
            motif_models = {}
            for k in [3, 4, 5]:
                model = train_motif(train_rows, k, args.min_count)
                motif_models[k] = model
                scores = [score_motif(row["sequence"], model) for row in test_rows]
                motif_predictions.append(levels_from_ranking(scores, reference))

            ridge = train_ridge(train_rows, args.ridge)
            ridge_scores = score_ridge(test_rows, ridge)
            ridge_predictions = levels_from_ranking(ridge_scores, reference)

            ensemble = []
            for i in range(len(test_rows)):
                value = (
                    motif_predictions[0][i]
                    + motif_predictions[1][i]
                    + motif_predictions[2][i]
                    + ridge_predictions[i]
                ) / 4
                ensemble.append(value)

            corr = pearson(ensemble, actual)
            if corr is not None:
                per_feature_corrs.append(corr)
                correlation_rows.append(
                    {
                        "feature_id": fid,
                        "ensemble_corr": f"{corr:.6f}",
                    }
                )

            explanation_rows.append(
                {
                    "feature_id": fid,
                    "ensemble_corr": "" if corr is None else f"{corr:.6f}",
                    "k3_high_motifs": motif_text(motif_models[3], reverse=True),
                    "k3_low_motifs": motif_text(motif_models[3], reverse=False),
                    "k4_high_motifs": motif_text(motif_models[4], reverse=True),
                    "k4_low_motifs": motif_text(motif_models[4], reverse=False),
                    "k5_high_motifs": motif_text(motif_models[5], reverse=True),
                    "k5_low_motifs": motif_text(motif_models[5], reverse=False),
                    "physicochemical_contrast": physicochemical_contrast(train_rows),
                }
            )

            all_pred.extend(ensemble)
            all_true.extend(actual)

            for row, prediction in zip(test_rows, ensemble):
                writer.writerow(
                    {
                        "feature_id": row["feature_id"],
                        "split": row["split"],
                        "sequence": row["sequence"],
                        "activation_level": f"{prediction:.4f}",
                    }
                )

            feature_count += 1
            if feature_count % 50 == 0:
                print(f"processed {feature_count} features", flush=True)

    per_feature_corrs.sort()
    correlation_rows.sort(key=lambda row: float(row["ensemble_corr"]), reverse=True)
    explanation_rows.sort(
        key=lambda row: float(row["ensemble_corr"]) if row["ensemble_corr"] else float("-inf"),
        reverse=True,
    )

    with args.feature_correlation_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "feature_id", "ensemble_corr"])
        writer.writeheader()
        for rank, row in enumerate(correlation_rows, start=1):
            row = dict(row)
            row["rank"] = rank
            writer.writerow(row)

    with args.explanation_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "feature_id",
                "ensemble_corr",
                "k3_high_motifs",
                "k3_low_motifs",
                "k4_high_motifs",
                "k4_low_motifs",
                "k5_high_motifs",
                "k5_low_motifs",
                "physicochemical_contrast",
            ],
        )
        writer.writeheader()
        for rank, row in enumerate(explanation_rows, start=1):
            row = dict(row)
            row["rank"] = rank
            writer.writerow(row)

    draw_histogram(per_feature_corrs, args.histogram_file)

    print(f"features_with_defined_corr: {len(per_feature_corrs)}")
    print(f"overall_pearson: {pearson(all_pred, all_true):.6f}")
    print(f"mean_feature_pearson: {sum(per_feature_corrs) / len(per_feature_corrs):.6f}")
    print(f"median_feature_pearson: {per_feature_corrs[len(per_feature_corrs) // 2]:.6f}")
    print(f"wrote: {args.prediction_file}")
    print(f"wrote: {args.feature_correlation_file}")
    print(f"wrote: {args.histogram_file}")
    print(f"wrote: {args.explanation_file}")


if __name__ == "__main__":
    main()
