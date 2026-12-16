#!/usr/bin/env python3

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA_ORDER)
HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
GROUPS = [
    "DE", "KRH", "DEKRH", "STNQ", "AVLIM", "FWY",
    "AGST", "AGS", "CM", "C", "G", "P",
]

GROUPS_CORRECTED = [
    "DE", "KRH", "DEKRH", "STCNQY", "AVLIM", "FWY",
    "AGST", "AGS", "CM", "C", "G", "P",
]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-val-file", type=Path, required=True)
    parser.add_argument("--test-sequence-file", type=Path, required=True)
    parser.add_argument("--test-label-file", type=Path, required=True)
    parser.add_argument("--mic-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--plot-active-threshold", type=float, default=20.0)
    parser.add_argument("--plot-top-n", type=int, default=6)
    parser.add_argument("--phys-top-n", type=int, default=6,
                        help="descriptors listed in physicochemical_top_weights")
    parser.add_argument("--print-phys-weights", action="store_true", default=True,
                        help="print the physicochemical regression weights per feature")
    parser.add_argument("--no-print-phys-weights", dest="print_phys_weights",
                        action="store_false")
    parser.add_argument("--mic-pcc-thresholds", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                        help="MIC-to-SAE PCC cutoffs used for the median correlation table")
    parser.add_argument("--mic-pcc-signed", action="store_true",
                        help="threshold on the signed MIC PCC instead of its absolute value")
    parser.add_argument("--skip-mic-to-sae", action="store_true")
    return parser.parse_args()


def load_activation_file(path, has_activation=True):
    df = pd.read_csv(path)
    df["feature_id"] = df["feature_id"].astype(str)
    df["sequence"] = df["sequence"].astype(str)
    if has_activation:
        df["activation_level"] = pd.to_numeric(df["activation_level"])
    return df


def check_feature_sets(train_val_df, test_sequence_df, test_label_df):
    train_ids = set(train_val_df["feature_id"])
    test_sequence_ids = set(test_sequence_df["feature_id"])
    test_label_ids = set(test_label_df["feature_id"])
    if train_ids != test_sequence_ids or train_ids != test_label_ids:
        raise ValueError("train/val, test sequence, and test label files do not have the same feature IDs")
    return sorted(train_ids)


def kmer_set(sequence, k):
    if len(sequence) < k:
        return {sequence}
    return {sequence[i:i + k] for i in range(len(sequence) - k + 1)}


def train_motif_model(feature_df, k, min_count):
    base = feature_df["activation_level"].mean()
    counts = Counter()
    sums = defaultdict(float)

    for sequence, activation in zip(feature_df["sequence"], feature_df["activation_level"]):
        for motif in kmer_set(sequence, k):
            counts[motif] += 1
            sums[motif] += activation

    enrichment = {
        motif: sums[motif] / count - base
        for motif, count in counts.items()
        if count >= min_count
    }
    return {"k": k, "base": base, "enrichment": enrichment}


def score_motif_model(sequences, model):
    scores = []
    for sequence in sequences:
        motif_scores = [
            model["enrichment"][motif]
            for motif in kmer_set(sequence, model["k"])
            if motif in model["enrichment"]
        ]
        if motif_scores:
            strongest = sorted(motif_scores, key=abs, reverse=True)[:8]
            scores.append(model["base"] + np.mean(strongest))
        else:
            scores.append(model["base"])
    return np.array(scores, dtype=float)


def motif_text(model, high=True, n=6):
    items = sorted(model["enrichment"].items(), key=lambda item: item[1], reverse=high)[:n]
    if not items:
        return "none"
    return ", ".join(f"{motif}({score:+.2f})" for motif, score in items)


def hydrophobic_moment(sequence, angle_degrees):
    residues = [aa for aa in sequence if aa in HYDROPATHY]
    if not residues:
        return 0.0
    angle = math.radians(angle_degrees)
    residue_numbers = np.arange(len(residues))
    hydropathy = np.array([HYDROPATHY[aa] for aa in residues], dtype=float)
    x = np.sum(hydropathy * np.cos(residue_numbers * angle))
    y = np.sum(hydropathy * np.sin(residue_numbers * angle))
    return float(np.sqrt(x * x + y * y) / len(residues))


def sequence_feature_row(sequence):
    residues = [aa for aa in sequence if aa in AA_SET]
    length = len(residues) or 1
    counts = Counter(residues)

    row = {
        "log_length": math.log1p(len(sequence)),
        "average_hydrophobicity": sum(HYDROPATHY[aa] * counts[aa] for aa in AA_ORDER) / length,
        "hydrophobic_moment_helix": hydrophobic_moment(sequence, 100.0),
        "hydrophobic_moment_sheet": hydrophobic_moment(sequence, 180.0),
        "net_charge_per_residue": (counts["K"] + counts["R"] + counts["H"] - counts["D"] - counts["E"]) / length,
    }
    for group in GROUPS:
        row[f"group_{group}_fraction"] = sum(counts[aa] for aa in group) / length
    for aa in AA_ORDER:
        row[f"aa_{aa}_fraction"] = counts[aa] / length
    return row


def sequence_feature_matrix(sequences):
    return pd.DataFrame([sequence_feature_row(sequence) for sequence in sequences])


def fit_physicochemical_model(train_df, ridge_alpha):
    """Fit the descriptor Ridge and return it alongside the descriptor names."""
    x_train = sequence_feature_matrix(train_df["sequence"])
    y_train = train_df["activation_level"].to_numpy(dtype=float)
    model = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
    model.fit(x_train, y_train)
    return model, list(x_train.columns)


def score_physicochemical_model(train_df, test_df, ridge_alpha):
    model, _ = fit_physicochemical_model(train_df, ridge_alpha)
    return model.predict(sequence_feature_matrix(test_df["sequence"]))


def physicochemical_weights(model, names):
    """Ridge coefficients, largest absolute weight first.

    The Ridge sits behind a StandardScaler, so these are standardised
    coefficients: each is the change in activation per one standard deviation of
    that descriptor, which makes them directly comparable across descriptors of
    different units and scales. Sign gives direction -- positive means higher
    values of the property drive the feature to activate more strongly.
    """
    coefficients = model[-1].coef_.ravel()
    order = np.argsort(np.abs(coefficients))[::-1]
    return [(names[i], float(coefficients[i])) for i in order]


def physicochemical_weight_text(weights, n=6):
    if not weights:
        return "none"
    return ", ".join(f"{name}({weight:+.3f})" for name, weight in weights[:n])


def max_physicochemical_weight(weights):
    """Descriptor with the largest absolute standardised weight, and its value.

    physicochemical_weights already returns the list sorted by |weight|, so the
    head of the list is the strongest driver of this feature's activation.
    """
    if not weights:
        return "", float("nan")
    name, weight = weights[0]
    return name, weight


def print_physicochemical_weights(feature_id, weights, n):
    """One console line per feature: the strongest descriptor then the runners-up."""
    if not weights:
        print(f"[phys weights] feature {feature_id}: none", flush=True)
        return
    name, weight = max_physicochemical_weight(weights)
    print(
        f"[phys weights] feature {feature_id}: max={name}({weight:+.4f}) | "
        f"top{n}: {physicochemical_weight_text(weights, n)}",
        flush=True,
    )


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def fmt(value):
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):.6f}"


def activity_stats(df):
    grouped = df.groupby("feature_id")["activation_level"]
    out = pd.DataFrame({
        "active_sequence_count": grouped.apply(lambda s: int((s > 0).sum())),
        "total_sequences": grouped.size(),
        "mean_activation": grouped.mean(),
        "max_activation": grouped.max(),
    })
    out["active_percentage"] = out["active_sequence_count"] / out["total_sequences"] * 100
    return out


def load_mic_file(path):
    mic = pd.read_csv(path)
    mic["sequence"] = mic["sequence"].astype(str)
    mic["activity"] = pd.to_numeric(mic["activity"], errors="coerce")
    mic["partition"] = pd.to_numeric(mic["partition"], errors="coerce")
    mic = mic.dropna(subset=["activity", "partition", "sequence"])
    train_val_mic = mic[mic["partition"].isin([1, 2])][["sequence", "activity"]]
    test_mic = mic[mic["partition"] == 3][["sequence", "activity"]]
    return train_val_mic, test_mic


def compute_mic_to_sae_pcc(mic_file, train_val_df, test_label_df):
    train_val_mic, test_mic = load_mic_file(mic_file)
    pcc = {}

    train_merged = train_val_df.merge(train_val_mic, on="sequence", how="inner")
    test_merged = test_label_df.merge(test_mic, on="sequence", how="inner")

    for feature_id, train_feature in train_merged.groupby("feature_id"):
        test_feature = test_merged[test_merged["feature_id"] == feature_id]
        if len(train_feature) < 2 or len(test_feature) < 2:
            pcc[feature_id] = ""
            continue

        x_train = train_feature[["activity"]].to_numpy(dtype=float)
        y_train = train_feature["activation_level"].to_numpy(dtype=float)
        x_test = test_feature[["activity"]].to_numpy(dtype=float)
        y_test = test_feature["activation_level"].to_numpy(dtype=float)

        model = LinearRegression()
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        pcc[feature_id] = fmt(pearson(predicted, y_test))

    return pcc


def summarize_model(name, per_feature_corrs, pooled_predicted, pooled_actual):
    values = np.array([value for value in per_feature_corrs if not pd.isna(value)], dtype=float)
    return {
        "model": name,
        "overall_pearson": fmt(pearson(pooled_predicted, pooled_actual)),
        "mean_feature_pearson": fmt(np.mean(values)),
        "median_feature_pearson": fmt(np.median(values)),
        "defined_features": len(values),
    }


def write_threshold_table(rows_df, stats_df, prefix, thresholds, output_file, feature_points):
    records = []
    for threshold_percent in thresholds:
        feature_ids = stats_df[stats_df["active_percentage"] > threshold_percent].index
        selected = rows_df[rows_df["feature_id"].isin(feature_ids)].copy()
        selected["ensemble_corr_numeric"] = pd.to_numeric(selected["ensemble_corr"], errors="coerce")
        selected = selected.dropna(subset=["ensemble_corr_numeric"])

        pooled_actual = []
        pooled_predicted = []
        for feature_id in selected["feature_id"]:
            actual, predicted = feature_points[feature_id]
            pooled_actual.extend(actual)
            pooled_predicted.extend(predicted)

        records.append({
            f"{prefix}_active_threshold": f">{threshold_percent:.1f}%",
            "feature_count": len(selected),
            "overall_correlation": fmt(pearson(pooled_predicted, pooled_actual)) if pooled_actual else "",
            "median_correlation": fmt(selected["ensemble_corr_numeric"].median()) if len(selected) else "",
            "mean_correlation": fmt(selected["ensemble_corr_numeric"].mean()) if len(selected) else "",
            "min_correlation": fmt(selected["ensemble_corr_numeric"].min()) if len(selected) else "",
            "max_correlation": fmt(selected["ensemble_corr_numeric"].max()) if len(selected) else "",
        })
    pd.DataFrame(records).to_csv(output_file, index=False)


def mic_pcc_frame(rows_df, mic_to_sae_pcc, signed):
    """Per-feature table joining the MIC-to-SAE PCC to the actual-vs-predicted corrs."""
    frame = rows_df.copy()
    frame["mic_to_sae_test_pcc"] = pd.to_numeric(
        frame["feature_id"].map(mic_to_sae_pcc), errors="coerce")
    frame["mic_pcc_for_threshold"] = (
        frame["mic_to_sae_test_pcc"] if signed else frame["mic_to_sae_test_pcc"].abs())
    for column in ["ensemble_corr", "motif_k3_corr", "motif_k4_corr",
                   "motif_k5_corr", "physicochemical_corr"]:
        frame[f"{column}_numeric"] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["mic_pcc_for_threshold", "ensemble_corr_numeric"])


def write_mic_pcc_threshold_table(frame, thresholds, output_file, feature_points, signed):
    """Median actual-vs-predicted correlation over features whose MIC PCC clears each cutoff."""
    label = "mic_pcc" if signed else "abs_mic_pcc"
    records = []
    for threshold in thresholds:
        selected = frame[frame["mic_pcc_for_threshold"] > threshold]

        pooled_actual = []
        pooled_predicted = []
        for feature_id in selected["feature_id"]:
            actual, predicted = feature_points[feature_id]
            pooled_actual.extend(actual)
            pooled_predicted.extend(predicted)

        record = {
            f"{label}_threshold": f">{threshold:.2f}",
            "feature_count": len(selected),
            "overall_correlation": fmt(pearson(pooled_predicted, pooled_actual)) if pooled_actual else "",
            "median_ensemble_correlation": fmt(selected["ensemble_corr_numeric"].median()) if len(selected) else "",
            "mean_ensemble_correlation": fmt(selected["ensemble_corr_numeric"].mean()) if len(selected) else "",
            "min_ensemble_correlation": fmt(selected["ensemble_corr_numeric"].min()) if len(selected) else "",
            "max_ensemble_correlation": fmt(selected["ensemble_corr_numeric"].max()) if len(selected) else "",
            "median_mic_to_sae_pcc": fmt(selected["mic_to_sae_test_pcc"].median()) if len(selected) else "",
        }
        for column in ["motif_k3_corr", "motif_k4_corr", "motif_k5_corr", "physicochemical_corr"]:
            record[f"median_{column}"] = (
                fmt(selected[f"{column}_numeric"].median()) if len(selected) else "")
        records.append(record)

    table = pd.DataFrame(records)
    table.to_csv(output_file, index=False)
    return table


def write_mic_correlated_feature_list(frame, thresholds, phys_max, output_file, signed):
    """Every feature that clears the lowest positive cutoff, with the band it falls in."""
    positive = sorted(t for t in thresholds if t > 0) or sorted(thresholds)
    selected = frame[frame["mic_pcc_for_threshold"] > positive[0]].copy()
    if selected.empty:
        pd.DataFrame(columns=["feature_id"]).to_csv(output_file, index=False)
        return selected

    def band(value):
        passed = [t for t in positive if value > t]
        return f">{max(passed):.2f}" if passed else ""

    selected["mic_pcc_band"] = selected["mic_pcc_for_threshold"].map(band)
    selected["mic_pcc_basis"] = "signed" if signed else "absolute"
    selected["physicochemical_max_weight_descriptor"] = selected["feature_id"].map(
        lambda fid: phys_max.get(fid, ("", float("nan")))[0])
    selected["physicochemical_max_weight"] = selected["feature_id"].map(
        lambda fid: fmt(phys_max.get(fid, ("", float("nan")))[1]))
    columns = ["feature_id", "mic_to_sae_test_pcc", "mic_pcc_band", "mic_pcc_basis",
               "ensemble_corr", "motif_k3_corr", "motif_k4_corr", "motif_k5_corr",
               "physicochemical_corr", "physicochemical_max_weight_descriptor",
               "physicochemical_max_weight"]
    selected = selected.sort_values("mic_pcc_for_threshold", ascending=False)
    selected[columns].to_csv(output_file, index=False)
    return selected


def plot_histogram(values, output_file):
    values = np.array([value for value in values if not pd.isna(value)], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=35, color="#2f6f8f", edgecolor="white")
    ax.axvline(values.mean(), color="#c0392b", linewidth=2, label=f"mean = {values.mean():.3f}")
    ax.axvline(np.median(values), color="#2c3e50", linewidth=2, label=f"median = {np.median(values):.3f}")
    ax.set_title("Raw-score Pearson correlation distribution")
    ax.set_xlabel("Pearson correlation")
    ax.set_ylabel("Feature count")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_file, dpi=180)
    plt.close(fig)


def plot_active_interpretable_features(rows_df, feature_points, trainval_stats, output_dir, min_active_percent, top_n):
    plot_dir = output_dir / "important_active_interpretable_feature_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    rows = rows_df.copy()
    rows["ensemble_corr_numeric"] = pd.to_numeric(rows["ensemble_corr"], errors="coerce")
    rows["trainval_active_percentage"] = rows["feature_id"].map(trainval_stats["active_percentage"])
    selected = (
        rows[rows["trainval_active_percentage"] > min_active_percent]
        .sort_values("ensemble_corr_numeric", ascending=False)
        .head(top_n)
    )
    if selected.empty:
        return

    summary_records = []
    point_records = []
    for _, row in selected.iterrows():
        feature_id = row["feature_id"]
        actual, predicted = feature_points[feature_id]
        test_active = np.mean(np.asarray(actual) > 0) * 100
        summary_records.append({
            "feature_id": feature_id,
            "ensemble_corr": row["ensemble_corr"],
            "motif_k3_corr": row["motif_k3_corr"],
            "motif_k4_corr": row["motif_k4_corr"],
            "motif_k5_corr": row["motif_k5_corr"],
            "physicochemical_corr": row["physicochemical_corr"],
            "trainval_active_percentage": f"{row['trainval_active_percentage']:.2f}%",
            "test_active_percentage": f"{test_active:.2f}%",
        })
        for actual_value, predicted_value in zip(actual, predicted):
            point_records.append({
                "feature_id": feature_id,
                "actual_activation": actual_value,
                "predicted_activation_score": predicted_value,
            })

    pd.DataFrame(summary_records).to_csv(plot_dir / "selected_active_interpretable_features.csv", index=False)
    pd.DataFrame(point_records).to_csv(plot_dir / "selected_active_interpretable_feature_points.csv", index=False)

    ncols = 2
    nrows = math.ceil(len(selected) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.5 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax, (_, row) in zip(axes, selected.iterrows()):
        feature_id = row["feature_id"]
        actual, predicted = feature_points[feature_id]
        corr = pearson(predicted, actual)
        test_active = np.mean(np.asarray(actual) > 0) * 100

        ax.scatter(actual, predicted, s=18, alpha=0.65, color="#2f6f8f")
        if len(actual) >= 2 and np.std(actual) > 0:
            line = LinearRegression()
            line.fit(np.asarray(actual).reshape(-1, 1), np.asarray(predicted))
            x_line = np.linspace(min(actual), max(actual), 100)
            y_line = line.predict(x_line.reshape(-1, 1))
            ax.plot(x_line, y_line, color="#b33a3a", linewidth=2)

        ax.set_title(
            f"Feature {feature_id} | r={corr:.3f} | "
            f"train active={row['trainval_active_percentage']:.2f}% | test active={test_active:.2f}%"
        )
        ax.set_xlabel("Actual SAE activation")
        ax.set_ylabel("Predicted SAE activation score")

    for ax in axes[len(selected):]:
        ax.axis("off")

    fig.suptitle("Active and interpretable SAE features, no rank mapping", y=1.01)
    fig.tight_layout()
    fig.savefig(plot_dir / "active_interpretable_features_predicted_vs_actual_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_val_df = load_activation_file(args.train_val_file, has_activation=True)
    test_sequence_df = load_activation_file(args.test_sequence_file, has_activation=False)
    test_label_df = load_activation_file(args.test_label_file, has_activation=True)
    feature_ids = check_feature_sets(train_val_df, test_sequence_df, test_label_df)

    train_groups = {feature_id: group for feature_id, group in train_val_df.groupby("feature_id")}
    test_sequence_groups = {feature_id: group for feature_id, group in test_sequence_df.groupby("feature_id")}
    test_label_groups = {feature_id: group for feature_id, group in test_label_df.groupby("feature_id")}

    all_actual = []
    all_ensemble = []
    all_k3 = []
    all_k4 = []
    all_k5 = []
    all_phys = []
    per_ensemble = []
    per_k3 = []
    per_k4 = []
    per_k5 = []
    per_phys = []
    correlation_rows = []
    explanation_rows = []
    weight_rows = []
    feature_points = {}
    phys_max = {}

    for n, feature_id in enumerate(feature_ids, start=1):
        train_feature = train_groups[feature_id]
        test_sequences = test_sequence_groups[feature_id]
        test_labels = test_label_groups[feature_id]
        actual = test_labels["activation_level"].to_numpy(dtype=float)

        motif_models = {
            k: train_motif_model(train_feature, k, args.min_count)
            for k in [3, 4, 5]
        }
        k3 = score_motif_model(test_sequences["sequence"], motif_models[3])
        k4 = score_motif_model(test_sequences["sequence"], motif_models[4])
        k5 = score_motif_model(test_sequences["sequence"], motif_models[5])
        phys_model, phys_names = fit_physicochemical_model(train_feature, args.ridge_alpha)
        phys = phys_model.predict(sequence_feature_matrix(test_sequences["sequence"]))
        phys_weights = physicochemical_weights(phys_model, phys_names)
        max_descriptor, max_weight = max_physicochemical_weight(phys_weights)
        phys_max[feature_id] = (max_descriptor, max_weight)
        if args.print_phys_weights:
            print_physicochemical_weights(feature_id, phys_weights, args.phys_top_n)
        ensemble = np.mean(np.vstack([k3, k4, k5, phys]), axis=0)

        c_ensemble = pearson(ensemble, actual)
        c_k3 = pearson(k3, actual)
        c_k4 = pearson(k4, actual)
        c_k5 = pearson(k5, actual)
        c_phys = pearson(phys, actual)

        per_ensemble.append(c_ensemble)
        per_k3.append(c_k3)
        per_k4.append(c_k4)
        per_k5.append(c_k5)
        per_phys.append(c_phys)

        all_actual.extend(actual)
        all_ensemble.extend(ensemble)
        all_k3.extend(k3)
        all_k4.extend(k4)
        all_k5.extend(k5)
        all_phys.extend(phys)
        feature_points[feature_id] = (actual, ensemble)

        row = {
            "feature_id": feature_id,
            "ensemble_corr": fmt(c_ensemble),
            "motif_k3_corr": fmt(c_k3),
            "motif_k4_corr": fmt(c_k4),
            "motif_k5_corr": fmt(c_k5),
            "physicochemical_corr": fmt(c_phys),
        }
        correlation_rows.append(row)
        explanation_rows.append({
            **row,
            "k3_high_motifs": motif_text(motif_models[3], high=True),
            "k3_low_motifs": motif_text(motif_models[3], high=False),
            "k4_high_motifs": motif_text(motif_models[4], high=True),
            "k4_low_motifs": motif_text(motif_models[4], high=False),
            "k5_high_motifs": motif_text(motif_models[5], high=True),
            "k5_low_motifs": motif_text(motif_models[5], high=False),
            # The descriptor Ridge speaks for itself: standardised coefficients,
            # largest |weight| first, replace the old top-vs-bottom-quintile
            # contrast text -- same question, but measured rather than described.
            "physicochemical_top_weights": physicochemical_weight_text(
                phys_weights, args.phys_top_n),
            "physicochemical_max_weight_descriptor": max_descriptor,
            "physicochemical_max_weight": fmt(max_weight),
            "physicochemical_max_abs_weight": fmt(abs(max_weight)),
        })
        for name, weight in phys_weights:
            weight_rows.append({"feature_id": feature_id, "descriptor": name,
                                "standardised_weight": weight})

        if n % 50 == 0:
            print(f"processed {n} features", flush=True)

    rows_df = pd.DataFrame(correlation_rows)
    rows_df["ensemble_corr_numeric"] = pd.to_numeric(rows_df["ensemble_corr"], errors="coerce")
    rows_df = rows_df.sort_values("ensemble_corr_numeric", ascending=False).drop(columns=["ensemble_corr_numeric"])
    rows_df.insert(0, "rank", range(1, len(rows_df) + 1))
    rows_df.to_csv(args.output_dir / "minimal_feature_correlations.csv", index=False)

    trainval_stats = activity_stats(train_val_df)
    test_stats = activity_stats(test_label_df)

    trainval_activity = trainval_stats.add_prefix("trainval_").reset_index()
    test_activity = test_stats.add_prefix("test_").reset_index()
    rows_df.merge(trainval_activity, on="feature_id").to_csv(
        args.output_dir / "minimal_feature_correlations_with_components_and_trainval_activity.csv",
        index=False,
    )
    rows_df.merge(test_activity, on="feature_id").to_csv(
        args.output_dir / "minimal_feature_correlations_with_components_and_test_activity.csv",
        index=False,
    )

    model_summary = pd.DataFrame([
        summarize_model("ensemble", per_ensemble, all_ensemble, all_actual),
        summarize_model("motif_k3", per_k3, all_k3, all_actual),
        summarize_model("motif_k4", per_k4, all_k4, all_actual),
        summarize_model("motif_k5", per_k5, all_k5, all_actual),
        summarize_model("physicochemical", per_phys, all_phys, all_actual),
    ])
    model_summary.to_csv(args.output_dir / "model_correlation_summary.csv", index=False)

    run_summary = []
    for _, row in model_summary.iterrows():
        run_summary.append({"metric": f"{row['model']}_overall_pearson", "value": row["overall_pearson"]})
        run_summary.append({"metric": f"{row['model']}_median_feature_pearson", "value": row["median_feature_pearson"]})
    pd.DataFrame(run_summary).to_csv(args.output_dir / "run_summary.csv", index=False)

    if args.skip_mic_to_sae or args.mic_file is None:
        mic_to_sae_pcc = {}
    else:
        mic_to_sae_pcc = compute_mic_to_sae_pcc(args.mic_file, train_val_df, test_label_df)

    explanation_df = pd.DataFrame(explanation_rows)
    explanation_df["ensemble_corr_numeric"] = pd.to_numeric(explanation_df["ensemble_corr"], errors="coerce")
    explanation_df = explanation_df.sort_values("ensemble_corr_numeric", ascending=False).drop(columns=["ensemble_corr_numeric"])
    explanation_df.insert(0, "rank", range(1, len(explanation_df) + 1))
    explanation_df["trainval_active_percentage"] = explanation_df["feature_id"].map(trainval_stats["active_percentage"]).map(lambda x: f"{x:.2f}%")
    explanation_df["test_active_percentage"] = explanation_df["feature_id"].map(test_stats["active_percentage"]).map(lambda x: f"{x:.2f}%")
    explanation_df["mic_to_sae_test_pcc"] = explanation_df["feature_id"].map(mic_to_sae_pcc).fillna("")
    explanation_df.to_csv(args.output_dir / "sae_feature_explanations_with_components_and_trainval_activity.csv", index=False)

    # Full descriptor weight matrix, one row per (feature, descriptor).
    weights_df = pd.DataFrame(weight_rows)
    weights_df.to_csv(
        args.output_dir / "physicochemical_feature_weights.csv", index=False)

    # Which descriptors dominate, across every feature.
    max_weight_df = pd.DataFrame([
        {"feature_id": feature_id, "descriptor": descriptor,
         "standardised_weight": weight, "abs_standardised_weight": abs(weight)}
        for feature_id, (descriptor, weight) in phys_max.items()
    ]).sort_values("abs_standardised_weight", ascending=False)
    max_weight_df.to_csv(
        args.output_dir / "physicochemical_max_weight_per_feature.csv", index=False)

    print("\n=== physicochemical linear-regression weights ===", flush=True)
    print("standardised Ridge coefficients: change in activation per 1 SD of the descriptor",
          flush=True)
    if not max_weight_df.empty:
        print(f"features with weights: {len(max_weight_df)}", flush=True)
        print("\nlargest absolute weight per feature, top 15:", flush=True)
        for _, row in max_weight_df.head(15).iterrows():
            print(f"  feature {row['feature_id']}: {row['descriptor']} "
                  f"({row['standardised_weight']:+.4f})", flush=True)
        strongest = max_weight_df.iloc[0]
        print(f"\nmaximum weight overall: {strongest['descriptor']} "
              f"({strongest['standardised_weight']:+.4f}) on feature {strongest['feature_id']}",
              flush=True)
        print("\ndescriptors most often the maximum weight:", flush=True)
        for descriptor, count in max_weight_df["descriptor"].value_counts().head(10).items():
            print(f"  {descriptor}: {count} features", flush=True)
        print("\nthese are the physicochemical_max_weight_descriptor / physicochemical_max_weight "
              "columns of sae_feature_explanations_with_components_and_trainval_activity.csv",
              flush=True)

    low_thresholds = [i / 10 for i in range(0, 51, 5)]
    wide_thresholds = list(range(5, 100, 5))
    write_threshold_table(rows_df, trainval_stats, "trainval", low_thresholds, args.output_dir / "median_correlation_by_trainval_active_threshold_0_to_5_percent.csv", feature_points)
    write_threshold_table(rows_df, trainval_stats, "trainval", wide_thresholds, args.output_dir / "median_correlation_by_trainval_active_threshold.csv", feature_points)
    write_threshold_table(rows_df, test_stats, "test", low_thresholds, args.output_dir / "median_correlation_by_test_active_threshold_0_to_5_percent.csv", feature_points)
    write_threshold_table(rows_df, test_stats, "test", wide_thresholds, args.output_dir / "median_correlation_by_test_active_threshold.csv", feature_points)

    # Actual-vs-predicted correlation medians over features that track MIC.
    if mic_to_sae_pcc:
        mic_frame = mic_pcc_frame(rows_df, mic_to_sae_pcc, args.mic_pcc_signed)
        mic_table = write_mic_pcc_threshold_table(
            mic_frame,
            sorted(args.mic_pcc_thresholds),
            args.output_dir / "median_correlation_by_mic_pcc_threshold.csv",
            feature_points,
            args.mic_pcc_signed,
        )
        write_mic_correlated_feature_list(
            mic_frame,
            args.mic_pcc_thresholds,
            phys_max,
            args.output_dir / "mic_correlated_features.csv",
            args.mic_pcc_signed,
        )
        basis = "signed" if args.mic_pcc_signed else "absolute"
        print(f"\n=== median actual-vs-predicted correlation by {basis} MIC-to-SAE PCC ===",
              flush=True)
        print(mic_table.to_string(index=False), flush=True)
    else:
        print("\nno MIC file supplied, skipping the MIC PCC threshold table", flush=True)

    plot_histogram(per_ensemble, args.output_dir / "minimal_feature_correlation_histogram.png")
    plot_active_interpretable_features(
        rows_df,
        feature_points,
        trainval_stats,
        args.output_dir,
        args.plot_active_threshold,
        args.plot_top_n,
    )

    print(f"wrote outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
