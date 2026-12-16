#!/usr/bin/env python3
"""Score the stage-3 grid on the four quantities Kinjal specified.

  1. reconstruction quality   val_explained_variance, and val_mse alongside it.
     EV is near-saturated across this grid (0.9928 - 0.9995, a span of 0.0067),
     so it barely discriminates on a raw scale -- the same failure mode that
     disqualified probe_val_r2 as the intrinsic rule. val_mse spans 14x over
     the same configs and is the honest way to read the same quantity, so the
     ranking uses -log10(val_mse) rather than EV.

  2. fraction of features with |MIC PCC| > 0.30, out of total features.
     Three denominators are reported because "total features" is ambiguous and
     the choice moves the ranking:

       frac_of_dsae     numerator from training (metrics.json), over d_sae.
                        The literal reading. It penalises big dictionaries for
                        their dead fraction, which is the point: a dictionary
                        you paid for and then killed is not free. This is the
                        --frac-denom DEFAULT and the one the published
                        selection used (README.md section 2).
       frac_of_alive    same numerator, over n_alive. Dead units are a
                        training artefact, not features, so this reads as a
                        hit rate among usable features.
       frac_of_defined  numerator AND denominator from the stage-4 surrogate
                        run: features in the >0.30 band over features that
                        actually received a surrogate. This is the only one
                        computed on the same population as quantities 3 and 4.

     The two numerators differ (e.g. 383 vs 281 for the installed config):
     training counts every alive feature, stage 4 counts only features that got
     a surrogate fitted. Neither is wrong; they answer different questions.

  3. median |MIC r| among features with |MIC PCC| > 0.30
     median_mic_to_sae_pcc in the >0.30 band.

  4. median explainability among features with |MIC PCC| > 0.30
     median_ensemble_correlation in the >0.30 band -- the surrogate model score.

Nothing here recomputes a correlation; every number is lifted unchanged from
hp_sweep_results_stage3.csv and the per-config stage-4 tables.

Ranking: the four criteria carry no stated weights, so the composite is the
mean of per-criterion percentile ranks (scale-free, no arbitrary weighting).
It is a default for inspection, not a verdict -- --sort ranks on any single
column instead.

    python3 stage3_score_report.py
    python3 stage3_score_report.py --frac-denom defined --sort median_ens_gated
"""

import argparse
import csv
import math
import os
import sys

SENTINEL = "median_correlation_by_mic_pcc_threshold.csv"


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def pct_rank(values):
    """Percentile rank, 0..1, ties share the mean rank. None sorts to the bottom."""
    idx = [i for i, v in enumerate(values) if v is not None]
    order = sorted(idx, key=lambda i: values[i])
    out = [0.0] * len(values)
    n = len(order)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        share = (i + j) / 2.0 / (n - 1) if n > 1 else 1.0
        for k in range(i, j + 1):
            out[order[k]] = share
        i = j + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stage3_surrogate")
    ap.add_argument("--sweep", default="hp_sweep/hp_sweep_results_stage3.csv")
    ap.add_argument("--out", default="stage3_surrogate/score_report")
    ap.add_argument("--frac-denom", default="dsae",
                    choices=("alive", "dsae", "defined"),
                    help="which fraction column feeds the composite")
    ap.add_argument("--sort", default="composite",
                    help="column to sort descending by")
    ap.add_argument("--top", type=int, default=0,
                    help="write only the top N rows to the markdown table")
    args = ap.parse_args()

    sweep = {r["tag"]: r for r in read_csv(args.sweep)}
    if not sweep:
        sys.exit(f"stage3_score_report: no sweep table at {args.sweep}")

    rows, pending = [], []
    for tag in sorted(sweep):
        interp = os.path.join(args.root, tag, "interp")
        if not os.path.exists(os.path.join(interp, SENTINEL)):
            pending.append(tag)
            continue

        ens = next((r for r in read_csv(os.path.join(interp,
                    "model_correlation_summary.csv")) if r["model"] == "ensemble"), {})
        bands = {r["abs_mic_pcc_threshold"]: r
                 for r in read_csv(os.path.join(interp, SENTINEL))}
        allb, gate = bands.get(">0.00", {}), bands.get(">0.30", {})
        s = sweep[tag]

        d_sae = int(s["d_sae"])
        n_alive = int(s["n_alive"])
        n_mic_train = int(float(s["n_mic_pcc_gt_030"]))
        defined = int(ens["defined_features"]) if ens.get("defined_features") else None
        n_mic_surr = int(float(gate["feature_count"])) if gate.get("feature_count") else 0
        val_mse = float(s["val_mse"])

        rows.append({
            "config": tag,
            "d_sae": d_sae,
            "val_l0": round(float(s["val_l0"]), 1),
            "dead_pct": round(float(s["dead_frac"]) * 100, 1),
            "n_alive": n_alive,
            "defined": defined,
            # 1. reconstruction quality
            "val_ev": round(float(s["val_explained_variance"]), 6),
            "val_mse": val_mse,
            "recon_score": round(-math.log10(val_mse), 4) if val_mse > 0 else None,
            # 2. fraction over MIC gate, three denominators
            "n_mic_gt_030_train": n_mic_train,
            "n_mic_gt_030_surr": n_mic_surr,
            "frac_of_dsae": round(n_mic_train / d_sae, 5) if d_sae else None,
            "frac_of_alive": round(n_mic_train / n_alive, 5) if n_alive else None,
            "frac_of_defined": round(n_mic_surr / defined, 5) if defined else None,
            # 3. median |MIC r| among gated features
            "median_mic_gated": num(gate, "median_mic_to_sae_pcc"),
            # 4. median explainability among gated features
            "median_ens_gated": num(gate, "median_ensemble_correlation"),
        })

    if not rows:
        sys.exit(f"stage3_score_report: no completed configs under {args.root}"
                 f" ({len(pending)} pending)")

    frac_col = {"alive": "frac_of_alive", "dsae": "frac_of_dsae",
                "defined": "frac_of_defined"}[args.frac_denom]
    criteria = ["recon_score", frac_col, "median_mic_gated", "median_ens_gated"]
    ranks = {c: pct_rank([r[c] for r in rows]) for c in criteria}
    for i, r in enumerate(rows):
        for c in criteria:
            r[f"pr_{c}"] = round(ranks[c][i], 4)
        r["composite"] = round(sum(ranks[c][i] for c in criteria) / len(criteria), 4)

    rows.sort(key=lambda r: -(r[args.sort] if r.get(args.sort) is not None else -9))

    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = [
        ("config", "config", "{}"),
        ("val_l0", "L0", "{:.1f}"),
        ("dead_pct", "dead", "{:.1f}%"),
        ("n_alive", "alive", "{}"),
        ("val_ev", "val EV", "{:.5f}"),
        ("val_mse", "val MSE", "{:.2e}"),
        ("n_mic_gt_030_train", "n>0.30", "{}"),
        ("frac_of_dsae", "frac/d_sae", "{:.4f}"),
        ("frac_of_alive", "frac/alive", "{:.4f}"),
        ("frac_of_defined", "frac/defined", "{:.4f}"),
        ("median_mic_gated", "med |MIC r| >0.30", "{:.4f}"),
        ("median_ens_gated", "med explain >0.30", "{:.4f}"),
        ("composite", "composite", "{:.4f}"),
    ]
    shown = rows[:args.top] if args.top else rows
    out = ["| " + " | ".join(h for _, h, _ in cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for r in shown:
        out.append("| " + " | ".join(
            "--" if r.get(k) is None else f.format(r[k]) for k, _, f in cols) + " |")
    text = "\n".join(out)

    with open(args.out + ".md", "w") as f:
        f.write("# Stage-3 grid scored on reconstruction + MIC-gated fidelity\n\n"
                f"{len(rows)} of {len(sweep)} configs"
                + (f" ({len(pending)} pending)" if pending else "") + ". "
                f"Sorted by **{args.sort}**; composite = mean percentile rank over "
                f"reconstruction (-log10 val MSE), {frac_col}, median |MIC r| >0.30, "
                "and median explainability >0.30.\n\n"
                "`n>0.30` and the `/d_sae` `/alive` fractions use the training-side "
                "count over all alive features; `frac/defined` uses the stage-4 count "
                "over features that received a surrogate -- the same population the "
                "two medians are taken over.\n\n" + text + "\n")

    print(text)
    print()
    for c in criteria + ["composite"]:
        best = max(rows, key=lambda r: (r[c] if r.get(c) is not None else -9))
        print(f"[score] best {c:22s} {best['config']:<44} {best[c]}")
    print(f"[score] wrote {args.out}.csv and {args.out}.md")


if __name__ == "__main__":
    main()
