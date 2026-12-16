#!/usr/bin/env python3
"""Collate a trained SAE sweep into one table of per-config metrics.

Reads every hp_sweep/<stage>/<tag>/metrics.json, flattens the 25 numbers the
downstream selection reads, marks the (L0, explained-variance) Pareto front,
and writes a CSV plus a markdown view of it.

Collation ONLY -- this script picks nothing and installs nothing. It used to
carry the stage-1/2 rule (max val ridge-probe R2 subject to val EV >= 0.99)
and an --install-winner flag, both retired because neither term discriminates
on this grid: probe val R2 spans 0.5944-0.6241 across all 144 stage-3 configs
(REPRODUCE_STAGE3.md section 6) and val EV is >= 0.9928 everywhere, so the
EV floor excludes nothing (README.md section 2). Selection now happens
downstream on stage-4 surrogate fidelity, in stage3_score_report.py and
select_stage3_winner.py, and installing is select_stage3_winner.py's job
(it archives the outgoing SAE first; hp_report.py's copytree did not). The
retired rule lives on in archive_superseded_code/sae_selection.py for the
stage-1/2 record.

The CSV this writes is the input to make_surrogate_grid.py, and the source of
every d_sae / val_l0 / dead_frac / n_alive / n_mic_pcc_gt_030 / val_mse number
quoted by stage3_surrogate_report.py and stage3_score_report.py.

    python3 hp_report.py --stages stage3 --out-prefix hp_sweep/hp_sweep_results_stage3
"""

import argparse
import csv
import json
import os
import sys

BASELINE_NOTE = (
    "censored_sae reference (ESM++ 600M source, d_sae 18432): L0 78.8, "
    "16441/18432 features dead (89.2%)"
)


def load(hp_dir, stages):
    rows = []
    for stage in stages:
        stage_dir = os.path.join(hp_dir, stage)
        if not os.path.isdir(stage_dir):
            continue
        for tag in sorted(os.listdir(stage_dir)):
            path = os.path.join(stage_dir, tag, "metrics.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                m = json.load(f)
            m["_stage"] = stage
            rows.append(m)
    return rows


def pareto_front(rows):
    """Cells not dominated on (lower L0, higher val explained variance).

    The standard SAE quality plot: any cell with both a sparser code and a
    better reconstruction than another dominates it.
    """
    front = []
    for a in rows:
        dominated = any(
            b is not a
            and b["val"]["l0"] <= a["val"]["l0"]
            and b["val"]["explained_variance"] >= a["val"]["explained_variance"]
            and (b["val"]["l0"] < a["val"]["l0"]
                 or b["val"]["explained_variance"] > a["val"]["explained_variance"])
            for b in rows
        )
        if not dominated:
            front.append(a)
    return {r["tag"] for r in front}


def flat(m, front):
    c = m["config"]
    d = m["dictionary"]
    n_mic = m["mic_features"]["n_mic_pcc_gt_030"]
    return {
        "stage": m["_stage"],
        "tag": m["tag"],
        "expansion_factor": c["expansion_factor"],
        "d_sae": d["d_sae"],
        "l0_coefficient": c["l0_coefficient"],
        "lr": c["lr"],
        "bandwidth": c["jumprelu_bandwidth"],
        "init_threshold": c["jumprelu_init_threshold"],
        "val_explained_variance": round(m["val"]["explained_variance"], 6),
        "val_l0": round(m["val"]["l0"], 2),
        "val_mse": m["val"]["mse"],
        "test_explained_variance": round(m["test"]["explained_variance"], 6),
        "test_l0": round(m["test"]["l0"], 2),
        "dead_frac": round(d["dead_frac"], 4),
        "n_alive": d["n_alive"],
        "n_active_ge_1pct": d["n_active_ge_1pct"],
        "probe_val_r2": round(m["probe"]["val_r2"], 4),
        "probe_test_r2": round(m["probe"]["test_r2"], 4),
        "n_mic_pcc_gt_030": n_mic,
        # Two denominators, because they answer different questions and the
        # first one flatters configs that kill most of their dictionary.
        #   of_dsae   what fraction of the dictionary you PAID for is
        #             MIC-correlated -- comparable across expansion factors.
        #   of_alive  what fraction of the features that fire at all are
        #             MIC-correlated -- the hit rate among usable features.
        # Dead features never enter the numerator: they have zero variance, so
        # mic_correlated_feature_count's nan_to_num sends their r to 0.0.
        "frac_mic_pcc_gt_030_of_dsae": round(n_mic / d["d_sae"], 5),
        "frac_mic_pcc_gt_030_of_alive": (
            round(n_mic / d["n_alive"], 5) if d["n_alive"] else 0.0),
        "n_mic_pcc_gt_020": m["mic_features"]["n_mic_pcc_gt_020"],
        "max_abs_mic_pcc": round(m["mic_features"]["max_abs_mic_pcc"], 4),
        "pareto_l0_ev": m["tag"] in front,
        "train_seconds": round(m.get("train_seconds", 0), 1),
    }


COLUMNS = [
    ("tag", "config", "{}"),
    ("d_sae", "d_sae", "{}"),
    ("l0_coefficient", "l0 coef", "{:g}"),
    ("lr", "lr", "{:g}"),
    ("val_l0", "val L0", "{:.1f}"),
    ("val_explained_variance", "val EV", "{:.4f}"),
    ("dead_frac", "dead", "{:.1%}"),
    ("n_alive", "alive", "{}"),
    ("probe_val_r2", "probe val R2", "{:.4f}"),
    ("probe_test_r2", "probe test R2", "{:.4f}"),
    ("n_mic_pcc_gt_030", "|MIC r|>0.3", "{}"),
    ("frac_mic_pcc_gt_030_of_dsae", "of d_sae", "{:.2%}"),
    ("frac_mic_pcc_gt_030_of_alive", "of alive", "{:.1%}"),
    ("pareto_l0_ev", "pareto", "{}"),
]


def markdown(rows):
    out = ["| " + " | ".join(h for _, h, _ in COLUMNS) + " |",
           "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for r in rows:
        cells = []
        for key, _, fmt in COLUMNS:
            v = r[key]
            cells.append("yes" if v is True else "" if v is False else fmt.format(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hp-dir", default=os.environ.get("HP_DIR", "hp_sweep"))
    ap.add_argument("--stages", nargs="+", default=["stage1", "stage2"])
    ap.add_argument("--out-prefix", default="")
    args = ap.parse_args()

    rows = load(args.hp_dir, args.stages)
    if not rows:
        sys.exit(f"hp_report.py: no metrics.json under {args.hp_dir}")

    front = pareto_front(rows)
    # Row order is presentation only -- nothing downstream reads it, and
    # make_surrogate_grid.py re-sorts by alive count. Descending probe_val_r2
    # is kept so the file diffs against the 2026-08-16 table it replaces; the
    # top row is NOT a winner (see the module docstring).
    flat_rows = sorted((flat(m, front) for m in rows),
                       key=lambda r: -r["probe_val_r2"])

    prefix = args.out_prefix or os.path.join(args.hp_dir, "hp_sweep_results")
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0]))
        w.writeheader()
        w.writerows(flat_rows)

    md = markdown(flat_rows)
    with open(prefix + ".md", "w") as f:
        f.write(f"# SAE hyperparameter sweep -- esmc_biohub_300m "
                f"(mlm0.1 / t1.0 / lr1e-4)\n\n"
                f"{len(rows)} configs, collated from metrics.json. No selection "
                f"is made here: rows are sorted by val ridge-probe R2 for "
                f"readability only, and that metric does not discriminate "
                f"across this grid. The config the biology chain runs on is "
                f"chosen downstream on stage-4 surrogate fidelity "
                f"(stage3_score_report.py, select_stage3_winner.py).\n\n"
                f"{BASELINE_NOTE}\n\n")
        f.write(md + "\n")

    print(md)
    print()
    print(f"[report] {len(rows)} configs, {len(front)} on the L0/EV Pareto front")
    print(f"[report] wrote {prefix}.csv ({len(flat_rows[0])} columns) "
          f"and {prefix}.md")
    print("[report] no winner selected here -- see stage3_score_report.py "
          "and select_stage3_winner.py")


if __name__ == "__main__":
    main()
