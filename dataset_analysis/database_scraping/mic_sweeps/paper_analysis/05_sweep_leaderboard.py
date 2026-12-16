#!/usr/bin/env python3
"""Compile the RnC hyperparameter sweep and report the winning configuration.

There was no aggregation step for the mic_sweeps arms -- `hp_search/aggregate.py`
exists but is hardcoded to `hp_search/runs/*` and writes only into `hp_search/`,
so it covers the earlier sweep on the original dataset, not these. This script
covers censored/ and uncensored/ and reports selection under both rules:

  val_sel_R2     test metrics at the epoch with the best VALIDATION loss.
                 The clean rule -- partition 3 is not consulted to choose.
  best_test_R2   the best test R2 over all probe epochs. This peeks at
                 partition 3 and is reported only for comparison.

Whenever the two rules disagree, that gap is the size of the test-selection
bias, and the val-selected number is the one to publish.

IMPORTANT -- the saved weights are test-selected regardless of what this script
ranks by. `CLTrainer.run_domain_evaluation` writes `best_checkpoint/` whenever
the *test* R2 improves (trainers_rank_n_contrast.py:273-282), so
`best_checkpoint/` is always the best-test-R2 epoch, not the val-selected one.
Downstream work built on that directory inherits the bias; `best_metrics.json`
records which epoch it actually is.

Usage:  python3 05_sweep_leaderboard.py [--arms censored uncensored]
"""

import argparse
import glob
import json
import os
from pathlib import Path

import pandas as pd

SWEEP_ROOT = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
              "dataset_analysis/database_scraping/mic_sweeps")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["censored", "uncensored"])
    p.add_argument("--sweep-root", default=SWEEP_ROOT)
    return p.parse_args()


def load_runs(arm_dir):
    rows = []
    for path in sorted(glob.glob(f"{arm_dir}/runs/*/results.json")):
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [skip] {path}: {e}")
            continue

        config = data.get("config", {})
        val_selected = data.get("selected_by_val", {})
        best_test = data.get("best_by_test_r2", {})
        run = os.path.basename(os.path.dirname(path))

        checkpoint_epoch = None
        metrics_path = Path(arm_dir) / "runs" / run / "best_checkpoint" / "best_metrics.json"
        if metrics_path.exists():
            checkpoint_epoch = json.loads(metrics_path.read_text()).get("epoch")

        rows.append({
            "run": run,
            "mlm_weight": config.get("mlm_weight"),
            "rnc_temperature": config.get("rnc_temperature"),
            "learning_rate": config.get("learning_rate"),
            "batch_size": config.get("per_device_train_batch_size"),
            "val_sel_R2": val_selected.get("R2"),
            "val_sel_PCC": val_selected.get("PCC"),
            "val_sel_RMSE": val_selected.get("RMSE"),
            "val_sel_epoch": val_selected.get("epoch"),
            "best_test_R2": best_test.get("R2"),
            "best_test_PCC": best_test.get("PCC"),
            "best_test_epoch": best_test.get("epoch"),
            "saved_checkpoint_epoch": checkpoint_epoch,
            "n_probe_epochs": len(data.get("history", [])),
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args()

    for arm in args.arms:
        arm_dir = f"{args.sweep_root}/{arm}"
        runs = load_runs(arm_dir)
        if runs.empty:
            print(f"{arm}: no results.json found under {arm_dir}/runs/")
            continue
        runs = runs.dropna(subset=["val_sel_R2", "best_test_R2"])

        by_val = runs.sort_values("val_sel_R2", ascending=False).reset_index(drop=True)
        by_test = runs.sort_values("best_test_R2", ascending=False).reset_index(drop=True)
        clean, peeked = by_val.iloc[0], by_test.iloc[0]

        out = Path(arm_dir)
        by_val.to_csv(out / "leaderboard.csv", index=False)
        selection = {
            "ranked_by_val_sel_R2": clean.to_dict(),
            "ranked_by_best_test_R2": peeked.to_dict(),
            "rules_agree": bool(clean.run == peeked.run),
        }
        with open(out / "best_config.json", "w") as f:
            json.dump(selection, f, indent=2, default=str)

        print("=" * 92)
        print(f"{arm}: {len(runs)} completed runs")
        print("=" * 92)
        print(f"\n  winner by val-selected R2 (CLEAN) : {clean.run:24s} "
              f"valR2={clean.val_sel_R2:.4f} (ep {clean.val_sel_epoch})  "
              f"testR2={clean.best_test_R2:.4f}")
        print(f"  winner by best test R2 (PEEKED)   : {peeked.run:24s} "
              f"valR2={peeked.val_sel_R2:.4f} (ep {peeked.val_sel_epoch})  "
              f"testR2={peeked.best_test_R2:.4f} (ep {peeked.best_test_epoch})")

        if clean.run == peeked.run:
            print("\n  -> both rules select the same config; the choice is robust.")
        else:
            print(f"\n  -> RULES DISAGREE. Test-selection bias in config choice: "
                  f"{peeked.best_test_R2 - clean.best_test_R2:+.4f} R2. "
                  f"Publish the val-selected config.")

        row = clean
        if row.saved_checkpoint_epoch is not None and \
                row.saved_checkpoint_epoch != row.val_sel_epoch:
            print(f"  -> checkpoint caveat: best_checkpoint/ for {row.run} holds epoch "
                  f"{row.saved_checkpoint_epoch} (best TEST R2), not the val-selected "
                  f"epoch {row.val_sel_epoch}. Within-run test-selection bias: "
                  f"{row.best_test_R2 - row.val_sel_R2:+.4f} R2.")

        print(f"\n  top 5 by val-selected R2")
        print(by_val.head(5)[["run", "val_sel_R2", "val_sel_epoch",
                              "best_test_R2", "best_test_epoch"]].round(4).to_string(index=False))
        print(f"\n  wrote {out}/leaderboard.csv and {out}/best_config.json\n")


if __name__ == "__main__":
    main()
