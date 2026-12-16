#!/usr/bin/env python3
"""Write the SAE hyperparameter grid as a TSV the array job indexes into.

Two stages, because a full factorial over five knobs is 108+ cells for no
reason -- the last two barely interact with the first three.

STAGE 1 (36 cells): the three knobs that decide the sparsity/reconstruction
trade-off and the size of the dictionary.

    expansion_factor  8, 16, 32        d_sae 7680 / 15360 / 30720 at d_in 960
    l0_coefficient    1e-4 .. 8e-3     the sparsity penalty, 16x either side
    lr                1e-4, 3e-4, 1e-3

  The censored_sae run sits at (16, 5e-4, 3e-4) and left 89.2% of its
  dictionary dead, so the grid is centred on it and deliberately reaches to
  weaker penalties (1e-4) where more features should survive, and stronger
  ones (8e-3) where the code gets sparser.

STAGE 2 (8 cells): the JumpReLU shape knobs, swept around whatever stage 1
picked rather than around the origin, since their effect is conditional on the
penalty already being right.

    jumprelu_bandwidth        0.5, 1.0, 2.0, 4.0   (straight-through width)
    jumprelu_init_threshold   0.01, 0.05, 0.2      (where the gate starts)

  The stage-1 winner's own (bandwidth, threshold) pair is dropped from stage 2
  rather than retrained, so the two stages stay comparable and nothing is run
  twice.

    python3 make_hp_grid.py --stage 1
    python3 make_hp_grid.py --stage 2 --from-results hp_sweep/stage1
"""

import argparse
import csv
import json
import os
import sys

from sae_selection import selection_key

FIELDS = ["tag", "expansion_factor", "l0_coefficient", "lr",
          "jumprelu_bandwidth", "jumprelu_init_threshold"]

BASE = {"expansion_factor": 16, "l0_coefficient": 5e-4, "lr": 3e-4,
        "jumprelu_bandwidth": 2.0, "jumprelu_init_threshold": 0.05}

STAGE1 = {
    "expansion_factor": [8, 16, 32],
    "l0_coefficient": [1e-4, 5e-4, 2e-3, 8e-3],
    "lr": [1e-4, 3e-4, 1e-3],
}
STAGE2 = {
    "jumprelu_bandwidth": [0.5, 1.0, 2.0, 4.0],
    "jumprelu_init_threshold": [0.01, 0.05, 0.2],
}

# STAGE 3 -- the redesigned sweep. Full 3 x 4 x 4 x 3 factorial over the four
# knobs that survived the first two stages, with lr and step count FIXED.
#
# Why lr is fixed at 1e-4 and steps at 300000:
#   lr turned out to be entangled with how far training had progressed -- every
#   stage-1/2 cell ran 30000 steps, so a higher lr simply stopped further along
#   one trajectory. Holding lr at 1e-4 and extending training gave L0 1319 ->
#   442 -> 151 at 30k/90k/300k steps. But lr and steps are NOT interchangeable:
#   at comparable sparsity, lr 3e-4 x 30k leaves 67.5% of the dictionary dead
#   while lr 1e-4 x 300k leaves 1.0% dead. Long training at low lr reaches a
#   sparse code that keeps its dictionary; high lr reaches a sparse code by
#   killing it. So the grid fixes the good regime and varies the rest.
#
# Why bandwidth is still in, having looked like a no-op: its effect is
# CONDITIONAL on init_threshold, and averaging over thresholds hid it. At
# th=0.01/0.05 it moves L0 by 0.1-0.6%; at th=0.2 it moves L0 by 17.9% and the
# gated-feature count by 14.9%, monotonically. That is the (theta/bandwidth)
# prefactor in the threshold gradient becoming large enough to matter. The two
# must be crossed, not swept separately.
#
# Caveat to state with the results: L0 was still falling at 300000 steps
# (1319 -> 442 -> 151), so these are long-trained rather than converged.
STAGE3 = {
    "expansion_factor": [8, 16, 32],
    "l0_coefficient": [1e-4, 5e-4, 2e-3, 8e-3],
    "jumprelu_bandwidth": [0.5, 1.0, 2.0, 4.0],
    "jumprelu_init_threshold": [0.01, 0.05, 0.2],
}
STAGE3_LR = 1e-4


def fmt(x):
    """Tag-safe number: 5e-4 -> 5e-04, 16 -> 16, 2.0 -> 2.0."""
    if isinstance(x, int):
        return str(x)
    return f"{x:g}" if x >= 0.01 else f"{x:.0e}"


def tag_of(row):
    return (f"ex{fmt(row['expansion_factor'])}"
            f"_l0c{fmt(row['l0_coefficient'])}"
            f"_lr{fmt(row['lr'])}"
            f"_bw{fmt(row['jumprelu_bandwidth'])}"
            f"_th{fmt(row['jumprelu_init_threshold'])}")


def load_stage1(results_dir):
    best, rows = None, []
    for tag in sorted(os.listdir(results_dir)):
        path = os.path.join(results_dir, tag, "metrics.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            m = json.load(f)
        rows.append(m)
        if best is None or selection_key(m) > selection_key(best):
            best = m
    if best is None:
        sys.exit(f"make_hp_grid.py: no metrics.json under {results_dir}")
    print(f"[grid] stage-1 cells complete: {len(rows)}", file=sys.stderr)
    print(f"[grid] stage-1 winner: {best['tag']}  "
          f"val EV {best['val']['explained_variance']:.4f}  "
          f"probe val R2 {best['probe']['val_r2']:.4f}  "
          f"dead {best['dictionary']['dead_frac'] * 100:.1f}%", file=sys.stderr)
    return best["config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--from-results", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = []
    if args.stage == 1:
        for ex in STAGE1["expansion_factor"]:
            for l0c in STAGE1["l0_coefficient"]:
                for lr in STAGE1["lr"]:
                    row = dict(BASE, expansion_factor=ex, l0_coefficient=l0c, lr=lr)
                    rows.append(dict(row, tag=tag_of(row)))
    elif args.stage == 3:
        for ex in STAGE3["expansion_factor"]:
            for l0c in STAGE3["l0_coefficient"]:
                for bw in STAGE3["jumprelu_bandwidth"]:
                    for th in STAGE3["jumprelu_init_threshold"]:
                        row = dict(BASE, expansion_factor=ex, l0_coefficient=l0c,
                                   lr=STAGE3_LR, jumprelu_bandwidth=bw,
                                   jumprelu_init_threshold=th)
                        rows.append(dict(row, tag=tag_of(row)))
    else:
        if not args.from_results:
            sys.exit("make_hp_grid.py: --stage 2 needs --from-results")
        won = load_stage1(args.from_results)
        anchor = {k: won[k] for k in BASE}
        for bw in STAGE2["jumprelu_bandwidth"]:
            for th in STAGE2["jumprelu_init_threshold"]:
                row = dict(anchor, jumprelu_bandwidth=bw, jumprelu_init_threshold=th)
                if (bw == anchor["jumprelu_bandwidth"]
                        and th == anchor["jumprelu_init_threshold"]):
                    continue  # already trained as the stage-1 winner
                rows.append(dict(row, tag=tag_of(row)))

    out = args.out or f"hp_sweep/configs_stage{args.stage}.tsv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"[grid] wrote {out} ({len(rows)} configs)", file=sys.stderr)
    print(len(rows))


if __name__ == "__main__":
    main()
