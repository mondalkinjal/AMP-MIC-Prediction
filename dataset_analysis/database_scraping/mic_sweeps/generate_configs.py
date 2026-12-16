#!/usr/bin/env python3
"""Config generator for the RnC contrastive regression sweep.

Writes hyperparameter combinations, one per line, to a TSV that the SLURM array
script (run_sweep.sh) indexes by SLURM_ARRAY_TASK_ID. Use --full-grid for every
combination, or --n for a random subset.

Swept hyperparameters (the most impactful for this model):
  - mlm_weight       : auxiliary MLM loss strength (0.10 previously helped)
  - rnc_temperature  : Rank-N-Contrast loss temperature (now a real CLI arg)
  - learning_rate    : AdamW LR
(batch_size is fixed at 64 in run_sweep.sh — a weak knob for RnC, and >64 OOMs.)
"""
import argparse
import itertools
import random

# Search space -----------------------------------------------------------------
# Each range brackets the model's current/working value with ONE value below and
# ONE above (anchor in the middle):
#   mlm_weight      anchor 0.10  -> below {0.0},   above {0.20, 0.30}
#                   (0.30 added after the first 27-run sweep: 0.0 ~= 0.10 > 0.20
#                    on val-selected R2, so 0.30 extends the dose-response curve
#                    to test whether the decline continues monotonically.)
#   rnc_temperature anchor 2.0   -> below {1.0},   above {4.0}
#   learning_rate   anchor 5e-5  -> below {1e-5},  above {1e-4}
# batch_size is fixed at 64 (the working value): it's a weak knob for RnC and
# going above 64 OOMs the H100, so it's not swept — set in run_sweep.sh.
MLM_WEIGHT      = [0.0, 0.10, 0.20, 0.30]
RNC_TEMPERATURE = [1.0, 2.0, 4.0]
LEARNING_RATE   = [1e-5, 5e-5, 1e-4]

COLUMNS = ["mlm_weight", "rnc_temperature", "learning_rate"]

# All combinations are run — including the two already seen in old logs
# ((0.10, 2.0, 5e-5)->R2=0.5422 and (0.0, 2.0, 5e-5)->R2=0.5048) — so the whole
# leaderboard is measured under one consistent pipeline. Add tuples here to skip.
EXCLUDE = set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24,
                    help="Number of random configs to sample (default 24).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sweep_configs.tsv")
    ap.add_argument("--full-grid", action="store_true",
                    help="Ignore --n and emit every combination (grid search).")
    args = ap.parse_args()

    all_combos = [c for c in itertools.product(
        MLM_WEIGHT, RNC_TEMPERATURE, LEARNING_RATE) if c not in EXCLUDE]

    if args.full_grid:
        chosen = all_combos
    else:
        rng = random.Random(args.seed)
        n = min(args.n, len(all_combos))
        chosen = rng.sample(all_combos, n)

    with open(args.out, "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for combo in chosen:
            f.write("\t".join(str(x) for x in combo) + "\n")

    print(f"Wrote {len(chosen)} configs to {args.out} "
          f"(search space size = {len(all_combos)}).")
    print(f"SLURM array range: 1-{len(chosen)}")


if __name__ == "__main__":
    main()
