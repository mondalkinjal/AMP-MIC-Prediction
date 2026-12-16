#!/usr/bin/env python3
"""Write the stage-4 work list: every stage-3 config, ordered by cost.

run_stage3_surrogate.sh indexes into this TSV by array task id, and reads the
same seven fields the archived run_shortlist_full.sh expected, so the two
drivers stay interchangeable.

Rows are ordered by alive-feature count ASCENDING, which buys two things:

  fail fast   the cheapest cells run first, so a systematic breakage (missing
              SAE, bad env, wrong column names) surfaces in minutes instead of
              after an eight-hour fit.
  clean split memory need scales with alive count, so an ascending order makes
              the small/large split a contiguous range rather than a scattered
              index list -- see the --split output.

    python3 make_surrogate_grid.py
    python3 make_surrogate_grid.py --split 10000
"""

import argparse
import csv
import os
import sys

FIELDS = ["tag", "reason", "d_sae", "val_l0", "dead_frac", "n_alive",
          "n_mic_pcc_gt_030"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="hp_sweep/hp_sweep_results_stage3.csv")
    ap.add_argument("--out", default="stage3_surrogate/configs.tsv")
    ap.add_argument("--split", type=int, default=10000,
                    help="alive-count boundary between the small and large arrays")
    args = ap.parse_args()

    if not os.path.exists(args.sweep):
        sys.exit(f"make_surrogate_grid.py: no sweep table at {args.sweep} -- "
                 f"run hp_report.py first")

    with open(args.sweep) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["n_alive"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(FIELDS)
        for r in rows:
            w.writerow([r["tag"], "stage3", r["d_sae"], r["val_l0"],
                        r["dead_frac"], r["n_alive"], r["n_mic_pcc_gt_030"]])

    small = [i for i, r in enumerate(rows, 1) if int(r["n_alive"]) < args.split]
    large = [i for i, r in enumerate(rows, 1) if int(r["n_alive"]) >= args.split]
    contiguous = large == list(range(large[0], large[-1] + 1)) if large else True

    print(f"[grid] wrote {args.out} ({len(rows)} configs, ordered by alive ascending)",
          file=sys.stderr)
    print(f"[grid] total features to fit: {sum(int(r['n_alive']) for r in rows):,}",
          file=sys.stderr)
    if not contiguous:
        print("[grid] WARNING: large cells are not a contiguous range", file=sys.stderr)
    print(f"small\t{small[0]}-{small[-1]}\t{len(small)}")
    print(f"large\t{large[0]}-{large[-1]}\t{len(large)}")


if __name__ == "__main__":
    main()
