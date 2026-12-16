#!/usr/bin/env python3
"""Collect the frozen-probe baseline arms into one table, ordered by encoder size.

    python3 compare.py            # the baseline arms
    python3 compare.py --seeds    # multi-seed contrastive vs stock, mean +- sd
    python3 compare.py --repro    # knob isolation on the 0.4156 discrepancy
    python3 compare.py --context  # plus the ESM-C 600M e2e arms
    python3 compare.py --all      # every block

Every number printed is the val-selected epoch's held-out test score — the same
protocol in every arm, scored once. Nothing here is a best-by-test figure.
"""
import argparse
import json
import os
import statistics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(BASE_DIR, "runs")
SEED_RUNS_DIR = os.path.join(BASE_DIR, "runs_cl_adamw")
REPRO_RUNS_DIR = os.path.join(BASE_DIR, "runs_repro")
ABLATION_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
                "esm-AxP-GDL/models/esmc_contrastive/ablation_e2e_censored")

# Display order = encoder size, not alphabetical.
ARM_ORDER = ["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m", "esmc_300m", "esmc_600m"]

# Both ends of the "+contrastive" claim, rescored under one head configuration
# (AdamW wd 0.01 / 300 epochs, identical to the baseline arms above) and repeated
# across seeds — a one-seed gain is not reportable when the whole 8M-650M scale
# curve fits inside run-to-run variance.
SEEDS = [42, 43, 44]
SEED_GROUPS = [
    ("cl_adamw", "contrastive+MLM (val-selected init)"),
    ("stock_adamw", "stock ESM-C 600M"),
]

# Walk from this study's head setup to the sweep's in-training probe one knob at
# a time. The reference row is the baseline arm itself (AdamW / 300 ep / len 60).
REPRO_REFERENCE = ("esmc_600m", RUNS_DIR, "AdamW wd 0.01 | 300 ep | max_len 60   (this study)")
REPRO_ORDER = [
    ("repro_notrunc", "AdamW wd 0.01 | 300 ep | no truncation"),
    ("repro_optim", "Adam  wd 5e-4 | 499 ep | max_len 60"),
    ("repro_full", "Adam  wd 5e-4 | 499 ep | no truncation  (sweep probe)"),
]

# Arms from the contrastive study, for context. These share the dataset and the
# val-selection protocol but NOT the training setup, so they are printed in a
# separate block rather than mixed into the parameter-count curve.
CONTEXT_ARMS = [
    ("baseline", "ESM-C 600M, full e2e finetune from stock"),
    ("rnc_mlm_valsel", "ESM-C 600M, e2e from contrastive+MLM (val-selected init)"),
    ("rnc_mlm_frozen", "ESM-C 600M, frozen probe on contrastive+MLM"),
]

HEADER = (f"{'arm':<12} {'enc params':>12} {'dim':>5} {'ep':>4} "
          f"{'val R2':>8} {'TEST R2':>8} {'PCC':>7} {'RMSE':>7}"
          f"    (RMSE in -log10 MIC/uM)")


# RMSE below is in -log10(MIC/uM). Files written before the units change stored it
# in the CSV's squashed [0,1] space, where the same model reads ~7.4x smaller, so
# the two must never share a column. Every converted file carries metric_units;
# anything without it is flagged rather than quietly printed.
UNITS = "neg_log10_mic_uM"
_unstamped = []


def load(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        blob = json.load(f)
    if isinstance(blob, dict) and blob.get("metric_units") != UNITS:
        _unstamped.append(path)
    return blob


def units_warning():
    if not _unstamped:
        return
    print(f"\n[!] {len(_unstamped)} results.json still in the old squashed [0,1] "
          f"label space — their RMSE is NOT in log units and is not comparable")
    for p in _unstamped[:5]:
        print(f"      {os.path.relpath(p, BASE_DIR)}")
    if len(_unstamped) > 5:
        print(f"      ... and {len(_unstamped) - 5} more")
    print("    fix: python3 rescore_neglog10.py")


def row(name, r):
    s = r["selected_by_val"]
    params = r.get("encoder_params")
    dim = r.get("hidden_size")
    return (f"{name:<12} {params:>12,} {dim:>5} {s['epoch']:>4} "
            f"{s['val']['R2']:>8.4f} {s['test']['R2']:>8.4f} "
            f"{s['test']['PCC']:>7.4f} {s['test']['RMSE']:>7.4f}"
            if params else
            f"{name:<12} {'-':>12} {'-':>5} {s['epoch']:>4} "
            f"{s['val']['R2']:>8.4f} {s['test']['R2']:>8.4f} "
            f"{s['test']['PCC']:>7.4f} {s['test']['RMSE']:>7.4f}")


def test_r2(r):
    return r["selected_by_val"]["test"]["R2"]


def seed_block():
    """Contrastive vs stock under one head config, mean +- sd over seeds."""
    print("\n--- both ends of the contrastive claim, corrected head "
          "(AdamW wd 0.01 / 300 ep) ---")
    stats = {}
    for group, desc in SEED_GROUPS:
        scores = []
        for seed in SEEDS:
            r = load(os.path.join(SEED_RUNS_DIR, f"{group}_s{seed}", "results.json"))
            if r is None:
                print(f"{group + '_s' + str(seed):<18} (not run)")
                continue
            s = r["selected_by_val"]
            scores.append(s["test"]["R2"])
            print(f"  seed {seed}  ep={s['epoch']:>3}  val R2={s['val']['R2']:.4f}  "
                  f"TEST R2={s['test']['R2']:.4f}  RMSE={s['test']['RMSE']:.4f}   {desc}")
        if scores:
            stats[group] = scores
            sd = statistics.stdev(scores) if len(scores) > 1 else float("nan")
            print(f"  {'mean':<8} n={len(scores)}  TEST R2={statistics.mean(scores):.4f} "
                  f"sd={sd:.4f}\n")

    if len(stats) == 2:
        cl, stock = stats["cl_adamw"], stats["stock_adamw"]
        gain = statistics.mean(cl) - statistics.mean(stock)
        print(f"contrastive+MLM gain over stock, frozen probe: {gain:+.4f} test R2 "
              f"({statistics.mean(stock):.4f} -> {statistics.mean(cl):.4f})")
        print("  NB: supersedes the +0.2064 figure, whose 0.4156 floor came from "
              "the sweep's own\n      under-optimized probe head — see --repro.")


def repro_block():
    """Which knob explains stock ESM-C 600M scoring 0.5051 here vs 0.4156 there."""
    print("\n--- 0.4156 discrepancy: knob isolation, stock ESM-C 600M, seed 42 ---")
    arm, runs_dir, desc = REPRO_REFERENCE
    ref = load(os.path.join(runs_dir, arm, "results.json"))
    if ref is not None:
        print(f"  TEST R2={test_r2(ref):.4f}   {desc}")
    for arm, desc in REPRO_ORDER:
        r = load(os.path.join(REPRO_RUNS_DIR, arm, "results.json"))
        if r is None:
            print(f"  {'(not run)':<12}   {desc}")
            continue
        print(f"  TEST R2={test_r2(r):.4f}   {desc}")

    full = load(os.path.join(REPRO_RUNS_DIR, "repro_full", "results.json"))
    notrunc = load(os.path.join(REPRO_RUNS_DIR, "repro_notrunc", "results.json"))
    optim = load(os.path.join(REPRO_RUNS_DIR, "repro_optim", "results.json"))
    if ref is not None and all(x is not None for x in (full, notrunc, optim)):
        # 2x2 over {head optimization} x {truncation}: report each effect at both
        # levels of the other, so a sign flip is visible rather than averaged away.
        print(f"\n  head optimization is worth {test_r2(ref) - test_r2(optim):+.4f} "
              f"at max_len 60, {test_r2(notrunc) - test_r2(full):+.4f} untruncated")
        print(f"  truncation is worth        {test_r2(ref) - test_r2(notrunc):+.4f} "
              f"under AdamW, {test_r2(optim) - test_r2(full):+.4f} under Adam "
              f"(sign flips — noise)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", action="store_true",
                    help="Also print the multi-seed contrastive vs stock comparison.")
    ap.add_argument("--repro", action="store_true",
                    help="Also print the 0.4156 knob-isolation block.")
    ap.add_argument("--context", action="store_true",
                    help="Also print the ESM-C 600M e2e arms.")
    ap.add_argument("--all", action="store_true", help="Every block.")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    args = ap.parse_args()
    if args.all:
        args.seeds = args.repro = args.context = True

    rows, missing, blob = [], [], {}
    for arm in ARM_ORDER:
        r = load(os.path.join(RUNS_DIR, arm, "results.json"))
        if r is None:
            missing.append(arm)
            continue
        rows.append((arm, r))
        blob[arm] = r["selected_by_val"]

    for group, _ in SEED_GROUPS:
        for seed in SEEDS:
            name = f"{group}_s{seed}"
            r = load(os.path.join(SEED_RUNS_DIR, name, "results.json"))
            if r is not None:
                blob[name] = r["selected_by_val"]
    for arm, _ in REPRO_ORDER:
        r = load(os.path.join(REPRO_RUNS_DIR, arm, "results.json"))
        if r is not None:
            blob[arm] = r["selected_by_val"]

    if args.json:
        print(json.dumps(blob, indent=2))
        return

    print("Frozen encoder + MLP head, censored E. coli MIC")
    print("val-selected epoch, test scored once\n")
    print(HEADER)
    print("-" * len(HEADER))
    for arm, r in rows:
        print(row(arm, r))
    if missing:
        print(f"\n(no results yet: {', '.join(missing)})")

    if rows:
        best = max(rows, key=lambda t: t[1]["selected_by_val"]["test"]["R2"])
        print(f"\nbest baseline: {best[0]} "
              f"(test R2 = {best[1]['selected_by_val']['test']['R2']:.4f})")

    if args.seeds:
        seed_block()

    if args.repro:
        repro_block()

    if args.context:
        print("\n--- context: ESM-C 600M contrastive study (different training setup) ---")
        for arm, desc in CONTEXT_ARMS:
            r = load(os.path.join(ABLATION_DIR, arm, "results.json"))
            if r is None:
                print(f"{arm:<12} (not run)")
                continue
            s = r["selected_by_val"]
            print(f"{arm:<26} TEST R2={s['test']['R2']:.4f} "
                  f"RMSE={s['test']['RMSE']:.4f}   {desc}")

    units_warning()


if __name__ == "__main__":
    main()
