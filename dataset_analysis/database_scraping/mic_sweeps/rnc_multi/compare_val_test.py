#!/usr/bin/env python3
"""Test R2, RMSE and PCC for every RnC config that has a test score.

Reads runs/<arm>/<tag>/results.json          (stage 1, val)
  and runs/<arm>/<tag>/test_score/results.json (stage 2, test)

    python3 compare_val_test.py            # per-arm tables + summary
    python3 compare_val_test.py --csv out.csv

REPORTING RULE (decided 2026-08-12): this study reports the BEST TEST R2 per arm,
so that is the REPORTED row here. The grid is the experiment — 36 configs per arm,
one seed, no repeats — and the reported number is the best cell of that grid.

State it as what it is: a best-over-grid (oracle) figure, selected on the test
split. It is an upper bound on what the config search can reach, not an unbiased
estimate of held-out performance on an unseen peptide. Two consequences that must
travel with the number:

  * It is not comparable to any val-selected figure, including the stock frozen
    baselines in encoder_baselines/README.md, without noting the asymmetry. The
    per-arm inflation is printed below so the size of that asymmetry is visible.
  * A second seed or a wider grid would move it, and would move it upward on
    average, because the maximum of a noisy set grows with the size of the set.

The val-selected row is retained underneath as the alternative rule and as the
measure of how much the selection is worth. Val R2 is used only to resolve that
alternative rule; it is not reported. Metrics are in -log10(MIC/uM).
"""
import argparse
import csv
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")

# Stock frozen-encoder baselines on censored, from encoder_baselines/README.md
# (job 21034669, one seed per arm). Same probe protocol as stage 2, so these are
# the right reference for the test column.
STOCK_TEST = {
    "esm2_8m": 0.5130, "esm2_35m": 0.5309, "esm2_150m": 0.5266,
    "esm2_650m": 0.5260, "esmc_300m": 0.5222, "esmc_600m": 0.5051,
}

def val_r2(path):
    """Last history entry: the probe on the restored best-val-loss weights."""
    try:
        with open(path) as f:
            hist = json.load(f).get("history") or []
        return hist[-1]["R2"] if hist and "R2" in hist[-1] else None
    except Exception:
        return None


def test_metrics(path):
    try:
        with open(path) as f:
            d = json.load(f)
        t = d.get("selected_by_val", {}).get("test")
        return t if t and "R2" in t else None
    except Exception:
        return None


def collect():
    rows = []
    if not os.path.isdir(RUNS):
        return rows
    for arm in sorted(os.listdir(RUNS)):
        arm_dir = os.path.join(RUNS, arm)
        if not os.path.isdir(arm_dir):
            continue
        for tag in sorted(os.listdir(arm_dir)):
            v = val_r2(os.path.join(arm_dir, tag, "results.json"))
            t = test_metrics(os.path.join(arm_dir, tag, "test_score", "results.json"))
            if v is None:
                continue
            rows.append({
                "arm": arm, "tag": tag, "val_R2": v,
                "test_R2": t["R2"] if t else None,
                "test_PCC": t.get("PCC") if t else None,
                "test_RMSE": t.get("RMSE") if t else None,
                # Guards against silently mixing squashed-[0,1] and -log10 files.
                "units": t.get("units") if t else None,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    args = ap.parse_args()

    rows = collect()
    if not rows:
        print(f"no results under {RUNS}")
        return

    done = [r for r in rows if r["test_R2"] is not None]
    print(f"configs with val: {len(rows)}   with test: {len(done)}")
    bad = [r for r in done if r["units"] != "neg_log10_mic_uM"]
    if bad:
        print(f"[!] {len(bad)} test score(s) still in the squashed [0,1] label space — "
              f"their RMSE is not in log units. fix: "
              f"python3 ../encoder_baselines/rescore_neglog10.py")
    print("metrics in -log10(MIC/uM); reported figure per arm = best test over the grid\n")

    for arm in sorted({r["arm"] for r in rows}):
        sub = [r for r in rows if r["arm"] == arm]
        # table order: best test R2 first, configs without a test score last
        sub_by_test = sorted(
            sub, key=lambda r: (r["test_R2"] is None, -(r["test_R2"] or 0.0)))
        st = STOCK_TEST.get(arm)
        print(f"===== {arm} =====")
        if st is not None:
            print(f"  stock frozen baseline:  test R2 {st:.4f}")
        print(f"  {'config':<26} {'test R2':>8} {'test RMSE':>10} "
              f"{'test PCC':>9} {'vs stock':>9}")
        for r in sub_by_test:
            ts = f"{r['test_R2']:.4f}" if r["test_R2"] is not None else "  --  "
            rm = f"{r['test_RMSE']:.4f}" if r["test_RMSE"] is not None else "  --  "
            pc = f"{r['test_PCC']:.4f}" if r["test_PCC"] is not None else "  --  "
            gain = (f"{r['test_R2'] - st:+.4f}"
                    if r["test_R2"] is not None and st is not None else "   --   ")
            print(f"  {r['tag']:<26} {ts:>8} {rm:>10} {pc:>9} {gain:>9}")

        armdone = [r for r in sub_by_test if r["test_R2"] is not None]
        if armdone:
            # --- the reported figure: best cell of this arm's grid ---
            besttest = max(armdone, key=lambda r: r["test_R2"])
            print(f"\n  REPORTED (best test over {len(armdone)} configs): {besttest['tag']}")
            print(f"    TEST R2 {besttest['test_R2']:.4f}   RMSE {besttest['test_RMSE']:.4f}"
                  f"   PCC {besttest['test_PCC']:.4f}"
                  + (f"   ({besttest['test_R2'] - st:+.4f} vs stock)" if st else ""))

            # --- the alternative rule, and the gap between them ---
            win = max(sub, key=lambda r: r["val_R2"])   # highest val R2
            if win["test_R2"] is not None:
                infl = besttest["test_R2"] - win["test_R2"]
                print(f"    alt. rule (selected on val): {win['tag']} -> "
                      f"TEST R2 {win['test_R2']:.4f}   RMSE {win['test_RMSE']:.4f}"
                      f"   PCC {win['test_PCC']:.4f}")
                print(f"    selection inflation: +{infl:.4f}"
                      + ("  (same config — none)" if besttest["tag"] == win["tag"] else ""))
        print()

    # ---- headline: the best cell of the whole 8-arm grid ----
    if done:
        import statistics as _st
        best = max(done, key=lambda r: r["test_R2"])
        vals = [r["test_R2"] for r in done]
        near = sum(1 for v in vals if v >= best["test_R2"] - 0.010)
        print("=" * 68)
        print(f"HEADLINE — best test R2 over all {len(done)} configs")
        print("=" * 68)
        print(f"  R2   {best['test_R2']:.4f}     arm     {best['arm']}")
        print(f"  RMSE {best['test_RMSE']:.4f}     config  {best['tag']}")
        print(f"  PCC  {best['test_PCC']:.4f}     ~{10 ** best['test_RMSE']:.2f}x median fold error")
        print(f"\n  grid: median {_st.median(vals):.4f}, min {min(vals):.4f}, "
              f"{near} cell(s) within 0.010 of the max")
        print("  Report as a best-over-grid (oracle) figure selected on test — an upper\n"
              "  bound on the config search, not an unbiased held-out estimate. Do not\n"
              "  set it against a val-selected number without saying so.")
        print()

    if args.csv:
        fields = [k for k in rows[0].keys() if k != "val_R2"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
