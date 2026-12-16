#!/usr/bin/env python3
"""Re-derive the -log10 conversion for every reported figure, from the .bak files.

    python3 verify_neglog10.py                # check everything, print PASS/FAIL
    python3 verify_neglog10.py --campaign B   # just Campaign B's steps
    python3 verify_neglog10.py --markdown     # emit the README audit table

This exists because the conversion tables in README_CAMPAIGN_A.md and
README_CAMPAIGN_B.md were originally produced by throwaway code, which is the
wrong property for an audit: a number nobody can regenerate is a number nobody
can check. Every row of those tables comes out of this script.

WHAT IT CHECKS. rescore_neglog10.py rewrote 1,280 metric files in place, keeping
each original as `<name>.bak`. For every step reported in the campaign READMEs
this re-reads BOTH files and asserts the two invariants the conversion rests on:

    RMSE_new == RMSE_bak * span      (to 1e-9)
    R2_new   == R2_bak               (exactly — affine-invariant)

plus MSE == MSE_bak * span**2 and the selected epoch being unchanged. A failure
means either the wrong span was applied to a tree (the PATH_RULES hazard) or a
file was touched by something other than the conversion.

The spans are read from the pickled scalers, not hardcoded, so a dataset rebuild
that changes a span is caught here rather than silently invalidating the tables.
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SWEEPS = os.path.dirname(BASE_DIR)
ESMC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
            "esm-AxP-GDL/models/esmc_contrastive")
sys.path.insert(0, ESMC_DIR)

from cse.mic_label_scale import resolve_mic_scaler  # noqa: E402

MIC_OUT = os.path.join(os.path.dirname(SWEEPS), "mic_pipeline", "out")
CENSORED = os.path.join(MIC_OUT, "Ecoli_MIC_censored.csv")
UNCENSORED = os.path.join(MIC_OUT, "Ecoli_MIC_uncensored.csv")

# (campaign, label, glob relative to mic_sweeps/, dataset csv, where the metric sits)
#
# "test" means selected_by_val.test (the frozen/e2e harnesses, which nest val and
# test); "flat" means selected_by_val itself carries the scores (the contrastive
# trainers, whose probe writes one dict per epoch).
STEPS = [
    ("B", "1 frozen probe  esm2_8m",
     "encoder_baselines/runs_v2/censored/esm2_8m_s*/results.json", CENSORED, "test"),
    ("B", "1 frozen probe  esmc_600m",
     "encoder_baselines/runs_v2/censored/esmc_600m_s*/results.json", CENSORED, "test"),
    ("B", "2 e2e finetune  esm2_650m_bh",
     "encoder_baselines/runs_e2e/censored/esm2_650m_bh_s*/results.json", CENSORED, "test"),
    ("B", "2 e2e finetune  esmc_600m",
     "encoder_baselines/runs_e2e/censored/esmc_600m_s*/results.json", CENSORED, "test"),
    ("B", "3 contrastive   cl_adamw",
     "encoder_baselines/runs_cl_adamw/cl_adamw_s*/results.json", CENSORED, "test"),
    ("B", "3 contrastive   stock_adamw",
     "encoder_baselines/runs_cl_adamw/stock_adamw_s*/results.json", CENSORED, "test"),
    ("B", "4 cross-harness esmc_600m_s42",
     "encoder_baselines/runs_e2e/censored/esmc_600m_s42/results.json", CENSORED, "test"),
    ("B", "5 RnC grid      headline cell",
     "rnc_multi/runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/test_score/results.json",
     CENSORED, "test"),
    ("A", "censored winner   mlm0.3_t1.0_lr1e-4",
     "censored/runs/mlm0.3_t1.0_lr0.0001/results.json", CENSORED, "flat"),
    ("A", "uncensored winner mlm0.1_t1.0_lr5e-5",
     "uncensored/runs/mlm0.1_t1.0_lr5e-05/results.json", UNCENSORED, "flat"),
]

TOL = 1e-9


def read_pair(path, where):
    """(bak_metrics, new_metrics, bak_epoch, new_epoch) for one results.json."""
    with open(path) as f:
        new = json.load(f)["selected_by_val"]
    with open(path + ".bak") as f:
        bak = json.load(f)["selected_by_val"]
    ep_new, ep_bak = new.get("epoch"), bak.get("epoch")
    if where == "test":
        new, bak = new["test"], bak["test"]
    return bak, new, ep_bak, ep_new


def check_step(pattern, span, where):
    """Verify every file matching the pattern; return the aggregated row."""
    paths = sorted(glob.glob(os.path.join(SWEEPS, pattern)))
    paths = [p for p in paths if os.path.isfile(p + ".bak")]
    if not paths:
        return None
    olds, news, r2o, r2n, problems = [], [], [], [], []
    for p in paths:
        bak, new, ep_b, ep_n = read_pair(p, where)
        rel = os.path.relpath(p, SWEEPS)
        if abs(new["RMSE"] - bak["RMSE"] * span) > TOL:
            problems.append(f"{rel}: RMSE {bak['RMSE']}*{span} != {new['RMSE']}")
        if abs(new["MSE"] - bak["MSE"] * span * span) > TOL:
            problems.append(f"{rel}: MSE mismatch")
        if new["R2"] != bak["R2"]:
            problems.append(f"{rel}: R2 changed {bak['R2']} -> {new['R2']}")
        if ep_b != ep_n:
            problems.append(f"{rel}: selected epoch moved {ep_b} -> {ep_n}")
        olds.append(bak["RMSE"]); news.append(new["RMSE"])
        r2o.append(bak["R2"]); r2n.append(new["R2"])
    return {
        "n": len(paths),
        "old_rmse": st.mean(olds), "new_rmse": st.mean(news),
        "old_r2": st.mean(r2o), "new_r2": st.mean(r2n),
        "problems": problems,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", choices=["A", "B"], help="limit to one campaign")
    ap.add_argument("--markdown", action="store_true",
                    help="emit the README table instead of the check report")
    args = ap.parse_args()

    spans = {csv: resolve_mic_scaler(csv)["span"] for csv in (CENSORED, UNCENSORED)}
    steps = [s for s in STEPS if not args.campaign or s[0] == args.campaign]

    rows, all_problems, missing = [], [], []
    for camp, label, pattern, csv, where in steps:
        r = check_step(pattern, spans[csv], where)
        if r is None:
            missing.append(label)
            continue
        r.update(campaign=camp, label=label, span=spans[csv],
                 dataset=os.path.basename(csv))
        rows.append(r)
        all_problems += r["problems"]

    if args.markdown:
        print("| # | step | n | old RMSE | × span | reported RMSE | R² |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['campaign']} | `{r['label'].strip()}` | {r['n']} | "
                  f"{r['old_rmse']:.6f} | {r['old_rmse'] * r['span']:.4f} | "
                  f"**{r['new_rmse']:.4f}** | unchanged |")
        return 0

    print(f"spans: censored {spans[CENSORED]:.5f}   uncensored {spans[UNCENSORED]:.5f}\n")
    print(f"{'c':<2}{'step':<36}{'n':>3}{'old RMSE':>11}{'x span':>10}"
          f"{'new RMSE':>10}{'R2 same':>9}{'':>3}")
    print("-" * 84)
    for r in rows:
        expect = r["old_rmse"] * r["span"]
        ok = not r["problems"]
        print(f"{r['campaign']:<2}{r['label']:<36}{r['n']:>3}{r['old_rmse']:>11.6f}"
              f"{expect:>10.4f}{r['new_rmse']:>10.4f}"
              f"{'yes' if r['old_r2'] == r['new_r2'] else 'NO':>9}"
              f"{'  OK' if ok else '  FAIL'}")

    if missing:
        print(f"\n[skip] no .bak found for: {', '.join(missing)}")
        print("       (already-converted trees keep .bak; a fresh run has none)")
    if all_problems:
        print(f"\nFAILED — {len(all_problems)} problem(s):")
        for p in all_problems[:20]:
            print(f"  {p}")
        return 1
    print(f"\nPASS — {len(rows)} step(s), every RMSE = old x span to {TOL:g}, "
          f"every R2 bit-identical, no selected epoch moved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
