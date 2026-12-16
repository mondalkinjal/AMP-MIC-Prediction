#!/usr/bin/env python3
"""End-to-end (trunk unfrozen) vs frozen-probe, censored MIC, 3 seeds.

    python3 compare_e2e.py           # table + controls
    python3 compare_e2e.py --seeds   # per-seed detail
    python3 compare_e2e.py --json

Both columns use the identical head, splits, pooling and val-only selection; the
only difference is `requires_grad` on the trunk. So the delta is attributable to
finetuning rather than to a change of recipe.

Controls printed, not assumed:
  external   esmc_600m against the published finetune_e2e_mse.py result. Separate
             file, separate code path, same arm and config — agreement is the main
             evidence finetune_e2e_all.py is correct.
  bridge     esm2_650m vs esm2_650m_bh: identical weights, two conda envs.
  ceiling    how many arms select at/near the last epoch, i.e. may not have
             converged inside the 50-epoch budget.
"""
import argparse
import json
import os
import statistics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
E2E_DIR = os.path.join(BASE_DIR, "runs_e2e", "censored")
FROZEN_DIR = os.path.join(BASE_DIR, "runs_v2", "censored")
ARMS_TSV = os.path.join(BASE_DIR, "arms.tsv")
PUBLISHED = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
             "esm-AxP-GDL/models/esmc_contrastive/ablation_e2e_censored/baseline/results.json")
SEEDS = [42, 43, 44]
METRICS = ["R2", "PCC", "RMSE"]


def read_arms():
    out = []
    with open(ARMS_TSV) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                arm, env, _ = (c.strip() for c in line.split("\t") if c.strip())
                out.append((arm, env))
    return out


# Metrics in these files are in -log10(MIC/uM). R2 is invariant under the
# un-squashing so this table is unaffected either way, but an unconverted file is
# still worth surfacing — its MSE/RMSE are in the old squashed space.
UNITS = "neg_log10_mic_uM"
_unstamped = []


def load(path):
    if not os.path.isfile(path):
        return None
    blob = json.load(open(path))
    if isinstance(blob, dict) and blob.get("metric_units") != UNITS:
        _unstamped.append(path)
    return blob


def units_warning():
    if _unstamped:
        print(f"\n[!] {len(_unstamped)} results.json not yet converted to -log10 "
              f"MIC units (R2 shown above is unaffected; their MSE/RMSE are not "
              f"log units). fix: python3 rescore_neglog10.py")


def cells(d, arm):
    return [r for r in (load(os.path.join(d, f"{arm}_s{s}", "results.json"))
                        for s in SEEDS) if r is not None]


def scores(d, arm, metric="R2"):
    return [r["selected_by_val"]["test"][metric] for r in cells(d, arm)]


def ms(v):
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def fmt(v):
    m, s = ms(v)
    return f"{'-':>16}" if m is None else f"{m:>8.4f} ±{s:<6.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    arms = read_arms()

    if args.json:
        print(json.dumps(
            {a: {src: {m: scores(d, a, m) for m in METRICS}
                 for src, d in (("frozen", FROZEN_DIR), ("e2e", E2E_DIR))}
             for a, _ in arms}, indent=2))
        return

    print("Censored E. coli MIC — frozen CLS probe vs full finetuning")
    print("e2e: 50 epochs, encoder_lr 1e-5, head_lr 1e-3, AdamW, 10% warmup, clip 1.0")
    print(f"mean ± sd over seeds {SEEDS}; test scored once at the val-selected epoch\n")

    hdr = f"{'arm':<18}{'dim':>5}{'frozen':>17}{'e2e (unfrozen)':>19}{'delta':>10}{'sel epochs':>16}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for arm, _ in arms:
        fz, e2 = scores(FROZEN_DIR, arm), scores(E2E_DIR, arm)
        cs = cells(E2E_DIR, arm)
        dim = cs[0]["hidden_size"] if cs else None
        eps = [c["selected_by_val"]["epoch"] for c in cs]
        d = (ms(e2)[0] - ms(fz)[0]) if (fz and e2) else None
        rows.append((arm, dim, fz, e2, d, eps))
        print(f"{arm:<18}{dim if dim else '-':>5}{fmt(fz)}{fmt(e2)}"
              f"{(f'{d:+.4f}' if d is not None else '-'):>10}"
              f"{str(eps) if eps else '-':>16}")
        if args.seeds and e2:
            print(f"    e2e per-seed: " +
                  ", ".join(f"s{s}={v:.4f}" for s, v in zip(SEEDS, e2)))

    # --- full metric panel for the finetuned arms ---
    print("\n--- e2e (unfrozen) test metrics at the val-selected epoch ---")
    print(f"RMSE is in {UNITS} units; lower is better\n")
    hdr2 = (f"{'arm':<18}{'dim':>5}{'params':>12}"
            + "".join(f"{m:>17}" for m in METRICS))
    print(hdr2)
    print("-" * len(hdr2))
    for arm, _ in arms:
        cs = cells(E2E_DIR, arm)
        dim = cs[0]["hidden_size"] if cs else None
        nparam = cs[0]["encoder_params"] if cs else None
        print(f"{arm:<18}{dim if dim else '-':>5}"
              f"{(f'{nparam/1e6:.1f}M' if nparam else '-'):>12}"
              + "".join(fmt(scores(E2E_DIR, arm, m)) for m in METRICS))
        if args.seeds and cs:
            for m in METRICS:
                v = scores(E2E_DIR, arm, m)
                print(f"    {m:<5} per-seed: " +
                      ", ".join(f"s{s_}={x:.4f}" for s_, x in zip(SEEDS, v)))

    # --- external validation ---
    pub = load(PUBLISHED)
    mine = ms(scores(E2E_DIR, "esmc_600m"))[0]
    print("\n--- control: external check against the published e2e ablation ---")
    if pub and mine:
        p = pub["selected_by_val"]["test"]["R2"]
        sd = ms(scores(E2E_DIR, "esmc_600m"))[1]
        print(f"  finetune_e2e_mse.py  baseline (1 seed) = {p:.4f}")
        print(f"  finetune_e2e_all.py  esmc_600m (3 seed) = {mine:.4f} ±{sd:.4f}")
        print(f"  diff = {mine - p:+.4f}  -> "
              + ("within one seed sd; separate code paths agree"
                 if abs(mine - p) <= max(sd, 0.02) else "OUTSIDE seed sd — investigate"))
    else:
        print("  (published or local result missing)")

    # --- env confound ---
    print("\n--- control: same ESM2-650M weights, two conda envs ---")
    a, b = scores(E2E_DIR, "esm2_650m"), scores(E2E_DIR, "esm2_650m_bh")
    if a and b:
        print(f"  regression_updated={ms(a)[0]:.4f} ±{ms(a)[1]:.4f}   "
              f"ESMC_BioHub={ms(b)[0]:.4f} ±{ms(b)[1]:.4f}   gap={ms(b)[0]-ms(a)[0]:+.4f}")
        print("  Any biohub-vs-Synthyra difference smaller than this gap is not "
              "interpretable.")
    else:
        print("  (bridge arms missing)")

    # --- packaging comparison, flagged against the confound ---
    print("\n--- biohub vs Synthyra ESM-C (read against the env gap above) ---")
    for lo, hi in (("esmc_300m", "esmc_biohub_300m"), ("esmc_600m", "esmc_biohub_600m")):
        x, y = scores(E2E_DIR, lo), scores(E2E_DIR, hi)
        if x and y:
            print(f"  {lo:<12} {ms(x)[0]:.4f}  vs  {hi:<18} {ms(y)[0]:.4f}   "
                  f"diff={ms(y)[0]-ms(x)[0]:+.4f}")

    # --- convergence ceiling ---
    last = max((max(c["config"]["num_train_epochs"] for c in cells(E2E_DIR, a))
                for a, _ in arms if cells(E2E_DIR, a)), default=0) - 1
    at_ceiling = [a for a, _, _, _, _, eps in rows if eps and max(eps) >= last - 4]
    print(f"\n--- convergence: arms selecting within 5 epochs of the {last + 1}-epoch budget ---")
    print(f"  {', '.join(at_ceiling) if at_ceiling else 'none'}")
    if at_ceiling:
        print("  These may still be improving; their e2e numbers are lower bounds.")


if __name__ == "__main__":
    main()
    units_warning()
