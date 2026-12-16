#!/usr/bin/env python3
"""Tables for the v2 baseline matrix: every encoder x {censored, uncensored} x 3 seeds.

    python3 compare_v2.py              # both datasets, mean +- sd per arm
    python3 compare_v2.py --seeds      # also list the individual seed scores
    python3 compare_v2.py --metric R2  # one metric instead of all three
    python3 compare_v2.py --json       # machine-readable

Each cell is the val-selected epoch's held-out test score, scored once. No
best-by-test number exists anywhere in results.json to select on.

Three metrics are reported, all from the same selected epoch:

  R2    higher better, unitless
  RMSE  lower better, in -log10(MIC/uM) — same units as the label
  PCC   higher better, unitless

R2 and RMSE are near-mirror images within a dataset: R2 = 1 - MSE/var_test with
var_test fixed across arms, so ordering arms by R2 is (up to the seed-averaging)
ordering them backwards by RMSE. They are both printed because RMSE carries the
error scale that R2 throws away, not because they are independent evidence. PCC
is the one that can genuinely disagree, since it ignores calibration — an arm
that ranks peptides well but predicts the wrong absolute MIC scores high on PCC
and poorly on R2/RMSE.

Two controls are checked and printed rather than assumed:

  reproduction  runs_v2/censored/<arm>_s42 against the old one-seed runs/<arm>.
                Same head, same seed, same data — these must match, and if they
                do not, the v2 runner changed something it should not have.

  bridge        esm2_650m (regression_updated) against esm2_650m_bh
                (ESMC_BioHub). Identical ESM2-650M weights in two conda envs.
                The biohub ESM-C arms live only in the second env, so they can be
                read against the rest of the table only insofar as this gap is
                small. ESM2 is the bridge because it is the one family native to
                both transformers versions — see arms.tsv.

Cross-dataset comparison is NOT valid for any of the three: censored and
uncensored are different row counts (10,415 vs 7,222) over differently-derived
targets. R2 and PCC are normalised against different test-set variances, and the
two label spans differ (7.408 vs 6.837 log10 units) so even the RMSE scale is not
shared. Read each dataset's column against itself.

Nor is `params` comparable across families. frozen_probe.py loads ESM++ through
AutoModelForMaskedLM, which keeps the MLM head, and ESM-C through AutoModel,
which has none. That is the entire difference between the two 600M rows
(575,036,992 vs 573,632,640 = 1,404,352, exactly 1152^2 + 1152 + 2*1152 +
1152*64 + 64) and likewise at 300M. The trunks are the same size.
"""
import argparse
import json
import os
import statistics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_V2 = os.path.join(BASE_DIR, "runs_v2")
RUNS_V1 = os.path.join(BASE_DIR, "runs")
ARMS_TSV = os.path.join(BASE_DIR, "arms.tsv")

DATASETS = ["censored", "uncensored"]
SEEDS = [42, 43, 44]

# (name, higher_is_better). Order is the print order.
METRICS = [("R2", True), ("RMSE", False), ("PCC", True)]
METRIC_NAMES = [m for m, _ in METRICS]

# Arms carried over from the one-seed run, which the seed-42 censored cell of the
# v2 matrix should reproduce exactly.
V1_ARMS = ["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m", "esmc_300m", "esmc_600m"]


def read_arms():
    arms = []
    with open(ARMS_TSV) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            arm, env, init = (c.strip() for c in line.split("\t") if c.strip())
            arms.append((arm, env, init))
    return arms


# Metrics in these files are in -log10(MIC/uM). R2 and PCC are invariant under the
# un-squashing, but RMSE is not: a file that was never converted carries an RMSE
# in the old squashed space, off by the label span (~7x), and would sit in the
# table looking like a very good arm.
UNITS = "neg_log10_mic_uM"
_unstamped = []
_cache = {}


def load(path):
    if path in _cache:
        return _cache[path]
    blob = None
    if os.path.isfile(path):
        with open(path) as f:
            blob = json.load(f)
        if isinstance(blob, dict) and blob.get("metric_units") != UNITS:
            _unstamped.append(path)
    _cache[path] = blob
    return blob


def units_warning():
    if _unstamped:
        print(f"\n[!] {len(_unstamped)} results.json not yet converted to -log10 "
              f"MIC units. R2 and PCC above are unaffected, but their RMSE is in "
              f"the old squashed space and is NOT comparable to the converted "
              f"rows — do not read the RMSE table until this is fixed.\n"
              f"    fix: python3 rescore_neglog10.py")


def cell(dataset, arm, seed):
    return load(os.path.join(RUNS_V2, dataset, f"{arm}_s{seed}", "results.json"))


def collect(dataset, arm, metric):
    """(scores, params, dim, n_missing) across seeds for one arm/dataset/metric."""
    scores, params, dim, missing = [], None, None, 0
    for seed in SEEDS:
        r = cell(dataset, arm, seed)
        if r is None:
            missing += 1
            continue
        scores.append(r["selected_by_val"]["test"][metric])
        params = r.get("encoder_params")
        dim = r.get("hidden_size")
    return scores, params, dim, missing


def fmt(scores):
    if not scores:
        return f"{'-':>17}"
    if len(scores) == 1:
        return f"{scores[0]:>8.4f}{'':>9}"
    return f"{statistics.mean(scores):>8.4f} +-{statistics.stdev(scores):>6.4f}"


def metric_table(arms, metric, higher_is_better, show_seeds):
    """One arm x dataset table for a single metric. Returns cells not yet run."""
    direction = "higher is better" if higher_is_better else "lower is better"
    unit = "" if metric != "RMSE" else ", -log10(MIC/uM)"
    print(f"\n[{metric}]  ({direction}{unit})")
    header = (f"{'arm':<18}{'env':<20}{'params':>12}{'dim':>6}   "
              f"{'censored':^17}  {'uncensored':^17}")
    print(header)
    print("-" * len(header))

    missing = 0
    for arm, env, _ in arms:
        line_scores, params, dim = {}, None, None
        for dataset in DATASETS:
            s, p, d, miss = collect(dataset, arm, metric)
            line_scores[dataset] = s
            missing += miss
            params = params or p
            dim = dim or d
        pstr = f"{params:>12,}" if params else f"{'-':>12}"
        dstr = f"{dim:>6}" if dim else f"{'-':>6}"
        print(f"{arm:<18}{env:<20}{pstr}{dstr}   "
              f"{fmt(line_scores['censored'])}  {fmt(line_scores['uncensored'])}")
        if show_seeds:
            for dataset in DATASETS:
                vals = ", ".join(
                    f"s{seed}={cell(dataset, arm, seed)['selected_by_val']['test'][metric]:.4f}"
                    for seed in SEEDS if cell(dataset, arm, seed) is not None)
                if vals:
                    print(f"    {dataset:<12} {vals}")
    return missing


def ordering_check(arms, metric, higher_is_better):
    """Does the arm ordering survive changing the dataset?

    If encoder choice mattered, the better encoder would be better on both. A
    near-zero or negative rank correlation says the ordering is noise, which is a
    stronger statement than "the spread is small". rho itself is direction-blind
    — ranking ascending in both datasets gives the same value whichever way the
    metric points — so only the "best on" lines consult higher_is_better.
    """
    both = [a for a, _, _ in arms
            if collect("censored", a, metric)[0] and collect("uncensored", a, metric)[0]]
    if len(both) < 3:
        return
    cen = {a: statistics.mean(collect("censored", a, metric)[0]) for a in both}
    unc = {a: statistics.mean(collect("uncensored", a, metric)[0]) for a in both}
    rank = lambda d: {a: i for i, a in enumerate(sorted(d, key=d.get))}  # noqa: E731
    rc, ru = rank(cen), rank(unc)
    n = len(both)
    # Spearman via Pearson on ranks; no ties possible (means are distinct).
    dsq = sum((rc[a] - ru[a]) ** 2 for a in both)
    rho = 1 - (6 * dsq) / (n * (n * n - 1))
    pick = max if higher_is_better else min
    bc, bu = pick(cen, key=cen.get), pick(unc, key=unc.get)
    print(f"  [{metric}]  best censored: {bc} ({cen[bc]:.4f})   "
          f"best uncensored: {bu} ({unc[bu]:.4f})")
    print(f"          Spearman rho = {rho:+.3f}   "
          + ("orderings agree" if rho > 0.6 else
             "orderings do NOT agree — ranking is noise"))


def repro_control():
    """v2 censored seed 42 against the original one-seed runs/.

    A per-arm equality test is the wrong instrument here. The old runs/ arms ran
    on A100 and these run on H100, and the trunk forward is bf16-autocast, so the
    cached embeddings differ in the last bits. That perturbs the val curve and
    hence the argmin epoch — a discrete, high-leverage choice — so single arms can
    move ~0.02 with no code change at all.

    What separates "device noise" from "the runner changed behaviour" is whether
    the deltas are centred on zero. A functional change biases every arm the same
    way; rounding does not. So report the aggregate per metric and let the sign
    pattern carry the verdict. Three metrics is a stronger test than one: device
    noise has no reason to bias R2, RMSE and PCC all the same direction at once.
    """
    print("\n--- control: v2 censored seed 42 vs the original one-seed runs/ ---")
    print("  The selected epoch is chosen by val MSE and is the same for all three")
    print("  metrics, so the epoch delta is printed once, in the R2 block.")
    for metric, _ in METRICS:
        print(f"\n  [{metric}]")
        deltas = []
        for arm in V1_ARMS:
            old = load(os.path.join(RUNS_V1, arm, "results.json"))
            new = cell("censored", arm, 42)
            if old is None or new is None:
                continue
            o_s, n_s = old["selected_by_val"], new["selected_by_val"]
            if metric not in o_s["test"] or metric not in n_s["test"]:
                continue
            o, n = o_s["test"][metric], n_s["test"][metric]
            deltas.append(n - o)
            ep = (f"   ep {o_s['epoch']:>3} -> {n_s['epoch']:>3} "
                  f"[{n_s['epoch'] - o_s['epoch']:+d}]") if metric == "R2" else ""
            print(f"    {arm:<18} old={o:.4f}  v2={n:.4f}   {n - o:+.4f}{ep}")
        if not deltas:
            print("    (no overlapping cells yet)")
            continue
        if len(deltas) < 2:
            print(f"    single arm, delta {deltas[0]:+.4f} — too few to judge bias")
            continue
        mean_d, sd_d = statistics.mean(deltas), statistics.stdev(deltas)
        n_pos = sum(1 for d in deltas if d > 0)
        biased = abs(mean_d) > sd_d
        print(f"    delta over {len(deltas)} arms: mean={mean_d:+.4f} sd={sd_d:.4f} "
              f"({n_pos} up / {len(deltas) - n_pos} down)  -> "
              + ("SYSTEMATIC (mean exceeds spread)" if biased else
                 "centred on zero, signs mixed"))
    print("\n  VERDICT: a runner change shows up as the same-signed bias in all three\n"
          "           metrics. Mixed signs and mean-within-spread throughout is\n"
          "           consistent with A100->H100 bf16 noise. Either way, do not read\n"
          "           single-arm deltas as findings.")
    gpus = {(cell("censored", a, 42).get("env") or {}).get("gpu", "?")
            for a in V1_ARMS if cell("censored", a, 42) is not None}
    if gpus:
        print(f"  v2 hardware: {', '.join(sorted(gpus))} (old runs/ were A100)")


def bridge_control():
    """How much does the conda env alone move the score?"""
    print("\n--- control: same ESM2-650M weights, two envs (bridge) ---")
    any_bridge = False
    for dataset in DATASETS:
        lines = []
        for metric, _ in METRICS:
            a = collect(dataset, "esm2_650m", metric)[0]
            b = collect(dataset, "esm2_650m_bh", metric)[0]
            if not a or not b:
                continue
            ma, mb = statistics.mean(a), statistics.mean(b)
            lines.append(f"    {metric:<6} regression_updated={ma:8.4f}  "
                         f"ESMC_BioHub={mb:8.4f}   env gap={mb - ma:+.4f}")
        if lines:
            any_bridge = True
            print(f"  {dataset}")
            print("\n".join(lines))
    if not any_bridge:
        print("  (bridge arms not run yet)")
    else:
        print("  Read the biohub arms against the rest of the table only insofar as\n"
              "  this gap is small relative to the differences being claimed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", action="store_true", help="List individual seed scores.")
    ap.add_argument("--metric", choices=METRIC_NAMES, action="append",
                    help="Restrict to one metric (repeatable). Default: all three.")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of tables.")
    args = ap.parse_args()

    arms = read_arms()
    wanted = [(m, h) for m, h in METRICS if not args.metric or m in args.metric]

    if args.json:
        # selected_by_val already carries every metric, val and test both.
        blob = {}
        for dataset in DATASETS:
            blob[dataset] = {}
            for arm, _, _ in arms:
                for seed in SEEDS:
                    r = cell(dataset, arm, seed)
                    if r is not None:
                        blob[dataset][f"{arm}_s{seed}"] = r["selected_by_val"]
        print(json.dumps(blob, indent=2))
        return

    print("Frozen CLS embedding + MLP head, E. coli MIC")
    print("AdamW wd 0.01 / 300 epochs / val-selected, test scored once")
    print(f"mean +- sd over seeds {SEEDS}")

    total_missing = 0
    for metric, higher in wanted:
        total_missing += metric_table(arms, metric, higher, args.seeds)

    if total_missing:
        cells = len(arms) * len(DATASETS) * len(SEEDS) * len(wanted)
        print(f"\n({total_missing} of {cells} cells not run yet)")

    print("\n--- does the ordering hold across datasets? ---")
    for metric, higher in wanted:
        ordering_check(arms, metric, higher)

    repro_control()
    bridge_control()


if __name__ == "__main__":
    main()
    units_warning()
