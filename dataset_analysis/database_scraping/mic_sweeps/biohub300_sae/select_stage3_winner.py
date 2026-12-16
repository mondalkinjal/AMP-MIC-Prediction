#!/usr/bin/env python3
"""Pick the stage-3 config the biology stages will run on, and install it.

Two rules live here. --rule pareto is the default and is the one README.md
section 2 documents; --rule gates is the older rule, kept because it is what
the 2026-08-20 run executed and what selected_from.json records.

--rule pareto
  Reads stage3_surrogate/score_report.csv and applies README section 2
  literally: rank on median explainability of the |MIC PCC| > 0.30 band,
  READ AGAINST the fraction of the dictionary in that band (n>0.30 / d_sae).
  Two objectives, no stated weights, so the rule is a dominance argument
  rather than a scalarisation:

    step 1  keep the Pareto frontier on (frac_of_dsae, median_ens_gated).
            14 of the 144 configs survive. Anything off it is beaten on both
            axes at once and needs no further argument.

    step 2  drop frontier points whose band does not hold up: median |MIC r|
            among the >0.30 features < --min-mic-gated (0.50). This is
            criterion 3 of the four, and it is what stops the rule walking to
            the high-frac end of the frontier, where the band grows but its
            median |MIC r| decays to 0.40 -- a large band of features that
            only weakly track MIC is not what stages 5-7 need.

    step 3  among what is left, take the largest frac_of_dsae. Explainability
            is already bounded from below by the frontier, so the remaining
            free choice is how much biology the band contains, and more is
            better. This is the direction README section 2 argues for when it
            warns that gated explainability alone "selects degenerate models"
            -- 51 configs sit within 0.02 of its maximum and the maximiser is
            a 99.8%-dead dictionary with 10 features in the band.

  Why not a knee. The frontier is convex in (log10 frac, explainability), so
  the usual chord-distance knee is attained at an endpoint and picks nothing.
  The marginal rate does separate two regimes -- above frac 0.0398 a decade of
  band buys 0.72-0.79 of explainability, below it 0.03-0.13 -- but the regime
  boundary lands on a config whose band median |MIC r| is 0.44, which step 2
  rejects on its own terms. Step 2 is doing the real work; it is stated as a
  floor rather than discovered as a knee because that is what it is.

--rule gates
  The older rule: rank on --rank-by (default median_ens_active) among configs
  passing two floors, defined/n_alive >= --min-defined-frac and
  n_mic_gt_030 >= --min-mic-features. Superseded because the second floor is
  incoherent with the documented trade-off: a floor on band size inside a rule
  built to trade band size against explainability. At --min-mic-features 100 it
  rejects 8 of the 14 Pareto-efficient configs, and ranking the survivors on
  median_ens_gated returns ex32_l0c1e-04_lr1e-04_bw0.5_th0.01, which is itself
  off the frontier. It is retained for provenance, not because it is right.

Ties inside 0.005 on the rank metric (gates rule) are broken by n_mic_gt_030.

Either rule is a default, not a verdict. --tag pins a config outright and skips
everything; --dry-run prints the decision and installs nothing.
"""

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime

RANKABLE = ("median_ens_active", "median_ens_gated", "median_mic_gated",
            "median_mic_all", "n_mic_gt_030")


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="stage3_surrogate/results.csv")
    ap.add_argument("--hp-dir", default=os.environ.get("HP_DIR", "hp_sweep"))
    ap.add_argument("--target", default=os.environ.get("SAE_OUTPUT_PATH", ""))
    ap.add_argument("--rule", default="pareto", choices=("pareto", "gates"),
                    help="pareto = README section 2 (default); gates = the "
                         "superseded floors rule")
    ap.add_argument("--score-report", default="stage3_surrogate/score_report.csv",
                    help="--rule pareto reads frac_of_dsae and the gated "
                         "medians from here (stage3_score_report.py)")
    ap.add_argument("--min-mic-gated", type=float, default=0.50,
                    help="--rule pareto: floor on median |MIC r| within the "
                         ">0.30 band")
    ap.add_argument("--rank-by", default="median_ens_active", choices=RANKABLE)
    ap.add_argument("--min-defined-frac", type=float, default=0.50)
    ap.add_argument("--min-mic-features", type=int, default=100)
    ap.add_argument("--tag", default="", help="pin this config, skip all gates")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.results):
        sys.exit(f"select_stage3_winner: no results table at {args.results} -- "
                 f"run stage3_surrogate_report.py first")

    with open(args.results) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"select_stage3_winner: {args.results} is empty")

    for r in rows:
        r["_rank"] = num(r.get(args.rank_by))
        r["_alive"] = num(r.get("n_alive")) or 0
        r["_defined"] = num(r.get("defined")) or 0
        r["_nmic"] = num(r.get("n_mic_gt_030")) or 0
        r["_dfrac"] = (r["_defined"] / r["_alive"]) if r["_alive"] else 0.0

    # --tag pins a config and skips every gate: the operator has looked at the
    # table and made the call, which is exactly what happened for ex8.
    if args.tag:
        winner = next((r for r in rows if r["config"] == args.tag), None)
        if winner is None:
            sys.exit(f"select_stage3_winner: --tag {args.tag} not in {args.results}")
        rule = f"pinned by --tag (gates not applied)"
        rejected = []
    elif args.rule == "pareto":
        score = {r["config"]: r for r in read_csv_rows(args.score_report)}
        if not score:
            sys.exit(f"select_stage3_winner: --rule pareto needs {args.score_report} "
                     f"-- run stage3_score_report.py first")
        pts = []
        for r in rows:
            sr = score.get(r["config"])
            if not sr:
                continue
            f, e, m = (num(sr.get("frac_of_dsae")), num(sr.get("median_ens_gated")),
                       num(sr.get("median_mic_gated")))
            if None in (f, e, m):
                continue
            r["_frac"], r["_ens_g"], r["_mic_g"] = f, e, m
            pts.append(r)
        if not pts:
            sys.exit("select_stage3_winner: no config carries both frac_of_dsae "
                     "and the gated medians")

        # step 1 -- Pareto frontier: keep what nothing beats on BOTH axes.
        front = [r for r in pts if not any(
            o["_frac"] >= r["_frac"] and o["_ens_g"] >= r["_ens_g"]
            and (o["_frac"] > r["_frac"] or o["_ens_g"] > r["_ens_g"])
            for o in pts)]
        # step 2 -- the band has to be a band of MIC-correlated features.
        keep = [r for r in front if r["_mic_g"] >= args.min_mic_gated]
        if not keep:
            print(f"[select] frontier is {len(front)} configs but none has median "
                  f"|MIC r| in band >= {args.min_mic_gated}", file=sys.stderr)
            sys.exit(3)
        # step 3 -- explainability is floored by the frontier; take the biggest band.
        winner = max(keep, key=lambda r: r["_frac"])
        # Runners-up must come from the set the rule actually considered, or
        # the provenance record names configs the rule threw out.
        contenders = sorted(keep, key=lambda r: -r["_frac"])
        rejected = [{"config": r["config"],
                     "why": ["dominated on (frac_of_dsae, median_ens_gated)"]
                            if r not in front else
                            [f"median |MIC r| in band {r['_mic_g']:.4f} < {args.min_mic_gated}"]}
                    for r in pts if r is not winner]
        rule = (f"max frac_of_dsae on the (frac_of_dsae, median_ens_gated) Pareto "
                f"frontier with median |MIC r| in band >= {args.min_mic_gated} "
                f"[README section 2]")
        print(f"[select] frontier  : {len(front)} of {len(pts)} configs Pareto-efficient; "
              f"{len(keep)} clear median |MIC r| >= {args.min_mic_gated}")
        for r in sorted(front, key=lambda r: -r["_frac"]):
            mark = (" <-- winner" if r is winner
                    else "  (band |MIC r| too low)" if r not in keep else "")
            print(f"         {r['config']:<44} frac {r['_frac']:.4f}  "
                  f"ens_gated {r['_ens_g']:.4f}  mic_gated {r['_mic_g']:.4f}{mark}")
    else:
        eligible, rejected = [], []
        for r in rows:
            why = []
            if r["_rank"] is None:
                why.append(f"{args.rank_by} missing")
            if r["_dfrac"] < args.min_defined_frac:
                why.append(f"defined/alive {r['_dfrac']:.2f} < {args.min_defined_frac}")
            if r["_nmic"] < args.min_mic_features:
                why.append(f"n|MIC r|>0.30 {int(r['_nmic'])} < {args.min_mic_features}")
            (rejected if why else eligible).append(
                {"config": r["config"], "why": why} if why else r)

        if not eligible:
            print(f"[select] NO config passed the gates "
                  f"(defined/alive >= {args.min_defined_frac}, "
                  f"n|MIC r|>0.30 >= {args.min_mic_features}) over {len(rows)} configs.",
                  file=sys.stderr)
            print("[select] Loosen a gate or pin one with --tag. Top 5 by "
                  f"{args.rank_by}:", file=sys.stderr)
            for r in sorted(rows, key=lambda x: -(x["_rank"] or -9))[:5]:
                print(f"         {r['config']:<40} {args.rank_by}={r['_rank']} "
                      f"defined/alive={r['_dfrac']:.2f} n_mic={int(r['_nmic'])}",
                      file=sys.stderr)
            sys.exit(3)

        eligible.sort(key=lambda r: (-(r["_rank"] or -9), -r["_nmic"]))
        top = eligible[0]
        # Tie-break inside 0.005 on the rank metric by MIC-band population.
        band = [r for r in eligible if r["_rank"] is not None
                and top["_rank"] - r["_rank"] <= 0.005]
        winner = max(band, key=lambda r: r["_nmic"]) if len(band) > 1 else top
        rule = (f"max {args.rank_by} among configs with defined/alive >= "
                f"{args.min_defined_frac} and n|MIC r|>0.30 >= {args.min_mic_features}"
                + (f"; tie-broken on n|MIC r|>0.30 within 0.005"
                   if len(band) > 1 else ""))

    tag = winner["config"]
    # Runners-up are ranked on the quantity the active rule actually used, so
    # the list is a shortlist under that rule rather than under the other one.
    runner_key = ("_frac" if args.rule == "pareto" and not args.tag else "_rank")
    runner_label = ("frac_of_dsae" if runner_key == "_frac" else args.rank_by)
    if runner_key == "_frac":
        # Frontier survivors only -- see contenders above.
        runners = contenders[:6]
    else:
        runners = sorted((x for x in rows if x.get(runner_key) is not None),
                         key=lambda x: -x[runner_key])[:6]

    print(f"[select] rule      : {rule}")
    print(f"[select] winner    : {tag}")
    if args.rule == "pareto" and not args.tag:
        print(f"[select] frac_of_dsae = {winner['_frac']:.4f}  "
              f"median_ens_gated = {winner['_ens_g']:.4f}  "
              f"median_mic_gated = {winner['_mic_g']:.4f}")
        print(f"[select] alive {int(winner['_alive'])}  "
              f"defined {int(winner['_defined'])} ({winner['_dfrac']:.2f})  "
              f"n|MIC r|>0.30 {int(winner['_nmic'])}")
    else:
        print(f"[select] {args.rank_by} = {winner['_rank']}  "
              f"alive {int(winner['_alive'])}  defined {int(winner['_defined'])} "
              f"({winner['_dfrac']:.2f})  n|MIC r|>0.30 {int(winner['_nmic'])}")
    if rejected and args.rule == "gates":
        print(f"[select] {len(rejected)} of {len(rows)} configs failed a gate")
    if runner_key == "_rank":
        print(f"[select] top {len(runners)} by {runner_label}:")
        for r in runners:
            mark = " <-- winner" if r["config"] == tag else ""
            print(f"         {r['config']:<44} {r['_rank']:.4f}  "
                  f"d/a {r['_dfrac']:.2f}  n_mic {int(r['_nmic'])}{mark}")

    src = os.path.join(args.hp_dir, "stage3", tag)
    if not os.path.isdir(src):
        sys.exit(f"select_stage3_winner: winner weights not found at {src}")

    if args.dry_run or not args.install:
        print(f"[select] dry run -- would install {src} -> {args.target}")
        print(tag)
        return

    if not args.target:
        sys.exit("select_stage3_winner: --target/SAE_OUTPUT_PATH not set")

    # Archive whatever is installed rather than overwrite it. The current
    # occupant is the ex8 SAE that produced motif_potency_ranking.csv and
    # physchem_potency_ranking.csv (see KEEP_MANIFEST.md); losing its weights
    # would make those two results unreproducible from stage 2 onward.
    if os.path.isdir(args.target) and os.listdir(args.target):
        prev = "unknown"
        meta = os.path.join(args.target, "selected_from.json")
        if os.path.exists(meta):
            try:
                prev = json.load(open(meta)).get("tag", "unknown")
            except (ValueError, OSError):
                pass
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        arch = f"{args.target}__archived_{prev}_{stamp}"
        shutil.move(args.target, arch)
        print(f"[select] archived previous SAE ({prev}) -> {arch}")

    shutil.copytree(src, args.target)
    with open(os.path.join(args.target, "selected_from.json"), "w") as f:
        json.dump({
            "tag": tag,
            "source_dir": os.path.abspath(src),
            "selection_rule": rule,
            "selected_at": datetime.now().isoformat(timespec="seconds"),
            "selected_by": "select_stage3_winner.py over the full 144-cell stage-3 grid",
            "metrics": {k: winner.get(k) for k in
                        ("d_sae", "val_l0", "dead_pct", "n_alive", "defined",
                         "median_ens_active", "median_mic_all", "n_mic_gt_030",
                         "median_ens_gated", "median_mic_gated")},
            "runners_up": [{"config": r["config"], runner_label: r[runner_key],
                            "n_mic_gt_030": int(r["_nmic"])}
                           for r in runners if r["config"] != tag],
        }, f, indent=2)
    print(f"[select] installed {src} -> {args.target}")
    print(tag)


if __name__ == "__main__":
    main()
