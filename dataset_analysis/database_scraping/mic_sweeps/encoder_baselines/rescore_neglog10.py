#!/usr/bin/env python3
"""Convert already-written results.json / best_metrics.json to -log10(MIC/uM).

    python3 rescore_neglog10.py --dry-run          # report what would change
    python3 rescore_neglog10.py                    # rewrite in place (.bak kept)
    python3 rescore_neglog10.py --roots runs_v2    # limit the sweep

Why this is a rewrite and not a rerun. The MIC CSVs store `activity` as
-log10(MIC/uM) min-max squashed onto [0, 1] (mic_pipeline/build_dataset.py:252),
so every metric written before the units change lives in that squashed space.
The map back is affine with positive scale:

    -log10(MIC_uM) = activity * span + min,     span = max - min

which pins down exactly how each metric moves and makes a retrain unnecessary:

    R2, PCC     invariant           (unchanged, to the last bit)
    MSE         x span**2
    RMSE, MAE   x span

Selection is likewise untouched: every run in these trees picked its epoch by
val MSE or by test R2, and neither argmin moves under a positive rescale. So the
converted files describe the same models and the same chosen epochs as before.

MAE and median_fold_error cannot be backfilled — they were never computed and
are not recoverable from a summary statistic — so converted entries carry
`"backfilled": true` and omit them. Runs made after this change compute them
directly and also drop a test_predictions.npz, so no future metric will need a
script like this one.

The scaler is chosen per file, not globally: the builds have different spans
(censored 7.408, uncensored 6.837, the legacy all-sources build 9.206 log units)
and mixing them up would silently misscale a whole arm. Where a run recorded its
`mic_csv` that field is used; the contrastive trainers never recorded one, so
those fall back to PATH_RULES below, which encode the MIC_CSV each launcher
actually set. A file matching neither is skipped, never guessed.
"""
import argparse
import json
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SWEEPS_DIR = os.path.dirname(BASE_DIR)
ESMC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
            "esm-AxP-GDL/models/esmc_contrastive")
sys.path.insert(0, ESMC_DIR)

from cse.mic_label_scale import NEG_LOG10_UNITS, resolve_mic_scaler  # noqa: E402

# Both trees that hold scored runs: every mic_sweeps subtree (encoder_baselines,
# censored/, uncensored/, rnc_multi/) and the contrastive project (hp_search/).
DEFAULT_ROOTS = [SWEEPS_DIR, ESMC_DIR]

MIC_OUT = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/"
           "database_scraping/mic_pipeline/out")
CENSORED = os.path.join(MIC_OUT, "Ecoli_MIC_censored.csv")
UNCENSORED = os.path.join(MIC_OUT, "Ecoli_MIC_uncensored.csv")
LEGACY = os.path.join(ESMC_DIR, "Ecoli_all_sources_partition3.csv")

# The encoder_baselines harnesses record `mic_csv` in results.json, so their span
# is read straight off the file. The contrastive trainers never did, so for those
# the dataset has to come from where the launcher put the output. Each rule below
# is the MIC_CSV its launcher actually set; first match wins, and anything that
# matches nothing is skipped loudly rather than guessed at. Getting this wrong is
# a silent 8% error in RMSE (censored span 7.408 vs uncensored 6.837), which is
# why it is a table and not a single fallback constant.
PATH_RULES = [
    (os.sep + "mic_sweeps" + os.sep + "uncensored" + os.sep, UNCENSORED),  # run_sweep_uncensored.sh:24
    (os.sep + "mic_sweeps" + os.sep + "censored" + os.sep, CENSORED),      # run_sweep_censored.sh:27
    (os.sep + "rnc_multi" + os.sep, CENSORED),                             # run_rnc_sweep.sh:77
    (os.sep + "hp_search" + os.sep, LEGACY),                               # train_rank_n_contrast.py:46
]

TARGET_NAMES = ("results.json", "best_metrics.json")


def infer_csv(path, blob):
    """Which MIC build produced this file, and how we know."""
    if isinstance(blob, dict) and blob.get("mic_csv"):
        return blob["mic_csv"], "recorded"
    for needle, csv in PATH_RULES:
        if needle in path:
            return csv, "by path"
    return None, "unknown"


def is_metric_dict(d):
    """A leaf holding regression scores, as written by any harness in this study."""
    return isinstance(d, dict) and "MSE" in d and "RMSE" in d and "R2" in d


def convert_metrics(d, span):
    """Rescale one metric dict in place. Idempotent: stamped dicts are skipped."""
    if d.get("units") == NEG_LOG10_UNITS:
        return False
    mse_scaled = float(d["MSE"])
    d["scaled"] = {"MSE": mse_scaled, "RMSE": float(d["RMSE"])}
    d["MSE"] = mse_scaled * span * span
    d["RMSE"] = float(d["RMSE"]) * span
    if "MAE" in d:                      # not written by any pre-change harness
        d["MAE"] = float(d["MAE"]) * span
    d["units"] = NEG_LOG10_UNITS
    d["label_span_log10"] = span
    d["backfilled"] = True
    return True


def walk(node, span, counter):
    """Rescale every metric dict anywhere in the tree (val/test/history/...)."""
    if is_metric_dict(node):
        if convert_metrics(node, span):
            counter[0] += 1
        return                          # metric dicts do not nest
    if isinstance(node, dict):
        for v in node.values():
            walk(v, span, counter)
    elif isinstance(node, list):
        for v in node:
            walk(v, span, counter)


def rename_train_mse(blob):
    """train_MSE was never in label units — it is the raw training loss.

    Renamed rather than scaled so it cannot be read as a log-unit number, and so
    it matches what the updated harnesses now emit.
    """
    n = 0
    if isinstance(blob, dict):
        if "train_MSE" in blob and "train_MSE_scaled" not in blob:
            blob["train_MSE_scaled"] = blob.pop("train_MSE")
            n += 1
        for v in blob.values():
            n += rename_train_mse(v)
    elif isinstance(blob, list):
        for v in blob:
            n += rename_train_mse(v)
    return n


def find_files(roots):
    out = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, names in os.walk(root):
            for n in names:
                if n in TARGET_NAMES:
                    out.append(os.path.join(dirpath, n))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-backup", action="store_true",
                    help="Skip the .bak copy. The conversion is exact and idempotent, "
                         "but the backup is the only way back to the published numbers.")
    args = ap.parse_args()

    files = find_files(args.roots)
    print(f"found {len(files)} metric files under {len(args.roots)} root(s)\n")

    scalers, changed, skipped, failed, guessed = {}, 0, 0, 0, 0
    for path in files:
        try:
            with open(path) as f:
                blob = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"  [fail] {path}: {e}")
            failed += 1
            continue

        csv, how = infer_csv(path, blob)
        if csv is None:
            print(f"  [skip] {path}: no mic_csv recorded and no path rule matches; "
                  f"cannot tell which MIC build this is")
            failed += 1
            continue
        if how == "by path":
            guessed += 1
        if csv not in scalers:
            try:
                scalers[csv] = resolve_mic_scaler(csv)
            except (FileNotFoundError, ValueError) as e:
                print(f"  [fail] {path}: {e}")
                failed += 1
                continue
        span = scalers[csv]["span"]

        counter = [0]
        walk(blob, span, counter)
        renamed = rename_train_mse(blob)
        if not counter[0] and not renamed:
            skipped += 1
            continue

        if isinstance(blob, dict) and "results.json" in path:
            blob.setdefault("metric_units", NEG_LOG10_UNITS)
            blob.setdefault("mic_scaler", scalers[csv])

        rel = os.path.relpath(path, SWEEPS_DIR)
        print(f"  {'[dry] ' if args.dry_run else ''}{rel}: "
              f"{counter[0]} metric dict(s) x span={span:.4f}"
              f"{'  [' + os.path.basename(csv) + ' ' + how + ']' if how == 'by path' else ''}")
        if not args.dry_run:
            if not args.no_backup and not os.path.exists(path + ".bak"):
                shutil.copy2(path, path + ".bak")
            with open(path, "w") as f:
                json.dump(blob, f, indent=2)
        changed += 1

    print(f"\n{'would convert' if args.dry_run else 'converted'}: {changed}"
          f" | already in -log10: {skipped} | failed: {failed}")
    if guessed:
        print(f"{guessed} file(s) recorded no mic_csv; dataset taken from the output "
              f"path via PATH_RULES")
    if changed and not args.dry_run and not args.no_backup:
        print("originals kept alongside as *.bak")


if __name__ == "__main__":
    main()
