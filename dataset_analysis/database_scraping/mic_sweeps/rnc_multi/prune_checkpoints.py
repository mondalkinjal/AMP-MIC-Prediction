#!/usr/bin/env python3
"""Keep only the most promising best_checkpoint/ dirs while the sweep runs.

288 configs x one saved encoder each is ~380 GB, against ~1.47 TB of group
headroom on a filesystem already at 94% used. Only the winning config per arm is
ever needed (for the downstream probes), so the rest are disposable — but which
one wins is not known until the arm finishes.

So: keep the top-K completed configs per arm by val-probe R2 and delete the
checkpoint of the rest. results.json is never touched, only the multi-GB weights,
so a deleted config keeps its full metrics and can be retrained if it is ever
needed again.

    python3 prune_checkpoints.py --dry-run     # show what would go
    python3 prune_checkpoints.py               # delete (keeps top 2 per arm)
    python3 prune_checkpoints.py --keep 3

Conservative by design: K=2 rather than 1, only completed configs are considered,
and a config still running (no results.json) is never pruned.
"""
import argparse
import json
import os
import shutil

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")


def dir_bytes(p):
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def probe_r2(results_path):
    """This config's val-probe R2 at the best-val-loss epoch, or None.

    The LAST history entry, not the max. The probe now runs once, on the restored
    best-val-loss weights, so history is [pre-training baseline, final] and the
    final entry is the config's score. Ranking by max would reintroduce the
    +0.024-to-+0.057 selection inflation that made the earlier scheme unusable,
    and would pick the stock baseline for any config that trained below it.
    """
    try:
        with open(results_path) as f:
            r = json.load(f)
    except Exception:
        return None
    hist = r.get("history") or []
    if not hist or "R2" not in hist[-1]:
        return None
    return hist[-1]["R2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=2, help="checkpoints to keep per arm")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(RUNS):
        print(f"no runs dir yet: {RUNS}")
        return

    freed = 0
    for arm in sorted(os.listdir(RUNS)):
        arm_dir = os.path.join(RUNS, arm)
        if not os.path.isdir(arm_dir):
            continue
        scored = []
        for tag in sorted(os.listdir(arm_dir)):
            res = os.path.join(arm_dir, tag, "results.json")
            ckpt = os.path.join(arm_dir, tag, "best_checkpoint")
            if not os.path.isdir(ckpt):
                continue
            if not os.path.isfile(res):
                continue          # still running — never touch
            r2 = probe_r2(res)
            if r2 is None:
                continue
            scored.append((r2, tag, ckpt))
        if not scored:
            continue
        scored.sort(reverse=True)
        keep, drop = scored[:args.keep], scored[args.keep:]
        print(f"{arm}: {len(scored)} completed, keeping {len(keep)} "
              f"(best R2={keep[0][0]:.4f} @ {keep[0][1]})")
        for r2, tag, ckpt in drop:
            n = dir_bytes(ckpt)
            freed += n
            print(f"    {'would remove' if args.dry_run else 'removing'} "
                  f"{tag} (R2={r2:.4f}, {n / 1e9:.1f} GB)")
            if not args.dry_run:
                shutil.rmtree(ckpt, ignore_errors=True)

    print(f"\n{'would free' if args.dry_run else 'freed'}: {freed / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
