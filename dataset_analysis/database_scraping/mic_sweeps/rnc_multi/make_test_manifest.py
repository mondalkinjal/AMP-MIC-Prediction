#!/usr/bin/env python3
"""Build the manifest of RnC checkpoints that still exist and can be test-scored.

The sweep saves one best_checkpoint/ per config (the encoder restored to its
best-val-loss epoch), but prune_checkpoints.py deletes all but the top-K per arm
to stay inside the disk budget. So the set of configs that CAN be test-scored is
whatever survives at the moment this runs -- not the full 288.

Re-run this any time; it rediscovers what is on disk. Each line is:

    <arm>\t<tag>\t<env>\t<ckpt_dir>\t<val_r2>

val_r2 is the config's own val-probe R2 (the LAST history entry, matching
prune_checkpoints.probe_r2), carried along so the downstream comparison table
can show val and test side by side without re-reading every results.json.
"""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
ARMS = os.path.join(BASE, "..", "encoder_baselines", "arms.tsv")
OUT = os.path.join(BASE, "test_manifest.tsv")


def arm_envs():
    """arm -> conda env, from the same arms.tsv the sweep itself reads."""
    envs = {}
    with open(ARMS) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                envs[parts[0]] = parts[1]
    return envs


def val_r2(results_path):
    """Last history entry = probe on the restored best-val-loss weights.

    Deliberately NOT max(history): history is [pre-training baseline, final],
    and taking the max would report the stock baseline for any config that
    trained below it.
    """
    try:
        with open(results_path) as f:
            hist = json.load(f).get("history") or []
        return hist[-1]["R2"] if hist and "R2" in hist[-1] else None
    except Exception:
        return None


def main():
    envs = arm_envs()
    rows = []
    for arm in sorted(os.listdir(RUNS)):
        arm_dir = os.path.join(RUNS, arm)
        if not os.path.isdir(arm_dir):
            continue
        for tag in sorted(os.listdir(arm_dir)):
            ckpt = os.path.join(arm_dir, tag, "best_checkpoint")
            res = os.path.join(arm_dir, tag, "results.json")
            if not os.path.isdir(ckpt) or not os.path.isfile(res):
                continue
            if not os.path.isfile(os.path.join(ckpt, "config.json")):
                continue          # half-written checkpoint, skip
            v = val_r2(res)
            if v is None:
                continue
            rows.append((arm, tag, envs.get(arm, "regression_updated"), ckpt, v))

    with open(OUT, "w") as f:
        for r in rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.6f}\n")

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r[0], 0)
        by_arm[r[0]] += 1
    print(f"wrote {OUT}: {len(rows)} checkpoints")
    for arm, n in sorted(by_arm.items()):
        print(f"  {arm}: {n}")


if __name__ == "__main__":
    main()
