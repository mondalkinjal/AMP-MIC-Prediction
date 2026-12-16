#!/usr/bin/env python3
"""Validate every baseline arm before submitting: load each encoder, tokenize a
real peptide, run a forward pass, and check the pooled vector's width against
the config's hidden_size.

Following the pattern the SAE arms use: the expensive failure here is a job that
dies twenty minutes in on a tokenizer or kwarg mismatch, and every one of those
is detectable on CPU in seconds.

Only the arms belonging to the *current* conda env are checked — ESM-C (biohub)
needs transformers 4.57's native esmc, which 5.3 does not carry, so no single
interpreter can load every arm. Run it once per env:

    python3 preflight.py                # arms for whichever env is active
    python3 preflight.py --arms all     # try everything, expect failures
"""
import argparse
import json
import os
import sys

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from frozen_probe import config_hidden_size, encoder_forward, load_encoder, pool  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

DB = "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSVS = [
    os.path.join(DB, "mic_pipeline/out/Ecoli_MIC_censored.csv"),
    os.path.join(DB, "mic_pipeline/out/Ecoli_MIC_uncensored.csv"),
]
ARMS_TSV = os.path.join(BASE_DIR, "arms.tsv")

# A real AMP, not a toy string: catches tokenizers that choke on rarer residues.
PROBE_SEQS = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"]


def read_arms():
    """(arm, env, init) triples from arms.tsv, init resolved to an absolute path."""
    arms = []
    with open(ARMS_TSV) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            arm, env, init = (c.strip() for c in line.split("\t") if c.strip())
            if not os.path.isabs(init):
                init = os.path.join(BASE_DIR, init)
            arms.append((arm, env, init))
    return arms


def current_env():
    """Conda env name of the running interpreter, from its prefix."""
    return os.path.basename(os.environ.get("CONDA_PREFIX", "")) or "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="env",
                    help="'env' (default) checks arms for the active conda env; "
                         "'all' checks every arm; or a comma-separated list.")
    args = ap.parse_args()

    ok = True
    env = current_env()
    all_arms = read_arms()

    if args.arms == "env":
        arms = [(a, i) for a, e, i in all_arms if e == env]
        print(f"conda env = {env} — checking {len(arms)} of {len(all_arms)} arms\n")
        if not arms:
            print(f"FAIL  no arms declared for env '{env}' in arms.tsv")
            return 1
    elif args.arms == "all":
        arms = [(a, i) for a, _, i in all_arms]
        print(f"conda env = {env} — checking ALL {len(arms)} arms "
              f"(cross-env failures expected)\n")
    else:
        want = {s.strip() for s in args.arms.split(",")}
        arms = [(a, i) for a, _, i in all_arms if a in want]
        unknown = want - {a for a, _, _ in all_arms}
        if unknown:
            print(f"FAIL  unknown arms: {sorted(unknown)}")
            return 1

    for csv in MIC_CSVS:
        if not os.path.isfile(csv):
            print(f"FAIL  dataset missing: {csv}")
            ok = False
        else:
            with open(csv) as f:
                n_rows = sum(1 for _ in f) - 1
            print(f"PASS  dataset {os.path.basename(csv)} ({n_rows} rows)")
    print()

    for arm, init in arms:
        if not os.path.isdir(init):
            print(f"FAIL  {arm}: init dir missing: {init}")
            ok = False
            continue
        try:
            with open(os.path.join(init, "config.json")) as f:
                cfg_hidden = config_hidden_size(json.load(f))

            tok = AutoTokenizer.from_pretrained(init, trust_remote_code=True)
            enc = tok(PROBE_SEQS, padding=True, truncation=True, max_length=60,
                      return_tensors="pt")
            # CLS pooling reads position 0, so a tokenizer that does not actually
            # prepend <cls> would silently pool a residue instead. ESM2, ESM++ and
            # ESM-C all use id 0 for <cls>; assert rather than trust it.
            assert (enc["input_ids"][:, 0] == tok.cls_token_id).all(), (
                f"<cls> is not at position 0 (got {enc['input_ids'][:, 0].tolist()}, "
                f"cls_token_id={tok.cls_token_id})")
            model, hidden, is_pp = load_encoder(init)
            model.eval()
            with torch.no_grad():
                h = encoder_forward(model, is_pp, enc["input_ids"], enc["attention_mask"])
                v_cls = pool(h, enc["attention_mask"], "cls")
                v_mean = pool(h, enc["attention_mask"], "mean")

            n_params = sum(p.numel() for p in model.parameters())
            assert hidden == cfg_hidden, f"hidden {hidden} != config {cfg_hidden}"
            assert v_cls.shape == (len(PROBE_SEQS), hidden), f"cls shape {v_cls.shape}"
            assert v_mean.shape == (len(PROBE_SEQS), hidden), f"mean shape {v_mean.shape}"
            assert torch.isfinite(v_cls).all() and torch.isfinite(v_mean).all(), "non-finite"
            # cls and mean collapsing to the same vector means pooling is a no-op.
            assert not torch.allclose(v_cls, v_mean), "cls == mean pooling"

            print(f"PASS  {arm:17s} params={n_params:>12,}  hidden={hidden:>4d}  "
                  f"esm++={str(is_pp):5s}  tokens={tuple(enc['input_ids'].shape)}")
            del model
        except Exception as e:
            print(f"FAIL  {arm:17s} {type(e).__name__}: {e}")
            ok = False

    # The probe pulls its head and its data loading from the contrastive study's
    # trainer module, which reaches deep into transformers' internals. That import
    # is the likeliest thing to break in a second env, and it breaks at minute
    # zero of a 48-task array, so check it here rather than there.
    try:
        from cse.trainers_rank_n_contrast import DNNRegressor, load_mic_data  # noqa: F401
        print(f"\nPASS  cse.trainers_rank_n_contrast imports under {env}")
    except Exception as e:
        print(f"\nFAIL  cse.trainers_rank_n_contrast under {env}: {type(e).__name__}: {e}")
        ok = False

    print("\n" + ("ALL CHECKS PASSED — safe to sbatch run_baselines_v2.sh"
                  if ok else "PREFLIGHT FAILED — do not submit"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
