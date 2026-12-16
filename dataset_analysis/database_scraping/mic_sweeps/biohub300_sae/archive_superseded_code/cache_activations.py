#!/usr/bin/env python3
"""Stage 0 -- dump CLS activations from the esmc_biohub_300m RnC winner.

Why this stage exists at all is in env.sh: the encoder needs transformers 4.57
(ESMC_BioHub) and sae_lens needs transformers 5.3 (regression_updated), so the
two halves of the old censored_sae chain cannot share a process. Caching the
activations is the seam.

The cache is exact, not an approximation. training_SAE.ESMJumpReLURunner and
analyse_SAE.SAEFeatureAnalyzer both compute the same thing:

    outputs = model(**tokenizer(seqs, padding=True, truncation=True,
                                max_length=128), output_hidden_states=True)
    cls = outputs.hidden_states[-1][:, 0, :]

under torch.no_grad() on a model in eval(), with the encoder frozen for the
whole chain. That is a pure function of the sequence, so computing it once for
all 10,415 rows and reusing the matrix reproduces what streaming would have
produced. It is also what makes a hyperparameter sweep affordable: the ESM
forward passes dominate SAE training cost, and this pays them once instead of
once per config.

Padding is per batch, as in both originals. Attention masking makes the CLS row
invariant to how much padding shares its batch, so batch composition does not
change the cached values beyond fp32 rounding -- --verify-invariance checks
exactly that and prints the observed deviation.

Written in CSV row order, with partition and sequence alongside, so a consumer
slicing `df[df.partition == p]` gets rows in the same order the streaming code
would have produced.

Usage:
    python3 cache_activations.py --model <ckpt> --dataset <csv> --out <npz>
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

# Matches training_SAE.ESMJumpReLUSAERunnerConfig.max_seq_length and
# analyse_SAE.extract_sae_features's max_length. Longest peptide here is 204
# residues, so this does truncate a handful -- as it did in the censored run.
MAX_SEQ_LENGTH = 128


def config_hidden_size(cfg):
    """Width of the encoder from its config dict, whatever the key is called.

    Lifted from encoder_baselines/frozen_probe.py: native transformers ESM-C
    says d_model and defines no hidden_size alias, unlike ESM2 and ESM++.
    """
    for key in ("hidden_size", "d_model"):
        if cfg.get(key):
            return cfg[key]
    raise KeyError(f"config has neither hidden_size nor d_model: {sorted(cfg)}")


def cls_batch(model, tokenizer, seqs, device):
    inputs = tokenizer(seqs, padding=True, truncation=True,
                       max_length=MAX_SEQ_LENGTH, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        return outputs.hidden_states[-1][:, 0, :].float().cpu()


def verify_invariance(model, tokenizer, seqs, device):
    """CLS must not depend on what else shares the batch.

    Runs the same 8 short sequences alone, then padded out by a 204-residue
    peptide, and reports the max abs deviation. A real dependence (a missing
    attention mask, say) shows up here as a deviation orders of magnitude above
    fp32 noise.
    """
    short = seqs[:8]
    longest = max(seqs, key=len)
    alone = cls_batch(model, tokenizer, short, device)
    padded = cls_batch(model, tokenizer, short + [longest], device)[:8]
    dev = (alone - padded).abs().max().item()
    scale = alone.abs().max().item()
    print(f"[preflight] batch-composition invariance: max|delta| = {dev:.3e} "
          f"(activation scale {scale:.3e}, relative {dev / max(scale, 1e-12):.3e})",
          flush=True)
    return dev, scale


def verify_head_equivalence(model, model_path, tokenizer, seqs, device):
    """hidden_states[-1] off ESMCForMaskedLM == last_hidden_state off ESMCModel.

    The SAE scripts read the trunk through the MaskedLM class; the Campaign B
    probes read it through AutoModel. If those disagree, every number here is
    on a different representation than the 0.6318 the encoder was chosen for.
    """
    trunk = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
    trunk.eval()
    inputs = tokenizer(seqs[:16], padding=True, truncation=True,
                       max_length=MAX_SEQ_LENGTH, return_tensors="pt").to(device)
    with torch.no_grad():
        mlm_cls = model(**inputs, output_hidden_states=True).hidden_states[-1][:, 0, :].float()
        trunk_cls = trunk(**inputs).last_hidden_state[:, 0, :].float()
    dev = (mlm_cls - trunk_cls).abs().max().item()
    print(f"[preflight] MaskedLM hidden_states[-1] vs AutoModel last_hidden_state: "
          f"max|delta| = {dev:.3e}", flush=True)
    del trunk
    torch.cuda.empty_cache()
    return dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--verify-invariance", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.overwrite:
        sys.exit(f"cache_activations.py: refusing to overwrite {args.out} "
                 f"(pass --overwrite)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(args.model, "config.json")) as f:
        raw_cfg = json.load(f)
    d_model = config_hidden_size(raw_cfg)

    print(f"[cache] model      : {args.model}", flush=True)
    print(f"[cache] arch       : {raw_cfg.get('architectures')} "
          f"model_type={raw_cfg.get('model_type')} d_model={d_model}", flush=True)
    print(f"[cache] device     : {device} "
          f"({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})", flush=True)
    print(f"[cache] torch      : {torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model, trust_remote_code=True).to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[cache] params     : {n_params:,}", flush=True)

    df = pd.read_csv(args.dataset)
    seqs = df["sequence"].tolist()
    if df["sequence"].duplicated().any():
        # Downstream lookup is by sequence string; duplicates would make it
        # ambiguous. The censored build has none, so this is a guard, not a case.
        sys.exit("cache_activations.py: dataset has duplicate sequences")
    print(f"[cache] dataset    : {args.dataset} ({len(seqs)} rows, "
          f"partitions {sorted(df['partition'].unique().tolist())})", flush=True)

    checks = {}
    if args.verify_invariance:
        dev, scale = verify_invariance(model, tokenizer, seqs, device)
        checks["batch_invariance_max_abs_delta"] = dev
        checks["batch_invariance_activation_scale"] = scale
        checks["mlm_vs_automodel_max_abs_delta"] = verify_head_equivalence(
            model, args.model, tokenizer, seqs, device)

    t0 = time.time()
    chunks = []
    for i in range(0, len(seqs), args.batch_size):
        chunks.append(cls_batch(model, tokenizer, seqs[i:i + args.batch_size], device))
        if (i // args.batch_size) % 20 == 0:
            print(f"[cache]   {i + len(chunks[-1])}/{len(seqs)}", flush=True)
    cls = torch.cat(chunks).numpy().astype(np.float32)
    elapsed = time.time() - t0

    assert cls.shape == (len(seqs), d_model), f"unexpected cache shape {cls.shape}"
    print(f"[cache] activations: {cls.shape} in {elapsed:.1f}s  "
          f"mean {cls.mean():.4f}  std {cls.std():.4f}  "
          f"norm {np.linalg.norm(cls, axis=1).mean():.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        cls=cls,
        sequence=np.array(seqs, dtype=object),
        partition=df["partition"].to_numpy(),
        activity=df["activity"].to_numpy(),
        meta=json.dumps({
            "model_path": os.path.abspath(args.model),
            "dataset": os.path.abspath(args.dataset),
            "d_model": int(d_model),
            "encoder_params": int(n_params),
            "max_seq_length": MAX_SEQ_LENGTH,
            "batch_size": args.batch_size,
            "pooling": "cls (hidden_states[-1][:, 0, :])",
            "torch": torch.__version__,
            "device": device,
            "checks": checks,
        }),
    )
    print(f"[cache] wrote {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
