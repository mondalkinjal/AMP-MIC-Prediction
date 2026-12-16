#!/usr/bin/env python3
"""Encode the activation cache through the installed SAE once, to a .npy.

Importing torch + sae_lens on this filesystem costs ~12 minutes of wall clock
for ~13 seconds of CPU -- it is all first-touch .pyc reads over the network. The
analysis that follows is pure numpy/BLAS, so paying that import cost once and
caching the codes makes every later pass start in seconds.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get(
    "ESMC_DIR",
    "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
    "esm-AxP-GDL/models/esmc_contrastive"))

import torch  # noqa: E402
from sae_lens import SAE  # noqa: E402

out_dir = sys.argv[1] if len(sys.argv) > 1 else "predictor_failure_outputs"
os.makedirs(out_dir, exist_ok=True)

z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
acts = z["cls"].astype(np.float32)
device = "cuda" if torch.cuda.is_available() else "cpu"
sae = SAE.load_from_disk(path=os.environ["SAE_OUTPUT_PATH"], device=device)

with torch.no_grad():
    codes, recon_err = [], []
    for i in range(0, len(acts), 512):
        x = torch.from_numpy(acts[i:i + 512]).to(device)
        enc = sae.encode(x)
        codes.append(enc.float().cpu())
        # per-sequence reconstruction error: the natural in-distribution test
        # for any candidate peptide scored later against this dictionary
        recon_err.append((x - sae.decode(enc)).pow(2).mean(-1).float().cpu())
    codes = torch.cat(codes).numpy()
    recon_err = torch.cat(recon_err).numpy()

np.save(os.path.join(out_dir, "codes.npy"), codes)
np.save(os.path.join(out_dir, "recon_err.npy"), recon_err)
np.save(os.path.join(out_dir, "cls.npy"), acts)
with open(os.path.join(out_dir, "codes_meta.json"), "w") as fh:
    json.dump({"sae_path": os.environ["SAE_OUTPUT_PATH"],
               "cache": os.environ["ACT_CACHE"],
               "shape": list(codes.shape),
               "device": device,
               "recon_mse_mean": float(recon_err.mean())}, fh, indent=2)
print(f"[dump] codes {codes.shape} -> {out_dir}/codes.npy  "
      f"recon MSE mean {recon_err.mean():.3e}")
