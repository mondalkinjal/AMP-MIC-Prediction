#!/usr/bin/env python3
"""Fetch every encoder the frozen-probe baseline sweep needs, into models/.

Each encoder lands in its own directory so the training harness gets weights
*and* tokenizer from the same place — unlike the ESM-C ablation, which could
share one tokenizer across arms because every arm was the same architecture.
ESM2 and ESM++ have different vocabularies, so sharing a tokenizer here would
silently mistokenize.

Run once on a login node (compute nodes have no outbound network):

    python3 download_encoders.py
"""
import json
import os
import shutil
import sys

from huggingface_hub import snapshot_download

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# local dir name -> HF repo id
ENCODERS = {
    "esm2_t6_8M":    "facebook/esm2_t6_8M_UR50D",
    "esm2_t12_35M":  "facebook/esm2_t12_35M_UR50D",
    "esm2_t30_150M": "facebook/esm2_t30_150M_UR50D",
    "esm2_t33_650M": "facebook/esm2_t33_650M_UR50D",
    # ESM-C 300M. Synthyra's ESM++ port is the same repackaging used for the
    # 600M arms, so small-vs-large is a clean parameter-count comparison.
    "esmplusplus_small": "Synthyra/ESMplusplus_small",
    # ESM-C as published by Biohub, i.e. a native transformers architecture
    # (model_type=esmc) rather than Synthyra's trust_remote_code port. Same
    # widths as the ESM++ arms above — 960 and 1152 — so biohub-vs-Synthyra at
    # matched size isolates the packaging from the weights.
    #
    # These need transformers>=4.57 (env ESMC_BioHub); the esmc architecture is
    # absent from the 5.3 in regression_updated, so they cannot be loaded in the
    # same interpreter as the other arms. See arms.tsv.
    "esmc_biohub_300m": "biohub/ESMC-300M",
    "esmc_biohub_600m": "biohub/ESMC-600M",
}

# ESM2 repos carry both a pytorch_model.bin and a model.safetensors; pulling
# only safetensors halves the download and transformers prefers it anyway.
ALLOW = ["*.json", "*.txt", "*.py", "*.model", "*.safetensors", "*.md"]

# Synthyra has since repackaged ESM++ around a "fastplms" runtime whose
# modeling_fastplms.py requires transformers>=5.13 / torch>=2.13; this env is on
# transformers 5.3 / torch 2.8, so loading through it fails outright. The repo
# still ships the original modeling_esm_plusplus.py — byte-identical to the copy
# ESMplusplus_large loads, and the checkpoint's weight keys match it exactly
# (308 tensors for 30 layers vs the large model's 368 for 36, same names). So we
# repoint auto_map at the original.
#
# This is not just a compatibility workaround: it puts ESM-C 300M and ESM-C 600M
# on literally the same modeling code, which is what makes small-vs-large in this
# sweep a parameter-count comparison rather than a runtime comparison.
LEGACY_AUTO_MAP = {
    "esmplusplus_small": {
        "AutoConfig": "modeling_esm_plusplus.ESMplusplusConfig",
        "AutoModel": "modeling_esm_plusplus.ESMplusplusModel",
        "AutoModelForMaskedLM": "modeling_esm_plusplus.ESMplusplusForMaskedLM",
    },
}


def repoint_auto_map(name, dest):
    """Rewrite config.json's auto_map, keeping the original as config.json.orig."""
    want = LEGACY_AUTO_MAP.get(name)
    if not want:
        return
    cfg_path = os.path.join(dest, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg.get("auto_map") == want:
        return
    orig = os.path.join(dest, "config.json.orig")
    if not os.path.exists(orig):
        shutil.copy2(cfg_path, orig)
    cfg["auto_map"] = want
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[fix ] {name}: auto_map -> modeling_esm_plusplus "
          f"(original kept as config.json.orig)", flush=True)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, repo in ENCODERS.items():
        dest = os.path.join(MODELS_DIR, name)
        if os.path.isfile(os.path.join(dest, "config.json")) and any(
            f.endswith(".safetensors") for f in os.listdir(dest)
        ):
            print(f"[skip] {name} already present", flush=True)
        else:
            print(f"[get ] {name} <- {repo}", flush=True)
            snapshot_download(repo_id=repo, local_dir=dest, allow_patterns=ALLOW)
        repoint_auto_map(name, dest)

    print("\n=== contents ===")
    for name in ENCODERS:
        dest = os.path.join(MODELS_DIR, name)
        files = sorted(os.listdir(dest)) if os.path.isdir(dest) else []
        print(f"{name:20s} {files}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
