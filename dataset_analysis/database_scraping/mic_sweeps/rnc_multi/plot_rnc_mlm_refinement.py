#!/usr/bin/env python3
"""Plot test-peptide CLS embeddings before and after RnC+MLM refinement."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mic-latent-zoom-mpl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "8")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from sklearn.decomposition import PCA
from mic_label_scale import resolve_mic_scaler, to_neg_log10

BASE = Path(__file__).resolve().parent
OUT = BASE / "figures/latent_comparison"
STOCK = BASE.parent / "encoder_baselines/models/esmc_biohub_300m"
REFINED = BASE / "runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/best_checkpoint"
SAE_CACHE = BASE.parent / "biohub300_sae/activations/cls_activations_biohub300.npz"
DATA = BASE.parent.parent / "mic_pipeline/out/Ecoli_MIC_censored.csv"
MAX_LENGTH = 128


def embeddings(model_path, cache_path, sequences, device, batch_size):
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as z:
            meta = json.loads(z["meta"].item()) if "meta" in z else {
                "model_path": z["model"].item(), "max_seq_length": z["max_length"].item()}
            mask = z["partition"] == 3 if "partition" in z else slice(None)
            if (Path(meta["model_path"]).resolve() != model_path.resolve()
                    or meta["max_seq_length"] != MAX_LENGTH
                    or not np.array_equal(z["sequence"][mask].astype(str), sequences)):
                raise ValueError(f"Cache does not match model, sequences or context: {cache_path}")
            return z["cls"][mask].copy()

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(model_path, local_files_only=True).to(device).eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            inputs = tokenizer(sequences[start:start + batch_size].tolist(), padding=True,
                               truncation=True, max_length=MAX_LENGTH,
                               return_tensors="pt").to(device)
            result = model(**inputs, output_hidden_states=True)
            chunks.append(result.hidden_states[-1][:, 0, :].float().cpu().numpy())
    values = np.concatenate(chunks)
    np.savez_compressed(cache_path, cls=values, sequence=sequences,
                        model=str(model_path.resolve()), max_length=MAX_LENGTH)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA).query("partition == 3")
    sequences = df.sequence.to_numpy(dtype=str)
    before = embeddings(STOCK, OUT / "stock_test_cls.npz", sequences, args.device, args.batch_size)
    after_cache = SAE_CACHE if SAE_CACHE.exists() else OUT / "refined_test_cls.npz"
    after = embeddings(REFINED, after_cache, sequences, args.device, args.batch_size)
    if before.shape != after.shape or not np.isfinite([before, after]).all():
        raise ValueError("Embeddings must have matching shapes and finite values")
    mic = 10.0 ** -to_neg_log10(df.activity.to_numpy(), resolve_mic_scaler(str(DATA)))
    xy = PCA(n_components=2, svd_solver="full").fit_transform(np.concatenate([before, after]))
    order = np.random.default_rng(42).permutation(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
    # Shared PCA basis and MIC colors; independent axis limits zoom each panel.
    for ax, points, title in zip(axes, np.split(xy, 2), ("Before refinement", "After refinement")):
        dots = ax.scatter(points[order, 0], points[order, 1], c=mic[order],
                          cmap="viridis_r", norm=LogNorm(mic.min(), mic.max()),
                          s=15, alpha=0.85, linewidths=0, rasterized=True)
        ax.set(title=title, xlabel="PC1", ylabel="PC2")
        ax.margins(0.07)
        ax.spines[["top", "right"]].set_visible(False)
    fig.colorbar(dots, ax=axes, label="MIC (µM)", shrink=0.88)
    for extension in ("png", "pdf"):
        path = OUT / f"rnc_mlm_refinement.{extension}"
        fig.savefig(path, dpi=300)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
