#!/usr/bin/env python3
"""Compare stock/refined ESM-C CLS on the SAE test peptides; no label-fit projection."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from mic_label_scale import resolve_mic_scaler, to_neg_log10

BASE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=BASE / "figures/latent_comparison")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stock = BASE.parent / "encoder_baselines/models/esmc_biohub_300m"
    cache = BASE.parent / "biohub300_sae/activations/cls_activations_biohub300.npz"
    dataset = BASE.parent.parent / "mic_pipeline/out/Ecoli_MIC_censored.csv"
    with np.load(cache, allow_pickle=True) as z:
        meta = json.loads(z["meta"].item())
        mask = z["partition"] == 3
        seqs = z["sequence"][mask].astype(str)
        activity = z["activity"][mask]
        after = z["cls"][mask].copy()
    expected = BASE / "runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/best_checkpoint"
    assert Path(meta["model_path"]).resolve() == expected.resolve(), meta
    df = pd.read_csv(dataset).query("partition == 3")
    assert np.array_equal(df.sequence.to_numpy(), seqs)
    assert np.allclose(df.activity, activity)
    max_length = int(meta["max_seq_length"])
    before_file = args.out / "stock_test_cls.npz"
    if before_file.exists():
        with np.load(before_file) as z:
            assert np.array_equal(z["sequence"], seqs)
            assert int(z["max_length"]) == max_length
            assert str(z["model"].item()) == str(stock.resolve())
            before = z["cls"].copy()
    else:
        import torch
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        torch.set_num_threads(8)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: submit run_latent_comparison.sh or explicitly use --device cpu")
        tokenizer = AutoTokenizer.from_pretrained(stock, local_files_only=True)
        model = AutoModelForMaskedLM.from_pretrained(stock, local_files_only=True).to(args.device).eval()
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(seqs), args.batch_size):
                inputs = tokenizer(seqs[i:i + args.batch_size].tolist(), padding=True,
                                   truncation=True, max_length=max_length,
                                   return_tensors="pt").to(args.device)
                outputs = model(**inputs, output_hidden_states=True)
                chunks.append(outputs.hidden_states[-1][:, 0, :].float().cpu().numpy())
                print(f"Stock embeddings: {min(i + args.batch_size, len(seqs))}/{len(seqs)}", flush=True)
        before = np.concatenate(chunks)
        np.savez_compressed(before_file, cls=before, sequence=seqs,
                            max_length=max_length, model=str(stock.resolve()))
        del model
    assert before.shape == after.shape == (len(seqs), 960)
    assert np.isfinite(before).all() and np.isfinite(after).all()
    neglog = to_neg_log10(activity, resolve_mic_scaler(str(dataset)))
    mic = 10.0 ** (-neglog)
    # One centering operation and one PCA basis for both encoder states.
    pca = PCA(n_components=2, svd_solver="full")
    joint = pca.fit_transform(np.concatenate([before, after]))
    coords = [joint[:len(seqs)], joint[len(seqs):]]
    norm = LogNorm(vmin=float(mic.min()), vmax=float(mic.max()))
    titles = ["Before refinement", "After RnC + MLM refinement"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True, sharey=True,
                             layout="constrained")
    order = np.random.default_rng(42).permutation(len(seqs))
    for ax, xy, title in zip(axes, coords, titles):
        dots = ax.scatter(xy[order, 0], xy[order, 1], c=mic[order], cmap="viridis_r",
                          norm=norm, s=15, alpha=0.85, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(f"Joint PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Joint PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    fig.colorbar(dots, ax=axes, label="Observed MIC (µM; logarithmic scale)", shrink=0.88)
    fig.suptitle(f"ESM-C 300M · same {len(seqs):,} test peptides · final-layer CLS", fontsize=13)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"before_after_joint_pca.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame({"sequence": seqs, "partition": 3, "activity": activity,
                  "MIC_uM": mic, "neg_log10_MIC_uM": neglog,
                  "had_inequality": df.had_inequality.to_numpy(),
                  "had_range": df.had_range.to_numpy(),
                  "before_PC1": coords[0][:, 0], "before_PC2": coords[0][:, 1],
                  "after_PC1": coords[1][:, 0], "after_PC2": coords[1][:, 1]}).to_csv(
                      args.out / "test_coordinates.csv", index=False)
    locality = {}
    for name, x in zip(("before", "after"), (before, after)):
        neighbors = NearestNeighbors(n_neighbors=16, metric="cosine").fit(x)
        indices = neighbors.kneighbors(x, return_distance=False)
        indices = np.array([row[row != i][:15] for i, row in enumerate(indices)])
        locality[name] = float(np.abs(neglog[:, None] - neglog[indices]).mean())
    report = {"stock_model": str(stock.resolve()), "refined_cache": str(cache.resolve()),
              "refined_cache_metadata": meta, "n_test": len(seqs), "max_length": max_length,
              "projection": "joint PCA, raw CLS, fitted without MIC labels on both test embedding matrices",
              "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
              "15_cosine_neighbors_mean_abs_log10_MIC_difference": locality,
              "selection_note": "Refined model configuration selected by best test R2; this is descriptive, not independent validation.",
              "censoring_note": "Censored MIC values are plotted at their dataset-assigned values, not as exact uncensored measurements."}
    (args.out / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out / "joint_pca_basis.npz", mean=pca.mean_, components=pca.components_)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
