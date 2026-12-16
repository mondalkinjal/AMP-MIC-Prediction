#!/usr/bin/env python3
"""Regenerate held-out test predictions for one already-scored sweep cell.

The sweep never wrote test_predictions.npz — that np.savez was added to
frozen_probe.py after the 288 cells had already run. Everything needed to
reproduce the predictions exactly is still on disk, though: the val-selected
encoder (best_checkpoint/) and the val-selected head (test_score/best_head.pt).
So this re-embeds the test split and replays the head, rather than retraining
anything.

The printed R2 is the check: it must reproduce
test_score/results.json:selected_by_val.test.R2. Small drift (<1e-3) is expected
when this runs on CPU, since the sweep embedded under bf16 autocast on an H100.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ENC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/"
           "database_scraping/mic_sweeps/encoder_baselines")
ESMC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
            "esm-AxP-GDL/models/esmc_contrastive")
sys.path.insert(0, ENC_DIR)
sys.path.insert(0, ESMC_DIR)

# Same code paths the sweep used, so the embedding and the label space match.
from frozen_probe import embed_split, load_encoder  # noqa: E402
from cse.mic_label_scale import (  # noqa: E402
    NEG_LOG10_UNITS, regression_metrics, to_neg_log10,
)
from cse.trainers_rank_n_contrast import DNNRegressor, load_mic_data  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


class EmbedArgs:
    """Only the fields embed_split() reads."""
    def __init__(self, embed_batch_size, max_seq_length, pooling):
        self.embed_batch_size = embed_batch_size
        self.max_seq_length = max_seq_length
        self.pooling = pooling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True,
                    help="runs/<arm>/<tag> — must hold best_checkpoint/ and test_score/")
    ap.add_argument("--mic_csv", default=("/scratch/zt1/project/energybio/user/kinjal14/"
                                          "AMP_Discovery/dataset_analysis/database_scraping/"
                                          "mic_pipeline/out/Ecoli_MIC_censored.csv"))
    ap.add_argument("--out", default=None, help="default: <run_dir>/test_score/test_predictions.npz")
    ap.add_argument("--embed_batch_size", type=int, default=64)
    ap.add_argument("--max_seq_length", type=int, default=60)
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    ap.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 64])
    ap.add_argument("--dropout", type=float, default=0.3)
    args = ap.parse_args()

    ckpt = os.path.join(args.run_dir, "best_checkpoint")
    test_dir = os.path.join(args.run_dir, "test_score")
    head_path = os.path.join(test_dir, "best_head.pt")
    out_path = args.out or os.path.join(test_dir, "test_predictions.npz")
    for p in (ckpt, test_dir, head_path):
        if not os.path.exists(p):
            raise SystemExit(f"missing: {p}")

    with open(os.path.join(test_dir, "results.json")) as f:
        reported = json.load(f)["selected_by_val"]["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    print(f"device={device}", flush=True)

    mic_df = load_mic_data(csv_file_path=args.mic_csv,
                           output_dir=os.path.join(test_dir, "mic_data_logs"))
    scaler = mic_df.attrs["mic_scaler"]
    test_df = mic_df[mic_df["partition"] == 3].reset_index(drop=True)
    seqs = test_df["sequence"].tolist()
    y_true_scaled = test_df["activity"].values.astype(np.float32)
    print(f"test n={len(seqs)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    encoder, hidden_size, is_pp = load_encoder(ckpt)
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    X = embed_split(encoder, is_pp, tokenizer, seqs, device,
                    EmbedArgs(args.embed_batch_size, args.max_seq_length, args.pooling),
                    amp_dtype)
    print(f"embedded {tuple(X.shape)} in {time.time() - t0:.1f}s", flush=True)
    del encoder

    head = DNNRegressor(input_dim=hidden_size, hidden_dims=args.hidden_dims,
                        dropout=args.dropout).to(device)
    head.load_state_dict({k: v.to(device) for k, v in torch.load(head_path, map_location=device).items()})
    head.eval()
    with torch.no_grad():
        y_pred_scaled = head(X.to(device)).squeeze(-1).float().cpu().numpy()

    m = regression_metrics(y_true_scaled, y_pred_scaled, scaler)
    print(f"\nreproduced: R2={m['R2']:.4f} PCC={m['PCC']:.4f} RMSE={m['RMSE']:.4f} "
          f"MAE={m['MAE']:.4f} fold={m['median_fold_error']:.2f}x")
    # rescore_neglog10.py backfilled these entries and does not carry every key,
    # so print whatever is there rather than assuming the full metric dict.
    print("reported  : " + " ".join(
        f"{k}={reported[k]:.4f}" for k in ("R2", "PCC", "RMSE", "MAE") if k in reported)
        + (f" fold={reported['median_fold_error']:.2f}x" if "median_fold_error" in reported else ""))
    print(f"dR2={m['R2'] - reported['R2']:+.6f}")

    np.savez(out_path,
             sequence=np.array(seqs, dtype=object),
             y_true=to_neg_log10(y_true_scaled, scaler),
             y_pred=to_neg_log10(y_pred_scaled, scaler),
             had_inequality=test_df["had_inequality"].values.astype(bool),
             had_range=test_df["had_range"].values.astype(bool),
             n_observations=test_df["n_observations"].values,
             units=NEG_LOG10_UNITS,
             metrics=json.dumps(m))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
