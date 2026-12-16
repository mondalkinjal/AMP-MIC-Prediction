#!/usr/bin/env python3
"""End-to-end MSE regression finetuning of ESM++ large (ESMC-600M) on MIC.

This is the ablation harness: the ONLY thing that differs between arms is
`--init`, the encoder weights we start from.

  arm "baseline"    --init ESMplusplus_large
                    off-the-shelf ESM++/ESMC, no contrastive, no MLM
  arm "rnc_mlm"     --init hp_search/runs/<best>/best_checkpoint
                    the encoder after Rank-N-Contrast + auxiliary MLM training

Everything downstream is identical by construction: same tokenizer, same CLS
pooling, same DNNRegressor head architecture as the frozen probe in
cse/trainers_rank_n_contrast.py, same optimizer/schedule/seed/epochs. The whole
stack (encoder + head) is trained with MSE — no frozen layers.

Protocol. Each epoch scores the validation partition only. The epoch with the
lowest validation MSE is selected, its weights are restored, and the test
partition is then scored exactly once. The test set is never evaluated during
training and is never used to select an epoch, a hyperparameter, or a stopping
point — so there is no best-by-test number recorded anywhere.
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup

from cse.mic_label_scale import NEG_LOG10_UNITS, regression_metrics
from cse.trainers_rank_n_contrast import DNNRegressor, load_mic_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Default dataset kept for backwards compatibility; --mic_csv overrides it so the
# same harness can be pointed at the censored/uncensored builds under
# mic_pipeline/out/ without forking the script.
MIC_CSV_PATH = os.path.join(BASE_DIR, "Ecoli_all_sources_partition3.csv")
MIC_LOGS_DIR = os.path.join(BASE_DIR, "mic_data_logs")
# Tokenizer is untouched by contrastive/MLM training; loading it from one place
# for every arm guarantees byte-identical tokenization across the ablation.
TOKENIZER_DIR = os.path.join(BASE_DIR, "ESMplusplus_large")


class MICRegressionDataset(Dataset):
    def __init__(self, df, tokenizer, max_seq_length):
        self.seqs = df["sequence"].tolist()
        self.labels = df["activity"].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return self.seqs[idx], self.labels[idx]


class Collator:
    def __init__(self, tokenizer, max_seq_length):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, batch):
        seqs, labels = zip(*batch)
        enc = self.tokenizer(
            list(seqs),
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.float)
        return enc


class ESMRegressor(nn.Module):
    """ESM++ encoder + the probe's DNN head on the CLS token.

    freeze_encoder=False -> the whole stack trains (the e2e arms).
    freeze_encoder=True  -> the trunk is fixed and only the head trains, i.e. the
                            frozen linear-probe setting the contrastive sweep used
                            to score its checkpoints.
    """

    def __init__(self, init_path, hidden_dims, dropout, freeze_encoder=False):
        super().__init__()
        self.encoder = AutoModelForMaskedLM.from_pretrained(init_path, trust_remote_code=True)
        hidden_size = self.encoder.config.hidden_size
        self.head = DNNRegressor(input_dim=hidden_size, hidden_dims=hidden_dims, dropout=dropout)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        # A frozen trunk stays in eval mode even inside model.train(), so encoder
        # dropout is off and the CLS embedding for a given sequence is fixed —
        # exactly the "extract embeddings once, fit a probe" setting.
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, input_ids, attention_mask):
        # compute_logits=False skips the 64-way vocab projection we don't need.
        if self.freeze_encoder:
            with torch.no_grad():
                out = self.encoder(
                    input_ids=input_ids, attention_mask=attention_mask, compute_logits=False
                )
            cls = out.last_hidden_state[:, 0].detach()
        else:
            out = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask, compute_logits=False
            )
            cls = out.last_hidden_state[:, 0]
        return self.head(cls).squeeze(-1)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    preds, golds = [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch["input_ids"], batch["attention_mask"])
        preds.append(out.float().cpu().numpy())
        golds.append(labels.numpy())
    return np.concatenate(preds), np.concatenate(golds)


def metrics(y_true, y_pred, scaler):
    """Scores in -log10(MIC/uM), not the CSV's squashed [0,1] `activity`.

    This file's published ESM++ ablation numbers are R2 and PCC, and both are
    invariant under the affine un-squashing, so they are unchanged to the last
    bit — as is the val-MSE argmin that selects the reported epoch. Only MSE and
    RMSE move (by span**2 and span), which is the point: they now read in log
    units instead of fractions of the dataset's dynamic range.
    """
    return regression_metrics(y_true, y_pred, scaler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="Encoder weights to start from.")
    ap.add_argument("--arm", required=True, help="Short name for this ablation arm.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--mic_csv", default=MIC_CSV_PATH,
                    help="MIC dataset CSV (needs sequence/activity/partition columns).")
    ap.add_argument("--mic_logs_dir", default=MIC_LOGS_DIR,
                    help="Where the dataset validator writes its audit logs.")
    ap.add_argument("--num_train_epochs", type=int, default=50)
    ap.add_argument("--per_device_train_batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--encoder_lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--max_seq_length", type=int, default=60)
    ap.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 64])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--freeze_encoder", action="store_true",
                    help="Fix the trunk and train only the DNN head (frozen probe).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--save_best_checkpoint", action="store_true",
                    help="Persist the best-val encoder+head (~2.3 GB). Off by default.")
    args = ap.parse_args()

    # Fail before we spend a minute pulling 2.3 GB of encoder weights off disk.
    if not os.path.isfile(args.mic_csv):
        raise SystemExit(f"--mic_csv does not exist: {args.mic_csv}")
    if not os.path.exists(args.init):
        raise SystemExit(f"--init does not exist: {args.init}")

    os.makedirs(args.output_dir, exist_ok=True)
    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None

    print(f"=== arm={args.arm} | init={args.init} ===", flush=True)
    print(f"    dataset={args.mic_csv}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)

    # Same loader/filtering/partitioning the contrastive pipeline used.
    mic_df = load_mic_data(csv_file_path=args.mic_csv, output_dir=args.mic_logs_dir)
    scaler = mic_df.attrs["mic_scaler"]
    train_df = mic_df[mic_df["partition"] == 1].reset_index(drop=True)
    val_df = mic_df[mic_df["partition"] == 2].reset_index(drop=True)
    test_df = mic_df[mic_df["partition"] == 3].reset_index(drop=True)
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}", flush=True)

    collate = Collator(tokenizer, args.max_seq_length)
    train_loader = DataLoader(
        MICRegressionDataset(train_df, tokenizer, args.max_seq_length),
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=True,  # head has BatchNorm1d; a trailing batch of 1 would crash it
    )
    val_loader = DataLoader(
        MICRegressionDataset(val_df, tokenizer, args.max_seq_length),
        batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(
        MICRegressionDataset(test_df, tokenizer, args.max_seq_length),
        batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)

    model = ESMRegressor(args.init, args.hidden_dims, args.dropout,
                         freeze_encoder=args.freeze_encoder).to(device)

    # Encoder and head get different LRs: the pretrained trunk needs a gentle
    # rate, the randomly-initialised head a much larger one. A frozen trunk
    # contributes no parameter group at all.
    param_groups = [{"params": model.head.parameters(), "lr": args.head_lr}]
    if not args.freeze_encoder:
        param_groups.insert(0, {"params": model.encoder.parameters(), "lr": args.encoder_lr})
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    freeze_encoder={args.freeze_encoder} | trainable params={n_trainable:,}",
          flush=True)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    criterion = nn.MSELoss()

    history = []
    best_val_mse = float("inf")
    best_entry = None
    best_state = None
    t0 = time.time()

    for epoch in range(args.num_train_epochs):
        model.train()
        running, nsteps = 0.0, 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                preds = model(batch["input_ids"], batch["attention_mask"])
                loss = criterion(preds.float(), labels)
            loss.backward()
            if args.max_grad_norm and args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            nsteps += 1
        train_mse = running / max(nsteps, 1)

        # ONLY validation is evaluated inside the training loop. The test set is
        # not touched until training is over and the epoch has been chosen — see
        # the single held-out evaluation below.
        val_pred, val_gold = predict(model, val_loader, device, amp_dtype)
        val_m = metrics(val_gold, val_pred, scaler)

        # train_MSE stays in the squashed space the loss is computed in.
        entry = {"epoch": epoch, "train_MSE_scaled": train_mse, "val": val_m}
        history.append(entry)

        flag = ""
        if val_m["MSE"] < best_val_mse:
            best_val_mse = val_m["MSE"]
            best_entry = copy.deepcopy(entry)
            flag = "  [*] best val"
            # Always kept (not gated on --save_best_checkpoint): these weights
            # ARE the selected model, and the final test evaluation restores them.
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()})

        print(
            f"Epoch {epoch:>3d} | train MSE={train_mse:.5f} | "
            f"val MSE={val_m['MSE']:.5f} R2={val_m['R2']:.4f} "
            f"PCC={val_m['PCC']:.4f}{flag}",
            flush=True,
        )

    # ---- Held-out evaluation: the ONLY time the test set is scored. ----
    # Training is over and the epoch was chosen on validation alone. Restore the
    # weights from that epoch and score the test partition exactly once.
    train_time = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_pred, test_gold = predict(model, test_loader, device, amp_dtype)
    test_m = metrics(test_gold, test_pred, scaler)
    best_entry["test"] = test_m
    print(f"\nRestored best-val weights from epoch {best_entry['epoch']}; "
          f"scoring held-out test once.", flush=True)

    results = {
        "arm": args.arm,
        "init": args.init,
        "output_dir": args.output_dir,
        "mic_csv": os.path.abspath(args.mic_csv),
        "metric_units": NEG_LOG10_UNITS,
        "mic_scaler": scaler,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "config": {
            "num_train_epochs": args.num_train_epochs,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "encoder_lr": args.encoder_lr,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_seq_length": args.max_seq_length,
            "hidden_dims": args.hidden_dims,
            "dropout": args.dropout,
            "freeze_encoder": args.freeze_encoder,
            "seed": args.seed,
            "bf16": args.bf16,
        },
        # history holds train/val only — test appears nowhere except here, on the
        # single val-selected epoch. There is deliberately no best-by-test entry:
        # any epoch chosen using test is not a reportable result.
        "selected_by_val": best_entry,
        "wall_clock_sec": train_time,
        "history": history,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if args.save_best_checkpoint and best_state is not None:
        torch.save(best_state, os.path.join(args.output_dir, "best_model.pt"))

    sel = best_entry
    print(
        f"\n=== [{args.arm}] selected by val (epoch {sel['epoch']}) "
        f"| metrics in -log10(MIC/uM) ===\n"
        f"  val : MSE={sel['val']['MSE']:.5f} R2={sel['val']['R2']:.4f}\n"
        f"  TEST: MSE={sel['test']['MSE']:.5f} RMSE={sel['test']['RMSE']:.5f} "
        f"MAE={sel['test']['MAE']:.5f} R2={sel['test']['R2']:.4f} "
        f"PCC={sel['test']['PCC']:.4f}\n"
        f"        median fold error {sel['test']['median_fold_error']:.2f}x",
        flush=True,
    )


if __name__ == "__main__":
    main()
