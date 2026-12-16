#!/usr/bin/env python3
"""End-to-end MSE finetuning with the WHOLE trunk unfrozen, across encoder families.

The frozen-probe counterpart of this file is frozen_probe.py; this is the same
study with `requires_grad` left on. Everything else is held fixed: same
DNNRegressor head on the CLS token, same censored MIC splits, same val-only
selection, same single held-out test evaluation.

Why not `finetune_e2e_mse.py`. That harness is ESM++-only by construction — it
loads one tokenizer for every arm (fine there, all arms were one architecture)
and its forward passes `compute_logits=False`, a kwarg `EsmForMaskedLM` rejects
and native ESM-C does not accept either. ESM2 and biohub ESM-C both break on it,
and the published e2e ablation numbers depend on that file staying byte-identical.
So this is a new file that reuses frozen_probe.py's three-family dispatch
(`load_encoder` / `encoder_forward` / `pool`) and tokenizes per arm.

Hyperparameters are deliberately copied from finetune_e2e_mse.py rather than
retuned — encoder_lr 1e-5, head_lr 1e-3, AdamW wd 0.01, linear schedule with 10%
warmup, grad clip 1.0, batch 32, max_seq_length 60, 50 epochs, bf16 autocast — so
the ESM++ arms here are directly comparable to the published ablation and any
difference is attributable to the trunk being trainable rather than to the recipe.

Protocol, unchanged from the rest of the study: validation is scored every epoch,
the best-val epoch's weights are kept as a CPU copy, and the test partition is
scored exactly once at the end. `history` holds train/val only, so no per-epoch
test column exists for anyone to select on afterwards.

Units. Metrics are in -log10(MIC/uM), via the same `metrics` import that gives
frozen_probe.py its numbers, so the two tables cannot drift apart on units. The
trunk and head still train on the CSV's squashed [0,1] labels; see the "Units"
paragraph in frozen_probe.py for why that costs nothing.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from transformers import __version__ as transformers_version

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# Reused so the trunk dispatch, pooling and metric definitions are literally the
# same code the frozen-probe table came out of.
from frozen_probe import (  # noqa: E402
    config_hidden_size, encoder_forward, load_encoder, metrics, pool, set_all_seeds,
)
from cse.mic_label_scale import (  # noqa: E402
    NEG_LOG10_UNITS, resolve_mic_scaler, to_neg_log10,
)
from cse.trainers_rank_n_contrast import DNNRegressor, load_mic_data  # noqa: E402


class SeqDataset(Dataset):
    def __init__(self, seqs, labels):
        self.seqs, self.labels = seqs, labels

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return self.seqs[i], self.labels[i]


def make_collate(tokenizer, max_len):
    def collate(batch):
        seqs = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.float)
        enc = tokenizer(seqs, padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], labels
    return collate


class E2ERegressor(nn.Module):
    """Trainable trunk + the study's DNN head on the pooled vector."""

    def __init__(self, init_path, hidden_dims, dropout, pooling):
        super().__init__()
        self.encoder, hidden_size, self.is_pp = load_encoder(init_path)
        self.head = DNNRegressor(input_dim=hidden_size, hidden_dims=hidden_dims,
                                 dropout=dropout)
        self.pooling = pooling
        self.hidden_size = hidden_size

    def forward(self, input_ids, attention_mask):
        hidden = encoder_forward(self.encoder, self.is_pp, input_ids, attention_mask)
        vec = pool(hidden, attention_mask, self.pooling)
        return self.head(vec).squeeze(-1)


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    preds, golds = [], []
    for input_ids, attention_mask, labels in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(input_ids.to(device), attention_mask.to(device))
        preds.append(out.float().cpu().numpy())
        golds.append(labels.numpy())
    return np.concatenate(preds), np.concatenate(golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--mic_csv", required=True)
    ap.add_argument("--mic_logs_dir", default=os.path.join(BASE_DIR, "mic_data_logs"))
    ap.add_argument("--mic_scaler", default=None,
                    help="Pickled min-max scaler used to un-squash labels to -log10(MIC/uM). "
                         "Defaults to scaler_<csv stem>.pkl beside --mic_csv.")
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
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    args = ap.parse_args()

    if not os.path.isfile(args.mic_csv):
        raise SystemExit(f"--mic_csv does not exist: {args.mic_csv}")
    if not os.path.isdir(args.init):
        raise SystemExit(f"--init is not a directory: {args.init}")

    os.makedirs(args.output_dir, exist_ok=True)
    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None

    print(f"=== arm={args.arm} | init={args.init} | E2E (trunk unfrozen) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init, trust_remote_code=True)
    model = E2ERegressor(args.init, args.hidden_dims, args.dropout, args.pooling).to(device)
    n_encoder = sum(p.numel() for p in model.encoder.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    encoder params={n_encoder:,} hidden={model.hidden_size} "
          f"esm_plusplus={model.is_pp} trainable={n_trainable:,}", flush=True)

    mic_df = load_mic_data(csv_file_path=args.mic_csv, output_dir=args.mic_logs_dir)
    scaler = (resolve_mic_scaler(args.mic_csv, args.mic_scaler) if args.mic_scaler
              else mic_df.attrs["mic_scaler"])
    splits = {}
    for name, part in (("train", 1), ("val", 2), ("test", 3)):
        d = mic_df[mic_df["partition"] == part].reset_index(drop=True)
        splits[name] = (d["sequence"].tolist(), d["activity"].values.astype(np.float32))
    print(f"train={len(splits['train'][0])} val={len(splits['val'][0])} "
          f"test={len(splits['test'][0])}", flush=True)

    collate = make_collate(tokenizer, args.max_seq_length)
    # drop_last: the head carries BatchNorm1d, which crashes on a batch of 1.
    train_loader = DataLoader(SeqDataset(*splits["train"]),
                              batch_size=args.per_device_train_batch_size,
                              shuffle=True, drop_last=True, collate_fn=collate)
    val_loader = DataLoader(SeqDataset(*splits["val"]), batch_size=args.eval_batch_size,
                            shuffle=False, collate_fn=collate)
    test_loader = DataLoader(SeqDataset(*splits["test"]), batch_size=args.eval_batch_size,
                             shuffle=False, collate_fn=collate)

    # Two LRs: the trunk is pretrained and wants 1e-5, the head is random and wants
    # 1e-3. Same split as finetune_e2e_mse.py.
    optimizer = torch.optim.AdamW(
        [{"params": model.encoder.parameters(), "lr": args.encoder_lr},
         {"params": model.head.parameters(), "lr": args.head_lr}],
        weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps)
    criterion = nn.MSELoss()

    history, best_val_mse, best_entry, best_state = [], float("inf"), None, None
    t0 = time.time()

    for epoch in range(args.num_train_epochs):
        model.train()
        running, nsteps = 0.0, 0
        for input_ids, attention_mask, labels in train_loader:
            labels = labels.to(device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                preds = model(input_ids.to(device), attention_mask.to(device))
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

        # Validation only. Test is not touched until the epoch has been chosen.
        val_pred, val_gold = predict(model, val_loader, device, amp_dtype)
        val_m = metrics(val_gold, val_pred, scaler)
        # train_MSE stays in the squashed space the loss is actually computed in;
        # scaling it to log units would misreport what the optimiser minimised.
        entry = {"epoch": epoch, "train_MSE_scaled": train_mse, "val": val_m}
        history.append(entry)

        flag = ""
        # Log-space MSE picks the same epoch as squashed-space MSE did — they
        # differ by the constant factor span**2.
        if val_m["MSE"] < best_val_mse:
            best_val_mse = val_m["MSE"]
            best_entry = copy.deepcopy(entry)
            flag = "  [*] best val"
            # These weights ARE the selected model, so they are always kept.
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:>3d} | train MSE(scaled)={train_mse:.5f} | "
              f"val[-log10] MSE={val_m['MSE']:.5f} R2={val_m['R2']:.4f} "
              f"PCC={val_m['PCC']:.4f}{flag}", flush=True)

    # ---- The ONLY time the test set is scored. ----
    train_time = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_pred, test_gold = predict(model, test_loader, device, amp_dtype)
    best_entry["test"] = metrics(test_gold, test_pred, scaler)
    print(f"\nRestored best-val weights from epoch {best_entry['epoch']}; "
          f"scoring held-out test once.", flush=True)

    results = {
        "arm": args.arm,
        "mode": "e2e_unfrozen",
        "init": os.path.abspath(args.init),
        "output_dir": os.path.abspath(args.output_dir),
        "mic_csv": os.path.abspath(args.mic_csv),
        "encoder_params": n_encoder,
        "trainable_params": n_trainable,
        # Every metric here is in -log10(MIC/uM); stamped so a results.json from
        # before this change (squashed [0,1] units, no such key) is distinguishable.
        "metric_units": NEG_LOG10_UNITS,
        "mic_scaler": scaler,
        "hidden_size": model.hidden_size,
        "n_train": len(splits["train"][0]),
        "n_val": len(splits["val"][0]),
        "n_test": len(splits["test"][0]),
        "env": {
            "gpu": (torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else "cpu"),
            "torch": torch.__version__,
            "transformers": transformers_version,
            "conda_env": os.path.basename(os.environ.get("CONDA_PREFIX", "")) or None,
        },
        "config": {
            "num_train_epochs": args.num_train_epochs,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "encoder_lr": args.encoder_lr,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_grad_norm": args.max_grad_norm,
            "max_seq_length": args.max_seq_length,
            "hidden_dims": args.hidden_dims,
            "dropout": args.dropout,
            "pooling": args.pooling,
            "freeze_encoder": False,
            "seed": args.seed,
            "bf16": args.bf16,
        },
        "selected_by_val": best_entry,
        "history": history,   # train/val only, by design
        "wall_clock_sec": train_time,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Held-out predictions in -log10(MIC/uM), so any future metric can be
    # recomputed from this run without retraining it.
    np.savez(os.path.join(args.output_dir, "test_predictions.npz"),
             y_true=to_neg_log10(test_gold, scaler),
             y_pred=to_neg_log10(test_pred, scaler),
             units=NEG_LOG10_UNITS)

    t = best_entry["test"]
    print(f"\n{args.arm} E2E | epoch {best_entry['epoch']} | [-log10 MIC/uM] "
          f"TEST R2={t['R2']:.4f} PCC={t['PCC']:.4f} RMSE={t['RMSE']:.4f} "
          f"MAE={t['MAE']:.4f} ({t['median_fold_error']:.2f}x median fold error)", flush=True)
    print(f"wrote {os.path.join(args.output_dir, 'results.json')}", flush=True)


if __name__ == "__main__":
    main()
