#!/usr/bin/env python3
"""Frozen-encoder MLP probe on MIC, across pretrained protein LMs.

This is the plain baseline: take a stock pretrained encoder off the shelf, pool
it to one vector per sequence, and fit the same DNNRegressor head the
contrastive sweep used. No contrastive stage, no MLM stage, no finetuning of
the trunk. The only thing that varies between arms is which encoder produced
the embeddings.

Arms are ESM2 at 8M / 35M / 150M / 650M and ESM-C 300M (ESM++ small), so the
sweep reads as a parameter-count curve against the ESM-C 600M numbers already
in ablation_e2e_censored/.

Why a separate script from finetune_e2e_mse.py rather than a flag on it: that
harness is ESM++-only by construction. It loads ONE tokenizer for every arm
(correct there — all arms were the same architecture), and its forward passes
`compute_logits=False`, an ESM++ kwarg that EsmForMaskedLM does not accept.
Both assumptions break the moment ESM2 enters, and the e2e ablation results
depend on that file staying byte-identical, so it is left untouched.

Protocol matches finetune_e2e_mse.py exactly: validation is scored every epoch,
the lowest-val-MSE epoch is selected and its weights restored, and the test
partition is scored exactly once at the end. No best-by-test number is recorded.

Embeddings are cached. A frozen trunk maps each sequence to a fixed vector, so
the encoder runs once over the dataset and every epoch trains on the cached
matrix. This is both faster and *more* faithful than re-running the trunk — it
guarantees the head sees an identical embedding each epoch.

Units. All reported metrics are in -log10(MIC/uM). The CSV's `activity` column
is that quantity min-max squashed onto [0, 1], so errors read off it are in
"fractions of the dataset's dynamic range" and are not comparable between the
censored and uncensored builds (spans 7.41 vs 6.84 log units). Predictions and
labels are therefore mapped back through the pickled scaler before scoring; see
cse/mic_label_scale.py. The head still *trains* on the
squashed labels, which leaves the recipe (lr, weight decay, 300 epochs) exactly
as tuned, and costs nothing: the map is affine with positive scale, so the
val-MSE argmin that selects the epoch is unchanged, as are R2 and PCC.
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
from transformers import __version__ as transformers_version

ESMC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
            "esm-AxP-GDL/models/esmc_contrastive")
sys.path.insert(0, ESMC_DIR)

# Reused verbatim so the head architecture, the dataset filtering/partitioning
# and the label space are identical to every other arm in this study.
from cse.mic_label_scale import (  # noqa: E402
    NEG_LOG10_UNITS, regression_metrics, resolve_mic_scaler, to_neg_log10,
)
from cse.trainers_rank_n_contrast import DNNRegressor, load_mic_data  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_hidden_size(cfg):
    """Width of an encoder from its config dict, whatever the key is called.

    ESM2 and ESM++ say hidden_size; native transformers ESM-C (the biohub repos)
    says d_model and defines no hidden_size alias on the config object either.
    """
    for key in ("hidden_size", "d_model"):
        if cfg.get(key):
            return cfg[key]
    raise KeyError(f"config has neither hidden_size nor d_model: {sorted(cfg)}")


def load_encoder(init_path):
    """Load an encoder and return (module, hidden_size, is_esmplusplus).

    Three loading paths, because the three families disagree on packaging:

    - ESM++ (Synthyra) ships as a custom AutoModelForMaskedLM whose base module
      is not exposed under AutoModel, so it has to go through the MaskedLM class.
    - ESM-C (biohub) is a native transformers architecture as of 4.57; AutoModel
      gives ESMCModel, which has no pooler to drop.
    - ESM2 loads through AutoModel with add_pooling_layer=False, which drops
      EsmModel's tanh pooler — randomly initialised here (ESM2 checkpoints carry
      no trained pooler), unused since we pool off last_hidden_state ourselves,
      and it would otherwise inflate the reported encoder_params by hidden^2.
    """
    with open(os.path.join(init_path, "config.json")) as f:
        cfg = json.load(f)
    model_type = str(cfg.get("model_type", ""))
    arch = " ".join(cfg.get("architectures") or []) + " " + model_type
    is_pp = "esm_plusplus" in arch.lower() or "esmplusplus" in arch.lower()

    if is_pp:
        model = AutoModelForMaskedLM.from_pretrained(init_path, trust_remote_code=True)
    elif model_type == "esmc":
        model = AutoModel.from_pretrained(init_path, trust_remote_code=True)
    else:
        model = AutoModel.from_pretrained(init_path, trust_remote_code=True,
                                          add_pooling_layer=False)
    return model, config_hidden_size(cfg), is_pp


def encoder_forward(model, is_pp, input_ids, attention_mask):
    if is_pp:
        # compute_logits=False skips the vocab projection we never read.
        out = model(input_ids=input_ids, attention_mask=attention_mask, compute_logits=False)
    else:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    return out.last_hidden_state


def pool(hidden, attention_mask, mode):
    if mode == "cls":
        # Both ESM2 and ESM++ put <cls> at position 0. Matches the pooler_type=cls
        # the contrastive sweep and the e2e arms used.
        return hidden[:, 0]
    if mode == "mean":
        # Mask out padding AND the special tokens at both ends: <cls> at 0 and the
        # final <eos> of each sequence, which carry no residue information and
        # would otherwise dilute short peptides disproportionately.
        m = attention_mask.clone()
        m[:, 0] = 0
        lengths = attention_mask.sum(dim=1)
        m[torch.arange(m.size(0), device=m.device), lengths - 1] = 0
        m = m.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    raise ValueError(f"unknown pooling mode: {mode}")


@torch.no_grad()
def embed_split(model, is_pp, tokenizer, seqs, device, args, amp_dtype):
    """Run the frozen trunk once over a split and return its pooled embeddings."""
    model.eval()
    vecs = []
    for i in range(0, len(seqs), args.embed_batch_size):
        chunk = seqs[i:i + args.embed_batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True,
                        max_length=args.max_seq_length, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            hidden = encoder_forward(model, is_pp, input_ids, attention_mask)
        vecs.append(pool(hidden.float(), attention_mask, args.pooling).cpu())
    return torch.cat(vecs)


@torch.no_grad()
def predict(head, loader, device):
    head.eval()
    preds, golds = [], []
    for x, y in loader:
        preds.append(head(x.to(device)).squeeze(-1).float().cpu().numpy())
        golds.append(y.numpy())
    return np.concatenate(preds), np.concatenate(golds)


def metrics(y_true, y_pred, scaler):
    """Scores in -log10(MIC/uM). Thin alias for the shared implementation.

    Kept as a module-level name because finetune_e2e_all.py imports `metrics`
    from here specifically so both harnesses cannot drift apart on units.
    """
    return regression_metrics(y_true, y_pred, scaler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="Directory holding encoder weights + tokenizer.")
    ap.add_argument("--arm", required=True, help="Short name for this baseline arm.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--mic_csv", required=True,
                    help="MIC dataset CSV (needs sequence/activity/partition columns).")
    ap.add_argument("--mic_logs_dir", default=os.path.join(BASE_DIR, "mic_data_logs"))
    ap.add_argument("--mic_scaler", default=None,
                    help="Pickled min-max scaler used to un-squash labels to -log10(MIC/uM). "
                         "Defaults to scaler_<csv stem>.pkl beside --mic_csv.")
    ap.add_argument("--num_train_epochs", type=int, default=300)
    ap.add_argument("--per_device_train_batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=256)
    ap.add_argument("--embed_batch_size", type=int, default=64)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_seq_length", type=int, default=60)
    ap.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 64])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    # The sweep's in-training probe (cse/trainers_rank_n_contrast.py:227) uses
    # plain Adam, not AdamW. Exposed so that probe can be replicated exactly.
    ap.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--save_embeddings", action="store_true",
                    help="Persist the pooled embedding matrices next to results.json.")
    args = ap.parse_args()

    # Fail before pulling weights off disk.
    if not os.path.isfile(args.mic_csv):
        raise SystemExit(f"--mic_csv does not exist: {args.mic_csv}")
    if not os.path.isdir(args.init):
        raise SystemExit(f"--init is not a directory: {args.init}")

    os.makedirs(args.output_dir, exist_ok=True)
    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None

    print(f"=== arm={args.arm} | init={args.init} ===", flush=True)
    print(f"    dataset={args.mic_csv} pooling={args.pooling}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init, trust_remote_code=True)
    encoder, hidden_size, is_pp = load_encoder(args.init)
    encoder = encoder.to(device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    n_encoder_params = sum(p.numel() for p in encoder.parameters())
    print(f"    encoder params={n_encoder_params:,} hidden={hidden_size} "
          f"esm_plusplus={is_pp}", flush=True)

    mic_df = load_mic_data(csv_file_path=args.mic_csv, output_dir=args.mic_logs_dir)
    scaler = (resolve_mic_scaler(args.mic_csv, args.mic_scaler) if args.mic_scaler
              else mic_df.attrs["mic_scaler"])
    splits = {}
    for name, part in (("train", 1), ("val", 2), ("test", 3)):
        d = mic_df[mic_df["partition"] == part].reset_index(drop=True)
        splits[name] = (d["sequence"].tolist(), d["activity"].values.astype(np.float32))
    print(f"train={len(splits['train'][0])} val={len(splits['val'][0])} "
          f"test={len(splits['test'][0])}", flush=True)

    t_embed = time.time()
    embeds = {}
    for name, (seqs, labels) in splits.items():
        X = embed_split(encoder, is_pp, tokenizer, seqs, device, args, amp_dtype)
        embeds[name] = (X, torch.tensor(labels))
        print(f"    embedded {name}: {tuple(X.shape)}", flush=True)
    embed_time = time.time() - t_embed

    # Trunk is done; free the GPU for the head.
    del encoder
    torch.cuda.empty_cache()

    if args.save_embeddings:
        torch.save({k: (v[0], v[1]) for k, v in embeds.items()},
                   os.path.join(args.output_dir, "embeddings.pt"))

    train_loader = DataLoader(
        TensorDataset(*embeds["train"]),
        batch_size=args.per_device_train_batch_size, shuffle=True,
        drop_last=True)  # head has BatchNorm1d; a trailing batch of 1 would crash it
    val_loader = DataLoader(TensorDataset(*embeds["val"]),
                            batch_size=args.eval_batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(*embeds["test"]),
                             batch_size=args.eval_batch_size, shuffle=False)

    head = DNNRegressor(input_dim=hidden_size, hidden_dims=args.hidden_dims,
                        dropout=args.dropout).to(device)
    print(f"    head params={sum(p.numel() for p in head.parameters()):,}", flush=True)
    opt_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    optimizer = opt_cls(head.parameters(), lr=args.head_lr,
                        weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    history = []
    best_val_mse = float("inf")
    best_entry = None
    best_state = None
    t0 = time.time()

    for epoch in range(args.num_train_epochs):
        head.train()
        running, nsteps = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(head(x).squeeze(-1), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            nsteps += 1
        train_mse = running / max(nsteps, 1)

        # ONLY validation is evaluated inside the training loop. The test set is
        # not touched until training is over and the epoch has been chosen.
        val_pred, val_gold = predict(head, val_loader, device)
        val_m = metrics(val_gold, val_pred, scaler)

        # train_MSE stays in the squashed space the loss is actually computed in;
        # scaling it to log units would misreport what the optimiser minimised.
        entry = {"epoch": epoch, "train_MSE_scaled": train_mse, "val": val_m}
        history.append(entry)

        flag = ""
        # Selecting on log-space MSE picks the same epoch as the squashed-space
        # MSE did — they differ by the constant factor span**2.
        if val_m["MSE"] < best_val_mse:
            best_val_mse = val_m["MSE"]
            best_entry = copy.deepcopy(entry)
            flag = "  [*] best val"
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in head.state_dict().items()})

        if epoch % 10 == 0 or flag:
            print(f"Epoch {epoch:>3d} | train MSE(scaled)={train_mse:.5f} | "
                  f"val[-log10] MSE={val_m['MSE']:.5f} R2={val_m['R2']:.4f} "
                  f"PCC={val_m['PCC']:.4f}{flag}", flush=True)

    # ---- Held-out evaluation: the ONLY time the test set is scored. ----
    train_time = time.time() - t0
    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_pred, test_gold = predict(head, test_loader, device)
    best_entry["test"] = metrics(test_gold, test_pred, scaler)
    print(f"\nRestored best-val head from epoch {best_entry['epoch']}; "
          f"scoring held-out test once.", flush=True)

    results = {
        "arm": args.arm,
        "init": os.path.abspath(args.init),
        "output_dir": os.path.abspath(args.output_dir),
        "mic_csv": os.path.abspath(args.mic_csv),
        "encoder_params": n_encoder_params,
        "hidden_size": hidden_size,
        # Every metric in this file is in -log10(MIC/uM). Stamped explicitly so a
        # results.json written before this change (squashed [0,1] units, no such
        # key) can never be mistaken for one written after it.
        "metric_units": NEG_LOG10_UNITS,
        "mic_scaler": scaler,
        "n_train": len(splits["train"][0]),
        "n_val": len(splits["val"][0]),
        "n_test": len(splits["test"][0]),
        # Provenance. The trunk forward runs under bf16 autocast, so two GPU
        # architectures can cache embeddings that differ in the last bits and
        # move test R2 in the 4th decimal. Recording these means a rerun that
        # lands on different hardware, or in the other conda env, is legible as
        # such instead of looking like a real discrepancy.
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
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "max_seq_length": args.max_seq_length,
            "hidden_dims": args.hidden_dims,
            "dropout": args.dropout,
            "pooling": args.pooling,
            "optimizer": args.optimizer,
            "freeze_encoder": True,
            "seed": args.seed,
            "bf16": args.bf16,
        },
        # history holds train/val only — test appears nowhere except here, on the
        # single val-selected epoch.
        "selected_by_val": best_entry,
        "embed_sec": embed_time,
        "wall_clock_sec": train_time,
        "history": history,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    torch.save(best_state, os.path.join(args.output_dir, "best_head.pt"))

    # Held-out predictions in -log10(MIC/uM). Kept so any future metric can be
    # recomputed from this run without retraining it — the reason the unit change
    # needed a backfill script in the first place.
    np.savez(os.path.join(args.output_dir, "test_predictions.npz"),
             y_true=to_neg_log10(test_gold, scaler),
             y_pred=to_neg_log10(test_pred, scaler),
             units=NEG_LOG10_UNITS)

    sel = best_entry
    print(f"\n=== [{args.arm}] selected by val (epoch {sel['epoch']}) "
          f"| metrics in -log10(MIC/uM) ===\n"
          f"  val : MSE={sel['val']['MSE']:.5f} R2={sel['val']['R2']:.4f}\n"
          f"  TEST: MSE={sel['test']['MSE']:.5f} RMSE={sel['test']['RMSE']:.5f} "
          f"MAE={sel['test']['MAE']:.5f} R2={sel['test']['R2']:.4f} "
          f"PCC={sel['test']['PCC']:.4f}\n"
          f"        median fold error {sel['test']['median_fold_error']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
