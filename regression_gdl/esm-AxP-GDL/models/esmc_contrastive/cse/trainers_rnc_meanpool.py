import collections
import inspect
import math
import sys
import os
import re
import json
import shutil
import time
import warnings
from pathlib import Path
import importlib.util
from packaging import version
from transformers import Trainer
from transformers.modeling_utils import PreTrainedModel
from transformers.training_args import ParallelMode, TrainingArguments
from transformers.utils import logging
from transformers.trainer_utils import (
    PREFIX_CHECKPOINT_DIR,
    BestRun,
    EvalPrediction,
    HPSearchBackend,
    PredictionOutput,
    TrainOutput,
    default_compute_objective,
    set_seed,
    speed_metrics,)
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from transformers.trainer_pt_utils import (
    reissue_pt_warnings,
)
from transformers.utils import logging
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
import torch
import torch.nn as nn
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import RandomSampler, SequentialSampler
from torch import inf
#if is_datasets_available():
#    import datasets
#from transformers.trainer import _model_unwrap
#from transformers.optimization import Adafactor, AdamW, get_scheduler
import copy

# Set path to SentEval
#PATH_TO_SENTEVAL = './SentEval'
#PATH_TO_DATA = './SentEval/data'

# Import SentEval
#sys.path.insert(0, PATH_TO_SENTEVAL)
#import senteval
import numpy as np
import umap
from datetime import datetime
from filelock import FileLock
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import pandas as pd
import pickle
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr


logger = logging.get_logger(__name__)


pattern = re.compile('[^ARNDCQEGHILKMFPSTWYV]')

class DatasetValidator:
    def processing_dataset(self, dataset: pd.DataFrame, output_dir: str):
        output_setting = {
            'sequences_with_non_natural_amino_acids_file': Path(output_dir) / 'invalid_sequences.csv',
        }
        filtered_df = self._filter_non_natural(dataset, output_setting)
        filtered_df = filtered_df.assign(length=filtered_df['sequence'].str.len())
        return filtered_df

    @staticmethod
    def _has_non_natural(sequence):
        return pattern.search(sequence) is not None

    def _filter_non_natural(self, dataset: pd.DataFrame, output_setting: Dict) -> pd.DataFrame:
        df   = dataset.copy()
        mask = df['sequence'].apply(self._has_non_natural)
        excluded = df[mask]
        if not excluded.empty:
            excluded.to_csv(
                output_setting['sequences_with_non_natural_amino_acids_file'], index=False
            )
            print(f"Excluded {len(excluded)} sequences with non-natural amino acids.", flush=True)
            df = df.drop(excluded.index)
        return df


def getting_data_by_partition(data: pd.DataFrame):
    train_data = data[data['partition'] == 1].copy()
    val_data   = data[data['partition'] == 2].copy()
    test_data  = data[data['partition'] == 3].copy()
    return train_data, val_data, test_data


# Label space and metrics are defined once in cse/mic_label_scale.py, so both
# pooling variants report identical units. See that module's docstring for why
# the CSV's `activity` column is not -log10 MIC.
from cse.mic_label_scale import (  # noqa: E402,F401
    NEG_LOG10_UNITS, regression_metrics, resolve_mic_scaler, to_neg_log10,
)


def load_mic_data(csv_file_path: str, output_dir: str = "./mic_data_logs"):
    os.makedirs(output_dir, exist_ok=True)

    raw_data = pd.read_csv(Path(csv_file_path))
    print(f"Loaded MIC data: {len(raw_data)} rows from {csv_file_path}", flush=True)

    validator  = DatasetValidator()
    valid_data = validator.processing_dataset(raw_data, output_dir)

    for col in ['sequence', 'activity', 'partition']:
        if col not in valid_data.columns:
            raise ValueError(f"MIC CSV is missing required column: '{col}'")

    before     = len(valid_data)
    valid_data = valid_data.dropna(subset=['activity'])
    dropped    = before - len(valid_data)
    if dropped:
        print(f"Dropped {dropped} rows with missing MIC values.", flush=True)

    train_df, val_df, test_df = getting_data_by_partition(valid_data)
    print(f"MIC partitions — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}", flush=True)

    # Carried on the frame itself so consumers score in -log10 units without
    # threading a second argument through their call chain.
    scaler = resolve_mic_scaler(csv_file_path)
    valid_data.attrs['mic_scaler'] = scaler
    print(f"MIC label scale: activity in [0,1] = (-log10(MIC_uM) - {scaler['min']:.3f}) / "
          f"{scaler['span']:.3f}; metrics reported in -log10(MIC/uM)", flush=True)

    return valid_data

class DNNRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 64], dropout: float = 0.3):
        super(DNNRegressor, self).__init__()
        self.model = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(inplace=False),
            nn.Dropout(p=0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(inplace=False),
            nn.Dropout(p=0.2),
            nn.Linear(128, 1),
        )


    def forward(self, x):
        return self.model(x)

class CLTrainer(Trainer):
    def set_eval_data(self, mic_df, tokenizer, mic_scaler=None):
        self.eval_tokenizer = tokenizer
        self.mic_df         = mic_df
        # load_mic_data stamps this on the frame; the explicit argument is the
        # escape hatch for a frame built some other way.
        self.mic_scaler     = mic_scaler or (mic_df.attrs.get('mic_scaler')
                                             if mic_df is not None else None)
        if mic_df is not None and self.mic_scaler is None:
            raise ValueError(
                "MIC frame carries no scaler, so the probe cannot report -log10 MIC. "
                "Load it with load_mic_data(), or pass mic_scaler=resolve_mic_scaler(csv)."
            )

        if mic_df is not None:
            print(
                f"MIC data initialized for probing — "
                f"train: {len(mic_df[mic_df['partition'] == 1])}, "
                f"val: {len(mic_df[mic_df['partition'] == 2])}, "
                f"test: {len(mic_df[mic_df['partition'] == 3])}",
                flush=True,
            )

    @torch.no_grad()
    def _get_mean_pool_embs(self, seqs, batch_size=32):
        """
        Extract mean-pooled embeddings from ESM, excluding padding
        and special tokens (CLS/EOS).
        Returns np.ndarray of shape [N, hidden_dim].
        """
        device   = self.model.mlm_ESM.device
        all_embs = []
        n        = len(seqs)
        # Pull max_length dynamically if available, fallback to 150
        MAX_LEN  = getattr(self.args, "max_seq_length", 300)

        for start in range(0, n, batch_size):
            batch = seqs[start:start + batch_size]
            enc = self.eval_tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_special_tokens_mask=True,
            )

            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"]      # [B, T] cpu
            sp_mask   = enc["special_tokens_mask"] # [B, T] cpu

            outputs = self.model.mlm_ESM(input_ids=input_ids)
            hidden = outputs.last_hidden_state.cpu()  # [B, T, D]

            for i in range(hidden.size(0)):
                # exclude padding AND special tokens — real residues only
                valid   = (attn_mask[i] == 1) & (sp_mask[i] == 0)  # [T]
                per_res = hidden[i][valid]                         # [L_i, D]

                if per_res.size(0) > 0:
                    mean_emb = per_res.mean(dim=0)                 # [D]
                else:
                    mean_emb = torch.zeros(hidden.size(-1))

                all_embs.append(mean_emb.numpy())

        return np.vstack(all_embs)   # [N, D]
    def run_domain_evaluation(self, epoch):
        if not hasattr(self, 'mic_df') or self.mic_df is None:
            print("No MIC data available for regression probe.", flush=True)
            return

        print(f"\n--- [{epoch}] DNN Regression Probe (raw CLS) ---",
              flush=True)
        self.model.eval()
        device = next(self.model.parameters()).device

        train_df = self.mic_df[self.mic_df['partition'] == 1]
        val_df   = self.mic_df[self.mic_df['partition'] == 2]
        test_df  = self.mic_df[self.mic_df['partition'] == 3]

        print(
            f"  Extracting raw CLS embeddings "
            f"(train={len(train_df)}, val={len(val_df)}, "
            f"test={len(test_df)})...",
            flush=True)

        X_train = self._get_mean_pool_embs(train_df['sequence'].tolist())
        X_val   = self._get_mean_pool_embs(val_df['sequence'].tolist())
        X_test  = self._get_mean_pool_embs(test_df['sequence'].tolist())

        y_train = train_df['activity'].values.astype(np.float32)
        y_val   = val_df['activity'].values.astype(np.float32)
        y_test  = test_df['activity'].values.astype(np.float32)

        train_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_train).to(device), torch.FloatTensor(y_train).to(device)), batch_size=32, shuffle=True)
        val_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_val).to(device), torch.FloatTensor(y_val).to(device)), batch_size=32, shuffle=False)

        input_dim = X_train.shape[1]
        regressor = DNNRegressor( input_dim=input_dim, hidden_dims=[256, 64], dropout=0.3).to(device)
        optimizer = torch.optim.Adam(regressor.parameters(), 0.00001, weight_decay=5e-4)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        best_state    = None

        with torch.enable_grad():
            for reg_epoch in range(1, 500):
                regressor.train()
                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    out  = regressor(X_batch).squeeze()
                    loss = criterion(out, y_batch)
                    loss.backward()
                    optimizer.step()

                regressor.eval()
                val_losses = []
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        out = regressor(X_batch).squeeze()
                        val_losses.append(criterion(out, y_batch).item())
                val_loss = np.mean(val_losses)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state    = copy.deepcopy(regressor.state_dict())
        regressor.load_state_dict(best_state)
        regressor.eval()
        with torch.no_grad():
            test_preds = regressor(torch.FloatTensor(X_test).to(device)).squeeze().cpu().numpy()

        # Scored in -log10(MIC/uM), not the [0,1] squashed `activity` column.
        m = regression_metrics(y_test, test_preds, self.mic_scaler)
        r2, pcc, mse, rmse = m['R2'], m['PCC'], m['MSE'], m['RMSE']

        print(f"  Regression Probe [-log10 MIC] — R²={r2:.4f} | PCC={pcc:.4f} | "
              f"MSE={mse:.4f} | RMSE={rmse:.4f} | MAE={m['MAE']:.4f} "
              f"({m['median_fold_error']:.2f}x median fold error)", flush=True)
        if not hasattr(self, 'regression_probe_history'):
            self.regression_probe_history = []
        self.regression_probe_history.append(dict(m, epoch=epoch))

        self.model.train()


    def train(self, model_path: Optional[str] = None, trial: Union["optuna.Trial", Dict[str, Any]] = None):
        print(f"pre_loading_data: {torch.cuda.memory_allocated() / 1024**3:.2f} GB", flush=True)
        train_dataloader = self.get_train_dataloader()
        eval_dataloader = self.get_eval_dataloader()
        print(f"post_loading_data: {torch.cuda.memory_allocated() / 1024**3:.2f} GB", flush=True)

        torch.set_printoptions(threshold=inf)
        np.set_printoptions(threshold=inf)
#        num_update_steps_per_epoch = len(train_dataloader) // self.args.gradient_accumulation_steps
#        num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
#        if self.args.max_steps > 0:
#            max_steps = self.args.max_steps
#        else:
#            # see __init__. max_steps is set when the dataset has no __len__
#            max_steps = self.args.max_steps
#        self.create_optimizer_and_scheduler(num_training_steps=max_steps)


        self.current_gradient_accumulation_steps = self.args.gradient_accumulation_steps
        # This should be the same if the state has been saved but in case the training arguments changed, it's safer
        # to set this after the load
        tr_loss = torch.tensor(0.0).to(self.args.device)



        global_step = 0
        best_val_loss = float('inf')

        self.model.zero_grad()
        self.run_domain_evaluation("PRE-TRAINING BASELINE")

        for epoch in range(int(self.args.num_train_epochs)):

            # ── training loop ──────────────────────────────────────────
            tr_loss_epoch = torch.tensor(0.0).to(self.args.device)
            self.model.train()

            for step, inputs in enumerate(train_dataloader):
                loss           = self.training_step(self.model, inputs)
                tr_loss       += loss.detach()
                tr_loss_epoch += loss.detach()

                if (step + 1) % self.args.gradient_accumulation_steps == 0 \
                        or (step + 1) == len(train_dataloader):
                    if self.args.max_grad_norm is not None \
                            and self.args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.args.max_grad_norm,
                        )
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.model.zero_grad()
                    global_step += 1

                    if self.args.max_steps > 0 \
                            and global_step >= self.args.max_steps:
                        break

                if self.args.max_steps > 0 \
                        and global_step >= self.args.max_steps:
                    break

            avg_train_loss = tr_loss_epoch.item() / (step + 1)

            # ── validation loop ────────────────────────────────────────
            self.model.eval()
            val_loss  = 0.0
            val_steps = 0
            with torch.no_grad():
                for v_inputs in eval_dataloader:
                    v_inputs = self._prepare_inputs(v_inputs)
                    v_loss   = self.compute_loss(self.model, v_inputs)
                    val_loss += v_loss.item()
                    val_steps += 1
            avg_val_loss = val_loss / val_steps

            print(
                f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f}",
                flush=True,
            )

            # ── regression probe only if val loss improved ─────────────
            if avg_val_loss < best_val_loss:
                print(
                    f"[*] Val loss improved "
                    f"({best_val_loss:.4f} -> {avg_val_loss:.4f}). "
                    f"Running regression probe...",
                    flush=True,
                )
                best_val_loss = avg_val_loss
                self.run_domain_evaluation(epoch)
            else:
                print(
                    f"[!] Val loss did not improve. "
                    f"Running regression probe.",
                    flush=True,
                )
                self.run_domain_evaluation(epoch)

            self.model.train()

            if self.args.max_steps > 0 \
                    and global_step >= self.args.max_steps:
                break

        # R² history summary
        if hasattr(self, 'regression_probe_history') \
                and self.regression_probe_history:
            print("\n=== Regression Probe History (-log10 MIC/uM) ===", flush=True)
            for entry in self.regression_probe_history:
                print(
                    f"  Epoch {str(entry['epoch']):>30s} | "
                    f"R²={entry['R2']:.4f} | PCC={entry['PCC']:.4f} | "
                    f"MSE={entry['MSE']:.4f} | RMSE={entry['RMSE']:.4f} | "
                    f"MAE={entry['MAE']:.4f}",
                    flush=True,
                )

        return TrainOutput(global_step, tr_loss.item() / global_step)
