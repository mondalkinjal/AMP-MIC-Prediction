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


# Label space and metrics live in cse/mic_label_scale.py — one definition shared
# by this trainer, the mean-pool trainer, and the encoder_baselines harnesses, in
# a module with no torch dependency so unit-conversion tooling can import it.
# Re-exported here because every consumer already imports from this module.
from mic_label_scale import (  # PATCH: vendored flat, no cse package here  # noqa: E402,F401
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

    # Carried on the frame itself so that every consumer of this loader scores in
    # -log10 units without threading a second argument through its call chain.
    scaler = resolve_mic_scaler(csv_file_path)
    valid_data.attrs['mic_scaler'] = scaler
    print(f"MIC label scale: activity in [0,1] = (-log10(MIC_uM) - {scaler['min']:.3f}) / "
          f"{scaler['span']:.3f}; metrics reported in -log10(MIC/uM)", flush=True)

    return valid_data

class DNNRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 64], dropout: float = 0.3):
        super(DNNRegressor, self).__init__()
        self.layer_norm = nn.LayerNorm(input_dim)
        layers   = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for layer in self.model:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.layer_norm(x)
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
    def _get_cls_embs(self, seqs):
        device   = self.model.mlm_ESM.device
        all_embs = []
        for i in range(0, len(seqs), 32):
            batch  = seqs[i:i + 32]
            inputs = self.eval_tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            outputs = self.model.mlm_ESM(**inputs, output_hidden_states=True)  # PATCH: ESM2 needs hidden_states
            _h = getattr(outputs, 'last_hidden_state', None)  # PATCH: ESM2
            if _h is None:
                _h = outputs.hidden_states[-1]
            emb     = _h[:, 0]
            all_embs.append(emb.cpu().numpy())
        return np.vstack(all_embs)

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

        X_train = self._get_cls_embs(train_df['sequence'].tolist())
        X_val   = self._get_cls_embs(val_df['sequence'].tolist())
        X_test  = None  # PATCH: test is never embedded during training

        y_train = train_df['activity'].values.astype(np.float32)
        y_val   = val_df['activity'].values.astype(np.float32)
        y_test  = None  # PATCH: test labels are never read during training

        train_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_train).to(device), torch.FloatTensor(y_train).to(device)), batch_size=32, shuffle=True)
        val_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_val).to(device), torch.FloatTensor(y_val).to(device)), batch_size=32, shuffle=False)

        input_dim = X_train.shape[1]
        regressor = DNNRegressor( input_dim=input_dim, hidden_dims=[256, 64], dropout=0.3).to(device)
        optimizer = torch.optim.AdamW(regressor.parameters(), lr=0.001, weight_decay=0.01)  # PATCH: was Adam wd 5e-4 (underfits)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        best_state    = None

        with torch.enable_grad():
            for reg_epoch in range(1, 301):  # PATCH: was 500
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
            val_preds = regressor(torch.FloatTensor(X_val).to(device)).squeeze().cpu().numpy()  # PATCH: was X_test

        # Scored in -log10(MIC/uM), not the [0,1] squashed `activity` column.
        # regression_metrics already casts to native Python float — numpy float32
        # is not JSON-serializable and these go to results.json/best_metrics.json.
        m = regression_metrics(y_val, val_preds, self.mic_scaler)  # PATCH: was y_test
        r2, pcc, mse, rmse = m['R2'], m['PCC'], m['MSE'], m['RMSE']

        print(f"  Regression Probe (VAL) [-log10 MIC] — R²={r2:.4f} | PCC={pcc:.4f} | "
              f"MSE={mse:.4f} | RMSE={rmse:.4f} | MAE={m['MAE']:.4f} "
              f"({m['median_fold_error']:.2f}x median fold error)", flush=True)
        if not hasattr(self, 'regression_probe_history'):
            self.regression_probe_history = []
        self.regression_probe_history.append(dict(m, epoch=epoch))

        # Keep only the single best-test-R² checkpoint (overwrite), instead of one
        # 2.3 GB checkpoint per improving epoch — avoids a ~750 GB sweep footprint.
        if not hasattr(self, 'best_probe_r2'):
            self.best_probe_r2 = float('-inf')
        if r2 > self.best_probe_r2:
            self.best_probe_r2 = r2
            best_dir = os.path.join(self.args.output_dir, "best_checkpoint")
            os.makedirs(best_dir, exist_ok=True)
            self.model.mlm_ESM.save_pretrained(best_dir)
            self.eval_tokenizer.save_pretrained(best_dir)
            with open(os.path.join(best_dir, "best_metrics.json"), "w") as f:
                json.dump(dict(m, epoch=epoch), f, indent=2)
            print(f"  [*] New best VAL probe R²={r2:.4f} (epoch {epoch}) — saved checkpoint to {best_dir}", flush=True)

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
#        slurm-20751657.outif self.args.max_steps > 0:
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
                    f"Caching weights; probe runs once after training.",
                    flush=True,
                )
                best_val_loss = avg_val_loss
                self._best_val_epoch = epoch  # PATCH: probe deferred
                self._best_val_state = {k: v.detach().cpu().clone()
                                        for k, v in self.model.mlm_ESM.state_dict().items()}
            else:
                print(
                    f"[!] Val loss did not improve. "
                    f"Skipping regression probe.",
                    flush=True,
                )

            self.model.train()

            if self.args.max_steps > 0 \
                    and global_step >= self.args.max_steps:
                break

        # PATCH: the single probe, on the restored best-val-loss weights.
        if getattr(self, '_best_val_state', None) is not None:
            print(f"\n[*] Restoring best-val-loss weights (epoch "
                  f"{self._best_val_epoch}) and probing once.", flush=True)
            _dev = next(self.model.mlm_ESM.parameters()).device
            self.model.mlm_ESM.load_state_dict(
                {k: v.to(_dev) for k, v in self._best_val_state.items()})
            # Force the save: this checkpoint is the selected model for this
            # config even if contrastive training scored below the stock
            # pre-training baseline, which would otherwise win the max.
            self.best_probe_r2 = float('-inf')
            self.run_domain_evaluation(self._best_val_epoch)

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

        self.save_results()

        return TrainOutput(global_step, tr_loss.item() / global_step, {})

    def save_results(self):
        """Persist this run's hyperparameter config and best test performance.

        Selection: because run_domain_evaluation() only runs when the validation
        loss improves, the *last* entry in regression_probe_history corresponds to
        the epoch with the lowest validation loss — i.e. the model-selected result
        with no test-set peeking. We also record the best test R² across epochs for
        reference.
        """
        history = getattr(self, 'regression_probe_history', None)
        if not history:
            print("No regression probe history to save.", flush=True)
            return

        model_args = getattr(self, 'model_args', None)
        config = {
            'learning_rate':               self.args.learning_rate,
            'per_device_train_batch_size': self.args.per_device_train_batch_size,
            'num_train_epochs':            self.args.num_train_epochs,
            'seed':                        self.args.seed,
            'mlm_weight':      getattr(model_args, 'mlm_weight', None),
            'rnc_temperature': getattr(model_args, 'rnc_temperature', None),
            'pooler_type':     getattr(model_args, 'pooler_type', None),
        }

        # best-val-loss epoch = last probe entry (val loss is monotonically
        # decreasing at each probe trigger)
        selected = history[-1]
        # best test R² across all probe runs (reference only)
        best_by_r2 = max(history, key=lambda e: e['R2'])

        results = {
            'output_dir':      self.args.output_dir,
            'config':          config,
            'metric_units':    NEG_LOG10_UNITS,
            'mic_scaler':      getattr(self, 'mic_scaler', None),
            'selected_by_val': selected,
            'best_by_val_probe_r2': best_by_r2,  # PATCH: val, not test
            'history':         history,
        }

        os.makedirs(self.args.output_dir, exist_ok=True)
        results_path = os.path.join(self.args.output_dir, 'results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(
            f"\n=== Saved results to {results_path} === (metrics in -log10 MIC/uM)\n"
            f"  [selected by val] R²={selected['R2']:.4f} | "
            f"PCC={selected['PCC']:.4f} | RMSE={selected['RMSE']:.4f} "
            f"(epoch {selected['epoch']})\n"
            f"  [best test R²]    R²={best_by_r2['R2']:.4f} | "
            f"PCC={best_by_r2['PCC']:.4f} | RMSE={best_by_r2['RMSE']:.4f} "
            f"(epoch {best_by_r2['epoch']})",
            flush=True,
        )
