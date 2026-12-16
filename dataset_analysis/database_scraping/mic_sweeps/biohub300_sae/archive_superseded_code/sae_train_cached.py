#!/usr/bin/env python3
"""Train a JumpReLU SAE on cached CLS activations, and score it.

Two jobs in one module:

  1. Reproduce censored_sae's SAE training exactly, minus the ESM forward
     passes, which stage 0 already did. `CachedRunnerConfig`'s defaults are
     training_SAE.ESMJumpReLUSAERunnerConfig's values verbatim -- expansion 16,
     l0_coefficient 5e-4, lr 3e-4, 30000 steps, JumpReLU/tanh, bandwidth 2.0,
     init threshold 0.05, pre-act loss 3e-6, buffer 128 x 32 -- so running with
     no overrides is the old recipe on the new encoder.

  2. Expose those knobs, and score each trained SAE on metrics that mean
     something for this project, so they can be tuned (see hp_sweep.py).

`CachedActivationRunner` subclasses training_SAE.ESMJumpReLURunner and replaces
only the two things that touch the encoder: __init__ (no model load) and
_iterate_raw_activations (yields from the cache instead of running ESM).
_create_data_provider is inherited untouched, so the mixing-buffer semantics --
buffer of 128 x 32 raw vectors, reshuffled, drawn as batches of 124 -- are the
originals by construction rather than by copy.

WHAT IS SCORED, and why these and not just reconstruction loss.

An SAE that reconstructs perfectly with 18k dead features is useless to stages
4-7, which fit surrogates to *individual* features and gate on how many of them
track MIC. So each config reports:

  reconstruction   explained variance and MSE, on the held-out val partition,
                   over the FULL split rather than the 10 sampled batches the
                   original evaluator used -- deterministic, and comparable
                   across configs.
  sparsity         mean L0 (features above 1e-6, the threshold analyse_SAE
                   uses to call a feature "active").
  dictionary use   dead fraction over all 10,415 sequences, and how many
                   features fire on at least 1% of them. censored_sae's SAE
                   left 89.2% of its dictionary dead; that is the number this
                   sweep is mainly trying to move.
  MIC information  ridge probe from SAE codes to activity, fit on partition 1,
                   ridge strength chosen on partition 2. Answers "did the
                   sparse code keep what the encoder knew about MIC".
  MIC features     count of features whose |Pearson r| against activity on
                   train+val clears 0.30 -- the exact population stages 5 and 6
                   run on (--min-mic-pcc 0.30). A config that reconstructs well
                   but yields 12 such features cannot support the analysis.

SELECTION RULE, fixed before the sweep ran and not revised after seeing it:
primary criterion is the val ridge-probe R2 on SAE codes, among configs whose
val explained variance is at least 0.99 (i.e. the code is still a faithful
reconstruction, which is what licenses reading features as a decomposition of
the activation). Ties inside 0.005 R2 go to the lower dead fraction. Test-split
numbers are computed for reporting and are never used to choose.

Seeding: the original script seeded nothing, so its run was not reproducible.
This one seeds torch/numpy/random per config, so differences between grid cells
are differences in hyperparameters rather than in draw. That also means an
exact bit-for-bit rerun of the old numbers is not on offer here, only the same
recipe.
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

ESMC_DIR = ('/home/kinjal14/scratch.energybio/AMP_Discovery/regression_gdl/'
            'esm-AxP-GDL/models/esmc_contrastive')
sys.path.insert(0, ESMC_DIR)

import training_SAE as T  # noqa: E402
from sae_lens import JumpReLUTrainingSAEConfig  # noqa: E402
from sae_lens.config import LoggingConfig, SAETrainerConfig  # noqa: E402
from sae_lens.saes.sae import TrainingSAE  # noqa: E402
from sae_lens.training.sae_trainer import SAETrainer  # noqa: E402

ACTIVE_THRESHOLD = 1e-6      # analyse_SAE.py's definition of "active"
MIC_PCC_GATE = 0.30          # stages 5 and 6's --min-mic-pcc


@dataclass
class CachedRunnerConfig:
    """Defaults are training_SAE.ESMJumpReLUSAERunnerConfig's, verbatim."""

    output_path: str = ""

    total_training_steps: int = 30000
    batch_size: int = 124
    batch_size_prompts: int = 32
    lr: float = 3e-4
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    d_in: int = 0
    expansion_factor: int = 16
    l0_coefficient: float = 0.0005
    jumprelu_bandwidth: float = 2.0
    n_batches_in_buffer: int = 128

    # Knobs training_SAE.py hardcoded inside the JumpReLUTrainingSAEConfig call.
    # Named here so the sweep can move them; values are what it passed.
    jumprelu_init_threshold: float = 0.05
    jumprelu_tanh_scale: float = 4.0
    jumprelu_sparsity_loss_mode: str = "tanh"
    pre_act_loss_coefficient: float = 3e-6
    normalize_activations: str = "expected_average_only_in"

    seed: int = 42


class CachedActivationRunner(T.ESMJumpReLURunner):
    """training_SAE.ESMJumpReLURunner with the encoder replaced by a cache."""

    def __init__(self, cfg: CachedRunnerConfig, train_acts: np.ndarray,
                 eval_acts: np.ndarray):
        self.cfg = cfg
        self.model = None
        self.tokenizer = None

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

        self._train_acts = torch.from_numpy(np.ascontiguousarray(train_acts))
        self._eval_acts = torch.from_numpy(np.ascontiguousarray(eval_acts))
        self.cfg.d_in = int(train_acts.shape[1])

        # Kept for API parity with the parent, which the inherited
        # _create_data_provider does not read but run()-alikes might.
        self.train_sequences = [None] * len(train_acts)
        self.eval_sequences = [None] * len(eval_acts)
        self.total_training_samples = cfg.total_training_steps * cfg.batch_size

        sae_cfg = JumpReLUTrainingSAEConfig(
            d_in=self.cfg.d_in,
            d_sae=self.cfg.d_in * self.cfg.expansion_factor,
            l0_coefficient=self.cfg.l0_coefficient,
            jumprelu_sparsity_loss_mode=self.cfg.jumprelu_sparsity_loss_mode,
            jumprelu_tanh_scale=self.cfg.jumprelu_tanh_scale,
            jumprelu_bandwidth=self.cfg.jumprelu_bandwidth,
            jumprelu_init_threshold=self.cfg.jumprelu_init_threshold,
            pre_act_loss_coefficient=self.cfg.pre_act_loss_coefficient,
            normalize_activations=self.cfg.normalize_activations,
            l0_warm_up_steps=self.cfg.total_training_steps,
        )
        self.sae = TrainingSAE.from_dict(sae_cfg.to_dict()).to(cfg.device)

    def _iterate_raw_activations(self, sequence_list):
        """Same contract as the parent: an endless stream of (32, d_in) blocks.

        The parent reshuffles the sequence list each pass and runs ESM per
        block; here the activations are already computed, so a permutation of
        the row index does the same job. `sequence_list` is the marker list set
        in __init__, and its identity selects which split to draw from -- the
        parent calls this once per provider with self.train_sequences or
        self.eval_sequences.
        """
        acts = (self._train_acts if sequence_list is self.train_sequences
                else self._eval_acts)
        n = acts.shape[0]
        while True:
            order = torch.randperm(n)
            for i in range(0, n, self.cfg.batch_size_prompts):
                yield acts[order[i:i + self.cfg.batch_size_prompts]].to(self.cfg.device)

    def fit(self):
        """The parent's run(), stripped of its print-only evaluator passes.

        Same SAETrainerConfig values; the trainer folds the activation-norm
        scaling factor into the weights before returning, so everything scored
        afterwards runs on raw activations, exactly as the saved inference
        model does.
        """
        train_provider = self._create_data_provider(self.train_sequences)
        trainer_cfg = SAETrainerConfig(
            total_training_samples=self.total_training_samples,
            train_batch_size_samples=self.cfg.batch_size,
            device=self.cfg.device,
            lr=self.cfg.lr,
            lr_end=self.cfg.lr / 10,
            lr_scheduler_name="constant",
            lr_warm_up_steps=1000,
            adam_beta1=0.9,
            adam_beta2=0.999,
            lr_decay_steps=self.cfg.total_training_steps // 5,
            n_restart_cycles=1,
            autocast=True,
            dead_feature_window=1000,
            feature_sampling_window=2000,
            n_checkpoints=0,
            checkpoint_path=None,
            save_final_checkpoint=False,
            logger=LoggingConfig(log_to_wandb=False),
        )
        trainer = SAETrainer(
            cfg=trainer_cfg,
            sae=self.sae,
            data_provider=train_provider,
            evaluator=None,
        )
        return trainer.fit()


# ---------------------------------------------------------------- scoring


@torch.no_grad()
def encode_all(sae, acts, device, batch=512):
    out = []
    for i in range(0, len(acts), batch):
        chunk = torch.from_numpy(acts[i:i + batch]).to(device)
        out.append(sae.encode(chunk).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def reconstruction_metrics(sae, acts, device, batch=512):
    """Explained variance / MSE / L0 over a full split, on raw activations.

    EV is 1 - SS_res/SS_tot with SS_tot taken against the split mean, which is
    the textbook quantity. The original evaluator computed it per 124-row batch
    against that batch's mean and averaged, which is noisier and slightly
    optimistic; numbers here are therefore not identical to the ones in
    censored_sae's stage-1 log even for the same SAE.
    """
    x = torch.from_numpy(acts)
    recon, l0 = [], []
    for i in range(0, len(acts), batch):
        chunk = x[i:i + batch].to(device)
        enc = sae.encode(chunk)
        recon.append(sae.decode(enc).float().cpu())
        l0.append((enc > ACTIVE_THRESHOLD).float().sum(-1).cpu())
    recon = torch.cat(recon)
    ss_res = (x - recon).pow(2).sum().item()
    ss_tot = (x - x.mean(0, keepdim=True)).pow(2).sum().item()
    return {
        "mse": (x - recon).pow(2).mean().item(),
        "explained_variance": 1.0 - ss_res / ss_tot,
        "l0": torch.cat(l0).mean().item(),
    }


def ridge_probe(codes_tr, y_tr, codes_va, y_va, codes_te, y_te, device):
    """Dual-form ridge from SAE codes to activity; alpha chosen on val.

    Dual form because d_sae (7.7k-30.7k) exceeds n_train (8320), so solving in
    sample space is both smaller and better conditioned. Centred, no intercept
    term needed. Returns val R2 (the selection number) and test R2 (reported
    only).
    """
    Xtr = codes_tr.to(device).double()
    mu, ymu = Xtr.mean(0, keepdim=True), float(y_tr.mean())
    Xtr = Xtr - mu
    ytr = torch.from_numpy(y_tr - ymu).to(device).double()
    K = Xtr @ Xtr.T
    n = K.shape[0]
    eye = torch.eye(n, device=device, dtype=torch.float64)

    def r2(codes, y, dual):
        pred = ((codes.to(device).double() - mu) @ (Xtr.T @ dual)).cpu().numpy() + ymu
        return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    best = None
    for alpha in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        dual = torch.linalg.solve(K + alpha * eye, ytr)
        val = r2(codes_va, y_va, dual)
        if best is None or val > best[1]:
            best = (alpha, val, r2(codes_te, y_te, dual))
    return {"alpha": best[0], "val_r2": best[1], "test_r2": best[2]}


def mic_correlated_feature_count(codes_trval, y_trval, gate=MIC_PCC_GATE):
    """How many features stages 5/6 would be allowed to run on."""
    X = codes_trval.numpy()
    xc = X - X.mean(0, keepdims=True)
    yc = y_trval - y_trval.mean()
    denom = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.nan_to_num((xc * yc[:, None]).sum(0) / denom, nan=0.0)
    return {
        "n_mic_pcc_gt_030": int((np.abs(r) > gate).sum()),
        "n_mic_pcc_gt_020": int((np.abs(r) > 0.20).sum()),
        "max_abs_mic_pcc": float(np.abs(r).max()),
    }


def score_sae(sae, acts, partition, activity, device):
    tr, va, te = (partition == 1), (partition == 2), (partition == 3)
    metrics = {
        "train": reconstruction_metrics(sae, acts[tr], device),
        "val": reconstruction_metrics(sae, acts[va], device),
        "test": reconstruction_metrics(sae, acts[te], device),
    }

    codes_all = encode_all(sae, acts, device)
    # torch will not index with a numpy bool array, so carry torch masks too.
    t_tr, t_va, t_te = (torch.from_numpy(tr), torch.from_numpy(va), torch.from_numpy(te))
    active = (codes_all > ACTIVE_THRESHOLD).numpy()
    freq = active.sum(0)
    n_seq, d_sae = active.shape
    metrics["dictionary"] = {
        "d_sae": int(d_sae),
        "n_dead": int((freq == 0).sum()),
        "dead_frac": float((freq == 0).mean()),
        "n_alive": int((freq > 0).sum()),
        "n_active_ge_1pct": int((freq >= 0.01 * n_seq).sum()),
        "n_active_ge_10pct": int((freq >= 0.10 * n_seq).sum()),
    }

    metrics["probe"] = ridge_probe(
        codes_all[t_tr], activity[tr], codes_all[t_va], activity[va],
        codes_all[t_te], activity[te], device)
    metrics["mic_features"] = mic_correlated_feature_count(
        codes_all[t_tr | t_va], activity[tr | va])
    return metrics


def load_cache(path):
    z = np.load(path, allow_pickle=True)
    return (z["cls"].astype(np.float32), z["partition"].astype(int),
            z["activity"].astype(np.float64), json.loads(str(z["meta"])))


def train_and_score(cfg: CachedRunnerConfig, cache_path: str, save: bool = True):
    acts, partition, activity, meta = load_cache(cache_path)
    runner = CachedActivationRunner(cfg, acts[partition == 1], acts[partition == 2])
    print(f"[sae] d_in={cfg.d_in} d_sae={cfg.d_in * cfg.expansion_factor} "
          f"steps={cfg.total_training_steps} lr={cfg.lr} "
          f"l0c={cfg.l0_coefficient} bw={cfg.jumprelu_bandwidth} "
          f"thr0={cfg.jumprelu_init_threshold} seed={cfg.seed}", flush=True)

    t0 = time.time()
    sae = runner.fit()
    train_seconds = time.time() - t0
    sae.eval()

    metrics = score_sae(sae, acts, partition, activity, cfg.device)
    metrics["train_seconds"] = train_seconds
    metrics["cache_meta"] = meta

    if save and cfg.output_path:
        os.makedirs(cfg.output_path, exist_ok=True)
        sae.save_inference_model(cfg.output_path)
        print(f"[sae] saved {cfg.output_path}", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--results", default="")
    ap.add_argument("--expansion-factor", type=int, default=16)
    ap.add_argument("--l0-coefficient", type=float, default=5e-4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--jumprelu-bandwidth", type=float, default=2.0)
    ap.add_argument("--jumprelu-init-threshold", type=float, default=0.05)
    ap.add_argument("--total-training-steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    results_path = args.results or os.path.join(args.output_path, "metrics.json")
    if os.path.exists(results_path):
        print(f"[sae] {results_path} exists -- skipping (resumable)", flush=True)
        return

    cfg = CachedRunnerConfig(
        output_path=args.output_path,
        expansion_factor=args.expansion_factor,
        l0_coefficient=args.l0_coefficient,
        lr=args.lr,
        jumprelu_bandwidth=args.jumprelu_bandwidth,
        jumprelu_init_threshold=args.jumprelu_init_threshold,
        total_training_steps=args.total_training_steps,
        seed=args.seed,
    )
    metrics = train_and_score(cfg, args.cache)
    metrics["tag"] = args.tag or os.path.basename(args.output_path)
    metrics["config"] = asdict(cfg)

    os.makedirs(os.path.dirname(os.path.abspath(results_path)), exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)

    d = metrics["dictionary"]
    print(f"[sae] val EV {metrics['val']['explained_variance']:.4f}  "
          f"L0 {metrics['val']['l0']:.1f}  "
          f"dead {d['dead_frac'] * 100:.1f}%  "
          f"alive {d['n_alive']}  "
          f"probe val R2 {metrics['probe']['val_r2']:.4f} "
          f"test R2 {metrics['probe']['test_r2']:.4f}  "
          f"MIC|r|>0.3 {metrics['mic_features']['n_mic_pcc_gt_030']}", flush=True)
    print(f"[sae] wrote {results_path}", flush=True)


if __name__ == "__main__":
    main()
