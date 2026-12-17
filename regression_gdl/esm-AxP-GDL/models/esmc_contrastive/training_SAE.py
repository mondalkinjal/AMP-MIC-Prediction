import torch
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any
from transformers import AutoModelForMaskedLM, AutoTokenizer

from sae_lens.training.sae_trainer import SAETrainer, Evaluator
from sae_lens.training.mixing_buffer import mixing_buffer
from sae_lens.config import SAETrainerConfig, LoggingConfig
from sae_lens.saes.sae import TrainingSAE
from sae_lens import JumpReLUTrainingSAEConfig
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.types import DataProvider

import pandas as pd
import random

@dataclass
class ESMJumpReLUSAERunnerConfig:
    model_path: str = "output/esm_600M_contrastive/esm_checkpoints_epoch_20"
    dataset_path: str = "Ecoli_all_sources_partition3.csv"
    output_path: str = "sae_output/esm_jumprelu_sae_epoch_20"

    total_training_steps: int = 30000
    batch_size: int = 124
    batch_size_prompts: int = 32
    max_seq_length: int = 128
    lr: float = 3e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    training_samples: int = 0
    d_in: int = None
    expansion_factor: int = 16
    l0_coefficient: float = 0.0005
    jumprelu_bandwidth: float = 2.0
    n_batches_in_buffer: int = 128

def create_custom_evaluator(eval_provider: DataProvider, n_eval_batches: int, dataset_name: str = "Eval"):
    def my_evaluator(sae: TrainingSAE[Any], train_provider: DataProvider, activation_scaler: ActivationScaler) -> dict[str, float]:
        sae.eval()
        eval_batches = [next(eval_provider) for _ in range(n_eval_batches)]
        metrics: dict[str, float] = {"mse": 0.0, "l0": 0.0, "explained_variance": 0.0}

        with torch.no_grad():
            for batch in eval_batches:
                batch = batch.to(sae.device)
                scaled_batch = activation_scaler(batch)

                encoded = sae.encode(scaled_batch)
                decoded = sae.decode(encoded)

                mse = (scaled_batch - decoded).pow(2).mean()
                l0 = (encoded != 0).float().sum(dim=-1).mean()

                per_token_l2_loss = (decoded - scaled_batch).pow(2).sum(dim=-1).mean()
                total_variance = (scaled_batch - scaled_batch.mean(dim=0)).pow(2).sum(dim=-1).mean()
                explained_var = 1.0 - (per_token_l2_loss / total_variance)

                metrics["mse"] += mse.item()
                metrics["l0"] += l0.item()
                metrics["explained_variance"] += explained_var.item()

        avg_metrics = {k: v / len(eval_batches) for k, v in metrics.items()}

        print("\n" + "="*30, flush=True)
        print(f"EVALUATION (Partition 2)", flush=True)
        print(f"MSE:                {avg_metrics['mse']:.6f}", flush=True)
        print(f"L0 (Sparsity):      {avg_metrics['l0']:.2f}", flush=True)
        print(f"Explained Variance: {avg_metrics['explained_variance']:.4f}", flush=True)
        print("="*30 + "\n", flush=True)

        sae.train()
        return {f"eval_{dataset_name}/{k}": v for k, v in avg_metrics.items()}
    return my_evaluator

class ESMJumpReLURunner:
    def __init__(self, cfg: ESMJumpReLUSAERunnerConfig):
        self.cfg = cfg

        print(f"Loading ESM from: {cfg.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
        self.model = AutoModelForMaskedLM.from_pretrained(cfg.model_path, trust_remote_code=True).to(cfg.device)
        self.model.eval()

        # AUTOMATICALLY GET DIMENSION:
        # Pulls the hidden_size (e.g., 1280 for ESM-Large) directly from the config
        self.cfg.d_in = self.model.config.hidden_size
        print(f"Detected Model Hidden Dimension (d_in): {self.cfg.d_in}")

        df = pd.read_csv(cfg.dataset_path)
        self.train_sequences = df[df['partition'] == 1]['sequence'].tolist()
        self.eval_sequences = df[df['partition'] == 2]['sequence'].tolist()

        self.total_training_samples = self.cfg.total_training_steps * self.cfg.batch_size

        sae_cfg = JumpReLUTrainingSAEConfig(
            d_in=self.cfg.d_in,
            d_sae=self.cfg.d_in * self.cfg.expansion_factor,
            l0_coefficient=self.cfg.l0_coefficient,
            jumprelu_sparsity_loss_mode="tanh",
            jumprelu_tanh_scale=4.0,
            jumprelu_bandwidth=self.cfg.jumprelu_bandwidth,
            jumprelu_init_threshold=0.05,
            pre_act_loss_coefficient=3e-6,
            normalize_activations="expected_average_only_in",
            l0_warm_up_steps=self.cfg.total_training_steps
        )
        self.sae = TrainingSAE.from_dict(sae_cfg.to_dict()).to(cfg.device)
    def _iterate_raw_activations(self, sequence_list: list[str]) -> Iterator[torch.Tensor]:
        seqs = list(sequence_list)
        while True:
            random.shuffle(seqs)
            for i in range(0, len(seqs), self.cfg.batch_size_prompts):
                batch_seqs = seqs[i:i + self.cfg.batch_size_prompts]
                inputs = self.tokenizer(batch_seqs, padding=True, truncation=True, max_length=self.cfg.max_seq_length, return_tensors="pt").to(self.cfg.device)
                with torch.no_grad():
                    outputs = self.model(**inputs, output_hidden_states=True)
                    cls_activations = outputs.hidden_states[-1][:, 0, :]
                yield cls_activations
    def _create_data_provider(self, sequence_list: list[str]) -> DataProvider:
        buffer_size = max(self.cfg.n_batches_in_buffer * self.cfg.batch_size_prompts, self.cfg.batch_size * 4)
        return mixing_buffer(
            buffer_size=buffer_size,
            batch_size=self.cfg.batch_size,
            activations_loader=self._iterate_raw_activations(sequence_list))

    def run(self) -> TrainingSAE[Any]:
        train_provider = self._create_data_provider(self.train_sequences)
        eval_provider = self._create_data_provider(self.eval_sequences)


        n_train_full_batches = max(1, len(self.train_sequences) // self.cfg.batch_size)
        n_eval_full_batches = max(1, len(self.eval_sequences) // self.cfg.batch_size)

        lr_decay_steps = self.cfg.total_training_steps // 5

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
            lr_decay_steps=lr_decay_steps,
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
            evaluator=create_custom_evaluator(eval_provider=eval_provider, n_eval_batches=10),
        )

        print(f"\n--- Starting SAE Training (Epoch 13 Source) ---", flush=True)
        print(f"Total Samples: {self.total_training_samples:,} | d_in: {self.cfg.d_in}", flush=True)

        activation_scaler = trainer.activation_scaler
        eval_fn_train = create_custom_evaluator(eval_provider=train_provider, n_eval_batches=n_train_full_batches, dataset_name="Train_Full")
        final_metrics = eval_fn_train(self.sae, train_provider, activation_scaler)


        print("metrics on train data before training:", final_metrics)

        activation_scaler = trainer.activation_scaler
        eval_fn_eval = create_custom_evaluator(eval_provider=eval_provider, n_eval_batches=n_train_full_batches, dataset_name="Eval_Full")
        final_metrics = eval_fn_eval(self.sae, train_provider, activation_scaler)

        print("metrics on eval data before training:", final_metrics)


        trained_sae = trainer.fit()

        activation_scaler = trainer.activation_scaler
        eval_fn_train_post = create_custom_evaluator(eval_provider=train_provider, n_eval_batches=n_train_full_batches, dataset_name="Train_Full_Post")
        final_metrics = eval_fn_train_post(trained_sae, train_provider, activation_scaler)

        print("metrics on train data after training:", final_metrics)

        activation_scaler = trainer.activation_scaler
        eval_fn_eval_post = create_custom_evaluator(eval_provider=eval_provider, n_eval_batches=n_train_full_batches, dataset_name="Train_Full_Post")
        final_metrics = eval_fn_eval_post(trained_sae, eval_provider, activation_scaler)

        print("metrics on eval data after training:", final_metrics)



        trained_sae.save_inference_model(self.cfg.output_path)
        return trained_sae



if __name__ == "__main__":
    config = ESMJumpReLUSAERunnerConfig()
    runner = ESMJumpReLURunner(config)
    runner.run()
