import logging
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Union, List, Dict, Tuple
import torch
import collections
import random

from datasets import load_dataset

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_MASKED_LM_MAPPING,
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed)

from transformers.tokenization_utils_base import BatchEncoding, PaddingStrategy, PreTrainedTokenizerBase
from transformers.trainer_utils import is_main_process
from transformers.data.data_collator import DataCollatorForLanguageModeling
from cse.models_rnc_postmlm import CL
from cse.trainers_rnc_meanpool import CLTrainer
from transformers import AutoTokenizer, AutoConfig, AutoModel
from transformers import get_linear_schedule_with_warmup
import pandas as pd
from cse.trainers_rnc_meanpool import load_mic_data
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr


logger = logging.getLogger(__name__)


MIC_CSV_PATH    = "Ecoli_all_sources_partition3.csv"
MIC_SCALER_PATH = "mic_scaler_all_sources.pkl"
MIC_LOGS_DIR    = "./mic_data_logs"

@dataclass
class ModelArguments:
    temp: float = field(default=0.05,metadata={"help": "Temperature for softmax."})
    pooler_type: str = field(default="cls", metadata={"help": "What kind of pooler to use (cls, cls_before_pooler, avg, avg_top2, avg_first_last)."})
    do_mlm: bool = field(default=True, metadata={"help": "Whether to use MLM auxiliary objective."})
    mlm_weight: float = field(default=0.1,metadata={"help": "Weight for MLM auxiliary objective (only effective if --do_mlm)."})

@dataclass
class DataTrainingArguments:
    max_seq_length: Optional[int] = field(default=300, metadata={"help": "The maximum total input sequence length after tokenization. Sequences longer ""than this will be truncated."},)
    pad_to_max_length: bool = field(default=False,metadata={"help": "Whether to pad all samples to `max_seq_length`. ""If False, will pad the samples dynamically when batching to the maximum length in the batch."},)
    mlm_probability: float = field(default=0.15, metadata={"help": "Ratio of tokens to mask for MLM (only effective if --do_mlm)"})


@dataclass
class OurTrainingArguments(TrainingArguments):
    pass

class MICDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer, max_seq_length, pad_to_max_length):
        self.df                = df.reset_index(drop=True)
        self.tokenizer         = tokenizer
        self.max_seq_length    = max_seq_length
        self.pad_to_max_length = pad_to_max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row       = self.df.iloc[idx]
        tokenized = self.tokenizer(
            row['sequence'],
            max_length=self.max_seq_length,
            truncation=True,
            padding="max_length" if self.pad_to_max_length else False,
        )
        tokenized["mic_label"] = float(row['activity'])
        return tokenized

@dataclass
class SimCSEDataCollator:
    tokenizer: transformers.PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    do_mlm: bool = True
    mlm_probability: float = 0.15
    def __call__(self, features):
        mic_label = torch.tensor([f["mic_label"] for f in features], dtype=torch.float)
        no_label_features = [{k: f[k] for k in f if k != "mic_label"} for f in features]
        batch = self.tokenizer.pad(no_label_features, padding=self.padding, max_length=self.max_length, return_tensors="pt")
        batch["mic_label"] = mic_label
#        batch["special_tokens_mask"] = torch.tensor([self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in batch["input_ids"].tolist()], dtype=torch.long)
        if self.do_mlm:
            batch["mlm_input_ids"], batch["mlm_labels"] = self.mask_tokens(batch["input_ids"])
        return batch
    def mask_tokens(self, input_ids, mask_probability=0.15):

        mlm_input_ids = input_ids.clone()
        labels = input_ids.clone()
        probability_matrix = torch.full(labels.shape, mask_probability)
        special_tokens_mask = [self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()]
        probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        mlm_input_ids[indices_replaced] = self.tokenizer.mask_token_id
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_tokens = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        mlm_input_ids[indices_random] = random_tokens[indices_random]

        return mlm_input_ids, labels


def main():

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, OurTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    set_seed(training_args.seed)

    model_name="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMC_large"
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)


    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = CL(config=config, model_args=model_args)

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=training_args.learning_rate, fused=True)

    mic_df = load_mic_data(csv_file_path=MIC_CSV_PATH, output_dir=MIC_LOGS_DIR)

    train_df = mic_df[mic_df['partition'] == 1].reset_index(drop=True)
    val_df   = mic_df[mic_df['partition'] == 2].reset_index(drop=True)

    print(f"Training on {len(train_df)} sequences, " f"validating on {len(val_df)} sequences.", flush=True)

    train_dataset = MICDataset(train_df, tokenizer, data_args.max_seq_length, data_args.pad_to_max_length)
    eval_dataset = MICDataset(val_df, tokenizer, data_args.max_seq_length, data_args.pad_to_max_length)

    steps_per_epoch         = (len(train_dataset) // training_args.per_device_train_batch_size)

    print(f"Training on {len(train_df)} sequences, " f"validating on {len(val_df)} sequences.", flush=True)

    training_args.max_steps = (steps_per_epoch * int(training_args.num_train_epochs))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0.1 * training_args.max_steps, num_training_steps=training_args.max_steps)

    data_collator = SimCSEDataCollator(tokenizer=tokenizer, padding=True, max_length=data_args.max_seq_length, do_mlm=model_args.do_mlm, mlm_probability=data_args.mlm_probability)
    print ("I am here 1", flush=True)
    trainer = CLTrainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator, optimizers=(optimizer, scheduler))
    print ("I am here 2", flush=True)
    trainer.model_args = model_args

    if training_args.do_train:
        trainer.set_eval_data(tokenizer=tokenizer, mic_df=mic_df)
        trainer.train()




if __name__ == "__main__":
    main()
