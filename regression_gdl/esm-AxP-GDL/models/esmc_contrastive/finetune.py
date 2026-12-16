from transformers import AutoModelForMaskedLM
from transformers import AutoTokenizer
import torch

from datasets import Dataset, DatasetDict
from pathlib import Path
from transformers import DataCollatorForLanguageModeling
from torch.utils.data import DataLoader
from transformers import default_data_collator
from torch.optim import AdamW
from accelerate import Accelerator
from transformers import get_scheduler

from tqdm.auto import tqdm
import torch
import math


seqs = [ln.strip() for ln in Path("unique_combined_sequences.txt").read_text().splitlines() if ln.strip()]

base = Dataset.from_dict({"seq": seqs})
splits = base.train_test_split(test_size=0.2, seed=42)  # change 0.2 if you want

ds_sequences = DatasetDict({
    "train": splits["train"],
    "test": splits["test"],
})
model = AutoModelForMaskedLM.from_pretrained("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMC_large", trust_remote_code=True)
tokenizer = model.tokenizer

def tokenize_function(examples):
    result = tokenizer(examples["seq"])
    return result


def insert_random_mask(batch):
    features = [dict(zip(batch, t)) for t in zip(*batch.values())]
    masked_inputs = data_collator(features)
    # Create a new "masked" column for each column in the dataset
    return {"masked_" + k: v.numpy() for k, v in masked_inputs.items()}

tokenized_datasets = ds_sequences.map(tokenize_function, batched=True, remove_columns=["seq"])

chunk_size = 30

def group_texts(examples):
    # Concatenate all texts
    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
    # Compute length of concatenated texts
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    # We drop the last chunk if it's smaller than chunk_size
    total_length = (total_length // chunk_size) * chunk_size
    # Split by chunks of max_len
    result = {
        k: [t[i : i + chunk_size] for i in range(0, total_length, chunk_size)]
        for k, t in concatenated_examples.items()
    }
    # Create a new labels column
    result["labels"] = result["input_ids"].copy()
    return result

lm_datasets = tokenized_datasets.map(group_texts, batched=True)


data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=0.15)

def insert_random_mask(batch):
    features = [dict(zip(batch, t)) for t in zip(*batch.values())]
    masked_inputs = data_collator(features)
    # Create a new "masked" column for each column in the dataset
    return {"masked_" + k: v.numpy() for k, v in masked_inputs.items()}

lm_test_dataset = lm_datasets["test"].map(
    insert_random_mask,
    batched=True,
    remove_columns=lm_datasets["test"].column_names,
)

lm_test_dataset = lm_test_dataset.rename_columns(
    {
        "masked_input_ids": "input_ids",
        "masked_attention_mask": "attention_mask",
        "masked_labels": "labels",
    }
)


batch_size = 64

train_dataloader = DataLoader(
    lm_datasets["train"],
    shuffle=True,
    batch_size=batch_size,
    collate_fn=data_collator,
)

eval_dataloader = DataLoader(
    lm_test_dataset, batch_size=batch_size, collate_fn=default_data_collator
)

optimizer = AdamW(model.parameters(), lr=5e-5)

accelerator = Accelerator()
model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
    model, optimizer, train_dataloader, eval_dataloader
)

num_train_epochs = 45
num_update_steps_per_epoch = len(train_dataloader)
num_training_steps = num_train_epochs * num_update_steps_per_epoch

lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps,
)

output_dir = "ESMC_finetuned"

progress_bar = tqdm(range(num_training_steps))

for epoch in range(num_train_epochs):
    model.eval()
    losses = []
    for step, batch in enumerate(eval_dataloader):
        with torch.no_grad():
            outputs = model(**batch)

        loss = outputs.loss
        losses.append(accelerator.gather(loss.repeat(batch_size)))

    losses = torch.cat(losses)
    losses = losses[: len(eval_dataloader)]
    try:
        perplexity = math.exp(torch.mean(losses))
    except OverflowError:
        perplexity = float("inf")

    print(f">>> Epoch {epoch}: Perplexity: {perplexity}")

    # Training
    model.train()
    for batch in train_dataloader:
        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)

    # Evaluation
#    model.eval()
#    losses = []
#    for step, batch in enumerate(eval_dataloader):
#        with torch.no_grad():
#            outputs = model(**batch)

#        loss = outputs.loss
#        losses.append(accelerator.gather(loss.repeat(batch_size)))

#    losses = torch.cat(losses)
#    losses = losses[: len(eval_dataset)]
#    try:
#        perplexity = math.exp(torch.mean(losses))
#    except OverflowError:
#        perplexity = float("inf")

    # Save and upload
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(output_dir, save_function=accelerator.save)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)


print (tokenizer.decode(lm_datasets["train"][1]["input_ids"]))
print (tokenizer.decode(lm_datasets["train"][1]["labels"]))


print (tokenized_datasets, flush=True)
print (lm_datasets, flush=True)


#text = "AAAAKKKL" + tokenizer.mask_token

#print (text)

#inputs = tokenizer(text, return_tensors="pt")
#token_logits = model(**inputs).logits
# Find the location of [MASK] and extract its logits
#mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
#mask_token_logits = token_logits[0, mask_token_index, :]
# Pick the [MASK] candidates with the highest logits
#print (mask_token_logits)
#top_5_tokens = torch.topk(mask_token_logits, 5, dim=1).indices[0].tolist()

#for token in top_5_tokens:
#    print(f"'>>> {text.replace(tokenizer.mask_token, tokenizer.decode([token]))}'")
