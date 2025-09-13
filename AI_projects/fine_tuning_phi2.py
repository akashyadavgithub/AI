import os
from datetime import datetime

import pandas as pd
import requests
import torch
from accelerate import Accelerator
from datasets import Dataset, DatasetDict, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

url = ""
filename = "amazon_product_details.csv"

if not os.path.exists(filename):
    print("Downloading file...")
    response = requests.get(url)
    with open(filename, "wb") as f:
        f.write(response.content)
    print("Download complete!")

df = pd.read_csv(filename, usecols=["category", "about_product", "product_name"])

df["category"] = df["category"].apply(lambda x: x.split("|")[-1])

products = df[["category", "product_name"]]
description = df[["category", "about_product"]]

products = products.rename(columns={"product_name": "text"})
description = description.rename(columns={"about_product": "text"})

products["task_type"] = "Product Name"
description["task_type"] = "Product Description"

df = pd.concat([products, description], ignore_index=True)

dataset = Dataset.from_pandas(df)
dataset = dataset.shuffle(seed=0)
dataset = dataset.train_test_split(test_size=0.1)

products["text_tokens"] = products["text"].apply(lambda x: len(x.split()) * 1.5)
description["text_tokens"] = description["text"].apply(lambda x: len(x.split()) * 1.5)


def formatting_func(example):
    text = f"""
            Given the product category, you need to generate a '{example['task_type']}'.
            ### Category: {example['category']}\n ### {example['task_type']}: {example['text']}

            """
    return text


base_model_id = "microsoft/phi-2"

model = AutoModelForCausalLM.from_pretrained(
    base_model_id, trust_remote_code=True, torch_dtype=torch.float16, load_in_8bit=True
)

tokenizer = AutoTokenizer.from_pretrained(
    base_model_id,
    padding_size="left",
    add_eos_token=True,
    add_bos_token=True,
    use_fast=False,
)

tokenizer.pad_token = tokenizer.eos_token

max_length = 400


def tokenize(prompt):
    result = tokenizer(
        formatting_func(prompt),
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )

    result["labels"] = result["input_ids"].copy()

    return result


dataset = dataset.map(tokenize)

eval_prompt = """
Given the product category, you need to generate a 'Product Description'.
### Category: BatteryChargers
### Product Description:
"""

model_input = tokenizer(
    eval_prompt,
    truncation=True,
    max_length=max_length,
    padding="max_length",
    return_tensors="pt",
).to("cuda")

model.eval()

with torch.no_grad():
    output = model.generate(**model_input, max_new_tokens=256, repetition_penalty=1.15)
    result = tokenizer.decode(output[0], skip_special_tokens=True)

    print(result)


###lora

target_modules = ["Wqkv", "fc1", "fc2"]

config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=target_modules,
    bias="none",
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


## training


accelerator = Accelerator(gradient_accumulation_steps=1)

model = accelerator.prepare_model(model)


project = "phi2-finetune"
run_name = "train-dir"
output_dir = "./" + run_name

args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    max_steps=500,
    learning_rate=2.5e-5,
    optim="paged_adamw_8bit",
    logging_steps=25,
    logging_dir="./logs",
    save_strategy="steps",
    save_steps=25,
    evaluation_strategy="steps",
    eval_steps=25,
    do_eval=True,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

model.config.use_cache = False
trainer.train()


import torch

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, trust_remote_code=True, load_in_8bit=True, torch_dtype=torch.float16
)

eval_tokenizer = AutoTokenizer.from_pretrained(
    base_model_id, add_bos_token=True, trust_remote_code=True, use_fast=False
)
eval_tokenizer.pad_token = eval_tokenizer.eos_token


from peft import PeftModel

ft_model = PeftModel.from_pretrained(base_model, "/content/train-dir/checkpoint-500")

eval_prompt = """
Given the product category, you need to generate a 'Product Description'.
### Category: BatteryChargers
### Product Description:
"""

model_input = eval_tokenizer(eval_prompt, return_tensors="pt")

ft_model.eval()
with torch.no_grad():
    output = ft_model.generate(
        **model_input, max_new_tokens=256, repetition_penalty=1.15
    )
    result = eval_tokenizer.decode(output[0], skip_special_tokens=True)

    print(result)
