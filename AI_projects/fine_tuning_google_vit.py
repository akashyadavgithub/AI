import warnings
import os
import requests
import numpy as np
import torch
import evaluate

from PIL import Image
from io import BytesIO
from datasets import load_dataset
from torchvision.transforms import RandomResizedCrop, Compose, Normalize, ToTensor
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
    pipeline
)

warnings.filterwarnings('ignore')

# Load Dataset
food = load_dataset("rajistics/indian_food_images")
print(food['train'][0]['image'])  
print("Class ID:", food['train'][0]['label'])

labels = food['train'].features['label'].names
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for i, label in enumerate(labels)}

# Image Processor & Transforms
model_ckpt = "google/vit-base-patch16-224-in21k"
image_processor = AutoImageProcessor.from_pretrained(model_ckpt, use_fast=True)

normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)

size = (
    image_processor.size['shortest_edge']
    if "shortest_edge" in image_processor.size
    else (image_processor.size['height'], image_processor.size['width'])
)

_transforms = Compose([
    RandomResizedCrop(size),
    ToTensor(),
    normalize
])

def transforms(examples):
    examples['pixel_values'] = [_transforms(img.convert('RGB')) for img in examples['image']]
    del examples['image']
    return examples

# Evaluation Metric
accuracy = evaluate.load('accuracy')

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=labels)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AutoModelForImageClassification.from_pretrained(
    model_ckpt,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
).to(device)

# Training Arguments
args = TrainingArguments(
    output_dir="train_dir",
    remove_unused_columns=False,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=4,
    num_train_epochs=4,
    load_best_model_at_end=True,
    metric_for_best_model='accuracy'
)

# Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=food['train'],
    eval_dataset=food['test'],
    tokenizer=image_processor,
    compute_metrics=compute_metrics
)

trainer.train()

trainer.save_model('food_classification')


pipe = pipeline("image-classification", model='food_classification', device=device)

filename = "pizza.jpg"
filepath = os.path.join(os.getcwd(), filename)
image = Image.open(filepath)
image.show()

print(pipe(image))
print("Available labels:", labels)
