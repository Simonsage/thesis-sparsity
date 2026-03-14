import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from datasets import Dataset
from torch.utils.data import DataLoader
import math

from model_utils import replace_linears_with_masked
from models.layers import GumbelMaskedLinear

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

# Load model architecture with masks
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
model = replace_linears_with_masked(model)
model.load_state_dict(torch.load("masked_model_final.pt", map_location=device))
model.to(device)
model.eval()

# Create a tiny validation set (different from training texts)
val_texts = [
    "This is a validation sentence for perplexity calculation.",
    "We need to ensure the model hasn't seen these exact sentences.",
    "Sparsity can reduce computational cost while preserving accuracy.",
    "Differentiable masking is a promising approach for efficient LLMs.",
    "The Gumbel-Softmax trick enables gradient flow through discrete masks.",
    "Adaptive temperature scheduling helps stabilize training.",
    "Our method achieved 89% sparsity after 1000 steps.",
    "We now evaluate its perplexity on held-out data.",
] * 20  # 160 examples

val_dataset = Dataset.from_dict({"text": val_texts})

def tokenize(examples):
    return tokenizer(examples["text"], truncation=True, max_length=64, padding="max_length")

val_tokenized = val_dataset.map(tokenize, batched=True, remove_columns=["text"])
val_tokenized.set_format(type='torch', columns=['input_ids', 'attention_mask'])

dataloader = DataLoader(val_tokenized, batch_size=4, shuffle=False)

total_loss = 0.0
total_steps = 0
with torch.no_grad():
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = input_ids
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()
        total_steps += 1

avg_loss = total_loss / total_steps
perplexity = math.exp(avg_loss)
print(f"Sparse model (89.36% sparsity) perplexity: {perplexity:.2f}")
