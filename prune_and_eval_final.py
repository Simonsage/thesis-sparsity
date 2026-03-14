import torch
import numpy as np
from transformers import AutoTokenizer, GPT2LMHeadModel
from datasets import Dataset
from torch.utils.data import DataLoader
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

# Load dense model
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
model.load_state_dict(torch.load("dense_model_tiny_1000.pt", map_location=device))
model.to(device)
model.eval()

# Validation dataset (tiny)
texts = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is fascinating and powerful.",
    "Large language models require efficient pruning.",
    "Differentiable masks can learn sparsity during training.",
    "Gumbel softmax enables gradient flow through discrete decisions.",
    "Adaptive temperature scheduling stabilizes training.",
    "Sparsity reduces inference cost and memory usage.",
    "This is a small dataset for quick experimentation.",
    "We need to achieve high sparsity in limited time.",
    "Every step counts in the final push."
] * 20  # 200 examples

dataset = Dataset.from_dict({"text": texts})

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=64, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
dataloader = DataLoader(tokenized_dataset, batch_size=4, shuffle=False)

def evaluate(model):
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = input_ids
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            steps += 1
    avg_loss = total_loss / steps
    return math.exp(avg_loss)

original_ppl = evaluate(model)
print(f"Original dense perplexity: {original_ppl:.2f}")

def magnitude_prune(model, target_sparsity):
    # Collect all weights on CPU as numpy array
    all_weights = []
    for name, param in model.named_parameters():
        if 'weight' in name and 'mask' not in name:
            all_weights.append(param.data.abs().view(-1).cpu().numpy())
    all_weights = np.concatenate(all_weights)
    threshold = np.quantile(all_weights, target_sparsity)

    for name, param in model.named_parameters():
        if 'weight' in name and 'mask' not in name:
            mask = (param.data.abs() > threshold).float()
            param.data *= mask

    total = 0
    zeros = 0
    for name, param in model.named_parameters():
        if 'weight' in name and 'mask' not in name:
            total += param.numel()
            zeros += (param.data == 0).sum().item()
    actual_sparsity = zeros / total
    return actual_sparsity

actual_sparsity = magnitude_prune(model, 0.89)
torch.save(model.state_dict(), "pruned_model.pt")
print(f"Actual sparsity after pruning: {actual_sparsity*100:.2f}%")
pruned_ppl = evaluate(model)
print(f"Pruned perplexity: {pruned_ppl:.2f}")
