import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 4
num_steps = 1000
lr = 5e-5

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(model_name)
model.to(device)
model.train()

# Tiny dataset (same as before)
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
] * 100

dataset = Dataset.from_dict({"text": texts})

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=64, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])

dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

step = 0
progress_bar = tqdm(total=num_steps, desc="Dense training")
while step < num_steps:
    for batch in dataloader:
        if step >= num_steps:
            break
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = input_ids

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        step += 1
        progress_bar.update(1)
        if step % 100 == 0:
            print(f"Step {step}: loss = {loss.item():.4f}")

torch.save(model.state_dict(), "dense_model_tiny_1000.pt")
print("Dense model saved.")
