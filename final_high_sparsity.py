import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_utils import replace_linears_with_masked
from scheduler import AdaptiveTemperatureScheduler
from models.layers import GumbelMaskedLinear

# --- Hyperparameters ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 4
num_steps = 1000
lr = 5e-5
target_keep_prob = 0.2          # aim for 80% sparsity
sparsity_lambda = 100.0
mask_lr_mult = 50

# --- Load tokenizer and model ---
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(model_name)
model = replace_linears_with_masked(model)
model.to(device)
model.train()

# --- Create tiny in‑memory dataset (no disk cache) ---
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
] * 100   # 1000 examples

dataset = Dataset.from_dict({"text": texts})

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=64, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])

dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=True)

# --- Optimizer with separate mask LR ---
mask_params = [p for n, p in model.named_parameters() if 'mask_logits' in n]
other_params = [p for n, p in model.named_parameters() if 'mask_logits' not in n]
optimizer = torch.optim.AdamW([
    {'params': other_params, 'lr': lr},
    {'params': mask_params, 'lr': lr * mask_lr_mult}
])

# --- Scheduler ---
temp_scheduler = AdaptiveTemperatureScheduler(model)

# --- Tracking ---
step = 0
progress_bar = tqdm(total=num_steps, desc="Final high sparsity")

while step < num_steps:
    for batch in dataloader:
        if step >= num_steps:
            break

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = input_ids   # causal LM

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        task_loss = outputs.loss

        # Sparsity penalty: mean keep probability
        total_prob = 0.0
        count = 0
        for module in model.modules():
            if isinstance(module, GumbelMaskedLinear):
                total_prob += module.get_mask_probabilities().mean()
                count += 1
        avg_prob = total_prob / count if count > 0 else 0.0

        sparsity_penalty = sparsity_lambda * (avg_prob - target_keep_prob) ** 2
        loss = task_loss + sparsity_penalty
        loss.backward()
        optimizer.step()
        temp_scheduler.step()

        step += 1
        progress_bar.update(1)
        if step % 50 == 0:
            print(f"\nStep {step}: loss={loss.item():.4f}, task_loss={task_loss.item():.4f}, penalty={sparsity_penalty.item():.4f}")
            print(f"Average keep probability: {avg_prob.item():.4f}")
            for name, temp in list(temp_scheduler.temperatures.items())[:3]:
                print(f"  {name}: temp={temp:.4f}")

# Save final model
torch.save(model.state_dict(), "masked_model_final.pt")
print("Model saved as masked_model_final.pt")

# Compute final binary sparsity
total_zeros = 0
total_weights = 0
for module in model.modules():
    if isinstance(module, GumbelMaskedLinear):
        probs = module.get_mask_probabilities()
        mask = (probs > 0.5).float()
        total_zeros += (mask == 0).sum().item()
        total_weights += mask.numel()
sparsity = total_zeros / total_weights if total_weights > 0 else 0
print(f"\nFinal binary sparsity: {sparsity*100:.2f}%")
