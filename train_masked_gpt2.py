import torch
from transformers import AutoTokenizer, GPT2LMHeadModel, DataCollatorForLanguageModeling
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_utils import replace_linears_with_masked
from scheduler import AdaptiveTemperatureScheduler
from models.layers import GumbelMaskedLinear # needed for sparsity calculation

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 4
num_steps = 200 # Just for testing
lr = 5e-5
sparsity_lambda = 50.0 # Regularization weight
target_sparsity = 0.7
target_keep_prob = 0.3	# aim for 70% sparsity (1 - 0.3 = 0.7)

# --- Load tokenizer and model ---
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(model_name)
model = replace_linears_with_masked(model)
model.to(device)
model.train()

# --- Load tiny dataset (Wikitext-2) ---
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split = "train[:1%]") #  Tiny Slice

def tokenize_function(examples):
	return tokenizer(examples["text"], truncation=True, max_length=128, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=True, collate_fn=data_collator)


# --- Optimizer and scheduler ---

# Separate parameters
mask_params = [p for n, p in model.named_parameters() if 'mask_logits' in n]
other_params = [p for n, p in model.named_parameters() if 'mask_logits' not in n]

optimizer = torch.optim.AdamW([
	{'params': other_params, 'lr': lr},
	{'params': mask_params, 'lr': lr * 20}	# 20x higher LR for masks
])
temp_scheduler = AdaptiveTemperatureScheduler(model)

# --- Tracking ---
step = 0
sparsity_history = []
temp_history = []

# --- Training loop ---
progress_bar = tqdm(total=num_steps, desc="Training")
while step < num_steps:
	for batch in dataloader:
		if step >= num_steps:
			break
		input_ids = batch['input_ids'].to(device)
		attention_mask = batch['attention_mask'].to(device)
		labels = batch['labels'].to(device)

		optimizer.zero_grad()
		outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
		task_loss = outputs.loss

		# Sparsity regularization: average mask probability across al masked layers
		total_prob = 0.0
		count = 0
		for module in model.modules():
			if isinstance(module, GumbelMaskedLinear):
				total_prob += module.get_mask_probabilities().mean()
				count += 1
		avg_prob = total_prob / count if count > 0 else 0.0 # Average probability of keeping weights
		# We want to push probability toward target_sparsity? Actually we want high sparsity (low probability)

		# So we can use L = task_loss + lambda * (mean_prob - target_sparsity).mean()^2

		# But simpler: just L = task_loss + lambda * mean_prob (to encourage pruning)

		# Let's use the simple L0 relaxation: minimize sum of probabilities

		sparsity_penalty = sparsity_lambda * (avg_prob - target_keep_prob).abs()

		loss = task_loss + sparsity_penalty
		loss.backward()
		optimizer.step()
		temp_scheduler.step()

		# Logging
		step += 1
		progress_bar.update(1)
		if step % 50 == 0:
			print(f"\nStep {step}: loss={loss.item():.4f}, task_loss={task_loss.item():.4f}, sparsity_penalty={sparsity_penalty.item():.4f}")
			print(f"Average keep probability: {avg_prob.item():.4f}")
			# Print first few layer temperatures.
			for name, temp in list(temp_scheduler.temperatures.items())[:3]:
				print(f" {name}: temp={temp:.4f}")

# ---After training, evaluate sparsity ---
total_zeros = 0
total_weights = 0
for module in model.modules():
	if isinstance(module, GumbelMaskedLinear):
		probs = module.get_mask_probabilities()
		mask = (probs > 0.5).float()
		total_zeros += (mask == 0).sum().item()
		total_weights += mask.numel()
sparsity = total_zeros / total_weights if total_weights > 0 else 0
print(f"\nFinal Sparsity: {sparsity*100:.2f}%")

# Save model if needed
# torch.save(model.state_dict(), "masked_gpt2_after_training.pt")
