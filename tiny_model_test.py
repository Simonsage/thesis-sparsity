import torch 
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

print("Loading distilgpt2...")
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.train()

print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
print(f"Device: {device}")

text = "The quick brown fox jumps over the lazy dog"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=16)
input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

# Forward pass

outputs = model(input_ids, attention_mask=attention_mask, labels=input_ids)
loss = outputs.loss
logits = outputs.logits

print(f"Initial loss: {loss.item():.4f}")


# Backward pass (check gradients)

loss.backward()

# Check if any parameter has a gradient
has_grad = False
for name, param in model.named_parameters():
	if param.grad is not None:
		has_grad = True
		print(f"\/ {name} has gradient (mean grad = {param.grad.abs().mean().item():.2e})")
		break
if not has_grad:
	print("/\ No gradients found! Something is wrong.")

print("Forward/backward pass successful!!")
