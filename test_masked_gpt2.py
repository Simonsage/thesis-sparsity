import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from model_utils import replace_linears_with_masked

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

# Load pretrained model (distilgpt2 – a smaller GPT‑2)
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
model = replace_linears_with_masked(model)   # <-- replace layers here
print(f"Masked model has {sum(p.numel() for p in model.parameters())} parameters")

device = torch.device("cpu")
model.to(device)
model.train()

# Dummy input
text = "The quick brown fox jumps over the lazy dog"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=16)
input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

# Forward pass
outputs = model(input_ids, attention_mask=attention_mask, labels=input_ids)
loss = outputs.loss
print("Initial loss:", loss.item())

# Backward pass
loss.backward()

# Check that at least one mask_logits has gradient
found = False
for name, param in model.named_parameters():
    if 'mask_logits' in name and param.grad is not None:
        print(f"✓ {name} has gradient (mean grad = {param.grad.abs().mean().item():.2e})")
        found = True
        break
if not found:
    print("❌ No mask_logits gradients found!")
else:
    print("✅ Masked GPT-2 forward/backward successful!")
