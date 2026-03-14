import torch
import math
from transformers import GPT2LMHeadModel, AutoTokenizer
from model_utils import replace_linears_with_masked	# needed for sparse model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

# Load realistic validation set
val_data = torch.load("realistic_val.pt", weights_only=False)
dataloader = torch.utils.data.DataLoader(val_data, batch_size=4, shuffle=False)

def evaluate(model_path, is_sparse=False):
	# Load base model
	if is_sparse:
		model = GPT2LMHeadModel.from_pretrained("distilgpt2")
		model = replace_linears_with_masked(model)
	else:
		model = GPT2LMHeadModel.from_pretrained("distilgpt2")
	model.load_state_dict(torch.load(model_path, map_location=device))
	model.to(device)
	model.eval()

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

# 1. Dense model
dense_ppl = evaluate("dense_model_tiny_1000.pt", is_sparse=False)
print(f"Dense model perplexity (realistic): {dense_ppl:.2f}")

# 2. Magnitude-pruned model
pruned_ppl = evaluate("pruned_model.pt", is_sparse=False)
print(f"Magnitude-pruned model perplexity (realistic): {pruned_ppl:.2f}")

# 3. Your sparse model
sparse_ppl = evaluate("masked_model_final.pt", is_sparse=True)
print(f"Sparse model perplexity (realistic): {sparse_ppl:.2f}")
