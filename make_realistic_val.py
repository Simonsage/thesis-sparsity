from datasets import load_dataset
from transformers import AutoTokenizer
import torch

# Load 100 examples from the real Wikitext-2 validation set
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation[:100]")

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])

# Save it
torch.save(tokenized_dataset, "realistic_val.pt")
print("✅ Realistic validation set saved as realistic_val.pt")
