import torch
import torch.nn as nn
from models.layers import GumbelMaskedLinear

# Create a small instance

in_features = 10
out_features = 5

layer = GumbelMaskedLinear(in_features, out_features)


# Dummy input

x = torch.randn(2, in_features)

# Forward pass with temperature
temperature = 1.0
output = layer(x, temperature=temperature, hard=True)

# Compute a dummy loss (e.g., sum of outputs) and backprop
loss = output.sum()
loss.backward()

# Check gradients
print("Gradient on weight:", layer.weight.grad is not None)
print("Gradient on mask_logits:", layer.mask_logits.grad is not None)
print("Mean absolute gradient of mask_logits:", layer.mask_logits.grad.abs().mean().item())


# Also check that mask probabilities are between 0 and 1
probs = layer.get_mask_probabilities()
print("Mask probabilities range:", probs.min().item(), "-", probs.max().item())
