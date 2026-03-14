import torch
import torch.nn as nn
from transformers.models.gpt2.modeling_gpt2 import Conv1D
from models.layers import GumbelMaskedLinear

def replace_linears_with_masked(model):
    """Recursively replace Conv1D and nn.Linear with GumbelMaskedLinear."""
    for name, module in model.named_children():
        if isinstance(module, (nn.Linear, Conv1D)):
            if isinstance(module, Conv1D):
                in_features = module.nx
                out_features = module.nf
                has_bias = module.bias is not None
                new_module = GumbelMaskedLinear(in_features, out_features, bias=has_bias)
                with torch.no_grad():
                    # Conv1D weight is (in_features, out_features) – transpose to (out_features, in_features)
                    new_module.weight.copy_(module.weight.t())
                    if has_bias:
                        new_module.bias.copy_(module.bias)
            else:  # nn.Linear
                in_features = module.in_features
                out_features = module.out_features
                has_bias = module.bias is not None
                new_module = GumbelMaskedLinear(in_features, out_features, bias=has_bias)
                with torch.no_grad():
                    new_module.weight.copy_(module.weight)
                    if has_bias:
                        new_module.bias.copy_(module.bias)
            setattr(model, name, new_module)
        else:
            replace_linears_with_masked(module)
    return model
