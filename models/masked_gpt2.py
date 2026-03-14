import torch
import torch.nn as nn
from transformers import GPT2PreTrainedModel
from transformers.models.gpt2.modeling_gpt2 import GPT2Block, Conv1D
from .layers import GumbelMaskedLinear

class MaskedGPT2Model(GPT2PreTrainedModel):
	"""
	GPT-2 model where all linear layers (Conv1D) are replaced with GumbelMaskedLinear.
	"""

	def __init__(self, config):
		super().__init__(config)
		self.transformer = nn.ModuleDict(dict(
		wte = nn.Embedding(config.vocab_size, config.n_embd),
		wpe = nn.Embedding(config.n_positions, config.n_embd),
		drop = nn.Dropout(config.embd_pdrop),
		h = nn.ModuleList([GPT2Block(config) for _ in range(config.n_layer)]),
		ln_f = nn.LayerNorm(config.n_embd, eps = config.layer_norm_epsilon),
		))
		self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False)

		# Tie weights
		self.lm_head.weight = self.transformer.wte.weight

		# Replace Conv1D layers inside each block
		for block in self.transformer.h:
			self._replace_linears_in_block(block)

		self.post_init()

	def _replace_linears_in_block(self, block):
		# Replace attention Conv1D layers
		block.attn.c_attn = self._replace_linear(block.attn.c_attn)
		block.attn.c_proj = self._replace_linear(block.attn.c_proj)
		# Replace MLP Conv1D layers
		block.mlp.c_fc = self._replace_linear(block.mlp.c_fc)
		block.mlp.c_proj = self._replace_linear(block.mlp.c_proj)

	def _replace_linear(self, linear_layer):
		"""Convert a Conv1D to GumbelMasked Linear preserving dimensions."""
		# Conv1D has attributes nx (input dim) and nf (output dim)
		in_features = linear_layer.nx
		out_features = linear_layer.nf

		# Create new masked linear layer
		new_layer = GumbelMaskedLinear(
			in_features,
			out_features,
			bias = linear_layer.bias is not None,
		)

		# Copy weights and bias (transpose Conv1D weight)
		with torch.no_grad():
			# Conv1D weight is (in_features, out_features)
			# Our GumbelMaskedLinear expects (out_features, in_features)
			new_layer.weight.copy_(linear_layer.weight.t())
			if linear_layer.bias is not None:
				new_layer.bias.copy_(linear_layer.bias)
		return new_layer


	def forward(self, input_ids, attention_mask=None, labels=None):
		# Use the base class forward (which will call the transformer)
		return super().forward(input_ids, attention_mask=attention_mask, labels=labels)

