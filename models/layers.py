import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GumbelMaskedLinear(nn.Module):
	"""
	Linear layer with a learnable binary mask sampled via Gumbel-Softmax.
	The mask is element-wise and applied to the weight matrix.
	"""

	def __init__(self, in_features, out_features, bias=True, init_temp=1.0):
		super().__init__()
		self.in_features = in_features
		self.out_features = out_features
		self.init_temp = init_temp

		# Standard weight and bias
		self.weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
		if bias:
			self.bias = torch.nn.Parameter(torch.Tensor(out_features))
		else:
			self.register_parameter('bias', None)

		# Learnable mask logits (one per weight)
		# Initialize to achieve ~50% sparsity (logit 0 corresponds to sigmoid(0)=0.5)

		self.mask_logits = torch.nn.Parameter(torch.zeros(out_features, in_features))

		self.reset_parameters()
		self.current_temp = init_temp  # Will be updated by scheduler


	def reset_parameters(self):
		# Standard weight initialization (Kaiming uniform)
		nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
		if self.bias is not None:
			fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
			bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
			nn.init.uniform_(self.bias, -bound, bound)

		# Initialize mask_logits to achieve ~50% sparsity (logit=0 gives probability 0.5)

		nn.init.constant_(self.mask_logits, 0.0)

	def forward(self, x, temperature=None, hard=True):
		"""
		Forward pass with Gumbel-Softmax sampling.
		If temperature is None, uses the initial temperature (for inference).
		"""
		if temperature is None:
			temperature = self.current_temp

		# Gumbel-Softmax sampling for binary mask
		# We generate Gumbel noise and compute the relaxed mask
		# The shape of mask_logits is (out_features, in_features)
		# We'll add noise of the same shape

		gumbel_noise = -torch.log(-torch.log(torch.rand_like(self.mask_logits) + 1e-10) + 1e-10)

		#Compute continuous relaxation
		logits = self.mask_logits + gumbel_noise
		# Softmax over two classes? Actually we use sigmoid for binary case:
		# The Gumbel-Softmax for binary is simply a sigmoid with temperature
		# See Jang et al. equation (12)
		soft_mask = torch.sigmoid(logits / temperature)

		if hard:
			# Straight-through estimator: use hard mask in forward, but pass gradients from soft mask
			hard_mask = (soft_mask > 0.5).float()
			mask = hard_mask - soft_mask.detach() + soft_mask

		else:
			mask = soft_mask

		# Apply mask to weights
		masked_weight = self.weight * mask

		return F.linear(x, masked_weight, self.bias)


	def get_mask_probabilities(self):
		"""Return current mask probabilities (after sigmoid)"""
		return torch.sigmoid(self.mask_logits)
