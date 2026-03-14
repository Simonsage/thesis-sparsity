import torch
from models.layers import GumbelMaskedLinear

class AdaptiveTemperatureScheduler:
	"""
	Per-layer adaptive temperature scheduler.
	Adjusts temperature for each masked layer based on gradient variance.
	"""
	def __init__(self, model, init_temp=1.0, min_temp=0.1, max_temp=2.0, alpha=0.01, window_size=10):
		self.model = model
		self.min_temp = min_temp
		self.max_temp = max_temp
		self.alpha = alpha
		self.window_size = window_size

		self.temperatures = {}
		self.grad_history = {}
		self._collect_masked_layers(model)

	def _collect_masked_layers(self, module, prefix=''):
		for name, child in module.named_children():
			full_name = f"{prefix}.{name}" if prefix else name
			if isinstance(child, GumbelMaskedLinear):
				self.temperatures[full_name] = child.current_temp
				self.grad_history[full_name] = []
			else:
				self._collect_masked_layers(child, full_name)
	def step(self):
		"""Call after each optimizer step to update temperatures."""
		for name, module in self.model.named_modules():
			if not isinstance(module, GumbelMaskedLinear):
				continue
			if module.mask_logits.grad is None:
				continue

			grad_norm = module.mask_logits.grad.norm().item()
			self.grad_history[name].append(grad_norm)

			# Keep only recent history
			if len(self.grad_history[name]) > self.window_size:
				self.grad_history[name].pop(0)

			if len(self.grad_history[name]) < self.window_size:
				continue
			# Compute variance of recent gradients
			recent_grads = torch.tensor(self.grad_history[name])
			grad_var = torch.var(recent_grads).item()

			# Simple adaptation rule
			target_var = 1e-4
			if grad_var > target_var:
				delta = self.alpha * (grad_var - target_var)
			else:
				delta = -self.alpha * 0.1

			new_temp = module.current_temp + delta
			new_temp = max(self.min_temp, min(self.max_temp, new_temp))
			module.current_temp = new_temp
			self.temperatures[name] = new_temp
