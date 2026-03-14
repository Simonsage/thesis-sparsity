import torch
import torch.nn as nn
print("torch version:", torch.__version__)
print("nn.Parameter:", nn.Parameter)
print("dir(nn):", [x for x in dir(nn) if x.startswith('Para')])
