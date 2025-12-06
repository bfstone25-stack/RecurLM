import torch

def contraction_delta(z_next, z):
    return torch.norm((z_next - z), dim=-1)
