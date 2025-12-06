# app/core/multimodal/losses.py

import torch
import torch.nn.functional as F
from torch import Tensor


def clip_contrastive_loss(z_img: Tensor, z_txt: Tensor, temperature: float = 0.07) -> Tensor:
    """
    CLIP-style symmetric contrastive loss.
    """

    z_img = F.normalize(z_img, dim=-1)
    z_txt = F.normalize(z_txt, dim=-1)

    logits = (z_img @ z_txt.t()) / temperature

    targets = torch.arange(z_img.size(0), device=z_img.device)

    loss_i = F.cross_entropy(logits, targets)
    loss_t = F.cross_entropy(logits.t(), targets)
    return (loss_i + loss_t) / 2.0


def alignment_loss(z_img_proj: Tensor, z_text_pool: Tensor) -> Tensor:
    """
    MSE alignment loss from Titans++ (Eq. 9)
    """
    return F.mse_loss(z_img_proj, z_text_pool)
