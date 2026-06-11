import os
import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Dict, Any

from app.core.layers import FixedPointAttentionLayer
from app.core.moe import SparseMoE
from app.services.ltm_driver import get_ltm_client, get_ltm_client_chroma
from app.services.tool_planner import ToolPlanner
from app.services.tool_executor import ToolExecutor
from app.services.tool_verifier import ToolVerifier

from app.core.multimodal.image_encoder import ImageEncoder
from app.core.multimodal.audio_encoder import AudioEncoder
from app.core.multimodal.projections import ModalProjector


class TitansModel(nn.Module):
    def __init__(self,
                 d_model: int = 1024,
                 num_layers: int = 6,
                 num_experts: int = 16,   # Bug 1 fix: was hardcoded, now a parameter
                 top_r: int = 2,
                 vocab_size: int = 50000,
                 multimodal_dim: int = 512):

        super().__init__()

        # SAID layers
        self.layers = nn.ModuleList([
            FixedPointAttentionLayer(d_model=d_model, nhead=8)
            for _ in range(num_layers)
        ])

        # Sparse MoE
        self.moe = SparseMoE(d_model=d_model, num_experts=num_experts, top_r=top_r)

        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Long-term memory: ChromaDB ANN in production, in-memory locally
        use_chroma = os.getenv("TITANS_ENV", "LOCAL") == "PRODUCTION"
        self.ltm = get_ltm_client_chroma(d_model) if use_chroma else get_ltm_client(d_model)

        # Tool system — both calculator and RAG retriever registered
        self.tool_planner = ToolPlanner(
            d_model,
            tool_list={"calculator": 0, "retriever": 1},
        )
        self.tool_executor = ToolExecutor()
        self.tool_verifier = ToolVerifier()

        self.structured_token_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Multimodal encoders
        self.image_encoder = ImageEncoder(output_dim=multimodal_dim)
        self.audio_encoder = AudioEncoder(output_dim=multimodal_dim)
        self.img_to_text = ModalProjector(multimodal_dim, d_model)
        self.aud_to_text = ModalProjector(multimodal_dim, d_model)

    def forward_step(self,
                     h_t: Tensor,
                     image: Optional[Tensor] = None,
                     audio: Optional[Tensor] = None,
                     return_mm_loss: bool = False) -> Dict[str, Any]:

        B, L, D = h_t.shape
        mm_losses: Dict[str, Tensor] = {}

        # (1) Multimodal token injection
        if image is not None:
            z_img = self.image_encoder(image)
            z_img_txt = self.img_to_text(z_img)
            h_t = h_t.clone()
            h_t[:, 0, :] = h_t[:, 0, :] + z_img_txt

        if audio is not None:
            z_aud = self.audio_encoder(audio)
            z_aud_txt = self.aud_to_text(z_aud)
            h_t = h_t if image is None else h_t
            slot = min(1, L - 1)
            h_t[:, slot, :] = h_t[:, slot, :] + z_aud_txt

        # (2) SAID — all layers
        z = h_t
        for layer in self.layers:
            z, _, _ = layer(z)

        # (3) MoE
        z, lb_loss = self.moe(z)
        z = self.norm(z)

        # (4) LTM read
        q = z.mean(dim=1)
        o_ltm = self.ltm.read(q)

        # (5) Tool invocation
        tool_name, _ = self.tool_planner(q, o_ltm)
        structured_token_text = ""
        exec_loss = 0.0

        if tool_name != "NO_TOOL":
            structured_token_text, tool_info = self.tool_executor.execute(tool_name, "AUTO")
            exec_loss = self.tool_verifier.verify("0", tool_info)
            token_embed = self.structured_token_encoder(torch.randn(B, D, device=z.device))
            z = z.clone()
            z[:, -1, :] = z[:, -1, :] + token_embed

        # (6) Output logits
        logits = self.lm_head(z[:, -1, :])

        # (7) Optional multimodal training losses
        if return_mm_loss and image is not None:
            from app.core.multimodal.losses import clip_contrastive_loss, alignment_loss
            txt_pool = q.detach()
            mm_losses["clip_loss"] = clip_contrastive_loss(z_img_txt, txt_pool)
            mm_losses["align_loss"] = alignment_loss(z_img_txt, txt_pool)

        return {
            "logits": logits,
            "ltm_out": o_ltm,
            "tool": structured_token_text,
            "exec_loss": exec_loss,
            "moe_loss": lb_loss,
            "mm_losses": mm_losses,
        }
