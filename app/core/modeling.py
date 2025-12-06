import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Dict, Any

from app.core.layers import FixedPointAttentionLayer
from app.core.moe import SparseMoE
from app.services.ltm_driver import get_ltm_client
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
                 vocab_size: int = 50000,
                 multimodal_dim: int = 512):

        super().__init__()

        # ---------------------------
        # Core LM layers (SAID)
        # ---------------------------
        self.layers = nn.ModuleList([
            FixedPointAttentionLayer(d_model=d_model, nhead=8)
            for _ in range(num_layers)
        ])

        # ---------------------------
        # Sparse MoE block
        # ---------------------------
        self.moe = SparseMoE(d_model=d_model, num_experts=16, top_r=2)

        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        # ---------------------------
        # Long-term memory
        # ---------------------------
        self.ltm = get_ltm_client(d_model)

        # ---------------------------
        # Tool system
        # ---------------------------
        self.tool_planner = ToolPlanner(d_model, tool_list={"calculator": 0})
        self.tool_executor = ToolExecutor()
        self.tool_verifier = ToolVerifier()

        # Learnable embedding for structured tool tokens
        self.structured_token_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        # ---------------------------
        # Multimodal components
        # ---------------------------
        self.image_encoder = ImageEncoder(output_dim=multimodal_dim)
        self.audio_encoder = AudioEncoder(output_dim=multimodal_dim)
        self.img_to_text = ModalProjector(multimodal_dim, d_model)
        self.aud_to_text = ModalProjector(multimodal_dim, d_model)

    # -----------------------------------------------------------
    # Main forward step
    # -----------------------------------------------------------
    def forward_step(self,
                     h_t: Tensor,
                     image: Optional[Tensor] = None,
                     audio: Optional[Tensor] = None,
                     return_mm_loss: bool = False
                     ) -> Dict[str, Any]:

        B, L, D = h_t.shape

        # -----------------------------------------------------------
        # (1) Inject multimodal structured tokens (if provided)
        # -----------------------------------------------------------
        mm_losses = {}

        if image is not None:
            z_img = self.image_encoder(image)           # (B, Dv)
            z_img_txt = self.img_to_text(z_img)         # (B, D)
            h_t[:, 0, :] += z_img_txt                   # prepend token

        if audio is not None:
            z_aud = self.audio_encoder(audio)
            z_aud_txt = self.aud_to_text(z_aud)
            if L > 1:
                h_t[:, 1, :] += z_aud_txt
            else:
                h_t[:, 0, :] += z_aud_txt  # if only 1 token exists

        # -----------------------------------------------------------
        # (2) SAID layers
        # -----------------------------------------------------------
        z = h_t
        for layer in self.layers:
            z, halting_steps, halting_maps = layer(z)

        # -----------------------------------------------------------
        # (3) MoE experts
        # -----------------------------------------------------------
        z, lb_loss = self.moe(z)

        # -----------------------------------------------------------
        # (4) Normalize for LTM + Planner
        # -----------------------------------------------------------
        z = self.norm(z)

        q = z.mean(dim=1)                  # pooled vector for query
        o_ltm = self.ltm.read(q)           # long-term memory read

        # -----------------------------------------------------------
        # (5) Tool invocation
        # -----------------------------------------------------------
        tool_name, confidence = self.tool_planner(q, o_ltm)

        structured_token_text = ""
        exec_loss = 0.0

        if tool_name != "NO_TOOL":
            structured_token_text, tool_info = self.tool_executor.execute(tool_name, "AUTO")
            exec_loss = self.tool_verifier.verify("0", tool_info)

            # Encode structured token into LM hidden space
            token_embed = self.structured_token_encoder(torch.randn(B, D, device=z.device))
            z[:, -1, :] = z[:, -1, :] + token_embed

        # -----------------------------------------------------------
        # (6) Output logits
        # -----------------------------------------------------------
        logits = self.lm_head(z[:, -1, :])

        # -----------------------------------------------------------
        # (7) Optionally compute multimodal losses (for training)
        # -----------------------------------------------------------
        if return_mm_loss and image is not None:
            from app.core.multimodal.losses import clip_contrastive_loss, alignment_loss

            # text pooled representation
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
