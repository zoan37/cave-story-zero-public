"""100% Pure End-to-End Vision-to-Action Transformer v2 (ZERO Conv2d, ZERO RNN/GRU, ZERO prev_a causal shortcut!).

Key Robotics Fixes from v1 Forensic Diagnosis:
  1. ZERO `prev_a` input! Eliminates the classic NeurIPS'19 Causal Confusion ("copy prev_a = 92% acc,
     then hold RJ for 300 frames straight into a wall!"). Every decision comes 100% from native 320x240
     pixels + multi-stride motion + rolling visual KV-cache!
  2. Exact `max_ctx == seq_len == 64` (1.28s at 50Hz) so 1D-RoPE relative distances during rollout
     are 100% in-distribution forever (0..63), zero length-extrapolation drift!
  3. 4L 2D-RoPE SwiGLU ViT (300 native 16x16 patches, zero downsampling) + Spatial Soft-Argmax
     -> 3L Causal 1D-RoPE SwiGLU Temporal Transformer (Rolling KV-Cache, max_ctx=64)
     -> ACT(k=6) 50Hz motor head.
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v6 import SpatialViTBlock, _build_2d_rope  # noqa: E402
from model_v5 import RMSNorm  # noqa: E402
from sp_net import SP_ACTIONS  # noqa: E402
from sp_pure_transformer import CausalTransformerBlock  # noqa: E402


class PureTransformerSPv2(nn.Module):
    """100% Pure E2E Transformer (ZERO Conv2d, ZERO RNN/GRU, ZERO prev_a cheating!)."""
    def __init__(
        self,
        d_vis=192,
        n_vis_layers=4,
        n_vis_heads=6,
        d_temp=256,
        n_temp_layers=3,
        n_temp_heads=8,
        max_ctx=64,
        chunk_k=6,
        n_act=len(SP_ACTIONS),
    ):
        super().__init__()
        self.frame_lags = (1, 3, 8)
        self.chunk_k = chunk_k
        self.d_vis = d_vis
        self.d_temp = d_temp
        self.max_ctx = max_ctx
        self.n_act = n_act
        self.gh, self.gw = 15, 20  # 300 native 16x16 patches

        # 1. Pure 2D-RoPE Vision Transformer
        self.patch_proj = nn.Linear(12 * 16 * 16, d_vis, bias=False)
        self.patch_norm = RMSNorm(d_vis)
        cos, sin = _build_2d_rope(self.gh, self.gw, d_vis // n_vis_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.vis_blocks = nn.ModuleList([SpatialViTBlock(d_vis, n_vis_heads, d_vis * 2) for _ in range(n_vis_layers)])
        self.vis_norm = RMSNorm(d_vis)

        yy = torch.linspace(-1.0 + 1.0 / self.gh, 1.0 - 1.0 / self.gh, self.gh)
        xx = torch.linspace(-1.0 + 1.0 / self.gw, 1.0 - 1.0 / self.gw, self.gw)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        self.register_buffer("gx", gx.reshape(1, 300, 1), persistent=False)
        self.register_buffer("gy", gy.reshape(1, 300, 1), persistent=False)

        self.vis_to_temp = nn.Sequential(
            nn.Linear(d_vis * 3, d_temp, bias=False),
            RMSNorm(d_temp),
            nn.SiLU(),
            nn.Linear(d_temp, d_temp, bias=False),
        )

        # 2. Pure Causal 1D-RoPE Temporal Transformer with EXACT Rolling KV-Cache (max_ctx=64 == train seq_len!)
        self.temp_blocks = nn.ModuleList([
            CausalTransformerBlock(d_temp, n_temp_heads, d_temp * 2, max_ctx=max_ctx)
            for _ in range(n_temp_layers)
        ])
        self.temp_norm = RMSNorm(d_temp)
        self.head = nn.Linear(d_temp, n_act * chunk_k)

    def encode_frames(self, x):
        N = x.shape[0]
        tok = x.view(N, 12, self.gh, 16, self.gw, 16).permute(0, 2, 4, 1, 3, 5).reshape(N, 300, 12 * 256)
        tok = self.patch_norm(self.patch_proj(tok))
        for blk in self.vis_blocks:
            tok = blk(tok, self.rope_cos, self.rope_sin)
        tok = self.vis_norm(tok)
        with torch.amp.autocast("cuda", enabled=False):
            tf = tok.float()
            att = torch.softmax(tf, dim=1)
            ex = (att * self.gx).sum(dim=1)
            ey = (att * self.gy).sum(dim=1)
            mp = tf.amax(dim=1)
            feat = torch.cat([ex, ey, mp], dim=-1).to(tok.dtype)
        return self.vis_to_temp(feat)

    def forward(self, x, prev_a=None, h=None):
        """Pure vision -> temporal transformer -> action chunk! (prev_a intentionally IGNORED!)"""
        B, T = x.shape[:2]
        z = self.encode_frames(x.reshape(B * T, *x.shape[2:])).view(B, T, self.d_temp)

        if h is None:
            pos0 = 0
            kv_in = [None] * len(self.temp_blocks)
        else:
            kv_in, pos0 = h

        pos_ids = torch.arange(pos0, pos0 + T, device=x.device, dtype=torch.long)
        kv_out = []
        for blk, kv in zip(self.temp_blocks, kv_in):
            z, new_kv = blk(z, pos_ids, kv_cache=kv)
            kv_out.append(new_kv)

        z = self.temp_norm(z)
        lg = self.head(z).view(B, T, self.chunk_k, self.n_act)
        return lg, (kv_out, pos0 + T)
