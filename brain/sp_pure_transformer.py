"""100% Pure End-to-End Transformer for Cave Story Robotics (ZERO Conv2d, ZERO RNN/GRU!).

Architecture:
  1. Spatial Cortex:  4L 2D-RoPE SwiGLU Vision Transformer on ZERO-downsampled 320x240 RGB
                      (4-frame multi-stride [0, -20, -60, -160ms], 16x16 patches = 300 tokens,
                      RMSNorm + QK-Norm + SwiGLU) + exact sub-pixel Spatial Soft-Argmax readout.
  2. Temporal Cortex: 3L Causal 1D-RoPE SwiGLU Transformer (d=256, 8 heads, QK-Norm, SwiGLU)
                      with an exact Rolling KV-Cache (max_ctx=128 frames = 2.56s at 50Hz).
                      Supports arbitrary rollout length (exact relative RoPE for any pos >= 0!).
  3. Motor Head:      Action Chunking (ACT k=6) predicting next 120ms of 50Hz buttons.
"""
import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v6 import SpatialViTBlock, _build_2d_rope  # noqa: E402
from model_v5 import RMSNorm  # noqa: E402
from sp_net import SP_ACTIONS  # noqa: E402


def _apply_1d_rope(x, pos_ids, base=10000.0):
    """Apply exact 1D Rotary Position Embeddings to x: (B, H, T, D) at arbitrary integer positions pos_ids: (T,)."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    freqs = torch.outer(pos_ids.float(), inv_freq)  # (T, half)
    cos = freqs.cos().to(x.dtype).view(1, 1, -1, half)
    sin = freqs.sin().to(x.dtype).view(1, 1, -1, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalTransformerBlock(nn.Module):
    """Pre-RMSNorm Causal 1D-RoPE QK-Norm SwiGLU Transformer Block with exact Rolling KV-Cache."""
    def __init__(self, d=256, n_heads=8, mlp_hidden=512, max_ctx=128):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.max_ctx = max_ctx
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * mlp_hidden, bias=False)
        self.w3 = nn.Linear(mlp_hidden, d, bias=False)

    def forward(self, x, pos_ids, kv_cache=None):
        # x: (B, T, D), pos_ids: (T,)
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(1, 2))  # (B, H, T, Dh)
        k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_1d_rope(q, pos_ids)
        k = _apply_1d_rope(k, pos_ids)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            if k.shape[2] > self.max_ctx:
                k = k[:, :, -self.max_ctx:]
                v = v[:, :, -self.max_ctx:]
            new_cache = (k, v)
            # During streaming T=1, all cached keys are <= current pos (no future tokens).
            # If T > 1 with cache, build exact causal mask.
            if T == 1:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            else:
                S = k.shape[2]
                mask = torch.ones((T, S), device=x.device, dtype=torch.bool).tril(diagonal=S - T)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            new_cache = (k[:, :, -self.max_ctx:], v[:, :, -self.max_ctx:])
            if T <= self.max_ctx:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                idx = torch.arange(T, device=x.device)
                diff = idx[:, None] - idx[None, :]
                mask = (diff >= 0) & (diff < self.max_ctx)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(y)
        g, u = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x, new_cache


class PureTransformerSP(nn.Module):
    """100% Pure End-to-End Transformer: 4L 2D-RoPE ViT + 3L Causal 1D-RoPE KV-Cache Transformer + ACT(k=6)."""
    def __init__(
        self,
        d_vis=192,
        n_vis_layers=4,
        n_vis_heads=6,
        d_temp=256,
        n_temp_layers=3,
        n_temp_heads=8,
        max_ctx=128,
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
        self.gh, self.gw = 15, 20  # 300 native 16x16 patches (ZERO downsampling!)

        # 1. Pure 2D-RoPE Vision Transformer (ZERO Conv2d!)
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
        self.act_emb = nn.Embedding(n_act, d_temp)

        # 2. Pure Causal 1D-RoPE Temporal Transformer with Rolling KV-Cache (ZERO RNN/GRU!)
        self.temp_blocks = nn.ModuleList([
            CausalTransformerBlock(d_temp, n_temp_heads, d_temp * 2, max_ctx=max_ctx)
            for _ in range(n_temp_layers)
        ])
        self.temp_norm = RMSNorm(d_temp)
        self.head = nn.Linear(d_temp, n_act * chunk_k)

    def encode_frames(self, x):
        # x: (N, 12, 240, 320)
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

    def forward(self, x, prev_a, h=None):
        """
        x: (B, T, 12, 240, 320)
        prev_a: (B, T)
        h: None (training / start of episode) or (kv_list, pos_int) for streaming KV-cache inference.
        """
        B, T = x.shape[:2]
        zv = self.encode_frames(x.reshape(B * T, *x.shape[2:])).view(B, T, self.d_temp)
        z = zv + self.act_emb(prev_a)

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
