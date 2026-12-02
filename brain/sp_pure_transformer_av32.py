"""PureTransformerAudioVisual32 (V5.1 Bulletproof): 100% Pure End-to-End Audio-Visual Transformer!

100% compliant with ZERO_HUMAN_DATA_CHARTER.md:
  - ZERO Conv2d, ZERO Conv1d, ZERO RNN/GRU/LSTM, ZERO hand-crafted FFT/MFCC/mel filterbanks!
  - Eyes: Native 320x240 24-bit RGB (+3 lag diffs) -> 4L 2D-RoPE SwiGLU ViT (300 patches, d_vis=192)
  - Ears: Raw 44.1 kHz True Stereo PCM (882x2 int16 Left/Right Organya music + PixTone SFX)
      -> 14 contiguous stereo waveform patches (63 stereo samples = 126 floats = 1.43ms each, 14*63=882 EXACT)
      -> Learnable stereo patch pos embedding (eliminates 0/sqrt(eps) singularity on silent frames!)
      -> 2L 1D-RoPE SwiGLU Audio Patch Transformer (d_aud=128, 4 heads, QK-Norm, eps=1e-4, explicit FP32-softmax 14x14 attn!)
      -> Mean + Max pooled stereo representation -> aud_to_temp * aud_gate -> d_temp=256
  - Brain: Joint Visual + Stereo Audio + 3 rising-edge thumb bits (small std=0.02 init -> zero black-frame grad spike!)
      -> 3L Causal 1D-RoPE SwiGLU Temporal Transformer (Rolling KV-Cache, max_ctx=64 = 1.28s joint A/V memory!)
      -> ACT(k=6) x 32 universal actions!
"""
import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v5 import RMSNorm  # noqa: E402
import sp_pure_transformer_full32 as PT32  # noqa: E402

FULL_ACTIONS = PT32.FULL_ACTIONS
FULL_ACT_TO_IDX = PT32.FULL_ACT_TO_IDX
FULL_JUMP_ARR = PT32.FULL_JUMP_ARR
FULL_SHOOT_ARR = PT32.FULL_SHOOT_ARR
FULL_DOWN_ARR = PT32.FULL_DOWN_ARR
FULL_KEY_TABLE_BYTES = PT32.FULL_KEY_TABLE_BYTES
canonical_full_idx = PT32.canonical_full_idx


def _build_1d_rope(n_tok: int, head_dim: int, base: float = 100.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(n_tok, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)  # (n_tok, half)
    return ang.cos().unsqueeze(0).unsqueeze(0), ang.sin().unsqueeze(0).unsqueeze(0)


def _apply_1d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class AudioPatchTransformerBlock(nn.Module):
    """Pure Pre-RMSNorm 1D-RoPE QK-Norm SwiGLU Transformer block with explicit FP32-softmax 14x14 attention."""
    def __init__(self, d_aud: int = 128, n_heads: int = 4, d_ff: int = 256, eps: float = 1e-4):
        super().__init__()
        self.d_aud = d_aud
        self.n_heads = n_heads
        self.head_dim = d_aud // n_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = RMSNorm(d_aud, eps=eps)
        self.qkv = nn.Linear(d_aud, 3 * d_aud, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        self.o_proj = nn.Linear(d_aud, d_aud, bias=False)
        self.norm2 = RMSNorm(d_aud, eps=eps)
        self.w12 = nn.Linear(d_aud, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_aud, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        N, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(N, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_1d_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_1d_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        # Explicit 14x14 attention with FP32 softmax: faster than FlashAttention launch & 100% immune to AOTriton L=14 NaN!
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(N, L, D)
        x = x + self.o_proj(y)
        g, u = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x


class PureTransformerAudioVisual32(PT32.PureTransformerFullJSDBit):
    """100% Pure End-to-End Audio-Visual Transformer (Native 320x240 RGB + Raw 44.1 kHz True Stereo PCM)."""
    def __init__(
        self,
        n_act: int = 32,
        d_aud: int = 128,
        n_aud_layers: int = 2,
        n_aud_heads: int = 4,
        aud_patches: int = 14,
        aud_samples_per_patch: int = 63,
        **kwargs,
    ):
        super().__init__(n_act=n_act, **kwargs)
        assert aud_patches * aud_samples_per_patch == 882, "Must cover exact 882 stereo samples/frame"
        self.d_aud = d_aud
        self.aud_patches = aud_patches
        self.aud_samples_per_patch = aud_samples_per_patch
        patch_dim = aud_samples_per_patch * 2  # stereo L+R = 126

        # Non-zero small init on rising-edge thumb embeddings eliminates exact-zero RMSNorm singularity on black frames!
        nn.init.normal_(self.j_held_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.s_held_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.d_held_emb.weight, mean=0.0, std=0.02)

        self.aud_patch_proj = nn.Linear(patch_dim, d_aud, bias=False)
        self.aud_pos_emb = nn.Parameter(torch.randn(1, aud_patches, d_aud) * 0.02)
        self.aud_patch_norm = RMSNorm(d_aud, eps=1e-4)
        acos, asin = _build_1d_rope(aud_patches, d_aud // n_aud_heads, base=100.0)
        self.register_buffer("aud_rope_cos", acos, persistent=False)
        self.register_buffer("aud_rope_sin", asin, persistent=False)
        self.aud_blocks = nn.ModuleList([
            AudioPatchTransformerBlock(d_aud=d_aud, n_heads=n_aud_heads, d_ff=d_aud * 2, eps=1e-4)
            for _ in range(n_aud_layers)
        ])
        self.aud_norm = RMSNorm(d_aud, eps=1e-4)
        self.aud_to_temp = nn.Sequential(
            nn.Linear(d_aud * 2, self.d_temp, bias=False),
            RMSNorm(self.d_temp, eps=1e-4),
            nn.SiLU(),
            nn.Linear(self.d_temp, self.d_temp, bias=False),
        )
        nn.init.normal_(self.aud_to_temp[-1].weight, mean=0.0, std=0.02)
        self.aud_gate = nn.Parameter(torch.tensor(0.35))

    def encode_audio(self, pcm: torch.Tensor) -> torch.Tensor:
        """pcm: (..., 882, 2) int16 or float -> (..., d_temp) stereo audio embedding."""
        orig_shape = pcm.shape[:-2]
        N = math.prod(orig_shape)
        w_dtype = self.aud_patch_proj.weight.dtype
        if pcm.dtype == torch.int16:
            x = pcm.reshape(N, self.aud_patches, self.aud_samples_per_patch * 2).to(w_dtype) * (1.0 / 32768.0)
        else:
            x = pcm.reshape(N, self.aud_patches, self.aud_samples_per_patch * 2).to(w_dtype)
        tok = self.aud_patch_norm(self.aud_patch_proj(x) + self.aud_pos_emb.to(w_dtype))
        cos = self.aud_rope_cos.to(tok.dtype)
        sin = self.aud_rope_sin.to(tok.dtype)
        for blk in self.aud_blocks:
            tok = blk(tok, cos, sin)
        tok = self.aud_norm(tok)
        feat = torch.cat([tok.mean(dim=1), tok.amax(dim=1)], dim=-1)
        out = self.aud_to_temp(feat) * self.aud_gate.to(feat.dtype)
        return out.view(*orig_shape, self.d_temp)

    def forward(self, x, j_held=None, s_held=None, d_held=None, h=None, pcm=None):
        B, T = x.shape[:2]
        z = self.encode_frames(x.reshape(B * T, *x.shape[2:])).view(B, T, self.d_temp)
        if pcm is not None:
            z = z + self.encode_audio(pcm).to(z.dtype)
        if j_held is not None:
            z = z + self.j_held_emb(j_held.long().clamp(0, 1)).to(z.dtype)
        if s_held is not None:
            z = z + self.s_held_emb(s_held.long().clamp(0, 1)).to(z.dtype)
        if d_held is not None:
            z = z + self.d_held_emb(d_held.long().clamp(0, 1)).to(z.dtype)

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
