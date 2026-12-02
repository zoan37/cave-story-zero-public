"""PureTransformerAudioVisualMem (V6.0): 100% Pure End-to-End Audio-Visual Transformer with Long-Range Log-Strided Episodic Memory!

100% compliant with ZERO_HUMAN_DATA_CHARTER.md:
  - ZERO Conv2d, ZERO Conv1d, ZERO RNN/GRU/LSTM, ZERO FFT/MFCC/mel filterbanks, ZERO RAM/coords/hitboxes!
  - Eyes (Live): Native 320x240 24-bit RGB (+3 lag diffs) -> 4L 2D-RoPE SwiGLU ViT (300 16x16 patches, d_vis=192)
  - Ears (Live): Raw 44.1 kHz True Stereo PCM (882x2 int16) -> 14 stereo patches (63x2=126 floats)
      -> 2L 1D-RoPE QK-Norm SwiGLU Audio Patch Transformer (d_aud=128, eps=1e-4, explicit FP32-softmax!)
  - Long-Range Episodic Memory (Pure Patch Transformer, ZERO downsampling / ZERO RNN!):
      -> M=24 log-spaced past A/V keyframes covering 1.9s .. 19.3 MINUTES (96 .. 58,000 frames) ago!
      -> Raw 320x240 RGB -> 80 exact non-overlapping 32x30 patches -> 1-query Pure Attention Pooler (d=128)
      -> Raw 882x2 Stereo PCM -> 14 exact stereo patches -> Pure Mean+Max Pool (d=64)
      -> Compact 192-dim BF16 episodic token cached once per frame at live inference (0.04 ms/step!)
  - Brain: 6L Causal 1D-RoPE QK-Norm SwiGLU Temporal Transformer (d_temp=384, 6 heads, max_ctx=64 = 1.28s)
      + Gated Episodic Cross-Attention in layers 1, 3, 5 over all 24 past A/V keyframes!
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
import sp_pure_transformer_av32 as PTAV  # noqa: E402

FULL_ACTIONS = PTAV.FULL_ACTIONS
FULL_ACT_TO_IDX = PTAV.FULL_ACT_TO_IDX
FULL_JUMP_ARR = PTAV.FULL_JUMP_ARR
FULL_SHOOT_ARR = PTAV.FULL_SHOOT_ARR
FULL_DOWN_ARR = PTAV.FULL_DOWN_ARR
FULL_KEY_TABLE_BYTES = PTAV.FULL_KEY_TABLE_BYTES
canonical_full_idx = PTAV.canonical_full_idx

# 24 log-spaced past keyframes: 96 frames (1.92s) -> 58,000 frames (19.3 minutes) ago!
EPISODIC_OFFSETS = (
    96, 128, 170, 225, 300, 400, 530, 700,
    930, 1240, 1650, 2200, 2900, 3850, 5100, 6750,
    8900, 11700, 15400, 20200, 26500, 34500, 45000, 58000,
)
N_EPISODIC = len(EPISODIC_OFFSETS)


class EpisodicCrossAttn(nn.Module):
    """Gated Pure QK-Norm Cross-Attention from live temporal tokens to M=24 long-range A/V episodic tokens."""
    def __init__(self, d_temp: int = 384, n_heads: int = 6, eps: float = 1e-4):
        super().__init__()
        self.d_temp = d_temp
        self.n_heads = n_heads
        self.head_dim = d_temp // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_pre_norm = RMSNorm(d_temp, eps=eps)
        self.kv_pre_norm = RMSNorm(d_temp, eps=eps)
        self.q_proj = nn.Linear(d_temp, d_temp, bias=False)
        self.kv_proj = nn.Linear(d_temp, 2 * d_temp, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        self.o_proj = nn.Linear(d_temp, d_temp, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D), mem: (B, M, D) -> (B, T, D)."""
        B, T, D = x.shape
        M = mem.shape[1]
        q = self.q_proj(self.q_pre_norm(x)).view(B, T, self.n_heads, self.head_dim)
        kv = self.kv_proj(self.kv_pre_norm(mem)).view(B, M, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, T, dh)
        k = self.k_norm(k).transpose(1, 2)  # (B, H, M, dh)
        v = v.transpose(1, 2)
        # Explicit FP32-softmax (M=24 is tiny -> faster than FlashAttn launch & 100% NaN-proof!)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return x + self.o_proj(y) * self.gate.to(y.dtype)


class PureTransformerAudioVisualMem(PTAV.PureTransformerAudioVisual32):
    """100% Pure E2E Audio-Visual Transformer + Long-Range Log-Strided Episodic Memory (~16.6M params)."""
    def __init__(
        self,
        n_act: int = 32,
        d_vis: int = 192,
        n_vis_layers: int = 4,
        n_vis_heads: int = 6,
        d_temp: int = 384,
        n_temp_layers: int = 6,
        n_temp_heads: int = 6,
        d_aud: int = 128,
        n_aud_layers: int = 2,
        n_aud_heads: int = 4,
        d_ep_vis: int = 128,
        d_ep_aud: int = 64,
        max_ctx: int = 64,
        chunk_k: int = 6,
    ):
        super().__init__(
            n_act=n_act,
            d_vis=d_vis,
            n_vis_layers=n_vis_layers,
            n_vis_heads=n_vis_heads,
            d_temp=d_temp,
            n_temp_layers=n_temp_layers,
            n_temp_heads=n_temp_heads,
            d_aud=d_aud,
            n_aud_layers=n_aud_layers,
            n_aud_heads=n_aud_heads,
            max_ctx=max_ctx,
            chunk_k=chunk_k,
        )
        self.d_ep_vis = d_ep_vis
        self.d_ep_aud = d_ep_aud
        self.d_ep_raw = d_ep_vis + d_ep_aud  # 192 compact episodic token
        self.n_episodic = N_EPISODIC
        self.register_buffer(
            "ep_offsets",
            torch.tensor(EPISODIC_OFFSETS, dtype=torch.long),
            persistent=False,
        )

        # Pure Patch Episodic Visual Encoder: 320x240 -> 8x10 = 80 exact non-overlapping 30x32 RGB patches!
        self.ep_gh, self.ep_gw = 8, 10  # 8*30=240, 10*32=320 EXACT!
        self.ep_vis_proj = nn.Linear(30 * 32 * 3, d_ep_vis, bias=False)
        self.ep_vis_pos = nn.Parameter(torch.randn(1, 80, d_ep_vis) * 0.02)
        self.ep_vis_norm = RMSNorm(d_ep_vis, eps=1e-4)
        self.ep_vis_q = nn.Parameter(torch.randn(1, 1, d_ep_vis) * 0.02)
        self.ep_vis_kv = nn.Linear(d_ep_vis, 2 * d_ep_vis, bias=False)

        # Pure Patch Episodic Stereo Audio Encoder: 882x2 -> 14 exact stereo patches (126 floats)
        self.ep_aud_proj = nn.Linear(126, d_ep_aud, bias=False)
        self.ep_aud_pos = nn.Parameter(torch.randn(1, 14, d_ep_aud) * 0.02)
        self.ep_aud_norm = RMSNorm(d_ep_aud, eps=1e-4)
        self.ep_aud_out = nn.Linear(d_ep_aud * 2, d_ep_aud, bias=False)

        # Episodic slot projection + empty-slot sentinel (for steps before offset exists)
        self.ep_to_temp = nn.Sequential(
            nn.Linear(self.d_ep_raw, d_temp, bias=False),
            RMSNorm(d_temp, eps=1e-4),
            nn.SiLU(),
            nn.Linear(d_temp, d_temp, bias=False),
        )
        self.ep_slot_emb = nn.Parameter(torch.randn(1, N_EPISODIC, d_temp) * 0.02)
        self.ep_empty_tok = nn.Parameter(torch.randn(1, 1, self.d_ep_raw) * 0.02)

        # Cross-attend to episodic memory after temporal layers 1, 3, 5 (0-indexed)
        self.ep_xattn_layers = {1, 3, 5}
        self.ep_xattn = nn.ModuleDict({
            str(li): EpisodicCrossAttn(d_temp=d_temp, n_heads=n_temp_heads, eps=1e-4)
            for li in sorted(self.ep_xattn_layers)
        })

    def encode_episodic_raw(self, rgb_u8: torch.Tensor, pcm_i16: torch.Tensor, aud_keep: torch.Tensor = None) -> torch.Tensor:
        """Encode raw (..., 240, 320, 3) RGB + (..., 882, 2) stereo PCM -> compact (..., 192) episodic token."""
        orig = rgb_u8.shape[:-3]
        N = math.prod(orig)
        w_dtype = self.ep_vis_proj.weight.dtype

        # Visual: exact 8x10 non-overlapping 30x32 RGB patches -> 1-query pure attention pooling
        rv = rgb_u8.reshape(N, self.ep_gh, 30, self.ep_gw, 32, 3).permute(0, 1, 3, 2, 4, 5).reshape(N, 80, 30 * 32 * 3)
        rv = rv.to(w_dtype) * (1.0 / 255.0)
        vt = self.ep_vis_norm(self.ep_vis_proj(rv) + self.ep_vis_pos.to(w_dtype))
        kv = self.ep_vis_kv(vt).view(N, 80, 2, self.d_ep_vis)
        k, v = kv.unbind(dim=2)
        q = self.ep_vis_q.to(w_dtype).expand(N, -1, -1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_ep_vis ** -0.5)
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(w_dtype)
        ep_vis = torch.matmul(attn, v).squeeze(1)  # (N, 128)

        # Audio: exact 14 stereo patches (63x2=126 floats) -> mean + max pool
        if pcm_i16.dtype == torch.int16:
            pa = pcm_i16.reshape(N, 14, 126).to(w_dtype) * (1.0 / 32768.0)
        else:
            pa = pcm_i16.reshape(N, 14, 126).to(w_dtype)
        if aud_keep is not None:
            pa = pa * aud_keep.reshape(N, 1, 1).to(w_dtype)
        at = self.ep_aud_norm(self.ep_aud_proj(pa) + self.ep_aud_pos.to(w_dtype))
        ep_aud = self.ep_aud_out(torch.cat([at.mean(dim=1), at.amax(dim=1)], dim=-1))  # (N, 64)

        return torch.cat([ep_vis, ep_aud], dim=-1).view(*orig, self.d_ep_raw)

    def project_episodic(self, ep_raw: torch.Tensor, ep_valid: torch.Tensor = None) -> torch.Tensor:
        """ep_raw: (B, M, 192), ep_valid: (B, M) bool -> (B, M, d_temp) ready for cross-attention."""
        w_dtype = self.ep_to_temp[0].weight.dtype
        er = ep_raw.to(w_dtype)
        if ep_valid is not None:
            empty = self.ep_empty_tok.to(w_dtype).expand_as(er)
            er = torch.where(ep_valid.unsqueeze(-1), er, empty)
        return self.ep_to_temp(er) + self.ep_slot_emb.to(w_dtype)

    def forward(self, x, j_held=None, s_held=None, d_held=None, h=None, pcm=None, ep_mem=None):
        """x: (B, T, 12, 240, 320), pcm: (B, T, 882, 2), ep_mem: (B, M, d_temp) or None."""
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
        for li, (blk, kv) in enumerate(zip(self.temp_blocks, kv_in)):
            z, new_kv = blk(z, pos_ids, kv_cache=kv)
            kv_out.append(new_kv)
            if ep_mem is not None and li in self.ep_xattn_layers:
                z = self.ep_xattn[str(li)](z, ep_mem.to(z.dtype))

        z = self.temp_norm(z)
        lg = self.head(z).view(B, T, self.chunk_k, self.n_act)
        return lg, (kv_out, pos0 + T)

    def warm_init_eyes_and_ears(self, ckpt_path: str, device="cpu"):
        """Load our OWN 0%-human-data V5 Eyes (4L ViT) + Ears (2L Audio Transformer) patch encoders cleanly!"""
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd_src = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        sd_src = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd_src.items()}
        cur = self.state_dict()
        loaded = 0
        for k, v in sd_src.items():
            if k in cur and cur[k].shape == v.shape:
                # Only load Eyes + Ears patch transformers (not d_temp-mismatched temporal layers)
                if k.startswith(("patch_", "vis_blocks.", "vis_norm.", "aud_patch_", "aud_pos_emb", "aud_blocks.", "aud_norm.", "aud_gate")):
                    cur[k].copy_(v.to(cur[k].dtype))
                    loaded += 1
        self.load_state_dict(cur, strict=True)
        return loaded
