"""Brain v5: Real-time Hybrid GRU + Causal Sliding-Window RoPE SwiGLU Transformer.

Combines the best of both worlds for full 2.9-hour (517,358-frame) Cave Story:
  1. Proven Impala-ResNet + CoordConv visual encoder (exact 15x20 tile grid)
  2. 1-layer GRU carrying continuous multi-hour story & room-revisit memory
     (tracks all 87 stages, 128 chapters, and ~30 revisits to Arthur's House)
  3. L-layer Pre-RMSNorm Causal Transformer with RoPE + SwiGLU FFN and an exact
     KV-cached sliding window (default ctx=128 frames = 2.56s) for razor-sharp
     frame-accurate jump arcs, enemy dodging, and rising-edge door/dialogue taps.

Training uses Transformer-XL style carried detached KV caches + per-stream reset
masks so chunked BPTT (T=64) and frame-by-frame live inference (T=1) are
mathematically identical to ~1e-5 with zero chunk-boundary amnesia.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import actions as A     # noqa: E402
import model_v3 as M3   # noqa: E402

NA = sum(A.SIZES)  # 16


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


def apply_rope(x, pos, inv_freq):
    """Apply rotary position embeddings to x of shape (B, H, T, D) using exact fp64 angles.

    pos: (B, T) integer frame indices (supports arbitrarily long 500k+ frame runs).
    inv_freq: (D // 2,) float64 inverse frequencies.
    """
    angles = pos.to(torch.float64).unsqueeze(-1) * inv_freq  # (B, T, D//2)
    cos = torch.cos(angles).to(x.dtype).unsqueeze(1)         # (B, 1, T, D//2)
    sin = torch.sin(angles).to(x.dtype).unsqueeze(1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class SwiGLU(nn.Module):
    def __init__(self, d, hidden, drop=0.0):
        super().__init__()
        self.w12 = nn.Linear(d, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CausalTransformerBlock(nn.Module):
    def __init__(self, d, n_heads, ffn_dim, drop=0.0):
        super().__init__()
        assert d % n_heads == 0 and (d // n_heads) % 2 == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn_dim, drop=drop)
        self.drop_p = drop

    def forward(self, x, pos, inv_freq, kv_prev=None, attn_mask=None):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, pos, inv_freq)
        k = apply_rope(k, pos, inv_freq)

        if kv_prev is not None:
            k_all = torch.cat([kv_prev[0], k], dim=2)
            v_all = torch.cat([kv_prev[1], v], dim=2)
        else:
            k_all, v_all = k, v

        dp = self.drop_p if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)
        x = x + self.ffn(self.norm2(x))
        return x, (k_all, v_all)


class StudentV5(nn.Module):
    """Hybrid Impala-CNN + 1-layer GRU + Causal RoPE SwiGLU Transformer."""

    def __init__(self, ch=(48, 96, 160), hid=512, blocks=2, gru_layers=1,
                 tf_layers=6, tf_heads=8, tf_ffn=1536, ctx=128, drop=0.0,
                 gray=False, down=1, img=(120, 160), n_stages=100, n_chapters=128,
                 chunk_k=0, jepa_d=0, joint_hvj=False, vis_plus=False):
        super().__init__()
        self.joint_hvj = bool(joint_hvj)
        self.vis_plus = bool(vis_plus)
        self.heads = [18, 2, 2, 2, 2] if self.joint_hvj else list(A.SIZES)
        self.chunk_k = int(chunk_k)
        self.jepa_d = int(jepa_d)
        self.gray = gray
        self.down = down
        self.hid = hid
        self.gru_layers = gru_layers
        self.tf_layers = tf_layers
        self.tf_heads = tf_heads
        self.ctx = ctx
        self.n_chapters = n_chapters

        H, W = img[0] // down, img[1] // down
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H),
            torch.linspace(-1.0, 1.0, W),
            indexing="ij",
        )
        self.register_buffer("coords", torch.stack([xx, yy], 0)[None])
        cin = (1 if gray else 3) * 2 + 2
        self.s1 = M3.ImpalaStage(cin, ch[0], blocks=blocks)
        self.s2 = M3.ImpalaStage(ch[0], ch[1], blocks=blocks)
        self.s3 = M3.ImpalaStage(ch[1], ch[2], blocks=blocks)
        self.post = nn.Sequential(nn.GroupNorm(8, ch[2]), nn.ReLU(inplace=True))
        self.reduce = nn.Conv2d(ch[2], 16, 1)
        n_flat = 16 * (H // 8) * (W // 8) + ch[2] * 2
        self.proj = nn.Sequential(
            nn.Linear(n_flat, hid),
            nn.LayerNorm(hid),
            nn.SiLU(inplace=True),
        )
        if self.vis_plus:
            self.vp_s1 = M3.ImpalaStage(cin, 96, blocks=2)
            self.vp_s2 = M3.ImpalaStage(96, 160, blocks=2)
            self.vp_s3 = M3.ImpalaStage(160, 224, blocks=2)
            self.vp_post = nn.Sequential(nn.GroupNorm(8, 224), nn.SiLU(inplace=True))
            self.vp_reduce = nn.Conv2d(224, 32, 1)
            vp_flat = 32 * (H // 8) * (W // 8) + 224 * 2
            self.vp_proj = nn.Sequential(
                nn.Linear(vp_flat, hid),
                nn.LayerNorm(hid),
                nn.SiLU(inplace=True),
            )
            self.vp_gate = nn.Linear(hid, hid)
            nn.init.zeros_(self.vp_gate.weight)
            nn.init.zeros_(self.vp_gate.bias)

        # Layer 1: persistent multi-hour recurrent state (tracks 87 stages & 128 story chapters)
        self.gru = nn.GRU(hid + NA, hid, num_layers=gru_layers, batch_first=False)

        # Layers 2..L+1: Causal Sliding-Window RoPE SwiGLU Transformer
        head_dim = hid // tf_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(hid, tf_heads, tf_ffn, drop=drop)
            for _ in range(tf_layers)
        ])
        self.norm_out = RMSNorm(hid)

        # Action head + training-only privileged auxiliary heads
        self.head = nn.Linear(hid, NA)
        if self.joint_hvj:
            self.head_hvj = nn.Linear(hid, 18)
        self.aux_stage = nn.Linear(hid, n_stages)
        self.aux_chap = nn.Linear(hid, n_chapters)
        self.aux_prog = nn.Linear(hid, 1)
        self.aux_ts = nn.Linear(hid, 2)
        self.aux_arms = nn.Linear(hid, 16)
        if self.chunk_k > 0:
            self.aux_chunk = nn.Linear(hid, self.chunk_k * NA)
        if self.jepa_d > 0:
            self.aux_jepa = nn.Sequential(nn.Linear(hid, hid), nn.SiLU(inplace=True), nn.Linear(hid, hid))

    def init_hvj_from_factorized(self):
        """Exact initialization: softmax(head_hvj) == P(h)*P(v)*P(j) to 1e-6 at step 0."""
        if not self.joint_hvj:
            return
        with torch.no_grad():
            W, b = self.head.weight, self.head.bias
            for h in range(3):
                for v in range(3):
                    for j in range(2):
                        idx = (h * 3 + v) * 2 + j
                        self.head_hvj.weight[idx].copy_(W[h] + W[3 + v] + W[6 + j])
                        self.head_hvj.bias[idx].copy_(b[h] + b[3 + v] + b[6 + j])

    def _head_logits(self, z):
        lg = self.head(z)
        if self.joint_hvj:
            return torch.cat([self.head_hvj(z), lg[..., 8:]], dim=-1)
        return lg

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def _encode_vp(self, xc):
        hp = self.vp_post(self.vp_s3(self.vp_s2(self.vp_s1(xc))))
        fp = self.vp_reduce(hp).flatten(1)
        zp = self.vp_proj(torch.cat([fp, hp.mean((2, 3)), hp.amax((2, 3))], 1))
        return self.vp_gate(zp)

    def _encode_chunk(self, xc):
        h = self.post(self.s3(self.s2(self.s1(xc))))
        flat = self.reduce(h).flatten(1)
        gap = h.mean((2, 3))
        gmp = h.amax((2, 3))
        z = self.proj(torch.cat([flat, gap, gmp], 1))
        if self.vis_plus:
            z = z + self._encode_vp(xc)
        return z

    def encode(self, x):
        if self.down > 1:
            x = F.avg_pool2d(x, self.down)
        B = x.shape[0]
        if self.vis_plus and self.training and B > 128 and not x.requires_grad:
            # Micro-chunked checkpointed FP32 NCHW CNN: 6.6 GiB VRAM (down from >32 GiB), avoids ROCm bf16/NHWC MIOpen bugs
            from torch.utils.checkpoint import checkpoint
            outs = []
            for i in range(0, B, 128):
                xi = x[i:i + 128]
                ci = self.coords.expand(xi.shape[0], -1, -1, -1)
                xc = torch.cat([xi, ci], 1)
                outs.append(checkpoint(self._encode_chunk, xc, use_reentrant=False))
            return torch.cat(outs, 0)
        c = self.coords.expand(B, -1, -1, -1)
        xc = torch.cat([x, c], 1)
        return self._encode_chunk(xc)

    @staticmethod
    def detach_and_reset_state(state, resets):
        """Detach carried recurrent state (5-tuple v5/v6 or 6-tuple v7 with episodic memory) and reset finished streams."""
        if state is None:
            return None
        has_ep = (len(state) == 6)
        if has_ep:
            h_gru, kv_list, cache_pos, cache_valid, next_pos, ep_state = state
        else:
            h_gru, kv_list, cache_pos, cache_valid, next_pos = state
            ep_state = None
        h_gru = h_gru.detach()
        kv_list = [(k.detach(), v.detach()) for k, v in kv_list]
        cache_pos = cache_pos.detach()
        cache_valid = cache_valid.detach()
        next_pos = next_pos.detach()
        if ep_state is not None:
            ep_list = [t.detach() for t in ep_state]
        if resets is not None and resets.any():
            res_t = torch.as_tensor(resets, dtype=torch.bool, device=h_gru.device)
            keep_f = (~res_t).to(h_gru.dtype)
            h_gru = h_gru * keep_f[None, :, None]
            cache_valid = cache_valid & (~res_t)[:, None]
            next_pos = torch.where(res_t, torch.zeros_like(next_pos), next_pos)
            if ep_state is not None:
                ep_list[3] = ep_list[3] & (~res_t)[:, None]
                if len(ep_list) >= 8:
                    ep_list[7] = ep_list[7] & (~res_t)[:, None]
        if has_ep:
            return (h_gru, kv_list, cache_pos, cache_valid, next_pos, tuple(ep_list) if ep_state is not None else None)
        return (h_gru, kv_list, cache_pos, cache_valid, next_pos)

    def _run_sequence(self, z_vis, a, state=None, all_valid_hint=False):
        """Run GRU + Causal Sliding-Window Transformer on (B, T, hid) + (B, T, NA)."""
        B, T, _ = z_vis.shape
        dev = z_vis.device
        if state is None:
            h_gru = None
            kv_list = [None] * self.tf_layers
            cache_pos = torch.empty((B, 0), dtype=torch.long, device=dev)
            cache_valid = torch.empty((B, 0), dtype=torch.bool, device=dev)
            next_pos = torch.zeros(B, dtype=torch.long, device=dev)
        else:
            h_gru, kv_list, cache_pos, cache_valid, next_pos = state

        # 1. Persistent GRU memory (strictly fp32 for zero multi-hour drift even under tf_bf16!)
        with torch.amp.autocast("cuda", enabled=False):
            gru_in = torch.cat([z_vis.float(), a.float()], dim=2).transpose(0, 1)
            h_in = h_gru.float() if h_gru is not None else None
            z_gru, h_gru_out = self.gru(gru_in, h_in)
        x = z_gru.transpose(0, 1)  # (B, T, hid)

        # 2. Build exact sliding-window causal attention mask over [cache | current]
        t_off = torch.arange(T, dtype=torch.long, device=dev)[None, :]  # (1, T)
        q_pos = next_pos[:, None] + t_off                                # (B, T)
        L_c = cache_pos.shape[1]
        if L_c > 0:
            k_pos = torch.cat([cache_pos, q_pos], dim=1)                 # (B, L_c + T)
            k_valid = torch.cat([cache_valid, torch.ones((B, T), dtype=torch.bool, device=dev)], dim=1)
        else:
            k_pos = q_pos
            k_valid = torch.ones((B, T), dtype=torch.bool, device=dev)

        # Sync-free mask for single-frame live inference (eliminates GPU->CPU sync & torch.compile graph break)
        if T == 1 and (L_c == 0 or all_valid_hint):
            attn_mask = None
        elif T == 1:
            attn_mask = k_valid[:, None, None, :]                        # (B, 1, 1, L_c + 1)
        else:
            diff = q_pos[:, :, None] - k_pos[:, None, :]                 # (B, T, L_c + T)
            attn_mask = (diff >= 0) & (diff < self.ctx) & k_valid[:, None, :]
            attn_mask = attn_mask.unsqueeze(1)                           # (B, 1, T, L_c + T)

        # 3. Causal Transformer layers with sliding KV cache (keep last ctx-1 entries)
        keep_len = max(0, self.ctx - 1)
        new_kv = []
        for li, blk in enumerate(self.blocks):
            x, (k_all, v_all) = blk(x, q_pos, self.inv_freq, kv_prev=kv_list[li], attn_mask=attn_mask)
            if keep_len > 0:
                new_kv.append((k_all[:, :, -keep_len:, :].contiguous(),
                               v_all[:, :, -keep_len:, :].contiguous()))
            else:
                new_kv.append((k_all[:, :, :0, :], v_all[:, :, :0, :]))

        if keep_len > 0:
            new_cache_pos = k_pos[:, -keep_len:].contiguous()
            new_cache_valid = k_valid[:, -keep_len:].contiguous()
        else:
            new_cache_pos = k_pos[:, :0]
            new_cache_valid = k_valid[:, :0]
        new_next_pos = next_pos + T
        new_state = (h_gru_out, new_kv, new_cache_pos, new_cache_valid, new_next_pos)
        return self.norm_out(x), new_state

    def forward(self, x, a, h=None, aux=False, tf_bf16=False):
        if x.dim() == 5:
            B, T = x.shape[:2]
            if tf_bf16 and x.is_cuda:
                # Keep CNN encode in FP32 (7.7x faster than bf16 MIOpen Conv2d on RDNA4); run Transformer in bf16
                z_vis = self.encode(x.reshape(B * T, *x.shape[2:])).reshape(B, T, -1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z, h_out = self._run_sequence(z_vis, a, h)
                    logits = self._head_logits(z).float()
                    if aux:
                        aux_out = (
                            self.aux_stage(z).float(),
                            self.aux_chap(z).float(),
                            self.aux_prog(z).squeeze(-1).float(),
                            self.aux_ts(z).float(),
                            self.aux_arms(z).float(),
                        )
                        if self.chunk_k > 0 or self.jepa_d > 0:
                            p_chk = self.aux_chunk(z).float().view(B, T, self.chunk_k, NA) if self.chunk_k > 0 else None
                            p_jp = (self.aux_jepa(z).float(), z_vis.detach().float()) if self.jepa_d > 0 else None
                            aux_out = aux_out + (p_chk, p_jp)
                        return logits, h_out, aux_out
                    return logits, h_out
            z_vis = self.encode(x.reshape(B * T, *x.shape[2:])).reshape(B, T, -1)
            z, h_out = self._run_sequence(z_vis, a, h)
            logits = self._head_logits(z)
            if aux:
                aux_out = (
                    self.aux_stage(z),
                    self.aux_chap(z),
                    self.aux_prog(z).squeeze(-1),
                    self.aux_ts(z),
                    self.aux_arms(z),
                )
                if self.chunk_k > 0 or self.jepa_d > 0:
                    p_chk = self.aux_chunk(z).view(B, T, self.chunk_k, NA) if self.chunk_k > 0 else None
                    p_jp = (self.aux_jepa(z), z_vis.detach()) if self.jepa_d > 0 else None
                    aux_out = aux_out + (p_chk, p_jp)
                return logits, h_out, aux_out
            return logits, h_out
        z_vis = self.encode(x).unsqueeze(1)
        self.last_z_vis = z_vis[:, 0].detach()
        z, h_out = self._run_sequence(z_vis, a.unsqueeze(1), h)
        lg0 = self._head_logits(z[:, 0])
        if aux and self.chunk_k > 0:
            return lg0, h_out, self.aux_chunk(z[:, 0]).view(x.shape[0], self.chunk_k, NA)
        return lg0, h_out
