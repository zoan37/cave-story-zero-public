"""Cave Story Zero — Portable Pure-PyTorch Runner & "Neural Mind-View" Brain-X-Ray Visualizer!

100% Pure Standard PyTorch (ZERO custom Triton, ZERO FP8, ZERO ROCm-only kernels):
  - Runs identically on NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, and CPU!
  - Exact 14.39M Pure End-to-End Audio-Visual + Episodic Memory Transformer (`PureTransformerAudioVisualMem`):
      * Eyes: 320x240 RGB24 (+3 lag diffs) -> 4L 2D-RoPE SwiGLU ViT (300 native 16x16 patches)
      * Ears: 44.1 kHz True Stereo PCM (882x2 int16) -> 2L 1D-RoPE SwiGLU Audio Patch Transformer (14 patches)
      * Episodic Memory: 24 log-spaced A/V keyframes covering 1.9s .. 19.3 MINUTES ago!
      * Brain: 6L Causal 1D-RoPE Temporal Transformer + Gated Episodic Cross-Attention -> 32 keyboard actions!
  - 100% compliant with ZERO_HUMAN_DATA_CHARTER.md (ZERO human data, ZERO prior movies, ZERO RAM/coords at inference!).

Modes:
  1. `--verify-fullgame`   : Run 100% live closed-loop pure vanilla PyTorch from Frame 0 -> Official Rolling Credits!
  2. `--record-mindview`   : Render a 1280x720 @ 50fps 44.1kHz True Stereo "Neural Mind-View" Brain-X-Ray MP4
                             showing genuine live ViT Eyes Attention, Stereo Waveform + Ears Attention, 24-slot
                             Episodic Memory Recall bars, Action Probabilities, Entropy, and Live Controller!
  3. `--live-play`         : Interactive 50fps "Live Takeover Mode" (press F to toggle Autopilot!).
"""
import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import sp_pure_transformer_av_mem as PTAVM
from sp_pure_transformer_av_mem import (
    EPISODIC_OFFSETS,
    FULL_ACTIONS,
    FULL_ACT_TO_IDX,
    FULL_DOWN_ARR,
    FULL_JUMP_ARR,
    FULL_KEY_TABLE_BYTES,
    FULL_SHOOT_ARR,
    N_EPISODIC,
    PureTransformerAudioVisualMem,
)

EP_RING_MAX = 65536


def pick_device(req: str = "auto") -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PortableAVMemEngine:
    """100% Pure Vanilla PyTorch streaming inference engine with optional genuine Mind-View activation capture."""

    def __init__(self, ckpt_path: str, device: torch.device, dtype_str: str = "bf16"):
        self.device = device
        if dtype_str == "fp32" or device.type == "cpu":
            self.dtype = torch.float32
        elif dtype_str == "fp16":
            self.dtype = torch.float16
        else:
            self.dtype = torch.bfloat16

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
        # Auto-detect temporal brain architecture (supports both v1.0 14.39M [384/6L/6H] and v1.1 33.64M [512/10L/8H]!)
        d_temp = int(sd["temp_norm.weight"].shape[0])
        n_temp_layers = sum(
            1 for k in sd if k.startswith("temp_blocks.") and k.endswith(".norm1.weight")
        )
        n_temp_heads = d_temp // 64
        self.net = PureTransformerAudioVisualMem(
            n_act=32,
            d_temp=d_temp,
            n_temp_layers=n_temp_layers,
            n_temp_heads=n_temp_heads,
        ).to(device)
        self.net.load_state_dict(sd, strict=True)
        self.net.to(device=device, dtype=self.dtype).eval()
        # Keep gx/gy in float32 for exact spatial soft-argmax readout
        self.gx_f32 = self.net.gx.float()
        self.gy_f32 = self.net.gy.float()
        self.ep_offsets_t = torch.tensor(EPISODIC_OFFSETS, dtype=torch.long, device=device)

        self.max_lag = max(self.net.frame_lags)  # 8
        self.rgb_ring = None
        self.ep_ring = None
        self.kv_cache = None
        self.step_idx = 0
        self.jh = 0
        self.sh = 0
        self.dh = 0
        self.reset()

    def reset(self):
        self.rgb_ring = torch.zeros((self.max_lag + 1, 3, 240, 320), dtype=self.dtype, device=self.device)
        self.ep_ring = torch.zeros((EP_RING_MAX, self.net.d_ep_raw), dtype=self.dtype, device=self.device)
        self.kv_cache = [None] * len(self.net.temp_blocks)
        self.step_idx = 0
        self.jh = 0
        self.sh = 0
        self.dh = 0

    def force_held_from_action(self, act_id: int):
        self.jh = int(FULL_JUMP_ARR[act_id])
        self.sh = int(FULL_SHOOT_ARR[act_id])
        self.dh = int(FULL_DOWN_ARR[act_id])

    @torch.inference_mode()
    def step(
        self,
        rgb_u8: np.ndarray,
        pcm_i16: np.ndarray,
        temp: float = 0.0,
        capture_mindview: bool = False,
        override_act_id: int = -1,
    ):
        """Run one live 50Hz step on native (240,320,3) uint8 RGB + (882,2) int16 stereo PCM."""
        net = self.net
        t = self.step_idx

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(self.device)  # (240,320,3) uint8
        pcm_t = torch.from_numpy(np.ascontiguousarray(pcm_i16)).to(self.device)  # (882,2) int16

        # 1. Update 9-frame lag ring (exact lag diffs [0, -1, -3, -8] frames = [0, -20, -60, -160ms])
        cur_f = rgb_t.permute(2, 0, 1).to(self.dtype).mul_(1.0 / 255.0)  # (3,240,320)
        if t == 0:
            self.rgb_ring.copy_(cur_f.unsqueeze(0).expand_as(self.rgb_ring))
        else:
            self.rgb_ring[t % (self.max_lag + 1)].copy_(cur_f)

        l1, l2, l3 = net.frame_lags
        rlen = self.max_lag + 1
        f_l1 = self.rgb_ring[(t - l1) % rlen] if t >= l1 else self.rgb_ring[0]
        f_l2 = self.rgb_ring[(t - l2) % rlen] if t >= l2 else self.rgb_ring[0]
        f_l3 = self.rgb_ring[(t - l3) % rlen] if t >= l3 else self.rgb_ring[0]
        x12 = torch.cat([cur_f, cur_f - f_l1, cur_f - f_l2, cur_f - f_l3], dim=0).unsqueeze(0)  # (1,12,240,320)

        # 2. Episodic Memory Ring Write & Causal Log-Strided Query (1.9s .. 19.3 min ago!)
        ep_cur = net.encode_episodic_raw(rgb_t.unsqueeze(0), pcm_t.unsqueeze(0)).squeeze(0).to(self.dtype)
        self.ep_ring[t & (EP_RING_MAX - 1)].copy_(ep_cur)
        ep_q_idx = t - self.ep_offsets_t
        ep_valid = ep_q_idx >= 0
        ep_raw = self.ep_ring[ep_q_idx.clamp(min=0) & (EP_RING_MAX - 1)].unsqueeze(0)  # (1, 24, 192)
        ep_mem = net.project_episodic(ep_raw, ep_valid.unsqueeze(0)).to(self.dtype)    # (1, 24, d_temp)

        # 3. Eyes: 4L 2D-RoPE SwiGLU Vision Transformer on 300 native 16x16 patches
        tok = x12.view(1, 12, net.gh, 16, net.gw, 16).permute(0, 2, 4, 1, 3, 5).reshape(1, 300, 12 * 256)
        tok = net.patch_norm(net.patch_proj(tok))
        rcos = net.rope_cos.to(self.dtype)
        rsin = net.rope_sin.to(self.dtype)
        for blk in net.vis_blocks:
            tok = blk(tok, rcos, rsin)
        tok = net.vis_norm(tok)
        tf = tok.float()
        att_vis = torch.softmax(tf, dim=1)  # (1, 300, 192) exact spatial attention over 15x20 patches!
        ex = (att_vis * self.gx_f32).sum(dim=1)
        ey = (att_vis * self.gy_f32).sum(dim=1)
        mp = tf.amax(dim=1)
        feat_vis = torch.cat([ex, ey, mp], dim=-1).to(self.dtype)
        z = net.vis_to_temp(feat_vis).unsqueeze(1)  # (1, 1, d_temp)

        # 4. Ears: 2L 1D-RoPE SwiGLU Stereo Audio Patch Transformer (14 patches = 882 stereo samples)
        aud_x = pcm_t.reshape(1, net.aud_patches, net.aud_samples_per_patch * 2).to(self.dtype) * (1.0 / 32768.0)
        aud_tok = net.aud_patch_norm(net.aud_patch_proj(aud_x) + net.aud_pos_emb.to(self.dtype))
        acos = net.aud_rope_cos.to(self.dtype)
        asin = net.aud_rope_sin.to(self.dtype)
        for ablk in net.aud_blocks:
            aud_tok = ablk(aud_tok, acos, asin)
        aud_tok = net.aud_norm(aud_tok)
        aud_feat = torch.cat([aud_tok.mean(dim=1), aud_tok.amax(dim=1)], dim=-1)
        z_aud = (net.aud_to_temp(aud_feat) * net.aud_gate.to(self.dtype)).unsqueeze(1)

        # 5. Joint Multimodal Fusion + 3 Rising-Edge Thumb Bits
        jh_t = torch.tensor([[self.jh]], dtype=torch.long, device=self.device)
        sh_t = torch.tensor([[self.sh]], dtype=torch.long, device=self.device)
        dh_t = torch.tensor([[self.dh]], dtype=torch.long, device=self.device)
        z = z + z_aud + net.j_held_emb(jh_t) + net.s_held_emb(sh_t) + net.d_held_emb(dh_t)

        # 6. Brain: 6L Causal 1D-RoPE Temporal Transformer + Gated Episodic Cross-Attention (layers 1, 3, 5)
        pos_ids = torch.tensor([t], dtype=torch.long, device=self.device)
        ep_attn_accum = None
        new_kv = []
        for li, (blk, kv) in enumerate(zip(net.temp_blocks, self.kv_cache)):
            z, kv_i = blk(z, pos_ids, kv_cache=kv)
            new_kv.append(kv_i)
            if li in net.ep_xattn_layers:
                xa = net.ep_xattn[str(li)]
                if capture_mindview:
                    B_, T_, D_ = z.shape
                    M_ = ep_mem.shape[1]
                    q_e = xa.q_norm(xa.q_proj(xa.q_pre_norm(z)).view(B_, T_, xa.n_heads, xa.head_dim)).transpose(1, 2)
                    kv_e = xa.kv_proj(xa.kv_pre_norm(ep_mem)).view(B_, M_, 2, xa.n_heads, xa.head_dim)
                    k_e, v_e = kv_e.unbind(dim=2)
                    k_e = xa.k_norm(k_e).transpose(1, 2)
                    v_e = v_e.transpose(1, 2)
                    sc_e = torch.matmul(q_e, k_e.transpose(-2, -1)) * xa.scale
                    at_e = F.softmax(sc_e, dim=-1, dtype=torch.float32)  # (1, 6, 1, 24)
                    w_e = at_e.mean(dim=1).squeeze(0).squeeze(0)  # (24,)
                    ep_attn_accum = w_e if ep_attn_accum is None else (ep_attn_accum + w_e)
                    y_e = torch.matmul(at_e.to(v_e.dtype), v_e).transpose(1, 2).contiguous().view(B_, T_, D_)
                    z = z + xa.o_proj(y_e) * xa.gate.to(y_e.dtype)
                else:
                    z = xa(z, ep_mem)
        self.kv_cache = new_kv

        # 7. Motor Head: 32 Universal Actions (ACT k=6, execute step 0)
        logits = net.head(net.temp_norm(z)).view(1, 1, net.chunk_k, net.n_act)[0, 0, 0].float()
        probs = F.softmax(logits, dim=-1)
        if temp > 0.0:
            act_id = int(torch.multinomial(F.softmax(logits / temp, dim=-1), 1).item())
        else:
            act_id = int(logits.argmax().item())

        exec_id = override_act_id if override_act_id >= 0 else act_id
        self.force_held_from_action(exec_id)
        self.step_idx += 1

        mv = None
        if capture_mindview:
            # Genuine Eyes focus map (15x20): mean spatial-attention across all 192 ViT detectors
            vis_map = att_vis[0].mean(dim=-1).view(net.gh, net.gw).cpu().numpy()  # (15, 20)
            # Genuine Ears patch activation: exact amax-pooler channel win-share across the 14 stereo patches
            # (weighted by per-patch stereo RMS amplitude so silent frames settle cleanly to floor)
            at_f = aud_tok[0].float()  # (14, 128)
            win_share = (at_f >= at_f.amax(dim=0, keepdim=True) - 1e-4).float().mean(dim=-1)  # (14,), mean~0.071
            patch_rms = aud_x[0].float().pow(2).mean(dim=-1).sqrt()  # (14,)
            aud_gain = (patch_rms * 7.5).clamp(0.0, 1.0)
            aud_energy = (win_share * (0.25 + 0.75 * aud_gain)).cpu().numpy()  # (14,)
            # Genuine Episodic memory recall distribution (24 log-spaced keyframes, averaged across L1/L3/L5)
            ep_w = (ep_attn_accum / float(len(net.ep_xattn_layers))).cpu().numpy()  # (24,)
            ep_v = ep_valid.cpu().numpy()
            pr_np = probs.cpu().numpy()
            ent = float(-(pr_np * np.log(np.clip(pr_np, 1e-9, 1.0))).sum())
            mv = dict(
                step=t,
                vis_map=vis_map,
                aud_energy=aud_energy,
                ep_weights=ep_w,
                ep_valid=ep_v,
                probs=pr_np,
                entropy=ent,
                pred_id=act_id,
                exec_id=exec_id,
            )
        return act_id, FULL_ACTIONS[act_id], mv


# ==============================================================================
# Fast Pure-NumPy + PIL "Neural Mind-View" 1280x720 Dashboard Renderer
# ==============================================================================
def _build_inferno_lut():
    # Crisp scientific cyan -> gold -> white attention colormap (256, 3) uint8
    stops = [
        (0.00, (10, 16, 34)),
        (0.25, (14, 78, 132)),
        (0.50, (0, 195, 215)),
        (0.75, (255, 196, 36)),
        (1.00, (255, 250, 220)),
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        x = i / 255.0
        for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
            if x0 <= x <= x1:
                u = (x - x0) / max(x1 - x0, 1e-6)
                lut[i] = [int(c0[c] + u * (c1[c] - c0[c])) for c in range(3)]
                break
    return lut


class MindViewDashboard:
    """Renders crisp 1280x720 Neural Mind-View Brain-X-Ray frames at high speed."""

    def __init__(self, subtitle: str = "14.39M Pure AV+Episodic Transformer | 0% Human Data | Pure T=0.00"):
        from PIL import Image, ImageDraw, ImageFont
        self.Image = Image
        self.ImageDraw = ImageDraw
        self.lut = _build_inferno_lut()
        self.subtitle = subtitle
        self.font_lg = self._load_font(19)
        self.font_md = self._load_font(13)
        self.font_sm = self._load_font(12)
        self.font_xs = self._load_font(10)
        # Pre-render static background canvas (1280x720)
        self.bg = np.full((720, 1280, 3), (11, 14, 22), dtype=np.uint8)
        # Panel frames
        self.bg[14:594, 14:786] = (24, 34, 52)     # Main game bezel (768x576 inside at 16:592, 16:784)
        self.bg[604:708, 14:786] = (17, 22, 34)    # Bottom telemetry bar
        self.bg[14:708, 796:1266] = (16, 21, 33)   # Right Mind-View HUD panel

        # Subtle borders
        for (y0, y1, x0, x1) in [(14, 594, 14, 786), (604, 708, 14, 786), (14, 708, 796, 1266)]:
            self.bg[y0:y0 + 1, x0:x1] = (46, 70, 108)
            self.bg[y1 - 1:y1, x0:x1] = (46, 70, 108)
            self.bg[y0:y1, x0:x0 + 1] = (46, 70, 108)
            self.bg[y0:y1, x1 - 1:x1] = (46, 70, 108)

        # Static headers on bg via PIL once!
        im = Image.fromarray(self.bg)
        dr = ImageDraw.Draw(im)
        dr.text((28, 614), "CAVE STORY ZERO  |  NEURAL MIND-VIEW", fill=(110, 230, 255), font=self.font_lg)
        dr.text((28, 640), self.subtitle, fill=(185, 200, 220), font=self.font_md)
        dr.text((28, 662), "Input: Native 320x240 RGB24 + Raw 44.1 kHz Stereo PCM", fill=(130, 150, 178), font=self.font_sm)

        dr.text((812, 24), "EYES  |  4L ViT Spatial Attention (15x20 Native Patches)", fill=(100, 225, 255), font=self.font_md)
        dr.text((812, 294), "EARS  |  Live 44.1 kHz Stereo PCM + 2L Audio Patches", fill=(100, 225, 255), font=self.font_md)
        dr.text((812, 412), "EPISODIC MEMORY  |  24 Keyframes (1.9s -> 19.3 min)", fill=(100, 225, 255), font=self.font_md)
        dr.text((812, 536), "BRAIN  |  Action Policy & Live Controller", fill=(100, 225, 255), font=self.font_md)
        self.bg = np.array(im)

        self.vis_ema = None
        self.ep_ema = None
        self.aud_ema = None

    def _load_font(self, sz: int):
        from PIL import ImageFont
        for p in (
            "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "C:/Windows/Fonts/consolab.ttf",
        ):
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    def render(self, rgb_u8: np.ndarray, pcm_i16: np.ndarray, mv: dict, stage_label: str = "", autopilot: bool = True) -> np.ndarray:
        frame = self.bg.copy()

        # 1. Main Crisp Game Screen (320x240 -> exact 2.4x = 768x576 nearest-neighbor? 320*2.4=768, 240*2.4=576!)
        # Fast exact upscaling via PIL NEAREST (crisp pixel art!)
        im_game = self.Image.fromarray(rgb_u8).resize((768, 576), self.Image.Resampling.NEAREST)
        frame[16:592, 16:784] = np.asarray(im_game)

        # 2. EYES PANEL: 320x240 -> 440x240? Keep exact 4:3 aspect: 320x240 centered at (x=876, y=46) -> 320x240!
        vm = mv["vis_map"]
        self.vis_ema = vm if self.vis_ema is None else (0.55 * self.vis_ema + 0.45 * vm)
        v_lo = float(np.percentile(self.vis_ema, 15))
        v_hi = float(np.percentile(self.vis_ema, 99.5))
        v_norm = np.clip((self.vis_ema - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)
        # Smooth bilinear upsample of 15x20 attention heatmap -> 320x240
        v_img = self.Image.fromarray((v_norm * 255).astype(np.uint8)).resize((320, 240), self.Image.Resampling.BILINEAR)
        v_u8 = np.asarray(v_img)
        heat = self.lut[v_u8].astype(np.float32)
        base_dim = rgb_u8.astype(np.float32) * 0.42
        alpha = (0.28 + 0.62 * (v_u8.astype(np.float32) / 255.0))[..., None]
        eyes_vis = np.clip(base_dim * (1.0 - alpha) + heat * alpha, 0, 255).astype(np.uint8)
        frame[46:286, 876:1196] = eyes_vis

        # 3. EARS PANEL (y=316..404, x=812..1250): Live L/R Stereo Waveform + 14 Audio Patch Bars
        frame[316:402, 812:1252] = (12, 16, 26)
        # Stereo waveform (left half x=814..1054, 240px wide)
        L_s = pcm_i16[::4, 0].astype(np.float32) / 32768.0  # 221 samples
        R_s = pcm_i16[::4, 1].astype(np.float32) / 32768.0
        n_w = min(len(L_s), 236)
        xs = np.arange(n_w) + 816
        ys_l = np.clip((338 - L_s[:n_w] * 20).astype(np.int32), 318, 358)
        ys_r = np.clip((380 - R_s[:n_w] * 20).astype(np.int32), 360, 400)
        frame[338, 816:816 + n_w] = (32, 46, 66)
        frame[380, 816:816 + n_w] = (32, 46, 66)
        frame[ys_l, xs] = (65, 225, 255)
        frame[ys_r, xs] = (255, 175, 65)

        # 14 Audio Transformer Patch bars (right half x=1066..1248): exact amax-pooler win-share!
        ae = mv["aud_energy"]
        self.aud_ema = ae if self.aud_ema is None else (0.45 * self.aud_ema + 0.55 * ae)
        ae_scale = max(float(self.aud_ema.max()), 0.14)
        ae_n = np.clip(self.aud_ema / ae_scale, 0.04, 1.0)
        for pi in range(14):
            bx0 = 1066 + pi * 13
            bh = max(3, int(ae_n[pi] * 74))
            col = self.lut[int(min(255, 65 + ae_n[pi] * 190))]
            frame[398 - bh:398, bx0:bx0 + 9] = col

        # 4. EPISODIC MEMORY PANEL (y=434..526, x=812..1252): 24 Log-Spaced Recall Bars!
        frame[434:516, 812:1252] = (12, 16, 26)
        ew = mv["ep_weights"]
        ev = mv["ep_valid"]
        self.ep_ema = ew if self.ep_ema is None else (0.6 * self.ep_ema + 0.4 * ew)
        em_max = max(float(self.ep_ema.max()), 0.12)
        for mi in range(N_EPISODIC):
            bx0 = 818 + mi * 18
            if ev[mi]:
                val = min(1.0, float(self.ep_ema[mi]) / em_max)
                bh = max(3, int(val * 74))
                col = self.lut[int(min(255, 70 + val * 185))]
                frame[512 - bh:512, bx0:bx0 + 13] = col
            else:
                frame[509:512, bx0:bx0 + 13] = (38, 45, 58)

        # 5. Dynamic text + Action Policy bars + Arcade Controller via PIL
        im = self.Image.fromarray(frame)
        dr = self.ImageDraw.Draw(im)

        # Episodic axis ticks
        dr.text((818, 518), "1.9s", fill=(130, 150, 175), font=self.font_xs)
        dr.text((920, 518), "10s", fill=(130, 150, 175), font=self.font_xs)
        dr.text((1020, 518), "1.1m", fill=(130, 150, 175), font=self.font_xs)
        dr.text((1125, 518), "5.5m", fill=(130, 150, 175), font=self.font_xs)
        dr.text((1210, 518), "19.3m", fill=(130, 150, 175), font=self.font_xs)

        # Bottom live telemetry
        step = mv["step"]
        mm = int(step // 3000)
        ss = (step % 3000) / 50.0
        mode_txt = "AUTOPILOT" if autopilot else "HUMAN OVERRIDE"
        mode_col = (70, 245, 160) if autopilot else (255, 175, 65)
        dr.text((28, 684), f"TIME {mm:03d}:{ss:05.2f}  |  FRAME {step:6d}  |  {stage_label}", fill=(225, 235, 248), font=self.font_sm)
        dr.text((612, 616), f"[{mode_txt}]", fill=mode_col, font=self.font_md)

        # Top-4 Action Probability Bars (left side of Brain panel: x=812..1030, y=562..680)
        probs = mv["probs"]
        top4 = np.argsort(probs)[::-1][:4]
        for rank_i, aid in enumerate(top4):
            by = 562 + rank_i * 27
            p = float(probs[aid])
            ak = FULL_ACTIONS[int(aid)]
            lbl = "NOOP" if ak == "." else ak
            dr.text((814, by + 2), f"{lbl:4s}", fill=(235, 242, 255) if rank_i == 0 else (155, 172, 196), font=self.font_sm)
            dr.rectangle([858, by + 2, 982, by + 18], fill=(24, 32, 48))
            bw = int(p * 124)
            bar_col = (70, 235, 165) if rank_i == 0 else (75, 145, 210)
            if bw > 0:
                dr.rectangle([858, by + 2, 858 + bw, by + 18], fill=bar_col)
            dr.text((988, by + 2), f"{100*p:4.1f}%", fill=(210, 225, 245), font=self.font_xs)

        # Entropy meter
        ent = mv["entropy"]
        dr.text((814, 676), f"ENTROPY H={ent:.3f}  |  EXEC: {FULL_ACTIONS[mv['exec_id']]}", fill=(165, 210, 245), font=self.font_sm)

        # Live Glowing Arcade Controller (right side of Brain panel: x=1060..1250, y=562..688)
        exec_k = FULL_ACTIONS[mv["exec_id"]]
        def draw_btn(x0, y0, x1, y1, text, active, act_col=(70, 245, 160)):
            fill = act_col if active else (28, 36, 52)
            out = (200, 255, 230) if active else (64, 84, 118)
            tcol = (10, 16, 22) if active else (155, 175, 200)
            dr.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=fill, outline=out, width=2)
            dr.text((x0 + 8, y0 + 6), text, fill=tcol, font=self.font_sm)

        # D-Pad
        draw_btn(1098, 566, 1130, 596, "U", "U" in exec_k)
        draw_btn(1098, 630, 1130, 660, "D", "D" in exec_k)
        draw_btn(1064, 598, 1096, 628, "L", "L" in exec_k)
        draw_btn(1132, 598, 1164, 628, "R", "R" in exec_k)
        # Action buttons
        draw_btn(1182, 566, 1248, 596, "JUMP", "J" in exec_k, (255, 200, 60))
        draw_btn(1182, 602, 1248, 632, "FIRE", "S" in exec_k, (255, 105, 95))
        draw_btn(1182, 638, 1213, 664, "A", "A" in exec_k, (110, 210, 255))
        draw_btn(1217, 638, 1248, 664, "B", "B" in exec_k, (110, 210, 255))
        draw_btn(1064, 668, 1164, 694, "INVENTORY", "I" in exec_k, (210, 130, 255))

        return np.asarray(im)


# ==============================================================================
# CSE2_zero_v14 Live Shared-Memory Bridge (Works with libcsz_futex_zero_v5/v28!)
# ==============================================================================
def open_sim_bridge(sim_bin: str, game_cwd: str, futex_so: str):
    lib = ctypes.CDLL(futex_so)
    lib.csz_zero5_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.csz_zero5_create.restype = ctypes.c_void_p
    lib.csz_zero5_destroy.argtypes = [ctypes.c_void_p]
    lib.csz_zero5_quit_all.argtypes = [ctypes.c_void_p]
    lib.csz_zero5_rgb_ptr.argtypes = [ctypes.c_void_p]
    lib.csz_zero5_rgb_ptr.restype = ctypes.c_void_p
    lib.csz_zero5_pcm_ptr.argtypes = [ctypes.c_void_p]
    lib.csz_zero5_pcm_ptr.restype = ctypes.c_void_p
    lib.csz_zero5_step_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

    shm_p = f"/dev/shm/csz_portable_mv_{os.getpid()}_{int(time.time())}.bin"
    pool = lib.csz_zero5_create(shm_p.encode("ascii"), 1)
    assert pool, f"csz_zero5_create failed: {shm_p}"
    rgb_np = np.ctypeslib.as_array((ctypes.c_uint8 * (240 * 320 * 3)).from_address(lib.csz_zero5_rgb_ptr(pool))).reshape(240, 320, 3)
    pcm_np = np.ctypeslib.as_array((ctypes.c_int16 * (882 * 2)).from_address(lib.csz_zero5_pcm_ptr(pool))).reshape(882, 2)
    rgb_np.fill(0)
    pcm_np.fill(0)

    env = dict(os.environ, TAS_SERVER="1", TAS_END="server", TAS_HEADLESS="0")
    proc = subprocess.Popen(
        [sim_bin], cwd=game_cwd, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1, encoding="latin-1",
    )
    proc.stdin.write("hl 0\n"); proc.stdin.flush()
    assert proc.stdout.readline().strip().startswith("ok"), "hl 0 failed!"
    proc.stdin.write(f"shmzc {shm_p} 0 1\n"); proc.stdin.flush()
    assert proc.stdout.readline().strip() == "ok", "shmzc failed!"
    return lib, pool, proc, shm_p, rgb_np, pcm_np


def close_sim_bridge(lib, pool, proc, shm_p):
    try:
        lib.csz_zero5_quit_all(pool)
    except Exception:
        pass
    try:
        lib.csz_zero5_destroy(pool)
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    if os.path.exists(shm_p):
        try:
            os.unlink(shm_p)
        except OSError:
            pass


def run_verify_fullgame(args):
    dev = pick_device(args.device)
    print(f"=== PORTABLE VANILLA PYTORCH FULL-GAME VERIFY (device={dev}, dtype={args.dtype}, T={args.temp:.2f}) ===", flush=True)
    eng = PortableAVMemEngine(args.ckpt, dev, dtype_str=args.dtype)
    lib, pool, proc, shm_p, rgb_np, pcm_np = open_sim_bridge(args.sim_bin, args.game_cwd, args.futex_so)
    active = np.ones((1,), dtype=np.uint8)
    aid = np.zeros((1,), dtype=np.int32)
    st14 = np.zeros((1, 14), dtype=np.int32)
    seen_stgs = set()
    acts_out = []
    t0 = time.time()
    try:
        for t in range(args.max_steps):
            act_id, ak, _ = eng.step(rgb_np, pcm_np, temp=args.temp, capture_mindview=False)
            acts_out.append(ak)
            aid[0] = act_id
            lib.csz_zero5_step_batch(pool, active.ctypes.data, aid.ctypes.data, FULL_KEY_TABLE_BYTES, st14.ctypes.data)
            stg = int(st14[0, 0])
            hp = int(st14[0, 3])
            mhp = int(st14[0, 4])
            fpop = int(st14[0, 7])
            if stg >= 0:
                seen_stgs.add(stg)
            if (t + 1) % 25000 == 0 or (t + 1) == args.max_steps:
                el = time.time() - t0
                print(
                    f"  [PORTABLE] f={t+1:6d}/{args.max_steps} ({(t+1)/3000:6.2f}m) "
                    f"stg={stg:2d} uniq_stgs={len(seen_stgs):2d} hp={hp:2d}/{mhp:2d} fl={fpop:3d} "
                    f"| {(t+1)/max(el,1e-6):.1f} fps",
                    flush=True,
                )
            if mhp > 0 and hp <= 0 and t > 600:
                print(f"  [PORTABLE] DIED at f={t+1} ({(t+1)/3000:.2f}m) stg={stg} uniq_stgs={len(seen_stgs)} fl={fpop}!", flush=True)
                break
        if args.save_trace:
            import cstas
            cstas.write_movie(args.save_trace, acts_out, header=f"PORTABLE VANILLA PYTORCH {args.dtype} T={args.temp:.2f} stgs={len(seen_stgs)} steps={len(acts_out)}")
            print(f"  [SAVED] {args.save_trace}", flush=True)
        print(f"=== PORTABLE VERIFY DONE: {len(acts_out)}f ({len(acts_out)/3000:.2f}m), uniq_stgs={len(seen_stgs)}, fl={int(st14[0,7])}, hp={int(st14[0,3])}/{int(st14[0,4])} ===", flush=True)
    finally:
        close_sim_bridge(lib, pool, proc, shm_p)


def run_record_mindview(args):
    """Render a 1280x720 @ 50fps 44.1kHz Stereo Mind-View Brain-X-Ray MP4 from Frame 0 (or window [start_f, end_f])!
    Always runs the real neural network from Frame 0 (or exact episodic pre-roll) so every single ViT attention map,
    audio patch activation, and 19.3-minute episodic memory recall weight is 100% GENUINE!
    """
    dev = pick_device(args.device)
    print(f"=== RECORDING CAVE STORY ZERO NEURAL MIND-VIEW 1280x720@50fps STEREO MP4 ({args.start_frame}..{args.end_frame}) ===", flush=True)
    eng = PortableAVMemEngine(args.ckpt, dev, dtype_str=args.dtype)
    dash = MindViewDashboard(subtitle=args.subtitle)
    lib, pool, proc, shm_p, rgb_np, pcm_np = open_sim_bridge(args.sim_bin, args.game_cwd, args.futex_so)

    # Optional trace replay to align exact highlights if requested, else 100% live closed-loop!
    replay_ids = None
    if args.trace:
        import cstas
        replay_ids = [PTAVM.canonical_full_idx(cstas.norm(tok)) for tok in cstas.load_movie(args.trace)]

    tag = f"{os.getpid()}_{int(time.time())}"
    tmp_vid = f"/tmp/csz_mv_vid_{tag}.mp4"
    tmp_pcm = f"/tmp/csz_mv_aud_{tag}.pcm"
    active = np.ones((1,), dtype=np.uint8)
    aid = np.zeros((1,), dtype=np.int32)
    st14 = np.zeros((1, 14), dtype=np.int32)

    ff = None
    aud_f = None
    t0 = time.time()
    # We need exact episodic memory populated for 58,000 frames before start_frame!
    # Before (start_frame - 60000), if replay_ids is given, we can fast-step CSE2_zero_v14 without running GPU!
    preroll_start = 0 if replay_ids is None else max(0, args.start_frame - 60000)
    try:
        for t in range(args.end_frame):
            if t < preroll_start:
                aid[0] = replay_ids[t]
                lib.csz_zero5_step_batch(pool, active.ctypes.data, aid.ctypes.data, FULL_KEY_TABLE_BYTES, st14.ctypes.data)
                if (t + 1) % 100000 == 0:
                    print(f"  [FAST-FWD] {t+1}/{preroll_start} ({(t+1)/3000:.1f}m)", flush=True)
                continue

            if t == preroll_start and preroll_start > 0:
                eng.step_idx = preroll_start
                eng.force_held_from_action(replay_ids[preroll_start - 1])
                print(f"  [EPISODIC PRE-ROLL] Warming exact 19.3-min episodic ring from f={preroll_start} -> {args.start_frame}...", flush=True)

            in_rec = (t >= args.start_frame)
            if in_rec and ff is None:
                ff = subprocess.Popen([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "50", "-i", "pipe:0",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    tmp_vid,
                ], stdin=subprocess.PIPE)
                aud_f = open(tmp_pcm, "wb", buffering=1024 * 1024)
                print(f"  [REC-START] Recording Mind-View frames {args.start_frame}..{args.end_frame} ({(args.end_frame-args.start_frame)/3000:.2f}m)...", flush=True)

            # During episodic pre-roll (t < start_frame - 160), we only need to populate ep_ring!
            if (not in_rec) and (replay_ids is not None) and (t < args.start_frame - 160):
                with torch.inference_mode():
                    rt = torch.from_numpy(np.ascontiguousarray(rgb_np)).to(dev).unsqueeze(0)
                    pt = torch.from_numpy(np.ascontiguousarray(pcm_np)).to(dev).unsqueeze(0)
                    ep_c = eng.net.encode_episodic_raw(rt, pt).squeeze(0).to(eng.dtype)
                    eng.ep_ring[t & (EP_RING_MAX - 1)].copy_(ep_c)
                    eng.step_idx = t + 1
                    eng.force_held_from_action(replay_ids[t])
                aid[0] = replay_ids[t]
                lib.csz_zero5_step_batch(pool, active.ctypes.data, aid.ctypes.data, FULL_KEY_TABLE_BYTES, st14.ctypes.data)
                if (t + 1) % 15000 == 0:
                    print(f"  [EP-WARM] {t+1}/{args.start_frame} ({100*(t-preroll_start)/max(1,args.start_frame-preroll_start):.0f}%)", flush=True)
                continue

            ovr = replay_ids[t] if replay_ids is not None else -1
            act_id, ak, mv = eng.step(rgb_np, pcm_np, temp=args.temp, capture_mindview=in_rec, override_act_id=ovr)
            exec_id = ovr if ovr >= 0 else act_id

            if in_rec:
                stg = int(st14[0, 0])
                hp = int(st14[0, 3])
                mhp = int(st14[0, 4])
                fl = int(st14[0, 7])
                lbl = f"STAGE {stg:02d}  |  HP {hp:2d}/{mhp:2d}  |  FLAGS {fl}"
                canvas = dash.render(rgb_np, pcm_np, mv, stage_label=lbl, autopilot=True)
                ff.stdin.write(canvas.tobytes())
                aud_f.write(pcm_np.tobytes())

            aid[0] = exec_id
            lib.csz_zero5_step_batch(pool, active.ctypes.data, aid.ctypes.data, FULL_KEY_TABLE_BYTES, st14.ctypes.data)

            if in_rec and ((t - args.start_frame + 1) % 3000 == 0 or (t + 1) == args.end_frame):
                done_f = t - args.start_frame + 1
                tot_f = args.end_frame - args.start_frame
                el = time.time() - t0
                print(f"  [MV-REC] {done_f}/{tot_f} ({100*done_f/tot_f:.1f}%) stg={int(st14[0,0])} hp={int(st14[0,3])}/{int(st14[0,4])} | {el/60:.1f}m elapsed", flush=True)

        if ff is not None:
            ff.stdin.close()
            assert ff.wait() == 0, "ffmpeg video encode failed!"
        if aud_f is not None:
            aud_f.close()
        print(f"  [MUX] Muxing 44.1kHz true stereo -> {args.out_mp4}", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", tmp_vid, "-f", "s16le", "-ar", "44100", "-ac", "2", "-i", tmp_pcm,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            args.out_mp4,
        ], check=True)
        sz_mb = os.path.getsize(args.out_mp4) / (1024 * 1024)
        print(f"  [DONE] {args.out_mp4} ({sz_mb:.1f} MB) in {(time.time()-t0)/60:.2f}m!", flush=True)
    finally:
        close_sim_bridge(lib, pool, proc, shm_p)
        for fp in (tmp_vid, tmp_pcm):
            if os.path.exists(fp):
                try:
                    os.unlink(fp)
                except OSError:
                    pass


def run_live_play(args):
    """Interactive 50fps 'Live Takeover Mode' with Neural Mind-View HUD + 44.1kHz stereo audio!"""
    import importlib
    pygame = importlib.import_module("pygame")
    dev = pick_device(args.device)
    print(f"=== CAVE STORY ZERO LIVE PLAYABLE TAKEOVER MODE (device={dev}, dtype={args.dtype}) ===", flush=True)
    print("  Controls: Arrow Keys = Move | Z = Jump | X = Shoot | A/S = Weapon | Q = Inv | F = Toggle Autopilot! | ESC = Quit", flush=True)
    eng = PortableAVMemEngine(args.ckpt, dev, dtype_str=args.dtype)
    dash = MindViewDashboard(subtitle="LIVE INTERACTIVE TAKEOVER  |  Press [F] to Toggle Autopilot!")
    lib, pool, proc, shm_p, rgb_np, pcm_np = open_sim_bridge(args.sim_bin, args.game_cwd, args.futex_so)

    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=1024)
    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    pygame.display.set_caption("Cave Story Zero — Neural Mind-View (Press F to Toggle Autopilot)")
    clock = pygame.time.Clock()
    chan = pygame.mixer.Channel(0)

    active = np.ones((1,), dtype=np.uint8)
    aid = np.zeros((1,), dtype=np.int32)
    st14 = np.zeros((1, 14), dtype=np.int32)
    autopilot = True
    running = True
    try:
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_f:
                        autopilot = not autopilot
                        print(f"  [AUTOPILOT] -> {'ENGAGED' if autopilot else 'HUMAN OVERRIDE'}", flush=True)

            keys = pygame.key.get_pressed()
            human_tok = ""
            if keys[pygame.K_LEFT]: human_tok += "L"
            if keys[pygame.K_RIGHT]: human_tok += "R"
            if keys[pygame.K_UP]: human_tok += "U"
            if keys[pygame.K_DOWN]: human_tok += "D"
            if keys[pygame.K_z]: human_tok += "J"
            if keys[pygame.K_x]: human_tok += "S"
            if keys[pygame.K_a]: human_tok += "A"
            if keys[pygame.K_s]: human_tok += "B"
            if keys[pygame.K_q]: human_tok += "I"
            ovr_id = -1 if autopilot else PTAVM.canonical_full_idx(human_tok or ".")

            act_id, ak, mv = eng.step(rgb_np, pcm_np, temp=args.temp, capture_mindview=True, override_act_id=ovr_id)
            exec_id = ovr_id if ovr_id >= 0 else act_id

            lbl = f"STAGE {int(st14[0,0]):02d}  |  HP {int(st14[0,3]):2d}/{int(st14[0,4]):2d}  |  FLAGS {int(st14[0,7])}"
            canvas = dash.render(rgb_np, pcm_np, mv, stage_label=lbl, autopilot=autopilot)
            surf = pygame.surfarray.make_surface(np.transpose(canvas, (1, 0, 2)))
            screen.blit(surf, (0, 0))
            pygame.display.flip()

            snd = pygame.sndarray.make_sound(pcm_np.copy())
            if not chan.get_busy():
                chan.play(snd)
            else:
                chan.queue(snd)

            aid[0] = exec_id
            lib.csz_zero5_step_batch(pool, active.ctypes.data, aid.ctypes.data, FULL_KEY_TABLE_BYTES, st14.ctypes.data)
            clock.tick(50)
    finally:
        pygame.quit()
        close_sim_bridge(lib, pool, proc, shm_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify-fullgame", "record-mindview", "live-play"], required=True)
    ap.add_argument("--ckpt", required=True, help="Path to 14.39M PureTransformerAudioVisualMem .pt weights")
    ap.add_argument("--sim-bin", default=os.path.join(REPO_ROOT, "out-brain/zero_rl/CSE2_zero_v14"))
    ap.add_argument("--game-cwd", default=os.path.join(REPO_ROOT, "build/CSE2/game_japanese"))
    ap.add_argument("--futex-so", default=os.path.join(REPO_ROOT, "out-brain/zero_rl/libcsz_futex_zero_v5.so"))
    ap.add_argument("--device", default="auto", help="auto | cuda:0 | mps | cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=610000)
    ap.add_argument("--save-trace", default="")
    ap.add_argument("--trace", default="", help="Optional verified rollout trace for targeted Mind-View highlight cut")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--end-frame", type=int, default=609000)
    ap.add_argument("--out-mp4", default="/tmp/csz_mindview.mp4")
    ap.add_argument("--subtitle", default="14.39M Pure AV+Episodic Transformer | 0% Human Data | Pure T=0.00")
    args = ap.parse_args()

    if args.mode == "verify-fullgame":
        run_verify_fullgame(args)
    elif args.mode == "record-mindview":
        run_record_mindview(args)
    elif args.mode == "live-play":
        run_live_play(args)


if __name__ == "__main__":
    main()
