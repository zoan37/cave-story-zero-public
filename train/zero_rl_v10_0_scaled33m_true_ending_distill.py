"""CAVE STORY ZERO V10.0 — 33.64M SCALED PURE AUDIO-VISUAL + EPISODIC MEMORY TRANSFORMER
TRUE-ENDING FULL-GAME DISTILLATION (d_temp=512, 10L, 8H | 2.8x TEMPORAL CAPACITY | 2x R9700 DDP)

100% compliant with ZERO_HUMAN_DATA_CHARTER.md:
  - Trains EXCLUSIVELY on our own self-discovered 100%-zero-human-data Secret True Ending movie
    (zero human inputs, zero human playthroughs, zero hardcoded stage/item/flag/route rules).
  - Pure end-to-end Audio-Visual + Episodic Memory Transformer at inference (33.64M params):
    native 320x240 RGB24 + 44.1 kHz stereo PCM, ZERO Conv/RNN/FFT, ZERO RAM/coords/hitboxes!
  - Why V10.0 scales the temporal brain (d_temp: 384 -> 512, n_temp_layers: 6 -> 10, n_temp_heads: 6 -> 8):
      * V7.70 (11.1M trainable brain) achieved ce=0.0036 (acc=99.94%, 113/114 credits) on 590,144f
        (18.8 trainable params/frame).
      * On our 984,749f (5.47h, 1.67x longer) Secret True Ending trajectory, 11.1M params hit a
        hard capacity floor at ce=0.0085 (11.3 params/frame), exhibiting whack-a-mole eviction.
      * V10.0 scales ONLY the temporal brain to 31.16M trainable params (31.6 params/frame — 1.7x
        MORE headroom/frame than V7.70 had on 590k!) while transferring our proven 0%-human-data
        4L 2D-RoPE ViT eyes + episodic encoder directly from V7.70 R240 (exact weight match!).
  - Retains ALL proven V9.x breakthroughs:
      1. Exact per-frame causal episodic memory + full T=128 live KV context + 1,310,720f 1D-RoPE.
      2. Physical 100-160ms Human-Blink Dropout (exact blank_feat) + [TAB] Hijack-Recovery bursts,
         smoothly annealed to maintenance levels in the final third for <0.002 clean convergence.
      3. Balanced Root-Cause First-Divergence Focus (without over-concentrated sniping eviction!).
"""
import argparse
import datetime
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (
    os.path.join(ROOT, "tools"),
    os.path.join(ROOT, "brain"),
    os.path.join(ROOT, "out-brain", "zero_rl"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import cstas  # noqa: E402
import sp_pure_transformer_av_mem as PTAV  # noqa: E402
import quasar_hybrid_v2 as QHYB  # noqa: E402
import zero_rl_v7_67 as V67  # noqa: E402
import zero_rl_v7_68_fullgame_stereo_distill as V68  # noqa: E402
import zero_rl_v7_69_cleanboot_dualfocus_credits_distill as V69  # noqa: E402


class QuasarHybridExactEpModel(nn.Module):
    """Exact Per-Frame Causal Episodic Memory + Full T=128 Live KV Context!"""
    def __init__(self, base: PTAV.PureTransformerAudioVisualMem):
        super().__init__()
        self.base = base

    def forward(self, feat_bf16, pcm_i16, jh, sh, dh, ep_raw, ep_valid):
        base = self.base
        B, T, M, D_ep = ep_raw.shape
        z = base.vis_to_temp(feat_bf16)
        z = z + base.encode_audio(pcm_i16).to(z.dtype)
        z = z + base.j_held_emb(jh.clamp(0, 1)).to(z.dtype)
        z = z + base.s_held_emb(sh.clamp(0, 1)).to(z.dtype)
        z = z + base.d_held_emb(dh.clamp(0, 1)).to(z.dtype)

        ep_mem = base.project_episodic(
            ep_raw.reshape(B * T, M, D_ep), ep_valid.reshape(B * T, M)
        ).to(z.dtype)

        pos_ids = torch.arange(T, device=z.device)
        for li, blk in enumerate(base.temp_blocks):
            z, _ = blk(z, pos_ids)
            if li in base.ep_xattn_layers:
                z = base.ep_xattn[str(li)](z.reshape(B * T, 1, -1), ep_mem).reshape(B, T, -1)
        return base.head(base.temp_norm(z)).view(B, T, base.chunk_k, base.n_act)


def compute_blank_vis_feature(raw_net, dev):
    """Exact ViT visual feature of pure black 320x240 frames (for physical 100-160ms Human-Blink Dropout)."""
    z_rgb = np.zeros((8, 240, 320, 3), dtype=np.uint8)
    z_pcm = np.zeros((8, 882, 2), dtype=np.int16)
    bf, _ = QHYB.precompute_eyes_and_episodic_vram(raw_net, z_rgb, z_pcm, dev, chunk=8)
    return bf[-1:].detach().clone().view(1, 1, -1)


def find_first_divergence_frame(rollout_acts, gt_act_ids):
    """100% domain-agnostic exact prefix match: returns first frame index where rollout diverges from gt."""
    if not rollout_acts:
        return -1
    n_cmp = min(len(rollout_acts), len(gt_act_ids))
    for i in range(n_cmp):
        if PTAV.canonical_full_idx(cstas.norm(rollout_acts[i])) != int(gt_act_ids[i]):
            return i
    return n_cmp


def transfer_compatible_weights(net, ckpt_path):
    """Load exact-shape weights (all ViT eyes, episodic encoder, audio encoder) from own 0%-human-data ckpt."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    cur_sd = net.state_dict()
    matched = {}
    skipped = []
    for k, v in sd.items():
        if k in cur_sd and cur_sd[k].shape == v.shape:
            matched[k] = v
        else:
            skipped.append(k)
    net.load_state_dict(matched, strict=False)
    return len(matched), len(cur_sd), len(skipped)


def run_hybrid_epochs_v10(
    hyb_mod, raw_net, train_params, opt,
    feat_bank, ep_bank, pcm_bank, acts_g, dev, bin_ce, blank_feat,
    n_epochs=6, B=32, T=128, steps_per_ep=80,
    lr_hi=2.5e-4, lr_lo=3.0e-6,
    focus_t0=-1, focus_lt=-1,
    boot_frac=0.06, prefix_frac=0.06, tail_frac=0.10,
    focus_t0_frac=0.10, focus_lt_frac=0.08, hard_frac=0.25,
    trans_w=2.5, boot_w=8.0,
    feat_noise_std=0.006, j_flip_p=0.001,
    blink_p=0.08, blink_min=5, blink_max=8,
    hijack_p=0.05, hijack_min=4, hijack_max=12,
    ema_state=None, ema_decay=0.995,
):
    N = int(feat_bank.shape[0])
    K_CH = int(raw_net.chunk_k)
    hw = (1.0, 0.30, 0.20, 0.12, 0.10, 0.08)[:K_CH]
    if len(hw) < K_CH:
        hw = tuple(list(hw) + [0.05] * (K_CH - len(hw)))
    N_BINS = int(bin_ce.shape[0])

    j_lut_g = torch.tensor(QHYB.J_LUT, dtype=torch.long, device=dev)
    s_lut_g = torch.tensor(QHYB.S_LUT, dtype=torch.long, device=dev)
    d_lut_g = torch.tensor(QHYB.D_LUT, dtype=torch.long, device=dev)
    ep_offs_g = torch.tensor(PTAV.EPISODIC_OFFSETS, dtype=torch.long, device=dev).view(1, 1, -1)
    t_ar = torch.arange(T, device=dev).unsqueeze(0)
    k_ar = torch.arange(K_CH, device=dev).view(1, 1, K_CH)

    max_t0 = max(1, N - T)
    prefix_hi = max(256, min(max_t0, int(0.03 * N)))
    tail_lo = max(0, min(max_t0 - 1, int(0.95 * N)))

    n_boot = max(2, int(B * boot_frac))
    n_pref = max(2, int(B * prefix_frac))
    n_tail = max(2, int(B * tail_frac)) if max_t0 > tail_lo + T else 0
    use_f0 = (focus_t0 is not None and 64 < int(focus_t0) < N - 32)
    use_lt = (focus_lt is not None and 64 < int(focus_lt) < N - 32)
    n_f0 = max(2, int(B * focus_t0_frac)) if use_f0 else 0
    n_lt = max(2, int(B * focus_lt_frac)) if use_lt else 0

    if ema_state is not None and len(ema_state) == 0:
        for p in train_params:
            ema_state.append(p.detach().clone().float())

    last_ce = 0.0
    last_acc = 0.0
    for ep in range(1, n_epochs + 1):
        lr_now = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * (ep - 1) / float(max(1, n_epochs))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        raw_net.train()
        tot_ce = 0.0
        tot_acc = 0.0
        for _ in range(steps_per_ep):
            t0_b = torch.randint(0, max_t0, (B,), device=dev)
            cur = 0
            t0_b[cur:cur + n_boot] = 0
            cur += n_boot
            t0_b[cur:cur + 2] = torch.randint(0, min(16, max_t0), (2,), device=dev)
            cur += 2
            t0_b[cur:cur + n_pref] = torch.randint(0, prefix_hi, (n_pref,), device=dev)
            cur += n_pref
            if n_tail > 0 and cur + n_tail <= B:
                t0_b[cur:cur + n_tail] = torch.randint(tail_lo, max_t0, (n_tail,), device=dev)
                cur += n_tail
            if n_f0 > 0 and cur + n_f0 <= B:
                lo_f = max(0, min(max_t0 - 1, int(focus_t0) - 1024))
                hi_f = max(lo_f + 1, min(max_t0, int(focus_t0) + 128))
                t0_b[cur:cur + n_f0] = torch.randint(lo_f, hi_f, (n_f0,), device=dev)
                cur += n_f0
            if n_lt > 0 and cur + n_lt <= B:
                lo_f = max(0, min(max_t0 - 1, int(focus_lt) - 1024))
                hi_f = max(lo_f + 1, min(max_t0, int(focus_lt) + 128))
                t0_b[cur:cur + n_lt] = torch.randint(lo_f, hi_f, (n_lt,), device=dev)
                cur += n_lt
            n_hard = max(0, min(B - cur, int(B * hard_frac)))
            if n_hard > 0 and max_t0 > N_BINS:
                w_bin = bin_ce.clamp(min=1e-4).pow(1.25)
                probs = w_bin / w_bin.sum()
                chosen_bins = torch.multinomial(probs, n_hard, replacement=True)
                bin_len = max(1, max_t0 // N_BINS)
                offs = torch.randint(0, bin_len, (n_hard,), device=dev)
                t0_b[cur:cur + n_hard] = (chosen_bins * bin_len + offs).clamp(0, max_t0 - 1)
            # Remaining ~33% of batch stays uniform across all 984,749 frames (prevents eviction!)

            t_idx = (t0_b.unsqueeze(1) + t_ar).clamp(0, N - 1)
            ft = feat_bank[t_idx]
            non_boot = (t0_b >= 16)
            if feat_noise_std > 0.0:
                noise_mask = non_boot.view(B, 1, 1)
                ft_noisy = (ft.float() + torch.randn_like(ft, dtype=torch.float32) * feat_noise_std).to(ft.dtype)
                ft = torch.where(noise_mask, ft_noisy, ft)
            pt = pcm_bank[t_idx]

            yt = acts_g[(t_idx.unsqueeze(-1) + k_ar).clamp(0, N - 1)]
            p_idx = t_idx - 1
            pa = acts_g[p_idx.clamp(min=0)]
            jh = torch.where(p_idx < 0, 0, j_lut_g[pa])
            sh = torch.where(p_idx < 0, 0, s_lut_g[pa])
            dh = torch.where(p_idx < 0, 0, d_lut_g[pa])
            if j_flip_p > 0.0:
                flip_ok = non_boot.view(B, 1)
                jh = torch.where(flip_ok & (torch.rand((B, T), device=dev) < j_flip_p), 1 - jh, jh)
                sh = torch.where(flip_ok & (torch.rand((B, T), device=dev) < j_flip_p), 1 - sh, sh)
                dh = torch.where(flip_ok & (torch.rand((B, T), device=dev) < j_flip_p), 1 - dh, dh)

            # Physical Human-Blink Dropout (100-160ms = 5-8 frames blacked out; 44.1kHz stereo audio stays live!)
            if blink_p > 0.0 and T > blink_max + 12:
                do_blink = non_boot & (torch.rand((B,), device=dev) < blink_p)
                b_len = torch.randint(blink_min, blink_max + 1, (B, 1), device=dev)
                b_start = torch.randint(8, T - blink_max, (B, 1), device=dev)
                blink_mask = do_blink.unsqueeze(1) & (t_ar >= b_start) & (t_ar < (b_start + b_len))
                ft = torch.where(blink_mask.unsqueeze(-1), blank_feat.to(ft.dtype), ft)

            # [TAB] Hijack-Recovery Perturbation (4-12f stray button burst + 3x feature jitter)
            if hijack_p > 0.0 and T > hijack_max + 16:
                do_hj = non_boot & (torch.rand((B,), device=dev) < hijack_p)
                h_len = torch.randint(hijack_min, hijack_max + 1, (B, 1), device=dev)
                h_start = torch.randint(4, T - hijack_max - 8, (B, 1), device=dev)
                hj_mask = do_hj.unsqueeze(1) & (t_ar >= h_start) & (t_ar < (h_start + h_len))
                jh = torch.where(hj_mask, torch.randint(0, 2, (B, T), device=dev), jh)
                sh = torch.where(hj_mask, torch.randint(0, 2, (B, T), device=dev), sh)
                dh = torch.where(hj_mask, torch.randint(0, 2, (B, T), device=dev), dh)
                if feat_noise_std > 0.0:
                    ft_hj = (ft.float() + torch.randn_like(ft, dtype=torch.float32) * (feat_noise_std * 3.0)).to(ft.dtype)
                    ft = torch.where(hj_mask.unsqueeze(-1), ft_hj, ft)

            ep_t = t_idx.unsqueeze(-1) - ep_offs_g
            ev = ep_t >= 0
            er = ep_bank[ep_t.clamp(0, N - 1)]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = hyb_mod(ft, pt, jh, sh, dh, er, ev)
                y0 = yt[:, :, 0]
                ce0 = F.cross_entropy(lg[:, :, 0].reshape(-1, 32), y0.reshape(-1), reduction="none").view(B, T)
                w_tr = torch.ones((B, T), device=dev, dtype=torch.float32)
                if trans_w > 1.0:
                    w_tr[:, 1:] = torch.where(y0[:, 1:] != y0[:, :-1], trans_w, 1.0)
                if boot_w > 1.0:
                    is_boot = (t0_b == 0).view(B, 1)
                    w_tr[:, :4] = torch.where(is_boot, torch.full_like(w_tr[:, :4], boot_w), w_tr[:, :4])
                loss = (ce0.float() * w_tr).sum() / w_tr.sum()
                for k in range(1, K_CH):
                    loss = loss + hw[k] * F.cross_entropy(lg[:, :, k].reshape(-1, 32), yt[:, :, k].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

            with torch.no_grad():
                if ema_state is not None:
                    for ep_w, p in zip(ema_state, train_params):
                        ep_w.mul_(ema_decay).add_(p.data.float(), alpha=1.0 - ema_decay)
                seq_ce = ce0.detach().float().mean(dim=1)
                b_ids = ((t0_b.float() / float(max_t0)) * N_BINS).long().clamp(0, N_BINS - 1)
                b_sum = torch.zeros_like(bin_ce).scatter_add_(0, b_ids, seq_ce)
                b_cnt = torch.zeros_like(bin_ce).scatter_add_(0, b_ids, torch.ones_like(seq_ce))
                bin_ce.copy_(torch.where(b_cnt > 0, 0.85 * bin_ce + 0.15 * (b_sum / b_cnt.clamp(min=1.0)), bin_ce))
                tot_ce += float(loss.item())
                tot_acc += float((lg[:, :, 0].argmax(-1) == y0).float().mean().item())
        torch.cuda.synchronize(dev)
        last_ce = tot_ce / steps_per_ep
        last_acc = tot_acc / steps_per_ep
    return last_ce, last_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="zero_rl_v10_0_scaled33m_true_ending_ddp")
    ap.add_argument("--movie", required=True, help="Own zero-human-data winning movie txt path")
    ap.add_argument("--eyes-ckpt", required=True, help="Own zero-human-data checkpoint for ViT eyes/ears transfer")
    ap.add_argument("--resume-v10", default="", help="Optional full V10.0 33.64M checkpoint to resume")
    ap.add_argument("--clip-dir", required=True, help="NVMe dir for sample-locked RGB24 + 44.1kHz stereo memmap")
    ap.add_argument("--d-temp", type=int, default=512)
    ap.add_argument("--n-temp-layers", type=int, default=10)
    ap.add_argument("--n-temp-heads", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=360)
    ap.add_argument("--warmup-rounds", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--hyb-epochs", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--cold-f0-steps", type=int, default=1010000)
    ap.add_argument("--rope-max-pos", type=int, default=1310720)
    ap.add_argument("--lr-hyb-hi", type=float, default=2.5e-4)
    ap.add_argument("--lr-hyb-lo", type=float, default=2.5e-6)
    ap.add_argument("--feat-noise-std", type=float, default=0.006)
    ap.add_argument("--j-flip-p", type=float, default=0.001)
    ap.add_argument("--blink-p", type=float, default=0.08)
    ap.add_argument("--hijack-p", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--cache-dir", default="/dev/shm/csz-inductor-cache-v10-0")
    ap.add_argument("--seed", type=int, default=210001)
    args = ap.parse_args()

    V67.ROPE_MAX_POS = max(int(args.rope_max_pos), int(args.cold_f0_steps) + 4096)

    os.environ["TORCHINDUCTOR_CACHE_DIR"] = args.cache_dir
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    if world > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))

    out_dir = os.path.join(ROOT, "out-brain/runs/zero_rl", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(args.clip_dir, exist_ok=True)

    clip_prefix = os.path.join(args.clip_dir, "true_ending_v14_stereo")
    if rank == 0:
        print(
            f"=== T1 V10.0 SCALED PURE AV TRANSFORMER: d_temp={args.d_temp} L={args.n_temp_layers} H={args.n_temp_heads} "
            f"| T={args.seq_len} BLINK({args.blink_p:.2f}) HIJACK({args.hijack_p:.2f}) ROPE_MAX={V67.ROPE_MAX_POS:,} ===",
            flush=True,
        )
        rgb_npy = V68.capture_fullgame_memmap_v14(args.movie, clip_prefix)
    else:
        rgb_npy = clip_prefix + ".rgb.npy"
    if world > 1:
        dist.barrier()

    torch.manual_seed(args.seed + rank)
    raw_net = PTAV.PureTransformerAudioVisualMem(
        n_act=32,
        d_temp=args.d_temp,
        n_temp_layers=args.n_temp_layers,
        n_temp_heads=args.n_temp_heads,
    ).to(dev)
    if rank == 0:
        tot_m = sum(p.numel() for p in raw_net.parameters()) / 1e6
        tr_m = sum(p.numel() for p in QHYB.hybrid_train_params(raw_net)) / 1e6
        if args.resume_v10 and os.path.exists(args.resume_v10):
            n_m, n_tot, n_sk = transfer_compatible_weights(raw_net, args.resume_v10)
            print(f"[V10.0-INIT] Resumed V10.0 ({tot_m:.2f}M total / {tr_m:.2f}M brain): {n_m}/{n_tot} tensors from {args.resume_v10}", flush=True)
        else:
            n_m, n_tot, n_sk = transfer_compatible_weights(raw_net, args.eyes_ckpt)
            print(f"[V10.0-INIT] Built V10.0 ({tot_m:.2f}M total / {tr_m:.2f}M brain): transferred {n_m}/{n_tot} compatible eye/ear tensors from {args.eyes_ckpt}", flush=True)
    if world > 1:
        for p in raw_net.parameters():
            dist.broadcast(p.data, src=0)

    hyb_mod = torch.compile(QuasarHybridExactEpModel(raw_net), mode="default", dynamic=False)
    hyb_params = QHYB.hybrid_train_params(raw_net)
    hyb_opt = torch.optim.AdamW(hyb_params, lr=args.lr_hyb_hi, weight_decay=1e-4, fused=True)
    hyb_ema = [p.detach().clone().float() for p in hyb_params]

    acts_np = np.load(rgb_npy + ".acts.npy")
    N_tot = len(acts_np)
    bin_ce = torch.full((256,), 0.50, device=dev, dtype=torch.float32)

    runner = V67.ZeroExploreRunnerV5(raw_net, dev, B=6, rank=0) if rank == 0 else None
    if runner is not None:
        V69.install_clean_slot_reset_hook(runner)

    mm_r = np.load(rgb_npy, mmap_mode="r")
    mm_p = np.load(rgb_npy + ".pcm.npy", mmap_mode="r")
    feat_bank, ep_bank = QHYB.precompute_eyes_and_episodic_vram(raw_net, mm_r, mm_p, dev, chunk=256)
    blank_feat = compute_blank_vis_feature(raw_net, dev)
    pcm_bank = torch.from_numpy(np.array(mm_p, copy=True)).to(dev)
    acts_g = torch.from_numpy(acts_np.astype(np.int64)).to(dev)

    focus_t0 = -1
    focus_lt = -1
    best_t0_prog = -1.0
    best_t0_exact = 0
    best_lt_prog = -1.0
    metrics_p = os.path.join(out_dir, "metrics.jsonl")

    def build_ema_sd_cpu():
        ema_sd = {k: v.detach().cpu().clone() for k, v in raw_net.state_dict().items()}
        hp_ids = {id(p): ew for p, ew in zip(hyb_params, hyb_ema)}
        for k, p in raw_net.named_parameters():
            if id(p) in hp_ids:
                ema_sd[k] = hp_ids[id(p)].detach().cpu().to(p.dtype)
        return ema_sd

    try:
        for rd in range(1, args.rounds + 1):
            if rd <= args.warmup_rounds:
                rd_lr_hi = args.lr_hyb_hi * (float(rd) / float(max(1, args.warmup_rounds)))
            else:
                prog_frac = float(rd - args.warmup_rounds) / float(max(1, args.rounds - args.warmup_rounds))
                cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog_frac))
                rd_lr_hi = args.lr_hyb_lo + (args.lr_hyb_hi - args.lr_hyb_lo) * cos_mult
            rd_lr_lo = max(args.lr_hyb_lo * 0.5, rd_lr_hi * 0.40)

            # Smoothly taper blink/hijack/noise in final third so clean accuracy hits <0.002 while keeping full immunity!
            tail_taper = 0.5 if rd > int(args.rounds * 0.67) else 1.0
            rd_blink = args.blink_p * tail_taper
            rd_hj = args.hijack_p * tail_taper
            rd_fnoise = args.feat_noise_std * (0.6 if rd > int(args.rounds * 0.67) else 1.0)
            # Faster EMA early while fresh 31M weights rapidly move; sharper EMA once converged!
            rd_ema = 0.985 if rd <= 40 else args.ema_decay

            steps_hyb = max(48, 160 // max(1, world))
            t_hyb0 = time.time()
            h_ce, h_acc = run_hybrid_epochs_v10(
                hyb_mod, raw_net, hyb_params, hyb_opt,
                feat_bank, ep_bank, pcm_bank, acts_g, dev, bin_ce, blank_feat,
                n_epochs=args.hyb_epochs, B=args.batch_size, T=args.seq_len, steps_per_ep=steps_hyb,
                lr_hi=rd_lr_hi, lr_lo=rd_lr_lo,
                focus_t0=focus_t0, focus_lt=focus_lt,
                feat_noise_std=rd_fnoise, j_flip_p=args.j_flip_p,
                blink_p=rd_blink, hijack_p=rd_hj,
                ema_state=hyb_ema, ema_decay=rd_ema,
            )
            if world > 1:
                for p_h in hyb_params:
                    dist.all_reduce(p_h.data, op=dist.ReduceOp.AVG)
                for e_h in hyb_ema:
                    dist.all_reduce(e_h, op=dist.ReduceOp.AVG)
                dist.all_reduce(bin_ce, op=dist.ReduceOp.AVG)
            dt_hyb = time.time() - t_hyb0
            if rank == 0:
                print(
                    f"[V10.0 R{rd:03d}] 33.6M T={args.seq_len} {args.hyb_epochs}ep "
                    f"({args.hyb_epochs*steps_hyb*args.batch_size*args.seq_len*world:,}f) | "
                    f"ce={h_ce:.4f} acc={h_acc:.4f} lr={rd_lr_hi:.2e} b/h={rd_blink:.2f}/{rd_hj:.2f} "
                    f"f0={focus_t0} flt={focus_lt} ({dt_hyb:.2f}s!)",
                    flush=True,
                )

            if rd % args.eval_every == 0:
                if rank == 0:
                    ema_sd = build_ema_sd_cpu()
                    torch.save(ema_sd, os.path.join(out_dir, "latest_ema.pt"))
                    torch.save(ema_sd, os.path.join(out_dir, f"ema_r{rd:03d}.pt"))

                    orig_sd = {k: v.detach().cpu().clone() for k, v in raw_net.state_dict().items()}
                    raw_net.load_state_dict(ema_sd, strict=True)
                    raw_net.eval()
                    f0_cal = V69.check_clean_frame0_calibration(raw_net, dev)
                    t_ev = time.time()
                    eval_temps = [0.00, 0.08, 0.14, 0.18, 0.22, 0.25]
                    jobs = [dict(
                        prefix=[], max_steps=args.cold_f0_steps, mode="cold_f0_eval", temp=tp,
                        rand_burst_p=0.0, init_stages=[], init_arms_mask=0, init_max_life=0,
                        init_flags_pop=0, init_n_items=0,
                    ) for tp in eval_temps]
                    res = runner.run_jobs(jobs, seed=args.seed + rd * 17)
                    raw_net.load_state_dict(orig_sd, strict=True)

                    r0 = res[0]
                    t0_prog = float(r0.get("prog", 0))
                    t0_st = int(r0.get("steps", 0))
                    t0_rs = str(r0.get("reason", ""))
                    t0_stgs = r0.get("stages", [])
                    t0_fl = int(r0.get("flags_pop", 0))
                    t0_hp = int(r0.get("max_life", 0))
                    t0_div = find_first_divergence_frame(r0.get("hist_added"), acts_np)

                    if 64 < t0_div < N_tot - 64:
                        focus_t0 = t0_div
                    elif t0_rs in ("died", "stalled") and t0_st > 128:
                        focus_t0 = max(64, t0_st - 128)
                    else:
                        focus_t0 = -1

                    best_lt = max(res[1:], key=lambda x: (x.get("prog", 0), x.get("steps", 0)))
                    lt_idx = res.index(best_lt)
                    lt_prog = float(best_lt.get("prog", 0))
                    lt_st = int(best_lt.get("steps", 0))
                    lt_rs = str(best_lt.get("reason", ""))
                    lt_stgs = best_lt.get("stages", [])
                    lt_fl = int(best_lt.get("flags_pop", 0))
                    lt_hp = int(best_lt.get("max_life", 0))
                    lt_div = find_first_divergence_frame(best_lt.get("hist_added"), acts_np)

                    if lt_rs in ("died", "stalled") and lt_st > 128:
                        focus_lt = max(64, lt_st - 128)
                    elif 64 < lt_div < N_tot - 64:
                        focus_lt = lt_div
                    else:
                        focus_lt = -1

                    print(
                        f"  [V10.0 CLEAN-F0 R{rd:03d} ({time.time()-t_ev:.1f}s) | f0_cal: {f0_cal}]\n"
                        f"    T=0.00: prog={t0_prog:.0f} stgs={len(t0_stgs)} fl={t0_fl} hp={t0_hp} exact_prefix={t0_div:,}f "
                        f"({t0_rs}@{t0_st}f={t0_st/3000:.2f}m) | "
                        f"best_lowT(T={eval_temps[lt_idx]:.2f}): prog={lt_prog:.0f} stgs={len(lt_stgs)} fl={lt_fl} hp={lt_hp} "
                        f"exact_prefix={lt_div:,}f ({lt_rs}@{lt_st}f={lt_st/3000:.2f}m) | next=({focus_t0},{focus_lt})",
                        flush=True,
                    )
                    if t0_prog > best_t0_prog or t0_div > best_t0_exact:
                        if t0_prog > best_t0_prog:
                            best_t0_prog = t0_prog
                        if t0_div > best_t0_exact:
                            best_t0_exact = t0_div
                        torch.save(ema_sd, os.path.join(out_dir, "best_cold_f0.pt"))
                        if r0.get("hist_added"):
                            cstas.write_movie(
                                os.path.join(out_dir, "best_cold_f0_rollout.txt"), r0["hist_added"],
                                header=f"V10.0 33.6M T=0.00 Rd={rd} prog={t0_prog:.0f} exact={t0_div} stgs={len(t0_stgs)} fl={t0_fl} hp={t0_hp} steps={t0_st}",
                            )
                        print(f"  *** NEW BEST V10.0 T=0.00 [R{rd:03d}] prog={t0_prog:.0f} exact={t0_div:,}f stgs={len(t0_stgs)} fl={t0_fl} ({t0_st/3000:.2f}m)! ***", flush=True)

                    if lt_prog > best_lt_prog:
                        best_lt_prog = lt_prog
                        torch.save(ema_sd, os.path.join(out_dir, "best_cold_lowt.pt"))
                        if best_lt.get("hist_added"):
                            cstas.write_movie(
                                os.path.join(out_dir, "best_cold_lowt_rollout.txt"), best_lt["hist_added"],
                                header=f"V10.0 33.6M T={eval_temps[lt_idx]:.2f} Rd={rd} prog={lt_prog:.0f} exact={lt_div} stgs={len(lt_stgs)} fl={lt_fl} hp={lt_hp} steps={lt_st}",
                            )
                        print(f"  *** NEW BEST V10.0 LOW-T [R{rd:03d}] prog={lt_prog:.0f} exact={lt_div:,}f stgs={len(lt_stgs)} fl={lt_fl} ({lt_st/3000:.2f}m)! ***", flush=True)

                    for idx_r, rr in enumerate(res):
                        if (len(rr.get("stages", [])) >= 75 or int(rr.get("steps", 0)) >= int(0.95 * N_tot)) and rr.get("hist_added"):
                            tp_r = eval_temps[idx_r]
                            arc_p = os.path.join(
                                out_dir,
                                f"endgame_r{rd:03d}_T{int(round(tp_r*100)):02d}_stgs{len(rr['stages'])}_fl{rr.get('flags_pop',0)}_{rr.get('steps',0)}f.txt",
                            )
                            cstas.write_movie(
                                arc_p, rr["hist_added"],
                                header=f"V10.0 ENDGAME Rd={rd} T={tp_r:.2f} prog={rr.get('prog',0):.0f} stgs={len(rr['stages'])} fl={rr.get('flags_pop',0)} hp={rr.get('max_life',0)} steps={rr.get('steps',0)}",
                            )
                            print(f"  *** ARCHIVED V10.0 ENDGAME ROLLOUT -> {arc_p} ***", flush=True)

                    with open(metrics_p, "a") as mf:
                        mf.write(json.dumps(dict(
                            rd=rd, ce=round(h_ce, 5), acc=round(h_acc, 5), lr=rd_lr_hi,
                            f0_cal=f0_cal,
                            t0_prog=t0_prog, t0_exact=t0_div, t0_stgs=len(t0_stgs), t0_fl=t0_fl, t0_st=t0_st, t0_rs=t0_rs,
                            lt_prog=lt_prog, lt_exact=lt_div, lt_stgs=len(lt_stgs), lt_fl=lt_fl, lt_st=lt_st, lt_rs=lt_rs,
                            lt_temp=eval_temps[lt_idx], focus_t0=focus_t0, focus_lt=focus_lt,
                            ts=time.time(),
                        )) + "\n")

                if world > 1:
                    f_t = torch.tensor([focus_t0, focus_lt], device=dev, dtype=torch.long)
                    dist.broadcast(f_t, src=0)
                    focus_t0 = int(f_t[0].item())
                    focus_lt = int(f_t[1].item())
                    dist.barrier()

        if rank == 0:
            print(f"=== T1 V10.0 DONE ({args.rounds} rounds)! Best T=0.00 prog={best_t0_prog:.0f} exact={best_t0_exact:,}f | Best lowT prog={best_lt_prog:.0f} ===", flush=True)
    finally:
        if runner is not None:
            runner.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
