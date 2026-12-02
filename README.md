# Cave Story Zero

A **14.39M-parameter (55 MB) pure end-to-end Audio-Visual + Episodic Memory Transformer** that plays Cave Story live from **Cold Frame 0** through **85 unique stages**, defeats the **Undead Core**, escapes the collapsing Balcony, and reaches **Official Rolling Credits & `"洞窟物語 おわり / Thank you!"`** — with **0% human gameplay data**.

- **Project Page & Interactive Mind-View:** [zoan.space/cave-story-zero](https://zoan.space/cave-story-zero/)
- **Full 3h 23m Live Playthrough (YouTube, 720p50 Mind-View + Stereo Audio):** [youtube.com/watch?v=_G-1tRtkOj4](https://www.youtube.com/watch?v=_G-1tRtkOj4)
- **v1.0 Weights (`55 MB` `.pt`):** See [GitHub Releases (`v1.0`)](https://github.com/zoan37/cave-story-zero-public/releases/tag/v1.0) (`SHA256`: `8a0f0a85f77803e58ae8a1586db12e70edc4117bd6f92f9b6925947896d2cd25`)

---

## Headline Results (`T1 V7.70 R240`)

| Metric | Value |
|---|---|
| **Official Rolling Credits (`T = 0.00..0.25`, `R024–R240`)** | **`113 / 114` (`99.1%`)** |
| **Final Consecutive Sweeps (`R072–R240`)** | **`90 / 90` (`100.0%`)** |
| **Pure `T = 0.00` Deterministic Greedy (`R024–R240`)** | **`19 / 19` (`100.0%`)** |
| **Vanilla PyTorch Parity (ZERO Triton / FP8 / custom kernels)** | **`590,145` consecutive bit-exact playable frames (`109.7 fps`)** |
| **Parameters / Checkpoint Size** | **`14,389,828` (`55.0 MB` `.pt`)** |
| **Human Gameplay / TAS / Walkthrough Frames Used** | **`0`** |

---

## Architecture (`14.39M` Pure Transformer)

Zero `Conv2d`, zero `Conv1d`, zero `RNN`/`GRU`/`LSTM`, zero `FFT`/`MFCC`, and zero RAM/coordinate reads at inference:

| Module | Parameters | Share | Design |
|---|---:|---:|---|
| **Eyes** (`brain/sp_pure_transformer_av32.py`) | `2.436M` | `16.9%` | 4L 2D-RoPE SwiGLU ViT on `320×240` RGB24 + 3 lag diffs `[0, -1, -3, -8]` (`300` `16×16` patches, `d = 192`) |
| **Ears** (`brain/sp_pure_transformer_av32.py`) | `0.593M` | `4.1%` | 2L 1D-RoPE QK-Norm SwiGLU Audio Transformer on raw `44.1 kHz` stereo PCM (`14` patches = `882×2` int16, `d = 128`) |
| **Episodic Memory** (`brain/sp_pure_transformer_av_mem.py`) | `2.432M` | `16.9%` | `24` log-spaced past A/V keyframes (`1.92s → 19.3 min` ago), gated QK-Norm cross-attention at layers `1, 3, 5` |
| **Temporal Brain** (`brain/sp_pure_transformer_av_mem.py`) | `8.853M` | `61.5%` | 6L Causal 1D-RoPE QK-Norm SwiGLU Transformer (`d = 384`, `6` heads, `T = 128` = `2.56s` live KV-cache) |
| **Action Head & Held Keys** | `0.076M` | `0.5%` | `ACT(k = 6)` × `32` canonical 50 Hz actions |

---

## Measured Vanilla-PyTorch Portability

`brain/csz_neural_mindview.py` uses **100% standard PyTorch** (zero custom GPU kernels) and runs on NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, and CPU:

| Hardware (Pure Vanilla PyTorch) | Speed | vs 50 Hz Real-Time |
|---|---:|---:|
| AMD R9700 eGPU (`fp32`) | `115.2 fps` | `2.30×` |
| AMD R9700 eGPU (`bf16`, full `610,000f` Credits run) | `109.7 fps` | `2.19×` |
| AMD 8060S Integrated iGPU (`bf16`) | `108.8 fps` | `2.18×` |
| Pure CPU (`fp32`, no GPU) | `40.5 fps` | `0.81×` |

---

## Repository Layout

- `brain/sp_pure_transformer_av_mem.py` (+ base modules in `brain/`) — `14.39M` pure AV + Episodic Memory Transformer definition.
- `brain/csz_neural_mindview.py` — Standalone vanilla PyTorch inference engine, full-game verifier, and `1280×720 @ 50 fps` Neural Mind-View renderer (`verify-fullgame`, `record-mindview`, `live-play`).
- `train/zero_rl_v7_70_exact_ep_t128_credits_distill.py` — Exact `T1 V7.70` distillation script (exact per-frame causal episodic memory + `T = 128` context + Frame-0 boot calibration).
- `eval/v770_metrics.jsonl` — Full 240-round training and clean-F0 sweep log.
- `eval/endgame_r240_T00_stgs85_fl193_640000f.txt` — Verified `T1 V7.70 R240` Pure `T = 0.00` full-game action trace (`85` unique stages → Official Rolling Credits).
- `eval/portable_vanilla_pytorch_r240_bf16_T0_fullgame_trace.txt` & `eval/portable_verify_r240_bf16_T0.log` — Standalone vanilla-PyTorch verification proof (`590,145` bit-exact playable frames).
- `eval/SHA256SUMS.txt` — Cryptographic checksums for the `v1.0` release weights and traces.
- `ZERO_HUMAN_DATA_CHARTER.md` — Project charter and constraints.

---

## Quick Verification (Model Load & Forward Pass)

Download `v770_r240_final_converged_pure_T0_credits_85stgs_ce0036_acc9994.pt` from [Releases (`v1.0`)](https://github.com/zoan37/cave-story-zero-public/releases/tag/v1.0), verify its SHA-256 against `eval/SHA256SUMS.txt`, and run a standalone inference step in pure PyTorch:

```python
import numpy as np, torch, sys
sys.path.insert(0, "brain")
from csz_neural_mindview import PortableAVMemEngine, pick_device

eng = PortableAVMemEngine(
    "v770_r240_final_converged_pure_T0_credits_85stgs_ce0036_acc9994.pt",
    device=pick_device("auto"),
    dtype_str="bf16",
)
rgb = np.zeros((240, 320, 3), dtype=np.uint8)
pcm = np.zeros((882, 2), dtype=np.int16)
act_id, action_str, mindview = eng.step(rgb, pcm, temp=0.0, capture_mindview=True)
print(f"Predicted action: {action_str!r} | entropy={mindview['entropy']:.3f}")
```

---

## Honesty, Scope & Copyright

- **Zero Cave Story assets or binaries:** This repository contains **zero** Cave Story game data, sprites, music, scripts, or engine source code. Cave Story (Doukutsu Monogatari) is created and owned by Daisuke "Pixel" Amaya (Studio Pixel). To run live rollouts against the game, supply your own legally obtained freeware Cave Story `data/` with a compatible headless/IPC runner (e.g., clean-room [`doukutsu-rs`](https://github.com/doukutsu-rs/doukutsu-rs)).
- **Inference vs. Exploration:** At **inference**, the `14.39M` Transformer receives strictly raw `320×240` RGB frames, raw `44.1 kHz` stereo PCM, and 3 held-key bits (zero RAM/coords/hitboxes). During **training discovery**, our autonomous Go-Explore archive used generic engine progress signals (rooms visited, flags, HP/weapons, boss damage) to explore the island with 0% human inputs.
- **v1.0 Scope & v2 Roadmap:** v1.0 masters Cave Story's Normal Ending (`99.1%` Official Credits, survives `20 ms` single-frame visual glitches cleanly, drifts on `100–160 ms` human blinks). Planned v2 work targets the **Secret True Ending (Ballos)**, **Hijack-Recovery DAgger**, and **Human-Blink Dropout Augmentation**.

## License

Code in this repository is licensed under the [MIT License](LICENSE).
