# Cave Story Zero

Pure end-to-end **Audio-Visual + Episodic Memory Transformers** that beat **Cave Story** live from **Cold Frame 0** — from raw native `320×240` RGB pixels and raw `44.1 kHz` stereo audio — with **0% human gameplay data**, **0% hardcoded rules**, zero convolutions, zero RNNs, zero FFTs, and zero RAM reads at inference.

- **Project Page & Interactive Mind-View:** [zoan.space/cave-story-zero](https://zoan.space/cave-story-zero/)
- **v1.1 Weights — Secret True Ending & 4-Phase Ballos (`33.64M`, `129 MB` `.pt`):** See [GitHub Releases (`v1.1`)](https://github.com/zoan37/cave-story-zero-public/releases/tag/v1.1) (`SHA256`: `a419f86b99f07cb608ec3999b23e6740d9502920a5236dacfb73f48c919d27f8`)
- **v1.0 Weights — Normal Ending (`14.39M`, `55 MB` `.pt`):** See [GitHub Releases (`v1.0`)](https://github.com/zoan37/cave-story-zero-public/releases/tag/v1.0) (`SHA256`: `8a0f0a85f77803e58ae8a1586db12e70edc4117bd6f92f9b6925947896d2cd25`)
- **v1.0 Full 3h 23m Live Playthrough (YouTube, 720p50 Mind-View + Stereo Audio):** [youtube.com/watch?v=_G-1tRtkOj4](https://www.youtube.com/watch?v=_G-1tRtkOj4)

---

## Release Comparison (`v1.0` → `v1.1`)

| Metric | **`v1.0`** (`T1 V7.70 R240`) | **`v1.1`** (`T1 V10.0 R360`) |
|---|---|---|
| **Ending Cleared (Cold Frame 0)** | Normal Ending (Undead Core → Credits) | **Secret True Ending** (Sacred Grounds B1–B3, Heavy Press, **4-Phase Ballos**, Balrog Rescue, Best Ending Credits) |
| **Final Consecutive Sweep Streak** | `90 / 90` (`100.0%`, `R072–R240`; `113/114` total) | **`48 / 48` (`100.0%`, `R220–R360`; `53` total clears)** |
| **Pure `T = 0.00` Greedy Clears** | `19 / 19` (`100.0%`) | **`9 / 9` (`100.0%`, `R180` + `R220..R360`)** |
| **Parameters / Checkpoint Size** | `14,389,828` (`55.0 MB` `.pt`) | **`33,644,100` (`129.0 MB` `.pt`)** |
| **Temporal Brain** | `6L · d=384 · 6H` (`8.85M`) | **`10L · d=512 · 8H` (`26.23M`)** |
| **1D-RoPE Horizon** | `786,432` frames (`4.37 h`) | **`1,310,720` frames (`7.28 h`)** |
| **Full Playthrough Length / Stages** | `590,144f` (`3h 16m`) · `85` stages | **`984,749f` (`5h 28m`, `1,010,000f` rollout) · `92` stages / `213` flags** |
| **Final Convergence (Train)** | `ce = 0.0036`, `acc = 99.94%` | **`ce = 0.0028`, `acc = 99.96%`** (with Blink + Hijack active!) |
| **`140 ms` Pure-Black Blink Acc** | `89.29%` (`ce = 0.8072`) | **`97.02–100.00%` (`ce = 0.0018–0.0162` — 50× lower loss!)** |
| **`200 ms` Button-Hijack Acc** | `60.42%` (`ce = 3.8592`) | **`98.33–100.00%` (`ce = 0.0004–0.0162` — 238× lower loss!)** |
| **Human Gameplay / TAS / Hardcoded Rules** | **`0`** | **`0`** |

---

## `v1.1` Stress Test: `140 ms` Pure-Black Human Blink & `200 ms` Button Hijack

Measured head-to-head across `48` pre-fork windows (`0–355k`), `48` True Ending windows (`370k–984k`), and `32` Blood Stained Sanctuary & 4-Phase Ballos windows (`940k–984k`, exact output in [`eval/blink_hijack_ab_benchmark_r360.txt`](eval/blink_hijack_ab_benchmark_r360.txt)):

| Model & Segment | Clean | `140 ms` Pure-Black Blink → Recovery | `200 ms` Button Hijack → Recovery |
|---|---:|---:|---:|
| **`v1.0` `V7.70 R240`** (Pre-fork `0–355k`) | `100.00%` | `89.29%` (`ce=0.8072`) → `95.70%` | `60.42%` (`ce=3.8592`) → `92.45%` |
| **`v1.1` `V10.0 R360`** (Pre-fork `0–355k`) | **`100.00%`** | **`100.00%`** (`ce=0.0162`) → `99.87%` | **`99.38%`** (`ce=0.0162`) → `99.48%` |
| **`v1.1` `V10.0 R360`** (True Ending `370k–984k`) | **`100.00%`** | `97.02%` (`ce=0.0655`) → **`100.00%`** | `98.33%` (`ce=0.0515`) → `99.48%` |
| **`v1.1` `V10.0 R360`** (**Sanctuary & Ballos `940k–984k`**) | **`100.00%`** | **`100.00%`** (`ce=0.0018`) → **`100.00%`** | **`100.00%`** (`ce=0.0004`) → **`100.00%`** |

---

## Architecture (`v1.1` `33.64M` / `v1.0` `14.39M` Pure Transformer)

Zero `Conv2d`, zero `Conv1d`, zero `RNN`/`GRU`/`LSTM`, zero `FFT`/`MFCC`, and zero RAM/coordinate reads at inference:

| Module | `v1.1` Params (`33.64M`) | Share | Design |
|---|---:|---:|---|
| **Eyes** (`brain/sp_pure_transformer_av32.py`) | `2.624M` | `7.8%` | 4L 2D-RoPE SwiGLU ViT on `320×240` RGB24 + 3 lag diffs `[0, -1, -3, -8]` (`300` `16×16` patches, `d = 192`) |
| **Ears** (`brain/sp_pure_transformer_av32.py`) | `0.740M` | `2.2%` | 2L 1D-RoPE QK-Norm SwiGLU Audio Transformer on raw `44.1 kHz` stereo PCM (`14` patches = `882×2` int16, `d = 128`) |
| **Episodic Memory** (`brain/sp_pure_transformer_av_mem.py`) | `3.952M` | `11.7%` | `24` log-spaced past A/V keyframes (`1.92s → 19.3 min` ago), gated QK-Norm cross-attention at layers `1, 3, 5` |
| **Temporal Brain** (`brain/sp_pure_transformer_av_mem.py`) | `26.226M` | `78.0%` | **10L** Causal 1D-RoPE QK-Norm SwiGLU Transformer (`d = 512`, `8` heads, `T = 128` = `2.56s` live KV-cache, `1.31M` RoPE; `v1.0` was `6L · d=384 · 6H`) |
| **Action Head & Held Keys** | `0.102M` | `0.3%` | `ACT(k = 6)` × `32` canonical 50 Hz actions |

---

## Repository Layout

- `brain/sp_pure_transformer_av_mem.py` (+ base modules in `brain/`) — Pure AV + Episodic Memory Transformer supporting both `v1.0` (`14.39M`) and `v1.1` (`33.64M`).
- `brain/csz_neural_mindview.py` — Standalone vanilla PyTorch inference engine (auto-detects both `v1.0` & `v1.1` checkpoints!), full-game verifier, and `1280×720 @ 50 fps` Neural Mind-View renderer (`verify-fullgame`, `record-mindview`, `live-play`).
- `train/zero_rl_v10_0_scaled33m_true_ending_distill.py` — Exact `v1.1` (`T1 V10.0`) training script (scaled `33.64M` brain, `1.31M` RoPE, physical `100–160 ms` Human-Blink Dropout + button-hijack bursts).
- `train/zero_rl_v7_70_exact_ep_t128_credits_distill.py` — Exact `v1.0` (`T1 V7.70`) training script.
- `eval/v10_0_metrics.jsonl`, `eval/endgame_r360_T00_stgs92_fl213_1010000f.txt`, `eval/blink_hijack_ab_benchmark_r360.txt`, `eval/SHA256SUMS_v1.1.txt` — Verified `v1.1` metrics, full 92-stage Ballos Best Ending trace, Blink/Hijack benchmark, and SHA-256 checksums.
- `eval/v770_metrics.jsonl`, `eval/endgame_r240_T00_stgs85_fl193_640000f.txt`, `eval/SHA256SUMS.txt` — Verified `v1.0` artifacts.
- `ZERO_HUMAN_DATA_CHARTER.md` — Project charter and constraints.

---

## Quick Verification (Model Load & Forward Pass)

Download `v10_0_r360_final_converged_33m_ballos_true_ending_48of48_ce0028_acc9996.pt` from [Releases (`v1.1`)](https://github.com/zoan37/cave-story-zero-public/releases/tag/v1.1), verify its SHA-256 against `eval/SHA256SUMS_v1.1.txt`, and run a standalone inference step in pure vanilla PyTorch:

```python
import numpy as np, torch, sys
sys.path.insert(0, "brain")
from csz_neural_mindview import PortableAVMemEngine, pick_device

eng = PortableAVMemEngine(
    "v10_0_r360_final_converged_33m_ballos_true_ending_48of48_ce0028_acc9996.pt",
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

- **Zero Cave Story assets or binaries:** This repository contains **zero** Cave Story game data, sprites, music, scripts, or engine source code. Cave Story (Doukutsu Monogatari) is created and owned by Daisuke "Pixel" Amaya (Studio Pixel).
- **Inference vs. Exploration:** At **inference**, both `v1.0` and `v1.1` receive strictly raw `320×240` RGB frames, raw `44.1 kHz` stereo PCM, and 3 held-key bits (zero RAM/coords/hitboxes). During **training discovery**, our autonomous Go-Explore archive used generic engine progress signals (rooms visited, flags, HP/weapons, boss damage) with 0% human inputs.
- **v1.1 Scope & v2.0 Direction:** `v1.1` masters Cave Story's Secret True Ending (`48 / 48 = 100%` Cold Frame 0 sweeps) and absorbs `140 ms` pure-black visual blinks and `200 ms` button hijacks cleanly, though it is still distilled on a single autonomous winning route. Active **`v2.0` (OrganicZero)** work focuses on on-policy live RL self-play and drop-anywhere generalization across randomized rooms and boss fights.

## License

Code in this repository is licensed under the [MIT License](LICENSE).
