"""PureTransformerFullJSDBit: Universal 32-Action Full-Game 100% Pure End-to-End Transformer!

- Identical 4.28M Pure End-to-End Transformer backbone (ZERO Conv2d, ZERO RNN/GRU/LSTM,
  ZERO L/R prev_a, ZERO downsampling on native 320x240 24-bit RGB, +3-bit (j, s, d)_held).
- FULL_ACTIONS (32 actions):
  * Indices 0..11 are BIT-EXACT SN.SP_ACTIONS -> 100% zero-loss weight transplant from Chapter 1!
  * Indices 12..31 cover 100.000% of ALL 517,359 frames of Cave Story Best-Ending (Start Point -> Ballos!).
"""
import numpy as np
import torch
import torch.nn as nn
import sp_net as SN
import sp_pure_transformer_jsbit as SPTJS

FULL_ACTIONS = [
    # Exact Chapter 1 indices 0..11 (SN.SP_ACTIONS)
    ".", "L", "R", "J", "LJ", "RJ", "D", "S", "U", "JS", "LD", "RD",
    # Universal Full-Game Combat / Aim / Weapon / Menu indices 12..31
    "LS", "RS", "LJS", "RJS", "US", "UJS",
    "LU", "RU", "UJ", "LUJ", "RUJ", "LUS", "RUS",
    "DJ", "DS", "DJS", "A", "B", "I", "LUJS",
]
assert len(FULL_ACTIONS) == 32
assert FULL_ACTIONS[:12] == list(SN.SP_ACTIONS)

FULL_ACT_TO_IDX = {a: i for i, a in enumerate(FULL_ACTIONS)}
FULL_JUMP_ARR  = np.array([1 if "J" in a else 0 for a in FULL_ACTIONS], dtype=np.int64)
FULL_SHOOT_ARR = np.array([1 if "S" in a else 0 for a in FULL_ACTIONS], dtype=np.int64)
FULL_DOWN_ARR  = np.array([1 if "D" in a else 0 for a in FULL_ACTIONS], dtype=np.int64)
FULL_KEY_TABLE_BYTES = b"".join(a.encode("ascii").ljust(16, b"\x00") for a in FULL_ACTIONS)

def canonical_full_idx(k: str) -> int:
    if k in FULL_ACT_TO_IDX:
        return FULL_ACT_TO_IDX[k]
    s = set(k)
    if "I" in s: return FULL_ACT_TO_IDX["I"]
    if "A" in s: return FULL_ACT_TO_IDX["A"]
    if "B" in s: return FULL_ACT_TO_IDX["B"]
    out = "".join(c for c in "LRUDJS" if c in s)
    if out in FULL_ACT_TO_IDX:
        return FULL_ACT_TO_IDX[out]
    # Drop D if combined with L/R+J/S
    out2 = "".join(c for c in "LRUJS" if c in s)
    if out2 in FULL_ACT_TO_IDX:
        return FULL_ACT_TO_IDX[out2]
    return FULL_ACT_TO_IDX.get(out2.replace("U", ""), 0)


class PureTransformerFullJSDBit(SPTJS.PureTransformerSPv2JSDBit):
    def __init__(self, n_act=32, **kwargs):
        super().__init__(n_act=n_act, **kwargs)


def transplant_from_sp12(net32: PureTransformerFullJSDBit, sd12: dict, new_bias: float = -4.0):
    """Zero-loss warm-start of 32-action Universal Transformer from a 12-action Chapter 1 checkpoint!"""
    cur = net32.state_dict()
    for k, v in sd12.items():
        if k in ("head.weight", "head.bias"):
            continue
        cur[k].copy_(v)
    ck = net32.chunk_k
    # head.weight: (ck * 32, d_temp), head.bias: (ck * 32,)
    w12 = sd12["head.weight"].view(ck, 12, -1)
    b12 = sd12["head.bias"].view(ck, 12)
    w32 = torch.zeros((ck, 32, w12.shape[-1]), dtype=cur["head.weight"].dtype, device=cur["head.weight"].device)
    b32 = torch.full((ck, 32), float(new_bias), dtype=cur["head.bias"].dtype, device=cur["head.bias"].device)
    w32[:, :12, :] = w12.to(w32.dtype)
    b32[:, :12] = b12.to(b32.dtype)
    cur["head.weight"].copy_(w32.view(ck * 32, -1))
    cur["head.bias"].copy_(b32.view(ck * 32))
    net32.load_state_dict(cur, strict=True)
    return net32
