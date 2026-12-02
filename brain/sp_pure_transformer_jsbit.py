"""PureTransformerSPv2 + 3-Bit Rising-Edge Human Thumb Proprioception (j_held, s_held, d_held).

Still 100% Pure End-to-End Transformer (4.27M params — literally +1,536 floats = 0.0015M!):
  - ZERO Conv2d, ZERO RNN/GRU/LSTM, ZERO L/R prev_a (ZERO causal-confusion directional copy shortcut!).
  - Adds ONLY 3 binary thumb bits for Cave Story rising-edge buttons:
      * j_held in {0, 1}: Jump rising-edge (breaks wall/water jump deadlocks!)
      * s_held in {0, 1}: Shoot rising-edge (unlocks rapid-fire Polar Star vs Crumbled Blocks & Eye Door Enemy!)
      * d_held in {0, 1}: Down/Interact rising-edge (crisp door/chest/LifeCap triggers!)
  - s_held_emb & d_held_emb are zero-initialized so step-0 warm-start from PureTransformerSPv2JBit is 100% lossless!
"""
import os, sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sp_pure_transformer_jbit import PureTransformerSPv2JBit  # noqa: E402


class PureTransformerSPv2JSDBit(PureTransformerSPv2JBit):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.s_held_emb = nn.Embedding(2, self.d_temp)
        self.d_held_emb = nn.Embedding(2, self.d_temp)
        nn.init.zeros_(self.s_held_emb.weight)
        nn.init.zeros_(self.d_held_emb.weight)

    def forward(self, x, j_held=None, s_held=None, d_held=None, h=None):
        B, T = x.shape[:2]
        z = self.encode_frames(x.reshape(B * T, *x.shape[2:])).view(B, T, self.d_temp)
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

    def load_from_jbit(self, ckpt_path, device="cpu"):
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        if isinstance(sd, dict) and "model" in sd: sd = sd["model"]
        elif isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert set(missing) <= {"s_held_emb.weight", "d_held_emb.weight"} and not unexpected, (missing, unexpected)
        nn.init.zeros_(self.s_held_emb.weight)
        nn.init.zeros_(self.d_held_emb.weight)
