"""Brain v3: Real-time Whole-Game Student (Impala-ResNet + CoordConv + 2-layer GRU).

Designed for the full 517,358-frame Best Ending (87 stages, up to 30 revisits
per room):
  - Compact Impala-ResNet (32 -> 64 -> 96) with CoordConv and exact 15x20 tile grid
  - 2-layer GRU (default hid=512): layer 1 tracks fast physics/jumps/doors,
    layer 2 tracks long-horizon story state across room revisits
  - Training-only auxiliary heads: stage (100), story chapter (128 bins),
    continuous progress (1), script/dialog active (2), and arms count (16).
    None of the auxiliary heads run at inference time: 100% pixels-to-buttons,
    ~1.1 ms/frame on GPU and ~4 ms/frame on CPU.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import actions as A  # noqa: E402

NA = sum(A.SIZES)  # 16


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class ImpalaStage(nn.Module):
    def __init__(self, cin, cout, blocks=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=2, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(cout) for _ in range(blocks)])

    def forward(self, x):
        return self.blocks(self.conv(x))


class StudentV3(nn.Module):
    def __init__(self, ch=(32, 64, 96), hid=512, blocks=1, gru_layers=2,
                 gray=False, down=1, img=(120, 160), n_stages=100, n_chapters=128):
        super().__init__()
        self.heads = list(A.SIZES)
        self.gray = gray
        self.down = down
        self.hid = hid
        self.gru_layers = gru_layers
        self.n_chapters = n_chapters
        H, W = img[0] // down, img[1] // down
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H),
            torch.linspace(-1.0, 1.0, W),
            indexing="ij",
        )
        self.register_buffer("coords", torch.stack([xx, yy], 0)[None])
        cin = (1 if gray else 3) * 2 + 2
        self.s1 = ImpalaStage(cin, ch[0], blocks=blocks)
        self.s2 = ImpalaStage(ch[0], ch[1], blocks=blocks)
        self.s3 = ImpalaStage(ch[1], ch[2], blocks=blocks)
        self.post = nn.Sequential(nn.GroupNorm(8, ch[2]), nn.ReLU(inplace=True))
        self.reduce = nn.Conv2d(ch[2], 16, 1)
        n_flat = 16 * (H // 8) * (W // 8) + ch[2] * 2
        self.proj = nn.Sequential(
            nn.Linear(n_flat, hid),
            nn.LayerNorm(hid),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(hid + NA, hid, num_layers=gru_layers, batch_first=False)
        self.head = nn.Linear(hid, NA)
        # Training-only auxiliary privileged heads
        self.aux_stage = nn.Linear(hid, n_stages)
        self.aux_chap = nn.Linear(hid, n_chapters)
        self.aux_prog = nn.Linear(hid, 1)
        self.aux_ts = nn.Linear(hid, 2)
        self.aux_arms = nn.Linear(hid, 16)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def encode(self, x):
        if self.down > 1:
            x = torch.nn.functional.avg_pool2d(x, self.down)
        B = x.shape[0]
        c = self.coords.expand(B, -1, -1, -1)
        h = self.post(self.s3(self.s2(self.s1(torch.cat([x, c], 1)))))
        flat = self.reduce(h).flatten(1)
        gap = h.mean((2, 3))
        gmp = h.amax((2, 3))
        return self.proj(torch.cat([flat, gap, gmp], 1))

    def forward(self, x, a, h=None, aux=False):
        if x.dim() == 5:
            B, T = x.shape[:2]
            z = self.encode(x.reshape(B * T, *x.shape[2:])).reshape(B, T, -1)
            z, h = self.gru(torch.cat([z, a], 2).transpose(0, 1), h)
            z = z.transpose(0, 1)
            logits = self.head(z)
            if aux:
                return logits, h, (
                    self.aux_stage(z),
                    self.aux_chap(z),
                    self.aux_prog(z).squeeze(-1),
                    self.aux_ts(z),
                    self.aux_arms(z),
                )
            return logits, h
        z, h = self.gru(torch.cat([self.encode(x), a], 1).unsqueeze(0), h)
        return self.head(z[0]), h
