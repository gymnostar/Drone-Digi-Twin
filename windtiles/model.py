"""Step 4: the map → wind network (U-Net) and its embedding for the RL planner.

UNet(base, depth, skips): `base` channels at full resolution, doubled at each of `depth` downsamplings
(128 → 8 px at depth 4). With skips=False it is a plain encoder-decoder: everything must pass through the bottleneck.
That variant exists to answer an open question (DECISIONS.md #15): the RL is meant to read the network's inner layer,
but in a U-Net the skip connections carry detail AROUND the bottleneck, so the bottleneck may be an incomplete summary.

embed(x) returns the RL-facing vector: the bottleneck feature map average-pooled to 4 x 4 and flattened
(channels * 16 numbers, e.g. 128 * 16 = 2048 for base 8, depth 4).
"""
import torch
from torch import nn
import torch.nn.functional as F


def block(cin, cout):
    g = max(1, min(8, cout // 4))
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(g, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(g, cout), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin=2, cout=12, base=16, depth=4, skips=True):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.skips = skips
        self.down = nn.ModuleList([block(cin, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([block(ch[i + 1] + (ch[i] if skips else 0), ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], cout, 1)

    def encode(self, x):
        feats = [self.down[0](x)]
        for d in self.down[1:]:
            feats.append(d(F.max_pool2d(feats[-1], 2)))
        return feats

    def forward(self, x):
        feats = self.encode(x)
        h = feats[-1]
        for i, u in enumerate(self.up):
            h = F.interpolate(h, scale_factor=2, mode='bilinear', align_corners=False)
            if self.skips:
                h = torch.cat([h, feats[-2 - i]], 1)
            h = u(h)
        return self.head(h)

    @torch.no_grad()
    def embed(self, x):
        return F.adaptive_avg_pool2d(self.encode(x)[-1], 4).flatten(1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == '__main__':
    for b in (8, 16, 32, 48):
        for s in (True, False):
            m = UNet(base=b, skips=s)
            y = m(torch.zeros(2, 2, 128, 128))
            print(f'base {b:2d} skips {s!s:5}: {n_params(m) / 1e6:5.2f} M params, out {tuple(y.shape)}, embed {tuple(m.embed(torch.zeros(1, 2, 128, 128)).shape)}')
