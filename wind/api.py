"""Hand-off interface for the RL planner: wind field and embedding from a height map.

    from wind.api import WindModel
    wm = WindModel('dev_b16_d4_s0')                     # a trained model in wind/data/models/
    w = wm.predict(surface, terrain, rot=0)             # (4, 128, 128, 3): u, v, w / U_ref at 15/30/45/60 m, tile frame
    e = wm.embed(surface, terrain, rot=0)               # (2048..12288,) vector for the RL (bottleneck pooled to 4 x 4)

`rot` = the wind direction as in the CFD runs: rot k means the wind blows along rot2(+x, -k) in the tile frame
(0: from -x, i.e. "from the west" if +y is north; 1: from +y; 2: from +x; 3: from -y). Multiply by the actual
reference speed at 60 m to get m/s (Reynolds independence). Points inside buildings are NaN.
Internally the map is turned into the canonical frame (wind along +x), predicted, and turned back, with the same
rotation code as the dataset (verified exact).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import ROT, make_pair  # noqa: E402
from model import UNet  # noqa: E402


class WindModel:
    def __init__(self, tag, device='cpu'):
        metrics = HERE / 'data/models' / tag / 'metrics.json'
        if metrics.exists():
            cfg = json.loads(metrics.read_text())['config']
        else:                                            # released weights come alone; their name holds the size
            base, depth = re.search(r'_b(\d+)_d(\d+)', tag).groups()
            cfg = dict(base=int(base), depth=int(depth), no_skips='noskip' in tag)
        self.model = UNet(base=cfg['base'], depth=cfg['depth'], skips=not cfg['no_skips'])
        self.model.load_state_dict(torch.load(HERE / 'data/models' / tag / 'model.pt', map_location=device))
        self.model.eval().to(device)
        self.device = device

    def _input(self, surface, terrain, rot):
        dummy = np.zeros((4, 128, 128, 3), np.float32)
        x, _, _ = make_pair(surface, terrain, dummy, rot)          # canonical frame
        return torch.from_numpy(x[None]).to(self.device), x

    @torch.no_grad()
    def predict(self, surface, terrain, rot=0):
        xt, x = self._input(surface, terrain, rot)
        p = self.model(xt)[0].cpu().numpy().reshape(4, 3, 128, 128)
        p = np.moveaxis(p, 1, -1)                                    # (4, 128, 128, 3) canonical
        # back to the tile frame: inverse spatial rotation and vectors turned by -rot
        inv = (-rot) % 4
        sy, sx = ROT[inv]
        p = p[:, sy, sx, :]
        cs, sn = [(1, 0), (0, 1), (-1, 0), (0, -1)][inv]
        u, v = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0], p[..., 1] = cs * u - sn * v, sn * u + cs * v
        planes = np.array([15.0, 30.0, 45.0, 60.0])
        inside = surface[None] >= planes[:, None, None]
        p[inside] = np.nan
        return p

    @torch.no_grad()
    def embed(self, surface, terrain, rot=0):
        xt, _ = self._input(surface, terrain, rot)
        return self.model.embed(xt)[0].cpu().numpy()
