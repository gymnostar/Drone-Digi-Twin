"""Assets for the steps 1-4-5 deck: one real tile per kind, cropped from the 8 Dec overview
(../2026-12-08/tiles.png, made by ../2026-12-08/make_assets.py), and the Excalifont font as TTF.

    windtiles/.venv/bin/python windtiles/slides/2026-12-08-steps-1-4-5/make_assets.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
im = np.asarray(Image.open(HERE.parent / '2026-12-08/tiles.png').convert('RGB')).astype(int)
dark = (im.sum(-1) < 150)


def runs(profile, min_len):
    """Start/end of the panels along one axis: long stretches between the black frame lines."""
    lines = np.where(profile > 0.6 * profile.max())[0]
    edges = [(a, b) for a, b in zip(lines[:-1], lines[1:]) if b - a > min_len]
    return edges


cols = runs(dark.sum(0), 200)
rows = runs(dark.sum(1), 200)
kinds = ['blocks', 'grid', 'downtown', 'canyon', 'courtyard', 'hilly']
assert len(rows) == 6 and len(cols) == 4, (rows, cols)
pick = {'blocks': 1, 'grid': 2, 'downtown': 0, 'canyon': 1, 'courtyard': 1, 'hilly': 2}
for k, (y0, y1) in zip(kinds, rows):
    x0, x1 = cols[pick[k]]
    Image.fromarray(im[y0 + 3:y1 - 2, x0 + 3:x1 - 2].astype(np.uint8)).save(HERE / f'tile_{k}.png')
print('tiles', rows, cols)
