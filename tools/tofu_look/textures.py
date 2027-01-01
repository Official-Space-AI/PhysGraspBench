"""Makes the textures of runner/tofu_look.py: src/spaceai_benchmark/data/tofu_look/textures.npz.

    python tools/tofu_look/textures.py FOLDER_WITH_SOURCES OUT_FOLDER

The plate comes from the wood photo american_walnut_veneer of Poly Haven (CC0, polyhaven.com/a/american_walnut_veneer); tofu, bench, tiles,
board and steel are computed here from seeded noise.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(20261229)


def noise(n, sigma, m=None, along=None):
    """Smooth periodic noise, n x m, zero mean, unit deviation; `along`: its width along the rows, if another."""
    m = m or n
    f = np.fft.rfft2(rng.normal(size=(n, m)))
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(m)[None]
    out = np.fft.irfft2(f * np.exp(-2 * np.pi**2 * ((sigma * fy) ** 2 + ((along or sigma) * fx) ** 2)), s=(n, m))
    return (out - out.mean()) / out.std()


pictures = {}


def save(name, a):
    pictures[name] = np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)


# The block: six tiles, warm white; on the four sides and the top the faint print of the cloth it was pressed in, small pores, and edges that
# are warmer and a little darker, so that they show in 320 x 320. A side is about 18 mm wide and 28 mm high.
n = 256
sheet = np.zeros((2 * n, 3 * n, 3))
base = np.array([0.965, 0.940, 0.865])
y, x = (np.mgrid[:n, :n] + 0.5) / n
for k in range(6):
    high = 28.0 if k < 4 else 18.0
    across, up = (x - 0.04) / 0.92, (y - 0.04) / 0.92
    tone = 1 + 0.010 * noise(n, 30) + 0.007 * noise(n, 6) - 0.10 * np.clip(noise(n, 2.2) - 2.1, 0, 1)
    if k < 5:
        a = np.abs(np.sin(np.pi * 5 * (across + 0.010 * noise(n, 25))))
        b = np.abs(np.sin(np.pi * round(5 * high / 18) * (up + 0.007 * noise(n, 25))))
        tone -= 0.075 * np.clip(1 - np.minimum(a, b) / 0.55, 0, 1) * (0.6 + 0.4 * np.clip(noise(n, 20), -1, 1))
    mm = np.minimum(np.minimum(across, 1 - across) * 18.0, np.minimum(up, 1 - up) * high)
    e = np.exp(-(np.clip(mm, 0, None) / 0.9) ** 1.5)
    c = base * tone[..., None] * (1 - e[..., None] * np.array([0.13, 0.17, 0.25]))
    # picture rows run down, texture places up: tile row 0 (k = 0, 1, 2) is at the bottom of the picture
    r0, c0 = (1 - k // 3) * n, (k % 3) * n
    sheet[r0:r0 + n, c0:c0 + n] = c[::-1]
save("tofu", sheet)

# The plate: the wood seen from above, darker where the floor meets the rim, a lighter rim.
n, span, r_in, r_out = 640, 0.27, 0.115, 0.13
wood = Image.open(SRC / "american_walnut_veneer.jpg").convert("RGB").crop((260, 300, 260 + 460, 300 + 460)).resize((n, n), Image.LANCZOS)
w = np.asarray(wood, dtype=float) / 255
w = w / w.mean(axis=(0, 1)) 
w = np.clip(1 + 1.25 * (w - 1), 0.3, 1.7) * np.array([0.53, 0.395, 0.285])
yy, xx = ((np.mgrid[:n, :n] + 0.5) / n - 0.5) * span
r = np.hypot(xx, yy)
shade = 1 - 0.30 * np.exp(-np.clip(r_in - r, 0, None) / 0.004) * (r < r_in) + 0.10 * (r >= r_in)
save("plate", np.clip(w * shade[..., None], 0, 1))

# The bench: a light blue-grey stone top, cooler than the tofu, with fine grains, 0.52 m.
n = 1024
c = np.array([0.655, 0.680, 0.695]) * (1 + 0.012 * noise(n, 60) + 0.010 * noise(n, 8))[..., None]
for sigma, cut, amount in ((1.1, 2.0, -0.20), (1.6, 2.3, -0.28), (1.3, 2.2, 0.16)):
    c = c * (1 + amount * np.clip(1.6 * (noise(n, sigma) - cut), 0, 1))[..., None]
save("bench", c)

# The wall: matte tiles, 65 mm square, 0.52 m.
n, count = 1024, 8
t = np.linspace(0, count, n, endpoint=False)
i, f = t.astype(int), t % 1
line = np.minimum(f, 1 - f) * 0.065
grout = np.clip(1 - np.minimum(line[:, None], line[None]) / 0.0016, 0, 1)
tone = 1 + 0.018 * rng.normal(size=(count, count))[i][:, i] + 0.008 * noise(n, 40)
c = np.array([0.900, 0.900, 0.885]) * tone[..., None]
save("tiles", c * (1 - 0.17 * np.clip(1.5 * grout, 0, 1))[..., None])

# The cutting board, 240 x 140 mm: glued strips of a light wood, much lighter than the plate, the grain along its length.
n, m, count = 336, 576, 5
strip = np.minimum((np.arange(n) * count) // n, count - 1)
c = np.zeros((n, m, 3))
for k in range(count):
    grain = 1 + 0.022 * noise(n, 1.3, m, 70) + 0.022 * noise(n, 5, m, 160) + 0.016 * noise(n, 14, m, 40)
    c[strip == k] = (np.array([0.760, 0.630, 0.465]) * (1 + (0.025, -0.030, 0.010, -0.015, 0.030)[k]) * grain[..., None])[strip == k]
seam = np.abs((np.arange(n) + 0.5) / n * count % 1)
c *= (1 - 0.10 * (np.minimum(seam, 1 - seam) * 140 / count < 0.35))[:, None, None]
save("board", c)

# The blade, heel to point along the rows, its back in the top row: brushed steel, light, with the ground edge lighter still and soft bands
# in place of what it would mirror.
n, m = 96, 384
u, v = (np.arange(m) + 0.5) / m, (np.arange(n) + 0.5) / n
tone = 0.80 + 0.055 * np.cos(2 * np.pi * (1.6 * u[None] + 0.35 * v[:, None])) + 0.012 * noise(n, 30, m, 0.8)
tone = np.where(v[:, None] > 0.80, 0.93, tone) - 0.10 * np.exp(-((v[:, None] - 0.80) / 0.02) ** 2)
save("steel", tone[..., None] * np.array([0.985, 1.0, 1.015]))

np.savez_compressed(OUT / "textures.npz", **pictures)
print({k: v.shape for k, v in pictures.items()}, (OUT / "textures.npz").stat().st_size, "bytes")
