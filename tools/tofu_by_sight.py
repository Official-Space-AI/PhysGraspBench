"""Can the silken tofu of PG-T3 (G1) be told from the two others by its outline in the first front picture?

    python tools/tofu_by_sight.py data/pgt3_demos_touch [--shapes RUNS] [--network]

The first argument is the released set of demonstrations (its first row of an episode is the picture before the jaws touch), or a folder of
runs with images/front.npy and run.json. A linear rule learns on four fifths of the demonstrations and is tried on the last fifth, over 20
divisions; how strongly it is held back is chosen inside the four fifths. The share right is the mean of the share right on G1 and the share
right on G2 and G3, so guessing gives 50 %. The same is done with the names of the grades shuffled.

With --shapes, a folder of the same runs with render.npz and run.json, it also gives the error of the reading, the controls, and the share of
starts in which the rule would be right on all three grades. With --network a small network looks at the front and the wrist picture, over one
division. CPU; needs OpenCV and, for the network, torch, which LeRobot brings along. Results:
docs/evidence/pg_t3_by_sight_20261229.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    import cv2
except ModuleNotFoundError:  # --help works without it
    cv2 = None

SIZE, X0, Y0 = 72, 160, 162             # the window of the front picture that holds the tofu at the start, in every demonstration
SEEN = {"front": (148, 150), "wrist": (112, 122)}       # corner of the 96 x 96 pixels the network gets of each picture
FIRST_STEP = 90                         # the first policy step of a demonstration
PLACES = np.linspace(0.22, 0.92, 8), np.linspace(0.12, 0.88, 8)     # along the height for the sides, along the width for the edges
SIDES = {"left": slice(0, 8), "right": slice(8, 16), "upper": slice(16, 24), "lower": slice(24, 32)}
STRENGTHS = 0.1, 1.0, 10.0, 100.0, 1000.0
PARTS, DIVISIONS, SHUFFLES = 5, 20, 200


# ----- Pictures -----


def pictures(folder: Path):
    """(names of the runs, grade 1 to 3 of each, windows of the front pictures, what the network sees of both)."""
    source = folder / "meta" / "spaceai_source.json"
    if not source.is_file():
        runs = sorted(p for p in folder.iterdir() if (p / "images" / "front.npy").is_file())
        card = [json.loads((p / "run.json").read_text(encoding="utf-8"))["settings"]["object"]["card"] for p in runs]
        full = [{c: np.load(p / "images" / f"{c}.npy", mmap_mode="r")[FIRST_STEP] for c in SEEN} for p in runs]
        return ([p.name for p in runs], np.array([int(c[-1]) for c in card]), np.stack([window(f["front"]) for f in full]),
                np.stack([both(f) for f in full]))
    import pyarrow.parquet as pq
    by_index = {}
    for file in sorted(folder.glob("data/*/*.parquet")):
        columns = ["episode_index", "frame_index", *(f"observation.images.{c}" for c in SEEN)]
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=columns):
            for k in np.nonzero(batch.column(1).to_numpy() == 0)[0]:
                full = {c: cv2.imdecode(np.frombuffer(batch.column(2 + i)[k].as_py()["bytes"], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
                        for i, c in enumerate(SEEN)}
                by_index[batch.column(0)[k].as_py()] = window(full["front"]), both(full)
    episodes = json.loads(source.read_text(encoding="utf-8"))["episodes"]
    return ([e["run"] for e in episodes], np.array([int(e["grade"][-1]) for e in episodes]),
            *(np.stack([by_index[e["episode_index"]][i] for e in episodes]) for i in (0, 1)))


def window(picture):
    return np.asarray(picture[Y0:Y0 + SIZE, X0:X0 + SIZE])


def both(full):
    return np.concatenate([full[c][y:y + 96, x:x + 96] for c, (x, y) in SEEN.items()], -1)


# ----- The outline, finer than a pixel -----


def cover(image):
    """Share of tofu in each pixel: how far its colour is from the wood's, against the nearest pixel well inside the tofu."""
    a = image.astype(float)
    r, b = a[..., 0], a[..., 2]
    pale = cv2.morphologyEx(((b > 0.70 * r) & (r > 58)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, stats, centre = cv2.connectedComponentsWithStats(pale, connectivity=4)
    blocks = [i for i in range(1, n) if 120 < stats[i, 4] < 700 and max(stats[i, 2], stats[i, 3]) < 40]
    if not blocks:
        return None
    m = (label == min(blocks, key=lambda i: np.hypot(*(centre[i] - [28, 34])))).astype(np.uint8)
    core, near = cv2.erode(m, np.ones((3, 3), np.uint8)), cv2.dilate(m, np.ones((5, 5), np.uint8))
    wood = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > near) & (r > 60) & (b < 0.66 * r)
    if core.sum() < 60 or wood.sum() < 15:
        return None
    s = b - np.median(b[wood] / r[wood]) * r
    _, nearest = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    mean = cv2.blur(np.where(core > 0, s, 0), (3, 3)) / np.maximum(cv2.blur(core.astype(float), (3, 3)), 1e-9)
    inside = np.zeros(nearest.max() + 1)
    inside[nearest[core > 0]] = mean[core > 0]
    out = np.clip(s / np.maximum(inside[nearest], 1e-6), 0, 1)
    out[core > 0], out[near == 0] = 1, 0
    return out


def outline(c):
    """Eight places on each of the four sides [pixel]: x of the left and right side, y of the upper and lower edge."""
    ys, xs = np.nonzero(c > 0.5)
    y, x, at = int(round(ys.mean())), int(round(xs.mean())), np.arange(SIZE)
    left, right = x + 0.5 - c[:, :x + 1].sum(1), x + 0.5 + c[:, x + 1:].sum(1)
    upper, lower = y + 0.5 - c[:y + 1].sum(0), y + 0.5 + c[y + 1:].sum(0)
    t, b, l, r = (upper[x - 2:x + 3].mean(), lower[x - 2:x + 3].mean(), left[y - 2:y + 3].mean(), right[y - 2:y + 3].mean())
    down, across = t + PLACES[0] * (b - t), l + PLACES[1] * (r - l)
    return np.concatenate([np.interp(down, at, left), np.interp(down, at, right), np.interp(across, at, upper), np.interp(across, at, lower)])


# ----- The rule -----


def divide(y, rng):
    part = np.empty(len(y), int)
    for c in (0, 1):
        i = rng.permutation(np.nonzero(y == c)[0])
        part[i] = np.arange(len(i)) % PARTS
    return part


def learn(x, y):
    """Weights of a ridge rule for every strength [features + 1, strengths]; G1 counts as much as the others together."""
    a, w = np.c_[x, np.ones(len(x))], len(y) * np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1))
    g, h, d = (a * w[:, None]).T @ a, (a * w[:, None]).T @ (2.0 * y - 1), np.diag(np.r_[np.ones(x.shape[1]), 0])
    return np.stack([np.linalg.solve(g + s * d, h) for s in STRENGTHS], 1)


def share(score, y):
    return 0.5 * ((score > 0)[y == 1].mean() + (score <= 0)[y == 0].mean())


def tried(x, y, part, twin=None):
    """Score of every picture by a rule that never saw it, and of its `twin` (the same start with another grade) by the same rule."""
    out, other = np.empty(len(y)), np.empty(len(y))
    for k in range(PARTS):
        here = part != k
        mean, sd = x[here].mean(0), x[here].std(0) + 1e-9
        z, yh, ph = (x[here] - mean) / sd, y[here], part[here]
        inner = np.zeros((here.sum(), len(STRENGTHS)))
        for j in set(range(PARTS)) - {k}:
            inner[ph == j] = np.c_[z[ph == j], np.ones((ph == j).sum())] @ learn(z[ph != j], yh[ph != j])
        w = learn(z, yh)[:, np.argmax([share(inner[:, s], yh) for s in range(len(STRENGTHS))])]
        for target, source in ((out, x), (other, twin)):
            if source is not None:
                target[~here] = np.c_[(source[~here] - mean) / sd, np.ones((~here).sum())] @ w
    return out, other


def measure(x, y, seed=1):
    """Share right over the divisions, and how often each picture was taken for G1."""
    rng, rates, taken = np.random.default_rng(seed), [], np.zeros(len(y))
    for _ in range(DIVISIONS):
        s, _ = tried(x, y, divide(y, rng))
        rates.append(share(s, y))
        taken += s > 0
    return float(np.mean(rates)), taken / DIVISIONS


def interval(taken, y, n=4000):
    """95 % interval of the share right, the pictures of each kind drawn again."""
    rng, out = np.random.default_rng(3), []
    one, rest = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    for _ in range(n):
        out.append(0.5 * (taken[rng.choice(one, len(one))].mean() + 1 - taken[rng.choice(rest, len(rest))].mean()))
    return np.quantile(out, [0.025, 0.975])


def say(name, x, y, shuffles=0):
    rate, taken = measure(x, y)
    low, high = interval(taken, y)
    text = f"{name:46s} {len(y)} pictures, share right {100 * rate:.1f} % ({100 * low:.1f} to {100 * high:.1f})"
    if shuffles:
        rng = np.random.default_rng(101)
        s = np.array([measure(x, rng.permutation(y), 201 + i)[0] for i in range(shuffles)])
        text += f"; names shuffled {shuffles} times: mean {100 * s.mean():.1f} %, highest {100 * s.max():.1f} %, as high {(s >= rate).sum()} times"
    print(text, flush=True)


# ----- The network -----


def network(x, y, seed=1, epochs=40):
    """Score of every pair of pictures by a network that never saw it. x: [n, 96, 96, 6], uint8."""
    import torch
    from torch import nn

    def branch():
        return nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
                             nn.AvgPool2d(2), nn.Flatten())

    x, part, out = x.transpose(0, 3, 1, 2).astype(np.float32) / 255, divide(y, np.random.default_rng(seed)), np.empty(len(y))
    for k in range(PARTS):
        torch.manual_seed(10 * seed + k)
        here = part != k
        mean, sd = x[here].mean((0, 2, 3), keepdims=True), x[here].std((0, 2, 3), keepdims=True)
        a, b, t = torch.tensor((x[here] - mean) / sd), torch.tensor((x[~here] - mean) / sd), torch.tensor(y[here], dtype=torch.float32)
        weight = torch.where(t == 1, 0.5 / t.mean(), 0.5 / (1 - t.mean()))
        front, wrist = branch(), branch()
        head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * 32 * 36, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
        net = nn.ModuleList([front, wrist, head])
        step, order = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2), torch.Generator().manual_seed(10 * seed + k)

        def look(z):
            return head(torch.cat([front(z[:, :3]), wrist(z[:, 3:])], 1))[:, 0]

        net.train()
        for _ in range(epochs):
            for i in torch.randperm(len(t), generator=order).split(32):
                step.zero_grad()
                (weight[i] * nn.functional.binary_cross_entropy_with_logits(look(a[i]), t[i], reduction="none")).mean().backward()
                step.step()
        net.eval()
        with torch.no_grad():
            out[~here] = look(b).numpy()
    return out


# ----- The true shapes -----


def rotation(q):
    x, y, z, w = np.asarray(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def true_outline(camera, points, faces, fine=16):
    """The outline of a shape in the front camera's window, from its triangles."""
    c = (points - camera["front_pos_m"]) @ rotation(camera["front_quat_xyzw"])
    f = 160 / np.tan(np.radians(0.5 * camera["cameras"][0]["fov_deg"]))
    uv = np.stack([f * c[:, 0] / -c[:, 2] + 159.5 - X0, -f * c[:, 1] / -c[:, 2] + 159.5 - Y0], 1)
    mask = np.zeros((SIZE * fine, SIZE * fine), np.uint8)
    for t in np.round(((uv + 0.5) * fine - 0.5)[faces] * 256).astype(np.int32):
        cv2.fillConvexPoly(mask, t, 1, shift=8)
    return outline(mask.reshape(SIZE, fine, SIZE, fine).mean((1, 3)))


def shapes(folder: Path, names, grade):
    """Outlines of the settled shapes, of the same before they sank, and of the same start with the other stiffness (G1 sinks twice as much)."""
    settled, before, twin, sizes, sunk = [], [], [], [], []
    for name, g in zip(names, grade):
        run = json.loads((folder / name / "run.json").read_text(encoding="utf-8"))
        with np.load(folder / name / "render.npz") as z:
            rest, now, faces = z["object_rest_vertices_m"].astype(float), z["object_vertices_m"][FIRST_STEP].astype(float), z["object_faces"]
        a, b = rest - rest.mean(0), now - now.mean(0)
        u, _, v = np.linalg.svd(a.T @ b)
        start = a @ u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v + now.mean(0)
        start[:, 2] += now[:, 2].min() - start[:, 2].min()
        for out, points in ((settled, now), (before, start), (twin, start + (now - start) * (0.5 if g == 1 else 2.0))):
            out.append(true_outline(run["cameras"], points, faces))
        o = run["settings"]["object"]
        sizes.append([*o["axis_scale"].values(), o["placement_yaw_deg"], *o["placement_xy_m"]])
        sunk.append(1e3 * (start[:, 2].max() - now[:, 2].max()))
    return (*map(np.array, (settled, before, twin, sizes, sunk)),)


def starts(x, x_twin, y, seed=1):
    """Share of starts in which the rule is right on G1 and on G2, which looks like G3."""
    rng, both = np.random.default_rng(seed), []
    for _ in range(DIVISIONS):
        s, t = tried(x, y, divide(y, rng), x_twin)
        soft, firm = np.where(y == 1, s, t), np.where(y == 1, t, s)
        both.append(((soft > 0) & (firm <= 0)).mean())
    return float(np.mean(both))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("pictures", type=Path)
    p.add_argument("--shapes", type=Path)
    p.add_argument("--network", action="store_true")
    a = p.parse_args(argv)
    if cv2 is None:
        raise SystemExit("this needs OpenCV, which LeRobot brings along: install the extra smolvla or dp, on Python 3.12")
    names, grade, images, seen = pictures(a.pictures)
    covers = [cover(i) for i in images]
    read = np.array([c is not None for c in covers])
    print(f"{len(names)} demonstrations, outline not read in {(~read).sum()}")
    x, g, y = np.array([outline(c) for c in covers if c is not None]), grade[read], (grade[read] == 1).astype(int)
    say("G1 against the others, outline", x, y, SHUFFLES)
    for side, k in SIDES.items():
        say(f"the {side} side alone", x[:, k], y)
    firm = g != 1
    say("G2 against G3", x[firm], (g[firm] == 2).astype(int), SHUFFLES)
    if a.network:
        right = (network(seen, (grade == 1).astype(int)) > 0).astype(float)
        low, high = interval(right, (grade == 1).astype(int))
        print(f"G1 against the others, small network on both pictures: {100 * share(right - 0.5, (grade == 1).astype(int)):.1f} % "
              f"({100 * low:.1f} to {100 * high:.1f})")
    if a.shapes is None:
        return
    settled, before, twin, sizes, sunk = shapes(a.shapes, [n for n, r in zip(names, read) if r], g)
    error = x - settled
    print("sunk under its own weight [mm]:", ", ".join(f"G{k} {sunk[g == k].mean():.2f}" for k in (1, 2, 3)))
    print("error of the reading [pixel], one place:", round(float(error.std(0).mean()), 3), "| mean of a side:",
          ", ".join(f"{s} {error[:, k].mean(1).std():.3f}" for s, k in SIDES.items()))
    say("true outline, no error", settled, y)
    say("true outline before it sank", before, y)
    say("sizes, turn and place, no picture", sizes, y)
    print(f"right on all three grades of a start: {100 * starts(x, twin + error, y):.1f} % of starts")


if __name__ == "__main__":
    main()
