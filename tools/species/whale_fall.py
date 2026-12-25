"""Whale fall: a dead sperm whale (Physeter macrocephalus) on the floor of the deep sea.

    python tools/species/whale_fall.py            writes the asset files
    python tools/species/whale_fall.py --only bones|carcass

Two things come from here: `whale_fall`, the model and texture of the skeleton months to years after the whale sank, and
`whale_carcass.png`, a texture for the model of the living sperm whale, for the first days.

The skeleton belongs to the animal of `sperm_whale.py`: 1100 cm at real size, 176 units, of which the bones take a
little less. It rests on its belly on flat mud, whose surface is y = 0; what lies on the ground reaches a little below.
Shapes follow photographs of mounted skeletons and of single skulls, jaws and shoulder blades; the vertebral formula is
the usual one, 7 neck, 11 chest, 8 lumbar and 24 tail vertebrae. The teeth are in the lower jaw only.

Every bone is authored in a space of its own, as a grid of points (`Bones.grid`), and placed by a `Frame`. The grids are
unrolled and packed onto the texture by themselves. The painter works on the place of a texel in the world and on its
bone, so stains run on from one bone to the next.
"""
import argparse

import numpy as np

import paintkit
import sperm_whale
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, step

NAME = "whale_fall"
WIDTH, HEIGHT = 512, 512
DENSITY = 4.5
LENGTH = sperm_whale.LENGTH

SKULL, JAW, TOOTH, RIB, CENTRUM, CAP, SPINE, WING, BLADE, LIMB, FINGER, TUFT = range(12)  # what a texel belongs to


def turn(yaw=0.0, pitch=0.0, roll=0.0):
    """Rotation in degrees: first roll about the length, then pitch (positive lifts the head), then yaw (positive turns the head to the left)."""
    (cy, cp, cr), (sy, sp, sr) = np.cos(np.radians((yaw, pitch, roll))), np.sin(np.radians((yaw, pitch, roll)))
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])


class Frame:
    """Where a bone lies: `at` is the place of its origin, `turned` its rotation."""

    def __init__(self, at=(0, 0, 0), turned=None):
        self.at, self.turned = np.asarray(at, float), np.eye(3) if turned is None else turned

    def __call__(self, points):
        return np.asarray(points, float) @ self.turned.T + self.at


class Bones:
    """Collects the faces of all bones with their places on the texture, and the simpler ones seen from afar."""

    def __init__(self):
        self.near, self.far, self.charts, self.shared = Mesh(), Mesh(), [], {}

    def grid(self, points, frame, kind, seed=0, inside=None, outward=None, hollow=None, far=None, density=DENSITY, share=None, flat=None):
        """A sheet or tube of quads through rows of points. It is unrolled: across it by the way between the points of each
        row, along it by the mean way between the rows; `flat` gives other places instead, in units. `inside` are points it looks away from, one for each row, or it
        looks `outward`; `hollow` tells for each point how deep it lies in a hollow (0..1). `far` names the rows and
        columns that are enough from afar. Grids with the same `share` show the same texels."""
        points = np.asarray(points, float)
        rows, columns = points.shape[:2]
        across = np.concatenate([np.zeros((rows, 1)), np.cumsum(np.linalg.norm(np.diff(points, axis=1), axis=2), axis=1)], axis=1)
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=2).mean(axis=1))])
        flat = np.stack([np.repeat(way[:, None], columns, axis=1), across - across[:, -1:] / 2], axis=2) if flat is None else np.asarray(flat, float)
        hollow = np.zeros((rows, columns)) if hollow is None else np.broadcast_to(hollow, (rows, columns))
        chart = self.shared.get(share) if share is not None else None
        fresh = chart is None
        if fresh:
            chart = {"flat": (flat - flat.reshape(-1, 2).min(axis=0)) * density, "faces": []}
            chart["size"] = chart["flat"].reshape(-1, 2).max(axis=0)
            self.charts.append(chart)
            if share is not None:
                self.shared[share] = chart
        world = frame(points)
        attrs = np.concatenate([world, points, flat, hollow[..., None], np.full((rows, columns, 1), kind), np.full((rows, columns, 1), seed)], axis=2)
        middles = None if inside is None else frame(inside)
        direction = None if outward is None else frame.turned @ np.asarray(outward, float)
        for mesh, r, c in ((self.near, range(rows), range(columns)), (self.far, *(far or ((), ())))):
            for i, j in zip(r, r[1:]):
                for k, m in zip(c, c[1:]):
                    corners = [(i, k), (j, k), (j, m), (i, m)]
                    upright = mesh is self.far and kind == SPINE  # a single sheet through the middle has no inside; it takes the light from above
                    face = mesh.add([world[a] for a in corners], [(0, 0)] * 4, inside=None if middles is None or upright else (middles[i] + middles[j]) / 2,
                                    outward=(0, 1, 0) if upright else direction, attrs=[(*attrs[a], *a) for a in corners], mirrored=mesh is self.far or not fresh, island="bone")
                    if face is not None:
                        chart["faces"].append(face)

    def pack(self, gap=2):
        """Rows of charts, the tallest first."""
        for chart in self.charts:
            chart["turned"] = chart["size"][1] > chart["size"][0]
        size = lambda chart: chart["size"][::-1] if chart["turned"] else chart["size"]
        x = y = row = gap
        row = 0
        for chart in sorted(self.charts, key=lambda c: (-size(c)[1], -size(c)[0])):
            w, h = np.ceil(size(chart)).astype(int) + gap
            if x + w > WIDTH:
                x, y, row = gap, y + row, 0
            row = max(row, h)
            for face in chart["faces"]:
                uvs = [chart["flat"][int(a[-2]), int(a[-1])] for a in face.attrs]
                face.uvs = [(float(u + x), float(v + y)) for u, v in (uv[::-1] if chart["turned"] else uv for uv in uvs)]
            x += w
        assert y + row <= HEIGHT, f"the charts need {y + row} rows"
        return y + row


# ---------------------------------------------------------------------------------------------
# Skull, 42 units long. z counts from the tip of the snout backwards, y from the underside of its base.

# z, half width, height of the middle groove, of the ridges beside it, of the outer edge, of the keel below
SNOUT = [(0.0, 1.05, 0.95, 1.25, 0.95, 0.25), (3.5, 2.55, 1.10, 2.00, 1.45, 0.10), (9.0, 4.70, 1.70, 3.05, 2.10, 0.00), (15.0, 6.70, 2.45, 4.20, 2.85, -0.05),
         (20.5, 7.95, 3.10, 5.00, 3.80, -0.10), (24.5, 8.30, 3.40, 5.00, 4.60, -0.10), (27.5, 7.70, 3.30, 4.30, 5.20, 0.0)]
# The dish behind the snout, round which the crest rises. From its front corner to the middle of the back of the head,
# each time: the rim, then the outer side down to the base.
CREST = [((7.70, 5.20, 27.5), (7.45, 3.98, 27.5), (5.95, 2.49, 27.5), (4.39, 0.88, 27.5)),
         ((10.4, 6.90, 29.8), (7.90, 4.30, 30.4), (6.70, 2.90, 30.6), (5.00, 0.90, 30.6)),
         ((9.90, 10.9, 32.8), (7.70, 7.60, 34.0), (10.3, 3.90, 33.4), (7.60, 1.00, 34.2)),
         ((9.10, 15.3, 36.8), (8.60, 9.40, 38.0), (11.1, 4.80, 38.6), (8.70, -0.70, 38.8)),
         ((5.90, 17.8, 40.8), (6.20, 11.2, 40.2), (6.60, 5.00, 41.4), (5.20, 0.30, 41.4)),
         ((0.00, 16.9, 41.8), (0.00, 11.0, 40.6), (0.00, 6.40, 41.9), (0.00, 2.40, 42.2))]
DISH = (0.27, 0.62, 0.87, 1.0)


def both(half):
    """Rows of the right half, from the edge to the middle, completed by the left half."""
    half = np.asarray(half, float)
    return np.concatenate([half, half[-2::-1] * (-1, 1, 1)])


def add_skull(bones, frame):
    upper, lower, hollow = [], [], []
    for z, w, groove, ridge, edge, keel in SNOUT:
        # The ridges are the premaxillae, which leave a deep groove between them; the maxillae slope to the thin edges.
        upper.append(both([(w, edge, z), (0.62 * w, edge + 0.55 * (ridge - edge) - 0.10, z), (0.27 * w, ridge, z), (0.05 * w, groove, z)][:3] + [(0, groove, z)]))
        lower.append(both([(w, edge, z), (0.967 * w, edge - 0.235 * (edge - keel), z), (0.57 * w, keel + 0.17 * (edge - keel), z), (0, keel, z)]))
        hollow.append([0, 0.15, 0, 1.0, 0, 0.15, 0])
    axis = [(0, (edge + keel) / 2, z) for z, _, _, _, edge, keel in SNOUT]
    bones.grid(upper, frame, SKULL, 1, inside=axis, hollow=hollow, far=((0, 2, 4, 6), (0, 2, 4, 6)))
    bones.grid(lower, frame, SKULL, 2, inside=axis, hollow=np.array([0, 0.1, 0.3, 0.2, 0.3, 0.1, 0]), far=((0, 3, 6), (0, 3, 6)))
    tip = np.array([upper[0][k] for k in (0, 2, 4, 6)]), np.array([lower[0][k] for k in (0, 2, 4, 6)])
    bones.grid(tip, frame, SKULL, 1, outward=(0, 0, -1), hollow=0.3)

    rim, *outer = (both([place[i] for place in CREST]) for i in range(4))
    front = np.array(upper[-1])
    centre = front[3]
    rings = [np.repeat(centre[None], 11, axis=0)]
    for share in DISH:
        ring = centre + share * (rim - centre)
        # A bowl: flat in the middle, steep at the wall. Its front corners lie on the last row of the snout.
        ring[:, 1] = centre[1] + (rim[:, 1] - centre[1]) * share ** 2.9
        for corner, k in ((0, 0), (10, 6)):
            nearer = 3 + (k - 3) // 3 * np.array([0, 1, 2, 3])
            ring[corner, 1] = np.interp(share, [0, 0.27, 0.62, 1.0], front[nearer, 1])
        rings.append(ring)
    rings[-1] = rim
    # spread out as a half disc round the middle of its front
    ways = np.cumsum([np.linalg.norm(b - a, axis=1) for a, b in zip([rings[0], *rings], rings)], axis=0)
    angles = np.linspace(0, np.pi, 11)
    disc = np.stack([ways * np.cos(angles), ways * np.sin(angles)], axis=2)
    bones.grid(rings, frame, SKULL, 3, outward=(0, 1, -0.6), flat=disc, hollow=np.array([0.75, 0.75, 0.60, 0.25, 0.0])[:, None], far=((0, 2, 4), (0, 1, 3, 5, 7, 9, 10)))
    pit = np.array([0, 0.75, 0.55, 0.15, 0.10, 0.20, 0.10, 0.15, 0.55, 0.75, 0])
    bones.grid([rim, *outer], frame, SKULL, 4, inside=[(0, 9, 35)] * 2 + [(0, 5, 35)] * 2, hollow=np.stack([pit * 0, pit, 0.45 * pit, pit * 0 + 0.35]), far=((0, 2, 3), (0, 1, 3, 5, 7, 9, 10)))
    # the two condyles that carry the first vertebra
    for side in (1, -1):
        foot = np.array([(0.35, 5.7, 41.7), (2.5, 5.9, 41.6), (3.0, 3.9, 41.7), (1.9, 2.3, 41.8), (0.35, 2.7, 41.9)]) * (side, 1, 1)
        top = np.array([(0.75, 5.0, 43.0), (1.9, 5.1, 42.9), (2.2, 3.9, 43.0), (1.6, 3.0, 42.9), (0.8, 3.2, 43.0)]) * (side, 1, 1)
        bones.grid([foot, top], frame, SKULL, 6, inside=[(1.5 * side, 4.2, 40)] * 2)
        bones.grid([top[[0, 1]], top[[4, 2]]], frame, SKULL, 6, outward=(0, 0, 1))


# ---------------------------------------------------------------------------------------------
# Lower jaw, 37 units long: both halves are fused to a rod for more than half of the length, then part and end in
# tall thin plates. z counts from its tip, y from its underside.

ROD = [(0.0, 0.85, 1.30), (1.6, 1.25, 1.70), (8.0, 1.45, 1.80), (15.0, 1.75, 2.05), (20.5, 2.30, 2.45)]  # z, half width, height
# z, distance from the middle, half thickness, underside, upper side
ARM = [(20.5, 1.20, 1.10, 0.00, 2.45), (24.5, 2.90, 0.85, -0.10, 3.40), (29.0, 5.00, 0.70, -0.35, 5.10), (33.5, 6.90, 0.60, -0.20, 5.90), (37.0, 7.90, 0.70, 0.90, 4.60)]
TEETH = 20


def add_jaw(bones, frame):
    ring = [[(w * 0.70, 0, z), (w, 0.55 * h, z), (w * 0.72, h, z), (-w * 0.72, h, z), (-w, 0.55 * h, z), (-w * 0.70, 0, z)] for z, w, h in ROD]
    bones.grid(ring, frame, JAW, 1, inside=[(0, h / 2, z) for z, _, h in ROD], hollow=np.array([0.3, 0, 0.1, 0.1, 0, 0.3]), far=((0, 2, 4), (0, 2, 3, 5)))
    bones.grid([[ring[0][k] for k in (0, 2)], [ring[0][k] for k in (5, 3)]], frame, JAW, 1, outward=(0, 0, -1))
    for side in (1, -1):
        rows = [np.array([(x - t, low, z), (x + t, low, z), (x + 0.75 * t, high, z), (x - 0.75 * t, high, z), (x - t, low, z)]) * (side, 1, 1) for z, x, t, low, high in ARM]
        # the inner side of the plate is a hollow, open pan
        bones.grid(rows, frame, JAW, 2 + (side > 0), inside=[(x * side, (low + high) / 2, z) for z, x, _, low, high in ARM],
                   hollow=np.array([[0.2] * 5, [0.2, 0.1, 0, 0.1, 0.2], [0.8, 0.1, 0, 0.3, 0.8], [1.0, 0.1, 0, 0.4, 1.0], [0.6, 0.1, 0, 0.2, 0.6]]), far=((0, 2, 4), (0, 2, 4)))
        end = rows[-1]
        bones.grid([[end[0], end[1]], [end[3], end[2]]], frame, JAW, 4, outward=(0, 0, 1))
    for n in range(TEETH):
        share = n / (TEETH - 1)
        z = 0.9 + 20.4 * share
        w, h = (np.interp(z, [r[0] for r in ROD], [r[i] for r in ROD]) for i in (1, 2))
        high, wide = np.interp(share, [0, 0.12, 0.6, 1], [1.25, 1.60, 1.50, 0.75]), np.interp(share, [0, 0.2, 0.7, 1], [0.34, 0.42, 0.40, 0.26])
        for side in (1, -1):
            if (n, side) in ((6, 1), (13, 1), (14, -1)):  # lost ones leave their sockets
                continue
            foot = np.array([0.74 * w, h - 0.12, z])
            tip = foot + (0.22, high, 0.30)
            corners = [foot + np.array(p) for p in ((wide, 0, 0), (-0.6 * wide, 0, -wide), (-0.6 * wide, 0, wide), (wide, 0, 0))]
            bones.grid(np.array([corners, [tip] * 4]) * (side, 1, 1), frame, TOOTH, n % 4, inside=[foot * (side, 1, 1)] * 2, density=6, share=f"tooth{n % 4}{side}",
                       far=((0, 1), (0, 2)) if n % 2 == 0 else None)


# ---------------------------------------------------------------------------------------------
# Backbone

CHEST, LOIN, TAIL = 11, 8, 24
COUNT = CHEST + LOIN + TAIL
START, END = -32.5, 79.0


def along(stops, values):
    return np.interp(np.arange(COUNT), stops, values)


PITCH = along([0, 10, 14, 18, 22, 28, 34, 42], [1.95, 3.0, 4.0, 4.4, 4.2, 2.8, 1.6, 0.95])
PITCH *= (END - START) / PITCH.sum()
PLACE = START + np.cumsum(PITCH) - PITCH / 2
HALF_WIDTH = along([0, 10, 18, 22, 28, 34, 42], [1.85, 2.05, 2.40, 2.40, 1.95, 1.30, 0.55])
HALF_HEIGHT = along([0, 10, 18, 22, 28, 34, 42], [1.55, 1.90, 2.25, 2.30, 1.85, 1.10, 0.45])
SPINES = along([0, 4, 10, 16, 20, 26, 31, 32], [1.7, 2.7, 4.0, 5.0, 4.6, 2.6, 0.9, 0.0])
WINGS = along([0, 5, 9, 12, 18, 22, 27, 28], [2.1, 1.9, 2.4, 4.3, 4.4, 3.2, 1.2, 0.0])

# The line of the backbone: carried by the ribs in front, sunk into the mud behind them, and held up again by the chevrons.
LINE_Z = [-42, -36, -30, -20, -10, 0, 10, 20, 34, 46, 60, 72, 80]
LINE_Y = [4.6, 6.0, 7.9, 9.9, 9.6, 7.4, 4.5, 2.7, 3.3, 3.0, 1.5, 0.6, 0.25]
LINE_X = [0.6, 0.4, 0.1, -0.2, 0.0, 0.5, 1.2, 1.8, 1.9, 1.0, -1.3, -4.2, -6.4]


def smooth(z, values):
    """The line without the corners between its points."""
    z = np.asarray(z, float)
    return sum(np.interp(z + shift, LINE_Z, values) for shift in (-4, -2, 0, 2, 4)) / 5


def spot(z):
    return np.array([smooth(z, LINE_X), smooth(z, LINE_Y), z], float)


def frame_at(z, yaw=0.0, pitch=0.0, roll=0.0, shift=(0, 0, 0)):
    behind = spot(z + 0.5) - spot(z - 0.5)
    slope = np.degrees(np.arctan2(-behind[1], behind[2]))
    bend = np.degrees(np.arctan2(behind[0], behind[2]))
    return Frame(spot(z) + shift, turn(bend + yaw, slope + pitch, roll))


def wobble(n, seed, reach):
    return reach * (2 * float(cell_random(n, 3, seed)) - 1)


def add_centrum(bones, frame, w, h, long, n, floor=True, front=True, sides=6, far=True):
    """The drum of a vertebra; the faces at its ends are plates of their own."""
    angles = np.radians([240, 180, 120, 60, 0, -60, -120] if sides == 6 else [225, 135, 45, -45, -135])
    round_ = np.stack([w * np.cos(angles) * (1 if sides == 6 else 1.3), h * np.sin(angles) / (0.93 if sides == 6 else 0.75), 0 * angles], axis=1)
    rows = [round_ + (0, 0, z) for z in (-long / 2, long / 2)]
    kept = len(angles) if floor else len(angles) - 1
    bones.grid([row[:kept] for row in rows], frame, CENTRUM, n, inside=[(0, 0, -long / 2), (0, 0, long / 2)], hollow=0.12,
               far=((0, 1), (1, 3, 4) if sides == 6 else (0, 1, 3)) if far else None)
    for end, row in zip((-1, 1), rows):
        if end < 0 and not front:
            continue
        quads = ((0, 1, 3, 2), (0, 5, 3, 4)) if sides == 6 else ((0, 1, 3, 2),)
        # a hexagon is two quads that meet along one line across it
        for q in quads:
            bones.grid([[row[q[0]], row[q[1]]], [row[q[2]], row[q[3]]]] if sides == 4 else [[row[q[0]], row[q[1]]], [row[q[2]], row[q[3]]]], frame, CAP, n, outward=(0, 0, end), hollow=0.25,
                       share=None if n in STANDING_OUT else f"cap{n % 5 if n < 30 else 5 + n % 3}{end}{q}")


STANDING_OUT = (15, 33)


def add_vertebra(bones, n, frame):
    w, h, long = HALF_WIDTH[n], HALF_HEIGHT[n], PITCH[n] * (0.86 if n < CHEST else 0.80)
    if n >= 34:
        add_centrum(bones, frame, w, h, long, n, floor=False, sides=4)
        return
    add_centrum(bones, frame, w, h, long, n, floor=n < CHEST or n in STANDING_OUT, front=n >= CHEST or n == 0)
    high, wide = SPINES[n], WINGS[n]
    if high > 0.3:
        lean = np.interp(n, [0, 6, 12, 20, 30], [0.50, 0.55, 0.32, 0.30, 0.40]) * high
        foot, top = 0.42 * long, np.interp(n, [0, 10, 14, 24], [0.28, 0.36, 0.44, 0.36]) * long
        rows = []
        for y, thick, middle, half in ((0.72 * h, 0.60 * w, 0.05 * long, foot), (0.90 * h + high, 0.20 + 0.03 * high, 0.05 * long + lean, top)):
            rows.append([(thick, y, middle - half), (thick, y, middle + half), (-thick, y, middle + half), (-thick, y, middle - half), (thick, y, middle - half)])
        bones.grid(rows, frame, SPINE, n, inside=[(0, 0.8 * h, 0), (0, h + high, lean)], hollow=np.array([0.7, 0.0])[:, None], far=((0, 1), (0, 2)))
        end = np.array(rows[1])
        bones.grid([[end[0], end[3]], [end[1], end[2]]], frame, SPINE, n, outward=(0, 1, 0), share=f"top{n % 4}")
    if wide > 0.5:
        up = np.interp(n, [0, 8, 13, 24], [1.3, 0.8, 0.1, -0.2])  # those of the chest rise to the ribs, the others stick out flat
        for side in (1, -1):
            root, tip = 0.34 * long, np.interp(n, [0, 9, 14, 22], [0.26, 0.32, 0.46, 0.36]) * long
            rows = np.array([[(0.86 * w, 0.02 * h, -root), (0.80 * w, 0.42 * h, 0), (0.86 * w, 0.02 * h, root)],
                             [(w + wide, up - 0.14, -tip + 0.1 * long), (w + wide, up + 0.20, 0.1 * long), (w + wide, up - 0.14, tip + 0.1 * long)]]) * (side, 1, 1)
            bones.grid(rows, frame, WING, n, outward=(0, 1, 0), hollow=np.array([0.5, 0.0])[:, None], far=((0, 1), (0, 2)) if n >= CHEST else None, share=f"wing{n // 2}{side}")


def add_neck(bones):
    # The first vertebra is free: a broad ring with wings. The other six are one short block.
    for z, w, h, long, n in ((-39.0, 3.5, 2.5, 1.5, 0), (-35.3, 2.9, 2.1, 4.8, 1)):
        frame = frame_at(z, yaw=5 if n == 0 else -2, roll=5 if n == 0 else 1)
        angles = np.radians([240, 180, 120, 60, 0, -60, -120])
        rows = [np.stack([w * scale * np.cos(angles), h * scale * np.sin(angles), 0 * angles + at], axis=1) for at, scale in ((-long / 2, 1.0), (long / 2, 0.86 if n else 0.95))]
        bones.grid(rows, frame, CENTRUM, 50 + n, inside=[(0, 0, -long / 2), (0, 0, long / 2)], hollow=0.1, far=((0, 1), (0, 2, 5)))
        for row, end in zip(rows, (-1, 1)):
            for q in ((0, 1, 3, 2), (0, 5, 3, 4)):
                bones.grid([[row[q[0]], row[q[1]]], [row[q[2]], row[q[3]]]], frame, CAP, 50 + n, outward=(0, 0, end), hollow=0.3)
        for side in (1, -1):
            out = 2.1 if n == 0 else 1.4
            bones.grid(np.array([[(0.8 * w, -0.2, -0.45 * long), (0.75 * w, 0.8, 0), (0.8 * w, -0.2, 0.45 * long)], [(w + out, 0.2, -0.2 * long), (w + out, 0.6, 0), (w + out, 0.2, 0.3 * long)]]) * (side, 1, 1),
                       frame, WING, 50 + n, outward=(0, 1, 0), hollow=np.array([0.4, 0])[:, None])
        high = 1.3 if n == 0 else 1.9
        bones.grid([[(1.3, 0.8 * h, -0.4 * long), (1.3, 0.8 * h, 0.4 * long), (-1.3, 0.8 * h, 0.4 * long), (-1.3, 0.8 * h, -0.4 * long), (1.3, 0.8 * h, -0.4 * long)],
                    [(0.2, h + high, 0.0), (0.2, h + high, 0.5 * long), (-0.2, h + high, 0.5 * long), (-0.2, h + high, 0.0), (0.2, h + high, 0.0)]], frame, SPINE, 50 + n,
                   inside=[(0, h, 0)] * 2, hollow=np.array([0.6, 0])[:, None])


# ---------------------------------------------------------------------------------------------
# Ribs

RIBS = 10
# length along the curve, how far the arc reaches out, breadth
RIB_SIZES = np.array([(13.5, 8.0, 1.5), (18.0, 10.4, 1.4), (21.5, 12.2, 1.35), (23.5, 13.2, 1.35), (24.0, 13.6, 1.35), (23.5, 13.6, 1.30), (22.5, 13.2, 1.25), (21.0, 12.6, 1.2), (18.5, 11.8, 1.1), (15.5, 10.6, 1.0)])
FALLEN = {(8, -1): ((-13.5, 0.35, 5.0), 118), (9, -1): ((-6.5, 0.30, 12.0), 97), (7, 1): ((16.0, 0.35, 2.0), 62), (3, -1): None}


def rib_curve(length, height, reach, rows, deep):
    """Points and outward directions of a rib in its plane (out, up): a quarter of an ellipse that bends in below.
    It ends where it has sunk `deep` below its head."""
    angle = np.linspace(np.radians(72), np.radians(-42), 200)
    line = np.stack([reach * np.cos(angle) ** 0.85, height * 0.62 * np.sin(angle)], axis=1)
    line -= line[0]
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    line *= length / way[-1]
    way *= length / way[-1]
    length = min(length, way[np.argmax(line[:, 1] < -deep)] or length)
    at = np.array([np.interp(np.linspace(0, length, rows), way, line[:, i]) for i in (0, 1)]).T
    ahead = np.gradient(at, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    return at, np.stack([-ahead[:, 1], ahead[:, 0]], axis=1)


def add_rib(bones, n, side, frame, height, sweep=0.0, deep=99.0):
    """In its own space the head of the rib is the origin, x points out, y up; `sweep` lets the tip lie further back."""
    length, reach, broad = RIB_SIZES[n]
    at, out = rib_curve(length, height, reach, 6, deep)
    share = np.linspace(0, 1, 6)
    half = broad / 2 * np.interp(share, [0, 0.18, 0.5, 0.80, 1], [0.60, 0.95, 1.0, 0.85, 0.30])
    thick = 0.85 * np.interp(share, [0, 0.18, 0.5, 0.8, 1], [0.6, 1.05, 1.0, 0.75, 0.25])
    rows = []
    for (x, y), (ox, oy), a, t, s in zip(at, out, half, thick, share):
        z = sweep * length * s ** 1.3
        ox, oy = (ox, oy) if ox + oy * 0.6 > 0 else (-ox, -oy)
        rows.append([(x - ox * t, y - oy * t, z), (x, y, z - a), (x, y, z + a), (x - ox * t, y - oy * t, z)])
    rows = np.array(rows) * (side, 1, 1)
    bones.grid(rows, frame, RIB, n + 20 * (side > 0), inside=[row[:3].mean(axis=0) for row in rows], hollow=np.array([[0.5, 0, 0, 0.5]]), far=((0, 3, 5), (1, 2)))


def add_ribs(bones):
    for n in range(RIBS):
        for side in (1, -1):
            z = PLACE[n]
            fallen = FALLEN.get((n, side))
            if fallen:
                (x, y, at), yaw = fallen
                # flat on the ground, the curve lying in the mud
                lying = turn(yaw=yaw) @ turn(pitch=-90 + wobble(n, 5, 3), roll=0)
                add_rib(bones, n, side, Frame((x, y, at), lying), 17, 0.0)
                continue
            place = frame_at(z)
            head = place((side * (HALF_WIDTH[n] + 0.55 * WINGS[n]), 0.9 * HALF_HEIGHT[n] * 0.6 + 0.4, 0.0))
            tilt = wobble(n, 11 + side, 5.0) + (-9 if (n, side) == (3, -1) else 0)
            splay = np.interp(n, [0, 4, 9], [4, 0, 10]) + wobble(n, 21 + side, 4.0)
            add_rib(bones, n, side, Frame(head, turn(yaw=tilt * side, roll=side * splay)), 1.55 * head[1] + 6.0, np.interp(n, [0, 3, 9], [-0.06, 0.12, 0.42]) + wobble(n, 31 + side, 0.03), head[1] + 1.2)


# ---------------------------------------------------------------------------------------------
# Shoulder blades and flippers

SCAPULA = [[(-1.3, 0.0, 0.0), (0.0, 0.0, 0.7), (1.4, 0.0, 0.0)], [(-1.5, 3.6, 0.0), (0.1, 3.6, 0.55), (1.5, 3.8, 0.0)],
           [(-2.7, 8.4, 0.15), (0.1, 8.2, -0.10), (2.9, 8.0, 0.15)], [(-4.4, 12.4, 0.5), (0.2, 13.8, -0.05), (5.0, 12.0, 0.5)]]


def add_scapula(bones, frame, seed):
    """x points forward, y up the blade, z away from the body."""
    points = np.array(SCAPULA) * (-1, 1, 1)
    bones.grid(points, frame, BLADE, seed, outward=(0, 0, 1), hollow=np.array([[0, 0, 0], [0.2, 0.1, 0.2], [0.1, 0.6, 0.1], [0, 0.35, 0]]), far=((0, 2, 3), (0, 2)))
    bones.grid(np.array([[(-0.9, 3.2, 0.0), (-1.7, 7.4, -0.15)], [(-5.0, 4.6, 0.9), (-4.9, 6.4, 0.9)]]) * (-1, 1, 1), frame, BLADE, seed + 1, outward=(0, 0, 1))


def add_limb(bones, frame, rows, seed, far=True):
    """A bone that lies on the ground: z, x, half width, height of each cross-section."""
    ring = [[(x + w, -0.3, z), (x + 0.55 * w, h, z), (x - 0.55 * w, h, z), (x - w, -0.3, z)] for z, x, w, h in rows]
    bones.grid(ring, frame, LIMB, seed, inside=[(x, 0, z) for z, x, _, _ in rows], hollow=np.array([0.4, 0, 0, 0.4]), far=((0, len(rows) - 1), (0, 1, 3)) if far else None)
    for row, end in ((ring[0], -1), (ring[-1], 1)):
        bones.grid([[row[0], row[1]], [row[3], row[2]]], frame, LIMB, seed, outward=(0, 0, end), hollow=0.3)


# Bones of the finger, first and last place (x forward, z outward) and its breadth: the second and third are the longest.
FINGERS = [(1, (2.0, 11.3), (3.6, 13.6), 0.70), (5, (1.5, 11.5), (2.9, 18.6), 0.75), (5, (0.2, 11.6), (0.2, 19.2), 0.78), (4, (-1.1, 11.5), (-2.5, 17.6), 0.72), (3, (-2.1, 11.2), (-4.6, 15.0), 0.70)]


def add_flipper(bones, frame, seed, scatter):
    """In the plane of the ground; z runs from the shoulder outwards, x to the front edge."""
    add_limb(bones, frame, [(0.0, 0.0, 1.55, 2.5), (2.6, 0.0, 1.10, 1.7), (5.4, 0.1, 1.65, 1.5)], seed)
    add_limb(bones, frame, [(5.9, 1.1, 0.95, 1.4), (9.8, 1.2, 1.05, 1.0)], seed + 1)
    add_limb(bones, frame, [(5.5, -1.3, 1.10, 1.3), (9.6, -1.0, 0.75, 0.9)], seed + 2, far=False)
    wrist = [[(2.3, 0.15, 10.0), (0.2, 0.75, 9.9), (-1.9, 0.15, 9.8)], [(2.4, 0.10, 11.4), (0.2, 0.65, 11.6), (-2.1, 0.10, 11.3)]]
    bones.grid(wrist, frame, FINGER, seed + 9, outward=(0, 1, 0), far=((0, 1), (0, 2)), density=6)
    for i, (joints, a, b, broad) in enumerate(FINGERS):
        a, b = np.array(a), np.array(b) + scatter * np.array([wobble(i, seed, 1.0), wobble(i, seed + 1, 0.6)])
        a = a + scatter * np.array([wobble(i, seed + 2, 0.5), 0.4 * i])
        across = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * broad
        rows = []
        for share, w in ((0, 1.0), (1, 0.6)):
            x, z = a + share * (b - a)
            rows.append([(x - across[0] * w, 0.05, z - across[1] * w), (x, 0.75 - 0.40 * share, z), (x + across[0] * w, 0.05, z + across[1] * w)])
        bones.grid(rows, frame, FINGER, joints, outward=(0, 1, 0), far=((0, 1), (0, 2)) if i in (1, 2, 3) else None, density=6)


# ---------------------------------------------------------------------------------------------
# Small bones and what grows on them

def add_chevron(bones, frame, size, n):
    """A V of bone below the joint of two tail vertebrae, hanging from the origin."""
    rows = [[(x * w, -y, z - long), (x * w, -y, z + long)] for x, w, y, z, long in ((1, 1.05, 0, 0, 0.55), (0, 0, 2.0, 0.3, 0.75), (-1, 1.05, 0, 0, 0.55))]
    tip = [[(0.25, -2.0, -0.45), (0.25, -2.0, 1.05)], [(0, -3.7, 0.1), (0, -3.6, 1.5)]]
    bones.grid(np.array(rows) * size, frame, WING, 60 + n, outward=(0, 1, 0), hollow=0.2)
    bones.grid(np.array(tip) * size, frame, WING, 60 + n, outward=(1, 0, 0), hollow=0.05, far=((0, 1), (0, 1)))


def add_flat_chevron(bones, frame, size, n):
    """One that has come loose and lies on its face: the same V as a flat plate."""
    for side in (1, -1):
        arm = np.array([[(1.35, 0, 0), (0.55, 0.1, 0)], [(0.50, -2.4, 0.1), (0, -1.7, 0.1)]]) * (side, 1, 1)
        bones.grid(arm * size, frame, WING, 70 + n, outward=(0, 0, 1), far=((0, 1), (0, 1)))
    bones.grid(np.array([[(0, -1.7, 0.1), (0.50, -2.4, 0.1)], [(-0.50, -2.4, 0.1), (0.05, -4.1, 0)]]) * size, frame, WING, 70 + n, outward=(0, 0, 1))


def add_tuft(bones, at, yaw, size, n):
    """Bone-eating worms (Osedax): a tuft of red plumes, cut out of a small sheet."""
    frame = Frame(at, turn(yaw=yaw))
    bones.grid(np.array([[(-0.9, 1.7, 0), (0.9, 1.7, 0)], [(-0.9, -0.15, 0), (0.9, -0.15, 0)]]) * size, frame, TUFT, n % 4, outward=(0, 0, 1), density=9, share=f"tuft{n % 4}")


def build():
    bones = Bones()
    skull = Frame((-1.9, -0.55, -83.0), turn(yaw=-3.0, pitch=-0.6, roll=-5.0))
    add_skull(bones, skull)
    jaw = Frame((-29.0, -0.45, -88.0), turn(yaw=10.0, pitch=0.6, roll=6.0))
    add_jaw(bones, jaw)

    add_neck(bones)
    frames = []
    for n in range(COUNT):
        loose = 0.35 if n < CHEST else 1.0
        frame = frame_at(PLACE[n], wobble(n, 41, 5) * loose, wobble(n, 42, 3) * loose, wobble(n, 43, 7) * loose, (wobble(n, 44, 0.35) * loose, wobble(n, 45, 0.15) * loose, 0))
        if n == 15:    # rolled out of the line onto its side
            frame = Frame((9.6, 1.9, PLACE[n] + 1.5), turn(yaw=52, roll=-68))
        elif n == 33:
            frame = Frame(frame.at + (-4.2, -0.2, 1.0), turn(yaw=70, pitch=8, roll=15))
        elif n in (14, 16, 32):
            frame = Frame(frame.at, frame.turned @ turn(yaw=6 if n == 16 else -6, roll=7))
        frames.append(frame)
        add_vertebra(bones, n, frame)
    add_ribs(bones)

    # The right shoulder blade still leans on the ribs, the left one lies on the mud.
    lean = turn(yaw=14) @ np.array([[0, 0, 1.0], [0, 1, 0], [-1.0, 0, 0]])
    add_scapula(bones, Frame((14.8, 0.2, -31.0), turn(roll=33) @ lean), 1)
    add_scapula(bones, Frame((-14.5, 0.45, -33.5), turn(yaw=58) @ turn(pitch=-90)), 3)
    add_flipper(bones, Frame((16.8, 0.0, -29.0), turn(yaw=52)), 10, 0.0)
    add_flipper(bones, Frame((-19.5, 0.0, -26.0), turn(yaw=-68)), 30, 1.0)

    for i, n in enumerate(range(CHEST + LOIN, CHEST + LOIN + 12)):
        size = np.interp(i, [0, 3, 12], [0.95, 1.0, 0.45])
        if i in (1, 4, 6, 9, 10):  # fallen flat beside the tail
            side = 1 if i % 2 else -1
            z = PLACE[n] + 1.0
            bones_frame = Frame((spot(z)[0] + side * (5.4 - 0.25 * i), 0.25, z), turn(yaw=wobble(i, 51, 60) - 70 * side) @ turn(pitch=-88))
            add_flat_chevron(bones, bones_frame, 1.25 * size, i)
            continue
        else:
            z = PLACE[n] + PITCH[n] / 2
            bones_frame = frame_at(z, shift=(0, -0.82 * HALF_HEIGHT[n], 0))
        add_chevron(bones, bones_frame, size, i)

    for n, (at, yaw, size) in enumerate(tufts(skull, frames)):
        add_tuft(bones, at, yaw, size, n)

    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bones["body"] = body = type(model.bones["root"])("body", "root", (0, 0, 0))
    body.mesh, model.far["body"] = bones.near, bones.far
    print(f"texture filled down to row {bones.pack()}, {len(bones.charts)} charts")
    return model


def tufts(skull, frames):
    crest = both([place[0] for place in CREST])
    for k, share in ((2, 0.4), (3, 0.6), (6, 0.5), (8, 0.3)):
        yield skull(crest[k] + share * (crest[k + 1] - crest[k])), 40 * k, 0.95
    yield skull((3.0, 3.95, 17.0)), 20, 0.9
    yield skull((-2.4, 3.2, 12.0)), 80, 0.8
    yield skull((-10.4, 5.0, 38.0)), 100, 0.8
    for n in (3, 7, 12, 17, 21):
        yield frames[n]((0, 0.9 * HALF_HEIGHT[n] + SPINES[n] - 0.1, 0.4 * SPINES[n])), 37 * n, 0.8
    for n, side in ((13, 1), (18, -1), (20, 1)):
        yield frames[n]((side * (HALF_WIDTH[n] + 0.7 * WINGS[n]), 0.2, 0.2)), 53 * n, 0.8


# ---------------------------------------------------------------------------------------------
# Texture of the bones

IVORY, OLD, BROWN = (210, 198, 169), (171, 157, 130), (122, 108, 89)
DEEP, MUD = (64, 55, 46), (98, 89, 77)
MAT, MAT_YELLOW = (230, 226, 208), (212, 196, 140)
WORM, WORM_PALE = (158, 62, 54), (198, 118, 102)


def noise3(points, scale, seed=0):
    """Smooth noise 0..1 in space, with features of about `scale` units."""
    p = np.asarray(points, float) / scale + 100
    cell = np.floor(p)
    f = p - cell
    f = f * f * (3 - 2 * f)
    total = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                total = total + weight * cell_random(cell[..., 0] + dx + 397 * (cell[..., 1] + dy), cell[..., 2] + dz, seed)
    return total


def paint_bones(faces):
    mask, attrs = paintkit.bake(faces, "bone", WIDTH, HEIGHT)
    world, own = attrs[..., 0:3], attrs[..., 3:6]
    way, across, hollow, kind, seed = (attrs[..., i] for i in range(6, 11))
    is_ = lambda *kinds: np.isin(np.rint(kind), kinds)
    x, y, z = (own[..., i] for i in range(3))
    speckle = cell_random(*np.mgrid[0:HEIGHT, 0:WIDTH], 7)

    large, middle, small = noise3(world, 9.0, 1), noise3(world, 3.2, 2), noise3(world, 1.1, 3)
    grain = noise(way * 0.30 + 31 * seed, across * 2.4, 4)  # fibres run along a bone
    tone = np.clip(0.52 + 0.75 * (large - 0.5) + 0.45 * (middle - 0.5) + 0.28 * (small - 0.5) + 0.30 * (grain - 0.5), 0, 1)
    colour = paintkit.ramp(tone, [0.10, 0.42, 0.80], [BROWN, OLD, IVORY])
    colour = mix(colour, DEEP, 0.62 * np.clip(hollow + 0.25 * (middle - 0.5) * (hollow > 0.02), 0, 1))
    colour *= (0.96 + 0.08 * speckle)[..., None]

    # Pores and fine cracks along the grain, where the sea has opened the bone.
    crack = step(0.075, 0.02, np.abs(noise(way * 0.16 + 17 * seed, across * 1.5, 5) - 0.5)) * step(0.50, 0.65, noise(way * 0.22, across * 0.5 + 9 * seed, 6))
    colour = mix(colour, DEEP, 0.38 * crack * is_(SKULL, JAW, RIB, BLADE))
    colour = mix(colour, DEEP, 0.35 * (speckle > 0.93) * step(0.45, 0.62, middle) * is_(CENTRUM, CAP, WING, SPINE, LIMB))

    colour = paint_marks(colour, is_, x, y, z, seed, attrs, small)

    whole = colour.sum(axis=2) > 200  # nothing grows across the openings
    # Sediment: dark where a bone lies in the mud, and a thin film further up.
    height = world[..., 1]
    colour = mix(colour, MUD, 0.68 * step(1.3, 0.1, height + 1.3 * (middle - 0.5) + 0.5 * (small - 0.5)) * ~is_(TOOTH, TUFT))
    colour = mix(colour, MUD, 0.30 * step(0.52, 0.75, noise3(world, 6.0, 8)))

    # Mats of bacteria, white and yellowish, low down and in hollows; their edges are ragged.
    likes = 0.70 * noise3(world, 4.2, 9) + 0.26 * noise3(world, 1.5, 10) + 0.04 * speckle + 0.05 * hollow + 0.045 * step(6, 1, height)
    mat = step(0.665, 0.705, likes) * step(0.22, 0.42, small + 0.5 * speckle - 0.12) * ~is_(TOOTH, TUFT) * whole
    colour = mix(colour, mix(np.broadcast_to(np.array(MAT_YELLOW, float), colour.shape), MAT, step(0.69, 0.74, likes)), 0.72 * mat)

    # Bone-eating worms: small reddish spots in loose groups.
    group = step(0.60, 0.70, noise3(world, 4.0, 12)) * step(0.45, 0.6, noise3(world, 1.3, 13)) * ~is_(TOOTH, TUFT) * whole * (1 - mat) * step(0.3, 1.5, height)
    worm = cell_random(*np.mgrid[0:HEIGHT, 0:WIDTH], 14)
    colour = mix(colour, WORM_PALE, 0.45 * group * (worm > 0.80))
    colour = mix(colour, WORM, 0.65 * group * (worm > 0.91))

    alpha = mask.copy()
    # Fingers are cut into their bones, the wrist into its pebbles.
    joints = np.maximum(np.rint(seed), 1)
    finger = is_(FINGER) & (seed < 8)
    if finger.any():
        length = np.zeros(mask.shape)
        for face in faces:
            if face.attrs[0][9] == FINGER and not face.mirrored and face.attrs[0][10] < 8:
                reach = max(a[6] for a in face.attrs)
                ys, xs = face_box(face)
                length[ys, xs] = np.maximum(length[ys, xs], reach)
        part = way / np.maximum(length, 0.1) * joints
        gap = np.abs(part - np.rint(part)) * np.maximum(length, 0.1) / joints
        alpha &= ~(finger & (gap < 0.09) & (np.rint(part) > 0) & (np.rint(part) < joints))
        colour = np.where((finger & (gap < 0.40))[..., None], colour * 1.10, colour)
    wrist = is_(FINGER) & (seed >= 8)
    pebble = np.minimum(np.hypot(((x + 2.4) % 1.55) - 0.78, (z - 10.7) * 1.05), 9)
    alpha &= ~(wrist & (pebble > 0.80))

    tuft = is_(TUFT)
    drawn, plume = paint_tuft(x, y, np.rint(seed))
    colour = np.where(tuft[..., None], plume, colour)
    alpha &= ~tuft | drawn
    colour = np.where(is_(TOOTH)[..., None], mix(paintkit.ramp(np.clip(attrs[..., -2], 0, 1), [0, 0.25, 1], [(150, 130, 98), (206, 190, 152), (232, 224, 200)]), OLD, 0.25 * small), colour)
    # Bleeding must not close the holes that were cut.
    wide, _ = paintkit.bleed(colour, alpha, 2)
    grown = paintkit.grow(mask, 2) & ~(mask & ~alpha) & ~paintkit.grow(mask & (tuft | is_(FINGER)), 2)
    return wide, grown | alpha


def face_box(face):
    uvs = np.asarray(face.uvs)
    (x0, y0), (x1, y1) = np.floor(uvs.min(axis=0)).astype(int), np.ceil(uvs.max(axis=0)).astype(int)
    return slice(y0, y1 + 1), slice(x0, x1 + 1)


def paint_marks(colour, is_, x, y, z, seed, attrs, small):
    """What belongs to one bone only: openings, seams, sockets, growth rings."""
    skull = is_(SKULL)
    part = np.rint(seed)
    top, dish, back = skull & (part == 1), skull & (part == 3), skull & (part == 4)
    # the seams between premaxillae and maxillae, which run back into the dish
    seam = np.abs(np.abs(x) - np.interp(z, [0, 9, 20, 27, 32], [0.75, 1.9, 3.6, 3.6, 5.4]) - 0.35 * (small - 0.5))
    colour = mix(colour, DEEP, 0.50 * (top | dish) * step(0.24, 0.08, seam) * (z < 32))
    colour = mix(colour, (38, 32, 28), 0.85 * top * step(0.62, 0.25, np.abs(x)) * step(27.5, 24, z))
    # The nostrils: the left one is several times as wide as the right one.
    left, right = np.hypot((x + 1.6 + 0.22 * (z - 29.4)) / 1.15, (z - 29.4) / 1.6), np.hypot((x - 0.85) / 0.36, (z - 29.0) / 0.95)
    colour = mix(colour, (40, 33, 28), 0.92 * dish * np.maximum(step(1.45, 0.70, left + 0.4 * (small - 0.5)), step(1.4, 0.7, right)))
    # rays of bone fibres up the wall of the dish
    rays = noise(np.arctan2(x, z - 27.0) * 9, np.hypot(x, z - 27) * 0.12, 21)
    colour = colour * (1 + 0.16 * (rays - 0.5) * (dish | back) * (y > 6))[..., None]
    # the eye socket below its roof, the foramen magnum, and the seams at the back
    colour = mix(colour, (44, 37, 32), 0.80 * back * step(1.15, 0.65, np.hypot((z - 30.6) / 2.1, (y - 4.7) / 1.15)) * (np.abs(x) > 5))
    colour = mix(colour, (30, 25, 22), 0.95 * back * step(1.15, 0.85, np.hypot(x / 1.15, (y - 6.5) / 1.2)) * (z > 40))
    ridge = np.abs(np.abs(x) - 6.9 - 0.5 * (small - 0.5))
    colour = mix(colour, DEEP, 0.35 * back * step(0.25, 0.08, ridge) * (z > 38) * (y > 5))

    jaw = is_(JAW) & (part == 1)
    colour = mix(colour, DEEP, 0.55 * jaw * step(0.30, 0.10, np.abs(x)) * (y > 1.0))  # the seam of the two halves
    row = np.hypot(((z - 0.9) % (20.4 / (TEETH - 1)) + 0.5) % (20.4 / (TEETH - 1)) - 0.5, np.abs(x) - 0.74 * np.interp(z, [r[0] for r in ROD], [r[1] for r in ROD]))
    colour = mix(colour, (52, 43, 36), 0.65 * jaw * step(0.62, 0.42, row) * (y > 1.0))

    cap = is_(CAP)
    n = np.clip(part, 0, COUNT - 1).astype(int)
    wide, high = np.where(part >= 50, np.where(part == 50, 3.5, 2.8), HALF_WIDTH[n]), np.where(part >= 50, np.where(part == 50, 2.5, 2.0), HALF_HEIGHT[n])
    from_middle = np.hypot(x / wide, y / high)
    colour = np.where(cap[..., None], colour * (0.80 + 0.30 * step(0.35, 0.95, from_middle) - 0.10 * (np.abs(from_middle - 0.62) < 0.07))[..., None], colour)
    colour = mix(colour, DEEP, 0.40 * cap * step(0.22, 0.10, from_middle))
    # A drum is narrowest in the middle, with a lip at both ends.
    drum = is_(CENTRUM)
    colour = np.where(drum[..., None], colour * (0.84 + 0.26 * np.clip(np.abs(z) / (0.40 * np.where(part >= 50, 3.0, PITCH[n])), 0, 1) ** 2)[..., None], colour)
    # the canal of the spinal cord, seen from the front and the back below the spine
    spine = is_(SPINE)
    colour = mix(colour, (34, 28, 25), 0.85 * spine * step(1.1, 0.8, np.hypot(x / (0.36 * wide), (y - 0.95 * high) / 0.75)))
    return colour


def paint_tuft(x, y, number):
    """Thin stalks that part into plumes."""
    drawn, colour = np.zeros(x.shape, bool), np.zeros((*x.shape, 3))
    for i in range(6):
        r = lambda k: cell_random(number * 11 + i, k, 23)
        foot, lean, high = -0.35 + 0.14 * i, (r(1) - 0.5) * 0.9 + 0.13 * (i - 2.5), 0.70 + 0.80 * r(2)
        middle = foot + lean * np.clip(y, 0, None) * 0.8
        stalk = (np.abs(x - middle) < 0.075) & (y < high)
        plume = (np.abs(x - middle) < 0.10 + 0.10 * (y > high - 0.32)) & (y > high - 0.55) & (y < high)
        shown = stalk | plume
        shade = np.where(plume[..., None], np.where((y > high - 0.2)[..., None], (206, 116, 100), (176, 66, 58)), (188, 134, 118))
        colour = np.where((shown & ~drawn)[..., None], shade, colour)
        drawn |= shown
    return drawn, colour


# ---------------------------------------------------------------------------------------------
# The first days: the skin of the living whale, opened by sharks and hagfish

SLOUGHED, BLUBBER, BLUBBER_EDGE, MUSCLE = (176, 171, 164), (217, 207, 180), (188, 172, 145), (100, 54, 48)
# Torn places on the flank: share of the length, height there, reach along the body and around it in units, share of it that is open to the muscle
TORN = [(0.455, 0.055, 9.5, 5.2, 0.42), (0.330, 0.120, 5.0, 3.6, 0.0), (0.560, 0.120, 4.2, 5.0, 0.0), (0.640, 0.050, 7.5, 3.8, 0.38), (0.265, 0.045, 4.2, 3.0, 0.0),
        (0.790, 0.105, 6.0, 3.2, 0.32), (0.385, 0.168, 4.6, 2.8, 0.0), (0.130, 0.105, 3.6, 3.0, 0.0), (0.710, 0.140, 3.2, 2.4, 0.0), (0.885, 0.108, 3.4, 2.2, 0.0)]
BITES = 52
# on the blunt front, where both sides have texels of their own: sideways, height, radius
FRONT_BITES = [(-3.4, 20.5, 0.80), (-2.2, 21.6, 0.50), (3.9, 17.4, 0.62), (1.2, 24.6, 0.55), (-4.6, 15.2, 0.50), (5.4, 21.8, 0.45)]


def carcass():
    """The texture of the female, changed by the place of each texel on the animal, so that wounds run on across the seams."""
    whale = sperm_whale.build().faces()
    colour = paintkit.bleed(*sperm_whale.paint(whale, sperm_whale.HER, False), 0)[0]
    alpha = np.zeros((sperm_whale.HEIGHT, sperm_whale.WIDTH), bool)
    place = np.zeros((*alpha.shape, 4))  # distance from the middle, height, length, and the true side for the front
    for face in whale:
        face.attrs = [(abs(x), y, z, x) for x, y, z in face.points]
    masks = {}
    for island in sorted({face.island for face in whale}):
        mask, attrs = paintkit.bake(whale, island, *alpha.shape[::-1])
        masks[island] = mask
        place[mask] = attrs[mask]
        alpha |= mask
    sideways, place = place[..., 3], place[..., :3]
    skin = alpha & ~masks["eye"] & ~masks["teeth"] & ~masks["floor"]

    broad, middle, small = noise3(place, 14.0, 31), noise3(place, 4.0, 32), noise3(place, 1.2, 33)
    # Pale, bluish grey, blotched where the blood has drained or settled.
    grey = colour @ (0.35, 0.40, 0.25)
    dead = mix(colour, grey[..., None] * (1.01, 1.01, 0.99), 0.55) * 0.80 + np.array((50, 51, 50))
    dead *= (0.90 + 0.20 * broad)[..., None]
    # The outer skin comes off in shreds along the body: paler places, here and there with a dark, curled edge. Both sides
    # are alike, so nothing may cross the middle of the back, the belly or the front: it would become a figure.
    long = place * (1, 1, 0.55)
    peel = 0.50 * noise3(long, 5.0, 34) + 0.32 * noise3(long, 2.0, 38) + 0.18 * small
    x, y, z = (place[..., i] for i in range(3))
    clear = np.maximum(step(1.5, 6.0, x), 0) * step(-83.5, -70, z)
    peel = peel - 0.14 * (1 - clear)
    bared = step(0.555, 0.590, peel)
    dead = mix(dead, np.multiply(SLOUGHED, 1.0) * (0.86 + 0.16 * middle + 0.12 * small)[..., None], 0.62 * bared * (0.55 + 0.45 * step(0.3, 0.6, middle)))
    dead *= (1 - 0.20 * step(0.020, 0.004, np.abs(peel - 0.552)) * step(0.48, 0.62, noise3(place, 2.6, 39)))[..., None]

    # How far outside each wound a texel lies, in units; the smallest counts. A torn place is where many mouths have been
    # at work: bites side by side round a middle part, which gives it a scalloped edge.
    depth, open_ = np.full(alpha.shape, np.inf), np.full(alpha.shape, np.inf)
    rough, rims = 0.55 * (small - 0.5), np.zeros(alpha.shape)
    for number, (d, height, reach, wide, inner) in enumerate(TORN):
        at = sperm_whale.HER.beside(d, height)[0]
        off = place - at
        round_ = np.hypot(off[..., 0], off[..., 1]) * np.sign(off[..., 1])
        way = np.hypot(off[..., 2] / reach, round_ / wide)
        depth = np.minimum(depth, (way - 0.72) * wide + 1.6 * (middle - 0.5) + rough)
        count = int(5 + 1.5 * reach)
        for i in range(count):
            r = lambda k: float(cell_random(i + 40 * number, k, 40))
            angle = 2 * np.pi * (i + 0.7 * r(0)) / count
            out = 0.40 + 0.62 * r(1)
            bite = np.hypot(off[..., 2] - out * reach * np.cos(angle), round_ - out * wide * np.sin(angle))
            size = 0.70 + 1.60 * r(2) ** 1.5
            depth = np.minimum(depth, bite - size + 0.4 * rough)
            rims = np.maximum(rims, step(0.24, 0.05, np.abs(bite - size + 0.4 * rough)) * (0.4 + 0.6 * r(3)))
        if inner:
            aside = np.hypot((off[..., 2] - 0.22 * reach * (-1) ** number) / reach, (round_ + 0.16 * wide) / wide)
            open_ = np.minimum(open_, (aside + 0.75 * (noise3(place, 2.6, 36) - 0.5) + 0.30 * (small - 0.5) - inner) * wide)  # it lies off the middle
    spots = np.argwhere(masks["skin"] | masks["fluke"] | masks["flipper"] | masks["jaw"])
    for i in range(BITES):
        r = lambda k: float(cell_random(i, k, 35))
        # single ones, and groups round a place
        at = place[tuple(spots[int(r(0) * len(spots))])]
        for n in range(1 + int(6 * r(1) ** 3)):
            centre = at + (0, 5.0 * (r(4 + 3 * n) - 0.5), 9.0 * (r(5 + 3 * n) - 0.5)) if n else at
            radius = 0.34 + 0.62 * r(6 + 3 * n) ** 1.5
            depth = np.minimum(depth, np.linalg.norm(place - centre, axis=2) - radius)
    for side, height, radius in FRONT_BITES:
        depth = np.where(masks["front"], np.minimum(depth, np.hypot(sideways - side, y - height) - radius), depth)

    inside = depth < 0
    fibres = noise(z * 0.55 + 0.4 * y, (y - 0.6 * x) * 1.3, 41)
    fat = np.multiply(BLUBBER, 1.0) * (0.88 + 0.12 * middle + 0.07 * small + 0.07 * fibres)[..., None]
    fat = mix(fat, (206, 170, 148), 0.45 * step(0.52, 0.72, noise3(place, 2.4, 42)) * step(-0.5, -1.4, depth))  # stained by old blood
    fat = mix(fat, BLUBBER_EDGE, 0.80 * step(-0.45, -0.10, depth))
    fat = mix(fat, BLUBBER_EDGE, 0.26 * rims)  # the ridge that is left between two bites
    flesh = np.multiply(MUSCLE, 1.0) * (0.80 + 0.40 * fibres)[..., None]
    fat = mix(fat, np.multiply(BLUBBER_EDGE, 0.94), 0.7 * step(0.7, 0.0, open_))
    fat = mix(fat, flesh, 0.90 * step(0.10, -0.10, open_))
    # round a wound the skin is frayed and bleached, and dark right at the cut
    dead = mix(dead, SLOUGHED, 0.45 * step(1.3, 0.3, depth + 1.6 * (small - 0.5)))
    dead *= (1 - 0.32 * step(0.30, 0.02, depth) * ~inside)[..., None]
    dead = np.where(inside[..., None], fat, dead)
    colour = np.where(skin[..., None], dead, colour * 0.90 + np.array((14, 14, 12)))

    # a clouded eye
    mask, attrs = paintkit.bake(sperm_whale.build().faces(), "eye", *alpha.shape[::-1])
    a, b = attrs[..., 0], attrs[..., 1]
    lid = sperm_whale.paint_eye(attrs) * 0.85 + np.array((30, 31, 31))
    opening, ball = np.hypot(a / 0.66, (b + 0.03) / 0.42), np.hypot(a / 0.40, (b + 0.03) / 0.40)
    lid = mix(lid, (150, 152, 148), step(1.08, 0.95, opening))
    lid = mix(lid, (178, 186, 188), 0.9 * step(1.05, 0.7, ball) * (opening < 1.0))
    lid = mix(lid, (138, 148, 154), 0.6 * step(0.62, 0.35, ball))
    colour = np.where(mask[..., None], lid, colour)
    return paintkit.bleed(colour, alpha, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["bones", "carcass"])
    args = parser.parse_args()
    if args.only != "carcass":
        fall = build()
        print(f"{len(fall.faces())} faces, {fall.far_faces()} from afar")
        every = np.array([p for face in fall.faces() for p in face.points])
        print("from", every.min(axis=0).round(1), "to", every.max(axis=0).round(1))
        write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fall.json(bounds=(14, 4, 1.0)))
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint_bones(fall.faces()))
    if args.only != "bones":
        paintkit.save(ASSETS / "textures/entity/whale_carcass.png", *carcass())
