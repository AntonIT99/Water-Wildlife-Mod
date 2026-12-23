"""Australian box jellyfish (Chironex fleckeri), a bell of 20 cm: a high, four-sided box of clear, bluish jelly with a rounded top. A
milkier inner bell shines through its walls, with leaf-like gonads and, below the top, the bright seams of four stomach pouches. From each lower corner grows
a pedalium, a fleshy hand whose fingers carry flat, pale, cross-banded tentacles; in the middle of each side sits a small dark eye.

    python tools/species/australian_box_jellyfish.py
"""
import math

import numpy as np

from animkit import sine
from jellykit import Jelly, turned
from meshkit import Mesh
from paintkit import bake, bleed, cell_random, mix, noise, step

NAME, DIAMETER, PICTURE = "australian_box_jellyfish", 3.2, (128, 256)
DENSITY = 84  # texels to the diameter

# From the top down: radius, height, and how square the bell is there (0 to 1).
OUTER = [(0.0, 0.97, 0.3), (0.24, 0.94, 0.3), (0.42, 0.81, 0.5), (0.49, 0.60, 0.75), (0.50, 0.30, 0.8), (0.485, 0.0, 0.8)]
INNER = [(0.0, 0.84, 0.4), (0.29, 0.77, 0.5), (0.41, 0.53, 0.7), (0.42, 0.05, 0.7)]
VELARIUM = [(0.455, 0.015, 0.7), (0.29, -0.015, 0.4)]
# A side and one blunt corner make a quarter of the outer bell; all four quarters look the same.
SIDE, SIDE_FAR, HALVES, WHOLE = (-38, -13, 13, 38, 52), (-38, 38, 52), (-45, 0, 45), (-45, 45)

# Where the parts lie on the texture: middle of the side and top edge for the bells, else x, y, width, height.
OUTER_AT, INNER_AT, VELARIUM_AT = (38, 1), (36, 118), (36, 222)
STALK, CLAW, MOUTH = (76, 222, 16, 30), (95, 222, 25, 14), (82, 1, 14, 34)
THREADS = [(100 + 5 * i, 1, 3, 219) for i in range(5)]

# The hand: height, distance outwards, half its width and half its thickness at the wrist, the palm and the fingertips.
HAND = [(0.13, -0.045, 0.045, 0.028), (-0.06, 0.02, 0.055, 0.036), (-0.17, 0.05, 0.078, 0.045), (-0.26, 0.08, 0.120, 0.095)]
FINGERS = 5
JOINTS = np.array([0, 0.9, 2.3, 4.2, 6.8, 9.7])
# Each corner has the same tentacles in another order: how far each reaches, as a share of the longest.
FRONT, BACK = (1.0, 0.64, 0.86, 0.53, 0.77), (0.58, 0.91, 0.68, 0.5)


def way_down(rings):
    """How far below the top each ring lies, along the surface."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(rings)[:, :2], axis=0).T))])


class BoxJelly(Jelly):
    """The kit's bell is painted on one disc, which would draw the walls of so high a bell out sideways. Here a side is unrolled
    on its own instead, and the four sides share it."""

    def _bell(self):
        near, self.model.far["bell"] = self.model.mesh("bell"), Mesh()
        self.gore(near, OUTER, SIDE, OUTER_AT, "bell")
        self.gore(self.model.far["bell"], OUTER, SIDE_FAR, OUTER_AT, "bell", kept=(0, 1, 2, 3, 5))

    def gore(self, mesh, rings, azimuths, at, island, kept=None):
        """Four equal quarters of a bell, over all `rings` or those `kept`. Painters get the way down (in diameters) and the azimuth of each texel."""
        kept = list(kept or range(len(rings)))
        way, rings, angles = way_down(rings)[kept], np.asarray(rings, float)[kept], np.radians(azimuths)
        points = np.array([[self.corner(*ring, a) for a in angles] for ring in rings])
        around = np.concatenate([np.zeros((len(rings), 1)), np.cumsum(np.linalg.norm(np.diff(points, axis=1), axis=2), axis=1)], axis=1)
        around -= np.array([[np.interp(0.0, angles, line)] for line in around])
        inside = np.array([0.0, rings[-1, 1] - 0.2, 0.0])
        for quarter in range(4):
            for i in range(len(rings) - 1):
                for k in range(len(angles) - 1):
                    corners = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
                    mesh.add([turned(points[c], quarter * math.pi / 2) * DIAMETER for c in corners],
                             [(at[0] + around[c] * DENSITY, at[1] + way[c[0]] * DENSITY) for c in corners], inside=inside * DIAMETER,
                             island=island, attrs=[(way[r], angles[c]) for r, c in corners], mirrored=quarter > 0)

    @staticmethod
    def corner(radius, height, square, azimuth):
        """A point of a rounded square; as wide as it is on the average of side and diagonal."""
        power = 2 + 6 * square
        radius *= (abs(math.cos(azimuth)) ** power + abs(math.sin(azimuth)) ** power) ** (-1 / power) / (1 + 0.5 * (2 ** (0.5 - 1 / power) - 1))
        return np.array([radius * math.sin(azimuth), height, -radius * math.cos(azimuth)])

    def hand(self, k):
        """The pedalium of one corner: a stalk of four sides that opens into two rows of fingers."""
        azimuth, name = math.radians(45 + 90 * k), f"pedalium_{k}"
        pivot = np.array([0.0, 0.05, -0.50]) * DIAMETER
        near = self.model.bone(name, "bell", turned(pivot, azimuth))
        far = self.model.far[name] = Mesh()
        self.rest[name] = math.degrees(azimuth)
        base = turned(pivot, azimuth) - (0, pivot[1], 0)
        x, y, wide, high = STALK
        level = [y + high * (HAND[0][0] - part[0]) / (HAND[0][0] - HAND[2][0]) for part in HAND[:3]]

        def corners(part):
            height, out, half, thick = part
            return [base + np.array([side * half, height, -out - row * thick]) * DIAMETER for side, row in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        rings = [corners(part) for part in HAND]
        for i in range(2):
            middle = np.mean(rings[i] + rings[i + 1], axis=0)
            for s in range(4):
                e = (s + 1) % 4
                near.add([rings[i][s], rings[i][e], rings[i + 1][e], rings[i + 1][s]],
                         [(x, level[i]), (x + wide, level[i]), (x + wide, level[i + 1]), (x, level[i + 1])], inside=middle, island=name)
        cx, cy, cw, ch = CLAW
        for s in (0, 2):
            near.add([rings[2][s], rings[2][s + 1], rings[3][s + 1], rings[3][s]], [(cx, cy), (cx + cw, cy), (cx + cw, cy + ch), (cx, cy + ch)], island=name)
        # From afar one sheet each way.
        for a, b in (((-1, 0), (1, 0)), ((0, 1), (0, -1))):
            place = lambda part, end: base + np.array([end[0] * part[2], part[0], -part[1] - end[1] * part[3]]) * DIAMETER
            far.add([place(HAND[0], a), place(HAND[0], b), place(HAND[3], b), place(HAND[3], a)], [(x, y), (x + wide, y), (x + wide, y + high), (x, y + high)], island=name)

    def tentacles(self, k):
        """Two rows of tentacles, one below each row of fingers."""
        height, out, half, thick = HAND[3]
        for row, (reach, sign, turns) in enumerate(((FRONT, 1, (15, -30, 65, -10, 40)), (BACK, -1, (80, -20, 35, 100)))):
            fingers = np.arange(FINGERS) if row == 0 else np.array([0, 1, 3, 4])
            strips = []
            for i, finger in enumerate(fingers):
                side = (2 * (finger + 0.5) / FINGERS - 1) * half
                strips.append(dict(box=THREADS[(i + 2 * k + 3 * row) % len(THREADS)], widths=(0.028, 0.040, 0.037, 0.033, 0.028, 0.022), side=side,
                                   turn=turns[(i + k) % len(turns)], drift=2.2 * side, spread=0.30 * sign + 0.12 * math.sin(2.3 * i + k), end=reach[(i + k) % len(reach)]))
            name = f"tentacles_{k}{'ab'[row]}"
            bones = self.chain(name, 45 + 90 * k, 0.50 + out + sign * thick, height + 0.012, JOINTS, strips)
            # The kit draws a straight line from afar, which on this length would be far from the bent one.
            kept = [i for i in range(len(strips)) if reach[(i + k) % len(reach)] in (1.0, 0.86, 0.53, 0.91, 0.5)]
            for i, bone in enumerate(bones):
                simple = self.model.far[bone] = Mesh()
                fixed = np.array(self.model.bones[bones[0]].pivot)
                for number in kept:
                    quad = self._ribbon({**strips[number], "widths": 1.25 * np.array(strips[number]["widths"])}, JOINTS * DIAMETER, i)
                    if quad:
                        simple.add([fixed + p for p in quad[0]], quad[1], island=name)


def build():
    jelly = BoxJelly(NAME, DIAMETER, [ring[:2] for ring in OUTER], PICTURE, (0, 0, 1), lobes_from=len(OUTER) - 1)
    model = jelly.model
    jelly.gore(model.bone("inner", "bell", (0, 0, 0)), INNER, HALVES, INNER_AT, "inner")
    model.far["inner"] = Mesh()
    jelly.gore(model.far["inner"], INNER, WHOLE, INNER_AT, "inner", kept=(0, 1, 3))
    jelly.gore(model.bone("velarium", "bell", (0, VELARIUM[0][1] * DIAMETER, 0)), VELARIUM, HALVES, VELARIUM_AT, "velarium")
    model.far["velarium"] = Mesh()
    mouth = model.bone("manubrium", "bell", (0, 0.82 * DIAMETER, 0))
    model.far["manubrium"] = Mesh()
    x, y, wide, high = MOUTH
    for a in (0.0, math.pi / 2):
        mouth.add([turned((s * 0.083, h, 0), a) * DIAMETER for s, h in ((-1, 0.82), (1, 0.82), (1, 0.42), (-1, 0.42))],
                  [(x, y), (x + wide, y), (x + wide, y + high), (x, y + high)], island="manubrium")
    for k in range(4):
        jelly.hand(k)
    for k in range(4):
        jelly.tentacles(k)
    return jelly


def paint(jelly):
    colour, alpha = jelly.canvas()
    faces = jelly.model.faces()
    texels = np.arange(PICTURE[0])[None] + 0.5

    def surface(island, painter):
        mask, values = bake(faces, island, *PICTURE)
        shade, cover = painter(values[..., 0], values[..., 1])
        both, wide = bleed(np.dstack([shade, cover]), mask)
        colour[wide], alpha[wide] = both[wide][:, :3], both[wide][:, 3]

    def outer(way, azimuth):
        # The jelly is thickest along the corners and at the rim; there it draws the box, and the sides stay clear.
        low, across = way / way_down(OUTER)[-1], (texels - OUTER_AT[0]) / DENSITY
        pillar = np.abs(np.abs(np.degrees(azimuth)) - 45)
        corner, ridge = step(16, 5, pillar) * step(0.12, 0.45, low), step(3.2, 1.5, pillar) * step(0.2, 0.5, low)
        rim = step(0.955, 0.975, low)
        shade = mix(np.zeros((*way.shape, 3)) + (190, 220, 246), (232, 244, 255), np.maximum(corner, 0.6 * step(0.35, 0.0, low)))
        lines = step(0.10, 0.03, np.abs(np.sin(38 * across + 1.5 * np.sin(5 * way)))) * step(0.35, 0.6, low)
        cover = 50 + 22 * step(0.4, 0.0, low) + 50 * corner + 50 * ridge + 90 * rim + 14 * lines + 12 * (noise(across * 11, way * 7) - 0.5)
        # The eye sits in a niche above the margin, below a clear scale of jelly.
        down, off = (low - 0.90) * way_down(OUTER)[-1] * DENSITY, np.abs(across * DENSITY)
        niche = step(5.0, 4.0, np.hypot(off, down)) * step(2.4, 3.4, np.hypot(off, down)) * (down < 2.5)
        eye = (off < 1.1) & (np.abs(down) < 1.1)
        shade = mix(shade, (246, 250, 255), np.maximum(rim, 0.8 * niche))
        cover = np.maximum(cover, 125 * niche)
        shade[eye], cover[eye] = (84, 48, 30), 245
        return shade, cover

    def inner(way, _):
        low, across = way / way_down(INNER)[-1], (texels - INNER_AT[0]) / DENSITY
        shade = mix(np.zeros((*way.shape, 3)) + (206, 232, 255), (236, 244, 255), noise(across * 9, way * 5, 2))
        # Folds run down the wall, and gather milky in the corners.
        border = 0.45 - np.abs(across)
        folds = step(0.62, 0.85, noise(across * 24, way * 2.2, 4)) * step(0.40, 0.55, low)
        cover = 34 + 40 * folds + 30 * step(0.16, 0.02, border) * step(0.4, 0.6, low)
        half = [np.linalg.norm(BoxJelly.corner(*ring, math.pi / 4) - BoxJelly.corner(*ring, 0.0)) for ring in INNER]
        # Four pouches of the stomach: together a milky roof with bright seams, which meet above the mouth tube.
        side = np.interp(way, way_down(INNER), half) - np.abs(across)
        floor = 0.41 + 0.045 * np.cos(across * 16) - way
        pouch = (side > 0.0) & (floor > 0.0)
        seam = pouch & ((side < 0.022) | (floor < 0.026 + 0.03 * noise(across * 12, 0 * way, 6)))
        # Gonads hang from both corners of a side like feathered leaves.
        leaf = 0.20 * np.sin(np.pi * step(0.44, 0.97, low)) ** 0.7
        vein = np.abs(np.sin((way - border * 0.8) * DENSITY * np.pi / 5)) > 0.45
        gonad = (border < leaf * (0.82 + 0.18 * vein)) & (low > 0.44) & (low < 0.97)
        shade = mix(shade, (252, 250, 246), np.maximum(seam, 0.85 * gonad))
        cover = np.maximum(cover, np.maximum(np.where(seam, 165, 74 * pouch), gonad * np.where(vein, 112, 78)))
        return shade, cover + 40 * step(0.965, 0.985, low)

    def velarium(way, azimuth):
        return np.zeros((*way.shape, 3)) + (222, 234, 248), 76 + 44 * (np.abs(np.sin(8 * azimuth)) < 0.25) + 80 * step(0.13, 0.15, way)

    surface("bell", outer)
    surface("inner", inner)
    surface("velarium", velarium)

    # The hand: clear jelly around a milky canal, getting whiter towards the fingers.
    at, u, v = jelly.box_map(STALK)
    off = np.abs(2 * u - 1)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (196, 216, 240), (240, 242, 250), np.maximum(step(0.45, 0.2, off), 0.7 * v))
    alpha[at] = 84 + 40 * v + 50 * step(0.45, 0.2, off) + 34 * step(0.8, 0.95, off)
    at, u, v = jelly.box_map(CLAW)
    finger = np.abs(2 * ((u * FINGERS) % 1) - 1)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (222, 236, 252), (252, 250, 246), v)
    alpha[at] = np.where((finger < 0.7) | (v < 0.3), 110 + 80 * v, 0)

    # The mouth tube is clear between its seams, and ends in four lips.
    at, u, v = jelly.box_map(MOUTH)
    off = np.abs(2 * u - 1)
    wide = np.interp(v, [0.0, 0.25, 0.7, 1.0], [1.0, 0.5, 0.42, 0.95])
    colour[at] = (246, 246, 252)
    alpha[at] = np.where(off < wide, 80 + 90 * step(0.35, 0.1, np.abs(off - wide)) + 30 * v, 0) * (1 - (v > 0.88) * (off < 0.3))

    # Tentacles are flat ribbons banded across by their stinging cells, from bluish white to cream, some of them violet.
    tones = [((236, 244, 255), (255, 252, 250)), ((246, 246, 246), (255, 248, 228)), ((220, 210, 250), (240, 232, 255)),
             ((234, 242, 255), (255, 249, 232)), ((236, 236, 250), (254, 246, 232))]
    for number, box in enumerate(THREADS):
        at, u, v = jelly.box_map(box)
        row = (v * box[3]).astype(int)
        band = row % 3 == 0
        colour[at] = mix(np.zeros((*u.shape, 3)) + tones[number][0], tones[number][1], step(0.0, 0.25, v) * (0.8 + 0.2 * cell_random(row // 9, 0, number))) * np.where(band, 0.92, 1.0)[..., None]
        alpha[at] = 220 - 30 * band - 40 * v - 20 * (np.abs(u - 0.5) > 0.3)
    return colour, alpha


def animate(jelly, squeeze):
    clips = jelly.animations(period=0.8, squeeze=squeeze, sway=3, trail=4, shown=1.2 + HAND[3][0])
    height, out, _, thick = HAND[3]
    for key, clip in clips.items():
        keys = clip.bones["bell"]["scale"]
        times, scales = np.array([float(t) for t in keys]), np.array(list(keys.values()))
        bell = lambda p: np.array([np.interp((p % 1.0) * clip.length, times, scales[:, i]) for i in range(3)])
        beating = key != "flop"
        drawn = lambda p: (1 - bell(p)[0]) / squeeze
        # The bell is stiff: what narrows the opening is the muscle of its inner wall, with the shelf it carries.
        if beating:
            clip.track("inner", "scale", lambda p: (1 - 0.07 * drawn(p), 1, 1 - 0.07 * drawn(p)))
            clip.track("velarium", "scale", lambda p: (1, 1 + 2.5 * drawn(p), 1))
            clip.rotate("manubrium", lambda p: (4 * sine(p), 0, 4 * sine(p, 1, 90)))
        for k in range(4):
            azimuth, name = math.radians(45 + 90 * k), f"pedalium_{k}"
            pivot = np.array(jelly.model.bones[name].pivot)
            swing = (lambda p: 13 * drawn(p - 0.015) - 5) if beating else (lambda p: -75)
            clip.rotate(name, lambda p: (swing(p), 0, 0))
            for row in "ab":
                # Both on the page and on land a tentacle is drawn in to a tenth, so that small bends become deep ones.
                for i in range(len(JOINTS) - 1):
                    lag = 75 * i + 80 * k + (40 if row == "b" else 0)
                    if key == "book":
                        clip.rotate(f"tentacles_{k}{row}_{i}", lambda p: (0.8 * sine(p, 1, lag + 50), 0, 1.3 * sine(p, 1, lag)))
                    elif key == "flop" and i:
                        clip.hold(f"tentacles_{k}{row}_{i}", "rotation", (0, 0, 3.5 * math.sin(2.1 * i + 1.7 * k)))
            # Tentacles must not grow and shrink with the bell, so they do not hang on it; they follow the fingertips, on land too.
            for row, sign in (("a", 1), ("b", -1)):
                bone = f"tentacles_{k}{row}_0"
                fixed = np.array(jelly.model.bones[bone].pivot)

                def follow(p):
                    x, y, z = turned(fixed - pivot, -azimuth)
                    a = math.radians(swing(p))
                    tip = pivot + turned((x, y * math.cos(a) + z * math.sin(a), z * math.cos(a) - y * math.sin(a)), azimuth)
                    dx, dy, dz = tip * bell(p) - fixed
                    return -dx, dy, dz
                clip.track(bone, "position", follow)
                if not beating:
                    # Flat on the ground, the row that stood furthest out must not stick up.
                    clip.hold(bone, "rotation", (-89, 14 * math.sin(2.4 * k + sign), 0))
                    clip.hold(bone, "scale", (1, 0.9 / JOINTS[-1], 0.12))
    return clips


if __name__ == "__main__":
    box = build()
    box.write(*paint(box), animate(box, 0.15))
