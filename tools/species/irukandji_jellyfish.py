"""Irukandji jellyfish (Carukia barnesi), a bell of 2 cm: a high, thimble-shaped box of clear jelly, strewn with pale to reddish warts of
stinging cells. The folds of its muscle and the stomach with a short mouth tube shine through. From each lower corner grows one narrow,
unbranched pedalium with a single thin tentacle, ringed like a string of beads; in the middle of each side sits an eye in its niche.

    python tools/species/irukandji_jellyfish.py
"""
import math

import numpy as np

from animkit import sine
from jellykit import Jelly, turned
from meshkit import Mesh
from paintkit import bake, bleed, cell_random, mix, noise, step

NAME, DIAMETER, PICTURE = "irukandji_jellyfish", 0.32, (128, 256)
DENSITY = 60  # texels to the diameter

# From the top down: radius, height, and how square the bell is there (0 to 1).
OUTER = [(0.0, 1.25, 0.1), (0.21, 1.20, 0.15), (0.365, 1.05, 0.3), (0.445, 0.80, 0.45), (0.49, 0.38, 0.55), (0.50, 0.0, 0.6)]
INNER = [(0.0, 1.10, 0.2), (0.27, 1.00, 0.35), (0.385, 0.70, 0.5), (0.44, 0.04, 0.6)]
VELARIUM = [(0.465, 0.01, 0.6), (0.30, -0.02, 0.4)]
# A side and one blunt corner make a quarter of the outer bell; all four quarters look the same.
SIDE, SIDE_FAR, HALVES, WHOLE = (-36, 0, 36, 54), (-36, 36, 54), (-45, 0, 45), (-45, 45)

# Where the parts lie on the texture: middle of the side and top edge for the bells, else x, y, width, height.
OUTER_AT, INNER_AT, VELARIUM_AT = (31, 2), (31, 104), (31, 192)
STALK, MOUTH = (102, 2, 16, 40), (102, 48, 16, 28)

# The pedalium: height, distance outwards from its root, half its width and half its thickness, from the bell to the tentacle.
STEM = [(0.075, -0.045, 0.100, 0.040), (-0.10, 0.015, 0.058, 0.034), (-0.32, 0.075, 0.036, 0.026)]
REACH = 12.5  # of the tentacles below the bell

# A tentacle is made of equal lengths of large and small rings. Each of its bones shows a column of its own, so that the texels stay square.
PERIOD, PERIODS, CORD = 16, np.array([0, 3, 8, 18, 30, 42]), 5
JOINTS = PERIODS / PERIODS[-1] * (REACH + STEM[2][0] + 0.012)
COLUMNS = [(65 + 7 * i, 2) for i in range(5)]
WIDTHS = (0.082, 0.090, 0.090, 0.086, 0.080, 0.070)
TURNS = (20, 65, 5, 50)
# While it is drawn in, only the first two bones of a tentacle are seen, so that its beads stay as large as those of a contracted one.
SHOWN = 2


def way_down(rings):
    """How far below the top each ring lies, along the surface."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(rings)[:, :2], axis=0).T))])


def corner(radius, height, square, azimuth):
    """A point of a rounded square; as wide as it is on the average of side and diagonal."""
    power = 2 + 6 * square
    radius *= (abs(math.cos(azimuth)) ** power + abs(math.sin(azimuth)) ** power) ** (-1 / power) / (1 + 0.5 * (2 ** (0.5 - 1 / power) - 1))
    return np.array([radius * math.sin(azimuth), height, -radius * math.cos(azimuth)])


ROOT = corner(*OUTER[-1], math.pi / 4)
ROOT = math.hypot(ROOT[0], ROOT[2]) - 0.02  # how far from the axis the pedalia are fixed


class IrukandjiJelly(Jelly):
    """The kit's bell is painted on one disc, which would draw the walls of so high a bell out sideways. Here a side is unrolled
    on its own instead, and the four sides share it."""

    def _bell(self):
        near, self.model.far["bell"] = self.model.mesh("bell"), Mesh()
        self.gore(near, OUTER, SIDE, OUTER_AT, "bell")
        self.gore(self.model.far["bell"], OUTER, SIDE_FAR, OUTER_AT, "bell", kept=(0, 1, 3, 5))

    def gore(self, mesh, rings, azimuths, at, island, kept=None):
        """Four equal quarters of a bell, over all `rings` or those `kept`. Painters get the way down (in diameters) and the azimuth of each texel."""
        kept = list(kept or range(len(rings)))
        way, rings, angles = way_down(rings)[kept], np.asarray(rings, float)[kept], np.radians(azimuths)
        points = np.array([[corner(*ring, a) for a in angles] for ring in rings])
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

    def pedalium(self, k):
        """A tapering stalk of three sides, flat outwards and with its keel towards the axis of the bell."""
        azimuth, name = math.radians(45 + 90 * k), f"pedalium_{k}"
        pivot = np.array([0.0, 0.03, -ROOT]) * DIAMETER
        near = self.model.bone(name, "bell", turned(pivot, azimuth))
        far = self.model.far[name] = Mesh()
        self.rest[name] = math.degrees(azimuth)
        base = turned(pivot, azimuth) - (0, pivot[1], 0)
        x, y, wide, high = STALK
        level = [y + high * (STEM[0][0] - part[0]) / (STEM[0][0] - STEM[-1][0]) for part in STEM]
        place = lambda part, side, row: base + np.array([side * part[2], part[0], -part[1] - row * part[3]]) * DIAMETER
        rings = [[place(part, *end) for end in ((-1, 0.6), (1, 0.6), (0, -1.2))] for part in STEM]
        for i in range(len(STEM) - 1):
            middle = np.mean(rings[i] + rings[i + 1], axis=0)
            for s in range(3):
                e = (s + 1) % 3
                near.add([rings[i][s], rings[i][e], rings[i + 1][e], rings[i + 1][s]],
                         [(x, level[i]), (x + wide, level[i]), (x + wide, level[i + 1]), (x, level[i + 1])], inside=middle, island=name)
        # From afar one sheet each way.
        for a, b in (((-1, 0), (1, 0)), ((0, 1), (0, -1))):
            far.add([place(STEM[0], *a), place(STEM[0], *b), place(STEM[-1], *b), place(STEM[-1], *a)],
                    [(x, y), (x + wide, y), (x + wide, y + high), (x, y + high)], island=name)

    def _ribbon(self, strip, joints, i):
        """As the kit's, but every bone shows its own column."""
        points, _ = super()._ribbon(strip, joints, i)
        x, y = COLUMNS[i]
        bottom = y + PERIOD * (PERIODS[i + 1] - PERIODS[i])
        return points, [(x, y), (x + CORD, y), (x + CORD, bottom), (x, bottom)]

    def tentacle(self, k):
        """Two ribbons crossed, so that it is seen from everywhere."""
        spread = 0.25 + 0.15 * math.sin(2.3 * k)
        strips = [dict(box=(0, 0, 1, 1), widths=WIDTHS, turn=TURNS[k] + turn, spread=spread, drift=0.3 * math.cos(1.9 * k)) for turn in (0, 90)]
        name = f"tentacle_{k}"
        bones = self.chain(name, 45 + 90 * k, ROOT + STEM[-1][1], STEM[-1][0] + 0.012, JOINTS, strips)
        # The kit draws a straight line from afar, which on this length would be far from the bent one.
        fixed = np.array(self.model.bones[bones[0]].pivot)
        for i, bone in enumerate(bones):
            simple = self.model.far[bone] = Mesh()
            for strip in strips:
                points, uvs = self._ribbon({**strip, "widths": 1.2 * np.array(WIDTHS)}, JOINTS * DIAMETER, i)
                simple.add([fixed + p for p in points], uvs, island=name)


def build():
    jelly = IrukandjiJelly(NAME, DIAMETER, [ring[:2] for ring in OUTER], PICTURE, (0, 0, 1), lobes_from=len(OUTER) - 1)
    model = jelly.model
    jelly.gore(model.bone("inner", "bell", (0, 0, 0)), INNER, HALVES, INNER_AT, "inner")
    model.far["inner"] = Mesh()
    jelly.gore(model.far["inner"], INNER, WHOLE, INNER_AT, "inner", kept=(0, 3))
    jelly.gore(model.bone("velarium", "bell", (0, VELARIUM[0][1] * DIAMETER, 0)), VELARIUM, WHOLE, VELARIUM_AT, "velarium")
    model.far["velarium"] = Mesh()
    mouth = model.bone("manubrium", "bell", (0, 1.02 * DIAMETER, 0))
    model.far["manubrium"] = Mesh()
    x, y, wide, high = MOUTH
    for a in (0.0, math.pi / 2):
        mouth.add([turned((s * 0.13, h, 0), a) * DIAMETER for s, h in ((-1, 1.05), (1, 1.05), (1, 0.62), (-1, 0.62))],
                  [(x, y), (x + wide, y), (x + wide, y + high), (x, y + high)], island="manubrium")
    for k in range(4):
        jelly.pedalium(k)
    for k in range(4):
        jelly.tentacle(k)
    return jelly


def paint(jelly):
    colour, alpha = jelly.canvas()
    faces = jelly.model.faces()
    columns, rows = np.arange(PICTURE[0])[None] + 0.5, np.arange(PICTURE[1])[:, None] + 0.5

    def surface(island, painter):
        mask, values = bake(faces, island, *PICTURE)
        shade, cover = painter(values[..., 0], values[..., 1], mask)
        both, wide = bleed(np.dstack([shade, cover]), mask)
        colour[wide], alpha[wide] = both[wide][:, :3], both[wide][:, 3]

    def outer(way, azimuth, mask):
        # The jelly is thickest along the corners and at the rim; there it draws the box, and the sides stay clear.
        end = way_down(OUTER)[-1]
        low, across = way / end, (columns - OUTER_AT[0]) / DENSITY
        pillar = np.abs(np.abs(np.degrees(azimuth)) - 45)
        edge = step(14, 4, pillar) * step(0.2, 0.55, low)
        rim = step(0.965, 0.98, low)
        shade = mix(np.zeros((*way.shape, 3)) + (204, 226, 236), (238, 246, 248), np.maximum(edge, 0.7 * step(0.3, 0.0, low)))
        cover = 38 + 20 * step(0.35, 0.0, low) + 48 * edge + 80 * rim + 10 * (noise(across * 9, way * 6) - 0.5)
        # Warts in loose rows, each wholly on its side, none on the eye.
        eye_y = OUTER_AT[1] + (end - 0.15) * DENSITY
        for row in range(11):
            for column in range(-4, 5):
                chance = [cell_random(column + 9, row, seed) for seed in range(5)]
                cx = OUTER_AT[0] + (column + 0.5 * (row % 2) + 0.55 * (chance[0] - 0.5)) * 8.5
                cy = OUTER_AT[1] + 7 + (row + 0.6 * (chance[1] - 0.5)) * 8.2
                size = 1.15 + 0.65 * chance[2]
                off = np.hypot(columns - cx, rows - cy)
                spot = off < size
                if chance[3] < 0.2 or not mask[off < size + 0.8].all() or math.hypot(cx - OUTER_AT[0], cy - eye_y) < 8:
                    continue
                shade[spot] = mix(np.array([[244.0, 222, 190]]), (214, 132, 94), np.full(spot.sum(), chance[4]))
                cover[spot] = np.where(off[spot] < 0.75 * size, 215, 170)
        # The eye sits in an oval niche above the margin.
        across, down = columns - OUTER_AT[0], rows - eye_y
        oval = np.hypot(across / 0.85, down)
        ring, eye = (oval < 5.0) & (oval > 3.4), (np.abs(across) < 1.1) & (np.abs(down) < 1.6)
        shade = mix(shade, (244, 249, 250), np.maximum(rim, 0.9 * ring))
        cover = np.maximum(cover, 125 * ring)
        shade[eye], cover[eye] = (78, 44, 30), 245
        return shade, cover

    def inner(way, _, mask):
        low, across = way / way_down(INNER)[-1], columns - INNER_AT[0]
        half = np.maximum((mask * np.abs(across)).max(axis=1, keepdims=True), 1)
        # Fine folds run down the wall, and a seam along each corner.
        place = across / half
        fold = np.abs((place * 3.5 + 0.10 * np.sin(9 * low)) % 1 - 0.5) * half / 3.5 < 0.55
        broken = noise(np.floor(place * 3.5 + 0.10 * np.sin(9 * low)) * 3.7, way * 5, 4) > 0.38
        seam = step(0.86, 0.94, np.abs(place)) * step(0.35, 0.5, low)
        shade = mix(np.zeros((*way.shape, 3)) + (214, 232, 240), (246, 250, 250), np.maximum(seam, fold))
        cover = 30 + 44 * (fold & broken & (low > 0.36)) + 55 * seam
        # The stomach is a milky roof with a scalloped, brighter edge.
        floor = 0.36 + 0.05 * np.cos(place * np.pi) - way
        cover = np.maximum(cover, np.where(floor > 0, 72, 0))
        cover = np.maximum(cover, np.where((floor > 0) & (floor < 0.03), 128, 0))
        return shade, cover + 30 * step(0.97, 0.985, low)

    def velarium(way, azimuth, _):
        return np.zeros((*way.shape, 3)) + (226, 238, 244), 60 + 60 * step(0.125, 0.14, way)

    surface("bell", outer)
    surface("inner", inner)
    surface("velarium", velarium)

    # The pedalium: clear jelly around a milky canal, which widens into the tentacle.
    at, u, v = jelly.box_map(STALK)
    off = np.abs(2 * u - 1)
    canal = step(0.55, 0.3, off)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (208, 226, 236), (244, 247, 246), np.maximum(canal, 0.8 * v))
    alpha[at] = 66 + 60 * canal + 50 * step(0.78, 0.9, off) + 60 * step(0.6, 1.0, v)

    # The mouth tube is short and ends in four lips.
    at, u, v = jelly.box_map(MOUTH)
    off = np.abs(2 * u - 1)
    wide = np.interp(v, [0.0, 0.2, 0.65, 0.9, 1.0], [1.0, 0.45, 0.42, 0.75, 0.6])
    colour[at] = (244, 247, 248)
    alpha[at] = np.where(off < wide, 72 + 80 * step(0.35, 0.1, np.abs(off - wide)), 0) * (1 - (v > 0.86) * (off < 0.2))

    # The tentacles: large and small whitish rings on a clear, darker cord. Next to the pedalium the rings are still crowded and faint.
    for i, (x, y) in enumerate(COLUMNS):
        count = PERIOD * (PERIODS[i + 1] - PERIODS[i])
        for row in range(-1, count + 1):
            whole = min(max(row, 0), count - 1)
            along, down = (whole + 5) % PERIOD, whole + PERIOD * PERIODS[i]
            large, small = along in (5, 6, 7, 8), along in (13, 14, 15)
            crowded = down < 20
            if crowded:
                large, small = False, down % 3 < 2
            line = slice(x, x + CORD)
            if large:
                middle = along in (6, 7)
                colour[y + row, line], alpha[y + row, line] = (255, 251, 238) if middle else (244, 236, 218), 250 if middle else 225
            elif small:
                colour[y + row, line] = (232, 230, 220)
                alpha[y + row, line] = (0, 205, 220, 205, 0)
            else:
                colour[y + row, line] = (122, 134, 142)
                alpha[y + row, line] = (0, 120, 135, 120, 0)
            if crowded:
                alpha[y + row, line] *= 0.75
    return colour, alpha


def animate(jelly, squeeze):
    clips = jelly.animations(period=0.6, squeeze=squeeze, sway=4, trail=4, shown=2 * REACH)
    # On the page of the field guide a tentacle ends 1.15 diameters below the bell.
    drawn_in = (1.15 + STEM[-1][0]) / JOINTS[SHOWN]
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
            swing = (lambda p: 14 * drawn(p - 0.015) - 5) if beating else (lambda p: -75)
            clip.rotate(name, lambda p: (swing(p), 0, 0))
            bones = [f"tentacle_{k}_{i}" for i in range(len(JOINTS) - 1)]
            if key in ("book", "flop"):
                clip.hold(bones[SHOWN], "scale", (0.01, 0.01, 0.01))
                for i in range(1, len(bones)):
                    clip.hold(bones[i], "rotation", (0, 0, 0))
            if key == "book":
                clip.hold(bones[0], "scale", (1, drawn_in, 1))
                clip.rotate(bones[0], lambda p: (3 * sine(p, 1, 80 * k + 50) - 2, 0, 4 * sine(p, 1, 80 * k)))
                clip.rotate(bones[1], lambda p: (2 * sine(p, 1, 80 * k + 125), 0, 4 * sine(p, 1, 80 * k + 75)))
            if not beating:
                clip.hold(bones[0], "rotation", (-89, 24 * math.sin(2.4 * k + 1), 0))
                clip.hold(bones[0], "scale", (1, 0.9 / JOINTS[SHOWN], 0.3))
                clip.hold(bones[1], "rotation", (0, 0, 22 * math.sin(1.7 * k + 1)))
            # Tentacles must not grow and shrink with the bell, so they do not hang on it; they follow the tips of the pedalia, on land too.
            fixed = np.array(jelly.model.bones[bones[0]].pivot)

            def follow(p):
                x, y, z = turned(fixed - pivot, -azimuth)
                a = math.radians(swing(p))
                tip = pivot + turned((x, y * math.cos(a) + z * math.sin(a), z * math.cos(a) - y * math.sin(a)), azimuth)
                dx, dy, dz = tip * bell(p) - fixed
                return -dx, dy, dz
            clip.track(bones[0], "position", follow)
    return clips


if __name__ == "__main__":
    box = build()
    box.write(*paint(box), animate(box, 0.17))
