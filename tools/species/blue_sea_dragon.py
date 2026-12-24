"""Blue sea dragon (Glaucus atlanticus): model, texture and animations.

    python tools/species/blue_sea_dragon.py            writes the three asset files
    python tools/species/blue_sea_dragon.py --layout   writes a texture that shows the layout instead

A sea slug of 3 cm at real size, 16 units to the block, so 0.48 units from the snout to the tip of the tail. It floats on its back under the
surface: what looks up here is its foot, striped in blue and silver, and what looks down is its plain grey back.

Everything below is stated in shares of that length: x to the side, y up, t along the animal from the snout (0) to the tip of the tail (1).
Its fingers, the cerata, are what one knows it by, so each one is a closed little body of its own and not a picture on a sheet: a roof of two
faces with a floor, widest at a third of its length. The largest have an outline that draws in towards a long thin tip.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME, LENGTH = "blue_sea_dragon", 0.48
WIDTH, HEIGHT = 128, 128
DENSITY = 135            # texels per length of the animal: a texel is a fifth of a millimetre of slug
SIDES = ((-1, "left"), (1, "right"))

# Cross-sections: t, half the width of the foot, of the body and of the back, height of the foot, of the widest place and of the back.
SECTIONS = np.array([
    (0.000, 0.012, 0.018, 0.000, 0.072, 0.055, 0.036),
    (0.050, 0.039, 0.043, 0.022, 0.090, 0.055, 0.016),
    (0.085, 0.031, 0.049, 0.027, 0.094, 0.055, 0.009),
    (0.200, 0.042, 0.067, 0.040, 0.099, 0.053, 0.000),
    (0.470, 0.035, 0.054, 0.032, 0.093, 0.052, 0.006),
    (0.700, 0.021, 0.028, 0.016, 0.078, 0.052, 0.025),
    (0.850, 0.011, 0.014, 0.008, 0.066, 0.052, 0.038),
    (1.000, 0.000, 0.000, 0.000, 0.053, 0.053, 0.053)])
NECK, TAIL, TIP = 0.085, 0.70, 0.85
HALVES = (0.0, 0.47, 1.0)  # the skin is cut here to fit the texture
# A part that turns begins a little inside the one before it, so that no gap opens at the joint; at the thin end of the tail less, or its
# corners would show in a bend.
TUCK, TUCK_TIP, NARROW = 0.018, 0.009, 0.93

# The arms: place t of the root, place (x, t) and height of the palm, and the direction of the fan, in degrees backwards from straight out.
ARMS = {1: (0.150, (0.180, 0.150), 0.056, 4), 2: (0.470, (0.090, 0.480), 0.055, 16), 3: (0.640, (0.020, 0.645), 0.053, 46)}
# Sections of the stalks: x, half the width along the body, half the height. The last one is a point under the fingers.
STALKS = {1: ((0.030, 0.064, 0.036), (0.085, 0.037, 0.033), (0.172, 0.032, 0.029), (0.236, 0.0, 0.0)), 2: ((0.020, 0.052, 0.034), (0.140, 0.0, 0.0))}
# The fingers from the front to the back: direction from the axis of the fan, length from the palm, greatest width, how far the tip is swung
# backwards, slope upwards, and how the tip curls up, both as shares of the length.
FINGERS = {
    1: ((-126, 0.085, 0.024, 0.00, 0.16, 0.00), (-103, 0.130, 0.028, -0.10, -0.16, 0.10), (-80, 0.165, 0.030, -0.16, 0.22, -0.16),
        (-58, 0.190, 0.034, -0.14, -0.10, 0.22), (-37, 0.245, 0.040, -0.14, 0.18, -0.08), (-18, 0.205, 0.036, -0.10, -0.14, 0.10),
        (3, 0.310, 0.046, -0.12, 0.04, 0.12), (23, 0.275, 0.046, 0.12, -0.10, 0.02), (45, 0.195, 0.036, 0.06, 0.18, -0.10),
        (65, 0.205, 0.034, 0.16, -0.10, 0.20), (86, 0.150, 0.030, 0.12, 0.18, -0.10), (108, 0.120, 0.027, 0.10, -0.16, 0.12),
        (131, 0.080, 0.023, 0.00, 0.14, 0.00)),
    2: ((-112, 0.080, 0.023, 0.00, 0.14, 0.00), (-80, 0.125, 0.028, -0.10, -0.14, 0.10), (-50, 0.155, 0.032, -0.14, 0.20, -0.10),
        (-24, 0.200, 0.036, -0.12, -0.08, 0.16), (2, 0.290, 0.044, 0.16, 0.04, 0.10), (28, 0.190, 0.035, 0.14, -0.14, 0.10),
        (56, 0.150, 0.031, 0.12, 0.18, -0.10), (88, 0.095, 0.024, 0.06, -0.12, 0.06)),
    3: ((-74, 0.110, 0.025, -0.06, 0.14, 0.00), (-40, 0.150, 0.029, -0.12, -0.12, 0.10), (-6, 0.240, 0.037, 0.14, 0.06, 0.12),
        (19, 0.175, 0.030, 0.10, -0.12, 0.00), (42, 0.140, 0.024, 0.00, 0.14, 0.00))}
LARGE = {1: (6, 7), 2: (4,), 3: (2,)}
# Seen from afar the smallest one is left out.
AFAR = {1: range(1, 13), 2: range(8), 3: range(5)}
START = 0.010            # how far from the middle of the palm a finger begins, hidden in it
BULGE, WAIST = 0.36, 0.68
LONGEST = 0.31

# The feelers at the mouth and behind it: root (x, y, t), tip and width.
FEELERS = (((0.018, 0.064, 0.018), (0.050, 0.072, -0.010), 0.016), ((0.038, 0.066, 0.066), (0.070, 0.084, 0.058), 0.015))

NAVY, COBALT, SILVER, PALE, GREY = (16, 26, 98), (24, 74, 214), (212, 228, 246), (136, 184, 240), (182, 194, 212)


def place(x, y, t):
    """A point of the animal in the space of the model."""
    return np.array((x, y, t - 0.5)) * LENGTH


def section(t):
    return np.array([np.interp(t, SECTIONS[:, 0], SECTIONS[:, i]) for i in range(1, 7)])


def ring(t, size=1.0):
    """The right half of a cross-section: edge of the foot, flank and edge of the back; `size` draws it in towards its middle."""
    foot, wide, back, high, middle, low = section(t)
    points = np.array([(foot, high), (wide, middle), (back, low)])
    return (points - (0, middle)) * size + (0, middle)


class Sheet:
    """The texture: every part has a rectangle of its own. A part is described in shares of the length, (p, q) in its own plane."""

    def __init__(self):
        self.parts, self.corner = {}, {}

    def part(self, name, low, high):
        self.parts[name] = np.array((low, high), float)

    def pack(self):
        """The largest parts first, each at the first free place, looking row by row. A margin of a texel stays around each."""
        taken = np.zeros((HEIGHT, WIDTH), bool)
        size = {name: np.ceil((high - low) * DENSITY).astype(int) + 3 for name, (low, high) in self.parts.items()}
        for name in sorted(size, key=lambda n: (-size[n].prod(), n)):
            w, h = size[name]
            sums = np.pad(np.cumsum(np.cumsum(taken, axis=0), axis=1), ((1, 0), (1, 0)))
            free = np.argwhere(sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w] == 0)
            assert len(free), f"no room for {name}"
            y, x = free[0]
            taken[y:y + h, x:x + w] = True
            self.corner[name] = np.array((x + 1.5, y + 1.5))

    def uv(self, name, pq):
        return self.corner[name] + (np.asarray(pq, float) - self.parts[name][0]) * DENSITY


# ---------------------------------------------------------------------------------------------
# Shape

class Finger:
    """One of the cerata, described from its root at the palm: s along it, q across it (backwards positive)."""

    def __init__(self, arm, number):
        turn, self.length, self.width, self.swing, self.slope, self.curl = FINGERS[arm][number]
        self.arm, self.number, self.name = arm, number, f"finger_{arm}_{number}"
        angle = np.radians(turn + ARMS[arm][3])
        self.along, self.across = np.array((np.cos(angle), np.sin(angle))), np.array((-np.sin(angle), np.cos(angle)))

    def middle(self, s):
        """How far its middle line is swung aside: more and more towards the tip."""
        return self.swing * self.length * (np.asarray(s) / self.length) ** 2

    def half(self, s):
        share = np.asarray(s) / self.length
        large = self.number in LARGE[self.arm]
        return self.width / 2 * (np.interp(share, (0, BULGE, WAIST, 1), (0, 1, 0.42, 0)) if large else np.interp(share, (0, BULGE, 1), (0, 1, 0)))

    def point(self, s, q, up=0.0):
        """`q` is counted from the middle line."""
        (x, t), y = ARMS[self.arm][1:3]
        x, t = np.array((x, t)) + self.along * (START + s) + self.across * (q + self.middle(s))
        return place(x, y + up + s * self.slope + self.curl * self.length * (s / self.length) ** 2, t)

    def flat(self, s, q):
        return s, q + self.middle(s)

    def add_to(self, mesh, sheet, side, far=False):
        """Quads begin at a flank, so that the fold runs across from there to the ridge and not along the finger."""
        n, large = self.length, self.number in LARGE[self.arm]
        thick = 0.62 * self.width
        root, tip = (0, 0, 0), (n, 0, 0)
        flank = lambda sign, at=BULGE, wider=1.0: (at * n, sign * wider * float(self.half(at * n)), -0.35 * thick if not far else 0.0)
        ridge = (BULGE * n, 0, 0.65 * thick)

        def add(corners, below=False):
            points = [self.point(*c) * (side, 1, 1) for c in corners]
            if below:  # all share one picture, laid against its tip
                uvs = [sheet.uv("under", (LONGEST - n + s, q)) for s, q, _ in corners]
            else:
                uvs = [sheet.uv(self.name, self.flat(s, q)) for s, q, _ in corners]
            if (newell(points)[1] < 0) != below:  # turn it round, but keep the corner it begins with
                points, uvs = ([v[0]] + v[:0:-1] for v in (points, uvs))
            mesh.add(points, uvs, island="under" if below else self.name)

        if far:
            add([flank(-1, wider=1.25), tip, flank(1, wider=1.25), root])
            return
        for sign in (-1, 1):
            if large:
                add([flank(sign), ridge, root])
                add([flank(sign, WAIST), tip, ridge, flank(sign)])
            else:
                add([flank(sign), tip, ridge, root])
        if large:
            add([flank(1), flank(1, WAIST), flank(-1), root], below=True)
            add([flank(1, WAIST), tip, flank(-1, WAIST), flank(-1)], below=True)
        else:
            add([flank(-1), tip, flank(1), root], below=True)


FANS = {arm: [Finger(arm, k) for k in range(len(rows))] for arm, rows in FINGERS.items()}


def layout():
    sheet = Sheet()
    for half, (a, b) in enumerate(zip(HALVES, HALVES[1:])):
        places = np.linspace(a, b, 40)
        foot, wide, back = np.max([section(t)[:3] for t in places], axis=0)
        sheet.part(f"foot_{half}", (a, -foot), (b, foot))
        sheet.part(f"back_{half}", (a, 0), (b, back))
        sheet.part(f"flank_{half}", (a, 0), (b, max(girth(t)[-1] for t in places)))
    sheet.part("snout", (-0.021, 0.034), (0.021, 0.074))
    for arm, rows in STALKS.items():
        wide = max(row[1] for row in rows)
        for face in ("over", "beneath"):
            sheet.part(f"stalk_{arm}_{face}", (rows[0][0], -wide), (rows[-1][0], wide))
    sheet.part("feeler", (0, -0.008), (0.044, 0.008))
    sheet.part("under", (0, -0.023), (LONGEST, 0.023))
    for fan in FANS.values():
        for finger in fan:
            s = np.linspace(0, finger.length, 30)
            sheet.part(finger.name, (0, (finger.middle(s) - finger.half(s)).min()), (finger.length, (finger.middle(s) + finger.half(s)).max()))
    sheet.pack()
    return sheet


def girth(t):
    """How far each point of the half ring lies from the edge of the foot, over the skin."""
    points = ring(t)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def add_skin(mesh, sheet, rows, far=False):
    """The skin over cross-sections (t, size). From afar the lower flank and the back are one flat floor."""
    for (a, size_a), (b, size_b) in zip(rows, rows[1:]):
        half = int((a + b) / 2 > HALVES[1])
        ra, rb = ring(a, size_a), ring(b, size_b)
        inside = place(0, (ra[1, 1] + rb[1, 1]) / 2, (a + b) / 2)
        spot = lambda points, i, t, side: place(side * points[i, 0], points[i, 1], t)
        foot = [(ra, a, -1), (rb, b, -1), (rb, b, 1), (ra, a, 1)]
        wide = lambda t, side: (t, side * section(t)[0])
        mesh.add([spot(r, 0, t, s) for r, t, s in foot], [sheet.uv(f"foot_{half}", wide(t, s)) for _, t, s in foot], outward=(0, 1, 0),
                 island=f"foot_{half}")
        last = 1 if far else 2
        for side in (1, -1):
            for i in range(last):
                corners = [(ra, a, i), (rb, b, i), (rb, b, i + 1), (ra, a, i + 1)]
                flat = [(t, girth(t)[k]) for _, t, k in corners]
                mesh.add([spot(r, k, t, side) for r, t, k in corners], [sheet.uv(f"flank_{half}", pq) for pq in flat], inside=inside,
                         island=f"flank_{half}")
        under = [(ra, a, -1), (rb, b, -1), (rb, b, 1), (ra, a, 1)]
        flat = [(t, section(t)[2]) for _, t, _ in under]
        # The floor is one face, but shows its half of the back on both sides of the middle.
        mesh.add([spot(r, last, t, s) for r, t, s in under], [sheet.uv(f"back_{half}", (t, 0 if s < 0 else q)) for (t, q), (_, _, s) in zip(flat, under)],
                 outward=(0, -1, 0), island=f"back_{half}")


def add_snout(mesh, sheet, side):
    """One half of the blunt front."""
    edge, wide, back = ring(0)
    corners = [(side * wide[0], wide[1]), (side * edge[0], edge[1]), (0, edge[1]), (0, back[1])]
    mesh.add([place(x, y, 0) for x, y in corners], [sheet.uv("snout", c) for c in corners], outward=(0, 0, -1), island="snout")


def add_stalk(mesh, sheet, arm, side, far=False):
    root, (_, t), y, _ = ARMS[arm]
    rows = STALKS[arm]
    if far:
        rows = (rows[0], (*rows[-1][:1], 0.018, 0.0)) if arm == 1 else (rows[0], rows[-1])
    lean = lambda x: root + (t - root) * (x - rows[0][0]) / (rows[-1][0] - rows[0][0])
    for (xa, wa, ha), (xb, wb, hb) in zip(rows, rows[1:]):
        if far:
            corners = [(xa, -wa, 0.6 * ha), (xb, -wb, 0), (xb, wb, 0), (xa, wa, 0.6 * ha)]
            mesh.add([place(side * x, y + h, lean(x) + w) for x, w, h in corners], [sheet.uv(f"stalk_{arm}_over", (x, w)) for x, w, _ in corners],
                     outward=(0, 1, 0), island=f"stalk_{arm}_over")
            continue
        for face, up in (("over", 1), ("beneath", -1)):
            for sign in (-1, 1):
                corners = [(xa, 0, up * ha), (xb, 0, up * hb), (xb, sign * wb, 0), (xa, sign * wa, 0)]
                island = f"stalk_{arm}_{face}"
                mesh.add([place(side * x, y + h, lean(x) + w) for x, w, h in corners], [sheet.uv(island, (x, w)) for x, w, _ in corners],
                         inside=place(side * (xa + xb) / 2, y, lean((xa + xb) / 2)), island=island)


def build(sheet):
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    middle = 0.053
    body = model.bone("body", "root", place(0, middle, 0.42))
    head = model.bone("head", "body", place(0, middle, NECK))
    tail = model.bone("tail", "body", place(0, middle, TAIL))
    tip = model.bone("tail_tip", "tail", place(0, middle, TIP))
    parts = {"body": (body, [(t, 1.0) for t in (NECK, 0.20, HALVES[1], TAIL)]),
             "head": (head, [(0.0, 1.0), (0.050, 1.0), (NECK + TUCK, NARROW)]),
             "tail": (tail, [(TAIL - TUCK, NARROW), (TIP, 1.0)]),
             "tail_tip": (tip, [(TIP - TUCK_TIP, NARROW), (1.0, 1.0)])}
    afar = {"body": [(t, 1.0) for t in (NECK, 0.20, HALVES[1], TAIL)], "head": [(0.0, 1.0), (NECK + TUCK, NARROW)]}
    for name, (mesh, rows) in parts.items():
        add_skin(mesh, sheet, rows)
        model.far[name] = Mesh()
        add_skin(model.far[name], sheet, afar.get(name, rows), far=True)
    for side, word in SIDES:
        add_snout(head, sheet, side)
        add_snout(model.far["head"], sheet, side)
        for (x, y, t), (tx, ty, tt), width in FEELERS:
            way = np.array((tx - x, tt - t))
            across = np.array((-way[1], way[0])) / np.linalg.norm(way) * width / 2
            long = np.linalg.norm(way)
            corners = [((x - across[0], y, t - across[1]), (0, -width / 2)), ((x + across[0], y, t + across[1]), (0, width / 2)), ((tx, ty, tt), (long, 0))]
            head.add([place(px * side, py, pt) for (px, py, pt), _ in corners], [sheet.uv("feeler", flat) for _, flat in corners], outward=(0, 1, 0),
                     island="feeler")
        for arm, (root, (x, t), y, _) in ARMS.items():
            name = f"arm_{word}_{arm}"
            hinge = min(0.045, x)
            mesh = model.bone(name, "body", place(side * hinge, y, root))
            fan = model.bone(f"{name}_tip", name, place(side * x, y, t))
            if arm in STALKS:
                add_stalk(mesh, sheet, arm, side)
                model.far[name] = Mesh()
                add_stalk(model.far[name], sheet, arm, side, far=True)
            model.far[f"{name}_tip"] = Mesh()
            for finger in FANS[arm]:
                finger.add_to(fan, sheet, side)
                if finger.number in AFAR[arm]:
                    finger.add_to(model.far[f"{name}_tip"], sheet, side, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Colours

def paint_foot(at):
    """The sole: silver in the middle, a broad dark band along each side, a fine silver seam at the edge. Towards the tail the bands meet."""
    t, x = at[..., 0], at[..., 1]
    half = np.maximum(section_of(t, 1), 0.004)
    share = np.abs(x) / half
    silver = np.interp(t, (0.085, 0.10, 0.16, 0.30, 0.50, 0.70, 0.84, 0.90), (0.0, 0.26, 0.37, 0.44, 0.40, 0.32, 0.20, 0.0))
    silver = silver + 0.05 * (noise(t * 45, np.sign(x) * 3 + 5, 3) - 0.5)
    speckle = noise(t * 60, x * 90, 8)
    middle = mix(np.zeros((*t.shape, 3)) + SILVER, (150, 184, 232), 0.7 * step(0.45, 0.8, speckle))
    band = mix(np.zeros((*t.shape, 3)) + (22, 48, 160), NAVY, step(0.35, 0.75, noise(t * 30, x * 60, 4)) * 0.6 + 0.4 * step(0.6, 0.95, t))
    colour = np.where((share < silver)[..., None], middle, band)
    seam = (share > 0.86) & (t > 0.11) & (t < 0.62)
    colour = np.where(seam[..., None], (150, 192, 240), colour)
    # The snout is dark, with a pale collar where the foot begins.
    collar = np.abs(t - 0.058) < 0.007
    colour = np.where(collar[..., None], (160, 196, 240), colour)
    return np.where((t < 0.050)[..., None], mix(np.zeros((*t.shape, 3)) + (40, 34, 86), (24, 40, 124), step(0.3, 0.9, share)), colour)


def section_of(t, column):
    return np.interp(t, SECTIONS[:, 0], SECTIONS[:, column])


def paint_flank(at):
    """Silvery light blue beside the foot, fading into the grey of the back; dark along the tail."""
    t, v = at[..., 0], at[..., 1]
    whole = np.interp(t, np.linspace(0, 1, 60), [max(girth(s)[-1], 1e-3) for s in np.linspace(0, 1, 60)])
    share = v / whole
    colour = ramp(share, (0, 0.25, 0.5, 0.75, 1), ((178, 210, 246), PALE, (126, 168, 222), (150, 170, 200), GREY))
    colour = mix(colour, SILVER, 0.55 * step(0.55, 0.85, noise(t * 34, v * 60, 12)) * step(0.7, 0.3, share))
    colour = mix(colour, (40, 88, 200), 0.85 * step(0.62, 0.86, t) * step(0.75, 0.35, share))
    return mix(colour, (72, 104, 164), 0.7 * step(0.80, 1.0, t))


def paint_back(at):
    t, x = at[..., 0], at[..., 1]
    colour = mix(np.zeros((*t.shape, 3)) + GREY, (208, 218, 232), 0.8 * step(0.4, 0.8, noise(t * 22, x * 40, 21)))
    return mix(colour, (96, 122, 172), 0.7 * step(0.78, 1.0, t))


def paint_snout(at):
    x, y = at[..., 0], at[..., 1]
    colour = ramp(y, (0.036, 0.052, 0.072), (GREY, PALE, (60, 84, 170)))
    return np.where((np.hypot(x / 0.013, (y - 0.056) / 0.010) < 1)[..., None], (34, 26, 66), colour)


def paint_stalk(at, arm, over):
    x, w = at[..., 0], at[..., 1]
    if not over:
        return mix(np.zeros((*x.shape, 3)) + GREY, (208, 218, 232), 0.8 * step(0.4, 0.8, noise(x * 26, w * 40, 31 + arm)))
    wide = np.interp(x, [row[0] for row in STALKS[arm]], [row[1] for row in STALKS[arm]])
    share = np.abs(w) / np.maximum(wide, 0.004)
    colour = ramp(share, (0, 0.5, 1), ((186, 214, 246), (150, 194, 244), (104, 152, 222)))
    colour = mix(colour, SILVER, 0.6 * step(0.5, 0.8, noise(x * 40, w * 60, 33 + arm)))
    # The palm is the palest place.
    palm = ARMS[arm][1][0]
    return mix(colour, (234, 242, 252), 0.85 * step(0.045, 0.020, np.hypot(x - palm, w)))


def paint_feeler(at):
    return ramp(at[..., 0], (0, 0.012, 0.03), ((150, 190, 240), (48, 104, 220), (20, 40, 130)))


def paint_finger(at, finger):
    """Bright cobalt with a silvery streak from the root, darkest at the tip and at both edges."""
    s, q = at[..., 0], at[..., 1]
    share = np.clip(s / finger.length, 0, 1)
    off = np.abs(q - finger.middle(s)) / np.maximum(finger.half(s), 0.004)
    own = float(cell_random(finger.number, finger.arm, 5))
    colour = ramp(share, (0, 0.30, 0.58, 0.80, 1), ((62, 126, 232), COBALT, (22, 60, 190), NAVY, (10, 14, 62)))
    colour = mix(colour, (18, 38, 140), 0.65 * step(0.60, 0.85, off))
    streak = step(0.52, 0.40, off) * step(0.60 + 0.12 * own, 0.44 + 0.12 * own, share)
    return mix(colour, ramp(share, (0, 0.35, 0.7), ((226, 238, 252), (188, 220, 252), (112, 176, 248))), streak)


def paint_under(at):
    """The back of a finger: grey as the body, with a blue tip and a bluish edge."""
    s, q = LONGEST - at[..., 0], at[..., 1]
    colour = ramp(s, (0, 0.025, 0.07, 0.13), ((20, 32, 96), (52, 78, 156), (134, 152, 188), GREY))
    return mix(colour, (92, 118, 176), 0.6 * step(0.35, 0.9, np.abs(q) / np.interp(s, (0, 0.10, 0.20, 0.31), (0.002, 0.010, 0.022, 0.006))))


PAINTERS = {"foot_0": paint_foot, "foot_1": paint_foot, "flank_0": paint_flank, "flank_1": paint_flank, "back_0": paint_back, "back_1": paint_back,
            "snout": paint_snout, "feeler": paint_feeler, "under": paint_under,
            **{f"stalk_{arm}_{face}": functools.partial(paint_stalk, arm=arm, over=face == "over") for arm in STALKS for face in ("over", "beneath")},
            **{finger.name: functools.partial(paint_finger, finger=finger) for fan in FANS.values() for finger in fan}}


def paint(sheet, plain=False):
    """Each rectangle is filled as a whole, not only where a face shows it: the parts are so small that every face touches texels of its
    outline, and nothing here is cut out."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for index, (name, painter) in enumerate(PAINTERS.items()):
        low, high = sheet.parts[name]
        x, y = (sheet.corner[name] - 1.5).astype(int)
        w, h = np.ceil((high - low) * DENSITY).astype(int) + 3
        rows, columns = np.mgrid[0:h, 0:w]
        where = np.clip(low + (np.stack([columns, rows], axis=-1) + 0.5 - 1.5) / DENSITY, low, high)
        grid = 0.75 + 0.25 * ((columns // 4 + rows // 4) % 2)
        colour[y:y + h, x:x + w] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[..., None] if plain else painter(where)
        alpha[y:y + h, x:x + w] = True
    return colour, alpha


def check_layout(model, sheet):
    faces = model.faces() + [face for mesh in model.far.values() for face in mesh.faces]
    for face in faces:
        low, high = sheet.parts[face.island]
        uvs = np.asarray(face.uvs)
        first, last = sheet.uv(face.island, low) - 1.4, sheet.uv(face.island, high) + 1.4
        assert (uvs >= first).all() and (uvs <= last).all(), f"{face.island} leaves its part of the texture"


# ---------------------------------------------------------------------------------------------
# Animations

def pose(clip, move):
    """`move(phase, arm, side)` gives for a stalk how far it is swept backwards, raised and rolled, in degrees, then sweep, raise and roll of
    its fan, and how far that is open."""
    for side, word in SIDES:
        for arm in ARMS:
            name = f"arm_{word}_{arm}"
            turn = lambda phase, first, arm=arm, side=side: (lambda m: (m[first + 2], side * m[first], side * m[first + 1]))(move(phase, arm, side))
            clip.rotate(name, lambda phase, turn=turn: turn(phase, 0))
            clip.rotate(f"{name}_tip", lambda phase, turn=turn: turn(phase, 3))
            # A hand closes across its fingers. Those of the last pair point backwards, so they close sideways.
            shut = lambda phase, arm=arm, side=side: move(phase, arm, side)[6]
            clip.track(f"{name}_tip", "scale", lambda phase, arm=arm, shut=shut: (1, 1, shut(phase)) if arm < 3 else (shut(phase), 1, 1))


def drift(length, waves, reach, curl):
    """Floating: `waves` is how often it rocks in a loop, `reach` how lively the arms are and `curl` how far the tail swings, in degrees."""
    sine = animkit.sine
    clip = animkit.Clip(length, 30)
    clip.hold("root", "rotation", (0, 0, 0))
    clip.track("body", "position", lambda p: (0, 0.008 * sine(p, waves), 0))
    clip.rotate("body", lambda p: (2.6 * sine(p, waves, 60), 1.5 * sine(p, 1, 200), 3.2 * sine(p, waves, 150) + 1.2 * sine(p, 1)))
    clip.rotate("head", lambda p: (3 * sine(p, waves, 100), 6 * sine(p, 1, 20), 0))
    clip.rotate("tail", lambda p: (3 * sine(p, waves, 200), curl * (0.35 + sine(p, 1, 60)), 0))
    clip.rotate("tail_tip", lambda p: (4 * sine(p, waves, 260), 1.35 * curl * (0.35 + sine(p, 1, 115)), 0))

    def move(p, arm, side):
        late = 75 * arm + (0 if side == 1 else 105)  # no two hands are in step
        return (reach * 7 * sine(p, 1, late), reach * 4.5 * sine(p, waves, late + 30), reach * 5 * sine(p, 1, late + 90),
                reach * 6 * sine(p, 1, late + 50), reach * 6 * sine(p, waves, late + 95), reach * 6 * sine(p, 1, late + 140),
                0.87 + 0.15 * min(reach, 1.3) * sine(p, 1, late + 60))
    pose(clip, move)
    return clip


def animations():
    sine = animkit.sine
    clips = {"idle": drift(5.0, 2, 1.0, 9), "swim": drift(5.0, 3, 1.25, 12), "dart": drift(2.5, 2, 1.45, 14), "book": drift(5.0, 1, 1.0, 10)}

    # Ashore it lies curled to one side, the hands folded along the body and limp on the ground.
    flop = animkit.Clip(3.0, 24)
    flop.hold("root", "rotation", (0, 0, 0))
    flop.hold("body", "position", (0, 0, 0))
    flop.rotate("body", lambda p: (0, 1.5 * sine(p), 0))
    flop.rotate("head", lambda p: (2, -14 + 2 * sine(p, 1, 40), 0))
    flop.rotate("tail", lambda p: (-3, -19 + 3 * sine(p, 1, 60), 0))
    flop.rotate("tail_tip", lambda p: (-3, -21 + 4 * sine(p, 1, 110), 0))
    sweep, bend = {1: 21, 2: 18, 3: 8}, {1: 42, 2: 34, 3: 12}

    def limp(p, arm, side):
        late = 60 * arm + 90 * (side == 1)
        inner = 6 if side == 1 else -4
        return (sweep[arm] + inner + 1.5 * sine(p, 1, late), -4, 0, bend[arm] + 2 * sine(p, 1, late + 40), -4 + 1.5 * sine(p, 1, late + 70), 0, 0.55 + 0.03 * sine(p, 1, late))
    pose(flop, limp)
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    parts = layout()
    slug = build(parts)
    check_layout(slug, parts)
    print(f"{len(slug.faces())} faces, {slug.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", slug.json(bounds=(1, 0.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(parts, plain=args.layout))
