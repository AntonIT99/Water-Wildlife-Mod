"""Sea angel (Clione limacina), a swimming slug of 4 cm without a shell: clear as water, with orange organs shining through and a red tail.

    python tools/species/sea_angel.py

It stands upright: the axis of the body is Y, the head on top, the pointed tail at y = 0, the side with the foot towards -Z. All sizes below are
shares of its height, 4 cm or 0.64 units, from the tip of the tail to the tips of the tentacles.

Skin and organs are lathed around the axis. The organs are a body of their own inside the skin. The game draws the farthest faces first, but a
renderer that does not sort takes them in the order of the file, so in every bone the organs come before the skin: clear skin drawn first would
hide them.
"""
import math

import numpy as np
from PIL import Image

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME, H = "sea_angel", 0.64
WIDTH, HEIGHT, DENSITY = 256, 128, 225   # texels per unit: a texel is about 0.3 mm of slug
SKIN_AT, HEAD_AT, GLAND_AT, MOUTH_AT, HORN_AT, WING_AT, FOOT_AT = (50, 122), (138, 35), (133, 95), (188, 70), (214, 44), (178, 2), (168, 78)

# height, half width, half depth, how far the middle lies towards the back
SKIN = [(0.0, 0.0, 0.0, 0.0), (0.045, 0.024, 0.022, 0.0), (0.14, 0.055, 0.050, 0.0), (0.27, 0.084, 0.076, 0.0), (0.41, 0.103, 0.093, -0.002),
        (0.52, 0.111, 0.100, -0.004), (0.61, 0.107, 0.098, -0.004), (0.685, 0.083, 0.079, -0.002), (0.735, 0.060, 0.060, 0.0), (0.785, 0.053, 0.052, 0.0)]
HINGE = 4         # the ring at which the tail bends
HEAD = [(0.785, 0.051, 0.050, 0.0), (0.815, 0.073, 0.066, 0.0), (0.855, 0.084, 0.074, 0.0), (0.896, 0.073, 0.063, 0.0), (0.925, 0.044, 0.038, 0.0), (0.936, 0.0, 0.0, 0.0)]
GLAND = [(0.474, 0.0, 0.0, -0.004), (0.52, 0.058, 0.050, -0.004), (0.61, 0.062, 0.052, -0.004), (0.685, 0.026, 0.026, 0.0), (0.785, 0.017, 0.017, 0.0)]
MOUTH = [(0.77, 0.016, 0.016, 0.0), (0.815, 0.024, 0.022, 0.0), (0.855, 0.046, 0.039, -0.004), (0.893, 0.034, 0.029, -0.006), (0.908, 0.0, 0.0, -0.004)]
SHOULDER, ELBOW = 0.047, 0.165          # where the wing is fixed, and where it bends
WING_Y = 0.715
OUTLINE = [(0.035, 0.045), (0.07, 0.052), (0.12, 0.066), (0.17, 0.066), (0.22, 0.050), (0.26, 0.026), (0.292, -0.004), (0.308, -0.030), (0.310, -0.046), (0.300, -0.060),
           (0.27, -0.080), (0.22, -0.113), (0.18, -0.130), (0.145, -0.134), (0.11, -0.112), (0.075, -0.068), (0.035, -0.052)]


class Lathe:
    """A tube over elliptic rings. Unrolled, each ring takes as many texels as it is long; the seam runs down the back."""

    def __init__(self, rings, sectors, corner, groove=0.0, lumps=0.0):
        self.rings, self.sectors, self.corner, self.groove, self.lumps = np.asarray(rings, float), sectors, corner, groove, lumps
        steps = np.hypot(np.diff(self.rings[:, 0]), np.diff(self.rings[:, 1:3].mean(axis=1)))
        self.way = np.concatenate([[0.0], np.cumsum(steps)])

    def point(self, i, a):
        y, wide, deep, back = self.rings[i]
        # A groove down the front and over the top parts the head into two cheeks.
        pressed = 1 - self.groove * max(0.0, math.cos(a)) ** 6 * min(1.0, i / 2)
        # A gland is no vase: it bulges here and there, and its edges run up and down.
        bulge, lift = 1 + self.lumps * math.sin(2 * a + 2.3 * i), 0.10 * self.lumps * math.sin(a + 1.9 * i)
        return np.array([wide * bulge * math.sin(a), y + lift, back - deep * bulge * math.cos(a) * pressed]) * H

    def texel(self, i, a):
        return self.corner[0] + self.rings[i, 1:3].mean() * a * H * DENSITY, self.corner[1] - self.way[i] * H * DENSITY

    def add_to(self, mesh, island, rings, sectors=None):
        sectors = sectors or self.sectors
        # With fewer corners the same radius makes a thinner tube; with four, though, the corners would stand out of the skin.
        area = lambda n: n * math.sin(math.tau / n)
        swell = np.array([1, 0, 1]) * min(1.07, math.sqrt(area(self.sectors) / area(sectors))) + (0, 1, 0)
        for i, j in zip(rings, rings[1:]):
            for k in range(sectors):
                a, b = (math.tau * (n / sectors - 0.5) for n in (k, k + 1))
                corners = [(i, a), (i, b), (j, b), (j, a)]
                points = [self.point(*c) * swell for c in corners]
                middle = np.array([0, (self.rings[i, 0] + self.rings[j, 0]) / 2, self.rings[[i, j], 3].mean()]) * H
                slope = np.array([0, np.sign(self.rings[i, 1] - self.rings[j, 1]) * 1e-3, 0])
                mesh.add(points, [self.texel(*c) for c in corners], outward=np.mean(points, axis=0) - middle + slope, island=island, attrs=[(*p, c[1]) for p, c in zip(points, corners)],
                         mirrored=sectors != self.sectors)


def tuck(mesh, lathe, ring, by, sectors):
    """A short collar that reaches into the neighbouring bone, so that no slit opens when the joint bends. It shows a faint patch of texels:
    where two layers of clear skin lie on each other one would see a band."""
    y, wide, deep, back = lathe.rings[ring]
    for k in range(sectors):
        a, b = (math.tau * (n / sectors - 0.5) for n in (k, k + 1))
        points = [np.array([wide * s * math.sin(c), y + up, back - deep * s * math.cos(c)]) * H for c, s, up in ((a, 1, 0), (b, 1, 0), (b, 0.93, by), (a, 0.93, by))]
        mesh.add(points, [(WIDTH - 3.5, HEIGHT - 3.5), (WIDTH - 1.5, HEIGHT - 3.5), (WIDTH - 1.5, HEIGHT - 1.5), (WIDTH - 3.5, HEIGHT - 1.5)], outward=(math.sin((a + b) / 2), 0, -math.cos((a + b) / 2)))


def wing_point(x, y, side):
    """The wing is a sheet, hollow towards the belly; less so at its elbow, where an arched sheet would gape when it bends."""
    z = 0.016 * (1 - ((y + 0.03) / 0.1) ** 2) * np.interp(x, (0.03, 0.095, ELBOW, 0.32), (0, 1, 0.4, 0.6)) + 0.05 * max(0.0, x - 0.10) ** 1.5
    return np.array([side * x, WING_Y + y, z]) * H


def wing_texel(x, y):
    return WING_AT[0] + (x - 0.03) * H * DENSITY, WING_AT[1] + (0.08 - y) * H * DENSITY


def sheet(mesh, side, columns, rows):
    """`columns` lists (x, upper edge, lower edge); the outline itself is cut out by the texture."""
    # The game lights both sides of a sheet like the one it faces: with the back, so that wings spread on the ground are not black.
    for (x0, top0, low0), (x1, top1, low1) in zip(columns, columns[1:]):
        for s, t in zip(rows, rows[1:]):
            corners = [(x0, top0 + s * (low0 - top0)), (x1, top1 + s * (low1 - top1)), (x1, top1 + t * (low1 - top1)), (x0, top0 + t * (low0 - top0))]
            mesh.add([wing_point(x, y, side) for x, y in corners], [wing_texel(*c) for c in corners], outward=(0, 0, 1), island="wing", attrs=corners, mirrored=side < 0)


def horn(mesh, side, near=True):
    """One of the two tentacles, a cone that bends outwards and in again."""
    stations = [((0.043, 0.898), 0.020), ((0.062, 0.948), 0.0105), ((0.073, 1.0), 0.0)] if near else [((0.044, 0.900), 0.020), ((0.073, 1.0), 0.0)]
    count = 4 if near else 3
    for (low, r0), (high, r1) in zip(stations, stations[1:]):
        for k in range(count):
            a, b = math.tau * k / count, math.tau * (k + 1) / count
            corners = [(low, r0, a), (low, r0, b), (high, r1, b), (high, r1, a)]
            points = [np.array([side * (x + r * math.cos(c)), y, r * math.sin(c)]) * H for (x, y), r, c in corners]
            # Tentacles are the same all round, so every side shows the same few texels.
            uvs = [(HORN_AT[0] + r * 1.5 * s * H * DENSITY, HORN_AT[1] + (1.0 - y) * H * DENSITY) for ((_, y), r, _), s in zip(corners, (-1, 1, 1, -1))]
            middle = np.array([side * (low[0] + high[0]) / 2, (low[1] + high[1]) / 2, 0]) * H
            mesh.add(points, uvs, inside=middle, island="horn", attrs=[(y,) for (_, y), _, _ in corners], mirrored=side < 0 or k > 0)


def foot(mesh, near=True):
    """What is left of the foot of a slug: two small lobes side by side at the throat, and a third one behind them that points to the tail."""
    def leaf(rows, box, side, mirrored):
        x, y, high = box
        for (one, u0), (two, u1) in zip(rows, rows[1:]):
            corners = [(one[0], 0.0, u0), (one[1], 1.0, u0), (two[1], 1.0, u1), (two[0], 0.0, u1)]
            mesh.add([np.array(p) * (side, 1, 1) * H for p, _, _ in corners], [(x + 13 * s, y + high * t) for _, s, t in corners], outward=(0, 0, -1), island="foot",
                     attrs=[(s, t) for _, s, t in corners], mirrored=mirrored)

    lobe = [(((0.003, 0.800, -0.052), (0.013, 0.797, -0.054)), 0.0), (((0.002, 0.765, -0.060), (0.040, 0.755, -0.066)), 0.5), (((0.004, 0.705, -0.070), (0.034, 0.713, -0.076)), 1.0)]
    tail = [(((-0.014, 0.735, -0.060), (0.014, 0.735, -0.060)), 0.0), (((-0.010, 0.672, -0.099), (0.010, 0.672, -0.099)), 1.0)]
    for side in (1, -1):
        leaf(lobe if near else [lobe[0], lobe[2]], (*FOOT_AT, 20), side, side < 0)
    if near:
        leaf(tail, (FOOT_AT[0] + 19, FOOT_AT[1], 14), 1, False)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    skin, head_skin = Lathe(SKIN, 10, SKIN_AT), Lathe(HEAD, 8, HEAD_AT, groove=0.16)
    gland, mouth = Lathe(GLAND, 6, GLAND_AT, lumps=0.13), Lathe(MOUTH, 6, MOUTH_AT, groove=0.2)
    top, last = len(SKIN) - 1, len(HEAD) - 1

    body = model.bone("body", "root", (0, 0.5 * H, 0))
    gland.add_to(body, "gland", range(len(GLAND)))
    skin.add_to(body, "skin", range(HINGE, top + 1))
    foot(body)
    far = model.far["body"] = Mesh()
    gland.add_to(far, "gland", (0, 1, 2, 4), 4)
    skin.add_to(far, "skin", (HINGE, HINGE + 2, HINGE + 4, top), 6)
    foot(far, near=False)

    tail = model.bone("tail", "body", (0, SKIN[HINGE][0] * H, 0))
    skin.add_to(tail, "skin", range(HINGE + 1))
    tuck(tail, skin, HINGE, 0.018, 10)
    far = model.far["tail"] = Mesh()
    skin.add_to(far, "skin", (0, 2, HINGE), 6)

    head = model.bone("head", "body", (0, 0.785 * H, 0))
    mouth.add_to(head, "mouth", range(len(MOUTH)))
    head_skin.add_to(head, "head", range(last + 1))
    tuck(head, head_skin, 0, -0.018, 8)
    far = model.far["head"] = Mesh()
    mouth.add_to(far, "mouth", (1, 2, 3, 4), 4)
    head_skin.add_to(far, "head", (0, 1, 3, 4, last), 6)
    for side in (1, -1):
        horn(head, side)
        horn(far, side, near=False)

    columns = [(0.035, 0.060, -0.066), (0.095, 0.078, -0.120), (ELBOW, 0.080, -0.152), (0.245, 0.052, -0.118), (0.322, 0.000, -0.068)]
    for name, side in (("wing_left", -1), ("wing_right", 1)):
        inner = model.bone(name, "body", (side * SHOULDER * H, WING_Y * H, 0))
        sheet(inner, side, columns[:3], (0, 0.5, 1))
        outer = model.bone(f"{name}_tip", name, (side * ELBOW * H, WING_Y * H, 0.002 * H))
        sheet(outer, side, columns[2:], (0, 0.5, 1))
        for bone, part in ((name, [columns[0], columns[2]]), (f"{name}_tip", [columns[2], columns[4]])):
            far = model.far[bone] = Mesh()
            sheet(far, side, [columns[2], (0.322, 0.028, -0.09)] if "tip" in bone else part, (0, 1))
    return model


def around(x, y, z, size, seed):
    """Smooth noise on the skin that does not know of the seam."""
    return (noise(x * size + 9, y * size, seed) + noise(z * size + 9, y * size, seed + 1)) / 2


def paint(model):
    faces = model.faces()
    picture, covered = np.zeros((HEIGHT, WIDTH, 4)), np.zeros((HEIGHT, WIDTH), bool)

    def put(island, painter):
        mask, values = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour, alpha = painter(*np.moveaxis(values, -1, 0))
        layer = np.dstack([colour, alpha])
        layer, wide = paintkit.bleed(layer, mask, 2)
        fresh = wide & ~covered | mask
        picture[fresh] = layer[fresh]
        covered[wide] = True

    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH]
    clear, milky, red = np.array((178.0, 208, 238)), np.array((236.0, 245, 254)), np.array((236.0, 62, 28))

    def flesh(x, y, z, a, share):
        """Clear skin with fine lengthwise muscles and sparse pale glands."""
        fibre = 0.5 + 0.5 * np.cos(14 * a + 2.5 * noise(share * 7, a * 0 + 3))
        cloud = around(x, y, z, 26, 5)
        gland = (cell_random(cols // 2, rows // 2, 11) > 0.95) & (cell_random(cols, rows, 12) > 0.3)
        milk = 0.25 * fibre ** 3 + 0.5 * cloud + 0.45 * gland
        return mix(np.broadcast_to(clear, (*x.shape, 3)), milky, np.clip(milk, 0, 1)), 74 + 20 * fibre ** 3 + 26 * cloud + 34 * gland

    def skin(x, y, z, a):
        share = y / H
        colour, alpha = flesh(x, y, z, a, share)
        # The tail is red as if dipped into paint, and orange where that ends.
        edge = share + 0.05 * (around(x, y, z, 34, 21) - 0.5)
        colour = mix(colour, (236, 128, 62), step(0.235, 0.175, edge) * 0.85)
        colour = mix(colour, red, step(0.18, 0.09, edge))
        alpha = alpha + 112 * step(0.23, 0.06, edge) + 26 * step(0.68, 0.76, share)
        return colour, alpha

    def head(x, y, z, a):
        colour, alpha = flesh(x, y, z, a, y / H)
        fold = step(0.35, 0.0, np.abs(a)) * step(0.84, 0.88, y / H)
        return mix(colour, milky, 0.5 * fold), alpha + 10 + 30 * fold

    def gland(x, y, z, a):
        share = y / H
        mottled = around(x, y, z, 42, 31)
        colour = ramp(share, (0.46, 0.51, 0.60, 0.66, 0.71, 0.79), [(255, 196, 66), (255, 168, 46), (255, 128, 38), (226, 84, 40), (244, 160, 116), (246, 186, 146)])
        colour = mix(colour, (160, 58, 32), 0.5 * step(0.55, 0.75, mottled) * step(0.72, 0.66, share))
        return mix(colour, (255, 190, 90), 0.4 * step(0.42, 0.25, mottled) * step(0.72, 0.66, share)), 238 - 110 * step(0.665, 0.70, share)

    def mouth(x, y, z, a):
        share = y / H
        colour = ramp(share, (0.77, 0.81, 0.85, 0.90), [(246, 186, 146), (250, 140, 74), (250, 88, 42), (240, 54, 32)])
        slit = step(0.40, 0.12, np.abs(a)) * step(0.825, 0.85, share)
        return mix(colour, (150, 28, 24), 0.6 * slit), 128 + 114 * step(0.79, 0.835, share)

    def horn_skin(y):
        t = (y / H - 0.90) / 0.10
        return mix(np.broadcast_to(clear, (*t.shape, 3)), milky, step(0.0, 1.0, t)), 112 + 60 * step(0.0, 1.0, t)

    def foot_skin(s, t):
        rim = np.maximum(np.abs(2 * s - 1), step(0.6, 1.0, t))
        return mix(np.broadcast_to(clear, (*s.shape, 3)), milky, 0.4 + 0.6 * step(0.5, 0.95, rim)), 104 + 56 * step(0.5, 0.95, rim)

    def wing(x, y):
        inside, edge = np.zeros(x.shape, bool), np.full(x.shape, np.inf)
        for (ax, ay), (bx, by) in zip(OUTLINE, OUTLINE[1:] + OUTLINE[:1]):
            crosses = (ay > y) != (by > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                inside ^= crosses & (x < ax + (y - ay) * (bx - ax) / (by - ay))
            if max(ax, bx) > 0.036:   # the root lies inside the body and has no rim
                edge = np.minimum(edge, segment_distance(x, y, (ax, ay), (bx, by))[0])
        # Bands of muscle cross each other: some run out to the rim, others along it. The sheet is paler than the body, as it turns from the light.
        fan = np.arctan2(y + 0.005, x + 0.03)
        rays = (0.5 + 0.5 * np.cos(46 * fan)) ** 2 * step(0.30, 0.10, x)
        bands = (0.5 + 0.5 * np.cos(np.hypot(x + 0.03, y) * 150)) ** 3 * step(0.27, 0.15, x)
        rim, root = step(0.016, 0.003, edge), step(0.12, 0.05, x)
        colour = mix(np.broadcast_to(clear, (*x.shape, 3)), milky, np.clip(0.4 + 0.35 * rays + 0.35 * bands + 0.8 * rim + 0.4 * root, 0, 1))
        return colour, np.where(inside, 84 + 22 * rays + 22 * bands + 66 * rim + 24 * root, 0)

    for island, painter in dict(skin=skin, head=head, gland=gland, mouth=mouth, horn=horn_skin, foot=foot_skin, wing=wing).items():
        put(island, painter)
    picture[-5:, -5:] = (*clear, 36)
    # The game leaves out what is fainter than a tenth. Its colour is kept clean all the same.
    picture[picture[..., 3] < 26] = 0
    return Image.fromarray(np.clip(np.rint(picture), 0, 255).astype(np.uint8), "RGBA")


def animations():
    sine = animkit.sine
    clips = {}
    #      seconds, beats, stroke, turn of the blade, bob in units, sway of the tail, pitch of the wings backwards at rest
    for key, (seconds, beats, stroke, turn, bob, sway) in dict(idle=(5.0, 5, 40, 26, 0.007, 5), swim=(4.0, 6, 54, 34, 0.012, 7), dart=(2.0, 7, 62, 40, 0.014, 9),
                                                               book=(5.0, 5, 44, 28, 0.005, 6)).items():
        clip = clips[key] = animkit.Clip(seconds, beats * 16)
        # No beat is quite like the one before: strength and time wander once and twice in a loop.
        power = lambda p, lag=0: 1 + 0.10 * sine(p, 1, lag) + 0.06 * sine(p, 2, 70 + lag)
        beat = lambda p, late=0.0, cycles=1, b=beats: math.sin(cycles * (math.tau * b * p + 0.22 * sine(p, 1, 40)) - math.radians(late))
        clip.track("root", "position", lambda p: (0, bob * power(p) * beat(p, 60, 2), 0))
        clip.rotate("root", lambda p: (0, 0, 0))
        clip.hold("root", "scale", (1, 1, 1))
        # The body rocks against the wings, and what is soft follows late.
        clip.rotate("body", lambda p: (0.055 * stroke * power(p) * beat(p, 25), 1.5 * sine(p, 1, 200), 2.0 * sine(p, 1, 20)))
        clip.rotate("tail", lambda p: (sway * power(p) * beat(p, 120) + 3 * sine(p, 1, 80), 0, 0.55 * sway * sine(p, 1, 110) + 0.25 * sway * beat(p, 150)))
        clip.rotate("head", lambda p: (-0.06 * stroke * power(p) * beat(p, 50) + 2 * sine(p, 1, 300), 3 * sine(p, 1, 150), 2 * sine(p, 1, 240)))
        for name, side, lag in (("wing_left", -1, 7), ("wing_right", 1, 0)):
            # Positive X turns the upper edge towards the belly, positive Y takes the right wing back. The upper edge leads in both directions,
            # so that either stroke pushes water down; the wing rises at both ends of the stroke, which bends its way into an eight.
            clip.rotate(name, lambda p, side=side, lag=lag: (9 - turn * power(p, 3 * lag) * beat(p, lag - 80), side * (stroke * power(p, 3 * lag) * beat(p, lag) - 6), side * (7 * beat(p, 2 * lag + 60, 2) + 4)))
            # The blade only bends at its elbow: turned or lifted there, the sheet would tear open.
            clip.rotate(f"{name}_tip", lambda p, side=side, lag=lag: (0, side * 0.42 * stroke * power(p, 3 * lag) * beat(p, lag + 75), 0))

    # On land it lies on its belly like a drop of jelly, flat and without strength.
    flop = clips["flop"] = animkit.Clip(4.0, 32)
    flop.hold("root", "position", (0, 0.045, 0.5 * H))
    flop.hold("root", "rotation", (90, 0, 0))
    flop.track("root", "scale", lambda p: (1.10 + 0.012 * sine(p), 1, 0.62 - 0.012 * sine(p)))
    flop.rotate("body", lambda p: (0, 0, 3 + 0.8 * sine(p, 1, 30)))
    flop.rotate("tail", lambda p: (-2 + 1.2 * sine(p, 1, 90), 0, -16 + 3 * sine(p, 1, 80)))
    flop.rotate("head", lambda p: (2 + 1.5 * sine(p, 1, 200), 0, 9 + 2 * sine(p, 1, 160)))
    for name, side, droop in (("wing_left", -1, 0), ("wing_right", 1, 40)):
        flop.rotate(name, lambda p, side=side, droop=droop: (0, side * (-15 + 1.5 * sine(p, 1, droop)), side * (-16 + 0.3 * droop)))
        flop.rotate(f"{name}_tip", lambda p, side=side, droop=droop: (0, side * (6 + 2 * sine(p, 1, 60 + droop)), 0))
    return clips


if __name__ == "__main__":
    angel = build()
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", angel.json(bounds=(1.5, 1.5, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paint(angel).save(ASSETS / f"textures/entity/{NAME}.png")
    clash = int((paintkit.coverage(angel.faces(), WIDTH, HEIGHT) > 1).sum())
    print(f"{len(angel.faces())} faces, {angel.far_faces()} from afar, {clash} texels claimed twice")
