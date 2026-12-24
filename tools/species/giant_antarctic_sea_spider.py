"""Giant Antarctic sea spider (Colossendeis megalonyx): model, texture and animation.

    python tools/species/giant_antarctic_sea_spider.py            writes the three asset files
    python tools/species/giant_antarctic_sea_spider.py --layout   writes a texture that shows the layout instead

One that stands 20 cm wide from foot to foot, 16 units to the block, so 3.2 units. It stands on the ground, y = 0, with the
middle of its trunk at x = 0, z = 0.

All measures below are shares of that span. The proportions of trunk, proboscis, palps and leg joints are taken from a
drawing with scale bars, thickness and stance from photographs of living ones. A leg has three short joints at its base,
drawn as one swollen piece, then femur, first and second tibia of almost the same length, tarsus with propodus, and a claw.
The red bands lie at the beginning of both tibiae and of the tarsus, not on both sides of a knee.

Three bones move a leg: base with femur, first tibia, and the rest. The animation says where body and feet are, and
`Leg.solve` finds the joints, so that a standing foot stays where it is while the body sways.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "giant_antarctic_sea_spider"
WIDTH, HEIGHT = 256, 256
SPAN = 3.2                  # between the two feet that are farthest apart, in units
DENSITY = 300               # texels to the span
UP = np.array([0, 1.0, 0])

TRUNK_HEIGHT = 0.165        # of its middle line above the ground
SLOPE = 0.10                # the front end is held a little higher


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def direction(heading, rise):
    """Heading from the animal's right (0) towards its tail (90), and how steeply it rises; degrees."""
    h, r = np.radians(heading), np.radians(rise)
    return np.array([np.cos(h) * np.cos(r), np.sin(r), np.sin(h) * np.cos(r)])


def spine(z):
    """The middle line of the trunk."""
    return np.array([0, TRUNK_HEIGHT - SLOPE * z, z])


# ---------------------------------------------------------------------------------------------
# Tubes

def ring(point, before, after, radius, sides):
    """Corners around a joint, the first above, in the plane that halves the bend, so that both joints keep their thickness."""
    before, after = unit(before), unit(after)
    along = unit(before + after)
    side = np.cross(along, UP)
    side = unit(side) if np.linalg.norm(side) > 0.05 else np.array([1.0, 0, 0])
    over = np.cross(side, along) / max(np.dot(along, after), 0.6)
    start, turns = 0, np.radians(360 / sides * np.arange(sides))
    if sides == 6:
        turns = turns + np.radians(30)  # flat above and below
    return np.array([point + radius * (np.cos(t + start) * over + np.sin(t + start) * side) for t in turns])


def tube(mesh, island, rings, spots, corner, lane, skip=(), lanes=None, mirrored=False, spread=1.0):
    """Skin over rings. `spots` says how far along each ring lies on the texture; every side has a lane of its own there,
    or shows one of `lanes`."""
    count = len(rings[0])
    for a, b, at, to in zip(rings, rings[1:], spots, spots[1:]):
        middle = (a.mean(axis=0) + b.mean(axis=0)) / 2
        for k in range(count):
            if k in skip:
                continue
            m = (k + 1) % count
            points = [a[k], b[k], b[m], a[m]]
            half = [np.linalg.norm(r[k] - r[m]) / SPAN * DENSITY / 2 * spread for r in (a, b, b, a)]
            y = corner[1] + ((lanes[k] if lanes else k) + 0.5) * lane
            uvs = [(corner[0] + s * DENSITY, y + h * q) for s, h, q in zip((at, to, to, at), half, (-1, -1, 1, 1))]
            mesh.add([p for p in points], uvs, inside=middle, island=island,
                     attrs=[(s, q) for s, q in zip((at, to, to, at), (k, k, k + 1, k + 1))], mirrored=mirrored)


# ---------------------------------------------------------------------------------------------
# Legs

BASE, FEMUR, TIBIA_1, TIBIA_2, TARSUS, CLAW = 0.060, 0.127, 0.145, 0.139, 0.131, 0.028  # lengths
PROCESS = 0.030             # from the middle of the trunk to the joint at which a leg turns
STARTS = np.cumsum([0, PROCESS + BASE, FEMUR, TIBIA_1, TIBIA_2, TARSUS])

#        where on the trunk, heading of base, femur, first tibia and the rest; rise of femur, first tibia, second and tarsus
LEGS = {("right", 1): (-0.041, -50, -60, -52, -34, 44, 6, -40, -64),
        ("right", 2): (-0.014, -19, -12, -4, -16, 68, -14, -58, -76),
        ("right", 3): (0.014, 13, 21, 30, 38, 40, 4, -47, -62),
        ("right", 4): (0.041, 47, 55, 48, 62, 60, -4, -44, -74),
        ("left", 1): (-0.041, -50, -42, -32, -46, 64, -12, -50, -72),
        ("left", 2): (-0.014, -17, -23, -13, -2, 42, 0, -52, -62),
        ("left", 3): (0.014, 15, 9, 20, 13, 55, -10, -48, -78),
        ("left", 4): (0.041, 49, 50, 63, 56, 36, 12, -42, -62)}
SIDES = {"left": -1, "right": 1}
LEG_CORNER, LANE, STRIP = (4, 50), 6.8, 30    # four different legs lie below each other on the texture


class Leg:
    def __init__(self, key, scale):
        name, number = key
        at, *headings, up_femur, up_1, up_2, up_3 = LEGS[key]
        self.side, self.number, self.name = SIDES[name], number, f"leg_{name}_{number}"
        self.variant = (number - 1 + 2 * (name == "left")) % 4
        base, femur, first, rest = headings
        root = spine(at) + PROCESS * direction(base, 0)
        joints = [(base, 6, BASE), (femur, up_femur, FEMUR), (first, up_1, TIBIA_1), (rest, up_2, TIBIA_2), (rest, up_3, TARSUS)]
        low, high = -40, 40
        for _ in range(50):  # what lies beyond the knee bends down until the claw touches the ground
            bend = (low + high) / 2
            points, ways = [root], []
            for i, (heading, rise, length) in enumerate(joints):
                ways.append(direction(heading, rise + (bend if i > 1 else 0)))
                points.append(points[-1] + length * ways[-1])
            ways.append(direction(rest, max(up_3 + bend - 12, -86)))
            points.append(points[-1] + CLAW * ways[-1])
            low, high = (bend, high) if points[-1][1] < 0 else (low, bend)
        flip = SPAN * scale * np.array([self.side, 1, 1])
        self.points, self.ways = [p * flip for p in points], [w * (self.side, 1, 1) for w in ways]
        self.start = (spine(at) + 0.006 * direction(base, 0)) * flip
        self.hip, self.knee, self.ankle, self.foot = self.points[0], self.points[2], self.points[3], self.points[6]
        self.hinge = unit(np.cross(self.knee - self.hip, self.foot - self.knee))

    def ring(self, i, radius, sides, shrink=1.0):
        """Around the joint at which piece i begins."""
        return ring(self.points[i], self.ways[max(i - 1, 0)], self.ways[min(i, 5)], SPAN * radius * shrink, sides)

    def solve(self, hip, foot, curl=0.0):
        """How the three bones are turned, in the space of the model, when the foot stands there. `curl` bends the second
        knee further, in degrees."""
        bend = about(self.hinge, curl)
        upper, first = self.knee - self.hip, self.ankle - self.knee
        lower = first + bend @ (self.foot - self.ankle)
        a, b = np.linalg.norm(upper), np.linalg.norm(lower)
        way, rest = foot - hip, self.foot - self.hip
        far = min(np.linalg.norm(way), 0.999 * (a + b))
        e = unit(way)
        n = about(UP, -np.degrees(np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0]))) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((a * a + far * far - b * b) / (2 * a * far), -1, 1)
        knee = a * (cos * e + np.sqrt(1 - cos * cos) * np.cross(e, n))

        def turn(new, old):
            def axes(v, hinge):
                v = unit(v)
                return np.stack([v, hinge, np.cross(v, hinge)], axis=1)
            old_hinge = unit(self.hinge - unit(old) * np.dot(unit(old), self.hinge))
            return axes(new, unit(n - unit(new) * np.dot(unit(new), n))) @ axes(old, old_hinge).T
        thigh, shin = turn(knee, upper), turn(far * e - knee, lower)
        return thigh, shin, shin @ bend

    def add_to(self, model):
        corner = LEG_CORNER[0], LEG_CORNER[1] + self.variant * STRIP
        first = self.side > 0  # whose texels are painted: one leg of each kind
        names = [self.name, f"{self.name}_mid", f"{self.name}_tip"]
        upper, middle, tip = (model.bone(n, p, v) for n, p, v in zip(names, ["body", *names[:2]], (self.hip, self.knee, self.ankle)))
        island = f"leg_{self.variant}"
        s = STARTS
        root = ring(self.start, self.ways[0], self.ways[0], SPAN * 0.0135, 4)
        swollen = ring(self.hip + 0.45 * (self.points[1] - self.hip), self.ways[0], self.ways[0], SPAN * 0.0150, 4)
        tube(upper, island, [root, swollen, self.ring(1, 0.0098, 4), self.ring(2, 0.0092, 4)], (0.006, PROCESS + 0.45 * BASE, s[1], s[2]), corner, LANE, mirrored=not first)
        tube(middle, island, [self.ring(2, 0.0104, 3), self.ring(3, 0.0082, 3)], (s[2], s[3]), corner, LANE, mirrored=not first)
        end = self.ring(5, 0.0048, 3)
        tube(tip, island, [self.ring(3, 0.0088, 3), self.ring(4, 0.0066, 3), end], (s[3], s[4], s[5]), corner, LANE, mirrored=not first)
        self.claw(tip, island, end, corner, first)

        # From afar every piece is a roof of two sheets, as wide and as high as the piece.
        far = [Mesh(), Mesh(), Mesh()]
        for name, mesh in zip(names, far):
            model.far[name] = mesh
        roof = dict(skip=(1,), mirrored=True)
        tube(far[0], island, [ring(self.start, self.ways[0], self.ways[0], SPAN * 0.0150, 3), self.ring(1, 0.0125, 3), self.ring(2, 0.0112, 3)], (0.006, s[1], s[2]), corner, LANE, **roof)
        tube(far[1], island, [self.ring(2, 0.0112, 3), self.ring(3, 0.0100, 3)], (s[2], s[3]), corner, LANE, **roof)
        point = ring(self.foot, self.ways[5], self.ways[5], SPAN * 0.0030, 3)
        point[:, 1] = np.maximum(point[:, 1], 0)
        tube(far[2], island, [self.ring(3, 0.0100, 3), self.ring(4, 0.0082, 3), point], (s[3], s[4], s[5] + CLAW), corner, LANE, **roof)

    def claw(self, mesh, island, end, corner, first):
        for k, m, lane in ((0, 1, 0), (2, 0, 2)):
            y = corner[1] + (lane + 0.5) * LANE
            mesh.add([end[k], end[m], self.foot], [(corner[0] + STARTS[5] * DENSITY, y - 1), (corner[0] + STARTS[5] * DENSITY, y + 1), (corner[0] + (STARTS[5] + CLAW) * DENSITY, y)],
                     inside=end.mean(axis=0) - 0.01 * UP, island=island, attrs=[(STARTS[5], lane), (STARTS[5], lane + 1), (STARTS[5] + CLAW, lane + 0.5)], mirrored=not first)


def scale_of_legs():
    """What makes the two feet that are farthest apart stand exactly one span from each other."""
    feet = [Leg(key, 1.0).foot for key in LEGS]
    return SPAN / max(np.linalg.norm(a - b) for a in feet for b in feet)


# ---------------------------------------------------------------------------------------------
# Trunk and what it carries

TRUNK = [(-0.061, 0.0122), (-0.030, 0.0136), (0.056, 0.0096)]      # along, radius
PROBOSCIS = [(-0.004, 0.0100), (0.030, 0.0112), (0.100, 0.0150), (0.136, 0.0130)]
DROOP = -17                 # degrees
SNOUT = np.array([0, -0.001, -0.058])

TRUNK_CORNER, PROBOSCIS_CORNER, PALP_CORNER, OVIGER_CORNER = (24, 2), (72, 2), (126, 2), (126, 20)
CAP, REAR, CONE, TAIL, COIL = (194, 8), (204, 8), (212, 2), (226, 2), (240, 2)


def polygon(mesh, points, uvs, island, outward, attrs):
    """A convex cap of six corners as two quads."""
    for ks in ((0, 1, 2, 3), (3, 4, 5, 0)):
        mesh.add([points[k] for k in ks], [uvs[k] for k in ks], outward=outward, island=island, attrs=[attrs[k] for k in ks])


def cap(mesh, corners, centre, island, outward):
    middle = corners.mean(axis=0)
    turns = np.radians(30 + 60 * np.arange(6))
    size = np.linalg.norm(corners[0] - middle) / SPAN * DENSITY
    flat = [(np.sin(t), -np.cos(t)) for t in turns]
    polygon(mesh, corners, [(centre[0] + size * a, centre[1] + size * b) for a, b in flat], island, outward, flat)


def path_rings(points, radii, sides):
    ways = [b - a for a, b in zip(points, points[1:])]
    return [ring(p, ways[max(i - 1, 0)], ways[min(i, len(ways) - 1)], SPAN * r, sides) for i, (p, r) in enumerate(zip(points, radii))]


def lengths(points):
    return np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(points, points[1:])])]) / SPAN


#            outwards, up and along from the middle of the trunk; the last point of a palp feels the ground
PALPS = {"left": [(0.009, -0.004, -0.054), (0.036, -0.016, -0.111), (0.049, -0.079, -0.136), (0.044, -0.133, -0.150)],
         "right": [(0.009, -0.004, -0.054), (0.030, -0.010, -0.114), (0.055, -0.072, -0.131), (0.062, -0.127, -0.136)]}
OVIGERS = {"left": [(0.008, -0.008, -0.044), (0.022, -0.062, -0.052), (0.012, -0.088, -0.098)],
           "right": [(0.008, -0.008, -0.044), (0.026, -0.058, -0.062), (0.020, -0.092, -0.092)]}


def placed(points, side, scale):
    return [scale * SPAN * (np.array([side * x, y, z]) + (0, TRUNK_HEIGHT, 0)) for x, y, z in points]


def add_trunk(mesh, scale):
    points = [scale * SPAN * spine(z) for z, _ in TRUNK]
    rings = path_rings(points, [scale * r for _, r in TRUNK], 6)
    tube(mesh, "trunk", rings, [z + 0.061 for z, _ in TRUNK], TRUNK_CORNER, 5, spread=0.96)
    cap(mesh, rings[-1], REAR, "rear", (0, 0, 1))
    # the knob with the four eyes, between the first legs
    foot, k = scale * SPAN * (spine(-0.046) + (0, 0.009, 0)), scale * SPAN
    base = [foot + k * np.array(p) for p in ((-0.0085, 0, -0.0085), (0.0085, 0, -0.0085), (0.0085, 0, 0.0085), (-0.0085, 0, 0.0085))]
    top = foot + k * np.array([0, 0.018, -0.001])
    for i in range(4):
        mesh.add([base[i], base[(i + 1) % 4], top], [(CONE[0] + 0.5, CONE[1] + 7.5), (CONE[0] + 7.5, CONE[1] + 7.5), (CONE[0] + 4, CONE[1] + 0.5)], inside=foot, island="cone",
                 attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=i > 0)
    # the tiny abdomen, a peg that points up and back
    start, end = scale * SPAN * spine(0.050), scale * SPAN * (spine(0.050) + (0, 0.022, 0.027))
    peg = path_rings([start, end], [0.0056 * scale, 0.0022 * scale], 3)
    for i in range(3):
        j = (i + 1) % 3
        mesh.add([peg[0][i], peg[0][j], peg[1][j], peg[1][i]], [(TAIL[0] + 0.5, TAIL[1] + 9.5), (TAIL[0] + 4.5, TAIL[1] + 9.5), (TAIL[0] + 4.5, TAIL[1] + 0.5), (TAIL[0] + 0.5, TAIL[1] + 0.5)],
                 inside=(start + end) / 2, island="tail", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=i > 0)


def snout(scale):
    return scale * SPAN * (spine(SNOUT[2]) + (0, SNOUT[1], 0))


def add_proboscis(mesh, scale):
    way = direction(-90, DROOP)
    points = [snout(scale) + scale * SPAN * z * way for z, _ in PROBOSCIS]
    rings = path_rings(points, [scale * r for _, r in PROBOSCIS], 6)
    tube(mesh, "proboscis", rings, [z + 0.004 for z, _ in PROBOSCIS], PROBOSCIS_CORNER, 5.4, spread=0.96)
    cap(mesh, rings[-1], CAP, "mouth", way)
    return points[-1]


def build():
    scale = scale_of_legs()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", scale * SPAN * spine(0))
    add_trunk(body, scale)
    snout_mesh = model.bone("proboscis", "body", snout(scale))
    add_proboscis(snout_mesh, scale)
    for name, side in SIDES.items():
        points = placed(PALPS[name], side, scale)
        rings = path_rings(points, [scale * r for r in (0.0052, 0.0050, 0.0044, 0.0034)], 3)
        spots = lengths(points)
        first, second = model.bone(f"palp_{name}", "body", points[0]), model.bone(f"palp_{name}_tip", f"palp_{name}", points[1])
        tube(first, "palp", rings[:2], spots[:2], PALP_CORNER, 4, mirrored=side < 0)
        tube(second, "palp", rings[1:], spots[1:], PALP_CORNER, 4, mirrored=side < 0)
        for bone, a, b in ((f"palp_{name}", 0, 1), (f"palp_{name}_tip", 1, 3)):
            model.far[bone] = Mesh()
            tube(model.far[bone], "palp", [rings[a], rings[b]], (spots[a], spots[b]), PALP_CORNER, 4, skip=(1,), mirrored=True)

        points = placed(OVIGERS[name], side, scale)
        rings = path_rings(points, [scale * r for r in (0.0046, 0.0044, 0.0036)], 3)
        mesh = model.bone(f"oviger_{name}", "body", points[0])
        tube(mesh, "oviger", rings, lengths(points), OVIGER_CORNER, 4, mirrored=side < 0)
        # its end is curled into a ring
        ahead = unit((points[2] - points[1]) * (0.3, 1, 1))
        over, middle, size = np.cross(ahead, (1, 0, 0)), points[2] + scale * SPAN * 0.007 * ahead, scale * SPAN * 0.0100
        mesh.add([middle + size * (a * ahead + b * over) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(COIL[0] + x, COIL[1] + y) for x, y in ((0, 0), (8, 0), (8, 8), (0, 8))],
                 outward=(side, 0, 0), island="coil", attrs=[(-1, -1), (1, -1), (1, 1), (-1, 1)], mirrored=side < 0)
        model.far[f"oviger_{name}"] = Mesh()
    add_far(model, scale)
    for key in LEGS:
        Leg(key, scale).add_to(model)
    return model


def add_far(model, scale):
    """Trunk and proboscis as tubes of three sides."""
    body, front = Mesh(), Mesh()
    model.far["body"], model.far["proboscis"] = body, front
    ends = TRUNK[0][0], TRUNK[-1][0]
    rings = path_rings([scale * SPAN * spine(z) for z in ends], [scale * 0.0165, scale * 0.0140], 3)
    tube(body, "trunk", rings, [z + 0.061 for z in ends], TRUNK_CORNER, 5, lanes=(0, 2, 4), mirrored=True, spread=0.4)
    way = direction(-90, DROOP)
    at = (-0.004, 0.088, 0.136)
    rings = path_rings([snout(scale) + scale * SPAN * z * way for z in at], [scale * r for r in (0.0115, 0.0172, 0.0135)], 3)
    tube(front, "proboscis", rings, [z + 0.004 for z in at], PROBOSCIS_CORNER, 5.4, lanes=(0, 2, 4), mirrored=True, spread=0.4)


# ---------------------------------------------------------------------------------------------
# Texture

STRAW = [(182, 112, 38), (220, 154, 54), (240, 184, 76), (250, 210, 112)]
RED, PALE = (218, 76, 26), (226, 200, 140)
YS, XS = np.mgrid[0:HEIGHT, 0:WIDTH]


def straw(tone, seed):
    tone = tone + 0.16 * (noise(XS / 7, YS / 5, seed) - 0.5) + 0.05 * (cell_random(XS, YS, seed + 1) - 0.5)
    return ramp(tone, [0.0, 0.35, 0.7, 1.0], STRAW)


#         tone of each side, from the first beside the ridge above
FOUR, THREE = (0.80, 0.55, 0.55, 0.80), (0.78, 0.50, 0.78)


def paint_leg(variant):
    def painter(attrs):
        s, side = attrs[..., 0], np.floor(np.clip(attrs[..., 1], 0, 3.99)).astype(int)
        start = STARTS
        tone = np.where(s < start[2], np.take(FOUR, side), np.take(THREE, np.minimum(side, 2)))
        colour = straw(tone, 11 + variant)
        # seams between the short joints at the base, and a paler skin at their ends
        for at in (PROCESS, PROCESS + 0.40 * BASE, PROCESS + 0.78 * BASE, start[1]):
            colour = mix(colour, (196, 118, 42), 0.42 * step(0.0030, 0.0014, np.abs(s - at)))
        colour = mix(colour, (232, 146, 52), 0.45 * step(start[2] - 0.050, start[2], s) * (s < start[2]))
        # the red bands; each fades out towards the foot
        for i, long in ((2, 0.050), (3, 0.044), (4, 0.038)):
            long = long * (0.86 + 0.32 * cell_random(variant, i, 3))
            band = (s >= start[i]) * step(start[i] + long + 0.012, start[i] + long - 0.012, s)
            shade = np.where(side == 1, 0.80, 1.0)[..., None]
            colour = mix(colour, np.array(RED) * shade, 0.92 * band)
        colour = mix(colour, PALE, 0.55 * step(start[4] + 0.045, start[4] + 0.075, s))
        colour = mix(colour, (176, 120, 60), 0.6 * step(0.0026, 0.0012, np.abs(s - (start[4] + 0.068))))  # tarsus and propodus
        return mix(colour, (120, 66, 32), 0.85 * step(start[5] - 0.002, start[5] + 0.004, s))
    return painter


def paint_trunk(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    tone = np.take((0.66, 0.48, 0.42, 0.48, 0.66, 0.90), np.floor(np.clip(q, 0, 5.99)).astype(int))
    colour = straw(tone, 21)
    for at in (0.034, 0.061, 0.088):   # where the segments have grown together there is but a faint line
        colour = mix(colour, (184, 116, 48), 0.30 * step(0.004, 0.0015, np.abs(s - at)))
    return colour


def paint_proboscis(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    tone = np.take((0.72, 0.52, 0.42, 0.52, 0.72, 0.90), np.floor(np.clip(q, 0, 5.99)).astype(int))
    colour = straw(tone, 31)
    colour = mix(colour, (222, 138, 78), 0.50 * step(0.050, 0.004, s))
    colour = mix(colour, (164, 92, 36), 0.5 * step(0.006, 0.003, s))
    return mix(colour, (214, 132, 58), 0.45 * step(0.122, 0.139, s))


def paint_mouth(attrs):
    """Blunt, with the three-cornered mouth in the middle."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = straw(np.full(x.shape, 0.62), 33)
    slit = np.min([paintkit.segment_distance(x, y, (0, 0), (0.55 * np.sin(t), -0.55 * np.cos(t)))[0] for t in np.radians((0, 120, 240))], axis=0)
    return mix(colour, (92, 44, 26), 0.9 * step(0.36, 0.16, slit))


def paint_thin(attrs):
    """Palps and ovigers are paler than the legs and look a little glassy."""
    colour = mix(straw(np.where(np.floor(attrs[..., 1]) == 1, 0.45, 0.78), 41), (232, 214, 170), 0.55)
    joint = np.min([np.abs(attrs[..., 0] - at) for at in (0.066, 0.100, 0.138, 0.170)], axis=0)
    return mix(colour, (186, 138, 76), 0.45 * step(0.003, 0.0012, joint))


def paint_cone(attrs):
    x, up = attrs[..., 0], attrs[..., 1]
    colour = straw(0.65 + 0.25 * up, 51)
    return mix(colour, (44, 24, 22), 0.95 * (np.hypot((x - 0.5) * 1.0, (up - 0.42) * 1.1) < 0.15))


def coil(attrs):
    """Which texels belong to the curled end of an oviger."""
    return np.abs(np.hypot(attrs[..., 0], attrs[..., 1]) - 0.70) < 0.27


def paint(model):
    faces = model.faces()
    colour, painted, holes = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"trunk": paint_trunk, "proboscis": paint_proboscis, "mouth": paint_mouth, "palp": paint_thin, "oviger": paint_thin, "cone": paint_cone,
                "rear": lambda a: straw(np.full((HEIGHT, WIDTH), 0.5), 61), "tail": lambda a: straw(0.5 + 0.3 * a[..., 1], 63), "coil": paint_thin}
    painters |= {f"leg_{i}": paint_leg(i) for i in range(4)}
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        painted |= mask
        if island == "coil":
            holes = mask & ~coil(attrs)
    colour, painted = paintkit.bleed(colour, painted, 2)
    return colour, painted & ~holes


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def share(phase, start, end):
    return np.clip((phase - start) / (end - start), 0, 1)


#         which legs feel their way, when, and how high and how far to the front the foot goes on its way (shares of the span)
STEPS = {"leg_right_2": (0.03, 0.31, 0.060, 0.030), "leg_left_4": (0.35, 0.62, 0.050, -0.026), "leg_left_1": (0.66, 0.96, 0.070, 0.034)}


# Eight legs, each lifted once in a walking cycle. The wave runs from back to front on either side, but as in living ones it is not regular.
CYCLE = 16.0                # seconds
SPEED = 0.013               # spans in a second, which is the cruise speed in its FishBiology
SWING = 0.24                # part of the cycle in which a foot is in the water
HIGH = 0.055
LIFTS = {"leg_right_4": 0.02, "leg_right_3": 0.27, "leg_right_2": 0.50, "leg_right_1": 0.77,
         "leg_left_4": 0.41, "leg_left_3": 0.64, "leg_left_2": 0.91, "leg_left_1": 0.13}


def standing(leg, phase):
    """Where a foot is in `idle`, and how far it is curled: three legs are lifted one after another and set down where they stood."""
    if leg.name not in STEPS:
        return leg.foot, 0.0
    start, end, high, ahead = STEPS[leg.name]
    t = share(phase, start, end)
    lift = np.sin(np.pi * t) ** 2
    # Curled the other way, that is stretched, so that no gap opens on the outer side of the knee.
    return leg.foot + SPAN * np.array([-leg.side * 0.012 * lift, high * lift, -ahead * np.sin(2 * np.pi * t) * lift ** 0.5]), -9 * lift


def walking(leg, phase):
    """The same in `walk`. On the ground a foot goes back exactly as fast as the animal goes ahead, so that it does not slide."""
    stride = SPEED * CYCLE * (1 - SWING)
    t = (phase - LIFTS[leg.name]) % 1.0
    if t >= SWING:
        return leg.foot + SPAN * np.array([0, 0, stride * ((t - SWING) / (1 - SWING) - 0.5)]), 0.0
    t /= SWING
    lift = np.sin(np.pi * t) ** 2
    ahead = 0.5 - t * t * (3 - 2 * t)
    return leg.foot + SPAN * np.array([-leg.side * 0.010 * lift, HIGH * lift, stride * ahead]), -9 * lift


def movement(clip, feet, shift, tilt):
    """The body moves by `shift` and turns by `tilt`, the feet are where `feet` says, and the joints follow."""
    scale = scale_of_legs()
    legs, middle = [Leg(key, scale) for key in LEGS], scale * SPAN * spine(0)
    cache = {}

    def pose(phase):
        if phase not in cache:
            turn = tilt(phase)
            result = {"body": turn}
            for leg in legs:
                foot, curl = feet(leg, phase)
                hip = middle + shift(phase) + turn @ (leg.hip - middle)
                thigh, shin, tip = leg.solve(hip, foot, curl)
                result[leg.name], result[f"{leg.name}_mid"], result[f"{leg.name}_tip"] = turn.T @ thigh, thigh.T @ shin, shin.T @ tip
            cache[phase] = result
        return cache[phase]
    clip.track("body", "position", lambda phase: shift(phase) * (-1, 1, 1))
    for bone in pose(0.0):
        clip.rotate(bone, lambda phase, b=bone: angles(pose(phase)[b]))
    return clip


def feelers(clip, n):
    """Proboscis, palps and ovigers, `n` times in the clip."""
    clip.rotate("proboscis", lambda p: (1.6 * sine(p, n, 30), 2.4 * sine(p, n, 110), 0))
    for name, side in SIDES.items():
        lag = 100 * (side > 0)
        clip.rotate(f"palp_{name}", lambda p, g=lag: (3.5 * sine(p, 2 * n, g) - 2.0, 6 * sine(p, n, g + 40), 0))
        clip.rotate(f"palp_{name}_tip", lambda p, g=lag: (7 * sine(p, 2 * n, g + 60) - 4.5, 7 * sine(p, n, g + 80), 0))
        clip.rotate(f"oviger_{name}", lambda p, g=lag: (3 * sine(p, n, g), 0, 2 * sine(p, n, g + 70)))
    return clip


def animations():
    """In `idle` the body sways on its standing feet, in `walk` it goes ahead on them."""
    idle = movement(animkit.Clip(8.0, 80), standing,
                    lambda p: SPAN * np.array([0.0060 * sine(p), 0.0045 * sine(p, 2, 50), 0.0050 * sine(p, 1, 100)]),
                    lambda p: about((1, 0, 0), 1.3 * sine(p, 1, 60)) @ about((0, 0, 1), 1.2 * sine(p, 1, 150)))
    walk = movement(animkit.Clip(CYCLE, 100), walking,
                    lambda p: SPAN * np.array([0.0060 * sine(p, 1, 40), 0.0040 * sine(p, 2, 50), 0]),
                    lambda p: about((1, 0, 0), 1.0 * sine(p, 2, 60)) @ about((0, 0, 1), 1.2 * sine(p, 1, 150)))
    return {"idle": feelers(idle, 1), "walk": feelers(walk, 2)}


def report(model):
    """The measures the game wants to know, as shares of the span."""
    scale = scale_of_legs()
    legs = [Leg(key, scale) for key in LEGS]
    every = np.array([p for face in model.faces() for p in face.points])
    knees = [max(leg.knee[1], leg.ankle[1]) / SPAN for leg in legs]
    print(f"{len(model.faces())} faces, {model.far_faces()} from afar; legs scaled by {scale:.3f}")
    print(f"from {np.round(every.min(axis=0) / SPAN, 3)} to {np.round(every.max(axis=0) / SPAN, 3)}, middle of the trunk {scale * TRUNK_HEIGHT:.3f}, "
          f"knees {min(knees):.3f} to {max(knees):.3f}, mouth {add_proboscis(Mesh(), scale)[1] / SPAN:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal = build()
    report(animal)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.5, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    clash = int((paintkit.coverage(animal.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
