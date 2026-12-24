"""Roosterfish or pez gallo (Nematistius pectoralis): model, texture and animations.

    python tools/species/roosterfish.py            writes the three asset files
    python tools/species/roosterfish.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs through the stalk of the tail. They are taken from photographs
of fresh adults exactly from the side: the body is 24 % deep, deepest under the comb, and more than half of
that wide; the gill cover ends at 21 %, the comb stands from 23 to 37 %, the second dorsal fin begins at
39 %, the anal fin at 57 %.

The seven long spines of the comb are single threads, joined by skin only near the back. They stand up when
the fish hovers or strikes, and otherwise lie in a groove of the back. Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "roosterfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 14.4
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 28            # texels per unit: a texel is 2.2 mm of fish
EYE_DENSITY = 48
AXIS = 2.17             # height of the axis: the tips of the anal and tail fins, the lowest part, end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 1.75, -0.80, 0.90, 0.50),
    (1.0, 3.05, -1.85, 1.70, 0.10),
    (2.5, 4.50, -2.95, 2.50, -0.50),
    (5.0, 6.65, -4.55, 3.60, -1.50),
    (7.6, 8.80, -5.85, 4.50, -2.70),
    (10.0, 10.50, -6.65, 5.10, -2.30),
    (12.5, 11.95, -7.10, 5.60, -1.40),
    (16.0, 13.35, -7.45, 6.15, -0.10),
    (20.0, 14.40, -7.85, 6.50, 1.10),
    (25.0, 15.30, -8.25, 6.65, 2.00),
    (29.0, 15.40, -8.65, 6.65, 2.20),
    (34.5, 14.75, -9.05, 6.50, 2.05),
    (40.0, 13.50, -9.30, 6.15, 1.70),
    (47.0, 11.60, -9.50, 5.45, 1.20),
    (54.0, 9.30, -9.35, 4.60, 0.70),
    (60.0, 7.10, -8.45, 3.80, 0.35),
    (66.0, 4.95, -6.30, 2.95, 0.10),
    (74.0, 2.60, -3.20, 1.85, 0.00),
    (82.0, 1.70, -1.70, 1.10, 0.00),
    (86.0, 1.60, -1.60, 0.90, 0.00),
])
MOUTH_CORNER = 7.6
JOINTS = (40.0, 66.0, 82.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 18, 36, 52, 72, 90),
    (4.4, 0, 13, 26, 39, 76, 90),
    (10.3, 0, 16, 32, 47, 76, 90),
    (17.0, 0, 19, 38, 56, 74, 90),
])
LOWER = (90, 67, 44, 21, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0.08, 0.26, 0.42, 0.46, 0.42, 0.28, 0.10, 0])     # how far the gill cover stands out
GILL = (16.6, 16.7, 17.2, 18.5, 20.3, 21.3, 21.1, 19.7, 17.4, 15.4)      # its edge, point by point
# The rings of the head sweep, so that the eye lies above the corner of the mouth and yet on one flat.
UPPER_LIP = (1.2, 1.2, 1.3, 1.5, 1.9, 3.0, 3.0, 3.0, 3.0, 3.0)
CORNER = (3.7, 3.8, 4.0, 4.2, 4.5, 7.6, 7.6, 7.6, 7.6, 7.6)
CHEEK = (9.4, 9.5, 9.8, 10.2, 10.4, 11.4, 11.4, 11.2, 10.9, 10.7)
NAPE = (13.2, 13.3, 13.7, 14.6, 15.7, 16.4, 16.2, 15.2, 13.8, 12.8)


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    return OUTLINE("lip", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, wide=1.0):
    """Half ring of (x, v, d). Each point may sit at its own `d`, which lets a ring sweep backwards."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        w, middle = half_width(d) * wide, lip(d)
        angle = np.radians(UPPER(f"a{i}", d) if i <= WIDEST else LOWER[i - WIDEST])
        end = top(d) if i <= WIDEST else bot(d)
        # The belly is a little fuller than an ellipse: the cross-section of the trunk is nearly round.
        x, rise = (np.sin(angle), np.cos(angle)) if i <= WIDEST else (np.sin(angle)**0.88, np.cos(angle)**0.94)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    # A low fleshy ridge on either side of the stalk.
    for i, share in ((WIDEST - 1, 0.35), (WIDEST, 1.0), (WIDEST + 1, 0.35)):
        ring[i, 0] += share * np.interp(ring[i, 2], [70, 82, 87], [0, 0.30, 0.20])
    return ring


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(ring[:, 2], [0.0, 3.0], [0.75, 0.0]) * ring[:, 0] / half_width(ring[:, 2])
    return ring


def snout(ds):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(ds)
    d = ring[WIDEST, 2]
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.75, 0.12), (0.5, 0.20), (0.25, 0.25), (0, 0.25))]
    return rounded(ring)


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def rings():
    gill = section(GILL)
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP * (0.35 + 0.65 * gill[:, 0] / gill[:, 0].max()))
    shoulder[:, 2] -= 0.04 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] *= 1.10
    fork[:, 2] += (1.3, 1.5, 2.0, 2.7, 3.3, 3.7, 3.3, 2.7, 1.9, 1.3)
    after = section(np.array(GILL) * 0.12 + 29.8 * 0.88)
    return [place(ring) for ring in (
        snout(0.0), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(34.5), section(JOINTS[0]), section(47.0), section(54.0), section(60.0), section(JOINTS[1]), section(74.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 13, 15
EYE = dict(d=7.1, v=3.1, radius=1.45 * UNIT)
EYE_RIM = 1.12   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (364, 2), "caudal_low": (364, 64), "eye": (446, 2), "mouth": (474, 2), "gills": (484, 2), "jaw": (446, 32), "pelvic": (446, 80),
          "comb": (2, 128), "dorsal_2": (190, 134), "dorsal_low": (262, 134), "dorsal_low_tail": (364, 134), "anal": (432, 134),
          "pectoral": (190, 180), "anal_low": (310, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_2 = 39.6
DORSAL_LOW = 47.0   # behind the high front lobe
DORSAL_END = 75.5
ANAL = 57.3
ANAL_END = 74.5
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline there.
DORSAL_RAYS = Profile(("back", "high"), [
    (39.6, 6.6, 3.3), (41.0, 6.4, 3.4), (43.0, 6.0, 3.0), (47.0, 5.0, 2.1), (52.0, 4.0, 1.3), (60.0, 3.1, 0.65),
    (66.0, 2.7, 0.35), (73.0, 2.4, 0.35), (75.5, 2.8, 0.20)])
ANAL_RAYS = Profile(("back", "high"), [
    (57.3, 6.2, 5.0), (58.4, 6.2, 4.9), (60.0, 5.4, 3.7), (62.0, 4.4, 2.4), (64.0, 3.7, 1.5), (66.0, 3.2, 0.9), (70.0, 2.7, 0.35), (74.5, 2.8, 0.20)])

# The comb: base, middle handle and tip of the curve each spine follows, from the first to the last.
SPINE_BASES = [(23.6, 15.1), (25.6, 15.3), (27.8, 15.4), (30.0, 15.3), (32.4, 15.0), (34.7, 14.7), (37.0, 14.2)]
SPINE_BENDS = [(28.0, 36.0), (32.0, 36.5), (35.0, 34.5), (38.5, 33.0), (41.5, 31.0), (44.0, 28.5), (46.5, 25.5)]
SPINE_TIPS = [(48.5, 41.8), (53.5, 40.0), (56.0, 36.0), (60.5, 34.0), (61.5, 29.5), (64.5, 26.5), (63.5, 21.5)]
# A sheet that holds all of them; the first and the last point lie in the back.
COMB = [(22.6, 13.2), (25.4, 27.0), (33.4, 37.6), (48.6, 42.9), (55.6, 41.9), (66.6, 28.0), (64.8, 20.6), (38.2, 12.2)]
WEB_AT = 0.30       # the skin between the spines ends at the latest at this share of their curves


def spine(i, t):
    """Points of the curve of a spine, 0 at its base and 1 at its tip, in per cent."""
    t = np.asarray(t, float)[..., None]
    a, b, c = (np.array(points[i]) for points in (SPINE_BASES, SPINE_BENDS, SPINE_TIPS))
    return a * (1 - t)**2 + 2 * b * t * (1 - t) + c * t**2


class Comb(Fin):
    """The first dorsal fin: one flat sheet, out of which the texture cuts the threads."""

    def __init__(self):
        self.rays = np.array([(spine(i, 0.0), spine(i, WEB_AT)) for i in range(len(SPINE_BASES))]) * UNIT
        self.corners = np.array(COMB) * UNIT
        self.low, self.high = self.corners.min(axis=0), self.corners.max(axis=0)
        edge = np.roll(self.corners, -1, axis=0) - self.corners
        for i in range(len(SPINE_BASES)):
            for point in spine(i, np.linspace(0, 1, 30)) * UNIT:
                away = point - self.corners
                assert (edge[:, 0] * away[:, 1] - edge[:, 1] * away[:, 0]).max() < -0.02, f"spine {i} leaves its sheet at {point / UNIT}"

    def quads(self):
        for quad in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            yield [self.corners[i] for i in quad]


class Blade(Fin):
    """A sickle-shaped fin. Its stations run from the root to the tip, each a pair of points on the leading
    and on the trailing edge; so `along` leads across the blade, and lines of the same `along` run as its
    rays do, nearly parallel to the leading edge. The first station is left as it is, for the root."""

    def __init__(self, stations, columns, pad):
        self.rays = np.asarray(stations, float)
        self.columns = list(columns)
        lead, trail = self.rays[:, 0], self.rays[:, 1]
        across = trail - lead
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        inner, outer = lead - pad * across, trail + pad * across
        inner[0], outer[0] = lead[0], trail[0]
        end = self._unit(self.rays[-1].mean(axis=0) - self.rays[-2].mean(axis=0))
        inner[-1] += pad * end
        outer[-1] += pad * end
        for edge, points, way in ((inner, lead, -across), (outer, trail, across)):
            for _ in range(8):
                for a, b in zip(self.columns, self.columns[1:]):
                    line = edge[b] - edge[a]
                    normal = np.array([-line[1], line[0]]) / np.linalg.norm(line)
                    normal *= np.sign(normal @ (way[a] + way[b])) or 1.0
                    over = max((normal @ (points[i] - edge[a]) + pad for i in range(a + 1, b)), default=0)
                    if over > 0:
                        for i in (a, b):
                            if i > 0:
                                edge[i] += over * way[i]
        self.inner, self.outer = inner, outer
        every = np.concatenate([inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def blade(lead, trail, count, columns, pad=0.05):
    """A Blade between two edges given by a few points each; the points between them lie on smooth curves."""
    def curve(points):
        points = np.asarray(points, float) * UNIT
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        want = np.linspace(0, 1, count)
        # a cubic through the points (Catmull-Rom), sampled evenly
        slope = np.gradient(points, run, axis=0)
        i = np.clip(np.searchsorted(run, want * run[-1], side="right") - 1, 0, len(run) - 2)
        h = (run[i + 1] - run[i])[:, None]
        t = ((want * run[-1] - run[i])[:, None]) / h
        return ((2 * t**3 - 3 * t**2 + 1) * points[i] + (t**3 - 2 * t**2 + t) * h * slope[i]
                + (3 * t**2 - 2 * t**3) * points[i + 1] + (t**3 - t**2) * h * slope[i + 1])
    return Blade(np.stack([curve(lead), curve(trail)], axis=1), columns, pad)


def long_fin(profile, outline, start, end, count, columns, down):
    """A stretch of the second dorsal or of the anal fin, by its rays."""
    rays = []
    for d in np.linspace(start, end, count):
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + (profile("back", d), down * profile("high", d))) * UNIT))
    return Fin(rays, columns, pad=0.05, embed=0.17)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # One slender lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(81.8, -0.25), (84.0, 2.7), (86.5, 6.0), (90.2, 9.6), (94.8, 12.4), (99.7, 14.1)], [(88.2, -0.25), (89.0, 2.0), (90.9, 5.0), (93.8, 8.1), (97.1, 11.0), (100.0, 13.5)], 17, [0, 4, 9, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.0, 1.2), (4.5, 1.8), (11.0, 1.4), (18.0, -0.2), (25.4, -3.2)], [(-1.0, -1.3), (2.4, -2.2), (5.5, -1.7), (11.0, -0.8), (17.5, -1.6), (25.2, -3.6)], 17, [0, 5, 10, 16])
    pelvic = blade([(-0.8, 1.2), (5.0, 1.2), (10.8, -0.6)], [(-0.8, -1.4), (3.4, -3.1), (7.2, -3.1), (10.6, -1.2)], 13, [0, 4, 8, 12])
    return {"comb": Comb(), "caudal": caudal, "caudal_low": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_2": long_fin(DORSAL_RAYS, top, DORSAL_2, DORSAL_LOW, 9, [0, 2, 5, 8], 1),
            "dorsal_low": long_fin(DORSAL_RAYS, top, DORSAL_LOW, JOINTS[1], 15, [0, 7, 14], 1),
            "dorsal_low_tail": long_fin(DORSAL_RAYS, top, JOINTS[1], DORSAL_END, 9, [0, 4, 8], 1),
            "anal": long_fin(ANAL_RAYS, bot, ANAL, JOINTS[1], 9, [0, 2, 4, 8], -1),
            "anal_low": long_fin(ANAL_RAYS, bot, JOINTS[1], ANAL_END, 9, [0, 4, 8], -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.25, -0.3, 22.6)
PECTORAL = axes([0.22, -0.02, 0.97], [-0.05, 1, 0])
PELVIC_ORIGIN = at(1.7, -7.7, 23.4)
PELVIC = axes([0.18, -0.50, 0.85], [0.40, -0.80, -0.45])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 32))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.4))
    model.bone("dorsal_fin_1", "body", at(0, *SPINE_BASES[0][::-1]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2)), DORSAL_2))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL)), ANAL))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def middle(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, middle(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, POINTS - 1]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It is hardly narrower than the skin where the joint bends little, so that it takes the same light.
    for index, mesh, narrow, low in ((FIRST_REAR, rear, 0.945, 0.975), (FIRST_TAIL, tail, 0.90, 0.95), (FIRST_CAUDAL, caudal, 0.88, 0.94)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, low, 1) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.5):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.014, 0.024, 0.030, 0.032], [0, 1, 0])
    hind = jaw_ring(9.4, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.05), jaw_ring(3.2), jaw_ring(MOUTH_CORNER, 1.04) - cover, hind], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("comb", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"),
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_low", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal_low"].add_to(caudal, corner=LAYOUT["caudal_low"], island="caudal_low", q_axis=(0, -1, 0), **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "caudal_low", "dorsal_low", "dorsal_low_tail", "anal_low"), without=("jaw",), tolerance=0.0115)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(frame)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, rise):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + rise * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    rim, dome = circle(EYE_RIM, -0.01), circle(0.72, 0.055)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about a quarter of one.

TEXEL = 1 / (DENSITY * UNIT)
WHITE = np.array((255.0, 255.0, 255.0))
DARK = np.array((40.0, 44.0, 54.0))
# The dark bands as lines on the flank, with half their breadth and their strength along each: over the
# forehead to the eye, from the nape over the gill cover, and the two that curve from the comb down and back.
BANDS = {
    "eye": ([(9.4, 10.6), (8.0, 7.4), (6.9, 4.6), (6.4, 2.6)], [1.7, 1.6, 1.3, 0.9], [0.62, 0.72, 0.78, 0.55]),
    "nape": ([(14.6, 13.6), (15.4, 9.5), (17.2, 5.4), (18.7, 2.0), (18.9, -1.0), (18.2, -2.6)], [2.5, 2.3, 2.1, 1.9, 1.5, 0.8], [0.84, 0.80, 0.70, 0.86, 0.80, 0.4]),
    "front": ([(24.0, 16.0), (26.6, 11.2), (30.4, 6.6), (33.8, 2.2), (37.5, -1.0), (43.0, -3.0), (50.0, -4.1), (57.0, -4.3), (64.0, -3.4)],
              [2.3, 2.1, 1.8, 1.5, 1.2, 0.95, 0.7, 0.5, 0.35], [0.82, 0.80, 0.78, 0.80, 0.80, 0.72, 0.60, 0.45, 0.10]),
    "hind": ([(31.0, 16.0), (34.0, 11.4), (38.5, 7.4), (45.0, 4.6), (53.0, 2.6), (62.0, 1.2), (72.0, 0.35), (83.0, 0.0)],
             [2.7, 2.2, 1.7, 1.35, 1.2, 1.05, 0.85, 0.7], [0.84, 0.82, 0.86, 0.88, 0.88, 0.86, 0.78, 0.50]),
}


def bands(d, v, names, wander):
    """How dark the bands are at each place, 0..1. Their edges are soft and a little uneven."""
    shade = np.zeros(d.shape)
    for name in names:
        points, half, strength = BANDS[name]
        away, where = paintkit.polyline_distance(d, v, points)
        spots = np.linspace(0, 1, len(points))
        breadth = np.interp(where, spots, half)
        shade = np.maximum(shade, np.interp(where, spots, strength) * step(1.40, 0.62, (away + wander) / breadth))
    return shade


def paint_skin(mask, attrs):
    """Silver, blue-grey above, with the dark bands. The flank is painted almost white, because the game shows
    about half of it when it faces east or west; painted as seen it would turn to dull grey."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    whole = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)
    wander = 0.10 * (noise(d * 0.25, v * 0.3, 11) - 0.5)
    colour = ramp(whole + wander * step(0.15, 0.4, whole), [0.0, 0.32, 0.46, 0.60, 0.74, 0.88, 1.0],
                  [(250, 252, 255), (246, 250, 254), (230, 239, 245), (204, 218, 224), (170, 188, 194), (126, 144, 150), (74, 88, 98)])
    # between the hind band and the back the silver is greenish; elsewhere it shines bluish and pinkish
    hind = np.interp(d, *np.array(BANDS["hind"][0]).T)
    colour = mix(colour, (142, 158, 128), 0.55 * step(30, 38, d) * step(80, 68, d) * step(0.2, 1.4, v - hind) * step(0.98, 0.86, whole))
    colour = mix(colour, (176, 188, 156), 0.40 * step(23, 28, d) * step(44, 36, d) * step(0.55, 0.7, whole) * step(0.35, 0.7, noise(d * 0.2, v * 0.25, 8)))
    colour = mix(colour, (196, 220, 246), 0.50 * step(0.25, 0.4, whole) * step(0.8, 0.6, whole) * step(0.42, 0.78, noise(d * 0.15, v * 0.25, 9)))
    colour = mix(colour, (248, 232, 242), 0.40 * step(0.12, 0.25, whole) * step(0.6, 0.45, whole) * step(0.45, 0.80, noise(d * 0.13 + 5, v * 0.28, 10)))
    # the dark ridge of the back, along the groove and the dorsal fins
    colour = mix(colour, (52, 62, 70), 0.75 * step(1.7, 0.5, top(d) - v) * step(21, 27, d) * step(84, 76, d) * (k < WIDEST))

    uneven = 0.8 * (noise(d * 0.3, v * 0.4, 12) - 0.5) + 0.25 * (noise(d * 1.4, v * 1.4, 13) - 0.5)
    shade = bands(d, v, ("front", "hind"), uneven)
    # the nape band goes on over the shoulder in front of the gill edge only at the top
    shade = np.maximum(shade, bands(d, v, ("nape",), uneven) * (v > 5))
    colour = mix(colour, mix(np.broadcast_to(DARK, colour.shape), (66, 66, 52), 0.5 * noise(d * 0.3, v * 0.3, 14)), shade)

    # Small scales in slanting rows: a fine glitter.
    glitter = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 3)
    rows = paintkit.cell_random((xs - ys) // 3, (xs + ys) // 3, 4)
    colour *= (1 + 0.055 * (glitter - 0.5) + 0.055 * (rows - 0.5))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(whole, [0.0, 0.10, 0.30, 0.7, 1.0], [0.95, 0.98, 1.0, 1.02, 0.97])[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.26 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 8.4))[..., None]
    # the black spot at the root of the pectoral fin
    pit = np.hypot((d - 24.2) / 2.0, (v + 1.9) / 1.15)
    colour = mix(colour, (18, 18, 24), 0.95 * step(1.12, 0.85, pit) * (ring > GILL_RING + 1))
    # the dusky root of the tail
    colour = mix(colour, (112, 118, 122), 0.55 * step(78, 84, d) * step(-2.0, 0.0, v))
    colour = mix(colour, (150, 156, 160), 0.80 * step(82, 85, d))
    colour *= (1 - 0.18 * step(80, 84, d) * (k <= WIDEST))[..., None]       # the root of the fin faces upwards and takes much light
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, glitter), colour)


def paint_head(d, v, k, ring, t, glitter):
    """Bare smooth plates: a blue-grey crown crossed by two dark bands, and silvery cheeks."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    whole = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)
    wander = 0.10 * (noise(d * 0.4, v * 0.5, 5) - 0.5) * step(4, 10, d)
    head = ramp(whole + wander, [0.0, 0.40, 0.55, 0.72, 0.88, 1.0], [(250, 252, 255), (244, 249, 253), (226, 236, 242), (184, 202, 212), (138, 156, 168), (102, 118, 132)])
    head = mix(head, (188, 214, 242), 0.55 * step(0.45, 0.78, noise(d * 0.24 + 2, v * 0.26, 4)) * step(8, 12, d) * sides * step(0.85, 0.6, whole))
    head = mix(head, (246, 228, 236), 0.40 * step(0.50, 0.80, noise(d * 0.20 + 1, v * 0.30 + 9, 7)) * sides * step(0.7, 0.55, whole))
    head = mix(head, (206, 216, 220), 0.55 * step(4.5, 1.5, d) * (v > lip(d)))        # the snout is pale
    uneven = 0.8 * (noise(d * 0.5, v * 0.6, 12) - 0.5) + 0.4 * (noise(d * 1.4, v * 1.4, 13) - 0.5)
    head = mix(head, mix(np.broadcast_to(DARK, head.shape), (70, 68, 54), 0.5 * noise(d * 0.3, v * 0.3, 14)), bands(d, v, ("eye", "nape"), uneven))
    line = (124, 136, 150)

    # The groove of the preopercle, bent forward below, and the bright plate behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(13.6, 5.2), (14.6, 2.8), (14.9, 0.0), (14.5, -2.6), (13.0, -4.6), (10.6, -5.4)])
    head *= (1 - 0.10 * sides * step(1.3, 0.2, crease))[..., None]
    head = mix(head, line, 0.50 * sides * step(1.1, 0.5, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(14.3, 5.0), (15.3, 2.6), (15.6, -0.2), (15.2, -2.9)])
    head = mix(head, WHITE, 0.50 * sides * step(1.5, 0.5, rise / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(15.2, -2.9), (17.2, -4.0), (18.8, -4.6)])
    head = mix(head, line, 0.35 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    rim = (ring > GILL_RING - 0.13) * (k > 2.6) * (k < 8.5)
    head = mix(head, (244, 247, 248), 0.65 * rim * step(7.5, 5.0, v))
    head = mix(head, line, 0.40 * (np.abs(ring - GILL_RING + 0.19) < 0.05) * (k > 2.2) * (k < 8.3))

    # The socket: a soft dusky oval round the eye.
    lid = np.hypot((d - EYE["d"]) / 1.10, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (104, 114, 122), 0.55 * step(1.60, 1.20, lid))

    # The upper jaw: a pale plate that widens backwards and ends rounded below the hind edge of the eye.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    end = 8.35 - 0.14 * (v + 2.7)**2
    over = np.interp(d, [0.0, 2.0, 5.0, 8.4], [1.35, 0.80, -0.15, -1.30])
    under = np.where(d < MOUTH_CORNER, cleft, -4.1)
    plate = np.minimum(np.minimum(over - v, v - under), end - d)
    head = mix(head, (106, 118, 128), 0.60 * step(-0.46, -0.12, plate) * step(0.8, 1.6, d) * (d < 9) * (v > under))
    head = mix(head, ramp(d, [0.0, 3.0, 6.0], [(214, 206, 208), (232, 230, 232), (242, 244, 246)]), 0.92 * step(-0.08, 0.10, plate))
    ridge, _ = paintkit.polyline_distance(d, v, [(2.5, 0.10), (5.0, -0.85), (7.8, -2.2)])
    head = mix(head, line, 0.40 * step(1.1, 0.4, ridge / TEXEL) * (plate > 0))
    head = mix(head, (74, 70, 78), 0.85 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.5) * (v < cleft + 0.26))
    for spot in ((3.9, 3.75), (4.5, 4.15)):    # the paired nostrils before the eye
        head = mix(head, (44, 50, 58), 0.8 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.24))
    return head * (1 + 0.025 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.2, 3.2, 5.0], [(222, 222, 226), (236, 240, 244), (244, 248, 253), (249, 252, 255), (250, 252, 255)])
    colour = mix(colour, (178, 180, 188), 0.40 * step(2.4, 0.4, d) * (k < 2.6))
    colour = mix(colour, (150, 162, 176), 0.45 * (np.abs(k - 1.6) < 0.13) * step(1.6, 3.0, d) * step(7.4, 5.4, d))    # fold under the lower lip
    return mix(colour, (104, 100, 108), 0.55 * (k < 1.15))


def paint_eye(attrs):
    """A black pupil with a fine golden ring in a dark amber iris, and the dusky edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(196, 170, 98), (150, 124, 62), (78, 70, 50)])
    colour = np.where((radius <= 0.70)[..., None], ramp(high, [-0.6, 0.6], [(236, 212, 134), (204, 176, 100)]), colour)
    colour = np.where((radius <= 0.55)[..., None], (8, 9, 13), colour)
    colour = np.where((radius > 0.95)[..., None], ramp(high, [-1.0, 1.0], [(110, 116, 120), (44, 50, 58)]), colour)
    return np.where((np.maximum(np.abs(a + 0.055), np.abs(b - 0.060)) < 0.028)[..., None], (244, 247, 250), colour)


def lanes(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def rayed(m, colour, pale, strength):
    return mix(colour, pale, strength * step(0.95, 0.35, m.ray / (TEXEL * UNIT)))


def ragged(m, depth):
    """The edge is cut back between the tips of the rays; the rays themselves are always whole."""
    return m.inside & (m.along <= 1 - depth * np.clip(m.across, 0, 1)) | (m.ray < 0.6 * TEXEL * UNIT)


# How high the skin reaches between two spines: far up between the first four, hardly at all behind them.
WEB = (0.95, 0.90, 0.72, 0.42, 0.26, 0.22)


def paint_comb(m, p, q):
    """Seven threads, thick and banded with pale yellow below, black and as thin as a texel allows above;
    between them mottled greenish yellow skin."""
    d, v = p / UNIT, q / UNIT
    web = m.inside & (m.along <= np.take(WEB, np.clip(m.cell, 0, len(WEB) - 1)) * (1 - 0.40 * np.sin(np.pi * np.clip(m.across, 0, 1))**0.8))
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.35, 1.0], [(84, 92, 70), (150, 158, 92), (204, 204, 128)])
    colour = mix(colour, (50, 58, 54), 0.65 * step(0.52, 0.72, noise(d * 0.7, v * 0.5, 21)))
    alpha = web | (m.inside & (m.along < 0.02))
    best = np.full(d.shape, np.inf)
    for i in range(len(SPINE_BASES)):
        away, t = paintkit.polyline_distance(d, v, spine(i, np.linspace(0, 1, 25)))
        half = np.interp(t, [0.0, 0.3, 0.65, 1.0], [0.62, 0.48, 0.30, 0.19])
        here = (away < half) & (away < best)
        # pale rings, wider apart towards the tip and shifted from spine to spine
        shift = (0.02, 0.09, 0.0, 0.06, 0.03, 0.10, 0.04)[i]
        pale = ((t - shift > 0.10) & (t - shift < 0.17)) | ((t - shift > 0.25) & (t - shift < 0.31)) | ((t - shift > 0.42) & (t - shift < 0.46))
        thread = np.where(pale[..., None], (208, 208, 136), ramp(t, [0, 0.5, 1], [(30, 34, 38), (24, 26, 32), (44, 46, 52)]))
        colour, alpha, best = np.where(here[..., None], thread, colour), alpha | here, np.where(here, away, best)
    return colour, alpha


def paint_dorsal(m, front):
    """Dusky olive grey with dark rays; the edge is ragged by their tips."""
    colour = ramp(np.where(m.inside, m.along, 0.6), [0.0, 0.45, 1.0], [(70, 80, 80), (112, 120, 96), (92, 100, 92)])
    if front:
        colour = mix(colour, (52, 58, 62), 0.6 * (m.position < 0.07))
    return rayed(m, colour, (58, 66, 68), 0.60), ragged(m, 0.10 if front else 0.32)


def paint_anal(m, front):
    """White, a little translucent grey at its base."""
    colour = ramp(np.where(m.inside, m.along, 0.6), [0.0, 0.5, 1.0], [(230, 236, 240), (222, 230, 236), (238, 242, 246)])
    return rayed(m, colour, (196, 206, 214), 0.50), ragged(m, 0.12 if front else 0.32)


def paint_pelvic(m):
    """White."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(250, 251, 252), (238, 242, 246), (224, 230, 236)])
    return colour * (1 + 0.09 * lanes(m, 8, 42))[..., None], cut(m)


def paint_caudal(m, lower):
    """Dusky silver grey, darkest along the fork; the lower lobe turns white towards its leading edge and tip."""
    colour = ramp(m.along, [0.0, 0.14, 0.50, 0.85, 1.0], [(98, 104, 110), (142, 148, 152), (150, 156, 158), (118, 124, 130), (84, 90, 98)])
    if lower:
        colour = mix(colour, (240, 244, 247), 0.92 * step(0.10, 0.45, m.position + 0.45 * (0.55 - m.along)))
    else:
        colour = mix(colour, (112, 118, 124), 0.45 * step(0.30, 0.05, m.position))
    return colour * (1 + 0.12 * lanes(m, 11, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m):
    """Long and pale, dusky along the leading edge and black at the lower side of its root."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(126, 134, 134), (166, 172, 166), (206, 210, 204), (226, 230, 228)])
    colour = mix(colour, (142, 148, 142), 0.45 * step(0.35, 0.9, m.position))
    colour = colour * (1 + 0.12 * lanes(m, 8, 44))[..., None]
    return mix(colour, (22, 22, 28), 0.80 * step(0.20, 0.06, m.position + 0.14 * (1 - m.along)) * step(0.25, 0.75, m.along)), cut(m)


FIN_PAINTERS = {"dorsal_2": lambda m: paint_dorsal(m, True), "dorsal_low": lambda m: paint_dorsal(m, False), "dorsal_low_tail": lambda m: paint_dorsal(m, False),
                "anal": lambda m: paint_anal(m, True), "anal_low": lambda m: paint_anal(m, False), "pelvic": paint_pelvic, "pectoral": paint_pectoral,
                "caudal": lambda m: paint_caudal(m, False), "caudal_low": lambda m: paint_caudal(m, True)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (178, 142, 144)), ("gills", (112, 118, 124))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "comb", WIDTH, HEIGHT)
    p, q = attrs[..., 0], attrs[..., 1]
    fin_colour, fin_alpha = paint_comb(paintkit.FinMap(p, q, parts["comb"].rays), p, q)
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def turn(rest, target, side):
    """Rotation, in the angles of an animation, that takes a paired fin from its place at rest to another:
    both are pairs of directions, along the fin and across it, for the right side."""
    def basis(pair):
        along, across = pair
        frame = np.stack([along, across, np.cross(along, across)], axis=1)
        return frame if side > 0 else np.diag([-1, 1, 1]) @ frame @ np.diag([1, 1, -1])
    m = basis(target) @ basis(rest).T
    angles = np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])
    return np.degrees(angles) * (-1, -1, 1)


def wings(out, droop=0.0, twist=0.30):
    """The pectoral fins held out for gliding: `out` degrees from the body, the leading edge in front and raised."""
    out, droop = np.radians((out, droop))
    along = np.array([np.sin(out) * np.cos(droop), -np.sin(droop), np.cos(out) * np.cos(droop)])
    return axes(along, [np.cos(out), twist, -np.sin(out)])


PRESSED = axes([0.06, -0.03, 1.0], [0.02, 1, 0])


def fold_comb(clip, share, degrees):
    """Lays the comb back into the groove of the back: it shrinks to `share` of its height, and as it turns about
    its front, the rear bases sink in while the threads trail over the second dorsal fin."""
    clip.hold("dorsal_fin_1", "scale", (1, share, 1)).hold("dorsal_fin_1", "rotation", (-degrees, 0, 0))


def animations():
    clips = {}

    # It hangs in the current with slow beats of the tail, balancing on the spread pectoral fins, the comb raised and swaying.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.3, 0), ("rear", 1.0, 40), ("tail", 3.4, 90), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(38 + 9 * animkit.sine(phase, 2, l), 12 + 6 * animkit.sine(phase, 2, l + 80), 1.1), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, two beats a second at 1.2 lengths a second: head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 2.2, 40), ("tail", 7.0, 90), ("caudal_fin", 10.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(22, 8 + 1.5 * animkit.sine(phase, 1, 40), 1.6), s))
        swim.hold(f"pelvic_{side}", "rotation", (17, sign * 5, 0))
    fold_comb(swim, 0.20, 18)
    clips["swim"] = swim

    # Fleeing: five beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -1.7, 0), ("rear", 4.8, 40), ("tail", 12.0, 90), ("caudal_fin", 16.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (25, sign * 9, 0))
    fold_comb(dart, 0.13, 18)
    dart.hold("dorsal_fin_2", "rotation", (-13, 0, 0)).hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 6.6 * UNIT - AXIS + 0.45 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_comb(flop, 0.45, 14)
    clips["flop"] = flop

    # Holds the mouth open and the comb up; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    gape.hold("dorsal_fin_1", "scale", (1, 1, 1)).hold("dorsal_fin_1", "rotation", (0, 0, 0))
    clips["gape"] = gape
    return clips


GAPE = 32


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1.5, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
