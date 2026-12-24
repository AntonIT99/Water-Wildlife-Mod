"""Opah or moonfish (Lampris guttatus): model, texture and animations.

    python tools/species/opah.py            writes the three asset files
    python tools/species/opah.py --layout   writes a texture that shows the layout instead

An adult of 110 cm total length at real size: 16 units to the block, so 17.6 units from the upper lip to the line
through the tips of the tail. All measures below are per cent of that length: `d` behind the snout, `v` above the
axis, on which the mouth and the stalk of the tail lie. They are taken from flat side views of freshly caught opahs
of the L. guttatus group (the outline, fins and spots of the species agree) and moved towards the adult: a little
less deep, with a smaller eye and shorter fins than the young.

The pectoral fins stand on a horizontal base high on the flank. They are the engine of this fish, which flaps them
like wings while the body stays stiff; so at rest they are half raised, and every clip turns them from there.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "opah"
WIDTH, HEIGHT = 512, 512
LENGTH = 17.6
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 28            # texels per unit: a texel is 2.2 mm of fish
EYE_DENSITY = 40
AXIS = 6.60             # height of the axis: the tips of the pelvic fins end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 1.3, -1.9, 1.35, -0.35),
    (2.0, 4.0, -3.9, 2.05, -0.75),
    (4.6, 7.5, -6.7, 2.95, -1.60),
    (8.6, 12.4, -11.0, 4.30, -1.70),
    (12.0, 15.9, -14.7, 5.30, -1.60),
    (15.4, 18.5, -18.2, 6.15, -1.40),
    (21.5, 21.5, -23.5, 7.45, -1.00),
    (28.0, 23.7, -27.6, 8.45, -0.60),
    (34.0, 25.5, -29.7, 8.95, 0.00),
    (39.0, 26.1, -30.5, 9.00, 0.00),
    (45.0, 25.0, -30.5, 8.70, 0.00),
    (50.0, 23.3, -29.9, 8.10, 0.00),
    (56.5, 20.8, -28.0, 7.05, 0.20),
    (63.0, 17.6, -23.6, 5.75, 0.50),
    (69.5, 13.4, -16.4, 4.35, 0.70),
    (76.0, 8.2, -8.0, 2.95, 0.80),
    (80.5, 4.9, -3.2, 2.10, 0.80),
    (85.0, 4.1, -2.5, 1.45, 0.80),
])
UPPER_TIP = 0.4
MOUTH_CORNER = 4.6
JOINTS = (50.0, 76.0, 85.0)     # body | rear | tail | caudal fin
STALK = 0.8                     # height of the middle of the tail
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER_BODY = (0, 19, 37, 55, 73, 90)
UPPER_HEAD = (0, 22, 42, 60, 83, 90)
LOWER = (90, 72, 54, 36, 18, 0)
WIDEST = 5
POINTS = 11
STEP = np.array([0, 0, 0, 0.35, 0.60, 0.65, 0.62, 0.55, 0.35, 0, 0])   # how far the gill cover stands out
# Places of the points in the rings that follow the slanting head and throat.
CHEEK = (8.6, 8.6, 8.6, 8.6, 8.6, 8.6, 8.4, 7.9, 7.3, 6.9, 6.8)
BEHIND_EYE = (15.4, 15.4, 15.4, 15.4, 15.4, 15.4, 14.4, 12.6, 10.7, 9.5, 9.1)
COVER = (20.6, 20.8, 21.2, 21.9, 22.4, 22.4, 20.4, 16.8, 13.6, 11.8, 11.2)
GILL = (24.2, 24.8, 26.0, 27.4, 28.4, 28.6, 25.8, 20.4, 16.0, 13.8, 13.0)       # its hind edge
TRUNK = (33.0, 33.2, 33.8, 34.6, 35.2, 35.2, 33.6, 30.0, 26.2, 23.8, 23.0)
MIDDLE = (42.0, 42.0, 42.0, 42.2, 42.4, 42.4, 41.6, 39.8, 38.0, 36.6, 36.0)


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    return OUTLINE("lip", d)


def half_width(d):
    return OUTLINE("w", d)


def angles_at(i, d):
    head = min(step(0.4, 3.5, d), step(26.0, 15.4, d))
    return np.radians(UPPER_BODY[i] + (UPPER_HEAD[i] - UPPER_BODY[i]) * head)


def section(ds, wide=1.0):
    """Half ring of (x, v, d). Each point may sit at its own `d`, which lets a ring sweep backwards."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        w, middle = half_width(d) * wide, lip(d)
        if i <= WIDEST:
            points.append((w * np.sin(angles_at(i, d)), middle + (top(d) - middle) * np.cos(angles_at(i, d)), d))
        else:
            angle = np.radians(LOWER[i - WIDEST])
            points.append((w * np.sin(angle), middle + (bot(d) - middle) * np.cos(angle), d))
    return np.array(points)


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    d = ring[0, 2]
    ring[:, 2] += np.interp(d, [0.0, 3.0], [0.9, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(d)
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.8, 0.10), (0.6, 0.16), (0.4, 0.20), (0.2, 0.22), (0, 0.22))]
    return rounded(ring)


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def raw_rings():
    gill = section(GILL)
    gill[:, 0] += 0.45 * STEP
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP * (0.35 + 0.65 * gill[:, 0] / gill[:, 0].max()))
    shoulder[:, 2] -= 0.04 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] = STALK + (fork[:, 1] - STALK) * 1.25
    fork[:, 2] += (1.6, 1.7, 2.0, 2.6, 3.2, 3.5, 3.2, 2.6, 2.0, 1.7, 1.6)
    return [snout(UPPER_TIP), snout(2.0), section(MOUTH_CORNER), section(CHEEK), section(BEHIND_EYE), section(COVER), gill, shoulder, section(TRUNK),
            section(MIDDLE), section(JOINTS[0]), section(56.5), section(63.0), section(69.5), section(JOINTS[1]), section(80.5), section(JOINTS[2]), fork]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 6, 10, 14, 16
EYE = dict(d=12.0, v=3.8, radius=2.95 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (450, 4), "jaw": (450, 56), "mouth": (450, 130), "gills": (460, 130), "lip": (470, 130),
          "caudal": (2, 320), "dorsal": (96, 320), "fringe": (236, 320), "anal": (236, 380), "pectoral": (2, 434), "pelvic": (170, 444)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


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


class Hem:
    """A long, low fin on the midline, laid on the texture along the chord of its base, which saves room.
    `reach` gives the length of a ray over its base, `lean` its angle behind the upright on the base."""

    def __init__(self, outline, start, end, count, columns, reach, lean, sign):
        bases = np.linspace(start, end, count)
        points = np.stack([bases, outline(bases)], axis=1)
        way = np.gradient(points, axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        # even out the corners of the outline
        for _ in range(3):
            way[1:-1] = (way[:-2] + 2 * way[1:-1] + way[2:]) / 4
        away = np.stack([-way[:, 1], way[:, 0]], axis=1) * sign
        lengths, angles = np.interp(bases, *zip(*reach)), np.radians(np.interp(bases, *zip(*lean)))
        tips = points + lengths[:, None] * (away * np.cos(angles)[:, None] + way * np.sin(angles)[:, None])
        self.origin = points[0]
        self.p = (points[-1] - points[0]) / np.linalg.norm(points[-1] - points[0])
        self.q = np.array([-self.p[1], self.p[0]])
        rays = np.stack([points, tips], axis=1) - self.origin
        self.fin = Fin(np.stack([rays @ self.p, rays @ self.q], axis=-1) * UNIT, columns, pad=0.06, embed=0.22)
        self.rays = self.fin.rays

    def add_to(self, mesh, corner, island):
        self.fin.add_to(mesh, at(0, self.origin[1], self.origin[0]), (0, self.p[1], self.p[0]), (0, self.q[1], self.q[0]), DENSITY, corner, island, (-1, 0, 0))


def fins():
    """The fins in their own planes, in units."""
    # One lobe of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(85.1, -0.25), (86.6, 4.3), (90.4, 9.6), (95.2, 15.0), (99.4, 18.8)], [(93.0, -0.25), (94.2, 4.2), (95.9, 9.4), (98.1, 14.8), (99.85, 18.5)], 19, [0, 4, 8, 13, 18])
    # The tall front part of the dorsal fin: a sickle that leans back.
    dorsal = blade([(36.4, 24.2), (40.2, 30.0), (45.6, 36.0), (51.6, 40.2), (58.4, 42.6)], [(47.6, 22.9), (47.6, 27.0), (49.2, 32.0), (52.9, 37.4), (58.2, 42.1)], 19, [0, 5, 10, 14, 18])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.6, 4.1), (6.0, 3.9), (13.5, 2.0), (20.5, -1.6), (27.0, -7.2)], [(-1.6, -3.9), (5.0, -3.5), (11.8, -4.0), (19.0, -5.8), (26.7, -7.7)], 17, [0, 4, 8, 12, 16])
    pelvic = blade([(-1.6, 2.6), (5.0, 4.0), (12.0, 4.1), (20.0, 2.0), (28.0, -2.2)], [(-1.6, -2.8), (5.0, -3.3), (12.0, -3.1), (19.6, -2.9), (27.7, -2.8)], 17, [0, 4, 9, 13, 16])
    fringe = Hem(top, 46.5, 79.0, 40, [0, 9, 20, 30, 39], [(46.5, 1.6), (50, 2.3), (58, 2.6), (65, 3.3), (71, 4.9), (75, 5.8), (79, 4.8)], [(46, 45), (60, 42), (79, 30)], 1)
    anal = Hem(bot, 57.0, 79.6, 38, [0, 7, 14, 21, 29, 37], [(57, 1.4), (59, 2.9), (62, 3.8), (70, 4.3), (76, 4.6), (79.6, 3.8)], [(57, 50), (65, 38), (79.6, 22)], -1)
    return {"caudal": caudal, "dorsal": dorsal, "pectoral": pectoral, "pelvic": pelvic, "fringe": fringe, "anal": anal}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


def wing(lift, twist=0.0, sweep=0.0):
    """The right pectoral fin as a wing: raised by `lift` degrees, its leading edge turned up by `twist`, its
    tip swept back by `sweep`."""
    lift, twist, sweep = np.radians((lift, twist, sweep))
    out, up = np.array([np.cos(lift), np.sin(lift), 0]), np.array([-np.sin(lift), np.cos(lift), 0])
    along, ahead = out * np.cos(sweep) + (0, 0, np.sin(sweep)), out * np.sin(sweep) - (0, 0, np.cos(sweep))
    return along, ahead * np.cos(twist) + up * np.sin(twist)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(8.75, 1.6, 35.0)
PECTORAL = wing(38)
PELVIC_ORIGIN = at(1.7, -28.3, 44.6)
PELVIC = axes([0.17, -0.36, 0.92], [0.45, -0.85, -0.2])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 36))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, STALK, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, STALK, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 5.2))
    model.bone("dorsal_fin_1", "body", at(0, 25.0, 37.5))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(JOINTS[0])), JOINTS[0]))
    model.bone("anal_fin", "rear", at(0, float(bot(57.0)), 57.0))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft([place(ring) for ring in raw_rings()], DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        # one more value for the painter: the way over the skin, up from the axis, in per cent
        attrs = [(*a, (-uv[1] / DENSITY - AXIS) / UNIT) for a, uv in zip(attrs, flat)]
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def middle(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            if i == 0 or k < POINTS - 1:
                mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            if STEP[k] or STEP[k + 1]:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, middle(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, POINTS - 1]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j], 0) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # On the broad flank it is nearly as wide as the skin, or its slope would show as a dark line.
    for index, mesh, narrow in ((FIRST_REAR, rear, 0.965), (FIRST_TAIL, tail, 0.90), (FIRST_CAUDAL, caudal, 0.88)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, 0.97, 1) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.35):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.012, 0.020, 0.024, 0.026, 0.026], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.05), jaw_ring(2.0, 1.01), jaw_ring(MOUTH_CORNER, 1.025) - cover, jaw_ring(5.8, 1.0) - 0.2 * cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            name = "lip" if i == 0 else "mouth"
            jaw.add(points, patch(name), outward=(0, 1, 0), island=name)
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 6]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 1.5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    parts["fringe"].add_to(model.mesh("dorsal_fin_2"), LAYOUT["fringe"], "fringe")
    parts["anal"].add_to(model.mesh("anal_fin"), LAYOUT["anal"], "anal")
    parts["dorsal"].add_to(model.mesh("dorsal_fin_1"), (0, AXIS, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["dorsal"], "dorsal", (-1, 0, 0))
    midline = dict(origin=(0, height(STALK), z(0)), p_axis=(0, 0, 1), density=DENSITY, corner=LAYOUT["caudal"], island="caudal", outward=(-1, 0, 0))
    parts["caudal"].add_to(caudal, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the wings take the light from above, the pelvic fins that from the side.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (0, 1, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (1, 0.4, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0195)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CHEEK_RING, 3), (CHEEK_RING + 1, 3), (CHEEK_RING + 1, 4), (CHEEK_RING, 4))]
    centre, normal, _, _ = frame_of(frame)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    behind = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(behind, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, rise):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * behind + b * up + rise * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim, dome = circle(SOCKET, -0.06), circle(EYE_RIM, 0.05), circle(0.66, 0.10)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.14)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.2 of these.

TEXEL = 1 / (DENSITY * UNIT)
# From the belly to the back: vermilion, rose, lilac, violet, steel blue. The game shows about half of the
# brightness on a flank that faces east or west, so the colours are painted light.
TONES = ([0.00, 0.10, 0.24, 0.38, 0.52, 0.66, 0.80, 0.92, 1.00],
         [(254, 134, 110), (255, 150, 128), (255, 172, 162), (246, 182, 194), (208, 176, 216), (148, 152, 212), (92, 114, 180), (66, 88, 154), (56, 72, 134)])
VERMILION = (242, 62, 36)
WHITE = (244, 246, 252)


def girth(d):
    """How far up and down from the axis the skin reaches at `d`, in the measure of `h`: the ways round to back and belly."""
    ring = section(d)
    steps = np.hypot(*np.diff(ring[:, :2], axis=0).T)
    return ring[WIDEST, 1] + steps[:WIDEST].sum(), ring[WIDEST, 1] - steps[WIDEST:].sum()


GIRTH = np.array([girth(d) for d in range(86)])


def spots(d, h, cell, chance, small, large, seed, wider=0.0):
    """Round spots, one at most in each cell of a grid whose rows are shifted: 0..1. `chance` may differ from place to
    place. They are largest on the hind flank above the axis. None lies on the midline, where it would melt together with
    its mirror image. `wider` draws each with a margin, which keeps others away."""
    row = np.floor(h / cell)
    best = np.zeros(np.shape(d))
    for dy in (-1, 0, 1):
        line = row + dy
        shift = 0.5 * (line % 2) + 0.2 * cell_random(line, 7, seed)
        column = np.floor(d / cell + shift)
        for dx in (-1, 0, 1):
            c = column + dx
            cd = (c + 0.28 + 0.44 * cell_random(c, line, seed + 1) - shift) * cell
            ch = (line + 0.28 + 0.44 * cell_random(c, line, seed + 2)) * cell
            radius = (small + (large - small) * cell_random(c, line, seed + 3)) * np.interp(cd, [14, 26, 38, 70, 84], [0.72, 0.80, 1.0, 1.0, 0.75])
            radius = radius * np.interp(ch, [-24, -8, 2, 14, 26], [0.75, 0.88, 1.0, 1.0, 0.75])
            upper, lower = (np.interp(cd, range(len(GIRTH)), GIRTH[:, i]) for i in (0, 1))
            there = (cell_random(c, line, seed + 4) < chance) & (ch + radius + 0.35 < upper) & (ch - radius - 0.35 > lower)
            best = np.maximum(best, there * np.clip((radius + wider - np.hypot(d - cd, h - ch)) / TEXEL + 0.5, 0, 1))
    return best


def belly_share(d, v):
    inner = np.clip(d, 4.0, 82)
    return (v - bot(inner)) / (top(inner) - bot(inner))        # 0 at the belly, 1 at the back


def paint_body(d, v, h, glitter):
    """The colours of flank, back and belly, without the head."""
    belly = belly_share(d, v)
    wave = 0.13 * (noise(d * 0.10, h * 0.13, 21) - 0.5) + 0.05 * (noise(d * 0.35, h * 0.5, 22) - 0.5)
    colour = ramp(np.clip(belly + wave, 0, 1), *TONES)
    # Iridescence: broad clouds of silver over the middle of the flank, with a blue and a golden cast here and there.
    flank = step(0.10, 0.26, belly) * step(0.76, 0.56, belly)
    silver = step(0.42, 0.78, noise(d * 0.085 + 3, h * 0.12, 23)) * flank * step(12, 26, d)
    colour = mix(colour, (236, 230, 242), 0.62 * silver)
    sheen = step(0.50, 0.80, noise(d * 0.22 + 31, h * 0.9, 26)) * flank * step(20, 34, d)     # drawn out along the body, as on polished scales
    colour = mix(colour, (250, 244, 250), 0.34 * sheen)
    blue = step(0.52, 0.80, noise(d * 0.13 + 9, h * 0.16 + 4, 24)) * step(0.22, 0.36, belly) * step(0.98, 0.85, belly)
    colour = mix(colour, (128, 172, 232), 0.46 * blue)
    gold = step(0.58, 0.82, noise(d * 0.16 + 5, h * 0.20 + 8, 25)) * step(0.20, 0.34, belly) * step(0.72, 0.55, belly)
    colour = mix(colour, (255, 196, 168), 0.34 * gold)
    # the lateral line, arched high over the pectoral fin
    line = np.interp(d, [27, 31, 36, 41, 47, 55, 64, 74, 85], [10.5, 13.2, 14.6, 13.8, 11.2, 8.0, 5.4, 2.9, 1.0])
    colour = mix(colour, (92, 92, 150), 0.30 * step(27, 29, d) * step(1.3, 0.5, np.abs(v - line) / TEXEL))

    # Silvery white spots in loose rows, large ones and small ones between them.
    faint = np.interp(belly, [0.0, 0.10, 0.25, 0.45, 1.0], [0.35, 0.65, 0.90, 0.97, 0.97])
    many = np.interp(d, [0, 10, 24, 80, 86], [0.0, 0.55, 0.92, 0.92, 0.6]) * np.interp(belly, [0, 0.2, 0.45], [0.55, 0.85, 1])
    large = spots(d, h, 3.7, many, 0.42, 1.02, 51)
    small = spots(d + 1.3, h + 1.9, 2.6, 0.60 * many, 0.20, 0.42, 61) * (1 - spots(d, h, 3.7, many, 0.42, 1.02, 51, 0.75))
    colour = mix(colour, WHITE, faint * np.maximum(0.72 * small, large))

    # tiny scales: no net to be seen, only a fine glitter
    colour *= (1 + 0.05 * (glitter - 0.5) + 0.05 * (noise(d * 0.7, h * 0.9, 1) - 0.5))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    return colour * np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.94, 0.99, 1.02, 1.02, 1.0, 0.95])[..., None]


def paint_skin(attrs, glitter):
    x, y, along, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    colour = paint_body(d, v, h, glitter)
    behind = ring > GILL_RING + 0.5
    # shadow behind the gill cover, and the fleshy socket under the root of the wing
    colour = mix(colour, (120, 52, 70), 0.50 * step(GILL_RING + 1.16, GILL_RING + 1.02, ring) * behind * (k > 2.7) * (k < 8.3))
    pad = np.hypot((d - 35.0) / 5.3, (v - 0.9) / 1.75)
    colour = mix(colour, (244, 170, 158), 0.75 * step(1.05, 0.85, pad) * behind)
    colour = mix(colour, (150, 60, 66), 0.65 * step(0.75, 0.35, np.abs(v - 1.6) / 1.0) * step(5.0, 4.3, np.abs(d - 35.0)) * behind)
    # red creeps from the fins over their bases
    base = np.minimum(np.abs(v - top(d)) + 3 * (d < 37), np.abs(v - bot(d)) + 6 * (d < 57)) + 9 * (d < 30)
    colour = mix(colour, VERMILION, 0.42 * step(1.1, 0.1, base))
    # the stalk: dusky above, silver below, and the red of the fin on its wedge
    colour = mix(colour, VERMILION, 0.80 * step(84.6, 87.6, d + 0.25 * np.abs(v - STALK)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(colour, d, v, h, k, ring, t), colour)


def paint_head(colour, d, v, h, k, ring, t):
    """Silver-blue cheeks with a rosy cast under the blue forehead, and a vermilion snout."""
    sides = step(0.97, 0.90, t)     # on the level throat a height says nothing about the place
    belly = belly_share(d, v)
    cheek = np.hypot((d - 18.0) / 8.0, (v + 3.0) / 8.5)
    colour = mix(colour, (226, 218, 236), 0.42 * step(1.15, 0.5, cheek))
    # Edge of the preopercle, and the plates of the gill cover.
    crease, _ = paintkit.polyline_distance(d, v, [(18.0, 6.5), (19.1, 3.6), (19.6, 0.6), (19.6, -2.4), (19.0, -5.2), (17.7, -7.6), (15.8, -9.3), (13.4, -10.1), (10.9, -9.9)])
    colour = mix(colour, (140, 108, 152), 0.36 * sides * step(1.9, 0.5, crease / TEXEL))
    colour = mix(colour, (250, 240, 246), 0.22 * sides * step(4.2, 2.0, crease / TEXEL) * step(1.2, 2.0, crease / TEXEL))
    patch = np.hypot((d - 16.6) / 3.0, (v + 4.6) / 3.4)
    colour = mix(colour, (244, 134, 116), 0.38 * step(1.1, 0.4, patch))
    # the free edge of the gill cover: a silver rim behind a soft line
    colour = mix(colour, (250, 242, 248), 0.48 * (ring > GILL_RING - 0.16) * step(2.6, 3.2, k) * step(8.6, 7.8, k))
    colour = mix(colour, (130, 98, 146), 0.36 * (np.abs(ring - GILL_RING + 0.21) < 0.05) * (k > 2.9) * (k < 8.0))
    # Snout and lips.
    red = step(9.5, 4.0, d + 0.35 * np.abs(v - 2.0))
    colour = mix(colour, (240, 74, 50), 0.92 * red)
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    colour = mix(colour, (232, 96, 78), 0.55 * step(1.75, 1.20, lid))
    colour = mix(colour, (96, 70, 118), 0.40 * step(1.42, 1.22, lid))
    # the plate of the upper jaw, which slides forward with the mouth
    plate, _ = paintkit.polyline_distance(d, v, [(0.0, 0.1), (2.4, -0.2), (4.8, -1.45), (6.3, -2.5)])
    wide = np.interp(d, [0, 3, 6.5], [0.45, 0.50, 0.80])
    colour = mix(colour, (168, 48, 46), 0.55 * step(wide + 0.45, wide + 0.20, plate))
    colour = mix(colour, (252, 70, 40), 0.95 * step(wide + 0.08, wide - 0.10, plate))
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    colour = mix(colour, (92, 22, 26), 0.90 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * (v < cleft + 0.24))
    return mix(colour, (78, 30, 48), 0.75 * (np.abs(d - 7.1) < 0.24) * (np.abs(v - 5.9) < 0.24))   # nostril


def paint_jaw(attrs, glitter):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    colour = paint_body(d, v, v, glitter)
    colour = mix(colour, (240, 88, 64), 0.92 * step(8.0, 3.5, d))
    return mix(colour, (252, 66, 38), 0.90 * step(1.75, 1.45, k))                                      # red lip


def paint_eye(attrs):
    """A black pupil in a golden iris that turns red towards its rim, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(radius, [0.46, 0.58, 0.74, 0.90, 1.0], [(255, 230, 160), (250, 208, 122), (242, 150, 80), (222, 78, 54), (168, 46, 48)])
    colour *= np.interp(high, [-1, 0, 1], [1.04, 0.98, 0.80])[..., None]
    colour = np.where((radius <= 0.48)[..., None], (12, 14, 26), colour)
    colour = np.where((radius > 1.0)[..., None], ramp(high, [-1.2, 0.0, 1.0], [(214, 120, 116), (190, 104, 118), (128, 84, 128)]), colour)
    shine = np.maximum(np.abs(a + 0.09), np.abs(b - 0.10)) < 0.042
    return np.where(shine[..., None], (240, 246, 250), colour)


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def rays(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip. Lighter and darker lines, by turns."""
    lane = m.along * number
    ray = step(0.42, 0.18, np.abs(lane - np.round(lane)))
    return ray, cell_random(np.floor(lane), 0, seed) - 0.5


def paint_blade(m, number, seed, root):
    """Vermilion, deeper towards the root, the leading edge firm and dark, the hind edge a little paler."""
    colour = ramp(m.position, [0.0, 0.15, 0.6, 1.0], [root, (236, 54, 34), (248, 70, 40), (240, 52, 34)])
    ray, tone = rays(m, number, seed)
    colour *= (1 + 0.10 * tone)[..., None]
    colour = mix(colour, (255, 128, 88), 0.34 * ray * step(0.0, 0.2, m.position) * step(0.10, 0.2, m.along))
    colour = mix(colour, (184, 30, 30), 0.60 * step(0.10, 0.02, m.along))
    colour = mix(colour, (255, 132, 92), 0.35 * step(0.86, 1.0, m.along))
    # the hind edge is frayed between the rays
    fray = 0.07 * cell_random(np.floor(m.position * 34), 3, seed) * step(0.15, 0.35, m.position) * step(1.0, 0.85, m.position)
    return colour, cut(m) & (m.along <= 1 - fray)


def paint_pectoral(m):
    """The hind corner of the root, hidden in the body while the wing is spread, is rounded off for the folded one."""
    colour, alpha = paint_blade(m, 11, 45, (232, 104, 86))
    return colour, alpha & (m.along <= 1 - 0.5 * step(0.065, 0.0, m.position) ** 2)


def paint_hem(m, seed):
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(214, 44, 34), (236, 56, 34), (250, 78, 44), (255, 120, 80)])
    colour = mix(colour, (178, 28, 28), 0.36 * step(0.95, 0.35, m.ray / TEXEL / UNIT))
    dip = 0.16 * np.sin(np.pi * np.clip(m.across, 0, 1)) + 0.06 * cell_random(m.cell, 1, seed)
    return colour, m.inside & (m.along <= 1 - dip)


def paint_caudal(m, p, q):
    """Its rays fan out from the stalk, whose dusky pink runs out between them."""
    d, v = p / UNIT, q / UNIT
    colour = ramp(d + 0.35 * np.abs(v), [86, 90, 96, 100], [(238, 120, 96), (236, 58, 38), (248, 70, 40), (238, 52, 34)])
    lane = np.degrees(np.arctan2(np.abs(v), d - 80.0)) / 4.6
    ray = step(0.42, 0.18, np.abs(lane - np.round(lane)))
    colour = mix(colour, (255, 128, 88), 0.34 * ray * step(88, 91, d))
    colour = mix(colour, (184, 30, 30), 0.55 * step(0.12, 0.02, m.along) * step(0.10, 0.25, m.position))
    colour = mix(colour, (255, 136, 96), 0.40 * step(0.90, 1.0, m.along))
    fray = 0.05 * cell_random(np.round(lane), 3, 43) * step(1.0, 0.85, m.position)
    return colour, cut(m) & (m.along <= 1 - fray)


PAINTERS = {"dorsal": lambda m: paint_blade(m, 9, 44, (206, 48, 46)), "pectoral": paint_pectoral,
            "pelvic": lambda m: paint_blade(m, 9, 46, (222, 60, 48)), "fringe": lambda m: paint_hem(m, 47), "anal": lambda m: paint_hem(m, 48), "caudal": None}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    glitter = cell_random((xs + ys // 2 % 2) // 2, ys // 2, 3)
    for name, painter in (("skin", lambda attrs: paint_skin(attrs, glitter)), ("jaw", lambda attrs: paint_jaw(attrs, glitter)), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 74, 66)), ("gills", (132, 44, 52)), ("lip", (248, 78, 50))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = painter(m) if painter else paint_caudal(m, attrs[..., 0], attrs[..., 1])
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


# Laid up and back against the flank, the leading edge above, as the folded fin lies on a caught fish.
PRESSED = axes([-0.075, 0.78, 0.62], [-0.05, 0.62, -0.78])
SIDES = (("right", 1), ("left", -1))


def press(clip, name, sign):
    """Folds a wing. The flank bulges, so the fin moves out by a hair to lie on it and not in it."""
    clip.hold(f"pectoral_{name}", "rotation", turn(PECTORAL, PRESSED, sign))
    clip.hold(f"pectoral_{name}", "position", (-sign * 0.45 * UNIT, 0, 0))


def flap(clip, beats, middle, width, twist, sweep, lag=0.0):
    """Both wings beat up and down together. On the way down the leading edge is the lower one, on the way up
    the higher one, so that either stroke pushes the fish forward."""
    for name, sign in SIDES:
        clip.rotate(f"pectoral_{name}", lambda phase, s=sign: turn(PECTORAL, wing(middle + width * animkit.sine(phase, beats, lag),
                    twist * animkit.sine(phase, beats, lag - 90), sweep - 0.25 * sweep * animkit.sine(phase, beats, lag - 90)), s))


def fold(clip, lean, fringe, anal):
    """Lays the tall part of the dorsal fin back by `lean` degrees and lowers the two hems to a share of their height.
    The slope of each base flattens with it, so the fin is turned back by the difference and stays on the body."""
    clip.hold("dorsal_fin_1", "rotation", (-lean, 0, 0))
    for bone, share, outline, start in (("dorsal_fin_2", fringe, top, JOINTS[0]), ("anal_fin", anal, bot, 57.0)):
        slope = (outline(79.0) - outline(start)) / (79.0 - start)
        clip.hold(bone, "scale", (1, share, 1))
        clip.hold(bone, "rotation", (np.degrees(np.arctan(slope) - np.arctan(share * slope)), 0, 0))


def animations():
    clips = {}

    # Hanging in the open water: slow, shallow beats of the wings, the tail hardly moves.
    idle = animkit.Clip(3.6, 72)
    flap(idle, 2, 6, 24, 11, 10)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 0.8, 40), ("tail", 2.0, 80), ("caudal_fin", 3.0, 120)])
    for name, sign in SIDES:
        idle.rotate(f"pelvic_{name}", lambda phase, s=sign: (2.5 * animkit.sine(phase, 1, 60), s * (2 + 2 * animkit.sine(phase, 1, 20)), 0))
    idle.rotate("jaw", lambda phase: (2.6 + 2.0 * animkit.sine(phase, 2, 30), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.12 * animkit.sine(phase, 2, 200), 0))
    idle.rotate("root", lambda phase: (0.6 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.6 body lengths a second on one deep beat of the wings a second; the tail only steers.
    swim = animkit.Clip(1.0, 30)
    flap(swim, 1, 4, 43, 20, 16)
    animkit.yaw_wave(swim, [("rear", 0.6, 40), ("tail", 1.6, 80), ("caudal_fin", 2.4, 120)])
    for name, sign in SIDES:
        swim.rotate(f"pelvic_{name}", lambda phase, s=sign: (9 + 1.5 * animkit.sine(phase, 1, 220), s * 3, 0))
    swim.track("root", "position", lambda phase: (0, 0.22 * animkit.sine(phase, 1, 200), 0))
    swim.rotate("root", lambda phase: (0.9 * animkit.sine(phase, 1, 110), 0, 0))
    fold(swim, 8, 0.9, 0.95)
    clips["swim"] = swim

    # Fleeing: the wings laid on the flanks, and now the tail drives, nearly three beats a second.
    dart = animkit.Clip(0.36, 18)
    animkit.yaw_wave(dart, [("body", -2.0, 0), ("rear", 5.0, 45), ("tail", 13.0, 95), ("caudal_fin", 17.0, 150)])
    for name, sign in SIDES:
        press(dart, name, sign)
        dart.hold(f"pelvic_{name}", "rotation", (17, sign * 8, 0))
    fold(dart, 30, 0.7, 0.8)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch, while the free wing beats the air. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.6, 48)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 9.2 * UNIT - AXIS + 0.5 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 4), ("rear", -7), ("tail", -15), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    press(flop, "left", -1)
    flop.rotate("pectoral_right", lambda phase: turn(PECTORAL, wing(48 + 20 * curl(phase), 0, 30), 1))
    flop.hold("pelvic_left", "rotation", (12, -8, 0))
    fold(flop, 18, 0.8, 0.9)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
    clips["gape"] = gape
    return clips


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.5)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
