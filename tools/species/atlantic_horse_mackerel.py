"""Atlantic horse mackerel (Trachurus trachurus): model, texture and animations.

    python tools/species/atlantic_horse_mackerel.py            writes the three asset files
    python tools/species/atlantic_horse_mackerel.py --layout   writes a texture that shows the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the lower jaw to
the line through the tips of the tail. All measures below are per cent of that length: `d` behind the
tip of the lower jaw, `v` above the axis, which runs through the tip of the lower jaw and the stalk of
the tail. They are taken from photographs from the side: a slender spindle, 19.5 % deep and 12 % wide, its
back and belly nearly level from 25 to 47 %; the gill cover ends at 24 %, the second dorsal fin begins at
48 %, the anal fin at 51 %. The eye is very large, 7 % across without its lid.

Its mark among the horse mackerels: high plates along the whole lateral line, in front of the bend hardly
lower than behind it. The line runs close under the back and drops within a few per cent of the length
below the front of the second dorsal fin. A small black notch marks the upper edge of the gill cover.
Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_horse_mackerel"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.48
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 110           # texels per unit: a texel is a little more than half a millimetre of fish
EYE_DENSITY = 150
AXIS = 0.64             # height of the axis: the tips of the lower fins are at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet and towards the tail the row of scutes.
# On the trunk it lies low, so that the silver above it leans back and catches light.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 1.15, -0.70, 0.62, 0.30),
    (1.0, 1.75, -1.30, 1.05, -0.05),
    (3.0, 3.05, -2.50, 1.90, -1.00),
    (6.6, 4.95, -4.40, 3.15, -2.80),
    (10.0, 6.35, -5.85, 4.05, -3.10),
    (15.0, 7.75, -7.45, 5.05, -3.70),
    (20.0, 8.75, -8.60, 5.65, -4.40),
    (25.0, 9.45, -9.25, 5.95, -4.95),
    (31.0, 9.90, -9.55, 6.10, -5.30),
    (40.0, 10.00, -9.55, 6.10, -5.20),
    (48.0, 9.55, -9.00, 5.75, -3.90),
    (57.0, 8.05, -7.35, 4.75, -1.50),
    (68.0, 5.35, -4.75, 3.25, 0.00),
    (75.0, 3.55, -3.15, 2.25, 0.00),
    (83.0, 1.40, -1.40, 1.15, 0.00),
    (87.0, 1.40, -1.40, 1.00, 0.00),
])
MOUTH_CORNER = 6.6
JOINTS = (48.0, 68.0, 83.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 2 and 3 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4"), [
    (0.0, 0, 24, 46, 66, 90),
    (5.0, 0, 15, 28, 76, 90),
    (15.0, 0, 18, 33, 82, 90),
    (24.0, 0, 24, 44, 65, 90),
    (55.0, 0, 24, 44, 65, 90),
    (100.0, 0, 26, 49, 70, 90),
])
LOWER = (90, 71, 47, 23, 0)
WIDEST = 4
POINTS = 9
STEP = np.array([0, 0, 0.16, 0.42, 0.52, 0.50, 0.40, 0.20, 0])   # how far the gill cover stands out
GILL = (20.6, 21.0, 22.2, 23.6, 24.1, 23.0, 21.3, 19.4, 18.2)     # its edge, point by point
# The rings of the head sweep, so that the eye lies in front of the corner of the mouth and yet on one flat.
CORNER = (4.6, 4.8, 5.6, 6.5, 6.6, 6.6, 6.6, 6.6, 6.6)
CHEEK = (15.4, 15.6, 16.0, 16.3, 16.0, 15.2, 14.3, 13.7, 13.3)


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
        # Below the widest place the flank is a little fuller than an ellipse.
        x, rise = (np.sin(angle), np.cos(angle)) if i <= WIDEST else (np.sin(angle)**0.85, np.cos(angle)**0.95)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    # Towards the tail the scutes of the lateral line stand out as a sharp ridge.
    ring[WIDEST, 0] += np.interp(ring[WIDEST, 2], [48, 57, 68, 83, 87], [0, 0.15, 0.40, 0.45, 0.20])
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
    ring[WIDEST + 1:] = [(share * w, m + rise, d) for share, rise in ((0.75, 0.08), (0.50, 0.14), (0.25, 0.16), (0, 0.16))]
    return rounded(ring)


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def rings():
    gill = section(GILL)
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP)
    shoulder[:, 2] -= 0.05 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] *= 1.08
    fork[:, 2] += (1.6, 2.2, 3.2, 4.2, 4.8, 4.2, 3.2, 2.2, 1.6)
    return [place(ring) for ring in (
        snout(0.8), section(CORNER), section(CHEEK), gill, shoulder,
        section((30.5, 30.5, 30.5, 30.8, 31.0, 30.8, 30.2, 29.4, 29.0)), section(39.5), section(JOINTS[0]),
        section(54.5), section(61.5), section(JOINTS[1]), section(75.0), section(79.5), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 7, 10, 13
EYE = dict(d=11.2, v=1.95, radius=3.55 * UNIT)
SOCKET = 1.17    # the raised rim of the socket reaches this far beyond the eye itself
DOME = 0.74      # and the flat top of the eye this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 153), "pectoral": (94, 153), "dorsal_1": (94, 206), "dorsal_2": (222, 153), "anal": (222, 203),
          "dorsal_low": (303, 153), "dorsal_low_tail": (303, 183), "anal_low": (303, 219), "anal_low_tail": (379, 153),
          "pelvic": (400, 187), "spines": (400, 229), "eye": (452, 2), "jaw": (452, 60), "mouth": (444, 225)}
PATCH = 6  # side of the plain patch for the inside of the mouth

DORSAL_1 = (32.0, 45.4)
DORSAL_2 = (48.0, 60.0)
SPINES = (47.3, 48.9)
ANAL = (51.0, 61.4)
LOW_END = 82.0   # where both long fins end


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


def blade(lead, trail, count, columns, pad=0.34 * UNIT):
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


def lean(outline, bases, lengths, angles, columns, down=1, embed=0.8 * UNIT):
    """A fin whose rays stand on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, n, a in zip(bases, lengths, np.radians(np.broadcast_to(angles, len(bases)))):
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + n * np.array([np.sin(a), np.cos(a) * down])) * UNIT))
    return Fin(rays, columns, pad=0.34 * UNIT, embed=embed)


def low(d, share=1.0):
    """Height of the long hind part of the second dorsal and of the anal fin."""
    return share * np.interp(d, [59, 64, 70, 78, LOW_END], [3.0, 2.7, 2.3, 1.9, 1.9])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Eight weak spines, the third the longest. The fin folds into a groove.
    dorsal_1 = lean(top, np.linspace(*DORSAL_1, 8), [6.2, 8.9, 9.3, 8.2, 6.5, 4.6, 3.0, 1.6], np.linspace(30, 58, 8), [0, 2, 7])
    # A short pointed front, then a low even fringe of closely set rays to the stalk of the tail.
    shape = [0.0, 0.10, 0.20, 0.32, 0.45, 0.60, 0.78, 1.0]
    want = np.linspace(0, 1, 12)
    tall = np.interp(want, shape, [4.6, 8.0, 8.2, 6.6, 5.1, 4.0, 3.35, 3.0])
    angles = np.interp(want, [0, 0.2, 1], [40, 43, 60])
    dorsal_2 = lean(top, np.linspace(*DORSAL_2, 12), tall, angles, [0, 3, 11])
    anal = lean(bot, np.linspace(*ANAL, 12), np.interp(want, shape, [3.8, 6.6, 6.8, 5.6, 4.4, 3.5, 3.0, 2.65]), angles, [0, 3, 11], down=-1)

    def fringe(outline, start, end, count, down, share):
        bases = np.linspace(start, end, count)
        return lean(outline, bases, low(bases, share), 60, [0, count - 1], down=down, embed=1.3 * UNIT)
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(83.4, -0.3), (85.8, 1.8), (89.0, 3.8), (92.8, 6.1), (96.6, 8.2), (99.4, 9.6)],
                   [(91.4, -0.3), (92.8, 1.0), (95.4, 3.2), (97.9, 5.8), (99.6, 7.9), (100.2, 9.0)], 17, [0, 4, 10, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.2, 1.0), (3.0, 1.9), (8.5, 2.4), (15.5, 1.5), (23.5, -1.3)], [(-1.2, -1.0), (3.0, -2.4), (7.4, -2.5), (13.6, -1.5), (23.2, -1.6)], 17, [0, 5, 10, 16])
    pelvic = blade([(-0.8, 0.9), (5.0, 1.2), (10.2, 0.2)], [(-0.8, -0.8), (4.0, -2.6), (9.6, -0.4)], 9, [0, 4, 8])
    return {"dorsal_1": dorsal_1, "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "spines": lean(bot, SPINES, [2.9, 3.4], 48, [0, 1], down=-1),
            "dorsal_low": fringe(top, 58.6, JOINTS[1], 12, 1, 1.0), "dorsal_low_tail": fringe(top, JOINTS[1] - 0.5, LOW_END, 13, 1, 1.0),
            "anal_low": fringe(bot, 61.6, JOINTS[1], 10, -1, 0.9), "anal_low_tail": fringe(bot, JOINTS[1] - 0.5, LOW_END, 13, -1, 0.9)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(5.55, -1.6, 25.4)
PECTORAL = axes([0.17, 0.13, 0.97], [-0.10, 1, 0])
PELVIC_ORIGIN = at(1.5, -9.0, 28.6)
PELVIC = axes([0.16, -0.30, 0.94], [0.45, -0.80, -0.3])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 36))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.4))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1[0])), DORSAL_1[0]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2[0])), DORSAL_2[0]))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL[0])), ANAL[0]))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    x, y = LAYOUT["mouth"]
    mouth = [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def middle(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, mouth, outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover, in the shade of which the skin lies
            above, below = (loft.flat[i + 1][j] + corner + (1.5, 0) for j in (k, k + 1))
            mesh.add(points, [above, above, below, below], outward=(0, 0, 1), island="skin", attrs=attrs, mirrored=True)
        else:
            skin(mesh, points, flat, attrs, side, middle(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 8]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends. It reaches a little way under the hind skin and has as many corners as its edge: with fewer the
    # pale inside of the other flank would shine through as a thin line.
    around = range(POINTS)
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat, girth = loft.rings[index], loft.flat[index], loft.girth[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        under = ring + (loft.rings[index + 1] - ring) * min(0.25, 0.85 * UNIT / np.mean(loft.rings[index + 1][:, 2] - ring[:, 2]))
        under = (under - centre) * (0.99, 0.994, 1) + centre
        reach = 0.85 * UNIT + 0.42 * ring[:, 0].max()
        inner = (ring - centre) * (0.92, 0.965, 1) + centre - (0, 0, reach)
        back = np.array([reach * DENSITY, 0])     # it shows the skin it lies under, so the pattern runs on
        for a, b in zip(around, around[1:]):
            for side in (1, -1):
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], under[a], under[b], inner[b])], [flat[a] - back, flat[a], flat[b], flat[b] - back],
                     [(*ring[j], j, index, girth[j]) for j in (a, a, b, b)], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. It reaches a little beyond the snout.
    def jaw_ring(d, wide=1.0, tongue=0.4):
        edge, *below = section(d, wide)[WIDEST:]
        return place(rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below]))
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0.04, 0.09, 0.12, 0.14, 0.14], [0, UNIT, 0])
    chin = Loft([jaw_ring(0.0, tongue=0.05), jaw_ring(7.0, 1.04) - cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, mouth, outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 3, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"), ("spines", "body"),
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_low", "rear"), ("anal_low_tail", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (0.4, 1, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.4, 1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_low", "dorsal_low_tail", "anal_low", "anal_low_tail"), without=("jaw",), tolerance=0.0072)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the flat of the cheek and looks where that face looks.
    Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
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

    foot, dome = circle(SOCKET, -0.23 * UNIT), circle(DOME, 0.62 * UNIT)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.06, 0.57 * UNIT)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.2 of these.

TEXEL = 1 / (DENSITY * UNIT)
# A low arch from the upper corner of the gill cover, then at once down below the front of the second
# dorsal fin, and straight along the axis from there.
LATERAL = ([22.0, 25, 31, 38, 43, 46, 48.2, 50.4, 52.4, 54.4, 57, 90], [5.0, 5.7, 6.4, 6.6, 6.2, 5.3, 4.0, 2.2, 0.95, 0.35, 0.05, 0.0])
WHITE = np.array((255.0, 255.0, 255.0))
SPOT = (23.1, 2.9)      # the black spot on the upper edge of the gill cover


def girth_at(ring):
    """Half the girth of the body in per cent, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def scutes(d, v):
    """The bony plates that cover the whole lateral line. Returns how far a texel lies on the row, 0..1, the
    dark gap between two plates, 0..1, and the distance from the line as a share of half their height."""
    line = np.interp(d, *LATERAL)
    slope = np.gradient(np.asarray(LATERAL[1]), np.asarray(LATERAL[0]))
    slope = np.interp(d, LATERAL[0], slope)
    half = np.interp(d, [22, 26, 42, 48, 54, 62, 72, 82, 88], [0.55, 0.88, 0.92, 1.05, 1.30, 1.42, 1.30, 1.00, 0.60])
    off = np.abs(v - line) / np.hypot(1, slope)
    row = np.clip((half - off) / TEXEL + 0.5, 0, 1) * step(22, 24, d) * step(83.6, 81.6, d)
    # the plates are measured along the line, which is longer than `d` where it drops; each points backwards
    run = np.linspace(20, 90, 701)
    length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(run), np.diff(np.interp(run, *LATERAL))))])
    along = np.interp(d, run, length) - 0.35 * (1 - np.clip(off / half, 0, 1)) + 0.35
    share = (along / (4 * TEXEL)) % 1.0
    return row, (share < 0.26).astype(float), off / half


def bars(d, v):
    """The faint upright shadows between the muscles, 0..1, that show through the silver below the lateral line."""
    period = 2.9
    place = (d - 0.32 * (v + 6) + 0.5 * (noise(d * 0.3, v * 0.3, 31) - 0.5)) / period
    number = np.floor(place)
    off = np.abs(place - number - 0.5)
    strength = 0.55 + 0.45 * paintkit.cell_random(number, 0, 32)
    high = np.interp(d, [26, 40, 50, 60], [1.6, 2.2, 1.0, -0.6])
    return step(0.34, 0.12, off) * strength * step(high + 0.6, high - 1.2, v) * step(-7.4, -4.4, v) * step(26, 30, d) * step(64, 54, d)


FLANK = ([0.0, 0.14, 0.32, 0.46, 0.56, 0.65, 0.74, 0.84, 0.93, 1.0],
         [(255, 253, 244), (255, 253, 245), (255, 251, 243), (255, 251, 236), (246, 243, 220), (214, 221, 196), (156, 174, 152), (102, 128, 116), (64, 92, 90), (46, 70, 75)])


def paint_skin(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * girth_at(ring)
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    trunk = step(16, 24, d)
    # the dark of the back runs out downwards in a fine uneven fringe
    soft = belly + trunk * (0.05 * (noise(d * 0.45, v * 0.5, 11) - 0.5) + 0.035 * (noise(d * 1.5, v * 0.5, 12) - 0.5))
    colour = ramp(soft, *FLANK)
    # green and blue lights on the back, olive between them
    colour = mix(colour, (112, 128, 84), 0.24 * step(0.40, 0.75, noise(d * 0.12 + 3, s * 0.25, 15)) * step(0.62, 0.78, belly))
    colour = mix(colour, (70, 116, 142), 0.12 * step(0.45, 0.75, noise(d * 0.16 + 7, s * 0.3, 16)) * step(0.66, 0.80, belly))
    # the silver plays into pale gold in the middle and into rose and blue low on the flank
    colour = mix(colour, (255, 240, 192), 0.38 * step(0.36, 0.48, belly) * step(0.68, 0.58, belly) * (0.4 + 0.6 * noise(d * 0.14 + 9, s * 0.2, 14)))
    colour = mix(colour, (255, 228, 224), 0.55 * step(0.42, 0.75, noise(d * 0.13 + 5, s * 0.22, 10)) * step(0.46, 0.34, belly) * step(0.06, 0.16, belly))
    colour = mix(colour, (228, 244, 250), 0.40 * step(0.45, 0.75, noise(d * 0.15 + 2, s * 0.24, 9)) * step(0.46, 0.34, belly))

    # Small scales: a fine glitter, and above the lateral line the slanting rows in which they stand.
    glitter = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 3)
    colour *= (1 + 0.045 * (glitter - 0.5) + 0.05 * (noise(d * 1.1 + v * 0.5, v * 1.1, 4) - 0.5))[..., None]
    row = (d + 0.45 * np.abs(v - 5.0)) / (6 * TEXEL)
    stripe = np.abs(row - np.floor(row) - 0.5) * 2
    colour *= (1 - 0.11 * step(0.45, 0.95, stripe) * step(0.50, 0.62, belly) * step(1.0, 0.88, belly) * trunk * step(80, 68, d))[..., None]
    colour = mix(colour, (186, 186, 190), 0.36 * bars(d, v))

    # The scutes: a pale row with a keel of bright points, set off by a soft shadow.
    row, gap, off = scutes(d, v)
    straight = 0.8 + 0.2 * step(48, 57, d)
    shade = step(23, 27, d) * step(87, 85, d) * step(2.1, 1.05, off)
    colour = mix(colour, (92, 108, 94), (0.24 + 0.16 * straight) * shade)
    plate = ramp(off, [0.0, 0.35, 1.0], [(255, 255, 244), (246, 246, 226), (222, 224, 198)])
    dark = ramp(off, [0.0, 0.5, 1.0], [(186, 190, 160), (146, 154, 130), (134, 144, 122)])
    keel = step(0.62, 0.10, off)
    colour = mix(colour, plate, row * (0.26 + 0.30 * straight + (0.46 - 0.10 * straight) * keel))
    colour = mix(colour, dark, row * gap * (0.44 + 0.34 * straight))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.97, 1.0, 1.0, 1.01, 1.03, 0.97])[..., None]
    # shadow behind the gill cover, and the dusky pit of the pectoral fin
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 7.5))[..., None]
    pit = np.hypot((d - 25.4) / 1.1, (v + 1.6) / 1.1)
    colour = mix(colour, (96, 100, 78), 0.80 * step(1.15, 0.6, pit) * (ring > GILL_RING + 1))
    # dusky along the base of the anal fin, and the yellowish root of the tail
    colour = mix(colour, (182, 184, 158), 0.40 * step(1.0, 0.3, np.abs(v - bot(d))) * step(51, 55, d) * step(83, 79, d))
    root = np.where((v > 0)[..., None], (116, 122, 84), (196, 190, 136))     # its wedge catches light above and little below
    colour = mix(colour, root, 0.85 * step(79.0, 86.0, d))
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, belly, glitter), colour)
    # The black spot is a tall notch in the edge of the gill cover, narrowing downwards.
    wide = np.interp(v, [SPOT[1] - 2, SPOT[1] + 1.5], [0.60, 0.95])
    mark = np.hypot((d - SPOT[0] + 0.18 * (v - SPOT[1])) / wide, (v - SPOT[1]) / 1.60) + 0.2 * (noise(d * 1.3, v * 1.3, 40) - 0.5)
    colour = mix(colour, (92, 98, 82), 0.45 * step(1.6, 1.0, mark))
    return mix(colour, (20, 22, 24), 0.96 * step(1.08, 0.86, mark))


def paint_head(d, v, k, ring, t, belly, glitter):
    """Bare smooth plates: a dark blue-green crown over silver cheeks with a little gold."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    head = ramp(belly, [0.0, 0.18, 0.40, 0.55, 0.68, 0.80, 0.90, 1.0],
                [(255, 252, 240), (255, 253, 242), (252, 252, 240), (240, 242, 226), (202, 212, 192), (130, 151, 134), (72, 98, 91), (46, 68, 70)])
    head = mix(head, (212, 230, 234), 0.45 * step(0.45, 0.78, noise(d * 0.26 + 2, v * 0.28, 4)) * step(7, 11, d) * sides * step(0.72, 0.6, belly))
    # gold on the cheek and along the edge of the preopercle, green lights on the upper gill cover
    for place, wide, much, tint in (([(15.0, 3.6), (15.9, 1.2), (15.0, -1.4)], 1.5, 0.42, (240, 228, 158)), ([(11.0, -4.6), (14.6, -5.2)], 1.6, 0.30, (240, 228, 158)),
                                    ([(19.4, 5.0), (20.6, 1.4)], 1.5, 0.35, (146, 176, 158))):
        patch, _ = paintkit.polyline_distance(d, v, place)
        head = mix(head, tint, much * sides * step(wide, 0.2, patch))
    line = (138, 144, 126)

    # The groove of the preopercle, bent forward below, and the seam of the gill cover behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(17.2, 4.4), (18.0, 2.4), (18.8, 0.0), (19.0, -2.6), (18.3, -4.8), (16.2, -6.2), (13.0, -6.1)])
    head *= (1 - 0.10 * sides * step(1.4, 0.2, crease))[..., None]
    head = mix(head, line, 0.50 * sides * step(1.1, 0.5, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(17.9, 4.4), (18.7, 2.4), (19.5, 0.0), (19.7, -2.6), (19.0, -5.0)])
    head = mix(head, WHITE, 0.50 * sides * step(1.4, 0.5, rise / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(19.8, -3.4), (21.4, -4.8), (21.9, -5.6)])
    head = mix(head, line, 0.38 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    rim = (ring > GILL_RING - 0.11) * (k > 1.7) * (k < 7.5)
    head = mix(head, (254, 254, 248), 0.72 * rim * step(6.6, 5.2, v))
    head = mix(head, line, 0.42 * (np.abs(ring - GILL_RING + 0.15) < 0.035) * (k > 1.9) * (k < 7.2) * step(6.4, 5.0, v))

    # The snout is dark before the eye, darkest at its tip.
    head = mix(head, (78, 90, 84), 0.62 * step(7.4, 4.0, d) * step(-0.8, 1.2, v - lip(d)))
    # The fatty eyelid: a glassy oval round the eye, longer before and behind it than above and below.
    lid = np.hypot((d - EYE["d"]) / 1.25, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (150, 160, 146), 0.50 * step(1.42, 1.20, lid) * step(5.6, 4.2, v))
    head = mix(head, (248, 248, 230), 0.22 * step(0.10, 0.03, np.abs(lid - 1.42)) * step(4.2, 2.8, v))

    # The mouth: the long dusky upper jaw, a wedge that widens to a plate at the corner, and the dark cleft below it.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [0.0, 1.0, 3.0, 5.5, 7.6, 8.6], [1.3, 1.0, 0.0, -1.45, -2.35, -3.1])     # upper edge of lip and plate
    under = np.interp(d, [MOUTH_CORNER, 7.6, 8.6], [-3.10, -4.35, -3.60])
    under = np.where(d < MOUTH_CORNER, cleft, under)
    plate = np.where(d < 8.7, np.minimum(over - v, v - under), -9.0)
    head = mix(head, line, 0.55 * step(-0.45, -0.12, plate) * step(0.8, 1.6, d) * (d < 9.0) * (v > cleft))
    head = mix(head, ramp(d, [0.0, 4.0, 8.0], [(150, 156, 142), (182, 186, 168), (226, 228, 208)]), 0.88 * step(-0.10, 0.10, plate))
    head = mix(head, (70, 68, 62), 0.88 * (d < MOUTH_CORNER + 0.15) * (v > cleft - 0.5) * step(cleft + 0.52, cleft + 0.18, v))
    for spot in ((6.0, 3.35), (6.6, 3.75)):    # the paired nostrils, high before the eye
        head = mix(head, (48, 58, 56), 0.75 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.24))
    return head * (1 + 0.025 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 5.0], [(202, 206, 188), (224, 227, 212), (242, 244, 234), (254, 253, 242), (255, 252, 240)])
    colour = mix(colour, (150, 154, 136), 0.40 * (np.abs(k - 1.62) < 0.14) * step(1.0, 2.2, d) * step(6.8, 4.5, d))    # fold under the lower lip
    colour = mix(colour, (106, 114, 102), 0.65 * step(2.4, 0.3, d) * (k < 3.0))      # dusky tip of the chin
    return mix(colour, (96, 96, 86), 0.60 * (k < 1.14))


def paint_eye(attrs):
    """Large: a black pupil with a thin bright ring, a silver iris that is dusky above, and the glassy lid round it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.9, 0.0, 0.5, 0.85], [(250, 248, 232), (238, 238, 222), (204, 210, 196), (132, 146, 138)])
    colour = np.where((radius <= 0.62)[..., None], ramp(high, [-0.6, 0.6], [(255, 254, 242), (232, 226, 190)]), colour)
    colour = np.where((radius <= 0.53)[..., None], (8, 9, 13), colour)
    colour = np.where((radius > 0.92)[..., None], (122, 132, 120), colour)
    rim = ramp(high, [-1.2, 0.0, 1.2], [(226, 230, 214), (184, 194, 176), (98, 118, 106)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.65 * UNIT), np.abs(b - 0.70 * UNIT)) < 0.27 * UNIT)[..., None], (246, 248, 250), colour)


def lanes(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(m):
    """Eight weak spines with a clear greyish membrane, notched between them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(190, 198, 180), (238, 242, 226), (212, 216, 200)])
    colour = mix(colour, (112, 122, 110), 0.70 * step(0.95, 0.45, m.ray / (TEXEL * UNIT)))
    return colour, m.inside & (m.along <= 1 - 0.14 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_soft(m, below):
    """The pointed front of the second dorsal and of the anal fin: clear, with fine rays, the upper one dusky at its edge."""
    inner, outer = ((244, 243, 230), (253, 252, 244)) if below else ((160, 170, 148), (222, 225, 204))
    colour = ramp(m.along, [0.0, 0.8, 1.0], [inner, outer, (216, 216, 202) if below else (132, 138, 124)])
    colour = mix(colour, (178, 180, 160) if below else (94, 104, 92), 0.50 * step(0.95, 0.45, m.ray / (TEXEL * UNIT)))
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_low(m, below):
    """The low hind part of both long fins: a fringe of close rays."""
    inner, outer = ((242, 241, 226), (252, 251, 242)) if below else ((146, 158, 134), (212, 215, 192))
    colour = ramp(m.along, [0.0, 1.0], [inner, outer])
    colour = mix(colour, (172, 174, 152) if below else (86, 96, 84), 0.50 * step(0.95, 0.45, m.ray / (TEXEL * UNIT)))
    return colour, m.inside & (m.along <= 1 - 0.26 * np.clip(m.across, 0, 1))


def paint_spines(m):
    """The two loose spines before the anal fin, each with a scrap of membrane behind it."""
    colour = ramp(m.along, [0.0, 1.0], [(210, 210, 192), (240, 240, 228)])
    return colour, (m.ray < 1.05 * TEXEL * UNIT) & (m.along <= 1) & m.inside | m.inside & (m.across < 0.75 * (0.75 - m.along))


def paint_pelvic(m):
    """Whitish, almost clear."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(206, 207, 190), (194, 195, 178), (180, 181, 164)])
    return colour * (1 + 0.12 * lanes(m, 7, 42))[..., None], cut(m)


def paint_caudal(m):
    """Yellowish olive, dusky at its root, along its edges and at the tips, with fine rays running out into the lobes."""
    colour = ramp(m.along, [0.0, 0.14, 0.50, 0.86, 1.0], [(156, 146, 88), (228, 212, 116), (255, 238, 138), (240, 220, 114), (150, 136, 78)])
    colour = mix(colour, (106, 106, 72), 0.55 * step(0.32, 0.05, m.position))
    colour = mix(colour, (88, 90, 66), 0.60 * step(0.62, 1.0, m.position))
    return colour * (1 + 0.16 * lanes(m, 14, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m):
    """A long sickle, greyish olive and clear, dusky along the leading edge and at the root."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(150, 154, 118), (208, 210, 172), (238, 238, 206), (250, 250, 226)])
    colour = colour * (1 + 0.16 * lanes(m, 10, 44))[..., None]
    return mix(colour, (112, 116, 92), 0.70 * step(0.12, 0.05, m.position) * step(0.7, 0.4, m.along)), cut(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": lambda m: paint_soft(m, False), "anal": lambda m: paint_soft(m, True), "spines": paint_spines,
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral,
                "dorsal_low": lambda m: paint_low(m, False), "dorsal_low_tail": lambda m: paint_low(m, False),
                "anal_low": lambda m: paint_low(m, True), "anal_low_tail": lambda m: paint_low(m, True)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (124, 114, 94), True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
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


def wings(out, rise=0.0, twist=0.30):
    """The pectoral fins held out: `out` degrees from the body, the tip raised by `rise` degrees, and the
    leading edge the higher the larger `twist`."""
    out, rise = np.radians((out, rise))
    along = np.array([np.sin(out) * np.cos(rise), np.sin(rise), np.cos(out) * np.cos(rise)])
    return axes(along, [np.cos(out), twist, -np.sin(out)])


PRESSED = axes([0.10, 0.10, 1.0], [-0.02, 1, 0])


def fold_spines(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # Never quite still: slow beats of the tail, sculling pectoral fins, the spines raised.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.8, 45), ("tail", 4.6, 95), ("caudal_fin", 7.0, 150)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(30 + 8 * animkit.sine(phase, 2, l), -2 + 6 * animkit.sine(phase, 2, l + 80), 1.6), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 4 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.5 lengths a second: two beats a second. Head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.6, 42), ("tail", 9.5, 95), ("caudal_fin", 12.5, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, wings(8, 5, 5.0), sign))
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 5, 0))
    fold_spines(swim, 48, 2.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.0, 0), ("rear", 6.5, 42), ("tail", 14.0, 95), ("caudal_fin", 18.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 9, 0))
    fold_spines(dart, 50, 2.2)
    dart.hold("dorsal_fin_2", "rotation", (-7, 0, 0)).hold("anal_fin", "rotation", (6, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail curl up and slap back, then a
    # pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(0.9, 27)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.14 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 6.4 * UNIT - AXIS + 0.2 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 14, 0.3)
    clips["flop"] = flop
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
