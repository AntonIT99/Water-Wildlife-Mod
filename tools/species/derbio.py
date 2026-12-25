"""Derbio or pompano (Trachinotus ovatus): model, texture and animations.

    python tools/species/derbio.py            writes the three asset files
    python tools/species/derbio.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs from the snout through the stalk of the tail. They are averages
of four photographs from the side: the body is 28.6 % deep, deepest at 39 %, where the back forms a blunt
corner at the root of the second dorsal fin and falls from there in a nearly straight line to the stalk.
The gill cover ends at 18 %, the second dorsal fin begins at 40 %, the anal fin at 42 %.

What sets it apart from the leerfish: a deep oval body, a short blunt head with a small mouth that ends
below the front of the large eye, a lateral line that is almost straight with a row of upright dark spots on it,
and the long narrow fork of the tail with its black tips. Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "derbio"
WIDTH, HEIGHT = 256, 192
LENGTH = 5.6
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 50.0          # texels per unit: a texel is 1.25 mm of fish
EYE_DENSITY = 64
AXIS = 1.0              # height of the axis: the tip of the anal fin, the lowest part, ends at 0
PAD = 0.018             # room round the fins for their outline


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 0.55, -2.40, 1.00, -1.35),
    (1.0, 2.05, -3.35, 1.60, -1.55),
    (2.5, 3.45, -4.35, 2.10, -1.95),
    (4.6, 5.05, -5.55, 2.70, -2.60),
    (7.0, 6.65, -6.85, 3.30, -2.60),
    (10.0, 8.35, -8.35, 3.95, -2.50),
    (14.0, 10.15, -10.10, 4.60, -2.10),
    (18.0, 11.50, -11.60, 5.05, -1.60),
    (22.0, 12.45, -12.80, 5.35, -1.10),
    (27.0, 13.20, -13.85, 5.50, -0.70),
    (33.0, 13.75, -14.55, 5.40, -0.40),
    (39.5, 13.95, -14.65, 5.00, -0.20),
    (45.0, 12.95, -14.00, 4.50, -0.10),
    (51.0, 11.05, -12.00, 3.80, 0.00),
    (58.0, 8.30, -8.95, 2.95, 0.00),
    (64.0, 5.75, -6.15, 2.20, 0.00),
    (69.0, 3.75, -3.95, 1.60, 0.00),
    (74.0, 2.55, -2.60, 1.15, 0.00),
    (80.0, 2.65, -2.70, 0.80, 0.00),
])
MOUTH_CORNER = 4.6
JOINTS = (40.0, 58.0, 74.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 16, 31, 44, 72, 90),
    (4.4, 0, 12, 23, 33, 77, 90),
    (9.8, 0, 17, 34, 52, 79, 90),
    (17.0, 0, 18, 36, 54, 73, 90),
])
LOWER = (90, 62, 32, 0)
WIDEST = 5
POINTS = 9
STEP = np.array([0, 0, 0.06, 0.20, 0.36, 0.40, 0.36, 0.18, 0])     # how far the gill cover stands out
GILL = (14.0, 14.0, 14.4, 15.6, 17.4, 18.3, 18.0, 15.8, 11.6)      # its edge, point by point
# The rings of the head sweep, so that the eye lies on one flat.
UPPER_LIP = (1.5, 1.5, 1.6, 1.8, 2.0, 2.3, 2.3, 2.3, 2.3)
CORNER = (3.6, 3.7, 3.9, 4.2, 4.5, 4.6, 4.6, 4.6, 4.6)
CHEEK = (8.8, 8.9, 9.2, 9.6, 9.9, 10.1, 9.9, 9.3, 8.5)
NAPE = (11.6, 11.6, 11.9, 12.7, 13.8, 14.2, 13.9, 12.6, 10.2)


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
        # The belly is a little fuller than an ellipse.
        x, rise = (np.sin(angle), np.cos(angle)) if i <= WIDEST else (np.sin(angle)**0.90, np.cos(angle)**0.96)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    return ring


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(ring[:, 2], [0.0, 2.4], [0.70, 0.0]) * ring[:, 0] / half_width(ring[:, 2])
    return ring


def snout(ds):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(ds)
    d = ring[WIDEST, 2]
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.70, 0.12), (0.35, 0.22), (0, 0.25))]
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
    fork[:, 1] *= 1.25
    fork[:, 2] += (1.2, 1.5, 2.2, 3.2, 4.2, 4.8, 3.9, 2.4, 1.2)
    after = section(np.array(GILL) * 0.15 + 25.5 * 0.85)
    return [place(ring) for ring in (
        snout(0.0), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(33.0), section(JOINTS[0]), section(49.0), section(JOINTS[1]), section(66.5), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 11, 13
EYE = dict(d=7.0, v=1.10, radius=2.12 * UNIT)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 96), "dorsal_2": (80, 96), "anal": (126, 96), "pectoral": (172, 96), "pelvic": (214, 96), "eye": (238, 96),
          "jaw": (2, 142), "dorsal_1": (24, 146), "dorsal_low": (72, 146), "anal_low": (120, 146), "anal_spines": (164, 146), "mouth": (184, 146), "gills": (194, 146),
          "dorsal_low_tail": (2, 168), "anal_low_tail": (60, 168)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (25.0, 36.5)
DORSAL_2 = 40.0
DORSAL_LOW = 48.0   # behind the tall front lobe
ANAL = 42.0
ANAL_LOW = 50.0
LONG_END = 71.0     # where both long fins end
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline.
# Their front ones are the lobe, drawn out to a point that leans back.
DORSAL_RAYS = Profile(("back", "high"), [
    (40.0, 7.9, 2.6), (41.0, 9.2, 3.7), (42.0, 8.4, 3.0), (43.5, 6.0, 1.75), (45.5, 4.5, 1.15), (48.0, 3.7, 0.85), (52.0, 3.1, 0.55),
    (58.0, 2.6, 0.35), (65.0, 2.2, 0.20), (70.0, 2.2, 0.15), (71.0, 2.6, -0.10)])
ANAL_RAYS = Profile(("back", "high"), [
    (42.0, 8.0, 2.2), (43.0, 9.3, 3.3), (44.0, 8.5, 2.7), (45.5, 6.1, 1.5), (47.5, 4.6, 0.95), (50.0, 3.7, 0.65), (54.0, 3.1, 0.45),
    (58.0, 2.6, 0.30), (65.0, 2.2, 0.15), (70.0, 2.2, 0.10), (71.0, 2.6, -0.10)])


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


def blade(lead, trail, count, columns, pad=PAD):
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


def long_fin(profile, outline, start, end, count, columns, down, embed=0.13):
    """A stretch of the second dorsal or of the anal fin, by its rays. They lean far back, and the simpler body
    seen from afar is a little lower, so they reach deep into it."""
    rays = []
    for d in np.linspace(start, end, count):
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + (profile("back", d), down * profile("high", d))) * UNIT))
    return Fin(rays, columns, pad=PAD, embed=embed)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Six very short separate spines, each with a scrap of skin behind it; between them there is nothing.
    dorsal_1 = []
    for d, n in zip(np.linspace(*DORSAL_1, 6), (1.3, 1.7, 1.9, 1.9, 1.8, 1.5)):
        for base, long in ((d, n), (d + 1.3, 0.35 * n)):
            dorsal_1.append(((base * UNIT, top(base) * UNIT), ((base + 0.75 * long) * UNIT, (top(base) + 0.68 * long) * UNIT)))
    # The two loose spines before the anal fin, with a scrap of skin behind each.
    spines = [((d * UNIT, bot(d) * UNIT), ((d + n) * UNIT, (bot(d) - 0.75 * n) * UNIT)) for d, n in ((37.0, 1.2), (38.2, 0.5), (39.0, 1.4), (40.4, 0.5))]
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(74.0, -0.25), (76.4, 2.7), (80.6, 5.7), (86.2, 9.0), (92.8, 12.3), (99.7, 14.7)],
                   [(81.3, -0.25), (82.0, 1.4), (85.4, 3.9), (90.6, 7.5), (96.0, 11.4), (99.95, 14.35)], 17, [0, 4, 9, 16], pad=PAD)
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-0.6, 1.4), (4.0, 1.9), (8.6, 1.2), (12.8, -0.7)], [(-0.6, -1.4), (2.0, -2.5), (6.4, -2.7), (10.4, -1.9), (12.7, -1.0)], 13, [0, 4, 8, 12], pad=PAD)
    pelvic = blade([(-0.6, 0.9), (3.0, 1.0), (6.6, 0.0)], [(-0.6, -0.9), (2.2, -1.9), (4.6, -1.9), (6.5, -0.4)], 13, [0, 5, 12], pad=PAD)
    return {"dorsal_1": Fin(dorsal_1, [0, 5, 11], pad=PAD, embed=0.05), "anal_spines": Fin(spines, [0, 3], pad=0.014, embed=0.04), "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_2": long_fin(DORSAL_RAYS, top, DORSAL_2, DORSAL_LOW, 9, [0, 1, 2, 4, 8], 1),
            "dorsal_low": long_fin(DORSAL_RAYS, top, DORSAL_LOW - 0.35, JOINTS[1], 8, [0, 7], 1),
            "dorsal_low_tail": long_fin(DORSAL_RAYS, top, JOINTS[1], LONG_END, 11, [0, 5, 10], 1),
            "anal": long_fin(ANAL_RAYS, bot, ANAL, ANAL_LOW, 9, [0, 1, 2, 4, 8], -1),
            "anal_low": long_fin(ANAL_RAYS, bot, ANAL_LOW - 0.35, JOINTS[1], 7, [0, 6], -1),
            "anal_low_tail": long_fin(ANAL_RAYS, bot, JOINTS[1], LONG_END, 11, [0, 5, 10], -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(4.95, -3.1, 19.6)
PECTORAL = axes([0.24, -0.08, 0.96], [-0.05, 1, 0])
PELVIC_ORIGIN = at(1.3, -12.3, 23.0)
PELVIC = axes([0.18, -0.38, 0.90], [0.40, -0.80, -0.35])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 29))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.3))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1[0])), DORSAL_1[0]))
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
    for index, mesh, narrow, low in ((FIRST_REAR, rear, 0.945, 0.975), (FIRST_TAIL, tail, 0.94, 0.97), (FIRST_CAUDAL, caudal, 0.88, 0.94)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, low, 1) + centre - (0, 0, 0.02 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.5):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.006, 0.010, 0.011], [0, 1, 0])
    hind = jaw_ring(5.9, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    chin = Loft([jaw_ring(0.25, 0.90, tongue=0.05), jaw_ring(2.0), jaw_ring(MOUTH_CORNER, 1.02) - cover, hind], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 1.5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"),
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_spines", "rear"), ("anal_low", "rear"), ("anal_low_tail", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_low", "dorsal_low_tail", "anal_low", "anal_low_tail"), without=("jaw",), tolerance=0.0105)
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

    rim, dome = circle(EYE_RIM, -0.004), circle(0.72, 0.022)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.36 of these.

TEXEL = 1 / (DENSITY * UNIT)
# Almost straight: a slight bow behind the head, a hair below the middle under the dorsal lobe.
LATERAL = [(17.0, 3.3), (20.0, 3.7), (25.0, 3.2), (32.0, 1.9), (40.0, 0.5), (46.0, -0.2), (54.0, -0.3), (64.0, 0.0), (74.0, 0.0)]
# THE mark of the species: upright dark ovals on the front half of the lateral line: place, height, half its height, half its width, strength.
SPOTS = [(22.3, 4.2, 1.5, 0.80, 0.45), (27.4, 3.9, 2.0, 1.00, 0.78), (33.0, 3.1, 2.2, 1.05, 0.85), (38.6, 2.2, 1.9, 0.95, 0.76), (44.0, 1.4, 1.3, 0.75, 0.50)]
# Where the bluish grey of the back gives way to the silver of the flank.
SHORE = ([0, 4, 8, 14, 22, 32, 40, 50, 60, 70, 80], [0.4, 2.6, 4.3, 6.0, 7.4, 8.1, 7.9, 6.0, 3.6, 1.4, 0.9])
WHITE = np.array((255.0, 255.0, 255.0))
BLACK = np.array((26.0, 30.0, 36.0))
BACK = [0.0, 0.18, 0.40, 0.65, 0.85, 1.0], [(212, 224, 228), (180, 200, 208), (140, 164, 174), (106, 132, 143), (84, 109, 119), (70, 94, 103)]
FLANK = [0.0, 0.10, 0.25, 0.50, 1.0], [(216, 227, 233), (228, 237, 243), (239, 246, 251), (248, 252, 255), (250, 253, 255)]


def paint_skin(mask, attrs):
    """Greenish to bluish grey above, bright silver below. The flank is painted almost white, because the game shows
    about half of it when it faces east or west; painted as seen it would turn to dull grey."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    shore = np.interp(d, *SHORE)
    wander = 1.2 * (noise(d * 0.24, v * 0.36, 21) - 0.5) + 0.5 * (noise(d * 0.8, v * 0.8, 22) - 0.5)
    # where between shore and back, 0..1, and between shore and belly, 0..1
    up = np.clip((v + wander * step(6, 14, d) - shore) / np.maximum(top(d) - shore, 0.8), 0, 1)
    down = np.clip((shore - v - 0.5 * wander) / np.maximum(shore - bot(d), 0.8), 0, 1)
    colour = np.where((v > shore)[..., None], ramp(up, *BACK), ramp(down, *FLANK))
    # greener patches on the back, the bluish and faintly rosy sheen of the silver
    colour = mix(colour, (108, 140, 126), 0.28 * step(0.25, 0.55, up) * step(0.45, 0.78, noise(d * 0.12 + 3, v * 0.28, 28)))
    colour = mix(colour, (205, 226, 246), 0.55 * step(0.03, 0.15, down) * step(0.70, 0.45, down) * step(0.38, 0.72, noise(d * 0.11, v * 0.22, 29)))
    colour = mix(colour, (246, 232, 226), 0.16 * step(0.25, 0.45, down) * step(0.95, 0.7, down) * step(0.42, 0.78, noise(d * 0.10 + 5, v * 0.22, 30)))

    # Small scales in slanting rows: a fine glitter.
    glitter = paintkit.cell_random(xs + ys // 2, ys, 23)
    rows = paintkit.cell_random((xs - ys) // 2, (xs + ys) // 2, 24)
    colour *= (1 + 0.030 * (glitter - 0.5) + 0.040 * (rows - 0.5))[..., None]

    behind = ring > GILL_RING + 1
    # The lateral line: a fine seam, without scutes.
    off, _ = paintkit.polyline_distance(d, v, LATERAL)
    colour = mix(colour, (138, 154, 164), np.interp(d, [18, 50, 66, 73], [0.50, 0.44, 0.30, 0.0]) * step(0.95, 0.40, off / TEXEL) * behind)
    for place_d, place_v, tall, wide, strength in SPOTS:
        lean = 0.10 * (v - place_v)
        oval = np.hypot((d - place_d + lean) / wide, (v - place_v) / tall)
        colour = mix(colour, (74, 90, 104), strength * step(1.35, 0.55, oval) * behind)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    whole = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)
    colour *= np.interp(whole, [0.0, 0.10, 0.30, 0.7, 1.0], [0.95, 0.985, 1.0, 1.02, 0.97])[..., None]
    # shadow behind the gill cover, and in the pit of the pectoral fin
    colour *= (1 - 0.24 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 7.4))[..., None]
    pit = np.hypot((d - 19.5) / 1.1, (v + 2.7) / 1.6)
    colour = mix(colour, (96, 108, 116), 0.65 * step(1.15, 0.7, pit) * behind)
    # the root of the tail: dusky above and below, pale in the middle, as the lobes behind it
    colour = mix(colour, ramp(np.abs(v), [0.4, 1.4, 2.8], [(222, 229, 230), (176, 188, 194), (106, 120, 128)]), 0.85 * step(73.0, 76.5, d))
    colour *= (1 - 0.16 * step(68, 74, d) * (k <= WIDEST))[..., None]       # the root of the fin faces upwards and takes much light
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, glitter), colour)


def paint_head(d, v, k, ring, t, glitter):
    """Bare smooth plates: a dark crown down to the eye, bright silver cheeks, a dusky snout."""
    sides = step(0.92, 0.82, t)     # on the level throat a height says nothing about the place
    shore = np.interp(d, *SHORE)
    wander = 0.8 * (noise(d * 0.45, v * 0.55, 35) - 0.5) * step(4, 10, d)
    up = np.clip((v + wander - shore) / np.maximum(top(d) - shore, 0.8), 0, 1)
    down = np.clip((shore - v - 0.6 * wander) / np.maximum(shore - bot(d), 0.8), 0, 1)
    crown = ramp(up, [0.0, 0.25, 0.55, 1.0], [(196, 210, 214), (148, 168, 172), (104, 126, 131), (70, 91, 97)])
    crown = mix(crown, ramp(up, *BACK), step(9, 14, d))       # no seam between the crown and the back
    head = np.where((v > shore)[..., None], crown, ramp(down, *FLANK))
    # bluish sheen on cheek and gill cover
    head = mix(head, (204, 224, 242), 0.50 * step(0.45, 0.78, noise(d * 0.22 + 2, v * 0.25, 34)) * step(8, 11, d) * sides * step(0.05, 0.2, down) * step(0.85, 0.6, down))
    line = (128, 142, 152)

    # The groove of the preopercle, bent forward below, and the bright rim behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(12.2, 3.0), (13.1, 0.6), (13.3, -2.6), (12.5, -5.4), (10.6, -7.2)])
    head *= (1 - 0.08 * sides * step(1.5, 0.2, crease))[..., None]
    head = mix(head, line, 0.26 * sides * step(1.0, 0.5, crease / TEXEL))
    # the free edge of the gill cover: a pale rim, and the dusky skin at its upper corner
    head = mix(head, WHITE, 0.60 * (ring > GILL_RING - 0.20) * (k > 3.4) * (k < 7.5) * step(3.6, 2.4, v))
    head = mix(head, (96, 110, 116), 0.45 * (ring > GILL_RING - 0.16) * step(1.8, 3.2, v) * step(7.6, 6.2, v))

    # The soft lid: a shaded oval round the eye.
    lid = np.hypot((d - EYE["d"]) / 1.05, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (126, 142, 146), 0.50 * step(1.50, 1.12, lid))

    # The upper jaw: a short plate that ends rounded below the front edge of the eye.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [0.0, 1.5, 3.0, 5.6], [0.10, -0.35, -0.85, -1.55])
    under = np.where(d < MOUTH_CORNER, cleft, -3.5)
    corner = 0.90 - np.hypot(np.maximum(d - 4.9, 0), np.maximum(np.abs(v + 2.45) - 0.05, 0))
    plate = np.where(d > 4.9, corner, np.minimum(over - v, v - under))
    head = mix(head, (124, 136, 140), 0.55 * step(-0.55, -0.10, plate) * step(0.4, 1.2, d) * (d < 6.4) * (v > under))
    head = mix(head, ramp(d, [0.0, 2.0, 4.0], [(186, 196, 196), (222, 229, 230), (240, 244, 246)]), 0.90 * step(-0.12, 0.15, plate))
    head = mix(head, (86, 88, 92), 0.62 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.5) * step(0.55, 0.10, v - cleft))
    head = mix(head, (52, 64, 66), 0.65 * (np.hypot((d - 3.2) * 0.9, v - 2.1) < 0.42))      # the nostrils
    return head * (1 + 0.022 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.2, 4.0], [(222, 228, 231), (236, 241, 244), (247, 250, 253), (254, 254, 254)])
    colour = mix(colour, (134, 146, 151), 0.80 * step(2.2, 0.5, d) * (k < 3.0))
    return mix(colour, (104, 108, 112), 0.35 * step(1.25, 1.02, k))


def paint_eye(attrs):
    """A black pupil in a silvery iris that is dusky above, and the edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(236, 238, 232), (208, 214, 212), (116, 128, 128)])
    colour = np.where((radius <= 0.58)[..., None], ramp(high, [-0.6, 0.6], [(250, 248, 236), (232, 232, 222)]), colour)
    colour = np.where((radius <= 0.46)[..., None], (8, 10, 14), colour)
    colour = np.where((radius > 0.93)[..., None], ramp(high, [-1.0, 1.0], [(138, 148, 152), (68, 80, 82)]), colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.030)) < 0.012)[..., None], (244, 247, 250), colour)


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


# Along the rays of the low part of dorsal and anal fin.
LOW_FIN = [0.0, 0.45, 0.80, 1.0], [(196, 206, 208), (170, 182, 186), (134, 147, 153), (112, 125, 132)]


def paint_dorsal_1(m):
    """Six separate dusky spines; every other cell between the rays is the skin behind a spine, the rest is empty."""
    colour = ramp(m.along, [0.0, 1.0], [(104, 124, 126), (74, 90, 94)])
    return colour, m.inside & (m.cell % 2 == 0) & (m.along <= 1.02 - 0.45 * np.clip(m.across, 0, 1))


def paint_lobe(m, root):
    """The pointed lobe: pale at the root, with a sharply set black tip."""
    along = np.where(m.inside, np.clip(m.along, 0, 1), 0.5)
    colour = ramp(along, [0.0, 0.30, 0.50], [root, (206, 214, 216), (176, 187, 192)])
    colour = mix(colour, ramp(along, *LOW_FIN), step(0.45, 0.95, m.position))      # no seam where the low part begins
    colour = rayed(m, colour, (226, 232, 233), 0.30)
    colour = mix(colour, BLACK, 0.95 * step(0.50, 0.64, along) * step(0.86, 0.52, m.position))
    return colour, cut(m)


def paint_low(m):
    """The low part: greyish with dusky tips of the rays."""
    along = np.where(m.inside, np.clip(m.along, 0, 1), 0.3)
    return rayed(m, ramp(along, *LOW_FIN), (214, 222, 224), 0.28), ragged(m, 0.25)


def paint_spines(m):
    """Only the two loose spines and the skin just behind them."""
    colour = np.broadcast_to(np.array((206.0, 212.0, 214.0)), m.along.shape + (3,))
    return colour, m.inside & (m.cell != 1) & (m.along <= 1 - 0.9 * np.clip(m.across, 0, 1))


def paint_pelvic(m):
    """Small and white."""
    colour = ramp(m.position, [0.0, 0.5, 1.0], [(250, 252, 254), (242, 246, 249), (226, 233, 237)])
    return colour * (1 + 0.08 * lanes(m, 6, 42))[..., None], cut(m)


def paint_caudal(m):
    """Dusky bluish grey along the leading half, pale along the trailing one, the tips black."""
    colour = ramp(m.along, [0.0, 0.10, 0.40, 0.62, 1.0], [(82, 95, 105), (98, 113, 123), (132, 148, 157), (222, 231, 235), (244, 248, 249)])
    colour = mix(colour, (226, 234, 237), 0.45 * step(0.30, 0.05, m.position) * step(0.25, 0.6, m.along))
    colour = colour * (1 + 0.09 * lanes(m, 11, 43))[..., None]
    return mix(colour, BLACK, 0.95 * step(0.76, 0.86, m.position + 0.06 * (0.5 - m.along))), cut(m)


def paint_pectoral(m):
    """Short and pale, dusky at the root and along the leading edge."""
    colour = ramp(m.position, [0.0, 0.16, 0.36, 1.0], [(138, 152, 161), (174, 187, 195), (202, 212, 217), (192, 203, 209)])
    colour = mix(colour, (222, 230, 233), 0.60 * step(0.45, 0.95, m.along))
    return mix(colour * (1 + 0.10 * lanes(m, 7, 44))[..., None], (128, 143, 152), 0.55 * step(0.24, 0.06, m.along)), cut(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": lambda m: paint_lobe(m, (196, 206, 208)), "anal": lambda m: paint_lobe(m, (232, 238, 239)),
                "dorsal_low": paint_low, "dorsal_low_tail": paint_low, "anal_low": paint_low, "anal_low_tail": paint_low, "anal_spines": paint_spines,
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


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
    for name, plain in (("mouth", (124, 108, 110)), ("gills", (128, 136, 142))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        if "_low" in name:      # whole down into the body, whose simpler version seen from afar is a little lower
            p, q = attrs[..., 0] / UNIT, attrs[..., 1] / UNIT
            root = q < top(p) if name.startswith("dorsal") else q > bot(p)
            fin_colour, fin_alpha = np.where((root & ~fin_alpha)[..., None], LOW_FIN[1][0], fin_colour), fin_alpha | root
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


PRESSED = axes([0.085, -0.03, 1.0], [0.05, 1, 0])


def fold_spines(clip, degrees, sink):
    """Lays the row of spines down: it sinks into the groove of the back, `sink` per cent deep. It is too long to turn far."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # It hangs in the surf with quick small beats of the tail, balancing on the spread pectoral fins, the spines half raised.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 1.2, 40), ("tail", 3.6, 90), ("caudal_fin", 6.5, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(38 + 11 * animkit.sine(phase, 3, l), 10 + 7 * animkit.sine(phase, 3, l + 80), 1.1), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (1.8 + 1.8 * animkit.sine(phase, 2), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-0.8 + 0.8 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.9 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.6 lengths a second, a little over two beats: head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.44, 20)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.5, 40), ("tail", 7.5, 90), ("caudal_fin", 11.5, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(20, 6 + 1.5 * animkit.sine(phase, 1, 40), 1.6), s))
        swim.hold(f"pelvic_{side}", "rotation", (14, sign * 5, 0))
    fold_spines(swim, 1, 0.5)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.16, 12)
    animkit.yaw_wave(dart, [("body", -1.8, 0), ("rear", 5.0, 40), ("tail", 12.5, 90), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 8, 0))
    fold_spines(dart, 3, 1.3)
    dart.hold("dorsal_fin_2", "rotation", (-9, 0, 0)).hold("anal_fin", "rotation", (9, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 5.8 * UNIT - AXIS + 0.18 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 1, 0.4)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
