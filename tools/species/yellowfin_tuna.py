"""Yellowfin tuna (Thunnus albacares): model, texture and animations.

    python tools/species/yellowfin_tuna.py            writes the three asset files
    python tools/species/yellowfin_tuna.py --layout   writes a texture that shows the layout instead

An adult of 120 cm total length at real size: 16 units to the block, so 19.2 units from the snout to
the line through the tips of the tail. All measures below are per cent of that length: `d` behind the
tip of the snout, `v` above the axis, which runs through the stalk of the tail. They are taken from
photographs exactly from the side: the body is 23 % deep and two thirds of that wide, the gill cover
ends at 23 %, the second dorsal fin begins at 50 %, the anal fin at 54 %, and the tail spans 31 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellowfin_tuna"
WIDTH, HEIGHT = 512, 256
LENGTH = 19.2
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 27            # texels per unit: a texel is 2.3 mm of fish
EYE_DENSITY = 44
AXIS = 3.46             # height of the axis: the anal fin, the lowest part, ends at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 1.15, -0.55, 0.50, 0.25),
    (2.2, 2.55, -2.35, 1.75, -0.95),
    (5.6, 4.25, -4.55, 3.15, -2.55),
    (10.0, 6.20, -6.80, 4.75, -2.20),
    (15.5, 8.15, -8.75, 6.25, -2.10),
    (22.5, 10.00, -10.50, 7.35, -2.10),
    (29.5, 11.05, -11.45, 7.85, -2.10),
    (36.0, 11.45, -11.80, 7.95, -2.00),
    (43.0, 11.45, -11.55, 7.70, -1.80),
    (49.5, 11.05, -10.80, 7.10, -1.50),
    (57.0, 9.45, -8.90, 5.90, -1.00),
    (64.0, 7.00, -6.60, 4.45, -0.60),
    (72.8, 4.10, -3.85, 2.75, -0.25),
    (79.5, 2.15, -1.95, 1.45, 0.00),
    (86.0, 1.10, -1.05, 0.80, 0.00),
    (89.5, 1.10, -1.05, 0.70, 0.00),
])
MOUTH_CORNER = 5.6
JOINTS = (49.5, 72.8, 86.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. With two quarters of an ellipse the section is as round as the
# number of points allows. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER_BODY = (0, 20, 39, 57, 74, 90)
UPPER_HEAD = (0, 15, 28, 40, 73, 90)
LOWER = (90, 66, 44, 22, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0.04, 0.22, 0.35, 0.40, 0.40, 0.30, 0.12, 0])   # how far the gill cover stands out
GILL = (19.0, 19.0, 19.2, 19.9, 21.3, 22.8, 23.0, 21.8, 18.8, 16.6)          # its edge, point by point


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
        if i <= WIDEST:
            head = min(step(1.5, 5.0, d), step(18.0, 10.5, d))
            angle = np.radians(UPPER_BODY[i] + (UPPER_HEAD[i] - UPPER_BODY[i]) * head)
            points.append((w * np.sin(angle), middle + (top(d) - middle) * np.cos(angle), d))
        else:
            angle = np.radians(LOWER[i - WIDEST])
            points.append((w * np.sin(angle), middle + (bot(d) - middle) * np.cos(angle), d))
    return np.array(points)


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    d = ring[0, 2]
    ring[:, 2] += np.interp(d, [0.0, 2.6], [0.45, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(d)
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.75, 0.10), (0.5, 0.16), (0.25, 0.20), (0, 0.20))]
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
    fork[:, 2] += (0.7, 0.9, 1.4, 2.0, 2.6, 2.9, 2.4, 1.6, 0.9, 0.7)
    after = section(np.array(GILL) * 0.18 + 29.5 * 0.82)
    return [place(ring) for ring in (
        snout(0.0), snout(2.2), section(MOUTH_CORNER), section(10.0), section(15.3), gill, shoulder, after,
        section(36.0), section(43.0), section(JOINTS[0]), section(57.0), section(64.0), section(JOINTS[1]), section(79.5), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 10, 13, 15
EYE = dict(d=7.75, v=1.55, radius=1.85 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (428, 168), "pectoral": (2, 170), "dorsal_1": (2, 204), "dorsal_2": (142, 170), "anal": (216, 170), "pelvic": (142, 226),
          "eye": (290, 170), "jaw": (328, 170), "finlet_up": (290, 210), "finlet_down": (306, 210), "keel": (290, 226), "mouth": (366, 170), "gills": (376, 170)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (26.5, 46.5)
DORSAL_2 = (50.2, 55.6)
ANAL = (54.0, 59.4)
# Nine finlets behind the second dorsal fin and eight behind the anal fin, closer to each other and
# smaller towards the tail. None stands across a joint.
FINLETS_UP = (57.7, 60.8, 63.9, 67.0, 70.1, 73.1, 75.9, 78.5, 80.9)
FINLETS_DOWN = (61.4, 64.4, 67.4, 70.3, 73.2, 75.9, 78.5, 80.9)
FINLET = np.array([(0.0, -0.30), (1.95, -0.40), (2.35, 1.40)])   # along the back, up from it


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


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Thin spines, the second the longest; the edge falls in a hollow curve behind them.
    bases = np.linspace(*DORSAL_1, 13)
    lengths = np.array([5.3, 5.9, 5.3, 4.5, 3.8, 3.2, 2.7, 2.3, 1.95, 1.65, 1.4, 1.15, 0.9])
    angles = np.radians(np.interp(np.arange(13), [0, 1, 12], [38, 40, 60]))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(bases, lengths, angles)]
    # Sickles, longer than in a young fish and far from the threads of a giant.
    dorsal_2 = blade([(49.4, 10.2), (53.4, 14.5), (57.6, 17.5), (62.6, 19.5)], [(56.3, 9.0), (56.4, 12.2), (58.6, 15.9), (62.9, 19.2)], 13, [0, 3, 6, 9, 12])
    anal = blade([(53.1, -9.0), (57.0, -13.0), (61.3, -15.9), (66.4, -17.95)], [(60.0, -7.4), (60.1, -10.9), (62.4, -14.6), (66.7, -17.65)], 13, [0, 3, 6, 9, 12])
    # One lobe of the crescent of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(86.2, -0.25), (88.6, 3.6), (91.9, 8.3), (95.7, 12.6), (99.7, 15.5)], [(92.9, -0.25), (93.5, 3.6), (95.5, 7.9), (97.9, 12.0), (100.0, 15.2)], 17, [0, 4, 8, 12, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.6, 1.10), (2.0, 1.55), (8.0, 1.85), (15.0, 1.30), (21.5, 0.10), (26.5, -1.60)], [(-1.6, -0.95), (2.0, -1.45), (6.5, -1.95), (14.0, -1.85), (20.5, -1.80), (26.4, -1.85)], 17, [0, 3, 7, 11, 16])
    pelvic = blade([(-0.6, 1.0), (3.5, 1.15), (7.6, 0.45)], [(-0.6, -0.9), (2.8, -1.35), (7.0, -0.75)], 9, [0, 4, 8])
    return {"dorsal_1": Fin(dorsal_1, [0, 1, 5, 12], pad=0.06, embed=0.16), "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(7.35, -0.4, 24.2)
PECTORAL = axes([0.16, -0.01, 0.98], [-0.10, 1, 0])
PELVIC_ORIGIN = at(1.6, -11.0, 27.6)
PELVIC = axes([0.12, -0.24, 0.96], [0.62, -0.78, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 38))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 6.0))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1[0])), DORSAL_1[0]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2[0])), DORSAL_2[0]))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL[0])), ANAL[0]))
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 9]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.88, 0.94, 1) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.35):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.012, 0.022, 0.028, 0.030], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.92, tongue=0.05), jaw_ring(2.2), jaw_ring(MOUTH_CORNER, 1.025) - cover, jaw_ring(6.8, 1.0) - 0.2 * cover], DENSITY, anchor=1)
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
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")
    add_finlets(rear, tail)
    add_keels(tail)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "finlet_up", "finlet_down"), without=("jaw",), tolerance=0.0080)
    return model, parts


def add_finlets(rear, tail):
    """The small separate fins between the second dorsal and anal fin and the tail. All show the same texels."""
    for name, starts, outline, down in (("finlet_up", FINLETS_UP, top, 1), ("finlet_down", FINLETS_DOWN, bot, -1)):
        low = FINLET.min(axis=0)
        for i, start in enumerate(starts):
            size = 1.0 - 0.045 * i
            slope = (outline(start + 1.7) - outline(start)) / 1.7
            points = [at(0, outline(start) + size * (down * q + p * slope), start + size * p) for p, q in FINLET]
            uvs = [np.array(LAYOUT[name]) + 1 + ((p - low[0]) * UNIT * DENSITY, (FINLET[:, 1].max() - q) * UNIT * DENSITY) for p, q in FINLET]
            (rear if start < JOINTS[1] else tail).add(points, uvs, outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in FINLET], mirrored=i > 0)


def add_keels(tail):
    """The keel on each side of the stalk of the tail: a low, sharp ridge that makes it wider than high."""
    x, y = LAYOUT["keel"]
    for side in (1, -1):
        front, ridge, back = at(1.35 * side, 0, 79.6), at(1.95 * side, 0, 84.0), at(0.66 * side, 0, 86.9)
        for up in (1, -1):
            root = at(0.62 * side, 0.72 * up, 84.0)
            for corners in ((front, ridge, root), (ridge, back, root)):
                uvs = [(x + 1 + (p[2] - front[2]) * DENSITY * 0.9, y + 1 + 4 * (p is root)) for p in corners]
                tail.add(corners, uvs, outward=(0.2 * side, up, 0), island="keel", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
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

    foot, rim, dome = circle(SOCKET, -0.05), circle(EYE_RIM, 0.030), circle(0.66, 0.065)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.19 of these.

TEXEL = 1 / (DENSITY * UNIT)
BACK = (20, 26, 40)


def back_edge(d):
    """Height of the lower edge of the dark back."""
    return np.interp(d, [0, 2.5, 5, 8, 11, 16, 20, 26, 33, 42, 50, 57, 65, 73, 80, 86], [0.6, 1.0, 2.2, 3.55, 3.9, 4.6, 5.2, 6.4, 7.1, 7.3, 7.0, 6.0, 4.2, 2.3, 0.9, -0.2])


def girth_at(ring):
    """Half the girth of the body in per cent, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def dotted_bars(d, v, below):
    """How bright the pattern of the hind flank is, 0..1: about twenty steep lines, by turns drawn through
    and dissolved into a row of dots. In front their lower ends sweep back. `below` is the way down from the dark back."""
    period = 2.2
    down = np.clip(-v, -8, 12)
    place = (d - 35.0 - np.interp(d, [34, 50, 62], [0.055, 0.018, 0.0]) * np.clip(down, 0, 12)**1.6 / 2 + 0.35 * (noise(d * 0.25, v * 0.35, 31) - 0.5)) / period
    number = np.floor(place)
    off = np.abs(place - number - 0.5) * period
    dotted = number % 2 == 1
    pitch = np.where(dotted, 1.15, 2.3)
    row = (down + 1.7 * paintkit.cell_random(number, 0, 32)) / pitch
    luck = paintkit.cell_random(number, np.floor(row), 33)
    gap = np.abs(row - np.floor(row) - 0.5) * 2
    drawn = np.where(dotted, gap < 0.52, gap < 0.86) * (luck > 0.08)
    half = np.where(dotted, 0.30, 0.22)
    line = np.clip((half - off) / TEXEL + 0.5, 0, 1) * drawn
    return line * (number >= 0) * (number < 21)


def paint_back(d, s, below, glitter):
    """Blue-black, metallic blue where it turns down to the flank, with a thin iridescent seam."""
    back = ramp(below, [-7.0, -4.0, -1.8, -0.5, 0.2], [(15, 20, 33), (19, 27, 45), (25, 42, 70), (34, 68, 104), (74, 128, 140)])
    return back * (1 + 0.10 * (noise(d * 0.5, s * 0.7, 5) - 0.5) + 0.05 * (glitter - 0.5))[..., None]


def paint_skin(mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * girth_at(ring)
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    edge = back_edge(d) + (0.55 * (noise(d * 0.8, v * 0.9, 11) - 0.5) + 0.45 * (noise(d * 2.2, v * 1.8, 12) - 0.5)) * step(6, 12, d)
    below = edge - v

    # The silver is painted almost white: a flank that faces east or west shows about half of it.
    colour = ramp(belly, [0.0, 0.10, 0.30, 0.50, 0.70], [(250, 250, 252), (244, 247, 252), (234, 241, 250), (228, 237, 248), (222, 232, 242)])
    # a faint shimmer of blue in front and of pink lower down
    colour = mix(colour, (208, 228, 252), 0.35 * step(0.45, 0.8, noise(d * 0.22, s * 0.35, 9)) * step(60, 45, d))
    colour = mix(colour, (250, 226, 238), 0.30 * step(0.5, 0.85, noise(d * 0.18 + 5, s * 0.30, 10)) * step(0.55, 0.40, belly))
    # The golden band of the upper flank, brightest just below the dark back, narrowing to a line at the tail.
    lower = np.interp(d, [8, 14, 20, 30, 42, 52, 62, 72, 80, 86], [1.6, 0.8, 1.2, 1.6, 1.4, 1.0, 0.5, 0.2, -0.1, -0.5])
    share = np.clip((edge - v) / np.maximum(edge - lower, 0.2), 0, 1.4)
    gold = ramp(share, [0.0, 0.18, 0.45, 0.80, 1.1], [(196, 198, 104), (240, 210, 86), (248, 216, 108), (246, 226, 160), (238, 236, 216)])
    # it plays into green in patches, most in front
    gold = mix(gold, gold * (0.80, 0.98, 0.95), 0.6 * step(0.45, 0.75, noise(d * 0.3, s * 0.5, 14)) * step(50, 30, d))
    colour = mix(colour, gold, step(1.12, 0.72, share) * step(7.5, 10.5, d))
    # Behind the vent the lower flank is dusky with a cast of violet; the bars and dots stand out on it.
    dusk = step(33, 52, d) * step(84, 76, d) * step(lower + 0.1, lower - 0.7, v) * step(bot(d) + 0.2, bot(d) + 2.2, v)
    colour = mix(colour, (182, 176, 196), 0.60 * dusk)
    fade = step(33, 42, d) * step(81, 76, d) * step(edge - 0.3, edge - 1.4, v) * step(bot(d) + 0.4, bot(d) + 1.2, v)
    colour = mix(colour, (255, 255, 255), dotted_bars(d, v, below) * fade * np.where(v > lower, 0.40, 0.90))
    # the lateral line, arched over the pectoral fin
    line = np.interp(d, [22, 26, 32, 40, 50, 62, 75, 85], [4.6, 4.7, 4.1, 3.6, 3.1, 1.9, 0.7, 0.0])
    colour = mix(colour, (150, 138, 92), 0.45 * step(22.5, 24, d) * step(78, 60, d) * step(1.0, 0.4, np.abs(v - line) / TEXEL))
    # tiny scales: no net to be seen, only a fine glitter
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)
    colour *= (1 + 0.030 * (glitter - 0.5) + 0.05 * (noise(d * 0.7, s * 0.9, 1) - 0.5))[..., None]

    colour = mix(colour, paint_back(d, s, below, glitter), step(0.30, 0.0, below))
    # the bars reach up on to the back as faint blue marks
    colour = mix(colour, (70, 120, 158), 0.35 * dotted_bars(d, v, below) * step(-1.6, -0.2, below) * step(0.1, -0.1, below) * step(36, 44, d) * step(76, 68, d))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.96, 0.99, 1.0, 1.02, 1.04, 0.98])[..., None]
    # shadow behind the gill cover, and the dark skin at the root of the pectoral fin
    colour *= (1 - 0.38 * step(GILL_RING + 1.11, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 8.3))[..., None]
    root = np.hypot((d - 24.4) / 1.7, (v + 0.6) / 2.1)
    colour = mix(colour, (110, 122, 136), 0.45 * step(1.2, 0.3, root) * (ring > GILL_RING + 1))
    # the stalk of the tail is dusky, and dark on the root of the fin
    colour = mix(colour, (62, 66, 80), 0.88 * step(77.5, 85.5, d + 0.8 * step(-1, 1, v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, s, k, ring, t, edge, glitter), colour)


def paint_head(d, v, s, k, ring, t, edge, glitter):
    """The dark crown over bright cheeks and gill covers, with a golden patch behind the eye."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    head = ramp(v, [-9, -5, -1, 3, 5], [(250, 250, 252), (238, 242, 250), (226, 234, 246), (222, 230, 238), (220, 226, 226)])
    head = mix(head, (190, 210, 244), 0.45 * step(0.45, 0.75, noise(d * 0.30 + 2, v * 0.35, 4)) * step(8, 11, d) * sides)
    head = mix(head, (246, 214, 226), 0.40 * step(0.50, 0.80, noise(d * 0.28, v * 0.4 + 5, 6)) * step(8, 11, d) * sides)
    # golden to greenish from the eye to the upper corner of the gill cover
    patch = step(edge - 4.0, edge - 1.2, v) * step(8.0, 11.0, d)
    head = mix(head, mix(np.array([232.0, 200, 84]) * np.ones((HEIGHT, WIDTH, 3)), (190, 200, 110), noise(d * 0.5, v * 0.6, 15)), 0.88 * patch)

    # Edge of the preopercle and the seam under the gill cover.
    crease, _ = paintkit.polyline_distance(d, v, [(14.2, 2.6), (15.2, 0.5), (15.6, -2.0), (15.1, -4.4), (13.4, -6.0), (10.5, -6.3)])
    head *= (1 - 0.10 * sides * step(1.3, 0.2, crease) * (d < 15.6))[..., None]
    head = mix(head, (138, 148, 168), 0.45 * sides * step(1.1, 0.5, crease / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(15.4, -4.6), (17.6, -5.6), (20.4, -6.2)])
    head = mix(head, (146, 154, 172), 0.38 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    rim = ring > GILL_RING - 0.09
    head = mix(head, (250, 252, 255), 0.65 * rim * (v < edge - 0.3) * (k < 8.5))
    head = mix(head, (138, 150, 170), 0.35 * (np.abs(ring - GILL_RING + 0.125) < 0.028) * (v < edge - 0.3) * (k < 8.0))

    # the snout is dull grey before the eye
    head = mix(head, (146, 156, 168), 0.75 * step(9.0, 6.5, d) * step(-1.6, 0.4, v))
    # the bare skin round the eye, and the dark bridge from the crown to it
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (170, 180, 192), 0.55 * step(1.75, 1.25, lid))
    head = mix(head, paint_back(d, s, edge - v, glitter) * np.interp(d, [6, 14], [0.8, 1.0])[..., None], step(edge - 0.25, edge + 0.05, v))

    # Lips: a grey band along the upper jaw with a thin dark line above it, and the dark cleft itself.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    # The band ends in a rounded plate behind the corner.
    plate, _ = paintkit.segment_distance(d, v, (0.0, 0.55), (MOUTH_CORNER + 0.1, -2.05))
    wide = np.interp(d, [0, 3, 5.5], [0.35, 0.45, 0.75])
    head = mix(head, (120, 130, 146), 0.70 * step(wide + 0.34, wide + 0.16, plate) * (d > 0.8) * (v > cleft - 0.7))
    head = mix(head, (190, 198, 210), 0.85 * step(wide + 0.08, wide - 0.08, plate))
    head = mix(head, (46, 48, 60), 0.90 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * (v < cleft + 0.27))
    head = mix(head, (40, 48, 62), 0.70 * step(1.6, 0.6, d) * (v > cleft + 0.16))      # dusky tip of the snout
    head = mix(head, (30, 36, 48), 0.60 * (np.abs(d - 4.5) < 0.11) * (np.abs(v - 1.9) < 0.22))   # nostril
    return head * (1 + 0.035 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 5.0], [(176, 186, 200), (206, 214, 226), (226, 232, 242), (240, 243, 249), (248, 249, 252)])
    colour = mix(colour, (120, 130, 148), 0.45 * (np.abs(k - 1.62) < 0.13) * step(1.2, 2.4, d))    # fold under the lower lip
    colour = mix(colour, (70, 78, 94), 0.75 * step(1.9, 0.5, d) * (k < 3.4))                         # dusky tip of the chin
    return mix(colour, (52, 56, 68), 0.65 * (k < 1.2))


def paint_eye(attrs):
    """Large and round: a black pupil in a dark iris, a ring of silver and gold round it, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(84, 84, 88), (54, 56, 66), (32, 36, 48)])
    colour = np.where((radius <= 0.58)[..., None], (7, 9, 14), colour)
    colour = np.where((radius > 0.79)[..., None], ramp(high, [-0.9, 0.0, 0.9], [(236, 226, 184), (216, 202, 156), (142, 142, 132)]), colour)
    colour = np.where((radius > 0.95)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(146, 154, 166), (112, 120, 134), (64, 74, 92), (34, 46, 66)]), colour)
    colour = np.where((radius > 1.08)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(200, 206, 214), (176, 184, 194), (120, 132, 148), (38, 58, 84)]), colour)
    return np.where((np.maximum(np.abs(a + 0.085), np.abs(b - 0.095)) < 0.036)[..., None], (240, 244, 248), colour)


YELLOW = [(214, 196, 140), (242, 206, 72), (255, 218, 36), (255, 216, 26)]


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    lane = np.floor(m.along * number)
    return paintkit.cell_random(lane, 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(m):
    """Yellowish-grey membrane between grey spines, yellow towards the edge."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(122, 124, 112), (176, 164, 98), (222, 192, 72)])
    colour = mix(colour, (88, 90, 90), 0.60 * step(0.75, 0.35, m.ray / (TEXEL * UNIT)) + 0.35 * (m.position < 0.05))
    dip = 0.16 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


def paint_sickle(m):
    """The second dorsal and the anal fin: bright yellow, silvery only at the root."""
    colour = ramp(m.position, [0.0, 0.20, 0.45, 1.0], YELLOW)
    colour *= (1 + 0.10 * streaks(m, 9, 41))[..., None]
    colour = mix(colour, (150, 122, 40), 0.45 * step(0.10, 0.03, m.along) * step(0.9, 0.6, m.position))
    return colour, cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(212, 212, 204), (214, 198, 118), (160, 148, 96)])
    return colour * (1 + 0.14 * streaks(m, 6, 42))[..., None], cut(m)


def paint_caudal(m):
    """Dark grey and stiff, with a sheen of yellow behind, and the fine rays running out into the tips."""
    colour = ramp(m.along, [0.0, 0.15, 0.55, 0.85, 1.0], [(48, 52, 64), (70, 74, 82), (112, 108, 78), (138, 126, 66), (96, 92, 66)])
    colour = mix(colour, (62, 64, 74), 0.80 * step(0.22, 0.04, m.position))
    colour *= (1 + 0.16 * streaks(m, 12, 43) * step(0.05, 0.2, m.position))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Blue-black along the leading edge, with a tint of yellow towards the rear one."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(34, 41, 56), (50, 58, 74), (76, 82, 86), (124, 118, 80)])
    colour *= (1 + 0.14 * streaks(m, 9, 44))[..., None]
    return mix(colour, (36, 42, 56), 0.45 * step(0.72, 1.0, m.position)), cut(m)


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
    for name, plain, size in (("mouth", (122, 98, 104), (PATCH, PATCH)), ("gills", (58, 60, 74), (PATCH, PATCH)), ("keel", (84, 88, 104), (44, 7))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    for name in ("finlet_up", "finlet_down"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        behind = paintkit.segment_distance(p, q, FINLET[1], FINLET[2])[0]
        finlet = mix(np.array([255.0, 218, 34]) * np.ones((HEIGHT, WIDTH, 3)), (66, 56, 28), step(1.0, 0.6, behind / TEXEL))
        colour[mask] = finlet[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_sickle, "anal": paint_sickle, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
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


def wings(out, dihedral=0.0, twist=0.0):
    """The pectoral fins spread like the wings of an aircraft: `out` degrees from the body, the leading edge in front."""
    out, dihedral, twist = np.radians((out, dihedral, twist))
    along = np.array([np.sin(out) * np.cos(dihedral), np.sin(out) * np.sin(dihedral), np.cos(out)])
    return axes(along, [np.cos(out), np.tan(twist) + 0.18, -np.sin(out)])


PRESSED = axes([0.015, -0.02, 1.0], [0.16, 1, 0])


def fold_dorsal(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # It never hovers: it must swim to breathe and sinks when it stops. At its slowest it glides on
    # its spread pectoral fins, with gentle beats of the tail.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.25, 0), ("rear", 0.8, 40), ("tail", 4.0, 90), ("caudal_fin", 6.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(56 + 2.5 * animkit.sine(phase, 1, l), -3 + 3 * animkit.sine(phase, 1, l + 80), 3 * animkit.sine(phase, 1, l)), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 1.5 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-5 + 4 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.10 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, two beats a second. The front three quarters stay stiff; the stalk and the crescent do the work.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.6, 40), ("tail", 8.5, 90), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, wings(42, -4), sign))
        swim.hold(f"pelvic_{side}", "rotation", (9, sign * 5, 0))
    fold_dorsal(swim, 30, 0.6)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -1.0, 0), ("rear", 3.2, 40), ("tail", 13.0, 90), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, 0))
    fold_dorsal(dart, 44, 1.2)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The trunk is stiff even here. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 7.9 * UNIT - AXIS + 0.45 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_dorsal(flop, 30, 0.6)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (27, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
