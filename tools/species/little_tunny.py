"""Little tunny (Euthynnus alletteratus): model, texture and animations.

    python tools/species/little_tunny.py            writes the three asset files
    python tools/species/little_tunny.py --layout   writes a texture that shows the layout instead

A fish of 75 cm total length at real size: 16 units to the block, so 12 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs from the snout through the stalk of the tail. They are
taken from photographs from the side: the body is 23 % deep under the first dorsal fin, whose front
spine is 11.5 % long, the gill cover ends at 24 %, the second dorsal fin begins at 55 %, the anal fin at
60 %, and the tail spans 26 %. The pectoral fin sits high, a third of the way up from the axis.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "little_tunny"
WIDTH, HEIGHT = 256, 256
LENGTH = 12.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 30            # texels per unit: a texel is 2.1 mm of fish
EYE_DENSITY = 48
AXIS = 1.50             # height of the axis: the belly lies at 0.24, the tips of anal and pelvic fins at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 0.55, -0.60, 0.45, -0.05),
    (2.6, 2.60, -2.35, 1.75, -1.15),
    (6.0, 4.85, -4.35, 3.35, -2.55),
    (12.0, 7.75, -6.55, 5.25, -1.60),
    (18.0, 10.00, -8.15, 6.65, -1.20),
    (24.0, 11.65, -9.30, 7.70, -1.20),
    (32.0, 12.80, -10.25, 8.40, -1.70),
    (40.0, 12.85, -10.45, 8.55, -1.90),
    (48.0, 12.25, -10.15, 8.20, -1.80),
    (56.0, 10.80, -9.00, 7.20, -1.40),
    (64.0, 8.45, -6.90, 5.50, -0.90),
    (72.0, 5.35, -4.35, 3.55, -0.40),
    (76.0, 3.85, -3.20, 2.65, -0.20),
    (82.0, 2.05, -1.75, 1.50, 0.00),
    (88.5, 1.00, -1.00, 0.80, 0.00),
    (92.0, 0.95, -0.95, 0.65, 0.00),
])
MOUTH_CORNER = 6.0
JOINTS = (56.0, 76.0, 88.5)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. With two quarters of an ellipse the section is as round as the
# number of points allows. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER_BODY = (0, 20, 39, 57, 74, 90)
UPPER_HEAD = (0, 12, 23, 34, 73, 90)
LOWER = (90, 66, 44, 22, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0, 0.30, 0.45, 0.50, 0.50, 0.38, 0.14, 0])   # how far the gill cover stands out
GILL = (18.6, 18.6, 18.9, 20.4, 22.9, 23.9, 23.7, 21.8, 18.4, 16.2)          # its edge, point by point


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
    fork[:, 2] += (0.6, 0.8, 1.3, 1.9, 2.5, 2.8, 2.4, 1.6, 0.9, 0.6)
    after = section(np.array(GILL) * 0.18 + 32.0 * 0.82)
    return [place(ring) for ring in (
        snout(0.0), snout(2.6), section(MOUTH_CORNER), section(12.0), gill, shoulder, after,
        section(40.0), section(48.0), section(JOINTS[0]), section(64.0), section(JOINTS[1]), section(82.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 9, 11, 13
EYE = dict(d=7.9, v=2.15, radius=1.65 * UNIT)
SOCKET = 1.20    # the foot of the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The skin is cut at the joint behind the body, a
# ring that the simple version keeps too, and its hind part lies below: so more texels fit on the picture.
LAYOUT = {"skin": (2, 2), "skin_rear": (2, 130), "caudal": (208, 2), "dorsal_2": (208, 58), "anal": (208, 92), "dorsal_1": (142, 130), "pectoral": (142, 186), "pelvic": (200, 186),
          "jaw": (142, 208), "eye": (178, 208), "finlet_up": (210, 208), "finlet_down": (224, 208), "keel": (210, 222), "wall": (178, 242), "mouth": (210, 234), "gills": (220, 234)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (29.0, 54.0)
DORSAL_2 = (55.0, 60.5)
ANAL = (60.3, 65.6)
# Eight finlets behind the second dorsal fin and seven behind the anal fin, closer to each other and
# smaller towards the tail. None stands across a joint.
FINLETS_UP = (62.6, 66.3, 69.8, 73.1, 76.2, 79.1, 81.8, 84.2)
FINLETS_DOWN = (67.0, 70.2, 73.2, 76.2, 79.1, 81.8, 84.2)
FINLET = np.array([(0.0, -0.35), (2.2, -0.45), (2.6, 1.40)])   # along the back, up from it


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
    # A high point in front; the edge falls steeply in a hollow curve, and low spines run on to the second fin.
    bases = np.concatenate([[29.0, 30.2, 31.5, 32.9, 34.4], np.linspace(36.2, DORSAL_1[1], 10)])
    lengths = np.array([11.8, 10.9, 9.0, 7.0, 5.3, 4.0, 3.1, 2.5, 2.1, 1.8, 1.55, 1.35, 1.15, 1.0, 0.8])
    angles = np.radians(np.interp(np.arange(15), [0, 3, 6, 14], [27, 27, 40, 60]))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(bases, lengths, angles)]
    dorsal_2 = blade([(54.4, 10.7), (57.2, 13.0), (59.4, 14.3), (62.0, 15.0)], [(61.2, 8.7), (60.0, 11.0), (60.3, 13.0), (62.2, 14.7)], 9, [0, 3, 6, 8])
    anal = blade([(59.6, -7.7), (62.0, -9.9), (64.2, -11.4), (66.8, -12.4)], [(66.3, -5.6), (64.9, -8.1), (65.1, -10.2), (67.0, -12.1)], 9, [0, 3, 6, 8])
    # One lobe of the crescent of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(88.7, -0.25), (90.6, 2.9), (93.2, 6.8), (96.2, 10.3), (99.7, 13.0)], [(94.6, -0.25), (94.9, 2.8), (96.0, 6.2), (97.8, 9.6), (100.0, 12.75)], 17, [0, 4, 8, 12, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.2, 0.80), (2.0, 1.25), (6.0, 1.10), (10.0, 0.30), (13.0, -0.90)], [(-1.2, -0.80), (1.4, -1.95), (4.6, -2.25), (8.6, -1.75), (12.8, -1.20)], 13, [0, 3, 7, 12])
    pelvic = blade([(-0.7, 1.0), (3.6, 1.10), (8.0, 0.35)], [(-0.7, -0.9), (2.6, -1.55), (7.4, -0.65)], 9, [0, 4, 8])
    return {"dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 14], pad=0.045, embed=0.10), "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.95, 3.6, 25.4)
PECTORAL = axes([0.24, -0.10, 0.97], [-0.24, 1, 0])
PELVIC_ORIGIN = at(1.8, -9.65, 28.8)
PELVIC = axes([0.16, -0.20, 0.95], [0.62, -0.78, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 38))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 5.8))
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
            if i < CORNER_RING - 1:
                mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
            else:                            # its edge is silver: the open jaw bares it at the throat
                x, y = LAYOUT["wall"]
                mesh.add(points, [(x + 1 + 20 * (p[2] - loft.rings[i][0, 2]) / np.ptp([q[2] for q in points]), y + 1.5 + 3 * (j > 1)) for j, p in enumerate(points)], outward=(0, -1, -0.3), island="wall")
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
        sleeve = Loft([(ring - centre) * (0.935, 0.96, 1) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.35):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.012, 0.022, 0.028, 0.030], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.92, tongue=0.05), jaw_ring(2.6), jaw_ring(MOUTH_CORNER, 1.025) - cover, jaw_ring(7.6, 1.0) - 0.2 * cover], DENSITY, anchor=1)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "finlet_up", "finlet_down"), without=("jaw",), tolerance=0.0098)
    divide_skin(model, loft.flat[FIRST_REAR][0][0] + corner[0])
    return model, parts


def divide_skin(model, line):
    """Moves the skin behind the joint, right of `line` on the texture, to its place below the rest."""
    every = [face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces if face.island == "skin"]
    rear = {id(face): face for face in every if np.mean([u for u, _ in face.uvs]) > line}.values()
    move = np.array(LAYOUT["skin_rear"]) - (line, min(v for face in rear for _, v in face.uvs))
    for face in rear:
        face.uvs = [tuple(np.add(uv, move)) for uv in face.uvs]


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
    """The keel on each side of the stalk of the tail: a sharp ridge that makes it much wider than high."""
    x, y = LAYOUT["keel"]
    for side in (1, -1):
        front, ridge, back = at(1.42 * side, 0, 82.6), at(1.95 * side, 0, 87.0), at(0.75 * side, 0, 90.0)
        for up in (1, -1):
            root = at(0.75 * side, 0.85 * up, 87.0)
            for corners in ((front, ridge, root), (ridge, back, root)):
                uvs = [(x + 1 + (p[2] - front[2]) * DENSITY * 0.9, y + 1 + 4 * (p is root)) for p in corners]
                tail.add(corners, uvs, outward=(0.2 * side, up, 0), island="keel", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek and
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

    foot, dome = circle(SOCKET, -0.055), circle(0.88, 0.060)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.06, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.28 of these.

TEXEL = 1 / (DENSITY * UNIT)
# The mark of the species: a pale patch without scales on the hind half of the back, with broken, wavy
# dark lines. Its upper and lower edge, as the way from the middle of the back round the girth.
PATCH_AT = (33.0, 35.0, 38.0, 45.0, 52.0, 58.0, 64.0, 70.0, 76.0, 82.0, 88.0)
PATCH_HIGH = (5.5, 4.6, 3.8, 3.3, 3.0, 2.7, 2.2, 1.6, 1.05, 0.6, 0.4)
PATCH_LOW = (5.6, 7.0, 7.9, 8.6, 8.6, 8.2, 7.2, 5.4, 3.7, 2.3, 1.3)
# The lines themselves: (d, share of the patch from its upper to its lower edge). In front they are short
# bars that climb towards the tail, some joined at the foot; behind they lie down into rows.
LINES = (
    ((33.8, 0.50), (34.7, 0.22)),
    ((34.9, 0.92), (35.5, 0.60), (36.6, 0.42), (37.0, 0.08)),
    ((37.2, 0.74), (38.4, 0.70), (39.0, 0.36), (40.2, 0.04)),
    ((39.9, 0.76), (41.2, 0.60), (41.6, 0.34)),
    ((41.6, 0.34), (43.0, 0.26), (43.7, 0.02)),
    ((42.6, 0.74), (44.0, 0.70), (44.9, 0.40), (45.2, 0.08), (47.0, 0.04)),
    ((46.0, 0.72), (47.4, 0.62), (48.0, 0.32), (50.2, 0.14), (52.4, 0.16)),
    ((47.4, 0.62), (49.4, 0.70), (50.6, 0.54)),
    ((37.2, 1.02), (39.6, 0.95), (42.4, 1.02), (45.4, 0.98), (47.6, 1.04)),
    ((49.4, 1.00), (51.2, 0.90), (52.2, 0.60), (53.6, 0.42), (56.2, 0.40)),
    ((53.8, 0.06), (55.8, 0.12), (57.4, 0.30), (59.6, 0.26)),
    ((52.6, 1.04), (54.6, 0.94), (55.6, 0.70), (58.4, 0.60), (60.4, 0.66)),
    ((57.4, 0.98), (59.6, 0.90), (62.6, 1.00), (64.6, 0.95)),
    ((58.6, 0.02), (61.2, 0.06), (63.0, 0.28), (66.0, 0.30)),
    ((62.4, 0.66), (64.0, 0.60), (65.6, 0.68), (68.4, 0.62)),
    ((64.2, 0.02), (67.0, 0.04), (69.6, 0.00)),
    ((66.6, 0.96), (69.4, 0.92), (72.4, 1.00)),
    ((67.4, 0.32), (69.6, 0.34), (71.0, 0.56), (74.0, 0.54)),
    ((71.6, 0.08), (74.4, 0.12), (77.4, 0.06)),
    ((74.2, 0.98), (77.0, 0.94), (80.4, 1.00)),
    ((76.0, 0.52), (78.6, 0.50), (82.0, 0.54)),
)
# The dark spots between the pectoral and the pelvic fin: place and radius.
SPOTS = ((29.6, -5.6, 0.52), (32.9, -3.6, 0.72), (34.2, -6.3, 0.58), (37.4, -1.9, 0.62), (38.9, -4.5, 0.68), (42.3, -2.7, 0.46))


def at_ring(ring):
    """By the ring coordinate: half the girth of the body in per cent."""
    half = [np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])).sum() / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(half)), half)


def edge_high(d):
    return np.interp(d, PATCH_AT, PATCH_HIGH)


def edge_low(d):
    return np.interp(d, PATCH_AT, PATCH_LOW)


def paint_back(d, s, reach):
    """Steel blue, blue-green towards the flank. `reach` is 0 in the middle of the back and 1 where the colour ends."""
    back = ramp(reach, [0.0, 0.35, 0.7, 1.0], [(30, 48, 70), (34, 62, 86), (42, 88, 108), (70, 126, 142)])
    # a green shine here, a violet-blue one there
    back = mix(back, (40, 104, 98), 0.45 * step(0.45, 0.80, noise(d * 0.10 + 3, s * 0.25, 9)) * step(0.15, 0.6, reach))
    back = mix(back, (58, 78, 150), 0.40 * step(0.50, 0.85, noise(d * 0.11 + 8, s * 0.25, 17)) * step(0.15, 0.6, reach))
    return back * (1 + 0.10 * (noise(d * 0.5, s * 0.7, 5) - 0.5))[..., None]


def paint_skin(mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    half = at_ring(ring)
    s = t * half                                                    # way from the middle of the back, round the girth
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    glitter = paintkit.cell_random(np.floor(d * 1.6), np.floor(s * 1.6), 3)
    high, low = edge_high(d), edge_low(d)

    # The silver is painted almost white: a flank that faces east or west shows about half of it.
    colour = ramp(belly, [0.0, 0.12, 0.32, 0.50, 0.70, 0.85], [(240, 247, 255), (238, 247, 255), (236, 246, 255), (232, 244, 255), (216, 234, 246), (196, 220, 232)])
    colour = mix(colour, (238, 232, 250), 0.22 * step(0.48, 0.85, noise(d * 0.13 + 5, s * 0.25, 10)) * step(0.80, 0.55, belly))
    colour = mix(colour, (212, 246, 244), 0.32 * step(0.48, 0.85, noise(d * 0.12 + 9, s * 0.28, 14)) * step(0.10, 0.25, belly))

    # In front of the patch the blue of the back runs softly down to the height of the pectoral fin.
    front = step(40, 31, d + 0.9 * (s - 6))
    colour = mix(colour, ramp(s, [2, 6, 9, 12.5], [(44, 90, 112), (84, 140, 160), (148, 192, 208), (206, 228, 240)]), front * step(13.5, 9.5, s))

    # The lateral line, a dark thread with a light one below it; it bounds the patch.
    line = np.interp(d, [22, 26, 34, 42, 50, 58, 64, 70, 76, 82, 88], [6.4, 6.9, 7.3, 6.9, 5.9, 4.4, 3.2, 2.1, 1.2, 0.5, 0.0])
    seen = step(23, 28, d) * step(86, 78, d)
    colour = mix(colour, (104, 136, 156), 0.42 * seen * step(1.1, 0.4, np.abs(v - line) / TEXEL))
    colour = mix(colour, (252, 253, 255), 0.45 * seen * step(1.1, 0.4, np.abs(v - line + 1.4 * TEXEL) / TEXEL))

    # The patch: pale and faintly green in front, dusky blue-green towards the stalk.
    share = (s - high) / np.maximum(low - high, 0.1)
    ground = ramp(d, [34, 46, 58, 70, 84], [(178, 214, 222), (186, 222, 226), (158, 200, 206), (124, 170, 180), (96, 138, 154)])
    ground = mix(ground, ground * 0.80, step(0.45, 0.0, share))
    inside = step(33.0, 34.0, d) * step(-0.4, 0.5, (low - s) / TEXEL)
    colour = mix(colour, ground, inside * step(1.25, 0.75, share))
    # the dark back above it
    reach = np.where(d < 33, s / 6.0, s / np.maximum(high, 0.3))
    colour = mix(colour, paint_back(d, s, np.clip(reach, 0, 1)), np.where(d < 33, step(7.5, 4.0, s), step(0.6, -0.6, (s - high) / TEXEL)))
    colour = mix(colour, paint_back(d, s, np.clip(s / 6.0, 0, 1)), step(35.0, 32.0, d) * step(7.5, 4.0, s))

    # The lines are drawn thick enough for two or three texels each, with soft edges, so they do not flicker.
    waver, ripple = 0.7 * (noise(d * 0.45, s * 0.6, 31) - 0.5), 0.7 * (noise(d * 0.50, s * 0.5, 32) - 0.5)
    ink = np.zeros_like(d)
    for points in LINES:
        ds, us = np.array(points).T
        way = np.linspace(0, len(ds) - 1, 4 * len(ds))
        ds, us = np.interp(way, np.arange(len(ds)), ds), np.interp(way, np.arange(len(us)), us)
        path = list(zip(ds, edge_high(ds) + us * (edge_low(ds) - edge_high(ds))))
        away, along_line = paintkit.polyline_distance(d + waver, s + ripple, path)
        size = (0.39 - 0.10 * step(54, 74, d)) * (0.66 + 0.30 * np.sin(np.pi * along_line) + 0.30 * noise(d * 0.6, s * 0.6, 33))
        ink = np.maximum(ink, np.clip((size - away) / TEXEL + 0.55, 0, 1))
    colour = mix(colour, ramp(d, [40, 60, 84], [(18, 30, 44), (22, 38, 54), (38, 56, 76)]), (0.92 - 0.22 * step(56, 76, d)) * ink * step(86, 78, d))

    # The spots, each soft-edged and a little out of round.
    for where, high_at, radius in SPOTS:
        off = np.hypot((d - where) / 1.12, v - high_at)
        colour = mix(colour, (52, 64, 88), 0.82 * step(radius + 0.25, radius - 0.20, off) * (t > 0.4))

    colour *= (1 + 0.025 * (glitter - 0.5) + 0.04 * (noise(d * 0.7, s * 0.9, 1) - 0.5))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.95, 0.985, 1.0, 1.02, 1.02, 0.97])[..., None]
    # shadow behind the gill cover, and the dark skin at the root of the pectoral fin
    colour *= (1 - 0.32 * step(GILL_RING + 1.12, GILL_RING + 1.0, ring) * (t > 0.2) * (k < 8.3))[..., None]
    root = np.hypot((d - 25.6) / 1.6, (v - 3.5) / 1.7)
    colour = mix(colour, (70, 88, 110), 0.65 * step(1.2, 0.3, root) * (ring > GILL_RING + 1))
    # the stalk of the tail is dusky, and dark on the root of the fin
    colour = mix(colour, (52, 62, 82), 0.85 * step(81, 88.5, d + 1.6 * step(-1, 1, v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, s, k, ring, t, glitter), colour)


def paint_head(d, v, s, k, ring, t, glitter):
    """A blue-green crown over bright silver cheeks and gill covers."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    head = ramp(v, [-9, -5, -1, 3, 7], [(240, 247, 255), (238, 246, 255), (234, 244, 254), (220, 234, 245), (184, 210, 224)])
    head = mix(head, (238, 230, 250), 0.22 * step(0.50, 0.80, noise(d * 0.24, v * 0.35 + 5, 6)) * step(9, 12, d) * sides)
    head = mix(head, (206, 240, 232), 0.34 * step(0.50, 0.80, noise(d * 0.26 + 4, v * 0.33, 8)) * step(9, 12, d) * sides)
    crown = np.interp(d, [0, 3, 6, 8, 12, 16, 20, 24], [0.5, 1.8, 3.4, 4.3, 5.2, 6.2, 7.2, 7.9])   # lower edge of the dark crown
    rise = v - crown + 0.6 * (noise(d * 0.5, v * 0.6, 12) - 0.5)
    reach = np.clip(s / 6.0, 0, 1)
    head = mix(head, (112, 160, 178), 0.75 * step(-1.9, -0.3, rise))
    head = mix(head, paint_back(d, s, reach), step(-0.5, 0.7, rise))

    # Edge of the preopercle, a wide rounded flap behind the eye, and the seam under the gill cover.
    crease, _ = paintkit.polyline_distance(d, v, [(14.9, 3.0), (16.5, 1.2), (17.2, -1.2), (16.8, -3.6), (15.2, -5.0), (13.0, -5.5)])
    head *= (1 - 0.10 * sides * step(1.5, 0.2, crease) * (d < 17.0))[..., None]
    head = mix(head, (124, 140, 162), 0.34 * sides * step(1.15, 0.45, crease / TEXEL) * step(3.0, 1.0, v))
    seam, _ = paintkit.polyline_distance(d, v, [(17.4, -4.4), (19.6, -5.7), (21.8, -6.6)])
    head = mix(head, (146, 156, 174), 0.22 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line, and the dark notch at its upper corner
    side = (t > 0.24) & (k < 8.5)
    head = mix(head, (250, 252, 255), 0.65 * (ring > GILL_RING - 0.07) * side)
    head = mix(head, (124, 138, 160), 0.26 * (np.abs(ring - GILL_RING + 0.105) < 0.030) * side)
    head = mix(head, (24, 36, 52), 0.85 * step(1.2, 0.75, np.hypot((d - 20.0) / 1.25, (v - 6.4 - 0.25 * (d - 20)) / 0.62)))

    # the snout is steel grey before the eye
    head = mix(head, (134, 156, 172), 0.55 * step(7.5, 4.0, d) * step(-1.6, 0.4, v) * step(0.3, -0.5, rise))
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (158, 174, 190), 0.55 * step(1.75, 1.25, lid) * step(0.6, -0.4, rise))

    # The upper jaw: a pale bone along the mouth, ending in a rounded plate below the eye, with a dark line above.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    plate, _ = paintkit.segment_distance(d, v, (0.0, 0.25), (MOUTH_CORNER + 0.7, -2.65))
    wide = np.interp(d, [0, 3, 6.5], [0.30, 0.48, 0.80])
    head = mix(head, (76, 92, 114), 0.70 * step(wide + 0.44, wide + 0.18, plate) * (d > 0.8) * (v > cleft + 0.2))
    head = mix(head, (200, 211, 223), 0.88 * step(wide + 0.08, wide - 0.10, plate))
    head = mix(head, (40, 46, 60), 0.92 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * (v < cleft + 0.26))
    head = mix(head, (44, 58, 78), 0.65 * step(1.8, 0.5, d) * (v > cleft + 0.2))                  # dusky tip of the snout
    head = mix(head, (28, 40, 56), 0.65 * (np.abs(d - 4.7) < 0.15) * (np.abs(v - 1.75) < 0.30))   # nostril
    return head * (1 + 0.03 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 5.0], [(166, 180, 196), (206, 217, 229), (228, 238, 248), (236, 245, 254), (240, 247, 255)])
    colour = mix(colour, (112, 126, 148), 0.45 * (np.abs(k - 1.66) < 0.15) * step(1.2, 2.4, d))    # fold under the lower lip
    colour = mix(colour, (62, 74, 94), 0.70 * step(2.0, 0.4, d) * (k < 3.4))                         # dusky tip of the chin
    return mix(colour, (48, 55, 70), 0.40 * (k < 1.2))


def paint_eye(attrs):
    """A large black pupil in a ring of bright silver, dark round the outside, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(230, 236, 234), (206, 217, 218), (140, 160, 168)])
    colour = np.where((radius <= 0.59)[..., None], (8, 10, 16), colour)
    colour = np.where((radius > 0.90)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(92, 104, 120), (68, 80, 98), (40, 52, 70), (28, 40, 58)]), colour)
    colour = np.where((radius > 1.09)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(196, 206, 216), (172, 184, 198), (116, 136, 154), (44, 66, 88)]), colour)
    return np.where((np.maximum(np.abs(a + 0.050), np.abs(b - 0.055)) < 0.021)[..., None], (240, 244, 248), colour)


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    lane = np.floor(m.along * number)
    return paintkit.cell_random(lane, 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(m):
    """Pale spines with dark front edges, joined by a dusky membrane that is notched between them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(104, 118, 138), (126, 140, 158), (96, 108, 126)])
    colour = mix(colour, (48, 58, 76), 0.75 * step(0.90, 0.35, m.ray / (TEXEL * UNIT)))
    colour = mix(colour, (30, 38, 54), 0.70 * step(0.07, 0.02, m.position))
    dip = np.interp(m.position, [0, 0.1, 0.4, 1], [0.06, 0.10, 0.22, 0.30]) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


def paint_dorsal_2(m):
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(60, 74, 92), (86, 100, 118), (112, 124, 140), (130, 140, 154)])
    return colour * (1 + 0.14 * streaks(m, 6, 41))[..., None], cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(150, 160, 176), (190, 197, 208), (206, 208, 216), (190, 192, 202)])
    colour = mix(colour, (124, 132, 148), 0.50 * step(0.6, 1.0, m.position))
    return colour * (1 + 0.10 * streaks(m, 6, 45))[..., None], cut(m)


def paint_pelvic(m):
    """White in front and at the tip, dark grey behind."""
    colour = ramp(m.along, [0.0, 0.22, 0.45, 1.0], [(226, 231, 238), (206, 213, 222), (122, 132, 150), (96, 106, 124)])
    return colour * (1 + 0.12 * streaks(m, 5, 42))[..., None], cut(m)


def paint_caudal(m):
    """Dark grey and stiff, with a dull sheen between fine rays that run out into the tips."""
    colour = ramp(m.along, [0.0, 0.15, 0.5, 0.8, 1.0], [(46, 56, 72), (68, 80, 98), (108, 120, 138), (92, 104, 122), (60, 70, 88)])
    colour = mix(colour, (52, 60, 76), 0.85 * step(0.22, 0.04, m.position))
    colour *= (1 + 0.18 * streaks(m, 8, 43) * step(0.05, 0.2, m.position))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Dark grey, darkest along the leading edge, with a pale hem behind."""
    colour = ramp(m.along, [0.0, 0.18, 0.6, 1.0], [(46, 58, 76), (78, 92, 112), (118, 132, 150), (156, 168, 184)])
    return colour * (1 + 0.16 * streaks(m, 7, 44))[..., None], cut(m)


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
    for name, plain, size in (("mouth", (118, 82, 90), (PATCH, PATCH)), ("gills", (58, 60, 76), (PATCH, PATCH)), ("keel", (66, 84, 104), (28, 7))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    x, y = LAYOUT["wall"]
    colour[y:y + PATCH, x:x + 23], alpha[y:y + PATCH, x:x + 23] = (118, 82, 90), True
    colour[y:y + PATCH, x + 16:x + 23] = (218, 228, 238)
    for name, plain, hem in (("finlet_up", (52, 66, 84), (32, 42, 56)), ("finlet_down", (150, 160, 176), (96, 106, 124))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        behind = paintkit.segment_distance(attrs[..., 0], attrs[..., 1], FINLET[1], FINLET[2])[0]
        colour[mask] = mix(np.ones((HEIGHT, WIDTH, 3)) * plain, hem, step(1.6, 0.6, behind / TEXEL))[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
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


PRESSED = axes([0.17, -0.12, 1.0], [-0.20, 1, 0])


def fold_dorsal(clip, height):
    """Lowers the first dorsal fin into the groove of the back, to a share of its full height, which may change
    with the phase. A slight turn keeps its foot on the back, which falls away behind."""
    slope = np.degrees(np.arctan((top(DORSAL_1[0]) - top(DORSAL_1[1])) / (DORSAL_1[1] - DORSAL_1[0])))
    clip.track("dorsal_fin_1", "scale", lambda phase: (1, height(phase), 1))
    clip.rotate("dorsal_fin_1", lambda phase: (-slope * (1 - height(phase)), 0, 0))


def animations():
    clips = {}

    # It never hovers: it must swim to breathe and sinks when it stops. At its slowest it glides on
    # its spread pectoral fins, with gentle beats of the tail and the first dorsal fin half raised.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.25, 0), ("rear", 0.8, 40), ("tail", 4.0, 90), ("caudal_fin", 6.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(56 + 2.5 * animkit.sine(phase, 1, l), -3 + 3 * animkit.sine(phase, 1, l + 80), 3 * animkit.sine(phase, 1, l)), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 1.5 * animkit.sine(phase, 1), 0, 0))
    fold_dorsal(idle, lambda phase: 0.62 + 0.07 * animkit.sine(phase, 1, 60))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.4 lengths a second, two beats a second. The front three quarters stay stiff; the stalk and the crescent do the work.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.6, 40), ("tail", 8.5, 90), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, wings(42, -4), sign))
        swim.hold(f"pelvic_{side}", "rotation", (9, sign * 5, 0))
    fold_dorsal(swim, lambda phase: 0.05)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -1.0, 0), ("rear", 3.2, 40), ("tail", 13.0, 90), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, 0))
    fold_dorsal(dart, lambda phase: 0.04)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The trunk is stiff even here. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 8.5 * UNIT - AXIS + 0.28 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_dorsal(flop, lambda phase: 0.05)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
