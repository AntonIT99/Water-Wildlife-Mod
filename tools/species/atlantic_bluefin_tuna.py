"""Atlantic bluefin tuna (Thunnus thynnus): model, texture and animations.

    python tools/species/atlantic_bluefin_tuna.py            writes the three asset files
    python tools/species/atlantic_bluefin_tuna.py --layout   writes a texture that shows the layout instead

An adult of 200 cm total length at real size: 16 units to the block, so 32 units from the snout to
the line through the tips of the tail. All measures below are per cent of that length: `d` behind the
tip of the snout, `v` above the axis, which runs through the stalk of the tail. They are taken from
photographs exactly from the side, of a living giant and of fish on a quay: the body is a quarter of the
length deep and more than three quarters of that wide, deepest under the first dorsal fin; the head
takes 29 %. The pectoral fin is short, 17 %, and ends well before the second dorsal fin, which begins at
52 %; that fin and the anal fin are hardly higher than the first dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_bluefin_tuna"
WIDTH, HEIGHT = 512, 512
LENGTH = 32.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 22            # texels per unit: a texel is 2.8 mm of fish
EYE_DENSITY = 36
AXIS = 5.18             # height of the axis: the tail, the lowest part, ends at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 0.95, -0.75, 0.75, 0.10),
    (2.4, 2.90, -2.55, 2.20, -0.60),
    (5.6, 5.10, -4.75, 3.75, -1.85),
    (9.0, 7.15, -6.70, 5.10, -3.55),
    (15.5, 9.90, -9.25, 7.20, -2.35),
    (21.5, 11.65, -10.80, 8.60, -1.30),
    (28.0, 12.80, -11.75, 9.50, -0.60),
    (34.0, 13.30, -12.15, 9.85, -0.20),
    (40.0, 13.30, -11.95, 9.75, 0.00),
    (46.0, 12.75, -11.00, 9.15, 0.10),
    (51.0, 11.95, -9.75, 8.35, 0.20),
    (58.0, 10.05, -7.60, 6.80, 0.20),
    (65.0, 7.65, -5.55, 5.05, 0.15),
    (73.0, 4.75, -3.30, 3.10, 0.10),
    (80.0, 2.45, -1.75, 1.65, 0.00),
    (86.0, 1.15, -1.10, 0.90, 0.00),
    (89.5, 1.15, -1.10, 0.75, 0.00),
])
MOUTH_CORNER = 9.0
JOINTS = (51.0, 73.0, 86.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. With two quarters of an ellipse the section is as round as the
# number of points allows. On the head the points 4 and 5 frame the flat that carries the eye.
UPPER_BODY = (0, 16, 32, 47, 62, 76, 90)
UPPER_HEAD = (0, 16, 30, 43, 56, 82, 90)
LOWER = (90, 71, 53, 35, 17, 0)
WIDEST = 6
POINTS = 12
STEP = np.array([0, 0, 0, 0.05, 0.25, 0.38, 0.42, 0.42, 0.40, 0.28, 0.10, 0])   # how far the gill cover stands out
GILL = (24.6, 24.6, 24.7, 25.0, 26.0, 27.6, 28.8, 29.0, 28.0, 25.8, 22.4, 20.0)     # its edge, point by point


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
            head = min(step(2.0, 7.0, d), step(26.0, 16.0, d))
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
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.8, 0.12), (0.6, 0.20), (0.4, 0.26), (0.2, 0.30), (0, 0.30))]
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
    fork[:, 2] += (0.7, 0.8, 1.2, 1.7, 2.3, 2.8, 3.0, 2.6, 1.9, 1.2, 0.8, 0.7)
    before = section(np.array(GILL) * 0.5 + 15.5 * 0.5)
    after = section(np.array(GILL) * 0.18 + 34.0 * 0.82)
    return [place(ring) for ring in (
        snout(0.0), snout(2.4), snout(5.6), section(MOUTH_CORNER), section(15.5), before, gill, shoulder, after,
        section(40.0), section(46.0), section(JOINTS[0]), section(JOINTS[0]), section(58.0), section(65.0), section(JOINTS[1]), section(80.0), section(JOINTS[2]), fork)]


# The ring at the first joint stands twice in the list, because the skin is cut there into two pieces that
# lie below each other on the texture: so a texel can be a quarter smaller.
CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 12, 15, 17


def unrolled():
    """The skin, its hind piece moved to its own place on the texture; and the corner of the whole."""
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    front, hind = np.concatenate(loft.flat[:FIRST_REAR]).min(axis=0), np.concatenate(loft.flat[FIRST_REAR:]).min(axis=0)
    corner = np.array(LAYOUT["skin"]) - front
    for flat in loft.flat[FIRST_REAR:]:
        flat += np.array(LAYOUT["skin_hind"]) - hind - corner
    return loft, corner


EYE = dict(d=11.8, v=0.35, radius=1.28 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "skin_hind": (2, 266), "caudal": (374, 4), "jaw": (374, 124), "pectoral": (290, 392), "dorsal_1": (290, 270), "dorsal_2": (290, 326), "anal": (398, 326), "pelvic": (434, 392),
          "eye": (374, 224), "finlet_up": (420, 224), "finlet_down": (446, 224), "keel": (420, 246), "mouth": (472, 224), "gills": (484, 224)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (27.5, 50.0)
DORSAL_2 = (52.2, 57.8)
ANAL = (55.6, 61.2)
# Nine finlets behind the second dorsal fin and eight behind the anal fin, closer to each other and
# smaller towards the tail. None stands across a joint.
FINLETS_UP = (59.4, 62.4, 65.4, 68.3, 70.9, 73.8, 76.5, 79.0, 81.3)
FINLETS_DOWN = (62.8, 65.5, 68.2, 70.8, 73.7, 76.3, 78.9, 81.2)
FINLET = np.array([(0.0, -0.30), (1.75, -0.40), (2.15, 1.25)])   # along the back, up from it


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
    # Stout spines, the second the longest. The edge falls steeply at first, then in a hollow curve almost to the second fin.
    bases = np.linspace(*DORSAL_1, 14)
    lengths = np.array([6.5, 7.4, 6.7, 5.6, 4.6, 3.8, 3.15, 2.65, 2.3, 2.05, 1.75, 1.5, 1.25, 1.0])
    angles = np.radians(np.interp(np.arange(14), [0, 1, 13], [34, 37, 60]))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(bases, lengths, angles)]
    # Short, broad sickles, which never grow into the long ones of a yellowfin.
    dorsal_2 = blade([(51.0, 11.2), (55.2, 14.9), (58.8, 17.0), (62.8, 18.1)], [(58.4, 9.0), (58.0, 11.9), (59.6, 15.2), (63.0, 17.8)], 13, [0, 3, 6, 9, 12])
    anal = blade([(54.5, -7.8), (58.2, -11.4), (61.6, -13.5), (65.4, -14.7)], [(61.8, -5.8), (61.3, -8.5), (62.6, -11.9), (65.6, -14.4)], 13, [0, 3, 6, 9, 12])
    # One lobe of the crescent of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(86.2, -0.25), (88.3, 3.7), (91.4, 8.4), (95.3, 12.9), (99.7, 16.0)], [(93.2, -0.25), (93.7, 3.6), (95.3, 7.9), (97.6, 12.1), (100.0, 15.7)], 17, [0, 4, 8, 12, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.6, 0.45), (1.6, 1.25), (6.0, 1.75), (11.6, 0.95), (17.0, -1.25)], [(-1.6, -1.55), (2.0, -2.05), (6.0, -2.25), (11.4, -1.95), (16.9, -1.50)], 17, [0, 4, 8, 12, 16])
    pelvic = blade([(-0.8, 1.3), (4.0, 1.45), (8.8, 0.45)], [(-0.8, -1.2), (3.2, -1.75), (8.2, -0.75)], 9, [0, 4, 8])
    return {"dorsal_1": Fin(dorsal_1, [0, 1, 5, 12], pad=0.06, embed=0.16), "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(9.62, -0.5, 30.4)
PECTORAL = axes([0.23, -0.05, 0.97], [0.05, 1, 0])
PELVIC_ORIGIN = at(2.2, -11.3, 32.0)
PELVIC = axes([0.12, -0.24, 0.96], [0.62, -0.78, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 38))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 9.6))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1[0])), DORSAL_1[0]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2[0])), DORSAL_2[0]))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL[0])), ANAL[0]))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft, corner = unrolled()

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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 11]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * ((0.965, 0.975, 1) if index == FIRST_REAR else (0.88, 0.94, 1)) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        shift = loft.flat[index - (index == FIRST_REAR)] - sleeve.flat[1]
        for flat in sleeve.flat:         # it shows the skin that lies over it
            flat += shift
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.45):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.015, 0.030, 0.040, 0.045, 0.050], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.92, tongue=0.05), jaw_ring(2.4), jaw_ring(5.6), jaw_ring(MOUTH_CORNER, 1.02) - cover, jaw_ring(10.8, 1.0) - 0.2 * cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 2, 0) + chin_corner for j in corners], outward=(0, 0, -1),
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "finlet_up", "finlet_down"), without=("jaw",), tolerance=0.0095)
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
        front, ridge, back = at(1.50 * side, 0, 79.4), at(2.45 * side, 0, 84.0), at(0.70 * side, 0, 87.2)
        for up in (1, -1):
            root = at(0.70 * side, 0.85 * up, 84.0)
            for corners in ((front, ridge, root), (ridge, back, root)):
                uvs = [(x + 1 + (p[2] - front[2]) * DENSITY * 0.9, y + 1 + 4 * (p is root)) for p in corners]
                tail.add(corners, uvs, outward=(0.2 * side, up, 0), island="keel", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CORNER_RING, 4), (CHEEK_RING, 4), (CHEEK_RING, 5), (CORNER_RING, 5))]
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

    foot, rim, dome = circle(SOCKET, -0.07), circle(EYE_RIM, 0.045), circle(0.66, 0.085)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.12)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.19 of these.

TEXEL = 1 / (DENSITY * UNIT)


def back_edge(d):
    """Height of the lower edge of the dark back: low over the head, highest over the pectoral fin."""
    return np.interp(d, [0, 3, 8, 11.5, 15, 20, 24, 28, 33, 40, 47, 53, 60, 68, 76, 82, 86], [0.4, 1.0, 1.9, 2.5, 2.9, 3.6, 4.7, 5.7, 6.3, 6.4, 5.9, 5.1, 4.3, 3.2, 1.7, 0.7, -0.2])


def girth_at(ring):
    """Half the girth of the body in per cent, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def dotted_bars(d, v, below):
    """How bright the pattern of the lower flank is, 0..1: steep pale lines, by turns broken and dissolved
    into a row of dots. It stands out in a young fish and is only a hint in one of this size."""
    period = 2.5
    down = np.clip(3 - v, 0, 16)
    place = (d - 34.0 - 0.10 * down + 0.5 * (noise(d * 0.2, v * 0.3, 31) - 0.5)) / period
    number = np.floor(place)
    off = np.abs(place - number - 0.5) * period
    dotted = number % 2 == 1
    row = (down + 1.7 * paintkit.cell_random(number, 0, 32)) / np.where(dotted, 1.25, 2.9)
    luck = paintkit.cell_random(number, np.floor(row), 33)
    gap = np.abs(row - np.floor(row) - 0.5) * 2
    drawn = np.where(dotted, gap < 0.55, gap < 0.84) * (luck > 0.12)
    line = np.clip((np.where(dotted, 0.32, 0.20) - off) / TEXEL + 0.5, 0, 1) * drawn
    return line * (number >= 0) * (number < 17)


def paint_back(d, s, below, glitter):
    """Nearly black on the ridge, dark metallic blue on the shoulder, steel blue where it meets the silver."""
    # the ridge is as dark over the snout and the tail, where there is less room between it and the silver
    room = np.maximum(top(d) - back_edge(d), 0.8)
    back = ramp(np.where(below < 0, below * np.maximum(1, 8.0 / room), below), [-9.0, -6.0, -3.0, -1.2, -0.2, 0.5], [(15, 18, 27), (19, 25, 38), (25, 35, 54), (35, 51, 76), (62, 85, 112), (118, 142, 164)])
    sheen = step(0.45, 0.85, noise(d * 0.16, s * 0.30, 7))      # long, slow reflections, as on polished metal
    back = back * (1 + 0.22 * sheen + 0.08 * (noise(d * 0.6, s * 0.8, 5) - 0.5) + 0.04 * (glitter - 0.5))[..., None]
    return back


def paint_skin(mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * girth_at(ring)
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    edge = back_edge(d) + (0.9 * (noise(d * 0.35, v * 0.5, 11) - 0.5) + 0.35 * (noise(d * 1.1, v * 1.5, 12) - 0.5)) * step(4, 12, d)
    below = edge - v
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)

    # The silver is painted almost white: a flank that faces east or west shows about half of it. It mirrors the
    # water: brightest on the belly, a deeper blue-grey along the middle of the flank, bright again below the back.
    colour = ramp(belly, [0.0, 0.14, 0.30, 0.44, 0.56, 0.68, 0.80],
                  [(248, 251, 254), (244, 249, 255), (226, 236, 249), (194, 208, 227), (186, 202, 222), (220, 232, 244), (204, 220, 235)])
    # The bright mirror over the pectoral fin.
    mirror = np.hypot((d - 41) / 12.5, (v - 3.6) / 2.6)
    colour = mix(colour, (242, 249, 253), 0.75 * step(1.15, 0.45, mirror))
    ripple = 0.5 + 0.5 * np.sin(2 * np.pi * (d + 0.55 * v + 0.8 * noise(d * 0.3, v * 0.4, 21)) / 1.15)
    colour = mix(colour, (190, 208, 226), 0.30 * step(1.0, 0.5, mirror) * step(0.55, 0.85, ripple))
    # broad reflections of blue, rose and a breath of brass, each only a tint
    colour = mix(colour, (186, 212, 244), 0.42 * step(0.45, 0.8, noise(d * 0.13, s * 0.30, 9)) * step(0.10, 0.3, belly))
    colour = mix(colour, (242, 214, 224), 0.40 * step(0.48, 0.82, noise(d * 0.12 + 5, s * 0.26, 10)) * step(0.12, 0.25, belly) * step(0.62, 0.45, belly))
    colour = mix(colour, (232, 222, 188), 0.38 * step(0.40, 0.75, noise(d * 0.15 + 9, s * 0.2, 14)) * step(3.2, 1.4, below))
    # Behind the vent the silver darkens towards the tail.
    colour = mix(colour, (156, 170, 190), 0.55 * step(48, 74, d) * step(0.10, 0.45, belly))
    fade = step(34, 42, d) * step(78, 70, d) * step(0.5, 2.2, below) * step(bot(d) + 0.8, bot(d) + 2.2, v)
    colour = mix(colour, (252, 253, 255), 0.50 * dotted_bars(d, v, below) * fade)
    line = np.interp(d, [28, 32, 37, 42, 50, 62, 75, 85], [4.4, 4.9, 3.6, 2.9, 2.6, 1.9, 0.8, 0.0])
    colour = mix(colour, (132, 148, 170), 0.40 * step(29, 31, d) * step(78, 60, d) * step(1.2, 0.5, np.abs(v - line) / TEXEL))
    colour *= (1 + 0.030 * (glitter - 0.5) + 0.05 * (noise(d * 0.5, s * 0.7, 1) - 0.5))[..., None]

    # sharp, but with a soft edge one per cent wide
    colour = mix(colour, paint_back(d, s, below, glitter), step(0.75, -0.25, below))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.10, 0.35, 0.6, 0.85, 1.0], [0.95, 0.99, 1.0, 1.0, 1.04, 0.97])[..., None]
    # shadow behind the gill cover, and the dark hollow the pectoral fin folds into
    colour *= (1 - 0.34 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.5) * (k < 10.3))[..., None]
    root = np.hypot((d - 32.0) / 3.4, (v + 0.6) / 1.9)
    colour = mix(colour, (92, 106, 126), 0.50 * step(1.1, 0.4, root) * (ring > GILL_RING + 1))
    # the stalk of the tail is dark, like the fin
    colour = mix(colour, (36, 40, 52), 0.92 * step(77.0, 85.0, d + 0.9 * step(-1.5, 1.5, v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, s, k, ring, t, edge, glitter), colour)


def paint_head(d, v, s, k, ring, t, edge, glitter):
    """The dark crown comes down to the eye; below it bright cheeks and gill covers with a dusky band behind the eye."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    head = ramp(v, [-11, -7, -3.5, -1, 2, 5], [(252, 252, 253), (246, 248, 252), (232, 238, 246), (206, 216, 228), (212, 222, 232), (208, 220, 232)])
    head = mix(head, (184, 208, 240), 0.45 * step(0.45, 0.75, noise(d * 0.22 + 2, v * 0.28, 4)) * step(9, 13, d) * sides)
    head = mix(head, (244, 214, 224), 0.42 * step(0.48, 0.80, noise(d * 0.20, v * 0.3 + 5, 6)) * step(9, 13, d) * sides)
    head = mix(head, (232, 220, 178), 0.40 * step(edge - 3.0, edge - 1.0, v) * step(12.0, 16.0, d))
    band = step(1.5, 0.5, np.abs(v + 0.9 - 0.6 * noise(d * 0.4, 0, 17)))
    head = mix(head, (126, 142, 162), 0.50 * band * step(12.5, 14.5, d))

    # Edge of the preopercle and the seam under the gill cover.
    crease, _ = paintkit.polyline_distance(d, v, [(19.2, 1.6), (20.4, -1.0), (20.6, -4.0), (19.6, -6.6), (17.2, -8.2), (13.6, -8.2)])
    head *= (1 - 0.08 * sides * step(1.6, 0.2, crease) * (d < 20.6))[..., None]
    head = mix(head, (138, 150, 170), 0.42 * sides * step(1.3, 0.5, crease / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(20.0, -6.4), (22.6, -7.6), (25.6, -8.4)])
    head = mix(head, (146, 156, 174), 0.34 * sides * step(1.2, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    lit = (v < edge - 0.3) * (k < 10.4)
    head = mix(head, (250, 252, 255), 0.60 * (ring > GILL_RING - 0.13) * lit)
    head = mix(head, (134, 148, 170), 0.40 * (np.abs(ring - GILL_RING + 0.17) < 0.04) * lit)

    # the snout is dull grey before the eye
    head = mix(head, (150, 162, 176), 0.55 * step(11.0, 7.0, d) * step(-2.0, 0.2, v))
    # the bare skin round the eye
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (176, 188, 202), 0.60 * step(2.0, 1.35, lid))
    head = mix(head, paint_back(d, s, edge - v, glitter), step(0.40, -0.10, edge - v))

    # Lips: a grey band along the upper jaw with a thin dark line above it, and the dark cleft itself.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    # The band widens to a rounded plate behind the corner.
    near, way = paintkit.polyline_distance(d, v, [(0.0, 0.35), (2.4, -0.25), (5.6, -1.45), (MOUTH_CORNER + 0.7, -3.45)])
    wide = np.interp(d, [0, 5, 9], [0.35, 0.50, 0.95])
    head = mix(head, (104, 116, 134), 0.70 * step(wide + 0.32, wide + 0.14, near) * (d > 1.0) * (v > cleft - 0.8))
    head = mix(head, (184, 194, 208), 0.85 * step(wide + 0.06, wide - 0.08, near))
    head = mix(head, (44, 48, 60), 0.88 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * (v < cleft + 0.24))
    head = mix(head, (34, 42, 58), 0.75 * step(2.2, 0.8, d) * (v > cleft + 0.16))      # dark tip of the snout
    return mix(head, (34, 40, 52), 0.60 * (np.abs(d - 7.2) < 0.15) * (np.abs(v - 1.05) < 0.22)) * (1 + 0.03 * (glitter - 0.5))[..., None]   # with the nostril


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 6.0], [(182, 192, 206), (212, 220, 231), (232, 237, 245), (244, 247, 251), (248, 251, 254)])
    colour = mix(colour, (124, 136, 154), 0.40 * (np.abs(k - 1.66) < 0.11) * step(1.6, 3.0, d))    # fold under the lower lip
    colour = mix(colour, (72, 82, 100), 0.50 * step(2.2, 0.4, d) * step(5.0, 3.0, k))                        # dusky tip of the chin
    colour = mix(colour, (84, 94, 112), 0.75 * step(0.8, 0.4, d))       # the blunt front, which catches the most light
    return mix(colour, (50, 56, 70), 0.70 * (k < 1.17))


def paint_eye(attrs):
    """Small for such a head: a large black pupil in a dark iris, a silver ring round it, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(74, 84, 102), (48, 56, 74), (30, 36, 52)])
    colour = np.where((radius <= 0.60)[..., None], (7, 9, 14), colour)
    colour = np.where((radius > 0.76)[..., None], ramp(high, [-0.9, 0.0, 0.9], [(240, 240, 232), (220, 222, 218), (156, 166, 176)]), colour)
    colour = np.where((radius > 0.93)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(112, 122, 138), (84, 94, 112), (56, 66, 84), (36, 46, 64)]), colour)
    colour = np.where((radius > 1.08)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(196, 204, 214), (170, 180, 194), (128, 142, 160), (92, 108, 130)]), colour)
    return np.where((np.maximum(np.abs(a + 0.10), np.abs(b - 0.11)) < 0.045)[..., None], (240, 244, 248), colour)


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    lane = np.floor(m.along * number)
    return paintkit.cell_random(lane, 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(m):
    """Bluish-grey membrane with a tint of yellow towards the edge, between dark spines."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(92, 104, 122), (134, 142, 142), (164, 158, 118)])
    colour = mix(colour, (58, 64, 78), 0.65 * step(1.0, 0.45, m.ray / (TEXEL * UNIT)) + 0.30 * (m.position < 0.05))
    dip = 0.13 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


def paint_dorsal_2(m):
    """Reddish brown, dark along the leading edge and at the tip."""
    colour = ramp(m.position, [0.0, 0.25, 0.65, 1.0], [(62, 60, 70), (112, 82, 74), (134, 92, 76), (98, 72, 66)])
    colour = mix(colour, (66, 54, 58), 0.65 * step(0.24, 0.04, m.along))
    return colour * (1 + 0.14 * streaks(m, 9, 41))[..., None], cut(m)


def paint_anal(m):
    """Silvery, with a dusky yellow outer half."""
    colour = ramp(m.position, [0.0, 0.25, 0.60, 1.0], [(224, 228, 232), (206, 208, 204), (188, 176, 126), (150, 134, 84)])
    colour = mix(colour, (142, 138, 122), 0.40 * step(0.18, 0.04, m.along))
    return colour * (1 + 0.12 * streaks(m, 9, 45))[..., None], cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(96, 102, 114), (132, 136, 144), (172, 174, 178)])
    return colour * (1 + 0.14 * streaks(m, 6, 42))[..., None], cut(m)


def paint_caudal(m):
    """Blue-black and stiff, a little lighter behind, with fine rays running out into the tips."""
    colour = ramp(m.along, [0.0, 0.15, 0.55, 0.88, 1.0], [(26, 30, 42), (38, 43, 56), (60, 65, 78), (76, 79, 88), (54, 57, 66)])
    colour = mix(colour, (36, 40, 52), 0.80 * step(0.24, 0.04, m.position))
    colour *= (1 + 0.18 * streaks(m, 13, 43) * step(0.05, 0.2, m.position))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Dark slate, blackish along the leading edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(32, 38, 52), (52, 60, 76), (78, 88, 104), (100, 108, 120)])
    colour *= (1 + 0.16 * streaks(m, 9, 44))[..., None]
    return mix(colour, (36, 42, 56), 0.45 * step(0.70, 1.0, m.position)), cut(m)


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
    for name, plain, size in (("mouth", (122, 98, 104), (PATCH, PATCH)), ("gills", (62, 66, 80), (PATCH, PATCH)), ("keel", (30, 33, 42), (54, 7))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    for name in ("finlet_up", "finlet_down"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        behind = paintkit.segment_distance(p, q, FINLET[1], FINLET[2])[0]
        finlet = mix(np.array([244.0, 206, 52]) * np.ones((HEIGHT, WIDTH, 3)), (34, 32, 30), step(2.0, 1.4, behind / TEXEL))
        colour[mask] = finlet[mask]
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


PRESSED = axes([0.10, -0.02, 1.0], [0, 1, 0])


def fold_dorsal(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # It never hovers: it must swim to breathe and sinks when it stops. At its slowest it glides on
    # its spread pectoral fins, with gentle beats of the tail.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", -0.25, 0), ("rear", 0.8, 40), ("tail", 4.0, 90), ("caudal_fin", 6.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(56 + 2.5 * animkit.sine(phase, 1, l), -3 + 3 * animkit.sine(phase, 1, l + 80), 3 * animkit.sine(phase, 1, l)), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 1.5 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-5 + 4 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.16 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, one beat a second, as large as it is. The front two thirds stay stiff; the stalk and the crescent do the work.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.6, 40), ("tail", 8.5, 90), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, wings(42, -4), sign))
        swim.hold(f"pelvic_{side}", "rotation", (9, sign * 5, 0))
    fold_dorsal(swim, 47, 1.6)
    clips["swim"] = swim

    # Fleeing: three beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.3333, 14)
    animkit.yaw_wave(dart, [("body", -1.0, 0), ("rear", 3.2, 40), ("tail", 13.0, 90), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, 0))
    fold_dorsal(dart, 47, 1.6)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The trunk is stiff even here. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.8, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 9.85 * UNIT - AXIS + 0.6 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_dorsal(flop, 47, 1.6)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (25, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.35)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
