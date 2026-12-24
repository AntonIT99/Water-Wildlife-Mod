"""Atlantic bonito (Sarda sarda): model, texture and animations.

    python tools/species/atlantic_bonito.py            writes the three asset files
    python tools/species/atlantic_bonito.py --layout   writes a texture that shows the layout instead

A fish of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs from the snout through the stalk of the tail. They are
taken from photographs exactly from the side: the body is 20 % deep below the first dorsal fin, the
mouth reaches to 10 %, just behind the eye, the gill cover ends at 22 %, the first dorsal fin runs from
25 to 53 % and stands 9 % high, the second begins at 55 %, the anal fin at 61 %, the tail spans 23 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_bonito"
WIDTH, HEIGHT = 512, 256
LENGTH = 8.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 56            # texels per unit: a texel is 1.1 mm of fish
EYE_DENSITY = 90
AXIS = 1.02             # height of the axis: the belly lies at 0.2, the tip of the anal fin at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 0.50, -0.55, 0.45, -0.05),
    (4.6, 2.90, -3.60, 2.35, -1.60),
    (10.2, 5.05, -6.40, 4.15, -3.60),
    (14.0, 6.35, -7.75, 5.15, -2.40),
    (18.0, 7.50, -8.60, 5.95, -1.70),
    (22.0, 8.45, -9.20, 6.50, -1.50),
    (31.0, 9.85, -9.95, 7.15, -1.50),
    (41.0, 10.30, -10.05, 7.25, -1.50),
    (48.0, 10.15, -9.80, 6.90, -1.45),
    (54.5, 9.60, -9.35, 6.30, -1.30),
    (60.5, 8.55, -8.60, 5.45, -1.10),
    (66.0, 6.95, -7.40, 4.40, -0.80),
    (75.0, 3.95, -4.40, 2.60, -0.30),
    (82.0, 1.90, -2.10, 1.35, 0.00),
    (87.5, 1.05, -1.10, 0.75, 0.00),
    (91.0, 1.00, -1.05, 0.65, 0.00),
])
MOUTH_CORNER = 10.2
JOINTS = (54.5, 75.0, 87.5)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. With two quarters of an ellipse the section is as round as the
# number of points allows. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER_BODY = (0, 20, 39, 57, 74, 90)
UPPER_HEAD = (0, 13, 24, 35, 74, 90)
LOWER = (90, 66, 44, 22, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0, 0.30, 0.45, 0.50, 0.50, 0.38, 0.14, 0])   # how far the gill cover stands out
GILL = (17.4, 17.4, 17.7, 18.9, 21.2, 22.3, 22.2, 20.4, 17.0, 14.8)          # its edge, point by point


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
    after = section(np.array(GILL) * 0.18 + 31.0 * 0.82)
    return [place(ring) for ring in (
        snout(0.0), snout(4.6), section(MOUTH_CORNER), section(14.0), gill, shoulder, after, section(41.0),
        section(JOINTS[0]), section(66.0), section(JOINTS[1]), section(82.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 8, 10, 12
EYE = dict(d=7.7, v=1.20, radius=1.55 * UNIT)
SOCKET = 1.18    # the foot of the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (452, 2), "dorsal_1": (2, 134), "dorsal_2": (150, 134), "anal": (196, 134), "eye": (242, 134),
          "pectoral": (290, 134), "pelvic": (350, 134), "keel": (392, 134), "mouth": (392, 146), "gills": (402, 146), "wall": (412, 146), "jaw": (290, 166),
          "finlets_up": (2, 200), "finlets_down": (2, 216), "teeth_down": (150, 200), "teeth_up": (150, 210)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (24.8, 53.0)
DORSAL_2 = (54.7, 61.6)
ANAL = (61.2, 67.0)
# Eight finlets behind the second dorsal fin and seven behind the anal fin, smaller towards the tail. They
# are cut by the texture out of low sheets that follow the outline: (start, length, height) of each, and
# where the sheets are divided, at the joints and wherever the outline bends.
FINLETS_UP = tuple(zip((62.6, 66.0, 69.2, 72.2, 75.1, 77.8, 80.4, 82.8), (3.1, 2.9, 2.7, 2.6, 2.5, 2.3, 2.1, 2.0), (1.55, 1.5, 1.45, 1.35, 1.25, 1.15, 1.0, 0.9)))
FINLETS_DOWN = tuple(zip((67.6, 70.6, 73.0, 75.3, 77.9, 80.4, 82.8), (2.7, 2.2, 2.0, 2.4, 2.3, 2.1, 2.0), (1.45, 1.35, 1.3, 1.2, 1.1, 1.0, 0.9)))
SHEETS = {"finlets_up": (62.2, 66.0, 75.0, 82.0, 85.2), "finlets_down": (67.0, 75.0, 82.0, 85.2)}
SHEET_LOW, SHEET_HIGH = -0.45, 1.70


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


def blade(lead, trail, count, columns, pad=0.036):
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
    # Twenty-one spines: high in front, from there falling in a nearly straight line, slightly hollow.
    number = np.arange(21)
    bases = np.linspace(DORSAL_1[0], DORSAL_1[1], 21)
    lengths = np.interp(number, [0, 1, 2, 4, 7, 11, 15, 20], [8.6, 9.4, 9.3, 8.2, 6.5, 4.7, 3.1, 1.1])
    angles = np.radians(np.interp(number, [0, 3, 10, 20], [17, 21, 30, 44]))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(bases, lengths, angles)]
    dorsal_2 = blade([(54.2, 8.9), (57.0, 11.3), (59.2, 12.6), (61.3, 13.3)], [(62.3, 7.2), (60.9, 9.6), (60.8, 11.5), (61.6, 13.0)], 9, [0, 3, 6, 8])
    anal = blade([(60.6, -7.9), (63.2, -10.5), (65.4, -11.9), (67.6, -12.7)], [(67.8, -6.1), (66.4, -8.7), (66.5, -10.8), (67.9, -12.4)], 9, [0, 3, 6, 8])
    # One lobe of the crescent of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(87.6, -0.25), (90.2, 2.7), (93.2, 6.1), (96.4, 9.2), (99.7, 11.6)], [(94.0, -0.25), (94.5, 2.4), (95.8, 5.4), (97.8, 8.6), (100.0, 11.4)], 17, [0, 4, 8, 12, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.2, 1.15), (2.0, 1.30), (6.0, 0.85), (10.3, -0.55)], [(-1.2, -1.15), (1.6, -2.45), (4.6, -2.60), (10.0, -0.95)], 13, [0, 3, 7, 12])
    pelvic = blade([(-0.7, 0.8), (2.4, 0.95), (5.4, 0.25)], [(-0.7, -0.7), (1.8, -1.45), (5.0, -0.60)], 9, [0, 4, 8])
    return {"dorsal_1": Fin(dorsal_1, [0, 1, 3, 9, 20], pad=0.032, embed=0.10), "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.35, 0.3, 23.0)
PECTORAL = axes([0.24, -0.05, 0.97], [-0.10, 1, 0])
PELVIC_ORIGIN = at(1.6, -9.35, 25.2)
PELVIC = axes([0.16, -0.26, 0.95], [0.62, -0.78, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 38))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 9.9))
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
        sleeve = Loft([(ring - centre) * (0.935, 0.96, 1) + centre - (0, 0, 0.036 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.35):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.009, 0.016, 0.020, 0.022], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.92, tongue=0.05), jaw_ring(4.6), jaw_ring(MOUTH_CORNER, 1.02) - cover, jaw_ring(12.0, 1.0) - 0.2 * cover], DENSITY, anchor=1)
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
    add_teeth(body, jaw, loft, chin)
    add_keels(tail)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "finlets_up", "finlets_down"), without=("jaw",), tolerance=0.0070)
    return model, parts


def add_finlets(rear, tail):
    """The finlets between the second dorsal and anal fin and the tail: low sheets whose teeth the texture cuts out."""
    for name, outline, down in (("finlets_up", top, 1), ("finlets_down", bot, -1)):
        cuts, corner = SHEETS[name], np.array(LAYOUT[name]) + 1
        for a, b in zip(cuts, cuts[1:]):
            places = [(a, SHEET_LOW), (b, SHEET_LOW), (b, SHEET_HIGH), (a, SHEET_HIGH)]
            points = [at(0, outline(d) + down * rise, d) for d, rise in places]
            uvs = [corner + ((d - cuts[0]) * UNIT * DENSITY, (SHEET_HIGH - rise) * UNIT * DENSITY) for d, rise in places]
            (rear if b <= JOINTS[1] else tail).add(points, uvs, outward=(-1, 0, 0), island=name, attrs=places)


TOOTH = 0.85   # height of the strips that carry the teeth


def add_teeth(body, jaw, loft, chin):
    """Rows of small conical teeth just inside the lips. The closed mouth hides each row in the other jaw."""
    for name, mesh, rows, down in (("teeth_down", jaw, chin.rings, 1), ("teeth_up", body, loft.rings, -1)):
        x, y = np.array(LAYOUT[name]) + 1
        for i in (0, 1):
            ends = []      # the rows begin a little behind the round tips of the jaws
            for ring in rows[i:i + 2]:
                edge = ring[1] if mesh is jaw else ring[WIDEST]
                if ring is rows[0]:
                    after = rows[1][1] if mesh is jaw else rows[1][WIDEST]
                    edge = edge + 0.30 * (after - edge)
                ends.append(edge * (0.86, 1, 1) + (0, 0, 0.012))
            for side in (1, -1):
                points = [ends[0], ends[1], ends[1] + (0, down * TOOTH * UNIT, 0), ends[0] + (0, down * TOOTH * UNIT, 0)]
                run = [(p[2] - z(0)) * DENSITY for p in points]
                rise = [0, 0, TOOTH, TOOTH]
                uvs = [(x + a, y + (TOOTH - b) * UNIT * DENSITY) for a, b in zip(run, rise)]
                mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(side, 0, 0), island=name, attrs=list(zip(run, rise)), mirrored=side < 0)


def add_keels(tail):
    """The keel on each side of the stalk of the tail: a sharp ridge that makes it much wider than high."""
    x, y = LAYOUT["keel"]
    for side in (1, -1):
        front, ridge, back = at(1.28 * side, 0, 82.4), at(1.95 * side, 0, 86.0), at(0.70 * side, 0, 88.8)
        for up in (1, -1):
            root = at(0.75 * side, 0.75 * up, 86.0)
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

    foot, dome = circle(SOCKET, -0.035), circle(0.90, 0.045)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.06, 0.065)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.22 of these.

TEXEL = 1 / (DENSITY * UNIT)
# The dark stripes run nearly lengthwise, but slant: each begins low on the flank and climbs towards the
# tail until it runs out on the back. SLANT is that climb per length; every stripe has its own beginning.
SLANT, SPACING, FULL = 0.125, 2.0, 27.0
STRIPES = (22.5, 22.5, 23.5, 26, 29, 33, 38, 45, 53)


def at_ring(ring):
    """By the ring coordinate: half the girth of the body in per cent, and the share of it above the widest place."""
    half, upper = [], []
    for points in rings():
        arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])))]) / UNIT
        half.append(arc[-1])
        upper.append(arc[WIDEST] / arc[-1])
    return np.interp(ring, np.arange(len(half)), half), np.interp(ring, np.arange(len(half)), upper)


def paint_skin(mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    half, _ = at_ring(ring)
    s = t * half                                                    # way from the middle of the back, round the girth
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)

    # Steel blue on the back, blue-green where it turns to the flank, then silver. The silver is painted
    # almost white: a flank that faces east or west shows about half of it.
    u = t + 0.035 * (noise(d * 0.22, s * 0.3, 11) - 0.5)
    colour = ramp(u, [0.0, 0.08, 0.17, 0.27, 0.36, 0.45, 0.56, 0.75, 1.0],
                  [(36, 58, 84), (40, 74, 104), (54, 106, 132), (94, 154, 172), (158, 202, 212), (210, 231, 240), (229, 242, 254), (230, 243, 255), (236, 245, 255)])
    # a violet and a greenish breath on the silver
    colour = mix(colour, (240, 226, 248), 0.18 * step(0.50, 0.85, noise(d * 0.12 + 5, s * 0.28, 10)) * step(0.42, 0.54, t) * step(0.95, 0.8, t))
    colour = mix(colour, (206, 244, 232), 0.34 * step(0.48, 0.85, noise(d * 0.12 + 9, s * 0.30, 14)) * step(0.34, 0.44, t) * step(0.80, 0.64, t))
    # the dark nape carries the colour of the crown over the edge of the gill cover
    colour = mix(colour, ramp(t, [0.0, 0.15, 0.27], [(34, 58, 84), (42, 76, 104), (70, 124, 148)]), 0.9 * step(32, 23, d) * step(0.30, 0.22, t))
    # what is left of the upright bars of the young
    bars = 0.5 + 0.5 * np.sin(2 * np.pi * (d + 0.10 * v) / 4.6)
    colour = mix(colour, (120, 146, 164), 0.15 * step(0.60, 0.85, bars) * step(27, 32, d) * step(76, 68, d) * step(0.24, 0.30, t) * step(0.54, 0.44, t))
    # the lateral line, faint and wavering
    line = np.interp(d, [21, 26, 34, 44, 54, 64, 74, 86], [5.8, 6.0, 5.4, 4.2, 2.9, 1.7, 0.7, 0.0]) + 0.35 * (noise(d * 0.45, 0 * d, 23) - 0.5)
    colour = mix(colour, (96, 128, 150), 0.32 * step(22.5, 27, d) * step(80, 72, d) * step(1.0, 0.4, np.abs(v - line) / TEXEL))

    # The oblique stripes. They crowd together towards the stalk of the tail, as the girth shrinks.
    level = s * (FULL / half) ** 0.85 + SLANT * (d - 40)
    for i, start in enumerate(STRIPES):
        off = level - 1.2 - SPACING * i + 0.40 * (noise(d * 0.13, i * 7.3, 21) - 0.5)
        size = np.interp(d, [start, start + 9, 60, 74, 84], [0.26, 0.47, 0.50, 0.54, 0.60]) * (1 - 0.04 * i)
        ink = np.clip((size - np.abs(off)) / TEXEL + 0.55, 0, 1) * step(start, start + 7, d) * step(86, 80, d)
        colour = mix(colour, (22, 32, 50), (0.90 - 0.035 * i) * ink)
    colour *= (1 + 0.030 * (glitter - 0.5) + 0.05 * (noise(d * 0.7, s * 0.9, 1) - 0.5))[..., None]

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.95, 0.985, 1.0, 1.02, 1.02, 0.97])[..., None]
    # shadow behind the gill cover, and the dark skin at the root of the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * step(0.24, 0.32, t) * (k < 8.3))[..., None]
    root = np.hypot((d - 23.2) / 1.5, (v - 0.3) / 1.9)
    colour = mix(colour, (84, 100, 122), 0.50 * step(1.2, 0.3, root) * (ring > GILL_RING + 1))
    # the stalk of the tail is dusky, and dark on the root of the fin
    colour = mix(colour, (46, 58, 78), 0.88 * step(81, 88, d + 1.2 * step(-1, 1, v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, glitter), colour)


def paint_head(d, v, k, ring, t, glitter):
    """A steel-blue crown, bright silver cheeks and gill covers, and a long mouth."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    crown = np.interp(d, [0, 3, 6, 10, 14, 18, 22], [0.6, 1.6, 2.7, 3.5, 4.0, 4.5, 4.9])   # lower edge of the dark crown
    head = ramp(v, [-9, -5, -1, 3, 6], [(238, 246, 255), (236, 245, 254), (232, 241, 250), (218, 231, 241), (180, 210, 222)])
    head = mix(head, (242, 228, 248), 0.20 * step(0.50, 0.80, noise(d * 0.24, v * 0.35 + 5, 6)) * step(11, 14, d) * sides)
    head = mix(head, (204, 238, 230), 0.36 * step(0.50, 0.80, noise(d * 0.26 + 4, v * 0.33, 8)) * step(10, 13, d) * sides)
    rise = v - crown + 0.7 * (noise(d * 0.5, v * 0.6, 12) - 0.5)
    dark = ramp(rise, [-1.3, -0.3, 0.8, 2.0, 4.0], [(130, 178, 194), (72, 128, 150), (50, 94, 120), (40, 72, 100), (34, 58, 84)])
    head = mix(head, dark, step(-1.4, -0.2, rise) * 0.96)

    # Edge of the preopercle, a rounded flap behind the mouth, and the seam under the gill cover.
    crease, _ = paintkit.polyline_distance(d, v, [(14.0, 2.2), (15.6, 0.4), (16.3, -2.0), (16.0, -4.4), (14.8, -5.8), (12.6, -6.2)])
    head *= (1 - 0.10 * sides * step(1.4, 0.2, crease) * (d < 16.2))[..., None]
    head = mix(head, (120, 136, 158), 0.55 * sides * step(1.2, 0.5, crease / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(16.4, -4.6), (18.4, -5.8), (20.4, -6.6)])
    head = mix(head, (146, 156, 174), 0.34 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    side = (t > 0.27) & (k < 8.5)
    head = mix(head, (250, 252, 255), 0.65 * (ring > GILL_RING - 0.075) * side)
    head = mix(head, (120, 136, 158), 0.45 * (np.abs(ring - GILL_RING + 0.105) < 0.026) * side)

    # the bare skin round the eye
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (150, 166, 184), 0.55 * step(1.75, 1.25, lid))
    # The upper jaw: a long pale bone along the mouth, widening into a rounded plate behind the eye, with a dark line above.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    head = mix(head, (124, 146, 166), 0.65 * step(7.0, 3.0, d) * step(-0.2, 0.9, v - cleft))
    plate, _ = paintkit.segment_distance(d, v, (0.0, 0.15), (MOUTH_CORNER + 0.1, -2.75))
    wide = np.interp(d, [0, 4, 8, 10], [0.30, 0.42, 0.70, 0.95])
    head = mix(head, (70, 88, 112), 0.78 * step(wide + 0.36, wide + 0.14, plate) * (d > 0.8) * (v > cleft - 0.7))
    head = mix(head, (206, 217, 228), 0.88 * step(wide + 0.06, wide - 0.10, plate))
    head = mix(head, (40, 46, 60), 0.92 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * (v < cleft + 0.24))
    head = mix(head, (44, 60, 82), 0.65 * step(2.2, 0.6, d) * (v > cleft + 0.2))                 # dusky tip of the snout
    head = mix(head, (28, 40, 58), 0.70 * (np.abs(d - 5.0) < 0.14) * (np.abs(v - 1.75) < 0.26))   # nostril
    return head * (1 + 0.035 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 5.0], [(172, 186, 202), (212, 221, 231), (226, 236, 246), (234, 243, 252), (238, 246, 255)])
    colour = mix(colour, (108, 124, 146), 0.50 * (np.abs(k - 1.75) < 0.13) * step(1.2, 2.4, d) * step(9.6, 8.4, d))    # fold under the lower lip
    colour = mix(colour, (66, 82, 104), 0.70 * step(2.6, 0.6, d) * (k < 3.4))                         # dusky tip of the chin
    return mix(colour, (48, 56, 72), 0.40 * (k < 1.2))


def paint_eye(attrs):
    """A large black pupil in a ring of bright silver, dark round the outside, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(226, 232, 232), (198, 210, 214), (126, 146, 158)])
    colour = np.where((radius <= 0.70)[..., None], (66, 78, 92), colour)
    colour = np.where((radius <= 0.60)[..., None], (8, 10, 16), colour)
    colour = np.where((radius > 0.92)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(96, 106, 122), (70, 80, 98), (42, 52, 72), (30, 40, 62)]), colour)
    colour = np.where((radius > 1.08)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(196, 204, 214), (172, 182, 196), (120, 134, 154), (44, 58, 90)]), colour)
    return np.where((np.maximum(np.abs(a + 0.056), np.abs(b - 0.062)) < 0.026)[..., None], (240, 244, 248), colour)


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    lane = np.floor(m.along * number)
    return paintkit.cell_random(lane, 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(m):
    """Dark spines, joined by a smoky blue-black membrane that is notched between their tips."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(86, 104, 128), (74, 90, 114), (52, 64, 86)])
    colour = mix(colour, (28, 36, 54), 0.75 * step(0.95, 0.35, m.ray / (TEXEL * UNIT)))
    colour = mix(colour, (28, 36, 54), 0.70 * step(0.07, 0.02, m.position))
    dip = np.interp(m.position, [0, 0.1, 0.5, 1], [0.04, 0.07, 0.16, 0.28]) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


def paint_dorsal_2(m):
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(34, 48, 68), (50, 66, 88), (78, 92, 114), (104, 116, 136)])
    return colour * (1 + 0.16 * streaks(m, 8, 41))[..., None], cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(168, 178, 192), (202, 208, 216), (218, 218, 224), (204, 204, 212)])
    colour = mix(colour, (136, 146, 162), 0.45 * step(0.7, 1.0, m.position))
    return colour * (1 + 0.12 * streaks(m, 8, 45))[..., None], cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(214, 220, 228), (180, 190, 204), (128, 140, 158)])
    return colour * (1 + 0.14 * streaks(m, 6, 42))[..., None], cut(m)


def paint_caudal(m):
    """Dark and stiff, with a dull sheen between fine rays that run out into the tips."""
    colour = ramp(m.along, [0.0, 0.15, 0.5, 0.8, 1.0], [(30, 40, 58), (44, 56, 78), (76, 90, 112), (64, 78, 100), (42, 52, 72)])
    colour = mix(colour, (36, 48, 68), 0.85 * step(0.24, 0.04, m.position))
    colour *= (1 + 0.20 * streaks(m, 10, 43) * step(0.05, 0.2, m.position))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Blue-black along the leading edge, a little paler behind."""
    colour = ramp(m.along, [0.0, 0.18, 0.6, 1.0], [(28, 38, 56), (48, 62, 84), (92, 108, 130), (136, 150, 168)])
    return colour * (1 + 0.16 * streaks(m, 8, 44))[..., None], cut(m)


def paint_finlets(row, plain):
    """Small hooked fins: a long slanting front edge, a steep hind edge, a gap before the next."""
    def painter(attrs):
        d, rise = attrs[..., 0], attrs[..., 1]
        alpha, share = rise < -0.10, np.zeros_like(d)      # a low hem keeps them on the back
        for start, length, height in row:
            p = (d - start) / length
            inside = (p >= 0) & (p <= 1) & (rise <= height * np.clip(p * 1.25, 0, 1) ** 0.8) & (p <= 0.80 + 0.20 * np.clip(rise / height, 0, 1))
            alpha |= inside
            share = np.where(inside, p, share)
        return mix(np.ones((*d.shape, 3)) * plain, np.array(plain) * 0.62, step(0.45, 0.85, share)), alpha
    return painter


def paint_teeth(attrs):
    """Pointed teeth, three texels wide at the root, on a dark gum."""
    run, rise = np.floor(attrs[..., 0]), attrs[..., 1]
    tall = np.where(run % 3 == 1, TOOTH, np.where(run % 3 == 0, 0.45 * TOOTH, 0.0))
    colour = np.where((rise < 0.2)[..., None], (120, 84, 92), (244, 244, 236)).astype(float)
    return colour, (rise <= tall) | (rise < 0.2)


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
    for name, plain, size in (("mouth", (112, 74, 82), (PATCH, PATCH)), ("gills", (58, 60, 76), (PATCH, PATCH)), ("keel", (52, 66, 88), (34, 7))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    x, y = LAYOUT["wall"]
    colour[y:y + PATCH, x:x + 23], alpha[y:y + PATCH, x:x + 23] = (112, 74, 82), True
    colour[y:y + PATCH, x + 17:x + 23] = (212, 224, 236)
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in (("finlets_up", paint_finlets(FINLETS_UP, (40, 56, 78))), ("finlets_down", paint_finlets(FINLETS_DOWN, (120, 132, 150))), ("teeth_down", paint_teeth), ("teeth_up", paint_teeth)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        sheet_colour, sheet_alpha = painter(attrs)
        colour[mask], alpha[mask] = sheet_colour[mask], sheet_alpha[mask]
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


PRESSED = axes([0.19, -0.03, 1.0], [-0.04, 1, 0])


def fold_dorsal(clip, height):
    """Lowers the first dorsal fin into the groove of the back, to a share of its full height. A turn
    about its front base would push the long hind part out through the belly."""
    clip.hold("dorsal_fin_1", "scale", (1, height, 1)).hold("dorsal_fin_1", "position", (0, 0.30 * (1 - height) * UNIT, 0))


def animations():
    clips = {}

    # It never hovers: like all bonitos it sinks when it stops. At its slowest it cruises on, the pectoral
    # fins spread like wings, with gentle beats of the tail.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.3, 0), ("rear", 1.0, 40), ("tail", 4.5, 90), ("caudal_fin", 7.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(56 + 2.5 * animkit.sine(phase, 1, l), -4 + 3 * animkit.sine(phase, 1, l + 80), 3 * animkit.sine(phase, 1, l)), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (0.9 + 0.7 * animkit.sine(phase, 1), 0, 0))
    idle.track("dorsal_fin_1", "scale", lambda phase: (1, 0.55 + 0.06 * animkit.sine(phase, 1, 60), 1))
    idle.hold("dorsal_fin_1", "position", (0, 0.14 * UNIT, 0))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.3 lengths a second, two beats a second. The trunk stays stiff; stalk and crescent do the work.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 2.2, 40), ("tail", 8.5, 90), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, wings(38, -4), sign))
        swim.hold(f"pelvic_{side}", "rotation", (9, sign * 5, 0))
    fold_dorsal(swim, 0.2)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -1.2, 0), ("rear", 4.0, 40), ("tail", 13.0, 90), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, 0))
    fold_dorsal(dart, 0.12)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The trunk is stiff even here. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 7.2 * UNIT - AXIS + 0.19 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_dorsal(flop, 0.2)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
