"""Indo-Pacific sailfish (Istiophorus platypterus): model, texture and animations.

    python tools/species/indo_pacific_sailfish.py            writes the three asset files
    python tools/species/indo_pacific_sailfish.py --layout   writes a texture that shows the layout instead

An adult of 230 cm total length at real size: 16 units to the block, so 36.8 units from the tip of the
spear to the line through the tips of the tail. All measures below are per cent of that length: `d` behind
the tip of the spear, `v` above the axis, which runs through the stalk of the tail. They are taken from
photographs of living fish from the side, one of them leaping: the lower jaw begins at 14 %, the eye lies at
23 %, the gill cover ends at 32 %; the body is 13.5 % deep and about half as wide. The sail stands from
29.5 % to 66 % and rises about 18 % above the back, a third more than the body is deep.

The sail is folded by making it lower, bone `dorsal_fin_1` and `dorsal_fin_1b` alike: its rays then lean back
as real ones do, and at the end it lies hidden in the groove of the back.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "indo_pacific_sailfish"
WIDTH, HEIGHT = 512, 512
LENGTH = 36.8
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 22            # texels per unit: a texel is 2.8 mm of fish
EYE_DENSITY = 34
AXIS = 6.04             # height of the axis: the tail, the lowest part, ends at 0
TEXEL = 1 / (DENSITY * UNIT)


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (13.6, 1.35, -0.85, 0.95, -0.30),
    (17.0, 1.80, -1.75, 1.30, -0.65),
    (20.0, 2.60, -2.85, 1.72, -1.15),
    (22.8, 3.75, -3.90, 2.20, -1.70),
    (25.8, 5.15, -4.85, 2.70, -1.30),
    (28.5, 6.30, -5.55, 3.10, -0.90),
    (31.0, 7.00, -6.05, 3.35, -0.60),
    (34.0, 7.35, -6.35, 3.52, -0.30),
    (38.0, 7.35, -6.50, 3.58, -0.10),
    (45.0, 6.85, -6.35, 3.42, 0.00),
    (56.0, 5.80, -5.65, 2.95, 0.05),
    (63.0, 5.00, -4.75, 2.45, 0.05),
    (70.0, 4.05, -3.65, 1.90, 0.00),
    (78.0, 2.95, -2.50, 1.28, 0.00),
    (82.5, 2.15, -1.95, 0.95, 0.00),
    (86.0, 1.80, -1.75, 0.75, 0.00),
    (91.0, 1.80, -1.75, 0.60, 0.00),
])
MOUTH_CORNER = 22.8
JOINTS = (56.0, 78.0, 86.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER_BODY = (0, 17, 35, 53, 71, 90)
UPPER_HEAD = (0, 19, 36, 47, 79, 90)
LOWER = (90, 70, 50, 31, 15, 0)
WIDEST = 5
POINTS = 11
STEP = np.array([0, 0, 0.05, 0.22, 0.34, 0.36, 0.36, 0.32, 0.22, 0.08, 0])   # how far the gill cover stands out
GILL = (27.6, 27.7, 28.3, 29.8, 31.4, 32.0, 31.9, 31.2, 29.6, 27.4, 26.2)    # its edge, point by point

# The spear: d, height of its middle, half width, half height. Round, tapering to a point.
SPEAR = [(0.0, 1.55, 0.05, 0.05), (6.8, 1.12, 0.46, 0.42), (14.8, 0.50, 0.88, 0.76)]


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
            head = step(30.0, 25.0, d)
            angle = np.radians(UPPER_BODY[i] + (UPPER_HEAD[i] - UPPER_BODY[i]) * head)
            points.append((w * np.sin(angle), middle + (top(d) - middle) * np.cos(angle), d))
        else:
            angle = np.radians(LOWER[i - WIDEST])
            points.append((w * np.sin(angle), middle + (bot(d) - middle) * np.cos(angle), d))
    return np.array(points)


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(d)
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise, d) for share, rise in ((0.8, 0.10), (0.6, 0.18), (0.4, 0.24), (0.2, 0.28), (0, 0.28))]
    return ring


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
    fork[:, 2] += (1.6, 1.8, 2.4, 3.2, 4.0, 4.4, 4.0, 3.2, 2.4, 1.8, 1.6)
    before = section(np.array(GILL) * 0.45 + 25.8 * 0.55)
    after = section(np.array(GILL) * 0.20 + 38.0 * 0.80)
    return [place(ring) for ring in (
        snout(13.6), snout(17.0), snout(20.0), section(MOUTH_CORNER), section(25.4), before, gill, shoulder, after,
        section(46.0), section(JOINTS[0]), section(JOINTS[0]), section(63.0), section(70.0), section(JOINTS[1]), section(82.5), section(JOINTS[2]), fork)]


# The ring at the first joint stands twice in the list, because the skin is cut there into two pieces that
# lie below each other on the texture.
CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 11, 14, 16

EYE = dict(d=23.9, v=1.15, radius=1.10 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.22    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "skin_hind": (2, 152), "sail": (2, 284), "caudal": (366, 4), "jaw": (366, 150), "dorsal_2": (366, 212), "anal_2": (418, 212), "anal_1": (324, 266),
          "eye": (400, 266), "pectoral": (324, 330), "pelvic": (2, 470), "spear": (324, 376), "keel": (450, 266), "mouth": (450, 280), "gills": (462, 280)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SAIL = (29.4, 66.0)
SAIL_FOOT = 4.2     # height the sail sinks to when folded: below the back all along it
DORSAL_2 = (75.6, 79.0)
ANAL_1 = (60.5, 67.0)
ANAL_2 = (74.6, 78.2)


def unrolled():
    """The skin, its hind piece moved to its own place on the texture; and the corner of the whole."""
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    front, hind = np.concatenate(loft.flat[:FIRST_REAR]).min(axis=0), np.concatenate(loft.flat[FIRST_REAR:]).min(axis=0)
    corner = np.array(LAYOUT["skin"]) - front
    for flat in loft.flat[FIRST_REAR:]:
        flat += np.array(LAYOUT["skin_hind"]) - hind - corner
    return loft, corner


def smooth(points, count, scale=UNIT):
    """`count` points at even distances on a smooth curve (Catmull-Rom) through a few given ones."""
    points = np.asarray(points, float) * scale
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    want = np.linspace(0, run[-1], count)
    slope = np.gradient(points, run, axis=0)
    i = np.clip(np.searchsorted(run, want, side="right") - 1, 0, len(run) - 2)
    h = (run[i + 1] - run[i])[:, None]
    t = (want - run[i])[:, None] / h
    return ((2 * t**3 - 3 * t**2 + 1) * points[i] + (t**3 - 2 * t**2 + t) * h * slope[i]
            + (3 * t**2 - 2 * t**3) * points[i + 1] + (t**3 - t**2) * h * slope[i + 1])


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
    return Blade(np.stack([smooth(lead, count), smooth(trail, count)], axis=1), columns, pad)


class Sail(Fin):
    """The great fin, cut into upright strips, so that it can be parted between two bones at a joint: a joint
    turns about an upright line, on which both parts stay together. Its rays only guide the painter."""

    RAYS = 42
    COLUMNS = np.array([28.9, 31.4, 34.2, 38.5, 47.0, JOINTS[0], 60.8, 64.4, 67.9])

    def __init__(self):
        tips = smooth([(30.3, 10.0), (31.2, 15.2), (32.9, 20.6), (35.0, 23.6), (37.6, 24.3), (41.5, 24.0), (46.0, 24.7), (50.5, 24.2), (55.0, 22.0), (59.5, 18.2), (63.4, 13.6), (66.2, 9.4), (67.4, 6.4)], self.RAYS)
        bases = np.linspace(*SAIL, self.RAYS)
        self.rays = np.array([[(d * UNIT, (top(d) - 0.15) * UNIT), tip] for d, tip in zip(bases, tips)])
        columns = self.COLUMNS * UNIT
        # low enough to stay in the body when it bends or the sail is half folded; high enough to hold every tip
        foot = (top(np.clip(self.COLUMNS, *SAIL)) - 1.0) * UNIT
        crest = np.interp(columns, tips[:, 0], tips[:, 1])
        crest[0], crest[-1] = 9.0 * UNIT, 7.0 * UNIT
        for _ in range(12):
            for i, (a, b) in enumerate(zip(columns, columns[1:])):
                between = tips[(tips[:, 0] >= a) & (tips[:, 0] <= b)]
                over = max((q + 0.06 - np.interp(p, (a, b), crest[i:i + 2]) for p, q in between), default=0)
                if over > 0:
                    crest[i:i + 2] += over
        self.inner, self.outer = np.stack([columns, foot], axis=1), np.stack([columns, crest], axis=1)
        self.columns = list(range(len(columns)))
        every = np.concatenate([self.inner, self.outer])
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def part(self, first, last):
        """The strips between two columns, as a fin that lies on the same place of the texture."""
        piece = object.__new__(Sail)
        piece.__dict__.update(self.__dict__)
        piece.columns = self.columns[first:last + 1]
        return piece


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    def small(bases, edge, outline, columns, embed=0.25):
        """A little fin with a high front, a hollow edge and a drawn-out last ray."""
        tips = smooth(edge, 9)
        return Fin([((d * UNIT, outline(d) * UNIT), tip) for d, tip in zip(np.linspace(*bases, 9), tips)], columns, pad=0.05, embed=embed)
    dorsal_2 = small(DORSAL_2, [(77.9, 6.3), (78.7, 5.4), (79.6, 4.3), (80.7, 3.7), (82.2, 3.35)], top, [0, 3, 8])
    anal_1 = small(ANAL_1, [(65.8, -10.6), (66.9, -10.2), (67.2, -8.2), (67.8, -6.0), (68.9, -4.7)], bot, [0, 2, 5, 8])
    anal_2 = small(ANAL_2, [(77.0, -5.6), (77.9, -4.9), (78.7, -3.9), (79.8, -3.3), (81.4, -2.9)], bot, [0, 3, 8])
    # One lobe of the crescent of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(86.2, -0.25), (88.4, 3.6), (91.4, 8.0), (95.2, 12.6), (99.5, 16.2)], [(91.7, -0.25), (92.6, 2.8), (95.0, 7.1), (97.7, 11.8), (100.0, 15.8)], 17, [0, 4, 8, 12, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.2, 0.75), (2.0, 1.20), (6.5, 1.00), (11.0, 0.10), (15.0, -1.55)], [(-1.2, -0.95), (2.0, -1.35), (6.0, -1.45), (10.6, -1.45), (14.9, -1.75)], 13, [0, 3, 6, 9, 12])
    # two or three rays grown together to a narrow ribbon
    pelvic = blade([(-0.2, 0.26), (5.0, 0.52), (13.0, 0.60), (19.0, 0.40), (23.0, 0.05)], [(-0.2, -0.26), (5.0, -0.48), (13.0, -0.62), (19.0, -0.50), (23.0, -0.20)], 13, [0, 4, 8, 12])
    return {"sail": Sail(), "dorsal_2": dorsal_2, "anal_1": anal_1, "anal_2": anal_2, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(2.35, -3.35, 33.2)
PECTORAL = axes([0.30, -0.20, 0.93], [0.30, 1, 0])
PELVIC_ORIGIN = at(0.75, -5.80, 34.0)
PELVIC = axes([0.07, -0.20, 0.97], [0.75, 0.6, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 40))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 23.2))
    model.bone("dorsal_fin_1", "body", at(0, SAIL_FOOT, SAIL[0]))
    model.bone("dorsal_fin_1b", "rear", at(0, SAIL_FOOT, JOINTS[0]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2[0])), DORSAL_2[0]))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL_1[0])), ANAL_1[0]))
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

    add_spear(body)
    # The narrow ledge where the spear leaves the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 10]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * ((0.93, 0.97, 1) if index == FIRST_REAR else (0.86, 0.94, 1)) + centre - (0, 0, 0.08 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        shift = loft.flat[index - (index == FIRST_REAR)] - sleeve.flat[1]
        for flat in sleeve.flat:         # it shows the skin that lies over it
            flat += shift
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a pointed wedge of its own, half as long as the spear, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.35):
        edge, *below = section(d, wide)[WIDEST:]
        return place([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.012, 0.025, 0.035, 0.040, 0.045], [0, 1, 0])
    chin = Loft([jaw_ring(14.1, 0.45, tongue=0.05), jaw_ring(17.0, 0.92), jaw_ring(20.0, 0.98), jaw_ring(MOUTH_CORNER, 1.02) - cover, jaw_ring(24.2, 1.0) - 0.2 * cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 6]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 2, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    cut = parts["sail"].COLUMNS.tolist().index(JOINTS[0])
    for name, bone, fin in (("sail", "dorsal_fin_1", parts["sail"].part(0, cut)), ("sail", "dorsal_fin_1b", parts["sail"].part(cut, len(parts["sail"].columns) - 1)),
                            ("dorsal_2", "dorsal_fin_2", parts["dorsal_2"]), ("anal_1", "anal_fin", parts["anal_1"]), ("anal_2", "anal_fin", parts["anal_2"]),
                            ("caudal", "caudal_fin", parts["caudal"])):
        fin.add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (1, 0.3, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (1, -0.3, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")
    add_keels(caudal)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "spear"), without=("jaw",), tolerance=0.0095)
    return model, parts


def add_spear(body):
    """The spear, an eight-sided needle of its own that runs back into the snout."""
    angles = np.radians([0, 45, 90, 135, 180])
    spear = Loft([[at(w * np.sin(a), v + h * np.cos(a), d) for a in angles] for d, v, w, h in SPEAR], DENSITY, anchor=2)
    corner = np.array(LAYOUT["spear"]) - spear.bounds()[0]
    for i, _, side, points, flat, attrs in spear.quads():
        body.add(points, [uv + corner for uv in flat], inside=(0, height(np.mean([SPEAR[i][1], SPEAR[i + 1][1]])), points[0][2]), island="spear", attrs=attrs, mirrored=side < 0)


def add_keels(caudal):
    """Two low, sharp keels on each side of the root of the tail fin, drawing together towards its middle."""
    x, y = LAYOUT["keel"]
    for side in (1, -1):
        for up in (1, -1):
            front, ridge, back = at(0.60 * side, 1.05 * up, 86.1), at(1.25 * side, 0.72 * up, 88.6), at(0.02 * side, 0.35 * up, 91.4)
            for off in (0.45, -0.45):
                root = at(0.25 * side, 0.72 * up + off, 88.6)
                for corners in ((front, ridge, root), (ridge, back, root)):
                    uvs = [(x + 1 + (p[2] - front[2]) * DENSITY * 0.9, y + 1 + 4 * (p is root)) for p in corners]
                    caudal.add(corners, uvs, outward=(0.3 * side, np.sign(off), 0), island="keel", mirrored=True)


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

    foot, rim, dome = circle(SOCKET, -0.06), circle(EYE_RIM, 0.04), circle(0.66, 0.08)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.12)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.12 of these.

BACK = ([-6.0, -3.6, -1.8, -0.6, 0.3], [(17, 26, 54), (20, 34, 74), (26, 48, 102), (40, 74, 136), (92, 128, 176)])


def back_edge(d):
    """Height of the lower edge of the dark back: from the spear through the eye, highest over the pectoral fin."""
    return np.interp(d, [13, 17, 21, 24, 28, 32, 38, 46, 56, 66, 74, 80, 86], [-0.1, 0.35, 1.1, 1.7, 2.9, 3.6, 3.7, 3.3, 2.7, 1.9, 1.1, 0.3, -0.8])


def bars(d, v):
    """The upright bars of dots along the flank, about twenty, 0..1: every one a string of round dots that
    begins high on the back and thins out low on the flank. They lean a little, as the muscles under them do."""
    first, last, count = 33.8, 80.5, 20
    pitch = (last - first) / (count - 1)
    lean = 0.10 * v + 0.010 * v * v
    number = np.clip(np.round((d - lean - first) / pitch), 0, count - 1)
    luck = paintkit.cell_random(number, 1, 71)
    middle = first + number * pitch + lean + 0.35 * (luck - 0.5)
    gap = 1.02
    row = np.floor(v / gap + luck)
    dot = (row + 0.5 - luck) * gap
    chance = paintkit.cell_random(number, row, 72)
    size = np.interp(middle, [34, 60, 80], [0.29, 0.28, 0.22]) * (0.75 + 0.45 * chance) * (chance > 0.10)
    spot = np.hypot(d - middle + 0.16 * (chance - 0.5), (v - dot) * 0.86)
    high, low = top(d) - 0.55, bot(d) * np.interp(luck, [0, 1], [0.52, 0.70])
    return np.clip((size - spot) / TEXEL + 0.5, 0, 1) * (v < high) * (v > low), np.clip((0.62 - np.abs(d - middle)) / 0.5, 0, 1) * (v > low) * step(33, 34, d) * step(81.5, 80, d)


def paint_skin(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * 17.0
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    edge = back_edge(d) + 0.45 * (noise(d * 0.45, v * 0.6, 11) - 0.5) + 0.25 * (noise(d * 1.4, v * 1.8, 12) - 0.5)
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)

    # The silver is painted almost white: a flank that faces east or west shows about half of it.
    colour = ramp(belly, [0.0, 0.16, 0.32, 0.46, 0.58, 0.72], [(250, 252, 254), (246, 250, 254), (232, 239, 248), (212, 221, 234), (206, 216, 230), (214, 226, 240)])
    # A warm sheen of bronze and rose along the middle of the flank, and cool reflections.
    warm = step(0.22, 0.42, belly) * step(edge + 0.2, edge - 1.2, v) * step(30, 36, d) * step(84, 72, d)
    colour = mix(colour, (238, 216, 186), 0.50 * warm * step(0.25, 0.65, noise(d * 0.18, s * 0.4, 14)))
    colour = mix(colour, (238, 214, 222), 0.35 * step(0.50, 0.80, noise(d * 0.16 + 5, s * 0.3, 10)) * step(0.12, 0.28, belly))
    colour = mix(colour, (176, 204, 240), 0.45 * step(0.45, 0.8, noise(d * 0.14, s * 0.35, 9)) * step(0.10, 0.3, belly))
    colour *= (1 + 0.030 * (glitter - 0.5) + 0.05 * (noise(d * 0.6, s * 0.8, 1) - 0.5))[..., None]
    line = np.interp(d, [31, 34, 37, 41, 46, 60, 78, 86], [2.9, 2.9, 1.6, 0.5, 0.15, 0.05, 0.0, 0.0])
    colour = mix(colour, (122, 140, 168), 0.35 * step(31.5, 33, d) * step(84, 74, d) * step(1.1, 0.5, np.abs(v - line) / TEXEL))

    # The dark metallic back, with long soft reflections; between it and the silver a narrow band of brighter blue.
    room = np.maximum(top(d) - back_edge(d), 0.8)
    below = edge - v
    back = ramp(np.where(below < 0, below * np.maximum(1, 3.6 / room), below), *BACK)
    back *= (1 + 0.24 * step(0.45, 0.85, noise(d * 0.18, s * 0.5, 7)) + 0.05 * (glitter - 0.5))[..., None]
    colour = mix(colour, back, step(0.55, -0.25, below))

    # The bars glow pale blue on the dark back and are of a stronger blue where they cross the silver.
    dots, glow = bars(d, v)
    dark = step(0.6, -0.4, below)
    colour = mix(colour, mix(np.array((150, 172, 214.0)) * np.ones_like(colour), (52, 92, 168), dark), 0.30 * glow)
    colour = mix(colour, mix(np.array((80, 112, 184.0)) * np.ones_like(colour), (126, 176, 236), dark), 0.80 * dots)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.96, 0.98, 1.0, 1.02, 1.05, 0.92])[..., None]
    # the groove of the back, into which the sail folds
    colour = mix(colour, (10, 14, 32), 0.85 * (d > SAIL[0]) * (d < SAIL[1]) * step(0.045, 0.020, t))
    # shadow behind the gill cover, and the hollow the pectoral fin folds into
    colour *= (1 - 0.36 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 9.3))[..., None]
    colour = mix(colour, (78, 92, 122), 0.45 * step(1.1, 0.4, np.hypot((d - 34.0) / 1.8, (v + 3.4) / 1.2)) * (ring > GILL_RING + 1))
    # the root of the tail is dark, like the fin
    colour = mix(colour, (30, 36, 58), 0.90 * step(82.0, 89.0, d + 1.2 * step(-1.2, 1.2, v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, s, k, ring, t, edge, back, glitter), colour)


def drawn(d, v, points, half=0.10, soft=0.12):
    return step(half + soft, half, paintkit.polyline_distance(d, v, points)[0])


PREOPERCLE = [(27.3, 1.9), (27.9, 0.2), (27.8, -1.8), (26.6, -3.6), (24.8, -4.5)]


def cheek(v):
    return ramp(v, [-6, -4, -2, 0, 2, 4], [(250, 252, 253), (242, 247, 251), (228, 235, 243), (206, 217, 230), (196, 210, 228), (180, 198, 222)])


def paint_head(d, v, s, k, ring, t, edge, back, glitter):
    """The dark crown comes down to the eye; below it a bright cheek and gill cover with a warm gleam."""
    head = cheek(v)
    head = mix(head, (236, 220, 186), 0.45 * step(1.0, 0.2, np.hypot((d - 29.6) / 2.6, (v + 0.4) / 3.0)))
    head = mix(head, (250, 250, 248), 0.60 * step(1.0, 0.2, np.hypot((d - 26.0) / 1.9, (v + 1.5) / 1.5)))
    head = mix(head, (176, 204, 236), 0.35 * step(0.5, 0.8, noise(d * 0.4, v * 0.5, 4)))
    head *= (1 + 0.05 * (noise(d * 1.2, v * 1.4, 32) - 0.5) + 0.03 * (glitter - 0.5))[..., None]
    # relief: creases of the preopercle and of the gill cover, rays under the throat
    crease = paintkit.polyline_distance(d, v, PREOPERCLE)[0]
    behind = d > np.interp(v, [-4.5, -3.6, -1.8, 0.2, 1.9], [24.8, 26.6, 27.8, 27.9, 27.3])
    head *= (1 - 0.26 * behind * step(0.60, 0.10, crease) - 0.10 * step(0.22, 0.10, crease))[..., None]
    head = mix(head, (120, 138, 164), 0.30 * drawn(d, v, [(28.8, 1.6), (29.6, -0.2), (29.6, -2.2)], 0.06))
    for low in (-4.3, -5.0):
        head = mix(head, (168, 182, 200), 0.40 * drawn(d, v, [(25.0, low + 0.5), (27.0, low - 0.1), (29.2, low - 0.4)], 0.05) * (k > 5))
    # The crown; it runs forward along the spear and ends in a soft edge.
    head = mix(head, back, step(0.45, -0.25, edge - v) * (k < 5.2))
    # a dusky band from the eye back to the gill cover
    head = mix(head, (84, 108, 146), 0.35 * step(1.0, 0.4, np.abs(v - 1.0) / 0.9) * step(24, 25.5, d) * step(31, 28, d))
    # the lip of the upper jaw and the maxilla, which ends under the eye
    mouth = lip(d)
    head = mix(head, (54, 66, 96), 0.75 * step(0.40, 0.18, np.abs(v - mouth - 0.12)) * step(24.0, 23.2, d))
    head = mix(head, (206, 216, 228), 0.55 * step(0.30, 0.15, np.abs(v - mouth - 0.62)) * step(17.5, 19.5, d) * step(24.2, 23.4, d))
    head = mix(head, (38, 50, 82), 0.80 * step(17.5, 14.5, d))
    # the nostril, and the dark edge of the socket
    head = mix(head, (14, 18, 34), 0.85 * (np.hypot((d - 21.75) * 0.8, v - 1.40) < 0.22))
    socket = np.hypot(d - EYE["d"], v - EYE["v"]) * UNIT / EYE["radius"]
    head = mix(head, (52, 70, 104), 0.45 * step(1.60, 1.22, socket) * (k > 2))
    return mix(head, (70, 82, 108), 0.75 * step(GILL_RING - 0.10, GILL_RING - 0.03, ring) * (k > 2) * (k < 9))


def paint_jaw(attrs):
    """Silver below a dark lip, with a dark point."""
    d, k = (attrs[..., 2] + LENGTH / 2) / UNIT, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.9, 2.8, 4.0, 6.0], [(54, 66, 96), (112, 128, 154), (188, 201, 216), (226, 234, 242), (244, 248, 251), (250, 252, 253)])
    colour = mix(colour, (44, 56, 86), 0.88 * step(18.2, 14.6, d + 0.3 * (k - 1)))
    colour = mix(colour, cheek((attrs[..., 1] - AXIS) / UNIT), step(21.6, 23.6, d))    # behind the corner of the mouth it is skin of the cheek
    return colour * (1 + 0.06 * (noise(d * 1.6, k * 3, 37) - 0.5))[..., None]


def paint_spear(attrs):
    """Dark slate blue above, a little paler below, with a rough, granular surface."""
    d, t = (attrs[..., 2] + LENGTH / 2) / UNIT, attrs[..., 5]
    colour = ramp(t, [0.0, 0.35, 0.65, 1.0], [(24, 32, 58), (36, 48, 80), (62, 74, 104), (92, 102, 126)])
    colour = mix(colour, (30, 36, 58), 0.5 * step(5.0, 0.5, d))
    colour = mix(colour, ramp(t, [0.0, 0.4, 0.7, 1.0], [(20, 32, 70), (28, 46, 92), (44, 58, 92), (60, 72, 102)]), step(8.0, 13.5, d))
    return colour * (1 + 0.10 * (noise(d * 3, t * 5, 38) - 0.5))[..., None]


def paint_eye(attrs):
    """Large and dark: a black pupil in a deep blue iris with a silver ring, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(62, 78, 112), (40, 52, 82), (24, 32, 56)])
    colour = np.where((radius <= 0.62)[..., None], (6, 8, 14), colour)
    colour = np.where((radius > 0.80)[..., None], ramp(high, [-0.9, 0.0, 0.9], [(236, 236, 226), (206, 212, 214), (128, 144, 168)]), colour)
    colour = np.where((radius > 0.95)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(150, 164, 186), (108, 124, 150), (52, 66, 100), (30, 42, 76)]), colour)
    return np.where((np.maximum(np.abs(a + 0.11), np.abs(b - 0.12)) < 0.055)[..., None], (240, 244, 248), colour)


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def paint_sail(m, p, q, fin):
    """Cobalt blue between dark rays, with rows of round, nearly black spots; the edge is frayed towards the back."""
    d, v = p / UNIT, q / UNIT
    colour = ramp(m.along, [0.0, 0.15, 0.50, 0.85, 1.0], [(28, 40, 96), (38, 60, 142), (48, 80, 178), (42, 68, 158), (26, 38, 96)])
    colour *= (1 + 0.22 * (noise(d * 0.28, v * 0.28, 51) - 0.5) + 0.10 * (paintkit.cell_random(m.cell, 0, 52) - 0.5))[..., None]
    colour = mix(colour, (24, 34, 84), 0.55 * step(1.3, 0.4, m.ray / (TEXEL * UNIT)))
    # Spots in rows along the rays, in every other gap; no two rows alike.
    spots = np.zeros(p.shape)
    for lane in range(1, len(fin.rays) - 1, 2):
        base, tip = fin.rays[lane:lane + 2].mean(axis=0) / UNIT
        reach = np.hypot(*(tip - base))
        rows = 1.70
        for row in range(int(reach / rows) + 1):
            a, b, c = (float(paintkit.cell_random(lane, row, 53 + n)) for n in range(3))
            share = (row + 0.45 + 0.5 * (lane // 2 % 2) + 0.55 * (a - 0.5)) * rows / reach
            if share < 0.94 and b > 0.16:
                place = base + (tip - base) * share + (0.24 * (c - 0.5), 0)
                spots = np.maximum(spots, np.clip((0.22 + 0.20 * b - np.hypot(d - place[0], v - place[1])) / TEXEL + 0.5, 0, 1))
    colour = mix(colour, (17, 23, 58), 0.80 * spots)
    colour = mix(colour, (22, 30, 74), 0.70 * step(0.035, 0.0, m.position))
    ragged = np.interp(m.position, [0.0, 0.25, 0.55, 0.8, 1.0], [0.0, 0.02, 0.05, 0.16, 0.28]) * (0.6 + 0.8 * paintkit.cell_random(m.cell, 3, 55))
    cut_ = m.inside & (m.along <= 1 - ragged * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.8)
    # In front of the first ray the others, drawn out beyond the fin, cross again.
    first = (d - fin.rays[0, 0, 0] / UNIT) * (fin.rays[0, 1, 1] - fin.rays[0, 0, 1]) - (v - fin.rays[0, 0, 1] / UNIT) * (fin.rays[0, 1, 0] - fin.rays[0, 0, 0])
    front = d > np.interp(v, fin.rays[:12, 1, 1] / UNIT, fin.rays[:12, 1, 0] / UNIT) - 0.05
    return colour, cut_ & (first >= 0) & (front | (v < fin.rays[0, 1, 1] / UNIT))


def paint_small(m, p, q, fin):
    """Second dorsal and both anal fins: blue-black, paler at the foot."""
    colour = ramp(m.along, [0.0, 0.25, 1.0], [(52, 66, 104), (32, 42, 76), (24, 30, 56)])
    return mix(colour, (62, 78, 118), 0.35 * (m.ray < 0.6 * TEXEL * UNIT)), m.inside & (m.along <= 1)


def paint_anal(m, p, q, fin):
    """The first anal fin, silvery at its foot."""
    colour = ramp(m.along, [0.0, 0.22, 0.50, 1.0], [(176, 188, 208), (112, 126, 158), (52, 64, 98), (28, 36, 64)])
    return mix(colour, (34, 44, 76), 0.35 * (m.ray < 0.6 * TEXEL * UNIT)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.18, 0.60, 1.0], [(22, 26, 46), (34, 40, 66), (52, 60, 88), (44, 50, 74)])
    colour = mix(colour, (30, 36, 58), 0.80 * step(0.26, 0.05, m.position))
    return colour * (1 + 0.18 * streaks(m, 12, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(28, 34, 60), (44, 54, 84), (72, 84, 114), (92, 102, 128)])
    colour *= (1 + 0.16 * streaks(m, 8, 44))[..., None]
    return mix(colour, (32, 40, 66), 0.5 * step(0.65, 1.0, m.position)), cut(m)


def paint_pelvic(m, p, q, fin):
    colour = ramp(m.position, [0.0, 0.2, 1.0], [(52, 62, 94), (30, 36, 62), (22, 26, 46)])
    return mix(colour, (56, 66, 98), 0.5 * step(0.25, 0.10, np.abs(m.along - 0.5))), cut(m)


FIN_PAINTERS = {"sail": paint_sail, "dorsal_2": paint_small, "anal_1": paint_anal, "anal_2": paint_small, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("spear", paint_spear), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain, size in (("mouth", (128, 104, 116), (PATCH, PATCH)), ("gills", (58, 66, 88), (PATCH, PATCH)), ("keel", (34, 40, 64), (46, 7))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)     # the rest of the picture only costs time
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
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
    return axes(along, [np.cos(out), np.tan(twist) + 0.35, -np.sin(out)])


PRESSED = axes([0.06, 0.03, 1.0], [0.35, 1, 0])          # along the flank
STREAMING = axes([-0.02, -0.005, 1.0], [0.9, 0.35, 0])   # the pelvic fins in their groove under the belly


def sail(clip, share):
    """How high the sail stands: a number, or a function of the phase. Both parts together, or it would tear."""
    for bone in ("dorsal_fin_1", "dorsal_fin_1b"):
        clip.track(bone, "scale", lambda phase: (1, share(phase) if callable(share) else share, 1))


def fold(clip, pectorals=(1, -1), pelvics=True):
    """Lays the pectoral fins along the flanks and the pelvic fins under the belly. Their roots lie inside the
    body, so they come out a little on the way, or the flank would swallow them."""
    for side, sign in (("right", 1), ("left", -1)):
        if sign in pectorals:
            clip.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign)).hold(f"pectoral_{side}", "position", (-sign * 0.80 * UNIT, 0, 0))
        if pelvics:
            clip.hold(f"pelvic_{side}", "rotation", turn(PELVIC, STREAMING, sign)).hold(f"pelvic_{side}", "position", (0, -0.75 * UNIT, 0))


def animations():
    clips = {}

    # Slowly along beside its prey, the sail up, the long pelvic fins hanging down and swaying.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", -0.3, 0), ("rear", 1.0, 40), ("tail", 3.6, 90), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(48 + 6 * animkit.sine(phase, 1, l), -24 + 6 * animkit.sine(phase, 1, l + 80), 5 * animkit.sine(phase, 1, l)), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-19 + 4 * animkit.sine(phase, 1, l), 0, s * (4 + 3 * animkit.sine(phase, 1, l + 70))))
    sail(idle, lambda phase: 0.97 + 0.03 * animkit.sine(phase, 1, 60))
    for bone in ("dorsal_fin_1", "dorsal_fin_1b"):
        idle.rotate(bone, lambda phase: (0, 0, 1.2 * animkit.sine(phase, 1, 100)))
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * animkit.sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.18 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.7 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, one beat a second, as large as it is. The front half stays stiff; the stalk and the crescent do the work.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 2.4, 40), ("tail", 8.5, 90), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, wings(30, -28), sign))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: turn(PELVIC, STREAMING, s) + (-3, s * 1.5 * animkit.sine(phase, 1, 200), 0))
        swim.hold(f"pelvic_{side}", "position", (0, -0.6 * UNIT, 0))
    sail(swim, 0.5)
    clips["swim"] = swim

    # Fleeing or striking: three beats a second, everything that brakes folded away, the sail in its groove.
    dart = animkit.Clip(0.3333, 14)
    animkit.yaw_wave(dart, [("body", -1.2, 0), ("rear", 4.4, 40), ("tail", 13.0, 90), ("caudal_fin", 17.0, 155)])
    fold(dart)
    sail(dart, 0.05)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.8, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 4.0 * UNIT - AXIS + 0.9 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold(flop, pectorals=(-1,))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    sail(flop, 0.35)
    clips["flop"] = flop

    # Holds the mouth open and throws up the sail, which steadies the head for the blow; the game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (22, 0, 0))
    sail(gape, 1.0)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.45)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
