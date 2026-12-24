"""Bowfin (Amia calva): model, texture and animations.

    python tools/species/bowfin.py            writes the assets, with a second texture for the male
    python tools/species/bowfin.py --layout   writes a texture that shows the layout instead

A fish of 55 cm total length at real size: 16 units to the block, so 8.8 units from the tip of the snout
to the tip of the tail. All lengths below are per cent of that total length: `d` behind the snout, `h`
above the lowest point of the belly, which lies at y = 0.2. Proportions are measured on photographs of
swimming fish from the side: head 25, greatest depth 17.5, eye at 7.2, corner of the mouth at 11.4, dorsal
fin from 35.5 to 80, anal fin from 60.5 to 67.5, pelvic fins at 45.5, tail stalk 10.3 deep. The flesh of
the tail ends slanting, further back above than below, but the fin on it is round.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bowfin"
WIDTH, HEIGHT = 512, 256
DENSITY = 50        # texels per unit: a texel is about 1.25 mm of fish
EYE_DENSITY = 92
LENGTH = 8.8
U = LENGTH / 100
BELLY = 0.2


def z(d):
    return np.asarray(d, float) * U - LENGTH / 2


def y(h):
    return BELLY + np.asarray(h, float) * U


def place(points):
    """Points (d, x, h) in per cent as points of the model."""
    return np.array([(x * U, y(h), z(d)) for d, x, h in points])


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (20.0, 15.9, 0.5, 7.2),
    (26.0, 16.7, 0.3, 7.4),
    (35.0, 17.4, 0.0, 7.5),
    (42.0, 17.6, 0.0, 7.3),
    (50.0, 17.5, 0.5, 6.8),
    (58.0, 17.1, 1.7, 5.9),
    (67.0, 16.4, 3.2, 4.6),
    (74.0, 15.6, 4.1, 3.5),
    (80.0, 14.8, 4.5, 2.5),
    (90.0, 14.8, 4.5, 2.5),
])
JOINTS = (48.0, 67.0, 80.0)     # body | rear | tail | caudal fin
AXIS = 9.65                     # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly a cylinder.
BODY_SHAPE = [(0.42, 0.045), (0.78, 0.175), (0.97, 0.35), (1.00, 0.55), (0.85, 0.785), (0.48, 0.950)]
TAIL_SHAPE = [(0.45, 0.045), (0.78, 0.160), (0.96, 0.34), (1.00, 0.54), (0.86, 0.780), (0.52, 0.945)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. A massive bony head, evenly domed from
# side to side, with a blunt snout. The eye sits on the flat between the points 2 and 3.
HEAD = [
    [(0.7, 0.0, 8.6), (0.75, 1.5, 8.5), (1.0, 2.6, 8.05), (1.4, 3.3, 7.1), (1.5, 3.45, 6.35), (1.5, 3.4, 5.75), (0.7, 1.9, 5.7), (0.0, 0.0, 5.7)],
    [(3.6, 0.0, 10.6), (3.6, 2.2, 10.4), (3.6, 3.9, 9.5), (3.6, 4.75, 7.6), (3.6, 4.95, 6.6), (3.6, 4.8, 5.45), (3.6, 2.4, 5.4), (3.6, 0.0, 5.4)],
    [(8.2, 0.0, 12.7), (8.2, 2.9, 12.5), (8.2, 4.95, 11.5), (8.2, 6.0, 8.7), (8.2, 6.25, 6.7), (8.2, 6.0, 4.55), (8.2, 3.0, 4.5), (8.2, 0.0, 4.5)],
    # corner of the mouth, behind the eye: the last points are the throat
    [(11.4, 0.0, 13.9), (11.4, 3.2, 13.7), (11.4, 5.5, 12.5), (11.4, 6.6, 9.4), (11.4, 6.85, 6.9), (11.4, 6.5, 3.9), (11.4, 4.4, 1.9), (11.4, 0.0, 1.1)],
    # edge of the preopercle, sweeping forward to the throat; behind it a dip
    [(15.4, 0.0, 15.0), (15.5, 3.4, 14.75), (15.9, 6.0, 13.4), (16.4, 7.35, 10.3), (16.4, 7.55, 7.5), (15.6, 7.0, 3.9), (14.2, 4.6, 1.4), (13.2, 0.0, 0.8)],
    [(16.6, 0.0, 15.3), (16.7, 3.45, 15.0), (17.1, 6.05, 13.6), (17.6, 7.3, 10.4), (17.6, 7.45, 7.6), (16.8, 6.9, 3.9), (15.2, 4.6, 1.3), (14.2, 0.0, 0.7)],
    # rear edge of the gill cover, a wide even curve
    [(22.4, 0.0, 16.3), (22.7, 3.5, 15.9), (23.9, 6.4, 14.2), (25.2, 7.75, 11.2), (25.5, 7.95, 8.0), (24.2, 7.35, 4.4), (21.2, 4.6, 1.2), (19.2, 0.0, 0.5)],
]
STEP = (0.0, 0.0, 0.35, 0.60, 0.70, 0.60, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 10, 12, 14
EYE = dict(d=7.0, h=9.7, radius=1.25)  # per cent
EYE_RIM = 1.16
EYE_SIZE = int(np.ceil(EYE["radius"] * U * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. As long as the upper.
JAW = [(0.3, 2.7, 5.75, 4.4), (3.6, 4.7, 5.45, 2.9), (8.2, 5.95, 4.6, 1.75), (12.2, 6.15, 3.65, 0.85)]
JAW_PIVOT = (11.6, 4.1)
GAPE = 26

# The maxilla, the plate that widens along the upper jaw and ends round behind the eye: d, h and how far it stands out.
MAXILLA = [((3.0, 6.3, 0.0), (3.0, 5.5, 0.0)), ((7.6, 7.2, 0.30), (7.6, 4.5, 0.25)), ((11.2, 7.3, 0.55), (11.2, 3.6, 0.45)), ((12.6, 5.6, 0.45),)]

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (396, 2), "dorsal": (2, 136), "anal": (260, 136), "jaw": (396, 112), "pectoral": (2, 202), "pelvic": (76, 202),
          "eye": (142, 202), "mouth": (176, 202), "gills": (186, 202), "nostril": (196, 202)}
PATCH = 6       # side of the plain patch
THROAT = 24     # height of the patch with the lining of the mouth


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth and its end behind the corner."""
    return np.interp(d, [1.3, 3.6, 8.2, 11.4, 13.0], [5.75, 5.45, 4.55, 3.9, 3.6])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return place([(d, fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [place(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.1 * U, 0.0)], axis=1)
    # the flesh of the tail ends in a rounded edge on the fin, further back in its upper half
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(AXIS) + (end[:, 1] - y(AXIS)) * 0.95
    end[:, 2] += np.array((2.0, 3.0, 3.8, 3.9, 3.4, 2.2, 1.0, 0.3)) * U
    return [
        *head,
        shoulder,
        section([32.0, 32.2, 32.8, 33.2, 33.2, 32.6, 31.0, 30.0], BODY_SHAPE),
        section(40.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(74.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def long_fin(first, last, count, heights, leans, down=False):
    """Rays of a fin: from the back or belly, `heights` tall and `leans` backwards, both over 0..1 of its base."""
    share, way = np.linspace(0, 1, count), -1 if down else 1
    rays = []
    for at, height, lean in zip(share, np.interp(share, *heights), np.interp(share, *leans)):
        d = first + (last - first) * at
        h = float(bot(d) if down else top(d))
        rays.append(((float(z(d)), float(y(h))), (float(z(d + lean)), float(y(h + way * height)))))
    return rays


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (z, y)."""
    # 48 soft rays of nearly one height; the last ones make a rounded corner that hangs free over the tail stalk.
    dorsal = long_fin(35.5, 80.0, 48, ([0, 0.02, 0.06, 0.15, 0.70, 0.92, 0.97, 1], [1.4, 2.9, 4.0, 4.8, 5.1, 5.0, 4.2, 2.6]), ([0, 0.1, 0.6, 0.9, 1], [1.4, 2.2, 2.8, 3.4, 4.2]))
    anal = long_fin(60.5, 67.5, 11, ([0, 0.15, 0.45, 0.75, 1], [3.2, 5.0, 5.7, 5.1, 3.0]), ([0, 0.5, 1], [2.2, 4.2, 5.4]), down=True)
    # Tail fin: a broad fan with a round edge. Its lower rays spring further forward than the upper ones.
    edge = [(85.0, 6.4), (88.5, 8.2), (92.0, 8.9), (95.3, 8.3), (97.9, 6.3), (99.5, 3.4), (100.0, 0.4), (99.5, -2.8), (98.0, -5.6), (95.4, -7.9), (92.0, -9.1), (88.2, -9.2), (84.8, -8.0)]
    tips = along_contour([(d, AXIS + h) for d, h in edge], 19)
    foot = [(d, AXIS + h) for d, h in zip(np.linspace(81.2, 79.2, 19), np.linspace(4.7, -4.7, 19))]
    caudal = [((float(z(b[0])), float(y(b[1]))), (float(z(t[0])), float(y(t[1])))) for b, t in zip(foot, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q. All are round.
    def paired(root, contour, count):
        return [((0.0, q * U), (p * U, r * U)) for q, (p, r) in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.6, [(5.0, 3.0), (7.4, 3.6), (9.3, 3.1), (10.5, 1.7), (10.8, 0.0), (10.2, -1.9), (8.6, -3.3), (6.4, -3.8), (4.2, -3.2)], 13)
    pelvic = paired(1.1, [(4.6, 2.1), (6.6, 2.4), (8.0, 1.7), (8.5, 0.2), (7.9, -1.3), (6.3, -2.3), (4.2, -2.3)], 8)
    return {
        "dorsal": Strip(dorsal, [35.2, 38.5, JOINTS[0], 57.0, JOINTS[1], 76.0, 81.0, 85.5]),
        "anal": Strip(anal, [59.8, 64.0, 69.0, 74.0], down=True),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.055, embed=0.20),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], pad=0.055, embed=0.15),
        "pelvic": Fin(pelvic, [0, 3, 5, 7], pad=0.055, embed=0.15),
    }


class Strip:
    """A long fin on the midline, cut into upright quads. The cuts between two bones lie on the axis about
    which the body bends there, so the fin stays whole however far it bends."""

    def __init__(self, rays, cuts, down=False, pad=0.045, embed=0.20):
        self.rays, self.cuts = np.asarray(rays, float), list(cuts)
        way = -1 if down else 1
        outline = np.concatenate([self.rays[:1, 0], self.rays[:, 1], self.rays[-1:, 0]])
        self.at = np.array([float(z(d)) for d in cuts])
        # On the texture the foot of the fin runs level, although the back slopes: that saves room.
        self.foot = np.array([float(y(bot(d) if down else top(d))) for d in cuts])
        self.inner = self.foot - way * embed
        above = way * (outline[:, 1] - np.interp(outline[:, 0], self.at, self.foot))
        where = np.concatenate([np.linspace(a, b, 21) for a, b in zip(self.at, self.at[1:])])
        profile = np.max([np.where((where - a) * (where - b) <= 0, ha + (hb - ha) * (where - a) / (b - a + 1e-9), 0)
                          for a, b, ha, hb in zip(outline[:, 0], outline[1:, 0], above, above[1:])], axis=0)
        outer = np.full(len(cuts), 0.06)
        for _ in range(40):  # push the outer edge out, where it is needed most, until the whole outline lies inside
            for i in range(len(cuts) - 1):
                here = slice(21 * i, 21 * (i + 1))
                over = profile[here] + pad - np.interp(where[here], self.at, outer)
                most = int(np.argmax(over))
                if over[most] > 1e-4:
                    pull = np.array([1 - most / 20, most / 20])
                    outer[i:i + 2] += over[most] * pull / np.sum(pull ** 2)
        self.outer = self.foot + way * outer
        self.root = self.rays[:, 0] - (0, way * embed)
        self.high = float(np.max([self.inner - self.foot, self.outer - self.foot]))

    def add_to(self, model, bones, island):
        """`bones`: name and front end of each part of the fin."""
        for i, (a, b) in enumerate(zip(self.at, self.at[1:])):
            bone = [name for name, _, d in bones if d <= self.cuts[i] + 0.5][-1]
            # A part reaches a little into the one before it, which hides the seam when the fin leans or folds.
            lap = a - 0.06 if self.cuts[i] in JOINTS else a
            slope = lambda line: line[i] + (line[i + 1] - line[i]) * (lap - a) / (b - a)
            quad = [(lap, slope(self.inner)), (b, self.inner[i + 1]), (b, self.outer[i + 1]), (lap, slope(self.outer))]
            model.mesh(bone).add([(0, q, p) for p, q in quad], [self.pixel(p, q, LAYOUT[island]) for p, q in quad], outward=(-1, 0, 0), island=island, attrs=quad)

    def pixel(self, p, q, corner):
        return corner[0] + 1 + (p - self.at[0]) * DENSITY, corner[1] + 1 + (self.high - q + np.interp(p, self.at, self.foot)) * DENSITY


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place([(25.8, 6.4, 4.4)])[0]
PECTORAL_ALONG = unit([0.66, -0.26, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place([(45.5, 3.0, 1.0)])[0]
PELVIC_ALONG = unit([0.40, -0.34, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 1, 0]), PELVIC_ALONG))

# Name, parent and front end of the parts of the fins on the midline. The dorsal fin has a part on each part of the body.
DORSAL_BONES = [("dorsal_fin_1", "body", 35.2), ("dorsal_fin_2", "rear", JOINTS[0]), ("dorsal_fin_3", "tail", JOINTS[1])]
ANAL_BONES = [("anal_fin", "rear", 59.8)]
DORSAL_NODES = (35.2, JOINTS[0], JOINTS[1], 81.0)


def middle_of(name, front):
    """Where a fin on the midline turns: each part of the dorsal fin about its middle, so that a wave can run along it."""
    names = [bone for bone, _, _ in DORSAL_BONES]
    return sum(DORSAL_NODES[names.index(name):][:2]) / 2 if name in names else front


def on_skin(loft, corner, d, h):
    """The point of the right side of the head at this place, and where it lies on the texture."""
    lines = []
    for i in range(1, 5):
        ring, height = loft.rings[i], float(y(h))
        k = next(k for k in range(2, LIP) if ring[k + 1, 1] <= height or k == LIP - 1)
        share = (ring[k, 1] - height) / (ring[k, 1] - ring[k + 1, 1])
        lines.append([line[k] + (line[k + 1] - line[k]) * share for line in (ring, loft.flat[i])])
    i = next(i for i in range(3) if lines[i + 1][0][2] >= z(d) or i == 2)
    (a, uv_a), (b, uv_b) = lines[i:i + 2]
    share = (float(z(d)) - a[2]) / (b[2] - a[2])
    return a + (b - a) * share, uv_a + (uv_b - uv_a) * share + corner


def add_maxilla(body, loft, corner):
    """A plate on the upper jaw that rises from the skin towards its rear end. It shows the skin that it covers."""
    def corners(place_):
        point, uv = on_skin(loft, corner, *place_[:2])
        return point, point + (place_[2] * U, 0, 0), uv
    (a, b), (c, d), (e, f), (g,) = [[corners(p) for p in pair] for pair in MAXILLA]
    for side in (1, -1):
        for plate in ((a, c, d, b), (c, e, f, d), (e, g, f)):
            body.add([p[1] * (side, 1, 1) for p in plate], [p[2] for p in plate], outward=(side, 0, 0), island="skin", mirrored=True)
        for (p, q), outward in (((c, e), (0, 1, 0)), ((e, g), (0, 1, 1)), ((g, f), (0, -1, 1))):
            body.add([v * (side, 1, 1) for v in (p[1], q[1], q[0] - (0.03, 0, 0), p[0] - (0.03, 0, 0))], [p[2], q[2], q[2], p[2]], outward=outward, island="skin", mirrored=True)


def add_nostrils(body):
    """The two short tubes on the tip of the snout, three-sided."""
    px, py = LAYOUT["nostril"]
    root, tip = place([(1.5, 1.7, 7.0)])[0], place([(-0.1, 2.0, 6.95)])[0]
    ring = np.array([(0.0, 0.36, 0), (0.34, -0.22, 0), (-0.34, -0.22, 0)]) * U
    for side in (1, -1):
        for j in range(3):
            a, b = ring[j], ring[(j + 1) % 3]
            body.add([p * (side, 1, 1) for p in (root + a, root + b, tip + 0.8 * b, tip + 0.8 * a)],
                     [(px + 1.5, py + 4.5), (px + 4.5, py + 4.5), (px + 4.5, py + 1.5), (px + 1.5, py + 1.5)], outward=(a + b) * (side, 1, 1), island="nostril")
        body.add([(tip + 0.8 * a) * (side, 1, 1) for a in ring], [(px + 1.5, py + 1.2), (px + 4.5, py + 1.2), (px + 3, py + 1.4)], outward=(0, 0, -1), island="nostril")


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(9)), 0))
    body = model.bone("body", "root", (0, float(y(9)), float(z(32))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(JAW_PIVOT[1])), float(z(JAW_PIVOT[0]))))
    for bones, outline in ((DORSAL_BONES, top), (ANAL_BONES, bot)):
        for name, parent, front in bones:
            d = middle_of(name, front)
            model.bone(name, parent, (0, float(y(outline(d))), float(z(d))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)]

    def lining(points):
        """The lining of the mouth: pale behind the lips, dark towards the throat."""
        px, py = LAYOUT["mouth"]
        return [(px + PATCH / 2 + (0.8 if i % 2 else -0.8), py + 1.5 + (THROAT - 3) * np.clip((p[2] + LENGTH / 2) / U / 12.5, 0, 1)) for i, p in enumerate(points)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:    # palate and back of the mouth
            mesh.add(points, lining(points), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            if STEP[k] + STEP[k + 1] > 0.3:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.11 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.78, 0.89, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor rises to a tongue, which
    # closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 1.2 if d < 0.5 else 0.0
        return place([(d, 0, lip + (0.0 if sweep else 0.8)), (d + sweep, w, lip), (d + sweep, 0.93 * w, chin + 0.46 * depth), (d + 0.6 * sweep, 0.62 * w, chin + 0.10 * depth), (d + 0.7 * sweep, 0, chin)])
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, lining(points), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: a low eight-sided dome on the flat beside the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, float(y(EYE["h"])), float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * U * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    outer, inner = circle(EYE_RIM, -0.018), circle(0.70, 0.055)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    add_maxilla(body, loft, corner)
    add_nostrils(body)

    # Fins.
    parts = fins()
    parts["dorsal"].add_to(model, DORSAL_BONES, "dorsal")
    parts["anal"].add_to(model, ANAL_BONES, "anal")
    parts["caudal"].add_to(caudal, (0, 0, 0), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(blunt(loft), corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=[(point, uv) for point, uv, _ in circle(EYE_RIM, 0.044)[::2]], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def blunt(loft):
    """The skin for afar: the snout ends in a small blunt ring, so that the lower jaw drawn from it is as long as the upper."""
    plain = Loft(loft.rings, DENSITY, anchor=WIDEST)
    plain.flat = loft.flat
    plain.rings[0] = place([(0.2, 0.0, 8.0), (0.2, 1.2, 7.9), (0.2, 2.0, 7.6), (0.2, 2.5, 6.8), (0.2, 2.6, 6.3), (0.2, 2.5, 5.75), (0.2, 1.4, 5.7), (0.2, 0.0, 5.7)])
    return plain


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.70, 0.82, 0.91, 1.00],
                 [(70, 67, 38), (76, 72, 40), (86, 81, 45), (114, 105, 58), (136, 123, 71), (154, 140, 86), (178, 167, 111), (202, 197, 143), (214, 214, 168), (216, 218, 178)])
DARK = (44, 40, 24)
SCALE = (4.0, 4.0)  # texels: about 65 scales along the flank, as counted on the species


def FORM(k):
    """Brightness round the girth. It runs against the light of the game, which leaves the flank darkest, so that
    the facets do not show as stripes along the whole fish."""
    return np.interp(k, [0.0, 0.6, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0],
                     [0.92, 0.98, 1.02, 1.05, 1.06, 1.30, 1.36, 1.62, 1.62, 1.62, 1.56, 1.46, 1.16, 1.04])


def lit(colour, k):
    """The painted form. Where it would overexpose a colour, the hue is kept and not the brightness."""
    colour = colour * FORM(k)[..., None]
    return colour * np.minimum(1, 250 / np.maximum(colour.max(axis=-1), 1))[..., None]


def net(d, t):
    """Strength 0..1 of the dark net on the flank: wavy upright bars that run into one another, closest and
    strongest on the hind body, lost in the dark of the back and in the pale of the belly."""
    lean = 5.0 * np.abs(t - 0.42)       # the bars bend like a wide arrow head
    bend = 2.6 * (noise(d * 0.22, t * 7, 21) - 0.5) + 1.3 * (noise(d * 0.6, t * 16, 22) - 0.5)
    bars = np.abs(np.mod((d + lean + bend) / 3.1, 1) - 0.5) * 2         # 0 in the middle of a bar
    ties = np.abs(noise(d * 0.42, t * 13, 23) - 0.5) * 2                # the threads between them
    dark = np.maximum(step(0.52, 0.30, bars), 0.8 * step(0.20, 0.07, ties))
    dark *= step(0.12, 0.35, noise(d * 0.45, t * 9, 24))                # broken here and there
    return dark * np.interp(d, [22, 34, 52, 80], [0.35, 0.60, 0.92, 1.0]) * step(0.10, 0.24, t) * step(0.84, 0.62, t - 0.10 * step(60, 78, d))


def tail_bars(d, h):
    """The dark bars of the tail fin and its base: bowed like its edge."""
    way = np.hypot(d - 70.0, (h - AXIS) * 1.05) + 1.5 * (noise(h * 0.45, d * 0.3, 33) - 0.5)
    return step(0.50, 0.28, np.abs(np.mod(way / 3.3, 1) - 0.5) * 2) * step(0.12, 0.32, noise(h * 0.5, d * 0.45, 34))


# The spot at the upper base of the tail fin: d, h, radius.
SPOT = (82.4, 12.6, 1.15)


def paint_spot(colour, d, h, male):
    """Bold and black with a bright ring on the male, no more than a smudge on the female."""
    off = np.hypot(d - SPOT[0], h - SPOT[1]) / SPOT[2]
    if not male:
        return mix(colour, (40, 36, 24), 0.55 * step(1.0, 0.55, off))
    colour = mix(colour, (238, 164, 44), 0.95 * step(1.72, 1.50, off))
    return mix(colour, (14, 13, 12), step(1.12, 0.98, off))


def paint_skin(mask, attrs, male):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, h, d = x / U, (h - BELLY) / U, (d + LENGTH / 2) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    centre_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_d, scale_t = np.where(whole, d[centre_y, centre_x], d), np.where(whole, t[centre_y, centre_x], t)

    wave = 0.06 * (noise(d * 0.2, t * 3, 1) - 0.5) + 0.03 * (noise(d * 0.6, t * 6, 2) - 0.5)
    pale = t - 0.14 * step(56, 80, d) * step(0.5, 0.95, t)      # the tail stalk is less pale below
    colour = ramp(np.clip(pale + wave * step(0.2, 0.5, t), 0, 1), *BACK_TO_BELLY)
    colour = mix(colour, (150, 118, 62), 0.30 * step(45, 80, d) * step(0.25, 0.45, t) * step(0.95, 0.7, t))    # warmer towards the tail
    colour = lit(colour, k)

    # The net follows whole scales for the greater part: its edges step with them.
    dark = 0.35 * net(d, t) + 0.65 * net(scale_d, scale_t)
    colour = mix(colour, np.array(DARK) * np.interp(k, [1, 3, 5], [1.0, 1.35, 1.35])[..., None], 0.66 * dark)

    # Scales: each a little different, with a dark rear edge.
    scaled = step(0.97, 0.85, t) * step(82.0, 80.0, d)
    chance = paintkit.cell_random(column, row, 5)
    edge = np.hypot((cx - 0.10) * 1.0, (cy - 0.5) * 1.05)
    colour *= (1 + scaled * (0.13 * (chance - 0.5) - 0.13 * step(0.66, 0.84, edge)))[..., None]
    # The lateral line: a small pale pore on every scale of one row.
    line_row = np.floor(np.median(ys[mask & (np.abs(k - 3.30) < 0.06)]) / SCALE[1])
    pore = (d > 27) & (d < 80) & (row == line_row) & (np.abs(cx - 0.5) < 0.2) & (np.abs(cy - 0.5) < 0.25)
    colour = mix(colour, (178, 164, 112), 0.30 * pore)

    # On the tail the skin takes on the colour of the fin, whose rays spring from its edge.
    blade = step(79.5, 82.5, d + 0.05 * (h - AXIS))
    fin = np.array(TAIL[1], float) * np.interp(k, [0, 1, 2, 3, 5, 7], [1.0, 1.0, 1.0, 1.12, 1.12, 1.0])[..., None]
    colour = mix(colour, fin, 0.85 * blade)
    colour = mix(colour, DARK, 0.62 * blade * tail_bars(d, h))
    colour = paint_spot(colour, d, h, male)

    colour *= (1 - 0.22 * (t < 0.022) * (d > 35.3) * (d < 80.0))[..., None]
    # a black shade on the shoulder, just behind the gill cover
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (30, 28, 20), 0.62 * step(0.40, 0.05, behind) * step(0.8, 1.6, k) * step(4.6, 3.2, k))
    colour *= (1 - 0.30 * step(0.22, 0.03, behind) * step(3.0, 4.0, k) * step(6.8, 5.8, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# Dark stripes of the head: points (d, h), their half widths and their strength.
STRIPES = [
    ([(1.2, 7.2), (3.6, 8.5), (6.0, 9.4)], [0.35, 0.5, 0.6], 0.50),                                                         # snout to eye
    ([(8.0, 10.1), (11.0, 10.6), (15.0, 11.0), (19.0, 11.1), (24.6, 10.8)], [0.55, 0.70, 0.85, 0.85, 0.80], 0.56),           # behind the eye
    ([(8.0, 8.8), (10.5, 8.2), (13.5, 7.5), (17.0, 7.0), (20.5, 6.8), (24.8, 6.6)], [0.40, 0.60, 0.75, 0.75, 0.65, 0.5], 0.44),  # over the cheek
]


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Bare bone under thin skin, without scales: dark olive above, dark stripes behind the eye with pale ones
    between them, a cream throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)
    ragged = 0.7 * (noise(bd * 0.6, bh * 0.6, 17) - 0.5) + 0.4 * (noise(bd * 1.4, bh * 1.4, 18) - 0.5)
    # Colour by height within the head: on the upper jaw there is no throat below.
    lowest = np.interp(d, [0, 8.2, 11.4, 15, 25], [2.6, 1.6, 1.1, 0.7, 0.3])
    highest = np.interp(d, [0, 3.6, 8.2, 11.4, 15.4, 25], [8.4, 10.6, 12.7, 13.9, 15.0, 16.6])
    share = np.clip((highest - h) / (highest - lowest), 0, 1)
    head = ramp(share, [0.0, 0.18, 0.30, 0.46, 0.60, 0.74, 0.88, 1.0],
                [(76, 70, 40), (80, 74, 42), (96, 88, 50), (124, 112, 66), (146, 132, 82), (172, 160, 110), (206, 202, 154), (218, 218, 178)])
    head *= (1 + 0.20 * (0.6 * noise(bd * 0.6, bh * 0.7, 12) + 0.4 * noise(bd * 1.3, bh * 1.5, 13) - 0.5))[..., None]
    # The crown: worn darker and paler patches on the skull plates, a seam along the middle.
    head *= (1 - 0.16 * step(0.50, 0.68, noise(bd * 0.45, np.abs(x) * 0.6 + 40, 15)) * step(2.2, 1.7, k))[..., None]
    head *= (1 - 0.16 * (np.abs(x) < 0.16) * (d > 5) * (k < 1))[..., None]
    head = lit(head, k)
    side = step(1.75, 2.15, k)

    # The stripes with their pale edges.
    for points, half, strength in STRIPES:
        dist, where = paintkit.polyline_distance(d, h + ragged, points)
        width = np.interp(where, np.linspace(0, 1, len(half)), half)
        ahead = (d > points[0][0] - 0.3) * (d < points[-1][0] + 0.8)
        head = mix(head, (222, 206, 144), 0.26 * (points[0][0] > 7) * ahead * step(width + 1.0, width + 0.4, dist) * step(1.9, 2.2, k))
        head = mix(head, (46, 41, 25), strength * step(width + 0.30, width - 0.10, dist) * ahead * step(1.72, 1.95, k))

    # Preopercle and gill cover: a pale rim, a dark crease behind it, fine lines that spread over the plate.
    rim = PREOPERCLE - ring
    crease = step(0.10, 0.45, -rim) * step(1.35, 0.9, -rim)
    head = mix(head, (206, 188, 128), 0.28 * side * step(0.12, 0.04, np.abs(rim)))
    head *= (1 - 0.26 * side * crease)[..., None]
    plate = step(1.05, 1.25, ring - PREOPERCLE) * side
    spread = np.degrees(np.arctan2(h - 11.5, d - 15.5))
    head *= (1 - 0.09 * plate * (np.mod(spread / 13, 1) < 0.35) * (h > 3.5))[..., None]
    # dark membrane along the rear edge
    head = mix(head, (56, 48, 30), 0.60 * step(GILL_RING - 0.16, GILL_RING - 0.10, ring) * step(1.8, 2.4, k) * step(5.4, 4.6, k))
    # branchiostegal rays under the cover
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.25, PREOPERCLE + 1.50, PREOPERCLE + 1.72)])
    head *= (1 - 0.12 * step(0.07, 0.03, fold) * step(4.9, 5.4, k) * step(6.9, 6.3, k))[..., None]

    # The maxilla: a paler plate with a dark outline; the cleft runs under it to the corner.
    upper = np.interp(d, [2.6, 7.6, 11.2, 12.7], [6.3, 7.2, 7.3, 5.6])
    lower = np.interp(d, [11.0, 11.2, 12.7], [0.0, 3.6, 5.6])
    on = (d > 2.6) & (d < 12.7) & (h < upper) & (h > lower) & (k > 2.5)
    head = mix(head, np.array((186, 170, 118)) * np.interp(k, [2.9, 3.1], [0.9, 1.0])[..., None], 0.50 * on)
    head = mix(head, (62, 53, 33), 0.55 * on * (np.minimum(upper - h, np.where(d > 11.2, h - lower, 9)) < 0.27))
    head = mix(head, (222, 208, 160), 0.45 * (d < 11.0) * (h - mouth(d) > 0.26) * (h - mouth(d) < 0.62) * (k > 2.9))
    head = mix(head, (50, 34, 26), 0.80 * (d > 1.3) * (d < 11.6) * (np.abs(h - mouth(d)) < 0.23) * (k > 3.9))

    # The eye sits in a dark ring.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    return mix(head, (48, 43, 27), 0.60 * step(1.60, 1.20, socket) * (k > 1.8))


def paint_jaw(attrs):
    """Cream with dusky clouds along the side; between the two halves, below, lies the bony gular plate."""
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, d = x / U, (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.25, 2.0, 2.7, 3.3, 4.0], [(178, 160, 114), (202, 184, 130), (226, 212, 154), (222, 216, 168), (214, 214, 174), (214, 214, 176)])
    colour = mix(colour, (86, 74, 46), 0.48 * step(3.4, 2.2, k) * step(11.0, 8.0, d) * step(0.48, 0.66, noise(d * 0.55, k * 1.8, 6)))
    colour = mix(colour, (104, 92, 56), 0.55 * step(3.0, 1.0, d) * step(4.4, 2.6, k))
    colour *= (1 + 0.10 * (noise(d * 1.0, k * 3, 7) - 0.5))[..., None]
    wide = 2.3 * np.sqrt(np.clip(1 - ((d - 7.0) / 4.4) ** 2, 0, 1))
    colour = mix(colour, (140, 130, 88), 0.65 * (np.abs(np.abs(x) - wide) < 0.24) * (k > 2.6) * (wide > 0))
    return mix(colour, (112, 80, 56), 0.55 * (k < 1.16))


def paint_eye(attrs):
    """Brown iris, a thin golden ring round a large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"] / U, attrs[..., 1] / EYE["radius"] / U
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(132, 100, 48), (104, 80, 42), (72, 58, 34)])
    colour = np.where((radius < 0.68)[..., None], (206, 168, 84), colour)
    colour = np.where((radius < 0.54)[..., None], (12, 11, 13), colour)
    colour = np.where((radius > 0.97)[..., None], (40, 35, 23), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (240, 238, 228), colour)
    return colour, np.ones(radius.shape, bool)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.root if isinstance(fin, Strip) else fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


RAY = 0.0125    # half the width of a painted ray, in units

TAIL = [(92, 78, 46), (104, 90, 54), (112, 96, 58), (96, 78, 48), (70, 56, 36)]
AMBER = [(112, 100, 58), (166, 146, 86), (178, 152, 92), (160, 128, 78), (136, 104, 64)]
GREEN = [(84, 116, 66), (84, 152, 94), (88, 174, 112), (76, 160, 108), (60, 128, 88)]


def paint_dorsal(m, p):
    """Olive membrane with two dark bands along the whole fin, between fine pale rays."""
    d = (p + LENGTH / 2) / U
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [(76, 74, 42), (112, 106, 62), (120, 110, 66), (92, 80, 48)])
    colour *= (1 + 0.14 * (noise(d * 0.4, m.along * 3, 41) - 0.5))[..., None]
    wave = 0.05 * (noise(d * 0.35, 0 * d + 2.5, 42) - 0.5)
    band = np.maximum(step(0.13, 0.07, np.abs(m.along - 0.30 + wave)), step(0.12, 0.06, np.abs(m.along - 0.80 + wave)))
    colour = mix(colour, (45, 44, 27), 0.66 * band)
    colour = mix(colour, (176, 166, 112), 0.42 * (m.ray < RAY) * (m.along > 0.08))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_fan(m, seed, ground, line, strength, branch=0.45, bands=()):
    """A fan of fine lines: the rays and, further out, their branches."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.93, 1.0], ground)
    colour *= (1 + 0.12 * (noise(m.position * 16, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch)
    colour = mix(colour, line, strength * ((m.ray < RAY) | twig))
    for at in bands:
        off = np.abs(m.along - at - 0.02 * np.sin(m.cell * 1.7))
        colour = mix(colour, (58, 50, 30), 0.34 * (off < 0.045))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_caudal(m, p, q, male):
    d, h = (p + LENGTH / 2) / U, (q - BELLY) / U
    colour, alpha = paint_fan(m, 31, TAIL, (150, 130, 84), 0.32, 0.35)
    if male:    # the green of the breeding season runs into the lower rays
        colour = mix(colour, (66, 138, 98), 0.55 * step(0.72, 0.95, m.position) * step(0.1, 0.4, m.along))
    colour = mix(colour, DARK, 0.62 * tail_bars(d, h) * step(1.0, 0.86, m.along))
    return paint_spot(colour, d, h, male), alpha


def painters(male):
    ground, line = (GREEN, (34, 86, 62)) if male else (AMBER, (98, 80, 46))
    lower = lambda seed: lambda m, p, q: paint_fan(m, seed, ground, line, 0.50, 0.5, () if male else (0.45, 0.68))
    return {"dorsal": lambda m, p, q: paint_dorsal(m, p), "caudal": lambda m, p, q: paint_caudal(m, p, q, male),
            "anal": lower(51), "pectoral": lower(61), "pelvic": lower(71)}


def paint(model, parts, male=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, male)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("gills", (58, 46, 34)), ("nostril", (168, 136, 84))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour[py:py + 2, px:px + PATCH] = (206, 180, 122)     # pale rim of the tubes
    px, py = LAYOUT["mouth"]
    colour[py:py + THROAT, px:px + PATCH] = ramp(np.linspace(0, 1, THROAT), [0.10, 0.20, 0.50, 1.0], [(128, 104, 72), (206, 164, 140), (186, 122, 108), (84, 46, 42)])[:, None]
    alpha[py:py + THROAT, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in painters(male).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
        fin_alpha &= within(p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, share, anal):
    """Lowers the dorsal and the anal fin to a share of their height. The back slopes, so each part of the dorsal
    fin is also turned a little, which keeps its foot on the back and its edge whole."""
    for (name, _, _), front, back in zip(DORSAL_BONES, DORSAL_NODES, DORSAL_NODES[1:]):
        slope = float((top(back) - top(front)) / (back - front))
        clip.hold(name, "scale", (1, share, 1))
        clip.hold(name, "rotation", (np.degrees(np.arctan(slope) - np.arctan(slope * share)), 0, 0))
    clip.hold("anal_fin", "scale", (1, anal, 1))


def ripple(clip, reach, waves=1.0, cycles=1, lag=0.0):
    """The wave with which a bowfin swims while its body is still. It runs backwards along the dorsal fin, `reach`
    per cent to each side at the edge. Each part leans and turns so that its edge meets that of the next one."""
    edge = lambda phase, d: reach * animkit.sine(phase, cycles, lag + 360 * waves * (d - DORSAL_NODES[0]) / (DORSAL_NODES[-1] - DORSAL_NODES[0]))
    for (name, _, _), front, back in zip(DORSAL_BONES, DORSAL_NODES, DORSAL_NODES[1:]):
        clip.rotate(name, lambda phase, a=front, b=back: (0, np.degrees(np.arctan((edge(phase, b) - edge(phase, a)) / (b - a))),
                                                          np.degrees(np.arctan((edge(phase, a) + edge(phase, b)) / 2 / 5.0))))


def animations():
    clips = {}

    # It hangs still in the water and lets waves run along its dorsal fin; the pectorals scull in turn, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("rear", 0.6, 0), ("tail", 1.1, 60), ("caudal_fin", 3.0, 120)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 1, l + 80), s * (-2 + 13 * animkit.sine(phase, 1, l)), s * 10 * animkit.sine(phase, 1, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 3 * animkit.sine(phase, 1, l + 60)))
    ripple(idle, 2.0, cycles=2)
    idle.rotate("anal_fin", lambda phase: (0, 4 * animkit.sine(phase, 1, 200), 0))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Even beats of the thick tail, not quite two a second; the dorsal fin follows with a slight wave.
    swim = animkit.Clip(0.6, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 5.5, 45), ("tail", 8.5, 110), ("caudal_fin", 11.5, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 6, s * (2 + 2 * animkit.sine(phase, 1, 60))))
    ripple(swim, 0.8, lag=130)
    swim.rotate("anal_fin", lambda phase: (0, 4 * animkit.sine(phase, 1, 100), 0))
    clips["swim"] = swim

    # The burst: the hind half whips, the dorsal fin folds down, the paired fins lie against the body.
    dart = animkit.Clip(0.2, 10)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 40), ("tail", 17.0, 100), ("caudal_fin", 19.0, 160)])
    fold(dart, 0.45, 0.70)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 36, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 20, 0))
    clips["dart"] = dart

    # Out of the water, on its side: two bursts in which head and tail lift and slap back, then a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.11 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -18), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold(flop, 0.55, 0.70)
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_DROP = float(7.9 * U - y(9))     # the fish then lies on its flank at the height of its feet


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, every.min(axis=0).round(1), every.max(axis=0).round(1))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1.5, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}_male.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, male=True)))
    check_layout(fish)
