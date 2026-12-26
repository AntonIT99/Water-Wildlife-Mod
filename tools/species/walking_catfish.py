"""Walking catfish (Clarias batrachus): model, texture and animations.

    python tools/species/walking_catfish.py            writes the three asset files
    python tools/species/walking_catfish.py --layout   writes a texture that shows the layout instead

An adult of 27 cm total length at real size: 16 units to the block, so 4.32 units from the snout to the tip
of the tail. Everything below is measured in hundredths of that length: `d` behind the snout, `y` above the
lowest point of the belly, `x` from the middle. `fit` turns it into units at the very end. The outline and the
fins are measured on an old engraving of the species and on photographs of living fish on land, the widths and
the whiskers on photographs from above.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "walking_catfish"
WIDTH, HEIGHT = 512, 256
SCALE = 4.32 / 100  # units in a hundredth of the length
GROUND = 0.2        # height of the belly above the entity's origin, in units
DENSITY = 4.8       # texels in a hundredth of the length: a texel is about half a millimetre of fish
EYE_DENSITY = 8.0
LENGTH = 100.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Round in front, a blade behind.
OUTLINE = Profile(("top", "bot", "w"), [
    (21.0, 12.90, 0.30, 7.30),
    (25.0, 14.00, 0.00, 6.60),
    (33.0, 14.70, 0.00, 6.05),
    (41.0, 14.70, 0.05, 5.45),
    (50.0, 14.25, 0.40, 4.60),
    (58.0, 13.45, 0.95, 3.75),
    (66.0, 12.50, 1.60, 2.90),
    (75.0, 11.20, 2.60, 1.95),
    (84.0, 9.75, 3.90, 0.85),
])
# The body bends at four places, as an eel-like swimmer must: body | rear | rear_2 | tail | caudal fin
JOINTS = (33.0, 50.0, 66.0, 84.0)
CHAIN = ("body", "rear", "rear_2", "tail", "caudal_fin")
AXIS = 6.80                         # height of the middle of the tail
# Cross-sections of the trunk: for the points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The front is a round barrel with a flattened belly,
# the tail an upright oval.
FRONT_SHAPE = np.array([(0.52, 0.055), (0.88, 0.235), (1.00, 0.520), (0.86, 0.810), (0.46, 0.975)])
TAIL_SHAPE = np.array([(0.55, 0.060), (0.90, 0.230), (1.00, 0.500), (0.84, 0.790), (0.48, 0.955)])
POINTS = 7      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 4         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Broad and flat, a wedge from the side and
# a blunt arch from above. Ring 0 is no cross-section but the profile of the snout on the plane of symmetry: from
# there the snout sweeps round to the sides. Points: middle of the skull, its roof (1), its edge (2), the side (3),
# the edge of the lip (4), the palate.
HEAD = [
    [(3.40, 0.00, 6.75), (2.00, 0.00, 6.25), (0.65, 0.00, 5.50), (0.00, 0.00, 4.60), (0.45, 0.00, 3.60), (2.20, 0.00, 3.90), (3.40, 0.00, 4.00)],
    [(3.70, 0.00, 6.87), (2.70, 1.90, 6.42), (1.65, 2.75, 5.55), (1.15, 3.10, 4.55), (1.45, 2.95, 3.55), (2.60, 1.50, 3.85), (3.50, 0.00, 4.00)],
    [(5.80, 0.00, 7.65), (5.20, 2.40, 7.30), (4.30, 4.20, 6.20), (3.60, 4.60, 4.65), (3.50, 4.35, 3.40), (3.70, 2.00, 3.75), (3.90, 0.00, 3.90)],
    # behind the corner of the mouth: the last points are the throat
    [(8.80, 0.00, 8.75), (8.40, 2.90, 8.35), (7.70, 5.30, 7.00), (7.00, 5.80, 4.80), (6.30, 5.30, 2.85), (5.60, 2.90, 1.75), (5.30, 0.00, 1.55)],
    [(14.00, 0.00, 10.65), (13.70, 3.30, 10.20), (13.10, 6.30, 8.40), (12.40, 7.10, 5.10), (11.50, 6.40, 2.10), (10.50, 3.50, 0.75), (9.80, 0.00, 0.55)],
    # the edge of the gill cover, which runs forward below
    [(20.80, 0.00, 12.85), (20.70, 3.50, 12.30), (20.50, 6.70, 9.90), (20.10, 7.70, 6.10), (18.90, 6.90, 2.50), (17.20, 3.90, 0.65), (16.00, 0.00, 0.25)],
]
STEP = (0.0, 0.0, 0.30, 0.60, 0.50, 0.25, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 40) / 30, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.1 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[3]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.7, 1.3, 2.0, 2.4, 2.0, 1.3, 0.7)
    return [*head, shoulder, section([25.6, 25.6, 25.5, 25.4, 25.0, 24.2, 23.6]),
            *(section(d) for d in (JOINTS[0], 41.0, JOINTS[1], 58.0, JOINTS[2], 75.0, JOINTS[3])), end]


MOUTH, GILL_RING = 3, 5
# First and last ring of the skin of each bone.
STRETCHES = {"body": (0, 8), "rear": (8, 10), "rear_2": (10, 12), "tail": (12, 15)}
BENDS = (16, 20, 24)                    # the most each joint turns in any clip, in degrees; `check_bends` compares
EYE = dict(d=6.10, y=6.05, radius=0.92)
EYE_RIM = 1.25                          # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "dorsal": (2, 132), "anal": (300, 132), "caudal": (2, 194), "pectoral": (96, 194), "pelvic": (176, 194), "jaw": (234, 174), "eye": (284, 194),
          "long": (310, 184), "nasal": (310, 194), "outer": (310, 204), "inner": (310, 214), "mouth": (396, 184), "gills": (406, 184), "fold": (416, 184)}
FOLD = 14       # length of the strip from the throat's edge into the mouth
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit
BARBEL_SIZE = (72, 6)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the two long fins, from the first ray to the last. Both rise gently, keep their height and end in a
# free corner that reaches past the foot of the tail fin without joining it.
DORSAL_EDGE = [(28.6, 15.2), (30.0, 16.7), (32.5, 18.1), (36.0, 19.1), (41.0, 19.4), (50.0, 19.0), (58.0, 18.2), (66.0, 17.2), (75.0, 15.9), (81.0, 14.9), (85.0, 14.0), (87.0, 13.0),
               (87.3, 12.1), (86.4, 11.0)]
ANAL_EDGE = [(47.6, -0.8), (49.5, -2.2), (52.5, -3.3), (57.0, -3.6), (62.0, -3.3), (68.0, -2.5), (75.0, -1.3), (81.0, -0.2), (85.0, 0.7), (86.8, 1.6), (87.0, 2.3), (86.2, 3.1)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = [((b, float(top(b)) - 0.3), tuple(t)) for b, t in zip(np.linspace(27.4, 84.0, 48), along_contour(DORSAL_EDGE, 48))]
    anal = [((b, float(bot(b)) + 0.3), tuple(t)) for b, t in zip(np.linspace(46.4, 84.0, 36), along_contour(ANAL_EDGE, 36))]

    # Tail fin: small, a rounded fan.
    half = [(87.2, 2.75), (89.5, 3.75), (92.0, 4.35), (94.5, 4.55), (97.0, 4.05), (98.8, 2.90), (99.8, 1.40), (100.0, 0.0)]
    contour = [(d, AXIS - h) for d, h in half] + [(d, AXIS + h) for d, h in half[-2::-1]]
    caudal = [((84.6, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 2.75, AXIS + 2.75, 16), along_contour(contour, 16))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(8.6, 2.0), (10.3, 2.1), (11.3, 1.3), (11.6, 0.0), (11.2, -1.6), (10.0, -3.1), (8.2, -4.0), (6.0, -4.1), (4.3, -3.5)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.35, -1.35, 11), tips)]
    tips = along_contour([(5.5, 1.5), (6.8, 1.3), (7.4, 0.5), (7.3, -0.6), (6.6, -1.6), (5.3, -2.1), (3.8, -2.0)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.8, -0.8, 7), tips)]
    return {
        "dorsal": Sheet(dorsal, DORSAL_EDGE, top, [26.8, 30.0, JOINTS[0], JOINTS[1], JOINTS[2], 80.0, 87.7], up=True),
        "anal": Sheet(anal, ANAL_EDGE, bot, [45.8, JOINTS[1], JOINTS[2], 80.0, 87.4], up=False),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 6, 10], pad=0.3, embed=1.6),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=0.3, embed=1.2),
    }


class Sheet:
    """A long fin on the midline, cut into upright strips instead of along its rays. The body bends about
    upright axes, so a fin that is cut in two exactly at such a joint keeps touching along the cut."""

    def __init__(self, rays, edge, base, columns, up, embed=1.4, pad=0.35):
        self.rays, self.columns = np.asarray(rays, float), np.asarray(columns, float)
        edge = np.asarray(edge, float)
        sign = 1 if up else -1
        fine = np.linspace(self.columns[0], self.columns[-1], 600)
        # the furthest the fin reaches at each length; behind the corner and in front of the first ray it is nothing
        order = edge[:int(np.argmax(edge[:, 0])) + 1]
        reach = np.interp(fine, [self.columns[0], *order[:, 0]], [base(self.columns[0]), *order[:, 1]]) * sign + pad
        outer = np.interp(self.columns, fine, reach)
        for _ in range(16):  # lift the straight edges until the rounded outline lies inside them
            over = reach - np.interp(fine, self.columns, outer)
            for i in range(len(self.columns) - 1):
                more = over[(fine >= self.columns[i]) & (fine <= self.columns[i + 1])].max()
                if more > 1e-6:
                    outer[i:i + 2] += 0.6 * more
        self.outer = outer * sign
        self.inner = np.array([float(base(c)) for c in self.columns]) - sign * embed
        every = np.concatenate([self.outer, self.inner])
        self.low, self.high = np.array([self.columns[0], every.min()]), np.array([self.columns[-1], every.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh, density, corner, island, first, last):
        """Adds the strips between the lengths `first` and `last`. They begin a little before `first`: when the
        fin ripples, its pieces lean by slightly different angles, and the lap keeps the seam closed."""
        for i in range(len(self.columns) - 1):
            if first <= self.columns[i] and self.columns[i + 1] <= last:
                start = self.columns[i] - (0.4 if i > 0 and self.columns[i] == first else 0.0)
                foot, crest = (float(np.interp(start, self.columns, side)) for side in (self.inner, self.outer))
                quad = [(start, foot), (self.columns[i + 1], self.inner[i + 1]), (self.columns[i + 1], self.outer[i + 1]), (start, crest)]
                mesh.add([(0.0, y, z(d)) for d, y in quad], [self.pixel(pq, density, corner) for pq in quad], outward=(-1, 0, 0), island=island, attrs=quad)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.30, 2.70, z(20.6)])
PECTORAL_ALONG = unit([0.74, -0.14, 0.66])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 0.80, -0.55]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.60, 0.75, z(38.2)])
PELVIC_ALONG = unit([0.50, -0.12, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, 0.75, -0.40]), PELVIC_ALONG))

# The lower jaw: a shallow, broad trough. Ring 0 is again the profile on the plane of symmetry. Points:
# middle of the floor, edge of the lip, side of the chin, middle of the chin.
JAW = [
    [(2.60, 0.00, 3.10), (0.75, 0.00, 3.50), (0.95, 0.00, 2.55), (2.60, 0.00, 1.95)],
    [(2.90, 0.00, 3.05), (1.70, 2.85, 3.48), (1.95, 2.55, 2.45), (3.00, 0.00, 1.85)],
    [(4.00, 0.00, 2.90), (3.60, 4.36, 3.32), (3.75, 3.65, 2.20), (4.40, 0.00, 1.60)],
    [(7.40, 0.00, 2.70), (6.90, 5.24, 2.50), (6.80, 4.00, 1.85), (6.60, 0.00, 1.38)],
]
JAW_PIVOT = np.array([0.0, 3.0, z(7.2)])

# The whiskers of the right side: points d, x, y along each and how thick it is there. Four pairs: the longest at
# the corner of the snout, laid back it reaches past the foot of the pectoral fin; one at the nostril, nearly as long
# as the head; two under the chin.
LONG = [(1.90, 2.90, 4.30, 0.72), (-0.60, 6.00, 4.50, 0.52), (-0.80, 10.5, 3.90, 0.42), (1.80, 15.0, 2.60, 0.36), (6.50, 18.6, 0.90, 0.28), (12.0, 20.6, -0.90, 0.14)]
NASAL = [(3.00, 1.90, 6.35, 0.46), (0.80, 2.90, 9.20, 0.36), (-1.20, 4.70, 12.2, 0.30), (-2.00, 7.20, 15.2, 0.14)]
OUTER = [(2.70, 2.60, 2.50, 0.50), (-0.80, 4.60, 1.40, 0.40), (-3.80, 7.40, -0.40, 0.32), (-4.80, 10.8, -2.40, 0.14)]
INNER = [(1.90, 1.10, 2.40, 0.46), (-1.20, 1.70, 1.30, 0.36), (-4.40, 2.70, -0.60, 0.30), (-6.60, 4.10, -2.80, 0.14)]


def smooth(line, count):
    """A curve through the given points, cut into `count` even pieces."""
    line = np.array(line, float)
    ends = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    fine = []
    for i in range(1, len(ends) - 2):
        a, b, c, e = ends[i - 1:i + 3]
        t = np.linspace(0, 1, 16, endpoint=False)[:, None]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    fine = np.vstack([*fine, line[-1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine[:, :3], axis=0), axis=1))])
    at = np.linspace(0, arc[-1], count + 1)
    return np.stack([np.interp(at, arc, fine[:, i]) for i in range(4)], axis=1)


LONG, NASAL, OUTER, INNER = smooth(LONG, 5), smooth(NASAL, 3), smooth(OUTER, 3), smooth(INNER, 3)
LONG_AT, NASAL_AT = (np.array([line[0][1], line[0][2], z(line[0][0])]) for line in (LONG, NASAL))
CHIN_AT = np.array([1.85, 2.45, z(2.3)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.6 * loft.density)


def tube(mesh, line, island, side, picks=None):
    """A whisker: a three-sided tube that thins out to a point, one of its sides turned down. Its texture runs from the root (left) to the tip."""
    line = np.array(line, float)
    share = np.linspace(0, 1, len(line))
    if picks is not None:
        line, share = line[picks], share[picks]
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        radius = line[i, 3] * 0.75  # a triangle looks thinner than the circle around it
        around.append([centre + radius * (np.cos(a) * up + np.sin(a) * right) for a in np.radians([0, 120, 240])])
    x, y = LAYOUT[island]
    for i in range(len(centres) - 1):
        middle = (centres[i] + centres[i + 1]) / 2
        u, v = x + 1 + share[i] * BARBEL_SIZE[0], x + 1 + share[i + 1] * BARBEL_SIZE[0]
        for k in range(3):
            m = (k + 1) % 3
            row = y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=middle, island=island, mirrored=True)


# All pieces of a long fin turn and fold about one height, so that they stay one fin.
DORSAL_AXIS, ANAL_AXIS = 11.0, 2.5
DORSAL_PIECES = ("dorsal_fin_1", "dorsal_fin_2", "dorsal_fin_3", "dorsal_fin_4")    # on body, rear, rear_2, tail
ANAL_PIECES = ("anal_fin", "anal_fin_2", "anal_fin_3")                              # on rear, rear_2, tail


def fit(point):
    """From hundredths of the length to the game's units."""
    x, y, along = point
    return float(x * SCALE), float(y * SCALE + GROUND), float(along * SCALE)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 7.0, 0))
    model.bone("body", "root", (0, 7.0, z(22)))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    for name, parent, start in zip(DORSAL_PIECES, CHAIN, (27.4, *JOINTS)):
        model.bone(name, parent, (0, DORSAL_AXIS, z(start)))
    for name, parent, start in zip(ANAL_PIECES, CHAIN[1:], (46.4, *JOINTS[1:])):
        model.bone(name, parent, (0, ANAL_AXIS, z(start)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN), ("barbel", "body", LONG_AT), ("nasal_barbel", "body", NASAL_AT),
                                 ("chin_barbels", "jaw", CHIN_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (3.0 if i == 0 else 1.2 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = next(model.mesh(name) for name, (first, last) in STRETCHES.items() if first <= i < last)
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            uvs, name = patch("mouth"), "mouth"
            if i == MOUTH - 1:          # its edge at the throat is skin: it shows as a line behind the closed jaw
                (left, high), name = LAYOUT["fold"], "fold"
                uvs = [(left + 1.5, high + FOLD - 1.5), (left + 1.5, high + 0.5), (left + PATCH - 1.5, high + 0.5), (left + PATCH - 1.5, high + FOLD - 1.5)]
            mesh.add(points, uvs, outward=(0, -1, -0.3), island=name)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # The gap grows with the distance from the middle, so every point reaches forward by its own share of that.
    for name, bend in zip(CHAIN[1:], np.radians(BENDS)):
        ring = loft.rings[STRETCHES[name][0]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 * ring[:, 0].max() + 1.2 * np.sin(bend) * ring[:, 0]
        narrow = (1 - 1.2 * np.sin(bend) ** 2) / np.cos(bend) - 0.015
        sleeve = Loft([(ring - centre) * (narrow, 0.965, 1) + centre - reach[:, None] * (0, 0, 1), ring], DENSITY, anchor=WIDEST)
        # It shows exactly the skin that lies over it, or a line would appear where the joint opens.
        sleeve.flat[0] = sleeve.flat[1] - reach[:, None] * (DENSITY, 0)
        for _, _, side, points, flat, attrs in sleeve.quads():
            model.mesh(name).add(points, [uv + corner for uv in flat], inside=centre, island="skin", attrs=attrs, mirrored=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, 2.7, float(np.mean([p[2] for p in points])) + (2.4 if i == 0 else 1.0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: tiny six-sided domes on the slope under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.20) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.50) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side)
        tube(model.mesh(f"nasal_barbel_{name}"), NASAL, "nasal", side)
        tube(model.mesh(f"chin_barbels_{name}"), OUTER, "outer", side)
        tube(model.mesh(f"chin_barbels_{name}"), INNER, "inner", side)

    # Fins.
    parts = fins()
    bounds = (0, *JOINTS[:3], LENGTH)
    for piece, first, last in zip(DORSAL_PIECES, bounds, bounds[1:]):
        parts["dorsal"].add_to(model.mesh(piece), DENSITY, LAYOUT["dorsal"], "dorsal", first, last)
    for piece, first, last in zip(ANAL_PIECES, bounds[1:], bounds[2:]):
        parts["anal"].add_to(model.mesh(piece), DENSITY, LAYOUT["anal"], "anal", first, last)
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.35)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw", "nasal_barbel_left", "nasal_barbel_right"), tolerance=FAR_TOLERANCE)
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.far.setdefault(f"barbel_{name}", Mesh()), LONG, "long", side, picks=[0, 2, 5])
        tube(model.far.setdefault(f"chin_barbels_{name}", Mesh()), OUTER, "outer", side, picks=[0, 3])

    for bone in model.bones.values():
        bone.pivot = fit(bone.pivot)
    seen = set()
    for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()):
        for face in mesh.faces:
            if id(face) not in seen:
                seen.add(id(face))
                face.points = [fit(point) for point in face.points]
    return model, parts


FAR_TOLERANCE = 0.0080


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back (0) to the middle of the belly (1): slate brown, a paler flank, a dull cream belly.
SKIN = ([0.0, 0.10, 0.30, 0.55, 0.74, 0.88, 1.0], [(80, 81, 82), (88, 88, 88), (103, 101, 98), (124, 120, 113), (156, 150, 138), (188, 180, 164), (204, 196, 179)])
SPECK = (196, 195, 184)
DARK_PATCH = (62, 61, 61)
FIN_FOOT = (100, 97, 92)     # where the tail fin and the flesh meet
HEM = (146, 137, 124)       # the thin pale edge of the fins


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def clouds(d, s, seed):
    """Soft marbling -1..1 on slanting, wavering axes, so that its patches lose the straight edges of the noise."""
    a = 0.88 * d + 0.47 * s + 1.3 * noise(d * 0.36, s * 0.31, seed + 5)
    b = 0.88 * s - 0.47 * d + 1.3 * noise(d * 0.31, s * 0.36, seed + 6)
    return np.clip(2.8 * (0.42 * noise(a * 0.33, b * 0.30, seed) + 0.36 * noise(a * 0.75 + 9, b * 0.68, seed + 1) + 0.22 * noise(a * 1.6, b * 1.5 + 5, seed + 2) - 0.5), -1, 1)


def specks(d, y):
    """Strength 0..1 of the small whitish dots, which stand in upright rows across the hind body."""
    lean = d - 0.16 * np.abs(y - 6.8)
    column = np.floor(lean / 3.3)
    across = lean - (column + 0.5) * 3.3 - 0.7 * (cell_random(column, np.floor(y / 1.5), 51) - 0.5)
    row = np.floor(y / 1.5)
    up = y - (row + 0.5) * 1.5 - 0.5 * (cell_random(column, row, 52) - 0.5)
    there = cell_random(column, row, 53)
    dot = step(0.34, 0.10, np.hypot(across, up))
    return dot * step(0.22, 0.45, there) * (0.55 + 0.45 * cell_random(column, row, 54))


def line(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the fish."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    high = np.where(d < 21, np.interp(d, [0, 3.7, 5.8, 8.8, 14, 21], [5.2, 6.9, 7.65, 8.75, 10.65, 12.9]), top(d))
    low = np.where(d < 21, np.interp(d, [0, 3, 6, 10, 16, 21], [2.4, 1.9, 1.5, 0.55, 0.25, 0.3]), bot(d))
    down = np.clip((high - y) / (high - low), 0, 1)
    # Towards the tail the pale belly dies away.
    colour = ramp(down * np.interp(d, [30, 60, 84], [1.0, 0.88, 0.66]) + 0.05 * (noise(d * 0.35, y * 0.4, 20) - 0.5), *SKIN)

    where = step(19, 27, d) * step(0.0, 0.20, down)
    cloud = clouds(d, arc, 11)
    colour = mix(colour, (150, 145, 132), 0.22 * step(0.0, 0.7, cloud) * (0.2 + 0.8 * where))
    colour = mix(colour, DARK_PATCH, 0.24 * step(0.0, -0.7, cloud) * (0.35 + 0.65 * where))
    colour *= (1 + 0.06 * (noise(d * 1.2, arc * 1.2, 4) - 0.5))[..., None]

    # Short upright pleats of the skin over the muscles, above the lateral line.
    pleat = (d + 0.35 * np.abs(y - 9.0)) / 1.25
    fold = step(0.30, 0.0, np.abs(pleat - np.floor(pleat) - 0.5))
    colour *= (1 - 0.075 * fold * step(23, 29, d) * step(74, 62, d) * step(0.10, 0.20, down) * step(0.60, 0.42, down))[..., None]
    # Lateral line: a fine pale, broken seam along the middle of the flank.
    seam = np.interp(d, [22, 28, 40, 60, 84], [9.0, 8.3, 7.7, 7.2, 6.85])
    colour = mix(colour, SPECK, 0.22 * step(0.26, 0.08, np.abs(y - seam)) * step(23, 26, d) * step(84, 80, d) * (0.35 + 0.65 * step(0.30, 0.60, noise(d * 0.9, y * 0, 61))))
    colour = mix(colour, SPECK, 0.58 * specks(d, y) * step(38, 54, d) * step(84.5, 82, d) * step(0.10, 0.20, down) * step(0.92, 0.84, down))
    # The sheen of the wet skin, a broad soft band on both shoulders.
    colour = mix(colour, (146, 152, 156), 0.17 * step(0.13, 0.0, np.abs(down - 0.17)) * step(9, 20, d) * step(80, 50, d))

    # Behind the gill cover lies a shadow, and dark skin where the pectoral fin stands.
    cover = np.interp(y, [0.25, 0.65, 2.5, 6.1, 9.9], [16.0, 17.2, 18.9, 20.1, 20.5])
    behind = ring >= GILL_RING + 1
    colour *= (1 - 0.34 * behind * step(1.3, 0.0, d - cover) * step(11.5, 9.5, y))[..., None]
    colour = mix(colour, (88, 83, 78), 0.55 * behind * step(1.35, 0.75, np.hypot((d - 21.0) / 1.7, (y - 2.7) / 1.1)))
    # The feet of the long fins.
    colour *= (1 - 0.20 * step(0.9, 0.3, arc) * step(27, 28, d) - 0.14 * step(0.9, 0.3, girth - arc) * step(46, 47, d))[..., None]
    # The dark of the tail fin runs into the flesh along its rays.
    ray = np.abs((y - AXIS) / 0.74 - np.round((y - AXIS) / 0.74))
    begin = 82.6 + 1.4 * noise(np.round((y - AXIS) / 0.74) * 3.7, y * 0 + 2.5, 33)
    colour = mix(colour, FIN_FOOT, 0.40 * step(0.40, 0.14, ray) * step(begin, begin + 1.2, d))
    colour = mix(colour, FIN_FOOT, 0.90 * step(83.2, 85.2, d + 0.8 * (noise(y * 1.1, d * 0.4, 31) - 0.5)))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.9, 1.1, 1.95, 2.05, 2.95, 3.05, 4.0, 6.0], [0.84, 0.88, 0.89, 0.95, 1.09, 1.12, 1.15, 1.12, 1.0])[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, arc, down, colour), skull(d, arc, colour))


def skull(d, arc, colour):
    """The roof of the skull lies under smooth skin: its edge and the pointed end behind, which reaches towards
    the dorsal fin, are only a soft step, with two small dark windows in the middle."""
    rear = np.interp(arc, [0.0, 0.7, 1.7, 3.2, 5.6, 7.0], [24.6, 23.6, 21.4, 20.4, 19.2, 17.0])
    side = np.interp(d, [4, 8, 14, 19], [3.6, 5.6, 7.2, 7.4])
    within = (d < rear) & (arc < side) & (d > 6)
    rim = np.maximum(step(0.9, 0.2, rear - d), step(0.8, 0.2, side - arc)) * within
    beyond = np.maximum(step(0.9, 0.0, d - rear) * (d >= rear) * (arc < 6.6), step(0.8, 0.0, arc - side) * (arc >= side) * (d > 8) * (d < 19))
    colour = colour * (1 + 0.06 * rim - 0.10 * beyond)[..., None]
    for at, half, wide in ((9.6, 1.5, 0.55), (17.6, 0.9, 0.50)):
        colour = mix(colour, (52, 51, 51), 0.50 * step(1.25, 0.70, np.hypot((d - at) / half, arc / wide)))
    return colour


def paint_head(x, y, d, k, ring, arc, down, colour):
    """Dark smooth skin above, a fleshy lip, pale throat; relief of the jaw muscle and the gill cover."""
    head = skull(d, arc, colour)
    head *= (1 + 0.11 * step(4.6, 0.8, np.hypot((d - 11.0) * 0.8, (y - 5.4) * 1.5)))[..., None]
    head *= (1 + 0.10 * step(3.8, 0.8, np.hypot((d - 17.2) * 1.1, (y - 6.0) * 1.1)))[..., None]
    head *= (1 - 0.10 * line(d, y, [(14.6, 8.6), (14.9, 6.4), (14.3, 4.4), (13.0, 2.9)], 0.10, 0.50) * (k > 1.9))[..., None]
    # Folds of the gill membrane on the throat, and the pale hem of the gill cover.
    for shift in (2.6, 1.3):
        fold = np.interp(y, [0.25, 0.65, 2.5, 6.1], [16.0, 17.2, 18.9, 20.1]) - shift
        head *= (1 - 0.10 * step(0.36, 0.12, np.abs(d - fold)) * step(4.6, 3.2, y))[..., None]
    head = mix(head, (158, 150, 137), 0.40 * step(GILL_RING - 0.10, GILL_RING - 0.03, ring) * step(11.0, 9.0, y))

    # Upper lip: a fleshy roll.
    jaw = (ring < MOUTH) & (k <= LIP + 0.01)
    roll = ramp(k, [3.35, 3.65, 3.9, 4.0], [(134, 125, 114), (164, 150, 135), (158, 138, 124), (112, 88, 80)])
    head = mix(head, roll, 0.85 * jaw * step(3.30, 3.48, k) * step(2.9, 2.5, ring))
    head *= (1 - 0.18 * jaw * step(0.16, 0.04, np.abs(k - 3.28)) * step(2.7, 2.3, ring))[..., None]
    # The fold behind the corner of the mouth.
    head = mix(head, (84, 72, 67), 0.50 * line(d, y, [(3.7, 3.4), (5.2, 3.2), (6.6, 2.95)], 0.10, 0.28) * (k > 3.2))
    # The front nostril on the snout, and the root of the nasal whisker at the hind one.
    head = mix(head, (46, 44, 44), 0.40 * step(0.60, 0.25, np.hypot(d - 1.75, x - 1.60)) * (k < 2.3))
    head *= (1 - 0.14 * step(0.95, 0.40, np.hypot(d - NASAL[0][0], x - NASAL[0][1])) * (k < 2.3))[..., None]
    # The eye lies in a ring of smooth skin.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    side = (k > 1.6) & (k < 3.2)
    head = mix(head, (112, 109, 104), 0.35 * side * step(2.0, 1.4, socket))
    head *= (1 - 0.10 * side * step(0.5, 0.2, np.abs(socket - 1.9)) * step(-0.2, 0.4, y - EYE["y"]))[..., None]
    return head


def paint_jaw(attrs):
    """Pale like the throat, with a darker fleshy lip and a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.2, 1.7, 2.0, 2.2, 3.0], [(112, 88, 80), (150, 134, 121), (166, 154, 139), (160, 151, 137), (188, 180, 164), (204, 196, 179)])
    colour = mix(colour, (186, 178, 162), 0.8 * step(4.2, 6.4, d) * (k > 1.0))   # behind, the lip runs out into the throat
    colour *= (1 + 0.06 * (noise(d * 0.7, x * 0.7, 6) - 0.5))[..., None]
    for root in (OUTER[0], INNER[0]):  # a soft shadow where the whiskers grow
        colour *= (1 - 0.12 * step(0.9, 0.4, np.hypot(d - root[0], x - root[1])) * (k > 1.8))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a pale steel iris and dark skin around it. The highlight is dull: without mipmaps a white
    texel would flash up on a distant fish."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.90)[..., None], ramp(b, [-0.8, 0.8], [(150, 157, 158), (112, 118, 120)]), np.array((98, 95, 91), float))
    colour = np.where((radius < 0.55)[..., None], (17, 18, 22), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.13)[..., None], (150, 156, 158), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip, dark above and paler below; those under the chin are paler throughout."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    above = {"long": [(92, 87, 82), (78, 75, 73), (104, 98, 91)], "nasal": [(94, 90, 85), (84, 81, 78), (112, 106, 98)]}.get(island, [(150, 140, 127), (126, 118, 108), (140, 131, 119)])
    below = [(166, 156, 141), (142, 133, 121), (146, 137, 124)]
    rows = np.zeros((high + 2, 1, 1))
    if island != "nasal":
        rows[3:5] = 1.0  # the side of the tube that is turned down
    return mix(ramp(s, [0.0, 0.4, 1.0], above), ramp(s, [0.0, 0.4, 1.0], below), np.broadcast_to(rows, (high + 2, wide + 2, 1)))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    base = np.stack([fin.columns, fin.inner], axis=1) if isinstance(fin, Sheet) else fin.inner
    outline = np.concatenate([base, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def edge_of(p, q, fin):
    """Distance from the free edge of a fin."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def rounded(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_long(m, p, q, fin, seed, pale):
    """Dorsal and anal fin: thick skin over close-set rays, clouded like the flank, darker than the body, with a
    narrow paler hem. `pale` says how far the colour of the base goes towards that of the belly."""
    foot = mix(np.array((112, 109, 104), float), (150, 139, 127), pale)
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.90], [foot, mix(foot, (104, 101, 96), 0.6), (98, 95, 91), (88, 85, 82)])
    colour = mix(colour, (136, 131, 122), 0.38 * step(0.26, 0.10, m.ray) * step(0.04, 0.22, m.along) * step(1.0, 0.75, m.along))
    colour *= (1 + 0.22 * (noise(p * 0.24, m.along * 1.6, seed) - 0.5) + 0.08 * (noise(p * 0.8, q * 0.8, seed + 1) - 0.5) - 0.18 * step(0.14, 0.0, m.along))[..., None]
    colour = mix(colour, HEM, 0.60 * step(0.50, 0.24, edge_of(p, q, fin)) * step(0.02, 0.08, m.position))
    return colour, rounded(m, 0.015) | (within(p, q, fin) & (m.along < 0.05))


def paint_caudal(m, p, q, fin):
    """Dark from the flesh on, with a still darker band near its foot, paler rays and the same hem."""
    colour = ramp(m.along, [0.0, 0.18, 0.34, 0.55, 1.0], [FIN_FOOT, (95, 92, 88), (84, 82, 79), (102, 98, 93), (90, 87, 83)])
    colour = mix(colour, (134, 128, 118), 0.42 * step(0.26, 0.10, m.ray) * step(0.15, 0.35, m.along) * step(1.0, 0.85, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 9, m.along * 4, 87) - 0.5))[..., None]
    return mix(colour, HEM, 0.55 * step(0.48, 0.22, edge_of(p, q, fin))), rounded(m, 0.02)


def paint_paired(m, p, q, fin, seed, spine):
    """Pectoral and pelvic fins: dusky, a little paler towards the edge; the pectoral with its stout pale spine in front."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(100, 95, 89), (84, 81, 77), (74, 72, 69), (84, 79, 74)])
    colour = mix(colour, (116, 110, 101), 0.42 * step(0.26, 0.10, m.ray) * step(0.06, 0.2, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 7, m.along * 4, seed) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, HEM, 0.50 * step(0.44, 0.20, edge_of(p, q, fin)))
    if spine:
        bone = step(0.130, 0.095, m.position) * step(0.95, 0.82, m.along)
        colour = mix(colour, ramp(m.along, [0.0, 0.4, 0.9], [(140, 129, 115), (178, 164, 146), (164, 143, 124)]), 0.85 * bone)
    return colour, rounded(m, 0.02)


FIN_PAINTERS = {
    "dorsal": lambda m, p, q, fin: paint_long(m, p, q, fin, 41, 0.0),
    "anal": lambda m, p, q, fin: paint_long(m, p, q, fin, 46, 0.7),
    "caudal": paint_caudal,
    "pectoral": lambda m, p, q, fin: paint_paired(m, p, q, fin, 71, True),
    "pelvic": lambda m, p, q, fin: paint_paired(m, p, q, fin, 76, False),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (104, 78, 72)), ("gills", (54, 45, 42))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 2, 6, FOLD - 1], [(178, 168, 151), (154, 134, 119), (124, 94, 85), (100, 72, 66)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    for name in ("long", "nasal", "outer", "inner"):
        px, py = LAYOUT[name]
        strip = paint_barbel(name)
        box = slice(py, py + strip.shape[0]), slice(px, px + strip.shape[1])
        colour[box], alpha[box] = strip, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def travelling_wave(clip, reach, waves, cycles=1.0):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, hundredths), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps the stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def curve(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 6.0, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (22 - ahead)
        at, where, directions = curve(ahead, phase) + slope * (last - ahead), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 98.0):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0] * SCALE, 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def ripple(clip, degrees, cycles, lag=24):
    """The long fins sway, each piece a little later than the one before it."""
    for i, bone in enumerate(DORSAL_PIECES):
        clip.rotate(bone, lambda phase, i=i: (0, 0, degrees * animkit.sine(phase, cycles, lag * i)))
    for i, bone in enumerate(ANAL_PIECES):
        clip.rotate(bone, lambda phase, i=i: (0, 0, 1.6 * degrees * animkit.sine(phase, cycles, lag * (i + 1) + 40)))


def animations():
    clips = {}
    sides = (("right", 1), ("left", -1))

    # Resting near the bottom: it breathes, the whiskers feel around, the long fins and the tail ripple a little.
    idle = animkit.Clip(3.0, 36)
    travelling_wave(idle, [(0, 0.15), (33, 0.25), (62, 0.8), (100, 2.4)], 0.8)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.012 + 0.012 * animkit.sine(phase, 1, 30), 0))
    ripple(idle, 2.4, 2)
    for side, sign in sides:
        lag = 0 if sign > 0 else 140
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l + 80), s * (5 + 7 * animkit.sine(phase, 2, l)), s * (3 + 7 * animkit.sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 2 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (0, s * (8 * animkit.sine(phase, 1, l) + 3 * animkit.sine(phase, 3, l)), s * (-2 + 5 * animkit.sine(phase, 1, l + 70))))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 1, l + 50), s * 7 * animkit.sine(phase, 2, l + 20), 0))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l + 40), s * 7 * animkit.sine(phase, 2, l + 90), 0))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising at 0.5 lengths a second: 1.6 beats a second. The head sways a little, behind it the whole body carries the wave.
    swim = animkit.Clip(0.62, 20)
    travelling_wave(swim, [(0, 1.3), (20, 0.9), (33, 1.5), (50, 3.0), (66, 4.8), (84, 6.6), (100, 8.2)], 1.0)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 3 * animkit.sine(phase, 1, 90 * s)), s * (4 + 3 * animkit.sine(phase, 1, 40))))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 8, sign * 3))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 32 + 5 * animkit.sine(phase, 1, 120), s * (2 + 2 * animkit.sine(phase, 1, 60 * s))))
        swim.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-34, 4 * animkit.sine(phase, 1, 120), 0))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (12 + 3 * animkit.sine(phase, 1, 90), s * 18 + 5 * animkit.sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: five and a half hard beats a second, the long fins laid down, paired fins and whiskers swept back.
    dart = animkit.Clip(0.18, 14)
    travelling_wave(dart, [(0, 2.0), (20, 1.3), (33, 2.4), (50, 4.4), (66, 6.6), (84, 8.8), (100, 10.6)], 0.85)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 24, sign * 2))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 72 + 4 * animkit.sine(phase, 1, 120), s * 2))
        dart.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-72, 4 * animkit.sine(phase, 1, 120), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (24, s * 105 + 4 * animkit.sine(phase, 1, 150), 0))
    for bone in (*DORSAL_PIECES, *ANAL_PIECES):
        dart.hold(bone, "scale", (1, 0.72, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: the long body curls to one side and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.12 + 0.16 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("rear_2", -17), ("tail", -17), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (36 - 8 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 78 + 4 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase, s=sign: (-60, 4 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (24, s * 60 + 3 * curl(phase), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others while it takes a breath of air.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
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
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_bends(clips):
    """The sleeves inside the joints are cut for the angles in BENDS."""
    for name, clip in clips.items():
        for bone, bend in zip(CHAIN[1:], BENDS):
            if "rotation" in clip.bones.get(bone, {}):
                most = max(abs(value[1]) for value in clip.bones[bone]["rotation"].values())
                assert most <= bend, f"{bone} turns by {most} degrees in {name}"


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
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.15)))
    motions = animations()
    check_bends(motions)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, motions)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
