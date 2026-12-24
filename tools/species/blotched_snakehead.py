"""Blotched snakehead (Channa maculata): model, texture and animations.

    python tools/species/blotched_snakehead.py            writes the three asset files
    python tools/species/blotched_snakehead.py --layout   writes a texture that shows the layout instead

A fish of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the lower
jaw to the tip of the tail. All lengths below are per cent of that total length: `d` behind the tip of
the jaw, `h` above the lowest point of the belly, which lies at y = 0.2. Proportions are measured on
photographs from the side: head 28, greatest depth 18, eye at 6.5, dorsal fin from 31 to 81, anal fin
from 48 to 80, tail stalk 9.7 deep, tail fin from 84 on.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blotched_snakehead"
WIDTH, HEIGHT = 512, 256
DENSITY = 110       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 200
LENGTH = 4.0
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
    (22.0, 16.3, 0.7, 7.5),
    (28.0, 17.4, 0.4, 7.8),
    (35.0, 18.0, 0.1, 8.1),
    (42.0, 18.1, 0.0, 8.1),
    (50.0, 17.8, 0.0, 7.8),
    (58.0, 17.0, 0.3, 7.0),
    (66.0, 15.7, 1.0, 5.8),
    (74.0, 14.2, 1.9, 4.4),
    (80.0, 13.0, 2.7, 3.2),
    (84.0, 12.7, 3.0, 2.3),
    (90.0, 12.7, 3.0, 2.3),
])
JOINTS = (47.0, 66.0, 84.0)     # body | rear | tail | caudal fin
AXIS = 7.85                     # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly a cylinder with a broad back.
BODY_SHAPE = [(0.44, 0.040), (0.79, 0.165), (0.97, 0.35), (1.00, 0.55), (0.86, 0.785), (0.50, 0.950)]
TAIL_SHAPE = [(0.45, 0.045), (0.78, 0.160), (0.96, 0.34), (1.00, 0.54), (0.86, 0.780), (0.52, 0.945)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. It is flat and broad on top, blunt
# and rounded in plan. Point 2 is the edge of the skull; the eye sits on the flat between the points 2 and 3.
HEAD = [
    [(1.0, 0.0, 8.7), (1.05, 1.3, 8.65), (1.3, 2.4, 8.45), (1.7, 3.15, 8.0), (1.8, 3.3, 7.55), (1.8, 3.25, 7.1), (1.1, 1.8, 7.05), (0.4, 0.0, 7.05)],
    [(3.4, 0.0, 10.2), (3.4, 2.1, 10.1), (3.4, 3.75, 9.65), (3.4, 4.45, 8.1), (3.4, 4.6, 7.2), (3.4, 4.5, 6.45), (3.4, 2.4, 6.4), (3.4, 0.0, 6.4)],
    [(8.0, 0.0, 12.2), (8.0, 2.8, 12.1), (8.0, 4.75, 11.4), (8.0, 5.75, 8.4), (8.0, 5.95, 6.6), (8.0, 5.8, 5.05), (8.0, 3.0, 5.0), (8.0, 0.0, 5.0)],
    # corner of the mouth, behind the eye: the last points are the throat
    [(10.4, 0.0, 13.1), (10.4, 3.0, 13.0), (10.4, 5.2, 12.2), (10.4, 6.3, 9.2), (10.4, 6.55, 6.8), (10.4, 6.25, 4.35), (10.4, 4.3, 2.7), (10.4, 0.0, 2.1)],
    # edge of the preopercle, sweeping forward to the throat; behind it a dip
    [(16.4, 0.0, 15.1), (16.6, 3.5, 14.9), (17.2, 6.1, 13.7), (18.0, 7.35, 10.5), (18.2, 7.6, 7.6), (17.4, 7.0, 4.1), (15.4, 4.6, 1.8), (14.4, 0.0, 1.3)],
    [(17.6, 0.0, 15.4), (17.8, 3.55, 15.2), (18.4, 6.15, 13.9), (19.2, 7.3, 10.6), (19.4, 7.5, 7.7), (18.6, 6.9, 4.1), (16.4, 4.6, 1.7), (15.4, 0.0, 1.2)],
    # rear edge of the gill cover
    [(24.5, 0.0, 16.9), (24.8, 3.7, 16.6), (25.8, 6.6, 15.0), (27.4, 8.05, 11.5), (28.2, 8.3, 8.1), (27.3, 7.7, 4.3), (23.8, 4.9, 1.3), (21.8, 0.0, 0.7)],
]
STEP = (0.0, 0.0, 0.35, 0.60, 0.70, 0.60, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 10, 12, 14
EYE = dict(d=6.3, h=9.75, radius=1.35)  # per cent
EYE_RIM = 1.16
EYE_SIZE = int(np.ceil(EYE["radius"] * U * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. A little longer than the upper.
JAW = [(0.0, 2.5, 7.1, 5.2), (3.2, 4.4, 6.6, 3.8), (8.0, 5.7, 5.2, 2.7), (11.2, 6.2, 4.3, 1.8)]
JAW_PIVOT = (10.6, 4.5)
GAPE = 26

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (390, 2), "dorsal": (2, 136), "anal": (264, 150), "jaw": (386, 72), "pectoral": (2, 208), "pelvic": (76, 208),
          "eye": (150, 208), "mouth": (186, 208), "gills": (196, 208)}
PATCH = 6       # side of the plain patch
THROAT = 24     # height of the patch with the lining of the mouth


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth and its end behind the corner."""
    return np.interp(d, [1.8, 3.4, 8.0, 10.4, 12.0], [7.1, 6.45, 5.05, 4.35, 4.0])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return place([(d, fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [place(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.1 * U, 0.0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(AXIS) + (end[:, 1] - y(AXIS)) * 0.95
    end[:, 2] += np.array((0.4, 0.9, 1.6, 2.2, 2.4, 1.9, 1.0, 0.4)) * U
    return [
        *head,
        shoulder,
        section([33.0, 33.2, 33.6, 34.0, 34.0, 33.6, 32.2, 31.0], BODY_SHAPE),
        section(40.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.0, TAIL_SHAPE),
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
    """Rays of a long fin: from the back or belly, `heights` tall and `leans` backwards, both over 0..1 of its base."""
    share, way = np.linspace(0, 1, count), -1 if down else 1
    rays = []
    for at, height, lean in zip(share, np.interp(share, *heights), np.interp(share, *leans)):
        d = first + (last - first) * at
        h = float(bot(d) if down else top(d))
        rays.append(((float(z(d)), float(y(h))), (float(z(d + lean)), float(y(h + way * height)))))
    return rays


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (z, y)."""
    dorsal = long_fin(31.5, 81.0, 43, ([0, 0.03, 0.10, 0.30, 0.70, 0.90, 0.97, 1], [2.3, 3.3, 4.1, 4.7, 5.2, 5.0, 3.9, 2.4]), ([0, 0.1, 0.6, 0.9, 1], [1.6, 3.0, 4.2, 6.0, 6.6]))
    anal = long_fin(48.2, 80.0, 28, ([0, 0.06, 0.25, 0.70, 0.90, 1], [1.4, 2.5, 3.4, 4.0, 3.7, 1.8]), ([0, 0.1, 0.6, 0.9, 1], [1.5, 2.8, 4.0, 5.4, 5.6]), down=True)
    # Tail fin: a broad fan with a round edge.
    half = [(87.5, 5.3), (90.5, 6.7), (93.5, 7.1), (96.2, 6.4), (98.2, 4.8), (99.5, 2.6), (100.0, 0.8)]
    edge = [(d, AXIS + h) for d, h in half] + [(d, AXIS - h) for d, h in half[::-1]]
    tips = along_contour(edge, 17)
    caudal = [((float(z(84.0)), float(y(b))), (float(z(t[0])), float(y(t[1])))) for b, t in zip(np.linspace(AXIS + 4.6, AXIS - 4.6, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (p * U, r * U)) for q, (p, r) in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.7, [(5.4, 3.6), (8.0, 4.0), (9.9, 3.2), (10.9, 1.5), (11.0, -0.5), (10.2, -2.6), (8.4, -4.0), (6.0, -4.3), (4.0, -3.7)], 13)
    pelvic = paired(1.0, [(5.0, 1.9), (7.0, 1.9), (8.1, 1.1), (8.3, -0.2), (7.4, -1.5), (5.8, -2.3), (4.0, -2.2)], 8)
    return {
        "dorsal": Strip(dorsal, [31.2, 34.0, 40.5, JOINTS[0], 56.5, JOINTS[1], 75.0, 81.5, 89.0]),
        "anal": Strip(anal, [47.6, 51.5, 58.0, JOINTS[1], 75.0, 81.0, 87.0], down=True),
        "caudal": Fin(caudal, [0, 3, 6, 10, 13, 16], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], embed=0.07),
        "pelvic": Fin(pelvic, [0, 3, 7], embed=0.07),
    }


class Strip:
    """A long fin on the midline, cut into upright quads. The cuts between two bones lie on the axis about
    which the body bends there, so the fin stays whole however far it bends."""

    def __init__(self, rays, cuts, down=False, pad=0.02, embed=0.09):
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
        outer = np.full(len(cuts), 0.03)
        for _ in range(12):  # push the outer edge out until the whole outline lies inside
            for i in range(len(cuts) - 1):
                here = slice(21 * i, 21 * (i + 1))
                over = np.max(profile[here] + pad - np.interp(where[here], self.at, outer))
                if over > 0:
                    outer[i:i + 2] += over
        self.outer = self.foot + way * outer
        self.root = self.rays[:, 0] - (0, way * embed)
        self.high = float(np.max([self.inner - self.foot, self.outer - self.foot]))

    def add_to(self, model, bones, island):
        """`bones`: name and front end of each part of the fin."""
        for i, (a, b) in enumerate(zip(self.at, self.at[1:])):
            bone = [name for name, _, d in bones if d <= self.cuts[i] + 0.5][-1]
            # A part reaches a little into the one before it, which hides the seam when the fin leans or folds.
            lap = a - 0.03 if self.cuts[i] in JOINTS else a
            slope = lambda line: line[i] + (line[i + 1] - line[i]) * (lap - a) / (b - a)
            quad = [(lap, slope(self.inner)), (b, self.inner[i + 1]), (b, self.outer[i + 1]), (lap, slope(self.outer))]
            model.mesh(bone).add([(0, q, p) for p, q in quad], [self.pixel(p, q, LAYOUT[island]) for p, q in quad], outward=(-1, 0, 0), island=island, attrs=quad)

    def pixel(self, p, q, corner):
        return corner[0] + 1 + (p - self.at[0]) * DENSITY, corner[1] + 1 + (self.high - q + np.interp(p, self.at, self.foot)) * DENSITY


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place([(28.6, 6.9, 5.4)])[0]
PECTORAL_ALONG = unit([0.62, -0.34, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place([(35.0, 3.0, 0.9)])[0]
PELVIC_ALONG = unit([0.34, -0.28, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 1, 0]), PELVIC_ALONG))

# Name, parent and front end of the parts of the long fins; each pivot lies on the outline of the body.
DORSAL_BONES = [("dorsal_fin_1", "body", 31.5), ("dorsal_fin_2", "rear", JOINTS[0]), ("dorsal_fin_3", "tail", JOINTS[1])]
ANAL_BONES = [("anal_fin", "rear", 48.0), ("anal_fin_2", "tail", JOINTS[1])]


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
        for name, parent, d in bones:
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
        return [(px + PATCH / 2 + (0.8 if i % 2 else -0.8), py + 1.5 + (THROAT - 3) * np.clip((p[2] + LENGTH / 2) / U / 11.5, 0, 1)) for i, p in enumerate(points)]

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
        reach = 0.05 + 0.42 * ring[:, 0].max()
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

    outer, inner = circle(EYE_RIM, -0.008), circle(0.70, 0.026)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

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
                  mouth=CORNER_RING, lip=LIP, eye=[(point, uv) for point, uv, _ in circle(EYE_RIM, 0.020)[::2]], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def blunt(loft):
    """The skin for afar: the snout ends in a small blunt ring, so that the lower jaw drawn from it is as long as the upper."""
    plain = Loft(loft.rings, DENSITY, anchor=WIDEST)
    plain.flat = loft.flat
    plain.rings[0] = place([(0.3, 0.0, 8.4), (0.3, 1.1, 8.35), (0.3, 1.9, 8.2), (0.3, 2.4, 7.9), (0.3, 2.5, 7.5), (0.3, 2.4, 7.1), (0.3, 1.4, 7.05), (0.3, 0.0, 7.05)])
    return plain


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.70, 0.82, 0.91, 1.00],
                 [(96, 84, 47), (102, 89, 49), (118, 100, 55), (148, 123, 69), (164, 136, 78), (176, 148, 90), (194, 162, 98), (216, 184, 116), (236, 212, 154), (238, 220, 176)])
DARK = (42, 33, 22)
SCALE = (6.0, 5.0)  # texels: about 44 scales along the flank, as counted on the species


def FORM(k):
    """Brightness round the girth. It runs against the light of the game, which leaves the flank darkest, so that
    the facets do not show as stripes along the whole fish."""
    return np.interp(k, [0.0, 0.6, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0],
                     [0.92, 0.98, 1.02, 1.05, 1.06, 1.30, 1.36, 1.62, 1.62, 1.62, 1.56, 1.46, 1.16, 1.04])


def lit(colour, k):
    """The painted form. Where it would overexpose a colour, the hue is kept and not the brightness: gold stays gold."""
    colour = colour * FORM(k)[..., None]
    return colour * np.minimum(1, 250 / np.maximum(colour.max(axis=-1), 1))[..., None]


# Blotches: where each row lies round the girth, its half height, distance between blotches, half length, first one.
def blotches(d, t):
    """Strength 0..1 of the black pattern: two rows of large ragged blotches, the upper one tied together along its
    top; smaller ones on the back and low on the flank; upright bars on the tail stalk."""
    ragged = 1.5 * (noise(d * 0.75, t * 26, 21) - 0.5) + 0.9 * (noise(d * 1.6, t * 50, 22) - 0.5)
    result = np.zeros(np.shape(d))
    for seed, middle, high, every, half, first, strength in ((1, 0.345, 0.092, 4.1, 1.45, 28.5, 1.0), (2, 0.575, 0.078, 4.1, 1.40, 30.4, 0.96),
                                                              (3, 0.735, 0.030, 4.1, 0.85, 41.0, 0.70), (4, 0.115, 0.050, 5.3, 1.75, 27.5, 0.62)):
        number = np.round((d - first) / every)
        high = high * np.interp(d, [55, 80], [1.0, 1.35])
        size, shift, lift = (paintkit.cell_random(number, 0 * number, seed * 10 + i) for i in range(3))
        # Each leans forward at the top.
        off = d - first - number * every - 1.5 * (shift - 0.5) + 9.0 * (t - middle)
        across = np.abs(off + ragged) / (half * (0.72 + 0.56 * size))
        around = np.abs(t - middle - 0.03 * (lift - 0.5) + 0.018 * ragged) / (high * (0.78 + 0.44 * lift))
        shape = np.maximum(across, around) * 0.6 + np.hypot(across, around) * 0.4
        result = np.maximum(result, strength * step(1.18, 0.92, shape) * (d > first - every * 0.6))
    # The upper row grows out of a dark line that carries on the stripe behind the eye.
    line = step(0.046, 0.022, np.abs(t - 0.285 + 0.020 * ragged)) * step(24, 27, d) * step(62, 44, d)
    result = np.maximum(result, 0.88 * line)
    return result * step(82.0, 80.0, d + 0.4 * ragged)


def paint_skin(mask, attrs):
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

    wave = 0.05 * (noise(d * 0.2, t * 3, 1) - 0.5) + 0.03 * (noise(d * 0.6, t * 6, 2) - 0.5)
    pale = t - 0.10 * step(62, 80, d) * step(0.6, 0.95, t)      # no white belly over the anal fin
    colour = ramp(np.clip(pale + wave * step(0.2, 0.5, t), 0, 1), *BACK_TO_BELLY)
    # Golden flecks along the flank and over the back
    fleck = noise(scale_d * 0.55, scale_t * 14, 3)
    colour = mix(colour, (222, 182, 102), 0.45 * step(0.50, 0.85, fleck) * step(0.12, 0.30, t) * step(0.85, 0.7, t))
    colour = mix(colour, (84, 69, 40), 0.26 * step(0.45, 0.15, fleck) * step(0.80, 0.60, t))
    colour = lit(colour, k)

    # The pattern follows whole scales half way: its edges step with them.
    own, scaled_dark = blotches(d, t), blotches(scale_d, scale_t)
    dark = 0.4 * own + 0.6 * scaled_dark
    rim = np.clip(step(0.02, 0.3, dark) * step(0.7, 0.3, dark), 0, 1)
    colour = mix(colour, (232, 200, 130), 0.18 * rim * step(0.2, 0.35, t))
    colour = mix(colour, DARK, 0.86 * dark)

    # Scales: a pale rounded rear edge on the light ground, all but hidden in the dark.
    scaled = step(0.95, 0.80, t) * step(84.0, 82.0, d)
    chance = paintkit.cell_random(column, row, 5)
    edge = np.hypot((cx - 0.10) * 1.0, (cy - 0.5) * 1.05)
    colour *= (1 + scaled * (0.12 * (chance - 0.5) + 0.07 * step(0.25, 0.60, edge) - 0.17 * step(0.70, 0.86, edge)))[..., None]
    # The lateral line: a small pale pore on every scale of one row.
    line_row = np.floor(np.median(ys[mask & (np.abs(k - 3.35) < 0.06)]) / SCALE[1])
    pore = (d > 30) & (d < 82) & (row == line_row) & (np.abs(cx - 0.55) < 0.25) & (np.abs(cy - 0.5) < 0.2)
    colour = mix(colour, (190, 164, 108), 0.26 * pore)

    # Base of the tail fin: a dark bar, a pale one, and a dark edge from which the rays spring; all bulge backwards.
    bulge = d - 2.0 * np.sqrt(np.clip(1 - ((h - AXIS) / 5.0) ** 2, 0, 1)) + 0.5 * (noise(h * 0.9, d * 0.4, 9) - 0.5)
    sheet = step(1.0, 2.2, k) * 0.35 + 0.65
    colour = mix(colour, DARK, 0.86 * step(79.4, 79.9, bulge) * step(81.7, 81.2, bulge))
    colour = mix(colour, np.array((226, 194, 132)) * sheet[..., None], 0.92 * step(81.2, 81.7, bulge) * step(83.3, 82.9, bulge))
    colour = mix(colour, (50, 40, 29), 0.94 * step(82.9, 83.3, bulge))

    colour *= (1 - 0.22 * (t < 0.022) * (d > 31.3) * (d < 81.4))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.22, 0.03, behind) * step(0.8, 1.8, k) * step(6.8, 5.8, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# The two stripes behind the eye: points (d, h) and their half widths.
UPPER_STRIPE = ([(7.6, 10.4), (11.0, 11.2), (15.0, 12.2), (20.0, 12.9), (25.0, 12.9), (29.0, 12.7)], [0.50, 0.85, 1.10, 1.15, 1.30, 1.5])
LOWER_STRIPE = ([(7.7, 8.9), (9.8, 7.5), (12.5, 6.5), (15.5, 6.5), (20.0, 7.1), (25.0, 7.2), (28.5, 7.4)], [0.50, 0.70, 0.85, 0.85, 1.05, 1.0, 1.0])
# Black blotches on the crown, on both sides of the middle: d, x, half length, half width.
CROWN = [(2.6, 0.0, 0.6, 1.5), (4.9, 1.6, 0.85, 1.5), (7.8, 0.0, 0.6, 0.8), (9.6, 2.1, 1.7, 0.95), (13.6, 1.0, 1.7, 0.8), (14.6, 3.8, 1.8, 0.9),
         (18.6, 2.6, 1.6, 1.2), (22.0, 0.0, 1.5, 1.3), (23.2, 4.2, 1.8, 1.1), (26.6, 1.9, 1.3, 1.2)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Large scales on a flat snake-like head: olive with black blotches above, two black stripes behind the eye, golden cheeks."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt, bh = block(d), block(t), block(h)
    ragged = 1.0 * (noise(bd * 0.8, bh * 0.8, 17) - 0.5) + 0.7 * (noise(bd * 1.7, bh * 1.7, 18) - 0.5)
    # Colour by height within the head: on the upper jaw there is no throat below.
    lowest, highest = np.interp(d, [0, 8, 10.4, 16, 28], [3.4, 2.8, 2.1, 1.2, 0.4]), np.interp(d, [0, 3.4, 8, 10.4, 16.4, 28], [8.5, 10.2, 12.2, 13.1, 15.1, 17.4])
    share = np.clip((highest - h) / (highest - lowest), 0, 1)
    head = ramp(share, [0.0, 0.18, 0.30, 0.46, 0.60, 0.74, 0.88, 1.0],
                [(104, 90, 49), (105, 90, 49), (120, 100, 54), (150, 121, 65), (170, 139, 79), (196, 168, 104), (222, 200, 144), (232, 216, 170)])
    head *= (1 + 0.22 * (0.6 * noise(bd * 0.8, bh * 0.8, 12) + 0.4 * noise(bd * 1.7, bh * 1.7, 13) - 0.5))[..., None]
    head = lit(head, k)
    side = step(1.75, 2.15, k)

    # Preopercle and gill cover: a pale rim, a dark crease behind it.
    rim = PREOPERCLE - ring
    crease = step(0.10, 0.45, -rim) * step(1.35, 0.9, -rim)
    head = mix(head, (222, 184, 112), 0.30 * side * step(0.12, 0.04, np.abs(rim)))
    head *= (1 - 0.22 * side * crease)[..., None]
    # Large scales on cheek and gill cover
    scale_row = np.floor(ys / 7.0)
    a, b = np.mod(xs / 8.0 + 0.5 * (scale_row % 2), 1), np.mod(ys / 7.0, 1)
    head *= (1 - 0.13 * step(0.72, 0.88, np.hypot((a - 0.08) * 1.0, (b - 0.5) * 1.05)) * (d > 9) * (share < 0.9))[..., None]

    # Crown.
    mottle = 1.0 * (noise(bd * 0.7, x * 0.9 + 40, 15) - 0.5) + 0.7 * (noise(bd * 1.5, x * 1.8 + 40, 16) - 0.5)
    crown = np.zeros(np.shape(d))
    for at, out, long_, wide in CROWN:
        off = np.hypot((d - at) / long_, (np.abs(x) - out) / wide) + 0.75 * mottle
        crown = np.maximum(crown, step(1.12, 0.80, off))
    head = mix(head, (46, 39, 24), 0.78 * crown * step(2.25, 1.9, k))

    # The stripes with their pale edges.
    for (points, half), strength in ((UPPER_STRIPE, 0.88), (LOWER_STRIPE, 0.88)):
        dist, where = paintkit.polyline_distance(d, h + 0.9 * ragged, points)
        width = np.interp(where, np.linspace(0, 1, len(half)), half)
        ahead = d > points[0][0] - 0.3
        head = mix(head, (240, 206, 136), 0.42 * ahead * step(width + 0.9, width + 0.45, dist) * step(1.7, 2.0, k))
        head = mix(head, DARK, strength * step(width + 0.30, width - 0.05, dist) * ahead * step(1.72, 1.95, k))
    # A few loose flecks on the lower cheek
    loose = step(0.66, 0.76, noise(bd * 0.75, bh * 1.1, 14)) * step(0.70, 0.76, share) * step(0.95, 0.88, share) * (d > 9.5)
    head = mix(head, (70, 54, 34), 0.62 * loose)

    # membrane along the rear edge
    head = mix(head, (170, 134, 76), 0.35 * step(GILL_RING - 0.12, GILL_RING - 0.07, ring) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    # branchiostegal rays under the cover
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.25, PREOPERCLE + 1.50, PREOPERCLE + 1.72)])
    head *= (1 - 0.10 * step(0.07, 0.03, fold) * step(4.9, 5.4, k) * step(6.9, 6.3, k))[..., None]

    # Upper lip: a thick pale roll with a dark groove above; the cleft runs on a little behind the corner.
    upper = h > mouth(d) - 0.05
    lip_top = mouth(d) + np.interp(d, [1.0, 4.0, 8.0, 11.0], [0.75, 1.0, 1.35, 0.5])
    head = mix(head, (170, 138, 84), 0.45 * (d < 11.0) * upper * (h < lip_top) * (k > 2.5))
    head = mix(head, (58, 46, 30), 0.62 * (d < 11.0) * step(0.42, 0.18, np.abs(h - lip_top)) * upper * (k > 2.5))
    head = mix(head, (50, 31, 24), 0.80 * (d > 1.5) * (d < 11.6) * (np.abs(h - mouth(d)) < np.interp(d, [2, 9, 11.6], [0.30, 0.34, 0.15])) * (k > 3.9))

    # The eye sits in a dark ring; the tubular nostrils lie in front of it.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (62, 52, 30), 0.60 * step(1.55, 1.22, socket) * (k > 1.8))
    head = mix(head, (30, 25, 16), 0.75 * (np.hypot(d - 3.0, h - 9.3) < 0.34) * (k > 1.2))
    return head


def paint_jaw(attrs):
    """Golden like the cheek, paler towards the throat, with a dusky lip and tip."""
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.25, 2.0, 2.7, 3.3, 4.0], [(188, 152, 96), (204, 168, 106), (238, 206, 146), (232, 212, 164), (226, 212, 172), (224, 212, 176)])
    colour = mix(colour, (96, 76, 46), 0.50 * step(3.6, 2.4, k) * step(0.62, 0.74, noise(d * 0.62, k * 1.8, 6)))
    colour = mix(colour, (112, 92, 54), 0.72 * step(3.4, 1.2, d) * step(4.4, 2.6, k))
    colour *= (1 + 0.12 * (noise(d * 1.3, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (104, 70, 48), 0.60 * (k < 1.16))


def paint_eye(attrs):
    """Dark brown iris, a thin golden ring round a large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"] / U, attrs[..., 1] / EYE["radius"] / U
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(142, 98, 48), (116, 80, 42), (78, 58, 34)])
    colour = np.where((radius < 0.70)[..., None], (232, 176, 82), colour)
    colour = np.where((radius < 0.56)[..., None], (12, 11, 13), colour)
    colour = np.where((radius > 0.97)[..., None], (44, 36, 23), colour)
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


def paint_long(m, p, seed, ground, base_spots):
    """Olive-brown membrane between fine dark rays, small pale flecks in slanting rows, dark blotches at the foot."""
    d = (p + LENGTH / 2) / U
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], ground)
    colour *= (1 + 0.14 * (noise(d * 0.5, m.along * 3, seed) - 0.5))[..., None]
    rows = np.abs(np.mod(m.along * 4.0 + 0.5 * (m.cell % 2), 1) - 0.5) < 0.22
    colour = mix(colour, (190, 168, 112), 0.34 * rows * (m.along > 0.22) * (m.along < 0.92) * (np.abs(m.across - 0.5) < 0.30))
    colour = mix(colour, (66, 54, 34), 0.42 * (m.ray < 0.0055))
    if base_spots:
        blotch = step(0.44, 0.58, noise(d * 0.42, 0 * d + 3.5, seed + 1)) * step(0.46, 0.30, m.along + 0.16 * (noise(d * 1.3, m.along * 4, seed + 2) - 0.5))
        colour = mix(colour, DARK, 0.66 * blotch)
    colour = mix(colour, (50, 41, 27), 0.45 * step(0.90, 0.96, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_fan(m, seed, ground, line, strength, branch=0.45, bands=()):
    """A fan of fine lines: the rays and, further out, their branches."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.93, 1.0], ground)
    colour *= (1 + 0.12 * (noise(m.position * 16, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0055) & (m.along > branch)
    colour = mix(colour, line, strength * ((m.ray < 0.0055) | twig))
    for at in bands:
        off = np.abs(m.along - at - 0.02 * np.sin(m.cell * 1.7))
        colour = mix(colour, (44, 35, 24), 0.35 * (off < 0.035) * (np.abs(m.across - 0.5) < 0.36))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


OLIVE = [(136, 116, 68), (142, 122, 74), (128, 110, 66), (96, 82, 50)]
SOOT = [(112, 94, 58), (110, 92, 58), (88, 74, 48), (66, 55, 37)]
TAIL = [(60, 48, 34), (74, 61, 43), (82, 68, 48), (62, 52, 38), (48, 40, 30)]
AMBER = [(110, 84, 46), (178, 138, 74), (182, 142, 78), (156, 120, 66), (120, 92, 52)]
PALE = [(206, 186, 138), (196, 172, 120), (176, 148, 98), (150, 124, 80), (132, 108, 70)]
FIN_PAINTERS = {"dorsal": lambda m, p: paint_long(m, p, 41, OLIVE, True), "anal": lambda m, p: paint_long(m, p, 51, SOOT, False),
                "caudal": lambda m, p: paint_fan(m, 31, TAIL, (128, 108, 78), 0.50, 0.30), "pectoral": lambda m, p: paint_fan(m, 61, AMBER, (96, 70, 38), 0.55, 0.55, (0.40, 0.58, 0.76)),
                "pelvic": lambda m, p: paint_fan(m, 71, PALE, (134, 102, 66), 0.45, 0.6)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (70, 52, 38), True
    px, py = LAYOUT["mouth"]
    colour[py:py + THROAT, px:px + PATCH] = ramp(np.linspace(0, 1, THROAT), [0.10, 0.20, 0.50, 1.0], [(128, 98, 62), (206, 152, 128), (186, 112, 98), (84, 42, 38)])[:, None]
    alpha[py:py + THROAT, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p)
        fin_alpha &= within(p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, bones, end, outline, share):
    """Lowers a long fin to a share of its height. Its foot follows the slope of the back, so each part is also
    turned a little, which keeps the foot on the body and the parts together."""
    for (name, _, front), (_, _, back) in zip(bones, [*bones[1:], (None, None, end)]):
        slope = float((outline(back) - outline(front)) / (back - front))
        clip.hold(name, "scale", (1, share, 1))
        clip.hold(name, "rotation", (np.degrees(np.arctan(slope) - np.arctan(slope * share)), 0, 0))


def ripple(clip, bones, degrees, lag, cycles=1):
    """A slight wave along a long fin: its parts lean a little one after the other."""
    for i, (name, _, _) in enumerate(bones):
        clip.rotate(name, lambda phase, l=lag + 50 * i: (0, 0, degrees * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}

    # In wait near the bottom: the body is all but still, the pectorals scull in turn, the long fins ripple, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("rear", 0.7, 0), ("tail", 1.3, 60), ("caudal_fin", 3.0, 120)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 1, l + 80), s * (-2 + 13 * animkit.sine(phase, 1, l)), s * 10 * animkit.sine(phase, 1, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 2.5 * animkit.sine(phase, 1, l + 60)))
    ripple(idle, DORSAL_BONES, 4.5, 40)
    ripple(idle, ANAL_BONES, 3.5, 200)
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # 0.7 lengths a second: short even beats, not quite two a second, that run through the whole long body.
    swim = animkit.Clip(0.55, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 5.5, 45), ("tail", 8.5, 110), ("caudal_fin", 11.5, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 6, s * (2 + 2 * animkit.sine(phase, 1, 60))))
    ripple(swim, DORSAL_BONES, 3.0, 130)
    ripple(swim, ANAL_BONES, -3.0, 150)
    clips["swim"] = swim

    # The burst: the hind half whips, the long fins fold down, the paired fins lie against the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 40), ("tail", 17.0, 100), ("caudal_fin", 19.0, 160)])
    fold(dart, DORSAL_BONES, 81.0, top, 0.50)
    fold(dart, ANAL_BONES, 80.0, bot, 0.55)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 18, 0))
    clips["dart"] = dart

    # Out of the water, on its side: two bursts in which head and tail lift and slap back, then a twitch.
    flop = animkit.Clip(1.5, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -18), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold(flop, DORSAL_BONES, 81.0, top, 0.60)
    fold(flop, ANAL_BONES, 80.0, bot, 0.60)
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_DROP = float(8.3 * U - y(9))     # the fish then lies on its flank at the height of its feet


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
