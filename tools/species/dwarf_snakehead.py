"""Dwarf snakehead (Channa gachua): model, texture and animations.

    python tools/species/dwarf_snakehead.py            writes the three asset files
    python tools/species/dwarf_snakehead.py --layout   writes a texture that shows the layout instead

A fish of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the tip
of the tail. All lengths below are per cent of that total length: `d` behind the tips of the nostril tubes,
`h` above the lowest point of the belly, which lies at y = 0.2. Proportions are measured on photographs
from the side: head 27, greatest depth 15.5, tail stalk 9 deep, eye at 7, dorsal fin from 31 to 84, anal
fin from 48 to 82, tail fin from 84.5 on.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "dwarf_snakehead"
WIDTH, HEIGHT = 512, 256
DENSITY = 150       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 230
LENGTH = 2.88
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
    (21.0, 14.8, 0.4, 6.8),
    (27.0, 15.3, 0.2, 6.8),
    (36.0, 15.5, 0.0, 6.6),
    (48.0, 15.4, 0.1, 6.1),
    (58.0, 14.9, 0.5, 5.4),
    (67.0, 14.0, 1.0, 4.5),
    (76.0, 12.5, 1.6, 3.2),
    (84.5, 10.9, 2.1, 1.9),
    (92.0, 10.9, 2.1, 1.9),
])
JOINTS = (48.0, 67.0, 84.5)     # body | rear | tail | caudal fin
AXIS = 6.5                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly round, flatter towards the tail.
BODY_SHAPE = [(0.46, 0.045), (0.81, 0.180), (0.98, 0.37), (1.00, 0.57), (0.84, 0.800), (0.48, 0.955)]
TAIL_SHAPE = [(0.44, 0.050), (0.77, 0.180), (0.96, 0.36), (1.00, 0.55), (0.84, 0.780), (0.50, 0.945)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
SLEEVE = (0, 2, 4, 5, 7)    # the points of a ring that suffice for the sleeve inside the slender tail stalk

# The head, ring by ring: d, half width x and height h of every point. It is broad and flat on top, round in
# plan, a wedge from the side. Point 2 is the edge of the skull; the eye sits on the flat between the points 2 and 3.
HEAD = [
    [(1.3, 0.0, 8.5), (1.35, 1.2, 8.45), (1.6, 2.2, 8.2), (2.0, 2.95, 7.6), (2.1, 3.1, 7.1), (2.1, 3.05, 6.65), (1.5, 1.7, 6.6), (0.9, 0.0, 6.6)],
    [(4.2, 0.0, 10.2), (4.2, 2.0, 10.1), (4.2, 3.7, 9.6), (4.2, 4.65, 7.0), (4.2, 4.85, 6.3), (4.2, 4.75, 5.65), (4.2, 2.4, 5.6), (4.2, 0.0, 5.6)],
    # corner of the mouth, behind the eye: the last points are the throat
    [(10.4, 0.0, 12.9), (10.4, 2.8, 12.75), (10.4, 4.95, 11.9), (10.4, 6.15, 7.9), (10.4, 6.4, 5.7), (10.4, 6.1, 3.4), (10.4, 4.2, 1.7), (10.4, 0.0, 1.1)],
    # edge of the preopercle, sweeping forward to the throat; behind it a dip
    [(15.6, 0.0, 14.1), (15.8, 3.2, 13.9), (16.4, 5.75, 12.7), (17.2, 7.0, 9.3), (17.4, 7.25, 6.3), (16.6, 6.65, 3.2), (14.6, 4.3, 1.1), (13.6, 0.0, 0.6)],
    [(16.8, 0.0, 14.3), (17.0, 3.25, 14.1), (17.6, 5.80, 12.8), (18.4, 6.9, 9.4), (18.6, 7.1, 6.3), (17.8, 6.5, 3.2), (15.6, 4.3, 1.0), (14.6, 0.0, 0.5)],
    # rear edge of the gill cover
    [(24.0, 0.0, 15.15), (24.3, 3.5, 14.85), (25.2, 6.2, 13.2), (26.7, 7.4, 10.0), (27.3, 7.65, 6.9), (26.4, 7.0, 3.5), (23.0, 4.4, 0.9), (21.0, 0.0, 0.35)],
]
STEP = (0.0, 0.0, 0.35, 0.60, 0.75, 0.65, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 8, 9, 11
EYE = dict(d=7.2, h=9.35, radius=1.85)  # per cent
EYE_RIM = 1.22
EYE_SIZE = int(np.ceil(EYE["radius"] * U * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.9, 2.3, 6.7, 4.9), (4.0, 4.55, 5.8, 3.4), (11.0, 6.0, 3.4, 0.65)]
JAW_PIVOT = (10.6, 3.7)
GAPE = 28

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (378, 2), "dorsal": (2, 116), "anal": (265, 130), "jaw": (442, 130), "pectoral": (2, 193), "pelvic": (86, 193),
          "eye": (152, 193), "mouth": (188, 193), "gills": (198, 193), "tube": (208, 193)}
PATCH = 6       # side of the plain patch
THROAT = 24     # height of the patch with the lining of the mouth


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth and its end behind the corner."""
    return np.interp(d, [2.1, 4.2, 10.4, 12.0], [6.65, 5.65, 3.4, 2.9])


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
    end[:, 2] += np.array((0.3, 0.8, 1.6, 2.2, 2.4, 1.9, 0.9, 0.3)) * U
    return [
        *head,
        shoulder,
        section([35.0, 35.2, 35.8, 36.4, 36.6, 36.0, 34.4, 33.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(76.0, TAIL_SHAPE),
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
    dorsal = long_fin(31.0, 84.0, 35, ([0, 0.03, 0.10, 0.30, 0.70, 0.90, 0.97, 1], [1.9, 3.0, 3.8, 4.7, 5.8, 6.1, 5.2, 3.2]), ([0, 0.1, 0.6, 0.9, 1], [1.3, 2.2, 3.1, 4.1, 4.4]))
    anal = long_fin(48.4, 82.0, 22, ([0, 0.06, 0.25, 0.70, 0.90, 1], [1.4, 2.6, 3.6, 4.3, 4.1, 2.2]), ([0, 0.1, 0.6, 0.9, 1], [1.4, 2.4, 3.6, 4.6, 4.8]), down=True)
    # Tail fin: a rounded fan, broadest behind its middle.
    half = [(87.0, 5.4), (90.0, 7.3), (93.0, 8.3), (95.8, 8.0), (98.0, 6.3), (99.4, 3.6), (100.0, 1.0)]
    edge = [(d, AXIS + h) for d, h in half] + [(d, AXIS - h) for d, h in half[::-1]]
    tips = along_contour(edge, 15)
    caudal = [((float(z(84.5)), float(y(b))), (float(z(t[0])), float(y(t[1])))) for b, t in zip(np.linspace(AXIS + 4.0, AXIS - 4.0, 15), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (p * U, r * U)) for q, (p, r) in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.8, [(5.2, 5.0), (8.6, 5.9), (11.3, 4.7), (12.9, 2.3), (13.3, -0.5), (12.4, -3.4), (10.0, -5.5), (6.8, -6.0), (4.2, -4.8)], 15)
    pelvic = paired(0.7, [(4.0, 1.2), (5.6, 1.2), (6.5, 0.6), (6.4, -0.4), (5.2, -1.4), (3.4, -1.5)], 6)
    return {
        "dorsal": Strip(dorsal, [30.7, 34.5, JOINTS[0], JOINTS[1], 76.0, 84.0, 90.5]),
        "anal": Strip(anal, [47.8, 52.0, JOINTS[1], 76.0, 82.5, 88.0], down=True),
        "caudal": Fin(caudal, [0, 2, 5, 7, 9, 12, 14], embed=0.07),
        "pectoral": Fin(pectoral, [0, 4, 10, 14], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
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
PECTORAL_ORIGIN = place([(28.4, 6.1, 5.2)])[0]
PECTORAL_ALONG = unit([0.52, -0.30, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place([(31.5, 2.4, 0.8)])[0]
PELVIC_ALONG = unit([0.36, -0.42, 0.83])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 1, 0]), PELVIC_ALONG))

# Name, parent and front end of the parts of the long fins; each pivot lies on the outline of the body.
DORSAL_BONES = [("dorsal_fin_1", "body", 31.0), ("dorsal_fin_2", "rear", JOINTS[0]), ("dorsal_fin_3", "tail", JOINTS[1])]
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
        return [(px + PATCH / 2 + (0.8 if i % 2 else -0.8), py + 1.5 + (THROAT - 3) * np.clip((p[2] + LENGTH / 2) / U / 11.0, 0, 1)) for i, p in enumerate(points)]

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
        reach = 0.036 + 0.42 * ring[:, 0].max()
        chosen = SLEEVE if index == FIRST_CAUDAL else tuple(range(POINTS))
        ring = ring[list(chosen)]
        sleeve = Loft([(ring - centre) * (0.78, 0.89, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=chosen.index(WIDEST))
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor rises to a tongue, which
    # closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 1.2 if d < 1.0 else 0.0
        return place([(d, 0, lip + (0.0 if sweep else 0.7)), (d + sweep, w, lip), (d + sweep, 0.93 * w, chin + 0.46 * depth), (d + 0.6 * sweep, 0.62 * w, chin + 0.10 * depth), (d + 0.7 * sweep, 0, chin)])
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

    outer, inner = circle(EYE_RIM, -0.010), circle(0.72, 0.028)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The nostrils end in a pair of long tubes that stand out over the upper lip: a narrow roof each.
    px, py = LAYOUT["tube"]
    for side in (1, -1):
        for out in (0, 1):
            rib = place([(2.6, 2.1, 8.9), (0.0, 2.35, 8.35), (0.1, 2.0 + 0.7 * out, 7.9), (2.7, 1.65 + 0.9 * out, 8.1)]) * (side, 1, 1)
            body.add(rib, [(px + 1, py + 1), (px + 11, py + 1), (px + 11, py + 3), (px + 1, py + 3)], outward=(side * (out - 0.5), 0.5, 0), island="tube")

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
                  mouth=CORNER_RING, lip=LIP, eye=[(point, uv) for point, uv, _ in circle(1.1, 0.020)[::2]], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def blunt(loft):
    """The skin for afar: the snout ends in a small blunt ring, so that the lower jaw drawn from it is as long as the upper."""
    plain = Loft(loft.rings, DENSITY, anchor=WIDEST)
    plain.flat = loft.flat
    plain.rings[0] = place([(0.7, 0.0, 8.2), (0.7, 1.0, 8.15), (0.7, 1.8, 8.0), (0.7, 2.3, 7.6), (0.7, 2.4, 7.2), (0.7, 2.3, 6.8), (0.7, 1.3, 6.7), (0.7, 0.0, 6.7)])
    return plain


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Umber above, a bluish grey-brown flank, a pale blue-grey belly.
BACK_TO_BELLY = ([0.00, 0.12, 0.25, 0.38, 0.52, 0.66, 0.78, 0.88, 1.00],
                 [(80, 67, 50), (86, 72, 54), (102, 87, 66), (122, 107, 83), (136, 122, 98), (152, 138, 112), (174, 163, 140), (196, 192, 178), (202, 202, 194)])
DARK = (50, 43, 40)
ORANGE = (226, 122, 48)
CREAM = (222, 204, 170)
SCALE = (6.0, 5.0)  # texels: about 41 scales along the flank, as counted on the species


def FORM(k):
    """Brightness round the girth. It runs against the light of the game, which leaves the flank darkest, so that
    the facets do not show as stripes along the whole fish."""
    return np.interp(k, [0.0, 0.6, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0],
                     [0.94, 0.99, 1.02, 1.05, 1.07, 1.28, 1.34, 1.52, 1.52, 1.50, 1.42, 1.32, 1.10, 1.02])


def lit(colour, k):
    """The painted form. Where it would overexpose a colour, the hue is kept and not the brightness."""
    colour = colour * FORM(k)[..., None]
    return colour * np.minimum(1, 244 / np.maximum(colour.max(axis=-1), 1))[..., None]


def bars(d, t):
    """Strength 0..1 of the faint dark bars: a dozen, narrow, leaning forward from the back to the middle of the
    flank and back again below it, clearest on the hind half and lost above the belly."""
    ragged = 1.1 * (noise(d * 0.5, t * 9, 21) - 0.5) + 0.6 * (noise(d * 1.4, t * 30, 22) - 0.5)
    bend = 4.5 * np.abs(t - 0.40)
    place_ = (d - bend + ragged - 29.5) / 4.3
    number = np.round(place_)
    off = np.abs(place_ - number) * 4.3
    half = 0.85 + 0.35 * (paintkit.cell_random(number, 0 * number, 23) - 0.5)
    return step(half + 0.35, half - 0.35, off) * step(27, 33, d) * step(0.80, 0.62, t) * np.interp(d, [30, 55, 84], [0.60, 0.85, 1.0]) * np.interp(t, [0, 0.18, 0.3], [0.55, 0.75, 1.0])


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
    pale = t - 0.12 * step(52, 76, d) * step(0.55, 0.95, t)     # no white belly over the anal fin
    colour = ramp(np.clip(pale + wave * step(0.2, 0.5, t), 0, 1), *BACK_TO_BELLY)
    # A breath of blue over the flank, warm ochre behind the pectoral fin.
    colour = mix(colour, (104, 126, 138), 0.26 * step(0.28, 0.42, t) * step(0.88, 0.70, t) * (0.6 + 0.4 * noise(d * 0.2, t * 4, 4)))
    colour = mix(colour, (186, 146, 74), 0.50 * step(0.42, 0.58, t) * step(0.86, 0.74, t) * step(27, 33, d) * step(66, 44, d) * step(0.25, 0.7, noise(scale_d * 0.6, scale_t * 12, 3)))
    colour = lit(colour, k)

    # The bars follow whole scales half way: their edges step with them.
    dark = 0.6 * bars(d, t) + 0.4 * bars(scale_d, scale_t)
    colour = mix(colour, np.array(DARK) * np.interp(k, [2, 4], [1.0, 1.25])[..., None], 0.52 * dark)

    # Scales: large, each with a dusky rear edge; single ones are darker, as if the fish were dusted with soot.
    scaled = step(0.97, 0.84, t) * step(84.5, 82.5, d)
    chance = paintkit.cell_random(column, row, 5)
    edge = np.hypot((cx - 0.10) * 1.0, (cy - 0.5) * 1.05)
    colour *= (1 + scaled * (0.13 * (chance - 0.5) + 0.06 * step(0.25, 0.60, edge) - 0.17 * step(0.70, 0.86, edge)))[..., None]
    colour *= (1 - 0.20 * scaled * (chance > 0.90) * step(0.70, 0.55, t))[..., None]

    # Base of the tail fin: the flesh ends darker, and the rays spring from it.
    bulge = d - 2.0 * np.sqrt(np.clip(1 - ((h - AXIS) / 4.4) ** 2, 0, 1)) + 0.5 * (noise(h * 0.9, d * 0.4, 9) - 0.5)
    colour = mix(colour, (84, 76, 72), 0.65 * step(81.5, 84.2, bulge))

    colour *= (1 - 0.20 * (t < 0.022) * (d > 30.8) * (d < 84))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.32 * step(0.30, 0.03, behind) * step(0.8, 1.8, k) * step(6.8, 5.8, k))[..., None]
    # The blue-black blotch at the root of the pectoral fin, orange behind it.
    root = np.hypot((d - 29.2) / 1.7, (h - 5.6) / 2.6)
    colour = mix(colour, (214, 122, 58), 0.55 * step(1.55, 1.25, root) * (d > 28.4))
    colour = mix(colour, (44, 60, 78), 0.85 * step(1.10, 0.85, root))

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Large plates on a broad flat head: dark umber with fine soot above, a rusty patch on the cheek, blue-white below."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh, bx = block(d), block(h), block(x)
    ragged = 1.0 * (noise(bd * 0.7, bh * 0.7, 17) - 0.5) + 0.6 * (noise(bd * 1.6, bh * 1.6, 18) - 0.5)
    # Colour by height within the head: on the upper jaw there is no throat below.
    lowest, highest = np.interp(d, [0, 10.4, 16, 28], [3.2, 1.6, 0.8, 0.2]), np.interp(d, [0.7, 4.2, 10.4, 16.4, 28], [8.3, 10.2, 12.9, 14.1, 15.3])
    share = np.clip((highest - h) / (highest - lowest), 0, 1)
    head = ramp(np.clip(share + 0.03 * ragged, 0, 1), [0.0, 0.18, 0.32, 0.48, 0.62, 0.76, 0.90, 1.0],
                [(74, 60, 45), (78, 63, 47), (92, 75, 55), (114, 94, 70), (140, 119, 90), (170, 155, 128), (190, 189, 180), (198, 202, 198)])
    head *= (1 + 0.20 * (0.6 * noise(bd * 0.8, bh * 0.8 + bx * 0.4, 12) + 0.4 * noise(bd * 1.7, bh * 1.7 + bx * 0.8, 13) - 0.5))[..., None]
    # rusty and ochre patches on cheek and gill cover, blue on the rear corner of the cover
    rust = step(0.44, 0.66, noise(d * 0.24, h * 0.42, 14) + 0.10 * ragged) * step(0.34, 0.46, share) * step(0.84, 0.70, share) * step(10.0, 12.5, d)
    head = mix(head, (170, 112, 54), 0.52 * rust)
    head = mix(head, (92, 118, 130), 0.40 * step(19.5, 23.0, d + ragged) * step(0.42, 0.56, share) * step(0.86, 0.72, share))
    head = lit(head, k)
    side = step(1.75, 2.15, k)

    # Preopercle and gill cover: a pale rim, a dark crease behind it.
    rim = PREOPERCLE - ring
    crease = step(0.10, 0.45, -rim) * step(1.35, 0.9, -rim)
    head = mix(head, (184, 154, 110), 0.24 * side * step(0.14, 0.04, np.abs(rim)))
    head *= (1 - 0.20 * side * crease)[..., None]
    # The large plates of the crown and the scales of cheek and gill cover
    scale_row = np.floor(ys / 7.0)
    a, b = np.mod(xs / 8.0 + 0.5 * (scale_row % 2), 1), np.mod(ys / 7.0, 1)
    head *= (1 - 0.17 * step(0.72, 0.88, np.hypot((a - 0.08) * 1.0, (b - 0.5) * 1.05)) * (d > 9.5) * (share < 0.9))[..., None]
    plates = np.minimum(np.abs(np.mod(bd + 0.5 * np.abs(x), 5.2) - 2.6), 99) < 0.22
    head *= (1 - 0.13 * plates * step(2.2, 1.8, k) * (d > 4.5))[..., None]

    # Soot: small dark freckles over crown and cheek, and a dusky streak from the eye towards the gill opening.
    freckle = step(0.66, 0.78, noise(bd * 1.05 + 9, bh * 1.05 + bx * 1.2, 15)) * step(0.72, 0.60, share)
    head = mix(head, (44, 35, 29), 0.52 * freckle)
    dist, where = paintkit.polyline_distance(d, h + 0.8 * ragged, [(8.5, 9.4), (13.0, 9.7), (19.0, 9.3), (25.0, 8.6)])
    head = mix(head, (56, 45, 38), np.interp(where, [0, 1], [0.55, 0.30]) * step(1.3, 0.7, dist) * step(1.8, 2.05, k))

    # membrane along the rear edge
    head = mix(head, (156, 134, 110), 0.40 * step(GILL_RING - 0.12, GILL_RING - 0.07, ring) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    # branchiostegal rays under the cover
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.25, PREOPERCLE + 1.50, PREOPERCLE + 1.72)])
    head *= (1 - 0.10 * step(0.07, 0.03, fold) * step(4.9, 5.4, k) * step(6.9, 6.3, k))[..., None]

    # Upper lip: a blue-white roll with a dark groove above; the cleft runs on a little behind the corner.
    upper = h > mouth(d) - 0.05
    lip_top = mouth(d) + np.interp(d, [1.0, 4.0, 8.0, 11.0], [0.7, 0.9, 1.1, 0.4])
    head = mix(head, (158, 158, 146), 0.55 * (d < 11.0) * upper * (h < lip_top) * (k > 2.5))
    head = mix(head, (54, 44, 36), 0.62 * (d < 11.0) * step(0.42, 0.18, np.abs(h - lip_top)) * upper * (k > 2.5))
    head = mix(head, (46, 30, 28), 0.80 * (d > 1.5) * (d < 11.6) * (np.abs(h - mouth(d)) < np.interp(d, [2, 9, 12.0], [0.26, 0.32, 0.15])) * (k > 3.9))

    # The eye sits in a dark ring.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    return mix(head, (52, 48, 42), 0.60 * step(1.65, 1.25, socket) * (k > 1.7))


def paint_jaw(attrs):
    """Blue-white lip, paler towards the throat, with a little soot on the chin."""
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.35, 2.0, 2.7, 3.3, 4.0], [(150, 172, 172), (158, 176, 172), (180, 176, 158), (196, 194, 180), (200, 202, 194), (198, 202, 198)])
    colour = mix(colour, (96, 82, 66), 0.42 * step(3.4, 2.4, k) * step(1.3, 1.6, k) * step(0.55, 0.72, noise(d * 0.62, k * 1.8, 6)))
    colour = mix(colour, (112, 100, 84), 0.45 * step(3.0, 1.2, d) * step(4.4, 2.6, k))
    colour *= (1 + 0.10 * (noise(d * 1.3, k * 4, 7) - 0.5))[..., None]
    colour *= (1 - 0.16 * step(5.0, 4.0, d) * step(2.6, 1.8, k))[..., None]     # its front catches more light than its sides
    return mix(colour, (96, 72, 62), 0.55 * (k < 1.12))


def paint_eye(attrs):
    """Orange-red iris with a bright inner ring round a large pupil, a turquoise rim, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"] / U, attrs[..., 1] / EYE["radius"] / U
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(204, 114, 54), (178, 88, 44), (112, 62, 42)])
    colour = np.where((radius < 0.60)[..., None], (240, 176, 84), colour)
    colour = np.where((radius < 0.48)[..., None], (12, 11, 13), colour)
    colour = np.where((radius > 0.90)[..., None], ramp(b, [-0.9, 0.2, 0.9], [(96, 160, 176), (74, 124, 142), (54, 58, 58)]), colour)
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


def paint_long(m, p, seed, ground, hem, rust, edge):
    """Bluish grey membrane between fine dark rays, dusky at its foot, with a pale and orange hem of
    even width: `hem` is its width in per cent of the length, `rust` how orange it is."""
    d = (p + LENGTH / 2) / U
    colour = ramp(m.along, [0.0, 0.30, 0.75, 1.0], ground)
    colour *= (1 + 0.14 * (noise(d * 0.5, m.along * 3, seed) - 0.5))[..., None]
    colour = mix(colour, (62, 64, 72), 0.46 * step(0.42, 0.10, m.along + 0.12 * (noise(d * 0.5, 0 * d + 2.5, seed + 1) - 0.5)))
    colour = mix(colour, (50, 50, 58), 0.42 * (m.ray < 0.0040))
    below = (1 - m.along) * edge(d)      # distance from the edge of the fin
    colour = mix(colour, CREAM, 0.72 * step(2.0 * hem, 1.6 * hem, below))
    colour = mix(colour, ORANGE, rust * step(1.25 * hem, 0.95 * hem, below))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_tail(m):
    """The tail fin: dusky rays on blue-grey, faint bands across them, the same orange and cream hem all round."""
    colour = ramp(m.along, [0.0, 0.20, 0.60, 1.0], [(92, 82, 76), (106, 104, 104), (122, 134, 142), (122, 138, 148)])
    colour *= (1 + 0.12 * (noise(m.position * 14, m.along * 4, 31) - 0.5))[..., None]
    band = np.abs(np.mod(m.along * 6.0 + 0.25 * np.sin(m.cell * 1.9), 1) - 0.5)
    colour = mix(colour, (190, 158, 118), 0.32 * step(0.24, 0.12, band) * step(0.16, 0.3, m.along))
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0036) & (m.along > 0.42)
    colour = mix(colour, (46, 42, 44), 0.50 * ((m.ray < 0.0045) | twig))
    colour = mix(colour, CREAM, 0.72 * step(0.86, 0.89, m.along))
    colour = mix(colour, ORANGE, 0.88 * step(0.915, 0.94, m.along))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """A clear ochre fan with five dark bands across the rays, orange at its root."""
    colour = ramp(m.along, [0.0, 0.14, 0.32, 0.80, 1.0], [(204, 108, 46), (208, 118, 52), (198, 154, 88), (184, 156, 104), (190, 158, 110)])
    colour *= (1 + 0.10 * (noise(m.position * 16, m.along * 4, 61) - 0.5))[..., None]
    colour = mix(colour, (112, 78, 42), 0.26 * (m.ray < 0.0045))
    for i, at in enumerate((0.28, 0.45, 0.62, 0.79, 0.95)):
        off = np.abs(m.along - at - 0.012 * np.sin(m.cell * 1.7))
        colour = mix(colour, (66, 46, 34), (0.66 - 0.05 * i) * step(0.052, 0.030, off) * np.where(np.abs(m.across - 0.5) < 0.28, 0.86, 1.0))
    colour = mix(colour, (46, 60, 76), 0.8 * step(0.13, 0.09, m.along))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(196, 176, 140), (186, 158, 112), (190, 146, 94)])
    colour = mix(colour, (112, 84, 56), 0.45 * (m.ray < 0.0045))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def dorsal_edge(d):
    return np.interp(d, [31, 36, 47, 70, 80, 88], [2.6, 4.4, 5.6, 6.6, 7.4, 6.4])


def anal_edge(d):
    return np.interp(d, [48, 52, 58, 74, 82, 87], [2.2, 3.4, 4.4, 5.4, 6.2, 5.0])


SLATE = [(112, 110, 108), (116, 124, 132), (128, 146, 158), (138, 158, 170)]
FIN_PAINTERS = {"dorsal": lambda m, p: paint_long(m, p, 41, SLATE, 0.62, 0.88, dorsal_edge), "anal": lambda m, p: paint_long(m, p, 51, SLATE, 0.50, 0.55, anal_edge),
                "caudal": lambda m, p: paint_tail(m), "pectoral": lambda m, p: paint_pectoral(m), "pelvic": lambda m, p: paint_pelvic(m)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (70, 52, 46), True
    px, py = LAYOUT["tube"]
    colour[py:py + 4, px:px + 12] = ramp(np.linspace(0, 1, 12), [0, 0.5, 1], [(96, 78, 58), (132, 106, 74), (166, 138, 98)])
    alpha[py:py + 4, px:px + 12] = True
    px, py = LAYOUT["mouth"]
    colour[py:py + THROAT, px:px + PATCH] = ramp(np.linspace(0, 1, THROAT), [0.10, 0.20, 0.50, 1.0], [(140, 130, 116), (206, 158, 140), (186, 112, 102), (84, 42, 40)])[:, None]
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
    idle.track("root", "position", lambda phase: (0, 0.007 * animkit.sine(phase, 1, 30), 0))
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
    fold(dart, DORSAL_BONES, 84.0, top, 0.50)
    fold(dart, ANAL_BONES, 82.0, bot, 0.55)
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
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.036 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -18), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold(flop, DORSAL_BONES, 84.0, top, 0.60)
    fold(flop, ANAL_BONES, 82.0, bot, 0.60)
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_DROP = float(7.7 * U - y(9))     # the fish then lies on its flank at the height of its feet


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
