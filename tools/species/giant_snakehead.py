"""Giant snakehead (Channa micropeltes): model, texture and animations.

    python tools/species/giant_snakehead.py            writes the asset files
    python tools/species/giant_snakehead.py --layout   writes a texture that shows the layout instead

A fish of 70 cm total length at real size: 16 units to the block, so 11.2 units from the tip of the lower
jaw to the tip of the tail. All lengths below are per cent of that total length: `d` behind the tip of
the jaw, `h` above the lowest point of the belly, which lies at y = 0.2. Proportions are measured on
photographs from the side: head 25, greatest depth 17, eye at 5, dorsal fin from 27 to 82, anal fin
from 47 to 81, tail stalk 9.6 deep, tail fin from 84 on. Young fish have a texture of their own.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "giant_snakehead"
WIDTH, HEIGHT = 512, 256
LENGTH = 11.2
THIN = LENGTH / 4    # scales the small overlaps and line widths with the fish
DENSITY = 39.3      # texels per unit: a texel is about 1.6 mm of fish
EYE_DENSITY = 80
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
    (19.0, 14.5, 0.8, 6.2),
    (25.0, 15.9, 0.45, 6.7),
    (32.0, 16.8, 0.1, 7.0),
    (40.0, 17.2, 0.0, 7.05),
    (50.0, 17.0, 0.0, 6.8),
    (58.0, 16.4, 0.3, 6.2),
    (66.0, 15.3, 0.9, 5.2),
    (74.0, 13.8, 1.9, 4.0),
    (80.0, 12.7, 2.6, 2.9),
    (84.0, 12.4, 2.8, 2.1),
    (90.0, 12.4, 2.8, 2.1),
])
JOINTS = (46.0, 66.0, 84.0)     # body | rear | tail | caudal fin
AXIS = 7.6                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly a cylinder with a broad back.
BODY_SHAPE = [(0.44, 0.040), (0.79, 0.165), (0.97, 0.35), (1.00, 0.55), (0.86, 0.785), (0.50, 0.950)]
TAIL_SHAPE = [(0.45, 0.045), (0.78, 0.160), (0.96, 0.34), (1.00, 0.54), (0.86, 0.780), (0.52, 0.945)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. It is long, flat on top and pointed from the
# side, rounded in plan. Point 2 is the edge of the skull; the eye sits on the flat between the points 2 and 3.
HEAD = [
    [(1.0, 0.0, 8.7), (1.05, 1.3, 8.65), (1.3, 2.3, 8.4), (1.6, 2.8, 7.8), (1.7, 2.9, 7.15), (1.7, 2.85, 6.6), (1.1, 1.5, 6.55), (0.4, 0.0, 6.55)],
    [(3.0, 0.0, 9.8), (3.0, 2.0, 9.7), (3.0, 3.4, 9.2), (3.0, 4.05, 7.6), (3.0, 4.2, 6.75), (3.0, 4.1, 6.05), (3.0, 2.0, 6.0), (3.0, 0.0, 6.0)],
    [(6.9, 0.0, 11.1), (6.9, 2.6, 11.0), (6.9, 4.3, 10.35), (6.9, 5.0, 7.8), (6.9, 5.2, 6.2), (6.9, 5.05, 4.85), (6.9, 2.6, 4.8), (6.9, 0.0, 4.8)],
    # corner of the mouth, behind the eye: the last points are the throat
    [(9.0, 0.0, 11.7), (9.0, 2.7, 11.6), (9.0, 4.65, 10.9), (9.0, 5.5, 8.4), (9.0, 5.7, 6.3), (9.0, 5.45, 4.2), (9.0, 3.8, 2.7), (9.0, 0.0, 2.1)],
    # edge of the preopercle, sweeping forward to the throat; behind it a dip
    [(14.6, 0.0, 13.4), (14.8, 3.1, 13.2), (15.4, 5.4, 12.1), (16.2, 6.45, 9.6), (16.4, 6.65, 7.0), (15.6, 6.15, 3.9), (13.6, 4.1, 1.8), (12.6, 0.0, 1.3)],
    [(15.8, 0.0, 13.7), (16.0, 3.15, 13.5), (16.6, 5.45, 12.3), (17.4, 6.4, 9.7), (17.6, 6.55, 7.1), (16.8, 6.0, 3.9), (14.6, 4.1, 1.7), (13.6, 0.0, 1.2)],
    # rear edge of the gill cover
    [(22.3, 0.0, 15.2), (22.6, 3.3, 14.9), (23.5, 5.85, 13.5), (24.9, 7.05, 10.5), (25.6, 7.25, 7.6), (24.8, 6.75, 4.1), (21.4, 4.3, 1.3), (19.4, 0.0, 0.75)],
]
STEP = (0.0, 0.0, 0.30, 0.52, 0.60, 0.52, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 10, 12, 14
EYE = dict(d=5.1, h=8.95, radius=1.2)  # per cent
EYE_RIM = 1.16
EYE_SIZE = int(np.ceil(EYE["radius"] * U * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. A little longer than the upper.
JAW = [(0.0, 2.35, 6.65, 4.5), (2.8, 4.05, 6.2, 3.35), (6.9, 5.0, 5.0, 2.5), (9.7, 5.4, 4.15, 1.75)]
JAW_PIVOT = (9.2, 4.3)
GAPE = 26

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (390, 2), "dorsal": (2, 136), "anal": (280, 150), "jaw": (240, 196), "pectoral": (2, 208), "pelvic": (92, 208),
          "eye": (170, 208), "mouth": (206, 208), "gills": (216, 208)}
PATCH = 6       # side of the plain patch
THROAT = 24     # height of the patch with the lining of the mouth


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth and its end behind the corner."""
    return np.interp(d, [1.7, 3.0, 6.9, 9.0, 10.4], [6.6, 6.05, 4.85, 4.2, 3.9])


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
        section([30.0, 30.2, 30.6, 31.0, 31.0, 30.6, 29.4, 28.4], BODY_SHAPE),
        section(38.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, BODY_SHAPE),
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
    dorsal = long_fin(27.5, 82.0, 45, ([0, 0.03, 0.10, 0.30, 0.70, 0.90, 0.97, 1], [2.4, 3.6, 4.7, 5.2, 5.7, 5.7, 4.4, 2.4]), ([0, 0.1, 0.6, 0.9, 1], [1.8, 3.2, 4.4, 6.0, 6.4]))
    anal = long_fin(47.0, 81.0, 29, ([0, 0.06, 0.25, 0.70, 0.90, 1], [1.6, 2.9, 4.1, 4.6, 4.3, 2.0]), ([0, 0.1, 0.6, 0.9, 1], [1.7, 3.0, 4.2, 5.4, 5.6]), down=True)
    # Tail fin: a broad fan with a round edge.
    half = [(87.0, 5.7), (90.2, 7.4), (93.4, 8.2), (96.4, 7.7), (98.4, 5.8), (99.6, 3.1), (100.0, 0.9)]
    edge = [(d, AXIS + h) for d, h in half] + [(d, AXIS - h) for d, h in half[::-1]]
    tips = along_contour(edge, 17)
    caudal = [((float(z(84.0)), float(y(b))), (float(z(t[0])), float(y(t[1])))) for b, t in zip(np.linspace(AXIS + 4.6, AXIS - 4.6, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (p * U, r * U)) for q, (p, r) in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.9, [(6.0, 3.6), (9.2, 4.3), (11.8, 3.7), (13.3, 1.9), (13.6, -0.3), (12.8, -2.6), (10.7, -4.2), (7.6, -4.5), (4.8, -3.7)], 13)
    pelvic = paired(1.1, [(5.6, 2.1), (8.0, 2.1), (9.3, 1.2), (9.6, -0.2), (8.6, -1.7), (6.6, -2.5), (4.4, -2.3)], 8)
    return {
        "dorsal": Strip(dorsal, [27.2, 30.5, 38.5, JOINTS[0], 56.0, JOINTS[1], 75.0, 82.4, 89.5]),
        "anal": Strip(anal, [46.4, 50.5, 57.5, JOINTS[1], 75.0, 81.6, 87.6], down=True),
        "caudal": Fin(caudal, [0, 3, 6, 10, 13, 16], pad=0.025 * THIN, embed=0.09 * THIN),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], pad=0.025 * THIN, embed=0.07 * THIN),
        "pelvic": Fin(pelvic, [0, 3, 7], pad=0.025 * THIN, embed=0.07 * THIN),
    }


class Strip:
    """A long fin on the midline, cut into upright quads. The cuts between two bones lie on the axis about
    which the body bends there, so the fin stays whole however far it bends."""

    def __init__(self, rays, cuts, down=False, pad=0.02 * THIN, embed=0.09 * THIN):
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
        outer = np.full(len(cuts), 0.03 * THIN)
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
            lap = a - 0.03 * THIN if self.cuts[i] in JOINTS else a
            slope = lambda line: line[i] + (line[i + 1] - line[i]) * (lap - a) / (b - a)
            quad = [(lap, slope(self.inner)), (b, self.inner[i + 1]), (b, self.outer[i + 1]), (lap, slope(self.outer))]
            model.mesh(bone).add([(0, q, p) for p, q in quad], [self.pixel(p, q, LAYOUT[island]) for p, q in quad], outward=(-1, 0, 0), island=island, attrs=quad)

    def pixel(self, p, q, corner):
        return corner[0] + 1 + (p - self.at[0]) * DENSITY, corner[1] + 1 + (self.high - q + np.interp(p, self.at, self.foot)) * DENSITY


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place([(25.9, 6.0, 5.2)])[0]
PECTORAL_ALONG = unit([0.62, -0.34, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place([(30.5, 2.7, 0.7)])[0]
PELVIC_ALONG = unit([0.34, -0.28, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 1, 0]), PELVIC_ALONG))

# Name, parent and front end of the parts of the long fins; each pivot lies on the outline of the body.
DORSAL_BONES = [("dorsal_fin_1", "body", 27.5), ("dorsal_fin_2", "rear", JOINTS[0]), ("dorsal_fin_3", "tail", JOINTS[1])]
ANAL_BONES = [("anal_fin", "rear", 46.8), ("anal_fin_2", "tail", JOINTS[1])]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(9)), 0))
    body = model.bone("body", "root", (0, float(y(9)), float(z(29))))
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
        return [(px + PATCH / 2 + (0.8 if i % 2 else -0.8), py + 1.5 + (THROAT - 3) * np.clip((p[2] + LENGTH / 2) / U / 10.0, 0, 1)) for i, p in enumerate(points)]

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
        reach = 0.05 * THIN + 0.42 * ring[:, 0].max()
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

    outer, inner = circle(EYE_RIM, -0.008 * THIN), circle(0.70, 0.026 * THIN)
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
                  mouth=CORNER_RING, lip=LIP, eye=[(point, uv) for point, uv, _ in circle(EYE_RIM, 0.020 * THIN)[::2]], keep=("caudal",), without=("jaw",), tolerance=0.008)
    return model, parts


def blunt(loft):
    """The skin for afar: the snout ends in a small blunt ring, so that the lower jaw drawn from it is as long as the upper."""
    plain = Loft(loft.rings, DENSITY, anchor=WIDEST)
    plain.flat = loft.flat
    plain.rings[0] = place([(0.3, 0.0, 8.4), (0.3, 1.1, 8.35), (0.3, 1.8, 8.1), (0.3, 2.2, 7.6), (0.3, 2.1, 6.95), (0.3, 2.0, 6.6), (0.3, 1.2, 6.55), (0.3, 0.0, 6.55)])
    return plain


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLACK = (22, 24, 33)
SCALE = (4.0, 4.0)  # texels: small scales, more than 80 along the flank of the living fish


def FORM(k):
    """Brightness round the girth. It runs against the light of the game, which leaves the flank darkest, so that
    the facets do not show as stripes along the whole fish."""
    return np.interp(k, [0.0, 0.6, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0],
                     [0.92, 0.98, 1.02, 1.05, 1.06, 1.30, 1.36, 1.62, 1.62, 1.62, 1.56, 1.46, 1.16, 1.04])


def lit(colour, k):
    """The painted form. Where it would overexpose a colour, the hue is kept and not the brightness."""
    colour = colour * FORM(k)[..., None]
    return colour * np.minimum(1, 250 / np.maximum(colour.max(axis=-1), 1))[..., None]


def white_line(d):
    """Height at which the dark flank ends and the white underside begins."""
    return np.interp(d, [8.0, 16.0, 25.0, 35.0, 50.0, 70.0, 84.0], [4.4, 4.9, 5.5, 6.7, 7.2, 6.6, 6.2])


def bars(d, t):
    """Strength 0..1 of the pale marks on the upper flank: ragged upright bars that spread at their foot, some with a dark
    eye in it, and on the hind body flow together into a pale line that runs on into the tail fin."""
    ragged = 1.0 * (noise(d * 0.8, t * 24, 21) - 0.5) + 0.7 * (noise(d * 1.7, t * 48, 22) - 0.5)
    every, first = 4.9, 27.6
    number = np.round((d - first) / every)
    size, shift, foot, eye = (paintkit.cell_random(number, 0 * number, i) for i in range(31, 35))
    off = d - first - number * every - 1.1 * (shift - 0.5) - 3.0 * (t - 0.2)
    half = np.interp(t, [0.0, 0.10, 0.20, 0.29, 0.35], [0.45, 0.70, 0.95, 1.20, 1.50]) * (0.60 + 0.75 * size)
    end = 0.330 + 0.12 * (foot - 0.5) + 0.04 * ragged
    result = step(half + 0.25, half - 0.25, np.abs(off + 0.9 * ragged)) * step(end + 0.012, end - 0.012, t)
    result = result * step(0.02 + 0.10 * shift, 0.05 + 0.10 * shift, t + 0.02 * ragged)
    hole = np.hypot(off / 0.70, (t - 0.265) / 0.040) + 0.4 * ragged
    result = result * (1 - 0.9 * (eye > 0.68) * step(1.1, 0.8, hole))
    line = step(0.030, 0.016, np.abs(t - np.interp(d, [50, 84], [0.335, 0.300]) + 0.022 * ragged)) * step(51, 60, d + 3 * ragged)
    return np.maximum(result, line) * step(25.5, 26.5, d)


# The two black stripes of a young fish: points (d, h), carried on into the tail fin, and their half widths.
UPPER_STRIPE = ([(6.2, 9.0), (14.0, 9.5), (25.0, 9.9), (40.0, 10.5), (60.0, 10.6), (75.0, 10.2), (84.0, 10.0), (100.0, 12.0)], [0.55, 0.75, 0.90, 0.95, 0.95, 0.90, 0.90, 0.8])
LOWER_STRIPE = ([(9.8, 4.6), (16.0, 4.8), (25.0, 4.9), (40.0, 4.8), (60.0, 5.1), (75.0, 5.3), (84.0, 5.2), (100.0, 3.4)], [0.35, 0.45, 0.60, 0.70, 0.75, 0.75, 0.80, 0.8])


def stripes(d, h):
    ragged = 0.45 * (noise(d * 1.1, h * 1.1, 41) - 0.5)
    result = np.zeros(np.shape(d))
    for points, half in (UPPER_STRIPE, LOWER_STRIPE):
        dist, where = paintkit.polyline_distance(d, h, points)
        width = np.interp(where, np.linspace(0, 1, len(half)), half) + ragged
        result = np.maximum(result, step(width + 0.16, width - 0.16, dist) * (d > points[0][0]))
    # the lower one is broken into dashes on the head
    gap = (h < 7) * step(27, 24, d) * step(0.44, 0.34, noise(d * 0.55 + 0.25 * h, 0 * d + 2.5, 43))
    return result * (1 - gap)


def young_ground(d, h, share):
    """Bronze back, a golden band between the stripes that turns to orange-red on the tail, white belly."""
    colour = ramp(share, [0.0, 0.14, 0.27, 0.32, 0.36, 0.50, 0.66, 0.75, 0.84, 1.0],
                  [(104, 74, 45), (116, 84, 50), (136, 104, 58), (190, 164, 78), (226, 190, 104), (236, 200, 116), (238, 206, 132), (240, 222, 184), (242, 234, 218), (244, 238, 226)])
    middle = step(10.3, 9.6, h) * step(4.6, 5.3, h)
    colour = mix(colour, (232, 140, 58), 0.65 * middle * step(30, 78, d))
    colour = mix(colour, (226, 92, 38), 0.80 * middle * step(72, 85, d))
    return mix(colour, (158, 78, 42), 0.45 * step(0.30, 0.15, share) * step(55, 84, d))


def paint_skin(mask, attrs, young):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, h, d = x / U, (h - BELLY) / U, (d + LENGTH / 2) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    share = np.clip((top(d) - h) / (top(d) - bot(d)), 0, 1)

    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    centre_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    at_centre = lambda values: np.where(whole, values[centre_y, centre_x], values)
    scale_d, scale_t, scale_h = at_centre(d), at_centre(t), at_centre(h)
    chance = paintkit.cell_random(column, row, 5)
    edge = np.hypot(cx - 0.10, (cy - 0.5) * 1.05)

    if young:
        colour = lit(young_ground(d, h, share), k)
        colour = mix(colour, (222, 190, 92), 0.35 * step(0.55, 0.8, noise(d * 0.5, t * 9, 44)) * step(0.10, 0.2, share) * step(0.32, 0.24, share))
        # The flesh on the tail fin is as bright as the fin, which has no painted form.
        colour = mix(colour, colour / FORM(k)[..., None] * 1.12, step(77, 84, d) * (share < 0.9))
        colour = mix(colour, BLACK, 0.93 * stripes(d, h))
    else:
        # Purple-black back, a jet-black flank, and white below, where the black frays out over lilac silver scales.
        dark = ramp(t, [0.0, 0.14, 0.30, 0.42, 0.52, 0.62], [(40, 41, 54), (38, 41, 56), (30, 33, 47), (26, 28, 40), (25, 27, 41), (32, 32, 50)])
        dark = lit(dark * (1 + 0.30 * (noise(scale_d * 0.6, scale_t * 12, 3) - 0.5))[..., None], k)
        light = lit(ramp(t, [0.45, 0.60, 0.74, 1.0], [(150, 154, 190), (184, 187, 212), (232, 231, 230), (244, 240, 230)]), k)
        fray = 2.0 * (noise(scale_d * 0.42, scale_h * 0.35, 23) - 0.5) + 1.5 * (noise(scale_d * 1.0, scale_h * 0.9, 24) - 0.5)
        over = scale_h - white_line(d) + fray
        colour = mix(light, dark, step(-0.35, 0.35, over))
        loose = step(0.63, 0.72, noise(scale_d * 0.95, scale_h * 1.2, 25)) * step(-3.0, -1.2, over)
        colour = mix(colour, dark, 0.62 * loose)
        pale = lit(ramp(t, [0.0, 0.15, 0.28, 0.40], [(94, 134, 144), (130, 170, 172), (184, 206, 196), (216, 220, 206)]), k * 0.72)
        colour = mix(colour, pale, 0.92 * (0.35 * bars(d, t) + 0.65 * bars(scale_d, scale_t)))

    # Scales: a slightly darker rounded rear edge, weak because they are small.
    scaled = step(0.95, 0.80, t) * step(84.0, 82.0, d)
    colour *= (1 + scaled * (0.12 * (chance - 0.5) - (0.11 if young else 0.15) * step(0.62, 0.86, edge)))[..., None]
    # The lateral line drops by some scale rows above the vent.
    line_row = np.where(d < 44, 3.05, 3.55)
    pore = (d > 27) & (d < 82) & (np.abs(k - line_row) < 0.10) & (np.abs(cx - 0.5) < 0.2)
    colour = mix(colour, (150, 156, 172) if not young else (120, 90, 48), 0.22 * pore)

    # The flesh ends in a rounded edge from which the rays of the tail fin spring.
    bulge = d - 2.0 * np.sqrt(np.clip(1 - ((h - AXIS) / 5.0) ** 2, 0, 1)) + 0.5 * (noise(h * 0.9, d * 0.4, 9) - 0.5)
    if not young:
        streak = step(0.75, 0.35, np.abs(h - 10.2))
        colour = mix(colour, mix(np.broadcast_to((40.0, 56, 66), colour.shape), (150, 180, 178), 0.8 * streak), 0.95 * step(82.4, 83.2, bulge))

    colour *= (1 - 0.20 * (t < 0.022) * (d > 27.3) * (d < 82.4))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.22, 0.03, behind) * step(0.8, 1.8, k) * step(6.8, 5.8, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys, young)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# Pale marks on the head, on both sides of the middle: lines from (d, x) to (d, x) and their half widths. Beyond the edge
# of the skull x runs on down the cheek.
CROWN = [((4.6, 0.8), (6.8, 1.6), 0.40), ((8.2, 0.0), (9.6, 0.0), 0.50), ((9.0, 2.4), (11.6, 3.2), 0.50), ((8.6, 5.2), (10.8, 6.2), 0.50),
         ((12.2, 0.8), (13.6, 2.2), 0.50), ((13.4, 4.4), (13.8, 7.0), 0.60), ((13.8, 7.0), (12.0, 8.0), 0.40), ((16.2, 0.0), (17.0, 2.4), 0.55),
         ((17.0, 2.4), (16.4, 4.4), 0.45), ((17.4, 5.6), (17.8, 8.4), 0.65), ((19.6, 2.2), (20.4, 0.6), 0.55), ((20.4, 4.0), (21.0, 6.6), 0.65),
         ((21.0, 6.6), (20.2, 8.8), 0.50), ((23.6, 1.0), (23.8, 3.4), 0.55), ((23.8, 5.6), (24.4, 7.8), 0.55)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys, young):
    """Large shields on a flat snake-like head. Grown up it is black with a net of pale marks on the crown and white below
    the mouth; young it is bronze, with a golden line over the stripe that begins behind the eye."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh, bx = block(d), block(h), block(x)
    lowest = np.interp(d, [0, 7, 9, 14, 25], [3.4, 2.8, 2.1, 1.3, 0.45])
    highest = np.interp(d, [0, 3, 6.9, 9, 14.6, 25], [8.4, 9.8, 11.1, 11.7, 13.4, 15.9])
    share = np.clip((highest - h) / (highest - lowest), 0, 1)
    side = step(1.75, 2.15, k)

    if young:
        head = ramp(share, [0.0, 0.20, 0.34, 0.42, 0.58, 0.72, 0.84, 1.0],
                    [(108, 80, 47), (112, 86, 48), (150, 122, 62), (222, 192, 112), (232, 202, 130), (238, 220, 176), (240, 230, 208), (242, 234, 220)])
        head *= (1 + 0.16 * (noise(bd * 0.8, bh * 0.8, 12) - 0.5))[..., None]
        head = lit(head, k)
        gold = np.abs(h - np.interp(d, [7, 14, 25], [10.0, 10.9, 11.4])) < 0.45
        head = mix(head, (230, 206, 96), 0.55 * gold * (d > 7) * side)
        head = mix(head, BLACK, 0.93 * stripes(d, h) * step(1.7, 2.0, k))
    else:
        dark = ramp(share, [0.0, 0.3, 0.6, 1.0], [(38, 41, 54), (34, 38, 51), (27, 29, 40), (30, 31, 44)])
        dark = lit(dark * (1 + 0.28 * (noise(bd * 0.8, bh * 0.8, 12) - 0.5))[..., None], k)
        light = lit(ramp(share, [0.45, 0.70, 1.0], [(176, 178, 190), (222, 222, 222), (240, 238, 232)]), k)
        fray = 1.0 * (noise(bd * 0.6, bh * 0.6, 17) - 0.5) + 0.8 * (noise(bd * 1.3, bh * 1.3, 18) - 0.5)
        over = h - white_line(d) + fray
        head = mix(light, dark, step(-0.30, 0.30, over))
        # The net on the crown is the same on both sides; it reaches down behind the eye and fades on the black cheek.
        across = np.where(k < 2, np.abs(x), 5.4 + (highest - 1.3 - h) * 1.0)
        warp = 1.2 * (noise(d * 0.45, across * 0.45, 13) - 0.5)
        marks = np.zeros(np.shape(d))
        for (at, out), (to, end), half in CROWN:
            off, _ = paintkit.segment_distance(d + warp, across - warp, (at, out), (to, end))
            marks = np.maximum(marks, step(half + 0.22, half - 0.22, off + 0.5 * (noise(d * 1.1, across * 1.1, 16) - 0.5)))
        marks = marks * step(1.35, 1.7, np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"])
        head = mix(head, lit(np.broadcast_to((146.0, 180, 174), head.shape), k * 0.7), 0.80 * marks)
        # a few pale marks on the gill cover
        head = mix(head, (150, 176, 182), 0.28 * step(0.70, 0.78, noise(bd * 0.6, bh * 0.75, 19)) * (d > 11) * (over > 1.2) * (share > 0.42))

    # Preopercle and gill cover: a pale rim, a dark crease behind it.
    rim = PREOPERCLE - ring
    crease = step(0.10, 0.45, -rim) * step(1.35, 0.9, -rim)
    head = mix(head, (222, 190, 120) if young else (120, 130, 150), 0.26 * side * step(0.12, 0.04, np.abs(rim)))
    head *= (1 - 0.22 * side * crease)[..., None]
    # Large scales on cheek and gill cover
    scale_row = np.floor(ys / 6.0)
    a, b = np.mod(xs / 6.0 + 0.5 * (scale_row % 2), 1), np.mod(ys / 6.0, 1)
    head *= (1 - 0.14 * step(0.72, 0.88, np.hypot(a - 0.08, (b - 0.5) * 1.05)) * (d > 8) * (share < 0.85))[..., None]

    # membrane along the rear edge
    head = mix(head, (150, 116, 66) if young else (84, 88, 104), 0.40 * step(GILL_RING - 0.12, GILL_RING - 0.07, ring) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    # branchiostegal rays under the cover
    fold_ = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.25, PREOPERCLE + 1.50, PREOPERCLE + 1.72)])
    head *= (1 - 0.12 * step(0.07, 0.03, fold_) * step(4.9, 5.4, k) * step(6.9, 6.3, k))[..., None]

    # Upper lip: a thick roll with a dark groove above; the cleft runs on a little behind the corner.
    upper = h > mouth(d) - 0.05
    lip_top = mouth(d) + np.interp(d, [1.0, 3.5, 7.0, 9.6], [0.75, 0.95, 1.20, 0.5])
    lip_colour = (206, 172, 110) if young else (150, 158, 168)
    head = mix(head, lip_colour, 0.70 * (d < 9.6) * upper * (h < lip_top) * (k > 2.5))
    head = mix(head, (70, 52, 32) if young else (18, 19, 26), 0.62 * (d < 9.6) * step(0.42, 0.18, np.abs(h - lip_top)) * upper * (k > 2.5))
    head = mix(head, (46, 28, 27), 0.85 * (d > 1.4) * (d < 10.2) * (np.abs(h - mouth(d)) < np.interp(d, [2, 8, 10.2], [0.30, 0.34, 0.15])) * (k > 3.9))

    # The eye sits in a dark ring; the tubular nostrils lie in front of it.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (92, 66, 36) if young else (14, 15, 21), 0.60 * step(1.55, 1.22, socket) * (k > 1.8))
    return mix(head, (30, 25, 16) if young else (120, 134, 142), 0.6 * (np.hypot(d - 2.6, h - 8.2) < 0.32) * (k > 1.2))


def paint_jaw(attrs, young):
    """White below, with a few dusky marks along the lip."""
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    stops = [1.0, 1.25, 2.0, 2.7, 3.3, 4.0]
    if young:
        colour = ramp(k, stops, [(202, 168, 110), (214, 182, 122), (244, 226, 184), (240, 230, 206), (236, 228, 208), (234, 226, 208)])
        mark, tip = (112, 82, 48), 0.40
    else:
        colour = ramp(k, stops, [(168, 172, 180), (196, 198, 202), (242, 242, 240), (238, 238, 234), (232, 231, 226), (230, 229, 224)])
        mark, tip = (52, 55, 70), 0.55
    colour = mix(colour, mark, 0.55 * step(2.9, 1.8, k) * step(0.58, 0.68, noise(d * 0.62, k * 1.8, 6)))
    colour = mix(colour, mark, tip * step(2.6, 0.9, d) * step(3.6, 2.0, k))
    colour *= (1 + 0.08 * (noise(d * 1.3, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (96, 62, 60), 0.60 * (k < 1.16))


def paint_eye(attrs, young):
    """A dark iris with a thin copper ring; in young fish it is wide and orange. One highlight."""
    a, b = attrs[..., 0] / EYE["radius"] / U, attrs[..., 1] / EYE["radius"] / U
    radius = np.hypot(a, b)
    iris = [(236, 160, 66), (222, 134, 50), (178, 98, 42)] if young else [(92, 64, 48), (70, 50, 42), (42, 36, 38)]
    colour = ramp(b, [-0.9, 0.0, 0.9], iris)
    colour = np.where((radius < 0.68)[..., None], (244, 196, 98) if young else (164, 118, 72), colour)
    colour = np.where((radius < 0.55)[..., None], (10, 10, 13), colour)
    colour = np.where((radius > 0.98)[..., None], (86, 56, 32) if young else (20, 20, 27), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.12)[..., None], (236, 238, 240), colour)
    return colour, np.ones(radius.shape, bool)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.root if isinstance(fin, Strip) else fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


RAY = 0.0055 * THIN     # half the width of a painted ray


def paint_long(m, p, seed, ground, ray, strength, edge):
    """The long fins: a membrane between fine rays, notched a little between their tips."""
    d = (p + LENGTH / 2) / U
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], ground)
    colour *= (1 + 0.16 * (noise(d * 0.5, m.along * 3, seed) - 0.5))[..., None]
    colour = mix(colour, ray, strength * (m.ray < RAY))
    colour = mix(colour, edge, 0.5 * step(0.88, 0.95, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_fan(m, seed, ground, line, strength, branch=0.45):
    """A fan of fine lines: the rays and, further out, their branches."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.93, 1.0], ground)
    colour *= (1 + 0.12 * (noise(m.position * 16, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch)
    colour = mix(colour, line, strength * ((m.ray < RAY) | twig))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_caudal(m, p, q, young):
    d, h = (p + LENGTH / 2) / U, (q - BELLY) / U
    if not young:
        colour, alpha = paint_fan(m, 31, [(40, 56, 66), (44, 64, 75), (46, 68, 79), (36, 52, 62), (28, 38, 48)], (84, 116, 124), 0.42, 0.30)
        # the pale line of the flank runs out over the upper rays
        streak = step(0.9, 0.4, np.abs(h - np.interp(d, [84, 100], [10.2, 12.6]) + 0.5 * (noise(d * 0.8, h, 33) - 0.5)))
        return mix(colour, (156, 186, 182), 0.75 * streak * step(97, 88, d)), alpha
    colour, alpha = paint_fan(m, 31, [(255, 134, 62), (255, 128, 56), (250, 120, 54), (232, 124, 70), (212, 132, 86)], (184, 66, 30), 0.40, 0.30)
    outer = np.maximum(step(10.4, 12.2, h), step(5.0, 3.2, h))
    colour = mix(colour, (222, 156, 96), 0.65 * outer)
    return mix(colour, BLACK, 0.90 * stripes(d, h)), alpha


def fin_painters(young):
    if young:
        bronze = [(164, 118, 72), (184, 130, 78), (178, 120, 70), (146, 98, 60)]
        orange = [(246, 196, 142), (246, 164, 98), (240, 142, 76), (220, 126, 70)]
        amber = [(226, 176, 116), (222, 160, 96), (214, 146, 84), (206, 140, 84), (200, 140, 90)]
        belly = [(240, 214, 176), (234, 184, 130), (226, 158, 98), (220, 148, 90), (214, 146, 92)]
        long_, under = (bronze, (92, 62, 38), 0.45, (196, 118, 66)), (orange, (176, 92, 44), 0.40, (236, 190, 140))
        fans = {"pectoral": (amber, (166, 104, 54), 0.45), "pelvic": (belly, (190, 116, 64), 0.40)}
    else:
        slate = [(44, 48, 62), (47, 54, 68), (42, 49, 62), (30, 34, 45)]
        ash = [(136, 140, 152), (74, 80, 96), (46, 52, 66), (32, 36, 48)]
        ink = [(48, 52, 68), (36, 42, 58), (34, 41, 57), (31, 37, 51), (26, 31, 43)]
        cream = [(226, 224, 218), (206, 206, 206), (178, 180, 186), (146, 150, 160), (122, 126, 138)]
        long_, under = (slate, (86, 98, 114), 0.40, (24, 28, 38)), (ash, (104, 114, 130), 0.36, (24, 28, 38))
        fans = {"pectoral": (ink, (70, 82, 102), 0.45), "pelvic": (cream, (132, 136, 146), 0.42)}
    painters = {"dorsal": lambda m, p, q: paint_long(m, p, 41, *long_), "anal": lambda m, p, q: paint_long(m, p, 51, *under),
                "caudal": lambda m, p, q: paint_caudal(m, p, q, young)}
    for index, (name, look) in enumerate(fans.items()):
        painters[name] = lambda m, p, q, look=look, seed=61 + 10 * index: paint_fan(m, seed, *look, 0.55)
    return painters


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs, y: paint_jaw(attrs, y))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs, young)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (92, 62, 40) if young else (34, 28, 34), True
    px, py = LAYOUT["mouth"]
    colour[py:py + THROAT, px:px + PATCH] = ramp(np.linspace(0, 1, THROAT), [0.10, 0.20, 0.50, 1.0], [(150, 128, 122), (212, 164, 152), (188, 116, 110), (84, 42, 42)])[:, None]
    alpha[py:py + THROAT, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, young)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in fin_painters(young).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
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
    idle.track("root", "position", lambda phase: (0, 0.010 * THIN * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: even beats, about three in two seconds, that run through the whole long body.
    swim = animkit.Clip(0.7, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 5.5, 45), ("tail", 8.5, 110), ("caudal_fin", 11.5, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 6, s * (2 + 2 * animkit.sine(phase, 1, 60))))
    ripple(swim, DORSAL_BONES, 3.0, 130)
    ripple(swim, ANAL_BONES, -3.0, 150)
    clips["swim"] = swim

    # The burst: the hind half whips, the long fins fold down, the paired fins lie against the body.
    dart = animkit.Clip(0.22, 10)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 40), ("tail", 17.0, 100), ("caudal_fin", 19.0, 160)])
    fold(dart, DORSAL_BONES, 82.0, top, 0.50)
    fold(dart, ANAL_BONES, 81.0, bot, 0.55)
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
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.05 * THIN * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -18), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold(flop, DORSAL_BONES, 82.0, top, 0.60)
    fold(flop, ANAL_BONES, 81.0, bot, 0.60)
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_DROP = float(7.25 * U - y(9))     # the fish then lies on its flank at the height of its feet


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for look, young in (("", False), ("_young", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{look}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, young)))
    check_layout(fish)
