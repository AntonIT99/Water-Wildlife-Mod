"""Trahira or wolf fish (Hoplias malabaricus): model, texture and animations.

    python tools/species/trahira.py            writes the three asset files
    python tools/species/trahira.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the tip of the
lower jaw to the tip of the tail. All lengths below are per cent of that total length: `d` behind the
tip of the jaw, `h` above the lowest point of the belly, which lies at y = 0.2. Proportions are
measured on photographs from the side: head 25, greatest depth 19.5, dorsal fin from 43 to 59, anal
fin from 66 to 73, tail stalk 11.5 deep, tail fin from 83 on.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "trahira"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.75 mm of fish
EYE_DENSITY = 150
LENGTH = 5.6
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
    (20.0, 17.3, 0.2, 8.1),
    (25.0, 18.4, 0.1, 8.4),
    (32.0, 19.3, 0.0, 8.6),
    (40.0, 19.5, 0.0, 8.6),
    (47.0, 19.1, 0.2, 8.2),
    (55.0, 17.9, 0.8, 7.3),
    (63.0, 16.5, 1.9, 6.0),
    (72.0, 15.0, 3.0, 4.3),
    (78.0, 14.6, 3.2, 3.0),
    (83.0, 14.8, 2.9, 1.9),
    (88.0, 14.8, 2.9, 1.9),
])
JOINTS = (55.0, 72.0, 83.0)     # body | rear | tail | caudal fin
AXIS = 8.85                     # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly a cylinder with a broad back.
BODY_SHAPE = [(0.43, 0.040), (0.78, 0.165), (0.97, 0.35), (1.00, 0.55), (0.86, 0.785), (0.50, 0.950)]
TAIL_SHAPE = [(0.45, 0.045), (0.78, 0.160), (0.96, 0.34), (1.00, 0.54), (0.86, 0.780), (0.52, 0.945)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Point 2 is the edge of the
# broad flat skull; between the points 2 and 3 lies the flat that carries the eye.
HEAD = [
    # tip of the snout, rounded in plan
    [(0.6, 0.0, 9.0), (0.7, 1.4, 8.95), (1.1, 2.5, 8.75), (1.8, 3.35, 8.35), (2.0, 3.55, 7.95), (2.0, 3.5, 7.45), (1.2, 1.9, 7.4), (0.6, 0.0, 7.4)],
    [(3.6, 0.0, 10.9), (3.6, 2.1, 10.8), (3.6, 3.8, 10.25), (3.6, 4.8, 8.15), (3.6, 5.05, 7.55), (3.6, 4.95, 6.85), (3.6, 2.7, 6.8), (3.6, 0.0, 6.8)],
    [(7.9, 0.0, 13.0), (7.9, 2.8, 12.9), (7.9, 4.95, 12.1), (7.9, 6.3, 8.1), (7.9, 6.6, 6.6), (7.9, 6.5, 4.95), (7.9, 3.4, 4.9), (7.9, 0.0, 4.9)],
    # corner of the mouth: the last points are the lower jaw
    [(10.6, 0.0, 14.0), (10.6, 3.0, 13.9), (10.6, 5.4, 13.0), (10.6, 6.9, 9.4), (10.6, 7.25, 6.7), (10.6, 7.0, 3.9), (10.6, 5.2, 1.6), (10.6, 0.0, 0.8)],
    # edge of the preopercle, sweeping forward to the throat; behind it a dip
    [(15.4, 0.0, 15.75), (15.6, 3.2, 15.5), (16.1, 6.1, 14.3), (16.9, 7.8, 10.9), (17.1, 8.25, 8.0), (16.3, 7.7, 4.1), (14.4, 5.2, 1.3), (13.4, 0.0, 0.5)],
    [(16.6, 0.0, 16.2), (16.8, 3.25, 15.9), (17.3, 6.15, 14.6), (18.1, 7.75, 11.1), (18.3, 8.1, 8.1), (17.4, 7.55, 4.1), (15.4, 5.15, 1.2), (14.4, 0.0, 0.4)],
    # rear edge of the gill cover
    [(22.0, 0.0, 17.8), (22.3, 3.5, 17.5), (23.2, 6.7, 15.7), (24.7, 8.65, 12.0), (25.4, 8.95, 8.6), (24.6, 8.3, 4.3), (21.4, 5.3, 1.0), (19.4, 0.0, 0.2)],
]
STEP = (0.0, 0.0, 0.40, 0.70, 0.80, 0.70, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 11, 13, 15
EYE = dict(d=5.75, h=9.75, radius=1.62)  # per cent
EYE_RIM = 1.16
EYE_SIZE = int(np.ceil(EYE["radius"] * U * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. A hair longer than the upper.
JAW = [(0.0, 2.3, 7.15, 4.7), (3.2, 4.75, 6.6, 2.5), (7.9, 6.45, 4.6, 1.3), (11.2, 7.15, 3.35, 0.6)]

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "dorsal": (2, 160), "anal": (106, 160), "pectoral": (190, 160), "pelvic": (285, 160),
          "jaw": (379, 160), "eye": (442, 160), "mouth": (440, 204), "gills": (450, 204), "tooth": (460, 204)}
PATCH = 6


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth and its end behind the corner."""
    return np.interp(d, [2.1, 3.6, 7.9, 10.6, 12.0], [7.45, 6.85, 4.95, 3.9, 3.5])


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
    end[:, 2] += np.array((0.5, 1.0, 1.7, 2.3, 2.5, 2.0, 1.1, 0.5)) * U
    return [
        *head,
        shoulder,
        section([31.0, 31.0, 31.2, 31.4, 31.4, 31.0, 29.8, 29.0], BODY_SHAPE),
        section(40.0, BODY_SHAPE),
        section(47.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (z, y)."""
    def upright(bases, heights, contour):
        tips = along_contour(contour, len(bases))
        return [((float(z(b)), float(y(h))), (float(z(t[0])), float(y(t[1])))) for b, h, t in zip(bases, heights, tips)]

    bases = np.linspace(43.5, 59.0, 15)
    dorsal = upright(bases, top(bases), [(45.6, 23.6), (47.8, 26.6), (50.4, 28.9), (53.4, 30.2), (56.4, 30.4), (59.3, 29.4), (61.7, 27.4), (63.3, 24.6), (63.7, 21.6), (62.8, 18.8)])
    bases = np.linspace(66.0, 73.0, 11)
    anal = upright(bases, bot(bases), [(69.4, -0.9), (72.0, -2.5), (74.8, -3.2), (77.4, -3.0), (79.4, -1.9), (80.1, -0.2), (79.4, 1.5), (77.6, 2.7)])
    # Tail fin: a broad fan with a round edge.
    half = [(89.5, 7.5), (92.5, 8.8), (95.2, 9.1), (97.3, 8.0), (98.7, 6.0), (99.6, 3.4), (100.0, 1.0)]
    edge = [(d, AXIS + h) for d, h in half] + [(d, AXIS - h) for d, h in half[::-1]]
    bases = np.linspace(AXIS + 5.5, AXIS - 5.5, 19)
    caudal = upright(np.full(19, 83.4), bases, edge)

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (p * U, r * U)) for q, (p, r) in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.7, [(8.0, 3.7), (11.0, 4.2), (13.2, 3.7), (14.4, 2.3), (14.7, 0.4), (13.9, -1.8), (12.0, -3.7), (9.4, -4.7), (6.6, -4.4)], 13)
    pelvic = paired(1.5, [(8.2, 3.3), (10.8, 3.8), (12.8, 3.2), (13.9, 1.7), (14.0, -0.2), (13.0, -2.3), (11.0, -4.0), (8.6, -4.7), (6.2, -4.2)], 11)
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal[::-1], [0, 2, 5, 8, 11, 14], embed=0.09),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10], embed=0.08),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], embed=0.09),
        "pelvic": Fin(pelvic, [0, 3, 7, 10], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place([(25.6, 7.0, 3.4)])[0]
PECTORAL_ALONG = unit([0.60, -0.26, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place([(47.0, 4.4, 1.0)])[0]
PELVIC_ALONG = unit([0.44, -0.10, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, 1, 0]), PELVIC_ALONG))

# Canines: base (d, x, h), length, half width at the base; those of the upper jaw point down over the lower lip.
UPPER_TEETH = [((2.05, 3.62, 7.75), -1.75, 0.42), ((4.6, 5.45, 6.75), -1.35, 0.36)]
LOWER_TEETH = [((0.42, 1.55, 6.9), 1.45, 0.38), ((3.3, 4.95, 6.3), 1.15, 0.34)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(10)), 0))
    body = model.bone("body", "root", (0, float(y(10)), float(z(32))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(4.0)), float(z(10.8))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(43.5))), float(z(43.5))))
    model.bone("anal_fin", "rear", (0, float(y(bot(66))), float(z(66))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:    # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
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
        depth, sweep = lip - chin, 1.0 if d < 0.5 else 0.0
        return place([(d, 0, lip + (0.2 if sweep else 1.1)), (d + sweep, w, lip), (d + sweep, 0.93 * w, chin + 0.46 * depth), (d + 0.6 * sweep, 0.62 * w, chin + 0.10 * depth), (d, 0, chin)])
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    for mesh, teeth in ((body, UPPER_TEETH), (jaw, LOWER_TEETH)):
        for (d, x, h), length, half in teeth:
            points = place([(d - half, x - half * 0.6, h), (d + half, x + half * 0.6, h), (d + 0.1, x, h + length)])
            for side in (1, -1):
                mesh.add(points * (side, 1, 1), patch("tooth", 3), outward=(side, 0, -0.4), island="tooth")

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

    outer, inner = circle(EYE_RIM, -0.008), circle(0.70, 0.034)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(blunt(loft), corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=[(point, uv) for point, uv, _ in circle(EYE_RIM, 0.025)[::2]], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def blunt(loft):
    """The skin for afar: the snout ends in a small blunt ring, so that the lower jaw drawn from it is as long as the upper."""
    plain = Loft(loft.rings, DENSITY, anchor=WIDEST)
    plain.flat = loft.flat
    plain.rings[0] = place([(0.5, 0.0, 8.9), (0.5, 1.1, 8.85), (0.5, 1.9, 8.6), (0.5, 2.4, 8.2), (0.5, 2.5, 7.9), (0.5, 2.4, 7.45), (0.5, 1.4, 7.4), (0.5, 0.0, 7.4)])
    return plain


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.22, 0.38, 0.52, 0.64, 0.74, 0.83, 0.91, 1.00],
                 [(78, 68, 50), (88, 77, 56), (102, 89, 65), (113, 98, 73), (120, 105, 81), (134, 119, 94), (156, 142, 116), (196, 183, 156), (226, 215, 190), (234, 224, 202)])
HEAD_TO_THROAT = ([0.00, 0.12, 0.26, 0.42, 0.56, 0.68, 0.80, 0.90, 1.00],
                  [(72, 62, 45), (80, 70, 50), (95, 82, 58), (113, 97, 69), (126, 109, 80), (142, 125, 96), (176, 160, 130), (212, 199, 172), (228, 218, 196)])
DARK = (48, 40, 28)
SCALE = (7.0, 6.0)  # texels: about 40 scales along the flank, as counted on real fish

# The oblique bars: where each crosses the middle of the flank, its half width, strength.
BARS = [(29.5, 1.5, 0.85), (36.6, 1.8, 1.0), (43.8, 1.6, 0.8), (50.6, 1.9, 1.0), (57.4, 1.6, 0.85), (64.0, 1.7, 1.0), (70.4, 1.4, 0.85), (76.4, 1.4, 0.9)]


def FORM(k):
    """Brightness round the girth. It runs against the light of the game, which leaves the flank darkest, so that
    the facets do not show as stripes along the whole fish."""
    return np.interp(k, [0.0, 0.6, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0],
                     [0.92, 0.98, 1.02, 1.05, 1.06, 1.33, 1.38, 1.70, 1.69, 1.70, 1.64, 1.55, 1.20, 1.06])


def marbling(d, t):
    """Strength 0..1 of the dark pattern: short bars that lean forward at the top, tied together by a vague
    zigzag along the middle of the flank."""
    ragged = 1.5 * (noise(d * 0.45, t * 9, 21) - 0.5) + 0.8 * (noise(d * 1.1, t * 21, 22) - 0.5)
    result = np.zeros(np.shape(d))
    for i, (at, half, strength) in enumerate(BARS):
        centre = at + 11.0 * (t - 0.46) * np.where(t < 0.46, 1.0, -0.6)     # a chevron pointing back
        off = np.abs(d - centre + ragged)
        fade = step(0.04, 0.16, t) * step(0.76, 0.60, t)
        result = np.maximum(result, strength * fade * step(half + 0.9, half - 0.7, off))
    wave = 0.46 + 0.045 * np.interp(np.mod(d - 29.5, 7.0) / 7.0, [0, 0.5, 1], [1, -1, 1]) + 0.05 * (noise(d * 0.5, t * 2, 23) - 0.5)
    band = step(0.085, 0.035, np.abs(t - wave)) * step(26, 30, d) * (0.45 + 0.4 * noise(d * 0.35, 0.5 + 0 * t, 24))
    broken = 0.55 + 0.75 * step(0.30, 0.62, noise(d * 0.33 + 7, t * 6.5, 25))
    return np.minimum(np.maximum(result, band) * broken, 1.0)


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

    wave = 0.05 * (noise(d * 0.16, t * 3, 1) - 0.5) + 0.03 * (noise(d * 0.5, t * 6, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.35, 0.6, t), 0, 1), *BACK_TO_BELLY)
    t = t - 0.13 * step(66, 82, d) * step(0.5, 0.9, t)
    colour = np.where((d > 66)[..., None], ramp(np.clip(t + wave * step(0.35, 0.6, t), 0, 1), *BACK_TO_BELLY), colour)
    cloud = noise(d * 0.17 + t * 2.0, t * 4.0, 3)
    flank = step(0.86, 0.66, t)
    colour = mix(colour, (72, 60, 40), 0.36 * flank * step(0.50, 0.85, cloud))
    colour = mix(colour, (164, 142, 94), 0.24 * flank * step(0.46, 0.15, cloud) * step(0.1, 0.25, t))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= FORM(k)[..., None]

    # The pattern follows whole scales half way: its edges step with them.
    dark = 0.45 * marbling(d, t) + 0.55 * marbling(scale_d, scale_t)
    colour = mix(colour, DARK, 0.56 * dark)

    # Scales: a dusky base where they come out from under the one in front, a pale rounded rear edge.
    scaled = step(0.95, 0.78, t) * step(85.0, 83.5, d)
    chance = paintkit.cell_random(column, row, 5)
    edge = np.hypot((cx - 0.10) * 1.0, (cy - 0.5) * 1.05)
    colour *= (1 + scaled * (0.10 * (chance - 0.5) + 0.09 * step(0.25, 0.60, edge) - 0.24 * step(0.70, 0.86, edge)))[..., None]
    base = step(0.32, 0.12, np.hypot(cx - 0.22, (cy - 0.5) * 0.9))
    colour = mix(colour, DARK, 0.20 * scaled * base * step(0.12, 0.3, t))
    # The lateral line: a small pale pore on every scale of one row.
    line_row = np.floor(np.median(ys[mask & (np.abs(k - 3.55) < 0.06)]) / SCALE[1])
    pore = (d > 27) & (d < 83) & (row == line_row)
    colour = mix(colour, (186, 166, 118), 0.22 * pore * (np.abs(cx - 0.55) < 0.22) * (np.abs(cy - 0.5) < 0.17))

    # Skin at the roots of the fins; the scales end on the tail in a dusky, rounded edge.
    colour *= (1 - 0.24 * (t < 0.022) * (d > 43.3) * (d < 59.4))[..., None]
    colour = mix(colour, (176, 140, 92), 0.45 * step(1.0, 0.4, np.hypot((d - 26.5) / 2.6, (h - 3.4) / 2.0)))
    colour = mix(colour, (84, 66, 44), 0.70 * step(80.6, 84.6, d + 1.4 * (noise(d * 0.7, t * 14, 8) - 0.5)))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.40 * step(0.30, 0.03, behind) * step(0.8, 1.8, k) * step(6.8, 5.8, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, h, points, half, soft=0.5):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


PREOPERCLE_EDGE = [(15.9, 14.6), (16.9, 10.9), (17.1, 8.0), (16.3, 4.1), (14.4, 1.3)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Dark, finely marbled skull; dusky stripes radiating from the eye over a brassy cheek; a dark blotch on the gill cover."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt = block(d), block(t)
    fleck = 0.6 * noise(bd * 0.75, bt * 16, 12) + 0.4 * noise(bd * 1.5, bt * 30, 13)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side pale: colour it by height.
    snout = ramp((h - mouth(d)) / 5.0, [0.0, 0.15, 0.40, 0.70, 1.0], [(140, 120, 82), (122, 106, 70), (102, 90, 58), (84, 74, 49), (74, 65, 44)])
    head = np.where((ring < CORNER_RING)[..., None], snout, mix(head, snout, step(4.0, 3.0, ring) * step(-0.4, 0.4, h - mouth(d))))
    head *= (1 + 0.46 * (fleck - 0.5))[..., None]
    head *= (0.25 + 0.75 * FORM(k))[..., None]
    crown = step(2.6, 1.6, k)
    head = mix(head, (54, 46, 32), 0.40 * crown * step(0.48, 0.72, noise(bd * 0.42, x * 0.55, 14)))
    side = step(1.7, 2.3, k)
    upper = h > mouth(d)

    # Preopercle and gill cover: a pale rim, a dark crease behind it.
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    cover = d > np.interp(h, [1.3, 4.1, 8.0, 10.9, 14.6], [14.4, 16.3, 17.1, 16.9, 15.9])
    cheek = ~cover & (d > 6)
    head = mix(head, (150, 126, 78), 0.38 * side * cheek * step(7.0, 9.0, d) * step(10.5, 7.0, h) * step(2.5, 5.0, h))

    # Stripes that fan out from the eye.
    eye = (EYE["d"], EYE["h"])
    for points, half, strength in (([(7.2, 10.5), (11.0, 11.9), (15.4, 12.7)], [0.45, 0.75], 0.66),
                                   ([(7.3, 9.4), (11.4, 9.1), (16.2, 8.6)], [0.45, 0.85], 0.72),
                                   ([(7.0, 8.4), (10.6, 6.4), (15.0, 4.5)], [0.42, 0.80], 0.72),
                                   ([(5.8, 8.0), (6.4, 6.6), (7.0, 5.6)], [0.42, 0.42], 0.50),
                                   ([(4.2, 9.5), (2.4, 8.6)], [0.42, 0.42], 0.55)):
        dist, where = paintkit.polyline_distance(d + 0.7 * (noise(bd * 0.6, bt * 12, 17) - 0.5), h + 0.7 * (noise(bd * 0.6, bt * 12, 18) - 0.5), points)
        width = half[0] + (half[1] - half[0]) * where
        head = mix(head, DARK, strength * side * step(width + 0.5, width - 0.1, dist) * upper)

    head = mix(head, (176, 152, 102), 0.50 * side * step(0.75, 0.30, edge) * ~cover)
    head *= (1 - 0.34 * side * cover * step(1.1, 0.2, edge))[..., None]
    blotch = np.hypot((d - 20.3) / 2.6, (h - 11.0) / 2.3) + 0.35 * (noise(bd * 0.6, bt * 12, 19) - 0.5)
    head = mix(head, (44, 38, 28), 0.62 * step(1.08, 0.62, blotch))
    head = mix(head, (146, 122, 76), 0.30 * side * cover * step(1.2, 1.7, blotch) * step(2.5, 5.0, h) * step(0.45, 0.65, fleck))
    head = mix(head, (62, 52, 36), 0.45 * side * cover * line(d, h, [(17.6, 7.4), (20.4, 5.9), (23.0, 5.2)], 0.35))
    # brassy membrane along the rear edge with a crease in front of it
    head = mix(head, (168, 132, 72), 0.55 * step(GILL_RING - 0.16, GILL_RING - 0.10, ring) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    head *= (1 - 0.26 * step(0.055, 0.02, np.abs(ring - (GILL_RING - 0.21))) * step(1.8, 2.4, k) * step(6.4, 5.6, k))[..., None]
    # branchiostegal rays under the cover
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.25, PREOPERCLE + 1.50, PREOPERCLE + 1.72)])
    head *= (1 - 0.13 * step(0.07, 0.03, fold) * step(4.9, 5.4, k) * step(6.9, 6.3, k))[..., None]

    # Behind the corner of the mouth the colours of the lower jaw run on.
    below = step(14.0, 10.6, d) * step(0.2, -0.3, h - mouth(d)) * (ring >= CORNER_RING)
    head = mix(head, jaw_ramp(1 + 3 * np.clip((mouth(d) - h) / 3.2, 0, 1)), 0.8 * below)

    # Upper jaw: the long plate of the maxilla reaches back past the eye; the cleft runs on behind it.
    plate_top = mouth(d) + np.interp(d, [2.5, 5.0, 9.5, 11.6], [0.8, 1.3, 1.6, 0.9])
    plate = (d > 2.4) & (d < 11.6) & upper & (h < plate_top)
    head = mix(head, (158, 134, 90), 0.50 * plate)
    head = mix(head, (56, 46, 32), 0.55 * (d > 2.8) * (d < 11.6) * step(0.55, 0.25, np.abs(h - plate_top)) * upper)
    head = mix(head, (52, 30, 24), 0.80 * (d > 2.0) * (d < 11.8) * (np.abs(h - mouth(d)) < np.interp(d, [2, 9, 11.8], [0.42, 0.38, 0.12])) * (k > 3.9))

    # The eye sits in a dark ring. Nostrils, and pores along the jaw and skull.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (46, 38, 27), 0.55 * step(1.45, 1.20, socket) * (k > 1.8))
    for at, size in (((2.9, 9.65), 0.36),):
        head = mix(head, (24, 20, 14), 0.75 * (np.hypot(d - at[0], h - at[1]) < size) * (k > 1.2))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.25, 2.0, 2.7, 3.3, 4.0], [(112, 94, 62), (124, 106, 72), (138, 120, 84), (178, 160, 124), (212, 198, 168), (222, 210, 184)])


def paint_jaw(attrs):
    """Dusky brown with pale flecks and bars, paler towards the throat, a dark lip."""
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = jaw_ramp(k)
    colour = mix(colour, DARK, 0.52 * step(3.4, 2.4, k) * step(0.50, 0.66, noise(d * 0.62, k * 1.6, 6)))
    colour = mix(colour, (70, 58, 40), 0.50 * step(3.4, 1.2, d) * np.maximum(step(4.2, 2.6, k), step(2.4, 1.2, d)))
    colour *= (1 + 0.16 * (noise(d * 1.3, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (70, 42, 32), 0.65 * (k < 1.12))


def paint_eye(attrs):
    """Dark amber iris, a thin bright ring round a large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"] / U, attrs[..., 1] / EYE["radius"] / U
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(146, 114, 60), (118, 88, 46), (70, 54, 33)])
    colour = np.where((radius < 0.66)[..., None], (186, 142, 70), colour)
    colour = np.where((radius < 0.58)[..., None], (12, 11, 13), colour)
    colour = np.where((radius > 0.93)[..., None], (38, 31, 22), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (240, 238, 228), colour)
    return colour, np.ones(radius.shape, bool)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(m, bands, seed, ground, slope=0.0, branch=0.5, strength=0.72):
    """Amber-brown membranes with rays. Dark spots, one on each membrane, stand in rows that form curved bands."""
    colour = ramp(m.along, [0.0, 0.20, 0.60, 0.92, 1.0], ground)
    colour *= (1 + 0.12 * (noise(m.position * 22, m.along * 5, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0055) & (m.along > branch) & m.inside
    spots = np.zeros(m.along.shape)
    for i, at in enumerate(bands):
        a, b = (paintkit.cell_random(m.cell, i, seed + s) for s in (1, 2))
        where = at + slope * (m.position - 0.5) + 0.03 * (a - 0.5) + 0.02 * np.sin(m.cell * 0.8 + 2 * i)
        half = 0.29 * (bands[1] - bands[0]) * (0.8 + 0.4 * b)
        spots = np.maximum(spots, (np.abs(m.along - where) < half) * (b > 0.12) * (0.60 + 0.40 * a) * step(0.50, 0.36, np.abs(m.across - 0.5)))
    colour = mix(colour, (62, 48, 32), strength * spots)
    colour = mix(colour, (104, 80, 48), 0.40 * ((m.ray < 0.0055) | twig))
    colour = mix(colour, (112, 88, 54), 0.6 * step(0.02, 0.0, m.position))
    return colour, m.inside & (m.along <= 1 - 0.014 * np.sin(np.pi * m.across))


AMBER = [(122, 101, 65), (168, 139, 88), (204, 171, 108), (208, 175, 113), (176, 143, 93)]
DUSKY = [(108, 87, 59), (128, 102, 67), (172, 135, 84), (180, 131, 84), (146, 90, 62)]
PALER = [(150, 122, 78), (146, 119, 74), (160, 131, 82), (172, 143, 94), (164, 136, 92)]
FIN_PAINTERS = {"dorsal": lambda m: paint_fin(m, (0.16, 0.34, 0.52, 0.70, 0.88), 41, AMBER, 0.10), "anal": lambda m: paint_fin(m, (0.20, 0.44, 0.68, 0.90), 51, AMBER),
                "caudal": lambda m: paint_fin(m, (0.22, 0.38, 0.54, 0.70, 0.86), 31, DUSKY, 0.0, 0.42), "pectoral": lambda m: paint_fin(m, (0.34, 0.54, 0.74, 0.92), 61, PALER, strength=0.58),
                "pelvic": lambda m: paint_fin(m, (0.30, 0.52, 0.74, 0.92), 71, PALER, strength=0.68)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (92, 54, 45)), ("gills", (62, 44, 34)), ("tooth", (236, 226, 200))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(attrs[..., 0], attrs[..., 1], parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # In ambush near the bottom: the body is all but still, the pectorals row slowly, and it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("rear", 0.5, 0), ("tail", 1.0, 60), ("caudal_fin", 3.0, 120)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 1, l + 80), s * (-3 + 11 * animkit.sine(phase, 1, l)), s * 8 * animkit.sine(phase, 1, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 2.5 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 40)))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 200)))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Half a body length a second: one slow beat a second, which begins behind the thick front of the body.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.5, 45), ("tail", 9.0, 100), ("caudal_fin", 12.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 5, s * (2 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 130)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 150)))
    clips["swim"] = swim

    # The explosive start: the hind half whips, dorsal and paired fins lie down.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 40), ("tail", 18.0, 95), ("caudal_fin", 20.0, 155)])
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("anal_fin", "rotation", (14, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 20, 0))
    clips["dart"] = dart

    # Out of the water, on its side: two bursts in which head and tail lift and slap back, then a twitch.
    flop = animkit.Clip(1.5, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.24 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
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
