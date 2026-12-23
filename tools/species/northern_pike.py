"""Northern pike (Esox lucius): model, texture and animations.

    python tools/species/northern_pike.py            writes the three asset files
    python tools/species/northern_pike.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the
lower jaw to the tip of the tail. Lengths below are `d`, units behind that tip; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish,
the outline and the fins on one taken exactly from the side: head 28 % of the total length, dorsal
fin from 64 to 75 %, greatest depth 14.5 %, tail stalk 6 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "northern_pike"
WIDTH, HEIGHT = 1024, 512
DENSITY = 98        # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.40, 1.425, 0.200, 0.500),
    (2.95, 1.505, 0.206, 0.522),
    (3.60, 1.565, 0.200, 0.542),
    (4.50, 1.602, 0.222, 0.545),
    (5.40, 1.605, 0.280, 0.512),
    (6.10, 1.590, 0.312, 0.446),
    (6.70, 1.432, 0.425, 0.352),
    (7.20, 1.232, 0.540, 0.262),
    (7.62, 1.140, 0.556, 0.194),
    (8.12, 1.196, 0.486, 0.112),
    (8.40, 1.196, 0.486, 0.112),
])
MOUTH_CORNER = 1.05
JOINTS = (3.60, 5.40, 7.20, 8.12)   # body | middle | rear | tail | caudal fin
AXIS = 0.83                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. A pike is nearly a cylinder,
# so eight facets a side turn evenly from the back to a broad, slightly flattened belly.
BODY_SHAPE = [(0.36, 0.030), (0.67, 0.118), (0.885, 0.265), (1.00, 0.46), (0.965, 0.64), (0.79, 0.825), (0.45, 0.960)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.91, 0.290), (1.00, 0.47), (0.97, 0.63), (0.80, 0.805), (0.47, 0.945)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 3 are the upper
# jaw, flat and broad with its tip rounded in plan. Point 3 is the edge of the skull over the eye
# from ring 5 on; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.070, 0.000, 0.646), (0.076, 0.082, 0.645), (0.096, 0.146, 0.638), (0.134, 0.190, 0.624), (0.160, 0.208, 0.608), (0.160, 0.200, 0.590),
     (0.134, 0.140, 0.588), (0.095, 0.070, 0.588), (0.080, 0.000, 0.588)],
    [(0.230, 0.000, 0.704), (0.235, 0.118, 0.702), (0.250, 0.205, 0.688), (0.275, 0.262, 0.660), (0.290, 0.290, 0.618), (0.290, 0.286, 0.546),
     (0.290, 0.190, 0.544), (0.290, 0.095, 0.544), (0.290, 0.000, 0.544)],
    [(0.480, 0.000, 0.770), (0.480, 0.122, 0.767), (0.480, 0.208, 0.746), (0.480, 0.262, 0.696), (0.480, 0.318, 0.618), (0.480, 0.320, 0.488),
     (0.480, 0.210, 0.486), (0.480, 0.105, 0.486), (0.480, 0.000, 0.486)],
    [(0.800, 0.000, 0.872), (0.800, 0.120, 0.868), (0.800, 0.196, 0.840), (0.800, 0.238, 0.764), (0.800, 0.314, 0.640), (0.800, 0.330, 0.438),
     (0.800, 0.220, 0.436), (0.800, 0.110, 0.436), (0.800, 0.000, 0.436)],
    # corner of the mouth: the last points are the lower jaw
    [(1.050, 0.000, 0.984), (1.050, 0.128, 0.980), (1.050, 0.208, 0.950), (1.050, 0.250, 0.872), (1.050, 0.334, 0.672), (1.050, 0.360, 0.405),
     (1.050, 0.345, 0.332), (1.050, 0.255, 0.278), (1.050, 0.000, 0.256)],
    # front and rear edge of the eye
    [(1.150, 0.000, 1.034), (1.150, 0.138, 1.031), (1.150, 0.228, 1.008), (1.150, 0.274, 0.962), (1.150, 0.360, 0.730), (1.150, 0.392, 0.530),
     (1.150, 0.370, 0.345), (1.150, 0.252, 0.266), (1.150, 0.000, 0.246)],
    [(1.500, 0.000, 1.150), (1.500, 0.150, 1.147), (1.500, 0.254, 1.122), (1.500, 0.312, 1.070), (1.500, 0.412, 0.770), (1.500, 0.446, 0.560),
     (1.500, 0.396, 0.360), (1.500, 0.245, 0.240), (1.500, 0.000, 0.215)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.980, 0.000, 1.302), (1.990, 0.165, 1.294), (2.030, 0.308, 1.250), (2.080, 0.424, 1.120), (2.100, 0.492, 0.860), (2.040, 0.502, 0.600),
     (1.900, 0.432, 0.372), (1.740, 0.250, 0.232), (1.660, 0.000, 0.202)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(2.120, 0.000, 1.344), (2.130, 0.172, 1.334), (2.170, 0.322, 1.284), (2.210, 0.436, 1.150), (2.220, 0.496, 0.875), (2.150, 0.506, 0.610),
     (1.990, 0.434, 0.374), (1.820, 0.252, 0.232), (1.730, 0.000, 0.200)],
    [(2.420, 0.000, 1.428), (2.440, 0.186, 1.417), (2.500, 0.362, 1.362), (2.605, 0.494, 1.215), (2.695, 0.560, 0.950), (2.685, 0.566, 0.660),
     (2.470, 0.484, 0.395), (2.150, 0.274, 0.236), (2.020, 0.000, 0.200)],
]
STEP = (0.0, 0.006, 0.026, 0.048, 0.058, 0.060, 0.044, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, and its painted end behind the corner."""
    return np.interp(d, [0.16, 0.29, 0.48, 0.80, 1.05, 1.26], [0.590, 0.546, 0.488, 0.438, 0.405, 0.392])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.05, 0.09, 0.14, 0.19, 0.21, 0.19, 0.14, 0.09, 0.05)
    return [
        *head,
        shoulder,
        section([2.98, 2.98, 3.00, 3.04, 3.06, 3.02, 2.90, 2.74, 2.68], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.50, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(6.10, BODY_SHAPE),
        section(6.70, BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        section(7.62, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 7, 9, 12, 14, 17, 19
EYE = dict(d=1.325, y=0.918, radius=0.142)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (836, 2), "dorsal": (2, 230), "anal": (180, 230), "pectoral": (340, 230), "pelvic": (480, 230),
          "jaw": (610, 230), "eye": (730, 230), "mouth": (790, 230), "gills": (800, 230)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(6.13, 7.17, 18)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(6.34, 1.735), (6.56, 1.93), (6.80, 2.075), (7.04, 2.175), (7.21, 2.205), (7.36, 2.160), (7.51, 2.02), (7.62, 1.83), (7.66, 1.66), (7.62, 1.48), (7.52, 1.34), (7.38, 1.225)], 18))]
    bases = np.linspace(6.30, 7.15, 16)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(6.50, 0.170), (6.70, 0.020), (6.92, -0.120), (7.13, -0.215), (7.31, -0.235), (7.47, -0.180), (7.59, -0.050), (7.64, 0.110), (7.63, 0.280), (7.55, 0.420), (7.40, 0.525)], 16))]

    # Tail fin: moderately forked, both lobes rounded, the upper one a little longer.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.12, 0.28, 0.42, 0.56, 0.68, 0.78, 0.88, 0.95, 1.0], [9.00, 9.04, 9.20, 9.36, 9.50, 9.575, 9.60, 9.56, 9.46, 9.27])
    height = np.interp(share, [0, 0.12, 0.28, 0.42, 0.56, 0.68, 0.78, 0.88, 0.95, 1.0], [0.0, 0.070, 0.19, 0.31, 0.44, 0.555, 0.645, 0.712, 0.748, 0.750])
    reach = 9.00 + (reach - 9.00) * (LENGTH - 9.00) / (reach.max() - 9.00)  # the longest rays end exactly at the total length
    reach = np.where(spread < 0, 9.00 + (reach - 9.00) * 0.92, reach)
    caudal = [((8.14, AXIS + 0.335 * s), (r, AXIS + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # Both are rounded paddles.
    pectoral_tips = along_contour([(0.58, 0.24), (0.80, 0.285), (0.96, 0.265), (1.06, 0.185), (1.10, 0.06), (1.07, -0.09), (0.98, -0.23), (0.84, -0.33), (0.66, -0.37), (0.46, -0.325)], 14)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.105, -0.105, 14), pectoral_tips)]
    pelvic_tips = along_contour([(0.54, 0.20), (0.74, 0.235), (0.88, 0.195), (0.95, 0.08), (0.94, -0.07), (0.85, -0.20), (0.69, -0.28), (0.50, -0.265)], 11)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 11), pelvic_tips)]
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal[::-1], [0, 3, 7, 11, 14, 17], embed=0.10),
        "anal": Fin(anal[::-1], [0, 3, 6, 9, 12, 15], embed=0.10),
        "caudal": Fin(caudal, [0, 3, 6, 10, 14, 17, 20], embed=0.16),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 7, 10], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.405, 0.400, z(2.64)])
PECTORAL_ALONG = unit([0.56, -0.50, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.225, 0.275, z(4.72)])
PELVIC_ALONG = unit([0.38, -0.42, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.000, 0.125, 0.548, 0.440), (0.085, 0.225, 0.556, 0.392), (0.260, 0.292, 0.524, 0.350), (0.480, 0.322, 0.484, 0.314),
       (0.800, 0.333, 0.435, 0.278), (1.060, 0.366, 0.404, 0.252)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.88, 0))
    body = model.bone("body", "root", (0, 0.88, z(2.9)))
    trunk = model.bone("middle", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "middle", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", (0, 0.40, z(1.10)))
    model.bone("dorsal_fin_2", "rear", (0, top(6.13), z(6.13)))
    model.bone("anal_fin", "rear", (0, bot(6.30), z(6.30)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "middle", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MIDDLE else trunk if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 4 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_MIDDLE, trunk), (FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        sweep = 0.05 if d < 0.1 else 0.0
        return [(0, lip + 0.02, z(d)), (w, lip, z(d + sweep)), (0.96 * w, chin + 0.52 * depth, z(d + sweep)), (0.72 * w, chin + 0.15 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (6, 0) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((5, 3), (6, 3), (6, 4), (5, 4))])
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

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.032) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=4, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.36, 0.52, 0.64, 0.72, 0.80, 0.88, 1.00],
                 [(66, 64, 36), (78, 77, 40), (92, 92, 48), (104, 105, 56), (114, 114, 66), (132, 131, 84), (168, 164, 120), (220, 213, 180), (242, 237, 214), (247, 243, 228)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.24, 0.40, 0.55, 0.66, 0.76, 0.88, 1.00],
                  [(74, 72, 38), (88, 86, 42), (108, 108, 52), (128, 132, 68), (150, 152, 92), (182, 182, 132), (216, 212, 178), (236, 232, 210), (242, 238, 222)])
SPOT = (228, 220, 138)
DARK = (40, 42, 26)
TAIL_ROOT = (134, 114, 62)
SCALE = (4.5, 4.0)  # texels: about 120 scales along the flank, as counted on real fish

# Lengthwise rows of pale spots: share of the girth, distance between spots, half length and half
# height of a spot, strength. Small and faint towards the back, large and dense low on the flank.
SPOT_ROWS = [(0.110, 0.40, 0.026, 0.017, 0.35), (0.180, 0.34, 0.034, 0.022, 0.60), (0.250, 0.32, 0.042, 0.026, 0.80), (0.320, 0.31, 0.050, 0.030, 0.94),
             (0.392, 0.305, 0.055, 0.033, 1.00), (0.464, 0.30, 0.058, 0.035, 1.00), (0.536, 0.295, 0.060, 0.038, 1.00), (0.606, 0.29, 0.056, 0.044, 0.95)]
BAR_ROW = (0.690, 0.285, 0.038, 0.105, 0.90)  # the lowest row: short upright bars that run out into the belly


def half_girth(d):
    """Length of the skin from the middle of the back to the middle of the belly."""
    stations = [2.0, 3.0, 3.6, 4.5, 5.4, 6.1, 6.7, 7.2, 7.62, 8.12, 8.4]
    lengths = []
    for at in stations:
        ring = section(at, BODY_SHAPE)
        lengths.append(np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))))
    return np.interp(d, stations, lengths)


def spots(d, t):
    """Strength 0..1 of the pale spots at a place on the flank. The spots of neighbouring rows are
    shifted by a constant step, so that they also line up obliquely, and each is a little bent."""
    result, girth = np.zeros(np.shape(d)), half_girth(d)
    for row, (at, gap, length, height, strength) in enumerate([*SPOT_ROWS, BAR_ROW]):
        upright = row == len(SPOT_ROWS)
        for i in range(int((8.1 - 2.3) / gap) + 1):
            chance = [float(paintkit.cell_random(i, row, seed)) for seed in range(20, 27)]
            if chance[0] < (0.16 if row < 2 else 0.05):
                continue
            d0 = 2.42 + (i + 0.36 * row + 0.34 * (chance[1] - 0.5)) * gap
            if d0 > 7.95 or d0 > 6.6 and (row % 2 == 0 or chance[6] < 0.2):  # the rows run together there: every second one ends
                continue
            taper = np.interp(d0, [2.4, 6.0, 8.1], [1.0, 1.0, 0.80])
            t0 = at + 0.030 * (chance[2] - 0.5) + 0.012 * np.sin(d0 * 2.1)
            near = (np.abs(d - d0) < 0.24) & (np.abs(t - t0) * girth < 0.24)
            dx, dy = (d - d0)[near], ((t - t0) * girth)[near]
            tilt = np.radians(-26 + 50 * (chance[3] - 0.5) if not upright else 14 + 24 * (chance[3] - 0.5))
            along, across = dx * np.cos(tilt) + dy * np.sin(tilt), dy * np.cos(tilt) - dx * np.sin(tilt)
            across = across + (chance[4] - 0.5) * 5.0 * along ** 2 if not upright else across
            size = taper * (0.74 + 0.62 * chance[5] ** 1.5)
            radius = np.hypot(along / (length * size), across / (height * size))
            result[near] = np.maximum(result[near], strength * step(1.18, 0.86, radius))
    return result


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    centre_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_d, scale_t = np.where(whole, d[centre_y, centre_x], d), np.where(whole, t[centre_y, centre_x], t)

    # Ground: the edge between flank and belly runs in soft waves. Broad clouds keep the long flank from looking flat.
    wave = 0.045 * (noise(d * 2.6, t * 3, 1) - 0.5) + 0.020 * (noise(d * 7, t * 6, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.35, 0.6, t), 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 2.3 + t * 2.4, t * 3.2, 3)
    flank = step(0.80, 0.62, t)
    colour = mix(colour, (66, 72, 36), 0.42 * flank * step(0.48, 0.80, cloud))
    colour = mix(colour, (150, 144, 70), 0.22 * flank * step(0.48, 0.20, cloud) * step(0.05, 0.2, t))

    # Form, painted softly and the same on both sides: a dark ridge and a sheen on the upper flank. Low on
    # the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 0.6, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.85, 0.92, 0.98, 1.05, 0.95, 1.10, 1.04, 1.14, 1.12, 1.20, 1.15, 1.03, 1.0])[..., None]

    # Spots, taken half from the scale they lie on: their edges follow the scales. A darker ring sets them off.
    pale = 0.62 * spots(d, t) + 0.38 * spots(scale_d, scale_t)
    colour = mix(colour, SPOT, 0.92 * pale)

    # Scales: a darker rim behind each, a golden glint on those of the upper half.
    scaled = step(0.90, 0.66, t)
    rim = step(0.40, 0.76, np.hypot(cx - 0.28, (cy - 0.5) * 0.95))
    chance = paintkit.cell_random(column, row, 5)
    colour *= (1 + scaled * (0.035 - 0.10 * rim + 0.08 * (chance - 0.5)))[..., None]
    glint = step(0.55, 0.10, t) * (0.25 + 0.75 * chance) * (np.maximum(np.abs(cx - 0.40) * SCALE[0], np.abs(cy - 0.5) * SCALE[1]) < 1.05) * (1 - pale)
    colour = mix(colour, (210, 182, 86), 0.38 * glint)

    # Where fins stand on the body: a dark line under the dorsal, reddish skin at the paired fins and the anal.
    colour *= (1 - 0.26 * (t < 0.022) * (d > 6.10) * (d < 7.22))[..., None]
    colour = mix(colour, (214, 176, 132), 0.5 * step(0.09, 0.02, 1 - t) * step(6.2, 6.4, d) * step(7.3, 7.0, d))
    colour = mix(colour, (222, 184, 146), 0.65 * step(1.0, 0.45, np.hypot((d - 2.62) / 0.20, (y - 0.40) / 0.13)))
    colour = mix(colour, (222, 184, 146), 0.55 * step(1.0, 0.45, np.hypot((d - 4.74) / 0.22, (x - 0.23) / 0.14, ) + (y > 0.45)))
    # The scales end on the tail in a brownish, rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.94 * step(7.86, 8.24, d + 0.10 * (noise(d * 9, t * 14, 8) - 0.5)))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (190, 176, 116), 0.42 * step(0.34, 0.22, behind) * (k > 2.2) * (k < 6.6))
    colour *= (1 - 0.50 * step(0.20, 0.02, behind) * step(0.6, 1.6, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(2.09, 1.06), (2.11, 0.86), (2.05, 0.60), (1.91, 0.39), (1.74, 0.27)]


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Dark crown and snout, marbled cheek, smooth lower gill cover, pale jaws and throat. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt = block(d), block(t)
    fleck = noise(bd * 11, bt * 17, 12)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    snout = ramp((y - mouth(d)) / 0.42, [0.0, 0.10, 0.30, 0.60, 1.0], [(164, 154, 92), (150, 144, 74), (128, 124, 58), (104, 100, 46), (86, 80, 42)])
    head = np.where((ring < 4)[..., None], snout, mix(head, snout, step(5.0, 4.0, ring) * (y > mouth(d) - 0.02)))
    head *= (1 + 0.14 * (fleck - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    crown = step(2.9, 1.9, k)
    head = mix(head, (62, 60, 32), 0.40 * crown * step(0.45, 0.75, noise(bd * 6, x * 12, 14)))
    # a paler ridge along the middle of the snout
    head = mix(head, (138, 126, 66), 0.35 * step(0.06, 0.02, x) * step(1.1, 0.8, d) * (k < 1.1))

    # Cheek: worms of pale yellow-green on olive. Gill cover: the same above, smooth and pale below.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    edge_d = np.interp(y, [0.27, 0.39, 0.60, 0.86, 1.06], [1.74, 1.91, 2.05, 2.11, 2.09])
    cover = d > edge_d
    by = block(y)
    # pale worms and flecks, slanting down towards the tail; two sizes of noise break up any lattice
    slant_a, slant_b = 0.80 * bd - 0.60 * by, 0.60 * bd + 0.80 * by
    worm = 0.68 * noise(slant_a * 9, slant_b * 17, 15) + 0.32 * noise(slant_b * 25 + 3, slant_a * 19, 16)
    marbled = step(1.42, 1.56, d) * step(0.18, 0.28, t) * step(0.74, 0.64, t)
    smooth = cover * step(0.80, 0.62, y)
    head = mix(head, (84, 90, 46), 0.42 * marbled * (1 - smooth))
    head = mix(head, (206, 206, 122), 0.66 * marbled * (1 - 0.9 * smooth) * step(0.53, 0.61, worm))
    head = mix(head, (188, 188, 132), 0.38 * smooth * step(0.74, 0.66, t))
    # relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it
    head *= (1 + 0.08 * (~cover) * step(0.34, 0.06, np.hypot(d - 1.78, (y - 0.72) * 0.9)))[..., None]
    side = (t > 0.2)
    head = mix(head, (214, 208, 148), 0.50 * side * ~cover * step(0.034, 0.016, edge))
    head *= (1 - 0.34 * side * cover * step(0.060, 0.010, edge))[..., None]
    # dark cloud on the upper gill cover, dark crease and pale membrane along its rear edge
    head = mix(head, (56, 60, 36), 0.48 * step(1.0, 0.4, np.hypot((d - 2.42) / 0.20, (y - 0.98) / 0.20)))
    head = mix(head, (198, 180, 108), 0.62 * step(GILL_RING - 0.13, GILL_RING - 0.08, ring) * step(2.0, 2.6, k) * step(7.4, 6.6, k))
    head *= (1 - 0.30 * step(0.05, 0.02, np.abs(ring - (GILL_RING - 0.19))) * step(2.0, 2.6, k) * step(7.0, 6.2, k))[..., None]
    # folds of the gill membrane under the cover
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.25, PREOPERCLE + 1.50)])
    head *= (1 - 0.15 * step(0.07, 0.03, fold) * step(5.0, 5.6, k) * step(7.9, 7.3, k))[..., None]

    # The dark lines of the face: from the eye to the snout, and from the eye down across the cheek.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, DARK, 0.74 * line(d, y, [(1.24, 0.925), (1.02, 0.835), (0.78, 0.755), (0.50, 0.690), (0.34, 0.655)], np.interp(d, [0.3, 1.1], [0.006, 0.026])) * (k > 2.05))
    bar_at = [(1.33, 0.80), (1.375, 0.64), (1.44, 0.47), (1.56, 0.32)]
    head = mix(head, DARK, 0.80 * line(d, y, bar_at, np.interp(y, [0.30, 0.50, 0.75], [0.008, 0.030, 0.034]), 0.028) * (t < 0.80))
    head = mix(head, (150, 146, 82), 0.40 * line(d, y, [(1.60, 1.03), (1.86, 1.06), (2.05, 1.12)], 0.016))

    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(1.45, 1.10, d) * step(0.0, -0.02, y - mouth(d)) * (ring >= 4)
    head = mix(head, jaw_ramp(1 + 3 * np.clip((mouth(d) - y) / 0.150, 0, 1)), below)

    # Upper jaw: the long plate of the maxilla ends under the front of the eye; the cleft runs on below it.
    cleft = mouth(d)
    plate_top = np.interp(d, [0.30, 0.60, 1.00, 1.18, 1.27], [0.565, 0.560, 0.540, 0.500, 0.400])
    plate = (d > 0.30) & (d < 1.27) & (y < plate_top) & (y > cleft)
    head = mix(head, (172, 162, 98), 0.45 * plate)
    head = mix(head, (70, 66, 36), 0.55 * (d > 0.34) * (d < 1.27) * step(0.016, 0.006, np.abs(y - plate_top)) * (y > cleft))
    head = mix(head, (62, 44, 32), 0.80 * (d > 0.3) * (d < 1.25) * (y < cleft + 0.014) * (y > cleft - 0.012) * (k > 4))
    head = mix(head, (112, 100, 66), 0.45 * step(0.26, 0.10, d))  # the tip is worn and darker

    # The eye sits in a dark ring under the pale edge of the skull. Nostrils, pores.
    head = mix(head, (54, 54, 30), 0.62 * step(1.34, 1.18, socket) * (k > 2.6))
    for at, size in (((1.035, 0.895), 0.020), ((0.975, 0.870), 0.014)):
        head = mix(head, (26, 24, 16), 0.9 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    for at_d, at_x in ((0.62, 0.090), (0.92, 0.085), (1.24, 0.100), (1.50, 0.150), (1.78, 0.150), (2.08, 0.170), (2.26, 0.100)):
        head = mix(head, (30, 28, 18), 0.80 * (np.maximum(np.abs(d - at_d), np.abs(x - at_x)) < 0.0125) * (k < 2.6))
    for at in ((1.70, 1.02), (1.95, 0.92), (1.98, 0.74), (1.93, 0.58), (1.80, 0.43)):
        head = mix(head, (44, 42, 26), 0.70 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.0125) * (k > 2.6))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.25, 2.0, 2.6, 3.0, 4.0], [(158, 150, 96), (176, 170, 116), (206, 202, 156), (230, 225, 194), (240, 236, 212), (246, 242, 226)])


def paint_jaw(attrs):
    """Cream with a dusky lip and tip, clouded with olive along the side, a row of pores below."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour = mix(colour, (120, 118, 68), 0.50 * step(2.7, 1.6, k) * step(0.50, 0.72, noise(d * 8, k * 3, 6)))
    colour = mix(colour, (96, 88, 56), 0.62 * step(0.26, 0.04, d) * step(5.0, 2.6, k))
    colour *= (1 + 0.07 * (noise(d * 14, k * 5, 7) - 0.5))[..., None]
    for at in (0.20, 0.36, 0.54, 0.73, 0.93):
        colour = mix(colour, (62, 58, 38), 0.75 * (np.abs(d - at) < 0.0125) * (np.abs(k - 2.45) < 0.10))
    return mix(colour, (96, 62, 46), 0.65 * (k < 1.08))


def paint_eye(attrs):
    """Golden iris with a dark cloud ring in it, a bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(206, 192, 128), (206, 178, 88), (210, 172, 66)])
    dusky = step(0.50, 0.56, radius) * step(0.86, 0.78, radius)
    colour = mix(colour, (72, 60, 38), dusky * np.interp(b, [-0.8, -0.3, 0.4], [0.15, 0.45, 0.80]))
    pupil = np.hypot(a + 0.03, b)
    colour = np.where((pupil < 0.52)[..., None], (232, 204, 104), colour)
    colour = np.where((pupil < 0.44)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (40, 40, 24), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.075)[..., None], (246, 246, 238), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0055):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def blotches(m, rows, seed, slope=0.0, width=0.075):
    """Dark streaks in wavy rows across the fin. Each lies on the membrane beside a ray, drawn out along
    it with tapering ends; they differ in place, length and strength, and many are missing."""
    result = np.zeros(m.along.shape)
    for i, at in enumerate(rows):
        a, b, c = (paintkit.cell_random(m.cell, i, seed + s) for s in range(3))
        place = at + slope * (m.position - 0.5) + 0.035 * np.sin(m.cell * 0.9 + i * 2.0 + seed) + 0.05 * (a - 0.5)
        off = np.abs(m.along - place) / (width * (0.6 + 0.9 * b))
        half = np.interp(off, [0.0, 0.55, 1.0], [0.36, 0.32, 0.10]) * m.gap
        mark = (off < 1.0) * (np.abs(m.across - 0.5) * m.gap < np.minimum(half, 0.026))
        result = np.maximum(result, mark * (c > 0.20) * (0.60 + 0.40 * a))
    return result


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.018):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_midline_fin(m, rows, seed, slope):
    """Dorsal and anal fin: amber, darker towards the base, with rows of blackish marks."""
    colour = ramp(m.along, [0.0, 0.20, 0.65, 0.92, 1.0], [(124, 112, 56), (170, 146, 70), (204, 168, 84), (214, 178, 96), (222, 196, 132)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.20 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (134, 106, 54), 0.40)
    colour = mix(colour, (50, 44, 26), 0.86 * blotches(m, rows, seed, slope))
    colour = mix(colour, (186, 152, 72), 0.55 * step(0.980, 0.992, m.position))
    return colour, rounded(m)


def paint_caudal(m):
    """Amber with an olive root, blackish marks in rows, amber edge below."""
    colour = ramp(m.along, [0.0, 0.16, 0.36, 0.75, 1.0], [TAIL_ROOT, (142, 122, 64), (178, 150, 74), (206, 170, 86), (218, 188, 120)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 6, 31) - 0.5))[..., None]
    colour = rays_of(m, colour, (132, 104, 52), 0.40, branch=0.42)
    colour = mix(colour, (48, 44, 26), 0.86 * blotches(m, (0.32, 0.50, 0.68, 0.85), 34, 0.0, 0.07) * step(0.05, 0.10, m.position))
    colour = mix(colour, (214, 168, 66), 0.60 * step(0.075, 0.035, m.position) * step(0.1, 0.3, m.along))
    return colour, rounded(m, 0.014)


def paint_paired(m, seed):
    """Pectoral and pelvic fins: orange-amber, clearer than the others, with only faint marks."""
    colour = ramp(m.along, [0.0, 0.18, 0.60, 1.0], [(206, 172, 116), (216, 164, 84), (228, 168, 76), (236, 194, 124)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 5, seed) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (176, 120, 54), 0.42)
    colour = mix(colour, (122, 88, 44), 0.40 * blotches(m, (0.46, 0.72), seed, 0.0, 0.06))
    colour = mix(colour, (196, 148, 76), 0.60 * step(0.05, 0.02, m.position))
    return colour, rounded(m)


FIN_PAINTERS = {"dorsal": lambda m: paint_midline_fin(m, (0.24, 0.42, 0.61, 0.80), 41, 0.08), "anal": lambda m: paint_midline_fin(m, (0.28, 0.51, 0.75), 51, 0.08),
                "caudal": paint_caudal, "pectoral": lambda m: paint_paired(m, 61), "pelvic": lambda m: paint_paired(m, 71)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (150, 104, 92)), ("gills", (66, 44, 34))):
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

    # In ambush: the body hangs still. Only the pectoral fins scull and the hind fins ripple, and it breathes.
    idle = animkit.Clip(4.0, 48)
    animkit.yaw_wave(idle, [("middle", 0.4, 0), ("rear", 0.7, 60), ("tail", 1.2, 120)])
    idle.rotate("caudal_fin", lambda phase: (0, 4.0 * animkit.sine(phase, 2, 200), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.6 * animkit.sine(phase, 3, 0), 3.5 * animkit.sine(phase, 3, 70)))
    idle.rotate("anal_fin", lambda phase: (0, 2.6 * animkit.sine(phase, 3, 150), -3.5 * animkit.sine(phase, 3, 220)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-4 + 12 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one slow beat a second. The front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("middle", 2.4, 30), ("rear", 5.5, 75), ("tail", 9.0, 125), ("caudal_fin", 11.0, 185)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 6))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 160)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 160)))
    clips["swim"] = swim

    # The fast start: the rear two thirds whip, the paired fins lie on the body.
    dart = animkit.Clip(0.22, 11)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("middle", 8.5, 25), ("rear", 14.0, 75), ("tail", 17.0, 125), ("caudal_fin", 19.0, 185)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (24, sign * 30, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 18, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch. A heavy fish beats slower than a small one.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.30 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 7), ("middle", -9), ("rear", -14), ("tail", -17), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
