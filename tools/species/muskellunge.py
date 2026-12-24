"""Muskellunge (Esox masquinongy): model, texture and animations.

    python tools/species/muskellunge.py            writes the three asset files
    python tools/species/muskellunge.py --layout   writes a texture that shows the layout instead

An adult of 95 cm total length at real size: 16 units to the block, so 15.2 units from the tip of the
lower jaw to the tips of the tail. Lengths below are `d`, units behind that tip; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured on a photograph of an adult held
straight and exactly from the side, and compared with four more: eye at 13 % of the total length, head
26 %, pelvic fins at 52 %, dorsal fin from 67 to 78 %, anal fin from 70 to 77 %, root of the tail at 88 %,
greatest depth 14 %, tail stalk 6 %, spread of the tail 20 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "muskellunge"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 60
LENGTH = 15.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.60, 2.050, 0.260, 0.750),
    (4.90, 2.225, 0.212, 0.800),
    (6.50, 2.310, 0.200, 0.825),
    (8.10, 2.290, 0.232, 0.800),
    (9.30, 2.215, 0.320, 0.715),
    (10.30, 2.115, 0.455, 0.600),
    (11.10, 1.915, 0.640, 0.470),
    (11.85, 1.735, 0.775, 0.355),
    (12.60, 1.690, 0.790, 0.265),
    (13.35, 1.750, 0.735, 0.170),
    (13.70, 1.750, 0.735, 0.170),
])
JOINTS = (8.10, 11.85, 13.35)   # body | rear | tail | caudal fin
AXIS = 1.243                    # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.032), (0.75, 0.145), (0.955, 0.320), (1.00, 0.52), (0.89, 0.745), (0.55, 0.930)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.52), (0.89, 0.725), (0.55, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 3 are the upper
# jaw, flat and broad like the bill of a duck. Point 3 is the edge of the skull over the eye from
# ring 5 on; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.050, 0.000, 1.050), (0.060, 0.135, 1.046), (0.100, 0.250, 1.028), (0.170, 0.325, 0.998), (0.210, 0.348, 0.962), (0.210, 0.334, 0.932), (0.150, 0.190, 0.928), (0.070, 0.000, 0.928)],
    [(0.400, 0.000, 1.175), (0.405, 0.190, 1.170), (0.420, 0.335, 1.138), (0.440, 0.420, 1.065), (0.450, 0.462, 0.980), (0.450, 0.455, 0.885), (0.450, 0.250, 0.882), (0.450, 0.000, 0.882)],
    [(0.850, 0.000, 1.285), (0.850, 0.190, 1.280), (0.850, 0.325, 1.238), (0.850, 0.412, 1.130), (0.850, 0.498, 0.990), (0.850, 0.508, 0.835), (0.850, 0.280, 0.832), (0.850, 0.000, 0.832)],
    [(1.300, 0.000, 1.405), (1.300, 0.200, 1.399), (1.300, 0.322, 1.350), (1.300, 0.390, 1.215), (1.300, 0.508, 1.015), (1.300, 0.540, 0.792), (1.300, 0.300, 0.790), (1.300, 0.000, 0.790)],
    # corner of the mouth: the last points are the lower jaw
    [(1.640, 0.000, 1.510), (1.640, 0.208, 1.505), (1.640, 0.338, 1.465), (1.640, 0.405, 1.365), (1.640, 0.536, 1.065), (1.640, 0.580, 0.762), (1.640, 0.470, 0.500), (1.640, 0.000, 0.400)],
    # front and rear edge of the eye
    [(1.760, 0.000, 1.560), (1.760, 0.216, 1.555), (1.760, 0.360, 1.528), (1.760, 0.432, 1.478), (1.760, 0.572, 1.100), (1.760, 0.612, 0.760), (1.760, 0.490, 0.470), (1.760, 0.000, 0.375)],
    [(2.180, 0.000, 1.688), (2.180, 0.232, 1.683), (2.180, 0.398, 1.650), (2.180, 0.486, 1.582), (2.180, 0.644, 1.150), (2.180, 0.690, 0.790), (2.180, 0.535, 0.425), (2.180, 0.000, 0.325)],
    # edge of the preopercle, sweeping forward to the throat
    [(3.000, 0.000, 1.905), (3.020, 0.255, 1.892), (3.070, 0.475, 1.828), (3.140, 0.645, 1.640), (3.170, 0.755, 1.250), (3.080, 0.768, 0.840), (2.800, 0.565, 0.400), (2.520, 0.000, 0.285)],
    # the gill cover: a dip behind the preopercle, then its rounded plate and its rear edge
    [(3.220, 0.000, 1.955), (3.240, 0.265, 1.940), (3.290, 0.492, 1.872), (3.350, 0.655, 1.680), (3.370, 0.752, 1.270), (3.260, 0.768, 0.850), (2.960, 0.566, 0.395), (2.660, 0.000, 0.275)],
    [(3.620, 0.000, 2.052), (3.660, 0.285, 2.036), (3.760, 0.555, 1.955), (3.900, 0.750, 1.750), (4.040, 0.848, 1.360), (3.980, 0.852, 0.900), (3.500, 0.610, 0.385), (2.980, 0.000, 0.260)],
]
STEP = (0.0, 0.010, 0.044, 0.078, 0.092, 0.088, 0.046, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, and its painted end behind the corner."""
    return np.interp(d, [0.21, 0.45, 0.85, 1.30, 1.64, 2.00], [0.930, 0.885, 0.835, 0.792, 0.762, 0.735])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.01)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.06, 0.12, 0.20, 0.27, 0.30, 0.25, 0.14, 0.06)
    return [
        *head,
        shoulder,
        section([4.90, 4.90, 4.92, 4.96, 4.98, 4.92, 4.76, 4.60], BODY_SHAPE),
        section(6.50, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(9.30, BODY_SHAPE),
        section(10.30, BODY_SHAPE),
        section(11.10, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(12.60, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 9, 13, 17, 19
EYE = dict(d=1.965, y=1.335, radius=0.165)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 122), "dorsal": (86, 122), "anal": (180, 122), "pectoral": (260, 122), "pelvic": (340, 122),
          "jaw": (406, 122), "eye": (478, 122), "mouth": (478, 154), "gills": (490, 154)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(10.25, 11.82, 16)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(10.52, 2.34), (10.90, 2.66), (11.28, 2.92), (11.64, 3.08), (11.92, 3.10), (12.16, 2.95), (12.32, 2.68), (12.38, 2.38), (12.32, 2.10), (12.14, 1.88)], 16))]
    bases = np.linspace(10.62, 11.76, 14)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(10.92, 0.24), (11.28, -0.06), (11.64, -0.31), (11.94, -0.46), (12.16, -0.49), (12.30, -0.34), (12.35, -0.06), (12.32, 0.24), (12.20, 0.48), (12.02, 0.65)], 14))]

    # Tail fin: deeply forked, both lobes drawn out to a point. The outermost rays are short and end along
    # the front edge, which therefore bends back towards the tip.
    spread = np.linspace(-1, 1, 23)
    share = np.round(np.abs(spread) * 11)
    stations = [0, 1, 2, 4, 6, 8, 9, 10, 11]
    reach = np.interp(share, stations, [14.22, 14.24, 14.30, 14.47, 14.70, 14.98, LENGTH, 14.66, 14.06])
    height = np.interp(share, stations, [0.0, 0.13, 0.27, 0.58, 0.91, 1.27, 1.53, 1.40, 1.05])
    caudal = [((13.40, AXIS + 0.50 * s), (r, AXIS + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.82, 0.30), (1.14, 0.35), (1.36, 0.31), (1.49, 0.20), (1.53, 0.05), (1.46, -0.14), (1.30, -0.32), (1.08, -0.43), (0.84, -0.45), (0.60, -0.38)], 12)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.155, -0.155, 12), pectoral_tips)]
    pelvic_tips = along_contour([(0.66, 0.26), (0.92, 0.31), (1.10, 0.27), (1.19, 0.14), (1.17, -0.04), (1.06, -0.21), (0.87, -0.33), (0.62, -0.33)], 10)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.13, -0.13, 10), pelvic_tips)]
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal[::-1], [0, 4, 8, 11, 15], embed=0.16, pad=0.03),
        "anal": Fin(anal[::-1], [0, 3, 6, 9, 13], embed=0.16, pad=0.03),
        "caudal": Fin(caudal, [0, 2, 6, 11, 16, 20, 22], embed=0.24, pad=0.03),
        "pectoral": Fin(pectoral, [0, 4, 7, 11], embed=0.16, pad=0.03),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], embed=0.14, pad=0.03),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.610, 0.500, z(3.98)])
PECTORAL_ALONG = unit([0.52, -0.50, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.360, 0.335, z(7.72)])
PELVIC_ALONG = unit([0.36, -0.46, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.000, 0.190, 0.935, 0.800), (0.150, 0.345, 0.940, 0.675), (0.450, 0.460, 0.900, 0.580), (0.850, 0.513, 0.850, 0.505),
       (1.300, 0.545, 0.805, 0.440), (1.655, 0.588, 0.775, 0.392)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.25, 0))
    body = model.bone("body", "root", (0, 1.25, z(4.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.75, z(1.74)))
    model.bone("dorsal_fin_2", "rear", (0, top(10.25), z(10.25)))
    model.bone("anal_fin", "rear", (0, bot(10.62), z(10.62)))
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

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 4 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        sweep = 0.09 if d < 0.1 else 0.0
        return [(0, lip - 0.03, z(d)), (w, lip, z(d + sweep)), (0.95 * w, chin + 0.50 * depth, z(d + sweep)), (0.70 * w, chin + 0.13 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i == 0:           # the tip stands out in front of the upper jaw: gum of its own colour, not the red of the mouth
            jaw.add(points, [chin.flat[0][1] + chin_corner + (5 + u, 3 + v) for u, v in ((0, 0), (2, 0), (2, 2), (0, 2))], outward=(0, 1, 0), island="jaw", mirrored=True)
        elif k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (4, 0) for j in corners],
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.016) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.042) for a in angles]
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=4, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0065)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# Dark marks on a light ground, the reverse of the northern pike.

BACK_TO_BELLY = ([0.00, 0.08, 0.17, 0.28, 0.42, 0.56, 0.68, 0.78, 0.88, 1.00],
                 [(84, 82, 54), (100, 99, 66), (130, 131, 92), (168, 172, 130), (200, 204, 166), (218, 220, 188), (230, 228, 204), (242, 237, 220), (247, 243, 230), (248, 245, 234)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.22, 0.36, 0.50, 0.62, 0.74, 0.86, 1.00],
                  [(82, 78, 50), (94, 91, 60), (120, 124, 84), (164, 174, 136), (202, 209, 178), (222, 224, 200), (238, 235, 218), (246, 242, 228), (247, 244, 232)])
DARK = (70, 72, 46)
TAIL_ROOT = (142, 116, 70)
SCALE = (4.0, 3.0)  # texels
BAR_GAP = 0.42      # units from bar to bar


def bars(d, t):
    """Strength 0..1 of the dark upright bars. Each has its own width, wavers, and is broken in places."""
    lean = d + 0.30 * (t - 0.4) + 0.26 * (noise(d * 0.8, t * 6.0, 41) - 0.5) + 0.13 * (noise(d * 2.4, t * 13, 42) - 0.5)
    at = lean / BAR_GAP
    index = np.floor(at)
    own = [paintkit.cell_random(index, 0, seed) for seed in (43, 44, 45, 46)]
    off = np.abs(at - index - 0.5 - 0.16 * (own[0] - 0.5)) * BAR_GAP
    half = (0.070 + 0.034 * own[1]) * np.interp(t, [0.04, 0.20, 0.45, 0.72], [0.80, 1.05, 1.05, 0.72]) * (0.72 + 0.56 * noise(index * 7.31, t * 9, 47))
    broken = step(0.24, 0.34, noise(index * 5.17 + 0.5, t * 9.0 + 3 * own[2], 48))
    ends = step(0.70 + 0.12 * own[3], 0.63 + 0.12 * own[3], t)
    return step(half + 0.022, half - 0.022, off) * broken * ends


def blots(d, t):
    """Strength 0..1 of the dark blotches into which the bars break up towards the tail: upright, uneven,
    in loose slanting rows, and larger along the middle of the side than above."""
    result, gap, rows = np.zeros(np.shape(d)), 0.40, 5
    girth = np.interp(d, [9.3, 11.1, 12.6, 13.4], [2.45, 1.70, 1.20, 1.15])
    for row in range(rows):
        t0 = 0.09 + 0.66 * row / (rows - 1)
        at = d / gap + 0.37 * row
        index = np.floor(at)
        a, b, c, e = (paintkit.cell_random(index, row, seed) for seed in (51, 52, 53, 54))
        dx = (at - index - 0.5 - 0.44 * (a - 0.5)) * gap
        dy = (t - t0 - 0.09 * (b - 0.5)) * girth
        dx = dx + 0.5 * (e - 0.5) * dy
        size = (0.060 + 0.036 * c) * (0.85 if row in (0, 4) else 1.05)
        ragged = 0.35 * (noise(d * 9, t * 22, 55) - 0.5)
        result = np.maximum(result, (0.7 + 0.3 * a) * step(1.30, 0.85, np.hypot(dx / size, dy / (size * (1.2 + 0.7 * e))) + ragged) * (c > 0.12))
    return result


def marks(d, t):
    """Bars in front, blotches behind; each bar gives way at its own place."""
    towards_tail = step(9.8, 10.9, d + 1.0 * (noise(d * 2.2, t * 4, 56) - 0.5))
    return np.maximum(bars(d, t) * (1 - towards_tail), blots(d, t) * towards_tail)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row

    wave = 0.05 * (noise(d * 1.6, t * 3, 1) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.3, 0.6, t), 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 1.4 + t * 2.0, t * 3.2, 3)
    flank = step(0.14, 0.30, t) * step(0.76, 0.60, t)
    colour = mix(colour, (176, 204, 180), 0.34 * flank * step(0.50, 0.80, cloud))    # a cool, silvery green sheen
    colour = mix(colour, (222, 212, 164), 0.30 * flank * step(0.50, 0.20, cloud))    # and a warm one

    # Form, the same on both sides. Low on the flank it brightens, because the game leaves every face that
    # looks down in the dark; this also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.6, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 5.0, 6.0, 7.0],
                        [0.90, 0.95, 0.96, 1.05, 0.97, 1.10, 1.04, 1.12, 1.12, 1.06, 1.0])[..., None]

    # The bars are fainter on the dark back and run out above the belly.
    dark = marks(d, t) * np.interp(t, [0.0, 0.10, 0.25, 0.60, 0.80], [0.45, 0.70, 0.86, 0.80, 0.50])
    colour = mix(colour, DARK, 0.88 * dark)

    # Scales: a slightly darker rim behind each and a light one here and there.
    scaled = step(0.86, 0.66, t)
    chance = paintkit.cell_random(column, row, 5)
    rim = step(0.42, 0.72, np.hypot(cx - 0.3, (cy - 0.5) * 0.9))
    colour *= (1 + scaled * (0.03 - 0.075 * rim + 0.07 * (chance - 0.5)))[..., None]

    # Where fins stand on the body, and the brownish root of the tail.
    colour *= (1 - 0.22 * (t < 0.03) * (d > 10.2) * (d < 11.9))[..., None]
    colour = mix(colour, (206, 160, 118), 0.55 * step(0.10, 0.03, 1 - t) * step(10.6, 10.8, d) * step(11.9, 11.6, d))
    colour = mix(colour, (216, 172, 132), 0.60 * step(1.0, 0.45, np.hypot((d - 3.98) / 0.30, (y - 0.50) / 0.20)))
    colour = mix(colour, (216, 172, 132), 0.50 * step(1.0, 0.45, np.hypot((d - 7.76) / 0.34, (x - 0.36) / 0.20) + (y > 0.6)))
    colour = mix(colour, TAIL_ROOT, 0.85 * step(12.95, 13.55, d + 0.22 * (noise(d * 5, t * 12, 8) - 0.5)) * (1 - 0.6 * dark))
    colour *= (1 - 0.16 * step(13.0, 13.5, d))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.16, 0.02, behind) * step(0.6, 1.6, k) * step(6.6, 5.6, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.022):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(3.13, 1.62), (3.16, 1.25), (3.07, 0.84), (2.80, 0.42)]


def paint_head(x, y, d, k, ring, t, xs, ys):
    """Olive crown and bill, silvery green cheek, cream jaws and throat. Only the upper halves of cheek and
    gill cover carry scales, so the lower halves are smooth and paler: this tells it from a pike."""
    head = ramp(t, *HEAD_TO_THROAT)
    snout = ramp((y - mouth(d)) / 0.50, [0.0, 0.12, 0.35, 0.65, 1.0], [(186, 178, 130), (164, 162, 106), (132, 134, 82), (106, 106, 62), (90, 88, 52)])
    head = np.where((ring < 4)[..., None], snout, mix(head, snout, step(2.45, 1.60, d) * (y > mouth(d) - 0.02)))
    fleck = noise(xs / 3.0, ys / 3.0, 12)
    head *= (1 + 0.09 * (fleck - 0.5))[..., None]
    head = mix(head, (66, 66, 40), 0.35 * step(2.9, 1.9, k) * step(0.50, 0.75, noise(d * 3.2, x * 7, 14)))
    head = mix(head, (134, 126, 78), 0.32 * step(0.10, 0.04, x) * step(1.5, 1.1, d) * (k < 1.1))

    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    edge_d = np.interp(y, [0.42, 0.84, 1.25, 1.62], [2.80, 3.07, 3.16, 3.13])
    cover = d > edge_d
    side = (t > 0.18) & (d > 2.05)
    # Dark flecks on the scaled upper half; a mother-of-pearl sheen below.
    upper = side * step(1.02, 1.16, y) * step(0.16, 0.24, t)
    head = mix(head, (94, 104, 64), 0.60 * upper * step(0.52, 0.64, noise(d * 5.0 + y * 2, y * 6.5, 15)))
    head = mix(head, (176, 206, 176), 0.45 * side * step(1.15, 1.0, y) * step(0.55, 0.75, y) * step(0.35, 0.65, noise(d * 2.2, y * 3, 16)))
    # relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it
    head *= (1 + 0.07 * (~cover) * step(0.55, 0.10, np.hypot(d - 2.66, (y - 1.05) * 0.9)))[..., None]
    head = mix(head, (222, 218, 180), 0.45 * side * ~cover * step(0.055, 0.025, edge))
    head *= (1 - 0.32 * side * cover * step(0.075, 0.015, edge))[..., None]
    # dark cloud on the upper gill cover, pale membrane and dark crease along its rear edge
    head = mix(head, (76, 84, 52), 0.42 * step(1.0, 0.4, np.hypot((d - 3.66) / 0.26, (y - 1.50) / 0.26)))
    head = mix(head, (214, 198, 146), 0.60 * step(GILL_RING - 0.15, GILL_RING - 0.08, ring) * step(2.0, 2.6, k) * step(6.4, 5.8, k))
    head *= (1 - 0.26 * step(0.07, 0.03, np.abs(ring - (GILL_RING - 0.24))) * step(2.0, 2.6, k) * step(6.2, 5.6, k))[..., None]
    # folds of the gill membrane under the cover
    for at in (7.35, 8.25, 8.6):
        head *= (1 - 0.14 * step(0.10, 0.04, np.abs(ring - at)) * step(5.0, 5.4, k) * step(6.9, 6.5, k))[..., None]

    # A dusky stripe through the eye to the snout, and a short one behind it.
    head = mix(head, DARK, 0.62 * line(d, y, [(1.82, 1.34), (1.40, 1.19), (0.95, 1.08), (0.55, 1.02)], np.interp(d, [0.5, 1.7], [0.012, 0.040])) * (k > 2.05))
    head = mix(head, DARK, 0.45 * line(d, y, [(2.14, 1.36), (2.50, 1.42), (2.90, 1.44)], 0.040))
    head = mix(head, DARK, 0.42 * line(d, y, [(1.98, 1.16), (2.04, 0.98)], 0.030))

    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(2.70, 1.75, d) * step(0.0, -0.03, y - mouth(d)) * (ring >= 4)
    head = mix(head, jaw_ramp(1 + 3 * np.clip((mouth(d) - y) / 0.36, 0, 1)), below)

    # Upper jaw: the long plate of the maxilla ends under the eye; the cleft runs on below it.
    cleft = mouth(d)
    plate_top = np.interp(d, [0.45, 0.90, 1.50, 1.82, 1.98], [0.950, 0.960, 0.945, 0.890, 0.750])
    plate = (d > 0.45) & (d < 1.98) & (y < plate_top) & (y > cleft)
    head = mix(head, (196, 188, 140), 0.55 * plate)
    head = mix(head, (84, 80, 48), 0.55 * (d > 0.5) * (d < 1.98) * step(0.036, 0.012, np.abs(y - plate_top)) * (y > cleft))
    head = mix(head, (84, 58, 42), 0.75 * (d > 0.4) * (d < 1.94) * (y < cleft + 0.040) * (y > cleft - 0.018) * (k > 4))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (62, 64, 38), 0.60 * step(1.42, 1.18, socket) * (k > 2.6))
    head = mix(head, (30, 28, 18), 0.85 * (np.maximum(np.abs(d - 1.53), np.abs(y - 1.30)) < 0.030) * (k > 1.5))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.25, 2.0, 2.6, 3.0, 4.0], [(186, 178, 132), (204, 200, 162), (226, 222, 194), (238, 234, 212), (244, 240, 222), (246, 242, 228)])


def paint_jaw(attrs):
    """Cream with a dusky lip and tip, and a row of large pores: six to nine a side, where a pike has five."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = jaw_ramp(k)
    colour = mix(colour, (142, 142, 96), 0.45 * step(2.5, 1.5, k) * step(0.50, 0.72, noise(d * 4, k * 3, 6)))
    colour = mix(colour, (112, 104, 68), 0.60 * step(0.42, 0.06, d) * step(4.6, 2.4, k))
    for at in (0.30, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50):
        colour = mix(colour, (96, 90, 62), 0.70 * (np.abs(d - at) < 0.016) * (np.abs(k - 2.45) < 0.13))
    return mix(colour, (128, 88, 66), 0.55 * (k < 1.12))


def paint_eye(attrs):
    """Golden iris, dusky above, a bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 192, 118), (206, 170, 80), (158, 128, 60)])
    pupil = np.hypot(a + 0.03, b)
    colour = np.where((pupil < 0.58)[..., None], (236, 206, 110), colour)
    colour = np.where((pupil < 0.47)[..., None], (14, 14, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (46, 46, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.10)[..., None], (244, 244, 236), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.015):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness * 0.8) & (m.along > branch) & m.inside & (m.gap > 0.08)
    return mix(colour, ray_colour, strength * np.maximum(m.ray < thickness, 0.6 * twig))


def fin_spots(p, q, gap, size, seed):
    """Dark blotches in loose rows over a fin, drawn out a little along its rays."""
    row = np.floor(q / gap + 0.25 * np.sin(p * 2.3 + seed))
    at = p / gap + 0.41 * row
    column = np.floor(at)
    a, b, c = (paintkit.cell_random(column, row, seed + s) for s in range(3))
    dx = (at - column - 0.5 - 0.55 * (a - 0.5)) * gap
    dy = (q / gap + 0.25 * np.sin(p * 2.3 + seed) - row - 0.5 - 0.50 * (b - 0.5)) * gap
    near = np.hypot(dx / (size * 1.35), dy / (size * 0.75)) / (0.65 + 0.6 * c)
    return (0.6 + 0.4 * b) * step(1.25, 0.75, near) * (c > 0.18)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


FIN_COLOURS = ([0.0, 0.20, 0.60, 0.90, 1.0], [(158, 130, 82), (200, 154, 90), (228, 162, 92), (224, 144, 86), (228, 162, 114)])
PAIRED_COLOURS = ([0.0, 0.20, 0.60, 1.0], [(222, 184, 138), (220, 166, 106), (212, 146, 92), (216, 156, 110)])


def paint_fin(m, p, q, seed, colours, gap, size, strength, reach=(0.10, 0.22)):
    """Reddish brown with darker rays and rows of dark spots."""
    colour = ramp(m.along, *colours)
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (156, 98, 58), 0.40)
    colour = mix(colour, (84, 58, 38), strength * fin_spots(p, q, gap, size, seed) * step(*reach, m.along) * step(1.0, 0.94, m.along))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": lambda m, p, q: paint_fin(m, p, q, 61, FIN_COLOURS, 0.27, 0.066, 0.82), "anal": lambda m, p, q: paint_fin(m, p, q, 65, FIN_COLOURS, 0.27, 0.064, 0.76),
                "caudal": lambda m, p, q: paint_fin(m, p, q, 69, FIN_COLOURS, 0.28, 0.070, 0.82),
                "pectoral": lambda m, p, q: paint_fin(m, p, q, 73, PAIRED_COLOURS, 0.28, 0.056, 0.40, (0.30, 0.45)),
                "pelvic": lambda m, p, q: paint_fin(m, p, q, 77, PAIRED_COLOURS, 0.28, 0.066, 0.55, (0.25, 0.40))}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (176, 122, 108)), ("gills", (84, 62, 46))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # In ambush: the body hangs still. The pectoral fins scull, the hind fins ripple, and it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("rear", 0.8, 30), ("tail", 1.4, 100)])
    idle.rotate("caudal_fin", lambda phase: (0, 4.0 * animkit.sine(phase, 1, 180), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.4 * animkit.sine(phase, 2, 0), 3.0 * animkit.sine(phase, 2, 70)))
    idle.rotate("anal_fin", lambda phase: (0, 2.4 * animkit.sine(phase, 2, 150), -3.0 * animkit.sine(phase, 2, 220)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-4 + 12 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.2 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: a heavy fish, less than one beat a second. The front stays stiff, the wave grows towards the tail.
    swim = animkit.Clip(1.2, 24)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.5, 45), ("tail", 9.5, 110), ("caudal_fin", 11.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 6))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 160)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 160)))
    clips["swim"] = swim

    # The fast start: the hind half whips, the paired fins lie on the body.
    dart = animkit.Clip(0.28, 14)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 13.0, 45), ("tail", 17.0, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (24, sign * 28, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 16, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy bursts in which head and tail lift and slap back, then a
    # pause with a twitch.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.42 + 0.08 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -17), ("tail", -18), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
