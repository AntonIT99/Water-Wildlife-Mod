"""Longnose gar (Lepisosteus osseus), adult and young: model, textures and animations.

    python tools/species/longnose_gar.py            writes the asset files, with a second texture for the young
    python tools/species/longnose_gar.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the knob of the
snout to the edge of the tail fin. Lengths below are `d`, units behind that knob; heights are `y` above
the entity's origin, with the belly at 0.2. The outline and the fins are measured on a living fish
photographed exactly from the side: head 31 % of the total length and two thirds of that the beak,
greatest depth 12.4 %, tail stalk 6 %, dorsal fin from 78 % and anal fin from 72 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "longnose_gar"
WIDTH, HEIGHT = 512, 256
DENSITY = 49        # texels per unit on the trunk and the fins: a texel is about 1.3 mm of fish
HEAD_DENSITY = 57   # the beak is so thin that it needs finer ones
EYE_DENSITY = 88
LENGTH = 14.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.50, 1.440, 0.270, 0.640),
    (5.05, 1.610, 0.215, 0.690),
    (5.80, 1.775, 0.200, 0.735),
    (6.80, 1.930, 0.203, 0.765),
    (7.70, 2.030, 0.240, 0.765),
    (8.60, 2.068, 0.312, 0.740),
    (9.60, 2.048, 0.378, 0.690),
    (10.40, 2.010, 0.430, 0.605),
    (11.05, 1.980, 0.600, 0.505),
    (11.30, 1.945, 0.720, 0.455),
    (11.80, 1.725, 0.825, 0.325),
    (12.40, 1.665, 0.832, 0.195),
    (13.20, 1.665, 0.832, 0.180),
])
JOINTS = (8.60, 11.80, 12.40)       # body | rear | tail | caudal fin
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Nearly a circle, a little
# flattened on the flanks.
BODY_SHAPE = [(0.40, 0.036), (0.73, 0.138), (0.94, 0.295), (1.00, 0.49), (0.96, 0.685), (0.76, 0.855), (0.41, 0.964)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
CORNER = 2.86   # corner of the mouth


def mouth(d):
    """Height of the gape: a straight line from the knob to just in front of the eye."""
    return np.interp(d, [0.0, 0.26, 1.45, 2.30, CORNER], [0.448, 0.455, 0.535, 0.612, 0.668])


def beak(d, w, crest, lip=None):
    """A ring of the upper jaw: a flat arch over the palate."""
    lip = float(mouth(d)) if lip is None else lip
    h = crest - lip
    return [(d, 0.0, crest), (d, 0.42 * w, crest - 0.03 * h), (d, 0.74 * w, crest - 0.16 * h), (d, 0.94 * w, crest - 0.42 * h), (d, w, crest - 0.74 * h), (d, 0.97 * w, lip),
            (d, 0.65 * w, lip), (d, 0.32 * w, lip), (d, 0.0, lip)]


# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 4 are the upper jaw
# with its knob. On rings 6 and 7 the flat between points 3 and 4 carries the eye.
HEAD = [
    beak(0.000, 0.062, 0.545, 0.462),
    beak(0.090, 0.112, 0.582, 0.428),
    beak(0.270, 0.088, 0.560),
    beak(1.450, 0.106, 0.630),
    beak(2.300, 0.166, 0.735),
    # corner of the mouth: the last points are the lower jaw
    [(2.860, 0.000, 0.838), (2.860, 0.105, 0.834), (2.860, 0.182, 0.805), (2.860, 0.228, 0.758), (2.860, 0.252, 0.706), (2.860, 0.252, 0.668),
     (2.860, 0.236, 0.500), (2.860, 0.150, 0.372), (2.860, 0.000, 0.342)],
    # front and rear edge of the eye
    [(3.110, 0.000, 0.930), (3.110, 0.130, 0.925), (3.110, 0.236, 0.894), (3.110, 0.300, 0.842), (3.110, 0.352, 0.530), (3.110, 0.348, 0.480),
     (3.110, 0.296, 0.388), (3.110, 0.165, 0.334), (3.110, 0.000, 0.326)],
    [(3.540, 0.000, 1.095), (3.540, 0.165, 1.086), (3.540, 0.300, 1.040), (3.540, 0.390, 0.905), (3.540, 0.470, 0.540), (3.540, 0.462, 0.455),
     (3.540, 0.375, 0.365), (3.540, 0.210, 0.320), (3.540, 0.000, 0.310)],
    # edge of the preopercle, sweeping forward to the throat
    [(4.030, 0.000, 1.262), (4.030, 0.215, 1.248), (4.040, 0.400, 1.180), (4.050, 0.525, 1.030), (4.060, 0.592, 0.790), (4.030, 0.580, 0.580),
     (3.930, 0.460, 0.400), (3.800, 0.250, 0.312), (3.720, 0.000, 0.300)],
    # the gill cover: a dip behind the preopercle, then its rounded rear edge
    [(4.150, 0.000, 1.302), (4.150, 0.220, 1.287), (4.160, 0.408, 1.212), (4.170, 0.530, 1.050), (4.180, 0.592, 0.800), (4.150, 0.580, 0.584),
     (4.040, 0.464, 0.398), (3.900, 0.254, 0.308), (3.810, 0.000, 0.296)],
    [(4.380, 0.000, 1.392), (4.390, 0.238, 1.374), (4.440, 0.448, 1.290), (4.510, 0.606, 1.115), (4.560, 0.684, 0.850), (4.540, 0.668, 0.610),
     (4.420, 0.532, 0.398), (4.220, 0.290, 0.296), (4.100, 0.000, 0.282)],
]
STEP = (0.0, 0.008, 0.030, 0.052, 0.064, 0.064, 0.046, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)])])


# The flesh of the tail ends slanting: it reaches further back at the top than at the bottom.
FLESH = [(13.02, 1.735), (13.04, 1.660), (13.00, 1.560), (12.94, 1.440), (12.86, 1.300), (12.77, 1.150), (12.68, 1.010), (12.58, 0.890), (12.50, 0.810)]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    return [
        *head,
        shoulder,
        section([5.00, 5.00, 5.02, 5.06, 5.08, 5.05, 4.96, 4.84, 4.78]),
        *(section(d) for d in (5.80, 6.80, 7.70, JOINTS[0], 9.60, 10.40, 11.05, 11.30, JOINTS[1], JOINTS[2])),
        np.array([(0.0, y, z(d)) for d, y in FLESH]),
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 10, 16, 21, 22
EYE = dict(d=3.325, y=0.700, radius=0.150)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The thin beak leaves room under it.
LAYOUT = {"head": (2, 2), "trunk": (2, 120), "caudal": (400, 2), "dorsal": (443, 122), "anal": (268, 2), "pectoral": (268, 60), "pelvic": (268, 93),
          "jaw": (2, 80), "teeth": (4, 40), "eye": (460, 160), "mouth": (348, 2), "gills": (348, 12)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit
TOOTH = 0.050       # how far a tooth stands out of the lip
TEETH = 4           # height of their strip on the texture


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in two pieces, parted at the gill slit: the head, drawn finer, and the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=WIDEST)
        for part, name, density in ((slice(0, GILL_RING + 1), "head", HEAD_DENSITY), (slice(GILL_RING + 1, None), "trunk", DENSITY)):
            flat = np.stack(self.flat[part]) * density / DENSITY
            shift = np.array(LAYOUT[name]) - flat.reshape(-1, 2).min(axis=0)
            self.flat[part] = list(flat + shift)
            self.__dict__[f"{name}_size"] = np.ptp(flat.reshape(-1, 2), axis=0)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(11.28, 11.86, 12)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(11.52, 2.110), (11.72, 2.215), (11.95, 2.285), (12.15, 2.290), (12.31, 2.225), (12.39, 2.090), (12.38, 1.950), (12.31, 1.830), (12.18, 1.745)], 12))]
    bases = np.linspace(10.45, 11.42, 13)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(10.66, 0.215), (10.88, 0.010), (11.10, -0.105), (11.28, -0.140), (11.43, -0.085), (11.53, 0.060), (11.64, 0.260), (11.69, 0.430), (11.69, 0.590), (11.60, 0.700)], 13))]

    # Tail fin: a rounded paddle on a slanting base. It is highest behind the middle and reaches furthest back above it.
    flesh = np.array(FLESH)[:, ::-1]
    base_y = np.linspace(1.705, 0.840, 19)
    base = [(float(np.interp(y, flesh[::-1, 0], flesh[::-1, 1])) - 0.05, y) for y in base_y]
    caudal = [(b, tuple(t)) for b, t in zip(base, along_contour(
        [(13.15, 1.815), (13.40, 1.945), (13.70, 2.020), (13.96, 2.005), (14.18, 1.890), (14.33, 1.690), (14.40, 1.420), (14.385, 1.130), (14.29, 0.810),
         (14.10, 0.510), (13.88, 0.300), (13.69, 0.205), (13.47, 0.220), (13.20, 0.335), (12.94, 0.515), (12.72, 0.695)], 19))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.62, 0.205), (0.86, 0.230), (1.02, 0.190), (1.10, 0.080), (1.09, -0.060), (1.01, -0.195), (0.84, -0.285), (0.60, -0.270)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 11), pectoral_tips)]
    pelvic_tips = along_contour([(0.70, 0.150), (0.95, 0.165), (1.10, 0.120), (1.15, 0.020), (1.11, -0.110), (0.99, -0.225), (0.80, -0.280), (0.58, -0.250)], 10)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.080, -0.080, 10), pelvic_tips)]
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal[::-1], [0, 3, 6, 9, 11], embed=0.12),
        "anal": Fin(anal[::-1], [0, 3, 6, 9, 12], embed=0.12),
        "caudal": Fin(caudal[::-1], [0, 3, 6, 9, 12, 15, 18], embed=0.14),
        "pectoral": Fin(pectoral, [0, 3, 7, 10], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.470, 0.400, z(4.72)])
PECTORAL_ALONG = unit([0.50, -0.55, 0.62])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.330, 0.330, z(7.78)])
PELVIC_ALONG = unit([0.40, -0.38, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It lies behind the knob
# and is a hair narrower than the upper jaw, whose teeth stand in front of its lip.
JAW = [(0.170, 0.060, 0.446, 0.408), (0.330, 0.082, 0.457, 0.392), (1.450, 0.094, 0.533, 0.378), (2.300, 0.153, 0.610, 0.360), (2.880, 0.248, 0.668, 0.346)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.15, 0))
    body = model.bone("body", "root", (0, 1.10, z(5.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.640, z(2.98)))
    model.bone("dorsal_fin_2", "rear", (0, top(11.28), z(11.28)))
    model.bone("anal_fin", "rear", (0, bot(10.45), z(10.45)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = SplitLoft()

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def axis(i, points):
        """The middle of the body at this ring: the beak lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 5 and k >= LIP:          # the palate is flat, one strip to each side; the back of the mouth stands upright, out of sight behind the jaw
            behind = loft.rings[i + 1]
            if k == LIP:
                edge, centre = behind[LIP], behind[LIP] * (0, 1, 1)
                mesh.add([p * (side, 1, 1) for p in (loft.rings[i][LIP], edge, centre, loft.rings[i][POINTS - 1])], patch("mouth"), outward=(0, -1, 0), island="mouth")
                if i == 4:
                    for corners in ((edge, behind[6], behind[7], behind[8]), (edge, behind[8], centre)):
                        mesh.add([p * (side, 1, 1) for p in corners], patch("gills", len(corners)), outward=(0, 0, -1), island="gills")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, flat, inside=axis(i, points), island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # Front of the knob.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4), (0, 4, 5, 8)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="head", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It shows the skin that lies over it.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.84, 0.92, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][k + 1], loft.flat[index][k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor rises to a tongue.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip + 0.006, z(d)), (w, lip, z(d)), (0.92 * w, chin + 0.45 * depth, z(d)), (0.60 * w, chin + 0.08 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], HEAD_DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        front = [chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 4)]
        jaw.add(front, [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in (0, 1, 2, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Teeth: strips cut out by the alpha of the texture. The upper row bites over the lower lip; the lower row
    # stands inside the closed mouth and shows once the jaw opens.
    def teeth(mesh, line, way):
        for (d0, w0, y0), (d1, w1, y1) in zip(line, line[1:]):
            u0, u1 = (LAYOUT["teeth"][0] + (d - JAW[1][0]) * HEAD_DENSITY for d in (d0, d1))
            v0, v1 = LAYOUT["teeth"][1], LAYOUT["teeth"][1] + TEETH
            for side in (1, -1):
                mesh.add([(side * w0, y0, z(d0)), (side * w1, y1, z(d1)), (side * w1, y1 + way * TOOTH, z(d1)), (side * w0, y0 + way * TOOTH, z(d0))],
                         [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], outward=(side, 0, 0), island="teeth")
    upper = [(d, float(np.interp(z(d), [r[LIP][2] for r in loft.rings[2:6]], [r[LIP][0] for r in loft.rings[2:6]])), float(mouth(d)) + 0.004) for d in (0.33, 1.45, 2.30, 2.80)]
    teeth(body, upper, -1)
    teeth(jaw, [(d, w - 0.012, lip - 0.004) for d, w, lip, _ in JAW[1:]], 1)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((6, 3), (7, 3), (7, 4), (6, 4))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.034) for a in angles]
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

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=5, lip=LIP, eye=eye, tolerance=0.006)
    head = model.far["body"].faces
    for face in head:  # add_far paints the lower jaw like the throat; the long beak needs its own dark gape to look the same from afar
        if all(p[2] < z(CORNER) + 1e-6 and p[1] < mouth(p[2] - z(0)) + 1e-6 for p in face.points):
            face.uvs = [tuple(chin_corner + ((max(p[2], z(0.20))) * HEAD_DENSITY, (0.4 * (mouth(p[2] - z(0)) - p[1]) - p[1]) * HEAD_DENSITY)) for p in face.points]
    model.add_far(loft, np.zeros(2), {"body": (GILL_RING + 1, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=[], keep=("caudal",), without=("jaw",), tolerance=0.006)
    model.far["body"].faces += head
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.22, 0.34, 0.46, 0.56, 0.66, 0.76, 0.88, 1.00],
                 [(84, 73, 50), (98, 85, 57), (118, 104, 70), (144, 138, 103), (174, 174, 139), (195, 202, 163), (214, 223, 180), (222, 233, 186), (228, 240, 192), (230, 242, 194)])
CROWN_TO_THROAT = ([0.00, 0.16, 0.32, 0.46, 0.58, 0.70, 0.84, 1.00],
                   [(92, 80, 54), (106, 93, 62), (132, 119, 82), (168, 161, 122), (204, 202, 168), (220, 226, 184), (226, 237, 190), (230, 242, 194)])
DARK = (38, 34, 26)
# How each facet is lifted or lowered, from the back (0) to the belly (8). On either side of an edge the two values
# make up for the light the game gives to the one facet and not to the other, averaged over all headings: most of all
# at 5, where the flank turns into the belly.
EASING_AT = [0.0, 0.6, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0]
EASING = [0.90, 0.96, 0.98, 1.02, 0.92, 1.12, 1.04, 1.13, 0.84, 1.22, 1.20, 1.14, 1.12]


def unclipped(colour, limit=250):
    """Keeps the hue of what has become too bright for the picture: cut off at white, a greenish belly would turn grey in the shade."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)

SCALE_DOWN, SCALE_UP = (3, 5), (6, -3)  # texels: the sides of a scale, one running down and back, one gently up and back

# The row of blotches along the flank: d, share of the girth, half length and half height in units, strength.
# Faint clouds in front, clear black blotches on the rear third.
BLOTCHES = [
    (5.02, 0.375, 0.24, 0.13, 0.42), (5.50, 0.392, 0.28, 0.12, 0.42), (6.05, 0.385, 0.29, 0.15, 0.46), (6.58, 0.405, 0.20, 0.13, 0.46), (7.02, 0.395, 0.25, 0.17, 0.54),
    (7.52, 0.415, 0.20, 0.23, 0.66), (7.90, 0.430, 0.22, 0.17, 0.70), (8.22, 0.405, 0.20, 0.22, 0.76), (8.76, 0.425, 0.20, 0.17, 0.82), (9.20, 0.405, 0.15, 0.27, 0.90),
    (9.56, 0.450, 0.17, 0.17, 0.92), (9.98, 0.410, 0.23, 0.23, 0.98), (10.32, 0.440, 0.16, 0.15, 1.00), (10.70, 0.415, 0.15, 0.25, 1.00), (11.10, 0.440, 0.24, 0.15, 1.00), (11.38, 0.425, 0.14, 0.17, 1.00),
    (11.76, 0.445, 0.16, 0.15, 1.00), (12.14, 0.430, 0.17, 0.18, 1.00), (12.56, 0.470, 0.19, 0.15, 1.00),
    # a few more above and below it, towards the tail
    (8.52, 0.255, 0.10, 0.07, 0.50), (9.02, 0.235, 0.11, 0.08, 0.58), (9.46, 0.265, 0.10, 0.07, 0.62), (9.90, 0.240, 0.12, 0.08, 0.68), (10.32, 0.262, 0.10, 0.09, 0.72),
    (10.78, 0.235, 0.12, 0.08, 0.78), (11.20, 0.250, 0.10, 0.08, 0.80), (11.62, 0.225, 0.09, 0.07, 0.80),
    (9.42, 0.610, 0.10, 0.09, 0.70), (10.30, 0.625, 0.12, 0.10, 0.85), (10.80, 0.650, 0.10, 0.09, 0.85), (11.26, 0.640, 0.09, 0.08, 0.80), (11.72, 0.680, 0.08, 0.07, 0.75), (12.28, 0.700, 0.09, 0.07, 0.75),
    # small flecks low on the flank
    (5.30, 0.700, 0.06, 0.035, 0.40), (5.76, 0.715, 0.07, 0.035, 0.42), (6.20, 0.705, 0.06, 0.040, 0.42), (6.70, 0.720, 0.07, 0.035, 0.45), (7.16, 0.705, 0.07, 0.040, 0.45), (7.62, 0.725, 0.06, 0.040, 0.48),
    (8.10, 0.715, 0.07, 0.045, 0.52), (8.62, 0.735, 0.08, 0.040, 0.55), (9.10, 0.720, 0.07, 0.045, 0.58), (9.76, 0.745, 0.07, 0.045, 0.60), (10.16, 0.760, 0.06, 0.040, 0.60),
]


def half_girth(d):
    """Length of the skin from the middle of the back to the middle of the belly."""
    stations = OUTLINE.at
    lengths = [np.sum(np.hypot(*np.diff(section(at)[:, :2], axis=0).T)) for at in stations]
    return np.interp(d, stations, lengths)


def blotches(d, t):
    """Strength 0..1 of the dark marks at a place on the flank. Their outlines are ragged."""
    result, girth = np.zeros(np.shape(d)), half_girth(d)
    ragged = 0.42 * (noise(d * 7, t * girth * 7, 21) - 0.5)
    for at, share, length, height, strength in BLOTCHES:
        radius = np.hypot((d - at) / length, (t - share) * girth / height) + ragged
        result = np.maximum(result, strength * step(1.08, 0.88, radius))
    return result


def paint_trunk(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Scales: a lattice of diamonds in whole texels, so that all of them look alike. `a` runs along a scale's
    # steep side, `b` along its long one.
    (dx, dy), (ux, uy) = SCALE_DOWN, SCALE_UP
    area = dx * uy - dy * ux
    a, b = (xs * uy - ys * ux) / area, (ys * dx - xs * dy) / area
    ca, cb = np.floor(a + 1e-6), np.floor(b + 1e-6)
    fa, fb = a - ca, b - cb
    centre_x = np.clip(np.rint((ca + 0.5) * dx + (cb + 0.5) * ux).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(np.rint((ca + 0.5) * dy + (cb + 0.5) * uy).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_d, scale_t = np.where(whole, d[centre_y, centre_x], d), np.where(whole, t[centre_y, centre_x], t)

    # Ground: brown back, brassy grey-green flank, white belly, the border between them following the scales.
    wave = 0.060 * (noise(scale_d * 1.7, scale_t * 3, 1) - 0.5)
    colour = ramp(np.clip(0.5 * t + 0.5 * scale_t + wave * step(0.25, 0.5, t), 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 1.5 + t * 2, t * 3.4, 3)
    colour = mix(colour, (84, 74, 44), 0.30 * step(0.50, 0.85, cloud) * step(0.50, 0.30, t))
    colour = mix(colour, (218, 208, 156), 0.24 * step(0.52, 0.20, cloud) * step(0.14, 0.30, t) * step(0.66, 0.50, t))

    # Form, painted softly and the same on both sides. The game leaves the flank and every face that looks down
    # in the dark, so they are lifted; it also eases the steps between the facets.
    colour = unclipped(colour * np.interp(k, EASING_AT, EASING)[..., None])

    dark = 0.45 * blotches(d, t) + 0.55 * blotches(scale_d, scale_t)
    # in front the blotches hang together in a faint dusky band
    dark = np.maximum(dark, 0.25 * step(7.9, 6.9, d) * step(0.29, 0.35, scale_t + wave) * step(0.50, 0.44, scale_t + wave))
    colour = mix(colour, DARK, 0.93 * dark)

    # The lighter rear edge of each scale and the thin shadow it throws; on the white belly only a hint.
    chance = paintkit.cell_random(ca, cb, 5)
    strength = np.interp(t, [0.0, 0.10, 0.55, 0.74, 0.90, 1.0], [0.75, 1.0, 1.0, 0.62, 0.35, 0.2])
    colour *= (1 + strength * 0.09 * (chance - 0.5))[..., None]
    shadow = (fb < 0.17) | (fa < 0.17)
    edge = ~shadow & ((fb > 0.80) | (fa > 0.80))
    colour *= (1 - 0.17 * strength * shadow)[..., None]
    colour = mix(colour, mix(colour * 1.16, (226, 212, 160), 0.16), 0.80 * strength * edge * (1 - 0.55 * dark))

    # Where fins stand on the body, and the end of the scales on the tail.
    colour *= (1 - 0.22 * (t < 0.022) * (d > 11.24) * (d < 11.9))[..., None]
    colour = mix(colour, (206, 176, 112), 0.45 * step(0.08, 0.02, 1 - t) * step(10.4, 10.6, d) * step(11.5, 11.3, d))
    colour = mix(colour, (92, 82, 55), 0.85 * step(FIRST_CAUDAL - 0.4, FIRST_CAUDAL + 0.8, ring) * step(0.86, 0.56, t) * (1 - dark))
    # shadow under the edge of the gill cover, then the shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.45 * step(0.26, 0.04, behind) * step(0.4, 1.4, k) * step(7.8, 6.6, k))[..., None]
    return unclipped(colour)


def line(d, y, points, half, soft=0.014):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


PREOPERCLE_EDGE = [(4.06, 1.14), (4.10, 0.98), (4.11, 0.79), (4.08, 0.60), (3.98, 0.42), (3.85, 0.33)]


def paint_head(mask, attrs):
    """Olive-brown crown and beak, a dark stripe through the eye, silvery plates with fine sutures, white throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    head = ramp(t + 0.05 * (noise(d * 6, t * 6, 11) - 0.5), *CROWN_TO_THROAT)
    # the beak: brown with a paler lip, in faint bars
    over = np.clip((y - mouth(d)) / np.interp(d, [0.1, 1.45, 2.3, CORNER, 3.1], [0.11, 0.095, 0.125, 0.17, 0.25]), 0, 1)
    beak_colour = ramp(over, [0.0, 0.16, 0.34, 0.62, 1.0], [(206, 190, 138), (196, 178, 124), (156, 138, 88), (128, 111, 68), (112, 96, 58)])
    beak_colour = mix(beak_colour, (78, 66, 42), 0.36 * step(0.50, 0.66, noise(d * 5.2, 0.3 + x, 12)) * step(0.20, 0.45, over))
    head = np.where((ring < 4.5)[..., None], beak_colour, mix(head, beak_colour, step(6.2, 4.5, ring) * (y > mouth(d))))
    head *= (1 + 0.09 * (noise(d * 15, t * 24, 13) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 14) - 0.5))[..., None]

    # Form: the dome of the skull, the bulge of cheek and gill cover; the flank is lifted against the dim light.
    behind_eye = step(3.0, 3.5, d)
    lift = np.interp(k, [0.0, 1.0, 2.0, 2.95, 3.05, 3.97, 4.03, 4.97, 5.03, 6.0, 8.0], [0.94, 0.97, 0.98, 0.93, 1.13, 1.08, 1.14, 0.90, 1.18, 1.12, 1.02])
    # The facet behind the corner of the mouth looks forward and catches more light than those around it.
    # The texels on its edges belong to both sides and get a value in between, or they would show as a seam.
    facet = step(6.10, 5.92, k) * step(4.94, 5.02, k) * step(6.08, 5.96, ring) * (ring > 5)
    lift += facet * (np.interp(k, [5, 6], [1.02, 0.90]) * np.interp(ring, [5, 6], [1.0, 0.94]) - lift)
    cover = d > np.interp(y, [0.33, 0.42, 0.60, 0.79, 0.98, 1.14], [3.85, 3.98, 4.08, 4.11, 4.10, 4.06])
    head = mix(head, (228, 224, 190), 0.30 * behind_eye * step(0.40, 0.50, t) * step(0.78, 0.62, t))
    head = mix(head, (236, 232, 200), 0.34 * cover * step(1.0, 0.2, np.hypot((d - 4.33) / 0.18, (y - 0.70) / 0.26)))

    # The dark stripe: along the beak, through the eye, broken on the cheek, to the upper gill cover.
    torn = noise(d * 7 + y * 3, y * 11, 15)
    stripe = line(d, y, [(1.90, 0.625), (2.35, 0.690), (2.70, 0.735), (3.10, 0.735)], np.interp(d, [1.9, 3.1], [0.006, 0.050]), 0.022) * step(1.80, 2.60, d)
    stripe = np.maximum(stripe, line(d, y, [(3.42, 0.700), (3.75, 0.745), (4.02, 0.785)], 0.050 + 0.045 * torn, 0.04) * (0.55 + 0.45 * step(0.25, 0.6, torn)))
    stripe = np.maximum(stripe, step(1.1, 0.8, np.hypot((d - 4.27) / 0.16, (y - 0.86) / 0.17) + 0.5 * (torn - 0.5)))
    stripe = np.maximum(stripe, 0.8 * step(1.1, 0.8, np.hypot((d - 3.52) / 0.13, (y - 0.58) / 0.07) + 0.6 * (torn - 0.5)))
    head = mix(head, (50, 44, 30), 0.76 * stripe * (k > 1.6))
    # small dark flecks on the crown and along the lower cheek
    head = mix(head, (62, 52, 34), 0.34 * step(0.62, 0.80, noise(d * 8, x * 11 + 3, 16)) * (k < 2.4) * step(3.0, 3.3, d))
    head = mix(head, (84, 74, 50), 0.50 * step(0.72, 0.82, noise(d * 10, y * 14, 17)) * step(0.52, 0.46, y) * step(0.34, 0.38, y) * (d < 4.0) * (ring > 5))

    # Plates: fine sutures on the cheek and the crown, the preopercle with a pale rim and a crease behind it.
    seams = np.maximum.reduce([line(d, y, points, 0.006, 0.012) for points in (
        [(3.56, 0.90), (3.80, 0.95), (4.05, 1.00)], [(3.70, 0.92), (3.74, 0.66), (3.66, 0.46)], [(3.60, 0.50), (3.82, 0.50), (4.02, 0.55)], [(4.12, 0.62), (4.30, 0.57), (4.50, 0.58)])])
    head *= (1 - 0.10 * seams * (k > 2.0))[..., None]
    head *= (1 - 0.12 * step(0.022, 0.008, np.abs(x - 0.17 - 0.04 * np.sin(d * 9))) * (d > 3.2) * (k < 2))[..., None]
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    side = (k > 1.7) & (k < 7.2)
    head = mix(head, (232, 226, 186), 0.40 * side * ~cover * step(0.034, 0.014, crease))
    head *= (1 - 0.36 * side * cover * step(0.050, 0.010, crease))[..., None]
    head = mix(head, (232, 222, 178), 0.50 * step(GILL_RING - 0.14, GILL_RING - 0.07, ring) * step(1.2, 2.2, k) * step(7.6, 6.8, k))

    # The corner of the mouth: the colours of the lower jaw run on behind it, and a fold leads to the eye.
    below = step(3.30, 2.90, d) * (y < mouth(d) + 0.01) * (ring >= 5)
    head = mix(head, jaw_ramp(1 + 3 * np.clip((mouth(d) - y) / 0.32, 0, 1)), below)
    head = mix(head, (56, 40, 30), 0.75 * line(d, y, [(2.80, 0.664), (2.98, 0.668), (3.08, 0.650)], 0.010))
    head = mix(head, (214, 202, 154), 0.55 * line(d, y, [(2.40, 0.655), (2.86, 0.704), (3.02, 0.706)], 0.010) * (ring > 4))
    head = mix(head, (70, 50, 36), 0.50 * (ring < 5) * (d > 0.30) * (y < mouth(d) + 0.010) * (k > 4))

    # Knob: pale brown with a nostril on each side. The eye sits in a dusky ring.
    head = mix(head, (188, 166, 114), 0.65 * step(0.27, 0.19, d))
    head = mix(head, (44, 34, 26), 0.85 * (np.maximum(np.abs(d - 0.115), np.abs(y - 0.532)) < 0.0176) * (k > 1.2))
    head = unclipped(head * lift[..., None])
    head = head * (1 - facet[..., None] * (0.01, 0.0, 0.03))
    head = mix(head, (74, 65, 44), 0.40 * step(1.50, 1.05, np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]) * (k > 2.4))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.35, 1.7, 2.2, 3.0, 4.0], [(150, 128, 86), (168, 148, 100), (190, 174, 126), (214, 210, 170), (224, 233, 188), (230, 242, 194)])


def paint_jaw(attrs):
    """Dark along the gape, where the teeth of the upper jaw lie over it, brownish below, pale underneath."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour *= (1 + 0.10 * (noise(d * 12, k * 4, 7) - 0.5))[..., None]
    colour = mix(colour, (88, 74, 48), 0.45 * step(0.52, 0.70, noise(d * 5.2, k * 1.5, 6)) * step(3.0, 2.2, k))
    gape = step(0.060, 0.042, mouth(d) - y)
    colour = mix(colour, (72, 48, 36), 0.86 * gape * step(0.22, 0.34, d) * step(2.90, 2.70, d))
    return mix(colour, (150, 128, 88), 0.5 * step(0.40, 0.20, d))


def paint_teeth():
    """Slender teeth, long and short ones in turn, broad at the lip."""
    length = int(np.ceil((JAW[-1][0] - JAW[1][0]) * HEAD_DENSITY))
    colour, alpha = np.zeros((TEETH, length, 3)), np.zeros((TEETH, length), bool)
    colour[:] = (240, 234, 212)
    colour[0] = (214, 198, 158)
    alpha[0] = True
    for column in range(1, length - 1, 2):
        alpha[:3 if (column // 2) % 2 else 2, column] = True
    return colour, alpha


def paint_eye(attrs):
    """Silvery yellow iris that darkens softly outwards and above, black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(182, 172, 130), (164, 150, 106), (126, 111, 74)])
    colour = mix(colour, (74, 64, 44), 0.72 * step(0.46, 1.0, radius + 0.12 * b))
    colour = np.where((radius < 0.47)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (52, 45, 31), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.085)[..., None], (246, 246, 238), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.010):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.020):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


# The black marks of the fins, in lanes along the rays: place across the fin (0 at the last ray, 1 at the first), where
# along the rays a mark begins and ends, half its width as a share of the fin. Many run out into the edge.
CAUDAL_STREAKS = [
    (0.940, 0.56, 1.05, 0.026), (0.865, 0.46, 0.80, 0.026), (0.840, 0.74, 1.05, 0.034), (0.755, 0.36, 0.74, 0.028), (0.735, 0.68, 1.05, 0.026), (0.650, 0.34, 0.60, 0.024), (0.625, 0.56, 1.05, 0.036),
    (0.540, 0.28, 0.72, 0.027), (0.515, 0.70, 1.05, 0.034), (0.435, 0.36, 0.78, 0.034), (0.405, 0.74, 1.05, 0.030), (0.335, 0.26, 0.58, 0.024), (0.310, 0.52, 1.05, 0.036),
    (0.225, 0.30, 0.82, 0.028), (0.200, 0.72, 1.05, 0.032), (0.125, 0.40, 0.74, 0.024), (0.105, 0.68, 1.05, 0.034), (0.040, 0.56, 0.94, 0.018),
]
DORSAL_STREAKS = [(0.89, 0.30, 0.86, 0.050), (0.74, 0.46, 1.05, 0.060), (0.56, 0.24, 0.66, 0.046), (0.50, 0.60, 1.05, 0.072), (0.30, 0.34, 0.94, 0.056), (0.13, 0.52, 1.05, 0.058)]
ANAL_STREAKS = [(0.91, 0.36, 0.80, 0.040), (0.80, 0.54, 1.05, 0.056), (0.67, 0.24, 0.70, 0.048), (0.60, 0.64, 1.05, 0.062), (0.46, 0.30, 0.92, 0.056), (0.31, 0.44, 1.05, 0.054), (0.15, 0.32, 0.84, 0.052)]


def streaks(m, marks, seed):
    """Strength 0..1 of the black marks. Each is ragged and ends at a different place on every membrane."""
    result = np.zeros(m.along.shape)
    along = m.along + 0.12 * (paintkit.cell_random(np.floor(m.position * (m.count - 1) * 2), 0, seed) - 0.5)
    ragged = 0.55 * (noise(m.position * 40, m.along * 7, seed + 1) - 0.5)
    for i, (at, start, end, width) in enumerate(marks):
        share = (along - start) / (end - start)
        bend = 0.016 * np.sin(5 * m.along + 2.1 * i)
        round_ = np.sqrt(np.clip(1 - (2 * share - 1) ** 2, 0, 1)) if end <= 1 else np.sqrt(np.clip(1 - (1 - np.clip(share * 1.6, 0, 1)) ** 2, 0, 1))
        off = np.abs(m.position - at - bend) / (width * np.maximum(round_, 1e-3)) + ragged
        result = np.maximum(result, (share > 0) * (share < 1) * step(1.12, 0.86, off))
    return result


def paint_midline_fin(m, marks, seed, depth=0.020):
    """Dorsal, anal and tail fin: a dull, thin yellowish brown membrane between paler rays, with black streaks."""
    colour = ramp(m.along, [0.0, 0.20, 0.55, 0.90, 1.0], [(120, 105, 70), (142, 123, 80), (158, 138, 92), (164, 146, 102), (172, 156, 116)])
    colour *= (1 + 0.12 * (noise(m.position * 24, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (202, 180, 130), 0.55)
    colour = rays_of(m, mix(colour, (40, 35, 28), 0.93 * streaks(m, marks, seed)), (158, 138, 98), 0.26)
    rim = np.minimum(m.position, 1 - m.position)
    colour = mix(colour, (128, 104, 66), 0.45 * step(0.030, 0.012, rim) * (m.along > 0.1))
    return colour, rounded(m, depth)


def paint_caudal(m):
    """The scales of the tail run on over the base of the fin, furthest along its upper side, and fade out between the rays."""
    colour, alpha = paint_midline_fin(m, CAUDAL_STREAKS, 31, 0.014)
    flesh = ramp(m.position, [0.0, 0.20, 0.45, 0.70, 1.0], [(156, 148, 106), (138, 128, 88), (112, 101, 67), (104, 91, 60), (106, 92, 62)])
    flesh = mix(flesh, (66, 58, 39), 0.70 * step(0.26, 0.42, m.position) * step(0.80, 0.62, m.position))  # the last blotch of the flank
    a, b = m.along * 13 + m.position * 9, m.along * 13 - m.position * 9
    flesh *= (1.03 - 0.16 * ((a % 1 < 0.22) | (b % 1 < 0.22)))[..., None]
    reach = np.interp(m.position, [0.0, 0.25, 0.55, 0.80, 1.0], [0.10, 0.15, 0.24, 0.36, 0.52]) + 0.10 * (paintkit.cell_random(m.cell, 3, 33) - 0.5)
    return mix(colour, flesh, step(reach + 0.10, reach - 0.10, m.along)), alpha


def paint_paired(m, seed):
    """Pectoral and pelvic fins: plain brownish, a little darker towards the edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.60, 0.88, 1.0], [(178, 164, 122), (174, 154, 108), (178, 156, 108), (164, 142, 98), (178, 160, 118)])
    colour *= (1 + 0.08 * (noise(m.position * 18, m.along * 5, seed) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (134, 112, 74), 0.45)
    colour = mix(colour, (218, 194, 142), 0.45 * step(0.07, 0.03, m.position))
    return colour, rounded(m)


FIN_PAINTERS = {"dorsal": lambda m: paint_midline_fin(m, DORSAL_STREAKS, 41), "anal": lambda m: paint_midline_fin(m, ANAL_STREAKS, 51), "caudal": paint_caudal,
                "pectoral": lambda m: paint_paired(m, 61), "pelvic": lambda m: paint_paired(m, 71)}


# ---------------------------------------------------------------------------------------------
# The young, up to about 25 cm: stripes along the whole fish. From the back down: a narrow dark one on the ridge, a golden one,
# the broad blackish band with its scalloped upper edge, a white one, and brown along the belly.

YOUNG_DARK = (44, 32, 24)
YOUNG_RIDGE = (92, 64, 36)
YOUNG_GOLD = (222, 186, 108)
YOUNG_WHITE = (255, 243, 200)
YOUNG_BELLY = (176, 134, 88)
# Upper and lower edge of the band on the head, as heights on the side view: thin above the lip, through the eye, and
# at the gill cover as wide as on the trunk, where the edges are shares of the girth.
YOUNG_BAND_ON_HEAD = ([0.20, 1.45, 2.30, 2.86, 3.33, 3.80, 4.38], [0.505, 0.590, 0.690, 0.765, 0.815, 0.925, 1.085], [0.455, 0.535, 0.620, 0.672, 0.600, 0.600, 0.655])
YOUNG_BAND = ([5.0, 8.0, 11.0, 12.4], [0.350, 0.345, 0.325, 0.290], [0.585, 0.585, 0.610, 0.650])


def young_easing(k):
    """The lift of the facets on the flank as on the adult, but less of it, for these colours are strong by themselves."""
    return (1 + 0.8 * (np.interp(k, EASING_AT, EASING) - 1))[..., None]


def paint_young_trunk(mask, attrs):
    d, k, ring, t = attrs[..., 2] + LENGTH / 2, attrs[..., 3], attrs[..., 4], attrs[..., 5]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    fine = noise(d * 9, t * 22, 82) - 0.5
    upper, lower = np.interp(d, YOUNG_BAND[0], YOUNG_BAND[1]), np.interp(d, YOUNG_BAND[0], YOUNG_BAND[2])
    # Scallops: rounded lobes that rise from the band, each of its own height, lower in front where the band is nearly straight.
    beat = d / 0.72 + 0.35 * np.sin(d * 1.9)
    lobe = np.sqrt(np.abs(np.sin(np.pi * beat))) * (0.55 + 0.75 * paintkit.cell_random(np.floor(beat), 0, 81))
    upper = upper + 0.030 - 0.085 * np.interp(d, [4.4, 6.0, 8.5], [0.35, 0.75, 1.0]) * lobe + 0.022 * fine
    lower = lower + 0.018 * (noise(d * 2.2, 0 * d, 83) - 0.5) + 0.016 * fine
    ridge = 0.125 + 0.050 * (noise(d * 2.4, 0 * d, 84) - 0.5) + 0.018 * fine

    colour = np.zeros((*np.shape(d), 3)) + YOUNG_GOLD
    colour = mix(colour, (198, 156, 82), 0.55 * step(0.24, 0.10, t))
    colour = mix(colour, YOUNG_RIDGE, 0.90 * step(ridge + 0.012, ridge - 0.012, t))
    colour = mix(colour, YOUNG_WHITE, step(lower - 0.05, lower, t))
    belly = 0.765 + 0.030 * (noise(d * 2.6, 0 * d, 85) - 0.5) + 0.02 * fine
    colour = mix(colour, YOUNG_BELLY, 0.85 * step(belly - 0.018, belly + 0.018, t))
    band = step(upper - 0.010, upper + 0.010, t) * step(lower + 0.010, lower - 0.010, t)
    # a little browner in the middle of its height, so that the band is round and no flat tape
    dark = mix(np.zeros((*np.shape(d), 3)) + YOUNG_DARK, (78, 56, 38), 0.55 * step(0.12, 0.02, np.abs(t - 0.43)))
    colour = mix(colour, dark, 0.96 * band)

    # Scales: the adult's lattice, drawn faintly.
    (dx, dy), (ux, uy) = SCALE_DOWN, SCALE_UP
    area = dx * uy - dy * ux
    a, b = (xs * uy - ys * ux) / area, (ys * dx - xs * dy) / area
    shadow = ((a - np.floor(a + 1e-6)) < 0.17) | ((b - np.floor(b + 1e-6)) < 0.17)
    colour *= (1 - 0.13 * shadow * step(0.98, 0.80, t))[..., None]
    colour *= (1 + 0.10 * (paintkit.cell_random(np.floor(a + 1e-6), np.floor(b + 1e-6), 5) - 0.5))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.35 * step(0.26, 0.04, behind) * step(0.4, 1.4, k) * step(7.8, 6.6, k))[..., None]
    return unclipped(colour * young_easing(k))


def paint_young_head(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    upper, lower = np.interp(d, YOUNG_BAND_ON_HEAD[0], YOUNG_BAND_ON_HEAD[1]), np.interp(d, YOUNG_BAND_ON_HEAD[0], YOUNG_BAND_ON_HEAD[2])
    fine = noise(d * 9, y * 14, 86) - 0.5
    soft = np.interp(d, [2.3, 4.0], [0.010, 0.020])
    colour = np.zeros((*np.shape(d), 3)) + YOUNG_GOLD
    colour = mix(colour, YOUNG_RIDGE, 0.85 * step(0.150, 0.110, t + 0.03 * fine))
    colour = mix(colour, YOUNG_WHITE, step(lower + 0.02, lower - 0.03, y))
    colour = mix(colour, YOUNG_BELLY, 0.80 * step(0.80, 0.84, t + 0.03 * fine) * step(2.9, 3.6, d))
    band = step(upper + soft, upper - soft, y + 0.05 * fine * step(2.5, 4, d)) * step(lower - soft, lower + soft, y)
    # along the beak the band breaks into dashes
    dashes = step(0.30, 0.50, noise(d * 5.0, 0 * d, 87) + 0.45 * step(1.9, 2.7, d))
    colour = mix(colour, YOUNG_DARK, 0.93 * band * (0.45 + 0.55 * dashes))
    colour *= (1 + 0.10 * (noise(d * 15, t * 24, 13) - 0.5))[..., None]

    # Plates, gape and nostril as on the adult, more quietly.
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    side = (k > 1.7) & (k < 7.2)
    colour *= (1 - 0.26 * side * step(0.044, 0.010, crease))[..., None]
    colour = mix(colour, (150, 112, 62), 0.55 * step(GILL_RING - 0.12, GILL_RING - 0.06, ring) * step(1.2, 2.2, k) * step(7.6, 6.8, k) * (1 - band))
    below = step(3.30, 2.90, d) * (y < mouth(d) + 0.01) * (ring >= 5)
    colour = mix(colour, young_jaw_ramp(1 + 3 * np.clip((mouth(d) - y) / 0.32, 0, 1)), below)
    colour = mix(colour, (66, 46, 30), 0.75 * line(d, y, [(2.80, 0.664), (2.98, 0.668), (3.08, 0.650)], 0.010))
    colour = mix(colour, (70, 50, 36), 0.50 * (ring < 5) * (d > 0.30) * (y < mouth(d) + 0.010) * (k > 4))
    colour = mix(colour, (150, 112, 64), 0.65 * step(0.27, 0.19, d))
    colour = mix(colour, YOUNG_DARK, 0.85 * (np.maximum(np.abs(d - 0.115), np.abs(y - 0.532)) < 0.0176) * (k > 1.2))
    return unclipped(colour * young_easing(k))


def young_jaw_ramp(k):
    return ramp(k, [1.0, 1.35, 1.7, 2.2, 3.0, 4.0], [(120, 86, 50), (190, 152, 92), (240, 220, 166), (255, 246, 214), (250, 236, 198), (236, 212, 164)])


def paint_young_jaw(attrs):
    """Pale, with a dashed dark line along the gape."""
    y, d, k = attrs[..., 1], attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = young_jaw_ramp(k)
    colour = mix(colour, YOUNG_DARK, 0.80 * step(0.42, 0.58, noise(d * 5.0, 0 * d, 88)) * step(2.3, 1.7, k) * step(2.5, 2.1, d))
    colour = mix(colour, (72, 48, 36), 0.80 * step(0.060, 0.042, mouth(d) - y) * step(0.22, 0.34, d) * step(2.90, 2.70, d))
    return mix(colour, (150, 112, 64), 0.5 * step(0.40, 0.20, d))


def paint_young_eye(attrs):
    """The band runs through the eye: only a narrow golden ring round the pupil shines in it."""
    colour, alpha = paint_eye(attrs)
    radius = np.hypot(attrs[..., 0], attrs[..., 1]) / EYE["radius"]
    colour = np.where(((radius >= 0.47) & (radius < 0.72))[..., None], (238, 202, 116), colour)
    return np.where((radius >= 0.72)[..., None], (74, 53, 34), colour), alpha


# Fewer and larger marks than on the adult's fins: small ones would be lost at the size of the young.
YOUNG_DORSAL_STREAKS = [(0.86, 0.26, 0.84, 0.085), (0.62, 0.46, 0.98, 0.095), (0.38, 0.22, 0.66, 0.085), (0.18, 0.50, 1.05, 0.090)]
YOUNG_ANAL_STREAKS = [(0.88, 0.30, 0.80, 0.075), (0.68, 0.50, 1.05, 0.085), (0.48, 0.22, 0.70, 0.080), (0.30, 0.50, 1.05, 0.080), (0.12, 0.30, 0.80, 0.070)]
YOUNG_CAUDAL_STREAKS = [(0.900, 0.50, 0.90, 0.036), (0.790, 0.60, 1.05, 0.044), (0.690, 0.42, 0.88, 0.040), (0.580, 0.50, 1.05, 0.048), (0.470, 0.40, 0.92, 0.046),
                        (0.360, 0.55, 1.05, 0.046), (0.255, 0.36, 0.86, 0.042), (0.150, 0.55, 1.05, 0.042), (0.060, 0.40, 0.86, 0.030)]


def paint_young_fin(m, marks, seed, depth=0.020):
    """An amber membrane with dark blotches, cut out like the adult's."""
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [(196, 146, 80), (224, 172, 98), (238, 188, 112), (242, 198, 128)])
    colour = rays_of(m, colour, (250, 216, 150), 0.40)
    return mix(colour, YOUNG_DARK, 0.92 * streaks(m, marks, seed)), rounded(m, depth)


def paint_young_caudal(m):
    """The band runs out into the middle of the fin, between the golden and the white stripe."""
    colour, alpha = paint_young_fin(m, YOUNG_CAUDAL_STREAKS, 31, 0.014)
    root = ramp(m.position, [0.25, 0.31, 0.67, 0.73, 0.90, 0.94], [YOUNG_WHITE, YOUNG_DARK, YOUNG_DARK, YOUNG_GOLD, YOUNG_GOLD, YOUNG_RIDGE])
    reach = np.interp(m.position, [0.0, 0.2, 0.5, 0.75, 1.0], [0.10, 0.26, 0.44, 0.34, 0.30]) + 0.12 * (paintkit.cell_random(m.cell, 3, 33) - 0.5)
    return mix(colour, root, step(reach + 0.03, reach - 0.03, m.along)), alpha


YOUNG_PAIRED_STREAKS = [(0.75, 0.40, 0.80, 0.110), (0.35, 0.55, 0.95, 0.120)]
YOUNG_FIN_PAINTERS = {"dorsal": lambda m: paint_young_fin(m, YOUNG_DORSAL_STREAKS, 41), "anal": lambda m: paint_young_fin(m, YOUNG_ANAL_STREAKS, 51), "caudal": paint_young_caudal,
                      "pectoral": lambda m: paint_young_fin(m, YOUNG_PAIRED_STREAKS, 61), "pelvic": lambda m: paint_young_fin(m, YOUNG_PAIRED_STREAKS, 71)}


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    head, trunk, jaw = (paint_young_head, paint_young_trunk, paint_young_jaw) if young else (paint_head, paint_trunk, paint_jaw)
    for island, painter in (("head", head), ("trunk", trunk), ("jaw", lambda mask, attrs: jaw(attrs))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (158, 102, 88)), ("gills", (70, 50, 38))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    teeth, teeth_alpha = paint_teeth()
    px, py = LAYOUT["teeth"]
    colour[py:py + TEETH, px:px + teeth.shape[1]], alpha[py:py + TEETH, px:px + teeth.shape[1]] = teeth, teeth_alpha
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = (paint_young_eye if young else paint_eye)(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in (YOUNG_FIN_PAINTERS if young else FIN_PAINTERS).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hanging in the water like a log: only the pectoral fins scull and the fins at the rear ripple.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("rear", 0.5, 0), ("tail", 1.2, 70)])
    idle.rotate("caudal_fin", lambda phase: (0, 4.0 * animkit.sine(phase, 1, 150), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 3.0 * animkit.sine(phase, 2, 0), 4.0 * animkit.sine(phase, 2, 70)))
    idle.rotate("anal_fin", lambda phase: (0, 3.0 * animkit.sine(phase, 2, 150), -4.0 * animkit.sine(phase, 2, 220)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 2, l + 80), s * (-3 + 10 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 3 * animkit.sine(phase, 1, l + 60)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one easy beat a second. The front half stays stiff, the tail does the work.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 5.0, 40), ("tail", 10.0, 95), ("caudal_fin", 12.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (14 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 6))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, s * 6, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 130)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 130)))
    clips["swim"] = swim

    # The burst: the armoured trunk bends little, the rear half whips, the paired fins lie on the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -3.5, 0), ("rear", 12.0, 40), ("tail", 18.0, 95), ("caudal_fin", 19.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (26, sign * 26, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 18, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.75, 1)).hold("dorsal_fin_2", "rotation", (-8, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.37 + 0.32 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Snapping at and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (15, 0, 0))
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
        skin = SplitLoft()
        print("head", skin.head_size, "trunk", skin.trunk_size, "eye", EYE_SIZE)
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
