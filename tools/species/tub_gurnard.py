"""Tub gurnard (Chelidonichthys lucerna): model, texture and animations.

    python tools/species/tub_gurnard.py            writes the three asset files
    python tools/species/tub_gurnard.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
tips of the tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the ground the
fish lies on, which its belly, its pelvics and the tips of its feelers touch. Proportions are measured on
photographs of living fish: head 28 % of the total length, middle of the eye at 15 %, first dorsal fin from 28 to
43 %, second from 46 to 74 %, tail stalk 4 % deep, tail fin from 80 %, spread pectorals 27 % long.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tub_gurnard"
WIDTH, HEIGHT = 512, 256
DENSITY = 76        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 115
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.20, 0.930, 0.000, 0.430),
    (1.50, 0.900, 0.000, 0.415),
    (1.90, 0.815, 0.000, 0.370),
    (2.25, 0.750, 0.012, 0.320),
    (2.60, 0.700, 0.050, 0.270),
    (3.25, 0.635, 0.155, 0.190),
    (3.95, 0.590, 0.285, 0.115),
    (4.50, 0.580, 0.360, 0.066),
    (4.80, 0.585, 0.355, 0.050),
])
JOINTS = (2.60, 3.95, 4.50)         # body | rear | tail | caudal fin
AXIS = 0.470                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.34, 0.015), (0.66, 0.095), (0.90, 0.270), (1.00, 0.48), (0.97, 0.70), (0.76, 0.90), (0.40, 0.990)]
TAIL_SHAPE = [(0.40, 0.035), (0.74, 0.130), (0.95, 0.300), (1.00, 0.50), (0.92, 0.70), (0.72, 0.870), (0.38, 0.970)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. It lies a little behind ring 1, because the snout ends in two
# blunt lobes. Point 2 is the bony brow, higher than the hollow between the eyes; point 3 is the ridge under the eye.
HEAD = [
    [(0.190, 0.000, 0.625), (0.120, 0.000, 0.585), (0.070, 0.000, 0.535), (0.040, 0.000, 0.485), (0.030, 0.000, 0.435),
     (0.045, 0.000, 0.395), (0.070, 0.000, 0.360), (0.130, 0.000, 0.365), (0.170, 0.000, 0.370)],
    [(0.215, 0.000, 0.640), (0.170, 0.080, 0.622), (0.085, 0.145, 0.570), (0.020, 0.150, 0.500), (0.000, 0.145, 0.430),
     (0.025, 0.165, 0.390), (0.060, 0.170, 0.345), (0.130, 0.085, 0.355), (0.180, 0.000, 0.365)],
    [(0.370, 0.000, 0.730), (0.370, 0.095, 0.730), (0.355, 0.195, 0.690), (0.330, 0.250, 0.560), (0.315, 0.265, 0.420),
     (0.300, 0.270, 0.340), (0.310, 0.250, 0.280), (0.330, 0.130, 0.300), (0.350, 0.000, 0.310)],
    [(0.600, 0.000, 0.825), (0.600, 0.105, 0.840), (0.590, 0.215, 0.825), (0.570, 0.300, 0.630), (0.560, 0.330, 0.440),
     (0.550, 0.340, 0.300), (0.560, 0.315, 0.220), (0.580, 0.170, 0.240), (0.600, 0.000, 0.250)],
    # behind the corner of the mouth, through the middle of the eye: the last points are the throat
    [(0.840, 0.000, 0.885), (0.840, 0.105, 0.910), (0.830, 0.215, 0.940), (0.820, 0.355, 0.670), (0.810, 0.390, 0.460),
     (0.790, 0.385, 0.270), (0.750, 0.320, 0.140), (0.680, 0.180, 0.090), (0.640, 0.000, 0.080)],
    [(1.080, 0.000, 0.930), (1.080, 0.120, 0.945), (1.070, 0.225, 0.935), (1.060, 0.390, 0.690), (1.050, 0.430, 0.470),
     (1.020, 0.415, 0.260), (0.960, 0.330, 0.100), (0.900, 0.180, 0.040), (0.860, 0.000, 0.030)],
    [(1.280, 0.000, 0.935), (1.280, 0.130, 0.930), (1.270, 0.255, 0.885), (1.260, 0.405, 0.690), (1.260, 0.450, 0.470),
     (1.230, 0.430, 0.250), (1.150, 0.340, 0.080), (1.080, 0.190, 0.016), (1.030, 0.000, 0.010)],
    # edge of the gill cover with its point
    [(1.500, 0.000, 0.903), (1.500, 0.135, 0.895), (1.480, 0.265, 0.845), (1.500, 0.405, 0.680), (1.580, 0.440, 0.490),
     (1.470, 0.430, 0.240), (1.360, 0.340, 0.070), (1.250, 0.190, 0.008), (1.180, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.0, 0.030, 0.045, 0.045, 0.030, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.004 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.08, 0.12, 0.17, 0.21, 0.22, 0.21, 0.17, 0.12, 0.08)
    return [
        *head,
        shoulder,
        section([1.84, 1.84, 1.84, 1.88, 1.96, 1.88, 1.78, 1.70, 1.66], BODY_SHAPE),
        section([2.22, 2.22, 2.22, 2.25, 2.28, 2.25, 2.20, 2.16, 2.14], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.25, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 11, 13, 14
EYE = dict(d=0.815, y=0.800, radius=0.128)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (378, 2), "jaw": (2, 124), "caudal": (2, 171), "dorsal_1": (118, 186), "dorsal_2": (198, 186),
          "anal": (198, 222), "pelvic": (338, 182), "eye": (330, 142), "feeler": (338, 232), "mouth": (338, 244), "gills": (348, 244)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 9
PECTORAL_RAYS = 13
# Angles of the first and last ray of the spread pectoral, forwards from straight out.
FAN = (28, -72)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(1.58, 2.40, SPINES)
    lengths = [0.52, 0.66, 0.66, 0.60, 0.51, 0.40, 0.29, 0.19, 0.11]
    angles = np.radians([20, 27, 33, 38, 43, 47, 51, 55, 60])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # Sixteen soft rays, laid back, the first ones the longest.
    bases = np.linspace(2.62, 4.06, 16)
    lengths = np.interp(np.linspace(0, 1, 16), [0, 0.12, 0.35, 0.8, 1], [0.27, 0.33, 0.33, 0.26, 0.22])
    angles = np.radians(np.linspace(38, 58, 16))
    dorsal_2 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    bases = np.linspace(2.72, 4.06, 15)
    drop = np.interp(bases, [2.72, 3.0, 3.6, 4.06], [0.055, 0.105, 0.17, 0.15])
    anal = [((b, float(bot(b))), (b + 0.17, float(bot(b)) - h)) for b, h in zip(bases, drop)]

    # Tail fin: its edge a little hollow.
    half = along_contour([(LENGTH - 0.115, 0.0), (LENGTH - 0.095, 0.14), (LENGTH - 0.045, 0.29), (LENGTH + 0.005, 0.425), (LENGTH - 0.10, 0.425), (LENGTH - 0.34, 0.365)], 8)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.52, AXIS + 0.098 * s), t) for s, t in zip(np.linspace(-1, 1, 15), tips)]

    # Paired fins lie in planes of their own: p runs outwards, q forwards.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], FAN))
    reach = np.interp(share, [0.0, 0.10, 0.25, 0.42, 0.60, 0.80, 1.0], [1.26, 1.40, 1.52, 1.54, 1.45, 1.20, 0.86])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.11, -0.11, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(0.60, 0.20), (0.80, 0.17), (0.93, 0.08), (0.95, -0.03), (0.86, -0.14), (0.66, -0.20)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.06, -0.06, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 4, 8], embed=0.06),
        "dorsal_2": Fin(dorsal_2, [0, 2, 8, 15], embed=0.06),
        "anal": Fin(anal[::-1], [0, 7, 14], embed=0.05, pad=0.012),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], embed=0.09),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 8, 10, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The spread pectoral is a shallow cone about its base: its first rays stand out level, the last ones rise.
# Its middle points straight out, so that the animations can fold it by scaling it along Z.
PECTORAL_ORIGIN = np.array([0.400, 0.290, z(1.670)])
RISE = (4, 20)  # degrees, of the first and the last ray
PELVIC_ORIGIN = np.array([0.230, 0.035, z(1.560)])
PELVIC_ALONG = unit([0.50, -0.012, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.95, 0.10, 0]), PELVIC_ALONG))

# The lower jaw. Ring 0 is again the profile on the plane of symmetry. Points: edge of the lip, its
# lower side, side of the chin, middle of the chin.
JAW = [
    [(0.095, 0.000, 0.350), (0.085, 0.000, 0.315), (0.110, 0.000, 0.285), (0.150, 0.000, 0.265)],
    [(0.105, 0.150, 0.340), (0.095, 0.155, 0.295), (0.140, 0.110, 0.250), (0.170, 0.000, 0.230)],
    [(0.330, 0.240, 0.285), (0.330, 0.243, 0.225), (0.350, 0.170, 0.165), (0.370, 0.000, 0.145)],
    [(0.740, 0.340, 0.190), (0.750, 0.335, 0.150), (0.730, 0.195, 0.090), (0.700, 0.000, 0.074)],
]
JAW_PIVOT = np.array([0.0, 0.180, z(0.680)])

# The three free rays of each pectoral, with which the fish walks and tastes: foot, knee, tip as (d, x, y).
FEELERS = [
    [(1.330, 0.270, 0.105), (1.130, 0.500, 0.190), (0.800, 0.560, 0.010)],
    [(1.410, 0.300, 0.115), (1.260, 0.590, 0.205), (1.020, 0.800, 0.010)],
    [(1.490, 0.330, 0.130), (1.430, 0.630, 0.200), (1.300, 0.940, 0.010)],
]
FEELER_ORIGIN = np.array([0.300, 0.115, z(1.410)])
FEELER_WIDTH = 0.034  # of half a ray
FEELER_SPAN = 0.90    # length of the strip of texture all of them share


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.47, 0))
    body = model.bone("body", "root", (0, 0.45, z(1.70)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.58), z(1.58)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.62), z(2.62)))
    model.bone("anal_fin", "rear", (0, bot(2.72), z(2.72)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN), ("feelers", FEELER_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:
            continue                    # the palate, below
        if i == GILL_RING:              # the edge of the gill cover
            if 1 < k < 7:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    def across(mesh, a, b, outward):
        """A plain face of the inside of the mouth from side to side."""
        left = np.array([-1, 1, 1])
        corners = [a, b, b * left, a * left] if abs(a[0]) > 1e-6 else [a, b, b * left]
        mesh.add(corners, patch("mouth", len(corners)), outward=outward, island="mouth")
    edge = [ring[LIP] for ring in loft.rings[:MOUTH_RINGS + 1]]
    for a, b in zip(edge, edge[1:]):
        across(body, a, b, (0, -1, 0))
    across(body, edge[-1], loft.rings[MOUTH_RINGS][LIP + 1], (0, 0, -1))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=0)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        inside = (0, float(np.mean([ring[0][2] for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
        jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in zip(chin.rings, chin.rings[1:]):
        across(jaw, a[0], b[0], (0, 1, 0))

    # Eyes: an eight-sided dome under the brow, looking sideways and a little up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (5, 2), (5, 3), (3, 3))])
    normal = normal if normal[0] > 0 else -normal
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.004) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.056) for a in angles]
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
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        left = side == "left"
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.1, 1, 0),
                               mirror=left, mirrored=left)
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], left)
        add_feelers(model.mesh(f"feelers_{side}"), left)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.075)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw", "feelers_left", "feelers_right"), tolerance=0.0095)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_pectoral(mesh, fin, left):
    """The wing: every ray keeps its direction seen from above and rises the more, the further back it points."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        away = np.hypot(pq[0], pq[1] - fin.rays[ray, 0][1]) * (1 if pq[0] > 0 else -1)
        rise = np.radians(np.interp(ray, [0, len(fin.rays) - 1], RISE))
        return PECTORAL_ORIGIN + np.array([pq[0] * np.cos(rise), away * np.sin(rise), -pq[1] * np.cos(rise)])

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=(0, 1, 0), island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


def add_feelers(mesh, left):
    """Each free ray is a ridge of two strips with one joint, so that it has a body from every side."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    u, v = np.array(LAYOUT["feeler"], float) + 1
    for number, places in enumerate(FEELERS):
        line = [np.array([x, y, z(d)]) for d, x, y in places]
        way = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(line, line[1:])])])
        across = unit(np.cross(line[2] - line[0], (0, 1, 0)))
        across = across if across[2] < 0 else -across
        widths = FEELER_WIDTH * np.array([1.15, 1.0, 0.55])
        for i in range(2):
            for turn in (1, -1):
                corners = []
                for j, out in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1)):
                    point = line[j] + (across * turn * widths[j] - (0, 1.3 * widths[j] if j < 2 else 0.009, 0)) * out
                    corners.append((point, (way[j], out)))
                mesh.add([p * flip for p, _ in corners], [(u + a * DENSITY, v + b * 5) for _, (a, b) in corners],
                         outward=np.array([across[0] * turn, 0.8, across[2] * turn]) * flip, island="feeler", attrs=[a for _, a in corners],
                         mirrored=left or number != 2 or turn < 0)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.12, 0.30, 0.46, 0.58, 0.66, 0.74, 0.84, 1.00],
                 [(176, 106, 82), (194, 120, 92), (212, 136, 104), (224, 148, 112), (236, 166, 126), (244, 190, 150), (250, 222, 194), (252, 236, 216), (250, 238, 224)])
BLOTCH = (196, 74, 38)
SPECK = (116, 46, 34)
SHEEN = (244, 188, 156)
SCALE = (4.0, 4.0)  # texels: the scales of this fish are small


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    bd, bs, bt = block(d), block(arc), block(t)

    # Ground: red-brown above, rosy on the flank, creamy white below a fairly clear border.
    wave = 0.07 * (noise(d * 3.0, 0 * d, 1) - 0.5) + 0.04 * (noise(d * 9, t * 9, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.3, 0.6, t), 0, 1), *BACK_TO_BELLY)

    # Red-orange blotches along the flank, in a loose row over and under the lateral line, and saddles on the back.
    row = np.cos(2 * np.pi * (bd + 0.25 * noise(bd * 1.6, bs * 1.5, 3)) / 0.56)
    blotch = step(0.16, 0.46, 0.42 * row + 1.7 * (noise(bd * 4.2, bs * 5.2, 4) - 0.47)) * step(0.64, 0.54, bt) * step(1.35, 1.60, d)
    colour = mix(colour, BLOTCH, 0.64 * blotch)
    fine = step(0.62, 0.70, noise(bd * 15, bs * 15, 5)) * step(0.60, 0.48, bt)
    colour = mix(colour, SPECK, 0.42 * fine * (0.4 + 0.6 * blotch))
    colour = mix(colour, SHEEN, 0.34 * step(0.64, 0.72, noise(bd * 11 + 4, bs * 13, 6)) * step(0.66, 0.56, bt) * (1 - blotch))

    # Small scales.
    line_no = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (line_no % 2)
    rim = step(0.45, 0.75, np.hypot(along - np.floor(along) - 0.25, (ys / SCALE[1] - line_no - 0.5) * 0.9))
    colour *= (1 + step(0.72, 0.60, t) * (0.03 - 0.085 * rim))[..., None]

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.8, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.92, 0.97, 1.00, 1.03, 1.05, 1.06, 1.05, 1.02, 1.0])[..., None]

    # The lateral line: a thin dark thread with pale scales on it.
    line_at = np.interp(d, [1.5, 2.1, 2.6, 3.4, 4.5], [0.300, 0.325, 0.345, 0.385, 0.470]) * girth
    thread = (np.abs(arc - line_at) < 0.016) * (d > 1.58) * (d < 4.5)
    colour = mix(colour, (128, 54, 40), 0.55 * thread)
    colour = mix(colour, SHEEN, 0.45 * (np.abs(arc - line_at - 0.024) < 0.010) * (d > 1.58) * (d < 4.5) * (xs % 4 < 2))
    # The dorsal fins stand in a groove between two rows of bony, spiny scales.
    groove = (d > 1.55) * (d < 4.10)
    colour = mix(colour, (122, 48, 36), 0.55 * (arc < 0.040) * groove)
    colour = mix(colour, np.where((xs % 6 < 3)[..., None], (248, 196, 162), (150, 62, 42)), 0.62 * (arc >= 0.040) * (arc < 0.078) * groove)

    colour = mix(colour, (206, 72, 38), 0.80 * step(4.30, 4.62, d + 0.10 * (noise(d * 9, t * 12, 8) - 0.5)))
    # Shadow under the gill cover, and the fleshy base of the pectoral.
    colour = mix(colour, (246, 184, 140), 0.65 * step(1.0, 0.6, np.hypot((d - 1.70) / 0.17, (y - 0.29) / 0.13)))
    colour *= (1 - 0.36 * step(0.28, 0.02, ring - (GILL_RING + 1)) * step(1.9, 2.8, k) * step(7.0, 6.2, k) * (ring > GILL_RING))[..., None]

    head = paint_head(mask, x, y, d, k, ring, block)
    return mix(colour, head, (ring <= GILL_RING) * (1 - step(1.15, 1.40, d + 0.16 * (noise(d * 6, x * 6, 9) - 0.5)) * step(2.9, 2.2, k)))


def paint_head(mask, x, y, d, k, ring, block):
    """Red-brown armour, darker behind and under the eye, with a pale border along the mouth and the throat."""
    bd, by, bx = block(d), block(y), block(x)
    crown = np.interp(d, [0.05, 0.37, 0.60, 0.84, 1.08, 1.50], [0.57, 0.73, 0.83, 0.92, 0.93, 0.90])
    floor = np.interp(d, [0.05, 0.31, 0.56, 0.78, 1.10, 1.45], [0.34, 0.28, 0.22, 0.10, 0.02, 0.00])
    fall = np.clip((crown - y) / (crown - floor), 0, 1)
    head = ramp(fall + 0.07 * (noise(d * 5, y * 5, 11) - 0.5), [0.0, 0.18, 0.42, 0.60, 0.72, 0.84, 1.0],
                [(172, 94, 70), (190, 106, 76), (208, 118, 80), (218, 122, 78), (236, 142, 90), (252, 186, 132), (252, 224, 194)])
    at = bd + 0.5 * bx
    head = mix(head, (222, 142, 104), 0.45 * step(0.50, 0.66, noise(at * 5, by * 5, 12)) * step(0.85, 0.7, fall))
    head = mix(head, (142, 52, 32), 0.45 * step(0.52, 0.66, noise(at * 5.5 + 7, by * 6 + 3, 13)) * step(0.84, 0.72, fall))
    # the armour is rough: fine grains in rays
    head *= (1 + 0.07 * (noise(at * 24, by * 24, 14) - 0.5) * 2 * step(0.95, 0.8, fall))[..., None]

    side = step(1.9, 2.4, k)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    # dark band down the cheek below the eye, and one over the nape
    head = mix(head, (140, 54, 34), 0.46 * step(1.0, 0.45, np.hypot((bd - 0.95) / 0.20, (by - 0.47) / 0.20)) * side)
    head = mix(head, (128, 50, 34), 0.55 * step(0.085, 0.045, np.abs(bd - 1.13 - 0.25 * bx + 0.06 * (noise(bx * 9, by * 7, 15) - 0.5))) * step(2.7, 2.2, k))
    head *= (1 - 0.16 * step(1.0, 0.2, np.hypot((d - 0.80) / 0.26, x / 0.13)) * (k < 1.6))[..., None]
    # the ridge under the eye, and the edge of the preopercle with its short spine
    head = mix(head, (240, 164, 122), 0.42 * line(d, y, [(0.30, 0.50), (0.60, 0.585), (0.84, 0.640), (1.18, 0.655)], 0.010, 0.022) * side)
    head *= (1 - 0.20 * line(d, y, [(0.35, 0.455), (0.62, 0.540), (0.84, 0.592), (1.15, 0.605)], 0.010, 0.04) * side)[..., None]
    pre = [(1.16, 0.640), (1.205, 0.50), (1.195, 0.35), (1.10, 0.215), (0.95, 0.165)]
    head *= (1 - 0.42 * line(d - 0.026, y, pre, 0.010, 0.022) * side)[..., None]
    head = mix(head, (250, 194, 152), 0.55 * line(d + 0.008, y, pre, 0.007, 0.014) * side)
    # gill cover: a ridge that runs out into its spine, fine rays and a pale rim
    fan = np.arctan2(y - 0.56, d - 1.22) / np.pi
    plate = (d > 1.23) * side * step(0.93, 0.80, fall)
    head *= (1 - 0.13 * plate * (noise(fan * 26, 0 * d, 16) > 0.55))[..., None]
    head = mix(head, (244, 172, 128), 0.50 * plate * line(d, y, [(1.26, 0.575), (1.42, 0.545), (1.60, 0.495)], 0.010, 0.016))
    head = mix(head, (250, 200, 164), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.07, ring) * step(2.6, 3.0, k) * step(7.0, 6.4, k) * (ring <= GILL_RING))

    # eye socket, nostril, pale tip of the snout
    head = mix(head, (110, 42, 30), 0.60 * step(1.42, 1.18, block(socket)) * (k > 1.7))
    head = mix(head, (70, 26, 22), 0.85 * step(0.034, 0.022, np.hypot(d - 0.360, y - 0.640)) * (k > 1.2))
    head = mix(head, (232, 158, 120), 0.45 * step(0.13, 0.05, d) * step(0.36, 0.42, y))
    # upper lip: a dark line over a pale rim
    jaw = step(MOUTH_RINGS, MOUTH_RINGS - 0.7, ring)
    head = mix(head, (142, 56, 38), 0.55 * jaw * step(0.26, 0.10, np.abs(k - 5.05)))
    return mix(head, (250, 206, 168), 0.65 * jaw * step(5.25, 5.5, k))


def paint_jaw(attrs):
    """Orange lip, pale chin."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [0.0, 0.25, 0.8, 1.2, 1.8, 3.0], [(150, 62, 42), (226, 122, 78), (240, 152, 104), (246, 184, 140), (252, 220, 190), (252, 234, 214)])
    return mix(colour, (214, 104, 62), 0.35 * step(0.52, 0.64, noise(d * 9, k * 2.2, 21)) * step(1.7, 1.2, k))


def paint_eye(attrs):
    """Copper iris with a thin golden ring round a pupil that shimmers blue-green, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 128, 78), (182, 92, 56), (132, 60, 42)])
    colour = mix(colour, (104, 46, 34), 0.45 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.55) * (radius > 0.72))
    colour = np.where((radius < 0.66)[..., None], (250, 206, 96), colour)
    colour = np.where((radius < 0.55)[..., None], (12, 16, 26), colour)
    colour = mix(colour, (24, 96, 120), 0.70 * (radius < 0.44) * step(0.05, -0.30, b))
    colour = np.where((radius > 0.96)[..., None], (94, 38, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (246, 246, 240), colour)
    return colour, radius <= 1.12


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0085):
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


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_spines(m, p, q, fin):
    """First dorsal fin: orange spines, each with a red streak on the rosy membrane behind it."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(212, 116, 82), (236, 164, 130), (248, 200, 170)])
    reach = 0.30 + 0.26 * noise(m.position * 7, m.along * 5, 31)
    colour = mix(colour, (208, 78, 40), 0.74 * step(reach, reach - 0.05, m.across) * step(0.10, 0.2, m.along))
    colour = mix(colour, (208, 78, 40), 0.55 * step(0.60, 0.68, noise(p * 9, q * 6, 32)))
    spine = (m.ray < np.interp(m.along, [0, 1], [0.020, 0.010])) & (m.along <= 1.0)
    colour = np.where(spine[..., None], (232, 108, 62), colour)
    colour = mix(colour, (206, 64, 32), 0.55 * (m.position < 0.13))
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.98, 0.90, 0.80, 0.90])
    return colour, (m.inside & (m.along <= limit)) | spine


def paint_soft_dorsal(m, p, q, fin):
    """Second dorsal fin: pale, with a red band along the middle and one at the edge."""
    colour = ramp(m.along, [0.0, 0.25, 1.0], [(196, 96, 66), (236, 176, 146), (246, 206, 178)])
    band = np.maximum(step(0.17, 0.11, np.abs(m.along - 0.42)), step(0.80, 0.86, m.along))
    colour = mix(colour, (200, 72, 40), 0.72 * band)
    colour = rays_of(m, colour, (250, 214, 184), 0.55, 2.0, 0.010)
    return colour, rounded(m, 0.14)


def paint_anal(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(248, 216, 188), (250, 228, 208), (252, 240, 226)])
    return rays_of(m, colour, (232, 176, 142), 0.60, 2.0), rounded(m, 0.10)


def paint_caudal(m, p, q, fin):
    """Bright red-orange, darker towards the middle, with a thin pale edge above, below and behind."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(208, 76, 42), (222, 84, 44), (206, 60, 34), (190, 52, 34)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 5, 31) - 0.5) * 2)[..., None]
    colour = rays_of(m, colour, (246, 140, 92), 0.50)
    rim = np.maximum(step(0.955, 0.975, m.along), step(0.045, 0.025, np.minimum(m.position, 1 - m.position)) * step(0.15, 0.4, m.along))
    return mix(colour, (252, 214, 190), 0.70 * rim), rounded(m)


def paint_pectoral(m, p, q, fin):
    """The wing: olive green with wavy rows of turquoise, a broad brilliant blue margin, and towards its
    hind edge a patch of dark blue with pale blue spots."""
    colour = ramp(m.along, [0.0, 0.12, 0.35, 0.65, 0.88, 1.0], [(236, 164, 118), (150, 124, 74), (96, 106, 60), (92, 124, 78), (92, 156, 112), (70, 170, 170)])
    wave = m.along * 7.5 + 1.1 * (noise(m.position * 11, m.along * 2.2, 41) - 0.5) + 0.10 * np.sin(2 * np.pi * m.position * 12)
    ripple, broken = np.sin(2 * np.pi * wave), step(0.34, 0.44, noise(m.position * 15, np.floor(wave - 0.1) * 3.7, 43))
    colour = mix(colour, (74, 190, 188), 0.62 * step(0.25, 0.45, ripple) * broken * step(0.30, 0.50, m.along))
    colour = mix(colour, (70, 70, 44), 0.34 * step(-0.35, -0.6, ripple) * step(0.12, 0.25, m.along))
    colour = rays_of(m, colour, (186, 196, 128), 0.42, 0.5, 0.0085)

    patch = np.hypot((m.position - 0.77) / 0.19, (m.along - 0.44) / 0.25) + 0.30 * (noise(p * 7, q * 7, 42) - 0.5)
    colour = mix(colour, (20, 26, 92), 0.94 * (patch < 1.0))
    # spots in rows along the rays, out of step from one ray to the next
    lane = m.position * 18
    number = np.floor(lane)
    at = m.along * 9 + 0.5 * (number % 2)
    size = 0.24 + 0.14 * paintkit.cell_random(number, np.floor(at), 44)
    spot = np.hypot((lane - number - 0.5) * 1.05, (at - np.floor(at) - 0.5) * 0.85) < size
    colour = mix(colour, (142, 208, 255), 0.95 * spot * (patch < 0.90))

    edge = 0.865 + 0.05 * (noise(m.position * 16, 0 * p, 45) - 0.5)
    colour = np.where((m.along > edge)[..., None], (38, 136, 250), colour)
    colour = np.where((m.along > 0.955)[..., None], (74, 176, 255), colour)
    colour = mix(colour, (74, 158, 236), 0.80 * step(0.035, 0.020, m.position) * step(0.25, 0.4, m.along))
    return colour, rounded(m, 0.035)


def paint_pelvic(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 200, 164), (250, 220, 188), (252, 236, 214)])
    return rays_of(m, colour, (234, 160, 118), 0.55), rounded(m, 0.06)


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_soft_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint_feeler(attrs):
    """Rosy, with faint joints, pale at the tip."""
    a = attrs[..., 0] / FEELER_SPAN
    colour = ramp(a, [0.0, 0.3, 0.8, 1.0], [(238, 146, 104), (236, 150, 112), (246, 186, 152), (252, 214, 188)])
    colour = mix(colour, (188, 82, 54), 0.45 * (np.sin(2 * np.pi * a * 7) > 0.55))
    return colour * (1 - 0.14 * step(0.4, 1.0, attrs[..., 1]))[..., None]


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("feeler", lambda mask, attrs: paint_feeler(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 128, 110)), ("gills", (122, 48, 38))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, close, lift, sway=lambda phase: 0.0):
    """Lays the wings back along the flanks: narrowed to a strip, turned on edge and swung backwards."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "scale", (0.92, 0.2, close))
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign: (-lift, s * (92 + sway(phase)), 0))


def animations():
    clips = {}

    # Resting on the bottom with spread wings: it breathes, tilts the wings a little, and its feelers take small steps in turn.
    idle = animkit.Clip(4.0, 40)
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    for side, sign, late in (("right", 1, 0.0), ("left", -1, 0.5)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=late: (2.5 * animkit.sine(phase, 1, 90), s * 3 * animkit.sine(phase, 1, 30), s * (2 + 2.5 * animkit.sine(phase, 1))))

        def walk(phase, l=late):
            """One step: lifted and swung forwards, then set down and slowly drawn back."""
            at = (phase + l) % 1.0
            swing = np.interp(at, [0.0, 0.12, 0.24, 1.0], [-1.0, 0.0, 1.0, -1.0])
            return swing, np.interp(at, [0.0, 0.12, 0.24, 1.0], [0.0, 1.0, 0.0, 0.0])
        idle.rotate(f"feelers_{side}", lambda phase, s=sign, w=walk: (0, s * -9 * w(phase)[0], s * 11 * w(phase)[1]))
    clips["idle"] = idle

    # Swimming low over the ground with folded wings, two beats a second, the feelers drawn in.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 8.0, 55), ("tail", 11.0, 110), ("caudal_fin", 13.0, 165)])
    fold(swim, 0.17, 78, lambda phase: 2 * animkit.sine(phase, 1, 40))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"feelers_{side}", "rotation", (0, sign * 164, 0))
        swim.hold(f"feelers_{side}", "scale", (0.35, 0.6, 0.75))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 20, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    swim.hold("root", "position", (0, 0.25, 0))
    clips["swim"] = swim

    # A sudden burst: six hard beats a second, everything folded.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 13.0, 55), ("tail", 17.0, 110), ("caudal_fin", 19.0, 165)])
    fold(dart, 0.13, 82)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"feelers_{side}", "rotation", (0, sign * 168, 0))
        dart.hold(f"feelers_{side}", "scale", (0.25, 0.6, 0.75))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "scale", (0.7, 1, 1))
    dart.hold("dorsal_fin_1", "scale", (1, 0.30, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    dart.hold("root", "position", (0, 0.25, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.02 + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold(flop, 0.17, 82)
    flop.rotate("pectoral_right", lambda phase: (-70, 80 - 30 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_right", "scale", (0.95, 0.7, 0.45))
    for side, sign in (("right", 1), ("left", -1)):
        flop.hold(f"feelers_{side}", "rotation", (0, sign * 160, 0))
        flop.hold(f"feelers_{side}", "scale", (0.4, 0.8, 0.75))
        flop.hold(f"pelvic_{side}", "rotation", (0, sign * 24, 0))
        flop.hold(f"pelvic_{side}", "scale", (0.45, 1, 1))
    clips["flop"] = flop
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
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
