"""Shorthorn sculpin (Myoxocephalus scorpius): model, two textures and animations.

    python tools/species/shorthorn_sculpin.py            writes the four asset files
    python tools/species/shorthorn_sculpin.py --layout   writes textures that show the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the upper
lip to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the
ground the fish lies on. Proportions are measured on photographs of a male and of a dark fish from the
side and of one fish from above: head 36 % of the total length, greatest depth 21 to 22 %, width at the gill covers
24 % in a living fish, tail stalk 6 %, first dorsal fin from 32 to 53 %, second from 55 to 76 %, tail fin 16 %.

One model carries two textures: females and young are mottled brown with dark saddles and a cream belly,
males are blackish with a red belly and round white spots that run up the flank.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "shorthorn_sculpin"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 92        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 130
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.00, 0.815, 0.030, 0.470),
    (1.28, 0.880, 0.028, 0.460),
    (1.48, 0.900, 0.028, 0.440),
    (1.75, 0.880, 0.032, 0.395),
    (2.15, 0.795, 0.060, 0.310),
    (2.55, 0.690, 0.135, 0.235),
    (2.90, 0.600, 0.210, 0.168),
    (3.10, 0.555, 0.255, 0.132),
    (3.36, 0.530, 0.290, 0.095),
    (3.60, 0.530, 0.290, 0.070),
])
JOINTS = (2.18, 3.02, 3.36)         # body | rear | tail | caudal fin
AXIS = 0.410                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Widest low down, flat below:
# the fish lies on its belly.
BODY_SHAPE = [(0.32, 0.030), (0.62, 0.130), (0.85, 0.300), (0.985, 0.52), (0.98, 0.74), (0.80, 0.915), (0.44, 0.990)]
TAIL_SHAPE = [(0.40, 0.045), (0.73, 0.150), (0.92, 0.300), (1.00, 0.49), (0.95, 0.67), (0.77, 0.835), (0.45, 0.950)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry. On rings 0 to 3 the upper jaw has a crease (4), a
# rolled lip (5) and the lip's lower edge (6); the palate behind it is vaulted. Point 2 is the rim over the
# eye, higher than the hollow between the eyes; point 3 is the bony ridge that runs from under the eye to the
# spine of the cheek.
HEAD = [
    [(0.215, 0.000, 0.575), (0.155, 0.000, 0.548), (0.110, 0.000, 0.510), (0.080, 0.000, 0.472), (0.080, 0.000, 0.432),
     (0.000, 0.000, 0.398), (0.022, 0.000, 0.318), (0.090, 0.000, 0.330), (0.140, 0.000, 0.340)],
    [(0.255, 0.000, 0.615), (0.245, 0.095, 0.605), (0.210, 0.170, 0.555), (0.170, 0.225, 0.495), (0.160, 0.245, 0.425),
     (0.082, 0.275, 0.384), (0.100, 0.262, 0.300), (0.150, 0.130, 0.322), (0.180, 0.000, 0.335)],
    [(0.370, 0.000, 0.665), (0.365, 0.100, 0.668), (0.350, 0.190, 0.640), (0.330, 0.290, 0.500), (0.320, 0.335, 0.385),
     (0.262, 0.374, 0.332), (0.280, 0.356, 0.244), (0.310, 0.170, 0.280), (0.330, 0.000, 0.290)],
    [(0.480, 0.000, 0.705), (0.475, 0.110, 0.725), (0.465, 0.215, 0.765), (0.450, 0.350, 0.490), (0.440, 0.400, 0.330),
     (0.410, 0.428, 0.262), (0.425, 0.405, 0.172), (0.440, 0.200, 0.220), (0.450, 0.000, 0.235)],
    # behind the corner of the mouth, through the middle of the eye: the last points are the throat
    [(0.625, 0.000, 0.738), (0.625, 0.120, 0.772), (0.615, 0.232, 0.845), (0.600, 0.388, 0.505), (0.590, 0.425, 0.350),
     (0.560, 0.432, 0.195), (0.510, 0.370, 0.100), (0.475, 0.210, 0.056), (0.455, 0.000, 0.050)],
    [(0.790, 0.000, 0.768), (0.790, 0.128, 0.792), (0.780, 0.235, 0.820), (0.765, 0.425, 0.515), (0.755, 0.455, 0.360),
     (0.720, 0.455, 0.190), (0.650, 0.390, 0.080), (0.590, 0.220, 0.044), (0.560, 0.000, 0.040)],
    # edge of the preopercle, then the crease behind it
    [(0.970, 0.000, 0.802), (0.970, 0.135, 0.812), (0.960, 0.250, 0.785), (0.965, 0.460, 0.535), (0.975, 0.492, 0.385),
     (0.930, 0.486, 0.200), (0.820, 0.410, 0.072), (0.720, 0.240, 0.038), (0.670, 0.000, 0.034)],
    [(0.995, 0.000, 0.808), (0.995, 0.138, 0.816), (0.985, 0.254, 0.785), (0.995, 0.420, 0.545), (1.005, 0.452, 0.385),
     (0.958, 0.448, 0.202), (0.845, 0.385, 0.074), (0.742, 0.232, 0.038), (0.690, 0.000, 0.033)],
    # the gill cover: its bulge, then its edge with the blunt point
    [(1.125, 0.000, 0.840), (1.125, 0.145, 0.836), (1.115, 0.275, 0.780), (1.115, 0.418, 0.600), (1.150, 0.480, 0.430),
     (1.095, 0.482, 0.225), (0.940, 0.408, 0.068), (0.805, 0.238, 0.034), (0.750, 0.000, 0.031)],
    [(1.265, 0.000, 0.876), (1.265, 0.150, 0.860), (1.255, 0.290, 0.785), (1.270, 0.405, 0.640), (1.430, 0.450, 0.480),
     (1.290, 0.470, 0.240), (1.070, 0.405, 0.064), (0.900, 0.236, 0.032), (0.840, 0.000, 0.030)],
]
STEP = (0.0, 0.0, 0.0, 0.032, 0.045, 0.045, 0.034, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.06, 0.09, 0.13, 0.16, 0.17, 0.16, 0.13, 0.09, 0.06)
    return [
        *head,
        shoulder,
        section([1.48, 1.48, 1.49, 1.56, 1.72, 1.60, 1.42, 1.28, 1.22], BODY_SHAPE),
        section([1.84, 1.84, 1.84, 1.88, 1.95, 1.90, 1.80, 1.72, 1.70], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.58, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 9, 13, 15, 16
EYE = dict(d=0.605, y=0.690, radius=0.132)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (400, 2), "caudal": (342, 150), "dorsal_1": (2, 164), "dorsal_2": (106, 164),
          "anal": (224, 164), "pelvic": (224, 220), "jaw": (425, 137), "eye": (354, 98), "mouth": (331, 136), "gills": (341, 136), "spike": (342, 116), "maxilla": (360, 4)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit
SPIKE = (8, 16)  # width and length of the texture of a spine of the head


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 10
PECTORAL_RAYS = 17


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Ten slender spines whose tips describe an arch.
    bases = np.linspace(1.30, 2.12, SPINES)
    lengths = [0.31, 0.385, 0.425, 0.435, 0.425, 0.400, 0.360, 0.305, 0.235, 0.150]
    angles = np.radians([-2, 6, 13, 19, 25, 31, 37, 43, 50, 58])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # Sixteen soft rays, as high as the first fin, in a long rounded lobe.
    tips = along_contour([(2.265, 0.990), (2.360, 1.090), (2.490, 1.140), (2.650, 1.135), (2.830, 1.075), (3.010, 0.970), (3.150, 0.845), (3.215, 0.725), (3.200, 0.625)], 16)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.200, 3.050, 16), tips)]
    # Thirteen soft rays, laid back along the ground.
    tips = along_contour([(2.420, 0.012), (2.600, 0.008), (2.800, 0.008), (2.980, 0.020), (3.130, 0.055), (3.220, 0.120), (3.225, 0.190)], 13)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(2.300, 3.010, 13), tips)]

    # Tail fin: short, its edge rounded.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.008, 0.10), (LENGTH - 0.034, 0.19), (LENGTH - 0.080, 0.27), (LENGTH - 0.150, 0.325), (LENGTH - 0.250, 0.335), (LENGTH - 0.350, 0.300)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.38, AXIS + 0.112 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `add_pectoral` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [58, -78]))
    reach = np.interp(share, [0.0, 0.12, 0.28, 0.45, 0.62, 0.80, 1.0], [0.68, 0.82, 0.93, 0.95, 0.90, 0.76, 0.52])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.22, -0.22, PECTORAL_RAYS), turn, reach)]
    pelvic = [((0.0, q), tip) for q, tip in zip((0.045, 0.015, -0.015, -0.045), ((0.46, 0.085), (0.56, 0.040), (0.55, -0.025), (0.43, -0.075)))]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 5, 7, 9], embed=0.06),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 9, 12, 15], embed=0.06),
        "anal": Fin(anal[::-1], [0, 2, 6, 12], embed=0.06, pad=0.018),
        "caudal": Fin(caudal, [0, 2, 5, 7, 10, 12], embed=0.07),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 11, 14, 16], embed=0.05),
        "pelvic": Fin(pelvic, [0, 1, 3], embed=0.05, pad=0.018),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral: its base runs down behind the gill cover, its middle ray points `ALONG`, and the
# upper rays lie towards `ACROSS`. Rays that would reach below the ground are laid flat on it.
PECTORAL_ORIGIN = np.array([0.385, 0.295, z(1.400)])
PECTORAL_BASE = unit([-0.06, 1.0, 0.30])
PECTORAL_ALONG = unit([0.84, -0.06, 0.52])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.16, 0.42, 0.88]), PECTORAL_ALONG))
GROUND = 0.010
# The pelvics are splayed on the ground under the belly.
PELVIC_ORIGIN = np.array([0.200, 0.045, z(1.330)])
PELVIC_ALONG = unit([0.52, -0.050, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.95, 0.16, 0]), PELVIC_ALONG))

# The lower jaw: a trough, a little shorter than the upper jaw. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.170, 0.000, 0.255), (0.085, 0.000, 0.330), (0.022, 0.000, 0.275), (0.045, 0.000, 0.215), (0.080, 0.000, 0.172), (0.130, 0.000, 0.138)],
    [(0.210, 0.000, 0.235), (0.150, 0.222, 0.312), (0.095, 0.258, 0.250), (0.120, 0.236, 0.186), (0.165, 0.165, 0.132), (0.205, 0.000, 0.098)],
    [(0.330, 0.000, 0.190), (0.300, 0.322, 0.256), (0.262, 0.350, 0.190), (0.285, 0.324, 0.126), (0.325, 0.220, 0.074), (0.350, 0.000, 0.056)],
    [(0.560, 0.000, 0.130), (0.480, 0.380, 0.178), (0.450, 0.400, 0.130), (0.480, 0.372, 0.080), (0.530, 0.240, 0.040), (0.560, 0.000, 0.032)],
]
# The broad hind end of the maxilla: d, y and how far it stands out.
MAXILLA = [(0.395, 0.312, 0.018), (0.545, 0.280, 0.046), (0.570, 0.150, 0.052), (0.440, 0.166, 0.028)]
JAW_PIVOT = np.array([0.0, 0.180, z(0.560)])


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 12), range(0, 7), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def add_spike(mesh, foot_a, foot_b, *tip):
    """A stiff spine of the head, or with two points for its tip a blunt knob: one face on each side of the fish, seen from both of its sides."""
    u, v = LAYOUT["spike"]
    tops = [(u + SPIKE[0] / 2, v + 1)] if len(tip) == 1 else [(u + SPIKE[0] - 2, v + 1), (u + 2, v + 1)]
    for side in (1, -1):
        points = [np.asarray(p, float) * (side, 1, 1) for p in (foot_a, foot_b, *tip)]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        mesh.add(points, [(u + 0.5, v + SPIKE[1] - 0.5), (u + SPIKE[0] - 0.5, v + SPIKE[1] - 0.5), *tops],
                 outward=normal if normal[1] > 0 else -normal, island="spike", mirrored=True)  # lit from above, as the skin around it


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.44, 0))
    body = model.bone("body", "root", (0, 0.44, z(1.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.30), z(1.30)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.20), z(2.20)))
    model.bone("anal_fin", "rear", (0, bot(2.30), z(2.30)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    # Unrolled, the tip of the snout folds over itself; pull its corners apart.
    loft.flat[0][0] += (-2.0, -16.5)
    loft.flat[0][1] += (0.0, -11.0)
    loft.flat[0][2] += (0.0, -4.5)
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
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 1:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # The maxilla: its broad end stands out from the cheek over the corner of the mouth.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(d, y, out):
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([d - MAXILLA[0][0], MAXILLA[1][1] - y]) * DENSITY, (d, y)
    plate = [plate_point(*corner) for corner in MAXILLA]
    sunk = [(q - (0.07, 0, 0), uv, a) for q, uv, a in plate]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in ((plate, (1, 0, 0)), ([plate[1], plate[2], sunk[2], sunk[1]], (0.2, 0.2, 1)), ([plate[0], plate[1], sunk[1], sunk[0]], (0.2, 1, 0)), ([plate[3], plate[0], sunk[0], sunk[3]], (0.2, 0, -1))):
            body.add([q * flip for q, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla",
                     attrs=[a for _, _, a in corners], mirrored=side < 0 or corners is not plate)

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
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    # Unrolled, the narrow tip folds over itself; pull its corners apart.
    chin.flat[0][4] += (0.0, 5.5)
    chin.flat[0][5] += (-1.0, 18.5)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: an eight-sided dome under the rim of the brow, looking sideways and up.
    corners = [loft.rings[a][b] for a, b in ((3, 2), (5, 2), (5, 3), (3, 3))]
    centre, normal, _, _ = frame_of(corners)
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
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.062) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Spines and knobs of the head. `at` is a place on the side of the fish, sunk a little into the skin.
    at = lambda d, y, sink=0.012: np.array([wall(loft, d, y) - sink, y, z(d)])
    p = lambda d, x, y: np.array([x, y, z(d)])
    add_spike(body, at(0.930, 0.500), at(0.955, 0.420), at(0.940, 0.460) + (0.075, 0.030, 0.180))   # the upper spine of the preopercle, short in this species
    add_spike(body, at(0.950, 0.330), at(0.930, 0.260), at(0.940, 0.290) + (0.060, -0.040, 0.100))  # the second, under it
    add_spike(body, at(1.230, 0.600), at(1.260, 0.530), at(1.250, 0.570) + (0.070, 0.020, 0.190))   # the end of the opercle
    add_spike(body, p(0.235, 0.075, 0.590), p(0.320, 0.085, 0.635), p(0.315, 0.100, 0.685))         # over the nostril
    add_spike(body, p(0.690, 0.215, 0.800), p(0.830, 0.225, 0.785), p(0.830, 0.250, 0.860), p(0.755, 0.240, 0.870))  # knob behind the eye
    add_spike(body, p(1.010, 0.225, 0.785), p(1.170, 0.240, 0.795), p(1.175, 0.265, 0.860), p(1.090, 0.250, 0.862))  # knob on the nape

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.1, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.085)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.020)
    # The thick lower jaw makes the profile, so it stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for k, m in ((1, 3), (3, 5)):
        for i, j in ((0, 1), (1, 3)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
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
    """The big pectoral stands out from the body like a fan, and where it meets the ground its thick lower rays bend outwards along it."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root = PECTORAL_ORIGIN + base[1] * PECTORAL_BASE
        way = np.asarray(pq) - base
        reach = np.linalg.norm(way)
        inward = np.dot(way, fin.rays[ray, 1] - base) < 0
        angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
        direction = np.cos(angle) * PECTORAL_ALONG + np.sin(angle) * PECTORAL_ACROSS
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            flat = unit(direction * (1, 0, 1))
            direction = flat * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * reach * (-1 if inward else 1)

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.6, 0.8, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The flanks get
# the least light in the game, so colours are painted lighter and more saturated than they are to appear.

LOOK = {
    "female": dict(
        skin=[(132, 100, 70), (138, 106, 72), (150, 114, 76), (168, 130, 86), (190, 150, 102), (230, 198, 146), (252, 228, 178), (255, 236, 194), (255, 238, 200)],
        olive=(136, 128, 74), dark=(84, 57, 42), darker=(58, 40, 32), pale=(236, 214, 166), pale_dim=(206, 172, 122), saddle=0.80, fleck=0.62, thorn=(232, 206, 158),
        head=[(132, 100, 70), (138, 106, 72), (150, 114, 76), (168, 128, 86), (198, 158, 110), (240, 212, 164), (254, 234, 194)],
        lip=[(110, 78, 54), (184, 146, 102), (222, 190, 144), (196, 156, 110), (100, 70, 50)], throat=(254, 234, 196), cheek=(214, 168, 112), chin=(250, 226, 184),
        iris=(196, 118, 70), iris_top=(140, 84, 56), ring=(226, 170, 104), membrane=(226, 204, 148), glass=(124, 106, 78), band=(100, 68, 46), ray=(214, 172, 116), tip=(250, 172, 100),
        fin_base=(150, 112, 76), mouth=(196, 128, 112), gills=(96, 48, 44), spike=[(126, 94, 66), (166, 130, 92), (214, 182, 138)]),
    "male": dict(
        skin=[(82, 63, 56), (84, 63, 55), (88, 64, 54), (102, 66, 52), (160, 68, 46), (232, 70, 44), (250, 78, 44), (255, 92, 48), (255, 104, 56)],
        olive=(92, 78, 58), dark=(52, 38, 38), darker=(32, 25, 28), pale=(176, 136, 104), pale_dim=(138, 100, 76), saddle=0.62, fleck=0.30, thorn=(176, 140, 108),
        head=[(80, 62, 56), (84, 64, 55), (90, 65, 54), (106, 68, 53), (160, 80, 54), (236, 98, 56), (255, 114, 60)],
        lip=[(70, 48, 42), (150, 104, 80), (226, 188, 158), (186, 134, 104), (74, 48, 42)], throat=(255, 126, 70), cheek=(196, 96, 58), chin=(248, 176, 134),
        iris=(206, 74, 50), iris_top=(140, 48, 40), ring=(236, 134, 84), membrane=(238, 206, 156), glass=(92, 72, 60), band=(60, 42, 40), ray=(150, 92, 60), tip=(255, 138, 52),
        fin_base=(86, 60, 50), mouth=(214, 140, 128), gills=(90, 36, 34), spike=[(76, 58, 52), (116, 84, 68), (184, 142, 112)]),
}
WHITE = (255, 250, 238)
# The white spots of a male: place `d`, distance from the middle of the belly along the skin, radius, all in units.
SPOTS = [
    (1.50, 0.86, 0.075), (1.70, 0.97, 0.058), (1.66, 0.74, 0.085), (1.88, 0.83, 0.080), (1.86, 0.62, 0.082), (1.48, 0.60, 0.080), (2.07, 0.72, 0.074), (2.06, 0.52, 0.074),
    (1.62, 0.44, 0.080), (1.84, 0.38, 0.078), (1.38, 0.36, 0.076), (1.50, 0.20, 0.074), (1.74, 0.17, 0.076), (1.98, 0.22, 0.070), (2.20, 0.36, 0.062), (2.24, 0.58, 0.066),
    (2.04, 0.90, 0.052), (2.25, 0.79, 0.034), (2.40, 0.47, 0.066), (2.37, 0.65, 0.040), (2.55, 0.39, 0.036), (2.615, 0.50, 0.046), (2.73, 0.36, 0.058), (2.80, 0.33, 0.044),
    (2.965, 0.29, 0.028), (3.05, 0.25, 0.043), (3.20, 0.205, 0.024), (1.24, 0.18, 0.066), (2.52, 0.60, 0.022), (2.79, 0.49, 0.024), (2.88, 0.41, 0.020),
]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def clouds(a, b, seed, cell, reach, chance, fray=0.6, upright=1.0):
    """Strength 0..1 of ragged patches: every cell of a coarse net may hold one, `reach` in size, frayed by finer noise."""
    warp = lambda i: 0.5 * cell * (noise(a / cell * 1.7, b / cell * 1.7, seed + 10 + i) - 0.5)
    px, py = a + warp(0), b + warp(1)
    depth = np.zeros(px.shape)
    ix, iy = np.floor(px / cell), np.floor(py / cell)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            r1, r2, big, tall, luck = (paintkit.cell_random(cx, cy, seed + i) for i in range(5))
            mx, my = (cx + 0.1 + 0.8 * r1) * cell, (cy + 0.1 + 0.8 * r2) * cell
            size = reach * (0.5 + 0.7 * big)
            away = np.hypot((px - mx) * upright * (0.8 + 0.6 * tall), (py - my) / upright) / size
            likely = chance(mx, my) if callable(chance) else chance
            depth = np.maximum(depth, (luck < likely) * np.clip(1 - away, 0, 1))
    rough = 0.6 * noise(a / reach * 2.6, b / reach * 2.6, seed + 20) + 0.4 * noise(a / reach * 5.5, b / reach * 5.5, seed + 21)
    return step(0.44, 0.52, 0.62 * np.sqrt(depth) + (0.4 + fray) * (rough - 0.40))


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs, look, male):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    low = girth - arc
    bd, bs, bt, blow = block(d), block(arc), block(t), block(low)
    above = step(0.66, 0.56, bt + 0.12 * (noise(bd * 3.5, bt * 5, 3) - 0.5))  # the dark upper side

    wave = 0.12 * (noise(bd * 3.0, bt * 4, 1) - 0.5)
    colour = ramp(np.clip(bt + wave * step(0.3, 0.5, bt), 0, 1), [0.0, 0.10, 0.25, 0.40, 0.52, 0.64, 0.76, 0.90, 1.0], look["skin"])
    colour = mix(colour, look["olive"], 0.45 * step(0.46, 0.70, noise(bd * 2.2 + 3, bs * 2.4, 2)) * above)

    # Irregular dark saddles: under the first dorsal fin, between the fins, under the second, on the stalk.
    ragged = 0.34 * (noise(bd * 3.6, bs * 4.2, 22) - 0.5) + 0.16 * (noise(bd * 9, bs * 9, 24) - 0.5)
    at = bd + 0.10 * bs + ragged
    saddle = np.zeros(mask.shape)
    for centre, half, down in ((1.47, 0.13, 0.55), (2.02, 0.17, 0.62), (2.66, 0.15, 0.66), (3.18, 0.10, 0.85)):
        reach = down * (0.72 if male else 1.0)
        saddle = np.maximum(saddle, step(half + 0.02, half - 0.02, np.abs(at - centre)) * step(reach + 0.03, reach - 0.03, bt + 0.5 * ragged))
    small = np.zeros(mask.shape)
    small[mask] = clouds(bd[mask], bs[mask], 40, 0.24, 0.15, 0.55)
    colour = mix(colour, look["dark"], look["saddle"] * saddle)
    colour = mix(colour, look["dark"], 0.55 * small * (1 - saddle) * step(0.74, 0.60, bt))
    colour = mix(colour, look["darker"], 0.50 * saddle * step(0.50, 0.62, noise(bd * 7, bs * 7, 23)))
    # pale patches in the gaps between the saddles
    gap = step(0.13, 0.09, np.minimum.reduce([np.abs(at - c) for c in (1.72, 2.36, 2.96)])) * step(0.40, 0.55, noise(bd * 4.5, bs * 4.5, 26)) * step(0.60, 0.50, bt)
    colour = mix(colour, look["pale_dim"], (0.30 if male else 0.62) * gap * (1 - saddle))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.92, 0.96, 0.98, 1.02, 0.98, 1.05, 1.03, 1.10, 1.06, 1.12, 1.08, 1.08, 1.03, 1.0])[..., None]

    # A net of small pale flecks, as if sprinkled with sand.
    flecks = np.zeros(mask.shape)
    gather = lambda a, b: 0.25 + 0.65 * step(0.40, 0.60, noise(a * 2.2, b * 2.4, 52))
    flecks[mask] = clouds(bd[mask], bs[mask], 60, 0.105, 0.062, gather, 0.2)
    colour = mix(colour, look["pale"], look["fleck"] * flecks * step(0.80, 0.68, bt) * (1 - 0.45 * saddle))
    if not male:  # sparse brown blots over the edge of the pale belly, a warm tinge along it
        blots = np.zeros(mask.shape)
        blots[mask] = clouds(bd[mask], bs[mask], 80, 0.150, 0.070, 0.45, 0.3)
        colour = mix(colour, look["dark"], 0.40 * blots * step(0.58, 0.64, bt) * step(0.82, 0.76, bt))
        colour = mix(colour, (255, 196, 116), 0.40 * step(0.66, 0.76, t) * step(0.95, 0.82, t))

    # Rows of small prickly plates over and under the lateral line, instead of scales.
    line_at = np.interp(d, [1.4, 1.9, 2.4, 3.0, 3.4], [0.300, 0.300, 0.320, 0.370, 0.450])
    away = (t - line_at) * girth
    here = (d > 1.50) & (d < 3.30)
    colour = mix(colour, look["darker"], 0.22 * (np.abs(away) < 0.020) * here)
    bead = (xs % 5 < 3)
    colour = mix(colour, look["thorn"], 0.62 * bead * (np.abs(away) < 0.0085) * here)
    for offset, shift in ((-0.105, 2), (-0.200, 4), (0.105, 1)):
        dots = ((xs + shift) % 7 < 2) & (np.abs(away - offset) < 0.012) & (d > 1.60) & (d < 3.0)
        colour = mix(colour, look["thorn"], 0.42 * dots)

    if male:
        spot = np.zeros(mask.shape)
        d_here, low_here = d + 0.045 * (noise(d * 11, low * 11, 90) - 0.5), low + 0.045 * (noise(d * 11, low * 11, 91) - 0.5)
        for centre, height, radius in SPOTS:
            spot = np.maximum(spot, np.hypot((d_here - centre) * 0.96, low_here - height) < radius)
            colour = mix(colour, look["dark"], 0.40 * (np.hypot((d_here - centre) * 0.96, low_here - height) < radius + 0.018) * step(0.62, 0.54, bt))
        colour = mix(colour, WHITE, 0.94 * spot)

    # A dark line where fins stand on the body; the tail takes over the colours of its fin.
    colour *= (1 - 0.22 * (arc < 0.026) * (d > 1.28) * (d < 3.06))[..., None]
    colour = mix(colour, look["pale_dim"], 0.55 * step(3.30, 3.34, bd) * step(3.42, 3.38, bd))
    colour = mix(colour, look["band"], 0.75 * step(3.40, 3.44, bd))
    # Shadow under the gill cover, and the fleshy base of the pectoral.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, look["ray"], 0.55 * step(1.0, 0.6, np.hypot((d - 1.47) / 0.15, (y - 0.31) / 0.28)))
    colour *= (1 - 0.48 * step(0.30, 0.02, behind) * step(1.9, 2.8, k) * step(7.6, 6.8, k))[..., None]

    on_head = ring <= GILL_RING
    head = paint_head(mask, x, y, d, k, ring, xs, ys, block, look, male)
    return mix(colour, head, on_head * (1 - step(1.05, 1.26, d) * step(2.95, 2.4, k)))  # the nape already wears the pattern of the back


def paint_head(mask, x, y, d, k, ring, xs, ys, block, look, male):
    """Mottled as the back, bars running from the eye, bony ridges catching the light, pale throat."""
    bd, by, bx = block(d), block(y), block(x)
    fall = np.clip(1 - y / np.interp(d, [0.1, 0.5, 0.9, 1.3], [0.62, 0.78, 0.84, 0.88]), 0, 1)
    bfall = np.clip(block(fall) + 0.14 * (noise(bd * 6, by * 6, 11) - 0.5), 0, 1)
    head = ramp(bfall, [0.0, 0.18, 0.36, 0.54, 0.70, 0.84, 1.0], look["head"])
    under = step(5.6, 6.4, k) * (ring > MOUTH_RINGS - 0.4)
    upper = step(0.86, 0.72, bfall) * (1 - under)
    at = bd + 0.5 * bx
    head = mix(head, look["olive"], 0.45 * step(0.46, 0.70, noise(at * 3.4 + 5, by * 3.4, 12)) * upper)
    dark = np.zeros(mask.shape)
    dark[mask] = clouds(at[mask], by[mask], 140, 0.20, 0.13, 0.72)
    head = mix(head, look["dark"], 0.62 * dark * upper)

    side = step(1.9, 2.4, k)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    # a dark bar from the eye down over the cheek, another towards the snout
    for path, half in (([(0.62, 0.62), (0.72, 0.42), (0.80, 0.24)], 0.050), ([(0.50, 0.64), (0.33, 0.52), (0.20, 0.42)], 0.036), ([(0.74, 0.66), (0.95, 0.62)], 0.030)):
        wobble = 0.05 * (noise(bd * 9, by * 9, 18) - 0.5)
        head = mix(head, look["dark"], 0.60 * side * (paintkit.polyline_distance(bd, by, path)[0] + wobble < half) * upper)

    # Pale skin in crinkled threads and flecks.
    pale = np.zeros(mask.shape)
    thread = step(0.075, 0.050, np.abs(0.5 * (noise(at * 8.0 + by * 4.6, by * 8.0 - at * 4.6, 161) + noise(at * 7.4 - by * 5.4, by * 7.4 + at * 5.4, 165)) - 0.5)) * step(0.44, 0.52, noise(at * 4.0 + 4, by * 4.0, 162))
    gather = lambda a, b: 0.16 + 0.40 * step(0.40, 0.62, noise(a * 3.0, b * 3.0, 164))
    pale[mask] = np.maximum(thread, clouds(at, by, 160, 0.12, 0.066, gather, 0.25))[mask]
    grains = np.zeros(mask.shape)
    grains[mask] = clouds(at[mask], by[mask], 170, 0.095, 0.052, 0.62, 0.2)
    pale = np.maximum(pale, 0.7 * grains)
    head = mix(head, look["pale"], look["fleck"] * 0.95 * pale * (socket > 1.35) * (1 - under))

    # Relief: the ridge under the eye, the hollow between and behind the eyes, preopercle and gill cover.
    head = mix(head, look["cheek"], 0.60 * line(d, y, [(0.46, 0.500), (0.62, 0.512), (0.78, 0.520), (0.95, 0.535)], 0.010, 0.02) * side)
    head *= (1 - 0.30 * line(d, y, [(0.46, 0.435), (0.62, 0.452), (0.78, 0.462), (0.95, 0.470)], 0.010, 0.05) * side * (k > 3))[..., None]
    head *= (1 - 0.22 * step(1.0, 0.3, np.hypot((d - 0.62) / 0.20, x / 0.13)) * (k < 1.5))[..., None]
    head *= (1 - 0.20 * step(1.0, 0.3, np.hypot((d - 0.93) / 0.12, x / 0.16)) * (k < 1.6))[..., None]
    behind_edge = ring - PREOPERCLE
    lower = step(2.8, 3.4, k)
    head = mix(head, look["cheek"], 0.50 * lower * step(-0.22, -0.08, behind_edge) * (behind_edge < 0.0) * step(7.6, 6.8, k))
    head *= (1 - 0.46 * lower * (behind_edge >= 0) * (behind_edge < 1.10) * step(7.4, 6.4, k))[..., None]
    plate = (ring > PREOPERCLE + 1) * side
    head = mix(head, look["cheek"], 0.55 * plate * line(d, y, [(1.02, 0.665), (1.16, 0.625), (1.32, 0.545)], 0.012, 0.014))
    head *= (1 - 0.28 * plate * line(d, y + 0.034, [(1.02, 0.665), (1.16, 0.625), (1.32, 0.545)], 0.010, 0.014))[..., None]
    head = mix(head, look["cheek"], 0.60 * step(GILL_RING - 0.18, GILL_RING - 0.08, ring) * step(2.7, 3.2, k) * step(7.7, 7.0, k))
    head = mix(head, look["throat"], 0.80 * under)
    folds = np.sin(2 * np.pi * (ring * 1.5))  # the skin of the throat lies in folds over the gill rays
    head *= (1 - 0.08 * under * (ring > PREOPERCLE) * (1 + folds))[..., None]
    if male:
        for centre, height, radius in ((0.88, 0.17, 0.050), (1.06, 0.13, 0.055), (1.20, 0.22, 0.045), (0.72, 0.20, 0.034), (1.06, 0.29, 0.036)):
            head = mix(head, WHITE, 0.80 * (np.hypot(d - centre, y - height) < radius) * (k > 3.6) * (k < 6.6))

    # The eye sits in a dark socket.
    head = mix(head, look["darker"], 0.45 * step(1.45, 1.30, block(socket)) * (k > 1.9))
    head = mix(head, look["darker"], 0.85 * step(0.028, 0.018, np.hypot(d - 0.330, y - 0.585)) * (k > 1.2))  # nostril

    # The upper lip: a dark crease above a thick roll, barred.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 4) * (k <= LIP + 0.01) * step(MOUTH_RINGS, MOUTH_RINGS - 0.5, ring)
    roll = ramp(k, [4.0, 4.3, 4.8, 5.4, 6.0], look["lip"])
    roll = mix(roll, look["dark"], 0.62 * lip_bars(ring, x, d) * step(4.15, 4.4, k) * step(6.0, 5.8, k))
    head = mix(head, roll, 0.95 * lip)
    return mix(head, look["darker"], 0.55 * jaw * step(0.28, 0.10, np.abs(k - 4.0)) * step(MOUTH_RINGS, MOUTH_RINGS - 0.8, ring))


def lip_bars(ring, x, d):
    """Broad dark blots across the lips."""
    return step(0.50, 0.56, noise((x + 0.8 * d) * 9.0 + 2, 0 * x, 33))


def paint_jaw(attrs, look, male):
    """Barred lip with a sheen on its roll, a dark crease under it, pale mottled chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    crease, dim, light, shade, edge = look["lip"]
    colour = ramp(k, [1.0, 1.35, 1.9, 2.4, 2.85, 3.05, 3.5, 4.2, 5.0], [edge, dim, light, shade, crease, shade, look["chin"], look["chin"], look["throat"]])
    colour = mix(colour, look["dark"], 0.58 * lip_bars(ring, x, d + 0.2) * step(1.2, 1.5, k) * step(2.85, 2.6, k))
    under = step(3.0, 3.2, k)
    return mix(colour, look["dark"], 0.50 * step(0.55, 0.62, noise(d * 9, (x + y) * 9, 6)) * under * step(4.9, 4.2, k))


def paint_maxilla(attrs, look):
    """A pale plate freckled with brown, darker along its upper edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    crease, dim, light, shade, edge = look["lip"]
    colour = ramp(np.clip((0.305 - y) / 0.155, 0, 1), [0.0, 0.14, 0.45, 0.85, 1.0], [dim, shade, light, light, dim])
    colour = mix(colour, look["dark"], 0.55 * step(0.56, 0.62, noise(d * 22, y * 22, 51)))
    return mix(colour, look["darker"], 0.18 * step(0.540, 0.560, d))


def paint_eye(attrs, look):
    """Copper iris with a bright ring round the pupil and dark spokes, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [look["ring"], look["iris"], look["iris_top"]])
    spokes = noise((angle / np.pi + 1) * 5, 0 * a, 71)
    colour = mix(colour, look["darker"], 0.60 * (spokes > 0.56) * (radius > 0.68))
    pupil = np.hypot(a * 0.92, b * 1.08)
    colour = np.where((pupil < 0.65)[..., None], look["ring"], colour)
    colour = np.where((pupil < 0.57)[..., None], (14, 14, 20), colour)
    colour = mix(colour, (40, 48, 66), 0.6 * (pupil < 0.54) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.95)[..., None], look["darker"], colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (246, 244, 240), colour)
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


def scalloped(m, notch):
    """Alpha of a fin whose rays end free: the membrane hangs in arcs between their tips."""
    return m.inside & (m.along <= 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7)


def blotched(m, bands, seed, wander, slant=0.0, duty=0.5):
    """Loose rows of dark blotches, strength 0..1: each ray carries its own, of uneven length, out of step with the next and with gaps."""
    ray = np.floor(m.position * (m.count - 1) + 0.5)
    off = np.abs(m.position * (m.count - 1) - ray) * 2  # 0 on the ray, 1 in the middle of the membrane
    shift = wander * (paintkit.cell_random(ray, 0 * ray, seed) - 0.5) + 1.6 * wander * (noise(m.position * 4, 0 * m.along, seed + 1) - 0.5)
    at = m.along * bands + shift + slant * m.position
    row = np.floor(at)
    luck, size, place, tone = (paintkit.cell_random(ray, row, seed + i) for i in (2, 3, 4, 6))
    length = duty * (0.70 + 0.95 * size)
    middle = 0.5 + 0.45 * (place - 0.5)
    there = (luck > 0.13) & (np.abs(at - row - middle) < length / 2) & (off < 0.70 + 0.90 * paintkit.cell_random(ray, row, seed + 7))
    return there * (0.68 + 0.32 * tone)


def paint_banded(m, look, seed, bands, wander, slant=0.0, notch=0.05, duty=0.5, thickness=0.009, edge=0.90, tint=0.0, contrast=0.80):
    """Broken dark blotches over a thin, dull membrane, lighter rays, coloured tips."""
    pale = mix(np.broadcast_to(np.asarray(look["membrane"], float), (*m.along.shape, 3)), look["tip"], np.clip(tint + 0.5 * step(0.5, 1.0, m.along), 0, 1))
    pale = mix(pale, look["glass"], 0.42 + 0.26 * noise(m.position * 7, m.along * 3, seed + 9))
    band = blotched(m, bands, seed, wander, slant, duty)
    colour = mix(pale, look["band"], contrast * band)
    colour *= (1 - 0.14 * step(0.14, 0.0, m.along) + 0.14 * (noise(m.position * 18, m.along * 5, seed + 5) - 0.5))[..., None]
    colour = mix(colour, look["ray"], (0.26 + 0.24 * band) * (m.ray < thickness))
    colour = mix(colour, look["tip"], 0.80 * step(edge, edge + 0.05, m.along))
    return colour, scalloped(m, notch)


def paint_spines(m, p, q, look):
    """The first dorsal fin: slender barred spines, a dark membrane with loose pale patches, cut in arcs between the tips."""
    colour = mix(np.broadcast_to(np.asarray(look["band"], float), (*p.shape, 3)), look["fin_base"], 0.30 + 0.4 * step(0.4, 0.0, m.along))
    row = m.along * 2.6 + 0.9 * (noise(p * 5, q * 5, 210) - 0.5) + 0.4 * m.position
    window = step(0.10, 0.22, m.across) * step(0.92, 0.80, m.across)
    pale = (row - np.floor(row) < 0.50) * (noise(p * 9, q * 6, 212) > 0.34) * window
    colour = mix(colour, look["membrane"], 0.80 * pale)
    spines = (m.ray < np.interp(m.along, [0.0, 0.6, 1.0], [0.015, 0.012, 0.007])) & (m.along <= 1.0)
    bar = np.sin(2 * np.pi * (m.along * 2.5 + 0.37 * np.round(m.position * (SPINES - 1))))
    colour = np.where(spines[..., None], np.where((bar > 0.0)[..., None], look["ray"], look["band"]), colour)
    colour = mix(colour, look["tip"], 0.75 * step(0.90, 0.95, m.along))
    limit = np.interp(m.across, [0.0, 0.18, 0.55, 0.88, 1.0], [0.97, 0.84, 0.74, 0.80, 0.94])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_fin(name, m, p, q, look, male):
    if name == "dorsal_1":
        return paint_spines(m, p, q, look)
    if name == "dorsal_2":
        return paint_banded(m, look, 281, 3.0, 0.45, slant=1.9, notch=0.07, duty=0.64 if male else 0.54)
    if name == "anal":
        return paint_banded(m, look, 284, 2.2, 0.40, slant=2.0, notch=0.10, duty=0.58 if male else 0.50)
    if name == "caudal":
        return paint_banded(m, look, 287, 3.1, 0.50, notch=0.06, duty=0.64 if male else 0.54)
    if name == "pelvic":
        return paint_banded(m, look, 290, 3.4, 0.10, notch=0.16, duty=0.45, thickness=0.012)
    return paint_banded(m, look, 293, 4.0, 0.85, notch=0.15, duty=0.66 if male else 0.60, thickness=0.011, tint=0.45 if male else 0.0, contrast=0.72)


def paint(form, model, parts):
    look, male, faces = LOOK[form], form == "male", model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, look, male)), ("jaw", lambda mask, attrs: paint_jaw(attrs, look, male)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs, look))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        painted = painter(mask, attrs)
        if not male:  # a dull brown fish; only the belly stays pale
            painted = painted * (1 - 0.13 * (step(0.92, 0.72, attrs[..., 5]) if name == "skin" else 1.0) * np.ones(mask.shape))[..., None]
        colour[mask] = painted[mask]
        alpha |= mask
    for name in ("mouth", "gills"):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = look[name], True
    px, py = LAYOUT["spike"]
    colour[py:py + SPIKE[1], px:px + SPIKE[0]] = ramp(np.linspace(1, 0, SPIKE[1]), [0, 0.5, 1], look["spike"])[:, None]
    alpha[py:py + SPIKE[1], px:px + SPIKE[0]] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, look)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(name, paintkit.FinMap(p, q, fin.rays), p, q, look, male)
        if name in ("pectoral", "pelvic"):  # they lie flat, where the light is much stronger than on the flank
            fin_colour = fin_colour * 0.74
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying on the bottom, on its belly and its spread fins: only the breath moves, in the jaw and in the width of the gill covers.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (4.0 * breath(phase, 0), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.022 * breath(phase, 70), 1, 1))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 1.5 * animkit.sine(phase, 1, 60)))
    idle.rotate("caudal_fin", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 120), 0))
    clips["idle"] = idle

    # A clumsy hop: the hind body beats one and a half times a second while the big pectorals row.
    swim = animkit.Clip(1.333, 24)
    animkit.yaw_wave(swim, [("body", -4.0, 0), ("rear", 10.0, 55), ("tail", 12.0, 110), ("caudal_fin", 13.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (22 + 24 * animkit.sine(phase, 2)), s * (2 + 14 * animkit.sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-6 + 5 * animkit.sine(phase, 2, 60), s * 16, 0))
    swim.hold("anal_fin", "rotation", (-8, 0, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    swim.track("root", "position", lambda phase: (0, 0.14 + 0.06 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A sudden burst: five hard beats a second, the spines laid down, the pectorals pressed to the body.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 15.0, 55), ("tail", 17.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        # the fan stands so far out that turning it back is not enough: it is also folded flat
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.32, 0.8, 1))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 24, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.03 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.36, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 22 * max(0.0, curl(phase)), 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
