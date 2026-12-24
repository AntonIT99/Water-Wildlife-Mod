"""Red-bellied piranha (Pygocentrus nattereri): model, textures and animations.

    python tools/species/red_bellied_piranha.py            writes the asset files, with a second texture for the young
    python tools/species/red_bellied_piranha.py --layout   writes a texture that shows the layout instead

An adult of 24 cm total length at real size: 16 units to the block, so 3.84 units from the tip of the
lower jaw to the tips of the tail. Lengths below are `d`, units behind that tip. Outline, fins, eye and
gill cover are measured on two photographs of living fish seen exactly from the side; heights are
written as measured there, `h` above the tip of the lower jaw, and `level` turns them into heights
above the entity's origin. The width follows a photograph of fish that face the camera.
"""
import argparse
from types import SimpleNamespace

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_bellied_piranha"
WIDTH, HEIGHT = 512, 256
DENSITY = 98        # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 3.84
LIFT, PITCH = 0.952, 0.026  # the measured fish swims a little nose down: `PITCH` levels it, `LIFT` puts its belly at 0.2


def z(d):
    return d - LENGTH / 2


def level(d, h):
    return h - PITCH * d + LIFT


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.54, 0.672, -0.478, 0.259),
    (0.70, 0.755, -0.562, 0.286),
    (0.90, 0.842, -0.648, 0.309),
    (1.10, 0.903, -0.695, 0.321),
    (1.30, 0.934, -0.712, 0.324),
    (1.50, 0.936, -0.716, 0.321),
    (1.78, 0.897, -0.716, 0.303),
    (2.05, 0.835, -0.712, 0.273),
    (2.38, 0.705, -0.675, 0.225),
    (2.64, 0.565, -0.545, 0.179),
    (2.86, 0.460, -0.365, 0.134),
    (3.05, 0.375, -0.090, 0.098),
    (3.16, 0.352, -0.015, 0.079),
    (3.30, 0.365, -0.005, 0.061),
])
JOINTS = (2.05, 3.05, 3.30)         # body | rear | tail | caudal fin
AXIS = level(3.30, 0.180)           # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. An upright egg, widest above the middle, with a keel below.
BODY_SHAPE = [(0.43, 0.036), (0.78, 0.132), (0.96, 0.275), (1.00, 0.43), (0.88, 0.665), (0.47, 0.895)]
REAR_SHAPE = [(0.40, 0.040), (0.75, 0.140), (0.95, 0.285), (1.00, 0.45), (0.86, 0.670), (0.46, 0.885)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.320), (1.00, 0.49), (0.94, 0.670), (0.62, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 4         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and measured height h of every point. Ring 0 is no
# cross-section but the profile of the blunt snout on the plane of symmetry: from there it sweeps round
# to the sides. The eye sits on the flat between points 2 and 3 and rings 2 and 3.
HEAD = [
    [(0.190, 0.000, 0.375), (0.150, 0.000, 0.325), (0.116, 0.000, 0.260), (0.100, 0.000, 0.190), (0.128, 0.000, 0.098),
     (0.160, 0.000, 0.122), (0.190, 0.000, 0.130), (0.210, 0.000, 0.130)],
    [(0.225, 0.000, 0.415), (0.215, 0.070, 0.395), (0.190, 0.120, 0.320), (0.172, 0.146, 0.185), (0.190, 0.150, 0.068),
     (0.200, 0.090, 0.105), (0.210, 0.045, 0.115), (0.215, 0.000, 0.115)],
    [(0.310, 0.000, 0.505), (0.308, 0.095, 0.480), (0.300, 0.178, 0.392), (0.305, 0.216, 0.085), (0.310, 0.214, -0.035),
     (0.310, 0.140, 0.020), (0.310, 0.070, 0.035), (0.310, 0.000, 0.040)],
    # behind the corner of the mouth: the last points are the throat
    [(0.450, 0.000, 0.608), (0.460, 0.124, 0.576), (0.500, 0.234, 0.492), (0.540, 0.276, 0.060), (0.520, 0.278, -0.115),
     (0.455, 0.236, -0.262), (0.385, 0.120, -0.350), (0.340, 0.000, -0.338)],
    # edge of the preopercle
    [(0.545, 0.000, 0.672), (0.565, 0.132, 0.642), (0.690, 0.257, 0.540), (0.790, 0.312, 0.220), (0.800, 0.316, -0.060),
     (0.690, 0.264, -0.290), (0.550, 0.146, -0.436), (0.440, 0.000, -0.414)],
    # rear edge of the gill cover; its top follows the border of the naked skull
    [(0.620, 0.000, 0.715), (0.670, 0.146, 0.690), (0.880, 0.276, 0.575), (1.030, 0.331, 0.250), (1.065, 0.337, -0.020),
     (0.950, 0.285, -0.275), (0.730, 0.169, -0.470), (0.550, 0.000, -0.484)],
]
STEP = (0.0, 0.004, 0.018, 0.034, 0.038, 0.032, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return level(d, OUTLINE("top", d))


def bot(d):
    return level(d, OUTLINE("bot", d))


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def placed(ring):
    return np.array([(x, level(d, h), z(d)) for d, x, h in ring])


def rings():
    head = [placed(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.04
    end[:, 2] += (0.05, 0.08, 0.12, 0.15, 0.155, 0.14, 0.10, 0.06)
    return [
        *head,
        shoulder,
        section([1.04, 1.06, 1.17, 1.26, 1.28, 1.20, 1.04, 0.92], BODY_SHAPE),
        section([1.42, 1.42, 1.44, 1.48, 1.50, 1.48, 1.42, 1.38], BODY_SHAPE),
        section(1.78, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.38, REAR_SHAPE),
        section(2.64, REAR_SHAPE),
        section(2.86, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 10, 14, 15
EYE = dict(d=0.402, h=0.236, radius=0.104)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw: a deep, heavy trough that closes outside the upper one. Ring 0 is again the profile on
# the plane of symmetry. Points: middle of the floor, inner edge of the lip, its roll, the side of the jaw, the
# edge of the chin, middle of the chin.
JAW = [
    [(0.150, 0.000, 0.010), (0.098, 0.000, 0.070), (0.000, 0.000, 0.010), (0.014, 0.000, -0.085), (0.058, 0.000, -0.162), (0.112, 0.000, -0.208)],
    [(0.190, 0.000, -0.020), (0.142, 0.126, 0.074), (0.066, 0.154, 0.004), (0.078, 0.152, -0.100), (0.112, 0.102, -0.196), (0.150, 0.000, -0.240)],
    [(0.280, 0.000, -0.080), (0.250, 0.206, 0.030), (0.226, 0.232, -0.042), (0.232, 0.224, -0.156), (0.250, 0.134, -0.274), (0.264, 0.000, -0.308)],
    [(0.480, 0.000, -0.140), (0.530, 0.264, -0.078), (0.540, 0.287, -0.128), (0.490, 0.258, -0.262), (0.420, 0.142, -0.376), (0.385, 0.000, -0.384)],
]
JAW_PIVOT = np.array([0.0, level(0.52, -0.130), z(0.52)])
GAPE = 34  # degrees of a full bite

# Rows of teeth: d, half width x and measured height h of the gum, from the middle of the jaw to the corner of the mouth.
UPPER_TEETH = [(0.150, 0.000, 0.116), (0.200, 0.130, 0.084), (0.300, 0.192, -0.012)]
LOWER_TEETH = [(0.134, 0.000, 0.046), (0.182, 0.116, 0.044), (0.290, 0.182, -0.012)]
TOOTH = 0.074           # height of a tooth
TEETH_A_SIDE, TOOTH_TEXELS = 5, (7, 9)  # width and height of a tooth on the texture

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (342, 2), "anal": (412, 2), "dorsal": (412, 100), "jaw": (342, 144), "eye": (412, 180), "pectoral": (2, 212),
          "pelvic": (74, 212), "adipose": (120, 212), "upper_teeth": (146, 212), "lower_teeth": (146, 228), "mouth": (190, 212), "gills": (200, 212), "crease": (210, 212)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL, ANAL = (2.00, 2.62), (2.36, 3.05)  # where the bases of the fins begin and end


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    def tips(contour, count):
        return [(d, level(d, h)) for d, h in along_contour(contour, count)]

    # a triangle with a rounded top, raked back
    edge = [(2.24, 1.010), (2.36, 1.085), (2.475, 1.105), (2.56, 1.045), (2.66, 0.935), (2.75, 0.815), (2.82, 0.700), (2.83, 0.635), (2.77, 0.590)]
    dorsal = [((d, float(top(d))), tip) for d, tip in zip(np.linspace(*DORSAL, 15), tips(edge, 15))]
    # a rounded lobe in front, then the long slanting edge that runs up to the tail stalk
    edge = [(2.46, -0.790), (2.58, -0.868), (2.68, -0.866), (2.80, -0.770), (2.94, -0.615), (3.06, -0.455), (3.16, -0.290), (3.21, -0.170), (3.20, -0.085), (3.15, -0.045)]
    anal = [((d, float(bot(d))), tip) for d, tip in zip(np.linspace(*ANAL, 19), tips(edge, 19))]

    # Tail fin: broad, only slightly forked.
    half = along_contour([(3.705, 0.0), (3.722, 0.16), (3.760, 0.32), (3.812, 0.48), (LENGTH, 0.585), (3.825, 0.640), (3.765, 0.655), (3.690, 0.620)], 11)
    edge = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.33, AXIS + 0.165 * s), tip) for s, tip in zip(np.linspace(-1, 1, 21), edge)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    edge = along_contour([(0.520, 0.100), (0.560, 0.060), (0.560, 0.000), (0.520, -0.070), (0.440, -0.130), (0.340, -0.165), (0.250, -0.165)], 9)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.055, -0.055, 9), edge)]
    edge = along_contour([(0.250, 0.055), (0.285, 0.030), (0.285, -0.010), (0.250, -0.055), (0.190, -0.080)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.030, -0.030, 6), edge)]
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 10, 14], embed=0.09),
        "anal": Fin(anal[::-1], [0, 4, 9, 13, 16, 18], embed=0.09),
        "caudal": Fin(caudal, [0, 2, 5, 10, 15, 18, 20], embed=0.10),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


# The adipose fin: a small fleshy flap, thick where it stands on the back. Corners: d and height above the back there, half thickness.
ADIPOSE = [(2.885, -0.030, 0.026), (2.975, 0.110, 0.0), (3.125, 0.124, 0.0), (3.030, -0.030, 0.012)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Directions of the right paired fins: along the fin, and across it. Their places are found on the skin.
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PECTORAL_AT = (0.900, -0.395)
PELVIC_ORIGIN = np.array([0.070, float(bot(1.74)) + 0.050, z(1.74)])
PELVIC_ALONG = unit([0.24, -0.34, 0.91])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.60, 0]), PELVIC_ALONG))
# Dorsal and anal fin stand on a sloping base. They fold by shrinking towards a pivot at the hind end of
# that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_PIVOT = (0, float(top(DORSAL[1])) - 0.02, z(DORSAL[1]))
ANAL_PIVOT = (0, float(bot(ANAL[1])) + 0.02, z(ANAL[1]))


def wall(loft, d, h, segments):
    """How far the skin lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(segments, sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), level(d, h), 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front
    of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The outermost points must not lie inside the line from their neighbour to the next ring: the triangles of a
    # quad may be split along it, and would show texels that nothing is painted on.
    for end, beside in ((0, 1), (-1, -2)):
        (u0, v0), (u1, v1) = loft.flat[0][beside], loft.flat[1][end]
        u, v = loft.flat[0][end]
        loft.flat[0][end][0] = min(u, u0 + (u1 - u0) * (v - v0) / (v1 - v0))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.0, 0))
    body = model.bone("body", "root", (0, 1.0, z(1.35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    pectoral_origin = np.array([wall(loft, *PECTORAL_AT, range(GILL_RING, GILL_RING + 2)) - 0.004, level(*PECTORAL_AT), z(PECTORAL_AT[0])])
    for name, origin in (("pectoral", pectoral_origin), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the edge of the gill cover
            name = "gills" if k >= 2 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.035 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.88, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([placed(ring) for ring in JAW], DENSITY, anchor=2)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]

    def jaw_inside(points, first):
        return 0, float(np.mean([p[1] for p in points])) * 0.3 + level(0.25, -0.10) * 0.7, float(np.mean([p[2] for p in points])) + (0.12 if first else 0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=jaw_inside(points, i == 0), island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the cheek, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.196, level(0.31, -0.020), z(0.31)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.190, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.236, level(0.44, -0.11), z(0.44)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Teeth: a band along the edge of each jaw, out of which the triangles are cut by the alpha of the texture.
    for name, mesh, gums, way in (("upper_teeth", body, UPPER_TEETH, -1), ("lower_teeth", jaw, LOWER_TEETH, 1)):
        spots = placed(gums)
        run = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(spots[:, 0]), np.diff(spots[:, 2])))])
        sx, sy = LAYOUT[name]
        for i in range(len(spots) - 1):
            height = [TOOTH * (1.0 - 0.35 * run[j] / run[-1]) for j in (i, i + 1)]
            gum, tips = spots[[i, i + 1]], [spots[j] + (0, way * height[j - i], 0.012) for j in (i, i + 1)]
            us = [sx + 1 + run[j] / run[-1] * TEETH_A_SIDE * TOOTH_TEXELS[0] for j in (i, i + 1)]
            low, high = sy + 1, sy + 1 + TOOTH_TEXELS[1]
            attrs = [(run[i] / run[-1], 0), (run[i + 1] / run[-1], 0), (run[i + 1] / run[-1], 1), (run[i] / run[-1], 1)]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (gum[0], gum[1], tips[1], tips[0])], [(us[0], low), (us[1], low), (us[1], high), (us[0], high)],
                         outward=(side, 0, -1), island=name, attrs=attrs, mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, level(EYE["d"], EYE["h"]), z(EYE["d"])])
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
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.030) for a in angles]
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
    for name, origin, along, across in (("pectoral", pectoral_origin, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")
    flap = [(np.array([x, float(top(d)) + rise, z(d)]), np.array(LAYOUT["adipose"]) + 1 + np.array([d - ADIPOSE[0][0], ADIPOSE[2][1] - rise]) * DENSITY, (d - ADIPOSE[0][0], rise)) for d, rise, x in ADIPOSE]
    for side in (1, -1):
        rear.add([p * (side, 1, 1) for p, _, _ in flap], [uv for _, uv, _ in flap], outward=(side, 0, 0), island="adipose", attrs=[a for _, _, a in flap], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "adipose"), tolerance=0.021)
    # From afar, too, the lower jaw stands out: it is the outline by which one knows the fish.
    far = model.far["jaw"] = Mesh()
    for a, b in ((0, 1), (1, 3)):
        for k, m in ((1, 2), (2, 4), (4, 5)):
            corners = [(a, k), (b, k), (b, m), (a, m)]
            for side in (1, -1):
                points = [chin.rings[i][j] * (side, 1, 1) for i, j in corners]
                far.add(points, [chin.flat[i][j] + chin_corner for i, j in corners], inside=jaw_inside(points, a == 0), island="jaw", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The game
# lights the back fully and the flanks at about half, so the flanks are painted lighter than they are to appear.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.28, 0.40, 0.55, 0.70, 0.85, 1.00],
                 [(58, 66, 84), (66, 77, 96), (84, 100, 116), (110, 131, 142), (132, 158, 162), (144, 173, 170), (140, 165, 160), (144, 160, 152), (160, 168, 158)])
CROWN_TO_CHEEK = ([0.00, 0.10, 0.22, 0.36, 0.52, 0.70, 1.00],
                  [(64, 74, 94), (76, 89, 110), (98, 114, 134), (124, 142, 156), (134, 152, 158), (134, 144, 144), (134, 140, 138)])
RED = ([0.0, 0.35, 0.7, 1.0], [(244, 106, 62), (250, 88, 46), (254, 84, 42), (250, 90, 48)])  # from its upper edge to the keel
SCALE = 4  # texels: about 60 scales from the gill cover to the tail; the fish has some 90, too fine to draw
GOLD, SILVER, COPPER = (255, 236, 160), (250, 255, 248), (255, 200, 126)
SMOKE, INK = (74, 80, 92), (28, 28, 36)
RED_EDGE = ([0.00, 0.25, 0.45, 0.70, 1.00, 1.50, 2.00, 2.40, 2.75, 3.00], [-0.120, -0.150, -0.185, -0.235, -0.22, -0.29, -0.42, -0.56, -0.62, -0.60])  # measured height up to which the red reaches

# What the head and the lower jaw of the adult and of the young do not share.
ADULT = SimpleNamespace(crown=CROWN_TO_CHEEK, red=RED, edge=RED_EDGE, eye=((206, 62, 40), (240, 214, 170)), plates=1.0, behind_lips=(122, 134, 136))


def scales(xs, ys):
    """The net of scales: row and column of each texel's scale, and the texel's place in it."""
    row = ys // SCALE
    shifted = xs + (SCALE // 2) * (row % 2)
    return row, shifted // SCALE, shifted % SCALE, ys % SCALE


def per_scale(mask, values, xs, ys):
    """Gives all texels of a scale the value at its middle, which keeps marks on the net crisp."""
    row, column, _, _ = scales(xs, ys)
    my = np.clip(row * SCALE + SCALE // 2, 0, HEIGHT - 1)
    mx = np.clip(column * SCALE + SCALE // 2 - (SCALE // 2) * (row % 2), 0, WIDTH - 1)
    return np.where(mask[my, mx], values[my, mx], values)


def glitter(d, h, row, column, cx, cy):
    """Strength 0..1 of the shining scales. Each is a cluster of one to four texels in the middle of its scale."""
    chance, size, tone = (paintkit.cell_random(column, row, seed) for seed in (41, 42, 43))
    low = np.interp(d, *RED_EDGE)
    high = np.interp(d, [1.0, 1.5, 2.2, 2.6, 3.0, 3.4], [0.56, 0.62, 0.54, 0.40, 0.29, 0.27])
    rise = np.clip((h - low) / (high - low), -1, 2)
    likely = np.interp(rise, [-0.45, -0.10, 0.20, 0.45, 0.72, 1.0, 1.15], [0.0, 0.20, 0.50, 0.60, 0.42, 0.10, 0.0])
    likely = likely * np.interp(d, [0.98, 1.12, 1.4, 2.4, 3.1, 3.42, 3.5], [0.35, 0.80, 1.0, 1.0, 0.75, 0.62, 0.0]) * (0.62 + 0.76 * noise(d * 5, h * 5, 44))
    lit = chance < likely
    wide, tall = size > 0.24, (size > 0.40) | (size < 0.14)
    left, high_up = (np.floor(paintkit.cell_random(column, row, seed) * 2) for seed in (46, 47))  # off the middle, so that the marks do not stand in ranks
    across, down = cx - left, cy - high_up
    spot = ((across == 0) | ((across == 1) & wide) | ((cx > 0) & (size > 0.93))) & ((down == 0) | ((down == 1) & tall))
    return lit * spot * (0.82 + 0.18 * tone), lit, tone


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = y - LIFT + PITCH * d
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, column, cx, cy = scales(xs, ys)
    sd, sh, st = (per_scale(mask, values, xs, ys) for values in (d, h, t))

    colour = ramp(np.clip(t + 0.05 * (noise(d * 3, t * 7, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # the sheen: blue-green along the middle of the flank, a little olive above
    sheen = noise(d * 1.6 + 2, h * 2.6, 2)
    colour = mix(colour, (112, 176, 172), 0.42 * step(0.42, 0.75, sheen) * step(0.24, 0.42, t))
    colour = mix(colour, (168, 176, 152), 0.34 * step(0.50, 0.22, sheen) * step(0.22, 0.40, t))
    # behind, along the anal fin and on the tail stalk, the fish is darker
    colour = mix(colour, (92, 112, 118), 0.42 * step(2.2, 3.0, d) * step(0.62, 0.95, t))

    # Throat, breast and belly, turning grey scale by scale at the upper edge
    edge = np.interp(sd, *RED_EDGE) + 0.09 * (noise(sd * 4, sh * 4, 3) - 0.5) + 0.07 * (paintkit.cell_random(column, row, 4) - 0.5)
    red = step(0.085, -0.075, sh - edge)
    fade = step(3.0, 2.3, sd)
    depth = np.clip((edge - h) / 0.42, 0, 1)
    colour = mix(colour, ramp(depth, *RED), 0.97 * red * fade)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.6, 1.5, 2.5, 3.5, 4.5, 5.0, 5.6, 6.0, 6.6, 7.0], [0.86, 0.94, 1.0, 1.02, 1.04, 1.03, 1.04, 1.06, 1.05, 1.02, 0.94])[..., None]
    # Small scales: a darker rim behind and below each.
    rim = (cx == 3) | ((cy == 3) & (cx != 1))
    chance = paintkit.cell_random(column, row, 5)
    soft = 1 - 0.45 * step(0.4, 1.0, red)
    colour *= (1 + soft * (0.035 - 0.10 * rim + 0.09 * (chance - 0.5)))[..., None]

    # The glitter. A calm lighter tone under it keeps the flank silver from afar.
    shine, lit, tone = glitter(sd, sh, row, column, cx, cy)
    calm = st > 0.12 + 0.10 * step(2.5, 3.0, sd)  # none on the ridge of the back
    shine, lit = shine * calm, lit & calm
    colour = mix(colour, (196, 212, 202), 0.22 * lit * ~rim * (1 - red))
    warm = step(0.30, -0.02, sh - edge)
    light = np.where((tone < 0.30 + 0.5 * step(1.6, 0.9, sd))[..., None], GOLD, SILVER)
    light = np.where((paintkit.cell_random(column, row, 45) < 0.80 * warm)[..., None], COPPER, light)
    colour = mix(colour, light, shine)

    # lateral line, a faint row of darker pores
    line = np.interp(d, [1.0, 1.4, 2.0, 2.6, 3.0, 3.4], [0.36, 0.34, 0.27, 0.21, 0.185, 0.18])
    colour *= (1 - 0.13 * (np.abs(h - line) < 0.0065) * (cx < 2) * (d > 1.05))[..., None]
    # a dark line where fins stand on the body, and the flesh of the tail runs out into the dark fin
    near_back, near_belly = top(d) - y, y - bot(d)
    colour *= (1 - 0.30 * (near_back < 0.022) * (k < 1) * (d > DORSAL[0]) * (d < DORSAL[1]))[..., None]
    colour = mix(colour, (96, 48, 46), 0.55 * step(0.055, 0.0, near_belly) * (k > 6) * (d > ANAL[0]) * (d < ANAL[1] + 0.02))
    into = step(3.33, 3.47, d + 0.05 * (noise(y * 26, d * 6, 8) - 0.5))
    colour = mix(colour, SMOKE, 0.9 * into * (shine < 0.5))
    # dark sheen on the shoulder, shadow under the gill cover
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (70, 84, 98), 0.40 * step(0.55, 0.0, behind) * step(2.2, 3.0, k) * step(4.8, 3.6, k) * (shine < 0.5))
    colour *= (1 + 0.16 * step(1.0, 0.7, behind) * step(0.95, 1.05, k) * step(2.6, 1.9, k))[..., None]  # evens out a facet that looks forward
    colour *= (1 - 0.46 * step(0.20, 0.02, behind) * step(1.6, 2.6, k) * step(7.0, 6.2, k))[..., None]
    # the pit of the pectoral fin
    colour *= (1 - 0.40 * step(1.0, 0.5, np.hypot((d - PECTORAL_AT[0] - 0.02) / 0.075, (h - PECTORAL_AT[1]) / 0.075)) * (ring > GILL_RING + 1))[..., None]

    head = paint_head(mask, x, d, h, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, h, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


CHEEK_EDGE = [(0.335, -0.030), (0.410, -0.150), (0.500, -0.222), (0.605, -0.252), (0.700, -0.225), (0.775, -0.145), (0.832, -0.030), (0.866, 0.100), (0.876, 0.250)]  # the bony cheek, below and behind
PREOPERCLE_EDGE = [(0.775, -0.145), (0.745, -0.250), (0.715, -0.320)]  # runs on down from it
UPPER_LIP = [(0.128, 0.098), (0.190, 0.068), (0.310, -0.035), (0.350, -0.075)]


def paint_head(mask, x, d, h, k, ring, t, xs, ys, look=ADULT):
    """Naked bone plates in steel grey with a dull sheen of olive and gold; lower cheek and throat red. No glitter."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh, bw = block(d), block(h), block(x)
    # colour by height below the forehead, so that the snout is not painted by its own short girth
    crown = np.interp(d, [0.10, 0.19, 0.31, 0.45, 0.62, 0.90, 1.10], [0.30, 0.40, 0.51, 0.61, 0.70, 0.80, 0.86])
    fall = np.clip((crown - h) / 1.15, 0, 1)
    fall = np.where(k < 2.2, np.minimum(fall, t * 0.95 + 0.03), fall)
    head = ramp(np.clip(fall + 0.05 * (noise(d * 5, h * 5 + x * 3, 11) - 0.5), 0, 1), *look.crown)
    head *= (1 + 0.08 * (noise(bd * 14, bh * 14 + bw * 9, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # relief: the big cheek plate bulges under the eye and falls to its lower and rear edge
    side = step(1.7, 2.4, k)
    low = np.interp(d, [p[0] for p in CHEEK_EDGE], [p[1] for p in CHEEK_EDGE])
    cheek = side * (h > low) * (d < 0.876) * (h < 0.34)
    cover = side * ((h <= low) | (d >= 0.876)) * (h < 0.42) * (d > 0.70)
    gold = noise(bd * 6, bh * 6, 14)
    head = mix(head, (158, 156, 110), 0.55 * look.plates * cheek * step(0.42, 0.72, gold) * step(0.20, 0.02, h))
    head = mix(head, (128, 164, 170), 0.45 * look.plates * cheek * step(0.55, 0.30, gold))
    head *= (1 + 0.12 * cheek * step(0.24, 0.04, np.hypot(d - 0.60, (h - 0.00) * 0.9)))[..., None]

    # lower cheek, throat and gill membranes are red
    edge = np.interp(bd, *look.edge) + 0.06 * (noise(bd * 7, bh * 7, 15) - 0.5)
    red = step(0.075, -0.060, bh - edge)
    head = mix(head, ramp(np.clip((edge - h) / 0.30, 0, 1), *look.red), 0.96 * red)

    # edges of the plates: a dark crease with a lighter rim before it
    for points, strength in ((CHEEK_EDGE, 0.36), (PREOPERCLE_EDGE, 0.36)):
        head *= (1 - strength * line(d, h, points, 0.006) * side)[..., None]
        head = mix(head, np.minimum(head * 1.22 + 8, 255), 0.75 * line(d + 0.018, h - 0.012, points, 0.005) * side)
    # the gill cover: plain grey with a dark sheen, a darker band of skin along its edge
    head = mix(head, (84, 100, 118), 0.42 * look.plates * cover * (1 - red) * step(0.40, 0.60, noise(bd * 5, bh * 4, 16)))
    head = mix(head, (166, 168, 128), 0.45 * look.plates * cover * (1 - red) * line(bd, bh, [(0.965, 0.22), (0.985, 0.04)], 0.018, 0.02))
    band = step(GILL_RING - 0.26, GILL_RING - 0.20, ring) * step(1.6, 2.2, k) * step(6.6, 6.0, k)
    head = mix(head, np.where((red > 0.5)[..., None], (158, 52, 38), (62, 78, 98)), 0.78 * look.plates * band)
    head = mix(head, np.where((red > 0.5)[..., None], (232, 112, 72), (142, 162, 178)), 0.70 * step(GILL_RING - 0.075, GILL_RING - 0.05, ring) * step(1.6, 2.2, k) * step(6.8, 6.2, k))
    # border of the naked skull towards the scaled nape
    head *= (1 - 0.24 * step(GILL_RING - 0.30, GILL_RING - 0.05, ring) * step(2.1, 1.5, k))[..., None]

    # The eye sits in a shallow socket with a dark shade above and below it: the upright bar through the eye.
    away = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    bar = step(0.085, 0.035, np.abs(d - EYE["d"] - 0.10 * (h - EYE["h"]))) * step(0.46, 0.36, h) * step(0.02, 0.10, h) * (k > 1.4)
    head = mix(head, (58, 70, 88), 0.52 * look.plates * bar)
    head = mix(head, (54, 64, 82), 0.62 * look.plates * step(1.34, 1.12, away) * (k > 1.6))
    # nostril: a dark hole with a pale flap before it, on the side of the snout
    hole, flap = (np.sqrt((d - at[0]) ** 2 + (x - at[1]) ** 2 + (h - at[2]) ** 2) / size for at, size in (((0.226, 0.104, 0.375), 0.017), ((0.203, 0.096, 0.355), 0.019)))
    head = mix(head, (168, 184, 198), 0.60 * (flap < 1))
    head = mix(head, (24, 26, 36), 0.92 * (hole < 1))

    # The upper lip: a pale fleshy rim along the edge of the mouth, set off by a crease, running out at the maxilla.
    away, along = paintkit.polyline_distance(d, h, UPPER_LIP)
    reach = np.interp(along, [0.0, 0.7, 1.0], [0.044, 0.050, 0.024])
    lip = (k > 2.9) * (ring < MOUTH_RING + 0.5)
    head = mix(head, ramp(away / reach, [0.0, 0.25, 0.6, 1.0], [(96, 104, 118), (146, 164, 176), (166, 186, 196), (128, 148, 164)]), 0.88 * lip * (away < reach))
    head *= (1 - 0.34 * lip * (away >= reach) * step(0.022, 0.010, away - reach))[..., None]
    return head


def paint_jaw(attrs, look=ADULT):
    """The heavy lower jaw: thick pale grey-blue lip, a dark fold under it, the chin red."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = y - LIFT + PITCH * d
    colour = ramp(k, [1.0, 1.25, 1.8, 2.2, 2.6, 3.0], [(80, 86, 102), (118, 135, 150), (144, 163, 176), (134, 153, 167), (112, 128, 142), (98, 108, 120)])
    colour *= (1 + 0.10 * (noise(d * 13, k * 4 + x * 9, 6) - 0.5))[..., None]
    colour = mix(colour, look.behind_lips, 0.80 * step(0.27, 0.42, d))  # behind the lips it is as the cheek
    edge = np.interp(d, *look.edge) + 0.035 * (noise(d * 9, x * 12 + k, 7) - 0.5)
    red = step(0.030, -0.035, h - edge)
    colour = mix(colour, ramp(np.clip((edge - h) / 0.22, 0, 1), *look.red), 0.96 * red)
    fold = step(0.030, 0.008, np.abs(h - edge - 0.012))
    colour = mix(colour, (104, 54, 52), 0.50 * fold)
    return mix(colour, (96, 44, 40), 0.35 * step(0.36, 0.46, d))


def paint_teeth(attrs):
    """A row of broad, pointed triangles that touch at their bases."""
    run, rise = attrs[..., 0] * TEETH_A_SIDE, attrs[..., 1]
    across = np.abs(run - np.floor(run) - 0.5) * 2
    colour = ramp(rise, [0.0, 0.3, 1.0], [(214, 204, 186), (240, 238, 228), (255, 255, 250)])
    colour *= (1 - 0.14 * (across > 0.72))[..., None]
    return colour, rise < 1.02 - 0.98 * across


def paint_eye(attrs, look=ADULT):
    """Silver ring turning red to front and back, round black pupil, a dark upright shade through it, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.broadcast_to(np.array(look.eye[0], float), (*a.shape, 3)).copy()
    colour = mix(colour, look.eye[1], 0.95 * (radius < 0.60))
    colour = mix(colour, (66, 34, 40), 0.72 * step(0.40, 0.22, np.abs(a)) * (radius > 0.46))
    colour = np.where((radius < 0.47)[..., None], (10, 10, 16), colour)
    colour = np.where((radius > 0.80)[..., None], ramp(b, [-0.9, 0.0, 0.9], [(176, 194, 204), (152, 172, 186), (120, 140, 158)]), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.20)) < 0.095)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0055):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin; the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def frayed(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_dorsal(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(62, 68, 82), (74, 80, 92), (92, 96, 102), (70, 72, 80)])
    colour = mix(colour, (44, 48, 60), 0.70 * step(0.16, 0.04, m.position))
    colour *= (1 + 0.12 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.22 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (160, 162, 158), 0.55)
    return colour, frayed(m, 0.06)


def paint_anal(m, p, q, fin):
    """Black, with red at the root and in the lobe in front."""
    front = m.position  # 1 at the first ray
    colour = ramp(m.along, [0.0, 0.18, 0.42, 0.70, 1.0], [(196, 62, 40), (158, 52, 42), (78, 40, 46), (42, 34, 42), INK])
    colour = mix(colour, (206, 66, 42), 0.66 * step(0.62, 1.0, front) * step(1.0, 0.45, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 34, m.along * 4, 62) - 0.5))[..., None]
    colour = rays_of(m, colour, (150, 78, 66), 0.36)
    colour = mix(colour, INK, 0.85 * (edge_of(p, q, fin) < 0.026))
    return colour, frayed(m, 0.03)


def paint_caudal(m, p, q, fin):
    """Smoky, a little lighter in its middle, with a broad black rear edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.55, 1.0], [(78, 86, 96), (88, 94, 102), (92, 96, 102), (70, 72, 82)])
    colour = mix(colour, (52, 56, 68), 0.65 * step(0.78, 1.0, np.abs(m.position - 0.5) * 2))
    colour *= (1 + 0.12 * (noise(m.position * 40, m.along * 4, 63) - 0.5))[..., None]
    colour = rays_of(m, colour, (134, 138, 138), 0.42)
    colour = mix(colour, INK, 0.90 * step(0.105, 0.060, edge_of(p, q, fin)))
    return colour, frayed(m, 0.03)


def paint_pectoral(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(204, 78, 48), (170, 66, 50), (116, 60, 58), (78, 58, 64)])
    colour = mix(colour, (52, 44, 54), 0.75 * step(0.20, 0.04, m.position))
    colour = rays_of(m, colour, (178, 98, 84), 0.32, branch=0.62)
    return colour, frayed(m, 0.05)


def paint_pelvic(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(214, 66, 36), (218, 72, 42), (190, 62, 44)])
    colour = rays_of(m, colour, (242, 128, 88), 0.45)
    return colour, frayed(m, 0.05)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint_adipose(attrs):
    d, rise = attrs[..., 0], attrs[..., 1]
    colour = ramp(rise, [-0.02, 0.03, 0.09, 0.13], [(62, 70, 84), (70, 78, 92), (52, 56, 68), (36, 38, 48)])
    # a rounded lobe that leans back: the corners are cut away
    d = d - 0.35 * np.maximum(rise, 0)
    return colour, (np.hypot((d - 0.118) / 0.074, (rise - 0.056) / 0.058) < 1.0) | ((rise < 0.045) & (d > 0.045 + 0.4 * rise) & (d < 0.150))


# ---------------------------------------------------------------------------------------------
# The young, 3 to 8 cm: bright silver with round black spots, orange only on throat, breast and anal fin.

YOUNG = SimpleNamespace(
    crown=([0.00, 0.10, 0.22, 0.36, 0.52, 0.70, 1.00], [(92, 108, 134), (108, 126, 152), (142, 160, 182), (190, 206, 218), (222, 232, 234), (232, 236, 232), (232, 232, 226)]),
    red=([0.0, 0.35, 0.7, 1.0], [(255, 150, 86), (255, 118, 56), (252, 98, 44), (252, 104, 50)]),
    edge=([0.00, 0.25, 0.45, 0.70, 1.00, 1.30, 1.70, 2.10, 2.60, 3.00], [-0.100, -0.120, -0.120, -0.110, -0.24, -0.40, -0.55, -0.64, -0.72, -0.80]),
    eye=((222, 214, 190), (255, 240, 196)), plates=0.45, behind_lips=(214, 220, 218))
YOUNG_BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.28, 0.40, 0.55, 0.70, 0.85, 1.00],
                       [(84, 100, 128), (98, 116, 144), (134, 154, 178), (190, 208, 222), (226, 238, 242), (238, 247, 246), (240, 246, 242), (246, 247, 240), (250, 248, 238)])
SPOT = (34, 38, 52)


def young_spots():
    """Centres (d, h) and radii of the spots: staggered rows, each spot moved a little, so that none touch and yet no
    grid shows. Only whole spots: none on the ridge of the back, where the side view would draw them out, nor on the orange."""
    spots = []
    for row in range(11):
        for column in range(17):
            shift, rise, size = (float(paintkit.cell_random(np.array(column), np.array(row), seed)) for seed in (71, 72, 73))
            d = 1.14 + 0.205 * (column + 0.5 * (row % 2)) + 0.10 * (shift - 0.5)
            h = -0.60 + 0.150 * row + 0.070 * (rise - 0.5)
            radius = (0.026 + 0.018 * size) * np.interp(d, [1.1, 2.6, 3.3], [1.0, 0.95, 0.80])
            high, low = top(d) - LIFT + PITCH * d, max(bot(d) - LIFT + PITCH * d + 0.10, np.interp(d, *YOUNG.edge) + 0.10)
            if 1.14 < d < 3.24 and low < h < high - 0.13:
                spots.append((d, h, radius))
    return spots


YOUNG_SPOTS = young_spots()


def young_tail(d, h):
    """Colour of the tail at a place of the side view: a dark bar over the end of the flesh and the root of the fin. Skin and
    fin both take it from here, so that it runs on from one to the other."""
    bend = d + 0.10 * (h - (AXIS - LIFT + PITCH * 3.3)) ** 2
    return step(3.33, 3.38, bend) * step(3.55, 3.49, bend)


def paint_young_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = y - LIFT + PITCH * d
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, column, cx, cy = scales(xs, ys)
    colour = ramp(np.clip(t + 0.04 * (noise(d * 3, t * 7, 1) - 0.5), 0, 1), *YOUNG_BACK_TO_BELLY)
    # a calm sheen of blue and of warm white; the scattered glitter is the adult's
    sheen = noise(d * 1.4 + 2, h * 2.4, 2)
    flank = step(0.24, 0.42, t)
    colour = mix(colour, (200, 232, 242), 0.40 * step(0.50, 0.78, sheen) * flank)
    colour = mix(colour, (255, 248, 226), 0.35 * step(0.48, 0.22, sheen) * flank)
    edge = np.interp(d, *YOUNG.edge) + 0.05 * (noise(d * 4, h * 4, 3) - 0.5)
    red = step(0.10, -0.06, h - edge)
    colour = mix(colour, ramp(np.clip((edge - h) / 0.32, 0, 1), *YOUNG.red), 0.95 * red)
    # Form, as on the adult.
    colour *= np.interp(k, [0.0, 0.6, 1.5, 2.5, 3.5, 4.5, 5.0, 5.6, 6.0, 6.6, 7.0], [0.88, 0.95, 1.0, 1.02, 1.03, 1.02, 1.0, 1.0, 0.98, 0.96, 0.90])[..., None]
    rim = (cx == 3) | ((cy == 3) & (cx != 1))
    colour *= (1 - 0.045 * rim + 0.035 * (paintkit.cell_random(column, row, 5) - 0.5))[..., None]

    for at, height, radius in YOUNG_SPOTS:
        away = np.hypot(d - at, h - height)
        colour = mix(colour, SPOT, 0.82 * step(radius + 0.010, radius - 0.008, away) * (k > 0.5))

    near_back, near_belly = top(d) - y, y - bot(d)
    colour *= (1 - 0.30 * (near_back < 0.022) * (k < 1) * (d > DORSAL[0]) * (d < DORSAL[1]))[..., None]
    colour = mix(colour, YOUNG.red[1][1], 0.75 * step(0.075, 0.01, near_belly) * (k > 6) * (d > ANAL[0]) * (d < ANAL[1] + 0.02))
    colour = mix(colour, SPOT, 0.90 * young_tail(d, h))
    # shadow under the gill cover and in the pit of the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour *= (1 + 0.16 * step(1.0, 0.7, behind) * step(0.95, 1.05, k) * step(2.6, 1.9, k))[..., None]
    colour *= (1 - 0.38 * step(0.20, 0.02, behind) * step(1.6, 2.6, k) * step(7.0, 6.2, k))[..., None]
    colour *= (1 - 0.30 * step(1.0, 0.5, np.hypot((d - PECTORAL_AT[0] - 0.02) / 0.075, (h - PECTORAL_AT[1]) / 0.075)) * (ring > GILL_RING + 1))[..., None]
    head = paint_head(mask, x, d, h, k, ring, t, xs, ys, YOUNG)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_young_dorsal(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(92, 104, 126), (106, 116, 134), (92, 100, 116), (54, 58, 72)])
    return rays_of(m, colour, (172, 182, 190), 0.45), frayed(m, 0.06)


def paint_young_anal(m, p, q, fin):
    """Orange, with a narrow dark edge."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(255, 138, 60), (255, 118, 44), (246, 98, 40)])
    colour = rays_of(m, colour, (255, 176, 104), 0.40)
    return mix(colour, (52, 40, 48), 0.88 * (edge_of(p, q, fin) < 0.034)), frayed(m, 0.03)


def paint_young_caudal(m, p, q, fin):
    """Clear, which on a skin without half tones is a pale grey, between the dark bar at its root and its dark edge."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(196, 208, 216), (212, 222, 226), (198, 208, 214)])
    colour = rays_of(m, colour, (160, 174, 186), 0.45)
    colour = mix(colour, SPOT, 0.90 * young_tail(p, q - LIFT + PITCH * p))
    return mix(colour, SPOT, 0.92 * step(0.100, 0.075, edge_of(p, q, fin))), frayed(m, 0.03)


def paint_young_pectoral(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(255, 146, 72), (252, 164, 104), (238, 190, 150)])
    return rays_of(m, colour, (255, 206, 160), 0.40, branch=0.62), frayed(m, 0.05)


def paint_young_pelvic(m, p, q, fin):
    colour = ramp(m.along, [0.0, 1.0], [(255, 140, 66), (250, 162, 100)])
    return rays_of(m, colour, (255, 200, 150), 0.40), frayed(m, 0.05)


YOUNG_FIN_PAINTERS = {"dorsal": paint_young_dorsal, "anal": paint_young_anal, "caudal": paint_young_caudal, "pectoral": paint_young_pectoral, "pelvic": paint_young_pelvic}


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    look = YOUNG if young else ADULT
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_young_skin if young else paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs, look))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 62, 58)), ("gills", (54, 34, 40)), ("crease", (92, 106, 130) if young else (52, 60, 78))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("eye", lambda attrs: paint_eye(attrs, look)), ("upper_teeth", paint_teeth), ("lower_teeth", paint_teeth), ("adipose", paint_adipose)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, shown = painter(attrs)
        colour[mask], alpha[mask] = part[mask], shown[mask]
    for name, painter in (YOUNG_FIN_PAINTERS if young else FIN_PAINTERS).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    def fold(clip, above, below):
        """Lowers the dorsal and anal fins to the given shares of their height."""
        clip.hold("dorsal_fin_2", "scale", (1, above, 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering in the shoal: the small pectorals fan, the tail holds the fish in place, it breathes.
    idle = animkit.Clip(2.5, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 17 * animkit.sine(phase, 5, l)), s * 10 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * 5 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.8 beats a second. The high front stays stiff, the wave runs through the rear half.
    swim = animkit.Clip(0.56, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 6.0, 60), ("tail", 10.0, 115), ("caudal_fin", 14.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 + 3 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 3))
    fold(swim, 0.90, 0.95)
    clips["swim"] = swim

    # Fleeing: seven beats a second, wider and with all of the tail, the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.14, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.5, 60), ("tail", 17.0, 115), ("caudal_fin", 21.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 12, 0))
    fold(dart, 0.45, 0.80)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch, snapping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.65 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 14 * max(0.0, animkit.sine(phase, 3, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.75, 0.90)
    clips["flop"] = flop

    # Holds the mouth open, the lower jaw down and a little forward; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    gape.hold("jaw", "position", (0, 0, -0.03))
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
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
