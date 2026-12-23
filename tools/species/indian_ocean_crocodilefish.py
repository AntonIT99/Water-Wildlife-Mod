"""Indian Ocean crocodilefish (Papilloculiceps longiceps): model, texture and animations.

    python tools/species/indian_ocean_crocodilefish.py            writes the three asset files
    python tools/species/indian_ocean_crocodilefish.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the tip of the lower jaw to
the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the ground the
fish lies on. Its underside is flat and touches the ground from chin to tail.

Proportions are measured on four photographs of living fish from straight above and one from the side: head to
the edge of the gill cover 28 % of the total length and 20.5 % wide there, eyes at 13 %, body 17 % wide and 10 %
high under the first dorsal fin, tail stalk 4 % wide, tail fin from 83 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "indian_ocean_crocodilefish"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 100
MOUTH_DENSITY = 26
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.20, 0.735, 0.000, 0.680),
    (2.60, 0.795, 0.000, 0.685),
    (3.20, 0.810, 0.000, 0.670),
    (4.00, 0.750, 0.045, 0.570),
    (4.80, 0.650, 0.060, 0.435),
    (5.75, 0.525, 0.060, 0.285),
    (6.30, 0.475, 0.095, 0.185),
    (6.65, 0.470, 0.110, 0.140),
    (7.00, 0.480, 0.110, 0.110),
])
JOINTS = (4.00, 5.75, 6.65)         # body | rear | tail | caudal fin
AXIS = 0.29                         # height of the middle of the tail
# Cross-sections of the trunk: for the points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Widest low down, flat below.
BODY_SHAPE = [(0.40, 0.022), (0.74, 0.140), (0.94, 0.390), (1.00, 0.720), (0.91, 0.950), (0.50, 1.000)]
TAIL_SHAPE = [(0.42, 0.030), (0.76, 0.150), (0.96, 0.370), (1.00, 0.640), (0.84, 0.900), (0.45, 1.000)]
POINTS = 8      # of a half ring
EDGE = 5        # index of the lower edge of the flank: the lip on the rings of the upper jaw, whose later points are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is the profile of the snout on the
# plane of symmetry. Point 1 is the bony ridge beside the hollow between the eyes, point 3 the ridge
# under the eye, point 4 the edge of the cheek.
HEAD = [
    [(0.215, 0.000, 0.385), (0.170, 0.000, 0.375), (0.140, 0.000, 0.355), (0.118, 0.000, 0.330), (0.108, 0.000, 0.296),
     (0.125, 0.000, 0.262), (0.170, 0.000, 0.275), (0.220, 0.000, 0.290)],
    [(0.250, 0.000, 0.400), (0.240, 0.085, 0.400), (0.215, 0.158, 0.378), (0.186, 0.208, 0.342), (0.168, 0.232, 0.297),
     (0.184, 0.222, 0.256), (0.220, 0.100, 0.278), (0.240, 0.000, 0.295)],
    [(0.460, 0.000, 0.430), (0.460, 0.118, 0.449), (0.448, 0.225, 0.414), (0.435, 0.306, 0.350), (0.418, 0.361, 0.280),
     (0.418, 0.347, 0.228), (0.430, 0.175, 0.257), (0.440, 0.000, 0.277)],
    [(0.780, 0.000, 0.465), (0.780, 0.130, 0.515), (0.780, 0.270, 0.462), (0.780, 0.395, 0.352), (0.775, 0.480, 0.232),
     (0.770, 0.468, 0.165), (0.780, 0.240, 0.215), (0.780, 0.000, 0.235)],
    # behind the corner of the mouth, through the middle of the eye: the last points are the throat
    [(1.040, 0.000, 0.500), (1.040, 0.120, 0.580), (1.040, 0.330, 0.505), (1.030, 0.470, 0.360), (1.000, 0.565, 0.195),
     (0.960, 0.545, 0.080), (0.980, 0.300, 0.030), (1.000, 0.000, 0.022)],
    [(1.360, 0.000, 0.560), (1.360, 0.160, 0.612), (1.360, 0.360, 0.545), (1.360, 0.545, 0.385), (1.360, 0.670, 0.190),
     (1.350, 0.640, 0.055), (1.350, 0.350, 0.000), (1.350, 0.000, 0.000)],
    [(1.760, 0.000, 0.645), (1.760, 0.190, 0.690), (1.755, 0.420, 0.615), (1.745, 0.640, 0.430), (1.730, 0.785, 0.200),
     (1.710, 0.745, 0.050), (1.710, 0.400, 0.000), (1.710, 0.000, 0.000)],
    # the edge of the gill cover, in a rounded lobe
    [(2.260, 0.000, 0.740), (2.250, 0.220, 0.765), (2.290, 0.475, 0.690), (2.240, 0.705, 0.480), (2.060, 0.820, 0.215),
     (1.960, 0.765, 0.048), (2.000, 0.420, 0.000), (2.050, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.060, 0.090, 0.130, 0.090, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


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
    low = np.array(STEP) > 0
    shoulder = head[-1] - np.stack([STEP, 0.030 * low * (np.arange(POINTS) < 4), 0.006 * low], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.10, 0.15, 0.22, 0.27, 0.28, 0.24, 0.16, 0.10)
    return [
        *head,
        shoulder,
        section([2.66, 2.66, 2.68, 2.68, 2.62, 2.54, 2.50, 2.50], BODY_SHAPE),
        section(3.24, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.86, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 11, 13, 14

# The eye: a turret that looks sideways and up out of the head.
EYE = dict(d=1.000, x=0.258, y=0.522, radius=0.160)
EYE_NORMAL = np.array([0.74, 0.65, -0.16]) / np.linalg.norm([0.74, 0.65, -0.16])
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw: a trough that reaches beyond the upper one all round. Ring 0 is the profile on the plane of
# symmetry. Points: middle of the floor, inner edge of the lip, its outer roll, side of the chin, middle of the chin.
JAW = [
    [(0.200, 0.000, 0.165), (0.066, 0.000, 0.282), (0.000, 0.000, 0.205), (0.050, 0.000, 0.085), (0.140, 0.000, 0.045)],
    [(0.230, 0.000, 0.150), (0.114, 0.210, 0.278), (0.052, 0.250, 0.198), (0.112, 0.214, 0.076), (0.230, 0.000, 0.036)],
    [(0.400, 0.000, 0.123), (0.372, 0.364, 0.254), (0.335, 0.414, 0.173), (0.360, 0.352, 0.054), (0.400, 0.000, 0.023)],
    [(0.800, 0.000, 0.090), (0.770, 0.482, 0.196), (0.770, 0.528, 0.124), (0.780, 0.450, 0.030), (0.800, 0.000, 0.014)],
    [(1.160, 0.000, 0.090), (1.120, 0.500, 0.130), (1.120, 0.545, 0.100), (1.120, 0.460, 0.070), (1.160, 0.000, 0.060)],
]
JAW_PIVOT = np.array([0.0, 0.130, z(1.080)])
GAPE = 14  # degrees of a strike: the fish lies on the ground, which leaves little room below the jaw

# Where each part lies on the texture: its top left corner. The skin holds the whole back, left and right of
# the middle line, and below it one half of the underside.
LAYOUT = {"skin": (2, 2), "pelvic": (424, 2), "pectoral": (426, 121), "eye": (376, 150), "dorsal_1": (2, 203), "dorsal_2": (105, 203),
          "caudal": (220, 203), "jaw": (311, 203), "anal": (396, 203), "palate": (396, 230), "floor": (424, 230),
          "gills": (456, 232), "papilla": (464, 232), "flap": (484, 232), "point": (400, 2)}
PATCH = 6  # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 9
PELVIC_RAYS = 11    # a spine and five rays, which split in two
ANAL_FOLD = 0.15   # the anal fin is laid flat under the fish; swimming spreads it again


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y), for the paired ones (x, -d)."""
    # One short spine standing alone, then eight that carry the high dark sail.
    bases = [2.44, *np.linspace(2.74, 3.86, SPINES - 1)]
    lengths = [0.17, 0.50, 0.66, 0.68, 0.62, 0.53, 0.42, 0.31, 0.20]
    angles = np.radians([20, 14, 22, 30, 37, 43, 48, 53, 58])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    bases = np.linspace(4.14, 5.62, 11)
    lengths = np.interp(np.arange(11), [0, 2, 10], [0.46, 0.50, 0.38])
    angles = np.radians(np.linspace(26, 52, 11))
    dorsal_2 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    bases = np.linspace(4.16, 5.64, 11)
    lengths = np.interp(np.arange(11), [0, 2, 10], [0.32, 0.38, 0.34])
    angles = np.radians(np.linspace(32, 58, 11))
    anal = [((b, 0.0), (b + l * np.sin(a), -l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]

    # Tail fin: its edge nearly straight, with rounded corners, the lower lobe spread along the ground.
    tips = along_contour([(7.40, 0.055), (7.74, 0.045), (7.93, 0.085), (7.985, 0.24), (8.00, 0.42), (7.985, 0.60), (7.92, 0.755), (7.76, 0.835), (7.50, 0.815)], 13)
    caudal = [((6.70, AXIS + 0.165 * s), tuple(t)) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins, seen from above. The leading ray comes first.
    share = np.linspace(0, 1, 19)
    turn = np.radians(np.interp(share, [0, 1], [8, 76]))
    reach = np.interp(share, [0.0, 0.12, 0.35, 0.65, 0.85, 1.0], [0.70, 0.86, 0.95, 0.94, 0.82, 0.62])
    pectoral = []
    for s, a, r in zip(share, turn, reach):
        x, d = 0.690 - 0.05 * s, 2.12 + 0.30 * s
        pectoral.append(((x, -d), (x + r * np.cos(a), -d - r * np.sin(a))))
    tips = along_contour([(1.22, 2.90), (1.42, 3.06), (1.52, 3.34), (1.44, 3.72), (1.22, 4.04), (0.94, 4.26), (0.66, 4.34)], PELVIC_RAYS)
    pelvic = [((0.52 - 0.10 * s, -2.56 - 0.38 * s), (x, -d)) for s, (x, d) in zip(np.linspace(0, 1, PELVIC_RAYS), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 3, 5, 8], embed=0.07),
        "dorsal_2": Fin(dorsal_2, [0, 2, 6, 10], embed=0.07),
        "anal": Fin(anal[::-1], [0, 4, 8, 10], embed=0.10, pad=0.018),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8, 10, 12], embed=0.12),
        "pectoral": Fin(pectoral[::-1], [0, 3, 6, 9, 12, 15, 18], embed=0.10),
        "pelvic": Fin(pelvic[::-1], [0, 2, 4, 6, 8, 10], embed=0.06),
    }


def widen_front(flat, points, density):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(points[0])):
        dx, _, dz = points[1][k] - points[0][k]
        flat[0][k][0] = flat[1][k][0] - np.hypot(dx, dz) * density


def surface(loft, d, x):
    """Height of the back at a place seen from above."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 14), range(0, EDGE), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 0], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), x, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 1]))
    return best


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Single sheets of skin, width and height in units.
SHEETS = {"papilla": (0.20, 0.13), "flap": (0.30, 0.18), "point": (0.24, 0.12)}


def add_sheet(mesh, island, foot, tips, first, right=True, left=True):
    """A sheet standing on the two points `foot` and reaching to `tips`, on both sides of the fish."""
    span, height = SHEETS[island]
    corner = np.array(LAYOUT[island], float) + 1
    corners = [(foot[0], 0.0, 0.0), (foot[1], span, 0.0), (tips[1], span, height), (tips[0], 0.0, height)]
    for side in [s for s, wanted in ((1, right), (-1, left)) if wanted]:
        points = [np.asarray(p, float) * (side, 1, 1) for p, _, _ in corners]
        normal = np.cross(points[1] - points[0], points[3] - points[0])
        mesh.add(points, [corner + DENSITY * np.array([a, height - b]) for _, a, b in corners], outward=normal if normal[1] > 0 else -normal,
                 island=island, attrs=[(a, b) for _, a, b in corners], mirrored=side < 0 or not first)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.30, 0))
    body = model.bone("body", "root", (0, 0.30, z(3.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.74), z(2.74)))
    model.bone("dorsal_fin_2", "rear", (0, top(4.14), z(4.14)))
    model.bone("anal_fin", "rear", (0, 0.060, z(4.16)))
    for name, origin in (("pectoral", np.array([0.67, 0.18, z(2.30)])), ("pelvic", np.array([0.47, 0.05, z(2.74)]))):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    # The skin is unrolled from the middle of the back, which is a straight line on the texture.
    loft = Loft(rings(), DENSITY, anchor=0)
    for flat, ring in zip(loft.flat, loft.rings):
        flat[:, 1] += ring[0, 1] * DENSITY
    widen_front(loft.flat, loft.rings, DENSITY)
    ridge = LAYOUT["skin"][1] + max(flat[EDGE, 1] for flat in loft.flat)
    corner = np.array([LAYOUT["skin"][0] - min(flat[:EDGE + 1, 0].min() for flat in loft.flat), ridge])

    def other(uv):
        """The place on the left side of the back that mirrors one on the right."""
        return np.array([uv[0], 2 * ridge - uv[1]])

    def skin(mesh, points, flat, attrs, side, k, inside, borrowed=False):
        uvs = [uv + corner for uv in flat]
        above = k < EDGE
        if side < 0 and above:
            uvs = [other(uv) for uv in uvs]
        mesh.add(points, uvs, inside=inside, island="skin", attrs=[(side * a[0], *a[1:]) for a in attrs], mirrored=borrowed or (side < 0 and not above))

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.0)

    def inner(name, d, x):
        px, py = LAYOUT[name]
        return px + 1 + d * MOUTH_DENSITY, py + 1 + x * MOUTH_DENSITY

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= EDGE:  # palate and back of the mouth
            mesh.add(points, [inner("palate", a[2] + LENGTH / 2, a[0]) for a in attrs], outward=(0, -1, -0.3), island="palate",
                     attrs=[(a[0], a[2]) for a in attrs], mirrored=side < 0)
        elif i == GILL_RING:            # the edge of the gill cover
            if k == EDGE:
                skin(mesh, points, flat, attrs, side, k, axis(i, points), borrowed=True)
            elif 0 < k < EDGE:
                x, y = LAYOUT["gills"]
                patch = [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]
                mesh.add(points, patch, outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, k, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. The slim tail fin needs none below.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.82, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=0)
        sleeve.flat = [loft.flat[index] - (reach * DENSITY, 0), loft.flat[index]]
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, EDGE if mesh is caudal else POINTS - 1)):
            skin(mesh, points, flat, attrs, side, k, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    for flat in chin.flat:  # the lip is a straight line on the texture
        flat[:, 1] -= flat[1, 1]
    widen_front(chin.flat, chin.rings, DENSITY)
    chin_corner = np.array(LAYOUT["jaw"]) - np.min([flat[1:].min(axis=0) for flat in chin.flat], axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, [inner("floor", a[2] + LENGTH / 2, a[0]) for a in attrs], outward=(0, 1, 0), island="floor",
                    attrs=[(a[0], a[2]) for a in attrs], mirrored=side < 0)
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the head, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    lip = np.array([0.425, 0.185, z(0.700)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.350, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        corners = [np.array([0.480, 0.110, z(1.080)]), lip, folded]
        jaw.add([p * (side, 1, 1) for p in corners], [inner("floor", d, x) for d, x in ((0.95, 0.02), (0.60, 0.02), (0.60, 0.20))], outward=(side, 0, 0), island="floor", mirrored=True)

    # Eyes: a round, eight-sided turret.
    spot = np.array([EYE["x"], EYE["y"], z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - EYE_NORMAL * EYE_NORMAL[2])
    up = np.cross(back, EYE_NORMAL)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * EYE_NORMAL, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.050) for a in angles]
    bulge = [eye_point(EYE["radius"], a, 0.050) for a in angles]
    front = [eye_point(EYE["radius"] * 0.60, a, 0.125) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[lower[j], lower[(j + 1) % 8], upper[(j + 1) % 8], upper[j]] for lower, upper in ((outer, bulge), (bulge, front)) for j in range(8)]
        faces += [[front[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=EYE_NORMAL * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Skin flaps: a branched one on each eye, small points on the ridges of the crown, and the pale one under the cheek.
    crown = spot + up * EYE["radius"] * 0.62 + EYE_NORMAL * 0.060
    add_sheet(body, "papilla", [crown + (0.04, -0.01, -0.09), crown + (-0.03, -0.01, 0.11)], [crown + (0.05, 0.12, -0.08), crown + (-0.02, 0.12, 0.12)], True)
    first = True
    for d, x in ((1.40, 0.165), (1.80, 0.330), (2.12, 0.210)):
        foot = [np.array([x + 0.02, surface(loft, d, x + 0.02) - 0.02, z(d)]), np.array([x - 0.03, surface(loft, d + 0.22, x - 0.03) - 0.02, z(d + 0.22)])]
        add_sheet(body, "point", foot, [foot[0] + (0.04, 0.10, 0.05), foot[1] + (0.04, 0.10, 0.05)], first)
        first = False
    foot = [np.array([0.650, 0.075, z(1.44)]), np.array([0.710, 0.075, z(1.68)])]
    add_sheet(body, "flap", foot, [foot[0] + (0.15, -0.060, 0.05), foot[1] + (0.14, -0.060, 0.09)], True)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    parts["anal"].add_to(model.mesh("anal_fin"), corner=LAYOUT["anal"], island="anal", **{**midline, "origin": (0, 0.060, z(0)), "q_axis": (0, ANAL_FOLD, 0)})
    for side in ("right", "left"):
        # heights of the first (hind) and the last (front) ray, at the base and at the tip
        add_fan(model.mesh(f"pelvic_{side}"), parts["pelvic"], "pelvic", (0.050, 0.060), (0.045, 0.020), side == "left")
        add_fan(model.mesh(f"pectoral_{side}"), parts["pectoral"], "pectoral", (0.340, 0.150), (0.150, 0.060), side == "left")

    far_corners = [eye_point(EYE["radius"] * 0.92, a, 0.045)[:2] for a in np.radians([45, 135, 225, 315])]
    stretches = {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)}
    simplify = lambda tolerance: model.add_far(loft, corner, stretches, mouth=MOUTH_RINGS, lip=EDGE, eye=far_corners, keep=("caudal",), without=("jaw",), tolerance=tolerance)
    # Head and trunk get one more ridge along each side, or the cheek would face the ground and be darker than near by.
    # The slim hind parts do without it.
    simplify(0.012)
    slim = {name: model.far[name] for name in ("rear", "tail", "caudal_fin")}
    simplify(0.011)
    model.far.update(slim)
    # The left side of the back has texels of its own.
    for name in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[name].faces:
            if face.island == "skin" and np.mean([p[0] for p in face.points]) < 0:
                sector = [locate(loft, uv - corner) for uv in np.asarray(face.uvs)]
                if min(sector) < EDGE:
                    face.uvs = [tuple(other(uv)) for uv in np.asarray(face.uvs)]
    # The jutting lower jaw makes the outline of the snout, so its lip stays.
    far = model.far["jaw"]
    for i, j in ((0, 1), (1, 3)):
        for k, m in ((1, 2), (2, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.3, 1.0 if k == 1 else -0.6, -0.5), island="jaw", mirrored=True)
        for side in (1, -1):
            corners = [(i, 0), (j, 0), (j, 1), (i, 1)]
            places = [chin.rings[a][b] for a, b in corners]
            far.add([p * (side, 1, 1) for p in places], [inner("floor", p[2] + LENGTH / 2, p[0]) for p in places], outward=(0, 1, 0), island="floor", mirrored=True)
    UNROLLED[:] = loft.flat
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


def locate(loft, flat):
    """The index around the ring of the point that lies at this place of the unrolled skin."""
    distance = np.array([np.abs(ring - flat).sum(axis=1) for ring in loft.flat])
    return int(np.unravel_index(np.argmin(distance), distance.shape)[1])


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


def add_fan(mesh, fin, island, bases, tips, left):
    """A paired fin spread over the ground: drawn as seen from above, it falls from the height of its base to that of its tip."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    last = len(fin.rays) - 1

    def place(ray, pq):
        base, tip = fin.rays[ray]
        way = tip - base
        out = np.dot(np.asarray(pq) - base, way) / np.dot(way, way)
        low, high = (np.interp(ray / last, [0, 1], heights) for heights in (tips, bases))
        return np.array([pq[0], max(0.012, high + (low - high) * out), z(-pq[1])])

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT[island]) for _, pq in corners],
                 outward=(0, 1, 0), island=island, attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SAND = (193, 185, 164)       # the ground colour of the back
SAND_LIGHT = (218, 212, 195)
SAND_DIM = (164, 154, 130)
OLIVE = (126, 115, 84)
BROWN = (118, 102, 76)
DARK = (72, 61, 47)
BLACK = (41, 36, 32)
OCHRE = (158, 122, 62)
WHITE = (240, 236, 222)


def rough(a, b, seed, fine=5.0):
    """Noise of two sizes about 0, for ragged edges."""
    return 0.65 * (noise(a * fine, b * fine, seed) - 0.5) + 0.35 * (noise(a * fine * 2.4, b * fine * 2.4, seed + 1) - 0.5)


def fractal(a, b, seed, fine):
    """Rough noise about 0.5, of three sizes: the larger shapes with ragged edges and crumbs beside them."""
    return 0.5 + 0.55 * (noise(a * fine, b * fine, seed) - 0.5) + 0.32 * (noise(a * fine * 2.3 + 7, b * fine * 2.3, seed + 1) - 0.5) + 0.17 * (noise(a * fine * 5.1, b * fine * 5.1 + 3, seed + 2) - 0.5)


def blotch(d, s, at, size, seed, fray=0.9, soft=0.10):
    """Strength 0..1 of a patch with a ragged edge."""
    far = np.hypot((d - at[0]) / size[0], (s - at[1]) / size[1]) + fray * rough(d, s, seed)
    return step(1.0 + soft, 1.0 - soft, far)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ridge = LAYOUT["skin"][1] + max(flat[EDGE, 1] for flat in UNROLLED)
    s = (ys + 0.5 - ridge) / DENSITY   # distance from the middle of the back along the skin, positive on the right
    bd, bs = d, s
    below = step(EDGE - 0.25, EDGE + 0.15, k)
    flank = step(2.2, 3.6, k)
    girth = np.interp(ring, np.arange(len(UNROLLED)), [flat[EDGE, 1] / DENSITY for flat in UNROLLED])
    out = np.abs(s) / girth   # 0 on the middle of the back, 1 at the lower edge of the flank
    bout = out

    # Ground: sand, with wide lighter and dimmer areas, made of grains of one or two texels.
    cloud = noise(bd * 1.7 + 3, bs * 2.1 + 9, 1)
    colour = mix(np.broadcast_to(np.array(SAND, float), (*mask.shape, 3)), SAND_LIGHT, 0.55 * step(0.48, 0.76, cloud))
    colour = mix(colour, SAND_DIM, 0.55 * step(0.48, 0.24, cloud))
    colour = mix(colour, SAND_LIGHT, 0.35 * flank)
    fine, middling = noise(bd * 30, bs * 30, 3), noise(bd * 13 + 5, bs * 13, 4)
    grain = 0.5 * fine + 0.5 * middling + 0.16 * (noise(bd * 4.5, bs * 4.5, 5) - 0.5) + 0.05 * step(0.72, 0.95, bout)
    colour = mix(colour, SAND_DIM, 0.62 * step(0.52, 0.55, grain))
    colour = mix(colour, OLIVE, 0.50 * step(0.60, 0.63, grain))
    colour = mix(colour, SAND_LIGHT, 0.70 * step(0.44, 0.41, grain))

    # Saddles: loose clusters of small ragged blotches, dense along the middle of the back beside the fins and
    # thinning out down the flanks. The pair under the first dorsal fin is the darkest.
    field = np.zeros(mask.shape)
    for at, wide, reach, strength in ((2.50, 0.17, 0.40, 0.62), (3.02, 0.18, 0.46, 0.96), (3.54, 0.19, 0.50, 0.98), (4.44, 0.17, 0.60, 0.70),
                                      (5.04, 0.24, 0.74, 0.78), (5.62, 0.16, 0.72, 0.72), (6.24, 0.14, 0.95, 1.05)):
        way = (bd - at - 0.14 * bout) / wide    # it bends backwards on the flank
        field = np.maximum(field, strength * step(1.70, 0.40, np.hypot(way, bout / reach * 0.9)))
        # a few weaker blotches above the lower edge of the flank
        field = np.maximum(field, 0.60 * strength * step(1.70, 0.35, np.hypot(way * 0.9, (bout - 0.84) / 0.17)) * (at > 2.6))
    ground = 0.36 * noise(bd * 6.5, bs * 6.5, 23) + 0.40 * noise(bd * 13, bs * 13, 24) + 0.24 * fine
    height = field + 1.9 * (ground - 0.5) - 0.42 * step(0.56, 0.64, noise(bd * 20, bs * 20, 25))   # pale grains show through
    spread = field > 0.05
    colour = mix(colour, OLIVE, 0.75 * step(0.40, 0.44, height) * spread)
    colour = mix(colour, BROWN, 0.75 * step(0.52, 0.56, height) * spread)
    colour = mix(colour, DARK, 0.78 * step(0.74, 0.78, height) * spread)
    under = step(0.30, 0.08, np.abs(bs)) * step(0.62, 0.42, np.abs(bd - 3.30))    # black only close to the dorsal fin
    colour = mix(colour, BLACK, 0.70 * step(0.98, 1.02, height + 0.30 * under) * spread)
    # few flecks of ochre
    colour = mix(colour, OCHRE, 0.42 * step(0.66, 0.70, noise(bd * 9, bs * 9, 50)) * step(0.46, 0.5, height) * step(0.80, 0.75, height) * spread)
    colour = mix(colour, OCHRE, 0.80 * blotch(bd, bs, (2.45, 0.02), (0.10, 0.07), 52, 0.6))

    colour = np.where((d < 2.32)[..., None] & (ring <= GILL_RING)[..., None], paint_head(colour, x, y, d, s, out, k, ring, bd, bs, bout), colour)

    # Fine dark dots all over, one in every third field of 3 x 3 texels, anywhere in it.
    row, along = ys // 3, xs // 3
    dot = (paintkit.cell_random(along, row, 62) > 0.62) & (xs % 3 == np.floor(3 * paintkit.cell_random(along, row, 63))) & (ys % 3 == np.floor(3 * paintkit.cell_random(along, row, 64)))
    colour *= (1 - 0.15 * dot * (1 - below))[..., None]
    # Lateral line: a thin pale thread high on the flank.
    colour = mix(colour, SAND_LIGHT, 0.40 * (np.abs(out - 0.60) * girth < 0.011) * (d > 2.4) * (d < 6.6) * (xs % 4 < 2))

    # Form, painted softly and the same on both sides: it eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.5, 1.0, 1.96, 2.04, 2.96, 3.04, 3.9, 4.1, 5.0], [0.93, 0.98, 1.0, 0.98, 1.05, 1.03, 1.10, 1.07, 1.16, 1.02])[..., None]
    # a furrow along the back, deepest at the nape, and a dark line where the fins stand
    colour *= (1 - 0.14 * step(0.12, 0.02, np.abs(s)) * step(1.6, 2.2, d) * step(6.6, 6.0, d))[..., None]
    # shadow behind the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.28, 0.0, behind) * (behind >= 0) * step(1.0, 2.2, k) * step(EDGE + 1.2, EDGE + 0.2, k))[..., None]
    # the tail takes over the dark base of its fin
    colour = mix(colour, DARK, 0.80 * step(6.62, 6.72, bd + 0.14 * rough(bd, bs, 70)))
    # underside: plain and pale
    belly = ramp(noise(d * 2.0, s * 2.0, 71), [0.2, 0.8], [(224, 214, 194), (236, 229, 213)])
    return mix(colour, belly, below)


def paint_head(colour, x, y, d, s, out, k, ring, bd, bs, bout):
    """Pale ridges and brown hollows; a dark band from each eye down to the edge of the cheek, bars along that edge."""
    side = np.abs(s)
    bside = np.abs(bs)
    head = mix(colour, SAND_LIGHT, 0.20)
    # Brown cloud before and behind the eyes, uneven from side to side.
    rugged = fractal(bd, bs, 81, 4.6) - 0.5
    hollow = np.maximum(0.62 * step(1.8, 0.4, np.hypot((bd - 0.74) / 0.13, (bside - 0.25) / 0.17)), 0.78 * step(1.8, 0.4, np.hypot((bd - 1.31) / 0.15, (bside - 0.30) / 0.15)))
    hollow = np.maximum(hollow, 0.62 * step(1.8, 0.4, np.hypot((bd - 1.82) / 0.20, (bside - 0.62) / 0.20)))
    hollow = np.maximum(hollow, 0.30)
    head = mix(head, BROWN, 0.66 * step(0.46, 0.50, hollow + 1.5 * rugged))
    head = mix(head, DARK, 0.72 * step(0.78, 0.82, hollow + 1.5 * rugged))
    # The band from the eye down, one weaker before it and some behind, all along the edge of the cheek.
    for at, wide, start, strength in ((1.14, 0.150, 0.42, 1.0), (0.90, 0.050, 0.74, 0.70), (1.46, 0.070, 0.76, 0.80), (1.66, 0.050, 0.82, 0.70), (1.86, 0.060, 0.84, 0.60)):
        band = strength * step(1.7, 0.5, np.abs(bd - at - 0.12 * (bout - 0.7)) / (wide * (0.70 + 0.50 * bout))) * step(start - 0.05, start + 0.08, bout) + 1.1 * rugged
        head = mix(head, DARK, 0.86 * step(0.44, 0.48, band) * step(start - 0.12, start, bout))
        head = mix(head, BLACK, 0.60 * step(0.74, 0.78, band) * step(start - 0.12, start, bout))
    # Pale, finely netted skin low on the hind cheek.
    net = np.abs(0.5 * (noise(bd * 9, bs * 9, 98) + noise(bd * 9 + 40, bs * 9, 99)) - 0.5)
    low = step(1.30, 1.50, d) * step(0.60, 0.74, bout)
    head = mix(head, WHITE, 0.45 * low * step(0.03, 0.07, net))
    head = mix(head, BROWN, 0.45 * low * step(0.035, 0.015, net))

    # Relief: the hollow between the eyes, ridges over crown and cheek with a shadow under them.
    head *= (1 - 0.22 * step(0.13, 0.03, side) * step(0.55, 0.85, d) * step(1.75, 1.35, d))[..., None]
    for path in ([(1.20, 0.16), (1.55, 0.19), (1.95, 0.20), (2.24, 0.24)], [(1.22, 0.40), (1.60, 0.48), (1.92, 0.55)], [(0.55, 0.50), (0.95, 0.68), (1.40, 0.76), (1.80, 0.87)]):
        near = paintkit.polyline_distance(d, side, path)[0]
        head = mix(head, WHITE, 0.45 * step(0.034, 0.018, near) * step(0.46, 0.54, noise(d * 6, s * 3, 101)))
        head *= (1 - 0.17 * step(0.075, 0.030, paintkit.polyline_distance(d, side - 0.048, path)[0]))[..., None]
    # edge of the preopercle: a crease in a bow
    head *= (1 - 0.22 * step(0.040, 0.012, paintkit.polyline_distance(d, side, [(1.68, 0.56), (1.76, 0.70), (1.76, 0.86), (1.66, 1.02)])[0]))[..., None]
    head = mix(head, WHITE, 0.35 * step(0.030, 0.012, paintkit.polyline_distance(d, side, [(1.62, 0.56), (1.70, 0.70), (1.70, 0.86), (1.60, 1.02)])[0]))
    # light rim of the gill cover
    head = mix(head, WHITE, 0.50 * step(GILL_RING - 0.16, GILL_RING - 0.06, ring) * step(1.2, 1.8, k))
    # the eye stands in a dark ring
    socket = np.hypot(x - np.sign(x) * EYE["x"], d - EYE["d"]) / EYE["radius"]
    head *= (1 - 0.30 * step(1.50, 1.10, socket))[..., None]
    # nostrils
    head = mix(head, BLACK, 0.85 * step(0.034, 0.020, np.hypot(d - 0.56, side - 0.235)))

    # Upper lip: a pale roll under a crease, crossed by dark bars.
    jaw = step(0.86, 0.74, d)
    lip = jaw * step(3.55, 3.75, k)
    roll = mix(np.broadcast_to(np.array(SAND_LIGHT, float), head.shape), DARK, 0.80 * lip_bars(d + 0.07, s))
    head = mix(head, roll, 0.90 * lip)
    head *= (1 - 0.38 * jaw * step(0.26, 0.08, np.abs(k - 3.60)))[..., None]
    return head * (1 - 0.35 * jaw * step(4.70, 4.95, k))[..., None]


def lip_bars(d, s):
    """Dark bars across the lips, of uneven width and spacing; strength 0..1."""
    at = d / 0.215 + 0.7 * noise(d * 5, np.sign(s) * 3.0, 105)
    bar = np.floor(at)
    return ((at - bar) < 0.28 + 0.36 * paintkit.cell_random(bar, 0 * bar, 106)) * 1.0


def paint_jaw(attrs):
    """A pale lip with broad dark bars and a sheen on its roll; the chin fades into the pale underside."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(k, [1.0, 1.25, 1.7, 2.1, 2.7, 3.0, 4.0], [(196, 170, 152), (216, 206, 186), (232, 225, 208), (224, 214, 192), (202, 189, 162), (222, 212, 190), (234, 227, 210)])
    # The way along the lip from its middle, so that the bars stand across it on the rounded front too.
    first = [np.interp(k, [1, 2, 3], [JAW[1][i][j] for i in (1, 2, 3)]) for j in (0, 1)]
    along = np.where(ring < 1, x, first[1] + d - first[0])
    bar = lip_bars(along + 0.05 * (noise(xs / 3.0, ys / 3.0, 112) - 0.5), 0 * k)
    colour = mix(colour, mix(np.array(DARK, float), BLACK, 0.3), 0.88 * bar * step(1.02, 1.12, k) * step(2.95, 2.75, k))
    net = np.abs(noise(xs / 4.0, ys / 4.0, 113) - 0.5)
    return mix(colour, BROWN, 0.40 * step(0.06, 0.02, net) * step(1.4, 1.6, k) * step(3.0, 2.8, k))


def paint_eye(attrs):
    """A brown iris with a net of pale veins, palest round the pupil, which a fringed lappet covers from above. Mottled skin
    closes over the top of the eye and round its foot."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.0, 0.45, 0.75, 1.1], [(120, 98, 78), (100, 79, 64), (76, 60, 50), (60, 50, 42)])
    pa, pb = a, b + 0.08
    ring = np.hypot(pa / 0.40, pb / 0.25)
    vein = np.abs(noise(a * 7.0 + 3, b * 7.0, 121) - 0.5)
    colour = mix(colour, (206, 190, 158), 0.80 * step(0.075, 0.035, vein - 0.10 * step(2.0, 1.2, ring)) * step(0.98, 0.84, radius))
    colour = np.where((ring < 1.0)[..., None], (14, 13, 17), colour)
    lappet = (ring < 1.0) & (pb > 0.02 + 0.13 * np.abs(((pa * 6.0) % 1) - 0.5) * 2)
    colour = np.where(lappet[..., None], (186, 166, 130), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b + 0.13)) < 0.060)[..., None], (238, 236, 230), colour)
    foot = step(0.86, 0.94, radius + 0.10 * (noise(a * 5, b * 5, 125) - 0.5))
    colour = mix(colour, mix(np.array(SAND_DIM, float), BROWN, 0.45), 0.70 * foot)
    lid = step(0.50, 0.60, b + 0.10 * np.cos(angle * 5))
    skin = mix(np.broadcast_to(np.array(SAND_DIM, float) * 0.92, colour.shape), OCHRE, 0.45 * step(0.50, 0.60, noise(a * 2.6, b * 2.6, 123)))
    skin = mix(skin, BROWN, 0.55 * step(0.54, 0.60, noise(a * 4, b * 4, 124)))
    skin = mix(skin, SAND_LIGHT, 0.60 * step(0.42, 0.36, noise(a * 4, b * 4, 124)))
    skin *= (1 - 0.45 * step(0.70, 0.56, b))[..., None]
    return mix(colour, skin, lid), radius <= 1.12


def paint_papilla(a, b, span, height):
    """The branched flap on top of the eye."""
    u, v = a / span - 0.5, b / height
    stem = np.abs(u) < 0.22 - 0.05 * v
    twigs = [np.abs(u - (at + lean * v)) < 0.060 for at, lean in ((-0.12, -0.26), (0.0, 0.02), (0.11, 0.28))]
    alpha = ((v < 0.36) & stem) | (np.any(twigs, axis=0) & (v < np.where(np.abs(u) < 0.10, 1.0, 0.82)))
    return ramp(v, [0.0, 0.4, 1.0], [(98, 76, 52), (160, 122, 72), (222, 200, 160)]), alpha


def paint_flap(a, b, span, height):
    """The large lobed flap under the cheek: white with brown freckles, yellow where it is attached."""
    u, v = a / span - 0.5, b / height
    half = np.interp(v, [0.0, 0.25, 0.55, 0.85, 1.0], [0.26, 0.22, 0.42, 0.44, 0.30])
    alpha = (np.abs(u) < half) & ~((np.abs(u + 0.06) < 0.06) & (v > 0.70)) & (v < 1.0 - 0.25 * (u > 0.22))
    colour = ramp(v, [0.0, 0.25, 0.45, 1.0], [(196, 140, 44), (222, 186, 96), (222, 212, 188), (232, 226, 208)])
    return mix(colour, BROWN, 0.55 * step(0.62, 0.68, noise(a * 22, b * 22, 131)) * (v > 0.35)), alpha


def paint_point(a, b, span, height):
    """A small pointed flap that leans backwards."""
    u, v = a / span, b / height
    alpha = (u > 0.10 + 0.62 * v) & (u < 0.92 - 0.08 * v)
    return ramp(v, [0.0, 0.5, 1.0], [(178, 164, 136), (140, 120, 90), (206, 194, 166)]), alpha


SHEET_PAINTERS = {"papilla": paint_papilla, "flap": paint_flap, "point": paint_point}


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


def streaks(m, seed, lines, length, share):
    """Irregular dark streaks along the rays, of any length. `lines` is how many run side by side, `length` how
    often one breaks off on its way, `share` (which may change over the fin) how much of them is dark."""
    at = m.position * lines
    line = np.floor(at)
    off = np.abs(at - line - 0.5) * 2
    broken = noise(m.along * length + 9 * paintkit.cell_random(line, 0 * line, seed), line * 7.37 + 0.5, seed + 1)
    wide = 0.62 + 0.38 * paintkit.cell_random(line, np.floor(m.along * length), seed + 2)
    return ((broken < np.interp(share, [0, 1], [0.12, 0.88])) & (off < wide)) * 1.0


def dashes(m, rows, seed, chance, wide=0.62, long=0.52, shift=0.5):
    """Dark marks in cross rows, one on each ray, neighbouring rays out of step."""
    ray = np.floor(m.position * (m.count - 1) + 0.5)
    off = np.abs(m.position * (m.count - 1) - ray) * 2
    at = m.along * rows + shift * (ray % 2)
    row = np.floor(at)
    return ((paintkit.cell_random(ray, row, seed) < chance) & (off < wide) & (np.abs(at - row - 0.5) < long / 2)) * 1.0


def paint_spines(m, p, q, fin):
    """Eight spines with pale beads carry a nearly black sail, light at its front edge and along its foot; the first spine stands alone."""
    colour = ramp(m.along, [0.0, 0.18, 0.40, 1.0], [(150, 130, 98), (104, 86, 62), (56, 46, 38), (48, 40, 34)])
    colour = mix(colour, BROWN, 0.65 * step(0.54, 0.62, noise(p * 7, q * 7, 141)))
    colour = mix(colour, SAND, 0.80 * step(0.68, 0.74, noise(p * 8 + 5, q * 8, 142)))
    front = step(2.35, 1.35, m.position * (SPINES - 1))
    colour = mix(colour, SAND_LIGHT, 0.75 * front * step(0.40, 0.50, noise(p * 9, q * 9, 143)))
    spines = (m.ray < 0.016) & (m.along <= 1.0)
    bead = np.sin(2 * np.pi * (m.along * 3.6 + 0.37 * np.round(m.position * (SPINES - 1)))) > 0.10
    colour = np.where(spines[..., None], np.where(bead[..., None], (232, 222, 196), (96, 76, 52)), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.5, 0.8, 1.0], [0.97, 0.90, 0.82, 0.84, 0.94])
    alone = m.position * (SPINES - 1) < 1.0
    small = alone & (np.hypot(p - 2.47, (q - float(top(2.44)) - 0.05) * 0.8) < 0.085)  # skin at the foot of the first spine
    colour = np.where((small & ~spines)[..., None], (174, 128, 58), colour)
    return colour, (m.inside & (m.along <= limit) & ~alone) | spines | small


def paint_dorsal(m, p, q, fin, seed=151, rows=4.5, strength=0.85):
    """Clear greyish membrane, pale rays with short dark streaks beside them."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(168, 154, 124), (196, 184, 154), (214, 204, 178)])
    colour *= (1 - 0.10 * (noise(p * 5, q * 5, seed) > 0.55))[..., None]
    colour = mix(colour, WHITE, 0.65 * ((m.ray < 0.010) & m.inside))
    colour = mix(colour, DARK, strength * 0.85 * streaks(m, seed + 1, 3 * (m.count - 1), rows * 1.3, np.interp(m.along, [0, 0.5, 1], [0.26, 0.34, 0.50])))
    return colour, m.inside & (m.along <= 1 - 0.14 * np.sin(np.pi * m.across))


def paint_caudal(m, p, q, fin):
    """White with black streaks along the rays, ever denser towards the black edge; black at the base."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(222, 214, 194), (240, 236, 222), (236, 230, 214)])
    colour = mix(colour, SAND_DIM, 0.55 * (np.abs(m.across - 0.5) < 0.12))
    mark = streaks(m, 165, 25, 5.0, np.interp(m.along, [0.2, 0.55, 0.92], [0.30, 0.40, 0.68]))
    colour = mix(colour, BLACK, 0.92 * mark)
    colour = mix(colour, BLACK, 0.85 * step(0.34, 0.24, m.along + 0.20 * rough(p, q, 162)))
    colour = mix(colour, BLACK, 0.80 * step(0.90, 0.93, m.along + 0.06 * (noise(m.position * 12, 0 * p, 163) - 0.5)))
    edge = np.minimum(m.position, 1 - m.position)
    colour = mix(colour, BLACK, 0.65 * step(0.045, 0.025, edge))
    return colour, rounded(m, 0.03)


def cells(p, q, size, seed):
    """Distance from the walls of a net of irregular cells (0 on a wall), and a random number for each cell."""
    px, py = p / size, q / size
    ix, iy = np.floor(px), np.floor(py)
    first, second, luck, middle = (np.full(p.shape, 9.0) for _ in range(4))
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            mx, my = cx + 0.5 + 0.62 * (paintkit.cell_random(cx, cy, seed) - 0.5) + 0.5 * (cy % 2) - 0.25, cy + 0.5 + 0.62 * (paintkit.cell_random(cx, cy, seed + 1) - 0.5)
            away = np.hypot(px - mx, py - my)
            closer = away < first
            second = np.where(closer, first, np.minimum(second, away))
            luck = np.where(closer, paintkit.cell_random(cx, cy, seed + 2), luck)
            first = np.where(closer, away, first)
    return second - first, first, luck


def paint_net(m, p, q, seed, size, base, wall):
    """A membrane like a net: pale walls around dimmer cells, a dark spot in the middle of each."""
    border, centre, luck = cells(p, q, size, seed)
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour *= (1 - 0.10 * (luck > 0.6))[..., None]
    colour = mix(colour, wall, 0.85 * step(0.24, 0.12, border))
    return colour, border, centre, luck


def paint_pectoral(m, p, q, fin):
    """Pale fan with thick white rays, dark spots in rows on them and a brown shade at the base."""
    colour, border, centre, luck = paint_net(m, p, q, 171, 0.115, (194, 181, 152), (228, 220, 199))
    colour = mix(colour, WHITE, 0.55 * ((m.ray < 0.013) & m.inside))
    colour = mix(colour, DARK, 0.80 * dashes(m, 5.0, 172, 0.55, 0.75, 0.36) * step(0.16, 0.22, m.along))
    colour = mix(colour, BROWN, 0.40 * step(0.30, 0.05, m.along))
    return colour, rounded(m, 0.035)


def paint_pelvic(m, p, q, fin):
    """The larger fan: a net of pale lines round spotted cells, and three joined black blotches across its front half."""
    colour, border, centre, luck = paint_net(m, p, q, 181, 0.105, (184, 172, 144), (232, 225, 206))
    colour = mix(colour, DARK, 0.72 * step(0.30, 0.20, centre) * (luck > 0.42))
    # Three black blotches of merged spots, joined at their corners, just behind the edge of the pectoral.
    away = np.min([np.hypot((p - x) / a, (-q - d) / b) for x, d, a, b in ((0.68, 3.05, 0.17, 0.12), (1.00, 3.21, 0.15, 0.15), (1.38, 3.12, 0.16, 0.20))], axis=0)
    away = away + 1.3 * rough(p, q, 183, 7.0)
    colour = mix(colour, BLACK, 0.90 * step(1.12, 1.02, away) * step(0.08, 0.15, border))
    colour = mix(colour, BLACK, 0.85 * step(0.62, 0.52, away))
    return colour, rounded(m, 0.05)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": paint_dorsal,
    "anal": lambda m, p, q, fin: paint_dorsal(m, p, q, fin, 191, 3.5, 0.45),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": paint_pelvic,
}
UNROLLED = []  # the skin's places on the texture, set once the model is built


def paint_mouth(attrs, floor):
    """Pale pink, white round the edge where the fine teeth stand, dark towards the throat."""
    x, d = np.abs(attrs[..., 0]), attrs[..., 1] + LENGTH / 2
    colour = ramp(d, [0.15, 0.55, 0.85, 1.10], [(222, 188, 176), (204, 160, 150), (142, 96, 90), (84, 52, 50)])
    lip = np.interp(d, [0.07, 0.115, 0.37, 0.77, 1.2], [0.05, 0.21, 0.364, 0.48, 0.52])
    rim = np.maximum(step(0.10, 0.05, lip - x), step(0.27, 0.20, d))
    colour = mix(colour, (202, 184, 160), 0.90 * rim * step(1.0, 0.7, d))
    if floor:  # the tongue
        colour = mix(colour, (232, 206, 196), 0.55 * step(1.05, 0.85, np.hypot((d - 0.72) / 0.30, x / 0.17)))
    return colour


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)),
                          ("palate", lambda mask, attrs: paint_mouth(attrs, False)), ("floor", lambda mask, attrs: paint_mouth(attrs, True))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (122, 102, 82), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in SHEET_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        sheet, solid = painter(attrs[..., 0], attrs[..., 1], *SHEETS[name])
        colour[mask], alpha[mask] = sheet[mask], solid[mask]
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

def animations():
    clips = {}

    # Lying on the bottom, still: only the breath moves jaw and fins. Once in a while the tail tip twitches.
    idle = animkit.Clip(4.0, 40)
    breath = lambda phase: max(0.0, animkit.sine(phase, 1)) ** 1.5
    twitch = lambda phase: np.sin(2 * np.pi * (phase - 0.70) / 0.15) * (0.70 < phase < 0.85)
    idle.rotate("jaw", lambda phase: (2.2 * breath(phase), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 1.5 * animkit.sine(phase, 1, 60), s * 2.5 * breath(phase)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 1.2 * animkit.sine(phase, 1, 120), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    idle.rotate("caudal_fin", lambda phase: (0, 3.0 * twitch(phase), 0))
    clips["idle"] = idle

    # A low glide just above the ground: the wave runs through the rear half, the broad head hardly moves.
    swim = animkit.Clip(1.2, 24)
    animkit.yaw_wave(swim, [("body", -2.5, 0), ("rear", 8.0, 50), ("tail", 12.0, 105), ("caudal_fin", 15.0, 165)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 14, s * (4 + 5 * animkit.sine(phase, 1))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 18, s * (-3 + 3 * animkit.sine(phase, 1, 90))))
    swim.hold("anal_fin", "scale", (1, 4.5, 1))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    swim.track("root", "position", lambda phase: (0, 0.42 + 0.05 * animkit.sine(phase, 1, 40), 0))
    clips["swim"] = swim

    # An explosive start: six hard beats a second, sail folded, fans pressed to the body.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 13.0, 50), ("tail", 17.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, sign * -4))
        dart.hold(f"pectoral_{side}", "scale", (0.42, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "scale", (0.45, 1, 1))
    dart.hold("dorsal_fin_1", "scale", (1, 0.30, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.70, 1))
    dart.hold("anal_fin", "scale", (1, 2.5, 1))
    dart.hold("root", "position", (0, 0.35, 0))
    clips["dart"] = dart

    # Out of the water the flat fish stays on its belly: twice the tail is thrown up and sideways and slaps down
    # while the head lifts, then it lies and gasps.
    flop = animkit.Clip(1.8, 36)

    def beat(phase):
        """0 at rest, 1 with head and tail lifted; two strokes in the first two thirds."""
        return np.sin(np.pi * ((phase * 3) % 1.0)) ** 1.5 * (phase < 2 / 3)
    swing = lambda phase: beat(phase) * (1 if phase < 1 / 3 else -1)  # the first stroke to one side, the second to the other
    flop.rotate("body", lambda phase: (-7 * beat(phase), -9 * swing(phase), 5 * swing(phase)))
    flop.rotate("rear", lambda phase: (16 * beat(phase), 18 * swing(phase), 0))
    flop.rotate("tail", lambda phase: (12 * beat(phase), 20 * swing(phase), 0))
    flop.rotate("caudal_fin", lambda phase: (4 * beat(phase), 16 * swing(phase) + 4 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3), 0))
    flop.track("root", "position", lambda phase: (0, 0.20 * beat(phase), 0))
    flop.rotate("jaw", lambda phase: (1 + 5 * beat(phase) + 3 * max(0.0, animkit.sine(phase, 3, 0)) * (phase >= 2 / 3), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 10, s * 10 * beat(phase)))
        flop.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 10, 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    flop.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
    lowest = min(p[1] for bone in fish.bones.values() for mesh in (bone.mesh, fish.far.get(bone.name, Mesh())) for face in mesh.faces for p in face.points)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, lowest point {lowest:.3f}")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
