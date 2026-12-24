"""Electric catfish (Malapterurus electricus): model, texture and animations.

    python tools/species/electric_catfish.py            writes the three asset files
    python tools/species/electric_catfish.py --layout   writes a texture that shows the layout instead

A fish of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to the tip of
the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the
belly at 0.2. The outline and the fins are measured on photographs from the side, among them a living fish in
a tank, which shows the straight body. There is no dorsal fin, only a fleshy adipose fin far back.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "electric_catfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a texel is about a millimetre of fish
EYE_DENSITY = 120
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the head: height of back and belly, half width. A sausage, nearly as wide as high, that
# ends in a deep, thick tail stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.30, 1.500, 0.285, 0.600),
    (1.65, 1.600, 0.235, 0.640),
    (2.10, 1.680, 0.205, 0.665),
    (2.80, 1.720, 0.200, 0.670),
    (3.50, 1.690, 0.215, 0.640),
    (4.15, 1.600, 0.260, 0.560),
    (4.75, 1.485, 0.310, 0.460),
    (5.45, 1.320, 0.340, 0.330),
    (6.20, 1.180, 0.345, 0.185),
])
JOINTS = (2.10, 3.50, 4.75, 6.20)
CHAIN = ("body", "rear", "rear_2", "tail", "caudal_fin")
AXIS = 0.762                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
FRONT_SHAPE = np.array([(0.42, 0.045), (0.78, 0.180), (0.985, 0.400), (0.985, 0.640), (0.78, 0.850), (0.42, 0.970)])
TAIL_SHAPE = np.array([(0.44, 0.050), (0.80, 0.190), (1.000, 0.400), (0.970, 0.640), (0.74, 0.840), (0.40, 0.960)])
POINTS = 8      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. A blunt, rounded cone. Ring 0 is no cross-section
# but the profile of the snout on the plane of symmetry. Points: middle of the skull, 1 to 3 round to the side,
# the roll of the thick lip (4) and its lower edge (5), the palate.
HEAD = [
    [(0.280, 0.000, 1.150), (0.130, 0.000, 1.082), (0.036, 0.000, 0.980), (0.000, 0.000, 0.865), (0.000, 0.000, 0.755), (0.045, 0.000, 0.672),
     (0.200, 0.000, 0.700), (0.300, 0.000, 0.710)],
    [(0.320, 0.000, 1.168), (0.210, 0.190, 1.120), (0.120, 0.305, 1.005), (0.072, 0.340, 0.868), (0.060, 0.335, 0.755), (0.100, 0.310, 0.667),
     (0.210, 0.150, 0.695), (0.310, 0.000, 0.708)],
    [(0.500, 0.000, 1.262), (0.420, 0.235, 1.215), (0.330, 0.400, 1.075), (0.275, 0.445, 0.875), (0.245, 0.455, 0.750), (0.265, 0.425, 0.655),
     (0.300, 0.210, 0.685), (0.350, 0.000, 0.700)],
    [(0.780, 0.000, 1.372), (0.740, 0.262, 1.325), (0.670, 0.445, 1.140), (0.590, 0.520, 0.900), (0.530, 0.520, 0.740), (0.470, 0.480, 0.636),
     (0.450, 0.230, 0.665), (0.450, 0.000, 0.675)],
    # behind the corner of the mouth: the last points are the throat
    [(1.150, 0.000, 1.465), (1.130, 0.275, 1.416), (1.080, 0.490, 1.225), (1.000, 0.590, 0.935), (0.880, 0.575, 0.690), (0.670, 0.495, 0.545),
     (0.625, 0.275, 0.428), (0.600, 0.000, 0.405)],
]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    points = []
    for i, d in enumerate(ds):
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 2.8) / 2.6, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[3]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.08, 0.14, 0.22, 0.27, 0.27, 0.21, 0.13, 0.08)
    return [
        *head,
        section([1.70, 1.70, 1.68, 1.64, 1.56, 1.45, 1.36, 1.32]),
        section(JOINTS[0]),
        section(2.80),
        section(JOINTS[1]),
        section(4.15),
        section(JOINTS[2]),
        section(5.45),
        section(JOINTS[3]),
        end,
    ]


MOUTH = 4
# First and last ring of the skin of each bone.
STRETCHES = {"body": (0, 6), "rear": (6, 8), "rear_2": (8, 10), "tail": (10, 12), "caudal_fin": (12, 13)}
BENDS = (14, 18, 23, 24)            # the most each joint turns in any clip, in degrees; `check_bends` compares
LAST_RING = STRETCHES["caudal_fin"][1]
LAP = 0.035       # how far the flesh at the tail fin reaches into the tail
EYE = dict(d=0.735, y=1.000, radius=0.072)
EYE_RIM = 1.28  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "caudal": (430, 3), "jaw": (430, 100), "eye": (484, 160), "mouth": (502, 22), "fold": (502, 3),
          "anal": (3, 200), "adipose": (90, 200), "pectoral": (170, 200), "pelvic": (242, 200), "long": (302, 200), "outer": (302, 212), "inner": (302, 224)}
FOLD = 14       # length of the strip from the throat's edge into the mouth
PATCH = 6       # side of the plain patches for the inside of the mouth
BARBEL_SIZE = (66, 6)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the fins from the first ray to the last: tail, anal fin.
CAUDAL_HALF = [(6.44, 0.500), (6.62, 0.605), (6.80, 0.665), (6.95, 0.645), (7.06, 0.530), (7.14, 0.360), (7.185, 0.180), (7.20, 0.0)]
ANAL_EDGE = [(4.78, 0.230), (4.92, 0.120), (5.12, 0.040), (5.36, 0.000), (5.60, 0.000), (5.80, 0.045), (5.93, 0.130), (5.96, 0.220), (5.90, 0.310)]
# The adipose fin is flesh: it rises quickly, stays high and ends in a rounded, free hind corner. Lengths and heights of its crest.
ADIPOSE = [(4.75, 1.460), (5.08, 1.610), (5.45, 1.655), (5.78, 1.605)]
ADIPOSE_END = [(5.97, 1.470), (5.92, 1.270)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    contour = [(d, AXIS - h) for d, h in CAUDAL_HALF] + [(d, AXIS + h) for d, h in CAUDAL_HALF[-2::-1]]
    caudal = [((6.26, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 0.370, AXIS + 0.370, 21), along_contour(contour, 21))]
    anal = [((b, float(bot(b)) + 0.03), tuple(t)) for b, t in zip(np.linspace(4.72, 5.74, 13), along_contour(ANAL_EDGE, 13))]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q. All are small and rounded.
    tips = along_contour([(0.56, 0.170), (0.70, 0.165), (0.80, 0.105), (0.84, 0.010), (0.81, -0.095), (0.73, -0.185), (0.60, -0.240), (0.45, -0.250), (0.33, -0.220)], 10)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.100, -0.100, 10), tips)]
    tips = along_contour([(0.42, 0.140), (0.52, 0.115), (0.58, 0.035), (0.57, -0.065), (0.50, -0.140), (0.38, -0.170), (0.28, -0.155)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.065, -0.065, 7), tips)]
    return {
        "anal": Fin(anal, [0, 4, 8, 12], pad=0.02, embed=0.07),
        "caudal": Fin(caudal, [0, 5, 10, 15, 20], pad=0.02, embed=0.06),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], pad=0.02, embed=0.09),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=0.02, embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.500, 0.520, z(1.42)])
PECTORAL_ALONG = unit([0.66, -0.14, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 0.62, -0.62]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.225, 0.285, z(3.80)])
PELVIC_ALONG = unit([0.44, -0.40, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.45, -0.50]), PELVIC_ALONG))

# The lower jaw: a shallow trough with a thick lip. Ring 0 is again the profile on the plane of symmetry. Points:
# middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.250, 0.000, 0.620), (0.080, 0.000, 0.678), (0.040, 0.000, 0.600), (0.105, 0.000, 0.522), (0.210, 0.000, 0.482)],
    [(0.280, 0.000, 0.620), (0.140, 0.295, 0.672), (0.105, 0.312, 0.590), (0.175, 0.240, 0.503), (0.265, 0.000, 0.462)],
    [(0.400, 0.000, 0.600), (0.310, 0.410, 0.664), (0.285, 0.430, 0.575), (0.330, 0.330, 0.475), (0.420, 0.000, 0.432)],
    [(0.660, 0.000, 0.560), (0.545, 0.450, 0.636), (0.560, 0.462, 0.546), (0.600, 0.352, 0.462), (0.650, 0.000, 0.420)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.595, z(0.62)])
GAPE = 28  # degrees of a wide strike


def smooth(line, shares):
    """A curve through the given points, cut at the given shares of its length: closely where it bends."""
    line = np.array(line, float)
    ends = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    fine = []
    for i in range(1, len(ends) - 2):
        a, b, c, e = ends[i - 1:i + 3]
        t = np.linspace(0, 1, 16, endpoint=False)[:, None]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    fine = np.vstack([*fine, line[-1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine[:, :3], axis=0), axis=1))])
    at = np.array(shares) * arc[-1]
    return np.stack([np.interp(at, arc, fine[:, i]) for i in range(4)], axis=1)


# The whiskers of the right side: points d, x, y along each and how thick it is there. Three pairs, none at the nostrils:
# that of the upper jaw is the longest and is held out to the side, two pairs hang from the chin.
LONG = smooth([(0.230, 0.390, 0.760, 0.058), (0.170, 0.620, 0.790, 0.048), (0.270, 0.880, 0.760, 0.039), (0.540, 1.080, 0.670, 0.029), (0.920, 1.170, 0.560, 0.009)], (0, 0.22, 0.46, 0.72, 1))
OUTER = smooth([(0.330, 0.330, 0.490, 0.046), (0.420, 0.440, 0.370, 0.038), (0.640, 0.560, 0.250, 0.029), (1.000, 0.680, 0.170, 0.009)], (0, 0.45, 1))
INNER = smooth([(0.190, 0.170, 0.500, 0.040), (0.250, 0.220, 0.380, 0.033), (0.400, 0.290, 0.270, 0.025), (0.660, 0.370, 0.170, 0.008)], (0, 0.45, 1))
LONG_BEND = 2   # at this point the long whisker has a joint of its own


def whisker_point(line, index=0):
    return np.array([line[index][1], line[index][2], z(line[index][0])])


CHIN_AT = np.array([0.24, 0.50, z(0.26)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


def tube(mesh, line, island, side, picks=None, lap=None):
    """A whisker: a three-sided tube that thins out to a point, one of its sides turned down. Its texture runs from
    the root (left) to the tip. `lap` starts it a little further forward, inside the piece before it."""
    line = np.array(line, float)
    share = np.linspace(0, 1, len(line))
    if picks is not None:
        if lap is not None:
            line[picks[0], :3] += (line[lap, :3] - line[picks[0], :3]) * 0.06
            line[picks[0], 3] *= 0.97
        line, share = line[picks], share[picks]
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        radius = line[i, 3] * 0.70  # a triangle looks thinner than the circle around it
        around.append([centre + radius * (np.cos(a) * up + np.sin(a) * right) for a in np.radians([0, 120, 240])])
    x, y = LAYOUT[island]
    for i in range(len(centres) - 1):
        middle = (centres[i] + centres[i + 1]) / 2
        u, v = x + 1 + share[i] * BARBEL_SIZE[0], x + 1 + share[i + 1] * BARBEL_SIZE[0]
        for k in range(3):
            m = (k + 1) % 3
            row = y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=middle, island=island, mirrored=True)


def adipose_pixel(d, y):
    """The adipose fin lies on the texture as seen from the side."""
    return LAYOUT["adipose"][0] + 1 + (d - ADIPOSE[0][0]) * DENSITY, LAYOUT["adipose"][1] + 1 + (1.66 - y) * DENSITY


def add_adipose(mesh):
    """The flanks of the adipose fin: they stand on the back and lean together at the crest."""
    stations = [(d, float(top(d)) - 0.05 * float(top(d) - bot(d)), 0.30 * float(half_width(d)), crest) for d, crest in ADIPOSE]
    for side in (1, -1):
        quads = [[(a[0], a[1], a[2]), (b[0], b[1], b[2]), (b[0], b[3], 0.0), (a[0], a[3], 0.0)] for a, b in zip(stations, stations[1:])]
        d, low, wide, crest = stations[-1]
        quads.append([(d, low, wide), (*ADIPOSE_END[1], 0.0), (*ADIPOSE_END[0], 0.0), (d, crest, 0.0)])
        for quad in quads:
            mesh.add([(x * side, y, z(d)) for d, y, x in quad], [adipose_pixel(d, y) for d, y, _ in quad], outward=(side, 0.2, 0), island="adipose",
                     attrs=[(d, y) for d, y, _ in quad], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.85, 0))
    model.bone("body", "root", (0, 0.85, z(BODY_PIVOT)))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("anal_fin", "tail", (0, 0.32, z(4.72)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN), ("barbel", "body", whisker_point(LONG)),
                                 ("chin_barbels", "jaw", CHIN_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    for side, name in ((1, "right"), (-1, "left")):
        model.bone(f"barbel_tip_{name}", f"barbel_{name}", whisker_point(LONG, LONG_BEND) * (side, 1, 1))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.22 if i == 0 else 0.09 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = next(model.mesh(name) for name, (first, last) in STRETCHES.items() if first <= i < last)
        if i == STRETCHES["caudal_fin"][0]:     # the thin end of the flesh reaches a little into the tail, which keeps that joint closed
            for j in (0, 3):
                points[j] = np.array([0.90, 0.985, 1]) * points[j] + (0, 0.015 * AXIS, -LAP)
                flat[j] = flat[j] - (LAP * DENSITY, 0)
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            uvs, name = patch("mouth"), "mouth"
            if i == MOUTH - 1:          # its edge at the throat is skin: it shows as a line behind the closed jaw
                (left, high), name = LAYOUT["fold"], "fold"
                uvs = [(left + 1.5, high + FOLD - 1.5), (left + 1.5, high + 0.5), (left + PATCH - 1.5, high + 0.5), (left + PATCH - 1.5, high + FOLD - 1.5)]
            mesh.add(points, uvs, outward=(0, -1, -0.3), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # The gap grows with the distance from the middle, so every point reaches forward by its own share of that:
    # were they all to reach as far as the widest, those near the back would swing out through the flank.
    # Each is only as deep as its joint needs: a flat one catches the light like the skin around it.
    for name, bend in zip(CHAIN[1:-1], np.radians(BENDS)):
        index = STRETCHES[name][0]
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 * ring[:, 0].max() + 1.2 * np.sin(bend) * ring[:, 0]
        narrow = (1 - 1.2 * np.sin(bend) ** 2) / np.cos(bend) - 0.015
        sleeve = Loft([(ring - centre) * (narrow, 0.965, 1) + centre - reach[:, None] * (0, 0, 1), ring], DENSITY, anchor=WIDEST)
        # It shows exactly the skin that lies over it, or a line would appear where the joint opens.
        sleeve.flat[0] = sleeve.flat[1] - reach[:, None] * (DENSITY, 0)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(model.mesh(name), points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.18 if i == 0 else 0.09 if i < 2 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.462, 0.632, z(0.47)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.445, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.458, 0.560, z(0.60)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: tiny six-sided domes on the slope under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.74, a, 0.030) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side, picks=list(range(LONG_BEND + 1)))
        tube(model.mesh(f"barbel_tip_{name}"), LONG, "long", side, picks=list(range(LONG_BEND, len(LONG))), lap=LONG_BEND - 1)
        tube(model.mesh(f"chin_barbels_{name}"), OUTER, "outer", side)
        tube(model.mesh(f"chin_barbels_{name}"), INNER, "inner", side)

    # Fins.
    parts = fins()
    add_adipose(model.mesh("tail"))
    parts["anal"].add_to(model.mesh("anal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["anal"], "anal", outward=(-1, 0, 0))
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.018)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "adipose"),
                  without=("jaw", "chin_barbels_left", "chin_barbels_right", "barbel_tip_left", "barbel_tip_right"), tolerance=FAR_TOLERANCE)
    # The chin hangs deeper below the lip than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 3)):
        for k, m in ((1, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 0.56, z(0.45)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.far.setdefault(f"barbel_{name}", Mesh()), LONG, "long", side, picks=[0, LONG_BEND])
        tube(model.far[f"barbel_tip_{name}"], LONG, "long", side, picks=[LONG_BEND, len(LONG) - 1])
    return model, parts


FAR_TOLERANCE = 0.0110
BODY_PIVOT = 1.60


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): grey-brown, then pinkish grey, at last a pale pinkish cream.
SKIN = ([0.0, 0.16, 0.29, 0.40, 0.50, 0.62, 1.0], [(82, 70, 61), (90, 77, 67), (112, 95, 85), (152, 126, 115), (204, 166, 153), (232, 196, 181), (240, 214, 198)])
SPOT = (43, 36, 37)
FIN_PINK = (222, 134, 108)
RIM = (244, 124, 96)        # the orange-red edge of tail and anal fin
FIN_DARK = (62, 47, 46)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def make_spots():
    """Places, sizes and lengths of the black spots: scattered by chance over back and flank, some in groups of two or
    three that run together, none on the pale belly and few on the head."""
    chance, spots = np.random.default_rng(20), []
    tries = 0
    while len(spots) < 60 and tries < 6000:
        tries += 1
        d, share = 1.15 + 5.0 * chance.random(), 0.09 + 0.60 * chance.random()
        size = 0.032 + 0.080 * chance.random() ** 1.3
        arc = share * float(np.interp(d, [1.2, 2.8, 4.75, 6.2], [1.95, 2.28, 1.75, 0.98]))
        if share > 0.55:
            size *= 0.62
        near = [np.hypot(d - a, arc - b) - size - r for a, b, r, _ in spots]
        gap = 0.13 if chance.random() < 0.66 else -0.040    # now and then one touches its neighbour
        if near and min(near) < gap:
            continue
        spots.append((d, arc, size, 0.8 + 0.5 * chance.random()))
    return [*spots, (0.98, 0.52, 0.030, 1.0), (0.86, 0.24, 0.024, 1.0), (0.95, 0.98, 0.026, 1.0)]


SPOTS = make_spots()


def spotted(d, arc, colour, strength=1.0):
    """Lays the spots over a colour. Their edges are ragged and have a narrow, softer hem."""
    wave_d = d + 0.050 * (noise(d * 13, arc * 13, 61) - 0.5) + 0.03 * (noise(d * 26, arc * 26, 63) - 0.5)
    wave_arc = arc + 0.050 * (noise(d * 13 + 7, arc * 13, 62) - 0.5) + 0.03 * (noise(d * 26, arc * 26 + 7, 64) - 0.5)
    dark = np.zeros(np.shape(d))
    for a, b, size, long in SPOTS:
        away = np.hypot((wave_d - a) / long, wave_arc - b)
        dark = np.maximum(dark, step(size + 0.012, size - 0.012, away) * (0.93 if size > 0.05 else 0.78))
    return mix(colour, SPOT, dark * strength)


def base_skin(d, arc, down):
    """The soft skin without spots: finely mottled, never quite even."""
    colour = ramp(down + 0.10 * (noise(d * 2.2, arc * 2.6, 3) - 0.5) + 0.07 * (noise(d * 7, arc * 7, 4) - 0.5), *SKIN)
    fine = noise(d * 16, arc * 16, 5) - 0.5
    cloud = noise(d * 3.1 + 3, arc * 3.4, 6) - 0.5
    return colour * (1 + 0.055 * fine + 0.10 * cloud)[..., None]


def bands(d, y, colour):
    """The tail stalk: a pale band, and behind it a dark one at the root of the fin."""
    fray = 0.13 * (noise(y * 5, d * 3, 31) - 0.5) + 0.05 * (noise(y * 14, d * 10, 32) - 0.5)
    at = d + fray
    colour = mix(colour, (212, 186, 168), 0.62 * step(5.50, 5.68, at) * step(6.10, 5.99, at))
    colour = mix(colour, (72, 59, 56), 0.58 * step(6.02, 6.14, at))
    return mix(colour, (116, 90, 83), 0.85 * step(6.24, 6.42, at))     # and so it runs into the fin


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    on_head = np.interp(d, [0.9, 1.6], [1.0, 0.0])
    # Before the corner of the mouth a half ring ends in the palate, so there the height counts, not the girth.
    by_height = np.clip((np.interp(d, [0.0, 0.3, 0.78, 1.15, 1.7], [1.03, 1.155, 1.372, 1.465, 1.61]) - y) / 1.05, 0, 1)
    down = t * (1 - on_head) + by_height * on_head
    colour = base_skin(d, arc, down)
    # The lateral line, a thin pale seam.
    seam = np.interp(d, [1.5, 2.2, 3.5, 5.0, 6.2], [1.06, 1.00, 0.92, 0.82, 0.77]) + 0.012 * (noise(d * 5, 0 * d, 8) - 0.5)
    colour *= (1 + 0.15 * step(0.020, 0.008, np.abs(y - seam)) * step(1.5, 1.9, d) - 0.05 * step(0.022, 0.008, np.abs(y - seam + 0.030)) * step(1.5, 1.9, d))[..., None]
    colour = bands(d, y, colour)
    colour = spotted(d, arc, colour)

    # The gill opening is only a short slit in front of the pectoral fin, with a soft bulge of the cheek before it.
    slit = line(d, y, [(1.250, 0.900), (1.330, 0.740), (1.340, 0.600), (1.270, 0.470)], 0.008, 0.030) * (k > 2.2)
    behind = line(d, y, [(1.315, 0.890), (1.395, 0.740), (1.405, 0.600), (1.330, 0.470)], 0.020, 0.090) * (k > 2.2)
    colour *= (1 - 0.10 * behind)[..., None]
    colour = mix(colour, (140, 92, 82), 0.50 * slit)
    # Folds of the soft skin on the belly and shadows at the feet of the fins.
    for name, (px, py, _) in (("pectoral", PECTORAL_ORIGIN), ("pelvic", (*PELVIC_ORIGIN[:2], 0))):
        foot = 1.42 if name == "pectoral" else 3.80
        colour = mix(colour, (190, 128, 112), 0.40 * step(0.17, 0.05, np.hypot(d - foot, (y - py) * 1.3)) * (k > 3))
    colour *= (1 - 0.12 * step(0.06, 0.01, girth - arc) * step(4.6, 4.75, d) * step(5.85, 5.75, d))[..., None]

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.9, 1.9, 2.1, 2.95, 3.05, 4.0, 5.0, 6.0, 7.0], [0.97, 1.00, 1.03, 1.02, 0.98, 1.04, 1.06, 1.05, 1.02, 1.0])[..., None]
    colour *= np.interp(ring, [STRETCHES["caudal_fin"][0] - 0.1, STRETCHES["caudal_fin"][0], LAST_RING], [1.0, 0.95, 0.92])[..., None]
    return np.where((ring <= 5)[..., None], paint_head(x, y, d, k, ring, arc, colour), colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, arc, colour):
    """Brown snout, thick pink lips, a small eye in a smooth ring of skin; no scales, no bones to be seen."""
    head = colour.copy()
    # Relief: the muscle behind the eye swells, and a shallow fold runs down behind it.
    head *= (1 + 0.10 * (k > 1.0) * step(0.30, 0.05, np.hypot((d - 1.05), (y - 0.92) * 1.1)))[..., None]
    head *= (1 - 0.09 * line(d, y, [(0.90, 1.16), (0.93, 0.95), (0.88, 0.76)], 0.010, 0.050) * (k > 1.7))[..., None]
    head = mix(head, (150, 104, 92), 0.42 * step(0.42, 0.10, d) * step(0.70, 0.95, y))       # reddish snout
    # Upper lip: a fleshy roll.
    jaw = (ring < MOUTH) & (k <= 5.01)
    lip = jaw * step(3.62, 3.90, k) * step(3.55, 3.05, ring)
    roll = ramp(k, [3.6, 4.1, 4.6, 5.0], [(158, 112, 100), (208, 150, 134), (212, 146, 132), (140, 76, 72)])
    head = mix(head, roll, 0.92 * lip)
    head *= (1 - 0.20 * jaw * step(0.24, 0.05, np.abs(k - 3.55)) * step(3.3, 2.8, ring))[..., None]
    # The fold behind the corner of the mouth.
    head = mix(head, (134, 84, 76), 0.55 * line(d, y, [(0.46, 0.665), (0.56, 0.640), (0.66, 0.585)], 0.008, 0.026) * (k > 3.2))
    # The front nostril stands on the edge of the snout as a short tube, the hind one is a slit before the eye.
    front = np.hypot(d - 0.130, x - 0.190) * (k < 2.6) + 9 * (k >= 2.6)
    head = mix(head, (190, 142, 126), 0.65 * step(0.055, 0.035, front) * (ring < 2.2))
    head = mix(head, (52, 38, 38), 0.80 * step(0.026, 0.016, front) * (ring < 2.2))
    head = mix(head, (58, 44, 42), 0.62 * step(0.032, 0.016, np.hypot(d - 0.47, x - 0.340)) * (k < 2.6))
    # The eye lies in a ring of smooth skin.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (112, 94, 84), 0.55 * (k > 1.2) * step(1.95, 1.45, socket))
    head *= (1 + 0.10 * (k > 1.2) * step(0.45, 0.15, np.abs(socket - 2.05)))[..., None]
    return head


def paint_jaw(attrs):
    """Pale pinkish like the throat, with a thick pink lip and a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.7, 2.05, 2.35, 2.9, 4.0], [(140, 76, 72), (172, 114, 104), (190, 132, 120), (188, 138, 125), (184, 140, 128), (222, 190, 172), (232, 206, 187)])
    colour *= (1 + 0.05 * (noise(d * 9, k * 2 + x * 5, 6) - 0.5))[..., None]
    for root in (OUTER[0], INNER[0]):  # a soft shadow where the whiskers grow
        colour *= (1 - 0.10 * step(0.08, 0.03, np.hypot(d - root[0], x - root[1])) * (k > 2))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a pale, narrow iris, as the photographs show it, and one dull highlight: without mipmaps a white
    texel would flash up on a distant fish."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.94)[..., None], ramp(b, [-0.8, 0.8], [(196, 186, 164), (160, 148, 130)]), np.array((84, 70, 64), float))
    colour = np.where((radius < 0.60)[..., None], (20, 18, 22), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.24)) < 0.14)[..., None], (150, 152, 150), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip: that of the upper jaw dark above and pink below, those under the chin pink throughout."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    pink = [(214, 158, 140), (200, 134, 116), (176, 118, 104)]
    above = [(122, 88, 80), (84, 62, 58), (104, 78, 70)] if island == "long" else pink
    rows = np.zeros((high + 2, 1, 1))
    rows[3:5] = 1.0  # the side of the tube that is turned down
    return mix(ramp(s, [0.0, 0.4, 1.0], above), ramp(s, [0.0, 0.4, 1.0], pink), np.broadcast_to(rows, (high + 2, wide + 2, 1)))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_adipose(attrs):
    """Skin like the back it grows out of, paler and pinkish towards its thin edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    up = y - top(d)
    colour = base_skin(d, up + 3, np.interp(up, [-0.08, 0.10, 0.36], [0.06, 0.20, 0.38]))
    hem = paintkit.polyline_distance(d, y, [*ADIPOSE, *ADIPOSE_END])[0]
    colour = mix(colour, (204, 148, 126), 0.70 * step(0.075, 0.020, hem) * step(4.9, 5.2, d))
    for a, b, size in ((5.32, 0.10, 0.050), (5.62, 0.19, 0.038), (5.12, 0.05, 0.030)):
        away = np.hypot(d - a, up - b) + 0.05 * (noise(d * 14, y * 14, 65) - 0.5)
        colour = mix(colour, SPOT, 0.85 * step(size + 0.012, size - 0.012, away))
    return colour


def flecks(m, places, colour, strength):
    """Black flecks drawn out along the rays. Places: share across the fin, share along it, half width, half length."""
    dark = np.zeros(m.along.shape)
    for across, along, wide, long in places:
        dark = np.maximum(dark, step(1.25, 0.80, np.hypot((m.position - across) / wide, (m.along - along) / long)))
    return mix(colour, SPOT, strength * dark)


CAUDAL_FLECKS = [(0.16, 0.30, 0.020, 0.07), (0.27, 0.20, 0.024, 0.07), (0.33, 0.44, 0.018, 0.06), (0.42, 0.28, 0.022, 0.08), (0.52, 0.42, 0.020, 0.07),
                 (0.60, 0.22, 0.026, 0.07), (0.68, 0.46, 0.018, 0.06), (0.76, 0.28, 0.022, 0.07), (0.86, 0.40, 0.020, 0.06), (0.22, 0.52, 0.016, 0.05)]
ANAL_FLECKS = [(0.30, 0.30, 0.045, 0.10), (0.46, 0.46, 0.040, 0.09), (0.58, 0.26, 0.045, 0.09), (0.70, 0.48, 0.038, 0.09), (0.40, 0.68, 0.030, 0.07), (0.80, 0.30, 0.036, 0.08)]


def paint_caudal(m, p, q, fin):
    """Pinkish at the root with pale rays, then blackish, with a broad orange-red edge."""
    fray = 0.12 * (noise(m.position * 16, m.along * 3, 88) - 0.5)
    colour = ramp(m.along + fray, [0.0, 0.16, 0.42, 0.80, 1.0], [(108, 84, 78), (132, 98, 88), (82, 61, 58), FIN_DARK, (74, 54, 50)])
    colour = mix(colour, (190, 144, 126), 0.42 * step(0.022, 0.007, m.ray) * step(0.06, 0.18, m.along) * step(0.85, 0.50, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 9, m.along * 4, 87) - 0.5))[..., None]
    colour = flecks(m, CAUDAL_FLECKS, colour, 0.80)
    hem = edge_of(p, q, fin) + 0.035 * (noise(m.position * 18, m.along * 2, 86) - 0.5)
    colour = mix(colour, RIM, 0.90 * step(0.125, 0.075, hem))
    colour = mix(colour, (240, 156, 124), 0.40 * step(0.050, 0.020, hem))
    return colour, rounded(m, 0.020)


def paint_anal(m, p, q, fin):
    """Pinkish foot, dark spotted middle, orange-red edge."""
    fray = 0.14 * (noise(p * 9, q * 9, 46) - 0.5)
    colour = ramp(m.along + fray, [0.0, 0.20, 0.45, 1.0], [(206, 156, 138), (178, 122, 106), (112, 78, 72), (90, 62, 58)])
    colour = mix(colour, (222, 150, 126), 0.36 * step(0.024, 0.008, m.ray) * step(0.05, 0.2, m.along))
    colour = flecks(m, ANAL_FLECKS, colour, 0.80)
    hem = edge_of(p, q, fin) + 0.030 * (noise(p * 12, q * 12, 47) - 0.5)
    colour = mix(colour, RIM, 0.88 * step(0.125, 0.075, hem) * step(-0.02, 0.05, m.along - 0.15))
    return colour, rounded(m, 0.020) | (within(p, q, fin) & (m.along < 0.08))


def paint_paired(m, p, q, fin, seed, spots):
    """Pectoral and pelvic fins: salmon pink with paler rays."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(206, 152, 134), (208, 134, 112), FIN_PINK, (232, 146, 116)])
    colour = mix(colour, (240, 190, 166), 0.50 * step(0.022, 0.008, m.ray) * step(0.05, 0.2, m.along) * step(1.0, 0.8, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 7, m.along * 4, seed) - 0.5) - 0.12 * step(0.14, 0.0, m.along))[..., None]
    return flecks(m, spots, colour, 0.65), rounded(m, 0.020)


FIN_PAINTERS = {
    "anal": paint_anal,
    "caudal": paint_caudal,
    "pectoral": lambda m, p, q, fin: paint_paired(m, p, q, fin, 71, [(0.24, 0.30, 0.060, 0.07), (0.45, 0.48, 0.050, 0.06), (0.62, 0.30, 0.045, 0.05)]),
    "pelvic": lambda m, p, q, fin: paint_paired(m, p, q, fin, 76, []),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("adipose", lambda mask, attrs: paint_adipose(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["mouth"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (178, 100, 92), True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 5, 9, FOLD - 1], [(216, 180, 162), (190, 134, 118), (130, 58, 54), (92, 38, 38)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 4)
    for name in ("long", "outer", "inner"):
        px, py = LAYOUT[name]
        strip = paint_barbel(name)
        box = slice(py, py + strip.shape[0]), slice(px, px + strip.shape[1])
        colour[box], alpha[box] = strip, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        alpha[paintkit.grow(mask, 1)] = False   # what a neighbour bled into the margin would hang in the water beside the fin
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def travelling_wave(clip, reach, waves, cycles=1.0):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, units), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps the stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def curve(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 0.45, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (BODY_PIVOT - ahead)
        at, where, directions = curve(ahead, phase) + slope * (last - ahead), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 7.0):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def animations():
    clips = {}
    sides = (("right", 1), ("left", -1))

    # Hovering low over the ground: the soft body is never straight, a slow bend wanders down to the tail.
    idle = animkit.Clip(3.0, 36)
    travelling_wave(idle, [(0, 0.02), (2.1, 0.04), (3.5, 0.11), (4.75, 0.19), (6.2, 0.29), (7.2, 0.37)], 0.8)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.02 + 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 5 * animkit.sine(phase, 1, 250)))
    for side, sign in sides:
        lag = 0 if sign > 0 else 140
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 3, l + 80), s * (4 + 9 * animkit.sine(phase, 3, l)), s * (3 + 7 * animkit.sine(phase, 3, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 3 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (0, s * 8 * animkit.sine(phase, 1, l), s * (2 + 5 * animkit.sine(phase, 1, l + 70))))
        idle.rotate(f"barbel_tip_{side}", lambda phase, s=sign, l=lag: (0, s * 9 * animkit.sine(phase, 1, l + 60), s * 3 * animkit.sine(phase, 1, l + 110)))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 40), s * 7 * animkit.sine(phase, 2, l + 90), s * 2))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # A slow, snake-like cruise, a little more than one beat a second: the wave takes in the whole trunk, only the head stays calm.
    swim = animkit.Clip(0.85, 22)
    travelling_wave(swim, [(0, 0.12), (1.4, 0.09), (2.1, 0.14), (3.5, 0.27), (4.75, 0.40), (6.2, 0.53), (7.2, 0.62)], 0.92)
    swim.rotate("anal_fin", lambda phase: (0, 0, 5 * animkit.sine(phase, 1, 260)))
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 5 * animkit.sine(phase, 1, 90 * s)), s * (4 + 4 * animkit.sine(phase, 1, 40))))
        swim.hold(f"pelvic_{side}", "rotation", (3, sign * 10, sign * 3))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 10 + 5 * animkit.sine(phase, 1, 120), s * (3 + 3 * animkit.sine(phase, 1, 60 * s))))
        swim.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, s * 4 + 7 * animkit.sine(phase, 1, 190), s * 2 * animkit.sine(phase, 1, 100 * s)))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (-1 + 2 * animkit.sine(phase, 1, 90), s * 7 + 5 * animkit.sine(phase, 1, 150), s * 3))
    clips["swim"] = swim

    # Fleeing: five hard beats a second, paired fins and whiskers swept back.
    dart = animkit.Clip(0.2, 14)
    travelling_wave(dart, [(0, 0.17), (1.4, 0.11), (2.1, 0.18), (3.5, 0.33), (4.75, 0.49), (6.2, 0.65), (7.2, 0.77)], 0.80)
    dart.hold("anal_fin", "scale", (1, 0.75, 1))
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 24, sign * 2))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 32 + 2 * animkit.sine(phase, 1, 120), s * 2))
        dart.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, s * 8 + 4 * animkit.sine(phase, 1, 190), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (1, s * 14 + 4 * animkit.sine(phase, 1, 150), s * 2))
    clips["dart"] = dart

    # Out of the water, on its left side: the heavy body curls to one side and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.16 + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("rear_2", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (32 - 8 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 34 + 4 * curl(phase), 0))
        flop.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, s * 8 + 4 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (1, s * 14 + 3 * curl(phase), 0))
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


def check_bends(clips):
    """The sleeves inside the joints are cut for the angles in BENDS."""
    for name, clip in clips.items():
        for bone, bend in zip(CHAIN[1:], BENDS):
            if "rotation" in clip.bones.get(bone, {}):
                most = max(abs(value[1]) for value in clip.bones[bone]["rotation"].values())
                assert most <= bend, f"{bone} turns by {most} degrees in {name}"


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.1)))
    motions = animations()
    check_bends(motions)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, motions)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
