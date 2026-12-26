"""Jaguar cichlid (Parachromis managuensis): model, texture and animations.

    python tools/species/jaguar_cichlid.py            writes the three asset files
    python tools/species/jaguar_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of living fish
seen from the side: gill cover to 36 % of the total length, greatest depth 33 % (41 % without the tail fin),
tail stalk 11 %, dorsal fin from 29 to 72 %, anal fin from 55 to 71 %, eye 6 %.

No reference shows the width; it follows the usual cichlid of this build, about two fifths of the depth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "jaguar_cichlid"
WIDTH, HEIGHT = 512, 256
DENSITY = 76        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 100
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.20, 1.760, 0.205, 0.330),
    (1.62, 1.925, 0.200, 0.360),
    (2.15, 2.045, 0.200, 0.386),
    (2.68, 2.050, 0.205, 0.384),
    (3.08, 1.970, 0.285, 0.352),
    (3.50, 1.795, 0.530, 0.292),
    (3.95, 1.565, 0.830, 0.212),
    (4.25, 1.505, 0.885, 0.150),
    (4.55, 1.510, 0.875, 0.045),
])
JOINTS = (3.08, 3.95, 4.55)         # body | rear | tail | caudal fin
AXIS = 1.195                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.030), (0.72, 0.145), (0.955, 0.360), (1.00, 0.590), (0.84, 0.800), (0.50, 0.950)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.540), (0.82, 0.755), (0.52, 0.920)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.240, 0.000, 0.985), (0.200, 0.000, 0.955), (0.155, 0.000, 0.920), (0.115, 0.000, 0.885), (0.092, 0.000, 0.860),
     (0.098, 0.000, 0.815), (0.170, 0.000, 0.815), (0.210, 0.000, 0.822)],
    [(0.340, 0.000, 1.060), (0.332, 0.085, 1.045), (0.305, 0.150, 0.990), (0.240, 0.182, 0.880), (0.205, 0.190, 0.818),
     (0.198, 0.180, 0.755), (0.270, 0.095, 0.785), (0.320, 0.000, 0.800)],
    [(0.600, 0.000, 1.265), (0.595, 0.100, 1.248), (0.580, 0.190, 1.165), (0.520, 0.255, 0.865), (0.470, 0.280, 0.765),
     (0.440, 0.264, 0.675), (0.460, 0.135, 0.725), (0.480, 0.000, 0.745)],
    [(1.180, 0.000, 1.745), (1.180, 0.118, 1.695), (1.170, 0.232, 1.530), (1.130, 0.338, 0.830), (0.960, 0.350, 0.665),
     (0.670, 0.312, 0.583), (0.680, 0.155, 0.640), (0.690, 0.000, 0.660)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(1.480, 0.000, 1.873), (1.480, 0.128, 1.828), (1.490, 0.272, 1.625), (1.520, 0.375, 1.020), (1.480, 0.386, 0.620),
     (0.980, 0.332, 0.365), (0.850, 0.195, 0.284), (0.795, 0.000, 0.268)],
    [(1.498, 0.000, 1.880), (1.498, 0.130, 1.835), (1.510, 0.274, 1.632), (1.545, 0.358, 1.020), (1.505, 0.366, 0.612),
     (1.005, 0.316, 0.355), (0.870, 0.188, 0.276), (0.815, 0.000, 0.260)],
    # the rear edge of the gill cover, with its blunt point
    [(1.800, 0.000, 1.968), (1.800, 0.145, 1.932), (1.840, 0.300, 1.700), (2.020, 0.398, 1.170), (1.975, 0.412, 0.720),
     (1.680, 0.355, 0.375), (1.400, 0.205, 0.225), (1.230, 0.000, 0.204)],
]
STEP = (0.0, 0.0, 0.005, 0.036, 0.045, 0.040, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    # the flesh of the tail thins out to nothing on the fin and spreads with it, so that no edge crosses the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.24
    end[:, 2] += 0.32
    return [
        *head,
        shoulder,
        section([2.15, 2.15, 2.17, 2.30, 2.28, 2.10, 1.92, 1.80], BODY_SHAPE),
        section(2.68, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.50, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.25, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=0.905, y=1.045, radius=0.160)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 2), "pectoral": (404, 107), "pelvic": (320, 140), "jaw": (404, 156), "dorsal_1": (2, 178), "dorsal_2": (142, 178),
          "anal": (274, 178), "maxilla": (4, 138), "eye": (4, 4), "mouth": (486, 212), "gills": (486, 222), "lip": (486, 232), "teeth": (496, 212)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit
SPINES, SPLIT = 17, 13  # of the dorsal fin: spiny rays, and the ray at the joint of the body, which both parts share


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def dorsal_rays():
    """One long fin: seventeen spines, soon of even height, then eleven soft rays drawn out into a point."""
    bases = np.linspace(1.62, 3.42, SPINES)
    lengths = [0.16, 0.26, 0.33, 0.375, 0.40, 0.41, 0.415, 0.42, 0.425, 0.43, 0.44, 0.45, 0.465, 0.485, 0.51, 0.545, 0.585]
    angles = np.radians(np.linspace(20, 36, SPINES))
    spines = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(3.86, 2.345), (4.12, 2.370), (4.43, 2.325), (4.76, 2.200), (4.64, 1.975), (4.47, 1.740), (4.31, 1.580), (4.16, 1.540)], 11)
    return spines + [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.51, 4.02, 11), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    # seven spines, eleven soft rays, drawn out into a point like those above
    bases = np.linspace(3.10, 3.98, 18)
    tips = along_contour([(3.20, 0.190), (3.34, 0.125), (3.58, 0.075), (3.92, 0.060), (4.28, 0.120), (4.68, 0.245), (4.50, 0.480), (4.29, 0.700), (4.13, 0.835)], 18)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: rounded.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.018, 0.21), (LENGTH - 0.075, 0.40), (LENGTH - 0.170, 0.55), (LENGTH - 0.310, 0.640), (LENGTH - 0.500, 0.645)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.60, AXIS + 0.27 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.80, 0.215), (0.98, 0.180), (1.07, 0.090), (1.06, -0.030), (0.97, -0.150), (0.82, -0.240), (0.64, -0.285), (0.47, -0.270), (0.34, -0.215)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.105, -0.105, 13), tips)]
    tips = along_contour([(0.62, 0.130), (0.94, 0.065), (0.76, -0.040), (0.62, -0.125), (0.47, -0.180), (0.32, -0.170)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.060, -0.060, 9), tips)]
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 1], [0, 1, 3, 6, 9, SPLIT], embed=0.07),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 4, 7, 9, 10, 12, 14], embed=0.07),
        "anal": Fin(anal[::-1], [0, 3, 6, 8, 11, 14, 17], embed=0.07),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.355, 0.770, z(2.10)])
PECTORAL_ALONG = unit([0.36, -0.06, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.06]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.155, 0.235, z(2.18)])
PELVIC_ALONG = unit([0.26, -0.27, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.170, 0.000, 0.790), (0.055, 0.000, 0.888), (0.000, 0.000, 0.845), (0.022, 0.000, 0.735), (0.110, 0.000, 0.625)],
    [(0.210, 0.000, 0.750), (0.120, 0.128, 0.852), (0.055, 0.146, 0.785), (0.085, 0.124, 0.662), (0.165, 0.000, 0.560)],
    [(0.420, 0.000, 0.600), (0.350, 0.228, 0.748), (0.330, 0.256, 0.655), (0.355, 0.208, 0.520), (0.400, 0.000, 0.425)],
    [(0.620, 0.000, 0.510), (0.565, 0.288, 0.650), (0.550, 0.306, 0.555), (0.565, 0.246, 0.422), (0.600, 0.000, 0.330)],
    [(0.880, 0.000, 0.420), (0.790, 0.320, 0.505), (0.785, 0.330, 0.430), (0.900, 0.228, 0.248), (0.870, 0.000, 0.232)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.400, z(0.800)])
GAPE = 34  # degrees of a wide strike

# The upper lip with the maxilla behind it, which ends below the front of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.225, 0.862), (0.235, 0.762), 0.008), ((0.450, 0.788), (0.440, 0.655), 0.020), ((0.690, 0.700), (0.660, 0.545), 0.030), ((0.815, 0.605), (0.755, 0.485), 0.026)]

# Two canines in front in either jaw, seen when the mouth opens: jaw, place, half width, height of the tip above or below it.
CANINES = ((True, (0.150, 0.085, 0.800), 0.018, 0.075), (False, (0.215, 0.120, 0.775), 0.018, -0.085))


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, 6), sides=(1,)):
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


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.10, 0))
    body = model.bone("body", "root", (0, 1.10, z(2.05)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.62), z(1.62)))
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(3.12), z(3.12)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    loft.flat[0][0][0] = loft.flat[0][1][0] + 0.8  # keeps the first quad of the forehead convex on the texture
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.14 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < THROAT and k >= LIP and (i, k) != (THROAT - 1, LIP):  # palate; the last of its faces is the skin at the corner of the mouth
            # the last one ends as skin, because its lower edge shows under the chin when the jaw drops
            (left, upper), right = LAYOUT["lip"], LIP_LENGTH - 1.5
            behind = [(left + a, upper + b) for a, b in ((right, 1.5), (3.5, 1.5), (3.5, 4.5), (right, 4.5))]
            last = i == THROAT - 1
            mesh.add(points, behind if last else patch("mouth"), outward=(0, -1, -0.3), island="lip" if last else "mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            if (i, k) != (THROAT - 1, LIP):
                skin(mesh, points, flat, attrs, side, axis(i, points))
            else:  # the corner of the mouth, once more on the inside for the open mouth; triangles, so that all of them fold the same way
                for fold in ((0, 1, 2), (0, 2, 3)):
                    skin(mesh, *([part[j] for j in fold] for part in (points, flat, attrs)), side, axis(i, points))
                centre = np.mean(points, axis=0)
                a, b, c, e = [centre + 1.15 * (p - centre) - (0.028 * side, -0.007, 0.035) for p in points]
                for corners in ((a, b, c), (a, c, e)):
                    mesh.add(corners, patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        # the strong pattern would betray it: it draws the colours at the joint out over the gap instead of repeating those beside it
        sleeve.flat[0] = sleeve.flat[1] - (1.0, 0)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if index == FIRST_CAUDAL else None):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            # in front it is the lip, which shows from above where the jaw projects beyond the snout
            x, y = LAYOUT["lip"]
            front, back = [(x + 1.5, x + 2.5), (x + 2.5, x + LIP_LENGTH - 1.5)][min(i, 1)]
            lip_uv = [(front, y + 1.5), (back, y + 1.5), (back, y + 4.5), (front, y + 4.5)]
            jaw.add(points, lip_uv if i < 2 else patch("mouth"), outward=(0, 1, 0), island="lip" if i < 2 else "mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.10 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.248, 0.700, z(0.430)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.225, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.302, 0.480, z(0.690)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    for below, (d, x, y), half, height in CANINES:
        for side in (1, -1):
            foot = np.array([x * side, y, z(d)])
            corners = [foot - (0, 0, half), foot + (0, 0, half), foot + (0, height, 0)]
            (jaw if below else body).add(corners, patch("teeth", 3), outward=(side, 0, 0), island="teeth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.007 * i) for i in range(20)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # Below and behind, where the plate stands free, it has a narrow rim. It shows texels a little inside the plate, so that it never meets those beyond its edge
    rim = lambda p, q: (p[0], p[1] + 0.12 * (q[1] - p[1]), p[2])
    sunk = lambda p: (p[0] - (0.042, 0, 0), p[1], p[2])
    above, below = [rim(p, q) for p, q in zip(upper, lower)], [rim(q, p) for p, q in zip(upper, lower)]
    ends = [rim(above[3], above[2]), rim(below[3], below[2])]
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(3)]
    edges = [([below[i], below[i + 1], sunk(below[i + 1]), sunk(below[i])], (0.2, -1, 0)) for i in range(3)]
    edges += [([*ends, sunk(ends[1]), sunk(ends[0])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward, own in [(plate, (1, 0, 0), side > 0) for plate in plates] + [(*edge, False) for edge in edges]:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=not own)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.026) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    # they take their light from the side that lies up when the fish flops
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.020)
    far_jaw(model, chin, chin_corner)
    return model, parts


def far_jaw(model, chin, chin_corner):
    """From afar the lower jaw is a thin copy of the throat. This one is deep in the chin: gives it its depth and its own colours."""
    lip = np.array([ring[LIP] for ring in HEAD[:THROAT + 1]])
    for face in model.far["body"].faces:
        points = np.array(face.points)
        d = points[:, 2] + LENGTH / 2
        under = np.interp(d, lip[:, 0], lip[:, 2]) - points[:, 1]
        if face.island != "skin" or d.max() > lip[-1, 0] + 1e-6 or under.min() < -1e-3:
            continue
        rows = np.where(under < 1e-3, 2, np.where(np.abs(points[:, 0]) > 1e-3, 3, 4))  # the points of the jaw's rings
        points[:, 1] -= 0.10 * (rows > 2) * step(lip[-1, 0] - 0.18, lip[-2, 0], d)
        face.points = [tuple(float(c) for c in point) for point in points]
        flat, at = np.array(chin.flat), np.array(chin.rings)[:, :, 2] + LENGTH / 2
        face.uvs = [tuple(float(np.interp(along, at[:, row], flat[:, row, c])) + chin_corner[c] for c in (0, 1)) for along, row in zip(d, rows)]

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The pattern
# of the flank lies in (d, u): u is the height on the skin as the texture unrolls it, equal to y on the flank.

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.28, 0.40, 0.52, 0.64, 0.76, 0.88, 1.00],
                 [(92, 94, 64), (112, 112, 76), (150, 142, 104), (206, 184, 160), (230, 202, 188), (236, 210, 184), (240, 214, 160), (238, 214, 142), (236, 220, 166), (238, 226, 188)])
SNOUT = ([0.00, 0.20, 0.45, 0.70, 1.00], [(92, 94, 58), (118, 118, 74), (158, 152, 102), (188, 172, 98), (204, 184, 92)])
CHEEK = ([0.00, 0.12, 0.26, 0.40, 0.55, 0.70, 0.85, 1.00],
         [(92, 94, 62), (114, 114, 78), (160, 146, 110), (222, 188, 160), (234, 198, 168), (240, 204, 138), (236, 208, 124), (226, 208, 138)])
DARK = (34, 28, 28)
DARK_BACK = (42, 42, 30)
SCALE = (4.0, 4.0)  # texels: large scales, about 80 along the flank with every second row between those of the last
# The row of black blotches along the middle of the flank: d, u, half length, half height.
BLOTCHES = ((2.200, 1.300, 0.135, 0.100), (2.560, 1.285, 0.125, 0.150), (2.940, 1.270, 0.115, 0.160), (3.310, 1.255, 0.110, 0.155),
            (3.665, 1.235, 0.105, 0.140), (4.010, 1.215, 0.095, 0.125), (4.430, 1.200, 0.095, 0.115))
# Those of the head, as lines with a half width: two dark bands run from the eye over cheek and gill cover, with round spots between and below.
HEAD_MARKS = (
    # upper band: from the eye to the great blotch in the corner of the gill cover
    ([(1.115, 1.225), (1.120, 1.200)], 0.052), ([(1.290, 1.245), (1.400, 1.235)], 0.058), ([(1.610, 1.285), (1.830, 1.270)], 0.112),
    # lower band
    ([(1.085, 0.930), (1.220, 0.880), (1.390, 0.830)], 0.056), ([(1.600, 0.860), (1.690, 0.775), (1.860, 0.790)], 0.056),
    # nape
    ([(1.400, 1.440), (1.420, 1.425)], 0.062), ([(1.215, 1.470), (1.240, 1.455)], 0.058), ([(1.070, 1.390), (1.090, 1.370)], 0.040), ([(1.330, 1.640), (1.350, 1.620)], 0.052),
    ([(1.540, 1.540), (1.780, 1.460)], 0.050),
    ([(1.500, 1.690), (1.530, 1.650)], 0.040), ([(1.650, 1.680), (1.770, 1.625)], 0.038),
    # between the bands
    ([(1.310, 1.075), (1.330, 1.065)], 0.050), ([(1.585, 1.040), (1.650, 1.050)], 0.044), ([(1.740, 1.010), (1.755, 0.965)], 0.052), ([(1.905, 0.980), (1.925, 0.910)], 0.042),
    # below them
    ([(1.030, 0.765), (1.200, 0.700)], 0.032), ([(1.320, 0.655), (1.350, 0.650)], 0.044), ([(0.945, 0.665), (0.955, 0.655)], 0.036), ([(1.055, 0.590), (1.090, 0.585)], 0.036),
    ([(1.470, 0.625), (1.475, 0.555)], 0.036), ([(0.960, 0.520), (0.975, 0.518)], 0.028), ([(1.090, 0.470), (1.115, 0.465)], 0.038), ([(1.245, 0.535), (1.390, 0.455)], 0.032),
    ([(1.640, 0.625), (1.680, 0.620)], 0.038), ([(1.810, 0.600), (1.830, 0.540)], 0.038), ([(1.490, 0.440), (1.690, 0.510)], 0.030), ([(1.200, 0.385), (1.230, 0.380)], 0.032),
    ([(1.350, 0.350), (1.380, 0.355)], 0.032), ([(1.480, 0.335), (1.600, 0.375)], 0.026), ([(1.010, 0.390), (1.050, 0.395)], 0.026), ([(1.940, 0.760), (1.945, 0.720)], 0.034))


def blobs(d, u):
    """The spots of the flank as a field: each spot is highest in its middle, and where neighbours come close their sum joins them."""
    across, down = 0.134, 0.120
    a, b = np.floor(d / across), np.floor(u / down)
    total = np.zeros(np.shape(d))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            ca, cb = a + i, b + j
            one, two, three, four = (cell_random(ca, cb, seed) for seed in (21, 22, 23, 24))
            at_d = (ca + 0.5 + 0.34 * (one - 0.5) + 0.25 * (cb % 2)) * across
            at_u = (cb + 0.5 + 0.30 * (two - 0.5)) * down
            # taller than long behind, where the spots stand in upright rows
            long = 0.038 + 0.019 * three
            high = 0.035 + 0.015 * four + 0.012 * step(2.7, 3.6, d)
            total += (0.75 + 0.35 * one) * np.exp(-0.85 * (((d - at_d) / long) ** 2 + ((u - at_u) / high) ** 2))
    return total


def dark_flank(colour, d, u, t):
    """Lays the pattern over the flank: brown-black spots, and the row of great black blotches through its middle."""
    fray = 0.55 * (noise(d * 13, u * 13, 31) - 0.5) + 0.25 * (noise(d * 29, u * 29, 32) - 0.5)
    blotch = np.zeros(np.shape(d))
    for at_d, at_u, long, high in BLOTCHES:
        blotch = np.maximum(blotch, 1.25 - np.hypot((d - at_d) / long, (u - at_u) / high) + fray)
    # smaller towards the belly, larger towards the back
    field = blobs(d, u) + np.interp(t, [0.0, 0.25, 0.45, 0.70, 0.90, 1.0], [0.10, 0.10, 0.08, 0.04, -0.08, -0.28])
    field = field - 0.17 * step(0.27, 0.14, np.abs(u - 1.26)) * step(4.6, 4.4, d)  # few spots between the blotches, so that these stand out
    spots, blotch = step(0.44, 0.56, field), step(0.18, 0.32, blotch)
    brown = ramp(t, [0.10, 0.28, 0.55, 0.85], [(50, 50, 34), (46, 38, 34), (58, 46, 34), (92, 74, 46)])
    brown = mix(brown, DARK, step(0.35, 0.12, np.abs(u - 1.25)))
    return mix(mix(colour, brown, 0.95 * spots), DARK, 0.97 * blotch)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.34 + 0.24 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0.12, 0.88)
    colour = mix(ramp(share, *BACK_TO_BELLY), (216, 201, 154), step(4.42, 4.72, d))
    return dark_flank(colour, d, y, share)


def paint_skin(mask, attrs, skin_top):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    u = skin_top - (ys + 0.5) / DENSITY
    u = u + (y - u) * step(4.15, 4.50, d)

    # Scales: every second row is shifted by half a scale.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    chance = cell_random(column, row, 5)

    # Ground: olive back, flank between violet and cream, brassy below, pale belly.
    colour = ramp(np.clip(t + 0.05 * (noise(d * 1.8, t * 5, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    sheen = step(0.45, 0.75, noise(d * 2.3, u * 3.1, 9)) * step(0.20, 0.32, t) * step(0.66, 0.52, t)
    colour = mix(colour, (214, 176, 196), 0.45 * sheen)
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.90, 0.95, 1.0, 1.04, 1.05, 1.03, 0.99, 0.99, 1.0])[..., None]
    # A darker rim behind each scale, a glint on some.
    scaled = step(0.97, 0.84, t)
    rim = step(0.42, 0.80, np.hypot(cx - 0.20, (cy - 0.5) * 0.95))
    shade = 1 + scaled * (0.03 - 0.075 * rim + 0.06 * (chance - 0.5))
    colour *= shade[..., None]

    colour = dark_flank(colour, d, u, t) * (1 + 0.6 * (shade - 1))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.28 * (arc < 0.026) * (d > 1.60) * (d < 4.05) - 0.12 * ((girth - arc) < 0.026) * (d > 3.08) * (d < 4.0))[..., None]
    colour = mix(colour, tail_root(d, y), step(4.35, 4.52, d))
    # Shadow under the gill cover, pale skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (222, 196, 132), 0.60 * step(1.0, 0.5, np.hypot((d - 2.12) / 0.07, (y - 0.770) / 0.13)))
    colour *= (1 - 0.40 * step(0.24, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, u, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.6, GILL_RING - 0.1, ring) * step(2.05, 1.95, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def marks(d, y):
    """Strength 0..1 of the spots and bands of the head."""
    fray = 0.050 * (noise(d * 11, y * 11, 18) - 0.5) + 0.020 * (noise(d * 31, y * 31, 19) - 0.5)
    best = np.zeros(np.shape(d))
    for points, half in HEAD_MARKS:
        best = np.maximum(best, step(0.007, -0.007, paintkit.polyline_distance(d, y, points)[0] - half + fray))
    return best


def paint_head(mask, x, y, d, k, ring, t, u, xs, ys):
    """Bare olive snout with yellow lips, spotted cheek and gill cover, pale throat."""
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.09, 0.44, 0.67, 1.0, 1.5], [0.78, 0.62, 0.50, 0.30, 0.20])
    high = np.interp(d, [0.09, 0.34, 0.60, 1.18, 1.48, 1.80], [0.90, 1.06, 1.265, 1.745, 1.873, 1.968])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1) + 0.06 * (noise(d * 4.5, y * 5, 11) - 0.5)
    fall = np.clip(fall, 0, 1)
    spotted = step(0.92, 1.16, d + 0.14 * (noise(d * 5, y * 5, 14) - 0.5) + 0.20 * (0.85 - y))
    head = mix(ramp(fall, *SNOUT), ramp(fall, *CHEEK), spotted)
    head *= (1 + 0.07 * (noise(d * 14, y * 14 + x * 9, 12) - 0.5) + 0.03 * (cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # the crown is darkest along its middle
    head *= np.interp(k, [0.0, 0.7, 1.6, 2.2], [0.84, 0.95, 1.05, 1.0])[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    plate = (ring > THROAT + 1) * side
    swell = np.hypot(d - 1.22, (y - 0.74) * 0.9)
    head = mix(head, (244, 200, 124), 0.40 * (ring < THROAT) * side * step(0.36, 0.05, swell))
    head = mix(head, (214, 178, 190), 0.35 * plate * step(0.40, 0.70, noise(d * 6, y * 6, 15)) * step(0.62, 0.80, y))
    # small scales on cheek and gill cover
    row = np.floor(ys / 3.0)
    at = xs / 3.0 + 0.5 * (row % 2)
    rim = step(0.40, 0.78, np.hypot(at - np.floor(at) - 0.24, (ys / 3.0 - row - 0.5) * 0.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + spotted * side * step(0.88, 0.78, fall) * (0.025 - 0.065 * rim))[..., None]

    # the spots lie on the bones, the seams of the gill cover over them
    pattern = marks(d, y) * (k > 0.9) * (socket > 1.25) * (ring > 2)
    crown = step(0.44, 0.56, blobs(d, u) + 0.10) * step(2.05, 1.95, k) * step(1.35, 1.75, d)
    dark = mix(np.broadcast_to(np.array(DARK, float), head.shape), (78, 60, 34), 0.55 * step(0.64, 0.42, y))
    dark = mix(dark, DARK_BACK, step(0.30, 0.14, fall))
    head = mix(head, dark, 0.94 * np.maximum(pattern, crown))

    head = mix(head, (240, 214, 170), 0.32 * step(2.75, 3.5, k) * step(-0.14, -0.07, behind_edge) * (behind_edge < -0.03) * step(5.0, 4.6, k))
    head *= (1 - 0.34 * step(2.6, 3.3, k) * (behind_edge >= -0.03) * (behind_edge < 1.08) * step(5.4, 4.8, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.15 * plate * line(d, y, [(1.56, 0.690), (1.78, 0.670), (1.93, 0.640)], 0.006))[..., None]
    head = mix(head, (240, 208, 178), 0.65 * step(GILL_RING - 0.11, GILL_RING - 0.06, ring) * step(2.4, 2.9, k) * step(6.9, 6.2, k))
    head *= (1 - 0.12 * step(5.2, 5.6, k) * (ring > THROAT + 1) * (step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.35))) + step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.65)))))[..., None]

    # The eye sits in a dark ring. One nostril on each side before it, as in all cichlids.
    head *= (1 - 0.34 * step(1.36, 1.12, socket) * (k > 1.6))[..., None]
    head = mix(head, (44, 42, 26), 0.9 * (np.hypot(d - 0.500, y - 0.985) < 0.020))

    # The upper lip, and the shadow above it that sets the plate off.
    jaw = ring < THROAT
    head = mix(head, (200, 182, 104), 0.60 * jaw * step(4.0, 4.5, k) * step(3.0, 2.2, ring))
    head *= (1 - 0.30 * jaw * (k > 4.55) * (d > 0.22) * step(3.4, 2.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.800, 0.470)])
    head *= (1 - 0.42 * step(0.042, 0.012, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Yellow-olive, with a pale lip parted from the chin by a groove."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.14, 2.34, 2.6, 3.2, 4.0], [(84, 70, 40), (140, 124, 66), (208, 190, 112), (216, 196, 112), (164, 146, 80), (150, 134, 72), (186, 168, 88), (206, 188, 108), (220, 206, 140)])
    colour = mix(colour, (142, 134, 78), 0.45 * step(0.30, 0.02, d + 0.08 * (noise(d * 10 + x * 7, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.10, 0.27, 0.53, 0.80], [0.025, 0.072, 0.125, 0.140])
    colour *= (1 - 0.18 * step(0.020, 0.008, np.abs(x - seam)) * (k > 2.6) * step(0.10, 0.22, d))[..., None]
    colour *= (1 + 0.07 * (noise(d * 14, k * 4 + x * 7, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The plate: yellow olive, brightest along its middle, with a seam and a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.10, 0.24, 0.45, 0.80, 0.94], [(140, 126, 72), (208, 190, 116), (222, 204, 128), (200, 178, 98), (122, 102, 56)])
    colour = mix(colour, (140, 134, 82), 0.35 * step(0.45, 0.25, d))
    return colour * (1 + 0.06 * (noise(d * 14, y * 14, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Red-brown iris, an orange ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(170, 66, 36), (136, 46, 30), (84, 36, 26)])
    colour = np.where((radius < 0.60)[..., None], (240, 128, 60), colour)
    colour = np.where((radius < 0.49)[..., None], (14, 13, 16), colour)
    colour = np.where((radius > 0.88)[..., None], (48, 40, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 246, 240), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0085):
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



FIN_DARK = (40, 34, 30)


def bars(m, high, pitch, lean, first=0, share=0.52, halves=2.0, slant=0.0):
    """Strength 0..1 of dark spots on the membranes, in rows across the fin. `high` is the height above the base,
    `lean` how much further out a row lies on each membrane than on the one before. Beyond `halves` of the fin, where
    the rays have split, each membrane carries two. `slant` tilts the spots within their membrane."""
    split = m.along > halves
    cell = np.where(split, 2 * m.cell + (m.across > 0.5), 2 * m.cell + 0.5) + slant * (m.across - 0.5)
    across = np.where(split, 2 * m.across % 1, m.across)
    chance = cell_random(2 * (m.cell + first) + split * (m.across > 0.5), 0 * m.cell, 77)
    row = (high / pitch - lean * (0.5 * cell + first) + 0.22 * (chance - 0.5)) % 1
    return step(share, share - 0.16, row) * step(0.0, 0.10, row) * step(0.02, 0.14, across) * step(0.98, 0.86, across) * m.inside


def paint_dorsal(m, p, q, first):
    """Pale straw membranes, each crossed by slanting dark bars; behind they become rows of spots. `first` is the number of the first ray shown."""
    index = m.cell + m.across + first
    high = q - np.interp(p, *_BACK)
    spiny = index < SPINES - 1
    colour = ramp(np.clip(high / 0.5, 0, 1), [0.0, 0.25, 0.7, 1.0], [(140, 132, 88), (204, 194, 142), (222, 214, 168), (206, 194, 142)])
    # those of the soft part are shorter, two beside each other where the rays have split
    dark = np.where(spiny, bars(m, high, 0.118, -0.62, first, 0.55, slant=1.6), bars(m, high, 0.108, -0.62, first, 0.54, halves=0.42, slant=0.5))
    # the scaly foot of the fin is as dark as the back
    dark = np.maximum(dark, step(0.075, 0.035, high + 0.03 * (noise(p * 14, q * 14, 61) - 0.5)))
    colour = mix(colour, FIN_DARK, 0.92 * dark)
    colour = mix(colour, (52, 44, 34), 0.75 * step(0.90, 0.97, m.along) * ~spiny)
    ray = np.where(spiny, 0.0135, 0.0075)
    bone = (m.ray < ray) & (m.along <= 1.0)
    colour = np.where(bone[..., None], mix(colour, (196, 184, 120), np.where(spiny, 0.95, 0.55)), colour)
    # the membrane is cut in behind each spine
    notch = np.interp(m.across, [0.0, 0.25, 0.6, 1.0], [0.99, 0.93, 0.84, 0.90])
    soft = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, (m.inside & (m.along <= np.where(spiny, notch, soft))) | (bone & spiny)


_BACK = (OUTLINE.at, OUTLINE.columns["top"])


def paint_anal(m, p, q, fin):
    """Nearly black, with broken pale rows that fade towards the edge."""
    base = np.interp(p, OUTLINE.at, OUTLINE.columns["bot"])
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(64, 54, 40), (46, 40, 38), (32, 30, 34)])
    pale = bars(m, base - q + 0.5 * np.clip(p - 3.98, 0, None), 0.135, 0.40, share=0.42, slant=0.9)
    colour = mix(colour, (190, 176, 128), 0.80 * pale * step(0.97, 0.55, m.along + 0.25 * (noise(p * 5, q * 5, 84) - 0.5)))
    colour = rays_of(m, colour, (88, 76, 58), 0.40, 0.6, 0.0070)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_tail_fin(m, p, q, fin):
    """Pale straw with rows of dark spots between the rays; its root still wears the pattern of the body."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(214, 198, 150), (220, 208, 162), (210, 200, 154), (150, 138, 104)])
    colour = rays_of(m, colour, (180, 164, 106), 0.55, 0.45, 0.0070)
    away = np.hypot(p - 4.45, (q - AXIS) * 0.9)
    dark = bars(m, away, 0.118, 0.45, halves=0.50)
    colour = mix(colour, FIN_DARK, 0.92 * dark)
    colour = mix(colour, (56, 46, 36), 0.70 * step(0.93, 0.985, m.along))
    colour = mix(tail_root(p, q), colour, step(4.84, 4.90, p + 0.34 * (noise(p * 7, q * 9, 88) - 0.5)))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_soft(m, seed, stops, ray, strength=0.42, branch=0.5, depth=0.03):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.09 * (noise(m.position * 20, m.along * 5, seed) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength, branch, 0.0075)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """Clear amber in life: brownish yellow, with dark flecks along the rays near the root."""
    colour, alpha = paint_soft(m, 90, [(196, 166, 88), (190, 162, 84), (182, 158, 88), (166, 146, 88)], (120, 96, 46), 0.50, 0.6)
    fleck = bars(m, p, 0.115, 0.42, share=0.40) * step(0.62, 0.30, p)
    return mix(colour, (72, 56, 32), 0.45 * fleck), alpha


FIN_PAINTERS = {
    "dorsal_1": lambda m, p, q, fin: paint_dorsal(m, p, q, 0),
    "dorsal_2": lambda m, p, q, fin: paint_dorsal(m, p, q, SPLIT),
    "anal": paint_anal,
    "caudal": paint_tail_fin,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, 93, [(112, 96, 66), (64, 56, 48), (44, 40, 40), (34, 32, 36)], (120, 104, 76), 0.38, 0.45),
}


def paint(model, parts):
    faces = model.faces()
    skin_top = (LAYOUT["skin"][1] - Loft(rings(), DENSITY, anchor=WIDEST).bounds()[0][1]) / DENSITY  # the height shown by the upper edge of the texture
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, skin_top)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 160, 132)), ("gills", (104, 50, 40)), ("teeth", (238, 232, 208))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(172, 156, 88), (206, 160, 132)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name.startswith("dorsal") else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def sink_dorsal(clip, deep):
    """Lays the long fin down: both parts sink into the back alike, so that they stay one."""
    for part in ("dorsal_fin_1", "dorsal_fin_2"):
        clip.hold(part, "position", (0, -deep, 0))


def animations():
    clips = {}

    # Hovering like an ambusher: the pectorals scull in turn, the soft fins and the tail ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.4, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-6 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second, two beats. The deep front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (11 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    sink_dorsal(swim, 0.07)
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 6))
    sink_dorsal(dart, 0.24)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.70 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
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
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 1.2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
