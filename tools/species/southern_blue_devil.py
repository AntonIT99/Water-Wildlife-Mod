"""Southern blue devil (Paraplesiops meleagris) of the rocky reefs of southern Australia: model, texture and animations.

    python tools/species/southern_blue_devil.py            writes the three asset files
    python tools/species/southern_blue_devil.py --layout   writes a texture that shows the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the tip of the lower jaw
to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the
entity's origin. The belly lies at 0.45, so that the long points of the anal and pelvic fins end just above 0.
Proportions are measured on photographs of living fish from the side: head 28 % of the total length, greatest
depth 31 %, tail stalk 12 %, dorsal fin from 28 to 66 %, anal fin from 47 to 66 %, the soft lobes of both
reaching over and under the tail fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "southern_blue_devil"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: a spot of the head is four texels wide
EYE_DENSITY = 100
LENGTH = 4.48


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.95, 1.806, 0.480, 0.375),
    (1.25, 1.830, 0.452, 0.400),
    (1.60, 1.806, 0.450, 0.404),
    (2.00, 1.738, 0.452, 0.386),
    (2.40, 1.635, 0.482, 0.346),
    (2.72, 1.515, 0.565, 0.294),
    (2.96, 1.400, 0.655, 0.246),
    (3.15, 1.318, 0.706, 0.200),
    (3.30, 1.280, 0.718, 0.150),
    (3.44, 1.276, 0.714, 0.090),
])
JOINTS = (2.42, 3.06, 3.44)         # body | rear | tail | caudal fin
AXIS = 0.995                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.034), (0.75, 0.140), (0.96, 0.330), (1.00, 0.550), (0.84, 0.785), (0.50, 0.945)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.97, 0.340), (1.00, 0.545), (0.84, 0.770), (0.50, 0.935)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the blunt snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the
# eye; between 4 and 5 the thick upper lip rolls outwards. The mouth falls steeply towards its corner.
HEAD = [
    [(0.112, 0.000, 1.300), (0.086, 0.000, 1.248), (0.066, 0.000, 1.196), (0.050, 0.000, 1.140), (0.048, 0.000, 1.112),
     (0.012, 0.000, 1.040), (0.090, 0.000, 1.035), (0.130, 0.000, 1.035)],
    [(0.176, 0.000, 1.392), (0.170, 0.100, 1.372), (0.156, 0.166, 1.312), (0.128, 0.208, 1.140), (0.120, 0.214, 1.068),
     (0.084, 0.232, 0.986), (0.150, 0.115, 1.005), (0.210, 0.000, 1.015)],
    [(0.300, 0.000, 1.540), (0.298, 0.132, 1.517), (0.290, 0.222, 1.448), (0.280, 0.302, 1.080), (0.278, 0.312, 0.970),
     (0.262, 0.328, 0.868), (0.300, 0.165, 0.910), (0.320, 0.000, 0.930)],
    [(0.600, 0.000, 1.712), (0.600, 0.150, 1.684), (0.602, 0.256, 1.600), (0.610, 0.370, 1.070), (0.596, 0.380, 0.880),
     (0.550, 0.368, 0.690), (0.550, 0.190, 0.730), (0.550, 0.000, 0.750)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it
    [(0.880, 0.000, 1.790), (0.880, 0.168, 1.758), (0.890, 0.284, 1.656), (0.940, 0.408, 1.160), (0.950, 0.420, 0.880),
     (0.840, 0.378, 0.648), (0.730, 0.222, 0.570), (0.670, 0.000, 0.560)],
    [(0.902, 0.000, 1.794), (0.902, 0.169, 1.762), (0.912, 0.284, 1.660), (0.962, 0.392, 1.160), (0.972, 0.402, 0.880),
     (0.862, 0.362, 0.642), (0.750, 0.216, 0.564), (0.690, 0.000, 0.556)],
    # the rear edge of the gill cover
    [(1.100, 0.000, 1.822), (1.100, 0.170, 1.784), (1.130, 0.298, 1.672), (1.262, 0.424, 1.150), (1.240, 0.430, 0.870),
     (1.070, 0.366, 0.616), (0.900, 0.212, 0.522), (0.790, 0.000, 0.520)],
]
STEP = (0.0, 0.0, 0.010, 0.046, 0.052, 0.044, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.16
    end[:, 2] += 0.22
    return [
        *head,
        shoulder,
        section([1.42, 1.42, 1.45, 1.60, 1.60, 1.46, 1.32, 1.24], BODY_SHAPE),
        section([1.92, 1.92, 1.92, 1.98, 1.98, 1.92, 1.86, 1.84], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.76, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.26, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 14
EYE = dict(d=0.448, y=1.262, radius=0.126)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (314, 2), "pectoral": (412, 2), "pelvic": (304, 229), "jaw": (402, 90), "maxilla": (480, 98),
          "eye": (481, 134), "dorsal_1": (2, 152), "anal": (136, 166), "dorsal_2": (304, 170),
          "mouth": (496, 210), "gills": (496, 220), "rim": (496, 230), "lip": (470, 240)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
NOSTRILS = ((0.262, 1.262), (0.205, 1.215))
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 11
ANAL_SPINES = 3


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: eleven spines, then the soft lobe with its long point.
    bases = np.linspace(1.26, 2.46, SPINES)
    lengths = [0.13, 0.19, 0.225, 0.245, 0.26, 0.27, 0.28, 0.295, 0.31, 0.325, 0.345]
    angles = np.radians(np.linspace(40, 50, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = [(2.92, 1.892), (3.16, 1.935), (3.44, 1.970), (3.76, 1.985), (4.08, 1.968), (4.36, 1.915), (3.98, 1.806), (3.68, 1.685), (3.42, 1.556), (3.22, 1.446)]
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), t) for b, t in zip(np.linspace(2.51, 2.98, len(tips)), tips))]
    # three short spines, ten soft rays
    tips = [(2.27, 0.345), (2.40, 0.265), (2.54, 0.200), (2.74, 0.150), (2.98, 0.105), (3.26, 0.066), (3.58, 0.036), (3.98, 0.012), (3.66, 0.160), (3.46, 0.280), (3.28, 0.400), (3.14, 0.505), (3.05, 0.590)]
    anal = [((b, float(bot(b))), t) for b, t in zip(np.linspace(2.10, 2.94, len(tips)), tips)]

    # Tail fin: a broad fan, longest in the middle.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.010, 0.13), (LENGTH - 0.045, 0.27), (LENGTH - 0.110, 0.39), (LENGTH - 0.215, 0.485), (LENGTH - 0.345, 0.520), (LENGTH - 0.480, 0.490)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.48, AXIS + 0.262 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.55, 0.46), (0.74, 0.475), (0.90, 0.38), (0.99, 0.20), (1.01, 0.00), (0.965, -0.20), (0.85, -0.38), (0.68, -0.48), (0.48, -0.475)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.155, -0.155, 15), tips)]
    # one spine and four soft rays, the second of them the longest; each soft ray is drawn as a pair
    tips = [(0.72, 0.122), (0.98, 0.095), (1.22, 0.030), (1.04, -0.040), (0.86, -0.100), (0.66, -0.135), (0.46, -0.130)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, len(tips)), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 10], embed=0.08),
        "dorsal_2": Fin(dorsal_2, [0, 2, 4, 6, 7, 9, 10], embed=0.09),
        "anal": Fin(anal[::-1], [0, 2, 4, 5, 7, 10, 12], embed=0.09),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 14], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.364, 0.930, z(1.46)])
PECTORAL_ALONG = unit([0.42, -0.06, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.14, 1, 0.04]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.150, 0.488, z(1.24)])
PELVIC_ALONG = unit([0.24, -0.29, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.80, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects a little beyond the snout. Ring 0 is again the profile on the plane
# of symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.120, 0.000, 0.950), (0.056, 0.000, 1.056), (0.000, 0.000, 0.984), (0.018, 0.000, 0.900), (0.080, 0.000, 0.830)],
    [(0.150, 0.000, 0.930), (0.090, 0.172, 1.008), (0.024, 0.192, 0.920), (0.062, 0.160, 0.826), (0.130, 0.000, 0.768)],
    [(0.310, 0.000, 0.810), (0.240, 0.274, 0.908), (0.206, 0.304, 0.800), (0.240, 0.240, 0.706), (0.290, 0.000, 0.660)],
    [(0.530, 0.000, 0.680), (0.500, 0.326, 0.756), (0.474, 0.340, 0.664), (0.496, 0.266, 0.600), (0.525, 0.000, 0.578)],
    [(0.760, 0.000, 0.640), (0.710, 0.292, 0.680), (0.700, 0.288, 0.636), (0.752, 0.204, 0.572), (0.700, 0.000, 0.558)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.735, z(0.680)])

# The maxilla, the plate whose broad blunt end lies below the rear of the eye: upper edge, lower edge, how far it stands out.
# Its last piece narrows on both sides, which rounds the end.
MAXILLA = [((0.190, 1.020), (0.180, 0.925), 0.026), ((0.432, 0.884), (0.375, 0.744), 0.042), ((0.556, 0.772), (0.505, 0.678), 0.026)]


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
    model.bone("root", None, (0, 1.1, 0))
    body = model.bone("body", "root", (0, 1.1, z(1.70)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.26), z(1.26)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.46), z(2.46)))
    model.bone("anal_fin", "rear", (0, bot(2.42), z(2.42)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < THROAT and k >= LIP and (i, k) != (THROAT - 1, LIP):  # palate; the last of its faces is the skin at the corner of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.04 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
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
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.01 * i) for i in range(20)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][1][0]), MAXILLA[0][0][1] - y]) * DENSITY, (skin_at + out, y, z(d))
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # below and behind, where the plate stands free, it has a narrow rim of one colour
    sunk = lambda p: p[0] - (0.06, 0, 0)
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(len(MAXILLA) - 1)]
    edges = [([a[0], b[0], sunk(b), sunk(a)], (0.2, -1, 0)) for a, b in zip(lower, lower[1:])]
    edges += [([upper[-1][0], lower[-1][0], sunk(lower[-1]), sunk(upper[-1])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, 0), island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)
        for corners, outward in edges:
            body.add([p * flip for p in corners], patch("rim"), outward=np.array(outward) * flip, island="rim")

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.044) for a in angles]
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0175)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The fish is one deep blue, so its form is told by lighter and darker blues round the girth, and the flanks
# are painted brighter than on a photograph, because the game gives them the least light.

GIRTH_STOPS = [0.00, 0.08, 0.20, 0.36, 0.54, 0.72, 0.87, 1.00]
BODY = (GIRTH_STOPS, [(22, 42, 132), (26, 52, 154), (36, 74, 192), (50, 98, 226), (54, 103, 232), (54, 102, 232), (62, 112, 242), (66, 114, 240)])
HEAD_BLUE = (GIRTH_STOPS, [(28, 38, 118), (32, 46, 138), (44, 66, 176), (58, 88, 214), (62, 94, 222), (66, 99, 226), (76, 110, 234), (80, 114, 234)])
SPOT_HEAD, SPOT_BODY, SPOT_FIN = (112, 172, 255), (116, 180, 255), (116, 180, 255)
FIN_BASE, FIN_MIDDLE, FIN_DARK = (52, 100, 232), (44, 86, 216), (24, 44, 142)
RAY = (36, 70, 192)
EDGE = (104, 178, 255)
OCELLUS = (1.105, 0.945)        # the one large spot on the gill cover


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def stamp(strength, cx, cy, reach_x, reach_y, value=1.0, soft=0.9):
    """Adds one spot, an ellipse with a soft rim, to a map of strengths; middle and reach in texels."""
    x0, x1 = int(max(cx - reach_x - 2, 0)), int(min(cx + reach_x + 3, strength.shape[1]))
    y0, y1 = int(max(cy - reach_y - 2, 0)), int(min(cy + reach_y + 3, strength.shape[0]))
    ys, xs = np.mgrid[y0:y1, x0:x1]
    away = np.hypot((xs + 0.5 - cx) / reach_x, (ys + 0.5 - cy) / reach_y)
    inside = np.clip((1 - away) * min(reach_x, reach_y) / soft + 0.5, 0, 1)
    strength[y0:y1, x0:x1] = np.maximum(strength[y0:y1, x0:x1], value * inside)


def body_spots(d, t):
    """Behind the gill cover every scale has its spot, so they stand in rows along the body, finer towards the tail."""
    strength = np.zeros(d.shape)
    for j, y in enumerate(np.arange(4.0, HEIGHT, 5.6)):
        for i, x in enumerate(np.arange(3.0, WIDTH, 7.4)):
            cx = x + 3.7 * (j % 2) + 3.0 * (paintkit.cell_random(i, j, 31) - 0.5)
            cy = y + 1.7 * (paintkit.cell_random(i, j, 32) - 0.5)
            iy, ix = int(cy), int(cx)
            if iy >= HEIGHT or ix >= WIDTH or not 0.95 < d[iy, ix] < 3.55:
                continue
            size = np.interp(d[iy, ix], [1.0, 1.8, 2.9, 3.5], [1.55, 1.35, 1.25, 1.20]) * (0.78 + 0.44 * paintkit.cell_random(i, j, 33))
            stamp(strength, cx, cy, 1.2 * size, size, np.interp(d[iy, ix], [1.0, 1.8, 2.9, 3.5], [0.95, 0.82, 0.78, 0.78]))
    return strength


def head_spots(allowed, d, seed, near=0.0):
    """On the head they are larger, round and scattered, smallest on the snout. They keep a distance from each other."""
    strength, rng = np.zeros(d.shape), np.random.default_rng(seed)
    ys, xs = np.nonzero(allowed)
    order = rng.permutation(len(ys))
    ys, xs = ys[order] + 0.5, xs[order] + 0.5
    free = np.ones(len(ys), bool)
    while free.any():
        i = int(np.argmax(free))
        at = d[int(ys[i]), int(xs[i])]
        free &= np.hypot(xs - xs[i], ys - ys[i]) > np.interp(at, [0.1, 0.5, 1.0], [5.6, 7.4, 8.6])
        size = np.interp(at, [0.1, 0.5, 1.0], [1.25, 1.75, 2.15]) * rng.uniform(0.82, 1.18)
        stamp(strength, xs[i], ys[i], size, size * rng.uniform(0.95, 1.2))
    return strength


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def skin_end(y):
    """Where the skin of the stalk ends on the tail fin: in tongues that run out along the rays, not in a straight edge."""
    return 3.575 + 0.045 * np.cos((y - AXIS) * 2 * np.pi / 0.105) - 0.10 * np.abs(y - AXIS)


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    share = np.clip(0.5 - (y - AXIS) / 0.60, 0, 1)
    colour = ramp(share, [0.0, 0.25, 0.55, 0.85, 1.0], [(42, 84, 210), (52, 100, 230), (55, 104, 234), (55, 103, 233), (60, 109, 238)])
    return mix(colour, FIN_BASE, step(3.30, 3.66, d + 0.10 * (noise(d * 9, y * 14, 8) - 0.5)))


def paint_skin(mask, attrs):
    x, y, zed, k, ring, t = (attrs[..., i] for i in range(6))
    d = zed + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ramp(np.clip(t + 0.05 * (noise(d * 2.4, y * 4, 3) - 0.5), 0, 1), *BODY)
    colour *= (1 + 0.10 * (noise(d * 3.0, y * 3.6, 1) - 0.5))[..., None]
    # scales: each has a faintly darker rear edge
    row = np.floor(ys / 3.0)
    colour *= (1 - 0.055 * (((xs + 4 * (row % 2)) % 8) < 2) * step(1.2, 1.5, d))[..., None]
    # a dark line where fins stand on the body
    colour *= (1 - 0.22 * (arc < 0.026) * (d > 1.24) * (d < 3.0) - 0.16 * ((girth - arc) < 0.028) * (d > 2.08) * (d < 2.96))[..., None]
    colour = mix(colour, tail_root(d, y), step(2.86, 3.30, d))
    colour = mix(colour, SPOT_BODY, body_spots(np.where(mask, d, 0), t) * (arc > 0.03) * (girth - arc > 0.03))
    behind = ring - (GILL_RING + 1)

    head = paint_head(mask, x, y, d, k, ring, t)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(0.62, 1.12, d) * step(2.3, 1.7, k))
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    # shadow under the gill cover
    colour *= (1 - 0.42 * step(0.26, 0.02, behind) * (behind >= 0) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]
    return colour


def paint_head(mask, x, y, d, k, ring, t):
    """Darker and more violet than the body, with the relief of cheek and gill cover."""
    head = ramp(np.clip(t + 0.05 * (noise(d * 4.0, y * 4.5, 11) - 0.5), 0, 1), *HEAD_BLUE)
    head *= (1 + 0.08 * (noise(d * 10, y * 10 + x * 7, 12) - 0.5))[..., None]
    # the front of the snout is not painted by its own short girth
    head = mix(head, (46, 68, 178), 0.7 * step(1.6, 0.4, ring) * (k > 1.0))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    edge = ring - THROAT
    side = step(1.9, 2.4, k)
    head = mix(head, (72, 102, 214), 0.50 * (ring < THROAT) * side * step(0.30, 0.05, np.hypot(d - 0.74, (y - 1.00) * 0.8)))
    head = mix(head, (70, 104, 220), 0.45 * (ring > THROAT + 1) * side * step(0.28, 0.05, np.hypot(d - 1.08, (y - 1.05) * 0.6)))
    head = mix(head, (84, 114, 214), 0.45 * step(2.75, 3.4, k) * step(-0.20, -0.10, edge) * (edge < -0.03) * step(5.6, 5.0, k))
    head = mix(head, (22, 30, 104), 0.60 * step(2.5, 3.4, k) * (edge >= -0.03) * (edge < 1.08) * step(6.2, 5.4, k))
    head = mix(head, (26, 34, 112), 0.50 * line(d, y, [(0.96, 1.40), (1.08, 1.46), (1.18, 1.40), (1.23, 1.28)], 0.006, 0.018) * (ring > THROAT + 1))

    # spots, but not on lips, eye, creases or the narrow middle of the back
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    allowed = mask & (socket > 1.36) & (x > 0.050) & (k < 6.4) & ~((ring > THROAT - 0.10) & (ring < THROAT + 1.1) & (k > 2.6))
    allowed &= ~((ring < THROAT) & (k > 3.9) & (ring < 3.2)) & (ring < GILL_RING - 0.14) & ~((ring > 3.1) & (ring < THROAT) & (k > 4.75))
    allowed &= np.hypot(d - OCELLUS[0], y - OCELLUS[1]) > 0.115
    allowed &= np.minimum(*(np.hypot(d - a, y - b) for a, b in NOSTRILS)) > 0.045
    allowed &= ~((ring > GILL_RING - 1.0) & (k < 1.9)) & ~((ring < 1.4) & (k < 3.2) & (x < 0.075))
    spots = head_spots(allowed, np.where(mask, d, 0), 7)
    head = mix(head, SPOT_HEAD, 0.94 * spots)
    # the one large spot of the gill cover, with its dark ring
    away = np.hypot((d - OCELLUS[0]) * 0.95, y - OCELLUS[1]) * (ring < GILL_RING + 0.02) + 9 * (ring < THROAT + 1)
    head = mix(head, (20, 28, 104), 0.75 * step(0.088, 0.068, away))
    head = mix(head, (100, 164, 255), step(0.056, 0.040, away))
    # the bright line along the rear and lower edge of the gill cover
    head = mix(head, EDGE, 0.85 * step(GILL_RING - 0.13, GILL_RING - 0.07, ring) * step(3.6, 4.4, k) * step(6.9, 6.3, k))
    head = mix(head, (70, 112, 226), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.07, ring) * step(2.2, 2.8, k) * step(4.4, 3.6, k))

    # The eye sits in a dark fleshy socket under the edge of the skull. Two nostrils before it.
    head = mix(head, (26, 32, 102), 0.62 * step(1.46, 1.10, socket) * (k > 1.5))
    for at, size in zip(NOSTRILS, (0.018, 0.013)):
        head = mix(head, (16, 18, 64), 0.9 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.0))

    # The thick upper lip below its crease, and the shadow above the maxilla that sets the plate off.
    jaw = ring < THROAT
    lip = ramp(k, [4.0, 4.25, 4.65, 5.0], [(34, 44, 122), (64, 84, 172), (86, 108, 196), (62, 82, 168)])
    head = mix(head, lip, 0.95 * jaw * (k > 4) * step(3.0, 2.0, ring))
    head = mix(head, (24, 32, 104), 0.55 * jaw * step(0.26, 0.06, np.abs(k - 4.0)) * step(2.7, 1.8, ring))
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.500, 0.650)])
    return mix(head, (20, 28, 98), 0.62 * step(0.046, 0.010, away) * step(0.0, 0.22, share) * (k > 2.5) * jaw)


def paint_jaw(mask, attrs):
    """Thick slate blue lip, a groove under it, then the chin, which carries small spots only behind."""
    x, y, zed, k, ring, t = (attrs[..., i] for i in range(6))
    d = zed + LENGTH / 2
    colour = ramp(k, [1.0, 1.22, 1.5, 1.95, 2.15, 2.35, 2.6, 3.2, 4.0], [(28, 34, 100), (62, 82, 166), (88, 110, 198), (82, 104, 192), (56, 74, 156), (48, 64, 146), (70, 90, 176), (78, 100, 186), (82, 104, 190)])
    # the soft skin of the throat between the two bones of the jaw
    seam = np.interp(d, [0.08, 0.25, 0.45, 0.75], [0.026, 0.070, 0.125, 0.150])
    colour *= (1 - 0.20 * step(0.020, 0.008, np.abs(x - seam)) * (k > 2.6) * step(0.08, 0.18, d))[..., None]
    colour = mix(colour, (52, 72, 170), 0.85 * step(0.46, 0.60, d) * (k < 2.5))
    colour *= (1 + 0.07 * (noise(d * 12, k * 4 + x * 6, 7) - 0.5))[..., None]
    allowed = mask & (k > 2.55) & (k < 3.4) & (d > 0.26)
    return mix(colour, SPOT_HEAD, 0.80 * head_spots(allowed, np.where(mask, 0.3, 0), 5))


def paint_maxilla(mask, attrs):
    """The plate: plain like the lips in front, on its broad end two spots."""
    x, y, zed = (attrs[..., i] for i in range(3))
    d = zed + LENGTH / 2
    away, along = paintkit.polyline_distance(d, y, [(np.array(a) + b) / 2 for a, b, _ in MAXILLA])
    colour = ramp(away, [0.0, 0.035, 0.060, 0.075], [(64, 88, 196), (60, 84, 190), (52, 74, 176), (42, 60, 154)])
    colour = mix(colour, (78, 98, 186), step(0.35, 0.0, along))  # in front it takes the slate blue of the lips
    colour *= (1 + 0.06 * (noise(d * 12, y * 12, 51) - 0.5))[..., None]
    for at in ((0.455, 0.782), (0.395, 0.835)):
        colour = mix(colour, SPOT_HEAD, 0.92 * step(0.030, 0.018, np.hypot(d - at[0], y - at[1])))
    return colour


def paint_eye(attrs):
    """A dark blue iris with a thin golden ring round the big pupil, which is a little longer than high."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, pupil = np.hypot(a, b), np.hypot(a * 0.94, b * 1.06)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(74, 82, 150), (58, 62, 124), (38, 42, 96)])
    colour = np.where((pupil < 0.68)[..., None], (196, 150, 84), colour)
    colour = np.where((pupil < 0.58)[..., None], (12, 14, 40), colour)
    colour = np.where((radius > 0.90)[..., None], (24, 28, 84), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.095)[..., None], (214, 230, 255), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0080):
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


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def fin_spots(mask, p, q, fin, apart=0.105, gap=0.075, long=2.1, wide=1.25, clear=0.05, seed=0, start=0.03):
    """Rows of drawn-out spots between the rays. Rows are left out where the rays run too close together, so that they never melt into stripes."""
    strength = np.zeros(mask.shape)
    ys, xs = np.nonzero(mask)
    lines = np.concatenate([fin.rays[:1], (fin.rays[1:] + fin.rays[:-1]) / 2, fin.rays[-1:]])[1:-1]
    chosen = []
    for j, (base, tip) in enumerate(lines):
        span = np.hypot(*(tip - base))
        for s in np.arange(start + apart * (0.5 if j % 2 else 0.0), span - clear, apart):
            at = base + (tip - base) * s / span
            if any(np.hypot(*(at - other)) < gap for other in chosen):
                continue
            chosen.append(at)
            i = int(np.argmin((p[ys, xs] - at[0]) ** 2 + (q[ys, xs] - at[1]) ** 2))
            if np.hypot(p[ys[i], xs[i]] - at[0], q[ys[i], xs[i]] - at[1]) > 0.02:
                continue
            slope = (tip - base) / span * (1, -1)
            local_y, local_x = np.mgrid[max(ys[i] - 4, 0):ys[i] + 5, max(xs[i] - 4, 0):xs[i] + 5]
            keep = (local_y < HEIGHT) & (local_x < WIDTH)
            local_y, local_x = local_y[keep], local_x[keep]
            dx, dy = local_x - xs[i], local_y - ys[i]
            away = np.hypot((dx * slope[0] + dy * slope[1]) / long, (dy * slope[0] - dx * slope[1]) / wide)
            strength[local_y, local_x] = np.maximum(strength[local_y, local_x], np.clip((1 - away) * wide / 0.9 + 0.5, 0, 1))
    return strength


def spine_limit(across):
    """How high the membrane reaches behind a spine, as a share of the spines' length."""
    return np.interp(across, [0.0, 0.20, 0.60, 1.0], [0.98, 0.94, 0.80, 0.80])


def paint_spines(mask, m, p, q, fin):
    """Eleven spines, the membrane between them cut in, each with a bright blue tip."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(46, 88, 220), (56, 106, 242), (50, 98, 232)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.16 * step(0.16, 0.0, m.along))[..., None]
    colour = mix(colour, RAY, 0.5 * (m.ray < 0.0090))
    colour = mix(colour, SPOT_FIN, 0.82 * fin_spots(mask, p, q, fin, apart=0.095, gap=0.080, long=1.5, clear=0.10))
    limit = spine_limit(m.across)
    spines = (m.ray < 0.0110) & (m.along <= 1.0)
    colour = mix(colour, EDGE, 0.95 * step(0.24, 0.14, (limit - m.along)))
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(mask, m, p, q, fin, seed, dark=0.30, reach=0.24, bright=lambda m: 1.0, **spots):
    """A soft-rayed fin: royal blue with rows of spots, darker towards the margin, with an electric blue edge."""
    edge = edge_of(p, q, fin)
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [FIN_BASE, (53, 101, 233), FIN_MIDDLE, (40, 78, 208)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.12 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, RAY, 0.40)
    colour = mix(colour, FIN_DARK, dark * step(reach, 0.5 * reach, edge))
    colour = mix(colour, SPOT_FIN, 0.84 * fin_spots(mask, p, q, fin, **spots))
    colour = mix(colour, EDGE, 0.95 * bright(m) * step(0.034, 0.022, edge))
    return colour, m.inside & (m.along <= 1 - 0.020 * np.sin(np.pi * m.across))


def paint_dorsal(mask, m, p, q, fin):
    """The soft lobe, brightest along its upper edge."""
    return paint_soft(mask, m, p, q, fin, 81, dark=0.55, reach=0.16, bright=lambda m: np.interp(m.position, [0.0, 0.55, 0.70, 1.0], [1.0, 1.0, 0.55, 0.45]))


def paint_anal(mask, m, p, q, fin):
    """The same below; its rays are counted from behind."""
    return paint_soft(mask, m, p, q, fin, 84, dark=0.55, reach=0.16, bright=lambda m: np.interp(m.position, [0.0, 0.30, 0.45, 1.0], [0.45, 0.55, 1.0, 1.0]))


def paint_tail_fin(mask, m, p, q, fin):
    """The tail fin, whose first part still wears the colours of the stalk; before its bright edge lies a dark band."""
    colour, alpha = paint_soft(mask, m, p, q, fin, 87, dark=0.80, reach=0.26, long=2.8, wide=1.3, apart=0.125, gap=0.072, start=0.16, clear=0.17)
    root = step(3.56, 3.70, p + 0.05 * (noise(p * 9, q * 16, 88) - 0.5))
    # a little brighter, because the skin of the stalk is turned more towards the light
    return mix(tail_root(p, q), colour, np.maximum(root, step(0.06, 0.04, edge_of(p, q, fin)))), alpha


def paint_pectoral(mask, m, p, q, fin):
    """The broad pectoral fan: plainer than the others, with lighter rays, spots only on its fleshy root."""
    colour = ramp(m.along, [0.0, 0.14, 0.30, 0.65, 1.0], [(56, 104, 240), (58, 108, 242), (48, 92, 222), (50, 94, 222), (64, 108, 232)])
    colour *= (1 + 0.08 * (noise(m.position * 22, m.along * 5, 90) - 0.5) - 0.10 * step(0.08, 0.0, m.along))[..., None]
    colour = mix(colour, (106, 146, 244), 0.55 * ((m.ray < 0.0085) & (m.along > 0.12)))
    colour = mix(colour, (44, 76, 186), 0.35 * (np.abs(m.across - 0.5) * m.gap < 0.0085) * (m.along > 0.45))
    root = fin_spots(mask, p, q, fin, apart=0.075, gap=0.066, long=1.4, wide=1.15)
    colour = mix(colour, SPOT_FIN, 0.80 * root * step(0.24, 0.18, m.along))
    return colour, m.inside & (m.along <= 1 - 0.022 * np.sin(np.pi * m.across))


def paint_pelvic(mask, m, p, q, fin):
    """Long and pointed, with a broad bright leading edge and rows of spots."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(58, 108, 242), (52, 100, 236), (42, 80, 214)])
    colour = rays_of(m, colour, RAY, 0.45, branch=2)
    colour = mix(colour, SPOT_FIN, 0.84 * fin_spots(mask, p, q, fin, apart=0.10, gap=0.070, long=1.9, wide=1.2))
    edge = edge_of(p, q, fin)
    front = paintkit.segment_distance(p, q, fin.rays[0, 0], fin.rays[0, 1])[0]
    colour = mix(colour, EDGE, 0.95 * np.maximum(step(0.040, 0.026, front), step(0.034, 0.020, edge) * np.interp(m.position, [0.3, 0.5], [1.0, 0.7])))
    return colour, m.inside & (m.along <= 1 - 0.020 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_tail_fin, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("maxilla", paint_maxilla)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
        if name == "skin":
            beyond = mask & (attrs[..., 2] + LENGTH / 2 > skin_end(attrs[..., 1]))
    for name, plain in (("mouth", (70, 64, 128)), ("gills", (22, 28, 96)), ("rim", (42, 58, 146))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(68, 88, 174), (70, 64, 128)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    # past its ragged end the skin is cut away; its last row of texels touches the bleeding, which goes with it
    ys, xs = np.nonzero(beyond)
    alpha[ys.min() - 7:ys.max() + 8, xs.max() - 1:xs.max() + 8] = False
    alpha &= ~beyond
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(mask, paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        inside = True if name == "dorsal_1" else within(p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hanging in its cave, all but motionless: the broad pectorals fan in turn, the long soft lobes ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-8 + 15 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 100), 3.0 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 100), -3.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.5 lengths a second: the pectorals row in turn, the tail follows with a slow beat.
    swim = animkit.Clip(1.6, 32)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.2, 55), ("tail", 7.0, 110), ("caudal_fin", 10.0, 170)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 2, l + 85), s * (-2 + 18 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 85)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (2 + 2 * animkit.sine(phase, 2, 60))))
    for fin in ("dorsal_fin_2", "anal_fin"):    # the long lobes trail behind the beat of the rear
        swim.rotate(fin, lambda phase: (0, 2.5 * animkit.sine(phase, 2, 140), 0))
    clips["swim"] = swim

    # Fleeing into its hole: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 12, sign * 5))
    # the fins follow the slope of the back: scaled alone they would lift off behind, so they also turn down
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    dart.hold("dorsal_fin_1", "rotation", (-5.4, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.80, 1))
    dart.hold("dorsal_fin_2", "rotation", (-4.5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.67 + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.07)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
