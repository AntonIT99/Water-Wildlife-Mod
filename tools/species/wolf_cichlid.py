"""Wolf cichlid (Parachromis dovii): model, textures of female and male, and animations.

    python tools/species/wolf_cichlid.py            writes the assets, with a second texture for the male
    python tools/species/wolf_cichlid.py --layout   writes textures that show the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of fish seen
from the side: head 32 % of the total length, greatest depth 28.5 % (35 % without the tail fin), tail
stalk 11 %, dorsal fin from 29 to 73 %, anal fin from 56 to 74 %.

The female is golden with a black lengthwise band of ragged blocks, from which bars run down. The male is
violet grey with a dark dot on every scale, a labyrinth of lines on the cheek and blue-green lips and fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "wolf_cichlid"
WIDTH, HEIGHT = 512, 256
DENSITY = 62        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 92
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.50, 1.985, 0.250, 0.440),
    (2.10, 2.180, 0.205, 0.480),
    (2.70, 2.250, 0.200, 0.490),
    (3.35, 2.210, 0.200, 0.470),
    (4.05, 2.045, 0.245, 0.410),
    (4.60, 1.840, 0.375, 0.335),
    (5.10, 1.615, 0.560, 0.250),
    (5.50, 1.490, 0.670, 0.185),
    (5.90, 1.460, 0.690, 0.125),
    (6.40, 1.460, 0.690, 0.040),
])
JOINTS = (4.05, 5.10, 5.90)         # body | rear | tail | caudal fin
AXIS = 1.075                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.032), (0.72, 0.145), (0.95, 0.335), (1.00, 0.560), (0.82, 0.790), (0.47, 0.945)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.96, 0.335), (1.00, 0.545), (0.82, 0.765), (0.50, 0.925)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.270, 0.000, 1.262), (0.215, 0.000, 1.228), (0.160, 0.000, 1.180), (0.112, 0.000, 1.112), (0.095, 0.000, 1.066),
     (0.110, 0.000, 1.010), (0.210, 0.000, 1.010), (0.270, 0.000, 1.020)],
    [(0.420, 0.000, 1.365), (0.410, 0.115, 1.345), (0.380, 0.205, 1.285), (0.310, 0.258, 1.110), (0.265, 0.280, 1.005),
     (0.255, 0.265, 0.925), (0.350, 0.135, 0.960), (0.420, 0.000, 0.980)],
    [(0.780, 0.000, 1.595), (0.775, 0.140, 1.572), (0.765, 0.262, 1.490), (0.745, 0.362, 1.165), (0.725, 0.392, 0.920),
     (0.690, 0.375, 0.765), (0.730, 0.180, 0.840), (0.760, 0.000, 0.870)],
    # behind the eye; its lower points are the throat behind the mouth
    [(1.320, 0.000, 1.890), (1.320, 0.178, 1.856), (1.325, 0.332, 1.748), (1.330, 0.440, 1.260), (1.290, 0.472, 0.850),
     (1.030, 0.418, 0.545), (0.850, 0.250, 0.432), (0.790, 0.000, 0.412)],
    # the edge of the preopercle, then the crease behind it
    [(1.620, 0.000, 2.022), (1.620, 0.186, 1.986), (1.630, 0.360, 1.850), (1.670, 0.484, 1.320), (1.700, 0.516, 0.860),
     (1.470, 0.456, 0.460), (1.270, 0.280, 0.318), (1.200, 0.000, 0.300)],
    [(1.645, 0.000, 2.030), (1.645, 0.188, 1.994), (1.656, 0.362, 1.856), (1.702, 0.462, 1.323), (1.732, 0.488, 0.860),
     (1.498, 0.434, 0.452), (1.295, 0.272, 0.310), (1.225, 0.000, 0.294)],
    # the rear edge of the gill cover, with its blunt point
    [(2.080, 0.000, 2.172), (2.080, 0.190, 2.130), (2.120, 0.376, 1.950), (2.300, 0.506, 1.380), (2.240, 0.534, 0.900),
     (1.980, 0.470, 0.440), (1.720, 0.290, 0.232), (1.540, 0.000, 0.242)],
]
STEP = (0.0, 0.0, 0.006, 0.046, 0.060, 0.054, 0.032, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.22
    end[:, 2] += 0.36
    return [
        *head,
        shoulder,
        section([2.62, 2.62, 2.64, 2.72, 2.72, 2.60, 2.44, 2.34], BODY_SHAPE),
        section(3.35, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.60, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(5.50, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 10, 12, 14
EYE = dict(d=1.060, y=1.480, radius=0.138)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (402, 2), "pectoral": (404, 108), "pelvic": (404, 163), "jaw": (446, 182), "dorsal_1": (2, 170), "dorsal_2": (146, 170),
          "anal": (274, 170), "maxilla": (4, 134), "eye": (4, 4), "mouth": (404, 226), "gills": (416, 226), "lip": (404, 240), "tooth": (434, 226)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 18     # of the dorsal fin; the last five stand on the rear bone, before the soft rays
FRONT_SPINES = 14
HINGE = 3.905    # where the spine that both halves share stands on the back: both fold about this point
ANAL_SPINES = 6


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Eighteen spines that grow longer and lean further towards the rear, then a soft part drawn out to a point.
    # Both halves share the spine over the joint, so that nothing shows where one ends and the other begins.
    bases = np.linspace(2.10, 4.46, SPINES)
    lengths = np.interp(np.arange(SPINES), [0, 1, 3, 6, 10, 14, 17], [0.16, 0.27, 0.37, 0.42, 0.47, 0.57, 0.68])
    angles = np.radians(np.linspace(28, 47, SPINES))
    spines = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(5.02, 2.355), (5.30, 2.430), (5.60, 2.450), (5.80, 2.410), (5.70, 2.200), (5.56, 1.960), (5.42, 1.740)], 12)
    soft = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(4.54, 5.24, 12), tips)]
    dorsal_1, dorsal_2 = spines[:FRONT_SPINES], spines[FRONT_SPINES - 1:] + soft
    # six short spines, nine soft rays that end in a point like those above
    bases = np.concatenate([np.linspace(4.04, 4.60, ANAL_SPINES), np.linspace(4.68, 5.28, 9)])
    tips = np.concatenate([[(4.14, 0.110), (4.30, 0.050), (4.47, 0.020), (4.65, 0.010), (4.84, 0.005), (5.02, 0.005)],
                           along_contour([(5.16, -0.005), (5.46, -0.010), (5.74, 0.030), (5.90, 0.100), (5.80, 0.260), (5.64, 0.420), (5.47, 0.545)], 9)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a broad fan with an evenly rounded edge.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.015, 0.20), (LENGTH - 0.070, 0.42), (LENGTH - 0.165, 0.60), (LENGTH - 0.310, 0.725), (LENGTH - 0.48, 0.740), (LENGTH - 0.68, 0.655)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.96, AXIS + 0.37 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.98, 0.32), (1.20, 0.27), (1.30, 0.15), (1.29, 0.00), (1.17, -0.17), (0.99, -0.30), (0.76, -0.38), (0.54, -0.37), (0.38, -0.30)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.120, -0.120, 13), tips)]
    # the first soft ray of the pelvic fin is drawn out
    tips = along_contour([(0.62, 0.150), (1.10, 0.110), (0.98, -0.020), (0.84, -0.130), (0.68, -0.230), (0.50, -0.280), (0.34, -0.230)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 9), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 7, 13], embed=0.09),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 12, 14, 16], embed=0.09),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 9, 14], embed=0.09),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.462, 0.900, z(2.40)])
PECTORAL_ALONG = unit([0.40, -0.10, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.190, 0.255, z(2.46)])
PELVIC_ALONG = unit([0.26, -0.36, 0.89])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects beyond the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(0.230, 0.000, 0.960), (0.090, 0.000, 1.080), (0.000, 0.000, 1.020), (0.030, 0.000, 0.885), (0.145, 0.000, 0.765)],
    [(0.270, 0.000, 0.900), (0.170, 0.190, 1.030), (0.085, 0.218, 0.940), (0.130, 0.185, 0.795), (0.210, 0.000, 0.695)],
    [(0.500, 0.000, 0.760), (0.430, 0.322, 0.900), (0.415, 0.362, 0.790), (0.445, 0.288, 0.640), (0.490, 0.000, 0.550)],
    [(0.900, 0.000, 0.560), (0.810, 0.380, 0.660), (0.790, 0.392, 0.570), (0.850, 0.276, 0.416), (0.830, 0.000, 0.376)],
]
JAW_CENTRES = [(ring[1][2] + ring[4][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 0.690, z(0.720)])
GAPE = 36  # degrees of a wide strike

# The maxilla under the thick fold of the lip: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.320, 1.045), (0.335, 0.905), 0.010), ((0.600, 0.960), (0.570, 0.765), 0.026), ((0.850, 0.795), (0.750, 0.625), 0.030)]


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
    model.bone("root", None, (0, 1.20, 0))
    body = model.bone("body", "root", (0, 1.20, z(2.70)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(HINGE), z(HINGE)))
    model.bone("dorsal_fin_2", "rear", (0, top(HINGE), z(HINGE)))
    model.bone("anal_fin", "rear", (0, bot(4.10), z(4.10)))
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
            back = "gills" if (i, k) == (THROAT - 1, POINTS - 2) else "mouth"  # the dark gullet
            mesh.add(points, patch(back), outward=(0, -1, -0.3), island=back)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            if (i, k) != (THROAT - 1, LIP):
                skin(mesh, points, flat, attrs, side, axis(i, points))
            else:  # the corner of the mouth, once more on the inside for the open mouth; triangles, so that all of them fold the same way
                for fold in ((0, 1, 2), (0, 2, 3)):
                    skin(mesh, *([part[j] for j in fold] for part in (points, flat, attrs)), side, axis(i, points))
                centre = np.mean(points, axis=0)
                a, b, c, e = [centre + 1.15 * (p - centre) - (0.040 * side, -0.010, 0.050) for p in points]
                for corners in ((a, b, c), (a, c, e)):
                    mesh.add(corners, patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.04 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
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
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.290, 0.862, z(0.420)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.272, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.345, 0.632, z(0.660)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The skin of the throat goes on for a little way inside the lower jaw, and closes the slit behind it when it drops.
    hem = loft.rings[THROAT][LIP:]
    inner = np.array([(0.355, 0.570, z(0.830)), (0.215, 0.520, z(0.710)), (0.0, 0.510, z(0.660))])
    for k in range(2):
        for side in (1, -1):
            uvs = [loft.flat[ring][LIP + j] + corner for ring, j in ((THROAT, k), (THROAT, k + 1), (PREOPERCLE, k + 1), (PREOPERCLE, k))]
            body.add([p * (side, 1, 1) for p in (hem[k], hem[k + 1], inner[k + 1], inner[k])], uvs, outward=(0.3 * side, -1, -0.5), island="skin", mirrored=True)

    # The canines in front, two above and two below: hidden behind the lips until the mouth opens.
    for side in (1, -1):
        for mesh, base, tip in ((body, (0.105, 0.985, 0.215), (0.098, 0.850, 0.225)), (jaw, (0.085, 0.960, 0.205), (0.080, 1.085, 0.225))):
            (x, y, d), end = base, tip
            corners = [(x - 0.030, y, z(d)), (x + 0.030, y, z(d + 0.012)), (end[0], end[1], z(end[2]))]
            mesh.add([np.array(c) * (side, 1, 1) for c in corners], patch("tooth", 3), outward=(0, 0, -1), island="tooth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.01 * i) for i in range(20)) if x > 0)
        return np.array([skin_at + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    # Below and behind, where the plate stands free, it has a narrow rim. It shows texels a little inside the plate, so that it never meets those beyond its edge
    rim = lambda p, q: (p[0], p[1] + 0.12 * (q[1] - p[1]), p[2])
    sunk = lambda p: (p[0] - (0.06, 0, 0), p[1], p[2])
    above, below = [rim(p, q) for p, q in zip(upper, lower)], [rim(q, p) for p, q in zip(upper, lower)]
    ends = [rim(above[2], above[1]), rim(below[2], below[1])]
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(2)]
    edges = [([below[i], below[i + 1], sunk(below[i + 1]), sunk(below[i])], (0.2, -1, 0)) for i in range(2)]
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.036) for a in angles]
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0145)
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
        points[:, 1] -= 0.15 * (rows > 2) * step(lip[-1, 0] - 0.25, lip[-2, 0], d)
        face.points = [tuple(float(c) for c in point) for point in points]
        flat, at = np.array(chin.flat), np.array(chin.rings)[:, :, 2] + LENGTH / 2
        face.uvs = [tuple(float(np.interp(along, at[:, row], flat[:, row, c])) + chin_corner[c] for c in (0, 1)) for along, row in zip(d, rows)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

class Dress:
    """The colours of one sex."""

    def __init__(self, male):
        self.male = male
        if male:
            self.back = ([0.00, 0.08, 0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
                         [(72, 73, 68), (90, 89, 72), (128, 122, 83), (170, 158, 112), (166, 154, 142), (160, 152, 160), (168, 164, 176), (182, 182, 192), (198, 200, 204), (204, 206, 206)])
            self.head = ([0.00, 0.14, 0.30, 0.46, 0.60, 0.74, 0.88, 1.00],
                         [(82, 88, 84), (96, 100, 96), (120, 120, 108), (152, 144, 118), (170, 158, 130), (172, 164, 146), (178, 182, 174), (188, 196, 192)])
            self.dark = (52, 44, 54)
            self.fin, self.fin_edge, self.ray = (112, 152, 140), (86, 196, 190), (58, 106, 106)
            self.lip = [(44, 74, 68), (78, 122, 106), (126, 172, 148), (142, 186, 162), (120, 160, 142), (104, 140, 126), (150, 176, 162), (176, 194, 184), (188, 200, 192)]
            self.snout = (92, 126, 110)
            self.lines = (62, 50, 52)
        else:
            self.back = ([0.00, 0.08, 0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
                         [(78, 74, 40), (98, 92, 47), (140, 127, 61), (204, 178, 84), (226, 196, 94), (234, 202, 102), (238, 208, 118), (242, 218, 146), (244, 228, 178), (242, 230, 192)])
            self.head = ([0.00, 0.14, 0.30, 0.46, 0.60, 0.74, 0.88, 1.00],
                         [(92, 90, 46), (114, 110, 54), (150, 138, 66), (194, 170, 86), (220, 190, 104), (230, 202, 122), (238, 218, 158), (240, 228, 188)])
            self.dark = (30, 27, 22)
            self.fin, self.fin_edge, self.ray = (192, 180, 98), (146, 178, 140), (132, 120, 62)
            self.lip = [(76, 66, 38), (130, 122, 66), (186, 176, 104), (204, 190, 118), (176, 162, 94), (156, 144, 80), (214, 198, 134), (232, 216, 168), (238, 226, 184)]
            self.snout = (142, 144, 80)
            self.lines = (150, 120, 62)


SCALE = (6.0, 4.0)  # texels between their middles: about 33 scales along the flank, as the fish has
# The black blocks of the lengthwise band: middle and half length of each, the last alone on the root of the tail fin.
BLOCKS = [(2.42, 0.135), (2.86, 0.205), (3.36, 0.200), (3.84, 0.195), (4.31, 0.185), (4.76, 0.180), (5.20, 0.185), (5.80, 0.110)]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def share_of(d, y):
    """Height on the trunk: 0 at the belly, 1 at the back."""
    return (y - bot(d)) / (top(d) - bot(d))


def band(d, h):
    """Strength 0..1 of the lengthwise band: blocks joined by narrow bridges, a little above the middle."""
    middle = np.interp(d, [2.3, 3.2, 4.6, 5.9], [0.640, 0.625, 0.580, 0.520])
    away = (h - middle) * (top(d) - bot(d))
    best = step(0.075, 0.045, np.abs(away)) * step(2.30, 2.36, d) * step(5.46, 5.40, d)
    for index, (at, half) in enumerate(BLOCKS):
        high = np.interp(at, [2.4, 2.9, 3.9, 5.2, 5.9], [0.120, 0.185, 0.165, 0.115, 0.120]) * (0.90 + 0.25 * cell_random(index, 3, 7))
        lift = 0.035 * (cell_random(index, 5, 7) - 0.5)
        best = np.maximum(best, step(1.10, 0.96, np.maximum(np.abs(d - at) / half, np.abs(away - lift) / high)))
    return best


def bars(d, h):
    """Strength 0..1 of the bars: clear below the band, where they fade towards the belly, faint above it."""
    best = np.zeros(np.shape(d))
    for at, half in BLOCKS[1:7]:
        wide = 0.70 * half * np.interp(h, [0.10, 0.45, 0.62, 1.0], [0.62, 0.90, 1.0, 1.15])
        best = np.maximum(best, step(wide + 0.030, wide - 0.030, np.abs(d - at + 0.10 * (0.6 - h))))
    return best * np.interp(h, [0.10, 0.24, 0.48, 0.62, 0.70, 0.92, 1.0], [0.0, 0.45, 0.85, 0.85, 0.36, 0.26, 0.15])


def scales(xs, ys, size):
    """The scale every texel lies on: the nearest of the middles, of which every second row is shifted by half a
    scale. Returns the place on it, in texels from its middle, its column and its row."""
    best = None
    near = np.floor(ys / size[1])
    for row in (near - 1, near, near + 1):
        column = np.floor(xs / size[0] - 0.5 * (row % 2))
        ax, ay = xs - (column + 0.5 + 0.5 * (row % 2)) * size[0], ys - (row + 0.5) * size[1]
        away = np.hypot(ax, ay * 0.80)
        if best is None:
            best = [away, ax, ay, column, row]
        else:
            closer = away < best[0]
            best = [np.where(closer, new, old) for new, old in zip((away, ax, ay, column, row), best)]
    return best[1:]


def dots(ax, ay, chance, size=1.75):
    """Strength 0..1 of a dark dot in the middle of each scale."""
    return step(size + 0.55, size - 0.45, np.hypot(ax, ay)) * (0.55 + 0.45 * chance)


def tail_root(d, y, dress):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 0.385 + 0.24 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(np.clip(0.10 + 0.80 * share, 0, 1), *dress.back)
    colour = mix(colour, dress.fin, step(5.72, 6.30, d + 0.20 * (noise(d * 6, y * 12, 8) - 0.5)))
    # the last block of the band, square and ragged
    fray = 0.30 * (noise(d * 21, y * 21, 14) - 0.5)
    spot = step(1.10, 0.88, np.power(np.abs((d - 5.92) / 0.130) ** 3 + np.abs((y - AXIS - 0.035) / 0.170) ** 3, 1 / 3) + fray)
    return mix(colour, dress.dark, (0.62 if dress.male else 0.90) * spot)


def paint_skin(mask, attrs, dress):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    h = share_of(d, y)

    ax, ay, column, row = scales(xs, ys, SCALE)
    centre_x, centre_y = np.clip(np.rint(xs - ax).astype(int), 0, WIDTH - 1), np.clip(np.rint(ys - ay).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_wise = lambda values: np.where(whole, values[centre_y, centre_x], values)
    chance = cell_random(column, row, 5)

    colour = ramp(np.clip(t + 0.05 * (noise(d * 1.6, t * 5, 1) - 0.5), 0, 1), *dress.back)
    if dress.male:
        # brass on the shoulders, violet along the flank, blue-green towards the tail
        colour = mix(colour, (206, 180, 96), 0.42 * step(0.42, 0.24, t) * step(0.06, 0.16, t) * step(5.0, 3.4, d))
        colour = mix(colour, (150, 130, 152), 0.35 * step(0.30, 0.46, t) * step(0.76, 0.58, t) * step(0.30, 0.70, noise(d * 1.7, t * 5, 9)))
        colour = mix(colour, (120, 156, 150), 0.40 * step(4.4, 5.9, d))
    else:
        colour = mix(colour, (238, 178, 84), 0.32 * step(0.56, 0.70, t) * step(0.92, 0.78, t) * step(4.8, 2.8, d))
        colour = mix(colour, (176, 164, 80), 0.25 * step(0.40, 0.75, noise(d * 1.9, t * 6, 9)) * step(0.10, 0.24, t) * step(0.62, 0.44, t))
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.88, 0.94, 1.0, 1.06, 1.05, 1.03, 0.98, 0.99, 1.0])[..., None]
    colour *= np.interp(k, [4.0, 5.0, 5.7], [1.0, 0.95, 1.0])[..., None]

    # A darker rim behind each scale, a lighter middle, a glint on some.
    scaled = step(0.97, 0.84, t) * step(0.0, 0.06, t)
    rim = step(2.2, 3.4, np.hypot(ax + 0.8, ay))
    colour *= (1 + scaled * (0.040 - 0.130 * rim + 0.06 * (chance - 0.5) + 0.06 * (chance > 0.88)))[..., None]
    # The lateral line breaks off behind the middle and goes on lower down, as in all cichlids.
    line_at = np.where(d < 4.55, np.interp(d, [2.3, 3.2, 4.6], [0.300, 0.255, 0.300]), np.interp(d, [4.55, 5.9], [0.470, 0.500]))
    colour *= (1 - 0.14 * (np.abs(t - line_at) * girth < 0.012) * (ax < 1.2) * (d > 2.4))[..., None]

    # The pattern goes scale by scale, so that its edges are as ragged as on the fish.
    trunk = step(2.18, 2.30, d)
    at_d, at_h = scale_wise(d), scale_wise(h)
    shift = 0.10 * (chance - 0.5)
    whole_band = 0.62 * band(at_d + shift, at_h + 0.4 * shift) + 0.38 * band(d, h)
    whole_bars = 0.5 * bars(at_d + shift, at_h) + 0.5 * bars(d, h)
    if dress.male:
        spotted = np.interp(t, [0.0, 0.08, 0.5, 0.80, 0.95], [0.45, 0.74, 0.62, 0.42, 0.0])
        colour = mix(colour, dress.dark, 0.30 * whole_bars * trunk)
        colour = mix(colour, dress.dark, 0.52 * step(0.35, 0.75, whole_band) * trunk)
        colour = mix(colour, (46, 38, 44), spotted * dots(ax, ay, chance))
    else:
        colour = mix(colour, (72, 60, 30), 0.66 * whole_bars * trunk)
        colour = mix(colour, dress.dark, 0.93 * step(0.28, 0.62, whole_band) * trunk)
        # the dusky dots of the back are there in the female too, but small and few
        colour = mix(colour, (88, 74, 38), 0.42 * dots(ax, ay, chance, 1.1) * (chance > 0.35) * step(0.30, 0.20, t) * step(0.04, 0.09, t))
    # the upright black mark at the root of the pectoral fin
    fray = 0.05 * (noise(d * 16, y * 16, 17) - 0.5)
    root = step(1.12, 0.88, np.hypot((d - 2.42 - 0.10 * (1.05 - y)) / 0.085, (y - 1.080) / 0.170) + 3 * fray)
    colour = mix(colour, dress.dark, (0.45 if dress.male else 0.90) * root)

    # A dark line where fins stand on the body.
    colour *= (1 - 0.24 * (arc < 0.032) * (d > 2.08) * (d < 5.26) - 0.08 * ((girth - arc) < 0.035) * (d > 4.02) * (d < 5.30))[..., None]
    colour = mix(colour, tail_root(d, y, dress), step(5.55, 5.76, d))
    # its last faces stand upright, unlike those before them: evens out the light where they begin
    turned = np.interp(k, [1.0, 2.2, 3.2, 4.8, 5.8, 7.0], [-0.14, -0.10, 0.05, 0.08, 0.14, 0.14])
    colour *= (1 + turned * step(5.80, 6.05, d) - 0.14 * step(5.98, 6.24, d))[..., None]
    # Shadow under the gill cover, paler skin where the pectoral fin grows.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.36 * step(0.26, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, dress)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(1.50, 2.12, d + 0.16 * (noise(d * 7, y * 7, 25) - 0.5)) * step(2.95, 2.0, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.015):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The band goes on over the gill cover as blots; another runs from the eye down across the cheek, as in all
# of its genus. Middle, half length, half height, how far it rises towards the rear.
BLOTS = ((1.440, 1.500, 0.120, 0.060, 0.0), (1.640, 1.480, 0.125, 0.085, 0.0), (1.880, 1.420, 0.165, 0.120, 0.0), (2.110, 1.410, 0.150, 0.115, 0.0), (1.960, 1.220, 0.070, 0.090, 0.0),
         (1.310, 1.235, 0.130, 0.055, -0.55), (1.470, 1.140, 0.100, 0.060, -0.45), (1.900, 1.000, 0.045, 0.085, 0.0))


def blots(d, y):
    """Strength 0..1 of the black blots on cheek and gill cover."""
    fray = 0.75 * (noise(d * 13, y * 13, 18) - 0.5) + 0.35 * (noise(d * 27, y * 27, 19) - 0.5)
    best = np.zeros(np.shape(d))
    for at_d, at_y, long, high, slope in BLOTS:
        best = np.maximum(best, step(1.14, 0.94, np.hypot((d - at_d) / long, (y - at_y - slope * (d - at_d)) / high) + fray))
    return best


def labyrinth(d, y):
    """Strength 0..1 of the dark lines that wind over the cheek of the male and break into dots on the gill cover."""
    field = 8.0 * y + 4.0 * d + 2.6 * noise(d * 7, y * 7, 71) + 0.7 * noise(d * 14, y * 14, 72)
    return step(0.05, 0.55, np.sin(2 * np.pi * field)) * step(0.14, 0.30, noise(d * 9, y * 9, 73))


def paint_head(mask, x, y, d, k, ring, t, xs, ys, dress):
    """Olive or grey crown, bright cheek and gill cover, pale throat."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh = block(d), block(y)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.10, 0.45, 0.85, 1.4, 2.3], [0.76, 0.56, 0.40, 0.28, 0.21])
    high = np.interp(d, [0.10, 0.42, 0.78, 1.32, 1.62, 2.08], [1.16, 1.34, 1.57, 1.86, 1.99, 2.14])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.07 * (noise(d * 3.6, y * 4, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *dress.head)
    head = mix(head, dress.snout, 0.55 * step(0.95, 0.35, d))
    head *= (1 + 0.09 * (noise(bd * 10, bh * 10 + block(x) * 7, 12) - 0.5) + 0.04 * (cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - PREOPERCLE
    side = step(1.9, 2.4, k)
    cheek = (ring < PREOPERCLE) * side * step(0.80, 1.05, d)
    plate = (ring > PREOPERCLE + 1) * side
    swell = np.hypot(d - 1.36, (y - 0.96) * 0.8)
    head *= (1 + 0.09 * cheek * step(0.38, 0.05, swell))[..., None]
    # small scales on cheek and gill cover
    ax, ay, column, row = scales(xs, ys, (4.0, 3.0))
    rim = step(1.5, 2.3, np.hypot(ax + 0.5, ay))
    black = 0.6 * blots(d - ax / DENSITY, y + ay / DENSITY) + 0.4 * blots(d, y)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 + np.maximum(cheek, plate) * step(0.86, 0.76, fall) * (0.03 - 0.080 * rim))[..., None]
    if dress.male:
        reach = np.maximum(cheek * step(0.95, 1.12, d), plate) * step(0.26, 0.38, fall) * step(0.98, 0.86, fall) * (socket > 1.35)
        spotted = dots(ax, ay, cell_random(column, row, 5), 1.2)
        head = mix(head, dress.lines, 0.58 * reach * np.where(d + 0.3 * (noise(d * 9, y * 9, 74) - 0.5) < 1.70, labyrinth(d, y), spotted))
        head = mix(head, dress.dark, 0.30 * black * (k > 1.9) * (socket > 1.30))
        head = mix(head, (98, 156, 132), 0.40 * step(0.30, 0.10, np.hypot((d - 0.92) / 1.2, y - 1.20)))
    else:
        flecks = (cell_random(column, row, 23) > 0.58) * step(1.6, 0.9, np.hypot(ax, ay))
        head = mix(head, (186, 214, 170), 0.62 * flecks * np.maximum(cheek, plate * step(0.55, 0.65, fall)) * step(0.36, 0.48, fall) * step(0.92, 0.80, fall))
        head = mix(head, (232, 158, 96), 0.35 * plate * step(0.30, 0.10, np.hypot(d - 1.90, y - 0.98)))
        head = mix(head, (134, 160, 104), 0.32 * step(0.34, 0.10, np.hypot((d - 0.86) / 1.3, y - 1.18)))

    head = mix(head, dress.lip[3], 0.34 * step(2.75, 3.5, k) * step(-0.16, -0.08, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - 0.30 * step(2.75, 3.6, k) * (behind_edge >= -0.03) * (behind_edge < 1.08) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, pale skin along its rear edge, folds at the throat
    head *= (1 - 0.16 * plate * line(d, y, [(1.76, 0.780), (1.98, 0.700), (2.12, 0.670)], 0.008))[..., None]
    head = mix(head, dress.lip[7], 0.40 * step(GILL_RING - 0.10, GILL_RING - 0.05, ring) * step(2.6, 3.1, k) * step(6.9, 6.2, k))
    head *= (1 - 0.12 * step(4.9, 5.3, k) * (ring > PREOPERCLE + 1) * (step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.35))) + step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.65)))))[..., None]
    if not dress.male:
        head = mix(head, dress.dark, 0.92 * step(0.25, 0.70, black) * (k > 1.9) * (socket > 1.24))

    # The eye sits in a dark ring. One nostril on each side before it, as in all cichlids.
    head *= (1 - 0.30 * step(1.36, 1.12, socket) * (k > 1.6))[..., None]
    head = mix(head, (40, 40, 28), 0.85 * (np.hypot(d - 0.640, y - 1.385) < 0.024))

    # The thick upper lip with a groove above it.
    jaw = ring < THROAT
    lip_top = np.interp(d, [0.10, 0.30, 0.60, 0.85], [1.115, 1.090, 1.000, 0.840])
    head = mix(head, dress.lip[2], 0.62 * jaw * step(0.010, -0.015, y - lip_top))
    head *= (1 - 0.30 * jaw * step(0.032, 0.012, np.abs(y - lip_top - 0.012)) * (d < 0.92))[..., None]
    head *= (1 - 0.32 * jaw * (k > 4.55) * step(2.6, 1.9, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(0.790, 0.610)])
    head *= (1 - 0.36 * step(0.055, 0.015, away) * step(0.0, 0.25, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs, dress):
    """Thick lip, a groove below it, and a chin that pales towards the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.22, 1.45, 1.95, 2.12, 2.32, 2.6, 3.2, 4.0], dress.lip)
    colour = mix(colour, dress.snout, 0.50 * step(0.36, 0.03, d + 0.12 * (noise(d * 7 + x * 5, k * 3, 6) - 0.5)) * step(3.5, 2.0, k))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [0.10, 0.30, 0.55, 0.90], [0.035, 0.100, 0.175, 0.215])
    colour *= (1 - 0.16 * step(0.027, 0.010, np.abs(x - seam)) * (k > 2.6) * step(0.10, 0.24, d))[..., None]
    colour *= (1 + 0.08 * (noise(d * 10, k * 4 + x * 5, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs, dress):
    """The plate of the upper jaw: brightest along its middle, with a dark edge below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.06, 0.22, 0.48, 0.80, 0.96], [dress.lip[5], dress.lip[2], dress.lip[3], dress.lip[4], dress.lip[1]])
    return colour * (1 + 0.06 * (noise(d * 10, y * 10, 51) - 0.5))[..., None]


def paint_eye(attrs, dress):
    """Orange-gold iris, brighter round the pupil, one highlight. Dusky red in the male."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    iris, ring = ([(166, 104, 62), (138, 78, 50), (92, 62, 52)], (206, 158, 104)) if dress.male else ([(222, 138, 58), (204, 112, 48), (150, 84, 44)], (246, 204, 118))
    colour = ramp(b, [-0.8, 0.0, 0.8], iris)
    colour = np.where((radius < 0.64)[..., None], ring, colour)
    colour = np.where((radius < 0.52)[..., None], (14, 14, 18), colour)
    colour = np.where((radius > 0.90)[..., None], (56, 48, 34), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.09)[..., None], (246, 246, 240), colour)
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


def spots(m, rows, columns, seed):
    """Strength 0..1 of spots on the membranes between the rays, in rows across the fin."""
    a, b = m.position * columns, m.along * rows
    shift = 0.5 * (np.floor(b) % 2)
    column = np.floor(a + shift)
    luck = cell_random(column, np.floor(b), seed)
    away = np.hypot(a + shift - column - 0.5, (b - np.floor(b) - 0.5) * 1.1)
    return step(0.38, 0.22, away) * (0.45 + 0.55 * luck) * (luck > 0.12) * (m.along > 0.08)


def paint_fan(m, dress, seed, ray=0.42, branch=0.5, depth=0.03, edge=(0.55, 1.0), spines=0, pale=0.0):
    """A fin: a membrane shaded from base to edge under its rays. The first `spines` stand out of the edge, which is cut in behind each of them."""
    spiny = m.position * (m.count - 1) < spines
    m.along = np.where(m.inside, m.along, 0.5)  # the outer half of the first ray lies beside the membrane
    colour = mix(np.broadcast_to(np.array(dress.fin, float), (*m.along.shape, 3)), dress.fin_edge, (0.80 if dress.male else 0.55) * step(*edge, m.along) * np.where(spiny, 0.5, 1.0))
    colour = mix(colour, (216, 224, 214) if dress.male else (244, 230, 186), pale)
    colour = colour * (1 + 0.11 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    soft = rays_of(m, colour, dress.ray, ray, branch, 0.0100)
    hard = (m.ray < 0.0140) & (m.along <= 1.0)
    prickly = np.where(hard[..., None], mix(colour, (222, 214, 166) if not dress.male else (170, 190, 176), 0.50), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.97, 0.90, 0.80, 0.84])
    alpha = np.where(spiny, (m.inside & (m.along <= limit)) | hard, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across)))
    return np.where(spiny[..., None], prickly, soft), alpha


def paint_dorsal(m, dress, first, count):
    """Half of the dorsal fin; `first` and `count` say which of the thirty rays it shows, so that the pattern runs through."""
    colour, alpha = paint_fan(m, dress, 81, spines=SPINES - 1 - first)
    m.position = (first + m.position * (count - 1)) / (SPINES + 11)
    dusk = 0.50 * spots(m, 4, 29, 82) * step(0.92, 0.75, m.along)
    colour = mix(colour, dress.dark if dress.male else (92, 80, 42), dusk)
    return mix(colour, (92, 88, 50) if not dress.male else (66, 84, 80), 0.35 * step(0.30, 0.0, m.along)), alpha


def paint_anal(m, dress):
    m.position = 1 - m.position  # its rays are counted from behind
    m.across = 1 - m.across
    spiny = ANAL_SPINES - 1
    colour, alpha = paint_fan(m, dress, 84, spines=spiny)
    return mix(colour, dress.dark if dress.male else (110, 96, 48), 0.40 * spots(m, 4, 15, 85) * step(0.30, 0.45, m.position)), alpha


def paint_caudal(m, p, q, dress):
    """The tail fin with rows of dusky dots; its root still wears the colours of the body."""
    colour, alpha = paint_fan(m, dress, 87, depth=0.02, edge=(0.40, 1.0))
    colour = mix(colour, dress.dark if dress.male else (100, 88, 46), 0.42 * spots(m, 7, 17, 88) * step(0.95, 0.70, m.along))
    # a little brighter, because the skin of the stalk is turned more towards the light
    return mix(1.10 * tail_root(p, q, dress), colour, step(6.12, 6.42, p + 0.12 * (noise(p * 7, q * 12, 88) - 0.5))), alpha


def painters(dress):
    return {
        "dorsal_1": lambda m, p, q: paint_dorsal(m, dress, 0, FRONT_SPINES),
        "dorsal_2": lambda m, p, q: paint_dorsal(m, dress, FRONT_SPINES - 1, SPINES - FRONT_SPINES + 13),
        "anal": lambda m, p, q: paint_anal(m, dress),
        "caudal": lambda m, p, q: paint_caudal(m, p, q, dress),
        "pectoral": lambda m, p, q: paint_fan(m, dress, 90, 0.34, 0.6, edge=(0.8, 1.6), pale=0.45),
        "pelvic": lambda m, p, q: paint_fan(m, dress, 93, 0.30, 0.45, pale=0.45),
    }


def paint(model, parts, male=False):
    dress, faces = Dress(male), model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, dress)), ("jaw", lambda mask, attrs: paint_jaw(attrs, dress)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs, dress))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (214, 160, 142)), ("gills", (84, 48, 38)), ("tooth", (240, 236, 218))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [dress.lip[4], (214, 160, 142)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, dress)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in painters(dress).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q)
        inside = True if name.startswith("dorsal") or name == "anal" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

FOLD_SWIM, FOLD_DART = 0.82, 0.34  # how much of its height the dorsal fin keeps


def fold(clip, height):
    """Lays the dorsal fin down. Its rear half also turns, because the back falls away below it."""
    clip.hold("dorsal_fin_1", "scale", (1, height, 1))
    clip.hold("dorsal_fin_2", "scale", (1, height, 1))
    clip.hold("dorsal_fin_2", "rotation", (-np.degrees(np.arctan((1 - height) * (top(HINGE) - top(5.24)) / (5.24 - HINGE))), 0, 0))


def animations():
    clips = {}

    # Hovering beside cover: the pectorals scull in turn, soft fins and tail ripple, it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.4, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 3, l + 80), s * (-6 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second, with two strong beats. The front stays stiff, the wave grows behind the middle.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    fold(swim, FOLD_SWIM)
    clips["swim"] = swim

    # Fleeing: six beats a second, the dorsal fin laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 21, 0))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 11, sign * 6))
    fold(dart, FOLD_DART)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.62 + 0.36 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.4, 1.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, male)))
