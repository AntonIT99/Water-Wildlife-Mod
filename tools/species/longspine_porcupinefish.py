"""Long-spine porcupinefish, or balloonfish (Diodon holocanthus): model, texture and animations.

    python tools/species/longspine_porcupinefish.py            writes the three asset files
    python tools/species/longspine_porcupinefish.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the lips to the edge of
the tail fin. Lengths below are `d`, units behind the lips; heights are `y`, the belly at 0.2. The outline and
the fins are measured on photographs of living fish from the side (depth 34 % of the total length, fins of back and
belly from 63 to 75 %, tail stalk 9 %), breadth and face on photographs from above and from the front.

The fish has two forms. Swollen, its trunk is the ball on the bone `balloon`, with spines standing out in
all directions. At rest that ball is modelled at a fifth of its size, which hides it inside the body, and only
the animation `puffed` scales it up. So every other movement, and an icon drawn without any, shows the calm fish
without mentioning the ball. In the same animation the flat spines of the calm fish, on the bone `spines`, vanish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "longspine_porcupinefish"
WIDTH, HEIGHT = 512, 256
DENSITY = 56        # texels per unit: a texel is about 1.1 mm of fish
EYE_DENSITY = 80
BALL_DENSITY = 48   # stretched skin
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

TRUNK = Profile(("top", "bot", "width"), [
    (0.95, 1.480, 0.200, 0.640),
    (1.25, 1.540, 0.200, 0.660),
    (1.60, 1.560, 0.200, 0.650),
    (2.00, 1.490, 0.225, 0.590),
    (2.45, 1.270, 0.320, 0.430),
    (2.76, 1.060, 0.430, 0.270),
    (3.06, 0.915, 0.535, 0.145),
    (3.36, 0.885, 0.555, 0.090),
])
JOINTS = (2.45, 3.36)       # body | tail | caudal fin
AXIS = 0.72                 # height of the middle of the tail
RINGS = (1.60, 2.00, 2.45, 2.76, 3.06, 3.36)
# Half cross-sections, eight points from the middle of the back to the middle of the belly: share of the
# half width, and of the height from the back down. A box with rounded edges, flat below.
ACROSS = (0.0, 0.47, 0.82, 0.985, 1.0, 0.83, 0.46, 0.0)
DOWN = (0.0, 0.045, 0.190, 0.410, 0.630, 0.850, 0.965, 1.0)
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. On rings 0 to 2 the snout has a crease (3) over a thick lip (4)
# and the lip's lower edge (5).
HEAD = [
    [(0.190, 0.000, 1.120), (0.150, 0.000, 1.020), (0.115, 0.000, 0.930), (0.085, 0.000, 0.845), (0.000, 0.000, 0.750),
     (0.030, 0.000, 0.640), (0.100, 0.000, 0.645), (0.140, 0.000, 0.650)],
    [(0.255, 0.000, 1.215), (0.230, 0.160, 1.150), (0.190, 0.250, 1.015), (0.145, 0.265, 0.865), (0.055, 0.195, 0.758),
     (0.080, 0.185, 0.650), (0.150, 0.100, 0.650), (0.200, 0.000, 0.655)],
    [(0.380, 0.000, 1.325), (0.365, 0.240, 1.270), (0.335, 0.430, 1.115), (0.290, 0.475, 0.905), (0.205, 0.325, 0.775),
     (0.215, 0.300, 0.675), (0.270, 0.150, 0.655), (0.310, 0.000, 0.655)],
    # behind the corner of the mouth: the last points are the throat
    [(0.580, 0.000, 1.410), (0.580, 0.280, 1.360), (0.560, 0.515, 1.195), (0.500, 0.585, 0.935), (0.440, 0.560, 0.690),
     (0.390, 0.495, 0.500), (0.350, 0.290, 0.365), (0.330, 0.000, 0.325)],
]


def top(d):
    return TRUNK("top", d)


def bot(d):
    return TRUNK("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(TRUNK("width", d) * across, top(d) + (bot(d) - top(d)) * down, z(d)) for d, across, down in zip(ds, ACROSS, DOWN)])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    cheek = section((0.950, 0.950, 0.940, 0.930, 0.900, 0.840, 0.780, 0.760))
    shoulder = section((1.280, 1.280, 1.280, 1.280, 1.270, 1.240, 1.200, 1.180))
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[1]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.03, 0.05, 0.09, 0.12, 0.12, 0.09, 0.05, 0.03)
    return [*head, cheek, shoulder, *(section(d) for d in RINGS), end]


MOUTH_RINGS, FIRST_TAIL, FIRST_CAUDAL = 3, 8, 11
EYE = dict(d=0.735, y=1.000, radius=0.185)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The ball the fish swells into, in the place and size it then has. Rings: `d` on top, at the side and below, the
# place `d` on the calm fish whose skin is stretched here, height of the middle, half width, top and bottom.
BALL = [
    (0.740, 0.830, 0.420, 0.80, 0.85, 0.540, 1.340, 0.350),
    (0.930, 1.010, 0.560, 1.00, 0.80, 0.930, 1.660, -0.170),
    (1.370, 1.400, 1.180, 1.36, 0.66, 1.230, 1.900, -0.620),
    (1.980, 1.980, 1.980, 1.82, 0.62, 1.260, 1.910, -0.670),
    (2.520, 2.560, 2.660, 2.24, 0.64, 0.960, 1.670, -0.320),
    (2.840, 2.890, 2.960, 2.60, 0.68, 0.480, 1.250, 0.190),
    (2.960, 2.990, 3.030, 2.90, 0.72, 0.090, 0.870, 0.590),
]
BALL_SECTORS = 6    # of a half ring
HIDDEN = 0.2        # size of the ball at rest
BALL_PIVOT = np.array([0.0, 0.800, z(1.700)])
SPINE = 0.42        # length of an erect spine

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "ball": (322, 2), "pectoral": (218, 2), "caudal": (270, 2), "dorsal": (266, 58), "anal": (266, 106), "jaw": (2, 140), "eye": (54, 160),
          "spines": (2, 212), "mouth": (110, 160), "gills": (120, 160)}
PATCH = 6           # side of the plain patches for the inside of the mouth
PITCH = 8           # texels from one spine to the next, on a sheet of spines
SPINE_ROW = 16      # spines on the sheet, all a little different
SPINE_HEIGHT = 26   # texels from the root to the tip of the longest


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_BASE, ANAL_BASE = (2.500, 2.920), (2.560, 2.950)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(2.600, 1.520), (2.740, 1.640), (2.950, 1.620), (3.130, 1.450), (3.190, 1.250), (3.120, 1.070)], 14)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 14), tips)]
    tips = along_contour([(2.580, 0.170), (2.700, 0.030), (2.900, 0.010), (3.090, 0.130), (3.160, 0.290), (3.110, 0.430)], 14)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 14), tips)]
    # Tail fin: a small rounded fan.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.015, 0.14), (LENGTH - 0.070, 0.27), (LENGTH - 0.170, 0.365), (LENGTH - 0.290, 0.400)], 5)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.340, AXIS + 0.135 * s), t) for s, t in zip(np.linspace(-1, 1, 9), tips)]
    # The pectoral in a plane of its own, p away from its base and q up; first ray on top, which is the longest.
    share = np.linspace(0, 1, 21)
    turn = np.radians(np.interp(share, [0, 1], [58, -58]))
    reach = np.interp(share, [0.0, 0.12, 0.35, 0.60, 0.82, 1.0], [0.56, 0.62, 0.60, 0.57, 0.53, 0.42])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.200, -0.200, 21), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 4, 8, 13], embed=0.07),
        "anal": Fin(anal[::-1], [0, 5, 9, 13], embed=0.07),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8], embed=0.08),
        "pectoral": Fin(pectoral, [0, 5, 10, 15, 20], embed=0.06),
    }


PECTORAL_PIVOT = np.array([0.630, 0.800, z(1.430)])
PECTORAL_P, PECTORAL_Q = (0.70, 0.02, 0.714), (0.0, 1.0, -0.028)

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.140, 0.000, 0.560), (0.055, 0.000, 0.636), (0.015, 0.000, 0.555), (0.070, 0.000, 0.480), (0.110, 0.000, 0.430), (0.170, 0.000, 0.385)],
    [(0.180, 0.000, 0.555), (0.095, 0.175, 0.646), (0.060, 0.195, 0.565), (0.115, 0.205, 0.485), (0.155, 0.200, 0.425), (0.215, 0.000, 0.360)],
    [(0.300, 0.000, 0.550), (0.220, 0.285, 0.676), (0.195, 0.330, 0.600), (0.235, 0.370, 0.500), (0.270, 0.320, 0.405), (0.290, 0.000, 0.330)],
    # wraps the throat from outside by a hair, so that no gap shows between them
    [(0.460, 0.000, 0.550), (0.440, 0.450, 0.610), (0.430, 0.500, 0.590), (0.425, 0.498, 0.492), (0.385, 0.305, 0.352), (0.360, 0.000, 0.312)],
]
JAW_PIVOT = np.array([0.0, 0.620, z(0.420)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ball_rings(sectors=BALL_SECTORS, only=None):
    """Half rings of the ball from the middle of the back to the middle of the belly, at full size."""
    result = []
    for ring in (BALL if only is None else [BALL[i] for i in only]):
        d_top, d_side, d_bot, _, middle, width, high, low = ring
        points = []
        for angle in np.linspace(0, np.pi, sectors + 1):
            s, c = np.sin(angle), np.cos(angle)
            d = d_side + ((d_top if c > 0 else d_bot) - d_side) * abs(c) ** 1.5
            points.append((width * s, middle + ((high - middle) if c > 0 else (middle - low)) * c, z(d)))
        points = np.array(points)
        points[[0, -1], 0] = 0
        result.append(points)
    return result


def ball_flat(lines):
    """The ball unrolled: along it by the mean distance of its rings, round it by the length of the arc from the side."""
    along = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(lines, lines[1:])])])
    flat, share = [], []
    for u, line in zip(along, lines):
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        flat.append(np.stack([np.full(len(arc), u), arc - np.interp((len(arc) - 1) / 2, np.arange(len(arc)), arc)], axis=1) * BALL_DENSITY)
        share.append(arc / arc[-1])
    return flat, share


def shrink(point):
    """From the place in the swollen fish to the place at rest."""
    return BALL_PIVOT + (np.asarray(point) - BALL_PIVOT) * HIDDEN


def spine_uv(first, count, reach=1.0):
    """A piece of the sheet of spines: root left, root right, tip right, tip left."""
    x, y = LAYOUT["spines"]
    left, right, root, tip = x + first * PITCH, x + (first + count) * PITCH, y + SPINE_HEIGHT, y + SPINE_HEIGHT * (1 - reach)
    return [(left, root), (right, root), (right, tip), (left, tip)]


# The flat spines of the calm fish, in rows that overlap like tiles: from, to, how far their tips stand off, and the
# last point of the half ring they reach down to. The longest stand on the forehead.
FLAT_ROWS = [(0.640, 1.170, 0.100, 2), (1.060, 1.500, 0.085, 4), (1.480, 1.880, 0.080, 3), (1.860, 2.230, 0.080, 5), (2.200, 2.540, 0.070, 5)]


def surface(loft, d, k):
    """The point of the skin at the length `d` on the line of points `k`."""
    line = np.array([ring[k] for ring in loft.rings[2:]])
    return np.array([np.interp(z(d), line[:, 2], line[:, i]) for i in range(2)] + [z(d)])


def add_flat_spines(mesh, loft, rows, step_=1):
    for number, (start, stop, lift, last) in enumerate(rows):
        first = 5 * number
        for k in range(0, last, step_):
            m = min(k + step_, last)
            roots = [surface(loft, start, i) for i in (k, m)]
            tips = [surface(loft, stop, i) for i in (k, m)]
            middle = np.array([0, tips[0][1] * 0 + float((top(stop) + bot(stop)) / 2), 0])
            for i, tip in enumerate(tips):
                out = unit((tip - middle) * (1, 1, 0))
                tips[i] = tip + out * lift
                roots[i] = roots[i] - out * 0.015
            count = max(1, round(float(np.linalg.norm(roots[1] - roots[0])) / 0.135))
            uvs = spine_uv(first % (SPINE_ROW - count), count)
            first += count
            for side in (1, -1):
                flip = np.array([side, 1, 1])
                points = [roots[0] * flip, roots[1] * flip, tips[1] * flip, tips[0] * flip]
                mesh.add(points, uvs, outward=unit(tips[0] + tips[1] - 2 * middle * (1, 1, 0) - (0, 0, tips[0][2] * 2)) * flip, island="spines", mirrored=True)


# Where bundles of erect spines stand on the ball: place along it in rings, place round it from the back (0) to the belly (1),
# and whether the bundle runs along the fish or across it. Those of one half; the other mirrors them.
def spine_places():
    places = []
    for row, (at, count) in enumerate(((1.02, 3), (1.75, 4), (2.55, 5), (3.35, 5), (4.15, 4), (4.95, 3))):
        for i in range(count):
            places.append((at + 0.18 * (-1) ** i, (i + (0.32 if row % 2 else 0.68)) / count, (i + row) % 2 == 0))
    return places


def add_forehead_spines(mesh, loft):
    """The longest spines rise from the forehead, which the ball leaves free: up and a little forward."""
    for number, (d, k, m, way) in enumerate(((0.480, 0.15, 1.35, (0.10, 0.80, -0.60)), (0.640, 0.70, 2.00, (0.40, 0.85, -0.35)))):
        roots = [sum(share * surface(loft, d, i) for i, share in ((int(at), 1 - at % 1), (min(int(at) + 1, 2), at % 1))) for at in (k, m)]
        across = unit(roots[1] - roots[0])
        corners = [roots[0] - unit(way) * 0.05, roots[1] - unit(way) * 0.05, roots[1] + unit(way) * SPINE * 1.2 + across * 0.07, roots[0] + unit(way) * SPINE * 1.2 - across * 0.03]
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            mesh.add([shrink(p * flip) for p in corners], spine_uv(4 + 6 * number, 2), outward=(0, 1, 1), island="spines", mirrored=True)


def add_erect_spines(mesh, places, width=0.62, count=3, length=SPINE):
    lines = np.stack(ball_rings())
    number = 0

    def at(ring, share):
        k = np.clip(share, 0, 1) * BALL_SECTORS
        i, j = min(int(ring), len(lines) - 2), min(int(k), BALL_SECTORS - 1)
        a, b = ring - i, k - j
        return (lines[i, j] * (1 - b) + lines[i, j + 1] * b) * (1 - a) + (lines[i + 1, j] * (1 - b) + lines[i + 1, j + 1] * b) * a
    for ring, share, lengthways in places:
        spot = at(ring, share)
        along, around = unit(at(ring + 0.2, share) - at(ring - 0.2, share)), unit(at(ring, share + 0.04) - at(ring, share - 0.04))
        normal = np.cross(around, along)
        normal = unit(normal if np.dot(normal, spot - (0, 0.62, z(1.9))) > 0 else -normal)
        # half way between the skin's normal and the direction from the middle: spines splay a little
        normal = unit(normal + 0.6 * unit(spot - (0, 0.62, z(1.9))))
        way = unit((along if lengthways else around) + 0.35 * (around if lengthways else along))
        reach = length * (1.25 if share < 0.35 and ring < 2 else 1.0)
        corners = [spot - way * width / 2 - normal * 0.07, spot + way * width / 2 - normal * 0.07,
                   spot + way * width * 0.62 + normal * reach, spot - way * width * 0.62 + normal * reach]
        uvs = spine_uv(number % (SPINE_ROW - count), count)
        number += 5
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            # Shaded like the skin it stands on would be too dark below: the side that looks up counts.
            facing = np.cross(way, normal) * flip
            mesh.add([shrink(p * flip) for p in corners], uvs, outward=facing if facing[1] >= 0 else -facing, island="spines", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.85, 0))
    body = model.bone("body", "root", (0, 0.85, z(1.60)))
    tail = model.bone("tail", "body", middle(JOINTS[0]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[1]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "tail", (0, top(2.70), z(2.70)))
    model.bone("anal_fin", "tail", (0, bot(2.75), z(2.75)))
    model.bone("pectoral_left", "body", PECTORAL_PIVOT * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_PIVOT)
    spines = model.bone("spines", "body", (0, 0.85, z(1.60)))
    balloon = model.bone("balloon", "body", BALL_PIVOT)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.1 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth" if i < 2 else "gills"), outward=(0, -1, -0.3), island="mouth" if i < 2 else "gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.92, 0.96, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            if i < 2:
                jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.25 if i == 0 else 0.1))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: an eight-sided dome, bulging sideways and a little forward.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 4), (3, 4))])
    normal = unit((normal if normal[0] > 0 else -normal) * (1, 0.75, 1) + (0, 0, -0.24))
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.74, a, 0.115) for a in angles]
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
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_PIVOT, unit(PECTORAL_P), unit(PECTORAL_Q), DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.5, 0.6, -0.6), mirror=side == "left", mirrored=side == "left")

    # Both kinds of spines, and the ball.
    add_flat_spines(spines, loft, FLAT_ROWS)
    lines = ball_rings()
    flat, share = ball_flat(lines)
    every = np.concatenate(flat)
    ball_corner = np.array(LAYOUT["ball"]) - every.min(axis=0)

    def add_ball(mesh, kept, points_kept, mirrored=False):
        for i, j in zip(kept, kept[1:]):
            for k, m in zip(points_kept, points_kept[1:]):
                corners = [(i, k), (j, k), (j, m), (i, m)]
                for side in (1, -1):
                    mesh.add([shrink(lines[a][b] * (side, 1, 1)) for a, b in corners], [flat[a][b] + ball_corner for a, b in corners],
                             inside=shrink((0, 0.62, z(1.9))), island="ball", attrs=[(BALL[a][3], share[a][b], *lines[a][b][:2]) for a, b in corners], mirrored=mirrored or side < 0)
    add_ball(balloon, range(len(BALL)), range(BALL_SECTORS + 1))
    add_erect_spines(balloon, spine_places())
    add_forehead_spines(balloon, loft)

    model.add_far(loft, corner, {"body": (0, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.070)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.022)
    far = model.far["spines"] = Mesh()
    add_flat_spines(far, loft, [(*FLAT_ROWS[0][:3], 2), (*FLAT_ROWS[3][:3], 4)], step_=2)
    far = model.far["balloon"] = Mesh()
    add_ball(far, (0, 1, 3, 4, 6), range(BALL_SECTORS + 1), mirrored=True)
    add_erect_spines(far, [spine_places()[i] for i in (0, 2, 4, 6, 8, 11, 13, 16, 19, 22)], width=0.75, count=3, length=SPINE)
    split_well([face for face in model.faces() if face.island in ("skin", "jaw")])
    for mesh in model.far.values():
        split_well([face for face in mesh.faces if face.island == "skin"])
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Of the two ways to split it, take the
    one that bulges outwards, the same on both sides of the fish, unless foreign texels would show because that
    diagonal leaves the quad on the texture."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def bulge(a, b):
        return round(float(np.hypot(a[0] + b[0], a[1] + b[1] - 2 * 0.80)), 6)
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            here, there = turn(a, b, c) * turn(a, c, d) > 0, turn(b, c, d) * turn(b, d, a) > 0
            p = face.points
            if there and (not here or bulge(p[1], p[3]) > bulge(p[0], p[2])):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The flanks get
# the least light in the game, so colours are painted lighter and more saturated than they are to appear.

BLOTCH, BLOTCH_EDGE, DOT = (112, 77, 50), (70, 46, 33), (48, 36, 31)
WHITE = (252, 249, 238)
SPINE_COLOURS = [(96, 66, 46), (214, 196, 156), (250, 244, 224), (255, 252, 240)]
FIN = [(236, 216, 150), (238, 216, 128), (240, 224, 156)]
RAY = (190, 158, 76)
LIP_COLOUR, LIP_SHADE = (246, 218, 190), (190, 148, 118)
MOUTH = (112, 58, 52)


def blotches(d, t, seed=0):
    """The large dark marks by the length `d` and the share `t` of the way from the back to the belly: how deep inside one a
    point lies, 0 at its ragged edge."""
    ragged = 0.55 * (noise(d * 7 + seed, t * 13, 21) - 0.5) + 0.35 * (noise(d * 17, t * 30, 22) - 0.5)
    marks = [
        # across the nape, swept forward towards the eyes
        1 - np.hypot((d - 1.13 + 0.75 * t) / 0.150, np.maximum(t - 0.17, 0) / 0.085),
        # one above each pectoral fin
        1 - np.hypot((d - 1.50 - 0.25 * (t - 0.32)) / 0.185, (t - 0.335) / 0.085),
        # the middle of the back
        1 - np.hypot((d - 1.76) / 0.200, np.maximum(t - 0.05, 0) / 0.110),
        # round the base of the dorsal fin
        1 - np.hypot((d - 2.66) / 0.270, np.maximum(t - 0.09, 0) / 0.150),
    ]
    return np.max(marks, axis=0) + ragged * 0.75


def dots(a, b, cell, seed, size, share=0.85):
    """One round dot in most cells of a net, out of line and of different size: strength 0..1."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    result = np.zeros(np.shape(a))
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            r = [paintkit.cell_random(cx, cy, seed + i) for i in range(4)]
            away = np.hypot(a - (cx + 0.15 + 0.7 * r[0]) * cell, b - (cy + 0.15 + 0.7 * r[1]) * cell)
            result = np.maximum(result, step(1.25, 0.80, away / (size * (0.75 + 0.5 * r[2]))) * (r[3] < share))
    return result


GROUND_STOPS = [0.0, 0.16, 0.32, 0.48, 0.62, 0.76, 1.0]
GROUND = [(192, 168, 114), (202, 179, 126), (224, 203, 152), (242, 226, 184), (250, 240, 210), (254, 250, 236), (255, 253, 244)]


def mark(depth, a, b, edge, inside):
    """The colours of a dark mark: darkest along its edge, a little cloudy within."""
    base = np.broadcast_to(np.array(BLOTCH_EDGE, float), np.shape(depth) + (3,))
    return mix(base, BLOTCH, step(edge, inside, depth)) * (0.86 + 0.28 * noise(a * 11, b * 11, 24))[..., None]


def coat(d, t, a, b):
    """Skin with its marks, the same for the calm and the swollen fish. `a` and `b` are places on the texture in units."""
    cloud = 0.65 * noise(a * 3.1, b * 3.1, 1) + 0.35 * noise(a * 7, b * 7, 2) - 0.5
    colour = ramp(np.clip(t + 0.10 * cloud, 0, 1), GROUND_STOPS, GROUND)
    colour = mix(colour, (176, 144, 92), 0.55 * step(0.06, 0.26, cloud) * step(0.62, 0.40, t))
    colour = mix(colour, (250, 236, 196), 0.45 * step(-0.06, -0.24, cloud) * step(0.62, 0.40, t))
    depth = blotches(d, t)
    small = dots(a, b, 0.165, 40, 0.030) * step(0.70, 0.58, t) * step(0.04, -0.12, depth) * step(3.05, 2.80, d) * step(0.62, 0.78, d)
    colour = mix(colour, DOT, 0.86 * small)
    colour = mix(colour, (250, 236, 200), 0.45 * step(-0.42, -0.12, depth) * (depth < 0) * step(0.55, 0.45, t) * (1 - small))
    colour = np.where((depth > 0)[..., None], mark(depth, a, b, 0.12, 0.42), colour)
    return colour, depth


# On the front of the head the texture is folded, so its dots are placed one by one: x, y, radius.
SNOUT_DOTS = [(0.300, 1.140, 0.028), (0.190, 1.235, 0.031), (0.390, 1.060, 0.026), (0.330, 1.265, 0.030),
              (0.130, 1.375, 0.028), (0.410, 0.930, 0.022), (0.470, 1.190, 0.026), (0.265, 1.380, 0.024), (0.120, 0.930, 0.020), (0.520, 0.830, 0.022)]


def away(mask, x, y, d, spot_x, spot_y):
    """Distance from the point of the head that has these coordinates seen from the front."""
    seen = np.where(mask & (d < 0.75), np.hypot(x - spot_x, y - spot_y), np.inf)
    return np.sqrt((x - spot_x) ** 2 + (y - spot_y) ** 2 + (d - d.flat[np.argmin(seen)]) ** 2)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    colour, depth = coat(np.maximum(d, 0.2), t, xs, ys)
    snout = ring < MOUTH_RINGS
    # On the upper jaw `t` counts to the palate, not to the belly: colour the head by height.
    height = ramp(y, [0.30, 0.55, 0.80, 1.00, 1.20, 1.45], [(255, 252, 242), (253, 244, 222), (246, 226, 184), (234, 208, 152), (216, 188, 128), (202, 174, 114)])
    colour = np.where((d < 0.95)[..., None] & (depth <= 0)[..., None], mix(height, colour, step(0.55, 0.95, d)), colour)
    for spot_x, spot_y, size in SNOUT_DOTS:
        colour = mix(colour, DOT, 0.82 * step(1.2, 0.8, away(mask, x, y, d, spot_x, spot_y) / size))

    # The bar through the eye: up to the brow, and a short blunt one below.
    ragged = 0.05 * (noise(xs * 9, ys * 9, 23) - 0.5)
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    side = ring > 2
    below = np.maximum(np.abs(d - (0.755 + 0.32 * (0.80 - y))) - 0.080, np.maximum(0.505 - y, y - 0.90)) + ragged
    above = np.maximum(np.abs(d - (0.760 + 0.42 * (y - 1.15))) - 0.115, np.maximum(1.05 - y, y - 1.38)) + ragged
    bar = np.minimum(below, above)
    colour = np.where((side & (bar < 0))[..., None], mark(-bar, xs, ys, 0.0, 0.030), colour)
    colour = mix(colour, (120, 92, 60), 0.35 * side * step(1.55, 1.15, around) * (bar > 0))

    # Form: under the brow, behind the cheek, and the soft fold along the belly.
    colour *= (1 - 0.10 * step(0.09, 0.0, np.abs(t - 0.70)) * step(0.9, 1.2, d) * step(2.6, 2.2, d))[..., None]
    # The gill opening: a short upright slit just before the pectoral fin, in a pale field.
    pale = np.hypot((d - 1.40) / 0.17, (y - 0.80) / 0.28)
    colour = mix(colour, WHITE, 0.75 * step(1.05, 0.65, pale))
    slit = paintkit.polyline_distance(d, y, [(1.300, 0.98), (1.330, 0.80), (1.310, 0.62)])[0]
    colour = mix(colour, (120, 84, 62), 0.85 * step(0.026, 0.012, slit))
    colour = mix(colour, (200, 170, 132), 0.40 * step(0.075, 0.030, slit))

    # Short spines lie on belly and tail too: pale dashes with a dark root.
    dash_a, dash_b = d / 0.215, (t * np.interp(d, [0.9, 2.0, 2.9, 3.3], [2.2, 2.0, 1.2, 0.7])) / 0.125
    row = np.floor(dash_b)
    at = dash_a + 0.5 * (row % 2)
    along, across = at - np.floor(at), np.abs(dash_b - row - 0.5) * 0.125
    where = np.maximum(step(0.55, 0.66, t) * step(1.0, 1.2, d), step(2.35, 2.5, d)) * step(3.22, 3.10, d) * (depth <= 0)
    colour = mix(colour, (150, 118, 84), 0.70 * where * (along < 0.14) * (across < 0.018))
    colour = mix(colour, (216, 200, 172), 0.55 * where * (along >= 0.14) * (along < 0.66) * (across > 0.012) * (across < 0.032) * (dash_b - row > 0.5))
    colour = mix(colour, (255, 255, 250), 0.90 * where * (along >= 0.14) * (along < 0.66) * (across <= 0.012))

    # The thick pale upper lip under a crease, and the nostrils above it.
    fade = step(MOUTH_RINGS - 0.45, MOUTH_RINGS - 0.95, ring)
    roll = ramp(k, [2.95, 3.25, 3.7, 4.6, 5.0], [LIP_SHADE, LIP_COLOUR, LIP_COLOUR, LIP_COLOUR, LIP_SHADE])
    colour = mix(colour, roll, 0.92 * snout * fade * step(2.90, 3.05, k))
    colour = mix(colour, (150, 108, 78), 0.55 * snout * step(0.045, 0.02, np.abs(k - 2.95) * 0.11) * fade)
    nostril = away(mask, x, y, d, 0.270, 0.985)
    colour = mix(colour, (134, 98, 68), 0.70 * step(0.052, 0.036, nostril))
    colour = mix(colour, (252, 236, 206), 0.90 * step(0.030, 0.018, nostril))
    # The end of the tail takes over the colour of its fin.
    return mix(colour, FIN[0], 0.75 * step(3.28, 3.42, d))


def paint_ball(attrs):
    d, t = attrs[..., 0], attrs[..., 1]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / BALL_DENSITY
    # Swelling stretches the white belly more than the back.
    share = np.interp(t, [0.0, 0.30, 0.48, 0.60, 1.0], [0.0, 0.27, 0.50, 0.76, 1.0])
    colour, _ = coat(d, share, xs * 0.8, ys * 0.8)
    colour = mix(colour, (222, 212, 196), 0.55 * step(0.85, 1.0, t))
    # Every erect spine rises from a small cone of skin with a darker foot. Seen from its tip, it is a pale point.
    cell = 0.250
    row = np.floor(ys / cell)
    column = np.floor(xs / cell + 0.5 * (row % 2))
    shift = [0.36 * (paintkit.cell_random(column, row, 95 + i) - 0.5) for i in range(2)]
    a, b = xs / cell + 0.5 * (row % 2) - column - 0.5 + shift[0], ys / cell - row - 0.5 + shift[1]
    white = step(0.50, 0.70, share)
    foot = mix(np.broadcast_to(np.array((130, 100, 70), float), colour.shape), (206, 190, 168), white)
    colour = mix(colour, foot, 0.60 * step(0.058, 0.034, np.hypot(a, b - 0.15) * cell))
    return mix(colour, mix(np.broadcast_to(np.array((240, 226, 190), float), colour.shape), (255, 254, 246), white), 0.85 * step(0.038, 0.022, np.hypot(a, b) * cell))


def paint_jaw(attrs):
    """A thick pale lip with a crease under it, and a white chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    lip = ramp(k, [1.0, 1.35, 2.0, 2.6, 3.0], [LIP_SHADE, LIP_COLOUR, LIP_COLOUR, LIP_COLOUR, LIP_SHADE])
    chin = ramp(k, [3.0, 3.4, 4.0, 5.0], [(222, 194, 160), (252, 238, 214), (255, 250, 236), (255, 252, 242)])
    colour = np.where((k < 3.0)[..., None], lip, chin)
    colour = mix(colour, (253, 243, 220), step(1.55, 2.15, ring))
    return mix(colour, (176, 142, 112), 0.8 * step(1.75, 2.10, ring) * step(2.0, 1.7, k))  # the corner of the mouth, which catches much light


def paint_eye(attrs):
    """A large dark pupil with blue-green glitter in a golden iris, and a ring of skin round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.50, 0.60, 0.74, 0.84], [(250, 208, 100), (232, 176, 74), (204, 138, 58), (110, 72, 44)])
    colour = mix(colour, (120, 176, 140), 0.45 * (paintkit.cell_random(np.floor(a * 9), np.floor(b * 9), 71) > 0.72) * (radius > 0.56) * (radius < 0.78))
    glitter = paintkit.cell_random(np.floor(a * 13 + 50), np.floor(b * 13 + 50), 72)
    pupil = np.where((glitter > 0.80)[..., None], (52, 146, 138), np.broadcast_to(np.array((16, 26, 38), float), a.shape + (3,)))
    colour = np.where((radius < 0.52)[..., None], pupil, colour)
    colour = np.where((radius < 0.24)[..., None], (12, 18, 28), colour)
    colour = mix(colour, (212, 180, 126), step(0.86, 0.96, radius))
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (240, 248, 246), colour)
    return colour, radius <= 1.14


def paint_spines(colour, alpha):
    """The sheet of spines: one after the other, each a little different in length and lean, dark at the root."""
    x0, y0 = LAYOUT["spines"]
    for i in range(SPINE_ROW):
        r = [float(paintkit.cell_random(i, 0, 90 + j)) for j in range(2)]
        high = SPINE_HEIGHT * (0.78 + 0.22 * r[0])
        for row in range(SPINE_HEIGHT):
            up = (row + 0.5) / high     # 0 at the root, 1 at the tip
            if up > 1:
                continue
            half = 1.15 * (1 - up) + 0.50
            centre = x0 + (i + 0.5) * PITCH + (r[1] - 0.5) * 2.4 * up
            for column in range(int(x0 + i * PITCH), int(x0 + (i + 1) * PITCH)):
                off = column + 0.5 - centre
                if abs(off) <= half:
                    y = y0 + SPINE_HEIGHT - 1 - row
                    tone = ramp(np.array(up), [0.0, 0.22, 0.45, 1.0], SPINE_COLOURS)
                    colour[y, column] = tone * (0.86 if off > 0.45 * half and half > 1 else 1.0)
                    alpha[y, column] = True


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(m, p, q, fin, name):
    """A clear yellowish fin without spots: fine rays, the membrane a little notched between them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], FIN)
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, 80) - 0.5))[..., None]
    ray = (m.ray < 0.0105) & m.inside
    colour = mix(colour, RAY, ray * np.interp(m.along, [0, 0.7, 1], [0.75, 0.62, 0.35]))
    foot = {"dorsal": (150, 108, 66), "anal": (250, 240, 212), "caudal": (238, 218, 164), "pectoral": (252, 244, 222)}[name]
    colour = mix(colour, foot, 0.85 * step(0.24, 0.05, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across) ** 0.8) & within(p, q, fin)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("ball", lambda mask, a: paint_ball(a)), ("jaw", lambda mask, a: paint_jaw(a))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", (226, 200, 168))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The large faces seen from afar cut the corners of the snout on the texture, so there the skin reaches further out.
    snout = slice(0, 150), slice(0, 60)
    colour[snout], alpha[snout] = paintkit.bleed(colour[snout], alpha[snout], 10)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(paintkit.FinMap(p, q, fin.rays), p, q, fin, name)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    paint_spines(colour, alpha)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The body stays stiff. The pectorals fan and the fins of back and belly scull to and fro together.

def scull(clip, cycles, swing, twist, lag=0.0, lay=0.0):
    """Dorsal and anal fin beat to the same side at the same time, their hind edge trailing. `lay` folds them back."""
    for bone, sign in (("dorsal_fin_2", -1), ("anal_fin", 1)):
        clip.rotate(bone, lambda phase, s=sign: (s * lay, twist * animkit.sine(phase, cycles, lag + 80), s * swing * animkit.sine(phase, cycles, lag)))


def fan(clip, cycles, spread, sweep, roll, lag=0.0):
    """The pectorals beat fore and aft, a quarter of a beat before they turn."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign: (roll * animkit.sine(phase, cycles, lag + 90), s * (spread + sweep * animkit.sine(phase, cycles, lag)), s * 0.5 * roll * animkit.sine(phase, cycles, lag + 90)))


def animations():
    clips = {}

    # Hovering: slow fanning, the tail hardly moves, the mouth breathes.
    idle = animkit.Clip(3.0, 60)
    fan(idle, 4, 2, 13, 7)
    scull(idle, 4, 11, 5, 60)
    idle.rotate("jaw", lambda phase: (1.0 + 2.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    animkit.yaw_wave(idle, [("tail", 1.5, 0), ("caudal_fin", 5.0, 50)])
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase), 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths per second: two and a half beats of the fins a second, the tail is a rudder.
    swim = animkit.Clip(1.6, 48)
    fan(swim, 4, 6, 24, 12)
    scull(swim, 4, 24, 11, 60)
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 40), -0.9 * animkit.sine(phase, 4, 60), 1.4 * animkit.sine(phase, 1)))
    swim.rotate("tail", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 30) + 1.8 * animkit.sine(phase, 4, 90), 0))
    swim.rotate("caudal_fin", lambda phase: (0, 5.0 * animkit.sine(phase, 1, 70) + 3.0 * animkit.sine(phase, 4, 140), 0))
    clips["swim"] = swim

    # Fleeing: now the tail beats too, five times a second, with the pectorals laid against the body.
    dart = animkit.Clip(0.2, 12)
    dart.rotate("body", lambda phase: (0, -3.5 * animkit.sine(phase), 1.2 * animkit.sine(phase, 1, 60)))
    animkit.yaw_wave(dart, [("tail", 15.0, 45), ("caudal_fin", 20.0, 115)])
    scull(dart, 1, 12, 7, 60, lay=12)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.8, 0.72, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: a stiff, heavy fish whose tail slaps, then a moment of gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.5) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.16 + 0.10 * max(0.0, -curl(phase)) + 0.14 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 5), ("tail", -18), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -40, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 - 22 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Swollen with water: a ball that cannot do more than fan its fins, wobbling. The lowest spine is at the height the belly had.
    puffed = animkit.Clip(2.4, 72)
    puffed.track("balloon", "scale", lambda phase: [(1 + 0.012 * animkit.sine(phase)) / HIDDEN] * 3)
    puffed.hold("spines", "scale", (0.01, 0.01, 0.01))
    puffed.track("root", "position", lambda phase: (0, PUFFED_LIFT + 0.04 * animkit.sine(phase, 1, 60), 0))
    puffed.rotate("body", lambda phase: (1.5 * animkit.sine(phase, 1, 40), 1.0 * animkit.sine(phase, 2, 20), 2.5 * animkit.sine(phase)))
    fan(puffed, 10, 0, 24, 12)
    for side, sign in (("right", -1), ("left", 1)):
        puffed.hold(f"pectoral_{side}", "position", (sign * 0.58, 0.02, 0.02))
    scull(puffed, 10, 22, 9, 60, lay=22)
    # Out to the skin of the ball, but no further than needed: while it swells, the fins are there before the skin is.
    puffed.hold("dorsal_fin_2", "position", (0, 0.24, 0.06))
    puffed.hold("anal_fin", "position", (0, -0.27, 0.10))
    puffed.rotate("tail", lambda phase: (0, 5.0 * animkit.sine(phase, 2), 0))
    puffed.rotate("caudal_fin", lambda phase: (0, 12.0 * animkit.sine(phase, 2, 60), 0))
    puffed.hold("jaw", "rotation", (4, 0, 0))
    clips["puffed"] = puffed
    return clips


PUFFED_LIFT = 1.10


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
    print({name: (len(bone.mesh.faces), len(fish.far[name].faces) if name in fish.far else "-") for name, bone in fish.bones.items()})
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
