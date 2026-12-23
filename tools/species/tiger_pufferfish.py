"""Tiger pufferfish, or torafugu (Takifugu rubripes): model, texture and animations.

    python tools/species/tiger_pufferfish.py            writes the three asset files
    python tools/species/tiger_pufferfish.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the lips to the edge of
the tail fin. Lengths below are `d`, units behind the lips; heights are `y`, the belly at 0.2. The outline and the
fins are measured on photographs of living fish exactly from the side (depth 25 % of the total length, eye at 13 %, gill
slit at 29 %, black blotch at 43 %, dorsal fin from 58 %, tail stalk 7.5 %), the breadth on photographs from above.

The fish has two forms. Swollen, its trunk is the ball on the bone `balloon`: the belly blown up below a back that keeps
its place and its colours. At rest that ball is modelled at a fifth of its size, which hides it inside the body, and only
the animation `puffed` scales it up. So every other movement, and an icon drawn without any, shows the calm fish without
mentioning the ball. The prickles of this species are too short to stand out: they are dots on the texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tiger_pufferfish"
WIDTH, HEIGHT = 512, 512
DENSITY = 64        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 96
BALL_DENSITY = 52   # stretched skin
LENGTH = 7.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

TRUNK = Profile(("top", "bot", "width"), [
    (1.25, 1.985, 0.640, 0.745),
    (1.65, 2.010, 0.430, 0.805),
    (2.10, 2.020, 0.265, 0.840),
    (2.80, 2.015, 0.200, 0.845),
    (3.40, 1.985, 0.270, 0.785),
    (4.05, 1.880, 0.520, 0.640),
    (4.65, 1.700, 0.760, 0.455),
    (5.20, 1.545, 0.885, 0.290),
    (5.56, 1.485, 0.920, 0.215),
    (5.92, 1.465, 0.935, 0.150),
])
JOINTS = (4.05, 5.20, 5.92)     # body | rear | tail | caudal fin
AXIS = 1.20                     # height of the middle of the tail
RINGS = (1.65, 2.10, 2.80, 3.40, 4.05, 4.65, 5.20, 5.56, 5.92)
# Half cross-sections, eight points from the middle of the back to the middle of the belly: share of the
# half width, and of the height from the back down. Nearly round, with a broad flat back.
ACROSS = (0.0, 0.45, 0.78, 0.965, 1.0, 0.83, 0.47, 0.0)
DOWN = (0.0, 0.030, 0.155, 0.360, 0.590, 0.825, 0.960, 1.0)
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. On rings 0 to 2 the snout has a crease (3) over a thick lip (4)
# and the lip's lower edge (5).
HEAD = [
    [(0.260, 0.000, 1.690), (0.200, 0.000, 1.655), (0.150, 0.000, 1.610), (0.095, 0.000, 1.555), (0.000, 0.000, 1.475),
     (0.030, 0.000, 1.385), (0.100, 0.000, 1.385), (0.170, 0.000, 1.385)],
    [(0.300, 0.000, 1.712), (0.275, 0.170, 1.695), (0.235, 0.265, 1.630), (0.170, 0.255, 1.545), (0.045, 0.165, 1.468),
     (0.065, 0.155, 1.380), (0.130, 0.080, 1.385), (0.200, 0.000, 1.385)],
    [(0.420, 0.000, 1.765), (0.410, 0.270, 1.740), (0.370, 0.420, 1.650), (0.300, 0.420, 1.520), (0.170, 0.262, 1.430),
     (0.180, 0.245, 1.350), (0.230, 0.130, 1.350), (0.280, 0.000, 1.350)],
    # behind the corner of the small mouth: the last points are the throat
    [(0.580, 0.000, 1.830), (0.575, 0.310, 1.800), (0.540, 0.500, 1.680), (0.480, 0.535, 1.460), (0.420, 0.510, 1.250),
     (0.360, 0.430, 1.060), (0.320, 0.250, 0.930), (0.300, 0.000, 0.895)],
    [(0.860, 0.000, 1.915), (0.860, 0.350, 1.888), (0.840, 0.610, 1.735), (0.800, 0.670, 1.460), (0.740, 0.650, 1.170),
     (0.670, 0.550, 0.930), (0.610, 0.310, 0.785), (0.590, 0.000, 0.750)],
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
    cheek = section(1.250)
    cheek[:, 2] += (0.0, 0.0, 0.0, -0.01, -0.03, -0.06, -0.09, -0.10)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.04, 0.07, 0.13, 0.17, 0.17, 0.13, 0.07, 0.04)
    return [*head, cheek, *(section(d) for d in RINGS), end]


MOUTH_RINGS, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 10, 12, 14
EYE = dict(d=0.985, y=1.650, radius=0.135)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The ball the fish swells into, in the place and size it then has. Rings: `d` on top, at the side and below, the
# place `d` on the calm fish whose skin is stretched here, height of the middle, half width, top and bottom. The first and
# last ring lie inside the calm head and tail, which stick out of the ball.
BALL = [
    (1.200, 1.000, 0.600, 1.00, 1.200, 0.560, 1.860, 0.870),
    (1.420, 1.150, 0.480, 1.30, 0.820, 1.080, 2.040, -0.120),
    (1.900, 1.700, 1.000, 1.80, 0.520, 1.530, 2.120, -0.980),
    (2.600, 2.520, 2.300, 2.55, 0.400, 1.700, 2.150, -1.400),
    (3.260, 3.330, 3.500, 3.25, 0.480, 1.520, 2.100, -1.060),
    (3.840, 3.980, 4.200, 3.85, 0.780, 1.060, 1.990, -0.200),
    (4.200, 4.300, 4.420, 4.25, 1.200, 0.460, 1.780, 0.740),
]
BALL_SECTORS = 8    # of a half ring
HIDDEN = 0.2        # size of the ball at rest
BALL_MIDDLE = np.array([0.0, 0.50, z(2.45)])
BALL_PIVOT = np.array([0.0, 1.10, z(2.45)])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "ball": (2, 216), "caudal": (408, 2), "dorsal": (408, 104), "anal": (398, 188), "pectoral": (408, 284),
          "jaw": (408, 364), "eye": (468, 392), "mouth": (408, 468), "gills": (420, 468), "teeth": (432, 468)}
PATCH = 6           # side of the plain patches for the inside of the mouth


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_BASE, ANAL_BASE = (4.150, 4.930), (4.300, 4.980)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(4.800, 2.235), (5.060, 2.400), (5.300, 2.480), (5.440, 2.440), (5.450, 2.290), (5.390, 2.050), (5.280, 1.770)], 15)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 15), tips)]
    tips = along_contour([(4.830, 0.310), (5.060, 0.120), (5.270, 0.030), (5.400, 0.070), (5.420, 0.230), (5.380, 0.470), (5.290, 0.730)], 14)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 14), tips)]
    # Tail fin: cut nearly straight, with softly rounded corners.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.010, 0.25), (LENGTH - 0.040, 0.50), (LENGTH - 0.105, 0.655), (LENGTH - 0.230, 0.710)], 5)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.900, AXIS + 0.240 * s), t) for s, t in zip(np.linspace(-1, 1, 9), tips)]
    # The pectoral in a plane of its own, p away from its base and q up; first ray on top.
    share = np.linspace(0, 1, 17)
    turn = np.radians(np.interp(share, [0, 0.5, 1], [24, -14, -58]))
    reach = np.interp(share, [0.0, 0.10, 0.30, 0.60, 0.85, 1.0], [0.70, 0.80, 0.85, 0.80, 0.70, 0.56])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.270, -0.270, 17), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 14], embed=0.10),
        "anal": Fin(anal[::-1], [0, 7, 10, 13], embed=0.10),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12, 16], embed=0.08),
    }


PECTORAL_PIVOT = np.array([0.835, 1.010, z(2.180)])
PECTORAL_P, PECTORAL_Q = (0.50, -0.02, 0.866), (0.05, 1.0, -0.006)

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.150, 0.000, 1.245), (0.075, 0.000, 1.305), (0.035, 0.000, 1.220), (0.075, 0.000, 1.140), (0.100, 0.000, 1.080), (0.145, 0.000, 1.020)],
    [(0.180, 0.000, 1.240), (0.105, 0.145, 1.310), (0.065, 0.170, 1.225), (0.110, 0.185, 1.140), (0.145, 0.190, 1.060), (0.200, 0.000, 0.965)],
    [(0.280, 0.000, 1.235), (0.185, 0.240, 1.330), (0.155, 0.285, 1.235), (0.200, 0.345, 1.110), (0.230, 0.290, 0.995), (0.265, 0.000, 0.915)],
    # wraps the throat from outside by a hair, so that no gap shows between them
    [(0.440, 0.000, 1.230), (0.425, 0.464, 1.165), (0.410, 0.461, 1.115), (0.385, 0.443, 1.050), (0.345, 0.262, 0.915), (0.325, 0.000, 0.880)],
]
JAW_PIVOT = np.array([0.0, 1.230, z(0.400)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ball_rings():
    """Half rings of the ball from the middle of the back to the middle of the belly, at full size."""
    result = []
    for d_top, d_side, d_bot, _, middle, width, high, low in BALL:
        points = []
        for angle in np.linspace(0, np.pi, BALL_SECTORS + 1):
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


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.10, 0))
    body = model.bone("body", "root", (0, 1.10, z(2.60)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, top(4.45), z(4.45)))
    model.bone("anal_fin", "rear", (0, bot(4.58), z(4.58)))
    model.bone("pectoral_left", "body", PECTORAL_PIVOT * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_PIVOT)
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.15 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth" if i < 2 else "gills"), outward=(0, -1, -0.3), island="mouth" if i < 2 else "gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.92, 0.96, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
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
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.35 if i == 0 else 0.12))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The beak: a white plate behind each lip, divided in the middle.
    for mesh, high, low, d in ((body, 1.420, 1.338, 0.066), (jaw, 1.334, 1.250, 0.100)):
        for side in (1, -1):
            mesh.add([(0, high, z(d)), (0.135 * side, high, z(d + 0.045)), (0.135 * side, low, z(d + 0.045)), (0, low, z(d))], patch("teeth"), outward=(0, 0, -1), island="teeth")

    # Eyes: an eight-sided dome, bulging sideways and a little up and forward.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 2), (5, 2), (5, 3), (4, 3))])
    normal = unit((normal if normal[0] > 0 else -normal) * (1, 1, 1) + (0, 0.12, -0.05))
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.025) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.78, a, 0.055) for a in angles]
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
                                 outward=(0.7, 0.5, -0.5), mirror=side == "left", mirrored=side == "left")

    lines = ball_rings()
    flat, share = ball_flat(lines)
    ball_corner = np.array(LAYOUT["ball"]) - np.concatenate(flat).min(axis=0)

    def add_ball(mesh, kept, points_kept, mirrored=False):
        for i, j in zip(kept, kept[1:]):
            for k, m in zip(points_kept, points_kept[1:]):
                corners = [(i, k), (j, k), (j, m), (i, m)]
                for side in (1, -1):
                    mesh.add([shrink(lines[a][b] * (side, 1, 1)) for a, b in corners], [flat[a][b] + ball_corner for a, b in corners],
                             inside=shrink(BALL_MIDDLE), island="ball", attrs=[(BALL[a][3], share[a][b], *lines[a][b]) for a, b in corners], mirrored=mirrored or side < 0)
    add_ball(balloon, range(len(BALL)), range(BALL_SECTORS + 1))

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.10, a, 0.040)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    far = model.far["balloon"] = Mesh()
    add_ball(far, range(len(BALL)), (0, 1, 3, 5, 7, 8), mirrored=True)
    split_well([face for face in model.faces() if face.island in ("skin", "jaw")])
    for mesh in model.far.values():
        split_well([face for face in mesh.faces if face.island == "skin"])
    return model, parts


FAR_TOLERANCE = 0.018


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Of the two ways to split it, take the
    one that bulges outwards, the same on both sides of the fish, unless foreign texels would show because that
    diagonal leaves the quad on the texture."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def bulge(a, b):
        return round(float(np.hypot(a[0] + b[0], a[1] + b[1] - 2 * 1.15)), 6)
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

BLACK, INK = (24, 26, 32), (38, 41, 47)
PALE = (240, 238, 206)              # the lines and rims
WHITE = (252, 251, 246)
LIP_COLOUR, LIP_SHADE = (248, 226, 210), (184, 150, 136)
MOUTH = (92, 50, 50)

# Back to belly. The trunk is darker than the head.
TRUNK_STOPS = [0.0, 0.20, 0.34, 0.44, 0.52, 0.62, 1.0]
TRUNK_COLOURS = [(74, 82, 78), (82, 90, 84), (112, 118, 106), (172, 174, 158), (226, 226, 212), (250, 249, 242), (255, 254, 250)]


def blotch(d, t):
    """How deep inside the great round blotch behind the pectoral fin a point lies, in units; below 0 outside."""
    away = np.hypot((d - 3.14) / 0.375, (t - 0.355) / 0.142)
    ragged = 0.24 * (noise(d * 4.6, t * 13, 21) - 0.5) + 0.10 * (noise(d * 11, t * 32, 22) - 0.5)
    return (1 - away + ragged) * 0.38


# The black spots behind it, as far as the tail: d, t, half length, half height as a share of the girth, lean.
SPOTS = [(3.67, 0.430, 0.080, 0.062, 0.3), (3.90, 0.490, 0.070, 0.044, -0.3), (4.07, 0.405, 0.085, 0.048, 0.2), (4.28, 0.470, 0.080, 0.052, 0.2),
         (4.56, 0.425, 0.070, 0.042, -0.2), (4.76, 0.480, 0.058, 0.050, 0.2), (5.07, 0.440, 0.060, 0.056, 0.0), (5.33, 0.480, 0.046, 0.050, 0.0),
         (3.55, 0.560, 0.052, 0.028, 0.0), (2.66, 0.500, 0.060, 0.034, 0.3), (2.50, 0.415, 0.050, 0.036, 0.0)]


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


def net(a, b, cell, seed):
    """An irregular net: distance from its lines, as a share of the size of its meshes."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    first, second = np.full(np.shape(a), np.inf), np.full(np.shape(a), np.inf)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            away = np.hypot(a / cell - cx - 0.1 - 0.8 * paintkit.cell_random(cx, cy, seed), b / cell - cy - 0.1 - 0.8 * paintkit.cell_random(cx, cy, seed + 1))
            second = np.where(away < first, first, np.minimum(second, away))
            first = np.minimum(first, away)
    return second - first


def coat(d, t, a, b):
    """Skin with its marks, the same for the calm and the swollen fish. `a` and `b` are places on the texture in units."""
    cloud = 0.6 * noise(a * 2.3, b * 2.3, 1) + 0.4 * noise(a * 5.5, b * 5.5, 2) - 0.5
    colour = ramp(np.clip(t + 0.13 * cloud, 0, 1), TRUNK_STOPS, TRUNK_COLOURS)
    # The back: cloudy, with darker spots close together.
    back = step(0.40, 0.28, t)
    colour = mix(colour, INK, 0.55 * back * step(0.02, 0.22, cloud))
    colour = mix(colour, (36, 40, 42), 0.62 * back * dots(a, b, 0.150, 40, 0.046) * step(1.2, 1.8, d))
    # Pale irregular lines run between dark islands, most of them behind the blotch and above the white of the belly.
    lines = net(a + 0.20 * (noise(a * 4, b * 4, 31) - 0.5), b * 0.85 + 0.20 * (noise(a * 4, b * 4, 32) - 0.5), 0.215, 33)
    band = step(0.10, 0.20, t) * step(0.50, 0.43, t) * step(2.45, 2.75, d) * step(5.85, 5.4, d)
    broken = step(0.30, 0.62, 0.6 * noise(a * 4.2, b * 4.2, 35) + 0.4 * noise(a * 9, b * 9, 36))
    colour = mix(colour, (44, 48, 50), 0.72 * band * step(0.22, 0.50, lines) * (0.5 + 0.8 * noise(a * 3, b * 3, 37)))
    colour = mix(colour, PALE, 0.88 * band * step(0.0, 0.10, 0.20 * broken - lines))
    # A second, smaller black mark lies round the base of the dorsal fin.
    saddle = 1 - np.hypot((d - 4.42) / 0.50, np.maximum(t, 0) / 0.20) + 0.35 * (noise(a * 4, b * 4, 23) - 0.5)
    colour = mix(colour, PALE, 0.55 * step(-0.16, -0.05, saddle) * step(0.05, -0.02, saddle) * step(0.05, 0.12, t))
    colour = mix(colour, BLACK, 0.90 * step(0.0, 0.10, saddle))
    for spot_d, spot_t, long, high, lean in SPOTS:
        away = np.hypot((d - spot_d - lean * (t - spot_t)) / long, (t - spot_t) / high) + 0.45 * (noise(a * 9, b * 9, 24) - 0.5)
        colour = mix(colour, BLACK, 0.90 * step(1.12, 0.86, away))
    # Between them many smaller ones, which thin out towards the belly.
    small = dots(a + 0.45 * b, b - 0.30 * a, 0.150, 53, 0.043, 0.78) * step(3.45, 3.60, d) * step(5.95, 5.70, d) * step(0.36, 0.42, t)
    colour = mix(colour, (40, 43, 46), 0.85 * small * step(0.585, 0.530, t + 0.10 * (noise(a * 3, b * 3, 38) - 0.5)))
    # The blotch, with its white rim.
    depth = blotch(d, t)
    rim = 0.026 + 0.075 * noise(d * 4.5, t * 13, 25)
    colour = mix(colour, PALE, 0.40 * step(-rim - 0.07, -rim, depth))
    colour = np.where((depth > -rim)[..., None], np.array((252, 249, 226), float), colour)
    ink = np.array(BLACK, float) * (0.92 + 0.30 * noise(a * 7, b * 7, 26))[..., None]
    return np.where((depth > 0)[..., None], ink, colour)


def away(mask, x, y, d, spot_x, spot_y):
    """Distance from the point of the head that has these coordinates seen from the front."""
    seen = np.where(mask & (d < 0.8), np.hypot(x - spot_x, y - spot_y), np.inf)
    return np.sqrt((x - spot_x) ** 2 + (y - spot_y) ** 2 + (d - d.flat[np.argmin(seen)]) ** 2)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    colour = coat(d, t, xs, ys)
    snout = ring < MOUTH_RINGS
    # The head is paler, greyish brown with dark clouds. On the upper jaw `t` counts to the palate, not to the belly: colour it by height.
    cloud = 0.55 * noise(xs * 2.6 + 9, ys * 2.6, 3) + 0.45 * noise(xs * 6.5, ys * 6.5, 4) - 0.5
    edge = np.interp(d, [0.0, 0.7, 1.3, 2.2], [0.35, 0.18, 0.02, -0.08])      # the white of the throat begins lower on the snout
    head = ramp(y + edge * 0.6 + 0.22 * cloud, [0.62, 0.85, 1.10, 1.40, 1.70, 1.95],
                [(255, 254, 249), (253, 250, 241), (232, 228, 212), (196, 191, 172), (146, 145, 130), (94, 100, 93)])
    head = mix(head, (104, 103, 94), 0.50 * step(0.05, 0.24, cloud) * step(0.85, 1.15, y))
    head = mix(head, (232, 228, 196), 0.40 * step(-0.08, -0.26, cloud) * step(0.9, 1.1, y) * step(1.9, 1.7, y))
    colour = mix(colour, head, step(2.55, 1.55, d + 0.5 * cloud))

    # Dusky ring of skin round the eye.
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    side = (ring > 3) & (x > 0.2)
    colour = mix(colour, (70, 70, 66), 0.45 * side * step(1.9, 1.15, around))

    # The gill opening: a short upright slit just before the pectoral fin, in a fold of white skin.
    line, _ = paintkit.polyline_distance(d, y, [(2.020, 1.420), (2.085, 1.310), (2.100, 1.090), (2.075, 0.900)])
    behind = np.hypot((d - 2.215) / 0.140, (y - 1.040) / 0.370)
    colour = mix(colour, (250, 244, 232), 0.90 * step(1.10, 0.80, behind))
    colour = mix(colour, (252, 246, 232), 0.80 * step(0.120, 0.075, line))
    colour = mix(colour, (58, 44, 42), 0.92 * step(0.034, 0.018, line))

    # The fold of skin along the lower side: a pale ridge with a soft shadow under it.
    fold = np.interp(d, [0.6, 1.3, 2.2, 3.4, 4.6, 5.9], [0.70, 0.650, 0.640, 0.655, 0.665, 0.70])
    along = step(0.75, 1.1, d) * step(5.95, 5.6, d)
    colour *= (1 - 0.130 * along * step(0.050, 0.010, np.abs(t - fold - 0.016)))[..., None]
    colour = mix(colour, (255, 255, 252), 0.75 * along * step(0.016, 0.006, np.abs(t - fold + 0.012)))
    # The belly has a breath of rose, and prickles that show as fine dots.
    colour = mix(colour, (250, 224, 214), 0.30 * step(0.80, 1.0, t) * step(4.6, 3.6, d) * step(0.9, 1.6, d) * noise(xs * 2, ys * 2, 6))
    prickles = dots(xs, ys, 0.125, 60, 0.017, 0.9) * step(1.1, 1.4, d) * step(4.1, 3.7, d)
    colour = mix(colour, (222, 212, 200), 0.75 * prickles * step(0.68, 0.73, t))
    colour = mix(colour, (150, 156, 146), 0.35 * prickles * step(0.24, 0.18, t))

    # The thick pale lip under a crease, and the nostrils, a pair of small raised flaps.
    fade = step(MOUTH_RINGS - 0.45, MOUTH_RINGS - 0.95, ring)
    roll = ramp(k, [3.10, 3.45, 3.8, 4.6, 5.0], [LIP_SHADE, LIP_COLOUR, (255, 238, 226), LIP_COLOUR, LIP_SHADE])
    colour = mix(colour, roll, 0.94 * snout * fade * step(3.05, 3.20, k))
    colour = mix(colour, (104, 88, 80), 0.55 * snout * step(0.20, 0.06, np.abs(k - 3.02)) * fade)
    nostril = np.hypot(d - 0.620, y - 1.715)
    colour = mix(colour, (66, 62, 58), 0.85 * step(0.072, 0.050, nostril))
    colour = mix(colour, (222, 206, 178), 0.95 * step(0.046, 0.030, nostril))
    # The end of the tail takes over the colour of its fin.
    return mix(colour, INK, 0.85 * step(5.80, 5.98, d + 0.10 * (noise(xs * 8, ys * 8, 7) - 0.5)))


def paint_ball(attrs):
    d, t = attrs[..., 0], attrs[..., 1]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / BALL_DENSITY
    # Swelling stretches the white belly, hardly the back.
    share = np.interp(t, [0.0, 0.20, 0.30, 0.37, 0.46, 1.0], [0.0, 0.32, 0.46, 0.56, 0.72, 1.0])
    colour = coat(d, share, xs, ys)
    y = attrs[..., 3]
    # Next to the head it has the head's colours, which go by height.
    head = ramp(y + 0.10 + 0.20 * (noise(xs * 3, ys * 3, 8) - 0.5), [0.85, 1.10, 1.40, 1.70, 1.95], [(253, 250, 241), (232, 228, 212), (196, 191, 172), (146, 145, 130), (94, 100, 93)])
    colour = mix(colour, head, step(2.3, 1.5, d + 0.4 * (noise(xs * 3, ys * 3, 9) - 0.5)))
    # Seen from its tip, every prickle is a white point with a grey foot.
    cell = 0.200
    row = np.floor(ys / cell)
    column = np.floor(xs / cell + 0.5 * (row % 2))
    shift = [0.30 * (paintkit.cell_random(column, row, 95 + i) - 0.5) for i in range(2)]
    a, b = xs / cell + 0.5 * (row % 2) - column - 0.5 + shift[0], ys / cell - row - 0.5 + shift[1]
    white = step(0.50, 0.62, share)
    colour = mix(colour, (238, 236, 230), 0.8 * white)
    colour = mix(colour, (196, 194, 190), 0.75 * white * step(0.052, 0.030, np.hypot(a, b - 0.20) * cell))
    return mix(colour, (255, 255, 253), 0.95 * white * step(0.046, 0.028, np.hypot(a, b + 0.06) * cell))


def paint_jaw(attrs):
    """A thick pale lip with a crease under it, and a dusky chin that turns white below."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    cloud = noise(xs * 5, ys * 5, 12) - 0.5
    lip = ramp(k, [1.0, 1.35, 2.0, 2.6, 3.0], [LIP_SHADE, LIP_COLOUR, (255, 238, 226), LIP_COLOUR, LIP_SHADE])
    chin = ramp(k + 0.6 * cloud, [3.0, 3.5, 4.1, 5.0], [(178, 166, 150), (206, 200, 184), (240, 236, 224), (255, 252, 246)])
    colour = np.where((k < 3.0)[..., None], lip, chin)
    colour = mix(colour, ramp(k + 0.6 * cloud, [1.0, 2.0, 3.0, 4.0], [(172, 166, 148), (190, 186, 168), (226, 222, 208), (250, 247, 238)]), step(1.75, 2.30, ring))
    return mix(colour, (112, 84, 76), 0.7 * step(1.80, 2.10, ring) * step(2.45, 2.25, ring) * step(1.9, 1.5, k))  # the corner of the mouth


def paint_eye(attrs):
    """A black pupil in a narrow golden iris, a pale ring and a lid of skin round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.46, 0.54, 0.64, 0.72, 0.86], [(255, 214, 120), (240, 168, 66), (190, 116, 56), (204, 194, 170), (180, 172, 150)])
    colour = np.where((radius < 0.46)[..., None], np.array((14, 18, 28), float), colour)
    colour = mix(colour, (72, 68, 64), step(0.86, 0.94, radius))
    colour = mix(colour, (134, 132, 118), step(1.00, 1.10, radius))
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.09)[..., None], (236, 244, 246), colour)
    return colour, radius <= 1.19


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


# membrane from base to edge, ray
FIN_COLOURS = {
    "dorsal": ([(40, 43, 48), (36, 39, 45), (56, 59, 64)], (68, 71, 76)),
    "caudal": ([(48, 48, 54), (32, 34, 41), (46, 48, 55)], (104, 104, 110)),
    "anal": ([(246, 186, 168), (253, 236, 226), (255, 253, 248)], (232, 216, 206)),
    "pectoral": ([(236, 228, 210), (150, 147, 138), (102, 103, 102)], (206, 202, 188)),
}


def paint_fin(m, p, q, fin, name):
    membrane, bone = FIN_COLOURS[name]
    colour = ramp(m.along, [0.0, 0.45, 1.0], membrane)
    colour = colour * (1 + 0.16 * (noise(m.position * 14, m.along * 4, 80) - 0.5))[..., None]
    ray = (m.ray < 0.015) & m.inside & (name != "caudal")
    colour = mix(colour, bone, ray * np.interp(m.along, [0, 0.7, 1], [0.60, 0.66, 0.50]))
    if name == "caudal":    # pale slits in the membrane, and a narrow pale edge
        slit = (np.abs(m.across - 0.5) * m.gap < 0.017) & (m.along > 0.22 + 0.35 * paintkit.cell_random(m.cell, 0, 81))
        colour = mix(colour, (160, 157, 162), (0.30 + 0.40 * paintkit.cell_random(m.cell, 1, 82)) * slit)
        colour = mix(colour, (24, 26, 32), 0.6 * (m.ray < 0.014))
    if name in ("caudal", "dorsal"):
        colour = mix(colour, (150, 149, 150), 0.75 * step(0.945, 0.955, m.along))
    if name == "pectoral":
        colour = mix(colour, (252, 246, 234), 0.85 * step(0.26, 0.08, m.along))
    return colour, m.inside & (m.along <= 1 - 0.020 * np.sin(np.pi * m.across) ** 0.8) & within(p, q, fin)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("ball", lambda mask, a: paint_ball(a)), ("jaw", lambda mask, a: paint_jaw(a))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", (206, 186, 168)), ("teeth", (255, 252, 240))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The large faces seen from afar cut the corners of the snout and of the ball on the texture, so there the skin reaches further out.
    for box in ((slice(0, 214), slice(0, 70)), (slice(214, 512), slice(0, 400))):
        colour[box], alpha[box] = paintkit.bleed(colour[box], alpha[box], 12)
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
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The body stays stiff. The fins of back and belly scull to and fro together, and the pectorals fan.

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
    fan(idle, 3, -4, 13, 7)
    scull(idle, 3, 13, 6, 60)
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    animkit.yaw_wave(idle, [("rear", 0.8, 0), ("tail", 2.0, 30), ("caudal_fin", 4.5, 70)])
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase), 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths per second: two beats of the fins a second, the tail is a rudder.
    swim = animkit.Clip(2.0, 60)
    fan(swim, 4, 4, 20, 11)
    scull(swim, 4, 30, 14, 60)
    swim.rotate("body", lambda phase: (0.7 * animkit.sine(phase, 1, 40), -0.8 * animkit.sine(phase, 4, 60), 1.2 * animkit.sine(phase, 1)))
    swim.rotate("rear", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 10) + 0.9 * animkit.sine(phase, 4, 80), 0))
    swim.rotate("tail", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 40) + 1.4 * animkit.sine(phase, 4, 110), 0))
    swim.rotate("caudal_fin", lambda phase: (0, 5.0 * animkit.sine(phase, 1, 75) + 2.5 * animkit.sine(phase, 4, 150), 0))
    clips["swim"] = swim

    # Fleeing: now the tail beats too, six times a second, with fins and pectorals laid against the body.
    dart = animkit.Clip(0.1667, 12)
    dart.rotate("body", lambda phase: (0, -3.0 * animkit.sine(phase), 1.0 * animkit.sine(phase, 1, 60)))
    animkit.yaw_wave(dart, [("rear", 8.0, 25), ("tail", 14.0, 70), ("caudal_fin", 19.0, 125)])
    scull(dart, 1, 9, 5, 60, lay=20)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 25, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.9, 0.75, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: a stiff, heavy fish whose tail slaps, then a moment of gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.5) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.23 + 0.16 * max(0.0, -curl(phase)) + 0.22 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -16), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -25, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 8 - 22 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Swollen with water: a ball that cannot do more than fan its fins, wobbling. Its lowest point is at the height the belly had.
    puffed = animkit.Clip(2.4, 72)
    puffed.track("balloon", "scale", lambda phase: [(1 + 0.010 * animkit.sine(phase)) / HIDDEN] * 3)
    puffed.track("root", "position", lambda phase: (0, PUFFED_LIFT + 0.05 * animkit.sine(phase, 1, 60), 0))
    puffed.rotate("body", lambda phase: (1.5 * animkit.sine(phase, 1, 40), 1.0 * animkit.sine(phase, 2, 20), 2.5 * animkit.sine(phase)))
    fan(puffed, 8, -12, 22, 11)
    # Out to the skin of the ball.
    for side, sign in (("right", -1), ("left", 1)):
        puffed.hold(f"pectoral_{side}", "position", (sign * PUFFED_PECTORAL[0], *PUFFED_PECTORAL[1:]))
    scull(puffed, 8, 24, 10, 60)
    puffed.rotate("rear", lambda phase: (0, 2.0 * animkit.sine(phase, 2), 0))
    puffed.rotate("tail", lambda phase: (0, 5.0 * animkit.sine(phase, 2, 30), 0))
    puffed.rotate("caudal_fin", lambda phase: (0, 11.0 * animkit.sine(phase, 2, 70), 0))
    puffed.hold("jaw", "rotation", (3, 0, 0))
    clips["puffed"] = puffed
    return clips


PUFFED_LIFT = 1.60
PUFFED_PECTORAL = (0.60, 0.30, 0.0)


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
