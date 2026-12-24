"""Silver-cheeked toadfish (Lagocephalus sceleratus): model, texture and animations.

    python tools/species/silver_cheeked_toadfish.py            writes the three asset files
    python tools/species/silver_cheeked_toadfish.py --layout   writes a texture that shows the layout instead

A fish of 40 cm total length at real size: 16 units to the block, so 6.4 units from the lips to the tips of the tail fin.
Lengths below are `d`, units behind the lips; heights are `y`, the belly at 0.2. The outline and the fins are measured on
photographs of living fish from the side (depth 15.5 % of the total length, eye at 18 %, gill slit at 30 %, dorsal fin
from 62 %, tail stalk 3 %), the breadth on photographs from the front and from above.

The swollen form works as in tiger_pufferfish.py: its trunk hangs on the bone `balloon`, modelled at a fifth of its size
and so hidden inside the calm body, and only the animation `puffed` scales it up. This species does not become a ball
but a pear, thickest in front of the tail stalk.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "silver_cheeked_toadfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 72        # texels per unit: a texel is about 0.9 mm of fish
EYE_DENSITY = 96
BALL_DENSITY = 44   # stretched skin
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

TRUNK = Profile(("top", "bot", "width"), [
    # as far as the cheek only for the painter: there HEAD holds the shape
    (0.00, 0.700, 0.420, 0.050),
    (0.20, 0.800, 0.300, 0.200),
    (0.50, 0.925, 0.250, 0.340),
    (0.90, 1.050, 0.225, 0.430),
    (1.42, 1.140, 0.205, 0.470),
    (2.00, 1.180, 0.200, 0.500),
    (2.80, 1.190, 0.215, 0.490),
    (3.30, 1.165, 0.270, 0.430),
    (3.75, 1.115, 0.350, 0.355),
    (4.35, 1.020, 0.490, 0.240),
    (4.90, 0.940, 0.605, 0.145),
    (5.30, 0.895, 0.665, 0.090),
    (5.65, 0.880, 0.685, 0.062),
])
JOINTS = (3.75, 4.90, 5.65)     # body | rear | tail | caudal fin
AXIS = 0.782                    # height of the middle of the tail
RINGS = (2.00, 2.80, 3.75, 4.35, 4.90, 5.30, 5.65)
# Half cross-sections, eight points from the middle of the back to the middle of the belly: share of the
# half width, and of the height from the back down. The fish is broadest low down, at the fold (5) between flank and belly.
# So the silver flank leans a little upwards, as on the real fish, and catches light from above instead of looking grey.
ACROSS = (0.0, 0.38, 0.67, 0.84, 0.94, 1.0, 0.70, 0.0)
DOWN = (0.0, 0.030, 0.150, 0.340, 0.570, 0.850, 0.965, 1.0)
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. On rings 0 to 2 the snout has a crease (3) over the lip (4)
# and the lip's lower edge (5).
HEAD = [
    [(0.190, 0.000, 0.790), (0.150, 0.000, 0.770), (0.105, 0.000, 0.740), (0.060, 0.000, 0.700), (0.000, 0.000, 0.655),
     (0.018, 0.000, 0.606), (0.070, 0.000, 0.606), (0.130, 0.000, 0.606)],
    [(0.215, 0.000, 0.802), (0.200, 0.105, 0.788), (0.165, 0.170, 0.750), (0.115, 0.165, 0.698), (0.028, 0.108, 0.650),
     (0.040, 0.102, 0.602), (0.090, 0.050, 0.604), (0.140, 0.000, 0.604)],
    [(0.340, 0.000, 0.878), (0.330, 0.170, 0.860), (0.300, 0.265, 0.795), (0.245, 0.270, 0.695), (0.130, 0.180, 0.632),
     (0.138, 0.170, 0.586), (0.180, 0.090, 0.586), (0.220, 0.000, 0.586)],
    # behind the corner of the small mouth: the last points are the throat
    [(0.520, 0.000, 0.940), (0.515, 0.195, 0.920), (0.485, 0.310, 0.840), (0.425, 0.338, 0.700), (0.365, 0.354, 0.560),
     (0.315, 0.360, 0.400), (0.275, 0.250, 0.292), (0.255, 0.000, 0.272)],
    [(0.900, 0.000, 1.055), (0.900, 0.235, 1.030), (0.880, 0.360, 0.925), (0.840, 0.400, 0.745), (0.780, 0.430, 0.550),
     (0.710, 0.448, 0.345), (0.640, 0.305, 0.252), (0.620, 0.000, 0.235)],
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
    cheek = section(1.420)
    cheek[:, 2] += (0.0, 0.0, 0.0, -0.01, -0.03, -0.06, -0.09, -0.10)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.03, 0.05, 0.08, 0.10, 0.10, 0.08, 0.05, 0.03)
    return [*head, cheek, *(section(d) for d in RINGS), end]


MOUTH_RINGS, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 8, 10, 12
EYE = dict(d=1.150, y=0.770, radius=0.160)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The pear the fish swells into, in the place and size it then has. Rings: `d` on top, at the side and below, the
# place `d` on the calm fish whose skin is stretched here, height of the middle, half width, top and bottom. The first and
# last ring lie inside the calm head and tail, which stick out of it.
BALL = [
    (1.300, 1.120, 0.900, 1.20, 0.680, 0.380, 1.080, 0.280),
    (1.750, 1.600, 1.350, 1.65, 0.580, 0.620, 1.205, -0.020),
    (2.350, 2.280, 2.150, 2.30, 0.440, 0.820, 1.250, -0.420),
    (3.000, 3.000, 3.020, 3.00, 0.370, 0.900, 1.250, -0.610),
    (3.550, 3.620, 3.720, 3.60, 0.480, 0.690, 1.175, -0.290),
    (3.950, 4.080, 4.160, 4.05, 0.730, 0.250, 1.040, 0.460),
]
BALL_SECTORS = 6    # of a half ring
HIDDEN = 0.2        # size of the pear at rest
BALL_MIDDLE = np.array([0.0, 0.40, z(2.80)])
BALL_PIVOT = np.array([0.0, 0.70, z(2.60)])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "ball": (2, 126), "caudal": (178, 130), "dorsal": (256, 130), "anal": (312, 130), "pectoral": (368, 130),
          "jaw": (256, 186), "eye": (440, 130), "mouth": (490, 130), "gills": (490, 140), "teeth": (490, 150), "corner": (490, 160)}
PATCH = 6           # side of the plain patches for the inside of the mouth


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_BASE, ANAL_BASE = (3.960, 4.310), (4.060, 4.390)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal and anal fin are sickles: a long tip in front, the hind edge hollow.
    tips = along_contour([(4.330, 1.570), (4.470, 1.680), (4.545, 1.690), (4.455, 1.480), (4.395, 1.300), (4.420, 1.130)], 13)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 13), tips)]
    tips = along_contour([(4.420, 0.000), (4.540, -0.095), (4.615, -0.105), (4.530, 0.090), (4.480, 0.250), (4.500, 0.420)], 12)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 12), tips)]
    # Tail fin: a wide crescent.
    half = along_contour([(6.090, 0.0), (6.115, 0.15), (6.185, 0.34), (6.285, 0.53), (LENGTH, 0.690)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.640, AXIS + 0.090 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]
    # The pectoral in a plane of its own, p away from its base and q up; first ray on top.
    share = np.linspace(0, 1, 17)
    turn = np.radians(np.interp(share, [0, 0.5, 1], [22, -12, -56]))
    reach = np.interp(share, [0.0, 0.10, 0.30, 0.60, 0.85, 1.0], [0.56, 0.60, 0.57, 0.50, 0.46, 0.38])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.200, -0.200, 17), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 12], embed=0.07),
        "anal": Fin(anal[::-1], [0, 6, 9, 11], embed=0.07),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12], embed=0.08),
        "pectoral": Fin(pectoral, [0, 4, 8, 12, 16], embed=0.06),
    }


PECTORAL_PIVOT = np.array([0.476, 0.510, z(2.020)])
PECTORAL_P, PECTORAL_Q = (0.50, -0.02, 0.866), (-0.10, 1.0, -0.115)

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.120, 0.000, 0.545), (0.045, 0.000, 0.588), (0.018, 0.000, 0.540), (0.040, 0.000, 0.480), (0.052, 0.000, 0.425), (0.085, 0.000, 0.368)],
    [(0.140, 0.000, 0.545), (0.066, 0.098, 0.588), (0.042, 0.115, 0.540), (0.066, 0.140, 0.475), (0.080, 0.145, 0.400), (0.120, 0.000, 0.340)],
    [(0.210, 0.000, 0.540), (0.145, 0.178, 0.582), (0.122, 0.198, 0.530), (0.150, 0.245, 0.430), (0.165, 0.215, 0.335), (0.185, 0.000, 0.298)],
    # wraps the throat from outside by a hair, so that no gap shows between them
    [(0.380, 0.000, 0.540), (0.372, 0.362, 0.565), (0.358, 0.362, 0.520), (0.322, 0.370, 0.402), (0.282, 0.260, 0.284), (0.262, 0.000, 0.263)],
]
JAW_PIVOT = np.array([0.0, 0.560, z(0.340)])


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
    model.bone("root", None, (0, 0.70, 0))
    body = model.bone("body", "root", (0, 0.70, z(2.30)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, top(4.13), z(4.13)))
    model.bone("anal_fin", "rear", (0, bot(4.22), z(4.22)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.25 if i == 0 else 0.10 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            # The skin at the corner of the mouth, which the open beak stretches, is pale also from outside.
            lining = "mouth" if i < 2 else "corner" if k == LIP else "gills"
            mesh.add(points, patch(lining), outward=(0, -1, -0.3), island=lining)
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
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.22 if i == 0 else 0.08))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The beak: a white plate behind each lip, divided in the middle.
    for mesh, high, low, d in ((body, 0.640, 0.545, 0.044), (jaw, 0.622, 0.525, 0.066)):
        for side in (1, -1):
            mesh.add([(0, high, z(d)), (0.112 * side, high, z(d + 0.045)), (0.112 * side, low, z(d + 0.045)), (0, low, z(d))], patch("teeth"), outward=(0, 0, -1), island="teeth")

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.78, a, 0.040) for a in angles]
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
    add_ball(far, (0, 1, 3, 4, 5), (0, 1, 3, 5, 6), mirrored=True)
    split_well([face for face in model.faces() if face.island in ("skin", "jaw")])
    for mesh in model.far.values():
        split_well([face for face in mesh.faces if face.island == "skin"])
    return model, parts


FAR_TOLERANCE = 0.0105


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Of the two ways to split it, take the
    one that bulges outwards, the same on both sides of the fish, unless foreign texels would show because that
    diagonal leaves the quad on the texture."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def bulge(a, b):
        return round(float(np.hypot(a[0] + b[0], a[1] + b[1] - 2 * 0.70)), 6)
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

INK = (22, 26, 26)
WHITE = (255, 255, 255)
SPOT, SADDLE = (30, 34, 28), (58, 64, 42)
LIP_COLOUR, LIP_SHADE = (236, 222, 214), (164, 150, 146)
MOUTH = (150, 84, 82)

# Back, from its middle down to the silver band.
BACK_STOPS = [0.0, 0.30, 0.65, 0.92, 1.0]
BACK_COLOURS = [(92, 99, 80), (104, 111, 88), (124, 130, 104), (150, 156, 126), (158, 164, 136)]
# The silver band from its upper to its lower edge. The flanks get half the light at most, so silver can only be nearly white, cool,
# and shine by the bluish shadow along its lower part.
SILVER_STOPS = [0.0, 0.10, 0.45, 0.58, 0.68, 0.84, 1.0]
SILVER_COLOURS = [(236, 246, 250), (255, 255, 255), (255, 255, 255), (242, 250, 255), (212, 229, 244), (210, 227, 243), (232, 242, 252)]
FOLD = 0.855        # height, as a share from the back down, of the bright fold of skin between flank and belly


def band_top(d):
    """Upper edge of the silver band, as a share of the height: it dips below the dark cheek."""
    return np.interp(d, [0.0, 0.30, 0.70, 0.95, 1.20, 1.42, 1.62, 1.90, 2.30, 3.00, 4.20, 5.65],
                     [0.62, 0.58, 0.63, 0.70, 0.745, 0.70, 0.56, 0.52, 0.51, 0.485, 0.47, 0.50])


# The dark saddles over the back: d, half length on top, how far down they reach as a share of the height, lean, strength.
SADDLES = [(0.98, 0.21, 0.30, -0.10, 0.95), (1.47, 0.12, 0.33, 0.06, 0.70), (2.52, 0.30, 0.42, 0.14, 0.95), (3.30, 0.13, 0.20, 0.0, 0.45), (4.14, 0.28, 0.33, 0.10, 0.85), (5.12, 0.13, 0.36, 0.0, 0.60)]
# Loose blotches of the same colour just above the band: d, h, half length, half height.
BLOTCHES = [(2.64, 0.440, 0.11, 0.075), (3.02, 0.435, 0.10, 0.055), (3.62, 0.400, 0.10, 0.060), (1.78, 0.420, 0.07, 0.050)]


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


def coat(d, h, a, b):
    """Skin with its marks, the same for the calm and the swollen fish. `h` is the height as a share from the back down,
    `a` and `b` are places on the texture in units."""
    cloud = 0.6 * noise(a * 2.6, b * 2.6, 1) + 0.4 * noise(a * 6, b * 6, 2) - 0.5
    ragged = 0.030 * (noise(a * 9, b * 3, 3) - 0.5) + 0.022 * (noise(a * 26, b * 5, 4) - 0.5)
    edge = band_top(d) + ragged
    back = ramp(np.clip(h / edge + 0.18 * cloud, 0, 1), BACK_STOPS, BACK_COLOURS)
    dark = np.zeros(np.shape(d))
    for at, long, deep, lean, strong in SADDLES:
        dark = np.maximum(dark, strong * step(1.32, 0.62, np.hypot((d - at - lean * h / deep) / long, h / deep) + 1.10 * cloud))
    for at, height, long, high in BLOTCHES:
        dark = np.maximum(dark, 0.75 * step(1.15, 0.80, np.hypot((d - at) / long, (h - height) / high) + 0.7 * cloud))
    back = mix(back, SADDLE, 0.80 * dark)
    # Small round spots, close together on top and larger, but fewer, further down.
    small = dots(a, b, 0.116, 40, 0.022, 0.90) * step(0.30, 0.22, h)
    large = dots(a + 0.3 * b, b - 0.2 * a, 0.168, 50, 0.032, 0.86) * step(0.20, 0.27, h) * step(0.97, 0.90, h / edge)
    back = mix(back, SPOT, 0.86 * np.maximum(small, large))
    shine = (h - edge) / (FOLD - edge)
    silver = ramp(shine + 0.10 * (noise(a * 5, b * 5, 5) - 0.5), SILVER_STOPS, SILVER_COLOURS)
    belly = np.broadcast_to(np.array((250, 252, 250), float), back.shape)
    colour = np.where((h < edge)[..., None], back, silver)
    return np.where((h > FOLD)[..., None], belly, mix(colour, WHITE, step(FOLD - 0.045, FOLD - 0.030, h)))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    colour = coat(d, h, xs, ys)
    snout = ring < MOUTH_RINGS

    # The silver blotch in front of and below the eye, on a darker cheek.
    flank = (ring > 2.5) & (x > 0.15)
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    cheek = step(1.0, 0.55, np.hypot((d - 1.10) / 0.62, (h - 0.50) / 0.30)) * (h < band_top(d) - 0.015)
    colour = mix(colour, (104, 112, 98), 0.60 * flank * cheek)
    blotch = np.hypot((d - 0.880 - 0.5 * (y - 0.680)) / 0.150, (y - 0.680) / 0.062) + 0.35 * (noise(xs * 9, ys * 9, 25) - 0.5)
    colour = mix(colour, (248, 253, 255), 0.97 * flank * step(1.10, 0.92, blotch))
    colour = mix(colour, (190, 202, 200), 0.35 * flank * step(1.36, 1.24, around))

    # The gill opening, black, just before the pectoral fin, and the black patch round the base of that fin.
    patch = np.hypot((d - 2.035 + 0.115 * (y - 0.51)) / 0.105, (y - 0.505) / 0.250)
    colour = mix(colour, (52, 60, 68), 0.95 * step(1.12, 0.95, patch) * (h < FOLD + 0.01))
    slit, _ = paintkit.polyline_distance(d, y, [(1.905, 0.735), (1.925, 0.640), (1.945, 0.500), (1.985, 0.330)])
    colour = mix(colour, (228, 238, 244), 0.80 * step(0.075, 0.050, slit) * step(1.96, 1.92, d + 0.115 * (y - 0.51)))
    colour = mix(colour, INK, 0.95 * step(0.040, 0.026, slit) * (h < FOLD + 0.01))

    # Lip under a soft crease, and the nostril.
    fade = step(MOUTH_RINGS - 0.45, MOUTH_RINGS - 0.95, ring)
    roll = ramp(k, [3.2, 3.6, 4.0, 4.6, 5.0], [LIP_SHADE, LIP_COLOUR, (246, 236, 230), LIP_COLOUR, LIP_SHADE])
    colour = mix(colour, roll, 0.92 * snout * fade * step(3.10, 3.35, k))
    nostril = np.hypot(d - 0.560, y - 0.800)
    colour = mix(colour, (150, 154, 130), 0.6 * flank * step(0.050, 0.036, nostril))
    colour = mix(colour, (44, 46, 40), 0.8 * flank * step(0.026, 0.014, nostril))
    # The tail stalk ends in the dusky root of the fin.
    return mix(colour, (120, 122, 96), 0.75 * step(5.60, 5.72, d + 0.08 * (noise(xs * 8, ys * 8, 7) - 0.5)))


def paint_ball(attrs):
    d, t = attrs[..., 0], attrs[..., 1]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / BALL_DENSITY
    # Swelling stretches the white belly most, the silver band less, the back hardly.
    h = np.interp(t, [0.0, 0.14, 0.28, 0.50, 1.0], [0.0, 0.20, 0.50, FOLD, 1.0])
    colour = coat(d, h, xs, ys)
    # The tiny prickles of the belly stand up now: white points with a grey foot.
    cell = 0.150
    row = np.floor(ys / cell)
    column = np.floor(xs / cell + 0.5 * (row % 2))
    shift = [0.30 * (paintkit.cell_random(column, row, 95 + i) - 0.5) for i in range(2)]
    a, b = xs / cell + 0.5 * (row % 2) - column - 0.5 + shift[0], ys / cell - row - 0.5 + shift[1]
    white = step(FOLD + 0.004, FOLD + 0.010, h)
    colour = mix(colour, (242, 243, 240), 0.8 * white)
    colour = mix(colour, (200, 204, 206), 0.7 * white * step(0.040, 0.024, np.hypot(a, b - 0.20) * cell))
    return mix(colour, WHITE, 0.95 * white * step(0.036, 0.022, np.hypot(a, b + 0.06) * cell))


def paint_jaw(attrs):
    """A pale lip, then the silver of the flank, which reaches round the chin, and the white throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    lip = ramp(k, [1.0, 1.35, 2.0, 2.6, 3.0], [LIP_SHADE, LIP_COLOUR, (246, 236, 230), LIP_COLOUR, LIP_SHADE])
    chin = ramp(k, [3.0, 3.35, 4.0, 4.4, 5.0], [(214, 220, 226), (240, 246, 250), (246, 250, 253), (252, 253, 253), (252, 253, 251)])
    colour = np.where((k < 3.0)[..., None], lip, chin)
    d = d + LENGTH / 2
    side = coat(d, np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1), xs, ys)     # behind the lip it is the skin of the cheek
    return mix(colour, side, step(1.70, 2.20, ring))


def paint_eye(attrs):
    """A large black pupil, a coppery iris and a bright silver ring round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.48, 0.56, 0.74, 0.82, 0.92], [(232, 208, 140), (196, 156, 96), (168, 136, 100), (244, 250, 248), (226, 236, 238)])
    colour = np.where((radius < 0.48)[..., None], np.array((12, 16, 24), float), colour)
    colour = mix(colour, (60, 64, 58), step(0.93, 1.00, radius))
    colour = mix(colour, (150, 158, 146), step(1.06, 1.14, radius))
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.085)[..., None], (236, 244, 246), colour)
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
    "dorsal": ([(76, 80, 64), (136, 138, 118), (182, 184, 164)], (88, 92, 78)),
    "caudal": ([(134, 134, 96), (170, 170, 128), (198, 204, 188)], (128, 130, 104)),
    "anal": ([(236, 240, 238), (228, 234, 232), (244, 248, 248)], (196, 204, 204)),
    "pectoral": ([(52, 58, 62), (190, 194, 174), (222, 226, 212)], (154, 158, 141)),
}


def paint_fin(m, p, q, fin, name):
    membrane, bone = FIN_COLOURS[name]
    colour = ramp(m.along, [0.0, 0.42, 1.0], membrane)
    colour = colour * (1 + 0.14 * (noise(m.position * 14, m.along * 4, 80) - 0.5))[..., None]
    ray = (m.ray < 0.011) & m.inside
    colour = mix(colour, bone, ray * np.interp(m.along, [0, 0.7, 1], [0.60, 0.55, 0.35]))
    if name == "caudal":    # both lobes are edged and tipped with white, the lower one more
        rim = np.minimum(m.position, 1 - m.position)
        colour = mix(colour, (238, 244, 246), 0.80 * step(0.10, 0.04, rim) * step(0.10, 0.35, m.along))
        colour = mix(colour, (232, 238, 238), 0.60 * step(0.90, 0.97, m.along))
        colour = mix(colour, (232, 240, 244), 0.35 * step(0.40, 0.15, m.position))
    if name == "dorsal":    # the leading edge is black
        colour = mix(colour, INK, 0.75 * step(0.20, 0.06, m.position))
    return colour, m.inside & (m.along <= 1 - 0.020 * np.sin(np.pi * m.across) ** 0.8) & within(p, q, fin)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("ball", lambda mask, a: paint_ball(a)), ("jaw", lambda mask, a: paint_jaw(a))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", (206, 164, 156)), ("teeth", (255, 253, 244)), ("corner", (226, 222, 220))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The large faces seen from afar cut the corners of the snout and of the ball on the texture, so there the skin reaches further out.
    for box in ((slice(0, 124), slice(0, 70)), (slice(124, 256), slice(0, 176))):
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
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase), 0))
    clips["idle"] = idle

    # Cruising: dorsal and anal fin row together, two and a half beats a second. The slender tail steers and takes a little of the beat.
    swim = animkit.Clip(2.0, 100)
    fan(swim, 5, 6, 15, 8)
    scull(swim, 5, 34, 15, 60)
    swim.rotate("body", lambda phase: (0.6 * animkit.sine(phase, 1, 40), -0.9 * animkit.sine(phase, 5, 60), 1.2 * animkit.sine(phase, 1)))
    swim.rotate("rear", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 10) + 1.6 * animkit.sine(phase, 5, 80), 0))
    swim.rotate("tail", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 40) + 3.0 * animkit.sine(phase, 5, 115), 0))
    swim.rotate("caudal_fin", lambda phase: (0, 4.0 * animkit.sine(phase, 1, 75) + 5.5 * animkit.sine(phase, 5, 160), 0))
    clips["swim"] = swim

    # Fleeing: now the tail beats too, six times a second, with fins and pectorals laid against the body.
    dart = animkit.Clip(0.1667, 12)
    dart.rotate("body", lambda phase: (0, -3.0 * animkit.sine(phase), 1.0 * animkit.sine(phase, 1, 60)))
    animkit.yaw_wave(dart, [("rear", 8.0, 25), ("tail", 15.0, 70), ("caudal_fin", 20.0, 125)])
    scull(dart, 1, 9, 5, 60, lay=20)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 25, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.9, 0.75, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: a stiff fish whose tail slaps, then a moment of gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.5) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.17 + 0.12 * max(0.0, -curl(phase)) + 0.17 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -16), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -25, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 8 - 22 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # The beak wide open, to bite.
    clips["gape"] = animkit.Clip(1.0, 2).hold("jaw", "rotation", (30, 0, 0))

    # Swollen with water: a pear that cannot do more than fan its fins, wobbling. Its lowest point is at the height the belly had.
    puffed = animkit.Clip(2.4, 72)
    puffed.track("balloon", "scale", lambda phase: [(1 + 0.010 * animkit.sine(phase)) / HIDDEN] * 3)
    puffed.track("root", "position", lambda phase: (0, PUFFED_LIFT + 0.04 * animkit.sine(phase, 1, 60), 0))
    puffed.rotate("body", lambda phase: (1.5 * animkit.sine(phase, 1, 40), 1.0 * animkit.sine(phase, 2, 20), 2.5 * animkit.sine(phase)))
    fan(puffed, 8, -12, 22, 11)
    # Out to the skin of the pear.
    for side, sign in (("right", -1), ("left", 1)):
        puffed.hold(f"pectoral_{side}", "position", (sign * PUFFED_PECTORAL[0], *PUFFED_PECTORAL[1:]))
    scull(puffed, 8, 24, 10, 60)
    puffed.rotate("rear", lambda phase: (0, 2.0 * animkit.sine(phase, 2), 0))
    puffed.rotate("tail", lambda phase: (0, 5.0 * animkit.sine(phase, 2, 30), 0))
    puffed.rotate("caudal_fin", lambda phase: (0, 11.0 * animkit.sine(phase, 2, 70), 0))
    puffed.hold("jaw", "rotation", (3, 0, 0))
    clips["puffed"] = puffed
    return clips


PUFFED_LIFT = 0.80
PUFFED_PECTORAL = (0.27, 0.03, 0.0)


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
