"""Yellow boxfish (Ostracion cubicum), adult and young: model, textures and animations.

    python tools/species/yellow_boxfish.py            writes the asset files, with a second texture for the young
    python tools/species/yellow_boxfish.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the lips to the edge of
the tail fin. Lengths below are `d`, units behind the lips; heights are `y`, the belly at 0.2. Outline and fins are
measured on photographs of living adults from the side (depth 32 % of the total length, tail stalk 9 %, tail fin 21 %),
the cross-section on photographs from the front and from above: a box, broadest at the belly, narrower at the brow.

The shell of plates from the head to the fins of back and belly is rigid, so all of it is one mesh on `body`. The bone
`rear` carries the two fins that stand on the shell and no skin, and is never turned. Only the tail stalk, which
sticks out of the opening behind, can bend.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellow_boxfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.75 mm of fish
EYE_DENSITY = 90
LENGTH = 3.52


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# The shell: upper and lower edge, half breadth at the upper and at the lower ridge.
SHELL = Profile(("top", "bot", "up", "low"), [
    (0.62, 1.308, 0.300, 0.370, 0.460),
    (0.90, 1.330, 0.238, 0.390, 0.515),
    (1.25, 1.332, 0.200, 0.395, 0.535),
    (1.62, 1.283, 0.220, 0.380, 0.515),
    (1.95, 1.190, 0.325, 0.335, 0.435),
    (2.20, 1.098, 0.480, 0.268, 0.315),
    (2.40, 1.022, 0.660, 0.165, 0.180),
])
# The tail stalk: an upright oval.
STALK = Profile(("top", "bot", "width"), [
    (2.46, 1.016, 0.690, 0.122),
    (2.80, 0.988, 0.722, 0.068),
])
JOINTS = (2.46, 2.80)       # shell | tail | caudal fin
AXIS = 0.854                # height of the middle of the tail
RINGS = (1.62, 1.95, 2.20, 2.40)
# Half cross-sections, eight points from the middle of the back to the middle of the belly. On the shell: share of the
# half breadth at the ridge the point belongs to, and of the height from the back down. The flank between is a little hollow.
ACROSS = ((0.0, 0.0), (0.56, 0.0), (0.88, 0.0), (1.01, 0.0), (0.46, 0.51), (0.0, 1.0), (0.0, 0.70), (0.0, 0.0))
DOWN = (0.0, 0.024, 0.090, 0.240, 0.610, 0.870, 0.972, 1.0)
OVAL = ((0.0, 0.0), (0.55, 0.085), (0.90, 0.270), (1.0, 0.440), (1.0, 0.590), (0.90, 0.740), (0.55, 0.915), (0.0, 1.0))
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. On rings 0 to 2 the snout has a crease (3) over a thick lip (4)
# and the lip's lower edge (5).
HEAD = [
    [(0.150, 0.000, 0.832), (0.125, 0.000, 0.802), (0.105, 0.000, 0.774), (0.085, 0.000, 0.742), (0.000, 0.000, 0.694),
     (0.022, 0.000, 0.624), (0.070, 0.000, 0.630), (0.110, 0.000, 0.632)],
    [(0.182, 0.000, 0.866), (0.170, 0.078, 0.844), (0.150, 0.118, 0.796), (0.122, 0.112, 0.742), (0.046, 0.106, 0.694),
     (0.062, 0.100, 0.626), (0.100, 0.055, 0.630), (0.130, 0.000, 0.632)],
    [(0.250, 0.000, 0.938), (0.242, 0.122, 0.914), (0.226, 0.192, 0.842), (0.205, 0.186, 0.750), (0.138, 0.142, 0.694),
     (0.146, 0.132, 0.638), (0.170, 0.070, 0.638), (0.190, 0.000, 0.638)],
    # behind the corner of the mouth: the last points are the throat
    [(0.330, 0.000, 1.054), (0.330, 0.175, 1.026), (0.335, 0.275, 0.950), (0.320, 0.308, 0.830), (0.285, 0.270, 0.650),
     (0.250, 0.208, 0.518), (0.235, 0.125, 0.455), (0.230, 0.000, 0.440)],
    # the steep forehead up to the brow
    [(0.420, 0.000, 1.216), (0.422, 0.225, 1.192), (0.432, 0.325, 1.110), (0.425, 0.378, 0.955), (0.415, 0.390, 0.670),
     (0.400, 0.382, 0.450), (0.390, 0.250, 0.378), (0.385, 0.000, 0.362)],
]


def top(d):
    return SHELL("top", d)


def bot(d):
    return SHELL("bot", d)


def section(d):
    """Half ring of the shell."""
    up, low = SHELL("up", d), SHELL("low", d)
    return np.array([(up * a + low * b, top(d) + (bot(d) - top(d)) * down, z(d)) for (a, b), down in zip(ACROSS, DOWN)])


def oval(d):
    """Half ring of the tail stalk."""
    high, low = STALK("top", d), STALK("bot", d)
    return np.array([(STALK("width", d) * a, high + (low - high) * down, z(d)) for a, down in OVAL])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = oval(JOINTS[1]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.02, 0.04, 0.07, 0.09, 0.09, 0.07, 0.04, 0.02)
    return [*head, section(0.62), section(0.90), section(1.25), *(section(d) for d in RINGS), oval(2.46), oval(2.80), end]


MOUTH_RINGS, FIRST_TAIL, FIRST_CAUDAL = 3, 12, 13
EYE = dict(d=0.560, y=0.965, radius=0.118)
EYE_RIM = 1.25  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "caudal": (300, 2), "pectoral": (380, 2), "dorsal": (440, 2), "anal": (440, 60), "eye": (300, 100),
          "jaw": (340, 100), "mouth": (380, 100), "gills": (392, 100)}
PATCH = 6           # side of the plain patches for the inside of the mouth


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_BASE, ANAL_BASE = (1.960, 2.230), (2.100, 2.350)


def fins():
    """The fins in their own planes, with as many rays as the fish has. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(2.040, 1.500), (2.150, 1.560), (2.300, 1.530), (2.425, 1.420), (2.470, 1.270), (2.430, 1.130)], 9)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 9), tips)]
    tips = along_contour([(2.130, 0.120), (2.230, 0.065), (2.390, 0.085), (2.530, 0.190), (2.600, 0.350), (2.570, 0.520)], 9)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 9), tips)]
    # Tail fin: a broad fan with a rounded edge, on ten rays.
    half = [(LENGTH, 0.0), (LENGTH - 0.012, 0.13), (LENGTH - 0.050, 0.26), (LENGTH - 0.125, 0.37), (LENGTH - 0.240, 0.445)]
    tips = along_contour([(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half], 10)
    caudal = [((2.790, AXIS + 0.140 * s), tuple(t)) for s, t in zip(np.linspace(-1, 1, 10), tips)]
    # The pectoral in a plane of its own, p away from its base and q up; first ray on top, which is the longest.
    share = np.linspace(0, 1, 11)
    turn = np.radians(np.interp(share, [0, 1], [46, -62]))
    reach = np.interp(share, [0.0, 0.12, 0.35, 0.60, 0.82, 1.0], [0.44, 0.49, 0.48, 0.44, 0.38, 0.29])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.125, -0.125, 11), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], embed=0.07),
        "anal": Fin(anal[::-1], [0, 3, 6, 8], embed=0.07),
        "caudal": Fin(caudal, [0, 2, 4, 5, 7, 9], embed=0.05),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 10], embed=0.05),
    }


PECTORAL_PIVOT = np.array([0.462, 0.560, z(0.840)])
PECTORAL_P, PECTORAL_Q = (0.66, 0.04, 0.75), (-0.05, 1.0, -0.010)

# The lower jaw: a small trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# tongue, which shuts out the light between the lips, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.110, 0.000, 0.640), (0.030, 0.000, 0.628), (0.016, 0.000, 0.570), (0.060, 0.000, 0.522), (0.090, 0.000, 0.500), (0.130, 0.000, 0.478)],
    [(0.140, 0.000, 0.642), (0.064, 0.096, 0.630), (0.054, 0.104, 0.572), (0.092, 0.108, 0.524), (0.120, 0.104, 0.498), (0.160, 0.000, 0.462)],
    # wraps the throat from outside by a hair, so that no gap shows between them
    [(0.260, 0.000, 0.640), (0.225, 0.190, 0.652), (0.228, 0.200, 0.594), (0.236, 0.200, 0.532), (0.236, 0.140, 0.460), (0.232, 0.000, 0.430)],
]
JAW_PIVOT = np.array([0.0, 0.600, z(0.230)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def widen_forehead(loft):
    """The forehead rises so steeply that along Z alone it would get half the texels it needs: there the texture advances
    by the way up the slope."""
    for i in range(5, 0, -1):
        for k, share in enumerate((1.0, 1.0, 1.0, 0.5)):
            _, dy, dz = np.abs(loft.rings[i][k] - loft.rings[i - 1][k])
            extra = share * (np.hypot(dy, dz) - dz) * loft.density
            for front in loft.flat[:i]:
                front[k][0] -= extra


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.76, 0))
    body = model.bone("body", "root", (0, 0.76, z(1.40)))
    model.bone("rear", "body", (0, 0.80, z(2.10)))      # rigid shell: only the two fins hang here
    tail = model.bone("tail", "rear", (0, AXIS, z(JOINTS[0])))
    caudal = model.bone("caudal_fin", "tail", (0, AXIS, z(JOINTS[1])))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, float(top(2.00)), z(2.00)))
    model.bone("anal_fin", "rear", (0, float(bot(2.14)), z(2.14)))
    model.bone("pectoral_left", "body", PECTORAL_PIVOT * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_PIVOT)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    widen_forehead(loft)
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

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.55 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.90, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.25 if i == 0 else 0.1))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: an eight-sided dome under the brow, bulging sideways and a little forward.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 3), (5, 3), (5, 4), (4, 4))])
    normal = unit((normal if normal[0] > 0 else -normal) * (1, 0.7, 1))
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.018) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.80, a, 0.040) for a in angles]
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

    model.add_far(loft, corner, {"body": (0, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.10, a, 0.036)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.018)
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
        return round(float(np.hypot(a[0] + b[0], a[1] + b[1] - 2 * 0.76)), 6)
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

LIP_COLOUR, LIP_SHADE = (192, 170, 192), (130, 108, 132)
MOUTH = (96, 54, 62)
FIN, FIN_FOOT, RAY = (128, 144, 224), (214, 184, 76), (178, 192, 246)
YOUNG_LIP, YOUNG_LIP_SHADE = (255, 206, 62), (214, 146, 26)
YOUNG_FIN, YOUNG_FOOT, YOUNG_RAY = (255, 220, 92), (255, 208, 44), (244, 180, 40)


def plates(mask, x, y, d, spacing, seed):
    """Middles of the plates of the shell: evenly strewn points on the skin, `spacing(d, y)` apart, on the right half
    of the fish. A point near the plane of symmetry moves onto it, as its mirror image would run into it."""
    points = np.stack([x[mask], y[mask], d[mask]], axis=1)
    middle = points[points[:, 0] < 0.012]
    points = points[::5]        # enough of them, and quicker
    gaps = np.broadcast_to(spacing(points[:, 2], points[:, 1]), len(points))
    chosen, widths = np.empty((0, 3)), np.empty(0)
    for i in np.random.default_rng(seed).permutation(len(points)):
        if not len(chosen) or (np.linalg.norm(chosen - points[i], axis=1) > (widths + gaps[i]) / 2).all():
            chosen, widths = np.vstack([chosen, points[i]]), np.append(widths, gaps[i])
    for turn in range(9):       # evens them out
        away = np.linalg.norm(points[:, None] - chosen[None], axis=2) / widths
        nearest = away.argmin(axis=1)
        for j in range(len(chosen)):
            if (nearest == j).any():
                centre = points[nearest == j].mean(axis=0)
                if centre[0] < 0.31 * widths[j]:
                    chosen[j] = middle[np.linalg.norm(middle[:, 1:] - centre[1:], axis=1).argmin()]
                else:
                    chosen[j] = points[np.linalg.norm(points - centre, axis=1).argmin()]
        widths = np.asarray(np.broadcast_to(spacing(chosen[:, 2], chosen[:, 1]), len(chosen)), float).copy()
    return chosen, widths


def nearest_plates(mask, x, y, d, seeds):
    """For every texel the distance to the middle of its plate, how far the seam to the next one is, and which plate it is."""
    chosen, widths = seeds
    points = np.stack([x[mask], y[mask], d[mask]], axis=1)
    away = np.linalg.norm(points[:, None] - chosen[None], axis=2)
    order = np.argsort(away, axis=1)
    first, second = np.take_along_axis(away, order[:, :1], 1)[:, 0], np.take_along_axis(away, order[:, 1:2], 1)[:, 0]
    result = np.full(mask.shape, 9.0), np.full(mask.shape, 9.0), np.zeros(mask.shape, int)
    result[0][mask], result[1][mask], result[2][mask] = first, (second - first) / 2, order[:, 0]
    return result


def shown(mask, ring, k):
    """The part of the skin that is seen: without the palate, which lies on the same picture."""
    return mask & ~((ring < MOUTH_RINGS) & (k > LIP))


def paint_lip(colour, k, ring, light, dark):
    """The thick upper lip under a crease."""
    snout, fade = ring < MOUTH_RINGS, step(MOUTH_RINGS - 0.35, MOUTH_RINGS - 0.95, ring)
    roll = ramp(k, [2.95, 3.25, 3.7, 4.6, 5.0], [dark, light, light, light, dark])
    return mix(colour, roll, 0.95 * snout * fade * step(2.85, 3.05, k))


def gill(d, y):
    """Distance from the gill opening, a short slanting slit just before the pectoral fin."""
    return paintkit.polyline_distance(d, y, [(0.745, 0.680), (0.770, 0.580), (0.755, 0.480)])[0]


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    cloud = 0.6 * noise(xs * 3, ys * 3, 1) + 0.4 * noise(xs * 7, ys * 7, 2) - 0.5
    # Mustard back, olive flank, bluish grey below; the face is violet grey.
    height = (y - np.interp(d, SHELL.at, SHELL.columns["bot"])) / np.interp(d, SHELL.at, SHELL.columns["top"] - SHELL.columns["bot"])
    colour = ramp(np.clip(height + 0.16 * cloud, 0, 1), [0.0, 0.10, 0.28, 0.46, 0.66, 0.86, 1.0],
                  [(186, 188, 208), (168, 174, 206), (164, 168, 182), (184, 172, 118), (218, 186, 84), (196, 162, 68), (164, 134, 58)])
    face = step(0.86, 0.60, d + 0.10 * cloud) * step(1.12, 0.98, y)
    colour = mix(colour, ramp(y, [0.35, 0.60, 0.95], [(188, 178, 206), (172, 156, 190), (170, 148, 156)]), 0.90 * face)
    colour = mix(colour, (172, 138, 72), 0.75 * step(0.62, 0.40, d) * step(0.98, 1.10, y))

    skin = shown(mask, ring, k) & (d < 2.46)

    def spacing(d_, y_):
        along = np.interp(d_, [0.15, 0.50, 0.95, 1.80, 2.40], [0.115, 0.150, 0.195, 0.190, 0.130])
        return np.where((d_ < 0.85) & (y_ < 0.95), np.minimum(along, 0.128), along)
    away, seam, _ = nearest_plates(skin, x, y, d, plates(skin, x, y, d, spacing, 5))
    # The plates themselves: barely visible seams on the shell, yellow ones on the cheek of a grown fish.
    shell = step(2.44, 2.34, d)
    colour = colour * (1 - 0.10 * step(0.016, 0.004, seam) * shell * (1 - face))[..., None]
    colour = mix(colour, colour * 1.07, 0.8 * step(0.09, 0.03, away) * shell * (1 - face))
    cheek = step(0.26, 0.36, d) * step(0.88, 0.80, d) * step(1.02, 0.92, y) * step(0.36, 0.44, y)
    colour = mix(colour, (232, 194, 66), 0.92 * cheek * step(0.0155, 0.0085, seam))

    # In the middle of every plate a pale spot with a dark edge.
    size = np.interp(d, [0.2, 0.55, 1.0, 2.0, 2.4], [0.72, 0.80, 1.0, 1.0, 0.72])
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    spots = step(1.45, 1.70, around) * shell * np.maximum(1 - 1.2 * cheek, 0) * step(0.02, 0.10, height) * step(0.38, 0.46, d)
    colour = mix(colour, (88, 74, 92), 0.75 * step(0.23, 0.27, d) * step(0.46, 0.38, d) * step(0.70, 0.80, y) * step(0.030, 0.020, away))     # plain dots on the snout
    ringed = np.where(height > 0.45, 0.88, 0.70)
    colour = mix(colour, (62, 56, 78), ringed * spots * step(0.049, 0.040, away / size))
    colour = mix(colour, (188, 220, 250), 0.98 * spots * step(0.031, 0.021, away / size))

    # Form: softly rounded ridges, the hollow of the flank, shade under the brow and behind the cheek.
    colour *= (1 + 0.05 * step(0.35, 0.0, np.abs(k - 2)) * (d > 0.4) + 0.05 * step(0.35, 0.0, np.abs(k - 5)) * (d > 0.4))[..., None]
    colour = mix(colour, (112, 88, 82), 0.40 * step(1.65, 1.20, around) * (ring > 3))
    slit = gill(d, y)
    colour = mix(colour, (198, 180, 190), 0.45 * step(0.085, 0.045, slit))
    colour = mix(colour, (74, 58, 78), 0.75 * step(0.019, 0.008, slit))

    # The naked stalk is the yellowest part, darker where it leaves the shell and bluish at the fin.
    stalk = ramp(d, [2.40, 2.47, 2.55, 2.72, 2.84], [(150, 118, 48), (196, 158, 48), (238, 198, 58), (232, 196, 74), (170, 160, 146)])
    stalk = stalk * (0.94 + 0.10 * noise(xs * 9, ys * 9, 3))[..., None]
    colour = np.where((d > 2.455)[..., None], stalk, colour)

    colour = paint_lip(colour, k, ring, LIP_COLOUR, LIP_SHADE)
    nostril = np.hypot(d - 0.375, y - 0.905) + 9 * (ring < 2.5)
    return mix(colour, (84, 66, 84), 0.8 * step(0.026, 0.014, nostril))


def paint_young_skin(mask, attrs):
    """Bright lemon yellow with round black spots as large as the pupil, one in the middle of each of the larger plates."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    cloud = 0.6 * noise(xs * 3, ys * 3, 1) + 0.4 * noise(xs * 7, ys * 7, 2) - 0.5
    height = (y - np.interp(d, SHELL.at, SHELL.columns["bot"])) / np.interp(d, SHELL.at, SHELL.columns["top"] - SHELL.columns["bot"])
    colour = ramp(np.clip(height + 0.12 * cloud, 0, 1), [0.0, 0.25, 0.60, 0.85, 1.0],
                  [(255, 232, 116), (255, 218, 76), (255, 209, 52), (255, 215, 36), (252, 212, 30)])
    skin = shown(mask, ring, k)
    # plates of the shell, seen only as a breath of orange along their seams
    _, seam, _ = nearest_plates(skin, x, y, d, plates(skin, x, y, d, lambda d_, y_: 0.0 * d_ + 0.150, 5))
    colour = mix(colour, (244, 190, 20), 0.30 * step(0.016, 0.004, seam) * step(2.44, 2.34, d))
    spacing = lambda d_, y_: np.interp(d_, [0.15, 0.45, 0.80, 1.90, 2.40, 2.80], [0.180, 0.225, 0.285, 0.285, 0.240, 0.215])
    seeds = plates(skin, x, y, d, spacing, 11)
    # none under the eye or the gill opening
    chosen, widths = seeds
    keep = (np.hypot(chosen[:, 2] - EYE["d"], chosen[:, 1] - EYE["y"]) > 0.20) & (gill(chosen[:, 2], chosen[:, 1]) > 0.055) & (chosen[:, 2] > 0.20)
    away, _, _ = nearest_plates(skin, x, y, d, (chosen[keep], widths[keep]))
    size = np.interp(d, [0.2, 0.5, 0.9, 2.2, 2.6], [0.032, 0.043, 0.056, 0.056, 0.036])
    colour = mix(colour, (255, 246, 150), 0.45 * step(1.55, 1.10, away / size))
    colour = mix(colour, (30, 28, 34), 0.96 * step(1.13, 0.90, away / size))

    colour *= (1 + 0.03 * step(0.35, 0.0, np.abs(k - 2)) * (d > 0.4))[..., None]
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (232, 164, 20), 0.35 * step(1.60, 1.20, around) * (ring > 3))
    slit = gill(d, y)
    colour = mix(colour, (188, 124, 20), 0.80 * step(0.022, 0.011, slit))
    colour = paint_lip(colour, k, ring, YOUNG_LIP, YOUNG_LIP_SHADE)
    nostril = np.hypot(d - 0.375, y - 0.905) + 9 * (ring < 2.5)
    return mix(colour, (190, 124, 24), 0.7 * step(0.024, 0.012, nostril))


def paint_jaw(attrs, young=False):
    """A thick lip with a crease under it, and the chin."""
    k, ring = attrs[..., 3], attrs[..., 4]
    light, dark = (YOUNG_LIP, YOUNG_LIP_SHADE) if young else (LIP_COLOUR, LIP_SHADE)
    chin = [(240, 186, 40), (255, 222, 74), (255, 230, 104)] if young else [(156, 138, 166), (176, 162, 194), (186, 176, 206)]
    colour = np.where((k < 3.0)[..., None], ramp(k, [1.0, 1.35, 2.0, 2.6, 3.0], [dark, light, light, light, dark]), ramp(k, [3.0, 3.5, 5.0], chin))
    return mix(colour, chin[1], step(1.05, 1.35, ring))


def paint_eye(attrs, young=False):
    """A dark pupil, a little longer than high, in a ring of gold: brownish in the adult, orange in the young."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    golds = [(255, 216, 92), (252, 178, 40), (226, 140, 24), (255, 214, 60)] if young else [(244, 212, 120), (206, 162, 82), (120, 96, 84), (162, 138, 104)]
    colour = ramp(radius, [0.56, 0.72, 0.94, 1.08], golds)
    colour = np.where((np.hypot(a / 0.60, b / 0.50) < 1)[..., None], (18, 20, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.11)[..., None], (226, 236, 246), colour)
    return colour, radius <= 1.20


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(m, p, q, fin, name, young=False):
    """Bluish fins on a mustard foot, those of the young yellow: branched rays, the membrane notched between them."""
    base, foot, ray_colour = (YOUNG_FIN, YOUNG_FOOT, YOUNG_RAY) if young else (FIN, FIN_FOOT, RAY)
    colour = np.broadcast_to(np.array(base, float), p.shape + (3,)) * (0.95 + 0.10 * noise(m.position * 12, m.along * 4, 80))[..., None]
    if not young:
        colour = colour * (1 - 0.20 * step(0.80, 1.0, m.along))[..., None]
    ray = (m.ray < 0.0125) & m.inside
    branch = (np.abs(m.across - 0.5) * m.gap < 0.0075) & (m.along > 0.60) & m.inside
    colour = mix(colour, ray_colour, np.maximum(0.75 * ray, 0.50 * branch))
    reach = {"dorsal": 0.42, "anal": 0.42, "caudal": 0.22, "pectoral": 0.50}[name]
    colour = mix(colour, foot, 0.90 * step(reach, 0.04, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across) ** 0.8) & within(p, q, fin)


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = (paint_young_skin if young else paint_skin)(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs, young)[mask]
    alpha |= mask
    for name, plain in (("mouth", (190, 110, 52) if young else MOUTH), ("gills", YOUNG_LIP_SHADE if young else LIP_SHADE)):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The large faces seen from afar cut the corners of the snout on the texture, so there the skin reaches further out.
    snout = slice(0, 175), slice(0, 90)
    room = 12
    wide, there = paintkit.bleed(np.pad(colour[snout], ((room, room), (room, room), (0, 0))), np.pad(alpha[snout], room), room)
    colour[snout], alpha[snout] = wide[room:-room, room:-room], there[room:-room, room:-room]
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, young)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(paintkit.FinMap(p, q, fin.rays), p, q, fin, name, young)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The shell cannot bend. Boxfish row with the fins of back and belly, which beat to the same side, and with the
# pectorals; the tail fin steers, and drives only in flight.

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

    # Hovering: slow fanning, the tail fin hangs nearly still, the mouth breathes.
    idle = animkit.Clip(3.0, 60)
    fan(idle, 4, 0, 14, 8)
    scull(idle, 4, 13, 6, 60)
    idle.rotate("jaw", lambda phase: (1.0 + 3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    animkit.yaw_wave(idle, [("tail", 1.5, 0), ("caudal_fin", 4.0, 50)])
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase), 0))
    clips["idle"] = idle

    # Cruising: two and a half beats of the fins a second, the tail is a rudder. The hull only trembles.
    swim = animkit.Clip(1.6, 48)
    fan(swim, 4, 4, 22, 12)
    scull(swim, 4, 26, 12, 60)
    swim.rotate("body", lambda phase: (0, -0.7 * animkit.sine(phase, 4, 60), 1.0 * animkit.sine(phase, 1)))
    swim.rotate("tail", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 30) + 2.0 * animkit.sine(phase, 4, 90), 0))
    swim.rotate("caudal_fin", lambda phase: (0, 5.0 * animkit.sine(phase, 1, 70) + 4.0 * animkit.sine(phase, 4, 140), 0))
    clips["swim"] = swim

    # Fleeing: the tail beats six times a second behind the stiff hull, the pectorals laid against it.
    dart = animkit.Clip(0.1667, 12)
    dart.rotate("body", lambda phase: (0, -2.5 * animkit.sine(phase), 0))
    animkit.yaw_wave(dart, [("tail", 19.0, 45), ("caudal_fin", 20.0, 110)])
    scull(dart, 1, 12, 7, 60, lay=14)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.85, 0.75, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: a hard box that rocks while the tail slaps, then a moment of gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.5) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_LIFT + 0.08 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 6), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -40, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 - 22 * max(0.0, curl(phase)), 0))
    scull(flop, 4, 10, 4)
    clips["flop"] = flop
    return clips


FLOP_LIFT = -0.76 + 0.53    # from the pivot of `root` to the broadest part of the flank it lies on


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
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
