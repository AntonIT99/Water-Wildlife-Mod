"""Pineconefish (Monocentris japonica): model, texture and animations.

    python tools/species/pineconefish.py            writes the asset files
    python tools/species/pineconefish.py --layout   writes a texture that shows the layout instead

A fish of 13 cm total length at real size: 16 units to the block, so 2.08 units from the snout to the edge of the tail
fin. Lengths below are `d`, units behind the snout; heights are `y`, the belly at 0.2. Outline, head and fins are measured
on photographs of living fish from the side (depth 53 % of the total length, tail stalk 10 %, tail fin 17 %).

The plates are fused to an armour from the gills to the soft fins, so all of it is one mesh on `body`. The bone `rear`
carries the two soft fins that stand on the armour and no skin, and is never turned. Only the tail stalk can bend.
Sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "pineconefish"
WIDTH, HEIGHT = 256, 256
DENSITY = 100       # texels per unit: a texel is about 0.6 mm of fish
LENGTH = 2.08


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Behind the head: upper and lower edge and half breadth.
BODY = Profile(("top", "bot", "width"), [
    (0.38, 1.125, 0.246, 0.290),
    (0.62, 1.240, 0.222, 0.322),
    (0.86, 1.296, 0.202, 0.332),
    (1.08, 1.292, 0.214, 0.305),
    (1.29, 1.225, 0.325, 0.236),
    (1.44, 1.105, 0.500, 0.160),
    (1.54, 1.005, 0.672, 0.102),
    (1.70, 0.950, 0.750, 0.062),
])
RINGS = (0.62, 0.86, 1.08, 1.29, 1.44, 1.54, 1.70)
JOINTS = (1.54, 1.70)       # armour | tail | caudal fin
AXIS = 0.850                # height of the middle of the tail
# Half cross-section from the middle of the back to the middle of the belly: share of the half breadth, and of the height from the back down.
ACROSS = ((0.0, 0.0), (0.44, 0.050), (0.79, 0.190), (0.985, 0.400), (0.975, 0.630), (0.75, 0.835), (0.39, 0.962), (0.0, 1.0))
POINTS = 8
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on the rings before the corner of the mouth; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is the profile of the snout on the plane of symmetry.
HEAD = [
    [(0.048, 0.000, 0.800), (0.020, 0.000, 0.725), (0.004, 0.000, 0.660), (0.000, 0.000, 0.605), (0.014, 0.000, 0.530),
     (0.056, 0.000, 0.462), (0.100, 0.000, 0.462), (0.130, 0.000, 0.462)],
    [(0.092, 0.000, 0.870), (0.076, 0.098, 0.815), (0.064, 0.142, 0.710), (0.060, 0.150, 0.610), (0.064, 0.140, 0.525),
     (0.092, 0.118, 0.444), (0.130, 0.060, 0.446), (0.150, 0.000, 0.446)],
    [(0.206, 0.000, 1.000), (0.200, 0.122, 0.955), (0.188, 0.202, 0.830), (0.176, 0.240, 0.665), (0.180, 0.230, 0.510),
     (0.204, 0.188, 0.392), (0.220, 0.090, 0.392), (0.230, 0.000, 0.392)],
    # just behind the corner of the mouth: the last points are the throat
    [(0.390, 0.000, 1.130), (0.390, 0.142, 1.092), (0.386, 0.246, 0.970), (0.376, 0.304, 0.760), (0.376, 0.296, 0.520),
     (0.392, 0.238, 0.318), (0.410, 0.124, 0.262), (0.420, 0.000, 0.246)],
]
MOUTH_RINGS = 3
FIRST_TAIL = len(HEAD) + RINGS.index(JOINTS[0])
FIRST_CAUDAL = len(HEAD) + RINGS.index(JOINTS[1])


def top(d):
    return BODY("top", d)


def bot(d):
    return BODY("bot", d)


def section(d):
    high, low = top(d), bot(d)
    return np.array([(BODY("width", d) * a, high + (low - high) * down, z(d)) for a, down in ACROSS])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[1]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.01, 0.02, 0.035, 0.045, 0.045, 0.035, 0.02, 0.01)
    return [*head, *(section(d) for d in RINGS), end]


EYE = dict(d=0.240, y=0.640, radius=0.106)
EYE_RIM = 1.16      # the dome reaches this far beyond the ring of the eye
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "caudal": (2, 174), "dorsal": (52, 174), "anal": (104, 174), "pectoral": (146, 174), "eye": (194, 174), "jaw": (194, 202),
          "spine": (104, 240), "scutes": (104, 251), "mouth": (236, 174), "gills": (244, 174), "glow": (236, 182)}
PATCH = 6           # side of the plain patches for the inside of the mouth
SPINE = 54, 9       # texels of a spine
SCUTES = 80, 4      # texels of a row of points on the armour


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The soft fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(1.400, 1.335), (1.520, 1.330), (1.620, 1.270), (1.670, 1.165), (1.640, 1.030)], 11)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(1.265, 1.500, 11), tips)]
    tips = along_contour([(1.500, 0.330), (1.600, 0.350), (1.690, 0.425), (1.715, 0.540), (1.665, 0.665)], 10)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(1.375, 1.525, 10), tips)]
    # Tail fin: rounded lobes and a nearly straight, slightly notched edge.
    half = [(LENGTH - 0.030, 0.0), (LENGTH - 0.012, 0.090), (LENGTH, 0.170), (LENGTH - 0.022, 0.245), (LENGTH - 0.080, 0.292)]
    tips = along_contour([(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half], 14)
    caudal = [((1.700, AXIS + 0.092 * s), tuple(t)) for s, t in zip(np.linspace(-1, 1, 14), tips)]
    # The pectoral in a plane of its own, p away from its base and q up; first ray on top, which is the longest.
    share = np.linspace(0, 1, 9)
    turn = np.radians(np.interp(share, [0, 1], [74, -44]))
    reach = np.interp(share, [0.0, 0.2, 0.5, 0.8, 1.0], [0.32, 0.36, 0.34, 0.27, 0.19])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.062, -0.062, 9), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 10], embed=0.05),
        "anal": Fin(anal[::-1], [0, 3, 6, 9], embed=0.05),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 13], embed=0.04),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 8], embed=0.03),
    }


PECTORAL_PIVOT = np.array([0.318, 0.480, z(0.770)])
PECTORAL_P, PECTORAL_Q = (0.52, 0.0, 0.86), (0.16, 1.0, -0.02)

# The strong spines of the back stand alone and lean to the left and right in turn: d, length, lean and rake in degrees.
SPINES = ((0.560, 0.30, 22, 32), (0.660, 0.52, -27, 36), (0.760, 0.47, 27, 40), (0.860, 0.35, -26, 45), (0.955, 0.24, 24, 50), (1.045, 0.15, -22, 56))
SPINE_PIVOT = np.array([0.0, 1.265, z(0.80)])
# Each pelvic fin is one huge spine. It is modelled held out, and laid along the belly by the animations.
PELVIC_PIVOT = np.array([0.165, 0.262, z(0.800)])
PELVIC_WAY, PELVIC_LENGTH = unit((0.62, -0.34, 0.78)), 0.54

# The lower jaw: a slim trough. Points: middle of the tongue, which shuts out the light between the lips, upper edge, lower edge, middle of the chin.
JAW = [
    [(0.150, 0.000, 0.452), (0.076, 0.000, 0.452), (0.084, 0.000, 0.408), (0.120, 0.000, 0.382)],
    [(0.230, 0.000, 0.392), (0.196, 0.180, 0.396), (0.206, 0.166, 0.338), (0.226, 0.000, 0.306)],
    # wraps the throat from outside by a hair, so that no gap shows between them
    [(0.400, 0.000, 0.300), (0.386, 0.246, 0.326), (0.400, 0.206, 0.266), (0.416, 0.000, 0.236)],
]
JAW_PIVOT = np.array([0.0, 0.310, z(0.390)])


def widen(loft, count):
    """At the front the skin faces forward, so along Z alone it would get few texels: there the texture advances by the way over the surface."""
    for i in range(count, 0, -1):
        for k in range(len(loft.rings[0])):
            dx, dy, dz = loft.rings[i][k] - loft.rings[i - 1][k]
            steep = abs(dy) if k < 3 else 0.0
            extra = (np.sqrt(dx * dx + dz * dz + steep * steep) - abs(dz)) * loft.density * (0.85 if i > 1 else 1.0)
            for front in loft.flat[:i]:
                front[k][0] -= extra


def add_spine(mesh, base, way, length, radius, flip, first):
    """A three-edged spine, pointed and a little flattened from the sides."""
    x, y = LAYOUT["spine"]
    way = unit(way)
    across = unit(np.cross(way, (0, 0.6, -0.8)))
    ahead = np.cross(across, way)
    foot = [base - 0.13 * way + radius * (np.cos(a) * ahead * 1.25 + np.sin(a) * across) for a in np.radians([0, 120, 240])]
    tip = base + length * way
    for j in range(3):
        a, b = foot[j], foot[(j + 1) % 3]
        # the two flanks meet at the front edge, the third face looks back
        v = ((1, 8), (1, 8), (8, 1))[j]
        mesh.add([p * flip for p in (a, b, tip)], [(x + 1, y + v[0]), (x + 1, y + v[1]), (x + SPINE[0] - 1, y + 4.5)], inside=base * flip,
                 island="spine", attrs=[(0, v[0]), (0, v[1]), (1, 4.5)], mirrored=not (first and j == 0))


def add_scutes(mesh, loft, k, way, flip, first, spread):
    """A strip whose alpha is cut to a row of points: the ridge of one row of plates against the light."""
    x, y = LAYOUT["scutes"]
    ways = [ring[k] for ring in loft.rings[len(HEAD):len(HEAD) + spread]]
    arc = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(ways, ways[1:])])]) / 0.70
    way = np.asarray(way, float)
    for a, b, s, t in zip(ways, ways[1:], arc, arc[1:]):
        points = [(p + w * way) * flip for p, w in ((a, -0.010), (b, -0.010), (b, 0.030), (a, 0.030))]
        uvs = [(x + SCUTES[0] * u, y + v) for u, v in ((s, SCUTES[1]), (t, SCUTES[1]), (t, 0), (s, 0))]
        mesh.add(points, uvs, island="scutes", mirrored=not first)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.75, 0))
    body = model.bone("body", "root", (0, 0.75, z(0.95)))
    model.bone("rear", "body", (0, 0.80, z(1.40)))      # rigid armour: only the two soft fins hang here
    tail = model.bone("tail", "rear", (0, AXIS, z(JOINTS[0])))
    caudal = model.bone("caudal_fin", "tail", (0, AXIS, z(JOINTS[1])))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    glow = model.bone("jaw_glow", "jaw", JAW_PIVOT)
    spines = model.bone("dorsal_fin_1", "body", SPINE_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, float(top(1.30)), z(1.30)))
    model.bone("anal_fin", "rear", (0, float(bot(1.42)), z(1.42)))
    for name, pivot in (("pectoral", PECTORAL_PIVOT), ("pelvic", PELVIC_PIVOT)):
        model.bone(f"{name}_left", "body", pivot * (-1, 1, 1))
        model.bone(f"{name}_right", "body", pivot)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen(loft, 4)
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
        reach = 0.02 + 0.55 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.88, 0.94, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen(chin, 1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[3][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.1))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The light organs: an oval patch near the front end of the lower jaw on each side, just off its surface.
    a, b, c, e = (np.array(chin.rings[i][k]) for i, k in ((0, 1), (1, 1), (1, 2), (0, 2)))
    normal = np.cross(b - a, e - a)
    normal = unit(normal if normal[0] > 0 else -normal)
    gx, gy = LAYOUT["glow"]
    far_glow = model.far["jaw_glow"] = Mesh()
    for mesh, lift, (s0, s1), (t0, t1) in ((glow, 0.005, (0.34, 0.66), (0.08, 0.86)), (far_glow, 0.016, (0.30, 0.70), (0.0, 0.95))):
        organ = [(a + (b - a) * s) * (1 - t) + (e + (c - e) * s) * t + lift * normal for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))]
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            mesh.add([p * flip for p in organ], [(gx, gy), (gx + 7, gy), (gx + 7, gy + 5), (gx, gy + 5)], outward=normal * flip, island="glow", mirrored=side < 0)

    # Eyes: an eight-sided dome that stands off the cheek.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 4), (2, 4))])
    normal = unit((normal if normal[0] > 0 else -normal) * (1, 0.6, 1))
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, EYE_FOOT) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.82, a, EYE_TOP) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Points of the plates along back, belly and flanks.
    plain = np.ones(3)
    add_scutes(body, loft, 0, (0, 1, 0), plain, True, 4)
    add_scutes(body, loft, POINTS - 1, (0, -1, 0), plain, False, 4)
    for side in (1, -1):
        add_scutes(body, loft, 3, (1, 0.1, 0), np.array([side, 1, 1]), False, 4)

    # Spines and fins.
    for index, (d, length, lean, rake) in enumerate(SPINES):
        lean, rake = np.radians(lean), np.radians(rake)
        way = (np.sin(lean), np.cos(lean) * np.cos(rake), np.cos(lean) * np.sin(rake))
        add_spine(spines, np.array([0.02 * np.sign(lean), float(top(d)) - 0.01, z(d)]), way, length, 0.018 + 0.030 * length, plain, index == 1)
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        flip = np.array([1 if side == "right" else -1, 1, 1])
        add_spine(model.mesh(f"pelvic_{side}"), PELVIC_PIVOT, PELVIC_WAY, PELVIC_LENGTH, 0.034, flip, False)
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_PIVOT, unit(PECTORAL_P), unit(PECTORAL_Q), DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.8, 0.2, -0.5), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.15, a, EYE_TOP)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.034)
    split_well([face for face in model.faces() if face.island in ("skin", "jaw")])
    for mesh in model.far.values():
        split_well([face for face in mesh.faces if face.island == "skin"])
    return model, parts


EYE_FOOT, EYE_TOP = -0.012, 0.044


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Of the two ways to split it, take the
    one that bulges outwards, the same on both sides of the fish, unless foreign texels would show because that
    diagonal leaves the quad on the texture."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def bulge(a, b):
        return round(float(np.hypot(a[0] + b[0], a[1] + b[1] - 2 * 0.75)), 6)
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

BLACK = (34, 24, 20)
SOFT_BLACK = (62, 44, 24)
YELLOW, PALE, AMBER = (255, 222, 62), (255, 238, 132), (238, 164, 34)
ROWS = 8            # rows of plates from the back round to the belly
# The hind edge of the head: before it lie gill cover and shoulder, behind it the plates.
NAPE = [(0.300, 1.120), (0.420, 1.030), (0.560, 0.930), (0.690, 0.830), (0.780, 0.710), (0.800, 0.560), (0.760, 0.400), (0.640, 0.330), (0.560, 0.270), (0.530, 0.180)]


def behind_nape(d, y):
    line = np.array(NAPE)
    return d - np.interp(y, line[::-1, 1], line[::-1, 0])


def net(column, row, pitch):
    """Six-sided plates in level rows, each row shifted by half a plate, a little irregular. For every texel the distance to
    the seam in units, and its place within its plate, both -1..1: from the front to the back and from the top down."""
    best = np.full((2,) + column.shape, np.inf)
    where = np.zeros((2, 2) + column.shape)
    base_i, base_j = np.floor(column), np.floor(row)
    for dj in (-1, 0, 1, 2):
        j = base_j + dj
        for di in (-1, 0, 1, 2):
            i = base_i + di
            inner = (j > 0) & (j < ROWS)      # the rows on back and belly run into their mirror images
            ci = i + 0.5 * (j % 2) + 0.20 * (paintkit.cell_random(i, j, 3) - 0.5)
            cj = j + 0.20 * (paintkit.cell_random(i, j, 4) - 0.5) * inner
            away = np.hypot((column - ci) * 0.92, row - cj)
            nearer, second = away < best[0], (away < best[1]) & (away >= best[0])
            best[1] = np.where(nearer, best[0], np.where(second, away, best[1]))
            where[1] = np.where(nearer, where[0], np.where(second, np.stack([ci, cj]), where[1]))
            best[0] = np.where(nearer, away, best[0])
            where[0] = np.where(nearer, np.stack([ci, cj]), where[0])
    apart = np.hypot((where[0, 0] - where[1, 0]) * 0.92, where[0, 1] - where[1, 1])
    seam = (best[1] ** 2 - best[0] ** 2) / (2 * np.maximum(apart, 1e-6))
    return seam * pitch, (column - where[0, 0]) * 2, (row - where[0, 1]) * 2


# Places of the plates along the fish: they grow smaller towards the tail.
COLUMN_AT = np.array([0.0, 0.5, 1.0, 1.3, 1.54, 1.75])
COLUMN_WIDE = np.array([0.150, 0.150, 0.138, 0.112, 0.082, 0.070])


def column_of(d):
    fine = np.linspace(0, 1.8, 400)
    count = np.concatenate([[0.0], np.cumsum(np.diff(fine) / np.interp(fine[1:], COLUMN_AT, COLUMN_WIDE))])
    return np.interp(d, fine, count)


def stroke(colour, d, y, points, width, tint=BLACK, much=0.95, ragged=None):
    """A ragged black mark along a line; `width` is half of its breadth, one number or one for each end."""
    dist, along = polyline_distance(d, y, points)
    wide = np.interp(along, [0, 1], np.broadcast_to(width, 2))
    if ragged is not None:
        wide = wide * (0.75 + 0.5 * ragged)
    return mix(colour, tint, much * step(wide + 0.006, wide - 0.006, dist))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    cloud = 0.6 * noise(xs * 6, ys * 6, 1) + 0.4 * noise(xs * 14, ys * 14, 2) - 0.5
    ragged = noise(xs * 34, ys * 34, 7)

    # The plates: golden yellow, amber towards the seams, paler on the belly, outlined in black.
    half_girth = np.interp(d, [0.3, 0.6, 0.95, 1.29, 1.44, 1.54, 1.70], [1.20, 1.36, 1.42, 1.13, 0.75, 0.42, 0.25])
    stalk = d > 1.545
    rows = np.where(stalk, 4, ROWS)
    seam, ahead, down = net(column_of(d) - 0.25, t * rows, half_girth / rows)
    plate = mix(np.broadcast_to(np.array(YELLOW, float), x.shape + (3,)), PALE, 0.55 * step(0.70, 0.95, t) + 0.30 * step(0.12, 0.0, t))
    plate = mix(plate, (255, 206, 34), 0.55 * step(0.10, 0.0, np.abs(t - 0.36)))
    size = np.minimum(half_girth / rows, 0.17) / 0.17
    line = np.where(stalk, 0.0085, 0.0085 + 0.0065 * size) * (0.85 + 0.30 * ragged)
    plate = mix(plate, AMBER, 0.70 * step(line + 0.028 * size, line + 0.004, seam))
    # a low ridge along the middle of each plate that ends in a point near its hind edge
    ridge = step(0.26, 0.08, np.abs(down)) * step(-0.75, -0.25, ahead) * step(0.85, 0.60, ahead)
    plate = mix(plate, (255, 248, 178), 0.62 * ridge * size)
    plate = mix(plate, (222, 152, 24), 0.45 * step(0.12, 0.30, down) * step(0.60, 0.34, down) * step(-0.5, 0.0, ahead) * step(0.9, 0.6, ahead) * size)
    plate = plate * (1 + 0.10 * cloud)[..., None]
    plate = mix(plate, BLACK, np.where(stalk, 0.72, 0.96) * step(line + 0.0035, line - 0.0035, seam))
    plate = mix(plate, BLACK, 0.7 * step(0.012, 0.006, np.abs(d - 1.548)))

    # The head: smooth bone, yellow with black blotches; a broad plain shoulder arch behind the gill cover.
    head = ramp(np.clip(y + 0.10 * cloud, 0, 2), [0.25, 0.45, 0.65, 0.95, 1.15],
                [(255, 232, 118), (255, 222, 80), (255, 216, 62), (255, 220, 70), (250, 204, 54)])
    head = head * (1 + 0.12 * cloud)[..., None]
    edge = behind_nape(d, y)
    arch = np.clip(1 - np.abs(edge + 0.060) / 0.055, 0, 1) * step(1.05, 0.90, y) * step(0.38, 0.46, y)
    head = mix(head, (255, 238, 122), 0.75 * arch)
    head = mix(head, (214, 146, 26), 0.55 * step(0.020, 0.006, np.abs(edge + 0.128)) * step(0.92, 0.82, y) * step(0.36, 0.46, y))
    # ridges of the skull over the eye, with shallow pits between them
    for ridge_line in ([(0.10, 0.74), (0.20, 0.86), (0.34, 0.95), (0.46, 0.95)], [(0.20, 0.86), (0.24, 1.0)], [(0.34, 0.95), (0.36, 0.82)]):
        dist, _ = polyline_distance(d, y, ridge_line)
        head = mix(head, (222, 158, 30), 0.45 * step(0.034, 0.012, dist))
        head = mix(head, (255, 244, 150), 0.80 * step(0.013, 0.005, dist))
    # the fleshy knob that bears the pectoral fin
    knob = np.hypot(d - 0.735, (y - 0.455) * 0.9)
    head = mix(head, (214, 146, 28), 0.60 * step(0.086, 0.062, knob))
    head = mix(head, (255, 238, 128), 0.95 * step(0.062, 0.030, knob))
    # gill cover: a fan of fine furrows from its upper front corner
    gx, gy = d - 0.445, y - 0.725
    angle, reach = np.arctan2(-gy, gx), np.hypot(gx, gy)
    cover = step(0.03, 0.06, reach) * step(0.25, 0.22, reach) * step(0.02, 0.12, angle) * step(1.40, 1.28, angle)
    head = mix(head, (240, 196, 46), 0.85 * cover)
    head = mix(head, (206, 146, 24), 0.55 * cover * (np.sin(angle * 26) > 0.35))
    head = mix(head, BLACK, 0.92 * step(0.018, 0.008, np.abs(reach - 0.245 - 0.02 * (ragged - 0.5))) * step(0.10, 0.18, angle) * step(1.45, 1.30, angle))
    # ridge of the cheek before it
    head = stroke(head, d, y, [(0.400, 0.735), (0.450, 0.600), (0.490, 0.420)], 0.020, (255, 242, 140), 0.85)

    # Black marks: over the gill cover, before and behind the cheek ridge, round the eye, on the crown.
    # They are blotches, not lines, so their places are shifted a little by noise.
    warp_d = d + 0.040 * (noise(xs * 15, ys * 15, 31) - 0.5)
    warp_y = y + 0.040 * (noise(xs * 15, ys * 15, 32) - 0.5)
    marks = [
        ([(0.415, 0.850), (0.500, 0.862), (0.572, 0.815)], (0.014, 0.027)),
        ([(0.560, 0.810), (0.470, 0.735)], (0.024, 0.012)),
        ([(0.448, 0.720), (0.496, 0.590), (0.540, 0.420)], (0.012, 0.024)),
        ([(0.352, 0.690), (0.395, 0.640)], (0.030, 0.020)),
        ([(0.345, 0.560), (0.430, 0.545), (0.468, 0.455)], (0.020, 0.032)),
        ([(0.340, 0.770), (0.318, 0.815)], (0.026, 0.020)),
        ([(0.128, 0.520), (0.190, 0.498)], (0.020, 0.034)),
        ([(0.250, 0.496), (0.330, 0.480)], (0.036, 0.030)),
        ([(0.108, 0.650), (0.116, 0.750)], (0.012, 0.022)),
        ([(0.200, 0.905), (0.262, 0.940), (0.300, 0.895)], (0.018, 0.024)),
        ([(0.190, 0.785), (0.236, 0.800)], (0.016, 0.013)),
        ([(0.250, 0.862), (0.262, 0.850)], (0.018, 0.018)),
        ([(0.440, 0.395), (0.530, 0.350)], (0.036, 0.018)),
        ([(0.400, 0.950), (0.440, 0.925)], (0.020, 0.014)),
        ([(0.100, 0.845), (0.130, 0.875)], (0.018, 0.022)),
        ([(0.268, 1.020), (0.310, 1.035)], (0.022, 0.018)),
    ]
    face = ring > 0.6
    for index, (points, width) in enumerate(marks):
        beside = face & ((index < 14) | (x > 0.045))
        tint, much = (SOFT_BLACK, 0.80) if index >= 13 else (BLACK, 0.95)
        head = np.where(beside[..., None], stroke(head, warp_d, warp_y, points, width, tint, much, ragged=ragged), head)
    # Grey brown bars on the upper jaw, a black line over its pale lower edge.
    over_lip = y - np.interp(d, [0.056, 0.092, 0.204, 0.392, 0.45], [0.462, 0.444, 0.392, 0.318, 0.290])
    jaws = step(0.46, 0.41, d) * step(0.125, 0.105, over_lip) * step(0.05, 0.12, d)
    head = mix(head, SOFT_BLACK, 0.80 * jaws * (np.sin((d + 0.25 * over_lip) * 62) > 0.25))
    head = mix(head, BLACK, 0.92 * step(0.43, 0.39, d) * step(0.052, 0.044, over_lip) * step(0.018, 0.024, over_lip))
    head = mix(head, (250, 226, 130), 0.9 * step(0.43, 0.39, d) * step(0.022, 0.016, over_lip))
    # the snout is plain and pale
    head = mix(head, (255, 234, 120), 0.45 * step(0.10, 0.03, d) * step(0.45, 0.52, y))
    nostril = np.hypot(d - 0.092, y - 0.600)
    head = mix(head, BLACK, 0.85 * step(0.018, 0.010, nostril) * (ring > 0.9))
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (198, 132, 24), 0.50 * step(1.42, 1.18, around) * face)

    colour = np.where((edge > 0)[..., None], plate, head)
    border = 0.012 * (0.8 + 0.4 * ragged)
    colour = mix(colour, BLACK, 0.94 * step(border + 0.004, border - 0.003, np.abs(edge)))
    # Form: the back a little deeper, a soft shade under the widest part.
    shade = 1 - 0.07 * step(0.16, 0.02, t) + 0.04 * step(0.10, 0.0, np.abs(t - 0.45)) 
    return colour * shade[..., None]


def paint_jaw(attrs):
    """Black lower jaw with greenish white patches and a pale lip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY
    colour = np.broadcast_to(np.array(BLACK, float), d.shape + (3,)) * (1.0 + 0.5 * noise(xs * 16, ys * 16, 21))[..., None]
    colour = mix(colour, (214, 214, 150), 0.80 * step(1.35, 1.20, k))
    patches = noise(xs * 9 + 3, ys * 13, 22) > 0.60
    colour = mix(colour, (212, 206, 118), 0.72 * patches * (k > 1.4) * step(0.17, 0.22, d))
    return mix(colour, (250, 220, 88), 0.92 * step(0.325, 0.380, d) * (k > 1.35))


def paint_eye(attrs):
    """A round black pupil in a broad golden ring with dark flecks."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.42, 0.50, 0.62, 0.84, 1.00, 1.14], [(255, 252, 214), (255, 238, 130), (255, 218, 62), (250, 200, 50), (200, 136, 28), (150, 98, 24)])
    flecks = (np.abs(radius - 0.74) < 0.12) & (np.sin(angle * 5 + 0.9) > 0.62)
    colour = mix(colour, SOFT_BLACK, 0.80 * flecks)
    colour = np.where((radius < 0.42)[..., None], (14, 14, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.18)) < 0.10)[..., None], (232, 240, 248), colour)
    return colour, radius <= 1.12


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
    """Clear fins: only the reddish yellow rays are drawn, and the skin between them near the base."""
    colour = np.broadcast_to(np.array((240, 176, 100), float), p.shape + (3,)) * (0.95 + 0.10 * noise(m.position * 12, m.along * 4, 80))[..., None]
    ray = (m.ray < 0.0078) & m.inside
    fork = (np.abs(m.across - 0.5) * m.gap < 0.0060) & (m.along > 0.70) & (m.gap > 0.040)
    colour = mix(colour, (255, 206, 128), 0.80 * ray)
    colour = mix(colour, (214, 132, 84), 0.45 * step(0.75, 1.0, m.along))
    reach = {"dorsal": 0.35, "anal": 0.35, "caudal": 0.26, "pectoral": 0.30}[name]
    colour = mix(colour, YELLOW, 0.90 * step(reach + 0.10, 0.04, m.along))
    webbed = (m.along < reach) | (m.gap < 0.016)
    shape = m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across) ** 0.8) & within(p, q, fin)
    return colour, shape & (ray | fork | webbed)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda _, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (92, 48, 46)), ("gills", (70, 40, 36))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The large faces seen from afar cut the corners of the snout on the texture, so there the skin reaches further out.
    snout = slice(0, 172), slice(0, 80)
    room = 12
    wide, there = paintkit.bleed(np.pad(colour[snout], ((room, room), (room, room), (0, 0))), np.pad(alpha[snout], room), room)
    colour[snout], alpha[snout] = wide[room:-room, room:-room], there[room:-room, room:-room]
    # Spines: pale amber bone, darker along the edges and reddish at the tip.
    x, y = LAYOUT["spine"]
    vs, us = np.mgrid[0:SPINE[1], 0:SPINE[0]]
    share, off = us / SPINE[0], np.abs(vs - 4) / np.maximum(4 * (1 - us / SPINE[0]), 0.8)
    bone = ramp(share, [0.0, 0.35, 0.8, 1.0], [(255, 214, 70), (252, 218, 130), (238, 186, 116), (206, 132, 84)])
    colour[y:y + SPINE[1], x:x + SPINE[0]] = mix(bone, (186, 122, 46), 0.65 * step(0.55, 0.95, off))
    alpha[y:y + SPINE[1], x:x + SPINE[0]] = True
    # Rows of points: each a low tooth that rises towards the tail.
    x, y = LAYOUT["scutes"]
    vs, us = np.mgrid[0:SCUTES[1], 0:SCUTES[0]]
    tooth = (us % 10) / 9
    colour[y:y + SCUTES[1], x:x + SCUTES[0]] = mix(np.array(AMBER, float), PALE, tooth[..., None])
    alpha[y:y + SCUTES[1], x:x + SCUTES[0]] = SCUTES[1] - 1 - vs < 3.4 * tooth ** 0.8
    # Light organ: blue-green, brightest in the middle, with cut corners.
    x, y = LAYOUT["glow"]
    vs, us = np.mgrid[0:5, 0:7]
    away = np.hypot((us - 3) / 3.6, (vs - 2) / 2.6)
    colour[y:y + 5, x:x + 7] = ramp(away, [0.0, 0.5, 1.0], [(196, 255, 238), (84, 240, 214), (22, 168, 168)])
    alpha[y:y + 5, x:x + 7] = away < 1.08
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
# Animations. The armour cannot bend: the fish sculls clumsily with its soft fins, the tail beats behind a hull that rocks a little.

def scull(clip, cycles, swing, lag=0.0, lay=0.0):
    """The soft fins of back and belly beat to the same side. `lay` folds them back."""
    for bone, sign in (("dorsal_fin_2", -1), ("anal_fin", 1)):
        clip.rotate(bone, lambda phase, s=sign: (s * lay, 0.4 * swing * animkit.sine(phase, cycles, lag + 80), s * swing * animkit.sine(phase, cycles, lag)))


def fan(clip, cycles, spread, sweep, roll, lag=0.0):
    """The pectorals beat fore and aft, a quarter of a beat before they turn."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign: (roll * animkit.sine(phase, cycles, lag + 90), s * (spread + sweep * animkit.sine(phase, cycles, lag)), 0))


# How far the spine of a pelvic fin turns, inwards and up, until it lies along the belly.
FOLDED = np.array([22.0, 34.0, 0.0])


def pelvic(clip, folded, sway=0.0, cycles=1):
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"pelvic_{side}", lambda phase, s=sign: FOLDED * (folded + sway * animkit.sine(phase, cycles)) * (1, s, s))


def lay_spines(clip, height, breadth):
    """The spines of the back sink into their groove: each turns about its own foot, which one bone can only show by its scale."""
    clip.hold("dorsal_fin_1", "scale", (breadth, height, 1.0))


def animations():
    clips = {}

    # Hovering in a cave: quick small strokes of the soft fins, spines raised.
    idle = animkit.Clip(3.0, 60)
    fan(idle, 4, 0, 15, 8)
    scull(idle, 4, 12, 60)
    pelvic(idle, 0.12, 0.12)
    idle.rotate("jaw", lambda phase: (1.0 + 3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    animkit.yaw_wave(idle, [("tail", 2.5, 0), ("caudal_fin", 6.0, 50)])
    idle.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 40), 0, 1.2 * animkit.sine(phase, 1)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase), 0))
    clips["idle"] = idle

    # Cruising: two beats of the tail a second, the hull yaws and rolls a little against them.
    swim = animkit.Clip(1.0, 40)
    fan(swim, 3, 6, 20, 10)
    scull(swim, 2, 18, 40)
    pelvic(swim, 1.0)
    lay_spines(swim, 0.62, 0.62)
    swim.rotate("body", lambda phase: (0, -1.8 * animkit.sine(phase, 2), 1.6 * animkit.sine(phase, 1)))
    animkit.yaw_wave(swim, [("tail", 11.0, 50), ("caudal_fin", 15.0, 115)], 2)
    clips["swim"] = swim

    # Fleeing: six beats a second, everything laid back.
    dart = animkit.Clip(0.1667, 12)
    dart.rotate("body", lambda phase: (0, -3.5 * animkit.sine(phase), 0))
    animkit.yaw_wave(dart, [("tail", 20.0, 45), ("caudal_fin", 20.0, 110)])
    scull(dart, 1, 10, 60, lay=14)
    pelvic(dart, 1.0)
    lay_spines(dart, 0.30, 0.35)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.85, 0.75, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: a hard ball that rocks while the tail slaps, then a moment of gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.5) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_LIFT + 0.05 * max(0.0, -curl(phase)) + 0.08 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 10 - 22 * max(0.0, curl(phase)), 0))
    pelvic(flop, 1.0)
    lay_spines(flop, 1.0, 0.8)
    scull(flop, 4, 10)
    clips["flop"] = flop
    return clips


FLOP_LIFT = -0.75 + 0.375   # from the pivot of `root` to the broadest part of the flank it lies on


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
