"""Garfish (Belone belone): model, texture and animations.

    python tools/species/garfish.py            writes the three asset files
    python tools/species/garfish.py --layout   writes a texture that shows the layout instead

A fish of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the lower
jaw to the tip of the tail fin. Lengths below are `d`, units behind the tip of the lower jaw; heights are
`y` above the entity's origin, with the belly at 0.2. Outline, eye and fins are measured on a whole fish
photographed exactly from the side: greatest depth 6.9 % of the total length, eye at 22 %, edge of the gill
cover at 31 %, dorsal fin from 76 % and anal fin from 75 %, tail stalk 2.2 %. How far the tail fin spreads
is taken from living fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "garfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit on the trunk and the fins: a texel is about 0.8 mm of fish
HEAD_DENSITY = 100  # the beak is so thin that it needs finer ones
EYE_DENSITY = 130
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.95, 0.824, 0.224, 0.240),
    (3.30, 0.842, 0.210, 0.250),
    (3.90, 0.855, 0.202, 0.257),
    (5.10, 0.862, 0.200, 0.262),
    (6.10, 0.859, 0.202, 0.260),
    (6.90, 0.845, 0.212, 0.246),
    (7.25, 0.829, 0.224, 0.231),
    (7.65, 0.788, 0.256, 0.200),
    (8.12, 0.717, 0.315, 0.149),
    (8.46, 0.660, 0.374, 0.106),
    (8.80, 0.629, 0.414, 0.074),
    (9.10, 0.629, 0.414, 0.060),
])
JOINTS = (5.10, 6.90, 8.12, 8.80)       # body | middle | rear | tail | caudal fin
# Cross-section of the trunk: for the points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Rounded, only a little higher than wide.
BODY_SHAPE = [(0.50, 0.055), (0.86, 0.225), (1.00, 0.520), (0.89, 0.765), (0.55, 0.940)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 3         # index of the lip on the rings of the upper jaw; the points after it are the palate
CORNER = 1.82   # corner of the mouth
UPPER_TIP = 0.16    # the lower jaw is a little longer


def mouth(d):
    """Height of the gape."""
    return np.interp(d, [0.0, 0.60, 1.20, CORNER], [0.468, 0.473, 0.482, 0.500])


def beak(d, w, crest):
    """A ring of the upper jaw: an arch over the flat palate."""
    lip = float(mouth(d))
    h = crest - lip
    return [(d, 0.0, crest), (d, 0.56 * w, crest - 0.12 * h), (d, 0.93 * w, crest - 0.50 * h), (d, w, lip), (d, 0.66 * w, lip), (d, 0.33 * w, lip), (d, 0.0, lip)]


# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw.
# On rings 4 and 5 the flat between points 2 and 3 carries the eye.
HEAD = [
    beak(UPPER_TIP, 0.013, 0.486),
    beak(0.600, 0.036, 0.514),
    beak(1.200, 0.065, 0.560),
    # corner of the mouth: the last points are the lower jaw
    [(CORNER, 0.000, 0.644), (CORNER, 0.060, 0.632), (CORNER, 0.104, 0.590), (CORNER, 0.120, 0.500), (CORNER, 0.106, 0.402), (CORNER, 0.062, 0.340), (CORNER, 0.000, 0.326)],
    # front and rear edge of the eye
    [(1.980, 0.000, 0.678), (1.980, 0.070, 0.670), (1.980, 0.126, 0.644), (1.980, 0.151, 0.424), (1.980, 0.127, 0.346), (1.980, 0.073, 0.302), (1.980, 0.000, 0.292)],
    [(2.220, 0.000, 0.717), (2.220, 0.085, 0.706), (2.220, 0.150, 0.662), (2.220, 0.180, 0.424), (2.220, 0.151, 0.334), (2.220, 0.087, 0.284), (2.220, 0.000, 0.271)],
    # edge of the preopercle and the dip behind it
    [(2.440, 0.000, 0.752), (2.440, 0.103, 0.738), (2.450, 0.180, 0.672), (2.455, 0.214, 0.480), (2.430, 0.186, 0.342), (2.380, 0.107, 0.271), (2.340, 0.000, 0.257)],
    [(2.510, 0.000, 0.763), (2.510, 0.106, 0.749), (2.520, 0.181, 0.680), (2.525, 0.209, 0.488), (2.500, 0.183, 0.342), (2.450, 0.107, 0.266), (2.410, 0.000, 0.251)],
    # rounded rear edge of the gill cover
    [(2.850, 0.000, 0.813), (2.870, 0.120, 0.792), (2.940, 0.214, 0.692), (2.990, 0.250, 0.505), (2.950, 0.226, 0.338), (2.820, 0.134, 0.246), (2.720, 0.000, 0.229)],
]
STEP = (0.0, 0.004, 0.016, 0.020, 0.018, 0.006, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring of the trunk."""
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]])


# The flesh of the tail ends in a rounded edge between the rays and widens a little towards it.
FLESH = [(8.97, 0.668), (9.01, 0.620), (9.04, 0.570), (9.05, 0.518), (9.04, 0.466), (9.01, 0.416), (8.97, 0.366)]
STATIONS = (3.30, 3.90, JOINTS[0], 6.10, JOINTS[1], 7.25, 7.65, JOINTS[2], 8.46, JOINTS[3])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    return [*head, shoulder, *(section(d) for d in STATIONS), np.array([(0.0, y, z(d)) for d, y in FLESH])]


MOUTH_RING, GILL_RING = 3, 8
FIRST = [GILL_RING + 2 + STATIONS.index(joint) for joint in JOINTS]     # the ring at each joint
EYE = dict(d=2.100, y=0.537, radius=0.104)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"trunk": (2, 2), "head": (2, 81), "jaw": (2, 174), "caudal": (290, 81), "dorsal": (364, 81), "anal": (364, 126), "pectoral": (364, 172), "pelvic": (418, 172),
          "eye": (200, 174), "mouth": (240, 174), "gills": (250, 174)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in two pieces, parted at the gill slit: the head, drawn finer, and the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=WIDEST)
        for part, name, density in ((slice(0, GILL_RING + 1), "head", HEAD_DENSITY), (slice(GILL_RING + 1, None), "trunk", DENSITY)):
            flat = np.stack(self.flat[part]) * density / DENSITY
            shift = np.array(LAYOUT[name]) - flat.reshape(-1, 2).min(axis=0)
            self.flat[part] = list(flat + shift)
            self.__dict__[f"{name}_size"] = np.ptp(flat.reshape(-1, 2), axis=0)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Lengths of the rays of the dorsal and the anal fin, from front to back: a raised, pointed lobe, then a low hem.
LOBE = ([0.00, 0.05, 0.10, 0.16, 0.23, 0.32, 0.45, 0.65, 0.90, 1.00], [0.32, 0.405, 0.350, 0.262, 0.182, 0.125, 0.090, 0.074, 0.078, 0.095])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    def low_fin(first, last, count, edge, way, scale):
        rays = []
        for share in np.linspace(0, 1, count):
            d = first + share * (last - first)
            lean = np.radians(np.interp(share, [0.0, 0.25, 1.0], [52, 47, 26]))
            length = scale * float(np.interp(share, *LOBE))
            rays.append(((d, float(edge(d))), (d + length * np.cos(lean), float(edge(d)) + way * length * np.sin(lean))))
        return rays
    dorsal = low_fin(7.27, 8.30, 18, top, 1, 1.0)
    anal = low_fin(7.15, 8.30, 21, bot, -1, 1.06)

    # Tail fin: forked, the lower lobe longer.
    base_y = np.linspace(0.645, 0.390, 17)
    base = [(8.90 + 0.06 * np.sin(np.pi * i / 16), y) for i, y in enumerate(base_y)]
    caudal = [(b, tuple(t)) for b, t in zip(base, along_contour(
        [(9.440, 1.050), (9.430, 0.960), (9.370, 0.800), (9.290, 0.660), (9.255, 0.545), (9.285, 0.420), (9.390, 0.230), (9.520, 0.030), (9.600, -0.120)], 17))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.050, -0.050, 10), along_contour([(0.50, 0.085), (0.48, 0.020), (0.40, -0.060), (0.29, -0.115), (0.18, -0.130)], 10))]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.032, -0.032, 7), along_contour([(0.36, 0.075), (0.37, 0.020), (0.32, -0.050), (0.22, -0.100), (0.16, -0.105)], 7))]
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 17], embed=0.05),
        "anal": Fin(anal[::-1], [0, 13, 18, 20], embed=0.05),
        "caudal": Fin(caudal[::-1], [0, 3, 6, 10, 13, 16], embed=0.06),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.05),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.222, 0.610, z(3.09)])
PECTORAL_ALONG = unit([0.42, -0.26, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.14, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.120, 0.238, z(5.86)])
PELVIC_ALONG = unit([0.30, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [1, -0.75, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It is a hair narrower than the
# upper jaw and reaches out in front of it.
JAW = [(0.000, 0.007, 0.471, 0.459), (0.600, 0.033, 0.476, 0.430), (1.200, 0.061, 0.485, 0.394), (1.900, 0.127, 0.504, 0.317)]
JAW_POINTS = 5


def jaw_ring(d, w, lip, chin):
    depth = lip - chin
    return [(0, lip, z(d)), (w, lip, z(d)), (0.885 * w, chin + 0.437 * depth, z(d)), (0.52 * w, chin + 0.08 * depth, z(d)), (0, chin, z(d))]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.53, 0))
    body = model.bone("body", "root", middle(4.0))
    trunk = [body]
    for name, parent, joint in zip(("middle", "rear", "tail", "caudal_fin"), ("body", "middle", "rear", "tail"), JOINTS):
        trunk.append(model.bone(name, parent, middle(joint)))
    jaw = model.bone("jaw", "body", (0, 0.445, z(2.02)))
    model.bone("dorsal_fin", "rear", (0, top(7.27), z(7.27)))
    model.bone("anal_fin", "rear", (0, bot(7.15), z(7.15)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "middle", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = SplitLoft()

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def axis(i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = trunk[sum(i >= first for first in FIRST)]
        if i < MOUTH_RING and k >= LIP:
            continue        # the palate, below
        if i == GILL_RING:              # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, flat, inside=axis(i, points), island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # The palate is one flat strip; the back of the mouth stands upright, out of sight behind the jaw.
    left = (-1, 1, 1)
    for front, back in zip(loft.rings, loft.rings[1:MOUTH_RING + 1]):
        body.add([front[LIP], back[LIP], back[LIP] * left, front[LIP] * left], patch("mouth"), outward=(0, -1, 0), island="mouth")
    corner = loft.rings[MOUTH_RING]
    for corners in ((corner[3], corner[3] * left, corner[4] * left, corner[4]), (corner[4], corner[4] * left, corner[5] * left, corner[5])):
        body.add(corners, patch("gills"), outward=(0, 0, -1), island="gills")
    # Point of the upper jaw.
    tip = loft.rings[0]
    body.add([tip[0], tip[2], tip[POINTS - 1], tip[2] * left], [loft.flat[0][j] + (1, 0) for j in (0, 2, LIP, 2)], outward=(0, 0, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It shows the skin that lies over it.
    for index, mesh in zip(FIRST, trunk[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][k + 1], loft.flat[index][k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # Lower jaw: a blade of its own, so that the mouth can open.
    chin = Loft([jaw_ring(*ring) for ring in JAW], HEAD_DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads(sectors=range(1, JAW_POINTS - 1)):
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                island="jaw", attrs=attrs, mirrored=side < 0)
    for i, (front, back) in enumerate(zip(chin.rings, chin.rings[1:])):
        # The point sticks out in front of the upper jaw, so it is dark above as well.
        lip = [chin.flat[i + (j in (1, 2))][1] + chin_corner + shift for j, shift in enumerate(((1, 1), (-1, 1), (-1, 2), (1, 2)))]
        jaw.add([front[1], back[1], back[1] * left, front[1] * left], patch("mouth") if i else lip, outward=(0, 1, 0), island="mouth" if i else "jaw", mirrored=i == 0)
    front = chin.rings[0]
    jaw.add([front[1], front[4], front[1] * left], [chin.flat[0][j] + chin_corner + (1, 0) for j in (1, 4, 1)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 2), (5, 2), (5, 3), (4, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.004) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.022) for a in angles]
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
    for name, bone in (("dorsal", "dorsal_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=MOUTH_RING, lip=LIP, eye=eye, tolerance=FAR_TOLERANCE)
    head = model.far["body"].faces
    lips, chins = (np.array([chin.flat[i][j] + chin_corner for i in range(len(JAW))]) for j in (1, JAW_POINTS - 1))
    at = [ring[0] for ring in JAW]
    for face in head:
        # add_far makes the lower jaw a copy of the throat that ends with the upper jaw; this one is thinner, darker and longer.
        ds = [p[2] - z(0) for p in face.points]
        if max(ds) > CORNER + 1e-6 or any(p[1] > mouth(d) + 1e-6 for p, d in zip(face.points, ds)):
            continue
        points, uvs = [], []
        for (x, y, _), d in zip(face.points, ds):
            thin = 0.4 + 0.6 * (d - UPPER_TIP) / (CORNER - UPPER_TIP)
            share = (mouth(d) - y) / (thin * (corner[LIP, 1] - corner[POINTS - 1, 1]))
            d = 0.0 if d < UPPER_TIP + 1e-6 else d
            lip_y, chin_y = (np.interp(d, at, [ring[j] for ring in JAW]) for j in (2, 3))
            points.append((x, mouth(d) - share * (lip_y - chin_y), z(d)))
            inner, shown = 0.02 + 0.96 * share, max(d, 0.03)
            uvs.append(tuple(np.interp(shown, at, lips[:, j]) * (1 - inner) + np.interp(shown, at, chins[:, j]) * inner for j in (0, 1)))
        face.points, face.uvs = points, uvs
    ends = [GILL_RING + 1, *FIRST, len(loft.rings) - 1]
    model.add_far(loft, np.zeros(2), {name: (a, b) for name, a, b in zip(("body", "middle", "rear", "tail", "caudal_fin"), ends, ends[1:])},
                  mouth=0, lip=LIP, eye=[], keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    model.far["body"].faces += head
    return model, parts


FAR_TOLERANCE = 0.0045

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SILVER, WHITE = (222, 239, 249), (245, 251, 250)
# Colours from the middle of the back (0) to the middle of the belly (1), by the share of the girth.
SHADES = ([0.00, 0.08, 0.19, 0.275, 0.325, 0.365, 0.42, 0.56, 0.74, 0.86, 1.00],
          [(13, 32, 42), (15, 41, 50), (18, 56, 62), (27, 74, 86), (78, 130, 156), (166, 208, 228), SILVER, (228, 243, 251), (240, 249, 251), WHITE, (251, 251, 244)])
# How each facet is lifted or lowered, from the back (0) to the belly (6). On either side of an edge the two values
# make up for part of the light the game gives to the one facet and not to the other.
EASING_AT = [0.0, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 6.0]
EASING = [0.96, 1.02, 0.98, 1.06, 1.00, 0.95, 1.04, 1.02, 1.05, 1.04]


def unclipped(colour, limit=253):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def paint_trunk(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # The border of the dark back is soft and a little uneven; in front it starts higher, as on the head.
    uneven = 0.022 * (noise(d * 5, t * 9, 1) - 0.5) + 0.016 * (noise(d * 16, t * 20, 2) - 0.5)
    border = np.interp(d, [2.9, 3.6, 7.6, 8.5], [0.040, 0.0, 0.0, -0.015])
    place = np.clip(t + (uneven + border) * step(0.12, 0.26, t) * step(0.55, 0.40, t), 0, 1)
    colour = ramp(place, *SHADES)

    # The green gloss of the back, in long streaks.
    gloss = noise(d * 2.2, t * 26, 3) * 0.6 + noise(d * 7, t * 30, 4) * 0.4
    colour = mix(colour, (38, 122, 98), 0.42 * step(0.48, 0.80, gloss) * step(0.02, 0.10, place) * step(0.31, 0.24, place))
    # Flank: the bright band under the back, the thin dusky line below it, the muscle blocks shining through.
    colour = mix(colour, (112, 150, 176), 0.30 * step(0.020, 0.006, np.abs(place - 0.438)) * step(3.3, 4.2, d) * step(8.7, 8.0, d))
    flank = step(0.42, 0.50, t) * step(0.88, 0.76, t)
    fold = np.abs(t - 0.60) * 1.5
    block = (d * 9.0 + fold * 6.0) % 1.0
    colour *= (1 - 0.055 * flank * step(0.30, 0.10, np.abs(block - 0.5)))[..., None]
    colour *= (1 + 0.05 * (noise(d * 9, t * 14, 5) - 0.5) * step(0.36, 0.44, t))[..., None]
    # The lateral line of this fish runs low, along the edge of the belly.
    colour = mix(colour, (196, 200, 178), 0.38 * step(0.016, 0.006, np.abs(t - 0.845)) * step(8.3, 7.4, d))

    colour = colour * np.interp(k, EASING_AT, EASING)[..., None]
    # Shadow at the base of the fins and under the edge of the gill cover.
    colour *= (1 - 0.18 * (t > 0.975) * (d > 7.15) * (d < 8.30))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.30 * step(0.20, 0.03, behind) * step(1.0, 1.8, k) * step(5.6, 4.8, k))[..., None]
    # The flesh of the tail turns dusky between the rays.
    colour = mix(colour, (70, 98, 106), 0.55 * step(FIRST[3] + 0.5, FIRST[3] + 1.0, ring))
    return unclipped(colour)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


PREOPERCLE_EDGE = [(2.480, 0.700), (2.490, 0.600), (2.488, 0.480), (2.462, 0.350), (2.420, 0.285)]


def paint_head(mask, attrs):
    """Dark crown and beak, silver cheek and gill cover."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # Silver sides, darker towards the crown.
    head = ramp(t, [0.30, 0.45, 0.70, 0.85, 1.0], [(212, 231, 242), (228, 243, 251), (240, 249, 251), WHITE, (251, 251, 244)])
    head = mix(head, (196, 214, 232), 0.35 * step(0.52, 0.72, noise(d * 9, y * 12, 11)) * (k > 2) * (k < 4.4))
    crown = ramp(t, [0.0, 0.14, 0.30], [(13, 31, 40), (16, 44, 50), (25, 70, 76)])
    crown = mix(crown, (38, 118, 96), 0.36 * step(0.50, 0.78, noise(d * 4, t * 26, 12)) * step(0.03, 0.10, t) * step(1.7, 2.1, d))
    edge = np.interp(d, [1.70, 1.92, 2.10, 2.24, 2.44, 2.70, 3.00], [0.560, 0.612, 0.645, 0.652, 0.664, 0.675, 0.683]) + 0.010 * (noise(d * 14, 0, 13) - 0.5)
    head = mix(head, (112, 160, 184), 0.75 * step(-0.050, -0.008, y - edge) * step(2.16, 2.34, d))
    head = mix(head, crown, step(-0.016, 0.010, y - edge))

    # Upper jaw: black-green, a shade paler on its side, along the lip a hint of the tiny teeth.
    over = np.clip((y - mouth(d)) / np.interp(d, [UPPER_TIP, 0.60, 1.20, CORNER], [0.018, 0.041, 0.078, 0.144]), 0, 1)
    upper = ramp(over, [0.0, 0.25, 0.60, 1.0], [(62, 82, 76), (50, 74, 68), (28, 50, 50), (18, 40, 43)])
    upper = mix(upper, (150, 160, 142), 0.42 * (over < 0.16) * ((d * HEAD_DENSITY / 2) % 2 < 1) * step(0.30, 0.50, d) * step(1.70, 1.55, d))
    head = mix(head, upper, step(1.98, 1.76, d + 1.1 * (0.60 - y)) * (y > mouth(d) - 0.002))

    # Behind the corner of the mouth the colours of the lower jaw run on; a fold leads towards the eye.
    head = mix(head, jaw_colour(d, np.clip((mouth(d) - y) / 0.17, 0, 1)), (y < mouth(d)) * (ring >= MOUTH_RING) * step(1.96, 1.84, d))
    head = mix(head, (26, 44, 48), 0.80 * line(d, y, [(1.78, 0.499), (1.90, 0.492), (1.965, 0.462)], 0.006))
    # The large nostril pit between beak and eye.
    head = mix(head, (22, 48, 74), 0.85 * step(1.15, 0.85, np.hypot((d - 1.925) / 0.040, (y - 0.592 + 0.35 * (d - 1.925)) / 0.024)) * (k > 1))

    # Relief: a bright cheek, the crease of the preopercle, the rim of the gill cover.
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    side = step(5.3, 4.8, k) * step(0.004, -0.012, y - edge)
    cover = d > np.interp(y, [0.285, 0.350, 0.480, 0.600, 0.700], [2.420, 2.462, 2.488, 2.490, 2.480])
    head *= (1 - 0.34 * side * step(5.0, 3.4, k) * cover * step(0.040, 0.008, crease))[..., None]
    head *= (1 - 0.13 * side * cover * step(0.13, 0.03, crease))[..., None]
    head = mix(head, (252, 253, 252), 0.50 * side * step(5.0, 3.4, k) * ~cover * step(0.045, 0.015, crease))
    head = mix(head, (222, 206, 160), 0.36 * step(GILL_RING - 0.34, GILL_RING - 0.12, ring) * step(3.0, 3.8, k))
    head *= (1 - 0.16 * step(GILL_RING - 0.10, GILL_RING - 0.02, ring) * side)[..., None]
    head *= (1 - 0.10 * line(d, y, [(2.56, 0.61), (2.72, 0.565), (2.86, 0.55)], 0.005) * side)[..., None]
    # The socket of the eye.
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (70, 96, 108), 0.62 * step(1.26, 1.06, away) * (k > 1.9))
    head = head * np.interp(k, EASING_AT, EASING)[..., None]
    return unclipped(head)


def jaw_colour(d, down):
    """Side of the lower jaw: `down` is 0 at the lip and 1 at the chin. Dark along the gape; its root is white below."""
    dark = ramp(down, [0.0, 0.18, 0.55, 1.0], [(26, 42, 42), (36, 58, 54), (54, 78, 70), (74, 96, 84)])
    pale = ramp(down, [0.30, 0.62, 1.0], [(204, 220, 226), (238, 245, 243), WHITE])
    reach = np.interp(d, [0.70, 1.10, 1.50, 1.82, 2.0], [1.30, 0.86, 0.48, 0.30, 0.22])
    return mix(dark, pale, step(reach - 0.10, reach + 0.12, down))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip, chin = (np.interp(d, [r[0] for r in JAW], [r[j] for r in JAW]) for j in (2, 3))
    down = np.clip((lip - y) / (lip - chin), 0, 1)
    colour = jaw_colour(d, down)
    colour = mix(colour, (128, 140, 126), 0.30 * (down < 0.22) * ((d * HEAD_DENSITY / 2 + 1) % 2 < 1) * step(0.35, 0.55, d) * step(1.65, 1.50, d))
    return unclipped(colour * np.interp(k, [1, 1.97, 2.03, 4], [1.0, 1.0, 1.05, 1.05])[..., None])


def paint_eye(attrs):
    """Silver iris with a breath of gold, dusky above, large black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.5, 0.95], [(250, 252, 250), (238, 242, 232), (200, 210, 200), (118, 140, 142)])
    colour = mix(colour, (150, 146, 104), 0.45 * step(0.64, 0.52, radius))
    colour = np.where((radius < 0.50)[..., None], (8, 10, 16), colour)
    colour = mix(colour, (38, 56, 66), 0.85 * step(0.86, 0.98, radius))
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (244, 248, 250), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.007):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_low_fin(m, front, dark):
    """Dorsal and anal fin; `front` is 0 at the first ray and 1 at the last."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(116, 148, 150), (128, 160, 160), (104, 136, 138)])
    colour = mix(colour, (58, 92, 100), dark * step(0.42, 0.10, front))
    colour = rays_of(m, colour, (70, 102, 108), 0.45)
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m):
    """Dusky blue-green, darkest at the fork and along the edges, silvery at its root."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(130, 164, 172), (104, 140, 150), (90, 124, 134), (60, 90, 100)])
    colour = rays_of(m, colour, (56, 86, 96), 0.45)
    rim = np.minimum(m.position, 1 - m.position)
    colour = mix(colour, (50, 80, 90), 0.65 * step(0.09, 0.02, rim))
    return colour, rounded(m) & (m.along >= 0)


def paint_paired(m, tone):
    """Pectoral and pelvic fins: dusky towards the tip, paler at the root. The pelvic fins slope like a roof and get far more light."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(182, 206, 210), (156, 184, 188), (124, 154, 160), (94, 124, 132)])
    colour = rays_of(m, colour, (88, 118, 126), 0.40)
    colour = mix(colour, (66, 96, 106), 0.55 * step(0.12, 0.04, m.position))
    return colour * tone, rounded(m)


FIN_PAINTERS = {"dorsal": lambda m: paint_low_fin(m, m.position, 0.75), "anal": lambda m: paint_low_fin(m, 1 - m.position, 0.35), "caudal": paint_caudal,
                "pectoral": lambda m: paint_paired(m, 1.1), "pelvic": lambda m: paint_paired(m, 0.72)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (100, 74, 74)), ("gills", (78, 58, 60))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    # The few long faces seen from afar cut across the curved outline of head and jaw on the texture, so the paint goes on beyond it there.
    below = alpha & (np.arange(HEIGHT) >= LAYOUT["head"][1] - 1)[:, None]
    wide, wide_alpha = paintkit.bleed(colour, below, 8)
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    head_rows, jaw_rows = slice(LAYOUT["head"][1], LAYOUT["jaw"][1]), slice(LAYOUT["jaw"][1], LAYOUT["jaw"][1] + 40)
    for rows, columns in ((head_rows, slice(0, LAYOUT["caudal"][0] - 2)), (jaw_rows, slice(0, LAYOUT["eye"][0] - 2))):
        colour[rows, columns], alpha[rows, columns] = wide[rows, columns], wide_alpha[rows, columns]
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hanging under the surface like a stick: the tail strokes a little, the pectoral fins scull.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("middle", 0.5, 0), ("rear", 1.6, 50), ("tail", 3.0, 110), ("caudal_fin", 5.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-4 + 11 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one and a half beats a second. The wave grows from the middle to the tail, the beak hardly moves.
    swim = animkit.Clip(0.6667, 20)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("middle", 3.5, 20), ("rear", 8.5, 75), ("tail", 12.0, 135), ("caudal_fin", 12.0, 180)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (12 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, s * 6, s * 2 * animkit.sine(phase, 1, 60)))
    clips["swim"] = swim

    # Fleeing: the whole tail whips, the fins lie on the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -2.5, 0), ("middle", 7.5, 20), ("rear", 12.5, 75), ("tail", 16.0, 135), ("caudal_fin", 16.0, 180)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (6, sign * 13, 0))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 16, 0))
    # Folding flattens the slope of their bases as well; the small turn lays them back on the body.
    dart.hold("dorsal_fin", "scale", (1, 0.6, 1)).hold("dorsal_fin", "rotation", (-3.4, 0, 0))
    dart.hold("anal_fin", "scale", (1, 0.7, 1)).hold("anal_fin", "rotation", (2.1, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two quick bursts in which head and tail lift and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.255 + 0.42 * max(0.0, -curl(phase)) + 0.13 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 6), ("middle", -10), ("rear", -14), ("tail", -14), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 5 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Snapping at and holding prey, played on top of the others, which also opens and closes it: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (18, 0, 0))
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
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        skin = SplitLoft()
        print("head", skin.head_size, "trunk", skin.trunk_size, "eye", EYE_SIZE)
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
