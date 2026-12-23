"""Sloane's viperfish (Chauliodus sloani): model, texture and animations.

    python tools/species/sloanes_viperfish.py            writes the three asset files
    python tools/species/sloanes_viperfish.py --layout   writes a texture that shows the layout instead

A fish of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the lower jaw to the
tips of the tail fin. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y` above the
entity's origin, with the tips of the pelvic fins at 0. Outline and head are measured on whole fish photographed
from the side with the mouth shut, the fins on two old plates, as nets tear them off: greatest depth 12 % of the
total length, edge of the gill cover at 13 %, dorsal fin from 23 %, pelvic fins at 40 %, anal fin from 79 %, tail
stalk 2.9 %. The mouth never closes altogether: the lower fangs pass outside the snout, and between the steep
upper jaw and the lower one a dark wedge stays open, before which all fangs show.

The head is a bone of its own. This fish throws it back to open the mouth, and the joint of the jaw comes forward
with it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "sloanes_viperfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 140       # texels per unit on the trunk and the fins: a texel is about 0.45 mm of fish
HEAD_DENSITY = 190
EYE_DENSITY = 260
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.50, 0.722, 0.232, 0.124),
    (0.95, 0.716, 0.230, 0.128),
    (1.35, 0.702, 0.243, 0.122),
    (1.70, 0.688, 0.260, 0.114),
    (2.30, 0.660, 0.294, 0.097),
    (2.95, 0.619, 0.354, 0.068),
    (3.35, 0.584, 0.408, 0.045),
    (3.55, 0.565, 0.436, 0.034),
    (3.66, 0.560, 0.442, 0.028),
])
JOINTS = (1.70, 2.30, 2.95, 3.55)       # body | middle | rear | tail | caudal fin
BONES = ("body", "middle", "rear", "tail", "caudal_fin")
# Cross-section of the trunk: for the points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. The facet between the last two is the black band of the belly,
# which carries both rows of light organs.
BODY_SHAPE = [(0.52, 0.050), (0.90, 0.265), (1.00, 0.500), (0.90, 0.735), (0.40, 0.965)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the edge of the upper jaw on the rings before the corner of the mouth; then comes the palate


def snout(*points):
    """A ring of the upper jaw, closed by the palate."""
    d, w, y = points[-1]
    return [*points, (d, w / 2, y), (d, 0.0, y)]


# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw, whose edge falls
# steeply from the snout to a corner far behind and below the eye. The flat between points 2 and 3 of rings 1 and 2 carries the eye.
HEAD = [
    snout((0.066, 0.000, 0.634), (0.068, 0.020, 0.630), (0.074, 0.032, 0.612), (0.084, 0.036, 0.590), (0.092, 0.032, 0.570)),
    snout((0.148, 0.000, 0.669), (0.148, 0.038, 0.661), (0.140, 0.064, 0.640), (0.146, 0.080, 0.524), (0.156, 0.076, 0.500)),
    snout((0.278, 0.000, 0.713), (0.278, 0.058, 0.702), (0.272, 0.088, 0.654), (0.270, 0.106, 0.510), (0.272, 0.102, 0.396)),
    [(0.385, 0.000, 0.728), (0.385, 0.066, 0.714), (0.388, 0.104, 0.650), (0.392, 0.127, 0.490), (0.396, 0.114, 0.300), (0.398, 0.060, 0.247), (0.400, 0.000, 0.236)],
    # the crease behind the cheek
    [(0.420, 0.000, 0.730), (0.422, 0.066, 0.716), (0.428, 0.103, 0.648), (0.437, 0.117, 0.486), (0.430, 0.107, 0.322), (0.424, 0.056, 0.246), (0.420, 0.000, 0.234)],
    # rounded rear edge of the gill cover
    [(0.462, 0.000, 0.729), (0.468, 0.070, 0.714), (0.498, 0.114, 0.642), (0.530, 0.135, 0.478), (0.502, 0.120, 0.336), (0.455, 0.062, 0.246), (0.440, 0.000, 0.230)],
]
STEP = (0.0, 0.003, 0.010, 0.014, 0.012, 0.005, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d):
    """Half ring of the trunk."""
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]])


# The flesh of the tail ends in a rounded edge between the rays.
FLESH = [(3.700, 0.566), (3.722, 0.550), (3.736, 0.528), (3.742, 0.501), (3.736, 0.474), (3.722, 0.452), (3.700, 0.436)]
STATIONS = (0.95, 1.35, *JOINTS)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    return [*head, shoulder, *(section(d) for d in STATIONS), np.array([(0.0, y, z(d)) for d, y in FLESH])]


MOUTH_RING, GILL_RING = 3, 5
FIRST = [GILL_RING + 2 + STATIONS.index(joint) for joint in JOINTS]     # the ring at each joint
NECK = np.array([0.0, 0.660, z(0.490)])     # the head turns about this point
JAW_PIVOT = np.array([0.0, 0.288, z(0.405)])
EYE = dict(d=0.207, y=0.583, radius=0.056)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"trunk": (2, 2), "glow": (10, 91), "head": (2, 114), "jaw": (106, 114), "tongue": (106, 160), "eye": (106, 190), "caudal": (200, 114), "pelvic": (262, 114),
          "dorsal": (262, 160), "pectoral": (326, 160), "anal": (360, 114), "adipose": (420, 114),
          "mouth": (150, 190), "gills": (162, 190), "throat": (150, 204), "fang": (182, 190), "thread": (190, 190), "lure": (200, 204), "organ": (212, 204)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the edge of the gill cover
FANG = (4, 20)      # texels of the picture every fang shows, root at the bottom
THREAD = (4, 40)    # the same for the long ray of the dorsal fin
GLOW_ROOM = 15      # texels between the upper and the lower edge of the strip of light organs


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


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    def midline(first, last, edge, tips, count):
        return [((d, float(edge(d))), tuple(tip)) for d, tip in zip(np.linspace(first, last, count), along_contour(tips, count))]
    dorsal = midline(0.930, 1.130, top, [(0.905, 0.990), (1.030, 0.975), (1.140, 0.915), (1.225, 0.810)], 7)
    adipose = midline(3.260, 3.400, top, [(3.385, 0.672), (3.450, 0.668), (3.470, 0.630), (3.450, 0.600)], 6)
    anal = midline(3.140, 3.420, bot, [(3.275, 0.215), (3.370, 0.240), (3.450, 0.305), (3.510, 0.360)], 11)
    base = [(3.690 + 0.035 * np.sin(np.pi * i / 14), y) for i, y in enumerate(np.linspace(0.560, 0.442, 15))]
    caudal = [(b, tuple(t)) for b, t in zip(base, along_contour(
        [(3.985, 0.745), (3.955, 0.685), (3.890, 0.590), (3.855, 0.505), (3.890, 0.415), (3.960, 0.310), (4.000, 0.240)], 15))]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.030, -0.030, 7), along_contour([(0.400, 0.050), (0.385, 0.000), (0.330, -0.050), (0.240, -0.080)], 7))]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.028, -0.028, 7), along_contour([(0.560, 0.085), (0.600, 0.030), (0.590, -0.030), (0.500, -0.090)], 7))]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 6], embed=0.05, pad=0.012),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.04, pad=0.010),
        "anal": Fin(anal[::-1], [0, 5, 10], embed=0.04, pad=0.012),
        "caudal": Fin(caudal[::-1], [0, 3, 7, 11, 14], embed=0.05, pad=0.012),
        "pectoral": Fin(pectoral, [0, 2, 4, 6], embed=0.03, pad=0.012),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.03, pad=0.012),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.106, 0.318, z(0.575)])
PECTORAL_ALONG = unit([0.42, -0.34, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.050, 0.268, z(1.610)])
PELVIC_ALONG = unit([0.26, -0.41, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, -0.60, 0]), PELVIC_ALONG))

# The long first ray of the dorsal fin, which arches over the head: (d, y, width).
RAY = [(0.930, 0.700, 0.030), (0.895, 0.960, 0.027), (0.820, 1.180, 0.025), (0.705, 1.370, 0.023), (0.560, 1.520, 0.021), (0.395, 1.625, 0.019), (0.220, 1.680, 0.017)]

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. A blade with a high, blunt chin in front.
JAW = [(0.000, 0.030, 0.418, 0.340), (0.050, 0.058, 0.396, 0.308), (0.210, 0.090, 0.338, 0.262), (0.420, 0.106, 0.296, 0.242)]
# Tongue and gill basket, a dark ridge in the lower jaw: d and height.
TONGUE = [(0.075, 0.400), (0.165, 0.452), (0.300, 0.372), (0.415, 0.300)]

# Fangs of the right side: the places (d, x, y) through which each runs, with its width there. The longest stand on the tip
# of the lower jaw and pass outside the snout up to the upper edge of the eye.
LOWER_FANG = [((0.030, 0.040, 0.385), 0.038), ((0.014, 0.054, 0.480), 0.031), ((0.028, 0.061, 0.578), 0.022), ((0.078, 0.062, 0.662), 0.010)]
UPPER_FANGS = [
    [((0.098, 0.034, 0.588), 0.030), ((0.048, 0.064, 0.424), 0.012)],
    [((0.150, 0.077, 0.516), 0.030), ((0.112, 0.092, 0.372), 0.012)],
    [((0.206, 0.091, 0.466), 0.026), ((0.180, 0.104, 0.352), 0.011)],
    [((0.256, 0.101, 0.420), 0.022), ((0.240, 0.112, 0.330), 0.010)],
]
SMALL_FANGS = [[((d, x, y), 0.020), ((d - 0.012, x + 0.004, y + high), 0.009)] for d, x, y, high in ((0.088, 0.064, 0.372, 0.070), (0.140, 0.074, 0.352, 0.055), (0.300, 0.094, 0.312, 0.045))]


def jaw_ring(d, w, lip, chin):
    return [(0, lip, z(d)), (w, lip, z(d)), (0.86 * w, chin + 0.30 * (lip - chin), z(d)), (0, chin, z(d))]


def blade(mesh, path, island, side, planes=2, fat=1.0):
    """A thin tapering spike: flat sheets along the path, one seen from the side and one seen from the front."""
    places = np.array([(x * side, y, z(d)) for (d, x, y), _ in path])
    widths = [w * fat for _, w in path]
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))])
    px, py = LAYOUT[island]
    wide, high = FANG if island == "fang" else THREAD
    ways = np.gradient(places, axis=0)
    for plane in range(planes):
        across = [unit(np.cross(way, (1, 0, 0))) if plane == 0 else np.array([1.0, 0, 0]) for way in ways]
        for i in range(len(places) - 1):
            points, uvs = [], []
            for j, end in ((i, -1), (i, 1), (i + 1, 1), (i + 1, -1)):
                points.append(places[j] + across[j] * end * widths[j] * (0.5 if plane == 0 else 0.32))
                uvs.append((px + wide / 2 + end * (wide / 2 - 0.6), py + 1 + (high - 2) * (1 - run[j] / run[-1])))
            mesh.add(points, uvs, outward=(side, 0.9, 0) if plane == 0 else (0, 0.4, -1), island=island, mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.47, 0))
    trunk = [model.bone("body", "root", middle(1.10))]
    head = model.bone("head", "body", NECK)
    jaw = model.bone("jaw", "head", JAW_PIVOT)
    for name, parent, joint in zip(BONES[1:], BONES, JOINTS):
        trunk.append(model.bone(name, parent, middle(joint)))
    model.bone("dorsal_fin_1", "body", (0, 0.705, z(0.930)))
    model.bone("dorsal_fin_2", "tail", (0, top(3.260), z(3.260)))
    model.bone("anal_fin", "tail", (0, bot(3.140), z(3.140)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    for name in ("head", *BONES[:-1]):
        model.bone(f"{name}_glow", name, model.bones[name].pivot)
    model.bone("lure_glow", "dorsal_fin_1", (0, RAY[-1][1], z(RAY[-1][0])))

    loft = SplitLoft()
    left = np.array([-1, 1, 1])

    def patch(name, size=PATCH):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + size - 1.5, py + 1.5), (px + size - 1.5, py + size - 1.5), (px + 1.5, py + size - 1.5)]

    def axis(i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < MOUTH_RING and k >= LIP:
            continue        # the palate, below
        if i == GILL_RING:              # the edge of the gill cover
            head.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh = head if i < GILL_RING else trunk[sum(i >= first for first in FIRST)]
            mesh.add(points, flat, inside=axis(i, points), island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # The palate, vaulted a little, and the point of the snout.
    for front, back in zip(loft.rings, loft.rings[1:MOUTH_RING + 1]):
        head.add([front[LIP], back[LIP], back[LIP] * left, front[LIP] * left], patch("mouth"), outward=(0, -1, -0.5), island="mouth")
    tip = loft.rings[0]
    head.add([tip[1], tip[3], tip[3] * left, tip[1] * left], [loft.flat[0][j] + (1, 0) for j in (1, 3, 3, 1)], outward=(0, 0, -1), island="head", mirrored=True)
    head.add([tip[3], tip[4], tip[4] * left, tip[3] * left], [loft.flat[0][j] + (1, 0) for j in (3, 4, 4, 3)], outward=(0, 0, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It shows the skin that lies over it.
    around = (0, 2, 3, 4, 6)
    for index, mesh in zip(FIRST, trunk[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.02 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, reach)
        for k, m in zip(around, around[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[m], front[m])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][m], loft.flat[index][m] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # The throat: a dark plug that stays with the body and shows between gill cover and shoulder when the head is thrown back.
    shoulder = loft.rings[GILL_RING + 1]
    rear = (shoulder - (0, 0.47, 0)) * (0.90, 0.95, 1) + (0, 0.47, 0.01)
    front = np.array([(x, y, z(d)) for d, x, y in ((0.36, 0.0, 0.66), (0.36, 0.05, 0.65), (0.34, 0.070, 0.60), (0.31, 0.078, 0.48), (0.265, 0.046, 0.342), (0.25, 0.03, 0.320), (0.25, 0.0, 0.315))])
    for k, m in zip(around, around[1:]):
        px, py = LAYOUT["throat"]
        uvs = [(px + 1 + u, py + 1 + (k + v) * 3.4) for u, v in ((0, 0), (26, 0), (26, m - k), (0, m - k))]
        for side in (1, -1):
            trunk[0].add([p * (side, 1, 1) for p in (front[k], rear[k], rear[m], front[m])], uvs, inside=(0, 0.48, z(0.44)), island="throat", mirrored=True)

    trunk[0].add([front[2], front[4], front[4] * left, front[2] * left], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # Lower jaw: a blade of its own, so that the mouth can open.
    chin = Loft([jaw_ring(*ring) for ring in JAW], HEAD_DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads(sectors=(1, 2)):
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    jaw.add([front[1], front[2], front[2] * left, front[1] * left], [chin.flat[0][j] + chin_corner + (shift, 0) for j, shift in ((1, 1), (2, 1), (2, 3), (1, 3))],
            outward=(0, 0, -1), island="jaw", mirrored=True)
    jaw.add([front[2], front[3], front[2] * left], [chin.flat[0][j] + chin_corner + (1, 0) for j in (2, 3, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)
    # The floor of the mouth rises to the ridge of the tongue, seen from the side as the dark ground behind the fangs.
    lips = [ring[1] for ring in chin.rings]
    jaw.add([lips[0], lips[1], lips[1] * left, lips[0] * left], patch("mouth"), outward=(0, 1, 0), island="mouth")
    ridge = [np.array([0.0, y, z(d)]) for d, y in TONGUE]

    def on_tongue(p, up):
        px, py = LAYOUT["tongue"]
        return px + 1 + (p[2] - z(0.04)) * 100, py + 1 + 24 * (1 - up)

    def ground(d):
        """A point on the inner edge of the lip."""
        w, lip = (np.interp(d, [r[0] for r in JAW], [r[j] for r in JAW]) for j in (1, 2))
        return np.array([0.94 * w, lip - 0.004, z(d)])
    foot = [ground(d) for d in (0.050, 0.165, 0.300, 0.415)]
    for i in range(3):
        for side in (1, -1):
            jaw.add([p * (side, 1, 1) for p in (foot[i], foot[i + 1], ridge[i + 1], ridge[i])], [on_tongue(foot[i], 0), on_tongue(foot[i + 1], 0), on_tongue(ridge[i + 1], 1), on_tongue(ridge[i], 1)],
                    outward=(side, 0.6, 0), island="tongue", mirrored=side < 0, attrs=[(foot[i][2], 0), (foot[i + 1][2], 0), (ridge[i + 1][2], 1), (ridge[i][2], 1)])
    jaw.add([foot[0], ridge[0], foot[0] * left], patch("mouth")[:3], outward=(0, 0.3, -1), island="mouth")

    # Eyes: a low eight-sided dome on the flat below the brow, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal

    def on_cheek(d, y):
        """The point of the flat round the eye at this place."""
        spot = np.array([0.0, y, z(d)])
        spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
        return spot
    spot = on_cheek(EYE["d"], EYE["y"])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, 0.000) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.018) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fangs. They count apart from the rest, and none may be thinner than a pixel at the size a player sees.
    for side in (1, -1):
        blade(jaw, LOWER_FANG, "fang", side)
        for fang in UPPER_FANGS:
            blade(head, fang, "fang", side)
        for fang in SMALL_FANGS:
            blade(jaw, fang, "fang", side, planes=1)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")
    ray = [((d, 0.0, y), w) for d, y, w in RAY]
    blade(model.mesh("dorsal_fin_1"), ray, "thread", 1)

    # Light organs: a strip along the band of the belly for both rows, one organ under the eye, the lure at the end of the long ray.
    def lights(mesh, stations, away):
        for a, b in zip(stations, stations[1:]):
            points, uvs = [], []
            for i, share, row in ((a, 0.0, 0), (b, 0.0, 0), (b, 1.0, 1), (a, 1.0, 1)):
                high, low = loft.rings[i][4], loft.rings[i][5]
                out = unit((high[1] - low[1], low[0] - high[0] if low[0] > high[0] else -(high[0] - low[0]), 0))
                points.append(high + share * (low - high) + away * out)
                uvs.append((LAYOUT["glow"][0] + 2 + (points[-1][2] - z(0.5)) * DENSITY, LAYOUT["glow"][1] + 1 + GLOW_ROOM * row))
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(side, -0.6, 0), island="glow", mirrored=side < 0)
    ends = [GILL_RING + 1, *FIRST]
    for name, a, b in zip(BONES, ends, ends[1:]):
        lights(model.mesh(f"{name}_glow"), list(range(a, b + 1)), 0.016)
    px, py = LAYOUT["organ"]
    for side in (1, -1):
        organ = on_cheek(0.226, 0.500) + 0.016 * normal
        corners = [organ + 0.018 * (a * back + b * up) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        model.mesh("head_glow").add([p * (side, 1, 1) for p in corners], [(px + u, py + v) for u, v in ((0.1, 0.1), (3.9, 0.1), (3.9, 3.9), (0.1, 3.9))],
                                    outward=(side, 0, 0), island="organ", mirrored=side < 0)
    end = np.array([0.0, RAY[-1][1], z(RAY[-1][0])])
    px, py = LAYOUT["lure"]
    for flat in ((0, 0, 1.0), (1.0, 0, 0)):
        corners = [end + 0.036 * (a * np.array(flat) + b * np.array([0, 1.0, 0])) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        model.mesh("lure_glow").add(corners, [(px + u, py + v) for u, v in ((0.1, 0.1), (5.9, 0.1), (5.9, 5.9), (0.1, 5.9))],
                                    outward=(flat[2], 0.2, -flat[0]), island="lure", mirrored=flat[0] > 0)

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.014)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"head": (0, GILL_RING)}, mouth=0, lip=LIP, eye=eye, tolerance=FAR_TOLERANCE)
    edge = np.array([(ring[LIP][0], ring[LIP][2]) for ring in HEAD[:MOUTH_RING + 1]])
    far = model.far["head"]
    # What would be the palate is replaced by a plain one.
    far.faces = [f for f in far.faces if any(p[2] - z(0) > edge[-1, 0] + 1e-6 or p[1] > np.interp(p[2] - z(0), *edge.T) + 1e-6 for p in f.points)]
    far.add([loft.rings[0][LIP], loft.rings[MOUTH_RING][LIP], loft.rings[MOUTH_RING][LIP] * left, loft.rings[0][LIP] * left], patch("mouth"), outward=(0, -1, -0.5), island="mouth")
    model.add_far(loft, np.zeros(2), {name: (a, b) for name, a, b in zip(BONES, [*ends, len(loft.rings) - 1][:-1], [*ends, len(loft.rings) - 1][1:])},
                  mouth=0, lip=LIP, eye=[], keep=("caudal",), tolerance=FAR_TOLERANCE)
    shoulder = loft.rings[GILL_RING + 1]
    for face in model.far["body"].faces:    # no gap in place of the edge of the gill cover, which is left out
        face.points = [(x, y, pz - 0.03) if any(np.allclose((abs(x), y, pz), p) for p in shoulder) else (x, y, pz) for x, y, pz in face.points]
    small = model.far["jaw"] = Mesh()
    b = chin.rings[-1]
    for side in (1, -1):
        for k, m in ((1, 2), (2, 3)):
            small.add([p * (side, 1, 1) for p in (chin.rings[0][k], b[k], b[m], chin.rings[0][m])], [chin.flat[i][j] + chin_corner for i, j in ((0, k), (3, k), (3, m), (0, m))],
                      outward=(side, -0.5 * (k == 2), 0), island="jaw", mirrored=True)
        small.add([p * (side, 1, 1) for p in (foot[0], foot[-1], ridge[1])], [on_tongue(foot[0], 0), on_tongue(foot[-1], 0), on_tongue(ridge[1], 1)], outward=(side, 0.6, 0), island="tongue", mirrored=True)
        blade(small, [LOWER_FANG[0], LOWER_FANG[-1]], "fang", side, planes=1, fat=1.5)
        for fang in UPPER_FANGS[:2]:
            blade(far, fang, "fang", side, planes=1, fat=1.4)
    for name in ("pectoral", "pelvic"):
        for side in ("right", "left"):
            mesh = model.far[f"{name}_{side}"] = Mesh()
            whole = model.mesh(f"{name}_{side}").faces
            first, last = whole[0], whole[-1]
            fin = parts[name]
            along, across, origin = (PECTORAL_ALONG, PECTORAL_ACROSS, PECTORAL_ORIGIN) if name == "pectoral" else (PELVIC_ALONG, PELVIC_ACROSS, PELVIC_ORIGIN)
            quad = [fin.inner[0], fin.inner[6], fin.outer[6], fin.outer[0]]
            flip = (1, 1, 1) if side == "right" else (-1, 1, 1)
            mesh.add([(origin + p * along + q * across) * flip for p, q in quad], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in quad], outward=np.array([1, 0.2, 0]) * flip, island=name, mirrored=True)
    ray_far = model.far["dorsal_fin_1"] = Mesh()
    ray_far.faces += [f for f in model.mesh("dorsal_fin_1").faces if f.island == "dorsal"]
    blade(ray_far, [ray[0], ray[2], ray[4], ray[6]], "thread", 1, planes=1, fat=1.5)
    for name, a, b in zip(BONES, ends, ends[1:]):
        lights(model.far.setdefault(f"{name}_glow", Mesh()), [a, b], 0.030)
    return model, parts


FAR_TOLERANCE = 0.0055

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLACK = (15, 16, 20)
SCALES = 17.5       # to the unit, so that one takes eight texels, and so does the distance between two light organs
ROWS = (0.150, 0.720)   # share of the girth between which the five rows of large scales lie
# How each facet is lifted or lowered, from the back (0) to the belly (6): form without light from one side.
EASING_AT = [0.0, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 6.0]
EASING = [1.00, 1.04, 0.92, 0.88, 0.96, 1.00, 1.04, 1.00, 1.00, 1.05]


def honeycomb(u, v):
    """Six-sided cells standing on a point, one unit wide, their rows one unit apart: distance from the edge (0 to 0.5), the cell
    and the place in it. Their middles are shifted a little, so that no two cells are alike."""
    u = u * 1.1547
    best, second = np.full(u.shape, 9.0), np.full(u.shape, 9.0)
    cell = np.zeros((*u.shape, 2))
    inside = np.zeros((*u.shape, 2))
    row = np.floor(v)
    for r in (-1, 0, 1):
        for c in (-1, 0, 1):
            y = row + r + 0.5
            shift = 0.5 * (np.mod(row + r, 2))
            i = np.floor(u / 1.1547 - shift) + c
            x = (i + shift + 0.5) * 1.1547
            x = x + 0.34 * (paintkit.cell_random(i, row + r, 41) - 0.5)
            y = y + 0.26 * (paintkit.cell_random(i, row + r, 42) - 0.5)
            dist = np.hypot(u - x, v - y)
            closer = dist < best
            second = np.where(closer, best, np.minimum(second, dist))
            cell = np.where(closer[..., None], np.stack([i, row + r], axis=-1), cell)
            inside = np.where(closer[..., None], np.stack([u - x, v - y], axis=-1), inside)
            best = np.where(closer, dist, best)
    return (second - best) / 2, cell, inside


def paint_trunk(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # Ground: blackish back, a flank that turns from dark steel to cool silver on its way down, black belly.
    colour = ramp(t, [0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.725, 0.755, 0.90, 1.00],
                  [(32, 36, 44), (34, 39, 48), (42, 50, 64), (62, 76, 98), (100, 119, 146), (156, 184, 216), (184, 210, 238), (27, 26, 34), (28, 26, 36), (42, 39, 50)])

    # The silver is one broken sheen: patches along the body, single scales that flash or stay dull, and flecks within them.
    v = (t - ROWS[0]) / (ROWS[1] - ROWS[0]) * 5
    rim, cell, place = honeycomb(d * SCALES + 0.35 * noise(d * 5, t * 6, 51), v)
    on = step(-0.15, 0.10, v) * step(5.12, 4.95, v)
    low = step(0.6, 4.2, v)
    tone, hue = (paintkit.cell_random(cell[..., 0], cell[..., 1], seed) for seed in (3, 4))
    patch = noise(d * 3.1, t * 4, 5)
    fleck = noise(d * 80, t * 44 * np.interp(d, [1.5, 3.6], [1.0, 0.45]), 52)
    shine = 0.34 * patch + 0.26 * tone + 0.40 * fleck
    lit = colour * (0.50 + 0.18 * low + (0.90 - 0.25 * low) * shine)[..., None]
    lit = mix(lit, (212, 234, 252), (0.14 + 0.76 * low) * step(0.56 - 0.12 * low, 0.70 - 0.12 * low, shine))
    glint = step(0.30, 0.55, shine) * (0.35 + 0.65 * low)
    lit = mix(lit, (120, 190, 204), 0.40 * glint * step(0.72, 0.80, 0.7 * hue + 0.3 * patch))               # blue-green
    lit = mix(lit, (206, 172, 204), 0.36 * glint * step(0.27, 0.19, 0.7 * hue + 0.3 * patch))               # pink
    lit = mix(lit, (134, 136, 104), 0.22 * step(0.55, 0.90, noise(d * 1.7 + 7, t * 3, 8)) * (1 - low))      # bronze, high up
    # The edge of a scale is only a darker tone of its own, and gets lost here and there.
    size = np.interp(d, [0.5, 2.0, 3.0, 3.6], [1.0, 1.0, 0.75, 0.35])      # the scales get too small to draw
    edge = step(0.13, 0.04, rim) * size * np.interp(noise(d * 7, t * 9, 53), [0.25, 0.65], [0.35, 1.0])
    lit = lit * (1 - 0.27 * edge)[..., None]
    colour = mix(colour, lit, on)

    colour = colour * np.interp(k, EASING_AT, EASING)[..., None]
    # Shadow under the edge of the gill cover.
    behind = ring - (GILL_RING + 1)
    colour = colour * (1 - 0.45 * step(0.16, 0.02, behind) * step(0.6, 1.6, k))[..., None]
    # The stalk of the tail is dark, and black at its end.
    colour = mix(colour, (38, 40, 50), 0.60 * step(3.15, 3.60, d) * step(0.10, 0.25, t))
    return mix(colour, (20, 20, 26), 0.75 * step(3.60, 3.70, d))


def line(d, y, points, half, soft=0.006):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# The bony window of the cheek between eye, upper jaw and gill cover.
CHEEK = [(0.268, 0.500), (0.282, 0.590), (0.312, 0.652), (0.385, 0.664), (0.422, 0.620), (0.432, 0.480), (0.418, 0.360), (0.396, 0.336)]
JAW_EDGE = [(ring[LIP][0], ring[LIP][2]) for ring in HEAD[:MOUTH_RING + 1]]


def within(px, py, polygon):
    """Whether points lie in a polygon."""
    inside = np.zeros(px.shape, bool)
    for (ax, ay), (bx, by) in zip(polygon, [*polygon[1:], polygon[0]]):
        inside ^= ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / ((by - ay) or 1e-9) + ax)
    return inside


def paint_head(mask, attrs):
    """Dark skull and jaw, a pale blue-grey cheek in a silver frame, the dark gill cover behind it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    head = ramp(y, [0.24, 0.32, 0.45, 0.60, 0.68, 0.73], [(26, 25, 32), (34, 33, 42), (52, 54, 66), (56, 60, 74), (44, 46, 58), (36, 38, 48)])
    head = mix(head, (84, 78, 98), 0.40 * step(0.50, 0.80, noise(d * 22, y * 22, 11)))
    # The gill cover: darker behind the cheek, with a lighter rim.
    cover = step(MOUTH_RING + 0.7, MOUTH_RING + 1.0, ring)
    head = mix(head, (40, 38, 50), 0.70 * cover * (k > 1))
    head = mix(head, (108, 112, 134), 0.70 * step(GILL_RING - 0.30, GILL_RING - 0.12, ring) * step(1.4, 2.2, k) * step(5.2, 4.4, k))
    # The cheek.
    frame = paintkit.polyline_distance(d, y, [*CHEEK, CHEEK[0]])[0]
    window = within(d, y, CHEEK)
    silver = mix(np.full_like(head, (150, 168, 188)), (196, 210, 224), step(0.45, 0.75, noise(d * 60, y * 60, 12)))
    pane = ramp(y, [0.36, 0.50, 0.65], [(98, 112, 134), (112, 130, 156), (90, 104, 128)])
    head = mix(head, mix(pane, silver, 0.85 * step(0.036, 0.014, frame + 0.012 * (noise(d * 45, y * 45, 13) - 0.5))), window)
    head = mix(head, (26, 26, 34), 0.75 * ~window * step(0.018, 0.008, frame) * step(1.6, 2.0, k))
    # The edge of the upper jaw: a pale bar from the snout to the corner of the mouth.
    edge = paintkit.polyline_distance(d, y, JAW_EDGE)[0]
    head = mix(head, (30, 28, 36), 0.7 * step(0.044, 0.032, edge) * (d < 0.40) * ~window)
    head = mix(head, (124, 122, 138), 0.85 * step(0.028, 0.018, edge) * (d < 0.42))
    # Snout: the small dark knob on its tip.
    head = mix(head, (34, 30, 38), 0.7 * step(0.125, 0.095, d) * step(0.575, 0.592, y))
    # The socket of the eye.
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (18, 20, 28), 0.85 * step(1.40, 1.14, away) * (k > 1.5))
    return head * np.interp(k, EASING_AT, EASING)[..., None]


def paint_jaw(attrs):
    """Side of the lower jaw: a pale, half transparent bone between dark lines."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip, chin = (np.interp(d, [r[0] for r in JAW], [r[j] for r in JAW]) for j in (2, 3))
    down = np.clip((lip - y) / (lip - chin), 0, 1)
    colour = ramp(down, [0.0, 0.10, 0.24, 0.45, 0.64, 0.74, 1.0], [(152, 146, 158), (140, 134, 148), (104, 98, 112), (94, 88, 102), (112, 106, 122), (50, 46, 58), (32, 30, 40)])
    colour = mix(colour, (112, 84, 96), 0.45 * step(0.10, 0.02, d))
    colour = mix(colour, (52, 48, 60), 0.55 * step(0.55, 0.80, noise(d * 26, y * 30, 21)) * (down < 0.7))
    return mix(colour, (30, 28, 36), 0.75 * step(0.34, 0.41, d))


def paint_tongue(attrs):
    """Dark red-brown, with the paler arches of the gills standing on it."""
    d, up = attrs[..., 0] + LENGTH / 2, attrs[..., 1]
    colour = ramp(up, [0.0, 0.5, 1.0], [(22, 16, 22), (38, 24, 32), (56, 36, 44)])
    return mix(colour, (78, 52, 60), 0.6 * (np.mod(d * 100, 5) < 1.6) * (up > 0.25) * (up < 0.85))


def paint_eye(attrs):
    """Large black pupil with a blue depth in a silver-blue ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, 0.0, 0.95], [(214, 236, 244), (172, 206, 226), (112, 146, 176)])
    colour = np.where((radius < 0.68)[..., None], mix(np.full_like(colour, (10, 12, 20)), (34, 52, 86), 0.8 * step(0.1, -0.6, b)), colour)
    colour = mix(colour, (30, 40, 58), 0.90 * step(0.90, 0.99, radius))
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.10)[..., None], (236, 246, 252), colour)
    return colour, radius <= EYE_RIM


def paint_fin(m, membrane, ray, solid, thickness=0.0045):
    """Clear membrane between pale rays; beyond `solid` of their length the rays stand free."""
    colour = ramp(m.along, [0.0, 0.35, 1.0], [np.array(membrane) * 0.62, np.array(membrane), np.array(membrane) * 1.12])
    on_ray = m.ray < thickness
    colour = mix(colour, ray, 0.85 * on_ray)
    notch = 1 - (1 - solid) * np.sin(np.pi * m.across) ** 0.7
    return colour, m.inside & (m.along <= 1) & ((m.along <= notch) | (on_ray & (m.along <= 1)))


PALE = (164, 172, 182)
FIN_PAINTERS = {
    "dorsal": lambda m: paint_fin(m, (108, 116, 130), PALE, 0.72),
    "adipose": lambda m: paint_fin(m, (92, 100, 114), (126, 134, 148), 0.96),
    "anal": lambda m: paint_fin(m, (108, 116, 130), PALE, 0.78),
    "caudal": lambda m: paint_fin(m, (108, 116, 130), PALE, 0.84),
    "pectoral": lambda m: paint_fin(m, (108, 116, 130), (150, 158, 170), 0.88, 0.0056),
    "pelvic": lambda m: paint_fin(m, (92, 100, 112), (128, 136, 147), 0.84, 0.0056),
}


def stamp(colour, alpha, name, rows, palette):
    """A tiny picture written out in letters."""
    px, py = LAYOUT[name]
    for j, row in enumerate(rows):
        for i, letter in enumerate(row):
            if letter != ".":
                colour[py + j, px + i], alpha[py + j, px + i] = palette[letter], True


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("tongue", lambda mask, attrs: paint_tongue(attrs))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (34, 22, 28)), ("gills", (34, 24, 30))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    # The throat: dark flesh with the bows of the gills.
    px, py = LAYOUT["throat"]
    for i in range(28):
        for j in range(22):
            bow = (i + abs(j - 9) // 2) % 6
            colour[py + j, px + i], alpha[py + j, px + i] = np.array([(66, 34, 40), (54, 28, 34), (34, 20, 26), (28, 17, 22), (34, 20, 26), (50, 26, 32)][bow]) * (1 - 0.012 * j), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # Fangs and the long ray: glassy, a little darker at the root.
    for name, (wide, high), tones in (("fang", FANG, [(150, 142, 154), (206, 210, 220), (246, 250, 254)]), ("thread", THREAD, [(112, 118, 130), (164, 172, 182), (196, 204, 214)])):
        px, py = LAYOUT[name]
        along = ramp(np.linspace(1, 0, high), [0.0, 0.3, 1.0], tones)
        colour[py:py + high, px:px + wide], alpha[py:py + high, px:px + wide] = along[:, None], True
        colour[py:py + high, px + wide - 1] *= 0.86
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]

    # Light organs: nothing but the dots. One for each scale and row, the lower row finer.
    palette = {"W": (226, 232, 255), "V": (150, 136, 255), "B": (96, 84, 226)}
    px, py = LAYOUT["glow"]
    last = int((JOINTS[-1] - 0.5) * DENSITY)
    for i in range(6, last, 8):
        for rows, down in ((("VWV", "BVB"), 1), ((".W", ".V"), 13)):
            for j, row in enumerate(rows):
                for c, letter in enumerate(row):
                    if letter != ".":
                        colour[py + down + j, px + i + c], alpha[py + down + j, px + i + c] = palette[letter], True
    stamp(colour, alpha, "organ", (".VV.", "VWWV", "VWVV", ".VB."), {"W": (222, 206, 255), "V": (164, 116, 255), "B": (112, 72, 220)})
    stamp(colour, alpha, "lure", ("..VV..", ".VWWV.", "VWWWWV", "VWWWWV", ".VWWV.", "..BB.."), palette)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

GAPE_HEAD, GAPE_JAW = 27, 62    # degrees: the head thrown back, and the lower jaw against the head


def animations():
    clips = {}

    # Hanging in the dark water, the head a little lower: a breath of movement in tail and pectoral fins.
    idle = animkit.Clip(4.0, 64)
    idle.rotate("root", lambda phase: (8 + 0.7 * animkit.sine(phase, 1, 40), 0, 0))
    animkit.yaw_wave(idle, [("middle", 0.5, 0), ("rear", 1.0, 40), ("tail", 1.8, 80), ("caudal_fin", 3.4, 125)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 80), s * 6 * animkit.sine(phase, 1, l), s * 4 * animkit.sine(phase, 1, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (1.5 * animkit.sine(phase, 1, l), 0, s * 2 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("dorsal_fin_1", lambda phase: (2.5 * animkit.sine(phase, 1, 20), 0, 1.5 * animkit.sine(phase, 1, 110)))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one slow beat a second, eel-like in the rear half; the head keeps still and the long ray streams back.
    swim = animkit.Clip(1.0, 28)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("middle", 5.0, 20), ("rear", 8.5, 65), ("tail", 11.5, 115), ("caudal_fin", 14.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (10 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, s * 5, s * 2 * animkit.sine(phase, 1, 60)))
    swim.rotate("dorsal_fin_1", lambda phase: (-24 + 2 * animkit.sine(phase, 1, 60), 0, 2.5 * animkit.sine(phase, 1, 30)))
    clips["swim"] = swim

    # Fleeing: the whole tail whips, the fins lie on the body, and the dorsal fin with its ray is laid back.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("middle", 8.0, 20), ("rear", 12.0, 65), ("tail", 15.0, 115), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (14, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, 0))
    dart.hold("dorsal_fin_1", "rotation", (-100, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.6, 1)).hold("anal_fin", "scale", (1, 0.7, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two quick bursts in which head and tail lift and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.335 + 0.20 * max(0.0, -curl(phase)) + 0.07 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("middle", -11), ("rear", -13), ("tail", -14), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (22 + 8 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (18, -sign * 20, 0))
    flop.hold("dorsal_fin_1", "rotation", (-70, 0, 0))
    clips["flop"] = flop

    # Snapping at and holding prey, played on top of the others, which also opens and closes it: the head goes back, the jaw drops.
    gape = animkit.Clip(1.0, 4)
    gape.hold("head", "rotation", (-GAPE_HEAD, 0, 0)).hold("jaw", "rotation", (GAPE_JAW, 0, 0))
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
    if count.max() > 1:
        ys, xs = np.nonzero(count > 1)
        raise AssertionError(f"{len(ys)} texels are claimed by two parts, between {xs.min()},{ys.min()} and {xs.max()},{ys.max()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    fangs = sum(face.island == "fang" for face in fish.faces())
    print(f"{len(fish.faces()) - fangs} faces and {fangs} for the fangs, {fish.far_faces()} from afar")
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        skin = SplitLoft()
        print("head", skin.head_size, "trunk", skin.trunk_size, "eye", EYE_SIZE)
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
