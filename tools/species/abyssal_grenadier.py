"""Abyssal grenadier (Coryphaenoides armatus): model, texture and animations.

    python tools/species/abyssal_grenadier.py            writes the three asset files
    python tools/species/abyssal_grenadier.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline, the head, the lateral line and the places of the fins
are measured from a scientific drawing of the species with a scale; the width, the spread of the fins and
the colours come from photographs of living fish on the sea floor. The drawing shows the fins of a dead
fish, folded; here they stand as they do in life.

The tail is a rat's: it tapers to a point, with a fringe above, a much taller anal fin below and hardly a
tail fin. It bends in four places. The two long fins bend with it: each bone carries its own piece, cut at
the joints. The pieces are flat and lie in the plane the joints turn in, so their edges stay together.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "abyssal_grenadier"
WIDTH, HEIGHT = 512, 256
DENSITY = 61        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 100
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Deepest under the first
# dorsal fin; behind the belly the lower edge rises towards an almost straight back.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.08, 1.720, 0.440, 0.540),
    (1.50, 1.865, 0.375, 0.590),
    (2.15, 1.960, 0.225, 0.640),
    (2.75, 1.960, 0.200, 0.610),
    (3.30, 1.930, 0.215, 0.520),
    (4.10, 1.855, 0.610, 0.385),
    (4.90, 1.765, 0.865, 0.270),
    (5.70, 1.705, 0.990, 0.190),
    (6.50, 1.685, 1.145, 0.140),
    (7.20, 1.690, 1.325, 0.112),
    (7.95, 1.700, 1.480, 0.084),
    (8.70, 1.685, 1.565, 0.054),
    (9.32, 1.650, 1.590, 0.026),
])
JOINTS = (3.30, 4.90, 6.50, 7.95, 9.32)     # body | rear | tail | tail_2 | tail_3 | caudal fin
BONES = ("body", "rear", "tail", "tail_2", "tail_3", "caudal_fin")
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Rounded in front; behind the belly the body is pressed
# flat and thinnest along the anal fin. The hind part, which is thin, does with fewer points.
FRONT_SHAPE = np.array([(0.40, 0.022), (0.73, 0.095), (0.93, 0.230), (1.00, 0.440), (0.93, 0.665), (0.72, 0.860), (0.38, 0.972)])
TRUNK_SHAPE = np.array([(0.38, 0.028), (0.72, 0.110), (0.94, 0.250), (1.00, 0.430), (0.88, 0.655), (0.62, 0.845), (0.31, 0.965)])
HIND_SHAPE = np.array([(0.56, 0.065), (0.93, 0.230), (1.00, 0.440), (0.80, 0.700), (0.42, 0.920)])
POINTS, HIND_POINTS = 9, 7      # of a half ring
WIDEST, HIND_WIDEST = 4, 3      # index of the widest point: the texture is anchored there
LIP = 5                         # index of the edge of the upper lip in front of the corner of the mouth; the points after it are the palate
MOUTH_CORNER = 0.56

# The head, ring by ring: d, half width x and height y of every point, from the crown to the throat. The snout is a
# blunt wedge that juts out over the mouth; a ridge runs from it under the eye to the gill cover (point 4). Below the
# eye ridge (point 2) the side of the head is a flat facet that carries the large eye.
HEAD = [
    [(0.012, 0.000, 1.085), (0.014, 0.032, 1.080), (0.012, 0.056, 1.064), (0.000, 0.070, 1.038), (0.000, 0.070, 1.004), (0.014, 0.056, 0.976), (0.018, 0.036, 0.966), (0.020, 0.018, 0.962), (0.020, 0.000, 0.962)],
    [(0.110, 0.000, 1.172), (0.110, 0.082, 1.163), (0.110, 0.146, 1.128), (0.110, 0.190, 1.050), (0.110, 0.200, 0.955), (0.110, 0.180, 0.875), (0.110, 0.120, 0.858), (0.110, 0.060, 0.852), (0.110, 0.000, 0.850)],
    [(0.220, 0.000, 1.265), (0.220, 0.112, 1.255), (0.220, 0.196, 1.212), (0.220, 0.262, 1.075), (0.220, 0.288, 0.910), (0.220, 0.262, 0.752), (0.220, 0.174, 0.745), (0.220, 0.087, 0.742), (0.220, 0.000, 0.742)],
    [(0.380, 0.000, 1.378), (0.380, 0.145, 1.366), (0.380, 0.246, 1.315), (0.380, 0.322, 1.105), (0.380, 0.362, 0.885), (0.380, 0.336, 0.714), (0.380, 0.220, 0.722), (0.380, 0.110, 0.724), (0.380, 0.000, 0.724)],
    [(0.560, 0.000, 1.468), (0.560, 0.178, 1.453), (0.560, 0.303, 1.387), (0.560, 0.392, 1.150), (0.560, 0.436, 0.900), (0.560, 0.412, 0.688), (0.560, 0.330, 0.585), (0.560, 0.180, 0.525), (0.560, 0.000, 0.510)],
    [(0.880, 0.000, 1.622), (0.880, 0.215, 1.600), (0.880, 0.372, 1.508), (0.880, 0.470, 1.285), (0.880, 0.520, 1.010), (0.870, 0.500, 0.760), (0.820, 0.402, 0.590), (0.780, 0.212, 0.508), (0.760, 0.000, 0.490)],
    [(1.200, 0.000, 1.762), (1.200, 0.240, 1.734), (1.200, 0.420, 1.620), (1.210, 0.535, 1.385), (1.220, 0.590, 1.070), (1.180, 0.558, 0.780), (1.080, 0.440, 0.570), (0.980, 0.228, 0.470), (0.930, 0.000, 0.452)],
    [(1.480, 0.000, 1.862), (1.490, 0.256, 1.828), (1.500, 0.450, 1.704), (1.545, 0.582, 1.450), (1.560, 0.636, 1.110), (1.490, 0.600, 0.790), (1.330, 0.466, 0.545), (1.170, 0.240, 0.436), (1.080, 0.000, 0.420)],
]
STEP = (0.0, 0.0, 0.008, 0.042, 0.052, 0.050, 0.036, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def head_top(d):
    """The profile of the head from the snout to the nape."""
    return np.interp(d, [ring[0][0] for ring in HEAD], [ring[0][2] for ring in HEAD])


def mouth(d):
    """Height of the edge of the upper lip, and in front of the mouth that of the underside of the snout."""
    return np.interp(d, [0.0, 0.110, 0.220, 0.380, MOUTH_CORNER], [0.950, 0.866, 0.750, 0.714, 0.688])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    shares = [(0.0, 0.0), *shape, (0.0, 1.0)]
    ds = np.broadcast_to(np.asarray(ds, float), (len(shares),))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, shares)])


def front_rings():
    """The skin from the snout to the joint between rear and tail."""
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.008 * (np.array(STEP) > 0)], axis=1)
    return [
        *head,
        shoulder,
        section([2.15, 2.15, 2.15, 2.17, 2.18, 2.12, 2.02, 1.92, 1.90], FRONT_SHAPE),
        section(2.75, FRONT_SHAPE),
        section(JOINTS[0], TRUNK_SHAPE),
        section(4.10, TRUNK_SHAPE),
        section(JOINTS[1], TRUNK_SHAPE),
    ]


def hind_rings():
    """The skin from there to the end of the flesh, a blunt point on the tuft of the tail."""
    end = section(JOINTS[4], HIND_SHAPE) * (0, 1, 1)
    end[:, 1] = end[:, 1].mean() + (end[:, 1] - end[:, 1].mean()) * 0.3
    end[:, 2] += 0.09
    return [section(d, HIND_SHAPE) for d in (JOINTS[1], 5.70, JOINTS[2], 7.20, JOINTS[3], 8.70, JOINTS[4])] + [end]


GILL_RING, FIRST_REAR, LAST_FRONT = 7, 11, 13
HIND_STRETCHES = {"tail": (0, 2), "tail_2": (2, 4), "tail_3": (4, 6), "caudal_fin": (6, 7)}
EYE = dict(d=0.385, y=1.170, radius=0.162)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "hind": (2, 153), "anal": (2, 225), "fringe": (112, 206), "dorsal": (326, 2), "pectoral": (400, 2), "pelvic": (400, 46),
          "jaw": (326, 70), "eye": (356, 70), "caudal": (400, 70), "mouth": (430, 70), "gills": (440, 70)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


class LongFin:
    """A fin along the middle line that is much longer than high. Like `Fin`, but it is described and painted
    straightened out: a point (d, h) stands h away from the edge of the body, and its faces are cut along upright
    lines, some of them through the joints."""

    def __init__(self, rays, cuts, edge, sign, pad=0.02, embed=0.07):
        self.rays, self.cuts, self.edge, self.sign, self.embed = np.asarray(rays, float), np.asarray(cuts, float), edge, sign, embed
        tips = self.rays[:, 1]
        height = np.interp(self.cuts, tips[:, 0], tips[:, 1]) + pad
        for _ in range(8):  # out until every tip lies inside
            for i in range(len(cuts) - 1):
                here = (tips[:, 0] >= cuts[i]) & (tips[:, 0] <= cuts[i + 1])
                if here.any():
                    over = (tips[here, 1] - np.interp(tips[here, 0], cuts[i:i + 2], height[i:i + 2]) + pad).max()
                    height[i:i + 2] += max(0.0, over)
        self.height = height
        self.low, self.high = np.array([cuts[0], -embed]), np.array([cuts[-1], height.max()])

    def size(self, density):
        return np.ceil((self.high - self.low) * density).astype(int) + 1

    def pixel(self, p, h, corner):
        down = h - self.low[1] if self.sign < 0 else self.high[1] - h
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + down * DENSITY

    def add_to(self, mesh_at, corner, island):
        for a, b, high_a, high_b in zip(self.cuts, self.cuts[1:], self.height, self.height[1:]):
            quad = [(a, -self.embed), (b, -self.embed), (b, high_b), (a, high_a)]
            mesh_at((a + b) / 2).add([(0, self.edge(p) + self.sign * h, z(p)) for p, h in quad], [self.pixel(p, h, corner) for p, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# The two long fins, straightened: height over the length. The fringe on the back starts with a small peak; the anal fin
# is highest at its front. Both run to the tip of the tail.
FRINGE = ([4.20, 4.34, 4.55, 5.2, 6.5, 7.9, 8.7, 9.40], [0.03, 0.115, 0.085, 0.078, 0.082, 0.085, 0.070, 0.035])
ANAL = ([3.62, 3.80, 4.10, 4.90, 5.70, 6.50, 7.20, 7.95, 8.70, 9.40], [0.16, 0.330, 0.365, 0.335, 0.310, 0.285, 0.250, 0.185, 0.105, 0.035])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # First dorsal fin: a stiff spine in front, the ray behind it the longest, the rear edge slightly hollow.
    s = np.linspace(0, 1, 11)
    tips = np.stack([np.interp(s, [0, 0.1, 0.35, 0.65, 1], [2.90, 2.96, 2.930, 2.910, 2.98]), np.interp(s, [0, 0.1, 0.35, 0.65, 1], [2.830, 2.815, 2.500, 2.260, 2.070])], axis=1)
    dorsal = [((d, float(top(d))), tuple(tip)) for d, tip in zip(np.linspace(2.18, 2.76, 11), tips)]

    fringe = [((d, 0.0), (d + 0.05, float(np.interp(d + 0.05, *FRINGE)))) for d in np.linspace(4.17, 9.33, 78)]
    anal = [((d, 0.0), (d + 0.14 * np.interp(d, [3.5, 8.2, 9.3], [0.9, 1.0, 0.5]), 0.0)) for d in np.linspace(3.53, 9.33, 88)]
    anal = [(base, (tip[0], float(np.interp(tip[0], *ANAL)))) for base, tip in anal]

    # The tuft that is all there is of a tail fin.
    middle = float(top(9.32) + bot(9.32)) / 2
    caudal = [((9.34, middle + 0.022 * t), (LENGTH - 0.075 * abs(t) ** 1.5, middle - 0.005 + 0.062 * t)) for t in np.linspace(-1, 1, 5)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    contour = [(1.10, 0.235), (1.15, 0.170), (1.08, 0.030), (0.94, -0.120), (0.75, -0.245), (0.54, -0.300), (0.36, -0.275)]
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 12), along_contour(contour, 12))]
    # the outermost ray drawn out into a thread
    pelvic_tips = [(0.98, 0.075), (0.47, 0.055), (0.45, 0.010), (0.42, -0.040), (0.37, -0.085), (0.31, -0.120), (0.24, -0.140)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, 7), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 5, 10], embed=0.07),
        "fringe": LongFin(fringe, (4.15, 4.36, 4.90, 5.70, 6.50, 7.95, 8.70, 9.44), top, 1),
        "anal": LongFin(anal, (3.48, 3.80, 4.10, 4.90, 5.70, 6.50, 7.20, 7.95, 8.70, 9.44), bot, -1),
        "caudal": Fin(caudal, [0, 2, 4], pad=0.012, embed=0.05),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], embed=0.10),
        "pelvic": Fin(pelvic, [0, 1, 6], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.585, 0.985, z(1.78)])     # at mid height, just behind the gill cover
PECTORAL_ALONG = unit([0.62, -0.16, 0.77])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 0.80, -0.55]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.215, 0.290, z(1.90)])       # below and barely behind them
PELVIC_ALONG = unit([0.24, -0.235, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.62, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 1.10, 0))
    body = model.bone("body", "root", (0, 1.10, z(2.2)))
    for name, parent, d in zip(BONES[1:], BONES, JOINTS):
        model.bone(name, parent, (0.0, float((top(d) + bot(d)) / 2), z(d)))
    rear = model.mesh("rear")
    jaw = model.bone("jaw", "body", (0, 0.590, z(0.60)))
    model.bone("dorsal_fin_1", "body", (0, float(top(2.18)), z(2.18)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(4.15)), z(4.15)))
    model.bone("anal_fin", "rear", (0, float(bot(3.48)), z(3.48)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    front, hind = Loft(front_rings(), DENSITY, anchor=WIDEST), Loft(hind_rings(), DENSITY, anchor=HIND_WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(front.bounds()[0])
    hind_corner = np.array(LAYOUT["hind"]) - np.floor(hind.bounds()[0])

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(loft, i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in front.quads():
        mesh = body if i < FIRST_REAR else rear
        if i in (2, 3) and k >= LIP:    # palate and back of the mouth; in front of them the overhanging snout is skin
            mesh.add(points, patch("mouth", 4), inside=(0, 1.0, z(0.25)), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            inside = np.array(axis(front, i, points)) + (0, 0, 0.12 if i < 2 else 0)
            mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=side < 0)
    for name, (first, last) in HIND_STRETCHES.items():
        for i, k, side, points, flat, attrs in hind.quads(segments=range(first, last)):
            model.mesh(name).add(points, [uv + hind_corner for uv in flat], inside=axis(hind, i, points), island="hind", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = front.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [front.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, front.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It
    # shows the skin that lies over it. The last joint is thinner than a texel and needs none.
    for name, loft, index, at, narrow in (("rear", front, FIRST_REAR, corner, 0.89), ("tail", hind, 0, hind_corner, 0.87), ("tail_2", hind, 2, hind_corner, 0.82),
                                          ("tail_3", hind, 4, hind_corner, 0.80)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.07 + 0.36 * ring[:, 0].max()
        inner = (ring - centre) * (narrow, 0.95, 1) + centre - (0, 0, reach)
        for k in range(len(ring) - 1):
            corners = [(inner, 0, k), (ring, 1, k), (ring, 1, k + 1), (inner, 0, k + 1)]
            for side in (1, -1):
                model.mesh(name).add([line[j] * (side, 1, 1) for line, _, j in corners], [loft.flat[index][j] + at + (0 if here else reach * DENSITY, 0) for _, here, j in corners],
                                     inside=centre, island="skin", mirrored=True)

    # Lower jaw: a shallow trough of its own, so that the mouth can open; shorter and narrower than the snout.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in (
        [(0.235, 0.000, 0.732), (0.262, 0.165, 0.738), (0.262, 0.150, 0.690), (0.246, 0.080, 0.660), (0.240, 0.000, 0.654)],
        [(0.380, 0.000, 0.690), (0.380, 0.330, 0.722), (0.380, 0.282, 0.632), (0.380, 0.142, 0.584), (0.380, 0.000, 0.572)],
        [(0.580, 0.000, 0.650), (0.600, 0.444, 0.696), (0.590, 0.360, 0.570), (0.580, 0.192, 0.510), (0.580, 0.000, 0.495)],
    )], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.70, np.mean([p[2] for p in points]) + 0.05), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2]), (1, [0, 2, 3, 4]), (-1, [0, 1, 2]), (-1, [0, 2, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1), island="jaw", mirrored=True)
    # The barbel under the chin: two narrow blades, crossed, so that it shows from every side. It borrows the dark of the lip.
    shade = chin.flat[0][1] + chin_corner + (3, 1)
    for across in ((0, 0, 0.022), (0.022, 0, 0)):
        root, across = np.array([0, 0.655, z(0.29)]), np.array(across)
        jaw.add([root - across, root + across, root + (0, -0.235, 0.085)], [shade, shade + (1, 0), shade + (0, 1)], outward=(1, 0, 0) if across[2] else (0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat side of the head, looking where that side looks.
    centre, normal, _, _ = frame_of([front.rings[a][b] for a, b in ((2, 2), (4, 2), (4, 3), (2, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.042) for a in angles]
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, first in (("fringe", "dorsal_fin_2"), ("anal", "anal_fin")):
        carriers = (first, "tail", "tail_2", "tail_3")
        parts[name].add_to(lambda d: model.mesh(carriers[int(np.searchsorted(JOINTS[1:4], d))]), LAYOUT[name], name)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(front, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, LAST_FRONT)}, mouth=4, lip=LIP,
                  eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.012)
    model.add_far(hind, hind_corner, HIND_STRETCHES, mouth=0, lip=HIND_WIDEST, eye=(), keep=("anal", "fringe", "caudal"), tolerance=0.012)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line: it leaves the gill cover at its upper corner, arches over the pectoral fin close to the back,
# and sinks to the middle of the tail.
LINE = ([1.45, 1.60, 1.77, 2.00, 2.30, 2.75, 3.30, 3.96, 4.66, 5.70, 6.50, 7.20, 7.95, 9.32],
        [1.500, 1.580, 1.640, 1.670, 1.680, 1.665, 1.590, 1.450, 1.375, 1.355, 1.415, 1.510, 1.590, 1.620])
# From the ridge of the back to the middle of the belly.
GIRTH = ([0.00, 0.08, 0.18, 0.30, 0.44, 0.58, 0.72, 0.86, 1.00],
         [(78, 65, 65), (106, 89, 90), (150, 128, 130), (190, 166, 170), (180, 156, 164), (156, 134, 146), (123, 106, 119), (89, 77, 90), (67, 59, 71)])
SCALE = (5, 4)  # texels
ROSE, VIOLET, STEEL = (228, 170, 164), (168, 146, 202), (178, 188, 208)


def scales(xs, ys):
    """A fine net: staggered scales with a dusky edge. Returns how much of the rim shows and a number for each scale."""
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, (ys + 0.5) / SCALE[1] - row
    rim = step(0.42, 0.80, np.abs(cx - 0.5) * 1.25 + np.abs(cy - 0.5) * 0.95)
    return rim, paintkit.cell_random(column, row, 5)


def paint_trunk(attrs, origin):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    xs, ys = xs - int(origin[0]) + 4000, ys - int(origin[1]) + 4000
    colour = ramp(t, *GIRTH)
    # the tail is a thin blade: its shading is flatter, and it darkens towards the tip
    colour = mix(colour, ramp(t, [0, 0.2, 0.5, 0.8, 1], [(84, 75, 82), (154, 133, 139), (160, 139, 150), (126, 110, 123), (87, 76, 90)]), 0.8 * step(3.8, 6.5, d))
    colour *= (1 - 0.34 * step(6.8, 9.4, d))[..., None]
    # silvery sheen in clouds much larger than a scale: rose on the shoulder, violet and steel blue further back
    cloud, other = noise(d * 1.7, y * 2.6, 9), noise(d * 2.6 + 7, y * 3.4, 12)
    flank = step(0.10, 0.24, t) * step(0.80, 0.52, t)
    fade = 1 - 0.55 * step(5.5, 9.0, d)
    colour = mix(colour, ROSE, 0.50 * flank * step(0.46, 0.80, cloud) * step(4.8, 2.6, d))
    colour = mix(colour, VIOLET, 0.34 * flank * step(0.44, 0.76, other) * fade)
    colour = mix(colour, STEEL, 0.34 * flank * step(0.42, 0.16, cloud) * fade)
    # a bright streak above the lateral line, where the light of a lamp catches the living fish
    line = np.interp(d, *LINE)
    streak = np.exp(-((y - line - 0.10) / 0.10) ** 2) * step(1.7, 2.3, d) * step(6.4, 3.4, d)
    colour = mix(colour, (236, 224, 228), 0.62 * streak * (0.55 + 0.9 * (noise(d * 3.5, y * 6, 31) - 0.2)))

    rim, chance = scales(xs, ys)
    net = step(9.2, 7.0, d) * (0.65 + 0.35 * step(1.6, 2.2, d))
    colour *= (1 + net * (0.060 - 0.225 * rim + 0.07 * (chance - 0.5)))[..., None]
    colour *= (1 + 0.10 * (noise(d * 4, t * 7, 1) - 0.5))[..., None]

    # lateral line: a dark furrow with a pale upper lip
    off = y - line
    here = step(1.52, 1.62, d) * step(9.0, 7.6, d)
    colour = mix(colour, (196, 182, 192), 0.30 * here * (off > 0.008) * (off < 0.030))
    colour = mix(colour, (44, 38, 46), 0.72 * here * (np.abs(off) < 0.010))
    # dark bases of the fins
    colour *= (1 - 0.24 * step(0.045, 0.010, t) * np.interp(d, [2.05, 2.25, 2.70, 2.95, 4.1, 4.4], [0, 1, 1, 0, 0, 1]))[..., None]
    colour *= (1 - 0.22 * step(0.90, 0.975, t) * step(3.2, 4.0, d))[..., None]
    # shade behind the gill cover, blackish at the shoulder, and at the root of the pectoral fin
    blade = np.interp(y, [0.42, 0.545, 0.79, 1.11, 1.45, 1.70], [1.08, 1.33, 1.49, 1.56, 1.545, 1.50])
    colour = mix(colour, (34, 29, 37), 0.72 * step(0.26, 0.0, d - blade) * step(1.56, 1.38, y))
    colour = mix(colour, (36, 31, 40), 0.55 * step(1.15, 0.60, np.hypot((d - 1.83) / 0.13, (y - 0.985) / 0.15)))
    # the belly between the pelvic fins is naked and nearly black
    return mix(colour, (48, 42, 54), 0.45 * step(0.84, 0.97, t) * step(3.6, 2.8, d))


def paint_head(mask, attrs):
    """Head: greyish brown with a silver bloom on cheek and gill cover, blackish round mouth, eye and gill edge."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # mottling in clusters of 2 x 2 texels keeps it crisp
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)

    head = ramp(k, [0, 1, 2, 3, 4, 5, 6, 7, 8], [(76, 67, 71), (98, 87, 92), (142, 123, 125), (182, 160, 163), (178, 157, 162), (148, 130, 138), (102, 91, 102), (76, 68, 79), (66, 59, 70)])
    cloud, other = noise(bd * 3.4, by * 4.2, 4), noise(bd * 4.6 + 3, by * 5 + 9, 6)
    silver = step(1.7, 2.8, k) * step(6.4, 5.2, k) * step(0.45, 0.75, d)
    head = mix(head, ROSE, 0.50 * silver * step(0.50, 0.80, cloud))
    head = mix(head, VIOLET, 0.40 * silver * step(0.48, 0.74, other))
    head = mix(head, STEEL, 0.40 * silver * step(0.44, 0.20, cloud))
    # the silver catches the light best behind the eye and on the gill cover
    for at, size, much in (((0.80, 1.20), (0.17, 0.13), 0.50), ((1.33, 1.24), (0.16, 0.17), 0.60), ((1.02, 1.56), (0.24, 0.07), 0.30)):
        glow = step(1.0, 0.15, np.hypot((bd - at[0]) / size[0], (by - at[1]) / size[1]))
        head = mix(head, (240, 230, 230), much * glow * (0.55 + 0.7 * noise(bd * 12, by * 14, 17)))
    head *= (1 + 0.11 * (noise(bd * 10, by * 11, 2) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    # small scales cover the head up to the snout, too
    rim, chance = scales(xs + 4000, ys + 4000)
    head *= (1 + step(0.62, 1.0, d) * (k < 6.4) * (0.02 - 0.085 * rim + 0.05 * (chance - 0.5)))[..., None]

    # The ridge from the snout under the eye to the preopercle: light on top, a furrow below.
    ridge = np.interp(d, [0.0, 0.11, 0.22, 0.38, 0.56, 0.86], [1.030, 0.985, 0.945, 0.925, 0.925, 0.935])
    over = y - ridge
    head = mix(head, (178, 162, 170), 0.42 * (d < 0.90) * step(0.045, 0.010, np.abs(over - 0.012)) * step(0.0, 0.1, d))
    head *= (1 - 0.24 * step(0.98, 0.66, d) * step(0.085, 0.020, np.abs(over + 0.062)))[..., None]
    # The tip of the snout is a pale, blunt scute.
    head = mix(head, (170, 154, 160), 0.42 * step(0.24, 0.02, d) * (k < 4.6))

    # Relief of the gill cover: the bent edge of the preopercle, the opercle behind it, the slit between them.
    pre, _ = paintkit.polyline_distance(d, y, [(0.99, 1.40), (1.035, 1.22), (1.055, 1.02), (1.120, 0.82), (1.120, 0.72), (0.98, 0.66), (0.78, 0.635)])
    behind = d > np.interp(y, [0.66, 0.72, 0.82, 1.02, 1.22, 1.40], [0.98, 1.12, 1.12, 1.055, 1.035, 0.99])
    low = (k > 2.4) & (k < 6.8)
    head *= (1 + low * (0.10 * step(0.09, 0.02, pre) * ~behind - 0.22 * step(0.085, 0.010, pre) * behind))[..., None]
    head = mix(head, (50, 43, 51), 0.62 * (pre < 0.0105) * low)
    slit, _ = paintkit.polyline_distance(d, y, [(1.16, 1.06), (1.20, 0.94), (1.21, 0.84)])
    head = mix(head, (40, 34, 42), 0.55 * step(0.034, 0.010, slit))
    cheek = np.hypot((d - 0.80) / 0.20, (y - 1.12) / 0.20)
    head *= (1 + 0.12 * step(1.0, 0.2, cheek))[..., None]
    plate = np.hypot((d - 1.30) / 0.17, (y - 1.18) / 0.22)
    head *= (1 + 0.14 * step(1.0, 0.25, plate))[..., None]
    # upper edge of the gill cover, the start of the lateral line
    crease, _ = paintkit.polyline_distance(d, y, [(0.62, 1.385), (0.80, 1.44), (1.05, 1.475), (1.30, 1.475), (1.54, 1.50)])
    head = mix(head, (54, 47, 55), 0.55 * step(0.024, 0.008, crease))
    # the free edge of the gill cover: a pale rim, then a blackish membrane
    edge = GILL_RING - ring
    side = step(2.2, 2.8, k) * step(7.6, 6.8, k)
    head = mix(head, (188, 172, 182), 0.55 * side * (edge < 0.34) * (edge > 0.17))
    head = mix(head, (30, 26, 33), 0.88 * side * (edge < 0.15))
    # rays of the gill membrane under the head: soft folds
    throat = step(5.9, 6.3, k) * (d > 0.62)
    head *= (1 - 0.16 * throat * ((k * 5) % 1 < 0.35))[..., None]

    # The eye sits in a dark socket under a light brow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (46, 40, 49), 0.72 * step(1.34, 1.14, socket) * step(1.5, 1.8, k))
    brow = (k > 1.75) & (k < 2.10) & (d > 0.16) & (d < 0.72)
    head = mix(head, (168, 152, 160), 0.45 * brow)
    for at in ((0.128, 1.095), (0.180, 1.055)):  # nostrils, right in front of it
        head = mix(head, (24, 20, 27), 0.90 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.0165))

    # Mouth: blackish skin round it, a paler lip.
    lip = mouth(d)
    dusk = step(0.20, 0.05, y - lip) * step(0.74, 0.58, d) * (d > 0.10)
    head = mix(head, (50, 43, 51), 0.62 * dusk)
    head = mix(head, (142, 126, 134), 0.60 * (d > 0.20) * (d < 0.60) * (y > lip + 0.012) * (y < lip + 0.050) * (k < 5.05))
    head = mix(head, (22, 18, 24), 0.85 * (d > 0.20) * (d < 0.625) * (np.abs(y - lip) < np.where(d > MOUTH_CORNER, 0.012, 0.014)) * (k < 5.2))
    return mix(head, (66, 58, 68), 0.7 * (ring < 2.0) * (k > 5.0))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(118, 104, 112), (92, 82, 91), (74, 66, 76), (62, 55, 65), (56, 50, 60)])
    colour *= (1 + 0.10 * (noise(d * 11, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (142, 126, 134), 0.55 * (k > 1.12) * (k < 1.45))
    return mix(colour, (26, 22, 28), 0.75 * (k < 1.10))


def paint_eye(attrs):
    """Large and dark: a wide pupil, a narrow iris of dusky blue-grey and the pale ring round it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.8], [(108, 114, 132), (84, 88, 106), (58, 60, 76)])
    colour = mix(colour, ramp(b / EYE["radius"], [-0.9, 0.2, 0.9], [(206, 210, 220), (178, 182, 194), (128, 128, 142)]), 0.90 * (radius > 0.76))
    colour = np.where((radius < 0.60)[..., None], (13, 14, 22), colour)
    colour = mix(colour, (38, 46, 68), 0.75 * (radius < 0.56) * step(-0.1, -0.5, b / EYE["radius"]))
    colour = np.where((radius > 0.94)[..., None], (40, 35, 43), colour)
    colour = np.where((np.maximum(np.abs(a + 0.040), np.abs(b - 0.045)) < 0.0155)[..., None], (226, 234, 240), colour)
    return colour, radius <= 1.0


RAY = 0.0082  # half the thickness of a ray, in units


def fin_shape(m):
    return m.inside & (m.along <= 1) & (m.along >= -0.2)


def paint_fin(m, seed, bright=1.0, edge=0.5):
    """Dusky membrane with a violet tint between paler rays, darkest at the edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(70, 61, 74), (100, 89, 108), (94, 85, 108), (60, 53, 69)])
    colour *= (1 + 0.16 * (noise(m.position * 30, m.along * 4, seed) - 0.5))[..., None]
    colour = mix(colour, (190, 175, 196), 0.62 * (m.ray < RAY) * step(1.05, 0.55, m.along))
    colour = mix(colour, (36, 31, 41), edge * (m.along > 0.93))
    return colour * bright, fin_shape(m)


def paint_dorsal(m):
    colour, alpha = paint_fin(m, 7, 1.05, edge=0.6)
    # the spine in front, stiff and pale, with fine saw teeth
    spine = m.position < 0.075
    teeth = (np.floor(m.along * 26) % 2 == 0) & (m.position < 0.03)
    colour = mix(colour, (156, 142, 154), 0.80 * spine)
    return mix(colour, (52, 45, 54), 0.7 * teeth * spine), alpha


def paint_long(m, seed):
    """The two long fins: a ray at every third or fourth texel, a blackish hem."""
    colour, alpha = paint_fin(m, seed, 1.0, edge=0.0)
    alpha |= (m.q <= 0.004) & (m.p < 9.34)  # its root reaches into the body everywhere
    hem = step(0.60, 0.95, m.along)
    return mix(colour, (30, 26, 36), 0.62 * hem), alpha


def paint_pelvic(m, rays):
    colour, alpha = paint_fin(m, 14, 0.90)
    # The first ray leaves the membrane and runs on alone as a thread. Between it and the second there is membrane only as far as that reaches.
    p, q = m.p, m.q
    thread, along = paintkit.segment_distance(p, q, rays[0][0], rays[0][1])
    free = (m.cell <= 0) & (p > 0.47)
    alpha = alpha & ~free | (thread < 0.0125) & (p < rays[0][1][0])
    return mix(colour, (164, 150, 164), 0.75 * (thread < 0.0125)), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    front, hind = Loft(front_rings(), DENSITY, anchor=WIDEST), Loft(hind_rings(), DENSITY, anchor=HIND_WIDEST)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    trunk = paint_trunk(attrs, np.array(LAYOUT["skin"]) - np.floor(front.bounds()[0]))
    # above the gill cover the skin of head and trunk is one
    share = step(0.5, 1.45, attrs[..., 2] + LENGTH / 2) * step(2.75, 2.0, attrs[..., 3])
    head = mix(paint_head(mask, attrs), trunk, share)
    colour[mask] = np.where((attrs[..., 4] <= GILL_RING)[..., None], head, trunk)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "hind", WIDTH, HEIGHT)
    colour[mask] = paint_trunk(attrs, np.array(LAYOUT["hind"]) - np.floor(hind.bounds()[0]))[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (34, 27, 34)), ("gills", (30, 25, 32))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    painters = {"dorsal": paint_dorsal, "fringe": lambda m: paint_long(m, 8), "anal": lambda m: paint_long(m, 10), "caudal": lambda m: paint_fin(m, 12, 0.9),
                "pectoral": lambda m: paint_fin(m, 13, 0.86), "pelvic": lambda m: paint_pelvic(m, parts["pelvic"].rays)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin.p, fin.q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(fin)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def follow(clip, front, back, waves, cycles=1, grow=1.6):
    """Bends the chain of bones along a wave that runs down the body: `front` and `back` are its amplitudes at the
    snout and at the tip of the tail, in lengths of the fish, `waves` how many of them the body holds."""
    ends = np.array([0.0, *JOINTS, LENGTH])

    def headings(phase):
        reach = front + (back - front) * (ends / LENGTH) ** grow
        aside = LENGTH * reach * np.sin(2 * np.pi * (cycles * phase - waves * ends / LENGTH))
        return np.degrees(np.arctan2(np.diff(aside), np.diff(ends)))
    for index, bone in enumerate(BONES):
        clip.rotate(bone, lambda phase, i=index: (0, headings(phase)[i] - (headings(phase)[i - 1] if i else 0), 0))
    return clip


def animations():
    clips = {}
    # Drifting above the mud, head a little down: slow ripples run through the tail, the pectoral fins scull, it breathes.
    idle = follow(animkit.Clip(5.0, 60), 0.002, 0.040, 0.95)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 140)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 12 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 60)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (4 + 1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 0.6 long waves a second, front half still, the pectoral fins held out like wings.
    swim = follow(animkit.Clip(1.6667, 40), 0.004, 0.070, 0.95)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (-6 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4 * animkit.sine(phase, 1, 90 * s + 60)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4 + 2 * animkit.sine(phase, 1, 40 * s), 0, s * 3))
    swim.rotate("dorsal_fin_1", lambda phase: (0, 0, 3 * animkit.sine(phase, 1, 90)))
    swim.hold("root", "rotation", (4, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, first dorsal fin laid down, paired fins pressed on.
    dart = follow(animkit.Clip(0.4, 20), 0.012, 0.091, 0.90, grow=1.3)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, sign * 6))
    dart.hold("dorsal_fin_1", "scale", (1, 0.32, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two slow bursts in which head and tail curl up off the ground
    # and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.46 + 0.55 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -16), ("tail_2", -17), ("tail_3", -15), ("caudal_fin", -8)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 10 * max(0.0, curl(phase))), 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.5, 1))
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
    count = paintkit.coverage([face for face in model.faces() if not face.mirrored], WIDTH, HEIGHT)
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 1, 0.07)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        for title, loft in (("skin", Loft(front_rings(), DENSITY, anchor=WIDEST)), ("hind", Loft(hind_rings(), DENSITY, anchor=HIND_WIDEST))):
            print(title, np.ptp(loft.bounds(), axis=0))
        print("eye", EYE_SIZE)
        check_layout(fish)
