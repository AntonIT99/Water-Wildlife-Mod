"""Burbot (Lota lota): model, texture and animations.

    python tools/species/burbot.py            writes the three asset files
    python tools/species/burbot.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the edge of the
tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the belly
at 0.2. Proportions are measured on photographs of fish taken from the side and from above: gill cover up to 21 % of
the total length, eye at 7 %, greatest depth 15.5 %, width 14 %, first dorsal fin from 38 to 43 %, second from 45 %
and anal fin from 49 % almost to the tail fin, which is rounded and stands apart from both.

The second dorsal and the anal fin have to bend with the fish: every bone behind the belly carries its own piece of
them, cut exactly at the joints. The pieces are flat and lie in the plane the joints turn in, so their edges stay
together however far the body bends.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "burbot"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 90
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.70, 1.300, 0.225, 0.525),
    (2.10, 1.375, 0.200, 0.555),
    (2.60, 1.425, 0.200, 0.560),
    (3.10, 1.430, 0.205, 0.545),
    (3.56, 1.410, 0.230, 0.505),
    (4.15, 1.360, 0.285, 0.430),
    (4.75, 1.285, 0.365, 0.345),
    (5.30, 1.210, 0.445, 0.275),
    (5.85, 1.135, 0.520, 0.205),
    (6.40, 1.070, 0.585, 0.145),
    (6.90, 1.025, 0.625, 0.095),
    (7.20, 1.025, 0.625, 0.095),
])
JOINTS = (3.56, 4.75, 5.85, 6.90)       # body | rear | tail | stalk | caudal fin
AXIS = 0.825                            # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round in front, a rounded blade behind.
FRONT_SHAPE = np.array([(0.43, 0.030), (0.79, 0.145), (0.985, 0.360), (0.985, 0.610), (0.80, 0.835), (0.44, 0.970)])
TAIL_SHAPE = np.array([(0.44, 0.035), (0.80, 0.160), (1.00, 0.370), (0.98, 0.620), (0.78, 0.845), (0.42, 0.965)])
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. It is broad and flat. Ring 0 is no
# cross-section but the profile of the snout on the plane of symmetry: from there the snout sweeps round to the
# corners of the mouth in a wide arc. Point 2 is the rounded edge of the flat crown; the eye lies right below it.
HEAD = [
    [(0.170, 0.000, 0.862), (0.085, 0.000, 0.820), (0.036, 0.000, 0.768), (0.010, 0.000, 0.712), (0.000, 0.000, 0.660),
     (0.026, 0.000, 0.606), (0.140, 0.000, 0.628), (0.220, 0.000, 0.628)],
    [(0.180, 0.000, 0.866), (0.115, 0.120, 0.830), (0.068, 0.172, 0.774), (0.044, 0.188, 0.712), (0.034, 0.190, 0.652),
     (0.056, 0.180, 0.598), (0.160, 0.090, 0.622), (0.240, 0.000, 0.622)],
    [(0.300, 0.000, 0.930), (0.260, 0.165, 0.905), (0.210, 0.268, 0.834), (0.175, 0.312, 0.735), (0.160, 0.320, 0.644),
     (0.168, 0.306, 0.574), (0.240, 0.150, 0.602), (0.300, 0.000, 0.602)],
    # the front edge of the eye
    [(0.455, 0.000, 0.994), (0.450, 0.172, 0.980), (0.440, 0.300, 0.928), (0.420, 0.372, 0.790), (0.405, 0.394, 0.645),
     (0.400, 0.384, 0.530), (0.400, 0.190, 0.570), (0.400, 0.000, 0.570)],
    # its hind edge, and the corner of the mouth: the last points are the throat
    [(0.735, 0.000, 1.076), (0.735, 0.198, 1.060), (0.730, 0.350, 1.000), (0.710, 0.424, 0.830), (0.690, 0.450, 0.640),
     (0.670, 0.428, 0.462), (0.620, 0.270, 0.366), (0.580, 0.000, 0.342)],
    # the cheek, then the edge of the gill cover, which runs forward below
    [(1.160, 0.000, 1.176), (1.160, 0.216, 1.156), (1.170, 0.394, 1.076), (1.200, 0.492, 0.880), (1.180, 0.516, 0.640),
     (1.100, 0.466, 0.406), (1.000, 0.280, 0.276), (0.920, 0.000, 0.252)],
    [(1.590, 0.000, 1.276), (1.600, 0.226, 1.252), (1.630, 0.425, 1.160), (1.720, 0.536, 0.930), (1.750, 0.558, 0.660),
     (1.650, 0.512, 0.406), (1.430, 0.300, 0.254), (1.290, 0.000, 0.228)],
]
STEP = (0.0, 0.0, 0.010, 0.032, 0.046, 0.042, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    points = []
    for i, d in enumerate(ds):
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 3.0) / 2.5, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.006 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the fin
    end = section(JOINTS[3]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.06, 0.12, 0.20, 0.25, 0.25, 0.20, 0.12, 0.06)
    return [
        *head,
        shoulder,
        section([2.45, 2.45, 2.45, 2.48, 2.50, 2.46, 2.38, 2.34]),
        section(JOINTS[0]),
        section(4.15),
        section(JOINTS[1]),
        section(JOINTS[2]),
        section(JOINTS[3]),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_STALK, FIRST_CAUDAL = 4, 6, 9, 11, 12, 13
EYE = dict(d=0.578, y=0.905, radius=0.092)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 134), "anal": (222, 134), "caudal": (426, 134), "pectoral": (2, 206), "pelvic": (92, 206), "dorsal_1": (160, 206),
          "jaw": (210, 206), "eye": (268, 206), "barbel": (298, 206), "mouth": (336, 206), "gills": (350, 206), "fold": (364, 206)}
FOLD = 16  # length of the strip from the throat's edge into the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outer edges of the two long fins: even bands with a rounded end that almost touches the tail fin.
DORSAL_EDGE = [(3.70, 1.520), (3.80, 1.640), (3.98, 1.715), (4.30, 1.725), (4.75, 1.680), (5.30, 1.605), (5.85, 1.530), (6.35, 1.465),
               (6.70, 1.410), (6.90, 1.330), (6.99, 1.210), (6.96, 1.090)]
ANAL_EDGE = [(4.02, 0.160), (4.12, 0.065), (4.32, 0.015), (4.75, 0.030), (5.30, 0.095), (5.85, 0.170), (6.35, 0.240),
             (6.70, 0.300), (6.89, 0.375), (6.98, 0.480), (6.95, 0.570)]
DORSAL_BASE, ANAL_BASE = (3.60, 6.82), (3.93, 6.82)
DORSAL_CUTS = (3.57, 3.92, 4.75, 5.85, 6.66, 7.02)
ANAL_CUTS = (3.86, 4.20, 4.75, 5.85, 6.66, 7.02)


class LongFin:
    """A fin along the back (`side` 1) or the belly (-1): like `Fin`, but its faces are cut along upright lines,
    some of them through the joints."""

    def __init__(self, island, rays, cuts, edge, side, pad=0.02, embed=0.07):
        self.island, self.rays = island, np.asarray(rays, float)
        self.inner = self.rays[:, 0] - (0, side * embed)
        cuts, tips = np.asarray(cuts, float), self.rays[:, 1]
        root = edge(cuts) - side * embed
        outer = np.interp(cuts, tips[:, 0], tips[:, 1]) * side + pad
        for _ in range(8):  # outwards until every tip lies inside
            for i in range(len(cuts) - 1):
                here = (tips[:, 0] >= cuts[i]) & (tips[:, 0] <= cuts[i + 1])
                if here.any():
                    outer[i:i + 2] += max(0.0, (tips[here, 1] * side + pad - np.interp(tips[here, 0], cuts[i:i + 2], outer[i:i + 2])).max())
        self.cuts, self.root, self.outer = cuts, root, outer * side
        heights = np.concatenate([root, self.outer])
        self.low, self.high = np.array([cuts[0], heights.min()]), np.array([cuts[-1], heights.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh_at, corner):
        for i in range(len(self.cuts) - 1):
            a, b = self.cuts[i], self.cuts[i + 1]
            quad = np.array([(a, self.root[i]), (b, self.root[i + 1]), (b, self.outer[i + 1]), (a, self.outer[i])])
            mesh_at((a + b) / 2).add([(0, q, z(p)) for p, q in quad], [self.pixel(pq, DENSITY, corner) for pq in quad], outward=(-1, 0, 0),
                                     island=self.island, attrs=[tuple(pq) for pq in quad])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(3.10, 1.550), (3.17, 1.640), (3.29, 1.690), (3.42, 1.695), (3.52, 1.655), (3.555, 1.570), (3.53, 1.490)], 9)
    dorsal_1 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(3.03, 3.44, 9), tips)]
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 46), along_contour(DORSAL_EDGE, 46))]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 42), along_contour(ANAL_EDGE, 42))]

    # Tail fin: a small rounded paddle.
    half = [(LENGTH, 0.0), (LENGTH - 0.015, 0.12), (LENGTH - 0.075, 0.235), (LENGTH - 0.18, 0.325), (LENGTH - 0.33, 0.375), (LENGTH - 0.52, 0.370), (LENGTH - 0.72, 0.310), (LENGTH - 0.90, 0.235)]
    half = along_contour(half, 10)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((6.98, AXIS + 0.185 * s), t) for s, t in zip(np.linspace(-1, 1, 19), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.44, 0.200), (0.64, 0.245), (0.80, 0.225), (0.91, 0.140), (0.95, 0.025), (0.91, -0.095), (0.80, -0.200), (0.64, -0.255), (0.46, -0.245), (0.32, -0.200)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.105, -0.105, 13), tips)]
    # narrow, the second ray drawn out into a long thread
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.050, -0.050, 6), [(0.38, 0.085), (0.78, -0.035), (0.50, -0.040), (0.42, -0.070), (0.33, -0.090), (0.22, -0.085)])]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 3, 8], embed=0.07),
        "dorsal_2": LongFin("dorsal_2", dorsal_2, DORSAL_CUTS, top, 1),
        "anal": LongFin("anal", anal, ANAL_CUTS, bot, -1),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], embed=0.09),
        "pelvic": Fin(pelvic, [0, 1, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pelvic fins stand on the
# throat, ahead of the pectorals.
PECTORAL_ORIGIN = np.array([0.500, 0.590, z(1.86)])
PECTORAL_ALONG = unit([0.62, -0.16, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.85, -0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.255, 0.265, z(1.50)])
PELVIC_ALONG = unit([0.42, -0.24, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 0.92, 0.00]), PELVIC_ALONG))

# The lower jaw: a flat trough that closes just behind the upper lip. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, side of the jaw, edge of the chin, middle of the chin.
JAW = [
    [(0.160, 0.000, 0.580), (0.060, 0.000, 0.604), (0.072, 0.000, 0.536), (0.125, 0.000, 0.468), (0.215, 0.000, 0.425)],
    [(0.180, 0.000, 0.575), (0.092, 0.168, 0.598), (0.104, 0.164, 0.526), (0.155, 0.125, 0.448), (0.235, 0.000, 0.412)],
    [(0.250, 0.000, 0.555), (0.205, 0.290, 0.576), (0.212, 0.286, 0.496), (0.240, 0.215, 0.412), (0.290, 0.000, 0.384)],
    [(0.420, 0.000, 0.500), (0.420, 0.368, 0.532), (0.420, 0.364, 0.446), (0.430, 0.265, 0.376), (0.440, 0.000, 0.354)],
    [(0.720, 0.000, 0.440), (0.700, 0.405, 0.470), (0.695, 0.402, 0.430), (0.660, 0.262, 0.374), (0.600, 0.000, 0.344)],
]
JAW_PIVOT = np.array([0.0, 0.485, z(0.655)])
GAPE = 32  # degrees of a strike

# The single barbel in the middle of the chin and the short tubes of the nostrils: points d, x, y, thickness. In life
# the barbel is held forward and down, feeling the way.
BARBEL = [(0.225, 0.000, 0.430, 0.032), (0.095, 0.000, 0.240, 0.026), (-0.040, 0.000, 0.130, 0.010)]
NOSTRIL = [(0.190, 0.150, 0.850, 0.024), (0.140, 0.163, 0.912, 0.014)]
BARBEL_SIZE = (24, 6)


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.03 * loft.density)


def tube(mesh, line, side=1, shares=(0, 1)):
    """A three-sided tube that thins out to a point. Its texture runs from the root (left) to the tip; `shares` is the stretch it shows."""
    line = np.array(line, float)
    share = np.linspace(*shares, len(line))
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        around.append([centre + line[i, 3] * (np.cos(a) * up + np.sin(a) * right) for a in np.radians([0, 120, 240])])
    x, y = LAYOUT["barbel"]
    for i in range(len(centres) - 1):
        u, v = x + 1 + share[i] * BARBEL_SIZE[0], x + 1 + share[i + 1] * BARBEL_SIZE[0]
        for k in range(3):
            m, row = (k + 1) % 3, y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=(centres[i] + centres[i + 1]) / 2, island="barbel", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(2.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    stalk = model.bone("stalk", "tail", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "stalk", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # set as low as the hind end of its base, so that the fin sinks into the back when it is folded
    model.bone("dorsal_fin_1", "body", (0, float(top(3.44)) - 0.02, z(3.03)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    barbel = model.bone("chin_barbel", "jaw", (0, BARBEL[0][2], z(BARBEL[0][0])))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(np.concatenate(loft.flat).min(axis=0))

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.1 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_STALK else stalk if i < FIRST_CAUDAL else caudal
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            uvs, name = patch("mouth"), "mouth"
            if i == MOUTH - 1:          # its edge at the throat is skin: it shows as a line behind the closed jaw
                (left, high), name = LAYOUT["fold"], "fold"
                uvs = [(left + 1.5, high + FOLD - 1.5), (left + 1.5, high + 0.5), (left + PATCH - 1.5, high + 0.5), (left + PATCH - 1.5, high + FOLD - 1.5)]
            mesh.add(points, uvs, outward=(0, -1, -0.3), island=name)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so
    # it reaches further forward the wider the body is. It shows the skin behind the joint mirrored, at its true size.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_STALK, stalk), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.84, 0.95, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            corners = [(inner, 0, k), (ring, 1, k), (ring, 1, k + 1), (inner, 0, k + 1)]
            for side in (1, -1):
                mesh.add([line[j] * (side, 1, 1) for line, _, j in corners], [loft.flat[index][j] + corner + (0 if at else reach * DENSITY, 0) for _, at, j in corners],
                         inside=centre, island="skin", mirrored=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0))
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, 0.49, float(np.mean([p[2] for p in points])) + (0.16 if i == 0 else 0.07 if i < 3 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.375, 0.525, z(0.450)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.360, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.395, 0.465, z(0.66)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")
    tube(barbel, BARBEL)
    for side in (1, -1):
        tube(body, NOSTRIL, side, (0.0, 0.2))

    # Eyes: a low six-sided dome under the edge of the crown, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.036) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name in ("dorsal_2", "anal"):
        parts[name].add_to(lambda d: rear if d < JOINTS[1] else tail if d < JOINTS[2] else stalk, LAYOUT[name])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0) if name == "pectoral" else (1, 0.3, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_STALK), "stalk": (FIRST_STALK, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"], a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "dorsal_2", "anal"),
                  without=("jaw", "chin_barbel"), tolerance=0.0080)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

DARK = (44, 33, 22)             # the marbling
CREAM = (232, 220, 188)         # the belly


def marbled_field(wave, seed, cell=0.02, size=(1024, 256)):
    """Even, winding blotches about `wave` / 2 units wide: random numbers of which only that wavelength is kept. This
    is how real skin patterns are spaced, whereas smooth noise gives lumps of every size."""
    values = np.random.default_rng(seed).standard_normal(size[::-1])
    fx, fy = np.meshgrid(np.fft.fftfreq(size[0], cell), np.fft.fftfreq(size[1], cell))
    # a little longer upwards than along the fish
    frequency = np.hypot(fx * 0.92, fy * 1.12) * wave
    band = np.exp(-((frequency - 1) / 0.32) ** 2)
    field = np.real(np.fft.ifft2(np.fft.fft2(values) * band))
    field /= field.std()

    def at(d, s):
        x, y = np.mod(d / cell, size[0]), np.mod(s / cell + 60, size[1])
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        u, v = x - ix, y - iy
        ix, iy = ix % size[0], iy % size[1]
        jx, jy = (ix + 1) % size[0], (iy + 1) % size[1]
        return (field[iy, ix] * (1 - u) + field[iy, jx] * u) * (1 - v) + (field[jy, ix] * (1 - u) + field[jy, jx] * u) * v
    return at


BROAD, FINE, CLOUD = marbled_field(0.37, 11), marbled_field(0.17, 12), marbled_field(1.5, 13)


def marbling(d, s, more):
    """Strength 0..1 of the dark pattern `s` units round from the middle of the back. With `more` the blotches grow and
    run together; at 0 they cover some 40 % of the skin."""
    field = BROAD(d, s) + 0.60 * FINE(d, s) + 0.50 * CLOUD(d, s) + more
    return 0.55 * step(-0.15, 0.55, field) + 0.45 * step(0.45, 1.25, field)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def half_girth(d):
    stations = [1.8, 2.5, 3.1, 3.56, 4.15, 4.75, 5.3, 5.85, 6.4, 6.9]
    return np.interp(d, stations, [np.sum(np.hypot(*np.diff(section(at)[:, :2], axis=0).T)) for at in stations])


def ground(d, s, t):
    """Yellowish to olive brown, darker on the back, cream on the belly, without the marbling. `t` is the share of the way to the belly."""
    hind = step(3.6, 5.2, d)        # behind the belly the yellow brown reaches down to the anal fin
    front = ramp(t, [0.0, 0.16, 0.34, 0.52, 0.66, 0.78, 0.90, 1.0],
                 [(102, 82, 42), (120, 96, 48), (154, 124, 58), (184, 151, 72), (200, 169, 92), (212, 192, 138), CREAM, (238, 229, 204)])
    blade = ramp(t, [0.0, 0.16, 0.38, 0.62, 0.84, 1.0],
                 [(106, 85, 44), (124, 99, 50), (158, 127, 60), (184, 151, 74), (194, 163, 88), (180, 152, 92)])
    colour = mix(front, blade, hind)
    colour = mix(colour, (118, 108, 56), 0.35 * step(0.2, 1.4, CLOUD(d + 7, s + 1)) * step(0.85, 0.6, t))   # olive clouds
    return colour * (1 + 0.05 * (noise(d * 26, s * 26, 5) - 0.5))[..., None]


def hide(d, s, t):
    more = np.interp(t, [0.0, 0.15, 0.35, 0.55, 0.70, 0.80, 0.90], [0.70, 0.55, 0.42, 0.28, -0.10, -0.90, -3.0])
    behind = np.interp(t, [0.0, 0.15, 0.35, 0.60, 0.85, 1.0], [0.70, 0.55, 0.38, 0.20, -0.05, -0.35])
    more = more + (behind - more) * step(3.6, 5.0, d)
    colour = ground(d, s, t)
    dark = mix(np.broadcast_to(np.array(DARK, float), colour.shape), (86, 66, 38), step(0.45, 0.85, t))
    return mix(colour, dark, 0.90 * marbling(d, s, more))


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    s = t * np.interp(ring, np.arange(len(rings())), girths())
    colour = hide(d, s, t)
    # The lateral line, a fine pale seam in the upper half of the flank.
    line = np.interp(d, [1.7, 2.6, 3.6, 4.8, 6.9], [1.05, 1.06, 0.98, 0.87, 0.825])
    colour = mix(colour, (190, 164, 104), 0.38 * (np.abs(y - line) < 0.010) * (d > 1.8) * (d < 6.7))
    # Form, painted softly and the same on both sides. It also evens out the steps between the facets.
    form = np.interp(k, [0.0, 0.95, 1.05, 1.95, 2.05, 2.95, 3.05, 3.95, 4.05, 4.95, 5.05, 7.0], [0.92, 0.97, 0.96, 1.00, 1.02, 1.10, 1.08, 1.12, 1.12, 1.10, 1.10, 1.04])
    colour *= form[..., None]
    # The flesh at the root of the tail fin has the colour of the fin.
    colour = mix(colour, (132, 101, 54), 0.45 * step(6.80, 7.05, d))
    # Where fins stand on the body.
    colour *= (1 - 0.25 * (s < 0.03) * ((d > 3.0) & (d < 3.46) | (d > 3.6) & (d < 6.8)))[..., None]
    colour *= (1 - 0.40 * step(1.0, 0.5, np.hypot((d - 1.86) / 0.13, (y - 0.59) / 0.17)))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.16, 0.02, behind) * (behind >= 0) * step(1.4, 2.4, k) * step(7.0, 6.0, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, s, t), colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, s, t):
    """Brown crown and cheeks, marbled finer than the trunk, over a pale throat; a pale hem along the gill cover."""
    crown = np.interp(d, [0.0, 0.17, 0.30, 0.455, 0.735, 1.16, 1.59], [0.70, 0.862, 0.930, 0.994, 1.076, 1.176, 1.276])
    down = crown - y
    head = ramp(down, [0.0, 0.10, 0.25, 0.45, 0.65, 0.85], [(98, 78, 42), (112, 88, 47), (138, 108, 56), (160, 128, 68), (176, 146, 84), (190, 162, 104)])
    head = mix(head, (116, 104, 56), 0.30 * step(0.2, 1.4, CLOUD(d + 7, s + 1)))
    head *= (1 + 0.05 * (noise(d * 26, s * 26, 5) - 0.5))[..., None]
    more = np.interp(down, [0.0, 0.2, 0.45, 0.65], [0.40, 0.15, -0.20, -0.75]) + np.interp(d, [0.1, 0.5, 1.7], [-0.25, -0.15, 0.10])
    field = 0.70 * BROAD(d, s) + 0.80 * FINE(d, s) + 0.4 * CLOUD(d, s) + more
    head = mix(head, DARK, 0.80 * (0.55 * step(-0.10, 0.50, field) + 0.45 * step(0.5, 1.2, field)) * step(0.02, 0.16, d))

    # Relief: the cheek, the bulge of the gill cover, the groove between them.
    head *= (1 + 0.13 * step(0.40, 0.06, np.hypot(d - 0.95, (y - 0.70) * 1.1)))[..., None]
    head *= (1 + 0.13 * step(0.32, 0.06, np.hypot(d - 1.48, (y - 0.72) * 0.8)))[..., None]
    head *= (1 - 0.20 * line(d, y, [(1.16, 1.00), (1.24, 0.80), (1.22, 0.58), (1.10, 0.40)], 0.008, 0.075) * (k > 1.8))[..., None]

    # Throat and lower face are pale.
    border = np.interp(d, [0.40, 0.67, 1.0, 1.4, 1.75], [0.50, 0.47, 0.44, 0.42, 0.44]) + 0.035 * BROAD(d + 3, s)
    below = step(-0.05, 0.06, border - y) * (ring > 2.8)
    head = mix(head, ramp(y, [0.22, 0.36, 0.50], [(238, 229, 204), CREAM, (216, 198, 156)]), below)
    # The gill cover ends in a soft pale hem, broad on the throat.
    rim = GILL_RING - ring
    head = mix(head, (214, 194, 148), 0.70 * step(0.13, 0.07, rim) * step(1.05, 0.85, y))
    head *= (1 - 0.30 * step(0.06, 0.02, np.abs(rim - 0.17)) * step(1.05, 0.85, y))[..., None]

    # The fleshy upper lip, paler than the snout, over the dark slit of the mouth, which ends under the eye.
    lip = (ring < MOUTH) & (k <= LIP + 0.01) & (d < 0.68)
    roll = ramp(k, [4.10, 4.35, 4.75, 4.92, 5.0], [(142, 112, 62), (186, 156, 100), (196, 168, 114), (138, 98, 66), (80, 50, 36)])
    head = mix(head, roll, 0.90 * lip * step(4.10, 4.30, k) * step(0.69, 0.54, d))
    head *= (1 - 0.28 * lip * step(0.69, 0.54, d) * step(0.14, 0.04, np.abs(k - 4.12)))[..., None]
    head = mix(head, (84, 58, 40), 0.70 * line(d, y, [(0.62, 0.485), (0.72, 0.445)], 0.008) * (k > 4))

    # Hind nostrils, and the eye in a ring of dark skin.
    head = mix(head, (30, 24, 18), 0.85 * (np.hypot(d - 0.335, x - 0.200) < 0.022) * (k < 2.5))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (62, 47, 28), 0.60 * step(1.75, 1.25, socket) * (x > 0.2))
    return head


def paint_jaw(attrs):
    """Pale like the throat, the lip yellowish and a little clouded."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.15, 1.6, 2.2, 3.0, 4.0], [(104, 72, 48), (174, 142, 92), (192, 164, 112), (218, 202, 160), (232, 221, 190), CREAM])
    colour *= (1 - 0.22 * step(2.4, 1.2, attrs[..., 4]) * step(3.0, 2.0, k))[..., None]     # its front faces ahead, into the light
    return mix(colour, (124, 98, 60), 0.55 * step(0.5, 1.1, FINE(d + 4, k * 0.12 + attrs[..., 0])) * step(2.6, 1.8, k))


def paint_eye(attrs):
    """Small: a blue-black pupil in a brass ring with a dark hem, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.8], [(214, 176, 98), (156, 118, 62)])
    colour = np.where((radius < 0.60)[..., None], (16, 19, 30), colour)
    colour = np.where((radius > 0.94)[..., None], (52, 40, 26), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.12)[..., None], (232, 236, 238), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel():
    """A strip from root to tip: yellowish brown, pale towards the end."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    return ramp(s, [0.0, 0.25, 0.6, 1.0], [(168, 134, 82), (198, 168, 114), (224, 204, 160), (240, 228, 198)])


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_marbled(m, d, s, base, more, edge=0.70, hem=0.80):
    """A fin over which the marbling of the body runs on: lighter than the back, with a dark edge."""
    colour = np.broadcast_to(np.array(base, float), m.along.shape + (3,)) * (1.04 - 0.14 * np.clip(m.along, 0, 1))[..., None]
    colour = mix(colour, np.array(base) * 0.72, 0.45 * (m.ray < 0.009))
    colour = mix(colour, DARK, 0.84 * marbling(d, s, more))
    return mix(colour, (40, 31, 22), edge * step(hem, hem + 0.12, m.along))


def paint_dorsal_1(m, p, q, fin):
    return paint_marbled(m, p, top(p) - q, (160, 122, 62), 0.10), rounded(m)


def paint_dorsal_2(m, p, q, fin):
    s = top(p) - q
    colour = paint_marbled(m, p + 0.35 * s, s, (164, 124, 62), 0.05, 0.62, 0.84)     # the pattern leans back with the rays
    return mix(hide(p, np.maximum(s, 0), np.zeros(p.shape)), colour, step(-0.02, 0.14, m.along)), rounded(m, 0.025)


def paint_anal(m, p, q, fin):
    """Paler than the dorsal fins, with few blotches."""
    s = half_girth(p) + bot(p) - q
    colour = paint_marbled(m, p - 0.35 * (bot(p) - q), s, (186, 154, 92), np.interp(p, [4.0, 5.5, 7.0], [-1.00, -0.45, 0.0]), 0.66, 0.80)
    return colour, rounded(m, 0.025)


def paint_caudal(m, p, q, fin):
    s = 0.5 * half_girth(6.9) + (AXIS - q)
    colour = paint_marbled(m, p, s, (158, 120, 62), 0.15, 0.75, 0.80)
    return mix(hide(p, s, np.full(p.shape, 0.5)), colour, step(7.05, 7.3, p)), rounded(m)


def paint_pectoral(m, p, q, fin):
    colour = paint_marbled(m, p * 0.8 + 2.1, q * 1.3 + 0.5, (134, 102, 54), 0.30, 0.55, 0.80)
    return mix(colour, (74, 56, 34), 0.45 * step(0.10, 0.03, m.position)), rounded(m)


def paint_pelvic(m, p, q, fin):
    """Yellowish brown, the thread pale."""
    colour = ramp(p, [0.0, 0.25, 0.48, 0.75], [(198, 168, 112), (184, 146, 82), (206, 176, 118), (234, 218, 180)])
    return mix(colour, (92, 68, 38), 0.55 * step(0.3, 0.9, FINE(p + 9, q * 1.2)) * (p < 0.42)), rounded(m, 0.0)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 160, 142)), ("gills", (66, 44, 34))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 2, 5, FOLD - 1], [(214, 198, 160), (196, 158, 132), (164, 102, 90), (92, 48, 44)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    px, py = LAYOUT["barbel"]
    strip = paint_barbel()
    box = slice(py, py + strip.shape[0]), slice(px, px + strip.shape[1])
    colour[box], alpha[box] = strip, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q, fin = attrs[..., 0], attrs[..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Just above the bottom: it breathes, the barbel feels about, a slow ripple runs through the tail and its fins.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 50), ("tail", 2.6, 110), ("stalk", 3.6, 170), ("caudal_fin", 4.6, 230)])
    idle.rotate("dorsal_fin_1", lambda phase: (0, 1.0 * sine(phase, 1, 20), 2.5 * sine(phase, 1, 60)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (-6 + 10 * sine(phase, 2, l)), s * 7 * sine(phase, 2, l + 70)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), s * (-4 + 6 * sine(phase, 1, l + 40)), 0))
    idle.rotate("chin_barbel", lambda phase: (8 * sine(phase, 2, 100), 10 * sine(phase, 1, 20), 0))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.02 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at half a length a second, one calm beat a second: the front stays almost straight, behind the belly
    # the body winds like that of an eel.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 7.5, 40), ("tail", 11.5, 95), ("stalk", 14.0, 155), ("caudal_fin", 14.0, 215)])
    swim.rotate("dorsal_fin_1", lambda phase: (-6, 1.2 * sine(phase, 1, 60), 3.0 * sine(phase, 1, 100)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3, s * (12 + 4 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * (4 + 3 * sine(phase, 1, 60)), 0))
    swim.rotate("chin_barbel", lambda phase: (18 + 4 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    clips["swim"] = swim

    # Fleeing: four and a half beats a second, fins folded. The long fins are part of the body and stay up.
    dart = animkit.Clip(0.2222, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 40), ("tail", 15.5, 95), ("stalk", 18.0, 155), ("caudal_fin", 17.0, 215)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.35, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 22, 0))
    dart.hold("chin_barbel", "rotation", (55, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.58 + 0.10 * max(0.0, curl(phase)) + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -11), ("tail", -14), ("stalk", -15), ("caudal_fin", -13)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.hold(f"pelvic_{side}", "rotation", (0, sign * 22, 0))
    # the lower pectoral fin is pressed flat under the body, the upper one flaps
    flop.hold("pectoral_left", "rotation", (0, -44, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 30 - 14 * max(0.0, curl(phase)), 0))
    flop.hold("chin_barbel", "rotation", (50, 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
