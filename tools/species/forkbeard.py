"""Forkbeard (Phycis phycis): model, texture and animations.

    python tools/species/forkbeard.py            writes the three asset files
    python tools/species/forkbeard.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the edge of the
tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. The anal fin
reaches down to 0, the belly to 0.32. Proportions are measured on photographs of living fish from the side: gill
cover up to 23 % of the total length, eye at 7 %, greatest depth 22 %, first dorsal fin from 27 to 36 %, second from
37 % and anal fin from 42 % almost to the tail fin, pelvic threads a quarter of the length.

The second dorsal and the anal fin have to bend with the fish: every bone behind the belly carries its own piece of
them, cut exactly at the joints. The pieces are flat and lie in the plane the joints turn in, so their edges stay
together however far the body bends.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "forkbeard"
WIDTH, HEIGHT = 256, 192
DENSITY = 44        # texels per unit: a texel is about 1.4 mm of fish
EYE_DENSITY = 66
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.28, 1.595, 0.480, 0.362),
    (1.62, 1.632, 0.425, 0.376),
    (2.05, 1.600, 0.355, 0.382),
    (2.60, 1.520, 0.320, 0.362),
    (3.20, 1.435, 0.375, 0.300),
    (3.70, 1.362, 0.447, 0.228),
    (4.10, 1.300, 0.520, 0.168),
    (4.50, 1.215, 0.625, 0.110),
    (4.75, 1.152, 0.740, 0.078),
    (4.88, 1.115, 0.805, 0.062),
    (5.20, 1.115, 0.805, 0.062),
])
JOINTS = (2.05, 3.20, 4.10, 4.88)       # body | rear | tail | stalk | caudal fin
AXIS = 0.96                             # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. An egg with a narrower back in front, a blade behind.
FRONT_SHAPE = np.array([(0.37, 0.030), (0.72, 0.145), (0.965, 0.370), (1.00, 0.610), (0.82, 0.835), (0.44, 0.970)])
TAIL_SHAPE = np.array([(0.40, 0.035), (0.76, 0.160), (1.00, 0.380), (0.98, 0.620), (0.76, 0.845), (0.40, 0.965)])
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile of
# the blunt snout on the plane of symmetry; from there the snout sweeps round to the corners of the mouth. The eye
# lies between the points 2 and 3, right below the edge of the crown.
HEAD = [
    [(0.100, 0.000, 1.165), (0.050, 0.000, 1.140), (0.015, 0.000, 1.100), (0.000, 0.000, 1.050), (0.010, 0.000, 0.990),
     (0.048, 0.000, 0.925), (0.140, 0.000, 0.940), (0.220, 0.000, 0.940)],
    [(0.110, 0.000, 1.168), (0.075, 0.085, 1.142), (0.048, 0.120, 1.100), (0.035, 0.132, 1.046), (0.044, 0.134, 0.982),
     (0.078, 0.127, 0.912), (0.160, 0.060, 0.930), (0.230, 0.000, 0.930)],
    [(0.180, 0.000, 1.186), (0.160, 0.108, 1.166), (0.140, 0.168, 1.118), (0.125, 0.190, 1.040), (0.125, 0.196, 0.960),
     (0.140, 0.188, 0.888), (0.200, 0.090, 0.912), (0.250, 0.000, 0.912)],
    # the front edge of the eye
    [(0.285, 0.000, 1.216), (0.280, 0.118, 1.200), (0.270, 0.198, 1.152), (0.258, 0.232, 1.030), (0.252, 0.240, 0.940),
     (0.250, 0.230, 0.842), (0.250, 0.110, 0.875), (0.250, 0.000, 0.875)],
    # its hind edge, and the corner of the mouth: the last points are the throat
    [(0.560, 0.000, 1.330), (0.560, 0.130, 1.312), (0.555, 0.232, 1.232), (0.545, 0.288, 1.040), (0.530, 0.298, 0.880),
     (0.515, 0.278, 0.742), (0.500, 0.170, 0.672), (0.480, 0.000, 0.656)],
    # the cheek, then the edge of the gill cover, which runs forward below
    [(0.860, 0.000, 1.468), (0.860, 0.140, 1.446), (0.870, 0.262, 1.356), (0.885, 0.334, 1.160), (0.870, 0.350, 0.940),
     (0.840, 0.318, 0.742), (0.780, 0.190, 0.622), (0.730, 0.000, 0.600)],
    [(1.140, 0.000, 1.560), (1.150, 0.145, 1.538), (1.190, 0.280, 1.440), (1.265, 0.362, 1.220), (1.280, 0.382, 0.970),
     (1.200, 0.350, 0.745), (1.060, 0.208, 0.582), (0.980, 0.000, 0.552)],
]
STEP = (0.0, 0.0, 0.008, 0.024, 0.034, 0.030, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    points = []
    for i, d in enumerate(ds):
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 2.0) / 2.0, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.005 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the fin, which turns inside it
    end = section(JOINTS[3]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.05, 0.10, 0.16, 0.20, 0.20, 0.16, 0.10, 0.05)
    return [
        *head,
        shoulder,
        section([1.60, 1.60, 1.62, 1.65, 1.66, 1.62, 1.55, 1.50]),
        section(JOINTS[0]),
        section(2.60),
        section(JOINTS[1]),
        section(JOINTS[2]),
        section(JOINTS[3]),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_STALK = 4, 6, 9, 11, 12
EYE = dict(d=0.408, y=1.092, radius=0.108)
EYE_RIM = 1.15  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 90), "anal": (134, 90), "caudal": (2, 146), "pectoral": (42, 146), "dorsal_1": (104, 146),
          "jaw": (134, 146), "eye": (164, 146), "barbel": (188, 146), "mouth": (218, 146), "gills": (228, 146), "fold": (238, 146)}
FOLD = 12  # length of the strip from the throat's edge into the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outer edges of the two long fins: even bands with a rounded end that stays clear of the tail fin.
DORSAL_EDGE = [(2.10, 1.830), (2.18, 1.945), (2.30, 2.000), (2.46, 2.000), (2.75, 1.955), (3.15, 1.880), (3.60, 1.800), (4.10, 1.700),
               (4.50, 1.605), (4.72, 1.520), (4.84, 1.425), (4.88, 1.310), (4.87, 1.180)]
ANAL_EDGE = [(2.38, 0.235), (2.46, 0.110), (2.60, 0.025), (2.76, 0.000), (3.00, 0.025), (3.40, 0.105), (3.85, 0.185), (4.25, 0.245),
             (4.60, 0.330), (4.78, 0.430), (4.86, 0.560), (4.85, 0.710)]
DORSAL_BASE, ANAL_BASE = (2.075, 4.80), (2.33, 4.78)
DORSAL_CUTS = (2.055, 2.28, 3.20, 4.10, 4.68, 4.94)
ANAL_CUTS = (2.29, 2.60, 3.20, 4.10, 4.68, 4.92)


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
    tips = along_contour([(1.56, 1.720), (1.68, 1.900), (1.79, 2.010), (1.89, 2.050), (1.965, 2.015), (2.005, 1.900), (2.01, 1.720)], 9)
    dorsal_1 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(1.53, 1.97, 9), tips)]
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 44), along_contour(DORSAL_EDGE, 44))]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 40), along_contour(ANAL_EDGE, 40))]

    # Tail fin: a small rounded paddle on a narrow stalk.
    half = [(LENGTH, 0.0), (LENGTH - 0.012, 0.12), (LENGTH - 0.055, 0.235), (LENGTH - 0.135, 0.330), (LENGTH - 0.25, 0.378), (LENGTH - 0.37, 0.350), (LENGTH - 0.50, 0.270), (LENGTH - 0.61, 0.190)]
    half = along_contour(half, 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.93, AXIS + 0.130 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.36, 0.120), (0.54, 0.150), (0.69, 0.140), (0.79, 0.085), (0.82, 0.010), (0.78, -0.070), (0.68, -0.135), (0.54, -0.165), (0.40, -0.160), (0.27, -0.125)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 11), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 3, 8], embed=0.07),
        "dorsal_2": LongFin("dorsal_2", dorsal_2, DORSAL_CUTS, top, 1),
        "anal": LongFin("anal", anal, ANAL_CUTS, bot, -1),
        "caudal": Fin(caudal, [0, 3, 6, 10, 13, 16], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 7, 10], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.345, 0.905, z(1.40)])
PECTORAL_ALONG = unit([0.56, 0.02, 0.82])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 0.88, -0.10]), PECTORAL_ALONG))

# The lower jaw: a shallow trough that closes just behind the overhanging upper lip. Ring 0 is again the profile on the
# plane of symmetry. Points: middle of the floor, upper edge of the lip, side of the jaw, edge of the chin, middle of the chin.
JAW = [
    [(0.170, 0.000, 0.895), (0.066, 0.000, 0.921), (0.082, 0.000, 0.865), (0.130, 0.000, 0.815), (0.200, 0.000, 0.780)],
    [(0.180, 0.000, 0.890), (0.095, 0.116, 0.906), (0.110, 0.108, 0.848), (0.155, 0.080, 0.796), (0.215, 0.000, 0.768)],
    [(0.260, 0.000, 0.830), (0.250, 0.215, 0.846), (0.250, 0.210, 0.790), (0.265, 0.148, 0.738), (0.290, 0.000, 0.718)],
    [(0.560, 0.000, 0.725), (0.540, 0.258, 0.750), (0.530, 0.256, 0.722), (0.505, 0.166, 0.676), (0.480, 0.000, 0.655)],
]
JAW_PIVOT = np.array([0.0, 0.765, z(0.505)])
GAPE = 32  # degrees of a strike

# The barbel on the chin and the mark of the species: each pelvic fin is one thread, forked in two. Points d, x, y,
# thickness. The model holds the threads trailing below the belly; in idle they swing forwards and feel about. Their
# hind ends lie flatter than their roots, so that they hang straight down when the roots point forward, as in life.
BARBEL = [(0.190, 0.000, 0.790, 0.024), (0.100, 0.000, 0.665, 0.019), (-0.030, 0.000, 0.590, 0.007)]
THREAD = [(0.975, 0.115, 0.625, 0.040), (1.160, 0.150, 0.490, 0.032), (1.540, 0.185, 0.320, 0.024), (1.910, 0.215, 0.200, 0.019), (2.240, 0.225, 0.130, 0.007)]
BRANCH = [(1.130, 0.145, 0.505, 0.026), (1.490, 0.255, 0.265, 0.021), (1.830, 0.320, 0.150, 0.007)]
PELVIC_ORIGIN = np.array([0.115, 0.620, z(0.975)])
STRIP_SIZE = (24, 6)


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
        u, v = x + 1 + share[i] * STRIP_SIZE[0], x + 1 + share[i + 1] * STRIP_SIZE[0]
        for k in range(3):
            m, row = (k + 1) % 3, y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=(centres[i] + centres[i + 1]) / 2, island="barbel", mirrored=True)


def ribbon(mesh, line, width, side=1, shares=(0, 1)):
    """A thread as seen from afar: a flat band, wider than the thread is, or it would vanish between the pixels."""
    points = [np.array([x * side, y, z(d)]) for d, x, y, _ in line]
    x, y = LAYOUT["barbel"]
    share = x + 1 + np.linspace(*shares, len(points)) * STRIP_SIZE[0]
    for i in range(len(points) - 1):
        way = points[i + 1] - points[i]
        # leaning towards the light above, like the upper faces of the full thread
        across = unit(np.cross(way, (0.62 * side, 0.78, 0))) * width / 2
        a, b = across, across * (0.6 if i == len(points) - 2 else 1)
        mesh.add([points[i] - a, points[i + 1] - b, points[i + 1] + b, points[i] + a],
                 [(share[i], y + 2), (share[i + 1], y + 2), (share[i + 1], y + 5), (share[i], y + 5)], outward=(0.62 * side, 0.78, 0), island="barbel", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(1.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    stalk = model.bone("stalk", "tail", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "stalk", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])) - 0.02, z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])) + 0.02, z(ANAL_BASE[0])))
    # set as low as the hind end of its base, so that the fin sinks into the back when it is folded
    model.bone("dorsal_fin_1", "body", (0, float(top(1.97)) - 0.02, z(1.53)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0.08 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_STALK else stalk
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
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_STALK, stalk)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.92, 0.97, 1) + centre - (0, 0, reach)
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
            inside = (0, 0.84 if i < 2 else 0.79, float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0.05))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.222, 0.805, z(0.355)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.214, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.248, 0.732, z(0.530)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")
    tube(barbel, BARBEL)
    for name, side in (("right", 1), ("left", -1)):
        mesh = model.mesh(f"pelvic_{name}")
        tube(mesh, THREAD, side)
        tube(mesh, BRANCH, side, (0.25, 1))

    # Eyes: a six-sided dome under the edge of the crown, looking where that face looks.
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.034) for a in angles]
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
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin")):
        parts[name].add_to(lambda d, front=model.mesh(bone): front if d < JOINTS[1] else tail if d < JOINTS[2] else stalk, LAYOUT[name])
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.3, 1, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_STALK), "stalk": (FIRST_STALK, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"], a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("dorsal_2", "anal"),
                  without=("jaw",), tolerance=0.0095)
    # The threads are what a forkbeard is known by, so they stay when it is small.
    for name, side in (("right", 1), ("left", -1)):
        mesh = model.far[f"pelvic_{name}"] = Mesh()
        ribbon(mesh, [THREAD[0], THREAD[2], THREAD[4]], 0.115, side)
        ribbon(mesh, [BRANCH[0], BRANCH[2]], 0.090, side, (0.25, 1))
    mesh = model.far["chin_barbel"] = Mesh()
    ribbon(mesh, [BARBEL[0], BARBEL[2]], 0.070)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

DUSK = (66, 54, 55)             # the dark band along the fins
HEM = (206, 224, 240)           # their fine bluish margin
PALE = (246, 230, 216)          # throat and belly


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def hide(d, s, t):
    """The skin: reddish brown, darker on the back, a little paler on the belly, with soft clouds and the faint net of small
    scales. `s` is the way round from the middle of the back in units, `t` its share of the way to the belly."""
    front = ramp(t, [0.0, 0.12, 0.28, 0.46, 0.62, 0.78, 0.90, 1.0],
                 [(100, 76, 64), (122, 93, 78), (164, 127, 107), (196, 157, 134), (222, 186, 163), (238, 210, 191), (244, 222, 207), PALE])
    blade = ramp(t, [0.0, 0.12, 0.35, 0.60, 0.85, 1.0],
                 [(102, 78, 67), (124, 95, 81), (172, 133, 114), (202, 160, 138), (206, 168, 147), (184, 150, 132)])
    colour = mix(front, blade, step(2.0, 3.8, d))
    clouds = 0.6 * noise(d * 2.6 + 3, s * 3.4, 21) + 0.4 * noise(d * 6 + 9, s * 7, 22) - 0.5
    colour = colour * (1 + 0.24 * clouds)[..., None]
    colour = mix(colour, (132, 102, 94), 0.40 * step(0.60, 0.85, noise(d * 3.1 + 40, s * 4.6 + 7, 23)) * step(0.12, 0.3, t) * step(0.9, 0.7, t))
    row = np.floor(s * DENSITY / 2)
    pit = (np.mod(np.floor(d * DENSITY) + 2 * np.mod(row, 2), 4) < 2) & (np.mod(np.floor(s * DENSITY), 2) < 1)
    colour *= (1 - 0.060 * pit * step(0.10, 0.25, t))[..., None]
    return colour * (1 + 0.04 * (noise(d * 22, s * 22, 5) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    s = t * np.interp(ring, np.arange(len(rings())), girths())
    colour = hide(d, s, t)
    # The lateral line, a fine seam that sinks from the shoulder to the middle of the flank.
    line = np.interp(d, [1.28, 1.7, 2.2, 2.8, 3.4, 4.9], [1.375, 1.355, 1.275, 1.110, 1.010, 0.960])
    colour = mix(colour, (236, 206, 182), 0.34 * (np.abs(y - line) < 0.0125) * (d > 1.3) * (d < 4.75))
    # Form, painted softly and the same on both sides. It also evens out the steps between the facets.
    form = np.interp(k, [0.0, 0.95, 1.05, 1.95, 2.05, 2.95, 3.05, 3.95, 4.05, 4.95, 5.05, 7.0], [0.92, 0.97, 0.96, 1.01, 1.03, 1.12, 1.10, 1.15, 1.14, 1.12, 1.11, 1.04])
    colour *= form[..., None]
    # The flesh at the root of the tail fin turns into the colour of the fin.
    colour = mix(colour, (150, 120, 108), 0.75 * step(4.70, 5.02, d))
    # Where fins stand on the body.
    colour *= (1 - 0.25 * (s < 0.035) * ((d > 1.5) & (d < 1.98) | (d > 2.06) & (d < 4.8)))[..., None]
    colour *= (1 - 0.32 * step(1.0, 0.4, np.hypot((d - 1.42) / 0.11, (y - 0.905) / 0.13)))[..., None]
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.40 * step(0.22, 0.02, behind) * (behind >= 0) * step(1.4, 2.4, k) * step(7.0, 6.0, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, s), colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, s):
    """Darker than the trunk, with a coppery cheek, over a pale throat and pale lips."""
    crown = np.interp(d, [0.0, 0.10, 0.285, 0.56, 0.86, 1.14, 1.28], [1.05, 1.165, 1.216, 1.330, 1.468, 1.560, 1.595])
    down = crown - y
    head = ramp(down, [0.0, 0.10, 0.25, 0.45, 0.65, 0.85], [(94, 71, 60), (110, 83, 71), (142, 106, 88), (170, 130, 108), (188, 150, 126), (206, 174, 151)])
    head *= (1 + 0.20 * (noise(d * 6 + 5, s * 6, 31) - 0.5) + 0.05 * (noise(d * 22, s * 22, 5) - 0.5))[..., None]

    # Relief: the cheek, the bulge of the gill cover, the groove between them.
    head *= (1 + 0.14 * step(0.30, 0.04, np.hypot(d - 0.70, (y - 0.98) * 1.1)))[..., None]
    head *= (1 + 0.15 * step(0.26, 0.04, np.hypot(d - 1.07, (y - 1.00) * 0.8)))[..., None]
    head *= (1 - 0.18 * line(d, y, [(0.86, 1.28), (0.93, 1.12), (0.91, 0.92), (0.80, 0.75)], 0.010, 0.055) * (k > 1.8))[..., None]

    # Throat.
    border = np.interp(d, [0.30, 0.52, 0.85, 1.28], [0.78, 0.77, 0.73, 0.70])
    head = mix(head, ramp(y, [0.55, 0.68, 0.80], [(242, 228, 214), PALE, (212, 182, 162)]), step(-0.05, 0.07, border - y) * (ring > 2.8))
    # The gill cover ends in a soft pale hem.
    rim = GILL_RING - ring
    head = mix(head, (224, 190, 166), 0.60 * step(0.14, 0.08, rim) * step(1.42, 1.20, y))
    head *= (1 - 0.24 * step(0.09, 0.03, np.abs(rim - 0.22)) * step(1.42, 1.20, y))[..., None]

    # The nape passes into the trunk without an edge.
    girth = np.interp(ring, np.arange(len(rings())), girths())
    head = mix(head, hide(d, s, s / girth) * 0.96, step(4.9, 6.0, ring) * step(3.0, 1.6, k))

    # The fleshy, pale upper lip over the dark slit of the mouth, which ends under the hind edge of the eye.
    lip = (ring < MOUTH) & (k <= LIP + 0.01) & (d < 0.54)
    roll = ramp(k, [4.20, 4.45, 4.78, 4.92, 5.0], [(160, 122, 102), (222, 190, 170), (238, 212, 196), (142, 98, 84), (76, 48, 42)])
    head = mix(head, roll, 0.92 * lip * step(4.20, 4.40, k) * step(0.55, 0.44, d))
    head = mix(head, (84, 56, 48), 0.70 * line(d, y, [(0.49, 0.752), (0.57, 0.722)], 0.010) * (k > 4))

    # Nostrils, and the eye in a ring of dark skin.
    head = mix(head, (32, 24, 22), 0.80 * (np.hypot(d - 0.205, y - 1.128) < 0.022) * (x > 0.1))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(head, (58, 42, 38), 0.60 * step(1.60, 1.15, socket) * (x > 0.12))


def paint_jaw(attrs):
    """Pale like the throat, the lip rosy white."""
    k = attrs[..., 3]
    colour = ramp(k, [1.0, 1.15, 1.6, 2.2, 3.0, 4.0], [(118, 82, 72), (228, 198, 182), (222, 190, 170), (208, 174, 154), (236, 216, 200), PALE])
    return colour * (1 - 0.20 * step(1.8, 0.8, attrs[..., 4]) * step(3.0, 2.0, k))[..., None]     # its front faces ahead, into the light


def paint_eye(attrs):
    """Large and dark: a deep blue pupil that fills most of it, a thin coppery ring, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.8], [(176, 150, 132), (120, 98, 88)])
    colour = np.where((radius < 0.80)[..., None], (22, 30, 62), colour)
    colour = np.where((radius < 0.54)[..., None], (12, 16, 34), colour)
    colour = np.where((radius > 0.98)[..., None], (48, 36, 34), colour)
    colour = np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.28)) < 0.14)[..., None], (226, 232, 240), colour)
    return colour, np.ones(radius.shape, bool)


def paint_strip():
    """The threads and the barbel from root to tip: flesh-coloured, soon whitish."""
    wide, high = STRIP_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    return ramp(s, [0.0, 0.18, 0.45, 1.0], [(214, 188, 170), (236, 222, 212), (248, 244, 242), (250, 252, 255)])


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


def paint_band(m, p, dusk=0.55):
    """An unpaired fin: brown at the base, rays a little lighter than the skin between them, dark outwards, a fine bluish margin."""
    colour = ramp(m.along, [0.0, 0.25, dusk, 0.89, 1.0], [(168, 136, 120), (200, 170, 154), (168, 142, 133), DUSK, DUSK])
    colour = mix(colour, np.array((214, 188, 172)), (0.34 * step(0.95, 0.25, m.along) * (m.ray < 0.013)))
    return colour * (1 + 0.10 * (noise(p * 5 + 11, m.along * 3, 41) - 0.5))[..., None]


def margin(colour, m, width):
    """The hem is a line of even breadth: `width` is its share of the ray's length there."""
    return mix(colour, HEM, 0.92 * step(1 - 1.45 * width, 1 - 0.75 * width, m.along))


def paint_dorsal_1(m, p, q, fin):
    return margin(paint_band(m, p), m, 0.07), rounded(m)


def paint_dorsal_2(m, p, q, fin):
    return margin(paint_band(m, p), m, 0.075), rounded(m, 0.03)


def paint_anal(m, p, q, fin):
    return margin(paint_band(m, p), m, 0.09), rounded(m, 0.03)


def paint_caudal(m, p, q, fin):
    return margin(paint_band(m, p, 0.6), m, 0.05), rounded(m)


def paint_pectoral(m, p, q, fin):
    """Dark all over, warm at the root."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(172, 136, 117), (136, 106, 95), (108, 85, 78), (84, 67, 65)])
    colour = mix(colour, (160, 130, 116), 0.30 * (m.ray < 0.012))
    return margin(colour, m, 0.035) * 0.5 + colour * 0.5, rounded(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (214, 160, 150)), ("gills", (70, 42, 38))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 2, 4, FOLD - 1], [PALE, (200, 158, 140), (166, 104, 96), (92, 48, 44)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    px, py = LAYOUT["barbel"]
    strip = paint_strip()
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

    # Hovering over the bottom: it breathes, a slow ripple runs through the tail and the long fins, and the threads hang
    # forwards and down, each feeling about at its own time.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 50), ("tail", 3.0, 120), ("stalk", 4.0, 190), ("caudal_fin", 6.0, 260)])
    idle.rotate("dorsal_fin_1", lambda phase: (0, 1.0 * sine(phase, 1, 20), 3.0 * sine(phase, 1, 60)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (-6 + 12 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 70)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-108 + 9 * sine(phase, 1, l) + 4 * sine(phase, 2, l + 50), s * (3 + 5 * sine(phase, 1, l + 60)), s * (2 + 5 * sine(phase, 2, l + 110))))
    idle.rotate("chin_barbel", lambda phase: (8 * sine(phase, 2, 100), 10 * sine(phase, 1, 20), 0))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.02 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at half a length a second: calm beats, which only the hind half of the body follows. The threads hang
    # down and trail a little. The long fins ripple with the body alone: tilted by themselves they would tear at its joints.
    swim = animkit.Clip(0.8, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 5.5, 40), ("tail", 9.0, 100), ("stalk", 12.0, 160), ("caudal_fin", 14.0, 220)])
    swim.rotate("dorsal_fin_1", lambda phase: (-4, 1.2 * sine(phase, 1, 60), 3.0 * sine(phase, 1, 100)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3, s * (10 + 4 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-26 + 5 * sine(phase, 1, l * 0.5 + 40), s * 3 + 4 * sine(phase, 1, 70), 0))
    swim.rotate("chin_barbel", lambda phase: (20 + 4 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, first dorsal fin folded, pectorals and threads laid back along the body.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 9.5, 40), ("tail", 14.0, 100), ("stalk", 17.0, 160), ("caudal_fin", 18.0, 220)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.35, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, sign * 2))
        dart.rotate(f"pelvic_{side}", lambda phase, s=sign: (7, s * 3 + 3 * sine(phase, 1, 60), 0))
    dart.hold("chin_barbel", "rotation", (60, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.41 + 0.08 * max(0.0, curl(phase)) + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -11), ("tail", -14), ("stalk", -14), ("caudal_fin", -13)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # the lower pectoral fin is pressed flat under the body, the upper one flaps; the threads lie limp
    flop.hold("pectoral_left", "rotation", (0, -34, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 26 - 14 * max(0.0, curl(phase)), 0))
    flop.rotate("pelvic_left", lambda phase: (-8 + 5 * curl(phase), -4, 0))
    flop.rotate("pelvic_right", lambda phase: (-22 + 8 * curl(phase), 10, 0))
    flop.hold("chin_barbel", "rotation", (40, 0, 0))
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
