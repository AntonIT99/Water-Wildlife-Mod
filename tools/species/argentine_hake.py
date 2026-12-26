"""Argentine hake (Merluccius hubbsi): model, texture and animations.

    python tools/species/argentine_hake.py            writes the three asset files
    python tools/species/argentine_hake.py --layout   writes a texture that shows the layout instead

An adult of 55 cm total length at real size: 16 units to the block, so 8.8 units from the tip of the
lower jaw to the tip of the tail. Lengths below are `d`, units behind that tip; heights are `h`, units
above the line from that tip to the middle of the tail, which runs at y = AXIS. There is hardly a photograph
of this fish from the side, so the proportions follow the characters that tell the hakes apart: head a good
quarter of the length, greatest depth 16.5 %, eye a sixth of the head, upper jaw half of it, pectoral
fins that reach the beginning of the anal fin, a straight tail fin less high than the body.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "argentine_hake"
WIDTH, HEIGHT = 512, 256
DENSITY = 57        # texels per unit: a texel is about 1 mm of fish
FINE_DENSITY = 84   # of the eyes and teeth
LENGTH = 8.8
AXIS = 1.0          # brings the belly to y = 0.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.60, 0.480, -0.700, 0.460),
    (2.10, 0.550, -0.745, 0.520),
    (2.60, 0.605, -0.780, 0.540),
    (3.10, 0.642, -0.800, 0.542),
    (3.50, 0.650, -0.780, 0.528),
    (4.10, 0.622, -0.700, 0.482),
    (4.90, 0.545, -0.565, 0.400),
    (5.70, 0.435, -0.435, 0.300),
    (6.40, 0.325, -0.325, 0.208),
    (7.00, 0.228, -0.240, 0.136),
    (7.40, 0.188, -0.204, 0.102),
    (7.75, 0.186, -0.206, 0.086),
    (8.20, 0.196, -0.216, 0.080),
])
JOINTS = (3.28, 5.45, 7.75)     # body | rear | tail | caudal fin: between the dorsal fins, and at the notch of the long ones
TAIL_MIDDLE = -0.010
# Cross-sections of the trunk: for the eight points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Almost round, widest below the
# middle, where the belly is heavy: so most of the silver flank does not look down, and catches light.
BODY_SHAPE = [(0.29, 0.022), (0.56, 0.088), (0.79, 0.205), (0.94, 0.355), (1.00, 0.540), (0.995, 0.705), (0.80, 0.875), (0.43, 0.973)]
TAIL_SHAPE = [(0.31, 0.030), (0.59, 0.110), (0.81, 0.230), (0.95, 0.375), (1.00, 0.540), (0.99, 0.695), (0.79, 0.862), (0.43, 0.968)]
POINTS = 10     # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there
LIP = 6         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Its top is broad and flat. Rings 0 to 2
# are the upper jaw, which ends behind the tip of the lower one. Between the points 3 and 4 of the rings
# 2 and 3 lies the flat that carries the eye, below it the bulge of the maxilla: the long mouth ends under the hind part of the eye.
HEAD = [
    # tip of the snout
    [(0.090, 0.000, 0.120), (0.094, 0.072, 0.118), (0.108, 0.134, 0.108), (0.134, 0.174, 0.084), (0.155, 0.190, 0.050), (0.166, 0.193, 0.010),
     (0.166, 0.186, -0.032), (0.140, 0.126, -0.032), (0.112, 0.062, -0.032), (0.096, 0.000, -0.032)],
    [(0.410, 0.000, 0.252), (0.410, 0.106, 0.251), (0.412, 0.200, 0.238), (0.416, 0.258, 0.192), (0.420, 0.284, 0.070), (0.420, 0.300, -0.046),
     (0.420, 0.290, -0.142), (0.420, 0.194, -0.122), (0.420, 0.098, -0.112), (0.420, 0.000, -0.112)],
    # front edge of the eye
    [(0.700, 0.000, 0.326), (0.700, 0.128, 0.326), (0.700, 0.240, 0.320), (0.700, 0.308, 0.294), (0.700, 0.362, -0.040), (0.700, 0.384, -0.152),
     (0.700, 0.370, -0.264), (0.700, 0.248, -0.226), (0.700, 0.124, -0.208), (0.700, 0.000, -0.208)],
    # rear edge of the eye and corner of the mouth: the last points are the lower jaw
    [(1.180, 0.000, 0.412), (1.180, 0.154, 0.412), (1.180, 0.288, 0.405), (1.180, 0.376, 0.374), (1.180, 0.452, -0.040), (1.120, 0.468, -0.215),
     (1.040, 0.442, -0.390), (1.040, 0.366, -0.505), (1.040, 0.206, -0.570), (1.040, 0.000, -0.588)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.500, 0.000, 0.464), (1.500, 0.170, 0.463), (1.515, 0.326, 0.450), (1.550, 0.446, 0.392), (1.590, 0.522, 0.070), (1.595, 0.540, -0.150),
     (1.550, 0.524, -0.375), (1.440, 0.418, -0.566), (1.330, 0.242, -0.656), (1.270, 0.000, -0.672)],
    # the gill cover: a dip behind the preopercle, then its plate, whose rear edge is a blunt point high on the side
    [(1.600, 0.000, 0.480), (1.600, 0.170, 0.478), (1.615, 0.326, 0.463), (1.650, 0.446, 0.401), (1.690, 0.512, 0.070), (1.695, 0.528, -0.152),
     (1.650, 0.514, -0.384), (1.530, 0.408, -0.580), (1.410, 0.236, -0.672), (1.340, 0.000, -0.690)],
    [(1.850, 0.000, 0.516), (1.850, 0.174, 0.513), (1.870, 0.334, 0.492), (1.940, 0.464, 0.414), (2.010, 0.552, 0.085), (2.010, 0.568, -0.140),
     (1.930, 0.552, -0.386), (1.750, 0.434, -0.606), (1.590, 0.246, -0.702), (1.500, 0.000, -0.718)],
    [(2.070, 0.000, 0.546), (2.075, 0.176, 0.541), (2.110, 0.340, 0.513), (2.220, 0.480, 0.418), (2.330, 0.558, 0.110), (2.320, 0.575, -0.125),
     (2.200, 0.558, -0.390), (1.980, 0.446, -0.626), (1.770, 0.252, -0.724), (1.660, 0.000, -0.736)],
]
STEP = (0.0, 0.005, 0.018, 0.038, 0.052, 0.054, 0.052, 0.038, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the long cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [0.166, 0.42, 0.70, 1.04, 1.16], [-0.032, -0.142, -0.264, -0.390, -0.430])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, AXIS + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + TAIL_MIDDLE + (end[:, 1] - AXIS - TAIL_MIDDLE) * 0.92
    end[:, 2] += (0.05, 0.09, 0.14, 0.19, 0.23, 0.24, 0.21, 0.16, 0.10, 0.05)
    return [
        *head,
        shoulder,
        section([2.68, 2.68, 2.69, 2.73, 2.78, 2.78, 2.70, 2.58, 2.47, 2.42], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.85, BODY_SHAPE),
        section(4.62, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(6.15, TAIL_SHAPE),
        section(6.80, TAIL_SHAPE),
        section(7.30, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 7, 10, 13, 17
EYE = dict(d=0.940, h=0.158, radius=0.196)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIDES = 10
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * FINE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 134), "dorsal_3": (138, 134), "anal": (252, 134), "anal_2": (360, 134), "caudal": (2, 182), "dorsal_1": (76, 182),
          "pectoral": (136, 182), "pelvic": (136, 216), "jaw": (230, 182), "floor": (300, 182), "palate": (370, 182), "eye": (466, 182), "teeth": (300, 224), "gills": (500, 2)}
PATCH = 6  # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class Sheet(Fin):
    """A fin whose sheet follows its outline closely. The front rays of a triangular fin lie almost along
    its edge; an edge pushed out along them, as `Fin` does it, would run into long empty spikes."""

    def __init__(self, rays, columns, pad=0.025, embed=0.05):
        super().__init__(rays, columns, pad, embed)
        tip = self.rays[:, 1]
        way = np.gradient(tip, axis=0)
        normal = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True)
        middle = len(tip) // 2
        if np.dot(normal[middle], tip[middle] - self.rays[middle, 0]) < 0:
            normal = -normal
        outer = tip + pad * normal
        outer[0] -= pad * self._unit(tip[1] - tip[0])
        outer[-1] += pad * self._unit(tip[-1] - tip[-2])
        for _ in range(20):
            for a, b in zip(self.columns, self.columns[1:]):
                away = np.array([-(outer[b] - outer[a])[1], (outer[b] - outer[a])[0]])
                away *= np.sign(np.dot(away, normal[a] + normal[b])) / np.linalg.norm(away)
                over = max(0.0, max(np.dot(tip[i] - outer[a], away) for i in range(a, b + 1)) + 0.8 * pad)
                outer[a] += over * normal[a]
                outer[b] += over * normal[b]
        self.outer = outer
        every = np.concatenate([self.inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def midline_fin(first, last, edge, contour, columns, count):
    """A fin on the back or belly, from the last ray to the first: where the short front rays overlap
    the next ones, the longer ray counts."""
    rays = [((b, float(edge(b))), tuple(t)) for b, t in zip(np.linspace(first, last, count), along_contour(contour, count))]
    return Sheet(rays[::-1], columns, embed=0.09)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Tail fin: cut off straight, less high than the body is deep.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.45, 0.80, 0.94, 1.0], [8.765, 8.770, 8.790, 8.8, 8.745])
    height = np.interp(share, [0, 0.45, 0.80, 0.94, 1.0], [0.0, 0.255, 0.455, 0.535, 0.555])
    caudal = [((7.77, TAIL_MIDDLE + 0.172 * s), (r, TAIL_MIDDLE + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The long, narrow pectoral fin ends where the anal fin begins.
    pectoral_tips = along_contour([(1.14, 0.140), (1.39, 0.118), (1.45, 0.066), (1.41, -0.005), (1.27, -0.090), (1.05, -0.160), (0.78, -0.205), (0.50, -0.200)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.095, -0.095, 13), pectoral_tips)]
    pelvic_tips = along_contour([(0.74, 0.085), (0.94, 0.056), (0.88, -0.018), (0.68, -0.098), (0.44, -0.125)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.055, -0.055, 7), pelvic_tips)]
    return {
        # a short, high triangle, then the long fin whose hind part rises again behind a notch
        "dorsal_1": midline_fin(2.48, 3.18, top, [(2.70, 1.06), (2.82, 1.265), (2.92, 1.300), (3.05, 1.185), (3.20, 0.965), (3.34, 0.745)], [0, 4, 8, 10], 11),
        "dorsal_2": midline_fin(3.34, 5.46, top, [(3.48, 0.955), (3.60, 1.065), (3.84, 1.085), (4.25, 1.010), (4.70, 0.900), (5.12, 0.775), (5.46, 0.715)], [0, 8, 16, 20, 24], 25),
        "dorsal_3": midline_fin(5.44, 7.12, top, [(5.44, 0.715), (5.62, 0.725), (5.88, 0.780), (6.20, 0.845), (6.52, 0.865), (6.82, 0.815), (7.10, 0.660), (7.25, 0.470), (7.27, 0.330)], [0, 4, 8, 12, 15, 19], 20),
        "anal": midline_fin(3.80, 5.46, bot, [(3.97, -0.945), (4.10, -1.020), (4.34, -1.015), (4.76, -0.900), (5.14, -0.765), (5.46, -0.700)], [0, 7, 14, 17, 19], 20),
        "anal_2": midline_fin(5.44, 7.06, bot, [(5.44, -0.700), (5.62, -0.708), (5.88, -0.765), (6.20, -0.830), (6.50, -0.850), (6.78, -0.800), (7.05, -0.650), (7.20, -0.475), (7.22, -0.345)], [0, 4, 8, 12, 15, 19], 20),
        "caudal": Sheet(caudal, [0, 1, 6, 14, 19, 20], embed=0.12),
        "pectoral": Sheet(pectoral, [0, 2, 4, 8, 12], embed=0.09),
        "pelvic": Sheet(pelvic, [0, 2, 3, 6], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.500, AXIS - 0.130, z(2.42)])
PECTORAL_ALONG = unit([0.30, -0.13, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.36, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.205, AXIS - 0.690, z(2.08)])
PELVIC_ALONG = unit([0.24, -0.22, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.000, 0.110, -0.010, -0.112), (0.080, 0.192, -0.012, -0.176), (0.300, 0.236, -0.074, -0.276), (0.500, 0.304, -0.164, -0.374), (0.780, 0.384, -0.284, -0.496), (1.090, 0.452, -0.398, -0.616)]

# Rows of teeth, one along each jaw: d, half width and height of their roots. They sit inside the lips, so that the
# closed mouth hides all but the foremost of the lower jaw.
TOOTH = 0.095
UPPER_TEETH = [(0.118, 0.050, -0.030), (0.180, 0.150, -0.034), (0.420, 0.256, -0.136), (0.700, 0.336, -0.258), (0.960, 0.398, -0.352)]
LOWER_TEETH = [(0.036, 0.040, -0.026), (0.096, 0.142, -0.022), (0.300, 0.204, -0.080), (0.600, 0.300, -0.212), (0.940, 0.386, -0.348)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(2.5)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.39, z(1.09)))
    notch = JOINTS[1]
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(2.48), z(2.48)))
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(notch), z(3.34)))  # as low as its hind end, where it meets the next one
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(notch), z(notch)))
    model.bone("anal_fin", "rear", (0, AXIS + bot(notch), z(3.80)))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(notch), z(notch)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills(count=4):
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def inside_mouth(mesh, name, points, side, outward):
        """Palate and floor of the mouth, painted as seen from below or above; both halves show the same texels."""
        x, y = LAYOUT[name]
        mesh.add(points, [(x + 1 + (p[2] - z(0)) * DENSITY, y + 1 + abs(p[0]) * DENSITY) for p in points], outward=outward, island=name,
                 attrs=[(abs(p[0]), p[1] - AXIS, p[2] - z(0)) for p in points], mirrored=side < 0)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:     # palate and back of the mouth
            inside_mouth(mesh, "palate", points, side, (0, -1, -0.3))
        elif i == GILL_RING:                # the edge of the gill cover
            mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 8, 9), (1, 2, 7, 8), (2, 3, 6, 7), (3, 4, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        some = [0, 2, 3, 5, 7, 9]  # fewer corners will do inside
        ring = ring[some]
        sleeve = Loft([(ring - centre) * (0.89, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=3)
        sleeve.flat = [loft.flat[index][some] - (reach * DENSITY, 0), loft.flat[index][some]]  # the skin that lies over it
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth, lip, chin = lip - chin, AXIS + lip, AXIS + chin
        sweep = 0.05 if d < 0.05 else 0.03 if d < 0.1 else 0.0
        return [(0, lip - 0.012, z(d)), (w, lip, z(d + sweep)), (0.99 * w, lip - 0.42 * depth, z(d + sweep)), (0.80 * w, lip - 0.76 * depth, z(d + 0.7 * sweep)),
                (0.42 * w, lip - 0.95 * depth, z(d + 0.3 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            inside_mouth(jaw, "floor", points, side, (0, 1, 0))
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS + float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([front[j] * (side, 1, 1) for j in corners], [chin.flat[0][1] * (0, 1) + (chin.flat[0][0][0] + 4, max(0, front[1][1] - front[j][1]) * DENSITY + 0.5) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Teeth: a strip along each jaw, out of which the texture cuts them.
    for row, (mesh, line_, down) in enumerate(((body, UPPER_TEETH, -1), (jaw, LOWER_TEETH, 1))):
        roots = np.array([(x, AXIS + h, z(d)) for d, x, h in line_])
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(roots, axis=0), axis=1))])
        tips = roots + np.array([(-0.012, down * TOOTH * share, 0.0) for share in (0.45, 0.70, 1.0, 1.0, 0.8)])
        x, y = LAYOUT["teeth"][0], LAYOUT["teeth"][1] + row * 12
        place = lambda a, t: (x + along[a] * FINE_DENSITY, y + t * TOOTH * FINE_DENSITY)
        for a in range(len(roots) - 1):
            for side in (1, -1):
                flip = np.array([side, 1, 1])
                mesh.add([roots[a] * flip, roots[a + 1] * flip, tips[a + 1] * flip, tips[a] * flip], [place(a, 0), place(a + 1, 0), place(a + 1, 1), place(a, 1)],
                         outward=(side, 0, -0.5), island="teeth", attrs=[(along[a], 0, row), (along[a + 1], 0, row), (along[a + 1], 1, row), (along[a], 1, row)], mirrored=side < 0)

    # Eyes: a low dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (3, 3), (3, 4), (2, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, AXIS + EYE["h"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + FINE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = 2 * np.pi * (np.arange(EYE_SIDES) + 0.5) / EYE_SIDES
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.038) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % EYE_SIDES], inner[(j + 1) % EYE_SIDES], inner[j]] for j in range(EYE_SIDES)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 9), (4, 5, 8, 9), (5, 6, 7, 8))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("dorsal_3", "dorsal_fin_3"), ("anal", "anal_fin"), ("anal_2", "anal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line starts high over the gill cover and sinks evenly to the middle of the tail.
LATERAL_LINE = [(2.10, 0.375), (2.50, 0.400), (2.95, 0.405), (3.40, 0.380), (3.95, 0.320), (4.60, 0.235), (5.30, 0.145), (6.00, 0.070), (6.70, 0.018), (7.30, -0.006), (8.00, -0.010)]
# From the edge of the back to the belly: pale brass first, then clean silver, then white.
FLANK = ([0.00, 0.08, 0.20, 0.36, 0.55, 0.78, 1.00],
         [(172, 168, 156), (202, 200, 190), (221, 223, 222), (233, 237, 241), (242, 245, 248), (250, 251, 252), (252, 252, 252)])
BACK = ([0.00, 0.40, 0.80, 1.00], [(72, 78, 88), (84, 90, 98), (108, 111, 113), (134, 133, 127)])
BRASS = (196, 170, 112)


def back_edge(d):
    """Height down to which the steel grey of the back reaches: along the lateral line in front, above it behind."""
    return np.interp(d, [2.0, 2.5, 2.95, 3.4, 3.95, 4.6, 5.3, 6.0, 6.7, 7.3, 8.0], [0.38, 0.425, 0.435, 0.415, 0.365, 0.295, 0.215, 0.145, 0.088, 0.060, 0.050])


def line(d, h, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    edge = back_edge(d) + 0.050 * (noise(d * 4.2, h * 3, 1) - 0.5) + 0.030 * (noise(d * 12, h * 9, 2) - 0.5)
    down = np.clip((edge - h) / (edge - bot(d)), 0, 1)
    flank = ramp(down, *FLANK)
    # Long soft clouds: brass under the back, a breath of cold blue in the silver, bright gleams between.
    flank = mix(flank, (228, 212, 172), 0.34 * step(0.00, 0.06, down) * step(0.30, 0.14, down) * step(0.28, 0.66, noise(d * 1.5, h * 5, 3)))
    flank = mix(flank, (210, 221, 232), 0.26 * step(0.16, 0.30, down) * step(0.62, 0.44, down) * step(0.44, 0.74, noise(d * 1.8 + 7, h * 6, 4)))
    flank = mix(flank, (253, 253, 252), 0.65 * step(0.10, 0.22, down) * step(0.66, 0.46, down) * step(0.50, 0.74, noise(d * 2.2 + 3, h * 9, 9)))
    # small scales: every other texel a little lighter, staggered
    flank *= (1 + 0.022 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1) * step(0.95, 0.6, down))[..., None]

    share = np.clip((top(d) - h) / np.maximum(top(d) - edge, 0.05), 0, 1)
    back = ramp(share, *BACK)
    back = mix(back, BRASS, step(0.10, 0.80, share) * (0.16 + 0.16 * noise(d * 1.3 + 11, t * 5, 21)))   # the golden sheen
    back *= (1 + 0.14 * (noise(d * 4.6, t * 14, 5) - 0.5) + 0.07 * (paintkit.cell_random(xs // 2, ys // 2, 6) - 0.5))[..., None]
    colour = mix(flank, back, step(-0.060, 0.050, h - edge))
    # a fine peppering that thins out below the lateral line
    pepper = (paintkit.cell_random(xs // 2, ys // 2, 17) > 0.91) * step(0.26, 0.04, down) * (h < edge)
    colour = mix(colour, (126, 122, 118), 0.30 * pepper)

    colour *= np.interp(k, EASE[0], EASE[1])[..., None]

    # The lateral line, dark over a pale rim.
    beside = paintkit.polyline_distance(d, h + 0.032, LATERAL_LINE)[0]
    colour = mix(colour, (246, 243, 232), 0.50 * step(0.028, 0.012, beside) * step(7.8, 7.4, d))
    colour = mix(colour, (78, 78, 86), 0.78 * line(d, h, LATERAL_LINE, 0.010, 0.011) * step(7.95, 7.5, d))

    # Where fins stand on the body.
    for first, last in ((2.46, 3.20), (3.32, 7.14)):
        colour *= (1 - 0.18 * (t < 0.03) * (d > first) * (d < last))[..., None]
    colour = mix(colour, (212, 212, 218), 0.35 * step(0.06, 0.01, 1 - t) * step(3.78, 4.05, d) * step(7.08, 6.85, d))
    # the dusky axil of the pectoral fin
    colour = mix(colour, (96, 96, 104), 0.65 * step(1.0, 0.60, np.hypot((d - 2.45) / 0.13, (h + 0.130) / 0.125)))
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.85 * step(7.62, 7.96, d + 0.10 * (noise(d * 9, h * 9, 8) - 0.5)))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (246, 247, 248), 0.45 * step(0.36, 0.20, behind) * (h < edge - 0.03) * (k < 7.8))
    colour *= (1 - 0.44 * step(0.15, 0.02, behind) * step(1.8, 2.8, k) * step(8.6, 7.4, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# Low on the flank the skin brightens, because the game leaves every face that looks down in the dark. This also
# eases the steps between the facets, which would run along the whole fish as straight lines.
EASE = ([0.0, 1.0, 2.0, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 9.0], [0.92, 0.95, 0.97, 0.97, 1.00, 0.98, 1.03, 1.00, 1.06, 1.06, 1.02])

# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.560, 0.31), (1.628, 0.14), (1.642, -0.06), (1.625, -0.22), (1.580, -0.39), (1.470, -0.57), (1.360, -0.66)]


def paint_head(mask, x, h, d, k, ring, xs, ys):
    """Slate crown and snout, silver cheek with brassy and blue clouds, white throat, dusky lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # height between the crown and the throat, from the outline of the head
    crown_h = np.interp(d, [0.09, 0.41, 0.70, 1.18, 1.50, 2.07], [0.120, 0.252, 0.326, 0.412, 0.464, 0.546])
    throat_h = np.interp(d, [0.09, 0.70, 1.04, 1.27, 1.66], [-0.18, -0.45, -0.588, -0.672, -0.736])
    down = (crown_h - h) / (crown_h - throat_h)
    down = down + 0.05 * (noise(bd * 6, bh * 6, 11) - 0.5)
    head = ramp(down, [0.00, 0.06, 0.12, 0.21, 0.36, 0.56, 0.78, 1.00],
                [(74, 79, 88), (88, 92, 98), (124, 125, 125), (182, 181, 176), (214, 216, 217), (232, 235, 239), (247, 248, 250), (252, 252, 252)])
    head *= (1 + 0.10 * (noise(bd * 8, bh * 10, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, BRASS, 0.20 * step(0.05, 0.11, down) * step(0.32, 0.18, down) * step(0.36, 0.66, noise(d * 3.2 + 5, h * 4, 22)))
    # over the brain the skin is clear and shines paler: the V of ridges on the crown of a hake
    ridge = np.abs(x - np.interp(d, [0.80, 1.90], [0.185, 0.024]))
    head = mix(head, (150, 150, 148), 0.55 * step(0.034, 0.010, ridge) * (k < 2) * step(0.76, 0.90, d) * step(1.94, 1.82, d))

    # clouds on cheek and gill cover
    side = step(0.22, 0.32, down) * step(0.92, 0.74, down) * step(1.05, 1.22, d)
    cloud = 0.7 * noise(d * 4.6 + h * 3.0 + 2, h * 4.8 - d * 2.7, 15) + 0.3 * noise(bd * 12, bh * 12, 16)
    head = mix(head, (190, 184, 174), 0.36 * side * step(0.50, 0.70, cloud) * step(0.80, 0.60, down))
    head = mix(head, (252, 252, 252), 0.60 * side * step(0.48, 0.30, cloud))
    head = mix(head, (150, 160, 176), 0.40 * step(1.0, 0.5, np.hypot((d - 1.94) / 0.25, (h - 0.15) / 0.19)))  # bluish shimmer high on the gill cover

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    along_h = PREOPERCLE_EDGE[::-1]
    edge_d = np.interp(h, [p[1] for p in along_h], [p[0] for p in along_h])
    cover, low = d > edge_d, step(0.31, 0.15, h) * (k > 3) * step(8.8, 8.0, k)
    head = mix(head, (252, 252, 252), 0.45 * low * ~cover * step(0.055, 0.020, edge))
    head *= (1 - 0.25 * low * cover * step(0.065, 0.010, edge))[..., None]
    # rear edge of the gill cover: a dark crease, then the pale membrane
    head *= (1 - 0.25 * step(0.14, 0.05, np.abs(ring - (GILL_RING - 0.34))) * step(2.8, 3.4, k) * step(8.4, 7.6, k))[..., None]
    head = mix(head, (244, 245, 247), 0.60 * step(GILL_RING - 0.22, GILL_RING - 0.12, ring) * step(2.8, 3.4, k) * step(8.6, 7.8, k))

    # The upper jaw: a long bone, pale with a dusky rim, whose hind end widens behind the corner of the mouth.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.09, 0.35, 0.80, 1.04, 1.14], [0.050, 0.068, 0.108, 0.124, 0.050])
    lip = (h < lip_top) & (h > cleft - 0.02) & (d < 1.14)
    head = mix(head, (196, 196, 200), 0.75 * lip)
    head *= (1 - 0.34 * (np.abs(h - lip_top - 0.010) < 0.012) * (d < 1.14) * (d > 0.20) * (k > 3))[..., None]
    head = mix(head, (56, 56, 64), 0.75 * (h < cleft + 0.022) * (h > cleft - 0.016) * (d < 1.06) * (k > 4.5))
    head = mix(head, (70, 74, 82), 0.65 * step(0.36, 0.10, d) * (h > lip_top))
    head = mix(head, (246, 247, 249), 0.75 * step(1.26, 1.04, d) * step(-0.02, -0.05, h - cleft) * (d > 0.98))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (112, 114, 122), 0.55 * step(1.38, 1.14, socket) * (k > 2.6))
    for at_d, at_h in ((0.640, 0.190), (0.575, 0.170)):
        head = mix(head, (34, 34, 42), 0.90 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.0150) * (k > 2))
    return head


def paint_jaw(attrs):
    """Dusky lip and tip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 2.6, 3.5, 5.0], [(150, 151, 158), (190, 191, 197), (222, 224, 228), (240, 241, 244), (250, 250, 251), (252, 252, 252)])
    colour = mix(colour, (96, 99, 107), 0.80 * step(0.34, 0.06, d) * step(5.8, 2.8, k))
    colour = mix(colour, (246, 247, 249), 0.70 * step(0.78, 1.06, d) * step(1.05, 1.5, k))  # as on the head behind it
    colour *= (1 + 0.07 * (noise(d * 12, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (58, 58, 66), 0.65 * (k < 1.14))


def paint_palate(attrs):
    """The mouth of a hake is black inside."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.10, 0.45, 0.80, 1.04], [(70, 62, 70), (44, 40, 48), (30, 27, 34), (19, 17, 23)])
    rim = np.interp(d, [0.10, 0.166, 0.42, 0.70, 1.04], [0.09, 0.186, 0.290, 0.370, 0.442]) - x
    return mix(colour, (128, 112, 116), 0.70 * (rim < 0.026))


def paint_floor(attrs):
    """A dusky tongue on the black floor of the lower jaw."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.00, 0.30, 0.70, 1.09], [(60, 54, 62), (44, 39, 47), (32, 28, 35), (20, 18, 24)])
    tongue = step(1.05, 0.80, np.hypot((d - 0.62) / 0.28, x / 0.13))
    colour = mix(colour, (92, 72, 78), 0.55 * tongue)
    rim = np.interp(d, [0.00, 0.05, 0.11, 0.30, 0.50, 0.78, 1.09], [0.0, 0.090, 0.186, 0.236, 0.304, 0.384, 0.452]) - x
    return mix(colour, (104, 104, 112), 0.85 * ((rim < 0.026) | (d < 0.05)))  # the lip


def paint_teeth(attrs):
    """Long, thin, well separated teeth, every other one shorter."""
    along, height = np.floor(attrs[..., 0] * FINE_DENSITY).astype(int), attrs[..., 1]
    long_, short = along % 8 == 2, along % 8 == 6
    reach = np.where(long_, 1.0, np.where(short, 0.62, 0.0))
    thick = ((along % 8 == 3) & (height < 0.40)) | ((along % 8 == 7) & (height < 0.20))
    colour = ramp(height, [0.0, 0.3, 1.0], [(204, 190, 184), (238, 236, 230), (252, 252, 250)])
    return colour, (height <= reach) & (long_ | short) | thick


def paint_eye(attrs):
    """Silver iris with a breath of gold, a bright ring round the large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 211, 200), (190, 181, 154), (116, 109, 92)])
    colour = mix(colour, (92, 90, 92), 0.60 * step(0.74, 0.92, radius))
    colour = np.where((radius < 0.66)[..., None], (232, 208, 140), colour)
    colour = np.where((radius < 0.585)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.95)[..., None], (60, 62, 72), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.080)[..., None], (246, 248, 250), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.009):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.gap > 0.075)
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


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


TAIL_ROOT = (152, 152, 154)


def paint_dorsal(m, seed):
    """Pale smoky grey, with a dusky edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.62, 0.82, 0.94, 1.0], [(120, 122, 126), (160, 162, 166), (184, 186, 190), (152, 154, 160), (94, 97, 106), (78, 81, 90)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (104, 106, 114), 0.42)
    return colour, rounded(m)


def paint_anal(m, seed):
    """Whitish, a little dusky along the edge."""
    colour = ramp(m.along, [0.0, 0.20, 0.60, 0.84, 1.0], [(244, 245, 247), (232, 234, 238), (216, 219, 225), (184, 188, 197), (144, 148, 158)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    return rays_of(m, colour, (172, 176, 186), 0.42), rounded(m)


def paint_caudal(m):
    """The grey of the tail stalk darkens towards the straight edge, which has a fine white hem."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.10, 0.36, 0.66, 0.88, 1.0], [TAIL_ROOT, (140, 142, 147), (112, 115, 124), (74, 78, 88), (56, 60, 70)])
    colour = mix(colour, (66, 70, 80), 0.45 * step(0.36, 0.06, middle) * step(0.0, 0.2, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    colour = rays_of(m, colour, (62, 66, 76), 0.40, branch=0.45)
    colour = mix(colour, (196, 199, 206), 0.60 * (m.along > 0.970) * (middle > 0.10))
    return colour, rounded(m, 0.012)


def paint_pectoral(m):
    """Smoky, blackish towards the tip."""
    colour = ramp(m.along, [0.0, 0.12, 0.40, 0.72, 1.0], [(142, 143, 148), (172, 174, 180), (156, 159, 167), (106, 109, 119), (62, 65, 75)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (76, 79, 90), 0.42, branch=2)
    return mix(colour, (62, 65, 76), 0.60 * step(0.09, 0.04, m.position)), rounded(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 248, 249), (232, 232, 236), (184, 186, 194)])
    return rays_of(m, colour, (178, 180, 188), 0.40), rounded(m)


FIN_PAINTERS = {"dorsal_1": lambda m: paint_dorsal(m, 41), "dorsal_2": lambda m: paint_dorsal(m, 42), "dorsal_3": lambda m: paint_dorsal(m, 43),
                "anal": lambda m: paint_anal(m, 51), "anal_2": lambda m: paint_anal(m, 52), "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("palate", paint_palate), ("floor", paint_floor)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (78, 60, 62), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("eye", paint_eye), ("teeth", paint_teeth)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        cut_colour, cut_alpha = painter(attrs)
        colour[mask], alpha[mask] = cut_colour[mask], cut_alpha[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(attrs[..., 0], attrs[..., 1], parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the long pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.2, 50), ("tail", 2.2, 110), ("caudal_fin", 3.6, 170)])
    for bone, sign, lag in (("dorsal_fin_1", 1, 0), ("dorsal_fin_2", 1, 60), ("dorsal_fin_3", 1, 90), ("anal_fin", -1, 60), ("anal_fin_2", -1, 90)):
        idle.rotate(bone, lambda phase, s=sign, l=lag: (0, 0, s * 2.6 * animkit.sine(phase, 2, l)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * (-13 + 12 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second: 1.7 beats. The head hardly turns, the wave grows down the long body.
    swim = animkit.Clip(0.6, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 5.5, 40), ("tail", 9.5, 105), ("caudal_fin", 12.0, 170)])
    for bone, sign, lag in (("dorsal_fin_2", 1, 170), ("dorsal_fin_3", 1, 190), ("anal_fin", -1, 170), ("anal_fin_2", -1, 190)):
        swim.rotate(bone, lambda phase, s=sign, l=lag: (0, 0, s * 3.0 * animkit.sine(phase, 1, l)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (2, s * (7 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: almost six beats a second, the whole tail whips, fins folded.
    dart = animkit.Clip(0.18, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 10.0, 40), ("tail", 16.0, 105), ("caudal_fin", 18.0, 170)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    for bone in ("dorsal_fin_2", "dorsal_fin_3", "anal_fin", "anal_fin_2"):  # all alike, or the long fins would break at the notch
        dart.hold(bone, "scale", (1, 0.85, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (3, sign * 13, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 10, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.58 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -19), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (32, 0, 0))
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
