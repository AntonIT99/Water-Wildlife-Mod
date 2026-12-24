"""Pacific cod (Gadus macrocephalus): model, texture and animations.

    python tools/species/pacific_cod.py            writes the three asset files
    python tools/species/pacific_cod.py --layout   writes a texture that shows the layout instead

An adult of 75 cm total length at real size: 16 units to the block, so 12 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the snout; heights are `h`, units above the line from
the snout to the middle of the tail, which runs at y = AXIS. Proportions are measured from photographs of
fresh fish from the side: head 26 % of the total length and broad, greatest depth 22 % below the first
dorsal fin, tail stalk 5 %, dorsal fins at 32-45, 48-64 and 68-80 %, anal fins at 51-65 and 68-80 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "pacific_cod"
WIDTH, HEIGHT = 512, 256
DENSITY = 43        # texels per unit: a texel is about 1.5 mm of fish
EYE_DENSITY = 70
LENGTH = 12.0
AXIS = 1.800        # brings the belly 0.2 units above the ground, the lowest fin tips onto it


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.70, 1.035, -1.380, 0.860),
    (3.40, 1.105, -1.510, 0.900),
    (4.10, 1.120, -1.575, 0.900),
    (4.80, 1.090, -1.550, 0.860),
    (5.55, 1.020, -1.420, 0.770),
    (6.40, 0.910, -1.190, 0.635),
    (7.20, 0.780, -0.940, 0.490),
    (7.90, 0.655, -0.725, 0.368),
    (9.00, 0.455, -0.430, 0.215),
    (9.70, 0.345, -0.305, 0.150),
    (10.15, 0.300, -0.265, 0.122),
    (10.60, 0.300, -0.265, 0.108),
])
JOINTS = (5.55, 7.90, 10.15)     # body | rear | tail | caudal fin: each lies in a gap between two fins
TAIL_MIDDLE = 0.018
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Nearly round, with a full belly.
BODY_SHAPE = [(0.36, 0.030), (0.67, 0.115), (0.89, 0.265), (1.00, 0.47), (0.965, 0.68), (0.77, 0.860), (0.43, 0.968)]
TAIL_SHAPE = [(0.40, 0.038), (0.72, 0.145), (0.92, 0.300), (1.00, 0.490), (0.95, 0.68), (0.75, 0.853), (0.41, 0.965)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Rings 0 to 2 are the upper jaw, whose
# blunt tip overhangs the lower one. Between the points 3 and 4 of the rings 3 and 4 lies the flat that
# carries the eye.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.150), (0.005, 0.100, 0.140), (0.018, 0.180, 0.095), (0.042, 0.212, -0.005), (0.066, 0.212, -0.085), (0.098, 0.198, -0.190), (0.078, 0.135, -0.204), (0.056, 0.068, -0.207), (0.046, 0.000, -0.207)],
    [(0.170, 0.000, 0.330), (0.174, 0.160, 0.320), (0.190, 0.285, 0.268), (0.215, 0.342, 0.145), (0.243, 0.358, -0.060), (0.243, 0.350, -0.262), (0.243, 0.235, -0.248), (0.243, 0.118, -0.242), (0.243, 0.000, -0.242)],
    [(0.550, 0.000, 0.478), (0.550, 0.190, 0.468), (0.560, 0.345, 0.400), (0.570, 0.425, 0.285), (0.593, 0.482, -0.005), (0.593, 0.490, -0.390), (0.593, 0.330, -0.345), (0.593, 0.160, -0.328), (0.593, 0.000, -0.322)],
    # front edge of the eye and corner of the mouth: the last points are the lower jaw
    [(0.950, 0.000, 0.600), (0.950, 0.205, 0.592), (0.950, 0.385, 0.545), (0.950, 0.484, 0.480), (0.950, 0.590, -0.020), (0.950, 0.606, -0.520), (0.950, 0.540, -0.672), (0.950, 0.345, -0.785), (0.950, 0.000, -0.822)],
    # rear edge of the eye
    [(1.470, 0.000, 0.752), (1.470, 0.235, 0.742), (1.470, 0.445, 0.698), (1.470, 0.560, 0.610), (1.470, 0.704, -0.020), (1.470, 0.720, -0.485), (1.470, 0.630, -0.780), (1.470, 0.385, -0.995), (1.470, 0.000, -1.055)],
    # edge of the preopercle, sweeping forward to the throat
    [(2.030, 0.000, 0.905), (2.035, 0.255, 0.895), (2.080, 0.490, 0.828), (2.150, 0.655, 0.665), (2.185, 0.800, -0.010), (2.130, 0.808, -0.515), (1.970, 0.682, -0.885), (1.810, 0.405, -1.125), (1.740, 0.000, -1.175)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(2.180, 0.000, 0.938), (2.185, 0.258, 0.927), (2.230, 0.496, 0.858), (2.300, 0.662, 0.682), (2.335, 0.796, -0.010), (2.280, 0.802, -0.530), (2.110, 0.676, -0.912), (1.935, 0.402, -1.158), (1.855, 0.000, -1.205)],
    [(2.700, 0.000, 1.035), (2.720, 0.275, 1.020), (2.785, 0.535, 0.938), (2.935, 0.755, 0.722), (3.140, 0.900, 0.020), (3.050, 0.895, -0.500), (2.765, 0.742, -0.980), (2.465, 0.425, -1.275), (2.340, 0.000, -1.330)],
]
STEP = (0.0, 0.006, 0.028, 0.055, 0.072, 0.072, 0.055, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, which sinks towards its corner."""
    return np.interp(d, [0.098, 0.243, 0.593, 0.95, 1.12], [-0.190, -0.262, -0.390, -0.520, -0.575])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, AXIS + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.007)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + TAIL_MIDDLE + (end[:, 1] - AXIS - TAIL_MIDDLE) * 0.92
    end[:, 2] += (0.10, 0.20, 0.31, 0.40, 0.43, 0.40, 0.31, 0.20, 0.10)
    return [
        *head,
        shoulder,
        section([3.72, 3.72, 3.76, 3.84, 3.94, 3.86, 3.68, 3.52, 3.45], BODY_SHAPE),
        section(4.70, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(6.35, BODY_SHAPE),
        section(7.15, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(9.00, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 7, 11, 14, 16
EYE = dict(d=1.210, h=0.285, radius=0.225)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (423, 92), "dorsal_1": (335, 117), "dorsal_2": (2, 156), "anal": (243, 153), "jaw": (428, -15),
          "pectoral": (106, 162), "dorsal_3": (334, 171), "anal_2": (420, 178), "eye": (358, 0), "floor": (460, 1), "palate": (466, 32), "barbel": (2, 2), "pelvic": (188, 206), "gills": (11, 2)}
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
    return Sheet(rays[::-1], columns, embed=0.10)


# First and last ray of each fin on the midline.
DORSALS = ((3.85, 5.38), (5.78, 7.68), (8.12, 9.62))
ANALS = ((6.10, 7.72), (8.18, 9.62))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Tail fin: broad, cut off straight.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.25, 0.50, 0.75, 0.90, 0.97, 1.0], [11.90, 11.91, 11.94, 11.98, 12.00, 11.96, 11.82])
    height = np.interp(share, [0, 0.25, 0.50, 0.75, 0.90, 0.97, 1.0], [0.0, 0.235, 0.47, 0.705, 0.845, 0.905, 0.915])
    caudal = [((10.20, TAIL_MIDDLE + 0.262 * s), (r, TAIL_MIDDLE + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.74, 0.330), (1.04, 0.375), (1.28, 0.335), (1.44, 0.215), (1.50, 0.040), (1.44, -0.140), (1.27, -0.290), (1.03, -0.380), (0.76, -0.380), (0.54, -0.305)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.165, -0.165, 15), pectoral_tips)]
    # small, the second ray drawn out into a point
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.075, -0.075, 6), [(0.86, 0.170), (1.36, 0.130), (1.00, 0.020), (0.84, -0.085), (0.64, -0.170), (0.43, -0.200)])]
    return {
        "dorsal_1": midline_fin(*DORSALS[0], top, [(4.06, 1.32), (4.34, 1.60), (4.64, 1.84), (4.94, 1.97), (5.18, 1.95), (5.37, 1.79), (5.52, 1.49), (5.61, 1.18)], [0, 3, 8, 14], 15),
        "dorsal_2": midline_fin(*DORSALS[1], top, [(6.02, 1.24), (6.32, 1.46), (6.64, 1.63), (6.94, 1.70), (7.20, 1.64), (7.46, 1.43), (7.72, 1.13), (7.94, 0.82)], [0, 6, 13, 18], 19),
        "dorsal_3": midline_fin(*DORSALS[2], top, [(8.36, 0.80), (8.66, 0.99), (8.96, 1.13), (9.24, 1.18), (9.48, 1.10), (9.66, 0.88), (9.80, 0.64), (9.87, 0.48)], [0, 5, 12, 17], 18),
        "anal": midline_fin(*ANALS[0], bot, [(6.34, -1.42), (6.64, -1.62), (6.94, -1.73), (7.22, -1.71), (7.46, -1.54), (7.68, -1.27), (7.86, -1.00), (7.95, -0.82)], [0, 6, 13, 18], 19),
        "anal_2": midline_fin(*ANALS[1], bot, [(8.40, -0.76), (8.66, -0.93), (8.94, -1.05), (9.20, -1.08), (9.42, -0.98), (9.60, -0.76), (9.74, -0.55), (9.81, -0.41)], [0, 5, 11, 16], 17),
        "caudal": Sheet(caudal, [0, 1, 6, 10, 14, 19, 20], embed=0.18),
        "pectoral": Sheet(pectoral, [0, 3, 7, 11, 14], embed=0.12),
        "pelvic": Sheet(pelvic, [0, 1, 2, 5], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.820, AXIS - 0.440, z(3.28)])
PECTORAL_ALONG = unit([0.48, -0.10, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.330, AXIS - 1.290, z(2.66)])   # on the throat, in front of the pectorals
PELVIC_ALONG = unit([0.36, -0.36, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.175, 0.180, -0.236, -0.355), (0.285, 0.308, -0.278, -0.488), (0.593, 0.487, -0.383, -0.672), (0.990, 0.618, -0.531, -0.862)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(3.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.52, z(1.00)))
    # The dorsal fins turn about points as low as the hind end of their base, so that they sink into the back when folded.
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(5.38) - 0.02, z(DORSALS[0][0])))
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(7.55), z(DORSALS[1][0])))
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(9.30), z(DORSALS[2][0])))
    model.bone("anal_fin", "rear", (0, AXIS + bot(7.55), z(ANALS[0][0])))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(9.30), z(ANALS[1][0])))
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
        if i < MOUTH_RING and k >= LIP:     # underside of the snout, palate and back of the mouth
            inside_mouth(mesh, "palate", points, side, (0, -1, -0.3))
        elif i == GILL_RING:                # the edge of the gill cover
            mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5), (2, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (3, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan and lies
    # behind that of the snout. Its floor rises to a tongue, which closes the view through a slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth, lip, chin = lip - chin, AXIS + lip, AXIS + chin
        sweep = 0.055 if d < 0.2 else 0.035 if d < 0.3 else 0.0
        return [(0, lip - 0.012, z(d)), (w, lip, z(d + sweep)), (np.interp(d, [0.175, 0.285, 0.593, 0.99], [0.70, 0.76, 0.88, 0.96]) * w, chin + 0.52 * depth, z(d + sweep)), (np.interp(d, [0.175, 0.593], [0.42, 0.66]) * w, chin + 0.13 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + (0, 3) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            inside_mouth(jaw, "floor", points, side, (0, 1, 0))
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS + float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][1] * (0, 1) + (chin.flat[0][0][0] + 4, max(0, chin.rings[0][1][1] - chin.rings[0][j][1]) * DENSITY + 0.5) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)
    # The barbel under the tip of the chin: two narrow blades that meet in front, seen from the side as well as from ahead.
    bx, by = LAYOUT["barbel"]
    way = [(-0.410, 0.290, 0.055), (-0.700, 0.310, 0.038), (-0.985, 0.425, 0.016)]    # height, d, half width
    for i, ((h0, d0, w0), (h1, d1, w1)) in enumerate(zip(way, way[1:])):
        upper, lower = np.array([0, AXIS + h0, z(d0)]), np.array([0, AXIS + h1, z(d1)])
        for side in (1, -1):
            jaw.add([upper, upper + (side * w0, 0, 1.5 * w0), lower + (side * w1, 0, 1.5 * w1), lower], [(bx + 1, by + 1 + 11 * i), (bx + 4, by + 1 + 11 * i), (bx + 4, by + 12 + 11 * i), (bx + 1, by + 12 + 11 * i)],
                    outward=(side, 0, -0.5), island="barbel", mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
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
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.050) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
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
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0105)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Height of the lateral line as a share of the depth, from the back: it arches high over the pectoral fin
# and sinks to the middle of the side, where it runs straight from below the second dorsal fin on.
LINE = ([2.80, 3.30, 3.90, 4.50, 5.10, 5.70, 6.30, 6.90, 7.50, 8.20, 9.20, 10.60], [0.300, 0.268, 0.255, 0.268, 0.300, 0.350, 0.410, 0.460, 0.492, 0.510, 0.512, 0.510])
# From the ridge of the back to the middle of the belly, by the share of the depth.
GROUND = ([0.00, 0.10, 0.22, 0.38, 0.54, 0.66, 0.78, 1.00],
          [(92, 77, 63), (116, 100, 83), (174, 157, 136), (222, 209, 188), (236, 227, 210), (246, 241, 231), (252, 250, 245), (252, 251, 248)])
MARK = ([0.00, 0.22, 0.45, 0.72], [(66, 50, 36), (98, 70, 40), (142, 102, 50), (170, 134, 80)])
TAIL_ROOT = (106, 91, 74)


def line_height(d):
    return top(d) - np.interp(d, *LINE) * (top(d) - bot(d))


def worms(wavelength, seed, upright=1.6, bias=0.0, rounds=24):
    """Wavy, branching bands as wide as the gaps between them, 0..1 for every texel: neighbours strengthen each
    other and weaken what lies half a wavelength off, which is how such markings grow on a fish.
    `upright` stretches them across the body; a `bias` below 0 breaks them up into short strokes and spots.
    The skin lies unrolled on the texture, so they keep their width on back and flank."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    fy, fx = np.meshgrid(np.fft.fftfreq(HEIGHT), np.fft.rfftfreq(WIDTH), indexing="ij")
    square = ((fx / upright ** 0.5) ** 2 + (fy * upright ** 0.5) ** 2) * wavelength ** 2
    kernel = np.exp(-1.1 * square) - np.exp(-3.4 * square)
    field = cell_random(xs, ys, seed) - 0.5
    for _ in range(rounds):
        field = np.fft.irfft2(np.fft.rfft2(field) * kernel, s=(HEIGHT, WIDTH))
        field = np.tanh(3.0 * field / field.std() + bias)
    return field


def spots(u, v, pitch, seed):
    """Strength 0..1 of small irregular dark spots on head and fins. `u` and `v` are places in units."""
    return step(0.56, 0.68, noise(u / pitch, v / pitch, seed))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    down = np.clip((top(d) - h) / (top(d) - bot(d)), 0, 1)

    ground = ramp(down + 0.07 * (noise(d * 2.0, h * 3, 1) - 0.5), *GROUND)
    # pale spots and clouds between the markings of the upper flank
    cloud = noise(d * 1.9, h * 2.6 + 3, 3)
    pale = step(0.52, 0.72, cloud) * step(0.08, 0.20, down) * step(0.62, 0.46, down)
    ground = mix(ground, (222, 212, 196), 0.45 * pale)
    ground *= (1 - 0.14 * step(0.45, 0.25, cloud) * step(0.66, 0.50, down))[..., None]
    # fine scales: every other texel a little lighter, staggered
    ground *= (1 + 0.018 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1))[..., None]

    # The wavy brown markings: dense on the back, broken up and fading where the belly begins.
    field = worms(6.6, 31, bias=-0.15)
    lowest = 0.665 + 0.12 * (noise(d * 1.5, h * 0.6, 5) - 0.5)
    fade = step(lowest + 0.04, lowest - 0.20, down) * step(10.6, 10.2, d)
    # Gaps break the bands up into short strokes, more of them low on the flank, and no two strokes are equally dark.
    gap = 1.5 * step(0.56, 0.80, noise(xs / 6.0, ys / 4.5, 33)) * step(0.10, 0.35, down) + 0.55 * step(0.30, 0.62, down)
    band = step(-0.35, 0.35, field - 0.75 * (1 - fade) - gap)
    strength = np.interp(down, [0.0, 0.12, 0.30], [0.55, 0.72, 0.84]) * (1 - 0.30 * pale) * fade ** 0.6 * (0.72 + 0.40 * noise(xs / 9.0, ys / 9.0, 34))
    colour = mix(ground, ramp(down, *MARK), band * strength)

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.92, 0.97, 0.99, 1.03, 1.00, 1.07, 1.05, 1.08, 1.07, 1.08, 1.05, 1.0, 1.0])[..., None]

    # The lateral line: narrow and pale, much less of a stripe than in the Atlantic cod.
    slope = np.hypot(1, (line_height(d + 0.05) - line_height(d - 0.05)) / 0.1)
    away = np.abs(h - line_height(d)) / slope
    here = step(3.15, 3.50, d) * step(10.25, 9.9, d)
    colour = mix(colour, (120, 98, 70), 0.22 * here * step(0.070, 0.040, away))
    colour = mix(colour, (234, 226, 210), 0.66 * here * step(0.034, 0.020, away))

    # Where fins stand on the body.
    for first, last in DORSALS:
        colour *= (1 - 0.13 * (t < 0.020) * (d > first) * (d < last))[..., None]
    for first, last in ANALS:
        colour = mix(colour, (176, 164, 146), 0.40 * step(0.05, 0.01, 1 - t) * step(first, first + 0.3, d) * step(last, last - 0.3, d))
    # shadow at the root of the pectoral fin
    root = np.hypot((d - 3.33) / 0.13, (h + 0.44) / 0.21)
    colour = mix(colour, (92, 78, 64), 0.60 * step(1.15, 0.80, root))
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.90 * step(9.95, 10.35, d + 0.16 * (noise(d * 9, h * 9, 8) - 0.5)))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (232, 224, 210), 0.40 * step(0.40, 0.22, behind) * step(0.34, 0.50, down) * (k < 6.8))
    colour *= (1 - 0.46 * step(0.19, 0.02, behind) * step(1.4, 2.4, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys, field)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(2.10, 0.52), (2.215, 0.27), (2.245, 0.00), (2.195, -0.47), (2.05, -0.79), (1.85, -1.05)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys, field):
    """Dark brown-grey crown, mottled greyish cheek, white throat, pale pinkish fleshy lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # height between the crown and the throat, from the outline of the head
    crown_h = np.interp(d, [0.0, 0.17, 0.55, 0.95, 1.47, 2.03, 2.70], [0.15, 0.330, 0.478, 0.600, 0.752, 0.905, 1.035])
    throat_h = np.interp(d, [0.0, 0.285, 0.593, 0.95, 1.47, 1.74, 2.34], [-0.37, -0.49, -0.67, -0.822, -1.055, -1.175, -1.33])
    down = (crown_h - h) / (crown_h - throat_h)
    down = down + 0.08 * (noise(bd * 4, bh * 4, 11) - 0.5)
    head = ramp(down, [0.00, 0.12, 0.28, 0.44, 0.58, 0.70, 0.82, 1.00],
                [(98, 83, 69), (116, 99, 83), (152, 134, 114), (192, 174, 152), (220, 206, 188), (238, 230, 218), (250, 246, 239), (251, 249, 245)])
    head *= (1 + 0.10 * (noise(bd * 7, bh * 8, 12) - 0.5) + 0.03 * (cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    # Form, as on the trunk: it eases the step between the crown and the steep side of the head.
    head *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 8.0], [0.95, 0.97, 0.98, 0.98, 0.95, 1.10, 1.06, 1.08, 1.06, 1.08, 1.04, 1.0])[..., None]
    # The markings of the back run out over the nape and the upper gill cover.
    spread = step(1.75, 2.45, d) * step(0.52, 0.30, down)
    head = mix(head, (76, 58, 40), 0.42 * spread * step(-0.2, 0.4, field))

    # brown and pale clouds on cheek and gill cover
    side = step(0.28, 0.38, down) * step(0.80, 0.62, down) * step(1.25, 1.55, d)
    cloud = 0.7 * noise(d * 3.2 + h * 2.3 + 2, h * 3.6 - d * 2.1, 15) + 0.3 * noise(bd * 8, bh * 8, 16)
    head = mix(head, (128, 104, 76), 0.42 * side * step(0.48, 0.70, cloud))
    head = mix(head, (232, 222, 206), 0.42 * side * step(0.46, 0.30, cloud))

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    cover, low = d > edge_d, (h < 0.52) * (k > 2.8) * step(7.8, 7.0, k)
    head = mix(head, (238, 230, 216), 0.28 * low * ~cover * step(0.060, 0.024, edge))
    head *= (1 - 0.24 * low * cover * step(0.088, 0.016, edge))[..., None]
    # rear edge of the gill cover: a dark crease, then the fleshy edge
    head *= (1 - 0.28 * step(0.09, 0.03, np.abs(ring - (GILL_RING - 0.24))) * step(2.4, 3.0, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (206, 190, 170), 0.60 * step(GILL_RING - 0.15, GILL_RING - 0.08, ring) * step(2.4, 3.0, k) * step(7.6, 6.8, k))

    # The upper jaw: a thick pale lip, over it the dark fold in which it slides; its hind end lies under the eye.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.06, 0.28, 0.68, 0.96, 1.11], [0.100, 0.120, 0.145, 0.155, 0.080])
    lip = (h < lip_top) & (h > cleft - 0.03) & (d < 1.11) & (k > 3)
    head = mix(head, (228, 204, 190), 0.80 * lip)
    head *= (1 - 0.24 * (np.abs(h - lip_top - 0.014) < 0.017) * (d < 1.11) * (d > 0.06) * (k > 3))[..., None]
    head = mix(head, (84, 56, 48), 0.72 * (h < cleft + 0.016) * (h > cleft - 0.022) * (d < 1.10) * (d > 0.11) * (k > 4))
    head = mix(head, (112, 92, 76), 0.45 * step(0.40, 0.12, d) * (h > lip_top + 0.02))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (88, 74, 60), 0.55 * step(1.38, 1.15, socket) * (k > 2.2))
    for at_d, at_h in ((0.835, 0.285), (0.745, 0.270)):
        head = mix(head, (38, 31, 26), 0.88 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.020) * (k > 1.8))
    return head


def paint_jaw(attrs):
    """Pinkish at the lip, white below, as the throat behind it."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.25, 1.7, 2.2, 3.0, 4.0], [(222, 200, 186), (226, 208, 194), (238, 228, 216), (247, 243, 236), (250, 248, 243), (250, 248, 243)])
    colour = mix(colour, (206, 178, 162), 0.40 * step(0.48, 0.20, d) * step(4.0, 1.8, k))
    colour = mix(colour, (184, 160, 144), 0.65 * step(0.75, 0.39, d) * step(2.15, 1.85, k))  # else the steep rim would shine beside the shaded chin
    colour = mix(colour, (243, 237, 228), 0.85 * step(0.46, 0.91, d) * step(1.10, 1.45, k))  # as on the head behind it
    colour *= (1 + 0.05 * (noise(d * 10, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (110, 78, 66), 0.55 * (k < 1.09))


def paint_palate(attrs):
    """The pale underside of the snout, then flesh behind a band of small teeth, growing dark towards the gullet."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.25, 0.48, 0.68, 0.84, 0.95], [(232, 196, 186), (218, 170, 162), (172, 112, 106), (98, 56, 54), (60, 32, 32)])
    rim = np.interp(d, [0.098, 0.243, 0.593, 0.95], [0.198, 0.350, 0.490, 0.606]) - x
    colour = mix(colour, (244, 238, 226), 0.30 * (rim < 0.060) * (np.floor(d * DENSITY) % 2 == 0) * (d < 0.75))
    return mix(colour, (226, 206, 192), step(0.245, 0.200, d))


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim, and the lip."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.17, 0.46, 0.78, 1.00], [(204, 154, 144), (190, 132, 122), (142, 84, 78), (78, 42, 40)])
    colour = mix(colour, (236, 200, 188), 0.80 * step(1.05, 0.85, np.hypot((d - 0.71) / 0.27, x / 0.20)))
    rim = np.interp(d, [0.175, 0.23, 0.32, 0.593, 0.99], [0.0, 0.180, 0.308, 0.487, 0.618]) - x
    colour = mix(colour, (244, 238, 226), 0.30 * (rim < 0.080) * (np.floor(d * DENSITY) % 2 == 1) * (d < 0.75) * (d > 0.27))
    return mix(colour, (222, 200, 186), 0.85 * ((rim < 0.045) | (d < 0.24)))


def paint_eye(attrs):
    """Silvery iris, dusky above, a pale ring round the large dark pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(232, 230, 216), (214, 208, 188), (158, 148, 126)])
    colour = mix(colour, (128, 108, 70), 0.50 * step(0.76, 0.88, radius))
    pupil = np.hypot(a / 1.10, b)
    colour = np.where((pupil < 0.62)[..., None], (240, 234, 212), colour)
    colour = np.where((pupil < 0.55)[..., None], (15, 18, 30), colour)
    colour = np.where((radius > 0.93)[..., None], (62, 50, 32), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 248, 246), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.010):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.gap > 0.085)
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


def seam(m, fin, alpha):
    """Share of the narrow white edge of the unpaired fins: two texels, whatever the length of the rays."""
    length = np.hypot(*(fin.rays[:, 1] - fin.rays[:, 0]).T)
    long = np.interp(m.position, np.linspace(0, 1, len(length)), length)
    return alpha * step(0.062, 0.040, (1 - 0.5 * np.sin(np.pi * m.across) * 0.02 - m.along) * long)


def paint_dorsal(m, p, q, fin, seed):
    """Dusky brown-grey, mottled at the base like the back, blackish towards the narrow white edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.90, 1.0], [(138, 120, 98), (156, 139, 116), (144, 128, 109), (102, 91, 81), (88, 79, 72)])
    colour *= (1 + 0.12 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = mix(colour, (78, 62, 46), 0.50 * spots(p, q, 0.150, seed) * step(0.75, 0.40, m.along))
    colour = rays_of(m, colour, (88, 74, 60), 0.42)
    alpha = rounded(m)
    return mix(colour, (238, 236, 230), 0.88 * seam(m, fin, alpha)), alpha


def paint_anal(m, p, q, fin, seed):
    """Pale at the root, dusky towards the narrow white edge."""
    colour = ramp(m.along, [0.0, 0.20, 0.55, 0.88, 1.0], [(224, 214, 198), (194, 180, 160), (152, 138, 121), (106, 96, 88), (96, 88, 82)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (108, 94, 80), 0.40)
    alpha = rounded(m)
    return mix(colour, (240, 238, 232), 0.88 * seam(m, fin, alpha)), alpha


def paint_caudal(m, p, q, fin):
    """The skin of the tail stalk runs out into the fin; behind it the fin is dusky, ending in a narrow white edge."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.18, 0.40, 0.70, 0.92, 1.0], [(134, 116, 94), (134, 117, 96), (116, 103, 88), (82, 74, 68), (76, 69, 64)])
    colour = mix(colour, (92, 76, 58), 0.35 * step(0.30, 0.04, middle) * step(0.0, 0.2, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    colour = mix(colour, (76, 60, 44), 0.45 * spots(p, q, 0.160, 71) * step(0.70, 0.35, m.along))
    colour = rays_of(m, colour, (72, 61, 51), 0.40, branch=0.45)
    alpha = rounded(m, 0.012)
    hind = step(0.02, 0.05, m.position) * step(0.98, 0.95, m.position)
    return mix(colour, (236, 234, 229), 0.85 * seam(m, fin, alpha) * hind), alpha


def paint_pectoral(m, p, q, fin):
    """Dusky brown, a little clearer in the middle."""
    colour = ramp(m.along, [0.0, 0.10, 0.35, 0.70, 1.0], [(112, 95, 77), (134, 117, 96), (174, 156, 131), (168, 151, 128), (132, 117, 101)])
    colour *= (1 + 0.10 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (100, 83, 66), 0.42, branch=0.7)
    return mix(colour, (90, 76, 62), 0.50 * step(0.07, 0.03, m.position)), rounded(m)


def paint_pelvic(m, p, q, fin):
    """Whitish with a dusky middle, the long ray white."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(238, 230, 218), (206, 192, 174), (182, 168, 152)])
    colour = rays_of(m, colour, (150, 134, 116), 0.42)
    return mix(colour, (246, 242, 234), 0.75 * (m.position < 0.24)), rounded(m)


FIN_PAINTERS = {"dorsal_1": lambda *m: paint_dorsal(*m, 41), "dorsal_2": lambda *m: paint_dorsal(*m, 42), "dorsal_3": lambda *m: paint_dorsal(*m, 43),
                "anal": lambda *m: paint_anal(*m, 51), "anal_2": lambda *m: paint_anal(*m, 52), "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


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
    for name, (w, h), plain in (("gills", (PATCH, PATCH), (104, 72, 54)), ("barbel", (5, 24), (236, 226, 212))):
        px, py = LAYOUT[name]
        colour[py:py + h, px:px + w], alpha[py:py + h, px:px + w] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering near the bottom: the pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 1.2, 50), ("tail", 2.2, 110), ("caudal_fin", 4.0, 170)])
    for bone, lag in (("dorsal_fin_1", 0), ("dorsal_fin_2", 60), ("dorsal_fin_3", 120)):
        idle.rotate(bone, lambda phase, l=lag: (0, 1.2 * animkit.sine(phase, 2, l), 2.6 * animkit.sine(phase, 2, l + 60)))
    for bone, lag in (("anal_fin", 60), ("anal_fin_2", 120)):
        idle.rotate(bone, lambda phase, l=lag: (0, 1.2 * animkit.sine(phase, 2, l), -2.6 * animkit.sine(phase, 2, l + 60)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-14 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: 1.4 calm beats a second. The head stays nearly still, the wave
    # grows behind it; the median fins give way to the water a little after the body under them.
    swim = animkit.Clip(0.7143, 20)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.5, 40), ("tail", 9.5, 100), ("caudal_fin", 11.5, 165)])
    for bone, lag in (("dorsal_fin_2", 110), ("dorsal_fin_3", 160)):
        swim.rotate(bone, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 1, l), 3.0 * animkit.sine(phase, 1, l + 60)))
    for bone, lag in (("anal_fin", 110), ("anal_fin_2", 160)):
        swim.rotate(bone, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 1, l), -3.0 * animkit.sine(phase, 1, l + 60)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (12 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: six beats a second, the whole tail sweeps, fins folded.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.5, 40), ("tail", 16.0, 100), ("caudal_fin", 18.0, 165)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    for bone in ("dorsal_fin_3", "anal_fin", "anal_fin_2"):
        dart.hold(bone, "scale", (1, 0.80, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 26, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 16, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.93 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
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
