"""Atlantic cod (Gadus morhua): model, texture and animations.

    python tools/species/atlantic_cod.py            writes the three asset files
    python tools/species/atlantic_cod.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the snout; heights are `h`, units above the line from
the snout to the middle of the tail, which runs at y = AXIS. Proportions are measured from photographs of
living fish from the side, checked against fresh ones laid beside a ruler: head 25 % of the total length,
greatest depth 21 % below the first dorsal fin, tail stalk 5 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "atlantic_cod"
WIDTH, HEIGHT = 512, 256
DENSITY = 47        # texels per unit: a texel is about 1.3 mm of fish
EYE_DENSITY = 78
LENGTH = 11.2
AXIS = 1.922        # brings the tip of the first anal fin to the ground, the belly half a unit above it


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.40, 0.945, -1.225, 0.700),
    (3.00, 1.015, -1.320, 0.735),
    (3.60, 1.045, -1.360, 0.745),
    (4.20, 1.035, -1.345, 0.722),
    (4.88, 0.990, -1.255, 0.660),
    (5.70, 0.900, -1.085, 0.555),
    (6.50, 0.785, -0.880, 0.435),
    (7.28, 0.655, -0.680, 0.325),
    (8.35, 0.465, -0.425, 0.200),
    (9.00, 0.370, -0.310, 0.145),
    (9.45, 0.330, -0.272, 0.118),
    (9.90, 0.335, -0.275, 0.105),
])
JOINTS = (4.88, 7.28, 9.45)     # body | rear | tail | caudal fin: each lies in a gap between two fins
TAIL_MIDDLE = 0.030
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
    [(0.000, 0.000, 0.110), (0.004, 0.072, 0.104), (0.018, 0.130, 0.072), (0.034, 0.160, 0.012), (0.054, 0.158, -0.066), (0.082, 0.146, -0.165),
     (0.066, 0.100, -0.178), (0.048, 0.050, -0.180), (0.040, 0.000, -0.180)],
    [(0.150, 0.000, 0.278), (0.153, 0.112, 0.270), (0.168, 0.206, 0.230), (0.190, 0.256, 0.128), (0.214, 0.274, -0.050), (0.214, 0.268, -0.226),
     (0.214, 0.180, -0.214), (0.214, 0.090, -0.208), (0.214, 0.000, -0.208)],
    [(0.480, 0.000, 0.438), (0.480, 0.138, 0.430), (0.490, 0.256, 0.390), (0.500, 0.326, 0.272), (0.520, 0.374, 0.000), (0.520, 0.380, -0.338),
     (0.520, 0.255, -0.300), (0.520, 0.125, -0.284), (0.520, 0.000, -0.280)],
    # front edge of the eye and corner of the mouth: the last points are the lower jaw
    [(0.830, 0.000, 0.560), (0.830, 0.152, 0.552), (0.830, 0.288, 0.498), (0.830, 0.374, 0.416), (0.830, 0.466, -0.020), (0.830, 0.480, -0.452),
     (0.830, 0.430, -0.590), (0.830, 0.270, -0.690), (0.830, 0.000, -0.722)],
    # rear edge of the eye
    [(1.290, 0.000, 0.688), (1.290, 0.176, 0.680), (1.290, 0.336, 0.640), (1.290, 0.436, 0.545), (1.290, 0.560, -0.020), (1.290, 0.575, -0.430),
     (1.290, 0.500, -0.690), (1.290, 0.306, -0.880), (1.290, 0.000, -0.930)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.780, 0.000, 0.822), (1.785, 0.196, 0.812), (1.825, 0.382, 0.752), (1.885, 0.526, 0.595), (1.915, 0.650, -0.010), (1.865, 0.655, -0.460),
     (1.730, 0.548, -0.780), (1.590, 0.322, -0.990), (1.530, 0.000, -1.030)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(1.910, 0.000, 0.852), (1.915, 0.198, 0.842), (1.955, 0.387, 0.780), (2.015, 0.532, 0.612), (2.045, 0.646, -0.010), (1.995, 0.650, -0.475),
     (1.850, 0.544, -0.805), (1.700, 0.320, -1.020), (1.630, 0.000, -1.058)],
    [(2.360, 0.000, 0.938), (2.380, 0.216, 0.924), (2.440, 0.428, 0.850), (2.570, 0.612, 0.655), (2.750, 0.738, 0.020), (2.670, 0.734, -0.445),
     (2.420, 0.604, -0.865), (2.160, 0.342, -1.115), (2.050, 0.000, -1.150)],
]
STEP = (0.0, 0.006, 0.028, 0.055, 0.072, 0.072, 0.055, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, which sinks towards its corner."""
    return np.interp(d, [0.082, 0.214, 0.52, 0.83, 0.98], [-0.165, -0.226, -0.338, -0.452, -0.500])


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
        section([3.32, 3.32, 3.35, 3.42, 3.50, 3.44, 3.28, 3.14, 3.08], BODY_SHAPE),
        section(4.15, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.70, BODY_SHAPE),
        section(6.50, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(8.35, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 7, 11, 14, 16
EYE = dict(d=1.060, h=0.210, radius=0.200)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 104), "dorsal_1": (2, 149), "dorsal_2": (94, 151), "dorsal_3": (213, 146), "anal": (311, 110),
          "anal_2": (322, 176), "pectoral": (2, 209), "pelvic": (85, 214), "jaw": (156, 197), "floor": (208, 226), "palate": (208, 200),
          "eye": (262, 206), "barbel": (304, 210), "gills": (304, 236)}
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
DORSALS = ((3.22, 4.72), (5.00, 7.02), (7.42, 9.05))
ANALS = ((5.20, 7.05), (7.50, 9.00))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Tail fin: broad, cut off almost straight, the corners a little rounded.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.25, 0.50, 0.75, 0.90, 0.97, 1.0], [11.10, 11.11, 11.14, 11.18, 11.20, 11.15, 11.02])
    height = np.interp(share, [0, 0.25, 0.50, 0.75, 0.90, 0.97, 1.0], [0.0, 0.24, 0.48, 0.72, 0.86, 0.925, 0.935])
    caudal = [((9.50, TAIL_MIDDLE + 0.285 * s), (r, TAIL_MIDDLE + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.62, 0.290), (0.88, 0.335), (1.09, 0.300), (1.22, 0.195), (1.27, 0.040), (1.22, -0.120), (1.08, -0.260), (0.88, -0.345), (0.65, -0.350), (0.46, -0.285)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.145, -0.145, 15), pectoral_tips)]
    # small, the second ray drawn out into a point
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.075, -0.075, 6), [(0.74, 0.150), (1.16, 0.120), (0.86, 0.020), (0.72, -0.075), (0.56, -0.155), (0.38, -0.185)])]
    return {
        "dorsal_1": midline_fin(*DORSALS[0], top, [(3.42, 1.24), (3.70, 1.50), (4.00, 1.73), (4.28, 1.86), (4.52, 1.86), (4.69, 1.72), (4.83, 1.45), (4.93, 1.14)], [0, 3, 8, 14], 15),
        "dorsal_2": midline_fin(*DORSALS[1], top, [(5.22, 1.17), (5.50, 1.38), (5.80, 1.56), (6.08, 1.65), (6.34, 1.62), (6.62, 1.43), (6.94, 1.13), (7.22, 0.81)], [0, 6, 13, 18], 19),
        "dorsal_3": midline_fin(*DORSALS[2], top, [(7.64, 0.80), (7.92, 0.99), (8.22, 1.15), (8.50, 1.22), (8.74, 1.17), (8.94, 0.96), (9.10, 0.71), (9.19, 0.52)], [0, 5, 12, 17], 18),
        "anal": midline_fin(*ANALS[0], bot, [(5.42, -1.40), (5.72, -1.61), (6.04, -1.76), (6.34, -1.79), (6.62, -1.65), (6.90, -1.36), (7.14, -1.05), (7.25, -0.84)], [0, 6, 13, 18], 19),
        "anal_2": midline_fin(*ANALS[1], bot, [(7.70, -0.80), (7.94, -0.97), (8.20, -1.10), (8.46, -1.14), (8.70, -1.03), (8.90, -0.80), (9.05, -0.58), (9.13, -0.44)], [0, 5, 11, 16], 17),
        "caudal": Sheet(caudal, [0, 1, 6, 10, 14, 19, 20], embed=0.18),
        "pectoral": Sheet(pectoral, [0, 3, 7, 11, 14], embed=0.12),
        "pelvic": Sheet(pelvic, [0, 1, 2, 5], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.665, AXIS - 0.480, z(2.88)])
PECTORAL_ALONG = unit([0.48, -0.10, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.270, AXIS - 1.130, z(2.32)])   # on the throat, in front of the pectorals
PELVIC_ALONG = unit([0.34, -0.46, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.155, 0.135, -0.205, -0.305), (0.250, 0.236, -0.240, -0.420), (0.520, 0.378, -0.332, -0.578), (0.870, 0.490, -0.462, -0.746)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(3.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.45, z(0.88)))
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(DORSALS[0][0]), z(DORSALS[0][0])))
    # set as low as the hind end of its base, so that the fin sinks into the back when it is folded
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(6.90), z(DORSALS[1][0])))
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(8.60), z(DORSALS[2][0])))
    model.bone("anal_fin", "rear", (0, AXIS + bot(6.80), z(ANALS[0][0])))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(8.60), z(ANALS[1][0])))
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
        sweep = 0.05 if d < 0.2 else 0.03 if d < 0.3 else 0.0
        return [(0, lip - 0.012, z(d)), (w, lip, z(d + sweep)), (np.interp(d, [0.155, 0.25, 0.52, 0.87], [0.70, 0.76, 0.88, 0.96]) * w, chin + 0.52 * depth, z(d + sweep)), (np.interp(d, [0.155, 0.52], [0.42, 0.66]) * w, chin + 0.13 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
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
    root, end = np.array([0, AXIS - 0.36, z(0.255)]), np.array([0, AXIS - 0.80, z(0.43)])
    for side in (1, -1):
        jaw.add([root, root + (side * 0.050, 0, 0.080), end + (side * 0.018, 0, 0.030), end], [(bx + 1, by + 1), (bx + 4, by + 1), (bx + 4, by + 21), (bx + 1, by + 21)],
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
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0085)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Height of the lateral line as a share of the depth, from the back: it arches high over the pectoral fin
# and sinks to the middle of the side, where it runs straight from below the second dorsal fin on.
LINE = ([2.50, 2.90, 3.40, 3.90, 4.40, 4.90, 5.40, 5.90, 6.40, 7.00, 8.00, 9.90], [0.300, 0.262, 0.248, 0.262, 0.300, 0.360, 0.425, 0.475, 0.503, 0.515, 0.515, 0.510])
# From the ridge of the back to the middle of the belly, by the share of the depth.
GROUND = ([0.00, 0.10, 0.24, 0.42, 0.58, 0.70, 0.82, 1.00],
          [(122, 111, 68), (146, 134, 86), (180, 166, 111), (208, 194, 138), (224, 212, 162), (237, 229, 196), (248, 244, 229), (251, 249, 240)])
SPOT = ([0.00, 0.24, 0.50, 0.80], [(74, 60, 34), (98, 76, 42), (126, 97, 55), (166, 136, 88)])
TAIL_ROOT = (182, 167, 112)


def line_height(d):
    return top(d) - np.interp(d, *LINE) * (top(d) - bot(d))


def spots(u, v, pitch, seed):
    """Strength 0..1 of small, irregular dark spots packed so closely that the pale ground is a net between them.
    Some run together. `u` and `v` lie on the unrolled skin, so that the spots keep their size on back and flank."""
    u = u / (1.18 * pitch) + 0.7 * (noise(u * 2.3, v * 2.3, seed) - 0.5)
    v = v / pitch + 0.7 * (noise(u * 0.5, v * 0.5, seed + 1) - 0.5)
    near, second, size = np.full(u.shape, 9.0), np.full(u.shape, 9.0), np.zeros(u.shape)
    column0, row0 = np.floor(u), np.floor(v)
    for i in (-2, -1, 0, 1, 2):
        for j in (-2, -1, 0, 1, 2):
            column, row = column0 + i, row0 + j
            du = u - (column + 0.5 + 0.78 * (cell_random(column, row, seed + 2) - 0.5))
            dv = v - (row + 0.5 + 0.78 * (cell_random(column, row, seed + 3) - 0.5))
            distance = np.hypot(du, dv)
            closer = distance < near
            second = np.where(closer, near, np.minimum(second, distance))
            size = np.where(closer, cell_random(column, row, seed + 4), size)
            near = np.where(closer, distance, near)
    radius = 0.27 + 0.18 * size
    return step(radius + 0.10, radius - 0.04, near) * step(0.02, 0.14, second - near)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    down = np.clip((top(d) - h) / (top(d) - bot(d)), 0, 1)

    ground = ramp(down + 0.06 * (noise(d * 2.2, h * 3, 1) - 0.5), *GROUND)
    # faint larger clouds, darker above, golden on the flank
    cloud = noise(d * 1.7, h * 2.4 + 3, 3)
    ground *= (1 + 0.14 * (cloud - 0.5) * step(0.75, 0.55, down))[..., None]
    ground = mix(ground, (206, 170, 92), 0.30 * step(0.50, 0.80, noise(d * 2.6 + 4, h * 3.5, 4)) * step(0.25, 0.40, down) * step(0.74, 0.60, down))
    # fine scales: every other texel a little lighter, staggered
    ground *= (1 + 0.020 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1))[..., None]

    dotted = spots(xs / DENSITY, ys / DENSITY, 0.143, 31)
    lowest = 0.73 + 0.10 * (noise(d * 2.4, h * 1.0, 5) - 0.5)
    fade = step(lowest + 0.06, lowest - 0.22, down) * step(9.95, 9.5, d)
    colour = mix(ground, ramp(down, *SPOT), 0.64 * dotted * fade)

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.90, 0.96, 0.98, 1.03, 0.99, 1.07, 1.04, 1.07, 1.06, 1.08, 1.05, 1.0, 1.0])[..., None]

    # The lateral line, white between two darker rims: the mark of the species.
    away = np.abs(h - line_height(d))
    slope = np.hypot(1, (line_height(d + 0.05) - line_height(d - 0.05)) / 0.1)
    away = away / slope
    here = step(2.75, 3.05, d) * step(9.90, 9.55, d)
    colour = mix(colour, (112, 88, 48), 0.50 * here * step(0.088, 0.050, away))
    width = np.interp(d, [2.8, 3.6, 5.0, 9.9], [0.022, 0.028, 0.034, 0.028])
    colour = mix(colour, (252, 249, 234), 0.96 * here * step(width + 0.012, width, away))

    # Where fins stand on the body.
    for first, last in DORSALS:
        colour *= (1 - 0.13 * (t < 0.020) * (d > first) * (d < last))[..., None]
    for first, last in ANALS:
        colour = mix(colour, (196, 176, 118), 0.40 * step(0.05, 0.01, 1 - t) * step(first, first + 0.3, d) * step(last, last - 0.3, d))
    # shadow at the root of the pectoral fin
    root = np.hypot((d - 2.93) / 0.12, (h + 0.48) / 0.19)
    colour = mix(colour, (112, 92, 54), 0.60 * step(1.15, 0.80, root))
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.90 * step(9.36, 9.80, d + 0.12 * (noise(d * 9, h * 9, 8) - 0.5)) * (away > 0.05))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (226, 212, 160), 0.35 * step(0.40, 0.22, behind) * step(0.30, 0.45, down) * (k < 6.8))
    colour *= (1 - 0.46 * step(0.19, 0.02, behind) * step(1.4, 2.4, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.84, 0.46), (1.945, 0.24), (1.97, 0.00), (1.925, -0.42), (1.80, -0.70), (1.62, -0.92)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Olive-brown crown with spots, plain bronze cheek, white throat, pale fleshy lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # height between the crown and the throat, from the outline of the head
    crown_h = np.interp(d, [0.0, 0.15, 0.48, 0.83, 1.29, 1.78, 2.36], [0.11, 0.278, 0.438, 0.560, 0.688, 0.822, 0.938])
    throat_h = np.interp(d, [0.0, 0.25, 0.52, 0.83, 1.29, 1.53, 2.05], [-0.32, -0.42, -0.58, -0.722, -0.93, -1.03, -1.15])
    down = (crown_h - h) / (crown_h - throat_h)
    down = down + 0.05 * (noise(bd * 5, bh * 5, 11) - 0.5)
    head = ramp(down, [0.00, 0.12, 0.28, 0.45, 0.60, 0.72, 0.84, 1.00],
                [(112, 101, 60), (130, 117, 71), (158, 143, 90), (186, 166, 106), (210, 191, 135), (232, 221, 184), (246, 241, 224), (250, 247, 238)])
    head *= (1 + 0.10 * (noise(bd * 8, bh * 9, 12) - 0.5) + 0.03 * (cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    # Form, as on the trunk: it eases the step between the crown and the steep side of the head.
    head *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 8.0], [0.93, 0.95, 0.96, 0.96, 0.93, 1.11, 1.05, 1.08, 1.06, 1.08, 1.04, 1.0])[..., None]
    # The spots of the back run out over the crown and the upper gill cover.
    spread = step(0.34, 0.14, down) * step(0.25, 0.60, d) + step(1.95, 2.35, d) * step(0.62, 0.40, down) * step(0.14, 0.34, down)
    head = mix(head, (92, 72, 38), 0.52 * np.clip(spread, 0, 1) * spots(xs / DENSITY, ys / DENSITY, 0.135, 47))

    # bronze and pale clouds on cheek and gill cover
    side = step(0.30, 0.40, down) * step(0.84, 0.66, down) * step(1.10, 1.35, d)
    cloud = 0.7 * noise(d * 3.6 + h * 2.6 + 2, h * 4.0 - d * 2.4, 15) + 0.3 * noise(bd * 9, bh * 9, 16)
    head = mix(head, (166, 132, 70), 0.42 * side * step(0.48, 0.70, cloud))
    head = mix(head, (238, 224, 172), 0.40 * side * step(0.44, 0.28, cloud))

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    cover, low = d > edge_d, (h < 0.46) * (k > 2.8) * step(7.8, 7.0, k)
    head = mix(head, (244, 232, 190), 0.28 * low * ~cover * step(0.056, 0.022, edge))
    head *= (1 - 0.24 * low * cover * step(0.080, 0.014, edge))[..., None]
    # rear edge of the gill cover: a dark crease, then the fleshy edge
    head *= (1 - 0.28 * step(0.09, 0.03, np.abs(ring - (GILL_RING - 0.24))) * step(2.4, 3.0, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (222, 200, 142), 0.60 * step(GILL_RING - 0.15, GILL_RING - 0.08, ring) * step(2.4, 3.0, k) * step(7.6, 6.8, k))

    # The upper jaw: a thick pale lip, over it the dark fold in which it slides; its hind end lies under the eye.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.05, 0.25, 0.60, 0.84, 0.97], [0.085, 0.100, 0.120, 0.135, 0.070])
    lip = (h < lip_top) & (h > cleft - 0.03) & (d < 0.97) & (k > 3)
    head = mix(head, (228, 200, 166), 0.78 * lip)
    head *= (1 - 0.22 * (np.abs(h - lip_top - 0.012) < 0.015) * (d < 0.97) * (d > 0.05) * (k > 3))[..., None]
    head = mix(head, (84, 58, 40), 0.72 * (h < cleft + 0.014) * (h > cleft - 0.020) * (d < 0.96) * (d > 0.10) * (k > 4))
    head = mix(head, (128, 104, 62), 0.45 * step(0.35, 0.10, d) * (h > lip_top + 0.02))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (108, 88, 50), 0.55 * step(1.38, 1.15, socket) * (k > 2.2))
    for at_d, at_h in ((0.735, 0.235), (0.655, 0.225)):
        head = mix(head, (40, 32, 20), 0.88 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.018) * (k > 1.8))
    return head


def paint_jaw(attrs):
    """Dusky at the lip, white below, as the throat behind it."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.25, 1.7, 2.2, 3.0, 4.0], [(206, 182, 138), (216, 196, 150), (236, 224, 190), (246, 241, 224), (250, 247, 238), (250, 247, 238)])
    colour = mix(colour, (190, 162, 116), 0.45 * step(0.42, 0.17, d) * step(4.0, 1.8, k))
    colour = mix(colour, (168, 144, 104), 0.75 * step(0.66, 0.34, d) * step(2.15, 1.85, k))  # else the steep rim would shine beside the shaded chin
    colour = mix(colour, (244, 238, 218), 0.85 * step(0.40, 0.80, d) * step(1.10, 1.45, k))  # as on the head behind it
    colour *= (1 + 0.05 * (noise(d * 11, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (110, 80, 56), 0.55 * (k < 1.09))


def paint_palate(attrs):
    """The pale underside of the snout, then flesh behind a band of small teeth, growing dark towards the gullet."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.22, 0.42, 0.60, 0.74, 0.83], [(232, 196, 180), (218, 170, 156), (172, 112, 102), (98, 56, 52), (60, 32, 32)])
    rim = np.interp(d, [0.08, 0.214, 0.52, 0.83], [0.146, 0.268, 0.380, 0.480]) - x
    colour = mix(colour, (244, 238, 220), 0.30 * (rim < 0.055) * (np.floor(d * DENSITY) % 2 == 0) * (d < 0.66))
    return mix(colour, (222, 200, 156), step(0.215, 0.175, d))


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim, and the lip."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.15, 0.40, 0.68, 0.88], [(204, 154, 138), (190, 132, 118), (142, 84, 76), (78, 42, 40)])
    colour = mix(colour, (236, 198, 182), 0.80 * step(1.05, 0.85, np.hypot((d - 0.62) / 0.24, x / 0.15)))
    rim = np.interp(d, [0.15, 0.205, 0.28, 0.52, 0.87], [0.0, 0.135, 0.236, 0.378, 0.490]) - x
    colour = mix(colour, (244, 238, 220), 0.30 * (rim < 0.075) * (np.floor(d * DENSITY) % 2 == 1) * (d < 0.66) * (d > 0.24))
    return mix(colour, (212, 188, 144), 0.85 * ((rim < 0.040) | (d < 0.21)))


def paint_eye(attrs):
    """Silvery golden iris, dusky above, a pale ring round the large dark pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(226, 214, 176), (200, 180, 128), (142, 124, 82)])
    colour = mix(colour, (128, 108, 70), 0.50 * step(0.76, 0.88, radius))
    pupil = np.hypot(a / 1.10, b)
    colour = np.where((pupil < 0.62)[..., None], (238, 222, 176), colour)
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


def paint_dorsal(m, p, q, seed):
    """Dusky olive, spotted at the base like the back, dark towards the edge, which has a narrow pale seam."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.86, 1.0], [(160, 146, 93), (174, 159, 104), (166, 151, 101), (136, 121, 80), (120, 105, 69)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = mix(colour, (92, 72, 38), 0.55 * spots(p, q, 0.160, seed) * step(0.62, 0.30, m.along))
    colour = rays_of(m, colour, (112, 93, 54), 0.42)
    return mix(colour, (194, 176, 126), 0.55 * step(0.945, 0.965, m.along)), rounded(m)


def paint_anal(m, p, q, seed):
    """Yellowish olive, pale at the root, dusky towards the edge."""
    colour = ramp(m.along, [0.0, 0.20, 0.55, 0.85, 1.0], [(228, 218, 180), (212, 196, 144), (192, 174, 118), (154, 137, 92), (134, 118, 78)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (144, 124, 78), 0.42)
    return mix(colour, (212, 198, 154), 0.50 * step(0.945, 0.965, m.along)), rounded(m)


def paint_caudal(m, p, q):
    """The skin of the tail stalk runs out into the fin with its spots; behind it the fin is dusky olive."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.18, 0.40, 0.70, 0.90, 1.0], [TAIL_ROOT, (172, 157, 103), (156, 141, 92), (130, 115, 74), (112, 98, 63)])
    colour = mix(colour, (124, 104, 62), 0.35 * step(0.30, 0.04, middle) * step(0.0, 0.2, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    colour = mix(colour, (96, 76, 40), 0.50 * spots(p, q, 0.170, 71) * step(0.62, 0.32, m.along))
    colour = rays_of(m, colour, (106, 87, 51), 0.40, branch=0.45)
    return mix(colour, (172, 154, 106), 0.50 * step(0.955, 0.972, m.along)), rounded(m, 0.012)


def paint_pectoral(m, p, q):
    """Olive-brown, clearer towards the tip."""
    colour = ramp(m.along, [0.0, 0.10, 0.30, 0.70, 1.0], [(130, 114, 70), (156, 139, 88), (198, 180, 124), (212, 196, 140), (186, 169, 118)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (134, 110, 66), 0.42, branch=0.7)
    return mix(colour, (112, 92, 54), 0.50 * step(0.07, 0.03, m.position)), rounded(m)


def paint_pelvic(m, p, q):
    """Pale yellowish, the long ray whitish."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(236, 224, 188), (222, 200, 140), (212, 190, 132)])
    colour = rays_of(m, colour, (168, 142, 88), 0.42)
    return mix(colour, (246, 238, 212), 0.75 * (m.position < 0.24)), rounded(m)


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
    for name, (w, h), plain in (("gills", (PATCH, PATCH), (104, 72, 54)), ("barbel", (5, 22), (232, 212, 176))):
        px, py = LAYOUT[name]
        colour[py:py + h, px:px + w], alpha[py:py + h, px:px + w] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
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

    # Cruising at 0.7 lengths a second: 1.4 calm beats a second. The head stays nearly still, the wave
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

    # Fleeing: four and a half beats a second, the whole tail sweeps, fins folded.
    dart = animkit.Clip(0.2222, 10)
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
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.77 + 0.05 * abs(curl(phase)), 0))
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
