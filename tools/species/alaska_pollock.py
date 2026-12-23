"""Alaska pollock (Gadus chalcogrammus): model, texture and animations.

    python tools/species/alaska_pollock.py            writes the three asset files
    python tools/species/alaska_pollock.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the tip of the lower
jaw to the tip of the tail. Lengths below are `d`, units behind that tip; heights are `h`, units above the
line from that tip to the middle of the tail, which runs at y = AXIS. Proportions are measured from three
photographs taken from the side: head 23 % of the total length, greatest depth 20 %, tail stalk 4.5 %, eye
5 %. The width, 12.5 %, is that of a slim cod.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "alaska_pollock"
WIDTH, HEIGHT = 512, 256
DENSITY = 66        # texels per unit: a texel is about 0.95 mm of fish
EYE_DENSITY = 90
LENGTH = 8.0
AXIS = 1.02         # brings the belly to y = 0.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.60, 0.690, -0.690, 0.460),
    (2.20, 0.800, -0.780, 0.490),
    (2.75, 0.830, -0.820, 0.500),
    (3.50, 0.795, -0.790, 0.470),
    (4.05, 0.725, -0.690, 0.415),
    (4.65, 0.635, -0.570, 0.345),
    (5.25, 0.540, -0.465, 0.272),
    (6.00, 0.375, -0.325, 0.172),
    (6.55, 0.235, -0.215, 0.110),
    (6.80, 0.200, -0.195, 0.090),
    (7.10, 0.212, -0.207, 0.080),
])
JOINTS = (3.50, 5.25, 6.80)     # body | rear | tail | caudal fin: each lies in a gap between two fins, above and below
TAIL_MIDDLE = 0.002
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. An oval, a little flat below.
BODY_SHAPE = [(0.47, 0.055), (0.84, 0.225), (1.00, 0.465), (0.960, 0.670), (0.73, 0.860), (0.38, 0.968)]
TAIL_SHAPE = [(0.52, 0.070), (0.86, 0.250), (1.00, 0.480), (0.950, 0.680), (0.73, 0.855), (0.38, 0.963)]
POINTS = 8      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Rings 0 and 1 are the upper jaw,
# which ends a little behind the tip of the lower one. Between the points 2 and 3 of the rings 2 and 3
# lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.050, 0.000, 0.100), (0.062, 0.074, 0.092), (0.088, 0.116, 0.064), (0.105, 0.130, 0.024), (0.105, 0.126, -0.006),
     (0.085, 0.084, -0.006), (0.065, 0.040, -0.006), (0.055, 0.000, -0.006)],
    [(0.210, 0.000, 0.200), (0.210, 0.110, 0.186), (0.212, 0.172, 0.130), (0.215, 0.206, 0.018), (0.215, 0.208, -0.060),
     (0.215, 0.140, -0.050), (0.215, 0.070, -0.045), (0.215, 0.000, -0.045)],
    # front edge of the eye and corner of the mouth: the last points are the lower jaw
    [(0.420, 0.000, 0.305), (0.420, 0.150, 0.290), (0.420, 0.234, 0.232), (0.420, 0.286, -0.080), (0.420, 0.292, -0.165),
     (0.420, 0.262, -0.250), (0.420, 0.150, -0.320), (0.420, 0.000, -0.340)],
    # rear edge of the eye
    [(0.900, 0.000, 0.485), (0.900, 0.195, 0.466), (0.900, 0.302, 0.388), (0.900, 0.378, -0.090), (0.900, 0.380, -0.270),
     (0.900, 0.325, -0.420), (0.900, 0.185, -0.520), (0.900, 0.000, -0.545)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.250, 0.000, 0.592), (1.260, 0.232, 0.566), (1.290, 0.380, 0.440), (1.310, 0.452, 0.010), (1.270, 0.448, -0.290),
     (1.170, 0.370, -0.485), (1.080, 0.208, -0.590), (1.030, 0.000, -0.608)],
    # the gill cover: a dip behind the preopercle, then the rear edge of its rounded plate
    [(1.345, 0.000, 0.620), (1.355, 0.234, 0.592), (1.385, 0.380, 0.458), (1.405, 0.446, 0.010), (1.365, 0.442, -0.300),
     (1.255, 0.364, -0.505), (1.155, 0.204, -0.610), (1.105, 0.000, -0.628)],
    [(1.620, 0.000, 0.694), (1.640, 0.264, 0.662), (1.720, 0.428, 0.500), (1.860, 0.512, 0.030), (1.800, 0.508, -0.300),
     (1.640, 0.410, -0.570), (1.470, 0.225, -0.674), (1.390, 0.000, -0.688)],
]
STEP = (0.0, 0.010, 0.034, 0.056, 0.056, 0.040, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [0.10, 0.215, 0.42, 0.56], [-0.006, -0.060, -0.165, -0.232])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, AXIS + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + TAIL_MIDDLE + (end[:, 1] - AXIS - TAIL_MIDDLE) * 0.96
    end[:, 2] += (0.06, 0.14, 0.24, 0.30, 0.28, 0.20, 0.12, 0.06)
    return [
        *head,
        shoulder,
        section([2.16, 2.17, 2.22, 2.30, 2.26, 2.14, 2.02, 1.96], BODY_SHAPE),
        section(2.75, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.05, BODY_SHAPE),
        section(4.65, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(6.00, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 6, 10, 13, 15
SLEEVE = [0, 2, 3, 5, 7]        # the points of a ring that the sleeve inside the thin joint of the tail fin uses
EYE = dict(d=0.640, h=0.112, radius=0.200)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 146), "anal": (92, 146), "dorsal_2": (207, 146), "dorsal_1": (298, 146), "dorsal_3": (367, 146), "anal_2": (92, 194),
          "pectoral": (174, 194), "pelvic": (274, 194), "jaw": (326, 194), "floor": (366, 194), "palate": (406, 194), "eye": (442, 194), "gills": (494, 194)}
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
    # Tail fin: its hind edge is slightly hollow.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.20, 0.45, 0.70, 0.86, 0.95, 1.0], [7.865, 7.87, 7.89, 7.94, 7.985, 8.0, 7.95])
    height = np.interp(share, [0, 0.20, 0.45, 0.70, 0.86, 0.95, 1.0], [0.0, 0.127, 0.285, 0.448, 0.555, 0.612, 0.635])
    caudal = [((6.84, TAIL_MIDDLE + 0.185 * s), (r, TAIL_MIDDLE + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.86, 0.165), (1.08, 0.150), (1.24, 0.085), (1.28, 0.005), (1.18, -0.085), (0.98, -0.155), (0.76, -0.185), (0.54, -0.175)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 13), pectoral_tips)]
    pelvic_tips = along_contour([(0.44, 0.060), (0.70, 0.040), (0.56, -0.015), (0.42, -0.060), (0.26, -0.085)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.045, -0.045, 7), pelvic_tips)]
    return {
        # short and triangular
        "dorsal_1": midline_fin(2.42, 3.20, top, [(2.58, 0.98), (2.76, 1.125), (2.94, 1.25), (3.08, 1.315), (3.17, 1.28), (3.23, 1.14), (3.28, 1.00), (3.31, 0.86)], [0, 4, 6, 12], 13),
        "dorsal_2": midline_fin(3.72, 4.78, top, [(3.90, 0.90), (4.08, 1.035), (4.24, 1.115), (4.38, 1.125), (4.50, 1.05), (4.62, 0.92), (4.76, 0.77), (4.90, 0.645)], [0, 7, 10, 15], 16),
        "dorsal_3": midline_fin(5.50, 6.40, top, [(5.68, 0.61), (5.88, 0.71), (6.06, 0.765), (6.20, 0.755), (6.29, 0.64), (6.38, 0.48), (6.50, 0.32)], [0, 7, 10, 14], 15),
        "anal": midline_fin(3.58, 5.02, bot, [(3.80, -0.90), (4.02, -1.00), (4.26, -1.055), (4.46, -1.05), (4.64, -0.95), (4.82, -0.80), (5.00, -0.655), (5.12, -0.56)], [0, 6, 11, 14, 19], 20),
        "anal_2": midline_fin(5.50, 6.45, bot, [(5.66, -0.55), (5.84, -0.67), (6.02, -0.745), (6.18, -0.735), (6.30, -0.61), (6.42, -0.43), (6.54, -0.285)], [0, 7, 10, 14], 15),
        "caudal": Sheet(caudal, [0, 1, 6, 10, 14, 19, 20], embed=0.12),
        "pectoral": Sheet(pectoral, [0, 2, 5, 9, 12], embed=0.08),
        "pelvic": Sheet(pelvic, [0, 2, 3, 6], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.462, AXIS - 0.030, z(1.96)])
PECTORAL_ALONG = unit([0.34, -0.10, 0.93])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.160, AXIS - 0.690, z(1.72)])
PELVIC_ALONG = unit([0.24, -0.30, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.000, 0.070, 0.004, -0.070), (0.070, 0.140, 0.006, -0.140), (0.215, 0.212, -0.050, -0.245), (0.460, 0.302, -0.176, -0.374)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(2.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.185, z(0.50)))
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(2.42), z(2.42)))
    # set as low as the hind end of its base, so that the fin sinks into the back when it is folded
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(4.70), z(3.72)))
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(6.20), z(5.50)))
    model.bone("anal_fin", "rear", (0, AXIS + bot(4.80), z(3.58)))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(6.30), z(5.50)))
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
        for corners in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        kept = SLEEVE if index == FIRST_CAUDAL else list(range(POINTS))
        ring = loft.rings[index][kept]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=kept.index(WIDEST))
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth, lip, chin = lip - chin, AXIS + lip, AXIS + chin
        sweep = 0.045 if d < 0.05 else 0.025 if d < 0.1 else 0.0
        return [(0, lip - 0.012, z(d)), (w, lip, z(d + sweep)), (0.97 * w, chin + 0.52 * depth, z(d + sweep)), (0.68 * w, chin + 0.14 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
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

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.040) for a in angles]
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
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts



# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line runs high over the pectoral fin, then sinks to the middle of the side.
LATERAL_LINE = [(1.78, 0.30), (2.00, 0.345), (2.30, 0.365), (2.65, 0.350), (3.00, 0.300), (3.35, 0.225), (3.70, 0.150), (4.10, 0.095), (4.60, 0.060),
                (5.30, 0.035), (6.10, 0.015), (7.10, 0.000)]
FLANK = ([0.00, 0.12, 0.28, 0.45, 0.62, 0.80, 1.00],
         [(134, 127, 94), (172, 166, 138), (206, 206, 192), (228, 232, 230), (240, 243, 243), (248, 249, 248), (252, 252, 250)])
BACK = ([0.00, 0.50, 1.00], [(62, 60, 42), (74, 71, 49), (94, 88, 60)])
BLOTCH = (54, 44, 28)


def back_edge(d):
    """Height down to which the dark of the back reaches."""
    return np.interp(d, [1.6, 2.2, 2.75, 3.5, 4.05, 4.65, 5.25, 6.0, 6.8, 7.1], [0.50, 0.555, 0.560, 0.500, 0.435, 0.365, 0.290, 0.195, 0.110, 0.105])


def line(d, h, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


# The two bands of the pattern and the faint row below them: height of their middle and half their width
# along the fish, strength, seed. The first runs above the lateral line, the second below it.
BANDS_AT = [1.9, 2.6, 3.3, 4.0, 5.0, 6.0, 6.8]
BANDS = [
    ([0.465, 0.460, 0.390, 0.295, 0.195, 0.120, 0.078], [0.090, 0.095, 0.105, 0.095, 0.078, 0.052, 0.034], 0.92, 71),
    ([0.180, 0.175, 0.065, -0.040, -0.052, -0.045, -0.038], [0.110, 0.120, 0.145, 0.125, 0.085, 0.052, 0.034], 1.00, 72),
    ([-0.10, -0.12, -0.200, -0.250, -0.210, -0.150, -0.10], [0.045, 0.050, 0.060, 0.055, 0.040, 0.025, 0.018], 0.45, 73),
]


def blotches(d, h):
    """Strength 0..1 of the dark pattern. Each band is two staggered rows of blotches of very uneven size;
    in the thick of a band many grow into upright bars over both rows, and dusk joins them into a broken band."""
    result = np.zeros(d.shape)
    # places counted along the fish, closer together towards the tail
    at = np.linspace(1.5, 7.5, 61)
    count = np.interp(d, at, np.concatenate([[0.0], np.cumsum(0.1 / np.interp(at[1:], [2.0, 4.5, 7.0], [0.135, 0.120, 0.090]))]))
    pitch = np.interp(d, [2.0, 4.5, 7.0], [0.135, 0.120, 0.090])
    for middles, halves, strength, seed in BANDS:
        middle, half = np.interp(d, BANDS_AT, middles), np.interp(d, BANDS_AT, halves)
        v = (h - middle) / half + 0.5 * (noise(d * 2.1, h * 0, seed + 10) - 0.5)
        crowded = step(0.32, 0.62, noise(d * 1.7, h * 0 + 3, seed + 30))
        rough = 0.75 * (noise(d * 19, h * 19, seed + 20) - 0.5)
        dark = np.zeros(d.shape)
        for row in (0, 1):
            u = count + 0.5 * row
            for i in (-1, 0, 1):
                c = np.floor(u) + i
                rnd = lambda n: cell_random(c, c * 0 + n + 10 * row, seed)
                tall = rnd(0) < 0.15 + 0.40 * crowded
                size = 0.58 + 0.82 * rnd(1)
                middle_v = np.where(tall, 0.25, 0.52) * (1 - 2 * row) + 0.35 * (rnd(2) - 0.5)
                half_v = np.where(tall, 0.72, 0.40) * (0.6 + 0.4 * size)
                half_u = np.where(tall, 0.27, 0.40) * size
                du = u - (c + 0.5 + 0.5 * (rnd(3) - 0.5)) - 0.30 * (rnd(4) - 0.3) * (v - middle_v)
                edge = np.hypot(du / half_u, (v - middle_v) / half_v) + rough
                there = (rnd(5) > 0.30 - 0.22 * crowded) * (0.72 + 0.28 * rnd(6))
                dark = np.maximum(dark, there * step(1.15, 0.80, edge))
        dusk = 0.55 * crowded * step(1.15, 0.65, np.abs(v)) * (0.6 + 0.8 * (noise(d * 9, h * 11, seed + 40) - 0.2))
        result = np.maximum(result, strength * np.maximum(dark, dusk))
    return np.clip(result, 0, 1) * step(1.72, 2.05, d) * step(7.0, 6.5, d)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    edge = back_edge(d) + 0.050 * (noise(d * 4.5, h * 3, 1) - 0.5) + 0.035 * (noise(d * 13, h * 9, 2) - 0.5)
    down = np.clip((edge - h) / (edge - bot(d)), 0, 1)
    flank = ramp(down, *FLANK)
    # the sheen of the living fish: a breath of gold above, of blue and rose on the silver
    flank = mix(flank, (206, 186, 128), 0.42 * step(0.46, 0.74, noise(d * 2.7 + h, h * 5, 3)) * step(0.46, 0.22, down))
    flank = mix(flank, (206, 222, 238), 0.45 * step(0.45, 0.75, noise(d * 1.7, h * 4, 4)) * step(0.24, 0.42, down) * step(0.86, 0.66, down))
    flank = mix(flank, (240, 220, 218), 0.40 * step(0.48, 0.75, noise(d * 1.9 + 7, h * 4, 9)) * step(0.20, 0.36, down) * step(0.80, 0.60, down))
    # fine scales: every other texel a little lighter, staggered
    flank *= (1 + 0.024 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1) * step(0.90, 0.6, down))[..., None]

    back = ramp(np.clip((top(d) - h) / np.maximum(top(d) - edge, 0.02), 0, 1), *BACK)
    cloud = 0.65 * noise(d * 5, t * 14, 5) + 0.35 * noise(d * 12, t * 32, 7)
    back = mix(back, (110, 106, 74), 0.55 * step(0.54, 0.74, cloud))
    back = mix(back, (46, 43, 30), 0.60 * step(0.46, 0.28, cloud))
    back *= (1 + 0.06 * (cell_random(xs // 2, ys // 2, 6) - 0.5))[..., None]
    colour = mix(flank, back, step(-0.055, 0.045, h - edge))

    # The pattern, with a pale line between its two bands.
    dark = blotches(d, h)
    beside = paintkit.polyline_distance(d, h, LATERAL_LINE)[0]
    colour = mix(colour, BLOTCH, 0.90 * dark * step(0.012, 0.030, beside))
    colour = mix(colour, (224, 220, 200), 0.80 * step(0.020, 0.010, beside) * step(6.9, 6.3, d) * step(1.72, 1.90, d))

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 0.95, 1.05, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 5.0, 6.0, 7.0],
                        [0.90, 0.95, 1.02, 0.97, 1.05, 1.02, 1.05, 1.04, 1.07, 1.05, 1.0, 1.0])[..., None]

    # Where fins stand on the body.
    for first, last in ((2.42, 3.22), (3.70, 4.80), (5.48, 6.42)):
        colour *= (1 - 0.22 * (t < 0.03) * (d > first) * (d < last))[..., None]
    for first, last in ((3.60, 5.02), (5.50, 6.45)):
        colour = mix(colour, (176, 172, 158), 0.45 * step(0.06, 0.01, 1 - t) * step(first, first + 0.3, d) * step(last, last - 0.3, d))
    # the dark root of the pectoral fin
    colour = mix(colour, (48, 42, 32), 0.85 * step(1.0, 0.70, np.hypot((d - 1.975) / 0.075, (h + 0.030) / 0.095)))
    # The scales end on the tail in a dusky, rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.92 * step(6.50, 7.00, d + 0.14 * (noise(d * 9, h * 9, 8) - 0.5)))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.48 * step(0.20, 0.02, behind) * step(0.9, 1.7, k) * step(6.7, 5.6, k))[..., None]

    head = paint_head(mask, h, d, k, ring, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.24, 0.34), (1.335, 0.18), (1.355, 0.01), (1.315, -0.28), (1.21, -0.48), (1.11, -0.59)]


def paint_head(mask, h, d, k, ring, xs, ys):
    """Dark crown and snout, silver cheek and gill cover with a few brown clouds, white throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # height between the crown and the throat, from the outline of the head
    crown_h = np.interp(d, [0.05, 0.21, 0.42, 0.90, 1.25, 1.62], [0.10, 0.20, 0.305, 0.485, 0.592, 0.694])
    throat_h = np.interp(d, [0.05, 0.42, 0.90, 1.03, 1.39], [-0.10, -0.34, -0.545, -0.608, -0.688])
    down = (crown_h - h) / (crown_h - throat_h) + 0.05 * (noise(bd * 6, bh * 6, 11) - 0.5)
    # the dark of the snout reaches further down than that of the nape
    down = down - 0.10 * step(0.75, 0.25, d)
    head = ramp(down, [0.00, 0.14, 0.25, 0.36, 0.50, 0.68, 0.85, 1.00],
                [(62, 59, 40), (74, 70, 47), (108, 102, 74), (172, 167, 142), (214, 212, 194), (234, 235, 228), (246, 246, 242), (251, 250, 247)])
    head *= (1 + 0.12 * (noise(bd * 9, bh * 11, 12) - 0.5) + 0.26 * step(0.24, 0.10, down) * (noise(d * 6, k * 2.5, 17) - 0.5) + 0.04 * (cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # brown clouds high on cheek and gill cover, gold and rose further down
    side = step(0.26, 0.34, down) * step(0.92, 0.74, down) * step(0.86, 0.98, d)
    cloud = 0.6 * noise(d * 5.6 + h * 3.4 + 2, h * 6.0 - d * 3.0, 15) + 0.4 * noise(bd * 13, bh * 13, 16)
    head = mix(head, (96, 84, 56), 0.62 * side * step(0.50, 0.66, cloud) * step(0.62, 0.42, down))
    head = mix(head, (226, 208, 150), 0.42 * side * step(0.48, 0.30, cloud) * step(0.75, 0.50, down))

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [-0.59, -0.48, -0.28, 0.01, 0.18, 0.34], [1.11, 1.21, 1.315, 1.355, 1.335, 1.24])
    cover, low = d > edge_d, step(0.34, 0.16, h) * (k > 1.9) * step(6.8, 6.0, k)
    head = mix(head, (250, 248, 236), 0.35 * low * ~cover * step(0.045, 0.018, edge))
    head *= (1 - 0.27 * low * cover * step(0.060, 0.010, edge))[..., None]
    # rear edge of the gill cover: a dark blotch above, a crease, then the pale membrane
    head = mix(head, (70, 60, 42), 0.62 * step(1.0, 0.4, np.hypot((d - 1.70) / 0.15, (h - 0.34) / 0.14)))
    head *= (1 - 0.30 * step(0.10, 0.03, np.abs(ring - (GILL_RING - 0.26))) * step(1.6, 2.1, k) * step(6.4, 5.6, k))[..., None]
    head = mix(head, (230, 226, 208), 0.60 * step(GILL_RING - 0.16, GILL_RING - 0.08, ring) * step(1.6, 2.1, k) * step(6.6, 5.8, k))

    # The upper jaw: a dusky lip whose hind end widens and turns down behind the corner of the mouth.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.10, 0.20, 0.42, 0.52, 0.58], [0.045, 0.055, 0.072, 0.080, 0.030])
    lip = (h < lip_top) & (h > cleft - 0.016) & (d < 0.58)
    head = mix(head, (156, 144, 124), 0.70 * lip)
    head *= (1 - 0.34 * (np.abs(h - lip_top - 0.010) < 0.012) * (d < 0.58) * (d > 0.15) * (k > 1.6))[..., None]
    head = mix(head, (54, 44, 34), 0.80 * (h < cleft + 0.014) * (h > cleft - 0.014) * (d < 0.57) * (k > 3))
    head = mix(head, (66, 60, 42), 0.60 * step(0.24, 0.10, d) * (h > lip_top))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (70, 64, 46), 0.62 * step(1.40, 1.16, socket) * (k > 1.5))
    for at_d, at_h in ((0.345, 0.165), (0.295, 0.150)):
        head = mix(head, (26, 24, 18), 0.90 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.0105) * (k > 1.0))
    return head


def paint_jaw(attrs):
    """Dusky lip and tip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.7, 2.1, 3.0, 4.0], [(120, 110, 90), (164, 156, 136), (208, 204, 190), (232, 230, 222), (246, 245, 240), (250, 249, 245)])
    colour = mix(colour, (112, 102, 80), 0.55 * step(0.24, 0.02, d) * step(4.6, 2.0, k))
    colour *= (1 + 0.08 * (noise(d * 14, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (58, 48, 38), 0.65 * (k < 1.10))


def paint_palate(attrs):
    """Pale flesh behind a row of small teeth, growing dark towards the gullet."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.08, 0.22, 0.32, 0.42], [(226, 190, 178), (206, 158, 146), (140, 88, 82), (62, 34, 34)])
    rim = np.interp(d, [0.05, 0.10, 0.215, 0.42], [0.05, 0.126, 0.208, 0.292]) - x
    return mix(colour, (242, 238, 224), 0.50 * (rim < 0.030) * (np.floor(d * DENSITY) % 2 == 0) * (d < 0.36))


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.00, 0.20, 0.36, 0.47], [(200, 154, 142), (186, 132, 122), (132, 80, 76), (74, 42, 42)])
    colour = mix(colour, (234, 200, 188), 0.80 * step(1.05, 0.85, np.hypot((d - 0.30) / 0.17, x / 0.10)))
    colour = mix(colour, (140, 126, 102), step(0.13, 0.08, d))  # the lip of the protruding tip
    rim = np.interp(d, [0.00, 0.045, 0.095, 0.215, 0.46], [0.0, 0.070, 0.140, 0.212, 0.302]) - x
    colour = mix(colour, (242, 238, 224), 0.50 * (rim < 0.050) * (np.floor(d * DENSITY) % 2 == 1) * (d < 0.36) * (d > 0.11))
    return mix(colour, (132, 118, 96), 0.85 * (rim < 0.028))  # the lip


def paint_eye(attrs):
    """A large black pupil in a silvery iris that is dusky above, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(216, 214, 198), (178, 172, 144), (92, 86, 64)])
    colour = mix(colour, (104, 98, 78), 0.55 * step(0.80, 0.92, radius))
    colour = np.where((radius < 0.71)[..., None], (232, 224, 190), colour)
    colour = np.where((radius < 0.64)[..., None], (12, 13, 22), colour)
    colour = np.where((radius > 0.95)[..., None], (42, 38, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.090)[..., None], (246, 248, 248), colour)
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


TAIL_ROOT = (80, 75, 59)


def paint_dorsal(m, seed):
    """Dusky, a little clearer in the middle, almost black along the edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.84, 1.0], [(78, 73, 52), (102, 95, 70), (104, 97, 74), (74, 69, 54), (48, 45, 38)])
    colour *= (1 + 0.12 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (50, 46, 36), 0.45)
    return mix(colour, (44, 41, 33), 0.55 * step(0.955, 0.985, m.position)), rounded(m)  # the leading edge


def paint_anal(m, seed):
    """Pale and greyish at the root, darkening to a black edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.62, 0.84, 0.95, 1.0], [(214, 212, 202), (182, 178, 166), (146, 140, 128), (102, 97, 87), (62, 58, 51), (54, 50, 45)])
    colour *= (1 + 0.10 * (noise(m.position * 18, m.along * 4, seed) - 0.5))[..., None]
    return rays_of(m, colour, (88, 82, 72), 0.40), rounded(m)


def paint_caudal(m):
    """The dusky tail stalk runs out into a nearly black fin."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.12, 0.35, 0.65, 0.90, 1.0], [TAIL_ROOT, (88, 82, 64), (80, 75, 60), (60, 56, 46), (46, 43, 37)])
    colour = mix(colour, (46, 43, 35), 0.50 * step(0.36, 0.05, middle) * step(0.0, 0.2, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    return rays_of(m, colour, (42, 39, 32), 0.42, branch=0.45), rounded(m, 0.014)


def paint_pectoral(m):
    """Long and dark, a little browner along the lower edge."""
    colour = ramp(m.along, [0.0, 0.20, 0.55, 0.85, 1.0], [(52, 48, 36), (72, 66, 51), (88, 81, 62), (72, 66, 52), (52, 48, 40)])
    colour = mix(colour, (128, 112, 78), 0.50 * step(0.55, 1.0, 1 - m.position))
    colour *= (1 + 0.10 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (40, 37, 30), 0.42, branch=2)
    return mix(colour, (38, 35, 28), 0.55 * step(0.93, 0.97, m.position)), rounded(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(236, 234, 226), (196, 190, 176), (118, 110, 96)])
    return rays_of(m, colour, (120, 112, 98), 0.40), rounded(m)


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
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (72, 58, 46), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(attrs[..., 0], attrs[..., 1], parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 110), ("caudal_fin", 3.6, 170)])
    for bone, lag in (("dorsal_fin_1", 0), ("dorsal_fin_2", 60), ("dorsal_fin_3", 120)):
        idle.rotate(bone, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 2, l), 2.6 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("anal_fin", lambda phase: (0, 0.8 * animkit.sine(phase, 2, 60), 0))
    idle.rotate("anal_fin_2", lambda phase: (0, 1.4 * animkit.sine(phase, 2, 120), -2.6 * animkit.sine(phase, 2, 180)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-14 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.5 beats a second. The front third stays stiff, the wave grows behind it.
    swim = animkit.Clip(0.6667, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.0, 40), ("tail", 9.0, 100), ("caudal_fin", 11.0, 165)])
    for bone, lag in (("dorsal_fin_2", 110), ("dorsal_fin_3", 160)):
        swim.rotate(bone, lambda phase, l=lag: (0, 1.5 * animkit.sine(phase, 1, l), 3.0 * animkit.sine(phase, 1, l + 60)))
    swim.rotate("anal_fin", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 110), 0))
    swim.rotate("anal_fin_2", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 160), -3.0 * animkit.sine(phase, 1, 220)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (14 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: six beats a second, the whole tail whips, fins folded.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.0, 40), ("tail", 16.0, 100), ("caudal_fin", 18.0, 165)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (3, sign * 16, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 14, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.50 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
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
