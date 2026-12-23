"""Arapaima or pirarucu (Arapaima gigas): model, texture and animations.

    python tools/species/arapaima.py            writes the three asset files
    python tools/species/arapaima.py --layout   writes a texture that shows the layout instead

An adult of 200 cm total length at real size: 16 units to the block, so 32 units from the tip of the
lower jaw to the tip of the tail. Lengths below are `d`, units behind that tip; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from a photograph of a living fish
taken exactly from the side and from life-size museum models: head 20 % of the total length, greatest
depth 18.5 %, dorsal and anal fin from 65 % to the tail fin, whose stalk is 7 % deep.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "arapaima"
WIDTH, HEIGHT = 512, 512
DENSITY = 24        # texels per unit: a texel is about 2.6 mm of fish, one scale about 16 x 12 texels
EYE_DENSITY = 36
LENGTH = 32.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (5.40, 4.18, 0.200, 1.900),
    (6.20, 4.52, 0.200, 1.990),
    (7.60, 4.98, 0.200, 2.070),
    (9.50, 5.42, 0.200, 2.110),
    (12.0, 5.80, 0.200, 2.100),
    (15.0, 6.03, 0.215, 2.010),
    (18.0, 6.12, 0.290, 1.790),
    (20.8, 6.02, 0.460, 1.480),
    (23.0, 5.62, 0.800, 1.120),
    (25.3, 5.00, 1.260, 0.740),
    (27.4, 4.40, 1.690, 0.440),
    (29.2, 4.08, 1.920, 0.250),
    (29.8, 4.08, 1.920, 0.250),
])
JOINTS = (15.0, 20.8, 25.3, 29.2)   # body | middle | rear | tail | caudal fin
AXIS = 3.00                         # height of the middle of the tail
# Cross-sections of the trunk: for the eight points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly round in front; towards the
# tail the fish is pressed flat from side to side and its back and belly narrow to the fins.
BODY_SHAPE = [(0.34, 0.022), (0.64, 0.088), (0.85, 0.195), (0.965, 0.335), (1.00, 0.49), (0.95, 0.67), (0.76, 0.85), (0.42, 0.965)]
TAIL_SHAPE = [(0.26, 0.035), (0.52, 0.110), (0.76, 0.215), (0.93, 0.345), (1.00, 0.50), (0.90, 0.67), (0.64, 0.835), (0.32, 0.950)]
POINTS = 10     # of a half ring
BROW = 3        # index of the point that rounds the edge of the roof of the head
WIDEST = 5      # index of the widest point: the texture is anchored there
LIP = 6         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw, broad
# and rounded in plan. The fourth point is the edge of the flat bony roof; below it, up to the fifth, lies the
# flat that carries the eye. `rings` adds one more point before the fourth, which rounds that edge.
HEAD = [
    # tip of the snout
    [(0.170, 0.000, 1.880), (0.190, 0.300, 1.875), (0.290, 0.560, 1.855), (0.450, 0.745, 1.800), (0.540, 0.815, 1.735), (0.550, 0.800, 1.640),
     (0.440, 0.540, 1.640), (0.300, 0.270, 1.650), (0.230, 0.000, 1.655)],
    [(0.480, 0.000, 2.020), (0.500, 0.370, 2.012), (0.590, 0.690, 1.985), (0.720, 0.900, 1.910), (0.800, 0.980, 1.745), (0.810, 0.975, 1.515),
     (0.780, 0.660, 1.505), (0.740, 0.330, 1.505), (0.720, 0.000, 1.505)],
    [(0.920, 0.000, 2.170), (0.930, 0.430, 2.160), (0.970, 0.800, 2.125), (1.040, 1.040, 2.030), (1.090, 1.130, 1.710), (1.100, 1.130, 1.330),
     (1.100, 0.750, 1.320), (1.100, 0.370, 1.320), (1.100, 0.000, 1.320)],
    # corner of the mouth, in front of the eye: the last points are the lower jaw
    [(1.330, 0.000, 2.330), (1.330, 0.490, 2.318), (1.335, 0.900, 2.275), (1.340, 1.140, 2.165), (1.350, 1.270, 1.660), (1.350, 1.300, 1.160),
     (1.350, 1.210, 0.800), (1.350, 0.790, 0.570), (1.350, 0.000, 0.500)],
    # rear edge of the eye
    [(2.100, 0.000, 2.640), (2.100, 0.560, 2.625), (2.100, 1.040, 2.570), (2.100, 1.290, 2.430), (2.100, 1.480, 1.690), (2.100, 1.530, 1.160),
     (2.080, 1.350, 0.700), (2.050, 0.860, 0.415), (2.030, 0.000, 0.335)],
    # the cheek
    [(3.050, 0.000, 3.050), (3.050, 0.620, 3.030), (3.060, 1.160, 2.950), (3.080, 1.480, 2.740), (3.100, 1.720, 1.900), (3.080, 1.770, 1.280),
     (3.000, 1.520, 0.680), (2.900, 0.950, 0.315), (2.840, 0.000, 0.240)],
    # edge of the preopercle, sweeping forward to the throat
    [(3.950, 0.000, 3.480), (3.970, 0.670, 3.455), (4.060, 1.270, 3.340), (4.190, 1.680, 3.030), (4.260, 1.930, 2.200), (4.180, 1.960, 1.450),
     (3.900, 1.660, 0.740), (3.560, 1.000, 0.290), (3.400, 0.000, 0.205)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(4.180, 0.000, 3.590), (4.200, 0.680, 3.565), (4.290, 1.280, 3.440), (4.430, 1.680, 3.110), (4.500, 1.905, 2.240), (4.410, 1.930, 1.470),
     (4.110, 1.650, 0.740), (3.740, 1.000, 0.285), (3.560, 0.000, 0.200)],
    [(5.150, 0.000, 4.060), (5.170, 0.740, 4.025), (5.270, 1.420, 3.840), (5.430, 1.860, 3.400), (5.530, 2.060, 2.440), (5.420, 2.070, 1.580),
     (5.050, 1.800, 0.790), (4.560, 1.060, 0.290), (4.320, 0.000, 0.200)],
    [(5.900, 0.000, 4.400), (5.930, 0.780, 4.355), (6.080, 1.510, 4.140), (6.330, 1.960, 3.620), (6.520, 2.120, 2.620), (6.420, 2.120, 1.680),
     (6.000, 1.850, 0.840), (5.350, 1.070, 0.300), (5.050, 0.000, 0.200)],
]
STEP = (0.0, 0.03, 0.08, 0.11, 0.14, 0.17, 0.17, 0.12, 0.04, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw. The cleft drops from the tip to a corner in front of the eye."""
    return np.interp(d, [0.20, 0.55, 0.81, 1.10, 1.35], [1.66, 1.64, 1.515, 1.33, 1.16])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def between(share):
    """Cross-section on the way from the round front to the flat tail."""
    return [tuple((1 - share) * a + share * b for a, b in zip(p, q)) for p, q in zip(BODY_SHAPE, TAIL_SHAPE)]


def rings():
    head = []
    for ring in HEAD:
        ring = np.array([(x, y, z(d)) for d, x, y in ring])
        (x0, y0, _), (x1, y1, _) = ring[BROW - 1], ring[BROW]
        head.append(np.insert(ring, BROW, (ring[BROW - 1] + ring[BROW]) / 2 + 0.16 * np.array([y0 - y1, x1 - x0, 0]), axis=0))
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.02)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.92
    end[:, 2] += (0.12, 0.26, 0.42, 0.54, 0.62, 0.66, 0.60, 0.46, 0.28, 0.12)
    return [
        *head,
        shoulder,
        section([7.60, 7.60, 7.65, 7.71, 7.77, 7.82, 7.74, 7.50, 7.20, 7.05], BODY_SHAPE),
        section(9.50, BODY_SHAPE),
        section(12.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(18.0, between(0.25)),
        section(JOINTS[1], between(0.55)),
        # The skin is longer than the texture is wide, so it lies there in two pieces. They part at this joint,
        # where the ring counts twice: once as the end of the first piece, once as the start of the second.
        section(JOINTS[1], between(0.55)),
        section(23.0, between(0.80)),
        section(JOINTS[2], TAIL_SHAPE),
        section(27.4, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


CORNER, GILL_RING, FIRST_MIDDLE, SEAM, FIRST_TAIL, FIRST_CAUDAL = 3, 9, 14, 17, 19, 21  # SEAM: the first ring of the second piece of skin
EYE = dict(d=1.710, y=1.985, radius=0.270)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "skin_rear": (3, 208), "dorsal": (232, 208), "anal": (232, 302), "caudal": (3, 380), "pectoral": (90, 400),
          "pelvic": (200, 400), "jaw": (280, 420), "eye": (330, 400), "mouth": (364, 400), "gills": (376, 400), "lip": (388, 400)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the two long fins, from the first ray to the last: low in front, with a full round lobe behind.
DORSAL_EDGE = [(21.15, 6.12), (21.75, 6.45), (22.50, 6.76), (23.40, 7.02), (24.40, 7.20), (25.40, 7.28), (26.40, 7.26), (27.35, 7.08), (28.20, 6.72), (28.90, 6.18),
               (29.40, 5.52), (29.60, 4.98), (29.55, 4.58), (29.30, 4.30)]
ANAL_EDGE = [(21.75, 0.42), (22.30, 0.10), (23.00, -0.24), (23.85, -0.56), (24.80, -0.80), (25.75, -0.90), (26.70, -0.84), (27.60, -0.58), (28.40, -0.14), (29.02, 0.44),
             (29.44, 1.04), (29.56, 1.42), (29.48, 1.68), (29.28, 1.84)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = [((b, float(top(b)) - 0.05), tuple(t)) for b, t in zip(np.linspace(20.95, 29.00, 33), along_contour(DORSAL_EDGE, 33))]
    anal = [((b, float(bot(b)) + 0.05), tuple(t)) for b, t in zip(np.linspace(21.50, 29.00, 31), along_contour(ANAL_EDGE, 31))]

    # Tail fin: remarkably small for the fish, a rounded fan.
    half = [(29.45, 1.10), (29.85, 1.55), (30.35, 1.92), (30.85, 2.08), (31.28, 1.96), (31.62, 1.60), (31.86, 1.10), (31.97, 0.55), (32.00, 0.0)]
    contour = [(d, AXIS - h) for d, h in half] + [(d, AXIS + h) for d, h in half[-2::-1]]
    caudal = [((29.22, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 0.94, AXIS + 0.94, 23), along_contour(contour, 23))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # Both are rounded paddles.
    pectoral_tips = along_contour([(2.00, 0.80), (2.70, 0.96), (3.12, 0.86), (3.38, 0.56), (3.46, 0.12), (3.36, -0.36), (3.06, -0.82), (2.60, -1.10), (2.05, -1.18), (1.55, -1.05)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.34, -0.34, 15), pectoral_tips)]
    pelvic_tips = along_contour([(1.05, 0.36), (1.42, 0.42), (1.66, 0.32), (1.78, 0.08), (1.72, -0.20), (1.48, -0.42), (1.14, -0.48), (0.84, -0.42)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.18, -0.18, 9), pelvic_tips)]
    return {
        "dorsal": Sheet(dorsal, DORSAL_EDGE, top, [20.85, 21.8, 22.9, 24.1, JOINTS[2], 26.5, 27.7, 28.7, 29.67], up=True),
        "anal": Sheet(anal, ANAL_EDGE, bot, [21.40, 22.3, 23.6, JOINTS[2], 26.6, 27.8, 28.8, 29.63], up=False),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 19, 22], pad=0.05, embed=0.40),
        "pectoral": Fin(pectoral, [0, 4, 7, 10, 14], pad=0.05, embed=0.25),
        "pelvic": Fin(pelvic, [0, 4, 8], pad=0.05, embed=0.18),
    }


class Sheet:
    """A long fin on the midline, cut into upright strips instead of along its rays. The body bends about
    upright axes, so a fin that is cut in two exactly at such a joint keeps touching along the cut."""

    def __init__(self, rays, edge, base, columns, up, embed=0.30, pad=0.06):
        self.rays, self.columns = np.asarray(rays, float), np.asarray(columns, float)
        self.edge = np.asarray(edge, float)
        sign = 1 if up else -1
        fine = np.linspace(self.columns[0], self.columns[-1], 400)
        # the furthest the fin reaches at each length; behind the lobe and in front of the first ray it is nothing
        order = self.edge[:int(np.argmax(self.edge[:, 0])) + 1]
        reach = np.interp(fine, [self.columns[0], *order[:, 0]], [base(self.columns[0]), *order[:, 1]]) * sign + pad
        outer = np.interp(self.columns, fine, reach)
        for _ in range(12):  # lift the straight edges until the rounded outline lies inside them
            over = reach - np.interp(fine, self.columns, outer)
            for i in range(len(self.columns) - 1):
                part = (fine >= self.columns[i]) & (fine <= self.columns[i + 1])
                more = over[part].max()
                if more > 1e-6:
                    outer[i:i + 2] += 0.6 * more
        self.outer = outer * sign
        self.inner = np.array([float(base(c)) for c in self.columns]) - sign * embed
        every = np.concatenate([self.outer, self.inner])
        self.low, self.high = np.array([self.columns[0], every.min()]), np.array([self.columns[-1], every.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh, density, corner, island, first, last):
        """Adds the strips between the lengths `first` and `last`."""
        for i in range(len(self.columns) - 1):
            if first <= self.columns[i] and self.columns[i + 1] <= last:
                quad = [(self.columns[i], self.inner[i]), (self.columns[i + 1], self.inner[i + 1]), (self.columns[i + 1], self.outer[i + 1]), (self.columns[i], self.outer[i])]
                mesh.add([(0.0, y, z(d)) for d, y in quad], [self.pixel(pq, density, corner) for pq in quad], outward=(-1, 0, 0), island=island, attrs=quad)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.66, 0.98, z(6.55)])
PECTORAL_ALONG = unit([0.60, -0.42, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.80, 0.42, z(16.9)])
PELVIC_ALONG = unit([0.36, -0.40, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, how far its sides lie behind its middle, half width, height of the lip, height
# of the chin. It is longer than the upper one and closes against it from below.
JAW = [(0.000, 0.14, 0.480, 1.655, 1.330), (0.240, 0.30, 0.860, 1.625, 1.080), (0.660, 0.18, 1.010, 1.495, 0.830), (1.090, 0.02, 1.140, 1.330, 0.650), (1.350, 0.00, 1.275, 1.160, 0.505),
       (1.750, 0.00, 1.180, 1.020, 0.520)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 3.1, 0))
    body = model.bone("body", "root", (0, 3.1, z(9.0)))
    trunk = model.bone("middle", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "middle", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", (0, 1.13, z(1.42)))
    # The long fins stand on two bones each. Their halves turn about one line, so they stay together.
    dorsal_pivot, anal_pivot = float(top(JOINTS[2])), float(bot(JOINTS[2]))
    model.bone("dorsal_fin_2", "rear", (0, dorsal_pivot, z(21.0)))
    model.bone("dorsal_fin_3", "tail", (0, dorsal_pivot, z(JOINTS[2])))
    model.bone("anal_fin", "rear", (0, anal_pivot, z(21.5)))
    model.bone("anal_fin_2", "tail", (0, anal_pivot, z(JOINTS[2])))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "middle", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # Lay out the two pieces of the skin. Whole texels between them, so that the scales meet at the seam.
    every = [np.concatenate(loft.flat[:SEAM]), np.concatenate(loft.flat[SEAM:])]
    corner = np.array(LAYOUT["skin"]) - np.floor(every[0].min(axis=0))
    shift = np.array(LAYOUT["skin_rear"]) - np.floor(every[1].min(axis=0)) - corner
    original = [flat.copy() for flat in loft.flat]
    for i in range(SEAM, len(loft.flat)):
        loft.flat[i] = loft.flat[i] + shift

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SEAM - 1:
            continue
        mesh = body if i < FIRST_MIDDLE else trunk if i < SEAM else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        # the place across the unrolled skin is a further value for the painter: the rows of scales follow it
        # and the point round the ring is counted as in HEAD, where the brow is missing.
        attrs = [(*a[:3], float(np.interp(a[3], range(POINTS), [0, 1, 2, 2.5, 3, 4, 5, 6, 7, 8])), *a[4:], original[r][j][1] / DENSITY) for a, (r, j) in zip(attrs, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)))]
        if i < CORNER and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 8, 9), (1, 2, 7, 8), (2, 3, 4, 7), (4, 5, 6, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_MIDDLE, trunk), (SEAM - 1, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.20 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            flat = [uv + (shift if index >= SEAM else 0) for uv in flat]
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth. Its last ring
    # lies inside the throat, so that no gap opens under the cheek.
    def jaw_ring(d, sweep, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.05, z(d)), (w, lip, z(d + sweep)), (0.97 * w, chin + 0.55 * depth, z(d + sweep)), (0.66 * w, chin + 0.12 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin_rings = [jaw_ring(*ring) for ring in JAW]
    chin_rings[4][1:] = [(*point[:2], z(JAW[4][0])) for point in loft.rings[CORNER][LIP:]]  # closes against the cheek without a gap
    chin = Loft(chin_rings, DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:                      # the floor of the mouth; its front edge is the thick lower lip
            part = "lip" if i == 0 else "mouth"
            jaw.add(points, patch(part), outward=(0, 1, 0), island=part)
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][3:], JAW[i + 1][3:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0][1][0] + 4, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the roof, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER, 4), (CORNER + 1, 4), (CORNER + 1, 5), (CORNER, 5))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.03) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.075) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    for name, front, hind in (("dorsal", "dorsal_fin_2", "dorsal_fin_3"), ("anal", "anal_fin", "anal_fin_2")):
        parts[name].add_to(model.mesh(front), DENSITY, LAYOUT[name], name, 0, JOINTS[2])
        parts[name].add_to(model.mesh(hind), DENSITY, LAYOUT[name], name, JOINTS[2], LENGTH)
    parts["caudal"].add_to(caudal, (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", (-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, SEAM - 1), "rear": (SEAM, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.009)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back to the middle of the belly: the front of the fish, and its hind part.
FRONT = ([0.00, 0.10, 0.24, 0.40, 0.54, 0.66, 0.76, 0.86, 1.00],
         [(72, 71, 56), (84, 85, 65), (101, 103, 79), (119, 121, 92), (141, 141, 110), (178, 173, 144), (218, 210, 184), (242, 233, 212), (246, 238, 222)])
HIND = ([0.00, 0.12, 0.30, 0.50, 0.68, 0.84, 1.00],
        [(46, 35, 32), (56, 41, 36), (70, 49, 41), (82, 55, 45), (88, 58, 47), (86, 57, 46), (76, 50, 42)])
RED = (178, 36, 32)
BRIGHT_RED = (224, 70, 50)
FIN_DARK = (52, 36, 32)
BLOTCH = (222, 82, 48)

# Length and height of a scale along the fish, and the height of the lateral line, on which row 0 lies.
SCALES = Profile(("length", "height", "line"), [(5.0, 0.66, 0.48, 3.60), (9.0, 0.72, 0.54, 3.52), (16.0, 0.72, 0.54, 3.34), (20.8, 0.66, 0.50, 3.20), (25.3, 0.54, 0.41, 3.08), (29.2, 0.42, 0.32, 3.00), (30.0, 0.42, 0.32, 3.00)])
FINE = np.linspace(0, LENGTH, 3201)
COUNTED = np.concatenate([[0.0], np.cumsum(0.01 / SCALES("length", FINE)[:-1])])  # scales from the snout to each place


def scales(d, across):
    """The scale that shows at each place. They lie like roof tiles, every one over those behind it, in rows
    that are offset by half a scale; the free hind edge of each is round.

    `across` runs down over the skin, as in the unrolled texture, where the widest point lies at minus its height.
    Returns the distance from the free edge, the distance behind the edge of the scale in front (both in
    lengths of a scale), how far the place is from the middle of the row (-1..1), and column and row."""
    along = np.interp(d, FINE, COUNTED)
    down = (across + SCALES("line", d)) / SCALES("height", d)
    lower = np.floor(down)
    found = None
    for row in (lower, lower + 1):
        off = down - row
        reach = 0.52 - 0.52 * np.abs(off) ** 1.7
        column = np.ceil(along - 0.5 * (row % 2) - reach)
        centre = column + 0.5 * (row % 2)
        edge, front = centre + reach - along, along - (centre - 1 + reach)
        if found is None:
            found = [edge, front, off, column, row, centre]
        else:
            covers = centre < found[5]
            front = np.minimum(front, found[1])
            found = [np.where(covers, new, old) for new, old in zip((edge, front, off, column, row, centre), found)]
            found[1] = front
    return found[:5]


def redness(d, t):
    """How red the rims of the scales are: nothing on the front half, everything on the tail; it starts on the flank."""
    return step(0.42, 0.82, d / LENGTH - 0.10 * step(0.30, 0.0, t) - 0.08 * step(0.72, 0.95, t))


def paint_scales(colour, d, t, across, strength=1.0):
    """Lays the scales over the ground colour. Each has a rim, a sheen on its middle and lies in the shade
    of the one before it; the rim turns from pale green to crimson towards the tail."""
    edge, front, off, column, row = scales(d, across)
    chance, other = cell_random(column, row, 5), cell_random(column, row, 6)
    red = np.clip(redness(d, t) * (0.82 + 0.36 * chance), 0, 1)
    back = step(0.72, 0.40, d / LENGTH)
    shape = 1 + 0.10 * (chance - 0.5) - 0.30 * step(0.34, 0.04, front) * strength + 0.11 * step(0.60, 0.34, edge) * step(0.12, 0.34, edge)
    colour = colour * shape[..., None]
    # copper and green shine on single scales of the flank
    flank = step(0.10, 0.26, t) * step(0.76, 0.62, t)
    shine = flank * step(0.18, 0.40, d / LENGTH) * step(0.80, 0.55, d / LENGTH) * step(0.75, 0.55, edge) * step(0.10, 0.30, edge)
    colour = mix(colour, (186, 138, 84), 0.42 * shine * step(0.50, 0.80, other))
    colour = mix(colour, (112, 152, 106), 0.36 * shine * step(0.48, 0.18, other))
    # the rim
    curve = off * off
    pale = step(0.26, 0.12, edge) * (1 - red)
    colour = mix(colour, ramp(t, [0.0, 0.3, 0.6, 0.8, 1.0], [(98, 108, 80), (140, 152, 110), (184, 186, 150), (244, 238, 220), (250, 244, 230)]), np.interp(t, [0.45, 0.66], [0.50, 0.85]) * strength * pale * back)
    width = (0.15 + 0.15 * red) * (1 - 0.40 * curve)
    crescent = step(width + 0.05, width - 0.04, edge) * step(0.04, 0.34, red)
    colour = mix(colour, mix(np.broadcast_to(np.array(RED, float), colour.shape), BRIGHT_RED, 0.55 * step(0.30, 0.10, np.abs(edge - 0.16)) * step(0.7, 0.2, np.abs(off))),
                 0.92 * crescent * np.interp(t, [0.0, 0.12, 0.30, 1.0], [0.45, 0.65, 1.0, 0.95]))
    # the dark line between two scales
    colour = mix(colour, mix(np.broadcast_to(np.array((44, 54, 42), float), colour.shape), (34, 22, 22), red), (0.62 * strength * step(0.10, 0.03, front) * np.interp(t, [0.6, 0.9], [1.0, 0.55])))
    return colour


def ground(d, t, across):
    """Colour under the scales."""
    front, hind = ramp(t, *FRONT), ramp(t, *HIND)
    waves = 0.10 * (noise(d * 0.45, t * 3.0, 1) - 0.5)
    colour = mix(front, hind, step(0.40, 0.80, d / LENGTH + waves - 0.06 * step(0.35, 0.0, t)))
    cloud = noise(d * 0.55 + t * 2.0, t * 3.4, 3)
    return colour * (1 + 0.16 * (cloud - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t, across = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    colour = paint_scales(ground(d, t, across), d, t, across, np.interp(t, [0.86, 1.0], [1.0, 0.7]))
    # Lateral line: a short pale dash on every scale of its row.
    edge, _, off, _, row = scales(d, across)
    colour = mix(colour, (196, 188, 148), 0.55 * (row == 0) * (np.abs(off) < 0.12) * (edge > 0.18) * (edge < 0.62) * step(0.80, 0.55, d / LENGTH))
    # Form, painted softly and the same on both sides. It eases the steps between the facets and brightens the
    # lower flank, which the game leaves in the dark.
    colour *= np.interp(k, [0.0, 1.0, 1.97, 2.03, 2.48, 2.52, 2.97, 3.03, 4.0, 5.0, 6.0, 7.0, 8.0],
                        [0.84, 0.88, 0.94, 0.99, 1.00, 1.08, 1.08, 1.15, 1.18, 1.22, 1.16, 1.04, 1.0])[..., None]
    # Where the long fins stand on the body it is darker.
    colour *= (1 - 0.22 * step(20.6, 21.4, d) * step(0.10, 0.0, np.minimum(t, 1 - t)))[..., None]
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, FIN_DARK, 0.85 * step(29.1, 29.5, d))
    # Shadow under the edge of the gill cover, skin without scales behind the pectoral fin.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.48 * step(0.42, 0.02, behind) * step(0.4, 1.4, k) * step(7.8, 6.4, k))[..., None]
    colour = mix(colour, (206, 192, 160), 0.6 * step(1.0, 0.4, np.hypot((d - 6.75) / 0.55, (y - 1.00) / 0.42)) * (x > 0.8))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


HEAD_SIDE = ([0.00, 0.12, 0.26, 0.40, 0.52, 0.64, 0.76, 0.88, 1.00],
             [(88, 88, 64), (96, 97, 70), (106, 108, 78), (122, 122, 88), (150, 146, 108), (194, 184, 146), (222, 211, 180), (232, 222, 198), (236, 227, 208)])
CREASE = (46, 46, 34)
# The bones of the head as they show from the side: lines (d, y) with the half width of each.
PREOPERCLE_EDGE = [(4.20, 3.02), (4.28, 2.20), (4.20, 1.45), (3.92, 0.76), (3.56, 0.30)]
SEAMS_SIDE = [
    ([(2.02, 2.28), (2.60, 2.36), (3.30, 2.62), (4.12, 2.95)], 0.045),    # lower edge of the roof, behind the eye
    ([(2.12, 2.02), (2.80, 1.96), (3.55, 2.02), (4.20, 2.18)], 0.035),    # between the upper and lower plate of the cheek
    ([(2.10, 1.70), (2.34, 1.30), (2.88, 0.98), (3.60, 0.92), (4.00, 1.04)], 0.042),  # lower edge of the cheek plates
]


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the head."""
    return step(half + soft, half - 0.01, paintkit.polyline_distance(d, y, points)[0])


def carved(colour, d, y, points, half, strength=1.0):
    """A seam between two bones: a dark crease with a lit edge below it."""
    colour = mix(colour, (216, 208, 164), 0.40 * strength * line(d, y + half + 0.035, points, half))
    return mix(colour, CREASE, 0.62 * strength * line(d, y, points, half))


def paint_head(x, y, d, k, ring, t):
    """Bony plates with a carved surface over the roof and cheek, a smooth, streaked gill cover, pale throat."""
    head = ramp(t, *HEAD_SIDE)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    lip = mouth(d)
    snout = ramp((y - lip) / 1.0, [0.0, 0.12, 0.40, 0.75, 1.0], [(172, 162, 126), (150, 146, 108), (122, 122, 88), (102, 104, 76), (90, 90, 66)])
    head = np.where((ring < CORNER)[..., None], snout, mix(head, snout, step(CORNER + 1, CORNER, ring) * (y > lip - 0.05)))
    edge_d = np.interp(y, [0.30, 0.76, 1.45, 2.20, 3.02, 3.5], [3.56, 3.92, 4.20, 4.28, 4.20, 4.00])
    cover, roof = d > edge_d, step(3.15, 2.90, k)

    # The bone is carved all over: winding ridges, coarse enough to be read as relief and low in contrast.
    # On the cheek they fan out from the eye.
    warp = 1.6 * (noise(d * 1.1, y * 1.3, 11) - 0.5)
    fan = np.arctan2(y - 1.75, d - 1.1)
    winding = noise(d * 2.4 + warp, x * 2.6 + warp * 1.3, 12)
    fanned = noise(fan * 6.5 + warp, d * 1.1 + warp, 16)
    ridge = np.abs(mix(fanned[..., None], winding[..., None], roof)[..., 0] - 0.5) * 2
    bone = np.maximum(roof, (~cover) * step(2.0, 2.3, d) * step(0.70, 0.60, t))
    head = mix(head, (62, 66, 48), 0.42 * bone * step(0.20, 0.06, ridge))
    head = mix(head, (176, 170, 116), 0.34 * bone * step(0.34, 0.62, ridge) * step(1.0, 0.70, ridge))
    head *= (1 + 0.12 * (noise(d * 0.9, k * 0.9, 13) - 0.5))[..., None]

    # Plates of the roof: the seam along its middle, and those across it, bent back at the sides.
    top_view = k < 3.3
    head = mix(head, CREASE, 0.50 * top_view * step(0.075, 0.035, x) * (d > 1.4) * step(5.7, 5.2, d))
    for at, bend in ((1.55, 0.35), (2.75, 0.55), (3.95, 0.50), (4.85, -0.35)):
        gap = d - at - bend * (x / 1.4) ** 2
        head = mix(head, (188, 182, 132), 0.38 * top_view * step(0.055, 0.03, np.abs(gap - 0.085)))
        head = mix(head, CREASE, 0.58 * top_view * step(0.060, 0.030, np.abs(gap)))

    # Cheek: plates round and behind the eye, each a little domed.
    side = (k > 2.6) & (t < 0.86)
    dome = np.maximum.reduce([step(0.62, 0.1, np.hypot((d - at) / 1.0, (y - height) / 0.75)) for at, height in ((2.55, 1.62), (3.55, 1.50), (3.40, 2.32))])
    head *= (1 + 0.10 * dome * side * ~cover)[..., None]
    for points, half in SEAMS_SIDE:
        head = np.where((side & ~cover)[..., None], carved(head, d, y, points, half), head)

    # Edge of the preopercle: a pale ridge and a dark crease behind it.
    near, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    wall = step(2.3, 2.5, k) * step(7.6, 5.8, k)
    head = mix(head, (218, 210, 168), 0.55 * wall * ~cover * step(0.115, 0.06, near))
    head *= (1 - 0.46 * wall * cover * step(0.20, 0.03, near))[..., None]

    # Gill cover: smooth, faintly streaked in a fan from its upper front corner, a dusky cloud on it, a pale skin along its edge.
    angle = np.arctan2(y - 3.10, d - 4.10)
    streak = noise(angle * 7.5, np.hypot(d - 4.1, y - 3.1) * 0.5, 15)
    head = mix(head, (84, 92, 68), 0.34 * cover * wall * step(0.52, 0.72, streak) * step(0.80, 0.60, t))
    head = mix(head, (184, 180, 134), 0.26 * cover * wall * step(0.44, 0.24, streak) * step(0.80, 0.60, t))
    head = mix(head, (62, 68, 52), 0.40 * step(1.0, 0.35, np.hypot((d - 5.45) / 0.75, (y - 2.55) / 0.95)) * cover)
    membrane = step(GILL_RING - 0.24, GILL_RING - 0.17, ring)
    head = mix(head, (196, 184, 138), 0.62 * membrane * step(1.6, 2.4, k) * step(7.6, 6.8, k))
    head = mix(head, CREASE, 0.48 * step(0.09, 0.05, np.abs(ring - (GILL_RING - 0.27))) * step(1.8, 2.4, k) * step(7.4, 6.6, k))
    # folds of the gill skin under the cover
    for fold in ([(4.15, 0.60), (4.80, 0.60), (5.60, 0.80)], [(4.00, 0.42), (4.70, 0.40), (5.40, 0.52)]):
        head = mix(head, (140, 126, 96), 0.34 * cover * (k > 5.2) * (k < 6.9) * line(d, y, fold, 0.022))

    # A dark band runs from the eye over the cheek; two dusky spots lie below it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    band = line(d, y, [(1.90, 2.05), (2.60, 2.12), (3.40, 2.28), (4.10, 2.52)], 0.07, 0.06)
    head = mix(head, (54, 54, 38), 0.52 * band * side)
    for at_d, at_y, wide, high in ((2.62, 1.20, 0.26, 0.11), (3.42, 1.16, 0.32, 0.12)):
        head = mix(head, (70, 66, 48), 0.55 * step(1.15, 0.80, np.hypot((d - at_d) / wide, (y - at_y) / high)))

    # Below the corner of the mouth the colours of the lower jaw run on.
    below = step(2.3, 1.36, d) * step(0.02, -0.04, y - lip) * (ring >= CORNER)
    head = mix(head, jaw_ramp(1 + 3 * np.clip((lip - y) / 0.66, 0, 1)), below)

    # Upper jaw: dark lip; its plate, the maxilla, ends in a pale blade that comes down over the corner of the mouth.
    head = mix(head, (76, 68, 50), 0.70 * (k > 3.9) * (d < 1.35) * step(0.115, 0.06, np.abs(y - lip)) * (y > lip - 0.03))
    blade = [(1.02, 1.52), (1.28, 1.34), (1.46, 1.05)]
    head = mix(head, CREASE, 0.60 * line(d, y, blade, 0.135) * (k > 3.6))
    head = mix(head, (198, 188, 146), 0.90 * line(d, y, blade, 0.075) * (k > 3.6))
    # The eye sits in a dark ring under a pale brow. Nostrils.
    head = mix(head, (190, 182, 130), 0.55 * step(1.85, 1.60, socket) * step(0.0, 0.15, y - EYE["y"]) * (k > 2.7))
    head = mix(head, (48, 48, 34), 0.72 * step(1.50, 1.24, socket) * (k > 2.7))
    for at_d, at_x in ((0.74, 0.46), (1.18, 0.86)):
        head = mix(head, (28, 28, 22), 0.90 * (np.hypot(d - at_d, x - at_x) < 0.072) * (k < 3.6))
    shade = np.interp(k, [0.0, 1.0, 2.0, 2.48, 2.52, 2.97, 3.03, 4.0, 5.0, 6.0, 8.0], [0.90, 0.91, 0.94, 0.95, 1.02, 1.04, 1.18, 1.22, 1.22, 1.14, 1.0])
    return head * shade[..., None]


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.3, 1.8, 2.4, 3.0, 4.0], [(120, 112, 84), (156, 150, 114), (188, 182, 146), (212, 204, 174), (230, 220, 197), (236, 227, 208)])


def paint_jaw(attrs):
    """Pale, with a dark lip, dusky tip and clouds along the side."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = jaw_ramp(k)
    colour = mix(colour, (112, 112, 80), 0.45 * step(2.9, 1.6, k) * step(0.50, 0.72, noise(d * 2.4, k * 1.6, 6)))
    colour = mix(colour, (92, 90, 66), 0.50 * step(0.70, 0.10, d) * step(3.6, 2.0, k))
    colour = mix(colour, (72, 62, 48), 0.75 * (k < 1.16))
    return colour * np.interp(k, [1.0, 2.0, 3.0, 4.0], [1.15, 1.18, 1.10, 1.0])[..., None]


def paint_eye(attrs):
    """Dark, large pupil in a narrow ring of gold, bronze outside; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(176, 156, 104), (158, 136, 84), (126, 108, 66)])
    colour = np.where((radius < 0.68)[..., None], (218, 188, 106), colour)
    colour = np.where((radius < 0.56)[..., None], (14, 15, 22), colour)
    colour = np.where((radius > 0.92)[..., None], (40, 38, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (238, 240, 236), colour)
    return colour, radius <= 1.0


def within(p, q, outline):
    """Whether points lie inside a polygon."""
    outline = np.asarray(outline, float)
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rays_of(m, colour, ray_colour, strength, thickness=0.028, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.16) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def blotches(p, q, rays, rows, seed, strength):
    """Rounded spots, drawn out along the rays, in wavy rows across the fin. `strength(position, along)` says how large they are."""
    result, count = np.zeros(p.shape), len(rays)
    for i, at in enumerate(rows):
        for j in range(count // 2):
            chance = [float(cell_random(j, i, seed + s)) for s in range(4)]
            cell = min(2 * j + (i % 2) + 0.6 * (chance[0] - 0.5) + 0.5, count - 1.01)
            along = at + 0.10 * (chance[1] - 0.5)
            size = strength(cell / (count - 1), along) * (0.75 + 0.5 * chance[2])
            if size < 0.30 or chance[3] < 0.10:
                continue
            low = int(cell)
            base, tip = rays[low] + (rays[low + 1] - rays[low]) * (cell - low)
            way = unit(tip - base)
            centre = base + (tip - base) * along
            dp, dq = p - centre[0], q - centre[1]
            result = np.maximum(result, step(1.18, 0.82, np.hypot((dp * way[0] + dq * way[1]) / (0.23 * size), (dq * way[0] - dp * way[1]) / (0.135 * size))))
    return result


def paint_long_fin(p, q, sheet, seed, up):
    """Dorsal and anal fin: the scaled skin of the body runs out on them; beyond it they are blackish brown with orange-red spots."""
    m = paintkit.FinMap(p, q, sheet.rays)
    base = (top if up else bot)(p)
    height = (q - base) if up else (base - q)
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.4, 1.0], [(66, 44, 37), (58, 39, 34), (46, 33, 31)])
    colour = rays_of(m, colour, (92, 62, 50), 0.60)
    marks = blotches(p, q, sheet.rays, (0.46, 0.66, 0.86), seed, lambda position, along: 0.05 + 1.15 * position)
    colour = mix(colour, BLOTCH, 0.92 * marks)
    colour = mix(colour, (244, 132, 84), 0.45 * step(0.75, 1.0, marks))
    # The small scales on the foot of the fin continue the rows of the body.
    lengths = [np.hypot(*np.diff(section(at, between(share))[:, :2], axis=0).T) for at, share in ((20.8, 0.55), (23.0, 0.80), (25.3, 1.0), (27.4, 1.0), (29.2, 1.0))]
    upper, lower = [l[:WIDEST].sum() for l in lengths], [l[WIDEST:].sum() for l in lengths]
    at = [20.8, 23.0, 25.3, 27.4, 29.2]
    widest = [-section(a, between(s))[WIDEST, 1] for a, s in zip(at, (0.55, 0.80, 1.0, 1.0, 1.0))]
    across = np.interp(p, at, widest) + (-np.interp(p, at, upper) - height if up else np.interp(p, at, lower) + height)
    t = np.full(p.shape, 0.16 if up else 0.86)
    foot = np.interp(p, [21.0, 23.0, 26.0, 29.0], [0.20, 0.75, 0.80, 0.35])
    scaled = paint_scales(ramp(t, *HIND), p, np.full(p.shape, 0.30), across)
    colour = mix(colour, scaled, step(foot + 0.12, foot - 0.12, height + 0.22 * (noise(p * 1.8, q * 1.8, seed) - 0.5)))
    colour *= (1 - 0.20 * step(0.20, 0.0, height))[..., None]
    notch = m.inside & (m.along > 1 - 0.018 * np.sin(np.pi * m.across))
    outline = [*sheet.edge, (29.0, base_of(sheet, 29.0)), *[(c, base_of(sheet, c)) for c in sheet.columns[::-1][1:]]]
    return colour, within(p, q, outline) & ~notch


def base_of(sheet, d):
    return float(np.interp(d, sheet.columns, sheet.inner))


def paint_caudal(p, q, fin):
    """Blackish brown with rows of orange-red spots, which run together to stripes near the edge."""
    m = paintkit.FinMap(p, q, fin.rays)
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.25, 1.0], [FIN_DARK, (56, 38, 33), (44, 32, 30)])
    colour = rays_of(m, colour, (92, 60, 48), 0.55)
    marks = blotches(p, q, fin.rays, (0.26, 0.48, 0.70, 0.89), 34, lambda position, along: 0.85 + 0.45 * along)
    colour = mix(colour, BLOTCH, 0.94 * marks)
    colour = mix(colour, (244, 132, 84), 0.45 * step(0.75, 1.0, marks))
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_paired(p, q, fin, seed, spots):
    """Pectoral and pelvic fins: grey-brown with dark membranes between pale rays, pale leading edge."""
    m = paintkit.FinMap(p, q, fin.rays)
    colour = ramp(np.clip(m.along, 0, 1), [0.0, 0.2, 0.7, 1.0], [(176, 166, 132), (146, 138, 110), (118, 110, 92), (88, 80, 70)])
    colour *= (1 + 0.12 * (noise(m.position * 14, m.along * 3, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (178, 168, 136), 0.32, branch=0.5)
    colour = mix(colour, (212, 200, 166), 0.70 * step(0.07, 0.03, m.position))
    if spots:
        colour = mix(colour, BLOTCH, 0.75 * blotches(p, q, fin.rays, (0.55, 0.80), seed, lambda position, along: 0.6))
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.025 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": lambda p, q, fin: paint_long_fin(p, q, fin, 41, True), "anal": lambda p, q, fin: paint_long_fin(p, q, fin, 51, False),
                "caudal": paint_caudal, "pectoral": lambda p, q, fin: paint_paired(p, q, fin, 61, False), "pelvic": lambda p, q, fin: paint_paired(p, q, fin, 71, False)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 146, 124)), ("gills", (62, 44, 36)), ("lip", (112, 102, 76))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1], parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Everything about this fish is slow and heavy.

def long_fins(clip, function):
    """Moves both halves of the dorsal and of the anal fin alike, so that each stays one fin."""
    for bone, sign in (("dorsal_fin_2", 1), ("dorsal_fin_3", 1), ("anal_fin", -1), ("anal_fin_2", -1)):
        clip.rotate(bone, lambda phase, s=sign: (0, 0, s * function(phase)))


def animations():
    clips = {}

    # Hovering: the hind end weaves slowly, the pectorals scull, and it breathes with closed lips.
    idle = animkit.Clip(5.0, 60)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("middle", 1.0, 20), ("rear", 2.6, 60), ("tail", 4.2, 115), ("caudal_fin", 7.0, 180)])
    long_fins(idle, lambda phase: 2.0 * animkit.sine(phase, 1, 100))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-2 + 11 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 5 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.10 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 0.7 beats a second. The front stays stiff, the wave grows through the hind half with its long fins.
    swim = animkit.Clip(1.44, 24)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("middle", 3.2, 25), ("rear", 7.0, 70), ("tail", 9.5, 120), ("caudal_fin", 12.0, 180)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (14 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    long_fins(swim, lambda phase: 2.5 * animkit.sine(phase, 1, 160))
    clips["swim"] = swim

    # Fleeing: three wide beats a second with the whole hind part, the paired fins on the body.
    dart = animkit.Clip(0.34, 14)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("middle", 9.0, 25), ("rear", 14.5, 72), ("tail", 17.0, 122), ("caudal_fin", 18.0, 180)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (18, sign * 30, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 16, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two slow, heavy beats in which head and tail lift and slap back, then a
    # pause with a twitch.
    flop = animkit.Clip(2.6, 52)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.95 + 0.20 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("middle", -8), ("rear", -12), ("tail", -14), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 + 9 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (18, -30, -4))  # it lies under the fish
    flop.hold("pelvic_left", "rotation", (20, -16, 0))
    clips["flop"] = flop

    # Sucking in prey or air, played on top of the others: only the jaw moves.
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(4, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
