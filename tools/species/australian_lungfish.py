"""Australian lungfish (Neoceratodus forsteri): model, texture and animations.

    python tools/species/australian_lungfish.py            writes the three asset files
    python tools/species/australian_lungfish.py --layout   writes a texture that shows the layout instead

An adult of 110 cm total length at real size: 16 units to the block, so 17.6 units from the tip of the snout
to the tip of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin. The paddles reach below the belly, so their tips stand at 0 and the belly lies at 0.7. Proportions are
measured from living fish and a fish on a measuring board, all from the side: head 20 % of the total length,
greatest depth 17.5 %, pelvic paddles at 62 %, the one long fin from 50 % of the back round the tail to 66 % of
the belly.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "australian_lungfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 28        # texels per unit: a texel is about 2.2 mm of fish, one scale about 15 x 13 texels
EYE_DENSITY = 48
LENGTH = 17.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.40, 3.40, 0.760, 1.250),
    (4.60, 3.62, 0.705, 1.270),
    (5.90, 3.74, 0.700, 1.280),
    (7.30, 3.78, 0.700, 1.250),
    (8.80, 3.72, 0.730, 1.150),
    (10.6, 3.55, 0.880, 0.950),
    (12.4, 3.24, 1.220, 0.680),
    (13.7, 2.95, 1.520, 0.460),
    (15.0, 2.64, 1.800, 0.270),
    (16.0, 2.40, 2.000, 0.130),
    (16.75, 2.27, 2.130, 0.050),
    (17.8, 2.20, 2.200, 0.0),
])
JOINTS = (5.9, 8.8, 12.4, 15.0)     # body | middle | rear | tail | caudal fin
END = 16.75                         # the flesh of the tail ends here; around it is only fin
# Cross-sections of the trunk: for the eight points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. A barrel in front; the tail is a lens
# whose edges run out into the fin, for the foot of that fin is flesh.
BODY_SHAPE = [(0.33, 0.022), (0.63, 0.085), (0.84, 0.185), (0.965, 0.325), (1.00, 0.49), (0.955, 0.665), (0.78, 0.835), (0.45, 0.960)]
TAIL_SHAPE = [(0.24, 0.060), (0.48, 0.150), (0.72, 0.260), (0.91, 0.385), (1.00, 0.50), (0.91, 0.625), (0.68, 0.760), (0.36, 0.895)]
POINTS = 10     # of a half ring
BROW = 3        # index of the point that rounds the edge of the roof of the head
WIDEST = 5      # index of the widest point: the texture is anchored there
LIP = 6         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw: a broad,
# flat wedge that overhangs the small mouth. `rings` adds one more point before the fourth.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 1.950), (0.015, 0.190, 1.942), (0.060, 0.350, 1.920), (0.120, 0.450, 1.870), (0.160, 0.480, 1.790), (0.180, 0.450, 1.720),
     (0.150, 0.300, 1.715), (0.110, 0.150, 1.715), (0.090, 0.000, 1.715)],
    [(0.270, 0.000, 2.225), (0.275, 0.270, 2.210), (0.315, 0.510, 2.150), (0.400, 0.670, 2.000), (0.460, 0.735, 1.790), (0.480, 0.705, 1.630),
     (0.470, 0.460, 1.625), (0.450, 0.230, 1.625), (0.440, 0.000, 1.625)],
    [(0.650, 0.000, 2.450), (0.655, 0.320, 2.430), (0.690, 0.610, 2.340), (0.750, 0.775, 2.050), (0.775, 0.850, 1.660), (0.780, 0.830, 1.500),
     (0.780, 0.550, 1.495), (0.780, 0.270, 1.495), (0.780, 0.000, 1.495)],
    # corner of the mouth, in front of the eye: the last points are the lower jaw
    [(1.020, 0.000, 2.610), (1.020, 0.355, 2.585), (1.020, 0.685, 2.470), (1.020, 0.850, 2.130), (1.020, 0.950, 1.560), (1.020, 0.940, 1.370),
     (1.020, 0.800, 1.200), (1.020, 0.480, 1.110), (1.020, 0.000, 1.080)],
    # behind the eye
    [(1.650, 0.000, 2.850), (1.650, 0.420, 2.820), (1.650, 0.800, 2.690), (1.650, 0.975, 2.310), (1.650, 1.090, 1.620), (1.640, 1.070, 1.390),
     (1.620, 0.900, 1.140), (1.590, 0.530, 1.010), (1.570, 0.000, 0.975)],
    # the swollen cheek
    [(2.150, 0.000, 3.010), (2.150, 0.450, 2.980), (2.150, 0.870, 2.840), (2.140, 1.065, 2.450), (2.120, 1.205, 1.720), (2.080, 1.180, 1.420),
     (2.020, 0.975, 1.080), (1.960, 0.560, 0.910), (1.930, 0.000, 0.870)],
    # the furrow in front of the gill cover, then its rounded plate, then its hind edge
    [(2.480, 0.000, 3.125), (2.470, 0.470, 3.092), (2.450, 0.900, 2.940), (2.420, 1.085, 2.530), (2.380, 1.205, 1.760), (2.330, 1.185, 1.430),
     (2.250, 0.980, 1.040), (2.170, 0.560, 0.860), (2.130, 0.000, 0.830)],
    [(2.980, 0.000, 3.275), (2.980, 0.500, 3.240), (3.000, 0.970, 3.070), (3.030, 1.190, 2.630), (3.050, 1.345, 1.830), (2.990, 1.310, 1.430),
     (2.830, 1.070, 0.990), (2.640, 0.600, 0.810), (2.540, 0.000, 0.780)],
    [(3.400, 0.000, 3.390), (3.420, 0.520, 3.350), (3.500, 1.010, 3.170), (3.620, 1.225, 2.700), (3.700, 1.370, 1.880), (3.590, 1.330, 1.440),
     (3.300, 1.080, 0.970), (3.020, 0.610, 0.790), (2.900, 0.000, 0.760)],
]
STEP = (0.0, 0.02, 0.04, 0.05, 0.06, 0.09, 0.11, 0.08, 0.02, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def axis(d):
    return (top(d) + bot(d)) / 2


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.18, 0.48, 0.78, 1.02], [1.72, 1.63, 1.50, 1.37])


def section(ds, share):
    """Half ring of the trunk, `share` of the way from the round front to the lens of the tail. Each point may
    sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shape = [(0.0, 0.0), *((1 - share) * np.array(BODY_SHAPE) + share * np.array(TAIL_SHAPE)), (0.0, 1.0)]
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, shape)])


def rings():
    head = []
    for ring in HEAD:
        ring = np.array([(x, y, z(d)) for d, x, y in ring])
        (x0, y0, _), (x1, y1, _) = ring[BROW - 1], ring[BROW]
        head.append(np.insert(ring, BROW, (ring[BROW - 1] + ring[BROW]) / 2 + 0.16 * np.array([y0 - y1, x1 - x0, 0]), axis=0))
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.02)], axis=1)
    return [
        *head,
        shoulder,
        section([4.55, 4.56, 4.60, 4.65, 4.70, 4.72, 4.66, 4.50, 4.35, 4.28], 0.0),
        section(JOINTS[0], 0.0),
        section(7.30, 0.0),
        section(JOINTS[1], 0.10),
        section(10.6, 0.35),
        section(JOINTS[2], 0.70),
        section(13.7, 0.90),
        section(JOINTS[3], 1.0),
        section(16.0, 1.0),
        section(END, 1.0) * (0, 1, 1),
    ]


CORNER, GILL_RING, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 8, 11, 13, 15, 17
EYE = dict(d=1.330, y=1.830, radius=0.165)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "median": (3, 158), "pectoral": (270, 172), "pelvic": (270, 217), "jaw": (394, 172), "eye": (430, 172),
          "mouth": (460, 172), "gills": (472, 172), "lip": (484, 172)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# The outline of the one fin that runs from the middle of the back round the tail to the vent: (d, y).
MEDIAN_EDGE = [(8.80, 3.71), (9.40, 3.78), (10.2, 3.85), (11.2, 3.91), (12.2, 3.94), (13.2, 3.92), (14.1, 3.83), (14.9, 3.66), (15.6, 3.46), (16.2, 3.22), (16.75, 2.93),
               (17.20, 2.63), (17.50, 2.37), (17.60, 2.20), (17.50, 2.02), (17.20, 1.75), (16.75, 1.44), (16.2, 1.17), (15.6, 0.97), (14.9, 0.83), (14.1, 0.75), (13.3, 0.76),
               (12.6, 0.86), (12.0, 1.00), (11.55, 1.08)]
TIP = 13        # index of the tip of the tail on that outline


class Median:
    """The long fin as one flat picture in the plane (d, y), so that its pieces on several bones show one fin.

    It is cut into upright strips, exactly at the joints: the body bends about upright axes, and pieces that
    meet in such an axis keep touching. Above and below the flesh the strips start inside the body; behind the
    end of the flesh those from above and below meet on the axis."""

    def __init__(self, pad=0.05, embed=0.30):
        edge = np.array(MEDIAN_EDGE)
        self.edge = edge
        self.strips = []    # (first d, last d, four corners)
        corners = []
        for part, columns, sign, base in ((edge[:TIP + 1], [8.8, 9.9, 11.1, JOINTS[2], 13.7, JOINTS[3], 16.0, END, 17.2, 17.65], 1, top),
                                          (edge[:TIP - 1:-1], [11.5, JOINTS[2], 13.7, JOINTS[3], 16.0, END, 17.2, 17.65], -1, bot)):
            columns = np.array(columns)
            fine = np.linspace(columns[0], columns[-1], 400)
            reach = np.interp(fine, part[:, 0], part[:, 1]) * sign + pad
            outer = np.interp(columns, fine, reach)
            for _ in range(12):  # lift the straight edges until the rounded outline lies inside them
                over = reach - np.interp(fine, columns, outer)
                for i in range(len(columns) - 1):
                    more = over[(fine >= columns[i]) & (fine <= columns[i + 1])].max()
                    if more > 1e-6:
                        outer[i:i + 2] += 0.6 * more
            outer *= sign
            inner = np.array([float(axis(c)) if c >= END else sign * max(sign * float(base(c)) - embed, sign * float(axis(c))) for c in columns])
            for i in range(len(columns) - 1):
                quad = [(columns[i], inner[i]), (columns[i + 1], inner[i + 1]), (columns[i + 1], outer[i + 1]), (columns[i], outer[i])]
                self.strips.append((sign, quad))
                corners += quad
        self.low, self.high = np.min(corners, axis=0), np.max(corners, axis=0)

    def add_to(self, mesh, sign, first, last):
        px, py = LAYOUT["median"]
        for side, quad in self.strips:
            if side == sign and first <= quad[0][0] and quad[1][0] <= last:
                mesh.add([(0.0, y, z(d)) for d, y in quad], [(px + (d - self.low[0]) * DENSITY, py + (self.high[1] - y) * DENSITY) for d, y in quad],
                         outward=(-1, 0, 0), island="median", attrs=quad)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Paddle:
    """A fleshy fin: a stem with volume, a long flat rhombus in section, inside a leaf-shaped sheet. Both show the
    same picture, seen square on. p runs along the paddle, q across it with the leading edge at +q."""

    def __init__(self, lead, trail, stem, columns, origin, along, facing):
        self.lead, self.trail, self.stem, self.columns = np.array(lead), np.array(trail), stem, columns
        self.origin, self.along = np.array(origin), unit(along)
        # The game lights a sheet by one of its sides only. The blade therefore looks up and outwards at once, as
        # it does on a resting fish: from above and from the side the same, lit face is seen.
        self.across = unit(np.cross(self.along, facing))
        self.across *= np.sign(self.across[1])
        self.normal = np.cross(self.across, self.along)
        self.normal *= np.sign(self.normal[1])
        self.outline = [*lead, *trail[::-1]]
        pad = 0.05
        fine = np.linspace(columns[0], columns[-1], 300)
        self.sides = []
        for part, sign in ((self.lead, 1), (self.trail, -1)):
            reach = np.interp(fine, part[:, 0], part[:, 1]) * sign + pad
            outer = np.interp(columns, fine, reach)
            for _ in range(12):
                over = reach - np.interp(fine, columns, outer)
                for i in range(len(columns) - 1):
                    more = over[(fine >= columns[i]) & (fine <= columns[i + 1])].max()
                    if more > 1e-6:
                        outer[i:i + 2] += 0.6 * more
            self.sides.append(outer * sign)
        self.low = np.array([columns[0], self.sides[1].min()])
        self.high = np.array([columns[-1], self.sides[0].max()])

    def place(self, p, q, height=0.0):
        return self.origin + p * self.along + q * self.across + height * self.normal

    def pixel(self, p, q, corner):
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY

    def add_to(self, mesh, island, mirror, far=False):
        flip = np.array([-1 if mirror else 1, 1, 1])
        corner = LAYOUT[island]

        def add(corners, outward, own):
            mesh.add([self.place(*c) * flip for c in corners], [self.pixel(*c[:2], corner) for c in corners], outward=outward * flip, island=island,
                     attrs=[c[:2] for c in corners], mirrored=mirror or not own)
        if far:
            (p0, q0), (p1, q1) = self.low, self.high
            return add([(p0, q0), (p1, q0), (p1, q1), (p0, q1)], self.normal, False)
        lead, trail = self.sides
        for i in range(len(self.columns) - 1):
            a, b = self.columns[i], self.columns[i + 1]
            add([(a, trail[i]), (b, trail[i + 1]), (b, lead[i + 1]), (a, lead[i])], self.normal, True)
        for (a, qa, ha, ta), (b, qb, hb, tb) in zip(self.stem, self.stem[1:]):
            # All faces are lit as if they looked up: one dark stem on a light blade would look like a hole from below.
            for up in (1, -1):      # above and below the sheet: a face to the leading edge and one to the trailing
                for edge in (1, -1):
                    add([(a, qa, up * ta), (b, qb, up * tb), (b, qb + edge * hb, 0.0), (a, qa + edge * ha, 0.0)], self.normal, False)


def paddles():
    # `stem`: place along the paddle, its middle, half width and half thickness there.
    return {
        "pectoral": Paddle([(-0.80, 0.12), (-0.30, 0.31), (0.00, 0.36), (0.45, 0.39), (0.95, 0.48), (1.50, 0.59), (2.10, 0.57), (2.65, 0.41), (3.15, 0.16), (3.50, -0.10)],
                           [(-0.80, -0.12), (-0.30, -0.31), (0.00, -0.36), (0.35, -0.41), (0.85, -0.58), (1.40, -0.73), (2.00, -0.72), (2.60, -0.54), (3.12, -0.29), (3.50, -0.10)],
                           [(-0.80, 0.0, 0.11, 0.12), (0.40, 0.0, 0.33, 0.24), (1.45, -0.03, 0.34, 0.15), (2.75, -0.07, 0.10, 0.0)],
                           [-0.80, 0.35, 1.10, 2.10, 2.85, 3.55], (1.06, 1.27, z(3.98)), (0.47, -0.285, 0.80), (0.72, 0.68, 0.0)),
        "pelvic": Paddle([(-0.70, 0.09), (-0.25, 0.24), (0.00, 0.28), (0.40, 0.32), (0.85, 0.40), (1.25, 0.41), (1.65, 0.33), (2.05, 0.17), (2.45, -0.06)],
                         [(-0.70, -0.09), (-0.25, -0.24), (0.00, -0.28), (0.35, -0.34), (0.80, -0.47), (1.25, -0.50), (1.70, -0.40), (2.10, -0.24), (2.45, -0.06)],
                         [(-0.70, 0.0, 0.08, 0.08), (0.35, 0.0, 0.25, 0.18), (1.05, -0.02, 0.24, 0.11), (1.90, -0.04, 0.07, 0.0)],
                         [-0.70, 0.35, 1.05, 1.75, 2.50], (0.48, 1.22, z(10.95)), (0.42, -0.36, 0.83), (0.68, 0.72, 0.0)),
    }


# The lower jaw, ring by ring: d, how far its sides lie behind its middle, half width, height of the lip, height
# of the chin. It is shorter than the snout and closes against it from below.
JAW = [(0.270, 0.08, 0.400, 1.675, 1.590), (0.420, 0.07, 0.630, 1.620, 1.380), (0.760, 0.02, 0.800, 1.490, 1.210), (1.020, 0.00, 0.940, 1.370, 1.080), (1.330, 0.00, 0.860, 1.290, 1.070)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(axis(d)), z(d))
    model.bone("root", None, (0, 2.2, 0))
    body = model.bone("body", "root", (0, 2.2, z(4.6)))
    trunk = model.bone("middle", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "middle", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", (0, 1.36, z(1.10)))
    median = Median()
    for name, parent, sign, first, last in (("dorsal_fin_2", "rear", 1, JOINTS[1], JOINTS[2]), ("dorsal_fin_3", "tail", 1, JOINTS[2], JOINTS[3]),
                                            ("anal_fin", "rear", -1, JOINTS[1], JOINTS[2]), ("anal_fin_2", "tail", -1, JOINTS[2], JOINTS[3])):
        pivot = float((top if sign > 0 else bot)(JOINTS[2]))
        median.add_to(model.bone(name, parent, (0, pivot, z(first if first == JOINTS[2] or sign > 0 else 11.5))), sign, first, last)
    for sign in (1, -1):
        median.add_to(caudal, sign, JOINTS[3], LENGTH + 1)
    limbs = paddles()
    for name, parent in (("pectoral", "body"), ("pelvic", "rear")):
        for side in ("left", "right"):
            mirror = side == "left"
            bone = f"{name}_{side}"
            limbs[name].add_to(model.bone(bone, parent, limbs[name].origin * (-1 if mirror else 1, 1, 1)), name, mirror)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def centre_of(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MIDDLE else trunk if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        # The place across the unrolled skin is a further value for the painter: the rows of scales follow it.
        # The point round the ring is counted as in HEAD, where the brow is missing.
        attrs = [(*a[:3], float(np.interp(a[3], range(POINTS), [0, 1, 2, 2.5, 3, 4, 5, 6, 7, 8])), *a[4:], uv[1] / DENSITY) for a, uv in zip(attrs, flat)]
        if i < CORNER and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, centre_of(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 8, 9), (1, 2, 7, 8), (2, 3, 4, 7), (4, 5, 6, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_MIDDLE, trunk), (FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.12 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan. Its last ring
    # lies inside the throat, so that no gap opens under the cheek.
    def jaw_ring(d, sweep, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.03, z(d)), (w, lip, z(d + sweep)), (0.93 * w, chin + 0.50 * depth, z(d + sweep)), (0.58 * w, chin + 0.10 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin_rings = [jaw_ring(*ring) for ring in JAW]
    chin_rings[3][1:] = [(*point[:2], z(JAW[3][0])) for point in loft.rings[CORNER][LIP:]]  # closes against the cheek without a gap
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
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0][1][0] + 3, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low dome on the side of the head, looking where that face looks.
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.02) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.055) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("median",), without=("jaw",), tolerance=0.0072)
    for name in limbs:      # from afar a paddle is a single sheet
        for side in ("left", "right"):
            model.far[f"{name}_{side}"] = Mesh()
            limbs[name].add_to(model.far[f"{name}_{side}"], name, side == "left", far=True)
    return model, (loft, median, limbs)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back to the middle of the belly.
GROUND = ([0.00, 0.12, 0.28, 0.45, 0.60, 0.72, 0.81, 0.90, 1.00],
          [(84, 79, 58), (92, 87, 62), (105, 98, 69), (118, 108, 75), (133, 118, 80), (156, 132, 87), (194, 156, 103), (222, 178, 124), (228, 186, 136)])
FIN = [(124, 113, 79), (112, 100, 71), (96, 84, 61)]   # from the foot of the fin to its margin
DARK = (48, 43, 33)
BLOTCH = (54, 49, 38)

# Length and height of a scale along the fish, and the height on which row 0 lies.
SCALES = Profile(("length", "height", "line"), [(3.0, 0.46, 0.42, 1.95), (5.0, 0.54, 0.47, 2.20), (9.5, 0.54, 0.47, 2.25), (12.4, 0.43, 0.38, 2.24), (15.0, 0.29, 0.26, 2.21), (17.7, 0.19, 0.18, 2.20)])
FINE = np.linspace(0, LENGTH + 1, 3721)
COUNTED = np.concatenate([[0.0], np.cumsum(0.005 / SCALES("length", FINE)[:-1])])  # scales from the snout to each place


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
        reach = 0.52 - 0.52 * np.abs(off) ** 1.8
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


# Dark blotches, a few of them on the hind half: d, place across the skin counted from the widest line, half length, half height.
SPOTS = [(8.60, -0.95, 0.34, 0.26), (9.15, -0.66, 0.20, 0.17), (10.75, 0.40, 0.46, 0.25), (12.85, -0.36, 0.26, 0.20), (13.20, -0.62, 0.17, 0.13), (14.75, 0.50, 0.24, 0.15)]


def paint_scaled(d, t, across):
    """Skin with its scales. Each has a tone of its own, lies in the shade of the one before it and has a slightly paler edge."""
    edge, front, off, column, row = scales(d, across)
    chance, other = cell_random(column, row, 5), cell_random(column, row, 6)
    # Belly and flank meet scale by scale, not along a line.
    place = t + (0.07 * (chance - 0.5) + 0.05 * (0.5 - edge)) * step(0.55, 0.70, t)
    colour = ramp(np.clip(place, 0, 1), *GROUND)
    # Towards the tail the belly turns as brown as the flank.
    colour = mix(colour, ramp(np.clip(0.75 * t, 0, 1), *GROUND), step(9.8, 12.4, d))
    cloud = noise(d * 0.55, across * 0.8, 3)
    colour = colour * (1 + 0.16 * (cloud - 0.5))[..., None]
    fade = np.interp(d, [12.4, 15.0, 17.0], [1.0, 0.70, 0.30])   # small scales on the tail: less contrast between single texels
    below = np.interp(t, [0.70, 0.92], [1.0, 0.45])
    strength = fade * below
    colour = colour * (1 + strength * (0.20 * (chance - 0.5) - 0.17 * step(0.42, 0.06, front) + 0.09 * step(0.62, 0.36, edge) * step(0.10, 0.30, edge)))[..., None]
    colour = mix(colour, (164, 146, 98), 0.30 * strength * step(0.55, 0.95, other) * step(0.65, 0.35, edge) * step(0.12, 0.30, t))
    colour = mix(colour, (168, 152, 108), 0.34 * strength * step(0.20, 0.09, edge))
    colour = mix(colour, DARK, 0.42 * strength * step(0.13, 0.04, front))
    middle = across + SCALES("line", d)
    for at, down, long, high in SPOTS:
        reach = np.hypot((d - at) / long, (middle - down) / high) + 1.10 * (noise(d * 3.6, across * 3.6, 9) - 0.5)
        colour = mix(colour, BLOTCH, 0.62 * step(1.15, 0.75, reach))
    # lateral line
    colour = mix(colour, DARK, 0.28 * fade * (row == 0) * step(0.16, 0.08, np.abs(off)) * step(0.15, 0.25, edge) * step(0.75, 0.65, edge))
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t, across = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    colour = paint_scaled(d, t, across)
    # Form, painted softly and the same on both sides. It eases the steps between the facets and brightens the
    # lower flank, which the game leaves in the dark.
    form = np.interp(k, [0.0, 1.0, 1.97, 2.03, 2.47, 2.53, 2.97, 3.03, 4.0, 5.0, 6.0, 7.0, 8.0], [0.90, 0.94, 0.96, 1.01, 1.04, 1.15, 1.18, 1.28, 1.34, 1.38, 1.28, 1.10, 1.0])
    colour *= form[..., None]
    # Shadow under the edge of the gill cover, and pale skin without scales round the stem of the paddle.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (208, 170, 116), 0.75 * step(1.0, 0.55, np.hypot((d - 3.85) / 0.52, (y - 1.27) / 0.44)) * (x > 0.6))
    colour *= (1 - 0.46 * step(0.36, 0.02, behind) * step(0.2, 1.6, k) * step(7.8, 6.4, k))[..., None]
    pelvic = np.hypot((d - 11.0) / 0.50, (y - 1.22) / 0.34)
    colour = mix(colour, (176, 142, 94), 0.55 * step(1.0, 0.55, pelvic) * (y < 1.7))
    # The vent, a small dark slit behind the pelvic paddles.
    colour = mix(colour, (120, 84, 62), 0.7 * step(1.0, 0.7, np.hypot((d - 11.35) / 0.18, x / 0.06)) * (k > 7))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


PALE = (222, 184, 130)
CREASE = (52, 47, 35)


def pale_edge(d):
    """Height at which the dark side of the head gives way to the pale throat."""
    return np.interp(d, [0.0, 1.02, 1.40, 2.20, 3.00, 3.60], [1.30, 1.37, 1.33, 1.22, 1.22, 1.34])


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the head."""
    return step(half + soft, half - 0.01, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, t):
    """Smooth, leathery skin: no scales, no plates, a rounded gill cover, a throat as pale as the belly."""
    height = (y - pale_edge(d)) / 1.7
    head = ramp(np.clip(height, 0, 1), [0.0, 0.2, 0.5, 0.8, 1.0], [(120, 107, 74), (113, 103, 72), (104, 97, 69), (93, 88, 63), (87, 82, 60)])
    head = mix(head, (72, 68, 52), 0.40 * step(0.75, 0.10, d))      # dusky snout
    # Clouds, and a fine leathery grain that is coarse enough not to flicker.
    warp = noise(d * 1.6, k * 0.9, 21)
    head *= (1 + 0.20 * (noise(d * 1.5 + warp, k * 1.1, 13) - 0.5) + 0.10 * (noise(d * 7.0, x * 6.0 + y * 5.0, 14) - 0.5))[..., None]
    pores = (cell_random(np.floor(d * 14), np.floor(x * 14 + 40), 17) > 0.93) & (k < 2.9) & (d > 0.3) & (d < 2.6)
    head = mix(head, (142, 132, 100), 0.26 * pores)

    # The muscle of the cheek and the gill cover are each a little domed, with a furrow between them.
    side = (k > 2.4) & (y > pale_edge(d))
    cover = np.hypot((d - 2.98) / 0.64, (y - 1.98) / 0.72)
    head *= (1 + 0.13 * step(0.95, 0.15, cover) * side)[..., None]
    furrow = line(d, y, [(2.62, 2.74), (2.40, 2.45), (2.31, 2.00), (2.35, 1.60), (2.55, 1.30)], 0.035, 0.05)
    head = mix(head, CREASE, 0.36 * furrow * side)
    head = mix(head, (152, 137, 96), 0.22 * side * line(d, y, [(2.70, 2.66), (2.51, 2.42), (2.42, 2.00), (2.46, 1.64), (2.62, 1.38)], 0.03, 0.05))
    head *= (1 + 0.10 * step(1.0, 0.2, np.hypot((d - 1.95) / 0.42, (y - 1.85) / 0.55)) * side)[..., None]
    # Edge of the gill cover: a dark seam and a paler rim of skin.
    head = mix(head, (150, 132, 92), 0.50 * step(GILL_RING - 0.26, GILL_RING - 0.14, ring) * step(1.8, 2.8, k))
    head = mix(head, CREASE, 0.22 * step(0.12, 0.04, np.abs(ring - (GILL_RING - 0.32))) * step(1.8, 2.8, k))

    # The throat. Its border is ragged, as on a map.
    ragged = pale_edge(d) + 0.17 * (noise(d * 3.2, 0.3 + 0 * d, 31) - 0.5) + 0.12 * (noise(d * 7.0, y * 4.0, 32) - 0.5)
    throat = mix(np.broadcast_to(np.array(PALE, float), head.shape), (232, 198, 152), step(0.80, 1.0, t))
    throat = throat * (1 + 0.10 * (noise(d * 1.6, x * 2.0, 33) - 0.5))[..., None]
    head = mix(head, throat, step(0.03, -0.05, y - ragged) * (ring >= CORNER - 0.02))
    for fold in ([(2.35, 0.95), (2.75, 0.98), (3.15, 1.10)], [(2.10, 1.12), (2.60, 1.14), (3.20, 1.26)]):
        head = mix(head, (168, 124, 84), 0.35 * line(d, y, fold, 0.02) * (k > 5) * (k < 7.4))

    # Lips: a pale line along the mouth and round its corner.
    lip = mouth(d)
    head = mix(head, (186, 156, 108), 0.75 * (d < 1.05) * (k > 3.4) * step(0.085, 0.045, y - lip))
    head = mix(head, CREASE, 0.60 * line(d, y, [(0.92, 1.44), (1.06, 1.36), (1.22, 1.32)], 0.025))
    # The eye lies in a shallow socket with a pale fold round it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    near = (k > 2.4) & (k < 4.2)
    head = mix(head, (140, 127, 90), 0.35 * near * step(2.10, 1.50, socket))
    head = mix(head, (66, 59, 43), 0.55 * near * step(1.45, 1.15, socket))
    form = np.interp(k, [0.0, 1.0, 1.94, 2.06, 2.38, 2.62, 2.97, 3.03, 4.0, 5.0, 6.0, 8.0], [0.90, 0.92, 0.91, 0.96, 0.96, 1.30, 1.31, 1.33, 1.36, 1.34, 1.20, 1.0])
    return head * form[..., None]


def paint_jaw(attrs):
    """Pale as the throat, with a dusky tip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(206, 172, 122), (214, 178, 126), (220, 184, 132), (228, 194, 146), (232, 198, 152)])
    colour = mix(colour, (98, 84, 61), 0.90 * step(0.72, 0.38, d) * step(3.9, 2.7, k))
    colour = mix(colour, (128, 110, 78), 0.35 * step(0.55, 0.75, noise(d * 4.0, k * 1.8, 6)) * step(3.0, 1.6, k))
    colour = mix(colour, (96, 78, 56), 0.70 * (k < 1.14))
    return colour * np.interp(k, [1.0, 2.0, 3.0, 4.0], [1.14, 1.16, 1.08, 1.0])[..., None]


def paint_eye(attrs):
    """Small and dark: a large pupil in a narrow ring of dull gold; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(150, 134, 92), (136, 120, 80), (108, 96, 66)])
    colour = np.where((radius < 0.62)[..., None], (14, 15, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.26)) < 0.13)[..., None], (214, 218, 212), colour)
    return colour, radius <= 1.0


def within(p, q, outline):
    """Whether points lie inside a polygon."""
    outline = np.asarray(outline, float)
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_median(d, y, loft, median):
    """The fin that runs round the tail: scaled flesh at its foot, thin and rayed only along the margin."""
    ds = np.array([ring[0, 2] for ring in loft.rings[GILL_RING + 2:]]) + LENGTH / 2
    flat = loft.flat[GILL_RING + 2:]
    upper = y > axis(d)
    base = np.where(upper, top(d), bot(d))
    height = np.maximum(np.where(upper, y - base, base - y), 0)
    # the rows of scales go on from the body
    across = np.where(upper, np.interp(d, ds, [f[0, 1] / DENSITY for f in flat]) - height, np.interp(d, ds, [f[-1, 1] / DENSITY for f in flat]) + height)
    margin, _ = paintkit.polyline_distance(d, y, median.edge)
    share = height / np.maximum(height + margin, 1e-6)      # 0 at the foot, 1 at the margin
    foot = paint_scaled(d, np.where(upper, 0.30, 0.55), across)
    thin = ramp(share, [0.35, 0.7, 1.0], FIN)
    # Fine rays, which lean back along the body and fan out round the tip of the tail.
    count = np.where(d < 15.8, (d - 0.75 * height) * 5.0, np.arctan2(y - 2.2, d - 15.0) * 14.0)
    ray = np.abs((count % 1) - 0.5) * 2
    thin = mix(thin, (142, 127, 89), 0.40 * step(0.45, 0.85, ray))
    thin *= (1 + 0.14 * (noise(d * 1.2, y * 1.2, 41) - 0.5))[..., None]
    colour = mix(foot, thin, step(0.40, 0.72, share + 0.12 * (noise(d * 2.0, y * 2.0, 42) - 0.5)))
    colour = mix(colour, (70, 61, 46), 0.45 * step(0.14, 0.03, margin))
    colour *= 1.18
    return colour, within(d, y, [*median.edge, (11.4, 2.2), (8.7, 2.2)])


def paint_paddle(p, q, paddle, seed):
    """Scales on the stem, which run out into fine rays towards the margin all round."""
    lead, trail = np.interp(p, *paddle.lead.T), np.interp(p, *paddle.trail.T)
    tip = paddle.lead[-1]
    stem = np.array(paddle.stem)
    middle, half = np.interp(p, stem[:, 0], stem[:, 1]), np.interp(p, [*stem[:, 0], tip[0]], [*stem[:, 2], 0.03])
    out = np.abs(q - middle) / np.where(q > middle, lead - middle, middle - trail).clip(0.05)
    fleshy = step(1.35, 0.85, np.abs(q - middle) / (half * 1.15 + 0.02)) * step(0.88, 0.70, p / tip[0])
    colour = ramp(np.clip(p / tip[0], 0, 1), [0.0, 0.15, 0.5, 1.0], [(140, 119, 83), (112, 101, 70), (102, 93, 65), (82, 73, 53)])
    # rays leave the stem at a sharp angle and run to the margin
    ray = np.abs(((p - 1.5 * np.abs(q - middle)) * 6.5 % 1) - 0.5) * 2
    thin = mix(colour * 0.93, (160, 142, 99), 0.42 * step(0.45, 0.85, ray) * step(0.25, 0.45, out))
    # small scales in offset rows
    row = np.floor((q - middle) / 0.17)
    cell = p / 0.21 + 0.5 * (row % 2)
    near = np.hypot(cell % 1 - 0.35, ((q - middle) / 0.17 % 1) - 0.5)
    scaled = colour * (1.06 + 0.07 * (cell_random(np.floor(cell), row, seed) - 0.5) - 0.12 * step(0.25, 0.70, near))[..., None]
    colour = mix(thin, scaled, fleshy)
    colour *= (1 + 0.16 * (noise(p * 1.7, q * 2.2, seed) - 0.5))[..., None]
    colour = mix(colour, (88, 77, 56), 0.42 * step(0.84, 1.0, out) * step(0.1, 0.4, p))
    return colour, within(p, q, paddle.outline)


def paint(model, parts):
    loft, median, limbs = parts
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (190, 138, 112)), ("gills", (70, 50, 38)), ("lip", (112, 94, 68))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    painters = {"median": lambda p, q: paint_median(p, q, loft, median), "pectoral": lambda p, q: paint_paddle(p, q, limbs["pectoral"], 61),
                "pelvic": lambda p, q: paint_paddle(p, q, limbs["pelvic"], 71)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. A slow, heavy animal; its paddles step like legs, each front one together with the opposite hind one.

GAIT = (("pectoral_right", 1, 0), ("pelvic_left", -1, 20), ("pectoral_left", -1, 180), ("pelvic_right", 1, 200))


def animations():
    clips = {}

    # Resting: almost motionless, only the paddles step on the spot.
    idle = animkit.Clip(6.0, 60)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("middle", 0.6, 20), ("rear", 1.2, 60), ("tail", 2.0, 110), ("caudal_fin", 3.0, 165)])
    for bone, sign, lag in GAIT:
        reach = 15 if "pectoral" in bone else 11
        idle.rotate(bone, lambda phase, s=sign, l=lag, r=reach: (3 * animkit.sine(phase, 1, l + 60), s * (-2 + r * animkit.sine(phase, 1, l)), s * (4 + 5 * animkit.sine(phase, 1, l + 90))))
    idle.rotate("jaw", lambda phase: (1.5 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 + 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: a beat takes two seconds. The front stays stiff, the wave grows through the hind half.
    swim = animkit.Clip(2.0, 28)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("middle", 3.6, 25), ("rear", 7.5, 70), ("tail", 10.5, 125), ("caudal_fin", 12.5, 185)])
    for bone, sign, lag in GAIT:
        swim.rotate(bone, lambda phase, s=sign, l=lag: (4, s * (10 + 5 * animkit.sine(phase, 1, l)), s * (6 + 3 * animkit.sine(phase, 1, l + 90))))
    clips["swim"] = swim

    # Fleeing: like an eel, with the hind two thirds in strong waves and the paddles on the body.
    dart = animkit.Clip(0.44, 16)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("middle", 12.0, 30), ("rear", 17.0, 82), ("tail", 19.0, 140), ("caudal_fin", 19.0, 200)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (12, sign * 24, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 20, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two slow, heavy beats in which head and tail lift and slap back, then a
    # pause with a twitch.
    flop = animkit.Clip(2.6, 52)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.80 + 0.18 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("middle", -10), ("rear", -13), ("tail", -14), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 10 + 10 * max(0.0, curl(phase)), 0))
    flop.rotate("pelvic_right", lambda phase: (0, 8 + 8 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (12, -24, -4))  # these lie under the fish
    flop.hold("pelvic_left", "rotation", (14, -20, 0))
    clips["flop"] = flop

    # Gulping air or sucking in food, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
    fish, painted = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, painted)))
