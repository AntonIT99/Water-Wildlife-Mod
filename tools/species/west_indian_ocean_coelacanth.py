"""West Indian Ocean coelacanth (Latimeria chalumnae): model, texture and animations.

    python tools/species/west_indian_ocean_coelacanth.py            writes the three asset files
    python tools/species/west_indian_ocean_coelacanth.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the tip of the snout to the tip
of the small middle lobe of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin. The paired fins and the anal fin reach below the belly, so their tips stand near 0 and the belly lies at 0.85.
Outline and fins are measured from preserved fish photographed square from the side: head with its gill flap 28 % of the
total length, greatest depth 24 %, first dorsal at 36 %, second at 58 %, anal fin at 62 %. Colour and the carriage of the
fins come from living fish photographed in their caves.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "west_indian_ocean_coelacanth"
WIDTH, HEIGHT = 512, 512
DENSITY = 20        # texels per unit: a texel is about 3 mm of fish, one scale about 10 x 9 texels
EYE_DENSITY = 34
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back drops behind the stalk of
# the second dorsal; from 18.6 on this is only the flesh of the tail, which runs out to a point between the fringes.
OUTLINE = Profile(("top", "bot", "w"), [
    (5.60, 6.42, 1.360, 1.900),
    (7.20, 6.66, 1.080, 1.930),
    (8.75, 6.76, 0.870, 1.920),
    (10.6, 6.60, 0.850, 1.800),
    (12.2, 6.48, 1.060, 1.620),
    (13.8, 6.42, 1.400, 1.360),
    (15.2, 5.98, 1.780, 1.130),
    (16.4, 6.00, 2.020, 0.940),
    (17.6, 6.12, 2.080, 0.760),
    (18.6, 6.16, 2.160, 0.600),
    (20.3, 5.60, 2.800, 0.360),
    (21.7, 4.95, 3.480, 0.180),
    (22.9, 4.42, 4.060, 0.0),
    (24.1, 4.25, 4.25, 0.0),
])
JOINTS = (12.2, 16.4, 18.6)     # body | rear | tail | caudal fin
END = 22.9                      # the flesh of the tail ends here, in the foot of the middle lobe
# Cross-sections of the trunk: for the eight points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. A deep oval in front, a lens in the tail.
BODY_SHAPE = [(0.36, 0.020), (0.67, 0.085), (0.87, 0.190), (0.98, 0.330), (1.00, 0.49), (0.95, 0.670), (0.76, 0.845), (0.43, 0.962)]
TAIL_SHAPE = [(0.25, 0.055), (0.50, 0.145), (0.74, 0.255), (0.92, 0.380), (1.00, 0.50), (0.92, 0.620), (0.72, 0.755), (0.40, 0.900)]
POINTS = 10     # of a half ring
BROW = 3        # index of the point that rounds the edge of the roof of the head
WIDEST = 5      # index of the widest point: the texture is anchored there
LIP = 6         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw. `rings` adds one
# more point before the fourth.
HEAD = [
    # the blunt snout
    [(0.000, 0.000, 4.470), (0.030, 0.330, 4.455), (0.110, 0.620, 4.360), (0.170, 0.740, 4.190), (0.220, 0.760, 3.920), (0.250, 0.720, 3.700),
     (0.220, 0.480, 3.690), (0.180, 0.240, 3.690), (0.160, 0.000, 3.690)],
    [(0.520, 0.000, 4.990), (0.530, 0.460, 4.950), (0.590, 0.850, 4.790), (0.660, 1.050, 4.500), (0.720, 1.120, 3.950), (0.740, 1.080, 3.520),
     (0.720, 0.720, 3.510), (0.700, 0.360, 3.510), (0.680, 0.000, 3.510)],
    [(1.200, 0.000, 5.370), (1.200, 0.550, 5.315), (1.220, 0.980, 5.090), (1.240, 1.230, 4.800), (1.260, 1.400, 3.950), (1.260, 1.350, 3.330),
     (1.260, 0.900, 3.320), (1.260, 0.450, 3.320), (1.260, 0.000, 3.320)],
    # corner of the mouth, below the hind edge of the eye: the last points are the lower jaw
    [(2.080, 0.000, 5.680), (2.080, 0.600, 5.630), (2.080, 1.080, 5.440), (2.080, 1.370, 5.080), (2.080, 1.600, 3.950), (2.080, 1.560, 3.060),
     (2.080, 1.310, 2.610), (2.080, 0.740, 2.360), (2.080, 0.000, 2.300)],
    # the cheek
    [(2.850, 0.000, 5.860), (2.850, 0.650, 5.810), (2.850, 1.170, 5.610), (2.850, 1.480, 5.160), (2.850, 1.760, 4.000), (2.820, 1.710, 2.900),
     (2.760, 1.420, 2.290), (2.680, 0.800, 2.010), (2.640, 0.000, 1.950)],
    # the furrow between cheek and gill cover, then the domed plate, then the edge of its soft flap
    [(3.420, 0.000, 5.970), (3.420, 0.690, 5.915), (3.430, 1.230, 5.700), (3.460, 1.510, 5.200), (3.400, 1.730, 4.000), (3.400, 1.690, 2.820),
     (3.460, 1.430, 2.110), (3.400, 0.810, 1.800), (3.360, 0.000, 1.730)],
    [(4.600, 0.000, 6.220), (4.600, 0.730, 6.155), (4.620, 1.330, 5.900), (4.680, 1.720, 5.270), (4.700, 1.970, 4.000), (4.700, 1.910, 2.740),
     (4.650, 1.570, 1.920), (4.560, 0.880, 1.510), (4.500, 0.000, 1.440)],
    [(5.500, 0.000, 6.400), (5.520, 0.760, 6.330), (5.700, 1.400, 6.030), (6.300, 1.780, 5.320), (6.700, 2.010, 4.000), (6.480, 1.940, 2.720),
     (6.050, 1.580, 1.820), (5.600, 0.880, 1.420), (5.350, 0.000, 1.360)],
]
STEP = (0.0, 0.02, 0.05, 0.07, 0.10, 0.13, 0.14, 0.10, 0.03, 0.0)  # how far the gill cover stands out from the shoulder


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
    return np.interp(d, [0.25, 0.74, 1.26, 2.08], [3.70, 3.52, 3.33, 3.06])


def section(ds, share):
    """Half ring of the trunk, `share` of the way from the oval front to the lens of the tail. Each point may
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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.03)], axis=1)
    return [
        *head,
        shoulder,
        section([8.10, 8.10, 8.15, 8.20, 8.30, 8.35, 8.30, 8.15, 8.00, 7.95], 0.0),
        section(10.3, 0.0),
        section(JOINTS[0], 0.05),
        section(13.8, 0.20),
        section(15.2, 0.35),
        section(JOINTS[1], 0.55),
        section(JOINTS[2], 0.90),
        section(20.3, 1.0),
        section(21.7, 1.0),
        section(END, 1.0) * (0, 1, 1),
    ]


CORNER, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 7, 11, 14, 15
EYE = dict(d=1.600, y=4.420, radius=0.375)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (4, 4), "caudal": (4, 205), "pectoral": (150, 205), "pelvic": (290, 205), "dorsal_1": (400, 205), "dorsal_2": (150, 290), "anal": (290, 290),
          "jaw": (400, 290), "eye": (4, 340), "mouth": (50, 340), "gills": (60, 340), "lip": (70, 340)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# The outline of the tail: an upper fringe, the small middle lobe that sticks out behind, a lower fringe: (d, y).
CAUDAL_EDGE = [(18.55, 6.14), (19.00, 6.56), (19.60, 6.80), (20.30, 6.84), (21.05, 6.62), (21.75, 6.20), (22.30, 5.72), (22.66, 5.30), (22.70, 5.06), (22.60, 4.88),
               (22.95, 4.93), (23.35, 5.00), (23.72, 4.88), (23.93, 4.58), (24.00, 4.25), (23.94, 3.92), (23.74, 3.62), (23.38, 3.50), (22.95, 3.56), (22.60, 3.62),
               (22.70, 3.44), (22.64, 3.18), (22.25, 2.72), (21.65, 2.20), (20.95, 1.76), (20.20, 1.52), (19.50, 1.54), (18.95, 1.78), (18.55, 2.18)]
# The sheet the outline is cut out of: d of its upright edges, height of their upper and lower ends.
CAUDAL_SHEET = [(18.50, 6.30, 2.05), (19.50, 7.00, 1.36), (20.50, 7.10, 1.25), (22.65, 5.76, 2.92), (24.05, 4.78, 3.72)]


class Caudal:
    """The fringes of the tail and its middle lobe: one sheet in the plane of symmetry, the flesh of the tail around it."""

    def __init__(self):
        self.edge, self.sheet = np.array(CAUDAL_EDGE), np.array(CAUDAL_SHEET)
        self.low, self.high = np.array([self.sheet[0, 0], self.sheet[:, 2].min()]), np.array([self.sheet[-1, 0], self.sheet[:, 1].max()])

    def add_to(self, mesh):
        px, py = LAYOUT["caudal"]
        for (a, over_a, under_a), (b, over_b, under_b) in zip(self.sheet, self.sheet[1:]):
            quad = [(a, under_a), (b, under_b), (b, over_b), (a, over_a)]
            mesh.add([(0.0, y, z(d)) for d, y in quad], [(px + (d - self.low[0]) * DENSITY, py + (self.high[1] - y) * DENSITY) for d, y in quad],
                     outward=(-1, 0, 0), island="caudal", attrs=quad)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Limb:
    """A lobed fin: a fleshy, scaled stalk with volume inside a sheet of rays. Both show the same picture, seen square
    on. p runs along the fin, q across it with the leading edge at +q. `lead` is the side of the leading edge."""

    def __init__(self, front, hind, stem, columns, origin, along, lead):
        self.front, self.hind, self.stem, self.columns = np.array(front), np.array(hind), stem, columns
        self.origin, self.along = np.array(origin, float), unit(along)
        self.across = unit(np.array(lead, float) - np.dot(lead, self.along) * self.along)
        self.normal = np.cross(self.across, self.along)
        self.upright = abs(self.normal[1]) < 1e-6
        # The game lights a sheet by one of its sides only: let a blade that lies aslant look up.
        self.normal *= 1 if self.upright else np.sign(self.normal[1])
        self.outline = [*front, *hind[-2::-1]]     # both sides end in the same tip
        pad = 0.06
        fine = np.linspace(columns[0], columns[-1], 300)
        self.sides = []
        for part, sign in ((self.front, 1), (self.hind, -1)):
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

    def add_to(self, mesh, island, mirror=False, far=False):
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
            for up in (1, -1):      # on both sides of the sheet: a face to the leading edge and one to the trailing
                for edge in (1, -1):
                    # A stalk that lies aslant is lit as if all of it looked up: dark on a light blade it would look like a hole from below.
                    outward = self.normal * up + 0.4 * edge * self.across if self.upright else self.normal
                    add([(a, qa, up * ta), (b, qb, up * tb), (b, qb + edge * hb, 0.0), (a, qa + edge * ha, 0.0)], outward, False)


def limbs():
    # `stem`: place along the fin, its middle, half width and half thickness there. The rays fringe the tip and the hind edge.
    return {
        "pectoral": Limb([(-0.90, 0.30), (0.00, 0.60), (0.80, 0.62), (1.80, 0.60), (2.80, 0.66), (3.60, 0.72), (4.30, 0.66), (4.90, 0.42), (5.25, 0.10), (5.35, -0.20)],
                         [(-0.90, -0.30), (0.00, -0.55), (0.70, -0.62), (1.20, -0.86), (2.00, -1.12), (2.90, -1.26), (3.80, -1.24), (4.60, -1.02), (5.15, -0.62), (5.35, -0.20)],
                         [(-0.90, 0.0, 0.36, 0.30), (0.60, 0.02, 0.60, 0.33), (2.30, 0.03, 0.60, 0.20), (3.90, -0.04, 0.26, 0.0)],
                         [-0.90, 0.60, 2.40, 4.20, 5.42], (1.70, 2.55, z(6.70)), (0.50, -0.27, 0.82), (-0.25, 0.75, 0.30)),
        "pelvic": Limb([(-0.80, 0.24), (0.00, 0.44), (0.70, 0.46), (1.60, 0.46), (2.40, 0.54), (3.00, 0.46), (3.45, 0.22), (3.75, -0.10)],
                       [(-0.80, -0.24), (0.00, -0.42), (0.60, -0.50), (1.20, -0.76), (2.00, -0.96), (2.80, -0.90), (3.40, -0.58), (3.75, -0.10)],
                       [(-0.80, 0.0, 0.26, 0.24), (0.50, 0.0, 0.45, 0.25), (1.60, 0.0, 0.45, 0.15), (2.75, -0.03, 0.20, 0.0)],
                       [-0.80, 0.50, 1.70, 2.80, 3.82], (0.86, 1.34, z(10.70)), (0.42, -0.11, 0.90), (-0.35, 0.75, 0.30)),
        "dorsal_2": Limb([(-0.90, 0.40), (0.00, 0.56), (0.80, 0.52), (1.60, 0.58), (2.30, 0.66), (2.90, 0.60), (3.35, 0.32), (3.60, -0.08)],
                         [(-0.90, -0.40), (0.00, -0.52), (0.60, -0.50), (1.10, -0.64), (1.80, -0.82), (2.60, -0.80), (3.25, -0.52), (3.60, -0.08)],
                         [(-0.90, 0.0, 0.44, 0.38), (0.50, 0.0, 0.50, 0.30), (1.60, 0.02, 0.48, 0.18), (2.70, 0.0, 0.22, 0.0)],
                         [-0.90, 0.50, 1.60, 2.70, 3.66], (0.0, 6.12, z(14.60)), (0.0, 0.36, 0.93), (0.0, 1.0, 0.0)),
        "anal": Limb([(-0.90, 0.40), (0.00, 0.56), (0.80, 0.54), (1.60, 0.60), (2.20, 0.66), (2.75, 0.58), (3.15, 0.32), (3.40, -0.06)],
                     [(-0.90, -0.40), (0.00, -0.50), (0.60, -0.50), (1.10, -0.66), (1.80, -0.84), (2.50, -0.80), (3.10, -0.50), (3.40, -0.06)],
                     [(-0.90, 0.0, 0.44, 0.38), (0.50, 0.0, 0.50, 0.30), (1.50, 0.02, 0.48, 0.18), (2.55, 0.0, 0.22, 0.0)],
                     [-0.90, 0.50, 1.50, 2.55, 3.46], (0.0, 1.85, z(15.10)), (0.0, -0.36, 0.93), (0.0, -1.0, 0.0)),
    }


DORSAL_FOOT = 8.75
# The first dorsal: a fan of eight stout rays, (p, q) of base and tip, p behind DORSAL_FOOT, q above the back there.
DORSAL_RAYS = [((0.00, 0.00), (1.00, 2.15)), ((0.30, 0.00), (1.62, 2.42)), ((0.60, -0.01), (2.22, 2.40)), ((0.90, -0.03), (2.72, 2.14)),
               ((1.20, -0.06), (3.04, 1.74)), ((1.50, -0.09), (3.20, 1.28)), ((1.80, -0.12), (3.20, 0.82)), ((2.10, -0.15), (3.04, 0.40))]

# The lower jaw, ring by ring: d, how far its sides lie behind its middle, half width, height of the lip, height of the chin.
JAW = [(0.160, 0.14, 0.730, 3.670, 3.380), (0.620, 0.12, 1.075, 3.515, 2.960), (1.250, 0.02, 1.345, 3.325, 2.630), (2.080, 0.00, 1.560, 3.060, 2.300), (2.700, 0.00, 1.400, 2.900, 2.250)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(axis(d)), z(d))
    model.bone("root", None, (0, 3.8, 0))
    body = model.bone("body", "root", (0, 3.8, z(7.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 3.05, z(2.25)))
    fringe = Caudal()
    fringe.add_to(caudal)
    fan = Fin(DORSAL_RAYS, [0, 2, 4, 7], pad=0.05, embed=0.30)
    foot = (0, float(top(DORSAL_FOOT)), z(DORSAL_FOOT))
    fan.add_to(model.bone("dorsal_fin_1", "body", foot), foot, (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["dorsal_1"], "dorsal_1", (-1, 0, 0))
    lobes = limbs()
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin")):
        lobes[name].add_to(model.bone(bone, "rear", lobes[name].origin), name)
    for name in ("pectoral", "pelvic"):
        for side in ("left", "right"):
            mirror = side == "left"
            lobes[name].add_to(model.bone(f"{name}_{side}", "body", lobes[name].origin * (-1 if mirror else 1, 1, 1)), name, mirror)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def centre_of(i, points):
        """The middle of the body at this ring: the snout lies lower than the back."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        # The place across the unrolled skin is a further value for the painter: the rows of scales follow it.
        # The point round the ring is counted as in HEAD, where the brow is missing.
        attrs = [(*a[:3], float(np.interp(a[3], range(POINTS), [0, 1, 2, 2.5, 3, 4, 5, 6, 7, 8])), *a[4:], uv[1] / DENSITY) for a, uv in zip(attrs, flat)]
        if i == CORNER - 1 and k == LIP:    # bent inwards along a chosen diagonal, or it would show through the closed jaw
            for corners in ((0, 1, 3), (1, 2, 3)):
                mesh.add([points[j] for j in corners], patch("mouth", 3), outward=(0, -1, -0.3), island="mouth")
        elif i < CORNER and k >= LIP:       # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, centre_of(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 8, 9), (1, 2, 7, 8), (2, 3, 4, 7), (4, 5, 6, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (3, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.12 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan. Its last ring
    # lies inside the throat, so that no gap opens under the cheek.
    def jaw_ring(d, sweep, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.03, z(d)), (w, lip, z(d + sweep)), (0.96 * w, chin + 0.50 * depth, z(d + sweep)), (0.58 * w, chin + 0.10 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER - 1, 4), (CORNER, 4), (CORNER, 5), (CORNER - 1, 5))])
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
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.13) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0095)
    for name, bones in (("pectoral", ("pectoral_left", "pectoral_right")), ("pelvic", ("pelvic_left", "pelvic_right")), ("dorsal_2", ("dorsal_fin_2",)), ("anal", ("anal_fin",))):
        for bone in bones:      # from afar a lobed fin is a single sheet
            model.far[bone] = Mesh()
            lobes[name].add_to(model.far[bone], name, bone.endswith("left"), far=True)
    return model, (loft, fringe, lobes, fan)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# Colours are those of living fish: preserved ones have turned brown.

# From the middle of the back to the middle of the belly.
GROUND = ([0.00, 0.15, 0.32, 0.50, 0.68, 0.85, 1.00],
          [(56, 71, 100), (61, 78, 109), (67, 86, 120), (74, 95, 131), (80, 102, 138), (92, 114, 148), (102, 122, 154)])
DARK = (27, 34, 56)
WHITE = (204, 221, 236)
RAY = (150, 168, 192)

# Length and height of a scale along the fish, and the height on which row 0 lies.
SCALES = Profile(("length", "height", "line"), [(5.0, 0.52, 0.46, 4.05), (9.5, 0.54, 0.48, 4.00), (14.0, 0.50, 0.45, 4.05), (18.6, 0.42, 0.38, 4.20), (24.0, 0.32, 0.30, 4.25)])
FINE = np.linspace(0, LENGTH + 1, 5001)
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


def flecks(a, b, cell, share, seed, reach=0.62):
    """Strength 0..1 of the whitish blotches: angular, ragged, of every size. One in `share` cells holds one."""
    a, b = a / cell, b / cell
    a, b = a + 0.55 * (noise(a * 2.1, b * 2.1, seed + 1) - 0.5), b + 0.55 * (noise(a * 2.1, b * 2.1, seed + 2) - 0.5)
    result = np.zeros(np.shape(a))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            ca, cb = np.floor(a) + i, np.floor(b) + j
            da, db = a - ca - 0.25 - 0.5 * cell_random(ca, cb, seed + 3), b - cb - 0.25 - 0.5 * cell_random(ca, cb, seed + 4)
            turn = np.pi * cell_random(ca, cb, seed + 5)
            u, v = da * np.cos(turn) + db * np.sin(turn), db * np.cos(turn) - da * np.sin(turn)
            size = reach * (0.35 + 0.65 * cell_random(ca, cb, seed + 6) ** 1.5)
            # triangles rather than spots: straight sides, sharp corners
            shape = np.maximum.reduce([-v * 1.7, v * 0.9 + u * 1.25, v * 0.9 - u * 0.95]) / (0.60 * size)
            result = np.maximum(result, (cell_random(ca, cb, seed) < share) * step(1.08, 0.90, shape))
    return result


def paint_scaled(d, t, across):
    """Skin with its large, rough scales. Each has a tone of its own, lies in the shade of the one before it and has a paler edge."""
    edge, front, off, column, row = scales(d, across)
    chance = cell_random(column, row, 5)
    colour = ramp(np.clip(t, 0, 1), *GROUND)
    colour = colour * (1 + 0.20 * (noise(d * 0.45, across * 0.6, 3) - 0.5))[..., None]
    colour = mix(colour, colour * 0.86, step(16.0, 21.0, d))    # the tail is a little darker
    strength = np.interp(d, [16.0, 22.5], [1.0, 0.55]) * np.interp(t, [0.80, 1.0], [1.0, 0.6])
    colour = colour * (1 + strength * (0.16 * (chance - 0.5) + 0.11 * step(0.60, 0.30, edge) * step(0.05, 0.22, edge)))[..., None]
    grain = cell_random(np.floor(d * DENSITY), np.floor(across * DENSITY), 8)
    colour = colour * (1 + 0.07 * (grain - 0.5))[..., None]
    colour = mix(colour, DARK, 0.34 * strength * step(0.20, 0.05, front))
    # The blotches crowd in the middle of the flank and thin out on the back, the belly and the tail.
    crowd = np.interp(t, [0.0, 0.15, 0.30, 0.68, 0.82, 1.0], [0.35, 0.60, 1.0, 1.0, 0.55, 0.15]) * np.interp(d, [6.0, 15.0, 19.0, 22.5], [1.0, 1.0, 0.75, 0.35])
    crowd = crowd * (0.45 + 0.95 * noise(d * 0.62, across * 0.75, 23))
    pale = np.maximum(flecks(d, across, 0.95, 0.62 * crowd, 41), flecks(d, across, 0.52, 0.42 * crowd, 61))
    tone = np.array(WHITE) * (0.90 + 0.14 * chance)[..., None]
    colour = mix(colour, tone, 0.90 * pale * (1 - 0.35 * step(0.12, 0.04, front)))
    # lateral line
    colour = mix(colour, DARK, 0.30 * strength * (row == 0) * step(0.18, 0.08, np.abs(off)) * step(0.12, 0.25, edge) * step(0.85, 0.72, edge))
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t, across = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    colour = paint_scaled(d, t, across)
    # Form, painted softly and the same on both sides. It eases the steps between the facets and brightens the
    # lower flank, which the game leaves in the dark.
    form = np.interp(k, [0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.90, 0.94, 1.0, 1.10, 1.22, 1.34, 1.42, 1.40, 1.26, 1.14])
    colour *= form[..., None]
    behind = ring - (GILL_RING + 1)     # shadow under the edge of the gill cover
    colour *= (1 - 0.50 * step(0.30, 0.02, behind) * step(0.2, 1.6, k) * step(7.8, 6.4, k))[..., None]
    for foot, long, high in ((6.75, 0.80, 0.80), (10.75, 0.70, 0.55)):      # and in the armpits
        near = np.hypot((d - foot) / long, (y - (2.50 if foot < 8 else 1.25)) / high)
        colour *= (1 - 0.30 * step(1.0, 0.5, near) * (x > 0.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t, across), colour)


def line(d, y, points, half, soft=0.05):
    """Strength 0..1 of a line drawn on the head."""
    return step(half + soft, half - 0.01, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, t, across):
    """Bony plates under smooth skin: a cheek, a fan-shaped gill plate with a wide soft flap behind it, a heavy jaw."""
    head = ramp(np.clip(t, 0, 1), [0.0, 0.3, 0.55, 0.8, 1.0], [(66, 80, 114), (76, 92, 130), (88, 106, 146), (98, 117, 155), (104, 122, 158)])
    head = mix(head, (60, 72, 104), 0.45 * step(1.0, 0.1, d))      # dusky snout
    head *= (1 + 0.22 * (noise(d * 0.9, across * 0.9, 13) - 0.5) + 0.08 * (noise(d * 5.0, across * 5.0, 14) - 0.5))[..., None]
    side = (k > 2.3) & (k < 6.6)
    head *= (0.97, 1.02, 0.98)
    # The gill plate, then the pale soft flap.
    plate = [(3.62, 5.15), (4.40, 5.42), (5.15, 5.20), (5.45, 4.55), (5.10, 3.60), (4.45, 2.75), (3.95, 2.55), (3.60, 3.60)]
    on_plate = within(d, y, plate)
    rim, _ = paintkit.polyline_distance(d, y, [*plate, plate[0]])
    head = mix(head, (118, 137, 174), 0.55 * side * ~on_plate * step(4.2, 5.4, d) * (y < 5.6))
    head *= (1 + 0.10 * on_plate * step(0.05, 0.55, rim) * side)[..., None]
    head = mix(head, DARK, 0.24 * side * step(0.18, 0.02, rim) * ~on_plate)
    # Whitish strokes that fan out over the plate, and flecks on cheek and crown.
    for stroke in ([(3.95, 3.95), (4.55, 4.95)], [(4.00, 3.75), (4.95, 4.55)], [(4.05, 3.50), (4.80, 3.75)], [(3.85, 4.30), (4.00, 4.95)], [(5.35, 5.00), (5.95, 5.15)]):
        dist, along = paintkit.polyline_distance(d, y, stroke)
        head = mix(head, WHITE, 0.85 * side * step(0.10, 0.05, dist - 0.05 * np.sin(np.pi * along)) * step(0.30, 0.42, noise(d * 3.0, y * 3.0, 77)))
    spots = np.maximum(flecks(d, across, 0.62, 0.34, 83, 0.52), flecks(d, across, 0.95, 0.16, 91, 0.45)) * step(0.9, 1.6, d) * step(0.95, 0.80, t)
    head = mix(head, WHITE, 0.82 * spots * (np.hypot(d - EYE["d"], y - EYE["y"]) > 0.62) * ~on_plate * (ring > 1.9))
    # Creases: cheek against gill cover, roof of the skull, lower edge of the cheek.
    for crease, half, force in (([(3.36, 5.55), (3.50, 5.00), (3.38, 4.20), (3.36, 3.30), (3.62, 2.35), (3.90, 1.90)], 0.035, 0.48), ([(2.30, 5.22), (3.36, 5.52), (4.40, 5.62), (5.50, 5.55)], 0.03, 0.42),
                                ([(2.10, 3.02), (2.60, 2.72), (3.42, 2.42)], 0.035, 0.55), ([(2.35, 4.95), (2.62, 4.20), (2.50, 3.50)], 0.02, 0.22)):
        head = mix(head, DARK, force * side * line(d, y, crease, half))
    head = mix(head, (140, 158, 192), 0.28 * side * line(d - 0.13, y, [(3.36, 5.35), (3.50, 5.00), (3.38, 4.20), (3.36, 3.30), (3.62, 2.35)], 0.03))
    # Edge of the flap: a paler rim.
    head = mix(head, (142, 160, 194), 0.50 * step(GILL_RING - 0.10, GILL_RING - 0.03, ring) * step(1.8, 2.8, k))
    # Lips, and the openings of the sense organ in the snout.
    head = mix(head, (124, 142, 176), 0.55 * (d < 2.1) * (k > 3.4) * step(0.13, 0.07, y - mouth(d)) * (ring < CORNER))
    for pore in ((0.62, 4.42), (0.98, 4.62), (0.40, 4.12)):
        head = mix(head, DARK, 0.75 * (k > 1.5) * step(0.075, 0.045, np.hypot(d - pore[0], y - pore[1])))
    # The eye lies in a dark socket with a pale fold round it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    near = (k > 2.0) & (k < 4.6)
    head = mix(head, (112, 130, 166), 0.40 * near * step(1.80, 1.45, socket))
    head = mix(head, DARK, 0.65 * near * step(1.42, 1.15, socket))
    form = np.interp(k, [0.0, 1.0, 1.94, 2.06, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.92, 0.95, 0.98, 1.0, 1.12, 1.26, 1.34, 1.38, 1.36, 1.24, 1.14])
    return head * form[..., None]


def paint_jaw(attrs):
    """The heavy lower jaw, coloured as the throat behind it, with a few flecks and a pale lip."""
    d, y, k = attrs[..., 2] + LENGTH / 2, attrs[..., 1], attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(92, 110, 149), (96, 115, 153), (101, 119, 156), (104, 122, 158)])
    colour *= (1 + 0.20 * (noise(d * 1.2, k * 1.2, 6) - 0.5))[..., None]
    colour = mix(colour, (66, 79, 112), 0.45 * step(0.9, 0.2, d))
    colour = mix(colour, WHITE, 0.75 * flecks(d, k * 0.45, 0.60, 0.26, 101, 0.42) * (k > 1.35) * (k < 3.2))
    colour = mix(colour, (128, 146, 180), 0.60 * (k < 1.30))
    colour = mix(colour, DARK, 0.45 * (k < 1.09))
    return colour * np.interp(k, [1.0, 2.0, 3.0, 4.0], [1.32, 1.38, 1.28, 1.14])[..., None]


def paint_eye(attrs):
    """A big eye whose mirror layer throws the light back in pale green; round it a narrow, dark iris."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(92, 118, 138), (74, 98, 120), (54, 72, 96)])
    colour = np.where((radius < 0.78)[..., None], (30, 48, 54), colour)
    shine = ramp(np.hypot(a + 0.08, b - 0.10), [0.0, 0.35, 0.68], [(232, 252, 216), (200, 238, 190), (146, 204, 158)])
    colour = np.where((radius < 0.66)[..., None], shine, colour)
    return colour, radius <= 1.0


def within(p, q, outline):
    """Whether points lie inside a polygon."""
    outline = np.asarray(outline, float)
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_caudal(d, y, fringe):
    """Stout, pale rays in dark skin. They leave the flesh backwards and outwards; those of the middle lobe fan out."""
    upper = y > axis(d)
    base = np.where(upper, top(d), bot(d))
    height = np.maximum(np.where(upper, y - base, base - y), 0)
    margin, _ = paintkit.polyline_distance(d, y, fringe.edge)
    share = height / np.maximum(height + margin, 1e-6)
    lobe = (d > 22.55) & (np.abs(y - 4.25) < 0.85)
    count = np.where(lobe, np.arctan2(y - 4.24, d - 21.2) * 14.0, (d - 1.25 * height) * 2.6)
    ray = np.abs((count % 1) - 0.5) * 2
    colour = ramp(share, [0.0, 0.5, 1.0], [(62, 82, 113), (59, 78, 109), (53, 71, 100)])
    colour = mix(colour, RAY, 0.44 * step(0.35, 0.80, ray) * step(0.0, 0.2, share + 0.15))
    colour *= (1 + 0.18 * (noise(d * 1.1, y * 1.1, 41) - 0.5))[..., None]
    colour = mix(colour, (42, 53, 82), 0.40 * step(0.16, 0.04, margin))
    colour *= 1.30
    # The margin is a little frayed between the rays.
    frayed = (margin < 0.11) & (ray < 0.22) & (d > 18.9)
    return colour, within(d, y, [*fringe.edge]) & ~frayed


def paint_dorsal(p, q, fan):
    """The first dorsal is the palest fin: eight whitish rays in thin blue-grey skin, scalloped between them."""
    where = paintkit.FinMap(p, q, fan.rays)
    colour = ramp(np.clip(where.along, 0, 1), [0.0, 0.5, 1.0], [(78, 95, 132), (104, 123, 156), (128, 146, 174)])
    colour = mix(colour, (178, 202, 226), 0.80 * step(0.085, 0.045, where.ray))
    split = np.interp(where.along, [0.2, 1.0], [0.0, 1.0]) * step(0.30, 0.50, np.abs(np.abs(where.across - 0.5) * 2 - 0.45) * 2)
    colour = mix(colour, (70, 87, 122), 0.22 * (1 - split) * step(0.06, 0.10, where.ray))
    colour *= (1.28 * (1 + 0.14 * (noise(p * 1.5, q * 1.5, 51) - 0.5)))[..., None]
    reach = 1.0 - 0.050 * np.sin(np.pi * np.clip(where.across, 0, 1))
    return colour, (where.inside & (where.along <= reach)) 


def paint_limb(p, q, limb, seed, bright, shaded):
    """Scales on the fleshy stalk; from its end and its hind edge the rays fan out. The game leaves one half of the stalk
    in the dark, that on the side `shaded` of its middle: it is painted brighter."""
    front, hind = np.interp(p, *limb.front.T), np.interp(p, *limb.hind.T)
    tip, stem = limb.front[-1], np.array(limb.stem)
    middle = np.interp(p, stem[:, 0], stem[:, 1])
    half = np.interp(p, [*stem[:, 0], tip[0]], [*stem[:, 2], 0.02])
    end = stem[-1, 0]
    fleshy = step(1.30, 0.95, np.abs(q - middle) / (half + 0.03)) * step(end * 1.02, end * 0.90, p)
    out = np.abs(q - middle) / np.where(q > middle, front - middle, middle - hind).clip(0.05)
    margin, _ = paintkit.polyline_distance(p, q, limb.outline)
    flesh = ramp(np.clip(p / tip[0], 0, 1), [0.0, 0.4, 0.8], [(72, 94, 127), (70, 91, 123), (62, 82, 113)])
    # rays start in the stalk and spread towards the tip and the hind edge
    angle = np.arctan2(q - middle, p - np.minimum(p - 0.35, 0.62 * end) + 0.25)
    ray = np.abs((angle * np.interp(p, [0, tip[0]], [5.5, 8.5]) % 1) - 0.5) * 2
    thin = ramp(np.clip(p / tip[0], 0, 1), [0.2, 0.6, 1.0], [(64, 84, 115), (70, 91, 122), (60, 79, 108)])
    thin = mix(thin, RAY, 0.46 * step(0.40, 0.75, ray))
    row = np.floor((q - middle) / 0.27)
    cell = p / 0.33 + 0.5 * (row % 2)
    near = np.hypot(cell % 1 - 0.35, ((q - middle) / 0.27 % 1) - 0.5)
    scaled = flesh * (1.05 + 0.14 * (cell_random(np.floor(cell), row, seed) - 0.5) - 0.20 * step(0.32, 0.66, near))[..., None]
    scaled = mix(scaled, WHITE, 0.80 * flecks(p, q, 0.60, 0.30, seed + 11, 0.50) * (p > 0.1))
    scaled *= np.where((q - middle) * shaded > 0, 1.42, 0.84)[..., None]
    colour = mix(thin, scaled, fleshy)
    colour *= (1 + 0.16 * (noise(p * 1.4, q * 1.6, seed) - 0.5))[..., None]
    colour = mix(colour, (44, 56, 86), 0.40 * step(0.14, 0.04, margin) * step(0.3, 0.9, p))
    frayed = (margin < 0.09) & (ray < 0.20) & (p > 0.35 * tip[0]) & (out > 0.7)
    return colour * bright, within(p, q, limb.outline) & ~frayed


def paint(model, parts):
    loft, fringe, lobes, fan = parts
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][:, None])[:, 0]     # only the texels shown: the patterns take their time
        alpha |= mask
    for name, plain in (("mouth", (196, 142, 146)), ("gills", (46, 44, 62)), ("lip", (112, 130, 164))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    painters = {"caudal": lambda p, q: paint_caudal(p, q, fringe), "dorsal_1": lambda p, q: paint_dorsal(p, q, fan),
                "pectoral": lambda p, q: paint_limb(p, q, lobes["pectoral"], 61, 1.05, -1), "pelvic": lambda p, q: paint_limb(p, q, lobes["pelvic"], 71, 1.05, -1),
                "dorsal_2": lambda p, q: paint_limb(p, q, lobes["dorsal_2"], 81, 1.30, -1), "anal": lambda p, q: paint_limb(p, q, lobes["anal"], 91, 1.30, 1)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[mask][:, None, 0], attrs[mask][:, None, 1])
        colour[mask], alpha[mask] = fin_colour[:, 0], fin_alpha[:, 0]
    colour *= 255 / np.maximum(colour.max(axis=2, keepdims=True), 255)     # too bright is dimmed as a whole, or white turns yellow
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The coelacanth hardly uses its tail: it drifts, and its lobed fins stir the water in the order of a trotting
# animal, each pectoral together with the opposite pelvic. Second dorsal and anal fin swing to the same side, like one oar.

GAIT = (("pectoral_right", 1, 0), ("pelvic_left", -1, 15), ("pectoral_left", -1, 180), ("pelvic_right", 1, 195))


def stroke(clip, reach, sway, lift=0.0):
    """One step of the four paired fins and one swing of the two oars per clip."""
    for bone, sign, lag in GAIT:
        share = 1.0 if "pectoral" in bone else 0.85
        clip.rotate(bone, lambda phase, s=sign, l=lag, r=reach * share: (lift + 0.75 * r * animkit.sine(phase, 1, l), s * 0.45 * r * animkit.sine(phase, 1, l + 80),
                                                                       s * (3 + 0.55 * r * animkit.sine(phase, 1, l + 90))))
    for bone, lag in (("dorsal_fin_2", 0), ("anal_fin", 8)):
        clip.rotate(bone, lambda phase, l=lag: (0, sway * animkit.sine(phase, 1, l), 0))


def animations():
    clips = {}

    # Hanging in the current: the fins stir slowly, the body barely gives way.
    idle = animkit.Clip(4.0, 48)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 0.6, 30), ("tail", 0.8, 70), ("caudal_fin", 1.2, 120)])
    stroke(idle, 17, 15)
    idle.rotate("dorsal_fin_1", lambda phase: (1.5 * animkit.sine(phase, 1, 40), 0, 0))
    idle.rotate("jaw", lambda phase: (1.6 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.6 * animkit.sine(phase, 1, 90), 0, 1.0 * animkit.sine(phase, 1, 20)))
    clips["idle"] = idle

    # Cruising: the same trot, faster and wider; the big tail stays almost still.
    swim = animkit.Clip(1.8, 32)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 1.4, 30), ("tail", 1.8, 75), ("caudal_fin", 2.6, 130)])
    stroke(swim, 24, 24)
    swim.rotate("root", lambda phase: (0, 0, 1.4 * animkit.sine(phase, 1, 20)))
    clips["swim"] = swim

    # Fleeing: only now the tail beats, with all its broad surface; the other fins lie close.
    dart = animkit.Clip(0.5, 18)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 11.0, 35), ("tail", 15.0, 85), ("caudal_fin", 18.0, 140)])
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-12, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (-8, sign * 20, 0))
    dart.rotate("dorsal_fin_2", lambda phase: (0, 6 * animkit.sine(phase, 1, 120), 0))
    dart.rotate("anal_fin", lambda phase: (0, 6 * animkit.sine(phase, 1, 120), 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy beats in which head and tail lift and slap back, then a pause with a twitch.
    flop = animkit.Clip(2.0, 48)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -1.75 + 0.30 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -14), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 6 + 12 * max(0.0, curl(phase)), 0))
    flop.rotate("pelvic_right", lambda phase: (0, 6 + 10 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (0, -29, 0))  # these lie under the fish
    flop.hold("pelvic_left", "rotation", (0, -24, 0))
    clips["flop"] = flop

    # Sucking in prey, played on top of the others: only the jaw moves.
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
    fish, painted = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, painted)))
