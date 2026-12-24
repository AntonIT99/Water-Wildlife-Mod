"""Silver arowana (Osteoglossum bicirrhosum): model, texture and animations.

    python tools/species/silver_arowana.py            writes the three asset files
    python tools/species/silver_arowana.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the tip of the lower
jaw to the tip of the tail; the barbels on the chin reach further. Lengths below are `d`, units behind that
tip; heights are `y` above the entity's origin, with the belly at 0.2. Proportions are measured from side views
of living fish: head 19 % of the total length, greatest depth 16.5 %, the eye 3.7 % wide, pelvic fins at 33 %,
anal fin from 45 % and dorsal fin from 56 % to the tail fin, whose stalk is 5 % deep.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "silver_arowana"
WIDTH, HEIGHT = 512, 256
DENSITY = 44        # texels per unit: a texel is about 1.4 mm of fish, one scale about 12 x 12 texels
EYE_DENSITY = 60
LENGTH = 11.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.45, 1.900, 0.415, 0.400),
    (2.10, 1.950, 0.350, 0.422),
    (2.80, 1.995, 0.295, 0.430),
    (3.80, 2.035, 0.240, 0.428),
    (5.00, 2.050, 0.205, 0.405),
    (6.30, 2.020, 0.205, 0.350),
    (7.60, 1.905, 0.290, 0.268),
    (8.70, 1.715, 0.510, 0.180),
    (9.80, 1.450, 0.850, 0.095),
    (10.4, 1.450, 0.850, 0.095),
])
JOINTS = (5.00, 7.60, 9.80)     # body | rear | tail | caudal fin
AXIS = 1.15                     # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A ribbon with a rounded back and a narrow belly.
FRONT_SHAPE = [(0.46, 0.022), (0.80, 0.095), (0.95, 0.245), (1.00, 0.47), (0.965, 0.69), (0.76, 0.865), (0.36, 0.970)]
TAIL_SHAPE = [(0.40, 0.035), (0.74, 0.125), (0.93, 0.280), (1.00, 0.49), (0.93, 0.70), (0.67, 0.865), (0.30, 0.960)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw, whose edge
# climbs steeply to the tip of the snout. Between the third and the fourth point lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.060, 0.000, 1.705), (0.070, 0.085, 1.700), (0.100, 0.130, 1.675), (0.125, 0.155, 1.630), (0.130, 0.160, 1.595), (0.130, 0.150, 1.545),
     (0.110, 0.100, 1.560), (0.100, 0.050, 1.565), (0.095, 0.000, 1.570)],
    [(0.280, 0.000, 1.755), (0.280, 0.125, 1.748), (0.290, 0.195, 1.705), (0.300, 0.240, 1.500), (0.300, 0.248, 1.420), (0.300, 0.242, 1.345),
     (0.300, 0.160, 1.375), (0.300, 0.080, 1.385), (0.300, 0.000, 1.390)],
    [(0.540, 0.000, 1.795), (0.540, 0.165, 1.785), (0.540, 0.250, 1.735), (0.540, 0.300, 1.310), (0.540, 0.312, 1.190), (0.540, 0.300, 1.065),
     (0.540, 0.200, 1.100), (0.540, 0.100, 1.115), (0.540, 0.000, 1.120)],
    # corner of the mouth, below the eye: the last points are the throat
    [(1.020, 0.000, 1.850), (1.020, 0.215, 1.838), (1.000, 0.315, 1.770), (1.000, 0.365, 1.300), (0.950, 0.380, 1.020), (0.840, 0.350, 0.780),
     (0.850, 0.285, 0.680), (0.880, 0.165, 0.622), (0.900, 0.000, 0.600)],
    # the cheek
    [(1.300, 0.000, 1.885), (1.300, 0.235, 1.872), (1.300, 0.345, 1.785), (1.280, 0.400, 1.330), (1.200, 0.415, 0.980), (1.060, 0.378, 0.715),
     (1.000, 0.295, 0.612), (0.980, 0.165, 0.560), (0.980, 0.000, 0.545)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.580, 0.000, 1.912), (1.580, 0.255, 1.897), (1.600, 0.368, 1.790), (1.620, 0.428, 1.360), (1.540, 0.442, 0.950), (1.350, 0.395, 0.665),
     (1.200, 0.302, 0.562), (1.130, 0.165, 0.508), (1.120, 0.000, 0.495)],
    # rear edge of the gill cover
    [(1.850, 0.000, 1.932), (1.860, 0.270, 1.912), (1.950, 0.385, 1.790), (2.160, 0.442, 1.390), (2.140, 0.452, 0.930), (1.920, 0.405, 0.620),
     (1.680, 0.312, 0.490), (1.500, 0.165, 0.425), (1.450, 0.000, 0.413)],
]
STEP = (0.0, 0.008, 0.028, 0.050, 0.056, 0.050, 0.030, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, which drops steeply from the tip to a corner below the eye."""
    return np.interp(d, [0.00, 0.13, 0.30, 0.54, 0.84], [1.67, 1.545, 1.345, 1.065, 0.78])


def between(share):
    """Cross-section on the way from the front to the flat tail."""
    return [tuple((1 - share) * a + share * b for a, b in zip(p, q)) for p, q in zip(FRONT_SHAPE, TAIL_SHAPE)]


def section(ds, share=0.0):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *between(share), (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.01)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], 1.0) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.90
    end[:, 2] += (0.05, 0.12, 0.20, 0.26, 0.29, 0.26, 0.20, 0.12, 0.05)
    return [
        *head,
        shoulder,
        section([2.45, 2.45, 2.50, 2.60, 2.58, 2.48, 2.35, 2.25, 2.20]),
        section(3.15),
        section(4.05, 0.1),
        section(JOINTS[0], 0.2),
        section(6.30, 0.4),
        section(JOINTS[1], 0.65),
        section(8.70, 0.85),
        section(JOINTS[2], 1.0),
        end,
    ]


CORNER, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 15
EYE = dict(d=0.775, y=1.525, radius=0.200)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "anal": (3, 118), "dorsal": (262, 118), "caudal": (3, 176), "pectoral": (84, 176), "pelvic": (190, 176),
          "jaw": (300, 176), "eye": (380, 176), "mouth": (420, 176), "gills": (432, 176), "lip": (444, 176), "barbel": (456, 176)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the barbels


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the two long fins, from the first ray to the last: low in front, highest shortly before the tail, where
# the last rays point back and touch the tail fin.
DORSAL_EDGE = [(6.55, 2.09), (6.95, 2.24), (7.45, 2.32), (8.00, 2.32), (8.55, 2.26), (9.10, 2.17), (9.60, 2.03), (10.02, 1.87), (10.26, 1.73), (10.32, 1.62), (10.22, 1.54), (10.02, 1.47)]
ANAL_EDGE = [(5.18, 0.10), (5.55, -0.06), (6.05, -0.16), (6.65, -0.20), (7.30, -0.17), (7.95, -0.08), (8.60, 0.08), (9.20, 0.26), (9.72, 0.44), (10.10, 0.58), (10.30, 0.68), (10.33, 0.76),
             (10.20, 0.81), (10.02, 0.84)]


class Sheet:
    """A long fin on the midline, cut into upright strips instead of along its rays. The body bends about
    upright axes, so a fin that is cut in two exactly at such a joint keeps touching along the cut."""

    def __init__(self, rays, edge, base, columns, up, embed=0.12, pad=0.03):
        self.rays, self.columns = np.asarray(rays, float), np.asarray(columns, float)
        self.edge = np.asarray(edge, float)
        sign = 1 if up else -1
        fine = np.linspace(self.columns[0], self.columns[-1], 400)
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


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = [((b, float(top(b)) - 0.02), tuple(t)) for b, t in zip(np.linspace(6.28, 9.92, 45), along_contour(DORSAL_EDGE, 45))]
    anal = [((b, float(bot(b)) + 0.02), tuple(t)) for b, t in zip(np.linspace(5.02, 9.92, 57), along_contour(ANAL_EDGE, 57))]

    # Tail fin: a small rounded fan.
    half = [(10.02, 0.33), (10.30, 0.47), (10.62, 0.55), (10.88, 0.53), (11.05, 0.42), (11.15, 0.24), (11.20, 0.0)]
    contour = [(d, AXIS - h) for d, h in half] + [(d, AXIS + h) for d, h in half[-2::-1]]
    caudal = [((9.82, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 0.27, AXIS + 0.27, 19), along_contour(contour, 19))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a long pointed blade whose first ray is by far the strongest.
    pectoral_tips = along_contour([(2.14, 0.03), (1.98, -0.08), (1.62, -0.18), (1.26, -0.25), (0.94, -0.29), (0.64, -0.28)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.13, -0.13, 11), pectoral_tips)]
    # The first two rays of the pelvic are drawn out to threads.
    pelvic = [((0.0, 0.075), (1.72, -0.05)), ((0.0, 0.045), (1.28, -0.13)), ((0.0, 0.015), (0.78, -0.13)), ((0.0, -0.015), (0.64, -0.19)), ((0.0, -0.045), (0.52, -0.22)), ((0.0, -0.075), (0.38, -0.21))]
    return {
        "dorsal": Sheet(dorsal, DORSAL_EDGE, top, [6.24, 6.80, JOINTS[1], 8.45, 9.20, 9.80, 10.35], up=True),
        "anal": Sheet(anal, ANAL_EDGE, bot, [JOINTS[0], 5.55, 6.40, JOINTS[1], 8.55, 9.30, 9.85, 10.36], up=False),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.03, embed=0.16),
        "pectoral": Fin(pectoral, [0, 3, 6, 10], pad=0.03, embed=0.10),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.03, embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.365, 0.62, z(2.18)])
PECTORAL_ALONG = unit([0.36, -0.08, 0.93])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.16, 0.30, z(3.62)])
PELVIC_ALONG = unit([0.16, -0.24, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, how far its sides lie behind its middle, half width, height of the lip, height of
# the chin. It closes the mouth from the front like a drawbridge.
JAW = [(0.000, 0.080, 0.125, 1.665, 1.500), (0.120, 0.060, 0.215, 1.500, 1.250), (0.320, 0.020, 0.272, 1.310, 0.985), (0.560, 0.000, 0.325, 1.045, 0.760), (0.840, 0.000, 0.352, 0.780, 0.600),
       (1.100, 0.000, 0.300, 0.700, 0.590)]
# Barbels of the right side: points on the way from the chin to the tip, and the thickness there.
BARBEL = [((0.055, 1.60, 0.03), 0.040), ((0.120, 1.68, -0.32), 0.026), ((0.215, 1.80, -0.72), 0.0)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.12, 0))
    body = model.bone("body", "root", (0, 1.12, z(3.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.74, z(0.87)))
    # The long fins stand on two bones each. Their halves turn about one line, so they stay together.
    dorsal_pivot, anal_pivot = float(top(JOINTS[1])), float(bot(JOINTS[1]))
    model.bone("dorsal_fin_2", "rear", (0, dorsal_pivot, z(6.3)))
    model.bone("dorsal_fin_3", "tail", (0, dorsal_pivot, z(JOINTS[1])))
    model.bone("anal_fin", "rear", (0, anal_pivot, z(JOINTS[0])))
    model.bone("anal_fin_2", "tail", (0, anal_pivot, z(JOINTS[1])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        # the place across the unrolled skin is a further value for the painter: the rows of scales follow it
        attrs = [(*a, loft.flat[r][j][1] / DENSITY) for a, (r, j) in zip(attrs, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)))]
        if i < CORNER and k >= LIP:     # palate
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.5), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5), (2, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.45 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan. Its last ring
    # lies inside the throat, so that no gap opens under the cheek.
    def jaw_ring(d, sweep, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.03, z(d + 0.3 * sweep)), (w, lip, z(d + sweep)), (0.96 * w, chin + 0.52 * depth, z(d + sweep)), (0.62 * w, chin + 0.12 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin_rings = [jaw_ring(*ring) for ring in JAW]
    chin_rings[4][1:] = [tuple(point) for point in loft.rings[CORNER][[LIP, 6, 7, 8]]]  # closes against the cheek without a gap
    chin = Loft(chin_rings, DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:                      # the floor of the mouth; its front edge is the lower lip
            part = "lip" if i == 0 else "mouth"
            jaw.add(points, patch(part), outward=(0, 1, -0.5), island=part)
        else:
            # Seen from inside the trough, which slopes, every outer face looks away from the middle of the lip.
            inside = np.mean([chin_rings[i][0], chin_rings[i + 1][0]], axis=0)
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0][1][0] + 4, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # The two barbels on the tip of the chin: three-sided threads that point forward.
    turns = np.radians([90, 210, 330])
    for side in (1, -1):
        threads = [[np.array([x + r * np.cos(a), y + r * np.sin(a), z(d)]) * (side, 1, 1) for a in turns] for (x, y, d), r in BARBEL]
        for near, far in zip(threads, threads[1:]):
            centre = np.mean([near, far], axis=(0, 1))
            for j in range(3):
                jaw.add([near[j], near[(j + 1) % 3], far[(j + 1) % 3], far[j]], patch("barbel"), inside=centre, island="barbel")

    # Eyes: a low eight-sided dome on the flat below the edge of the roof, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER - 1, 2), (CORNER, 2), (CORNER, 3), (CORNER - 1, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.055) for a in angles]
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
        parts[name].add_to(model.mesh(front), DENSITY, LAYOUT[name], name, 0, JOINTS[1])
        parts[name].add_to(model.mesh(hind), DENSITY, LAYOUT[name], name, JOINTS[1], LENGTH)
    parts["caudal"].add_to(caudal, (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", (-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.009)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back to the middle of the belly.
FRONT = ([0.00, 0.07, 0.15, 0.23, 0.34, 0.50, 0.70, 0.86, 1.00],
         [(80, 90, 76), (92, 104, 88), (134, 148, 136), (200, 212, 208), (228, 236, 236), (236, 242, 245), (236, 241, 246), (244, 240, 238), (248, 243, 236)])
HIND = ([0.00, 0.08, 0.17, 0.28, 0.44, 0.65, 0.86, 1.00],
        [(84, 87, 74), (100, 105, 92), (142, 150, 140), (190, 198, 194), (214, 221, 221), (222, 225, 224), (220, 213, 207), (198, 184, 174)])
PINK, TEAL, BLUE = (250, 208, 218), (176, 230, 222), (204, 222, 250)
RIM = (142, 174, 170)
RIM_PINK = (238, 176, 180)
FIN = (176, 164, 144)
FIN_RED = (206, 126, 114)

# Length and height of a scale along the fish, and the height of the lateral line, on which row 0 lies.
SCALES = Profile(("length", "height", "line"), [(1.8, 0.29, 0.345, 1.20), (3.5, 0.300, 0.365, 1.16), (6.0, 0.280, 0.335, 1.12), (8.0, 0.225, 0.255, 1.13), (9.8, 0.160, 0.165, 1.15), (10.4, 0.160, 0.165, 1.15)])
FINE = np.linspace(0, LENGTH, 2241)
COUNTED = np.concatenate([[0.0], np.cumsum(np.diff(FINE) / SCALES("length", FINE)[:-1])])  # scales from the snout to each place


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
        reach = 0.52 - 0.52 * np.abs(off) ** 2.5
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


def paint_scales(colour, d, t, across):
    """Lays the large scales over the ground colour. Each is a mirror of its own: it takes a tinge of pink, sea green or
    blue, brightens towards its middle and ends in a fine sea-green line with a rosy crescent inside."""
    edge, front, off, column, row = scales(d, across)
    chance, other = cell_random(column, row, 5), cell_random(column, row, 6)
    flank = step(0.10, 0.26, t)
    belly = step(0.97, 0.80, t)
    middle = step(0.10, 0.36, edge) * step(0.95, 0.55, edge) * step(0.95, 0.35, np.abs(off))
    colour = colour * (1 + 0.10 * (chance - 0.5) + 0.055 * middle)[..., None]
    for tint, share in ((PINK, step(0.62, 0.92, other)), (TEAL, step(0.36, 0.08, other)), (BLUE, step(0.18, 0.0, np.abs(other - 0.5)))):
        colour = mix(colour, tint, 0.30 * flank * belly * share)
    # On the back the scales are only a shade darker than their edges.
    hind = step(4.0, 9.0, d)
    colour = mix(colour, RIM_PINK, (0.26 + 0.20 * hind) * flank * belly * step(0.34, 0.24, edge) * step(0.10, 0.17, edge) * step(1.0, 0.6, np.abs(off)))
    line = step(0.13, 0.07, edge)
    colour = mix(colour, ramp(t, [0.0, 0.12, 0.25, 0.75, 1.0], [(62, 72, 62), (82, 98, 86), RIM, (176, 198, 192), (216, 216, 208)]), np.interp(t, [0, 0.2, 0.8, 1.0], [0.45, 0.62, 0.62, 0.35]) * line)
    return colour * (1 - 0.10 * step(0.16, 0.06, front) * (1 - line))[..., None]


def ground(d, t):
    """Colour under the scales."""
    colour = mix(ramp(t, *FRONT), ramp(t, *HIND), step(4.6, 9.6, d))
    # The silver plays from pink to sea green in long soft waves along the flank.
    flank = step(0.16, 0.32, t) * step(0.98, 0.82, t)
    play = noise(d * 0.8 + 1.5 * t, t * 3.0 + 0.3 * d, 3)
    colour = mix(colour, PINK, 0.34 * flank * step(0.55, 0.90, play))
    return mix(colour, TEAL, 0.26 * flank * step(0.45, 0.12, play))


def form(k):
    """Form, painted softly and the same on both sides: it eases the steps between the facets and brightens the lower
    flank, which the game leaves in the dark."""
    return np.interp(k, [0.0, 1.0, 1.96, 2.04, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.90, 0.92, 0.93, 1.05, 1.02, 1.02, 1.05, 1.07, 1.05, 1.03])


def paint_skin(attrs):
    x, y, d, k, ring, t, across = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    colour = paint_scales(ground(d, t), d, t, across)
    # Lateral line: a short grey dash on every scale of its row.
    edge, _, off, _, row = scales(d, across)
    colour = mix(colour, (150, 168, 164), 0.34 * (row == 0) * (np.abs(off) < 0.09) * (edge > 0.25) * (edge < 0.72))
    colour *= form(k)[..., None]
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, FIN, 0.80 * step(9.86, 10.02, d))
    # Shadow under the edge of the gill cover, and the bare skin at the foot of the pectoral fin.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.30 * step(0.40, 0.02, behind) * step(0.4, 1.4, k) * step(7.6, 6.4, k))[..., None]
    colour = mix(colour, (232, 214, 204), 0.55 * step(1.0, 0.4, np.hypot((d - 2.30) / 0.22, (y - 0.60) / 0.17)) * (x > 0.2))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


HEAD_SIDE = ([0.30, 0.55, 0.80, 1.10, 1.40, 1.62, 1.76, 1.95],
             [(248, 244, 236), (246, 245, 238), (238, 242, 236), (230, 236, 231), (218, 226, 218), (180, 192, 174), (124, 135, 112), (86, 96, 78)])
CREASE = (124, 138, 126)
PREOPERCLE = [(1.62, 1.72), (1.63, 1.36), (1.54, 0.95), (1.35, 0.665), (1.20, 0.56)]


def line(d, y, points, half, soft=0.014):
    """Strength 0..1 of a line drawn on the head."""
    return step(half + soft, max(half - 0.008, 0), paintkit.polyline_distance(d, y, points)[0])


def carved(colour, d, y, points, half, strength=1.0):
    """A seam between two bones: a soft crease with a lit edge behind it."""
    colour = mix(colour, (246, 246, 236), 0.45 * strength * line(d - half - 0.022, y, points, half))
    return mix(colour, CREASE, 0.60 * strength * line(d, y, points, half))


def paint_head(x, y, d, k, ring, t):
    """Smooth silvery plates under a dark olive roof, with a tinge of green and gold."""
    head = ramp(y, *HEAD_SIDE)
    side = step(1.7, 2.1, k)
    play = noise(d * 2.2, y * 2.4, 9)
    head = mix(head, (196, 206, 160), 0.30 * side * step(0.50, 0.85, play))
    head = mix(head, PINK, 0.26 * side * step(0.42, 0.12, play))
    head *= (1 + 0.05 * (noise(d * 9, y * 9, 13) - 0.5))[..., None]
    lip = mouth(d)

    # The plates of the cheek: a seam from behind the eye to the preopercle, and one down from the eye.
    for points, half, strength in (([(1.00, 1.42), (1.25, 1.36), (1.60, 1.30)], 0.010, 0.85), ([(0.92, 1.30), (1.02, 1.10), (1.16, 0.90), (1.22, 0.74)], 0.010, 0.70)):
        head = np.where((k > 1.9)[..., None], carved(head, d, y, points, half, strength), head)
    # The edge of the preopercle, and the gill cover behind it, a little darker towards its hind edge.
    head = np.where((k > 1.9)[..., None], carved(head, d, y, PREOPERCLE, 0.016), head)
    cover = d > np.interp(y, [0.56, 0.665, 0.95, 1.36, 1.72], [1.20, 1.35, 1.54, 1.63, 1.62])
    dome = step(1.0, 0.1, np.hypot((d - 1.86) / 0.34, (y - 1.12) / 0.60))
    head = head * (1 + 0.05 * dome * cover)[..., None]
    membrane = step(GILL_RING - 0.24, GILL_RING - 0.16, ring) * step(1.5, 2.2, k) * step(7.4, 6.6, k)
    head = mix(head, (170, 180, 158), 0.60 * membrane)
    head = mix(head, CREASE, 0.50 * step(0.07, 0.03, np.abs(ring - (GILL_RING - 0.26))) * step(1.6, 2.2, k) * step(7.2, 6.4, k))

    # Along the mouth runs the upper jawbone: a pale band between two dark lines, down to the corner.
    rise = (y - lip) * 0.70   # square to the edge, which slopes by about 45 degrees
    front = step(0.90, 0.78, d) * (k > 1.9) * (k < 5.6)
    head = mix(head, (226, 226, 206), 0.60 * front * step(0.105, 0.085, rise))
    head = mix(head, (112, 122, 104), 0.62 * front * step(0.022, 0.010, np.abs(rise - 0.115)) * step(1.62, 1.50, y))
    head = mix(head, (92, 98, 84), 0.72 * front * step(0.030, 0.014, np.abs(rise)))

    # The eye lies in a soft dark ring. Nostrils on the tip of the snout.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (120, 128, 108), 0.62 * step(1.34, 1.14, socket) * (k > 1.6))
    for at_d, at_x in ((0.20, 0.10), (0.40, 0.17)):
        head = mix(head, (44, 48, 40), 0.80 * (np.hypot(d - at_d, x - at_x) < 0.026) * (k < 2.3))
    # The roof: a seam along its middle and one across, where the scales begin.
    roof = step(2.1, 1.7, k)
    head = mix(head, (54, 62, 50), 0.35 * roof * (x < 0.022) * (d > 0.45))
    head = mix(head, (54, 62, 50), 0.40 * roof * step(0.035, 0.015, np.abs(d - 1.60 + 0.35 * x)))
    return head * form(np.minimum(k, 6))[..., None]


def paint_jaw(attrs):
    """Silvery, with a dusky lip and a grey-green cloud towards the tip."""
    y, d, k = attrs[..., 1], attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [(208, 214, 196), (228, 233, 222), (240, 242, 234), (246, 245, 236), (248, 245, 236)])
    colour = mix(colour, (134, 146, 122), 0.60 * step(0.34, 0.04, d) * step(3.9, 2.4, k))
    colour = mix(colour, (150, 160, 142), 0.45 * step(0.16, 0.05, np.abs(k - 2.02)))
    colour = mix(colour, (104, 110, 92), 0.72 * (k < 1.13))
    return colour * np.interp(k, [1.0, 2.0, 3.0, 4.0], [1.04, 1.08, 1.10, 1.04])[..., None]


def paint_eye(attrs):
    """Large black pupil in a ring of gold, darker outside; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 194, 128), (196, 164, 90), (150, 124, 72)])
    colour = np.where((radius < 0.68)[..., None], (232, 188, 92), colour)
    colour = np.where((radius < 0.55)[..., None], (14, 15, 20), colour)
    colour = np.where((radius > 0.90)[..., None], (74, 72, 56), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.12)[..., None], (240, 242, 238), colour)
    return colour, radius <= 1.0


def within(p, q, outline):
    """Whether points lie inside a polygon."""
    outline = np.asarray(outline, float)
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def fin_colour(m, seed, thickness):
    """Olive grey membrane between pale rays, reddish towards the margin."""
    along = np.clip(m.along, 0, 1)
    colour = ramp(along, [0.0, 0.25, 0.65, 1.0], [(182, 178, 160), FIN, (180, 150, 132), FIN_RED])
    colour *= (1 + 0.10 * (noise(m.position * 16, along * 2, seed) - 0.5))[..., None]
    colour = mix(colour, (208, 194, 172), 0.52 * (m.ray < thickness) * np.interp(along, [0, 1], [1.0, 0.6]))
    return mix(colour, (112, 78, 72), 0.40 * step(0.90, 0.97, along))


def paint_long_fin(p, q, sheet, seed, up):
    """Dorsal and anal fin, with a fringed edge."""
    m = paintkit.FinMap(p, q, sheet.rays)
    base = (top if up else bot)(p)
    height = (q - base) if up else (base - q)
    colour = fin_colour(m, seed, 0.017)
    # The skin of the body runs out on the foot of the fin.
    skin = ramp(np.full(p.shape, 0.10 if up else 0.88), *HIND) if up else mix(ramp(np.full(p.shape, 0.92), *FRONT), ramp(np.full(p.shape, 0.92), *HIND), step(4.6, 9.6, p))
    colour = mix(colour, skin, 0.85 * step(0.07, 0.0, height))
    notch = m.inside & (m.along > 1 - 0.10 * np.sin(np.pi * m.across))
    outline = [*sheet.edge, (9.95, inner_of(sheet, 9.95)), *[(c, inner_of(sheet, c)) for c in sheet.columns[::-1][1:]]]
    return colour, within(p, q, outline) & ~notch


def inner_of(sheet, d):
    return float(np.interp(d, sheet.columns, sheet.inner))


def paint_caudal(p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    colour = fin_colour(m, 34, 0.018)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.014) & (m.along > 0.55) & m.inside
    colour = mix(colour, (208, 184, 164), 0.40 * twig)
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


def paint_pectoral(p, q, fin):
    """Pale olive, translucent looking, with a strong ivory first ray."""
    m = paintkit.FinMap(p, q, fin.rays)
    along = np.clip(m.along, 0, 1)
    colour = ramp(along, [0.0, 0.3, 1.0], [(226, 224, 202), (206, 204, 174), (176, 166, 136)])
    colour = mix(colour, (216, 210, 182), 0.50 * (m.ray < 0.016))
    colour = mix(colour, (228, 220, 190), 0.80 * step(0.10, 0.05, m.position))
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.06 * np.sin(np.pi * m.across))


def paint_pelvic(p, q, fin):
    """A small fin whose first rays trail as threads: between them the membrane ends early."""
    m = paintkit.FinMap(p, q, fin.rays)
    along = np.clip(m.along, 0, 1)
    colour = ramp(p, [0.0, 0.4, 1.7], [(222, 216, 198), (206, 196, 170), (190, 160, 140)])
    colour = mix(colour, (236, 228, 206), 0.45 * (m.ray < 0.014))
    web = m.inside & (along <= np.interp(m.position * 5, [0, 1, 2, 5], [0.34, 0.42, 0.92, 0.95]))
    thread = np.zeros(p.shape, bool)
    for base, tip in fin.rays[:2]:
        dist, t = paintkit.segment_distance(p, q, base, tip)
        thread |= (dist < np.interp(t, [0, 1], [0.022, 0.013])) & (t < 1)
    foot = within(p, q, [*fin.inner, *fin.rays[::-1, 0]])
    return colour, web | thread | foot


FIN_PAINTERS = {"dorsal": lambda p, q, fin: paint_long_fin(p, q, fin, 41, True), "anal": lambda p, q, fin: paint_long_fin(p, q, fin, 51, False),
                "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (214, 164, 158)), ("gills", (132, 122, 112)), ("lip", (150, 152, 130)), ("barbel", (138, 146, 124))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_paint, fin_alpha = painter(attrs[..., 0], attrs[..., 1], parts[name])
        colour[mask], alpha[mask] = fin_paint[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. A ribbon that swims in slow, supple waves just below the surface.

def long_fins(clip, function):
    """Moves both halves of the dorsal and of the anal fin alike, so that each stays one fin."""
    for bone, sign in (("dorsal_fin_2", 1), ("dorsal_fin_3", 1), ("anal_fin", -1), ("anal_fin_2", -1)):
        clip.rotate(bone, lambda phase, s=sign: (0, 0, s * function(phase)))


def animations():
    clips = {}

    # Hovering: the hind end weaves, the pectorals scull, and it breathes with closed lips.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.8, 0), ("rear", 2.6, 45), ("tail", 4.5, 105), ("caudal_fin", 7.0, 170)])
    long_fins(idle, lambda phase: 3.0 * animkit.sine(phase, 1, 100))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-3 + 11 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l), 0, s * 5 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.4 beats a second, the wave grows through the long hind half.
    swim = animkit.Clip(0.72, 20)
    animkit.yaw_wave(swim, [("body", -2.8, 0), ("rear", 7.5, 55), ("tail", 12.0, 115), ("caudal_fin", 14.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (10 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5 + 3 * animkit.sine(phase, 1, 40), 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    long_fins(swim, lambda phase: 3.0 * animkit.sine(phase, 1, 160))
    clips["swim"] = swim

    # Fleeing: 4.5 wide beats a second with the whole hind part, the paired fins on the body.
    dart = animkit.Clip(0.22, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 50), ("tail", 18.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (2, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 8, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two hard beats in which head and tail lift and slap back, then a
    # pause with a twitch.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.62 + 0.16 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 8 + 9 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (2, -19, 0))  # it lies under the fish
    flop.hold("pelvic_left", "rotation", (12, -8, 0))
    clips["flop"] = flop

    # Snapping up prey, played on top of the others: only the jaw moves, falling open like a drawbridge.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (38, 0, 0))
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
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
