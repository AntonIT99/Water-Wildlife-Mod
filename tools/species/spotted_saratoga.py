"""Spotted saratoga (Scleropages leichardti): model, texture and animations.

    python tools/species/spotted_saratoga.py            writes the three asset files
    python tools/species/spotted_saratoga.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the lower
jaw to the tip of the tail; the two barbels on the chin reach a little further. Lengths below are `d`, units behind
that tip; heights are `y` above the entity's origin, with the belly at 0.2. Proportions are measured from side views
of living fish: head to the edge of the gill cover 23 % of the total length, greatest depth 21 %, the eye 3.5 % wide and
7 % behind the snout, pelvic fins at 42 %, anal fin from 63 % and dorsal fin from 71 %, both ending at 83 %, stalk of the
tail 7.5 % deep.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "spotted_saratoga"
WIDTH, HEIGHT = 512, 256
DENSITY = 50        # texels per unit: a texel is about 1.25 mm of fish, one scale about 11 x 15 texels
EYE_DENSITY = 66
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.60, 2.040, 0.430, 0.480),
    (2.30, 2.105, 0.355, 0.510),
    (3.20, 2.165, 0.255, 0.525),
    (4.20, 2.190, 0.200, 0.515),
    (5.00, 2.175, 0.205, 0.475),
    (6.00, 2.120, 0.270, 0.400),
    (6.80, 2.025, 0.420, 0.315),
    (7.30, 1.915, 0.565, 0.250),
    (7.90, 1.720, 0.790, 0.175),
    (8.45, 1.625, 0.895, 0.115),
    (9.00, 1.625, 0.895, 0.115),
])
JOINTS = (4.90, 7.25, 8.45)     # body | rear | tail | caudal fin
AXIS = 1.26                     # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Flat sides between a broad back and a rounded belly.
FRONT_SHAPE = [(0.50, 0.026), (0.84, 0.100), (0.97, 0.250), (1.00, 0.47), (0.97, 0.69), (0.80, 0.860), (0.42, 0.968)]
TAIL_SHAPE = [(0.42, 0.035), (0.76, 0.125), (0.94, 0.280), (1.00, 0.49), (0.94, 0.70), (0.72, 0.865), (0.36, 0.960)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw, whose edge
# climbs to the tip of the snout. Between the third and the fourth point lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.050, 0.000, 1.765), (0.060, 0.095, 1.760), (0.090, 0.150, 1.735), (0.115, 0.178, 1.690), (0.120, 0.184, 1.655), (0.120, 0.174, 1.610),
     (0.100, 0.115, 1.625), (0.090, 0.058, 1.630), (0.085, 0.000, 1.635)],
    [(0.280, 0.000, 1.815), (0.280, 0.145, 1.806), (0.290, 0.225, 1.765), (0.300, 0.285, 1.600), (0.300, 0.295, 1.535), (0.300, 0.288, 1.465),
     (0.300, 0.190, 1.490), (0.300, 0.095, 1.500), (0.300, 0.000, 1.505)],
    [(0.480, 0.000, 1.857), (0.480, 0.195, 1.845), (0.480, 0.290, 1.800), (0.490, 0.358, 1.395), (0.500, 0.370, 1.347), (0.500, 0.355, 1.300),
     (0.500, 0.235, 1.330), (0.500, 0.118, 1.345), (0.500, 0.000, 1.350)],
    # corner of the mouth, behind the eye: the last points are the throat
    [(1.020, 0.000, 1.945), (1.020, 0.250, 1.932), (1.000, 0.372, 1.865), (1.000, 0.440, 1.340), (0.970, 0.458, 1.130), (0.920, 0.425, 0.970),
     (0.900, 0.345, 0.840), (0.900, 0.200, 0.775), (0.920, 0.000, 0.750)],
    # the cheek
    [(1.300, 0.000, 1.985), (1.300, 0.275, 1.970), (1.300, 0.408, 1.885), (1.300, 0.478, 1.380), (1.240, 0.494, 1.050), (1.120, 0.452, 0.820),
     (1.060, 0.355, 0.700), (1.040, 0.200, 0.645), (1.040, 0.000, 0.625)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.580, 0.000, 2.015), (1.580, 0.295, 1.998), (1.600, 0.434, 1.900), (1.620, 0.502, 1.420), (1.560, 0.517, 1.000), (1.420, 0.470, 0.730),
     (1.300, 0.362, 0.600), (1.240, 0.200, 0.545), (1.220, 0.000, 0.530)],
    # rear edge of the gill cover
    [(1.900, 0.000, 2.050), (1.920, 0.318, 2.030), (2.040, 0.458, 1.910), (2.260, 0.524, 1.450), (2.240, 0.534, 0.980), (2.040, 0.482, 0.660),
     (1.800, 0.368, 0.510), (1.640, 0.200, 0.445), (1.580, 0.000, 0.430)],
]
STEP = (0.0, 0.008, 0.030, 0.052, 0.058, 0.052, 0.032, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, which drops from the tip to a corner behind the eye."""
    return np.interp(d, [0.00, 0.12, 0.30, 0.50, 0.92], [1.71, 1.610, 1.465, 1.300, 0.970])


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
    end[:, 2] += (0.03, 0.08, 0.14, 0.19, 0.21, 0.19, 0.14, 0.08, 0.03)
    return [
        *head,
        shoulder,
        section([2.50, 2.50, 2.58, 2.76, 2.74, 2.60, 2.45, 2.34, 2.30]),
        section(3.30),
        section(4.15, 0.1),
        section(JOINTS[0], 0.2),
        section(6.05, 0.4),
        section(JOINTS[1], 0.7),
        section(7.90, 0.9),
        section(JOINTS[2], 1.0),
        end,
    ]


CORNER, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 15
EYE = dict(d=0.700, y=1.600, radius=0.170)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "anal": (3, 140), "dorsal": (148, 140), "caudal": (252, 140), "jaw": (330, 140), "pectoral": (395, 140), "pelvic": (395, 190),
          "eye": (455, 190), "mouth": (330, 226), "gills": (342, 226), "lip": (354, 226), "barbel": (366, 226)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the barbels


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outlines of the two fins far back, from the first ray to the last: rounded lobes whose hind corner reaches over the
# stalk of the tail, without touching the tail fin.
DORSAL_EDGE = [(6.92, 2.06), (7.14, 2.20), (7.45, 2.31), (7.80, 2.36), (8.15, 2.35), (8.42, 2.28), (8.56, 2.16), (8.52, 2.02), (8.34, 1.89), (8.02, 1.74)]
ANAL_EDGE = [(6.12, 0.22), (6.30, 0.00), (6.55, -0.17), (6.85, -0.27), (7.20, -0.29), (7.55, -0.21), (7.90, -0.04), (8.22, 0.18), (8.46, 0.40), (8.56, 0.56), (8.48, 0.68), (8.28, 0.76), (8.02, 0.80)]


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
    dorsal = [((b, float(top(b)) - 0.02), tuple(t)) for b, t in zip(np.linspace(6.84, 7.98, 18), along_contour(DORSAL_EDGE, 18))]
    anal = [((b, float(bot(b)) + 0.02), tuple(t)) for b, t in zip(np.linspace(6.04, 7.98, 27), along_contour(ANAL_EDGE, 27))]

    # Tail fin: a broad fan with a round hind edge, set apart from the two others by the bare stalk.
    half = [(8.62, 0.48), (8.90, 0.70), (9.12, 0.81), (9.31, 0.79), (9.47, 0.61), (9.57, 0.33), (9.60, 0.0)]
    contour = [(d, AXIS - h) for d, h in half] + [(d, AXIS + h) for d, h in half[-2::-1]]
    caudal = [((8.45, float(q)), tuple(tip)) for q, tip in zip(np.linspace(AXIS - 0.34, AXIS + 0.34, 19), along_contour(contour, 19))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is long, its first ray the longest and by far the strongest.
    pectoral_tips = along_contour([(2.02, 0.06), (1.90, -0.08), (1.60, -0.22), (1.26, -0.32), (0.92, -0.37), (0.60, -0.34)], 9)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.14, -0.14, 9), pectoral_tips)]
    pelvic_tips = along_contour([(0.88, 0.05), (0.80, -0.07), (0.62, -0.18), (0.38, -0.22)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 6), pelvic_tips)]
    return {
        "dorsal": Sheet(dorsal, DORSAL_EDGE, top, [6.80, JOINTS[1], 7.75, 8.25, 8.60], up=True),
        "anal": Sheet(anal, ANAL_EDGE, bot, [6.00, 6.35, 6.80, JOINTS[1], 7.75, 8.25, 8.60], up=False),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.03, embed=0.14),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], pad=0.03, embed=0.10),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.03, embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.415, 0.62, z(2.16)])
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.20, 0.27, z(4.02)])
PELVIC_ALONG = unit([0.20, -0.36, 0.91])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, how far its sides lie behind its middle, half width, height of the lip, height of
# the chin. It closes the mouth from the front like a drawbridge.
JAW = [(0.000, 0.080, 0.145, 1.700, 1.540), (0.130, 0.060, 0.235, 1.602, 1.345), (0.300, 0.020, 0.300, 1.464, 1.160), (0.520, 0.000, 0.358, 1.288, 0.980), (0.920, 0.000, 0.425, 0.970, 0.750),
       (1.150, 0.000, 0.360, 0.860, 0.680)]
# The short barbels of the right side: points on the way from the chin to the tip, and the thickness there.
BARBEL = [((0.060, 1.610, 0.03), 0.032), ((0.095, 1.640, -0.17), 0.022), ((0.140, 1.590, -0.36), 0.0)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.20, 0))
    body = model.bone("body", "root", (0, 1.20, z(2.9)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.93, z(0.93)))
    # The long fins stand on two bones each. Their halves turn about one line, so they stay together.
    dorsal_pivot, anal_pivot = float(top(JOINTS[1])), float(bot(JOINTS[1]))
    model.bone("dorsal_fin_2", "rear", (0, dorsal_pivot, z(6.84)))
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
                  mouth=CORNER, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back to the middle of the belly: dark olive, bronze green, silvery green to gold, cream.
FRONT = ([0.00, 0.08, 0.16, 0.25, 0.38, 0.55, 0.72, 0.86, 1.00],
         [(74, 78, 50), (86, 90, 58), (124, 130, 86), (174, 184, 138), (206, 220, 182), (224, 230, 188), (240, 230, 172), (248, 236, 188), (248, 240, 208)])
HIND = ([0.00, 0.09, 0.18, 0.30, 0.46, 0.66, 0.86, 1.00],
        [(76, 76, 48), (90, 90, 58), (128, 126, 82), (168, 168, 116), (200, 200, 146), (218, 210, 154), (226, 208, 156), (214, 192, 146)])
SHEEN, GOLD = (204, 236, 226), (240, 216, 134)
SPOT, SPOT_DARK = (216, 116, 68), (172, 88, 50)
FIN, FIN_EDGE, FIN_RAY = (122, 102, 64), (86, 70, 48), (190, 150, 90)
FLECK = (218, 122, 62)

# Length and height of a scale along the fish, and the height of the lateral line, on which row 0 lies.
SCALES = Profile(("length", "height", "line"), [(1.8, 0.225, 0.315, 1.18), (3.5, 0.232, 0.325, 1.16), (6.0, 0.198, 0.275, 1.18), (7.4, 0.158, 0.205, 1.23), (8.45, 0.130, 0.145, 1.26), (9.0, 0.130, 0.145, 1.26)])
FINE = np.linspace(0, LENGTH, 1921)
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
    """Lays the large scales over the ground colour: each brightens towards its middle, ends in a fine olive line and
    carries what names the fish, one or two red-orange spots before its hind edge, on the shoulder drawn out to a crescent."""
    edge, front, off, column, row = scales(d, across)
    chance, other = cell_random(column, row, 5), cell_random(column, row, 6)
    size = SCALES("height", d)
    middle = step(0.10, 0.36, edge) * step(0.95, 0.55, edge) * step(0.95, 0.35, np.abs(off))
    colour = colour * (1 + 0.09 * (chance - 0.5) + 0.07 * middle)[..., None]
    flank, belly = step(0.10, 0.26, t), step(0.97, 0.80, t)
    colour = mix(colour, SHEEN, 0.36 * flank * belly * step(0.55, 0.92, other))
    colour = mix(colour, GOLD, 0.28 * flank * belly * step(0.36, 0.08, other))
    line = step(0.14, 0.07, edge)
    colour = mix(colour, ramp(t, [0.0, 0.14, 0.27, 0.55, 0.80, 1.0], [(54, 56, 36), (66, 70, 44), (114, 122, 84), (148, 154, 112), (190, 178, 126), (222, 208, 168)]),
                 np.interp(t, [0, 0.2, 0.75, 1.0], [0.50, 0.62, 0.56, 0.30]) * line)
    colour = colour * (1 - 0.10 * step(0.16, 0.06, front) * (1 - line))[..., None]

    # The spots. Crisp in shape, strongest on the hind half, fading out below towards the pale belly.
    along = (edge - 0.36) * SCALES("length", d)
    down = off * size
    twin = cell_random(column, row, 8) < np.interp(d, [2.2, 4.0, 6.5], [0.05, 0.26, 0.16])
    shift = (cell_random(column, row, 9) - 0.5) * 0.18 * size
    round_ = np.hypot(along, down - shift) / (0.150 * size)
    pair = np.hypot(along / 0.115, (np.abs(down - 0.4 * shift) - 0.20 * size) / 0.115) / size
    crescent = np.maximum(np.abs(along - 0.02 + 4.5 * down ** 2) / (0.085 * size), np.abs(down) / (0.29 * size))
    shoulder = cell_random(column, row, 10) < np.interp(d, [2.4, 3.6, 5.2], [0.9, 0.55, 0.0])
    mark = np.where(twin, pair, np.where(shoulder, crescent, round_))
    strength = np.interp(t, [0.05, 0.16, 0.70, 0.86, 0.95], [0.40, 0.76, 0.76, 0.36, 0.0]) * np.interp(d, [2.2, 3.4, 5.2], [0.40, 0.66, 1.0])
    red = mix(np.broadcast_to(np.array(SPOT, float), colour.shape), SPOT_DARK, step(0.30, 0.12, t))
    return mix(colour, red, strength * (0.80 + 0.20 * chance) * step(1.12, 0.86, mark))


def ground(d, t):
    """Colour under the scales."""
    colour = mix(ramp(t, *FRONT), ramp(t, *HIND), step(3.6, 7.8, d))
    flank = step(0.18, 0.34, t) * step(0.98, 0.82, t)
    play = noise(d * 0.8 + 1.5 * t, t * 3.0 + 0.3 * d, 3)
    colour = mix(colour, SHEEN, 0.30 * flank * step(0.55, 0.90, play))
    return mix(colour, GOLD, 0.24 * flank * step(0.45, 0.12, play))


def form(k):
    """Form, painted softly and the same on both sides: it eases the steps between the facets and brightens the lower
    flank, which the game leaves in the dark."""
    return np.interp(k, [0.0, 1.0, 1.96, 2.04, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.90, 0.92, 0.94, 1.04, 1.02, 1.02, 1.05, 1.08, 1.07, 1.05])


def paint_skin(attrs):
    x, y, d, k, ring, t, across = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    colour = paint_scales(ground(d, t), d, t, across)
    # Lateral line: a short dash on every scale of its row.
    edge, _, off, _, row = scales(d, across)
    colour = mix(colour, (122, 128, 92), 0.22 * (row == 0) * (np.abs(off) < 0.07) * (edge > 0.55) * (edge < 0.95))
    colour *= form(k)[..., None]
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, FIN, 0.80 * step(8.50, 8.62, d))
    # Shadow under the edge of the gill cover, and the golden skin at the foot of the pectoral fin.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.30 * step(0.40, 0.02, behind) * step(0.4, 1.4, k) * step(7.6, 6.4, k))[..., None]
    colour = mix(colour, (226, 190, 112), 0.60 * step(1.0, 0.4, np.hypot((d - 2.28) / 0.26, (y - 0.62) / 0.20)) * (x > 0.2))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


HEAD_SIDE = ([0.40, 0.65, 0.95, 1.25, 1.50, 1.70, 1.84, 2.02],
             [(250, 242, 212), (248, 240, 200), (240, 240, 200), (228, 236, 202), (208, 218, 180), (170, 178, 132), (116, 120, 78), (80, 84, 54)])
CREASE = (112, 116, 82)
PREOPERCLE = [(1.50, 1.88), (1.63, 1.66), (1.64, 1.38), (1.57, 1.00), (1.42, 0.73), (1.28, 0.62)]


def line(d, y, points, half, soft=0.014):
    """Strength 0..1 of a line drawn on the head."""
    return step(half + soft, max(half - 0.008, 0), paintkit.polyline_distance(d, y, points)[0])


def carved(colour, d, y, points, half, strength=1.0):
    """A seam between two bones: a soft crease with a lit edge behind it."""
    colour = mix(colour, (246, 244, 218), 0.45 * strength * line(d - half - 0.020, y, points, half))
    return mix(colour, CREASE, 0.62 * strength * line(d, y, points, half))


def paint_head(x, y, d, k, ring, t):
    """Smooth plates, silvery green to gold, under a dark olive roof."""
    edge = np.interp(d, [0.10, 0.48, 1.00, 1.30, 1.60, 2.04], [1.735, 1.800, 1.865, 1.885, 1.900, 1.910])  # of the roof
    head = ramp(y - (edge - 1.80) * step(1.10, 1.65, y), *HEAD_SIDE)
    side = step(1.7, 2.1, k)
    play = noise(d * 2.4, y * 2.6, 9)
    head = mix(head, GOLD, 0.30 * side * step(0.50, 0.85, play))
    head = mix(head, SHEEN, 0.40 * side * step(0.46, 0.14, play))
    head *= (1 + 0.05 * (noise(d * 9, y * 9, 13) - 0.5))[..., None]
    lip = mouth(d)

    # The large plates of the cheek: one seam running back from the eye, one below it down to the corner of the mouth.
    for points, half, strength in (([(0.89, 1.56), (1.20, 1.47), (1.62, 1.46)], 0.010, 0.75), ([(0.82, 1.44), (0.98, 1.27), (1.20, 0.98), (1.30, 0.76)], 0.010, 0.70)):
        head = np.where((k > 1.9)[..., None], carved(head, d, y, points, half, strength), head)
    # The edge of the preopercle, and the round gill cover behind it with its pale golden margin.
    head = np.where((k > 1.9)[..., None], carved(head, d, y, PREOPERCLE, 0.014), head)
    cover = d > np.interp(y, [0.62, 0.73, 1.00, 1.38, 1.66, 1.88], [1.28, 1.42, 1.57, 1.64, 1.63, 1.50])
    dome = step(1.0, 0.1, np.hypot((d - 1.93) / 0.34, (y - 1.24) / 0.62))
    head = head * (1 + 0.07 * dome * cover)[..., None]
    head = np.where((k > 5.0)[..., None], carved(head, d, y, [(1.46, 0.80), (1.75, 0.76), (2.02, 0.80)], 0.009, 0.6), head)
    membrane = step(GILL_RING - 0.20, GILL_RING - 0.14, ring) * step(1.5, 2.2, k) * step(7.4, 6.6, k)
    head = mix(head, (232, 212, 148), 0.62 * membrane)
    head = mix(head, CREASE, 0.50 * step(0.07, 0.03, np.abs(ring - (GILL_RING - 0.22))) * step(1.6, 2.2, k) * step(7.2, 6.4, k))

    # Along the mouth runs the upper jawbone: a pale band between two dark lines, down to the corner.
    rise = (y - lip) * 0.78   # square to the edge, which slopes by about 38 degrees
    front = step(0.98, 0.88, d) * (k > 1.9) * (k < 5.6)
    head = mix(head, (222, 216, 176), 0.62 * front * step(0.105, 0.085, rise))
    head = mix(head, (104, 108, 74), 0.62 * front * step(0.022, 0.010, np.abs(rise - 0.112)) * step(1.72, 1.60, y))
    head = mix(head, (78, 78, 54), 0.76 * front * step(0.030, 0.014, np.abs(rise)))

    head = mix(head, (84, 86, 56), 0.70 * step(0.26, 0.04, d))

    # The eye lies in a soft dark ring. Nostrils on the tip of the snout.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (96, 102, 68), 0.62 * step(1.36, 1.14, socket) * (k > 1.6))
    for at_d, at_x in ((0.18, 0.11), (0.35, 0.18)):
        head = mix(head, (38, 40, 28), 0.80 * (np.hypot(d - at_d, x - at_x) < 0.026) * (k < 2.3))
    # The roof: a seam along its middle and one across, where the scales begin.
    roof = step(2.1, 1.7, k)
    head = mix(head, (50, 54, 34), 0.35 * roof * (x < 0.021) * (d > 0.42))
    head = mix(head, (50, 54, 34), 0.40 * roof * step(0.035, 0.015, np.abs(d - 1.62 + 0.30 * x)))
    return head * form(np.minimum(k, 6))[..., None]


def paint_jaw(attrs):
    """Pale gold, with a dusky lip and a dark olive cloud on the tip."""
    y, d, k = attrs[..., 1], attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [(196, 194, 148), (220, 216, 172), (236, 229, 190), (242, 235, 204), (244, 238, 212)])
    colour = mix(colour, (98, 102, 68), 0.70 * step(0.36, 0.04, d) * step(3.9, 2.2, k))
    colour = mix(colour, (146, 144, 102), 0.45 * step(0.16, 0.05, np.abs(k - 2.02)))
    colour = mix(colour, (88, 88, 60), 0.72 * (k < 1.15))
    return colour * np.interp(k, [1.0, 2.0, 3.0, 4.0], [1.04, 1.08, 1.10, 1.04])[..., None]


def paint_eye(attrs):
    """Black pupil in a broad ring of pale gold, darker outside; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(224, 208, 140), (212, 188, 108), (166, 144, 82)])
    colour = np.where((radius < 0.62)[..., None], (240, 212, 118), colour)
    colour = np.where((radius < 0.48)[..., None], (14, 15, 18), colour)
    colour = np.where((radius > 0.88)[..., None], (66, 64, 44), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.12)[..., None], (240, 242, 232), colour)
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
    """Dark olive brown membrane between amber rays, duskier towards the margin."""
    along = np.clip(m.along, 0, 1)
    colour = ramp(along, [0.0, 0.25, 0.65, 1.0], [(158, 134, 86), FIN, (112, 90, 58), FIN_EDGE])
    colour *= (1 + 0.10 * (noise(m.position * 16, along * 2, seed) - 0.5))[..., None]
    return mix(colour, FIN_RAY, 0.62 * (m.ray < thickness) * np.interp(along, [0, 0.7, 1], [1.0, 0.75, 0.45]))


def flecks(colour, m, rows, seed, reach, strength):
    """Reddish flecks on the membranes, in loose rows across the rays."""
    level = m.along * rows
    row = np.floor(level)
    fits = cell_random(m.cell, row, seed)
    spot = (np.abs(level - row - 0.5) < 0.27) & (np.abs(m.across - 0.5) * m.gap < 0.036) & (fits < reach) & (m.along < 0.90) & (m.along > 0.04)
    return mix(colour, FLECK, strength * spot * (0.75 + 0.25 * fits))


def paint_long_fin(p, q, sheet, seed, up):
    """Dorsal and anal fin, with a fringed edge."""
    m = paintkit.FinMap(p, q, sheet.rays)
    base = (top if up else bot)(p)
    height = (q - base) if up else (base - q)
    colour = flecks(fin_colour(m, seed, 0.014), m, 7 if up else 8, seed + 1, 0.34 if up else 0.46, 0.80)
    # The skin of the body runs out on the foot of the fin.
    skin = ramp(np.full(p.shape, 0.10 if up else 0.90), *HIND)
    colour = mix(colour, skin, 0.80 * step(0.07, 0.0, height) * (p < 8.02))
    notch = m.inside & (m.along > 1 - 0.045 * np.sin(np.pi * m.across))
    outline = [*sheet.edge, (7.96, inner_of(sheet, 7.96)), *[(c, inner_of(sheet, c)) for c in sheet.columns[::-1] if c < 7.96]]
    return colour, within(p, q, outline) & ~notch


def inner_of(sheet, d):
    return float(np.interp(d, sheet.columns, sheet.inner))


def paint_caudal(p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    colour = fin_colour(m, 34, 0.017)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.013) & (m.along > 0.50) & m.inside
    colour = mix(colour, FIN_RAY, 0.42 * twig)
    colour = flecks(colour, m, 8, 35, 0.22, 0.60 * (m.along < 0.55) * (np.abs(m.position - 0.5) > 0.06))
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.06 * np.sin(np.pi * m.across))


def paint_pectoral(p, q, fin):
    """Amber to reddish brown, with a strong pale first ray."""
    m = paintkit.FinMap(p, q, fin.rays)
    along = np.clip(m.along, 0, 1)
    colour = ramp(along, [0.0, 0.3, 1.0], [(238, 186, 106), (218, 156, 88), (176, 120, 74)])
    colour = mix(colour, (244, 194, 120), 0.55 * (m.ray < 0.017))
    colour = mix(colour, (246, 210, 146), 0.75 * step(0.12, 0.06, m.position))
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.06 * np.sin(np.pi * m.across))


def paint_pelvic(p, q, fin):
    m = paintkit.FinMap(p, q, fin.rays)
    along = np.clip(m.along, 0, 1)
    colour = ramp(along, [0.0, 0.4, 1.0], [(244, 208, 146), (222, 170, 106), (182, 130, 82)])
    colour = mix(colour, (246, 206, 140), 0.50 * (m.ray < 0.016))
    return colour, within(p, q, [*fin.inner, *fin.rays[::-1, 1]]) & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": lambda p, q, fin: paint_long_fin(p, q, fin, 41, True), "anal": lambda p, q, fin: paint_long_fin(p, q, fin, 51, False),
                "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 150, 136)), ("gills", (128, 98, 78)), ("lip", (116, 114, 80)), ("barbel", (142, 136, 98))):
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
# Animations. It patrols calmly below the surface, bending mostly in the hind half, and strikes with great force.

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

    # Cruising: 1.7 beats a second, the wave grows through the long hind half.
    swim = animkit.Clip(0.6, 20)
    animkit.yaw_wave(swim, [("body", -2.8, 0), ("rear", 7.5, 55), ("tail", 12.0, 115), ("caudal_fin", 14.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (10 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5 + 3 * animkit.sine(phase, 1, 40), 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    long_fins(swim, lambda phase: 3.0 * animkit.sine(phase, 1, 160))
    clips["swim"] = swim

    # Fleeing: 5 wide beats a second with the whole hind part, the paired fins on the body, the others lowered.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 50), ("tail", 18.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (2, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 8, 0))
    for bone in ("dorsal_fin_2", "dorsal_fin_3", "anal_fin", "anal_fin_2"):
        dart.hold(bone, "scale", (1, 0.8, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two hard beats in which head and tail lift and slap back, then a
    # pause with a twitch.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.57 + 0.16 * abs(curl(phase)), 0))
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
