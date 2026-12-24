"""Alligator gar (Atractosteus spatula): model, texture and animations.

    python tools/species/alligator_gar.py            writes the three asset files
    python tools/species/alligator_gar.py --layout   writes a texture that shows the layout instead

An adult of 180 cm total length at real size: 16 units to the block, so 28.8 units from the snout to the edge
of the tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the lowest point of the
fins less SHIFT, with the belly at 0.2. The outline and the fins are measured on a living fish photographed
exactly from the side: head 22 % of the total length and less than half of that the snout, greatest depth 16 %,
tail stalk 7 %, dorsal fin from 75 % and anal fin from 72 %. The widths are those of fish seen from above: the
trunk nearly round, the snout as broad as a duck's bill.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "alligator_gar"
WIDTH, HEIGHT = 512, 512
DENSITY = 24        # texels per unit on the trunk and the fins: a texel is about 2.5 mm of fish
HEAD_DENSITY = 34
EYE_DENSITY = 44
LENGTH = 28.8
SHIFT = 1.2         # the anal fin reaches this far below the belly line


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (5.40, 4.440, 1.640, 1.560),
    (6.20, 4.560, 1.420, 1.680),
    (7.00, 4.650, 1.190, 1.790),
    (8.60, 4.765, 0.870, 1.910),
    (11.00, 4.850, 0.540, 1.980),
    (14.00, 4.810, 0.310, 1.990),
    (17.20, 4.590, 0.215, 1.880),
    (19.40, 4.330, 0.200, 1.670),
    (20.90, 4.110, 0.240, 1.430),
    (21.90, 3.850, 0.560, 1.200),
    (22.70, 3.420, 0.850, 0.980),
    (23.60, 3.090, 0.930, 0.740),
    (24.80, 3.060, 0.820, 0.430),
    (26.50, 3.050, 0.880, 0.400),
])
JOINTS = (17.20, 23.60, 24.80)      # body | rear | tail | caudal fin
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.036), (0.73, 0.138), (0.94, 0.295), (1.00, 0.49), (0.96, 0.685), (0.76, 0.855), (0.41, 0.964)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
CORNER = 2.86   # corner of the mouth


def mouth(d):
    """Height of the gape: nearly level, rising a little under the hooked tip and towards the eye."""
    return np.interp(d, [0.0, 0.50, 1.25, 2.10, CORNER], [3.52, 3.450, 3.455, 3.480, 3.520])


def beak(d, w, crest, lip=None):
    """A ring of the upper jaw: a broad flat arch over the palate."""
    lip = float(mouth(d)) if lip is None else lip
    h = crest - lip
    return [(d, 0.0, crest), (d, 0.42 * w, crest - 0.03 * h), (d, 0.74 * w, crest - 0.16 * h), (d, 0.94 * w, crest - 0.42 * h), (d, w, crest - 0.74 * h), (d, 0.97 * w, lip),
            (d, 0.65 * w, lip), (d, 0.32 * w, lip), (d, 0.0, lip)]


# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 4 are the upper jaw.
# On rings 6 and 7 the flat between points 3 and 4 carries the eye.
HEAD = [
    beak(0.000, 0.360, 3.790, 3.525),
    beak(0.200, 0.660, 3.905, 3.440),
    beak(0.560, 0.770, 3.925, 3.430),
    beak(1.250, 0.760, 3.865),
    beak(2.100, 0.870, 3.860),
    # corner of the mouth: the last points are the lower jaw
    [(2.860, 0.000, 3.890), (2.860, 0.370, 3.885), (2.860, 0.680, 3.840), (2.860, 0.920, 3.740), (2.860, 1.025, 3.620), (2.860, 1.035, 3.520),
     (2.860, 0.980, 2.960), (2.860, 0.640, 2.490), (2.860, 0.000, 2.400)],
    # front and rear edge of the eye
    [(3.220, 0.000, 3.945), (3.220, 0.420, 3.940), (3.220, 0.780, 3.905), (3.220, 0.960, 3.845), (3.220, 1.120, 3.330), (3.220, 1.110, 3.180),
     (3.220, 1.000, 2.780), (3.220, 0.620, 2.410), (3.220, 0.000, 2.320)],
    [(3.900, 0.000, 4.090), (3.900, 0.480, 4.080), (3.900, 0.890, 4.030), (3.900, 1.130, 3.920), (3.900, 1.330, 3.330), (3.900, 1.320, 3.080),
     (3.900, 1.140, 2.580), (3.900, 0.670, 2.230), (3.900, 0.000, 2.150)],
    # edge of the preopercle, sweeping forward to the throat
    [(5.000, 0.000, 4.330), (5.020, 0.590, 4.305), (5.080, 1.100, 4.180), (5.140, 1.440, 3.850), (5.180, 1.580, 3.310), (5.140, 1.540, 2.840),
     (4.980, 1.270, 2.250), (4.780, 0.730, 1.930), (4.660, 0.000, 1.860)],
    # the gill cover: a dip behind the preopercle, then its rounded rear edge
    [(5.180, 0.000, 4.370), (5.200, 0.600, 4.345), (5.260, 1.110, 4.210), (5.320, 1.440, 3.870), (5.370, 1.575, 3.320), (5.330, 1.535, 2.830),
     (5.160, 1.270, 2.220), (4.940, 0.735, 1.890), (4.800, 0.000, 1.820)],
    [(5.720, 0.000, 4.490), (5.750, 0.650, 4.460), (5.880, 1.220, 4.300), (6.080, 1.620, 3.930), (6.260, 1.790, 3.330), (6.260, 1.750, 2.720),
     (6.020, 1.430, 2.050), (5.600, 0.810, 1.660), (5.340, 0.000, 1.590)],
]
STEP = (0.0, 0.016, 0.060, 0.110, 0.140, 0.140, 0.100, 0.035, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)])])


# The flesh of the tail ends slanting: it reaches further back at the top than at the bottom.
FLESH = [(25.62, 3.200), (25.76, 3.060), (25.80, 2.850), (25.74, 2.570), (25.62, 2.230), (25.46, 1.870), (25.28, 1.500), (25.08, 1.150), (24.94, 0.880)]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.016)], axis=1)
    return [
        *head,
        shoulder,
        section([6.90, 6.90, 6.95, 7.05, 7.12, 7.08, 6.90, 6.65, 6.50]),
        *(section(d) for d in (8.60, 11.00, 14.00, JOINTS[0], 19.40, 20.90, 21.90, 22.70, JOINTS[1], JOINTS[2])),
        np.array([(0.0, y, z(d)) for d, y in FLESH]),
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 10, 16, 21, 22
EYE = dict(d=3.550, y=3.640, radius=0.235)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.  The jaw stands lower by the breadth of its floor, which is not painted there.
LAYOUT = {"trunk": (4, 4), "head": (4, 186), "jaw": (232, 148), "teeth": (232, 257), "caudal": (232, 278), "dorsal": (344, 278), "anal": (344, 334),
          "pectoral": (4, 376), "pelvic": (100, 376), "eye": (344, 400), "mouth": (360, 186), "gills": (400, 186)}
PATCH = 6           # side of the plain patch for the gill slit
LINING = (32, 12)   # the inside of the mouth: along the jaw, and from its middle to its edge
TOOTH = (0.150, 0.235)  # how far the teeth stand out of the upper and of the lower lip
TEETH = 7           # height of a strip of them on the texture; the lower row lies under the upper one


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in two pieces, parted at the gill slit: the head, drawn finer, and the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=WIDEST)
        for part, name, density in ((slice(0, GILL_RING + 1), "head", HEAD_DENSITY), (slice(GILL_RING + 1, None), "trunk", DENSITY)):
            flat = np.stack(self.flat[part]) * density / DENSITY
            shift = np.array(LAYOUT[name]) - flat.reshape(-1, 2).min(axis=0)
            self.flat[part] = list(flat + shift)
            self.__dict__[f"{name}_size"] = np.ptp(flat.reshape(-1, 2), axis=0)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(21.70, 23.45, 10)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(22.30, 4.14), (22.85, 4.36), (23.45, 4.54), (24.05, 4.62), (24.50, 4.56), (24.86, 4.32), (25.02, 3.94), (24.96, 3.58), (24.76, 3.28)], 10))]
    bases = np.linspace(20.70, 22.62, 10)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(21.40, -0.12), (22.10, -0.58), (22.80, -0.96), (23.40, -1.14), (23.74, -1.06), (23.94, -0.76), (23.96, -0.36), (23.78, 0.10), (23.42, 0.50)], 10))]

    # Tail fin: a rounded paddle on a slanting base, which reaches further back above.
    flesh = np.array(FLESH)[:, ::-1]
    base_y = np.linspace(3.13, 0.95, 15)
    base = [(float(np.interp(y, flesh[::-1, 0], flesh[::-1, 1])) - 0.10, y) for y in base_y]
    caudal = [(b, tuple(t)) for b, t in zip(base, along_contour(
        [(25.92, 3.44), (26.40, 3.72), (27.00, 3.92), (27.50, 3.98), (27.98, 3.90), (28.34, 3.52), (28.64, 2.90), (28.78, 2.20), (28.78, 1.50), (28.60, 0.86),
         (28.26, 0.28), (27.80, -0.16), (27.32, -0.34), (26.74, -0.24), (26.10, 0.00), (25.50, 0.30), (25.05, 0.58)], 15))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(1.55, 0.60), (2.12, 0.72), (2.54, 0.62), (2.76, 0.26), (2.74, -0.20), (2.52, -0.64), (2.08, -0.94), (1.46, -0.92)], 10)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.23, -0.23, 10), pectoral_tips)]
    pelvic_tips = along_contour([(1.60, 0.44), (2.10, 0.50), (2.46, 0.38), (2.60, 0.08), (2.52, -0.30), (2.24, -0.62), (1.80, -0.78), (1.30, -0.72)], 10)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.21, -0.21, 10), pelvic_tips)]
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal[::-1], [0, 3, 6, 9], embed=0.24),
        "anal": Fin(anal[::-1], [0, 3, 6, 9], embed=0.24),
        "caudal": Fin(caudal[::-1], [0, 2, 4, 7, 10, 12, 14], embed=0.28),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.20),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], embed=0.20),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.250, 1.860, z(6.75)])
PECTORAL_ALONG = unit([0.52, -0.62, 0.66])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.980, 0.640, z(13.10)])
PELVIC_ALONG = unit([0.42, -0.40, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It lies behind the hooked tip
# and is a hair narrower than the upper jaw, whose teeth stand in front of its lip.
JAW = [(0.140, 0.440, 3.462, 3.200), (0.560, 0.690, 3.435, 3.030), (1.250, 0.705, 3.445, 2.820), (2.100, 0.820, 3.470, 2.590), (2.900, 1.010, 3.515, 2.410)]
JAW_PIVOT = np.array([0.0, 3.360, z(3.05)])
GAPE = 30


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.50, 0))
    body = model.bone("body", "root", (0, 2.50, z(11.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, top(21.70), z(21.70)))
    model.bone("anal_fin", "rear", (0, bot(20.70), z(20.70)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = SplitLoft()

    def gills(count=4):
        px, py = LAYOUT["gills"]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def lining(points):
        """The inside of the mouth: along it by the length, across it from the middle to the teeth."""
        px, py = LAYOUT["mouth"]
        wide = max(abs(p[0]) for p in points)
        return [(px + 1 + np.clip((p[2] - z(0)) / 3.0, 0, 1) * (LINING[0] - 2), py + 1 + abs(p[0]) / wide * (LINING[1] - 2)) for p in points]

    def axis(i, points):
        """The middle of the body at this ring: the snout lies higher than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 5 and k >= LIP:          # the palate is flat, one strip to each side; the back of the mouth stands upright behind the jaw
            behind = loft.rings[i + 1]
            if k == LIP:
                edge, centre = behind[LIP], behind[LIP] * (0, 1, 1)
                corners = [p * (side, 1, 1) for p in (loft.rings[i][LIP], edge, centre, loft.rings[i][POINTS - 1])]
                mesh.add(corners, lining(corners), outward=(0, -1, 0), island="mouth")
                if i == 4:
                    for corners in ((edge, behind[6], behind[7], behind[8]), (edge, behind[8], centre)):
                        mesh.add([p * (side, 1, 1) for p in corners], gills(len(corners)), outward=(0, 0, -1), island="gills")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, flat, inside=axis(i, points), island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4), (0, 4, 5, 8)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="head", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It shows the skin that lies over it.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.10 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.84, 0.92, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][k + 1], loft.flat[index][k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # Lower jaw: a broad trough of its own, so that the mouth can open. Its floor rises to a tongue.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.02, z(d)), (w, lip, z(d)), (0.94 * w, chin + 0.45 * depth, z(d)), (0.64 * w, chin + 0.08 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], HEAD_DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, lining(points), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        front = [chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 4)]
        jaw.add(front, [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in (0, 1, 2, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Teeth: strips cut out by the alpha of the texture. The upper row bites over the lower lip; the lower row
    # stands inside the closed mouth and shows once the jaw opens.
    def teeth(mesh, line, way, row):
        def corners(places, tall):
            v = LAYOUT["teeth"][1] + row * (TEETH + 1)
            return [((LAYOUT["teeth"][0] + (d - 0.14) * HEAD_DENSITY, v + TEETH * low), (x, y + way * tall * low)) for d, x, y, low in places]
        for (d0, w0, y0), (d1, w1, y1) in zip(line, line[1:]):
            for side in (1, -1):
                made = corners([(d0, w0, y0, 0), (d1, w1, y1, 0), (d1, w1, y1, 1), (d0, w0, y0, 1)], TOOTH[row])
                mesh.add([(side * x, y, z(d)) for (_, (x, y)), d in zip(made, (d0, d1, d1, d0))], [uv for uv, _ in made], outward=(side, 0, 0), island="teeth")
        # across the front of the jaw
        d, w, y = line[0]
        made = corners([(0.60, -w, y, 0), (0.60 + 2 * w, w, y, 0), (0.60 + 2 * w, w, y, 1), (0.60, -w, y, 1)], TOOTH[row])
        mesh.add([(x, y, z(d)) for _, (x, y) in made], [uv for uv, _ in made], outward=(0, 0, -1), island="teeth")
    lips = loft.rings[1:6]
    upper = [(d, float(np.interp(z(d), [r[LIP][2] for r in lips], [r[LIP][0] for r in lips])) - 0.004, float(np.interp(z(d), [r[LIP][2] for r in lips], [r[LIP][1] for r in lips])) + 0.008)
             for d in (0.24, 0.56, 1.25, 2.10, 2.78)]
    teeth(body, upper, -1, 0)
    teeth(jaw, [(d + 0.03 * (i == 0), w - 0.05, lip - 0.01) for i, (d, w, lip, _) in enumerate(JAW)], 1, 1)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((6, 3), (7, 3), (7, 4), (6, 4))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.065) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=5, lip=LIP, eye=eye, tolerance=FAR)
    head = model.far["body"].faces
    for face in head:  # add_far paints the lower jaw like the throat; the snout needs its own dark gape to look the same from afar
        if all(p[2] < z(CORNER) + 1e-6 and p[1] < mouth(p[2] - z(0)) + 0.01 for p in face.points):
            face.uvs = [tuple(chin_corner + ((max(p[2], z(0.30))) * HEAD_DENSITY, (0.4 * (mouth(p[2] - z(0)) - p[1]) - p[1]) * HEAD_DENSITY)) for p in face.points]
    model.add_far(loft, np.zeros(2), {"body": (GILL_RING + 1, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=[], keep=("caudal",), without=("jaw",), tolerance=FAR)
    for face in model.far["body"].faces:  # the shoulder slips a little under the gill cover, or water would show between them
        face.points = [(0.96 * px, 2.9 + 0.97 * (py - 2.9), pz - 0.25) if pz < z(6.45) else (px, py, pz) for px, py, pz in face.points]
    model.far["body"].faces += head

    # Everything above is drawn with the belly at 0.2; lift it so that the tips of the fins are at the ground.
    for bone in model.bones.values():
        bone.pivot = (bone.pivot[0], bone.pivot[1] + SHIFT, bone.pivot[2])
    every = [face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces]
    for face in {id(face): face for face in every}.values():  # both versions share some faces
        face.points = [(px, py + SHIFT, pz) for px, py, pz in face.points]
    return model, parts


FAR = 0.0105     # how far the simple skin may differ from the full one, as a share of the length


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.22, 0.34, 0.46, 0.58, 0.68, 0.78, 0.88, 1.00],
                 [(70, 65, 44), (78, 73, 49), (92, 87, 58), (122, 115, 78), (155, 146, 103), (187, 177, 131), (210, 201, 156), (225, 218, 176), (232, 225, 184), (236, 228, 191)])
CROWN_TO_THROAT = ([0.00, 0.16, 0.32, 0.46, 0.58, 0.70, 0.84, 1.00],
                   [(82, 75, 51), (88, 81, 55), (104, 96, 66), (134, 124, 86), (170, 159, 115), (204, 194, 150), (225, 217, 178), (233, 227, 196)])
DARK = (38, 34, 24)
# How each facet is lifted or lowered, from the back (0) to the belly (8). On either side of an edge the two values
# make up for the light the game gives to the one facet and not to the other, averaged over all headings.
EASING_AT = [0.0, 0.6, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0]
EASING = [0.92, 0.97, 0.98, 1.02, 0.95, 1.11, 1.06, 1.13, 0.90, 1.20, 1.16, 1.09, 1.07]


def unclipped(colour, limit=250):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


SCALE_DOWN, SCALE_UP = (4, 6), (7, -3)  # texels: the sides of a scale, one running down and back, one gently up and back


def paint_trunk(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Scales: a lattice of diamonds in whole texels, so that all of them look alike. `a` runs along a scale's
    # steep side, `b` along its long one.
    (dx, dy), (ux, uy) = SCALE_DOWN, SCALE_UP
    area = dx * uy - dy * ux
    a, b = (xs * uy - ys * ux) / area, (ys * dx - xs * dy) / area
    ca, cb = np.floor(a + 1e-6), np.floor(b + 1e-6)
    fa, fb = a - ca, b - cb
    centre_x = np.clip(np.rint((ca + 0.5) * dx + (cb + 0.5) * ux).astype(int), 0, WIDTH - 1)
    centre_y = np.clip(np.rint((ca + 0.5) * dy + (cb + 0.5) * uy).astype(int), 0, HEIGHT - 1)
    whole = mask[centre_y, centre_x]
    scale_d, scale_t = np.where(whole, d[centre_y, centre_x], d), np.where(whole, t[centre_y, centre_x], t)

    # Ground: olive-brown back, paler flank, yellowish white belly, the border between them following the scales.
    wave = 0.075 * (noise(scale_d * 0.8, scale_t * 3, 1) - 0.5)
    colour = ramp(np.clip(0.5 * t + 0.5 * scale_t + wave * step(0.25, 0.5, t), 0, 1), *BACK_TO_BELLY)
    # the tail is dark all round
    colour = mix(colour, (92, 86, 58), 0.55 * step(20.5, 24.5, d) * np.maximum(step(1.0, 0.72, t), step(23.4, 24.8, d)))
    cloud = noise(d * 0.7 + t * 2, t * 3.4, 3)
    colour = mix(colour, (72, 66, 42), 0.26 * step(0.50, 0.85, cloud) * step(0.62, 0.40, t))
    colour = mix(colour, (196, 186, 130), 0.18 * step(0.50, 0.20, cloud) * step(0.18, 0.34, t) * step(0.72, 0.56, t))
    colour = unclipped(colour * np.interp(k, EASING_AT, EASING)[..., None])

    # Each scale is a plate of bone: a groove along its front and upper sides, a lit rim along its hind ones.
    chance = paintkit.cell_random(ca, cb, 5)
    strength = np.interp(t, [0.0, 0.10, 0.55, 0.74, 0.90, 1.0], [0.85, 1.0, 1.0, 0.75, 0.50, 0.35])
    colour *= (1 + strength * 0.13 * (chance - 0.5))[..., None]
    shadow = (fb < 0.14) | (fa < 0.15)
    edge = ~shadow & ((fb > 0.84) | (fa > 0.84))
    colour *= (1 - 0.22 * strength * shadow)[..., None]
    colour *= (1 - 0.05 * strength * ((fa + fb) < 0.75) * ~shadow)[..., None]
    colour = mix(colour, mix(colour * 1.20, (224, 212, 158), 0.15), 0.62 * strength * edge)

    # Where fins stand on the body.
    colour *= (1 - 0.22 * (t < 0.018) * (d > 21.6) * (d < 23.6))[..., None]
    # The caudal fin's base.
    colour = mix(colour, (78, 70, 46), 0.80 * step(FIRST_CAUDAL - 0.6, FIRST_CAUDAL + 0.7, ring))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.45 * step(0.30, 0.04, behind) * step(0.4, 1.4, k) * step(7.8, 6.6, k))[..., None]
    return unclipped(colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


PREOPERCLE_EDGE = [(5.06, 4.20), (5.23, 3.86), (5.27, 3.31), (5.23, 2.84), (5.07, 2.24), (4.86, 1.92)]


def paint_head(mask, attrs):
    """Olive-brown crown and snout, finely sculptured bony plates on the cheek, pale throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    head = ramp(t + 0.07 * (noise(d * 3, t * 7, 11) - 0.5), *CROWN_TO_THROAT)
    # the snout: brown above, with a paler fleshy lip
    over = np.clip((y - mouth(d)) / np.interp(d, [0.0, 0.56, 1.25, 2.1, CORNER, 3.2], [0.34, 0.47, 0.41, 0.38, 0.37, 0.42]), 0, 1)
    beak_colour = ramp(over, [0.0, 0.14, 0.26, 0.55, 1.0], [(184, 170, 124), (164, 151, 107), (122, 112, 76), (98, 90, 60), (84, 77, 52)])
    beak_colour = mix(beak_colour, (64, 57, 37), 0.30 * step(0.50, 0.72, noise(d * 3.1, 0.3 + x * 3, 12)) * step(0.25, 0.5, over))
    head = np.where((ring < 4.5)[..., None], beak_colour, mix(head, beak_colour, step(6.2, 4.5, ring) * (y > mouth(d))))

    # Bone: wrinkled ridges that radiate on the plates, and a fine grain.
    ridge = np.sin(9 * np.hypot(d - 4.1, (y - 3.5) * 1.3) * 2.2 + 5 * noise(d * 2.4, y * 2.4, 19))
    bony = step(3.6, 4.2, d) * step(0.94, 0.80, t)
    head *= (1 + 0.055 * ridge * bony + 0.10 * (noise(d * 7, t * 24, 13) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 14) - 0.5))[..., None]

    # Form, lifted against the dim light on the flanks.
    lift = np.interp(k, [0.0, 1.0, 2.0, 2.95, 3.05, 3.97, 4.03, 4.97, 5.03, 6.0, 8.0], [0.95, 0.98, 1.0, 0.95, 1.12, 1.08, 1.13, 0.95, 1.18, 1.12, 1.04])
    # The facet behind the corner of the mouth looks forward and catches more light than those around it.
    facet = step(6.10, 5.92, k) * step(4.94, 5.02, k) * step(6.08, 5.96, ring) * (ring > 5)
    lift += facet * (1.02 - lift)
    cover = d > np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    head = mix(head, (206, 194, 142), 0.22 * cover * step(1.0, 0.2, np.hypot((d - 5.75) / 0.42, (y - 3.05) / 0.75)))
    head = mix(head, (196, 184, 134), 0.20 * step(1.0, 0.2, np.hypot((d - 4.45) / 0.55, (y - 3.05) / 0.45)))
    # dusky smudge behind the eye, small flecks on the crown
    head = mix(head, (58, 51, 33), 0.42 * step(1.1, 0.4, np.hypot((d - 4.30) / 0.75, (y - 3.62) / 0.26) + 0.7 * (noise(d * 4, y * 6, 15) - 0.5)) * (k > 1.6))
    head = mix(head, (58, 51, 33), 0.30 * step(0.62, 0.80, noise(d * 4, x * 5 + 3, 16)) * (k < 2.4) * step(3.0, 3.6, d))

    # Plates: sutures on the cheek and the crown, the preopercle with a pale rim and a crease behind it.
    seams = np.maximum.reduce([line(d, y, points, 0.012) for points in (
        [(3.95, 3.98), (4.50, 3.98), (5.10, 4.05)], [(4.25, 3.90), (4.32, 3.20), (4.12, 2.60)], [(4.00, 2.95), (4.60, 2.80), (5.18, 2.86)], [(5.32, 2.70), (5.75, 2.52), (6.12, 2.42)])])
    head *= (1 - 0.17 * seams * (k > 1.8))[..., None]
    head *= (1 - 0.15 * step(0.045, 0.015, np.abs(x - 0.42 - 0.08 * np.sin(d * 4))) * (d > 3.4) * (k < 2))[..., None]
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    side = (k > 1.7) & (k < 7.4)
    head = mix(head, (204, 192, 142), 0.32 * side * ~cover * step(0.075, 0.03, crease))
    head *= (1 - 0.42 * side * cover * step(0.10, 0.02, crease))[..., None]
    head = mix(head, (204, 192, 142), 0.42 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(1.2, 2.2, k) * step(7.6, 6.8, k))

    # The corner of the mouth: the colours of the lower jaw run on behind it, and a fold leads to the eye.
    below = step(3.70, 2.90, d) * (y < mouth(d) + 0.02) * (ring >= 5) * step(5.0, 5.3, k)
    head = mix(head, jaw_ramp(np.clip(k - 4, 1, 4)), below)
    head = mix(head, (48, 36, 26), 0.80 * line(d, y, [(2.70, 3.515), (3.02, 3.50), (3.22, 3.42)], 0.022))
    head = mix(head, (188, 174, 126), 0.40 * line(d, y, [(1.90, 3.66), (2.86, 3.68), (3.14, 3.70)], 0.015) * (ring > 3) * (k > 2))
    head = mix(head, (66, 48, 34), 0.60 * (ring < 5) * (d > 0.3) * (y < mouth(d) + 0.022) * (k > 4))

    # Nostrils at the tip. The eye sits in a dusky ring.
    head = mix(head, (138, 126, 88), 0.40 * step(0.50, 0.25, d) * (k > 1.5))
    head = mix(head, (34, 28, 20), 0.90 * (np.hypot((d - 0.34) / 0.060, (x - 0.36) / 0.055) < 1) * (k < 3))
    head = unclipped(head * lift[..., None])
    head = mix(head, (60, 53, 35), 0.55 * step(1.55, 1.05, np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]) * (k > 2.4))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.30, 1.7, 2.2, 3.0, 4.0], [(148, 134, 94), (158, 146, 104), (182, 172, 128), (206, 198, 153), (226, 219, 182), (233, 227, 196)])


def paint_jaw(attrs):
    """Dark along the gape, where the teeth of the upper jaw lie over it, brownish below, pale underneath."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour *= (1 + 0.12 * (noise(d * 6, k * 4, 7) - 0.5))[..., None]
    colour = mix(colour, (92, 82, 54), 0.40 * step(0.50, 0.72, noise(d * 2.8, k * 1.6, 6)) * step(3.0, 2.0, k) * step(2.7, 1.8, d))
    lip = np.interp(d, [r[0] for r in JAW], [r[2] for r in JAW])
    colour = mix(colour, (62, 44, 32), 0.88 * step(0.17, 0.11, lip - y) * step(2.96, 2.80, d))
    colour *= (1 - 0.10 * step(0.05, 0.02, np.abs(k - 2.25)))[..., None]
    # the tip looks forward into the light; brown like the snout above it, it does not shine out
    return mix(colour, (136, 122, 86), 0.75 * step(0.42, 0.26, d))


def paint_teeth():
    """Fangs, long and short ones in turn, broad at the lip: the upper row above, the taller lower row beneath it."""
    length = int(np.ceil((JAW[-1][0] - 0.14) * HEAD_DENSITY)) + 1
    colour, alpha = np.zeros((2 * TEETH + 1, length, 3)), np.zeros((2 * TEETH + 1, length), bool)
    colour[:] = (243, 238, 218)
    for row, lengths in enumerate(((6, 3, 5, 3), (7, 4, 6, 3))):
        start = row * (TEETH + 1)
        for i, column in enumerate(range(1, length - 2, 4)):
            for depth in range(lengths[i % 4]):
                # from the foot at the lip to the point
                alpha[start + depth, column:column + (3 if depth < 1 else 2 if depth < lengths[i % 4] - 2 else 1)] = True
        colour[start] = (212, 178, 150)
        colour[start + 1] = (232, 220, 192)
    return colour, alpha


def paint_lining():
    """The inside of the mouth, pale at the lips and along the teeth, dark red in the throat."""
    v, u = np.mgrid[0:LINING[1], 0:LINING[0]]
    colour = ramp(u / (LINING[0] - 1), [0, 0.20, 0.55, 0.85, 1.0], [(196, 180, 144), (222, 188, 166), (206, 156, 138), (148, 92, 80), (92, 52, 46)])
    colour = mix(colour, (232, 212, 188), 0.55 * step(0.60, 0.95, v / (LINING[1] - 1)) * step(1.0, 0.6, u / LINING[0]))
    return colour * (1 - 0.10 * (np.abs(v / (LINING[1] - 1) - 0.52) < 0.06))[..., None]


def paint_eye(attrs):
    """Dull brassy iris that darkens outwards and above, large black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(176, 158, 100), (158, 138, 82), (118, 102, 60)])
    colour = mix(colour, (66, 56, 36), 0.65 * step(0.60, 1.0, radius + 0.12 * b))
    colour = np.where((radius < 0.52)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.90)[..., None], (42, 36, 25), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.115)[..., None], (240, 240, 230), colour)
    return colour, np.ones(radius.shape, bool)


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.020):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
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


def rounded(m, depth=0.020):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


# The few dark spots of the hind fins: place across the fin (0 at the last ray, 1 at the first), place along the rays,
# half length across and along.
CAUDAL_SPOTS = [(0.90, 0.62, 0.030, 0.075), (0.80, 0.42, 0.030, 0.065), (0.74, 0.74, 0.034, 0.085), (0.64, 0.50, 0.030, 0.070), (0.57, 0.80, 0.032, 0.075), (0.49, 0.40, 0.030, 0.070),
                (0.43, 0.66, 0.034, 0.085), (0.33, 0.48, 0.030, 0.070), (0.28, 0.80, 0.032, 0.080), (0.19, 0.58, 0.030, 0.080), (0.10, 0.76, 0.028, 0.070)]
DORSAL_SPOTS = [(0.80, 0.66, 0.060, 0.090), (0.58, 0.44, 0.055, 0.080), (0.50, 0.78, 0.060, 0.090), (0.28, 0.58, 0.055, 0.090), (0.14, 0.82, 0.045, 0.070)]
ANAL_SPOTS = [(0.80, 0.56, 0.055, 0.080), (0.64, 0.80, 0.055, 0.080), (0.52, 0.46, 0.055, 0.080), (0.34, 0.70, 0.055, 0.085), (0.18, 0.48, 0.050, 0.075)]


def paint_midline_fin(m, spots, seed, depth=0.020):
    """Dorsal, anal and tail fin: dark brown, with paler rays that warm towards the edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.90, 1.0], [(86, 78, 52), (98, 87, 58), (118, 101, 66), (138, 114, 74), (150, 126, 84)])
    colour *= (1 + 0.14 * (noise(m.position * 14, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (182, 152, 102), 0.55)
    ragged = 0.35 * (noise(m.position * 36, m.along * 14, seed + 1) - 0.5)
    for at, along, across, reach in spots:
        colour = mix(colour, (40, 34, 24), 0.80 * step(1.15, 0.85, np.hypot((m.position - at) / (0.8 * across), (m.along - along) / (0.85 * reach)) + ragged))
    rim = np.minimum(m.position, 1 - m.position)
    colour = mix(colour, (78, 68, 44), 0.55 * step(0.035, 0.015, rim) * (m.along > 0.1))
    return colour, rounded(m, depth)


def paint_caudal(m):
    """The scales of the tail run on over the base of the fin, furthest along its upper side, and fade out between the rays."""
    colour, alpha = paint_midline_fin(m, CAUDAL_SPOTS, 31, 0.014)
    flesh = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(112, 104, 72), (98, 90, 61), (86, 79, 53), (80, 73, 49)])
    a, b = m.along * 11 + m.position * 9, m.along * 11 - m.position * 9
    flesh *= (1.04 - 0.18 * ((a % 1 < 0.22) | (b % 1 < 0.22)))[..., None]
    reach = np.interp(m.position, [0.0, 0.25, 0.55, 0.80, 1.0], [0.08, 0.12, 0.18, 0.26, 0.38]) + 0.10 * (paintkit.cell_random(m.cell, 3, 33) - 0.5)
    return mix(colour, flesh, step(reach + 0.10, reach - 0.10, m.along)), alpha


def paint_paired(m, seed):
    """Pectoral and pelvic fins: plain brown without spots, a little paler and warmer towards the edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.60, 0.88, 1.0], [(112, 103, 72), (108, 97, 66), (120, 105, 70), (138, 116, 78), (156, 132, 90)])
    colour *= (1 + 0.10 * (noise(m.position * 12, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (170, 146, 100), 0.42)
    colour = mix(colour, (84, 74, 49), 0.55 * step(0.07, 0.03, m.position))
    return colour, rounded(m)


FIN_PAINTERS = {"dorsal": lambda m: paint_midline_fin(m, DORSAL_SPOTS, 41), "anal": lambda m: paint_midline_fin(m, ANAL_SPOTS, 51), "caudal": paint_caudal,
                "pectoral": lambda m: paint_paired(m, 61), "pelvic": lambda m: paint_paired(m, 71)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, picture in (("mouth", paint_lining()), ("gills", np.full((PATCH, PATCH, 3), (64, 44, 34), float))):
        px, py = LAYOUT[name]
        tall, wide = picture.shape[:2]
        colour[py:py + tall, px:px + wide], alpha[py:py + tall, px:px + wide] = picture, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    teeth, teeth_alpha = paint_teeth()
    px, py = LAYOUT["teeth"]
    area = slice(py, py + teeth.shape[0]), slice(px, px + teeth.shape[1])
    colour[area], alpha[area] = teeth, teeth_alpha
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hanging in the water like a log: only the pectoral fins scull and the fins at the rear ripple.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("rear", 0.4, 0), ("tail", 0.9, 70)])
    idle.rotate("caudal_fin", lambda phase: (0, 2.8 * animkit.sine(phase, 1, 150), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 0), 2.5 * animkit.sine(phase, 1, 70)))
    idle.rotate("anal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 150), -2.5 * animkit.sine(phase, 1, 220)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l + 80), s * (-2 + 7 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (1.5 * animkit.sine(phase, 1, l), 0, s * 2 * animkit.sine(phase, 1, l + 60)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.4 lengths a second: a slow beat of 1.5 s. The armoured front half stays stiff, the tail does the work.
    swim = animkit.Clip(1.5, 30)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 4.5, 40), ("tail", 8.5, 95), ("caudal_fin", 10.5, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (12 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 6))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * 5, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 130)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 130)))
    clips["swim"] = swim

    # The burst: heavier and slower than in smaller fish. The trunk bends little, the rear half whips, the paired fins lie on the body.
    dart = animkit.Clip(0.25, 12)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 11.0, 40), ("tail", 16.0, 95), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (24, sign * 24, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 18, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.80, 1)).hold("dorsal_fin_2", "rotation", (-6, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch.
    flop = animkit.Clip(2.2, 44)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 0.55 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 14 + 10 * max(0.0, curl(phase)), 0))
    # the fins underneath are pressed flat between the fish and the ground
    flop.hold("pectoral_left", "rotation", (24, -24, -4)).hold("pelvic_left", "rotation", (14, -18, 0))
    clips["flop"] = flop

    # Snapping at and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_HEIGHT = 2.00 - (2.50 + SHIFT)     # lying on its side the fish rests on its flank, a half width under its axis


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
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {sum(len(mesh.faces) for mesh in fish.far.values())} far faces replace {replaced}")
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        skin = SplitLoft()
        print("head", skin.head_size, "trunk", skin.trunk_size, "eye", EYE_SIZE)
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
