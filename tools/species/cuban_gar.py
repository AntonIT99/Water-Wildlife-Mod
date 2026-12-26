"""Cuban gar (Atractosteus tristoechus), the manjuari: model, texture and animations.

    python tools/species/cuban_gar.py            writes the three asset files
    python tools/species/cuban_gar.py --layout   writes a texture that shows the layout instead

An adult of 110 cm total length at real size: 16 units to the block, so 17.6 units from the snout to the edge
of the tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the lowest point of the
fins less SHIFT, with the belly at 0.2. Measured on living fish photographed from above and from the side: a
stout trunk, about as wide as deep (16 % of the total length), the head 27 %, a broad snout that narrows evenly
from the cheeks to a blunt tip, pelvic fins at 47 %, anal fin from 73 % and dorsal fin from 77 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "cuban_gar"
WIDTH, HEIGHT = 512, 512
DENSITY = 40        # texels per unit on the trunk and the fins: a texel is about 1.6 mm of fish
HEAD_DENSITY = 50
EYE_DENSITY = 64
LENGTH = 17.6
SHIFT = 0.62        # the anal fin reaches this far below the belly line


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.40, 2.740, 0.700, 1.020),
    (5.00, 2.850, 0.560, 1.110),
    (5.60, 2.920, 0.450, 1.200),
    (6.60, 3.000, 0.320, 1.310),
    (8.00, 3.040, 0.220, 1.375),
    (9.50, 3.020, 0.200, 1.355),
    (10.90, 2.920, 0.235, 1.260),
    (12.00, 2.760, 0.340, 1.110),
    (12.90, 2.590, 0.490, 0.940),
    (13.60, 2.400, 0.670, 0.760),
    (14.10, 2.230, 0.780, 0.620),
    (14.60, 2.100, 0.820, 0.450),
    (15.10, 2.060, 0.790, 0.285),
    (15.70, 2.060, 0.740, 0.260),
])
JOINTS = (10.90, 14.60, 15.10)      # body | rear | tail | caudal fin
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.036), (0.73, 0.138), (0.94, 0.295), (1.00, 0.49), (0.96, 0.685), (0.76, 0.855), (0.41, 0.964)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
CORNER = 2.20   # corner of the mouth


def mouth(d):
    """Height of the gape: nearly level, rising a little at the tip and towards the eye."""
    return np.interp(d, [0.0, 0.42, 1.00, 1.60, CORNER], [1.735, 1.700, 1.700, 1.715, 1.750])


def beak(d, w, crest, lip=None):
    """A ring of the upper jaw: a broad flat arch over the palate."""
    lip = float(mouth(d)) if lip is None else lip
    h = crest - lip
    return [(d, 0.0, crest), (d, 0.42 * w, crest - 0.03 * h), (d, 0.74 * w, crest - 0.16 * h), (d, 0.94 * w, crest - 0.42 * h), (d, w, crest - 0.74 * h), (d, 0.97 * w, lip),
            (d, 0.65 * w, lip), (d, 0.32 * w, lip), (d, 0.0, lip)]


# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 4 are the upper jaw.
# On rings 6 and 7 the flat between points 3 and 4 carries the eye.
HEAD = [
    beak(0.000, 0.215, 1.915, 1.735),
    beak(0.100, 0.390, 2.010, 1.705),
    beak(0.380, 0.535, 2.080),
    beak(1.000, 0.620, 2.130),
    beak(1.600, 0.690, 2.185),
    # corner of the mouth: the last points are the lower jaw
    [(2.200, 0.000, 2.235), (2.200, 0.290, 2.225), (2.200, 0.525, 2.185), (2.200, 0.690, 2.090), (2.200, 0.755, 1.920), (2.200, 0.765, 1.750),
     (2.200, 0.715, 1.420), (2.200, 0.460, 1.160), (2.200, 0.000, 1.110)],
    # front and rear edge of the eye
    [(2.530, 0.000, 2.300), (2.530, 0.330, 2.290), (2.530, 0.610, 2.250), (2.530, 0.750, 2.165), (2.530, 0.875, 1.730), (2.530, 0.870, 1.610),
     (2.530, 0.785, 1.310), (2.530, 0.490, 1.085), (2.530, 0.000, 1.035)],
    [(2.980, 0.000, 2.420), (2.980, 0.370, 2.408), (2.980, 0.690, 2.360), (2.980, 0.855, 2.245), (2.980, 0.985, 1.770), (2.980, 0.975, 1.580),
     (2.980, 0.850, 1.210), (2.980, 0.510, 0.970), (2.980, 0.000, 0.925)],
    # the cheek
    [(3.380, 0.000, 2.530), (3.380, 0.382, 2.515), (3.400, 0.716, 2.450), (3.420, 0.916, 2.280), (3.420, 1.011, 1.850), (3.400, 0.993, 1.570),
     (3.360, 0.847, 1.160), (3.280, 0.505, 0.920), (3.240, 0.000, 0.870)],
    # edge of the preopercle, sweeping forward to the throat
    [(3.800, 0.000, 2.630), (3.820, 0.393, 2.613), (3.870, 0.738, 2.535), (3.930, 0.960, 2.325), (3.970, 1.048, 1.920), (3.940, 1.025, 1.560),
     (3.800, 0.860, 1.110), (3.620, 0.510, 0.865), (3.500, 0.000, 0.810)],
    # the gill cover: a dip behind the preopercle, then its rounded rear edge
    [(3.930, 0.000, 2.655), (3.950, 0.399, 2.637), (4.000, 0.740, 2.555), (4.060, 0.958, 2.335), (4.100, 1.040, 1.925), (4.070, 1.018, 1.550),
     (3.930, 0.858, 1.090), (3.730, 0.507, 0.840), (3.600, 0.000, 0.785)],
    [(4.360, 0.000, 2.735), (4.390, 0.420, 2.715), (4.490, 0.797, 2.615), (4.650, 1.051, 2.365), (4.780, 1.144, 1.950), (4.780, 1.121, 1.510),
     (4.600, 0.928, 1.020), (4.280, 0.537, 0.745), (4.080, 0.000, 0.690)],
]
STEP = (0.0, 0.008, 0.028, 0.050, 0.064, 0.064, 0.048, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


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
FLESH = [(15.56, 2.120), (15.64, 2.040), (15.68, 1.920), (15.65, 1.740), (15.57, 1.530), (15.47, 1.310), (15.36, 1.090), (15.24, 0.880), (15.16, 0.760)]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.010)], axis=1)
    return [
        *head,
        shoulder,
        section([5.08, 5.08, 5.12, 5.22, 5.30, 5.28, 5.14, 4.94, 4.84]),
        *(section(d) for d in (6.10, 7.30, 8.60, 9.80, JOINTS[0], 12.00, 12.90, 13.60, 14.10, JOINTS[1], JOINTS[2])),
        np.array([(0.0, y, z(d)) for d, y in FLESH]),
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 11, 18, 23, 24
EYE = dict(d=2.750, y=1.965, radius=0.160)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.  The jaw stands lower by the breadth of its floor, which is not painted there.
LAYOUT = {"trunk": (4, 4), "head": (4, 186), "jaw": (250, 150), "teeth": (250, 252), "caudal": (250, 276), "dorsal": (372, 216), "anal": (372, 276),
          "pectoral": (4, 384), "pelvic": (96, 384), "eye": (430, 186), "mouth": (372, 186), "gills": (412, 186)}
PATCH = 6           # side of the plain patch for the gill slit
LINING = (32, 12)   # the inside of the mouth: along the jaw, and from its middle to its edge
TOOTH = (0.062, 0.115)  # how far the teeth stand out of the upper and of the lower lip: much less than in the alligator gar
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
    bases = np.linspace(13.45, 14.52, 10)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(13.86, 2.60), (14.20, 2.77), (14.58, 2.90), (14.95, 2.95), (15.24, 2.88), (15.45, 2.70), (15.54, 2.48), (15.50, 2.30), (15.36, 2.17)], 10))]
    bases = np.linspace(12.85, 14.02, 10)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(13.30, 0.08), (13.74, -0.24), (14.18, -0.49), (14.56, -0.58), (14.82, -0.51), (14.97, -0.29), (14.98, 0.00), (14.86, 0.28), (14.62, 0.52)], 10))]

    # Tail fin: a broad rounded fan on a slanting base, which reaches further back above.
    flesh = np.array(FLESH)[:, ::-1]
    base_y = np.linspace(2.08, 0.80, 15)
    base = [(float(np.interp(y, flesh[::-1, 0], flesh[::-1, 1])) - 0.06, y) for y in base_y]
    caudal = [(b, tuple(t)) for b, t in zip(base, along_contour(
        [(15.80, 2.32), (16.12, 2.53), (16.48, 2.69), (16.84, 2.75), (17.13, 2.67), (17.35, 2.40), (17.50, 2.00), (17.58, 1.55), (17.58, 1.08), (17.48, 0.64),
         (17.27, 0.26), (16.96, 0.02), (16.60, -0.07), (16.20, 0.01), (15.80, 0.18), (15.46, 0.38), (15.24, 0.56)], 15))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.86, 0.36), (1.22, 0.42), (1.50, 0.34), (1.64, 0.12), (1.62, -0.14), (1.48, -0.38), (1.20, -0.54), (0.82, -0.50)], 10)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.15, -0.15, 10), pectoral_tips)]
    pelvic_tips = along_contour([(0.92, 0.34), (1.26, 0.40), (1.52, 0.33), (1.64, 0.12), (1.60, -0.16), (1.42, -0.42), (1.12, -0.56), (0.74, -0.50)], 10)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.15, -0.15, 10), pelvic_tips)]
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal[::-1], [0, 3, 6, 9], embed=0.15),
        "anal": Fin(anal[::-1], [0, 3, 6, 9], embed=0.15),
        "caudal": Fin(caudal[::-1], [0, 2, 4, 7, 10, 12, 14], embed=0.16),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.13),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], embed=0.13),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.830, 0.890, z(4.98)])
PECTORAL_ALONG = unit([0.64, -0.52, 0.60])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.700, 0.420, z(8.25)])
PELVIC_ALONG = unit([0.60, -0.36, 0.72])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It lies a little behind the tip
# and is a hair narrower than the upper jaw, whose teeth stand in front of its lip.
JAW = [(0.075, 0.300, 1.712, 1.510), (0.390, 0.490, 1.692, 1.395), (1.000, 0.578, 1.692, 1.280), (1.600, 0.650, 1.707, 1.190), (2.270, 0.745, 1.748, 1.104)]
JAW_PIVOT = np.array([0.0, 1.650, z(2.34)])
GAPE = 28


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.60, 0))
    body = model.bone("body", "root", (0, 1.60, z(7.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, top(13.45), z(13.45)))
    model.bone("anal_fin", "rear", (0, bot(12.85), z(12.85)))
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
        return [(px + 1 + np.clip((p[2] - z(0)) / 2.3, 0, 1) * (LINING[0] - 2), py + 1 + abs(p[0]) / wide * (LINING[1] - 2)) for p in points]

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
        reach = 0.06 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.93, 0.96, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][k + 1], loft.flat[index][k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # Lower jaw: a broad trough of its own, so that the mouth can open. Its floor rises to a tongue.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.012, z(d)), (w, lip, z(d)), (0.94 * w, chin + 0.45 * depth, z(d)), (0.64 * w, chin + 0.08 * depth, z(d)), (0, chin, z(d))]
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
            return [((LAYOUT["teeth"][0] + (d - 0.08) * HEAD_DENSITY, v + TEETH * low), (x, y + way * tall * low)) for d, x, y, low in places]
        for (d0, w0, y0), (d1, w1, y1) in zip(line, line[1:]):
            for side in (1, -1):
                made = corners([(d0, w0, y0, 0), (d1, w1, y1, 0), (d1, w1, y1, 1), (d0, w0, y0, 1)], TOOTH[row])
                mesh.add([(side * x, y, z(d)) for (_, (x, y)), d in zip(made, (d0, d1, d1, d0))], [uv for uv, _ in made], outward=(side, 0, 0), island="teeth")
        # across the front of the jaw
        d, w, y = line[0]
        made = corners([(0.40, -w, y, 0), (0.40 + 2 * w, w, y, 0), (0.40 + 2 * w, w, y, 1), (0.40, -w, y, 1)], TOOTH[row])
        mesh.add([(x, y, z(d)) for _, (x, y) in made], [uv for uv, _ in made], outward=(0, 0, -1), island="teeth")
    lips = loft.rings[1:6]
    upper = [(d, float(np.interp(z(d), [r[LIP][2] for r in lips], [r[LIP][0] for r in lips])) - 0.004, float(np.interp(z(d), [r[LIP][2] for r in lips], [r[LIP][1] for r in lips])) + 0.005)
             for d in (0.12, 0.38, 1.00, 1.60, 2.14)]
    teeth(body, upper, -1, 0)
    teeth(jaw, [(d + 0.02 * (i == 0), w - 0.035, lip - 0.006) for i, (d, w, lip, _) in enumerate(JAW)], 1, 1)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.014) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.045) for a in angles]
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
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.025)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=5, lip=LIP, eye=eye, tolerance=FAR)
    head = model.far["body"].faces
    for face in head:  # add_far paints the lower jaw like the throat; the snout needs its own dark gape to look the same from afar
        if all(p[2] < z(CORNER) + 1e-6 and p[1] < mouth(p[2] - z(0)) + 0.006 for p in face.points):
            face.uvs = [tuple(chin_corner + ((max(p[2], z(0.18))) * HEAD_DENSITY, (0.4 * (mouth(p[2] - z(0)) - p[1]) - p[1]) * HEAD_DENSITY)) for p in face.points]
    model.add_far(loft, np.zeros(2), {"body": (GILL_RING + 1, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=[], keep=("caudal",), without=("jaw",), tolerance=FAR)
    for face in model.far["body"].faces:  # the shoulder slips a little under the gill cover, or water would show between them
        face.points = [(0.96 * px, 1.7 + 0.97 * (py - 1.7), pz - 0.15) if pz < z(4.82) else (px, py, pz) for px, py, pz in face.points]
    model.far["body"].faces += head

    # Everything above is drawn with the belly at 0.2; lift it so that the tips of the fins are at the ground.
    for bone in model.bones.values():
        bone.pivot = (bone.pivot[0], bone.pivot[1] + SHIFT, bone.pivot[2])
    every = [face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces]
    for face in {id(face): face for face in every}.values():  # both versions share some faces
        face.points = [(px, py + SHIFT, pz) for px, py, pz in face.points]
    return model, parts


FAR = 0.0080     # how far the simple skin may differ from the full one, as a share of the length


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The back is a warm chocolate to olive brown, the flank hardly paler; only low on the side it turns into olive gold,
# and the belly is yellowish white.
BACK_TO_BELLY = ([0.00, 0.12, 0.26, 0.40, 0.52, 0.62, 0.71, 0.79, 0.87, 1.00],
                 [(66, 54, 40), (71, 58, 43), (79, 65, 47), (90, 74, 52), (105, 86, 58), (127, 105, 67), (160, 135, 86), (194, 172, 120), (217, 201, 154), (226, 214, 172)])
CROWN_TO_THROAT = ([0.00, 0.20, 0.38, 0.50, 0.62, 0.74, 0.86, 1.00],
                   [(69, 57, 42), (75, 62, 45), (86, 70, 50), (102, 84, 58), (134, 112, 74), (172, 149, 102), (205, 187, 139), (222, 209, 166)])
# How each facet is lifted or lowered, from the back (0) to the belly (8). On either side of an edge the two values
# make up for the light the game gives to the one facet and not to the other, averaged over all headings.
EASING_AT = [0.0, 0.6, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0]
EASING = [0.92, 0.97, 0.98, 1.02, 0.95, 1.11, 1.08, 1.17, 0.95, 1.20, 1.16, 1.09, 1.07]


def unclipped(colour, limit=250):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


ROW = 8             # texels from one row of scales to the next along the body: some sixty rows
PLATE = 6           # texels: height of a scale within its row
GIRTH = 4.35        # half the girth of the trunk at its thickest


def row_shift(arc):
    """How far back a row of scales has run, in texels, `arc` texels round from the middle of the back: slanting on the back, nearly upright below."""
    share = np.clip(arc / (GIRTH * DENSITY), 0, 1)
    return GIRTH * DENSITY * (0.86 * share - 0.36 * share ** 2)


def paint_trunk(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Scales: smooth plates of bone in rows that run from the back down and backwards. The seams between the rows
    # show; those between the plates of a row only hint at them, more clearly low on the flank.
    around = np.interp(d, OUTLINE.at, np.pi * np.hypot(half_width(OUTLINE.at), (top(OUTLINE.at) - bot(OUTLINE.at)) / 2) / np.sqrt(2))
    arc = np.rint(t * np.minimum(around, GIRTH) * DENSITY)
    along = xs - np.rint(row_shift(arc)).astype(int) + 4096
    row, in_row = along // ROW, along % ROW
    climb = arc + row * 3 + in_row // 3
    plate, in_plate = climb // PLATE, climb % PLATE

    wave = 0.05 * (noise(d * 1.1, t * 3, 1) - 0.5) + 0.018 * (paintkit.cell_random(row, plate, 4) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.20, 0.45, t), 0, 1), *BACK_TO_BELLY)
    # towards the tail the flank is warm brown all round, as the belly narrows
    colour = mix(colour, (104, 82, 52), 0.75 * step(12.2, 14.8, d) * np.maximum(step(1.0, 0.76, t), step(14.2, 15.1, d)))
    cloud = noise(d * 0.9 + t * 2, t * 3.4, 3)
    colour = mix(colour, (62, 49, 34), 0.22 * step(0.50, 0.85, cloud) * step(0.66, 0.44, t))
    colour = mix(colour, (142, 114, 66), 0.16 * step(0.50, 0.20, cloud) * step(0.20, 0.38, t) * step(0.76, 0.60, t))
    colour = unclipped(colour * np.interp(k, EASING_AT, EASING)[..., None])

    strength = np.interp(t, [0.0, 0.08, 0.30, 0.60, 0.76, 0.90, 1.0], [0.45, 0.75, 0.85, 1.0, 0.75, 0.40, 0.25]) * step(16.0, 15.2, d)
    colour *= (1 + strength * 0.07 * (paintkit.cell_random(row, plate, 5) - 0.5))[..., None]
    seam, shine = in_row == 0, (in_row == ROW - 1) | (in_row == ROW - 2)
    colour *= (1 - 0.21 * strength * seam)[..., None]
    colour *= (1 + 0.07 * strength * shine)[..., None]
    cross = np.interp(t, [0.0, 0.35, 0.60, 0.80, 1.0], [0.30, 0.50, 1.0, 0.8, 0.4])
    colour *= (1 - 0.12 * strength * cross * ((in_plate == 0) & ~seam))[..., None]

    # Where fins stand on the body.
    colour *= (1 - 0.18 * (t < 0.022) * (d > 13.4) * (d < 14.6))[..., None]
    # The caudal fin's base.
    colour = mix(colour, (96, 77, 49), 0.55 * step(FIRST_CAUDAL - 0.6, FIRST_CAUDAL + 0.7, ring))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.40 * step(0.45, 0.06, behind) * step(0.4, 1.4, k) * step(7.8, 6.6, k))[..., None]
    return unclipped(colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


PREOPERCLE_EDGE = [(3.86, 2.545), (4.00, 2.330), (4.035, 1.920), (4.005, 1.555), (3.870, 1.100), (3.68, 0.86)]


def paint_head(mask, attrs):
    """Smooth and dark, as if polished: brown crown, snout and cheeks, a pale throat. Hardly any sculpture on the bones."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    head = ramp(np.clip(t + 0.06 * (noise(d * 3, t * 6, 11) - 0.5), 0, 1), *CROWN_TO_THROAT)
    # the snout: brown to the lip, which is a little paler
    over = np.clip((y - mouth(d)) / np.interp(d, [0.0, 0.42, 1.0, 1.6, CORNER, 2.6], [0.195, 0.38, 0.425, 0.465, 0.485, 0.55]), 0, 1)
    beak_colour = ramp(over, [0.0, 0.12, 0.26, 0.55, 1.0], [(128, 105, 72), (118, 96, 64), (92, 75, 52), (77, 63, 45), (69, 57, 42)])
    beak_colour = mix(beak_colour, (62, 49, 34), 0.20 * step(0.50, 0.75, noise(d * 3.4, 0.3 + x * 3, 12)) * step(0.25, 0.5, over))
    head = np.where((ring < 4.5)[..., None], beak_colour, mix(head, beak_colour, step(6.2, 4.5, ring) * (y > mouth(d))))
    head *= (1 + 0.07 * (noise(d * 6, t * 18, 13) - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 14) - 0.5))[..., None]

    # Form, lifted against the dim light on the flanks.
    lift = np.interp(k, [0.0, 1.0, 2.0, 2.95, 3.05, 3.97, 4.03, 4.97, 5.03, 6.0, 8.0], [0.95, 0.98, 1.0, 0.96, 1.10, 1.07, 1.12, 0.97, 1.16, 1.10, 1.03])
    cover = d > np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    # the bulge of the gill cover and of the cheek muscle
    head = mix(head, (150, 122, 78), 0.24 * cover * step(1.0, 0.2, np.hypot((d - 4.42) / 0.32, (y - 1.75) / 0.60)))
    head = mix(head, (146, 119, 76), 0.20 * step(1.0, 0.2, np.hypot((d - 3.45) / 0.45, (y - 1.62) / 0.32)))
    # a darker streak from the eye across the cheek
    head = mix(head, (56, 44, 31), 0.32 * step(1.1, 0.4, np.hypot((d - 3.30) / 0.55, (y - 2.02) / 0.17) + 0.6 * (noise(d * 4, y * 6, 15) - 0.5)) * (k > 1.6))

    # Plates: a few soft sutures, the preopercle with a rim and a crease behind it.
    seams = np.maximum.reduce([line(d, y, points, 0.010, 0.02) for points in (
        [(3.02, 2.24), (3.45, 2.27), (3.92, 2.34)], [(3.02, 1.52), (3.50, 1.44), (3.96, 1.44)], [(4.08, 1.38), (4.35, 1.30), (4.66, 1.24)])])
    head *= (1 - 0.13 * seams * (k > 1.8))[..., None]
    head *= (1 - 0.10 * step(0.030, 0.010, np.abs(x - 0.27 - 0.04 * np.sin(d * 5))) * (d > 2.5) * (k < 2))[..., None]
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    side = step(1.4, 2.4, k) * step(7.6, 6.6, k)
    head = mix(head, (158, 131, 86), 0.26 * side * ~cover * step(0.060, 0.025, crease))
    head *= (1 - 0.32 * side * cover * step(0.075, 0.015, crease))[..., None]
    head = mix(head, (158, 131, 86), 0.34 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(1.2, 2.2, k) * step(7.6, 6.8, k))

    # The corner of the mouth: the colours of the lower jaw run on behind it, and a fold leads to the eye.
    below = step(2.95, 2.25, d) * (y < mouth(d) + 0.012) * (ring >= 5) * step(5.0, 5.3, k)
    head = mix(head, jaw_ramp(np.clip(k - 4, 1, 4)), below)
    head = mix(head, (44, 32, 23), 0.80 * line(d, y, [(2.06, 1.748), (2.34, 1.735), (2.48, 1.690)], 0.014, 0.02))
    head = mix(head, (56, 40, 29), 0.65 * (ring < 5) * (d > 0.2) * (y < mouth(d) + 0.016) * (k > 4))

    # Nostrils at the tip. The eye sits in a dusky ring.
    head = mix(head, (34, 27, 20), 0.90 * (np.hypot((d - 0.23) / 0.042, (x - 0.235) / 0.040) < 1) * (k < 3))
    head = unclipped(head * lift[..., None])
    head = mix(head, (50, 39, 28), 0.60 * step(1.55, 1.05, np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]) * (k > 2.4))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.30, 1.7, 2.2, 3.0, 4.0], [(98, 78, 53), (108, 87, 58), (132, 109, 73), (172, 149, 104), (209, 192, 146), (222, 209, 166)])


def paint_jaw(attrs):
    """Dark along the gape, brown on the side like the snout above it, pale underneath."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour *= (1 + 0.09 * (noise(d * 6, k * 4, 7) - 0.5))[..., None]
    colour = mix(colour, (82, 65, 44), 0.35 * step(0.45, 0.72, noise(d * 3.2, k * 1.6, 6)) * step(3.0, 1.8, k))
    lip = np.interp(d, [r[0] for r in JAW], [r[2] for r in JAW])
    colour = mix(colour, (54, 39, 28), 0.85 * step(0.075, 0.045, lip - y) * step(2.24, 2.16, d))
    colour *= np.interp(k, [1.0, 1.97, 2.03, 3.0, 4.0], [1.12, 1.02, 1.16, 1.08, 1.02])[..., None]
    # the tip looks forward into the light; brown like the snout above it, it does not shine out
    return mix(colour, (104, 84, 57), 0.80 * step(0.30, 0.16, d))


def paint_teeth():
    """Fangs, long and short ones in turn, broad at the lip: the upper row above, the taller lower row beneath it."""
    length = int(np.ceil((JAW[-1][0] - 0.08) * HEAD_DENSITY)) + 1
    colour, alpha = np.zeros((2 * TEETH + 1, length, 3)), np.zeros((2 * TEETH + 1, length), bool)
    colour[:] = (243, 238, 218)
    for row, lengths in enumerate(((5, 3, 4, 3), (6, 3, 5, 3))):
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
    """Dull brown iris that darkens outwards and above, large black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(150, 122, 74), (132, 106, 63), (96, 76, 46)])
    colour = mix(colour, (52, 40, 27), 0.65 * step(0.60, 1.0, radius + 0.12 * b))
    colour = np.where((radius < 0.52)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.90)[..., None], (42, 36, 25), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.115)[..., None], (240, 240, 230), colour)
    return colour, np.ones(radius.shape, bool)


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.013):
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


def paint_midline_fin(m, seed, depth=0.020):
    """Dorsal, anal and tail fin: dark brown without spots, with paler rays."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.90, 1.0], [(88, 70, 48), (94, 76, 51), (102, 83, 55), (112, 92, 60), (122, 101, 66)])
    colour *= (1 + 0.14 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (160, 134, 84), 0.50)
    rim = np.minimum(m.position, 1 - m.position)
    colour = mix(colour, (62, 49, 33), 0.55 * step(0.035, 0.015, rim) * (m.along > 0.1))
    return colour, rounded(m, depth)


def paint_caudal(m):
    """The tail fin against the light: broad olive-yellow rays on a dark membrane. The scales run on over its base, furthest along its upper side."""
    colour, alpha = paint_midline_fin(m, 31, 0.014)
    middle = np.abs(m.across - 0.5) * 2     # 1 at a ray, 0 halfway to the next
    colour = mix(colour, (182, 160, 98), 0.50 * step(0.45, 0.80, middle) * step(0.10, 0.35, m.along) * step(1.0, 0.80, m.along))
    flesh = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(110, 88, 57), (100, 79, 51), (90, 72, 47), (82, 65, 43)])
    a, b = m.along * 11 + m.position * 9, m.along * 11 - m.position * 9
    flesh *= (1.03 - 0.13 * ((a % 1 < 0.22) | (b % 1 < 0.22)))[..., None]
    reach = np.interp(m.position, [0.0, 0.25, 0.55, 0.80, 1.0], [0.06, 0.09, 0.14, 0.21, 0.32]) + 0.08 * (paintkit.cell_random(m.cell, 3, 33) - 0.5)
    return mix(colour, flesh, step(reach + 0.10, reach - 0.10, m.along)), alpha


def paint_paired(m, seed):
    """Pectoral and pelvic fins: plain brown, a little paler and warmer towards the edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.60, 0.88, 1.0], [(100, 80, 54), (98, 78, 52), (106, 85, 56), (120, 97, 64), (134, 110, 73)])
    colour *= (1 + 0.10 * (noise(m.position * 12, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 115, 73), 0.42)
    colour = mix(colour, (66, 52, 35), 0.55 * step(0.07, 0.03, m.position))
    return colour, rounded(m)


FIN_PAINTERS = {"dorsal": lambda m: paint_midline_fin(m, 41), "anal": lambda m: paint_midline_fin(m, 51), "caudal": paint_caudal,
                "pectoral": lambda m: paint_paired(m, 61), "pelvic": lambda m: paint_paired(m, 71)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, picture in (("mouth", paint_lining()), ("gills", np.full((PATCH, PATCH, 3), (80, 58, 41), float))):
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
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at half a length a second: a slow beat of 1.3 s. The armoured front half stays stiff, the tail does the work.
    swim = animkit.Clip(1.3, 26)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 4.5, 40), ("tail", 8.5, 95), ("caudal_fin", 10.5, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (12 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 6))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * 5, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 130)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 130)))
    clips["swim"] = swim

    # The burst: heavier and slower than in smaller fish. The trunk bends little, the rear half whips, the paired fins lie on the body.
    dart = animkit.Clip(0.22, 12)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 11.0, 40), ("tail", 16.0, 95), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (24, sign * 24, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 18, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.80, 1)).hold("dorsal_fin_2", "rotation", (-6, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 0.35 * max(0.0, curl(phase)), 0))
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


FLOP_HEIGHT = 1.39 - (1.60 + SHIFT)     # lying on its side the fish rests on its flank, a half width under its axis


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1.3, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
