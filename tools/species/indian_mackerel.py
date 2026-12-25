"""Indian mackerel (Rastrelliger kanagurta): model, texture and animations.

    python tools/species/indian_mackerel.py            writes the three asset files
    python tools/species/indian_mackerel.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Proportions are measured from a photograph exactly from the
side beside a ruler: the body is 23 % of the total length deep and a good half of that wide, the head
takes up 24 %, the first dorsal fin begins at 31 %, the second at 53 %. It strains plankton with its
mouth wide open and its gill covers spread, so the mouth is a real hollow, its sides unfold like a fan
when the lower jaw drops, and the gill covers are flaps of their own over dark gills.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "indian_mackerel"
WIDTH, HEIGHT = 512, 256
DENSITY = 112       # texels per unit: a texel is a little more than half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 4.0
AXIS = 0.655        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk with the mouth closed: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.796, 0.738, 0.040),
    (0.16, 0.876, 0.582, 0.112),
    (0.45, 1.004, 0.414, 0.186),
    (0.66, 1.066, 0.330, 0.216),
    (0.97, 1.115, 0.262, 0.243),
    (1.30, 1.138, 0.214, 0.256),
    (1.75, 1.126, 0.200, 0.253),
    (2.08, 1.082, 0.208, 0.232),
    (2.30, 1.040, 0.240, 0.206),
    (2.58, 0.974, 0.312, 0.162),
    (2.87, 0.872, 0.424, 0.108),
    (3.10, 0.764, 0.540, 0.066),
    (3.27, 0.704, 0.606, 0.044),
    (3.40, 0.700, 0.610, 0.040),
])
MOUTH_CORNER = 0.45
JOINTS = (2.08, 2.87, 3.27)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.028), (0.74, 0.125), (0.94, 0.285), (1.00, 0.500), (0.86, 0.755), (0.47, 0.945)]
TAIL_SHAPE = [(0.44, 0.05), (0.76, 0.17), (0.94, 0.33), (1.00, 0.51), (0.88, 0.73), (0.52, 0.92)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.010, 0.020, 0.024, 0.022, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a long cleft, falling steeply to below the eye."""
    return np.interp(d, [0.0, 0.16, MOUTH_CORNER], [0.764, 0.668, 0.505])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.46 * (m - b), z(d)), (0.52 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def points(*rows):
    return np.array([(x, y, z(d)) for d, x, y in rows])


def rings():
    # On the head the points 2 and 3 are the edges of the flat that carries the eye.
    corner = points((0.50, 0, 1.020), (0.50, 0.082, 1.006), (0.52, 0.150, 0.944), (0.53, 0.200, 0.668), *[(0, 0, 0)] * 4)
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section([0.90, 0.90, 0.92, 0.975, 1.00, 0.97, 0.87, 0.74], [(0.42, 0.024), (0.78, 0.115), (0.97, 0.285), (1.03, 0.50), (0.92, 0.755), (0.52, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.05
    fork[:, 2] += (0.03, 0.06, 0.10, 0.14, 0.15, 0.12, 0.07, 0.03)
    return [
        points((0.00, 0, 0.796), (0.00, 0.020, 0.792), (0.008, 0.034, 0.782), (0.014, 0.041, 0.773), (0.018, 0.040, 0.762), (0.012, 0.026, 0.768), (0.006, 0.013, 0.770), (0.004, 0, 0.770)),
        points((0.16, 0, 0.876), (0.16, 0.046, 0.868), (0.165, 0.085, 0.838), (0.17, 0.112, 0.700), (0.17, 0.114, 0.664), (0.165, 0.076, 0.700), (0.16, 0.038, 0.716), (0.16, 0, 0.720)),
        corner,
        points((0.68, 0, 1.070), (0.68, 0.098, 1.052), (0.68, 0.178, 0.968), (0.69, 0.219, 0.760), (0.68, 0.224, 0.570), (0.66, 0.198, 0.426), (0.62, 0.110, 0.354), (0.54, 0.0, 0.374)),
        gill,
        shoulder,
        section([1.36, 1.36, 1.36, 1.38, 1.40, 1.38, 1.34, 1.30], BODY_SHAPE),
        section(1.75, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.50, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(3.10, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 8, 10, 12
FLAP = (2, 6)       # points of the ring between which the gill cover is a flap that can spread
FLARE = 27          # degrees by which it does
EYE = dict(d=0.366, y=0.790, radius=0.104)
EYE_RIM = 1.08      # the dome reaches this far beyond the eye itself
SOCKET = 1.30       # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

JAW_PIVOT = np.array([0.0, 0.468, z(0.475)])
GAPE = 58           # degrees of the open mouth of a filtering fish: the lower jaw then points down
POUCH_PIVOT, POUCH = np.array([0.0, 0.318, z(0.80)]), 29   # where the throat hangs on the belly, and by how much it sinks
JAW_SPREAD = 1.12   # the open jaw is that much wider,
CHEEK_SPREAD = 1.22  # and the sides of the mouth bulge by this besides

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (396, 2), "eye": (396, 128), "jaw": (446, 128), "dorsal_1": (2, 166), "dorsal_2": (82, 166), "anal": (82, 202), "pectoral": (154, 166), "pelvic": (154, 212),
          "throat": (216, 166), "side": (280, 166), "gills": (330, 166), "finlet_up": (330, 178), "finlet_down": (330, 196)}
THROAT, SIDE = (60, 42), (52, 60)   # sizes of the pictures of the throat and of the side of the mouth
PATCH = 6           # side of the plain patch for the gill slit

DORSAL_1 = (1.27, 1.84)
DORSAL_2 = (2.13, 2.58)
ANAL = (2.18, 2.58)
# Five finlets behind each of these two fins. None stands across a joint.
FINLETS_UP = (2.63, 2.75, 2.89, 3.01, 3.12)
FINLETS_DOWN = (2.63, 2.75, 2.89, 3.01, 3.12)
FINLET = np.array([(-0.012, -0.024), (0.076, -0.030), (0.122, 0.046)])   # along the back, up from it


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Ten thin spines, the second the longest; the edge falls steeply behind them.
    dorsal_1 = lean(np.linspace(*DORSAL_1, 10), [0.43, 0.45, 0.415, 0.355, 0.292, 0.232, 0.176, 0.126, 0.082, 0.046], np.interp(np.arange(10), [0, 1, 9], [15, 18, 48]))
    lengths = [0.090, 0.160, 0.172, 0.152, 0.130, 0.112, 0.098, 0.090, 0.088, 0.092]
    angles = np.interp(np.arange(10), [0, 2, 9], [40, 42, 62])
    dorsal_2 = lean(np.linspace(*DORSAL_2, 10), lengths, angles)
    anal = lean(np.linspace(*ANAL, 10), np.array(lengths) * 0.88, angles, down=True)

    # Tail fin: stiff, deeply forked, both lobes pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.12, 0.3, 0.5, 0.7, 0.88, 1.0]
    far = np.interp(share, stops, [3.610, 3.635, 3.712, 3.805, 3.895, 3.965, LENGTH])
    wide = np.interp(share, stops, [0, 0.045, 0.135, 0.250, 0.365, 0.458, 0.508]) * np.where(spread < 0, 0.98, 1.0)
    caudal = [((3.27 + 0.05 * (1 - s), AXIS + 0.050 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # short, a pointed triangle
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [0.130, 0.190, 0.260, 0.330, 0.390, 0.420])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -12, 2]))
        base = np.array([0.0, 0.056 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.270, 0.050), (0.276, 0.018), (0.250, -0.014), (0.214, -0.044), (0.170, -0.068), (0.120, -0.080)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.028, -0.028, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 4, 9], pad=0.018),
        "dorsal_2": Fin(dorsal_2, [0, 2, 9], pad=0.015),
        "anal": Fin(anal, [0, 2, 9], pad=0.015),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16, 20], pad=0.015, embed=0.05),
        "pectoral": Fin(pectoral, [0, 5, 12], pad=0.018, embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.015, embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.222, 0.735, z(1.055)])
PECTORAL_ALONG = unit([0.24, -0.09, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.072, 0.246, z(1.16)])
PELVIC_ALONG = unit([0.22, -0.26, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.70, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.66, 0))
    body = model.bone("body", "root", (0, 0.66, z(1.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    model.bone("jaw", "body", JAW_PIVOT)
    model.bone("cheeks", "jaw", JAW_PIVOT)
    model.bone("throat", "body", POUCH_PIVOT)
    for name, side in (("left", -1), ("right", 1)):
        model.bone(f"gill_{name}", "body", (side * 0.212, 0.70, z(0.635)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_1[0])), z(DORSAL_1[0])))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_2[0])), z(DORSAL_2[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[0])), z(ANAL[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    x, y = LAYOUT["gills"]
    dark = [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]
    # Under the gill cover the head is narrower, and dark.
    cheek, gills = loft.rings[CHEEK_RING].copy(), loft.rings[GILL_RING].copy()
    cheek[FLAP[0] + 1:FLAP[1], 0] *= 0.90
    gills[FLAP[0] + 1:FLAP[1], 0] *= 0.80
    x, y = LAYOUT["side"]
    pale = [(x + 26, y + 22), (x + 30, y + 22), (x + 30, y + 26), (x + 26, y + 26)]     # the skin between the gill covers, on the throat
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        flap = FLAP[0] <= k < FLAP[1]
        if i < CORNER_RING and k >= WIDEST:     # the roof of the mouth is built with the throat
            continue
        if i == GILL_RING:                      # the step behind the edge of the gill cover
            if flap:
                points = [gills[k] * (side, 1, 1), points[1], points[2], gills[k + 1] * (side, 1, 1)]
            body.add(points, dark, outward=(0, 0, 1) if not flap else (side, 0, -1), island="gills")
        elif i == CHEEK_RING and flap:
            skin(model.mesh("gill_right" if side > 0 else "gill_left"), points, flat, attrs, side, axis(i, points))
            body.add([p * (side, 1, 1) for p in (cheek[k], gills[k], gills[k + 1], cheek[k + 1])], pale if k == FLAP[1] - 1 else dark, inside=axis(i, points), island="side" if k == FLAP[1] - 1 else "gills", mirrored=True)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    chosen = [0, 2, 4, 6, 7]
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, painted = loft.rings[index][chosen], loft.flat[index][chosen]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.88, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=2)
        sleeve.flat = [painted - (DENSITY * reach, 0), painted]   # it shows the skin that lies over it
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    add_mouth(model, loft)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.4, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
    add_finlets(rear, tail)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "finlet_up", "finlet_down"), without=("jaw", "cheeks", "throat", "gill_left", "gill_right"), tolerance=FAR_TOLERANCE)
    return model, parts


FAR_TOLERANCE = 0.0125


def jaw_ring(d, scale=1.0, floor=0.5):
    """Half ring of the lower jaw: the middle of its hollow floor, the lip and the outside."""
    lip, *below = chin_points(d, scale)
    return np.array([(0, lip[1] - floor * (lip[1] - bot(d)), z(d)), (lip[0], lip[1] - 0.002, z(d)), *below])


def turned(point, degrees):
    """Where the lower jaw carries a point when it drops by so many degrees; negative ones lead back."""
    a = np.radians(degrees)
    ahead, above = JAW_PIVOT[2] - point[2], point[1] - JAW_PIVOT[1]
    return np.array([point[0], JAW_PIVOT[1] + above * np.cos(a) - ahead * np.sin(a), JAW_PIVOT[2] - ahead * np.cos(a) - above * np.sin(a)])


def add_mouth(model, loft):
    body, jaw, cheeks = (model.mesh(name) for name in ("body", "jaw", "cheeks"))

    # Lower jaw: a trough of its own, whose hind end lies a hair outside the head and covers the corner.
    front = jaw_ring(0.012, 0.95, floor=0.1)
    front[:, 2] += (0, 0.012, 0.010, 0.004, 0)
    end = jaw_ring(0.462, 1.02, floor=0.62) - np.outer([0, 0.003, 0.005, 0.006, 0.006], [0, 1, 0])
    chin = Loft([front, jaw_ring(0.16, 1.0, 0.5), end], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    x0, y0 = LAYOUT["throat"]

    def inner(mesh, corners, places, outward, side):
        """A face inside the mouth. `places` are how deep it lies, 0 at the lips to 1 in the throat, and how far down."""
        mesh.add([np.asarray(p) * (side, 1, 1) for p in corners], [(x0 + 1 + u * (THROAT[0] - 2), y0 + 1 + v * (THROAT[1] - 2)) for u, v in places],
                 outward=np.asarray(outward, float) * (side, 1, 1), island="throat", attrs=places, mirrored=side < 0)

    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            inner(jaw, [p * (side, 1, 1) for p in points], [(a, b) for a, b in ((0.02 + 0.13 * i, 0.98), (0.15 + 0.17 * i, 0.98), (0.15 + 0.17 * i, 0.82), (0.02 + 0.13 * i, 0.82))], (0, 1, 0), side)
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # The roof, and behind it a funnel that narrows to the gullet.
    corner_lip = loft.rings[CORNER_RING][WIDEST] * (0.985, 1, 1)
    rim = np.array([(0, 0.742, z(0.45)), (0.110, 0.700, z(0.45)), corner_lip, (0.110, 0.440, z(0.50)), (0, 0.418, z(0.50))])
    deep = np.array([(0, 0.720, z(0.80)), (0.080, 0.690, z(0.80)), (0.120, 0.590, z(0.80)), (0.075, 0.480, z(0.80)), (0, 0.450, z(0.80))])
    first, second = (loft.rings[i][[7, 5, 4]] for i in (0, 1))
    for side in (1, -1):
        for a, b, near, far in ((first, second, 0.0, 0.15), (second, rim[:3], 0.15, 0.32)):
            for j in range(2):
                inner(body, [a[j], b[j], b[j + 1], a[j + 1]], [(near, 0.18 * j), (far, 0.18 * j), (far, 0.18 * (j + 1)), (near, 0.18 * (j + 1))], (0, -1, 0), side)
        for j in range(4):
            v = [0.0, 0.18, 0.5, 0.82, 0.98]
            middle = (rim[j] + rim[j + 1]) / 2
            inner(body, [rim[j], deep[j], deep[j + 1], rim[j + 1]], [(0.32, v[j]), (0.78, v[j]), (0.78, v[j + 1]), (0.32, v[j + 1])], (-middle[0], 0.58 - middle[1], 0), side)
        inner(body, deep[[0, 1, 2]], [(0.98, 0.0), (0.88, 0.18), (0.80, 0.5)], (0, 0, -1), side)
        inner(body, deep[[0, 2, 3, 4]], [(0.98, 0.0), (0.80, 0.5), (0.88, 0.82), (0.98, 0.98)], (0, 0, -1), side)

    # The sides of the mouth: a fan about the hinge, folded away inside the head. The dropping jaw draws it out.
    # Below are its places with the mouth open: from the upper lip over a bulge to the lower one.
    lip = lambda d: np.array([half_width(d) * 0.97, mouth(d) + 0.010, z(d)])
    ends = [lip(0.05), lip(0.16)]
    lower = [turned(np.array([half_width(d) * 1.02 * JAW_SPREAD, mouth(d) - 0.022, z(d)]), GAPE) for d in (0.05, 0.16)]
    half = [np.array([0.158, 0.475, z(0.075)]), np.array([0.186, 0.470, z(0.21)])]
    hinge = np.array([0.212, 0.474, z(0.51)])
    folded = lambda p: turned(p, -GAPE) / (JAW_SPREAD * CHEEK_SPREAD, 1, 1)
    x1, y1 = LAYOUT["side"]
    place = lambda p: (x1 + 2 + (p[2] - z(0.02)) * 95, y1 + SIDE[1] / 2 - (p[1] - 0.470) * 95)
    for side in (1, -1):
        for corners in ((ends[0], ends[1], half[1], half[0]), (half[0], half[1], lower[1], lower[0]), (ends[1], hinge, half[1]), (half[1], hinge, lower[1])):
            cheeks.add([folded(p) * (side, 1, 1) for p in corners], [place(p) for p in corners], outward=(side, 0, 0), island="side",
                       attrs=[(p[2] + LENGTH / 2, p[1]) for p in corners], mirrored=side < 0)


    # The throat, which sinks with the jaw: a keel of skin that lies inside the head while the mouth is closed.
    keel = [(0, 0.262, z(0.20)), (0.185, 0.455, z(0.50)), POUCH_PIVOT]
    for side in (1, -1):
        model.mesh("throat").add([lifted(p) * (side, 1, 1) for p in keel], [(x1 + 26, y1 + 22), (x1 + 26, y1 + 26), (x1 + 30, y1 + 24)], outward=(side, -1, 0), island="side", mirrored=True)


def lifted(point):
    """Where a point of the sunken throat lies while the mouth is closed."""
    a = np.radians(POUCH)
    y, along = point[1] - POUCH_PIVOT[1], point[2] - POUCH_PIVOT[2]
    return np.array([point[0], POUCH_PIVOT[1] + y * np.cos(a) - along * np.sin(a), POUCH_PIVOT[2] + along * np.cos(a) + y * np.sin(a)])


def add_finlets(rear, tail):
    """The small separate fins between the second dorsal and anal fin and the tail. All show the same texels."""
    for name, starts, outline, down in (("finlet_up", FINLETS_UP, top, 1), ("finlet_down", FINLETS_DOWN, bot, -1)):
        low = FINLET.min(axis=0)
        for i, start in enumerate(starts):
            size = 1.0 - 0.05 * i
            slope = (outline(start + 0.10) - outline(start)) / 0.10
            points = [(0, outline(start) + size * (down * q + p * slope), z(start + size * p)) for p, q in FINLET]
            uvs = [np.array(LAYOUT[name]) + 1 + ((p - low[0]) * DENSITY, (FINLET[:, 1].max() - q) * DENSITY) for p, q in FINLET]
            (rear if start < JOINTS[1] else tail).add(points, uvs, outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in FINLET], mirrored=i > 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a
    flat square that stands for the right one from afar."""
    quad = [loft.rings[a][b] for a, b in ((1, 2), (CORNER_RING, 2), (CORNER_RING, 3), (1, 3))]
    centre, normal, _, _ = frame_of(quad)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0] + 0.004
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim, dome = circle(SOCKET, -0.012), circle(EYE_RIM, 0.012), circle(0.68, 0.022)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in four] for four in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Colours by the way round the body from the back (0) to the belly (1). A flank that faces east or west
# shows less than half of its light, so the silver is painted almost white, with a breath of gold.
FLANK = ([0.00, 0.06, 0.14, 0.24, 0.36, 0.45, 0.52, 0.64, 0.80, 1.00],
         [(62, 86, 74), (80, 106, 84), (122, 146, 108), (178, 196, 138), (232, 228, 164), (252, 238, 182), (250, 246, 216), (238, 250, 248), (238, 249, 255), (244, 252, 255)])
STRIPE = (24, 52, 52)
STRIPES = (0.185, 0.243, 0.301, 0.359, 0.417, 0.475)   # their places round the body
SPOT = (18, 38, 40)


def girth_at(ring):
    """Half the girth of the body, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def soft(distance):
    """1 inside, 0 outside, a texel soft at the edge; the distance is in units."""
    return np.clip(distance * DENSITY + 0.5, 0, 1)


def markings(d, s, t, girth):
    """How dark the narrow stripes along the upper flank and the spots beside the dorsal fins are at a place."""
    dark = np.zeros(d.shape)
    for n, at in enumerate(STRIPES):
        # Each wavers a little in its own way, and is thin or broken here and there.
        way = at + 0.010 * np.sin(d * 2.1 + n * 1.7) + 0.020 * (noise(d * 3.6, np.full(d.shape, n * 7.3), 31) - 0.5)
        begin, stop = 1.00 + 0.05 * (n % 2), (3.22, 2.72, 3.16, 2.66, 3.20, 2.90)[n]
        half = np.interp(d, [0.9, 1.3, 2.2, 3.2], [0.008, 0.0125, 0.0115, 0.0065]) * (1.0 if n < 4 else 0.86)
        half = half * (0.72 + 0.56 * noise(d * 5.0, np.full(d.shape, n * 3.1 + 2), 32)) * np.clip((stop - d) / 0.25, 0, 1) ** 0.5
        half = half * step(0.90, 0.70, noise(d * 3.4, np.full(d.shape, n * 5.7 + 1), 33)) * np.clip((d - begin) / 0.10, 0, 1)
        dark = np.maximum(dark, soft(half - np.abs(t - way) * girth) * np.clip(half / 0.006, 0, 1))
    for row, (at, shift) in enumerate(((0.048, 0.0), (0.112, 0.5))):
        pitch = 0.092
        cell = np.floor(d / pitch + shift)
        luck, size = paintkit.cell_random(cell, row, 41), paintkit.cell_random(cell, row, 42)
        narrow = np.interp(d, [2.4, 3.1], [1.0, 0.55])
        off = np.hypot((d - (cell + 0.5 - shift + 0.22 * (luck - 0.5)) * pitch) / 1.25, s - at * narrow - 0.008 * (size - 0.5))
        dark = np.maximum(dark, soft((0.0165 + 0.007 * size) * np.interp(d, [2.2, 3.1], [1, 0.72]) - off) * (d > 1.16 + 0.1 * row) * (d < 3.16))
    return dark


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = girth_at(ring)
    s = t * girth

    colour = ramp(t, *FLANK)
    colour = mix(colour, colour * (0.86, 1.00, 1.16), 0.8 * step(0.30, 0.16, t) * step(0.30, 0.72, noise(d * 1.6, s * 3, 8)))
    # a golden band along the middle of the flank, strongest in front, and a cool shimmer below it
    gold = step(0.40, 0.47, t) * step(0.60, 0.50, t) * np.interp(d, [1.0, 1.3, 2.4, 3.1], [0.6, 1, 0.8, 0.5])
    colour = mix(colour, (255, 226, 132), 0.42 * gold * (0.55 + 0.45 * noise(d * 2.5, s * 5, 9)))
    colour = mix(colour, (206, 234, 250), 0.45 * step(0.58, 0.66, t) * step(0.84, 0.72, t) * step(0.35, 0.7, noise(d * 2.2, s * 4, 10)))
    # tiny scales: no net to be seen, only a fine glitter
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)
    colour = mix(colour, (255, 255, 248), 0.28 * (glitter > 0.80) * step(0.14, 0.40, t))
    colour *= (1 + 0.035 * (glitter - 0.5) + 0.05 * (noise(d * 5, s * 6, 1) - 0.5))[..., None]
    # the lateral line runs just above the middle, hardly seen
    colour = mix(colour, (188, 184, 140), 0.30 * (np.abs(t - 0.446) * girth < 0.0045) * step(1.2, 1.4, d) * step(3.2, 3.0, d))
    colour = mix(colour, STRIPE, 0.88 * markings(d, s, t, girth))
    colour = mix(colour, (34, 66, 64), 0.85 * soft(0.016 - s) * (d > 0.95))
    # the black spot below the pectoral fin, and the dark skin at the root of that fin
    colour = mix(colour, (20, 28, 34), 0.92 * soft(0.036 - np.hypot((d - 1.180) / 1.25, y - 0.622)))
    colour = mix(colour, (128, 128, 78), 0.60 * step(1.1, 0.5, np.hypot((d - 1.070) / 0.050, (y - 0.735) / 0.066)))
    # form, painted softly and the same on both sides, because the game lights each facet flat
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.78, 0.90, 1.0], [0.95, 1.0, 1.03, 1.02, 0.99, 0.975, 1.0])[..., None]
    colour *= (1 - 0.30 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.4))[..., None]
    # the stalk of the tail turns to the dusky yellow of the fin
    colour = mix(colour, (222, 206, 114), 0.65 * step(3.20, 3.36, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


PREOPERCLE = [(0.690, 0.930), (0.712, 0.800), (0.725, 0.680), (0.735, 0.560), (0.700, 0.470), (0.600, 0.425), (0.52, 0.42)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """An olive crown over silver cheeks and gill covers with a breath of gold."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 14, block(t) * 11, 2)
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    head = ramp(y, [0.36, 0.50, 0.66, 0.84, 0.98], [(252, 254, 255), (246, 250, 252), (242, 246, 238), (238, 236, 196), (214, 212, 146)])
    head = mix(head, (196, 226, 250), 0.50 * step(0.45, 0.70, noise(d * 5 + 2, y * 6, 4)) * step(0.54, 0.70, d) * sides * (y < 0.80))
    head = mix(head, (250, 222, 132), 0.50 * step(0.45, 0.75, noise(d * 5, y * 7 + 5, 6)) * step(0.50, 0.66, d) * sides * (y > 0.62))
    # the edge of the dark crown runs from the snout close over the eye to the upper corner of the gill cover
    crown = np.interp(d, [0.0, 0.10, 0.20, 0.28, 0.40, 0.55, 0.75, 1.00], [0.774, 0.798, 0.845, 0.888, 0.922, 0.935, 0.975, 0.985])
    head = mix(head, (142, 158, 104), 0.80 * step(crown - 0.055, crown - 0.012, y))
    # On the crown the colours of the back run on, strewn with small dark specks.
    girth = girth_at(ring)
    back = ramp(np.minimum(t, 0.17), *FLANK) * np.interp(d, [0.1, 0.5], [0.80, 1.0])[..., None]
    back = mix(back, back * (0.86, 1.00, 1.16), 0.8 * step(0.30, 0.16, t) * step(0.30, 0.72, noise(d * 1.6, t * girth * 3, 8)))
    pitch, way = 0.066, t * girth
    column, row = np.floor(d / pitch), np.floor(way / pitch)
    luck, other, size = (paintkit.cell_random(column, row, seed) for seed in (51, 52, 53))
    off = np.hypot(d - (column + 0.32 + 0.36 * luck) * pitch, way - (row + 0.32 + 0.36 * other) * pitch)
    back = mix(back, SPOT, 0.55 * soft(0.006 + 0.007 * size - off) * step(0.38, 0.50, d) * (d < 0.88))
    head = mix(head, back, step(crown - 0.008, crown + 0.008, y))
    head = mix(head, (40, 58, 54), 0.80 * step(0.13, 0.05, d) * (y > mouth(d) + 0.018))        # dusky tip of the snout
    head *= (1 + 0.05 * (fleck - 0.5))[..., None]

    # The clear lid in front of and behind the eye, an upright oval, with a pale rim.
    lid = np.hypot((d - 0.385) / 0.178, (y - 0.785) / 0.148)
    below = y < crown - 0.012
    head = mix(head, (216, 210, 160), 0.45 * step(1.0, 0.9, lid) * below)
    head = mix(head, (255, 255, 244), 0.60 * (np.abs(lid - 1.03) < 0.05) * below * (d > 0.40))
    head = mix(head, (128, 134, 104), 0.45 * (np.abs(lid - 1.13) < 0.035) * below * (d > 0.46))
    head = mix(head, (96, 104, 78), 0.55 * step(0.030, 0.012, paintkit.segment_distance(d, y, (0.150, 0.785), (0.250, 0.752))[0]))
    head = mix(head, (22, 34, 34), 0.75 * (np.hypot((d - 0.168) / 1.4, y - 0.826) < 0.012))    # nostril

    # Edge of the preopercle, the seam under the gill cover, and the free edge of the gill cover.
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    behind = d > edge
    head *= (1 - 0.11 * sides * ~behind * step(0.050, 0.008, crease) * (d > 0.50))[..., None]
    head = mix(head, (255, 255, 252), 0.70 * sides * behind * step(0.040, 0.012, crease) * below)
    head = mix(head, (116, 128, 118), 0.70 * sides * (crease < 0.0065) * below * (d > 0.52))
    seam, _ = paintkit.polyline_distance(d, y, [(0.760, 0.560), (0.860, 0.500), (0.975, 0.490)])
    head = mix(head, (150, 164, 166), 0.50 * (seam < 0.0060))
    head = mix(head, (255, 255, 255), 0.80 * (ring > GILL_RING - 0.15) * below * (k < 6.7))
    head = mix(head, (112, 124, 120), 0.45 * (np.abs(ring - GILL_RING + 0.18) < 0.022) * below * (k < 6.3))
    # a dusky shade on the gill cover, where the dark gills show through
    head = mix(head, (120, 132, 132), 0.45 * step(1.0, 0.2, np.hypot((d - 0.862) / 0.062, (y - 0.650) / 0.085)))

    # Lips: the long pale bone of the upper jaw with a thin line above it, and the dark cleft itself.
    cleft = mouth(d)
    jaw = (d < MOUTH_CORNER + 0.05) & (y > cleft - 0.02)
    head = mix(head, (240, 244, 240), 0.80 * jaw * (y < cleft + 0.040) * (d > 0.07))
    head = mix(head, (132, 142, 124), 0.40 * jaw * (np.abs(y - cleft - 0.048) < 0.0075) * (d > 0.08))
    head = mix(head, (58, 64, 66), 0.80 * (d < MOUTH_CORNER + 0.015) * (y > cleft - 0.02) * (y < cleft + 0.0105))
    return head


def paint_jaw(attrs):
    """The lower jaw: white, dusky only at its tip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(230, 236, 236), (240, 245, 247), (246, 250, 252), (252, 254, 255), (255, 255, 255)])
    colour = mix(colour, (92, 104, 94), 0.80 * step(0.075, 0.035, d))
    colour *= (1 + 0.04 * (noise(d * 14, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (92, 98, 98), 0.50 * (k < 1.10))


def paint_throat(attrs):
    """Inside the mouth: silver-white behind the lips; in the throat the arches of the gills with their long
    fine rakers like feathers, and between them the dark."""
    depth, down = attrs[..., 0], attrs[..., 1]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(depth, [0.0, 0.05, 0.20, 0.34, 0.60, 0.78, 1.0], [(126, 132, 126), (250, 252, 252), (240, 246, 248), (206, 218, 224), (112, 128, 140), (54, 62, 74), (22, 24, 34)])
    inside = (depth > 0.33) & (depth < 0.84)
    place = (depth - 0.33 + 0.10 * np.abs(down - 0.5)) / 0.115
    raker = (ys % 2 == 0) & (place % 1 > 0.30)
    colour = mix(colour, (222, 232, 236), 0.55 * inside * raker)
    colour = mix(colour, (250, 246, 240), 0.80 * inside * (place % 1 < 0.24))
    # ridges across the palate
    return mix(colour, (212, 222, 228), 0.45 * (depth > 0.07) * (depth < 0.31) * (xs % 5 == 0) * (down < 0.4))


def paint_side(attrs):
    """The stretched skin at the side of the mouth: silver-white with the long bone of the upper jaw in front."""
    d, y = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.05, 0.12, 0.30, 0.50], [(255, 255, 255), (246, 250, 252), (232, 242, 248), (240, 246, 248)])
    bone, _ = paintkit.polyline_distance(d, y, [(0.12, 0.72), (0.145, 0.60), (0.16, 0.47), (0.19, 0.36), (0.25, 0.28)])
    colour = mix(colour, (172, 188, 194), 0.55 * (np.abs(bone - 0.034) < 0.007) * (d > 0.13))
    colour = mix(colour, (196, 224, 244), 0.40 * step(0.45, 0.7, noise(d * 9, y * 9, 12)) * (d > 0.19))
    return mix(colour, (150, 160, 160), 0.45 * step(0.105, 0.092, d))


def paint_eye(attrs):
    """Large and round: a black pupil in a pale iris with a ring of gold, dusky at the top, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.3, 0.35, 0.9], [(255, 255, 248), (252, 252, 240), (238, 236, 202), (170, 170, 116)])
    colour = np.where(((radius > 0.52) & (radius < 0.62))[..., None], (255, 236, 160), colour)
    colour = np.where((radius <= 0.53)[..., None], (8, 10, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (128, 134, 104), colour)
    rim = ramp(b / EYE["radius"], [-1.2, -0.3, 0.5, 0.95], [(244, 248, 246), (232, 232, 208), (206, 204, 144), (74, 100, 78)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.022), np.abs(b - 0.026)) < 0.0095)[..., None], (250, 252, 252), colour)


THIN = 0.0046   # half the thickness of a drawn ray


def cut(m, dip=0.04):
    """Outline of a fin: slightly scalloped between its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal_1(m):
    """Clear yellowish membrane between slender spines, with a dark edge."""
    colour = ramp(m.along, [0.0, 0.5, 0.85, 1.0], [(196, 196, 134), (236, 230, 166), (206, 200, 138), (84, 88, 70)])
    colour = mix(colour, (126, 128, 84), 0.65 * (m.ray < 0.0060))
    colour = mix(colour, (64, 72, 58), 0.85 * (m.position < 0.035))
    return colour, cut(m, 0.12)


def paint_dorsal_2(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(176, 180, 122), (230, 220, 150), (110, 108, 80)])
    colour *= (1 - 0.26 * (m.ray < THIN))[..., None]
    return colour, cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(240, 242, 226), (222, 224, 200), (204, 206, 184)])
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    return colour, cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(206, 212, 204), (192, 200, 190), (174, 182, 172)])
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    return colour, cut(m, 0.05)


def paint_caudal(m):
    """Dusky yellow, with a dark hind edge that widens to black tips."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(226, 208, 112), (250, 224, 108), (244, 214, 104), (214, 186, 94)])
    colour = mix(colour, (176, 158, 84), 0.60 * step(0.86, 0.95, outer))
    colour = mix(colour, (38, 40, 36), 0.90 * step(0.0, 0.035, m.along - np.interp(outer, [0, 0.3, 0.8, 1], [0.93, 0.94, 0.90, 0.80])))
    colour *= (1 - 0.18 * (m.ray < 0.0050) * step(0.10, 0.30, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Yellowish and clear, dusky along the leading edge."""
    colour = ramp(m.position, [0.0, 0.12, 0.4, 1.0], [(112, 112, 60), (178, 164, 78), (210, 196, 108), (222, 212, 146)])
    colour *= (1 - 0.18 * (m.ray < THIN) * step(0.10, 0.25, m.along))[..., None]
    return colour, cut(m, 0.03)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("throat", paint_throat), ("side", paint_side)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    x, y = LAYOUT["gills"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (62, 44, 50), True
    for name, root, tip in (("finlet_up", (98, 120, 88), (206, 196, 124)), ("finlet_down", (238, 238, 214), (206, 200, 158))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = mix(np.full(3, 1.0) * np.array(root), tip, step(0.0, 0.05, attrs[mask][:, 1])[:, None])
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # It never rests: even at its slowest it beats its tail and carries itself on its spread pectoral fins.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 2.2, 40), ("tail", 5.2, 95), ("caudal_fin", 7.5, 150)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-30 + 7 * animkit.sine(phase, 2, l)), s * (6 + 6 * animkit.sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 2 * animkit.sine(phase, 1, l), 0, s * 3))
        idle.rotate(f"gill_{side}", lambda phase, s=sign: (0, s * (1.2 * animkit.sine(phase, 2, 0) - 1.2), 0))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 2), 0, 0))
    fold_dorsal(idle, 14, 0.0)
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (-1.0 + 0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two and a half small beats a second. The front stays stiff, the stalk and the fin do the work.
    swim = animkit.Clip(0.4, 14)
    animkit.yaw_wave(swim, [("body", -1.1, 0), ("rear", 4.2, 40), ("tail", 10.0, 95), ("caudal_fin", 13.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * -8, sign * 4))
        swim.hold(f"pelvic_{side}", "rotation", (14, sign * 5, sign * 4))
    fold_dorsal(swim, 44, 0.03)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.167, 8)
    animkit.yaw_wave(dart, [("body", -2.2, 0), ("rear", 7.5, 40), ("tail", 15.0, 95), ("caudal_fin", 19.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 6, sign * -2))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 10, sign * 8))
    fold_dorsal(dart, 62, 0.07)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(0.9, 27)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.14 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.40 + 0.18 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 - 12 * max(0.0, curl(phase)) * (s > 0)), 0))
    flop.rotate("gill_right", lambda phase: (0, -6 * max(0.0, animkit.sine(phase, 2, 90)), 0))
    fold_dorsal(flop, 30, 0.02)
    clips["flop"] = flop

    # Straining plankton, played on top of the others: the mouth enormous, the gill covers spread.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0)).hold("jaw", "scale", (JAW_SPREAD, 1, 1))
    gape.hold("cheeks", "scale", (CHEEK_SPREAD, 1, 1))
    gape.hold("throat", "rotation", (POUCH, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        gape.hold(f"gill_{side}", "rotation", (0, -sign * FLARE, 0)).hold(f"gill_{side}", "scale", (1, 1, 0.82))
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
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
