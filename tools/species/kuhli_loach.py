"""Kuhli loach (Pangio kuhlii): model, texture and animations.

    python tools/species/kuhli_loach.py            writes the three asset files
    python tools/species/kuhli_loach.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. It
lies on its belly most of the time, so the belly is at 0.02 and everything rests just above the ground.
Outline and places of the fins follow a side plate of the species, the colours photographs of living ones.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "kuhli_loach"
WIDTH, HEIGHT = 512, 128
DENSITY = 300       # texels per unit: a texel is a fifth of a millimetre of fish
EYE_DENSITY = 520
LENGTH = 1.28


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. A slim, slightly flattened
# ribbon of nearly even height, which hardly narrows before the tail fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.155, 0.123, 0.022, 0.0450),
    (0.260, 0.143, 0.020, 0.0510),
    (0.400, 0.156, 0.019, 0.0535),
    (0.560, 0.161, 0.019, 0.0540),
    (0.720, 0.160, 0.019, 0.0520),
    (0.880, 0.153, 0.023, 0.0450),
    (1.030, 0.145, 0.030, 0.0340),
    (1.150, 0.143, 0.034, 0.0180),
])
# body | mid | rear | tail | caudal fin. Each lies within a dark bar, where a bend shows least.
JOINTS = (0.405, 0.666, 0.856, 1.150)
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. High flanks, a little flat below, where the fish lies on it.
BODY_SHAPE = [(0.54, 0.055), (0.92, 0.270), (1.00, 0.570), (0.66, 0.910)]
TAIL_SHAPE = [(0.46, 0.060), (0.90, 0.280), (1.00, 0.560), (0.56, 0.920)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the ring of the upper jaw; the point after it is the palate

# The head, ring by ring: d, half width x and height y of every point. Small and blunt, the snout juts out over
# the low mouth. The eye lies high, between points 1 and 2.
HEAD = [
    [(0.008, 0.000, 0.0870), (0.008, 0.015, 0.0840), (0.009, 0.026, 0.0720), (0.012, 0.026, 0.0600), (0.018, 0.017, 0.053), (0.018, 0.000, 0.053)],
    # corner of the mouth: the last point is the throat behind the lower jaw
    [(0.044, 0.000, 0.1015), (0.044, 0.022, 0.0980), (0.044, 0.036, 0.0780), (0.045, 0.036, 0.0610), (0.047, 0.028, 0.0450), (0.050, 0.000, 0.0330)],
    [(0.096, 0.000, 0.1140), (0.096, 0.025, 0.1100), (0.096, 0.040, 0.0860), (0.096, 0.043, 0.0650), (0.094, 0.032, 0.0340), (0.090, 0.000, 0.0250)],
    # rear edge of the gill cover, swept forward to the throat
    [(0.146, 0.000, 0.1210), (0.149, 0.027, 0.1165), (0.156, 0.045, 0.0940), (0.160, 0.049, 0.0660), (0.148, 0.034, 0.0310), (0.128, 0.000, 0.0220)],
]
STEP = (0.0, 0.0, 0.0030, 0.0045, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.001, 0)], axis=1)
    between = [0.5 * a + 0.5 * b for a, b in zip(np.array(BODY_SHAPE), np.array(TAIL_SHAPE))]
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.012, 0.018, 0.028, 0.030, 0.018, 0.012)
    return [
        *head,
        shoulder,
        section(0.255, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], between),
        section(1.030, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_MID, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 6, 7, 8, 10
EYE = dict(d=0.074, y=0.0920, radius=0.0092)
EYE_RIM = 1.12
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "dorsal": (420, 2), "anal": (462, 2), "pectoral": (366, 62), "pelvic": (402, 62),
          "jaw": (434, 62), "barbel": (366, 98), "eye": (460, 62), "mouth": (480, 62), "gills": (490, 62), "lip": (500, 62)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, ANAL_START = 0.800, 0.875


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: small and short, far back between pelvic and anal fin, its outline round.
    bases = np.linspace(DORSAL_START, 0.866, 8)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(0.832, 0.197), (0.848, 0.212), (0.868, 0.215), (0.889, 0.207), (0.902, 0.192), (0.904, 0.176), (0.896, 0.164)], 8))]
    # Anal: smaller, laid back.
    bases = np.linspace(ANAL_START, 0.930, 6)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(0.912, -0.009), (0.930, -0.018), (0.954, -0.019), (0.976, -0.009), (0.986, 0.005), (0.982, 0.016)], 6))]
    # Tail fin: cut off nearly straight, with round corners.
    contour = [(1.236, 0.163), (1.260, 0.164), (1.270, 0.156), (1.277, 0.122), (1.280, 0.088),
               (1.277, 0.054), (1.270, 0.020), (1.260, 0.012), (1.236, 0.013)]
    heights = np.linspace(0.1415, 0.0355, 13)
    caudal = [((1.152 + 0.014 * (1 - abs(s)), h), tuple(t)) for s, h, t in zip(np.linspace(-1, 1, 13), heights, along_contour(contour, 13))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.070, 0.024), (0.084, 0.018), (0.089, 0.006), (0.085, -0.009), (0.073, -0.021), (0.055, -0.028)], 7)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.010, -0.010, 7), pectoral_tips)]
    pelvic_tips = along_contour([(0.050, 0.015), (0.060, 0.010), (0.063, 0.000), (0.058, -0.011), (0.046, -0.018)], 5)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.007, -0.007, 5), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7], embed=0.012, pad=0.0035),
        "anal": Fin(anal, [0, 2, 5], embed=0.012, pad=0.0035),
        "caudal": Fin(caudal, [0, 2, 6, 10, 12], embed=0.020, pad=0.0035),
        "pectoral": Fin(pectoral, [0, 3, 6], embed=0.014, pad=0.0035),
        "pelvic": Fin(pelvic, [0, 2, 4], embed=0.012, pad=0.0035),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are spread to the
# sides and nearly level, as on a fish that rests on the ground.
PECTORAL_ORIGIN = np.array([0.036, 0.036, z(0.176)])
PECTORAL_ALONG = unit([0.66, -0.16, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 0.30, -0.72]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.026, 0.026, z(0.672)])
PELVIC_ALONG = unit([0.56, -0.12, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.78, 0.24, -0.58]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.021, 0.015, 0.0535, 0.0430), (0.056, 0.0275, 0.0460, 0.0290)]
JAW_PIVOT = (0, 0.044, z(0.048))
GAPE = 24

# The six barbels, those of the right side as points (d, x, y) from root to tip, and their width there: two at
# the snout, the last at the corner of the mouth. They are wider than the real ones, or they would vanish.
BARBELS = {
    "snout": ([(0.011, 0.013, 0.066), (-0.008, 0.021, 0.060), (-0.026, 0.031, 0.046)], (0.0090, 0.0072, 0.0045)),
    "lip": ([(0.017, 0.020, 0.057), (0.006, 0.033, 0.046), (0.000, 0.045, 0.030)], (0.0090, 0.0072, 0.0045)),
    "corner": ([(0.038, 0.027, 0.050), (0.045, 0.041, 0.036), (0.061, 0.053, 0.019)], (0.0092, 0.0076, 0.0045)),
}
BARBEL_ROW = {name: 6 * i for i, name in enumerate(BARBELS)}  # height of each one's strip on the texture


def add_barbel(mesh, name, side, stations=(0, 1, 2), wide=1.0, mirrored=False):
    """A strip that lies aslant, so that it shows from the side, from above and from the front."""
    points, widths = BARBELS[name]
    points = np.array([(x, y, z(d)) for d, x, y in points])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    flip, x, y = np.array([side, 1, 1]), LAYOUT["barbel"][0], LAYOUT["barbel"][1] + BARBEL_ROW[name] + 3
    course = np.gradient(points, axis=0)
    rows = []
    for i in stations:
        ahead = unit(course[i])
        level = unit(np.cross(ahead, (0, 1, 0)))
        across = unit(level + np.cross(level, ahead))
        rows.append([((points[i] + w * wide * across) * flip, (x + arc[i] * DENSITY, y + 2 * np.sign(w)), (arc[i] / arc[-1], np.sign(w), list(BARBELS).index(name)))
                     for w in (-widths[i] / 2, widths[i] / 2)])
    for (a, b), (c, e) in zip(rows, rows[1:]):
        quad = [a, c, e, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                 mirrored=mirrored or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.09, 0))
    body = model.bone("body", "root", (0, 0.09, z(BODY_PIVOT)))
    mid = model.bone("mid", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "mid", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # Each fin hangs on the part of the body it stands on, or it would come off when the long body bends.
    model.bone("dorsal_fin_1", "rear", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "tail", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    model.bone("barbel_left", "body", (-0.020, 0.058, z(0.022)))
    model.bone("barbel_right", "body", (0.020, 0.058, z(0.022)))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MID else mid if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # the palate, down to the throat
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:             # the edge of the gill cover
            if 1 <= k <= 3:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]
    tip = {j: (ring[j], flat[j], j, girth[j]) for j in range(LIP + 1)}
    tip["n"] = np.array([0, 0.068, z(0.0)]), (flat[0] + flat[LIP]) / 2, 2.2, (girth[0] + girth[LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, 2, "n"), (2, 3, 4, "n")):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)
    body.add([ring[LIP], ring[LIP] * (-1, 1, 1), tip["n"][0]], patch("lip")[:3], outward=(0, -0.3, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, slope in ((FIRST_MID, mid, 0.26), (FIRST_REAR, rear, 0.26), (FIRST_TAIL, tail, 0.24), (FIRST_CAUDAL, caudal, 0.24)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.005 + 0.42 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a small shallow trough of its own, so that the mouth can open.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip, z(d)), (w, lip, z(d + 0.002)), (0.72 * w, chin + 0.12 * depth, z(d + 0.001)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + (4, 0) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    jaw.add([front[1], front[2], front[2] * (-1, 1, 1), front[1] * (-1, 1, 1)], [chin.flat[0][j] + chin_corner + (dx, 0) for j, dx in ((1, 1), (2, 1), (2, 4), (1, 4))],
            outward=(0, 0, -1), island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in (1, 2, 2, 1)], mirrored=True)

    # Barbels.
    for name, side in (("right", 1), ("left", -1)):
        for barbel in BARBELS:
            add_barbel(model.mesh(f"barbel_{name}"), barbel, side)

    # Eyes: a low dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 1), (2, 1), (2, 2), (1, 2))])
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

    angles = np.radians([45, 135, 225, 315])
    outer = [eye_point(EYE["radius"] * EYE_RIM * 1.36, a, -0.0004) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.86, a, 0.0020) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in [[outer[j], outer[(j + 1) % 4], inner[(j + 1) % 4], inner[j]] for j in range(4)] + [inner]:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_MID), "mid": (FIRST_MID, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.0012)[:2] for a in angles], keep=("caudal",), without=("jaw",), tolerance=0.0090)
    # From afar one quad is enough for a barbel, a little wider.
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        for barbel in BARBELS:
            add_barbel(far, barbel, side, stations=(0, 2), wide=1.3, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

GROUND = ([0.00, 0.12, 0.28, 0.45, 0.60, 0.74, 0.86, 1.00],
          [(212, 136, 92), (218, 142, 98), (228, 158, 116), (244, 190, 150), (250, 206, 172), (250, 216, 188), (248, 222, 202), (244, 220, 204)])
DARK, DARKER = (70, 47, 42), (46, 30, 30)
# The bars behind the head: middle and half width on the back, and how far down the flank they reach (share of the
# way from back to belly). Uneven, as on every one of these fish.
BARS = [(0.224, 0.033, 0.70), (0.313, 0.037, 0.78), (0.402, 0.030, 0.69), (0.489, 0.037, 0.80), (0.580, 0.034, 0.73), (0.664, 0.030, 0.81),
        (0.751, 0.037, 0.75), (0.842, 0.033, 0.82), (0.926, 0.030, 0.75), (1.010, 0.034, 0.83), (1.093, 0.028, 0.79)]
BRIDGE = (0.531, 0.18, 0.47)   # one gap closed halfway down, as most of them have one: where, from and to which share of the girth
BAND = 1.137        # where the dark band on the root of the tail fin begins


def barred(colour, d, t):
    """Broad dark bars, wider than the gaps, that taper downwards and end above the belly."""
    v = t * 0.21
    p = d + 0.010 * (noise(d * 40, v * 50, 31) - 0.5) + 0.004 * (noise(d * 120, v * 120, 32) - 0.5)
    inside = np.full(np.shape(d), -1.0)     # how deep inside a bar, in units of length
    for n, (middle, half, reach) in enumerate(BARS):
        lean = 0.010 * (paintkit.cell_random(n, 7, 33) - 0.3) * t
        width = half * np.interp(t / reach, [0.0, 0.35, 0.70, 0.88, 1.0, 1.08], [1.0, 0.97, 0.84, 0.66, 0.36, -0.3])
        inside = np.maximum(inside, width - np.abs(p - middle - lean))
    middle, high, low = BRIDGE
    ends = 0.21 * np.minimum(t - high - 0.03 * np.cos((p - middle) * 90), low + 0.05 * np.cos((p - middle) * 90) - t)
    inside = np.maximum(inside, np.minimum(ends, 0.030 - np.abs(p - middle)))
    dark = mix(np.broadcast_to(np.array(DARKER, float), colour.shape), DARK, 0.85 * step(0.004, 0.020, inside) * step(0.10, 0.45, t))
    dark = dark * (1 + 0.12 * (noise(d * 90, v * 110, 34) - 0.5))[..., None]
    # a paler seam along the edge sets the bars off
    colour = mix(colour, (250, 216, 170), 0.30 * step(-0.010, -0.002, inside) * step(0.1, 0.3, t))
    return mix(colour, dark, 0.96 * step(-0.0016, 0.0018, inside))


def tail_root(d, y):
    """The dark band where the skin runs out over the tail fin. The painters of both use it, so no edge shows."""
    colour = np.broadcast_to(np.array(DARKER, float), (*np.shape(d), 3))
    return colour * (1 + 0.14 * (noise(d * 60, y * 70, 11) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    wave = 0.05 * (noise(d * 12, t * 4, 1) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.1, 0.4, t), 0, 1), *GROUND)
    colour *= (1 + 0.06 * (noise(d * 26, t * 7, 3) - 0.5) + 0.04 * (noise(d * 80, t * 20, 4) - 0.5))[..., None]
    colour = barred(colour, d, t)
    # The lighting shades each flat face: painted form only rounds the edges between them a little.
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.96, 0.99, 1.03, 1.05, 1.03, 0.98])[..., None]
    # wet sheen high on the flank, and the fine line along the middle of it
    colour = mix(colour, (206, 176, 176), 0.16 * step(0.05, 0.0, np.abs(t - 0.31)) * step(0.35, 0.65, noise(d * 14, 3, 6)))
    colour = mix(colour, (38, 25, 25), 0.16 * step(0.018, 0.006, np.abs(t - 0.50)) * step(0.24, 0.32, d))
    edge = BAND + 0.006 * (noise(y * 90, 2, 8) - 0.5)
    colour = mix(colour, tail_root(d, y), step(edge - 0.002, edge + 0.002, d))
    # flesh-coloured root of the pectoral fin, and the shadow under the edge of the gill cover
    colour = mix(colour, (240, 190, 164), 0.55 * step(1.0, 0.3, np.hypot((d - 0.176) / 0.020, (y - 0.036) / 0.014)))
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.24 * step(0.14, 0.02, behind) * step(1.2, 2.0, k) * step(4.2, 3.4, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def paint_head(x, y, d, k, ring, t):
    """A dark mask: snout, a bar through the eye and one over the gill cover, with pale bands between them that
    widen into the pale throat."""
    head = ramp(t, [0.0, 0.30, 0.55, 0.75, 1.0], [(214, 140, 96), (226, 158, 116), (247, 204, 170), (248, 216, 190), (244, 218, 202)])
    head *= (1 + 0.06 * (noise(d * 50, y * 60, 22) - 0.5))[..., None]
    p = d + 0.006 * (noise(d * 70, t * 12, 21) - 0.5)
    lean = 0.010 * (t - 0.3)                # the bars run a little forward and down
    snout = step(0.0345, 0.0315, p + 0.5 * lean) * step(0.92, 0.80, t)
    # through the eye, narrower below it
    eye_bar = step(-0.0015, 0.0015, np.interp(t, [0.0, 0.45, 0.70, 0.78], [0.0195, 0.0190, 0.0120, -0.004]) - np.abs(p - 0.0735 + lean))
    cover = step(-0.0015, 0.0015, np.interp(t, [0.0, 0.45, 0.68, 0.76], [0.0190, 0.0200, 0.0130, -0.004]) - np.abs(p - 0.1290 + 0.4 * lean))
    bars = np.maximum(np.maximum(0.86 * snout, eye_bar), 0.96 * cover)
    dark = np.array(DARKER) * (1 + 0.16 * (noise(d * 90, y * 90, 24) - 0.5))[..., None]
    dark = mix(dark, (92, 66, 72), 0.40 * step(1.0, 0.2, np.hypot((d - 0.130) / 0.018, (y - 0.070) / 0.022)))  # sheen on the gill cover
    head = mix(head, dark, 0.95 * bars)
    # fleshy pale lip above a dark slit
    lip_line = np.interp(d, [0.018, 0.047], [0.0530, 0.0450])
    head = mix(head, (232, 176, 146), 0.65 * step(0.0065, 0.0025, np.abs(y - lip_line - 0.003)) * (d < 0.047) * (k > 2.9))
    # rear membrane of the gill cover, with a crease in front of it
    rim, side = GILL_RING - ring, step(1.2, 2.0, k) * step(4.4, 3.8, k)
    head *= (1 - 0.14 * side * step(0.08, 0.02, np.abs(rim - 0.20)))[..., None]
    # the nostril before the eye
    return mix(head, (40, 26, 26), 0.60 * (np.hypot(d - 0.049, y - 0.0880) < 0.0027) * (k > 1) * (k < 2))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(226, 172, 146), (236, 192, 164), (242, 210, 188), (242, 216, 198)])
    return colour * (1 + 0.05 * (noise(d * 80, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Tiny: a black pupil in a pale coppery ring, which alone sets it off from the dark bar, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(196, 160, 128), (176, 138, 108), (134, 102, 86)])
    colour = np.where((radius < 0.66)[..., None], (14, 12, 14), colour)
    colour = np.where((radius > 0.98)[..., None], (40, 27, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.15)[..., None], (228, 230, 226), colour)
    return colour, radius <= 1.12


def paint_barbel(attrs):
    """Flesh-coloured, dusky at the root."""
    return ramp(attrs[..., 0], [0.0, 0.25, 0.6, 1.0], [(150, 104, 86), (192, 142, 116), (216, 170, 144), (228, 188, 164)])


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def membrane(m, colours, seed, rays, strength=0.45, thickness=0.0021):
    """Nearly clear pinkish skin between darker rays."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], colours)
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    return mix(colour, rays, strength * (m.ray < thickness) * step(0.0, 0.10, m.along))


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, [(212, 154, 122), (240, 194, 164), (248, 212, 188), (242, 198, 174)], 41, (146, 96, 82), 0.52)
    # the bar on the back below runs out over the root
    return mix(colour, DARKER, 0.55 * step(0.26, 0.05, m.along) * step(0.80, 0.60, m.position)), rounded(m, 0.05)


def paint_anal(m, p, q, fin):
    return membrane(m, [(238, 200, 176), (238, 204, 182), (240, 210, 190), (236, 196, 174)], 51, (204, 146, 122), 0.45), rounded(m, 0.05)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, [(232, 180, 150), (240, 196, 168), (248, 212, 190), (244, 204, 180)], 71, (124, 82, 72), 0.58)
    # the band on the root frays out along the rays
    reach = 0.022 + 0.022 * (m.ray < 0.0024) + 0.010 * (noise(q * 90, 4, 72) - 0.5)
    band = step(0.006, -0.004, p - 1.158 - reach)
    colour = mix(colour, tail_root(p, q), band)
    return colour, rounded(m, 0.03)


def paint_pectoral(m, p, q, fin):
    return membrane(m, [(236, 188, 160), (236, 196, 172), (240, 206, 186), (238, 198, 178)], 81, (196, 138, 114), 0.50), rounded(m, 0.06)


def paint_pelvic(m, p, q, fin):
    return membrane(m, [(238, 196, 170), (238, 202, 180), (240, 208, 188), (236, 198, 178)], 91, (200, 144, 120), 0.45), rounded(m, 0.06)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (168, 100, 92)), ("gills", (92, 54, 48)), ("lip", (226, 172, 146))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

BODY_PIVOT = 0.21


def eel_wave(clip, head, tail, wavelength=1.22, cycles=1.0):
    """A wave that runs down the whole body. Every point swings sideways, by `head` at the snout and by `tail` at
    the tip of the tail, later the further back it lies; each bone is the chord of that curve between its joints,
    so the bones follow one smooth line instead of angles guessed for each."""
    def swing(d):
        share = d / LENGTH
        reach = head + (tail - head) * share ** 1.4
        return reach * np.exp(-2j * np.pi * d / wavelength)
    ends = [0.0, *JOINTS, LENGTH]
    before = 0.0
    for bone, a, b in zip(("body", "mid", "rear", "tail", "caudal_fin"), ends, ends[1:]):
        slope = (swing(b) - swing(a)) / (b - a)
        turn = (slope - before) * 180 / np.pi
        before = slope
        clip.rotate(bone, lambda phase, w=turn: (0, float(np.imag(w * np.exp(2j * np.pi * cycles * phase))), 0))
        if bone == "body":
            place = swing(a) + slope * (BODY_PIVOT - a)
    clip.track("body", "position", lambda phase: (float(np.imag(place * np.exp(2j * np.pi * cycles * phase))), 0, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Lying on its belly, the fins spread on the ground: it breathes, the barbels feel about a little, each side in
    # its own time, and the tip of the tail stirs.
    idle = animkit.Clip(3.6, 54)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 3, 0)) ** 1.5, 0, 0))
    idle.rotate("barbel_right", lambda phase: (3 * sine(phase, 1, 40) + 2 * sine(phase, 3, 200), 5 * sine(phase, 1, 0) + 2 * sine(phase, 2, 70), 0))
    idle.rotate("barbel_left", lambda phase: (3 * sine(phase, 1, 230) + 2 * sine(phase, 2, 20), 5 * sine(phase, 1, 130) + 2 * sine(phase, 3, 310), 0))
    animkit.yaw_wave(idle, [("tail", 0.8, 0), ("caudal_fin", 2.2, 60)])
    idle.hold("anal_fin", "rotation", (0, 0, 62))   # it lies on its side under the tail
    clips["idle"] = idle

    # Swimming like an eel, just above the ground: 2 beats a second, and even the head swings.
    swim = animkit.Clip(0.5, 18)
    eel_wave(swim, 0.021, 0.076)
    swim.hold("root", "position", (0, 0.03, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (24 + 3 * sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * (14 + 3 * sine(phase, 1, 90 * s)), 0))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 16 + 3 * sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: the same wave, wider and three times as fast, all fins laid against the body.
    dart = animkit.Clip(0.1667, 12)
    eel_wave(dart, 0.027, 0.092)
    dart.hold("root", "position", (0, 0.03, 0))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.75, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 28, 0))
        dart.hold(f"barbel_{side}", "rotation", (0, sign * 34, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("anal_fin", "scale", (1, 0.6, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: it writhes in two bursts, then lies still but for a twitch, gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase, lag=0.0):
        beat = np.sin(2 * np.pi * 3 * phase - np.radians(lag)) * np.sin(np.pi * min(1.0, phase * 1.5)) ** 0.5
        return beat * (1.0 if beat > 0 else 0.45) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.030 + 0.11 * max(0.0, -curl(phase, 25)), 0))
    for bone, degrees, lag in (("body", 9, 0), ("mid", -12, 0), ("rear", -16, 20), ("tail", -18, 40), ("caudal_fin", -14, 60)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * curl(phase, l), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for name in ("pectoral", "pelvic"):
        flop.hold(f"{name}_left", "scale", (0.15, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 30 - 14 * max(0.0, curl(phase)), 0))
    flop.hold("barbel_left", "scale", (0.45, 1, 1))
    clips["flop"] = flop

    # Holds the small mouth open, for a gulp of air at the surface; the game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
