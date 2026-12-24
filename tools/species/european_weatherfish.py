"""European weatherfish (Misgurnus fossilis): model, texture and animations.

    python tools/species/european_weatherfish.py            writes the three asset files
    python tools/species/european_weatherfish.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. It
lies on its belly most of the time, so the belly is at 0.02 and everything rests just above the ground.
Outline, stripes and places of the fins were measured on photographs taken from the side. Longer and lower than
the pond loach, with a shorter head, and striped lengthwise where that one is marbled.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_weatherfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 172       # texels per unit: a texel is a third of a millimetre of fish
EYE_DENSITY = 270
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. A tube as high in front as
# behind. The tail is flattened from the sides, and its height is that of the flesh with the crests on it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.48, 0.326, 0.026, 0.128),
    (0.70, 0.348, 0.021, 0.142),
    (1.20, 0.364, 0.020, 0.147),
    (1.55, 0.364, 0.020, 0.142),
    (1.82, 0.357, 0.024, 0.130),
    (2.10, 0.343, 0.036, 0.110),
    (2.44, 0.329, 0.052, 0.076),
    (2.76, 0.332, 0.055, 0.036),
])
JOINTS = (0.90, 1.40, 1.90, 2.32, 2.76)   # body | mid | rear | tail | tail end | caudal fin
AXIS = 0.193                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Round in front, a little flat below, where the fish lies on
# it. On the tail the first and the last are where the flesh ends and the low crests begin.
BODY_SHAPE = [(0.50, 0.060), (0.87, 0.240), (1.00, 0.510), (0.89, 0.775), (0.55, 0.950)]
TAIL_SHAPE = [(0.24, 0.140), (0.80, 0.285), (1.00, 0.500), (0.80, 0.715), (0.24, 0.860)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the ring of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. A blunt cone, whose snout juts out over
# the small mouth. The eye lies high, between points 2 and 3.
HEAD = [
    [(0.013, 0.000, 0.220), (0.014, 0.036, 0.212), (0.019, 0.064, 0.189), (0.026, 0.077, 0.158), (0.030, 0.066, 0.127),
     (0.046, 0.028, 0.124), (0.040, 0.000, 0.124)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(0.115, 0.000, 0.268), (0.115, 0.048, 0.260), (0.115, 0.084, 0.228), (0.115, 0.097, 0.172), (0.120, 0.082, 0.116),
     (0.124, 0.050, 0.080), (0.124, 0.000, 0.071)],
    [(0.300, 0.000, 0.306), (0.300, 0.058, 0.297), (0.300, 0.103, 0.261), (0.300, 0.123, 0.184), (0.294, 0.110, 0.102),
     (0.282, 0.067, 0.049), (0.276, 0.000, 0.038)],
    # rear edge of the gill cover, swept forward to the throat
    [(0.462, 0.000, 0.325), (0.467, 0.066, 0.313), (0.482, 0.116, 0.268), (0.496, 0.139, 0.176), (0.478, 0.126, 0.092),
     (0.432, 0.078, 0.038), (0.392, 0.000, 0.028)],
]
STEP = (0.0, 0.0, 0.007, 0.013, 0.012, 0.005, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    between = [0.3 * a + 0.7 * b for a, b in zip(np.array(BODY_SHAPE), np.array(TAIL_SHAPE))]
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[4], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.035, 0.060, 0.090, 0.105, 0.090, 0.060, 0.035)
    return [
        *head,
        shoulder,
        section([0.69, 0.69, 0.70, 0.71, 0.70, 0.68, 0.67], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], between),
        section(JOINTS[3], TAIL_SHAPE),
        section(2.54, TAIL_SHAPE),
        section(JOINTS[4], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_MID, FIRST_REAR, FIRST_TAIL, FIRST_END, FIRST_CAUDAL = 1, 3, 6, 7, 8, 9, 11
EYE = dict(d=0.205, y=0.221, radius=0.024)
EYE_RIM = 1.12
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 112), "dorsal": (96, 112), "anal": (160, 112), "pectoral": (224, 112), "pelvic": (290, 112),
          "jaw": (330, 112), "barbel": (364, 112), "eye": (420, 112), "mouth": (440, 112), "gills": (450, 112), "lip": (460, 112)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, ANAL_START = 1.670, 2.125


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: ten rays on a short base behind the middle of the body; it leans back and its outline is round.
    bases = np.linspace(DORSAL_START, 1.860, 9)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(1.728, 0.462), (1.766, 0.516), (1.816, 0.546), (1.872, 0.546), (1.922, 0.520), (1.950, 0.474), (1.952, 0.424), (1.934, 0.380)], 9))]
    # Anal: smaller, laid back.
    bases = np.linspace(ANAL_START, 2.285, 7)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(2.200, -0.030), (2.245, -0.058), (2.300, -0.062), (2.360, -0.040), (2.396, -0.002), (2.398, 0.030)], 7))]
    # Tail fin: a broad rounded fan that takes up the line of the keels.
    half = [(2.930, 0.170), (3.010, 0.189), (3.085, 0.180), (3.145, 0.148), (3.185, 0.085)]
    contour = [(d, AXIS + h) for d, h in half] + [(LENGTH, AXIS)] + [(d, AXIS - h) for d, h in half[::-1]]
    heights = np.linspace(0.330, 0.057, 15)
    caudal = [((2.767 + 0.040 * (1 - abs(s)), h), tuple(t)) for s, h, t in zip(np.linspace(-1, 1, 15), heights, along_contour(contour, 15))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.215, 0.078), (0.256, 0.062), (0.272, 0.026), (0.260, -0.018), (0.226, -0.060), (0.178, -0.090), (0.124, -0.098)], 9)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.030, -0.030, 9), pectoral_tips)]
    pelvic_tips = along_contour([(0.128, 0.044), (0.158, 0.034), (0.168, 0.006), (0.158, -0.028), (0.130, -0.052), (0.092, -0.056)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.019, -0.019, 6), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], embed=0.032, pad=0.006),
        "anal": Fin(anal, [0, 3, 6], embed=0.032, pad=0.006),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], embed=0.058, pad=0.006),
        "pectoral": Fin(pectoral, [0, 3, 6, 8], embed=0.038, pad=0.006),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.032, pad=0.006),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are spread to the
# sides and nearly level, as on a fish that rests on the ground.
PECTORAL_ORIGIN = np.array([0.104, 0.066, z(0.545)])
PECTORAL_ALONG = unit([0.76, -0.12, 0.64])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 0.22, -0.72]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.058, 0.038, z(1.745)])
PELVIC_ALONG = unit([0.60, -0.09, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.78, 0.20, -0.58]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.054, 0.057, 0.125, 0.094), (0.158, 0.094, 0.118, 0.058)]
JAW_PIVOT = (0, 0.108, z(0.130))
GAPE = 24

# The ten barbels, those of the right side as points (d, x, y) from root to tip, and their width there: three
# around the upper lip, the last at the corner of the mouth, and two short ones on the lower lip. They are held
# forward and spread like a fan. They are wider than the real ones, or they would vanish.
BARBELS = {
    "snout": ([(0.034, 0.034, 0.186), (-0.056, 0.066, 0.222), (-0.138, 0.112, 0.232)], (0.024, 0.018, 0.009)),
    "lip": ([(0.044, 0.062, 0.146), (-0.034, 0.108, 0.136), (-0.104, 0.170, 0.102)], (0.025, 0.019, 0.010)),
    "corner": ([(0.098, 0.080, 0.118), (0.066, 0.136, 0.074), (0.040, 0.204, 0.022)], (0.026, 0.020, 0.010)),
    "chin_outer": ([(0.086, 0.056, 0.104), (0.082, 0.076, 0.058), (0.096, 0.104, 0.018)], (0.019, 0.015, 0.008)),
    "chin_inner": ([(0.070, 0.020, 0.100), (0.054, 0.030, 0.058), (0.056, 0.044, 0.018)], (0.018, 0.015, 0.008)),
}
UPPER = ("snout", "lip", "corner")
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
    model.bone("root", None, (0, 0.19, 0))
    body = model.bone("body", "root", (0, 0.19, z(BODY_PIVOT)))
    mid = model.bone("mid", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "mid", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    tail_end = model.bone("tail_end", "tail", middle(JOINTS[3]))
    caudal = model.bone("caudal_fin", "tail_end", middle(JOINTS[4]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # Each fin hangs on the part of the body it stands on, or it would come off when the long body bends.
    model.bone("dorsal_fin_1", "rear", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "tail", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    model.bone("barbel_left", "body", (-0.054, 0.150, z(0.062)))
    model.bone("barbel_right", "body", (0.054, 0.150, z(0.062)))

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
        mesh = body if i < FIRST_MID else mid if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_END else tail_end if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # the palate, down to the throat
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:             # the edge of the gill cover
            if 1 <= k <= 4:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]
    tip = {j: (ring[j], flat[j], j, girth[j]) for j in range(LIP + 1)}
    tip["n"] = np.array([0, 0.176, z(0.0)]), (flat[0] + flat[LIP]) / 2, 2.2, (girth[0] + girth[LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, 2, "n"), (2, 3, 4, "n")):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)
    body.add([ring[LIP], ring[LIP] * (-1, 1, 1), tip["n"][0]], patch("lip")[:3], outward=(0, -0.3, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, slope in ((FIRST_MID, mid, 0.26), (FIRST_REAR, rear, 0.26), (FIRST_TAIL, tail, 0.24), (FIRST_END, tail_end, 0.24), (FIRST_CAUDAL, caudal, 0.24)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.010 + 0.42 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a small shallow trough of its own, so that the mouth can open.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip, z(d)), (w, lip, z(d + 0.006)), (0.72 * w, chin + 0.12 * depth, z(d + 0.003)), (0, chin, z(d))]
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
            add_barbel(model.mesh(f"barbel_{name}") if barbel in UPPER else jaw, barbel, side)

    # Eyes: a low dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM * 1.36, a, -0.003) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.86, a, 0.008) for a in angles]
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

    model.add_far(loft, corner, {"body": (0, FIRST_MID), "mid": (FIRST_MID, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_END), "tail_end": (FIRST_END, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.004)[:2] for a in angles], keep=("caudal",), without=("jaw",), tolerance=0.0086)
    # From afar one quad is enough for a barbel, a little wider; those of the chin vanish.
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        for barbel in UPPER:
            add_barbel(far, barbel, side, stations=(0, 2), wide=1.3, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

PATTERN_AT = [0.48, 0.70, 1.40, 2.10, 2.60, 2.76]  # stations of the edges below
# The edges between the stripes, as shares of the body's height below the back: a dark brown back, ochre, the broad dark
# band along the middle, ochre, a narrow dark stripe, the orange belly.
EDGES = {
    "back": [0.235, 0.250, 0.270, 0.280, 0.290, 0.290],
    "band_top": [0.37, 0.385, 0.41, 0.42, 0.43, 0.43],
    "band_bottom": [0.58, 0.61, 0.65, 0.64, 0.63, 0.62],
    "stripe_top": [0.72, 0.74, 0.775, 0.77, 0.76, 0.76],
    "stripe_bottom": [0.80, 0.825, 0.85, 0.83, 0.80, 0.80],
}
BACK, DARK, EDGE = (124, 92, 56), (108, 72, 47), (72, 46, 31)
OCHRE, BELLY, CREAM = (228, 168, 84), (232, 146, 72), (232, 172, 104)
FLESH = (212, 158, 84)      # the thin skin of the keels and the fins


def cells(u, v, size, seed, chance, radius):
    """Distance from the edge of irregular spots, one per cell at most: positive inside, in units of `size`."""
    best = np.full(np.shape(u), -9.0)
    iu, iv = np.floor(u / size), np.floor(v / size)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            cu, cv = iu + a, iv + b
            r = [paintkit.cell_random(cu, cv, seed + n) for n in range(5)]
            du = u / size - (cu + 0.2 + 0.6 * r[0])
            dv = v / size - (cv + 0.2 + 0.6 * r[1])
            here = radius * (0.65 + 0.7 * r[2]) - np.hypot(du * (0.75 + 0.3 * r[3]), dv)
            best = np.where((r[4] < chance) & (here > best), here, best)
    return best


def stripes(d, y, t):
    """Ground colour of the trunk. The stripes follow the height, not the points of the rings, so that they run on
    unbroken from bone to bone; their edges are slightly ragged, as if put together from spots."""
    share = (top(d) - y) / (top(d) - bot(d))
    ragged = 0.030 * (noise(d * 26, share * 3, 1) - 0.5) + 0.034 * (noise(d * 62, share * 9, 2) - 0.5)
    s = share + ragged
    edge = {name: np.interp(d, PATTERN_AT, values) for name, values in EDGES.items()}
    soft = 0.018

    colour = np.broadcast_to(np.array(BACK, float), (*np.shape(d), 3)).copy()
    # The back is marbled, with a row of dark spots that closes into a line along its lower edge.
    colour = mix(colour, DARK, 0.70 * step(0.50, 0.62, noise(d * 16, t * 9, 32) * 0.5 + noise(d * 42, t * 22, 33) * 0.5))
    line = 1 - np.abs(s - edge["back"] + 0.035) / 0.040
    colour = mix(colour, EDGE, 0.72 * step(0.0, 0.5, line) * np.interp(d, [1.9, 2.5], [1.0, 0.55]))

    ochre = mix(np.broadcast_to(np.array(OCHRE, float), colour.shape), (200, 146, 74), step(0.45, 0.75, noise(d * 14, share * 12, 3)))
    # towards the tail the lower ochre turns to a fleshy orange
    ochre = mix(ochre, (236, 146, 82), 0.55 * step(1.9, 2.6, d) * step(0.5, 0.6, share))
    # below the band the flank turns away from the light
    ochre = ochre * (1 + 0.10 * step(0.5, 0.6, share))[..., None]
    colour = mix(colour, ochre, step(edge["back"] - soft, edge["back"] + soft, s))

    inside = np.minimum(s - edge["band_top"], edge["band_bottom"] - s)
    band = mix(np.broadcast_to(np.array(DARK, float), colour.shape), EDGE, 0.75 * step(0.055, 0.015, inside))
    colour = mix(colour, band, step(-soft, soft, inside))

    belly = mix(np.broadcast_to(np.array(BELLY, float), colour.shape), CREAM, step(0.90, 1.0, share))
    centre = (edge["stripe_top"] + edge["stripe_bottom"]) / 2
    colour = mix(colour, belly, step(centre - soft, centre + soft, s))
    within_stripe = np.minimum(s - edge["stripe_top"], edge["stripe_bottom"] - s)
    # it breaks up into spots before the anal fin
    whole = np.interp(d, [1.7, 2.2, 2.7], [1.0, 0.62, 0.50]) * step(0.18, 0.40, noise(d * 34, 7, 39) + np.interp(d, [1.5, 2.1], [0.4, 0.0]))
    colour = mix(colour, (78, 50, 32), 0.88 * whole * step(-soft, soft, within_stripe))
    # fine dark dots over the belly
    dots = cells(d, t * 0.52, 0.050, 60, 0.45, 0.20)
    return mix(colour, (112, 68, 40), 0.60 * step(-0.02, 0.08, dots) * step(0.87, 0.90, share) * step(1.0, 0.95, t))


def crest(d, y):
    """How far a place lies on the keels of the tail rather than on its flesh, 0 to 1."""
    share = (top(d) - y) / (top(d) - bot(d))
    edge = np.interp(d, [1.95, 2.30, 2.76], [0.0, 0.10, 0.14])
    return np.maximum(step(edge + 0.02, edge - 0.03, share) * step(2.30, 2.60, d), step(1 - edge - 0.02, 1 - edge + 0.03, share) * step(2.15, 2.40, d))


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin. The painters of both use it, so no edge shows."""
    share = (y - AXIS) / 0.137
    colour = ramp(np.abs(share), [0.0, 0.6, 1.0], [(206, 142, 78), (212, 150, 82), (218, 166, 92)])
    colour = colour * (1 + 0.08 * (noise(d * 20, y * 24, 11) - 0.5))[..., None]
    # the dark crescent on the root of the rays
    bow = 2.778 + 0.028 * (1 - np.clip(share, -1, 1) ** 2) + 0.008 * (noise(d * 30, y * 40, 12) - 0.5)
    return mix(colour, (76, 46, 28), 0.85 * step(0.024, 0.010, np.abs(d - bow)) * step(1.0, 0.78, np.abs(share)))


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = stripes(d, y, t)
    colour *= (1 + 0.08 * (noise(d * 5, t * 4, 3) - 0.5) + 0.06 * (noise(d * 40, t * 18, 4) - 0.5))[..., None]
    # The lighting shades each flat face: painted form only rounds the edges between them a little.
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.95, 0.98, 1.0, 1.04, 1.05, 1.04, 1.0])[..., None]

    keel = mix(np.array(FLESH) * (1 + 0.07 * (noise(d * 26, y * 20, 7) - 0.5))[..., None], DARK, 0.55 * step(0.58, 0.70, noise(d * 40, y * 40, 8)) * (y > AXIS))
    colour = mix(colour, keel, 0.75 * crest(d, y))
    # the stripes end shortly before the fin, in the crescent
    colour = mix(colour, tail_root(d, y), step(2.62, 2.76, d + 0.07 * (noise(d * 20, y * 30, 9) - 0.5)))

    # On the keels the light changes from ring to ring more than on the flesh, and the narrow face above the flank catches
    # it where the ochre begins; both are evened out here.
    ridge = np.interp(ring, [FIRST_TAIL, FIRST_END - 0.02, FIRST_END + 0.02, FIRST_CAUDAL], [1.0, 0.95, 1.06, 1.04])
    keel = np.interp(ring, [FIRST_TAIL, FIRST_END - 0.02, FIRST_END + 0.02, FIRST_CAUDAL], [1.0, 1.03, 0.94, 0.95])
    colour *= np.where(k < 1, ridge, np.where(k > 5, keel, 1.0))[..., None]
    colour *= (1 - 0.20 * (k > 1) * (k < 2) * step(130, 200, colour[..., 0]))[..., None]

    # root of the pectoral fin, and the shadow under the edge of the gill cover
    colour = mix(colour, (222, 148, 84), 0.60 * step(1.0, 0.3, np.hypot((d - 0.555) / 0.055, (y - 0.074) / 0.034)))
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.22, 0.02, behind) * step(1.3, 2.1, k) * step(5.4, 4.6, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def paint_head(x, y, d, k, ring, t):
    """Brown above, rusty on cheek and gill cover, orange below, sprinkled with dark spots; a dark streak runs from the
    snout through the eye to the gill cover, where the band of the flank takes over."""
    crown = np.interp(d, [0.0, 0.030, 0.115, 0.30, 0.47], [0.200, 0.222, 0.268, 0.306, 0.326])
    pale = np.interp(d, [0.0, 0.115, 0.28, 0.48], [0.120, 0.104, 0.084, 0.080]) + 0.024 * (noise(d * 20, y * 16, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the throat begins, 1 on the crown
    head = ramp(share, [-0.35, 0.0, 0.20, 0.42, 0.62, 0.82, 1.0],
                [(236, 166, 96), (232, 154, 84), (216, 140, 76), (190, 124, 70), (162, 114, 66), (140, 102, 60), (126, 92, 55)])
    head *= (1 + 0.12 * (noise(d * 14, y * 16, 22) - 0.5) + 0.06 * (noise(d * 40, y * 40, 23) - 0.5))[..., None]
    # the ochre stripe of the flank begins on the upper end of the gill cover
    head = mix(head, OCHRE, 0.60 * step(0.40, 0.47, d) * step(0.024, 0.010, np.abs(y - 0.248)))
    streak, _ = paintkit.polyline_distance(d, y, [(0.030, 0.176), (0.130, 0.205), (0.205, 0.214), (0.330, 0.186), (0.500, 0.190)])
    wide = np.interp(d, [0.03, 0.20, 0.34, 0.50], [0.014, 0.018, 0.026, 0.038]) + 0.014 * (noise(d * 30, y * 30, 24) - 0.5)
    head = mix(head, (84, 56, 38), 0.66 * step(wide + 0.010, wide - 0.006, streak) * (k > 1))
    # spots, denser on the crown
    p, q = (v + 0.030 * (noise(d * 38, t * 17, seed) - 0.5) for v, seed in ((d, 81), (t * 0.46, 82)))
    spots = np.maximum(cells(p, q, 0.040, 83, 0.72, 0.28), cells(p, q, 0.024, 90, 0.40, 0.26))
    head = mix(head, EDGE, 0.72 * step(-0.02, 0.10, spots) * step(-0.05, 0.25, share) * step(0.05, 0.09, d))
    # fleshy lips, a dark slit above the lower jaw
    slit = np.interp(d, [0.05, 0.12], [0.126, 0.117])
    head = mix(head, (220, 146, 96), 0.55 * step(0.017, 0.006, np.abs(y - slit - 0.009)) * (d < 0.13) * (k > 2.8))
    head = mix(head, (86, 50, 34), 0.60 * step(0.007, 0.001, np.abs(y - slit)) * (d < 0.13) * (k > 3))
    # Relief: the cheek muscle and the groove behind it.
    groove, _ = paintkit.polyline_distance(d, y, [(0.318, 0.250), (0.338, 0.190), (0.322, 0.120), (0.276, 0.078)])
    head *= (1 - 0.18 * step(0.016, 0.004, groove))[..., None]
    # rear membrane of the gill cover: paler, with a crease in front of it
    rim, side = GILL_RING - ring, step(1.4, 2.2, k) * step(5.6, 4.8, k)
    head = mix(head, (206, 132, 76), 0.45 * side * step(0.16, 0.05, rim))
    head *= (1 - 0.16 * side * step(0.07, 0.02, np.abs(rim - 0.22)))[..., None]
    # the eye sits in a dark ring; before it the nostril, whose front one is a little tube
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (84, 58, 38), 0.60 * step(1.60, 1.15, socket) * (k > 1))
    for at_d, at_y, size in ((0.112, 0.216, 0.011), (0.142, 0.226, 0.009)):
        head = mix(head, (46, 32, 24), 0.80 * (np.hypot(d - at_d, y - at_y) < size) * (k > 1) * (k < 3))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(210, 134, 88), (216, 146, 88), (226, 160, 96), (230, 166, 100)])
    colour = mix(colour, (224, 156, 92), step(0.112, 0.148, d + LENGTH / 2))   # behind the lips it is the throat
    return colour * (1 + 0.05 * (noise(d * 40, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Small and dark: a large black pupil in a thin ring of gold, dusky above, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.6, 0.9], [(208, 168, 86), (188, 148, 76), (134, 106, 60), (96, 78, 48)])
    colour = np.where((radius < 0.64)[..., None], (16, 14, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (62, 52, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.13)[..., None], (232, 232, 220), colour)
    return colour, radius <= 1.12


def paint_barbel(attrs):
    """Reddish brown and paler towards the tip; those of the chin pale throughout."""
    s, w, kind = attrs[..., 0], attrs[..., 1], np.rint(attrs[..., 2])
    upper = ramp(s, [0.0, 0.2, 0.6, 1.0], [(178, 112, 72), (142, 88, 60), (150, 96, 66), (176, 118, 80)])
    chin = ramp(s, [0.0, 0.4, 1.0], [(208, 138, 88), (190, 122, 78), (196, 134, 88)])
    return np.where((kind < 3)[..., None], upper, chin)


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


def membrane(m, colours, seed, rays, strength=0.45, thickness=0.0034, rows=0, dots=0.0, first=0.3):
    """Ochre skin between darker rays, on which `rows` rows of small dark dots stand."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], colours)
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    colour = mix(colour, rays, strength * (m.ray < thickness) * step(0.0, 0.10, m.along))
    if rows:
        number = np.rint(m.position * (m.count - 1))
        # rows slightly out of step from ray to ray, as in life
        at = (m.along - first) / (0.94 - first) * rows + 0.45 * (paintkit.cell_random(number, 0 * number, seed) - 0.5)
        spot = (np.abs(at - np.floor(at) - 0.5) < 0.21) & (m.along > first - 0.02) & (m.along < 0.95) & (m.ray < thickness * 1.9)
        chance = paintkit.cell_random(number, np.floor(at), seed + 1)
        colour = mix(colour, (72, 46, 28), dots * spot * np.where(chance < 0.14, 0.15, 0.55 + 0.45 * chance))
    return colour


def paint_dorsal(m, p, q, fin):
    return membrane(m, [(196, 144, 78), (230, 178, 98), (238, 190, 110), (228, 178, 102)], 41, (164, 114, 62), rows=4, dots=0.85, first=0.14), rounded(m, 0.05)


def paint_anal(m, p, q, fin):
    return membrane(m, [(222, 150, 80), (228, 164, 90), (234, 176, 100), (226, 168, 96)], 51, (182, 118, 62), 0.40), rounded(m, 0.05)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, [(206, 148, 80), (228, 174, 94), (236, 186, 104), (224, 172, 96)], 71, (166, 114, 60), rows=6, dots=0.88, first=0.20)
    # the skin of the tail runs out over the root of the fin
    return mix(colour, tail_root(p, q), step(0.075, 0.03, p - 2.790)), rounded(m, 0.035)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(218, 142, 78), (222, 152, 84), (228, 168, 96), (220, 162, 94)], 81, (160, 100, 54), 0.48, rows=4, dots=0.50, first=0.25)
    return mix(colour, (178, 110, 60), 0.55 * step(0.12, 0.04, m.position)), rounded(m, 0.06)


def paint_pelvic(m, p, q, fin):
    return membrane(m, [(222, 146, 80), (226, 158, 88), (230, 170, 98), (222, 164, 94)], 91, (176, 112, 60), 0.42), rounded(m, 0.06)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 84, 72)), ("gills", (96, 60, 38)), ("lip", (212, 138, 90))):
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

BODY_PIVOT = 0.54


def eel_wave(clip, head, tail, wavelength=2.75, cycles=1.0):
    """A wave that runs down the whole body. Every point swings sideways, by `head` at the snout and by `tail` at
    the tip of the tail, later the further back it lies; each bone is the chord of that curve between its joints,
    so the bones follow one smooth line instead of angles guessed for each."""
    def swing(d):
        share = d / LENGTH
        reach = head + (tail - head) * share ** 1.4
        return reach * np.exp(-2j * np.pi * d / wavelength)
    ends = [0.0, *JOINTS, LENGTH]
    before = 0.0
    for bone, a, b in zip(("body", "mid", "rear", "tail", "tail_end", "caudal_fin"), ends, ends[1:]):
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
    animkit.yaw_wave(idle, [("tail_end", 0.8, 0), ("caudal_fin", 2.2, 60)])
    idle.hold("anal_fin", "rotation", (0, 0, 76))   # it lies on its side under the tail
    clips["idle"] = idle

    # Swimming like an eel, just above the ground: 1.7 beats a second, and even the head swings.
    swim = animkit.Clip(0.6, 18)
    eel_wave(swim, 0.052, 0.190)
    swim.hold("root", "position", (0, 0.065, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (24 + 3 * sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * (14 + 3 * sine(phase, 1, 90 * s)), 0))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 16 + 3 * sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: the same wave, wider and three times as fast, all fins laid against the body.
    dart = animkit.Clip(0.1667, 12)
    eel_wave(dart, 0.066, 0.235)
    dart.hold("root", "position", (0, 0.065, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.020 + 0.42 * max(0.0, -curl(phase, 25)), 0))
    for bone, degrees, lag in (("body", 9, 0), ("mid", -10, 0), ("rear", -13, 15), ("tail", -14, 30), ("tail_end", -14, 45), ("caudal_fin", -12, 60)):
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
