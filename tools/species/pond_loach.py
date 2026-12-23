"""Pond loach or oriental weatherfish (Misgurnus anguillicaudatus): model, texture and animations.

    python tools/species/pond_loach.py            writes the three asset files
    python tools/species/pond_loach.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. It
lies on its belly most of the time, so the belly is at 0.02 and everything rests just above the ground.
Outline and places of the fins are the mean of several photographs taken from the side.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pond_loach"
WIDTH, HEIGHT = 512, 128
DENSITY = 180       # texels per unit: a texel is a third of a millimetre of fish
EYE_DENSITY = 270
LENGTH = 2.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. A tube as high in front as
# behind. The tail is flattened from the sides, and its height is that of the flesh with the crests on it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.34, 0.292, 0.023, 0.109),
    (0.52, 0.303, 0.020, 0.121),
    (0.80, 0.307, 0.020, 0.125),
    (1.18, 0.303, 0.021, 0.119),
    (1.42, 0.293, 0.030, 0.108),
    (1.62, 0.284, 0.044, 0.088),
    (1.84, 0.281, 0.052, 0.061),
    (2.04, 0.286, 0.049, 0.030),
])
JOINTS = (0.72, 1.18, 1.62, 2.04)   # body | mid | rear | tail | caudal fin
AXIS = 0.168                        # height of the middle of the tail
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
    [(0.018, 0.000, 0.153), (0.019, 0.027, 0.148), (0.022, 0.049, 0.131), (0.027, 0.058, 0.106), (0.030, 0.050, 0.084),
     (0.038, 0.022, 0.082), (0.034, 0.000, 0.082)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(0.090, 0.000, 0.205), (0.090, 0.038, 0.198), (0.090, 0.066, 0.172), (0.090, 0.076, 0.122), (0.094, 0.064, 0.076),
     (0.096, 0.040, 0.051), (0.096, 0.000, 0.045)],
    [(0.215, 0.000, 0.258), (0.215, 0.048, 0.250), (0.215, 0.083, 0.221), (0.215, 0.100, 0.150), (0.210, 0.090, 0.080),
     (0.200, 0.055, 0.037), (0.195, 0.000, 0.029)],
    # rear edge of the gill cover, swept forward to the throat
    [(0.322, 0.000, 0.288), (0.326, 0.054, 0.277), (0.338, 0.097, 0.238), (0.350, 0.117, 0.156), (0.336, 0.106, 0.080),
     (0.300, 0.065, 0.033), (0.270, 0.000, 0.024)],
]
STEP = (0.0, 0.0, 0.006, 0.011, 0.010, 0.004, 0.0)  # how far the gill cover stands out from the shoulder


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
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.030, 0.050, 0.075, 0.085, 0.075, 0.050, 0.030)
    return [
        *head,
        shoulder,
        section([0.50, 0.50, 0.51, 0.52, 0.51, 0.49, 0.48], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.95, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(1.44, BODY_SHAPE),
        section(JOINTS[2], between),
        section(1.84, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_MID, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 6, 8, 10, 12
EYE = dict(d=0.148, y=0.191, radius=0.024)
EYE_RIM = 1.12
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "dorsal": (408, 72), "anal": (462, 72), "pectoral": (2, 92), "pelvic": (56, 92),
          "jaw": (96, 94), "barbel": (128, 94), "eye": (186, 96), "mouth": (206, 96), "gills": (216, 96), "lip": (226, 96)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, ANAL_START = 1.225, 1.640


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: nine rays on a short base behind the middle of the body, the outline round.
    bases = np.linspace(DORSAL_START, 1.425, 9)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(1.262, 0.420), (1.292, 0.458), (1.335, 0.476), (1.385, 0.470), (1.432, 0.442), (1.466, 0.400), (1.478, 0.355), (1.470, 0.318)], 9))]
    # Anal: smaller, laid back.
    bases = np.linspace(ANAL_START, 1.760, 7)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(1.700, -0.020), (1.735, -0.044), (1.775, -0.046), (1.815, -0.026), (1.838, 0.006), (1.838, 0.030)], 7))]
    # Tail fin: a rounded fan that takes up the line of the crests.
    contour = [(2.170, 0.322), (2.235, 0.334), (2.300, 0.318), (2.352, 0.280), (2.388, 0.226), (2.400, 0.166),
               (2.388, 0.106), (2.352, 0.054), (2.300, 0.018), (2.235, 0.004), (2.170, 0.014)]
    heights = np.linspace(0.284, 0.051, 15)
    caudal = [((2.045 + 0.030 * (1 - abs(s)), h), tuple(t)) for s, h, t in zip(np.linspace(-1, 1, 15), heights, along_contour(contour, 15))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.165, 0.060), (0.198, 0.050), (0.212, 0.022), (0.205, -0.014), (0.180, -0.048), (0.142, -0.072), (0.100, -0.078)], 9)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.024, -0.024, 9), pectoral_tips)]
    pelvic_tips = along_contour([(0.098, 0.034), (0.122, 0.026), (0.130, 0.004), (0.122, -0.022), (0.100, -0.040), (0.070, -0.044)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.015, -0.015, 6), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], embed=0.025, pad=0.006),
        "anal": Fin(anal, [0, 3, 6], embed=0.025, pad=0.006),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], embed=0.045, pad=0.006),
        "pectoral": Fin(pectoral, [0, 3, 6, 8], embed=0.030, pad=0.006),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.025, pad=0.006),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are spread to the
# sides and nearly level, as on a fish that rests on the ground.
PECTORAL_ORIGIN = np.array([0.084, 0.056, z(0.385)])
PECTORAL_ALONG = unit([0.76, -0.12, 0.64])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 0.22, -0.72]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.046, 0.034, z(1.285)])
PELVIC_ALONG = unit([0.60, -0.09, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.78, 0.20, -0.58]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.040, 0.044, 0.083, 0.060), (0.120, 0.074, 0.078, 0.035)]
JAW_PIVOT = (0, 0.070, z(0.100))
GAPE = 24

# The ten barbels, those of the right side as points (d, x, y) from root to tip, and their width there: three
# around the upper lip, the last at the corner of the mouth being the longest, and two short ones on the lower
# lip. They are wider than the real ones, or they would vanish.
BARBELS = {
    "snout": ([(0.026, 0.028, 0.128), (-0.044, 0.058, 0.158), (-0.112, 0.104, 0.172)], (0.018, 0.014, 0.008)),
    "lip": ([(0.036, 0.048, 0.098), (-0.012, 0.100, 0.092), (-0.046, 0.168, 0.066)], (0.019, 0.015, 0.008)),
    "corner": ([(0.074, 0.060, 0.080), (0.096, 0.118, 0.052), (0.160, 0.180, 0.016)], (0.020, 0.016, 0.009)),
    "chin_outer": ([(0.066, 0.044, 0.068), (0.084, 0.064, 0.036), (0.116, 0.088, 0.012)], (0.015, 0.012, 0.007)),
    "chin_inner": ([(0.054, 0.016, 0.066), (0.058, 0.024, 0.036), (0.078, 0.034, 0.012)], (0.014, 0.012, 0.007)),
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
    model.bone("root", None, (0, 0.16, 0))
    body = model.bone("body", "root", (0, 0.16, z(BODY_PIVOT)))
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
    model.bone("barbel_left", "body", (-0.040, 0.100, z(0.050)))
    model.bone("barbel_right", "body", (0.040, 0.100, z(0.050)))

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
            if 1 <= k <= 4:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]
    tip = {j: (ring[j], flat[j], j, girth[j]) for j in range(LIP + 1)}
    tip["n"] = np.array([0, 0.112, z(0.0)]), (flat[0] + flat[LIP]) / 2, 2.2, (girth[0] + girth[LIP]) / 2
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

    model.add_far(loft, corner, {"body": (0, FIRST_MID), "mid": (FIRST_MID, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.004)[:2] for a in angles], keep=("caudal",), without=("jaw",), tolerance=0.0090)
    # From afar one quad is enough for a barbel, a little wider; those of the chin vanish.
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        for barbel in UPPER:
            add_barbel(far, barbel, side, stations=(0, 2), wide=1.3, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.22, 0.34, 0.46, 0.57, 0.67, 0.78, 1.00],
                 [(112, 98, 62), (122, 107, 67), (141, 124, 78), (163, 143, 91), (186, 164, 108), (208, 186, 130), (225, 206, 156), (235, 220, 176), (240, 228, 190)])
DARK = (66, 56, 38)
FLESH = (206, 178, 112)      # the thin skin of the crests and the fins
SPOT = dict(d=2.040, y=0.242, long=0.021, high=0.025)  # the black spot that tells the species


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


def half_girth(d):
    stations = np.linspace(0.34, 2.04, 12)
    lengths = [np.sum(np.hypot(*np.diff(section(at, BODY_SHAPE)[:, :2], axis=0).T)) for at in stations]
    return np.interp(d, stations, lengths)


def black_spot(colour, d, y):
    """Used by the painters of the tail and of its fin, which share the spot."""
    off = np.hypot((d - SPOT["d"]) / SPOT["long"], (y - SPOT["y"]) / SPOT["high"]) + 0.35 * (noise(d * 75, y * 75, 12) - 0.5)
    return mix(colour, (26, 22, 18), 0.95 * step(1.12, 0.86, off))


def marbling(colour, d, t, strength=1.0):
    """Irregular dark marks: a fine speckle fused into clouds on the back, a row of ragged blotches along the
    flank, single specks dying out below. The places are bent by noise first, so that no mark is round."""
    v = t * half_girth(d)
    p = d + 0.026 * (noise(d * 34, v * 34, 31) - 0.5) + 0.016 * (noise(d * 80, v * 80, 34) - 0.5)
    q = v + 0.026 * (noise(d * 34, v * 34, 35) - 0.5) + 0.016 * (noise(d * 80, v * 80, 36) - 0.5)
    clouds = noise(d * 9, v * 13, 32) * 0.6 + noise(p * 26, q * 32, 33) * 0.4
    colour = mix(colour, DARK, strength * 0.42 * step(0.48, 0.64, clouds) * step(0.46, 0.22, t))
    # the denser the higher on the flank
    speckle = noise(p * 66, q * 74, 37) - np.interp(t, [0.0, 0.30, 0.50, 0.68, 0.76], [0.53, 0.54, 0.60, 0.75, 1.0])
    colour = mix(colour, DARK, strength * 0.44 * step(-0.01, 0.08, speckle))
    row = 0.375 + 0.02 * (noise(d * 4, 2, 38) - 0.5)
    blotches = cells(p, (t - row) * half_girth(d) + 0.034, 0.068, 40, 0.88, 0.36)
    return mix(colour, DARK, strength * 0.50 * step(-0.05, 0.10, blotches) * step(0.090, 0.060, np.abs(t - row)) * step(0.36, 0.44, d))


def crest(d, y):
    """How far a place lies on the crests of the tail rather than on its flesh, 0 to 1."""
    share = (top(d) - y) / (top(d) - bot(d))
    edge = np.interp(d, [1.45, 1.70, 2.04], [0.0, 0.10, 0.15])
    # The front end of the upper crest still looks upwards and is bright enough by its light alone.
    return np.maximum(step(edge + 0.02, edge - 0.03, share) * step(1.72, 1.92, d), step(1 - edge - 0.02, 1 - edge + 0.03, share) * step(1.60, 1.80, d))


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin. The painters of both use it, so no edge shows."""
    share = (top(np.minimum(d, 2.04)) - y) / 0.237
    colour = ramp(share, [0.0, 0.14, 0.30, 0.55, 0.80, 1.0], [(176, 150, 92), (158, 136, 86), (152, 131, 84), (172, 149, 98), (200, 176, 118), (212, 188, 126)])
    return colour * (1 + 0.08 * (noise(d * 20, y * 24, 11) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2

    # Ground: naked, slimy skin in soft gradients, olive brown above, cream below, the edge between them uneven.
    wave = 0.06 * (noise(d * 6, t * 4, 1) - 0.5) + 0.03 * (noise(d * 18, t * 9, 2) - 0.5)
    place = t * np.interp(d, [1.3, 1.9], [1.0, 0.92]) + wave * step(0.1, 0.4, t)
    colour = ramp(np.clip(place, 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 5, t * 4, 3)
    colour = mix(colour, (138, 126, 66), 0.30 * step(0.4, 0.8, cloud) * step(0.6, 0.3, t))
    colour *= (1 + 0.08 * (cloud - 0.5) + 0.05 * (noise(d * 40, t * 18, 4) - 0.5))[..., None]
    # The lighting shades each flat face: painted form only rounds the edges between them a little.
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.95, 0.98, 1.0, 1.04, 1.05, 1.04, 1.0])[..., None]
    # wet sheen high on the flank
    colour = mix(colour, (222, 208, 160), 0.20 * step(0.045, 0.0, np.abs(t - 0.30 - 0.02 * (noise(d * 5, 5, 5) - 0.5))) * step(0.35, 0.6, noise(d * 7, 3, 6)) * step(1.7, 1.4, d))
    colour = marbling(colour, d, t)
    # a warm flush along the lower flank of the tail, where the muscles shine through
    colour = mix(colour, (196, 142, 92), 0.18 * step(1.2, 1.7, d) * step(0.3, 0.5, t) * step(0.85, 0.65, t))

    colour = mix(colour, np.array(FLESH) * (1 + 0.07 * (noise(d * 26, y * 20, 7) - 0.5))[..., None], 0.66 * crest(d, y))
    # On the crests the light changes from ring to ring more than on the flesh; evened out here.
    ridge = np.interp(ring, [FIRST_TAIL - 1, FIRST_TAIL, FIRST_TAIL + 0.98, FIRST_TAIL + 1.02, FIRST_CAUDAL], [1.0, 0.92, 0.84, 1.10, 1.06])
    keel = np.interp(ring, [FIRST_TAIL - 1, FIRST_TAIL, FIRST_TAIL + 0.98, FIRST_TAIL + 1.02, FIRST_CAUDAL], [1.0, 1.0, 1.02, 0.94, 0.97])
    colour *= np.where(k < 1, ridge, np.where(k > 5, keel, 1.0))[..., None]
    colour = mix(colour, tail_root(d, y), step(1.93, 2.05, d + 0.05 * (noise(d * 20, t * 9, 8) - 0.5)))
    # the end of the flesh shows as a faint dark arc before the rays
    colour = mix(colour, (118, 92, 54), 0.24 * step(0.012, 0.003, np.abs(d - 2.052 - 0.030 * step(0.12, 0.0, np.abs(y - AXIS)))) * step(0.095, 0.080, np.abs(y - AXIS)))
    colour = black_spot(colour, d, y)

    # root of the pectoral fin, and the shadow under the edge of the gill cover
    colour = mix(colour, (216, 172, 122), 0.50 * step(1.0, 0.3, np.hypot((d - 0.395) / 0.045, (y - 0.062) / 0.028)))
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.22, 0.02, behind) * step(1.3, 2.1, k) * step(5.4, 4.6, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def paint_head(x, y, d, k, ring, t):
    """Olive brown above, golden on cheek and gill cover, cream below, with small dark spots and a streak from
    the snout to the eye."""
    crown = np.interp(d, [0.0, 0.022, 0.09, 0.215, 0.32, 0.36], [0.134, 0.153, 0.205, 0.258, 0.288, 0.293])
    pale = np.interp(d, [0.0, 0.08, 0.2, 0.35], [0.080, 0.076, 0.070, 0.074]) + 0.02 * (noise(d * 24, y * 20, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the pale throat begins, 1 on the crown
    head = ramp(share, [-0.35, 0.0, 0.20, 0.42, 0.62, 0.82, 1.0],
                [(240, 226, 188), (230, 210, 162), (210, 184, 124), (182, 156, 96), (150, 130, 80), (126, 110, 70), (114, 100, 64)])
    cloud = noise(d * 16, y * 18, 22)
    head *= (1 + 0.10 * (cloud - 0.5) + 0.05 * (noise(d * 46, y * 46, 23) - 0.5))[..., None]
    # gold on the gill cover
    gold = step(1.0, 0.2, np.hypot((d - 0.265) / 0.075, (y - 0.130) / 0.060))
    head = mix(head, (222, 186, 92), 0.42 * gold)
    # dark marks like those of the back, finer
    v = t * 0.42
    marks = noise(d * 50 + 0.8 * noise(d * 70, v * 70, 24), v * 56, 80)
    head = mix(head, DARK, 0.48 * step(0.60, 0.72, marks) * step(0.12, 0.40, share) * step(0.05, 0.11, d))
    head = mix(head, DARK, 0.34 * step(0.50, 0.64, noise(d * 26, v * 30, 25)) * step(0.52, 0.72, share))
    # a dusky streak from the snout to the eye
    streak, _ = paintkit.segment_distance(d, y, (0.030, 0.122), (0.130, 0.178))
    head = mix(head, (84, 70, 46), 0.45 * step(0.017, 0.005, streak) * (k > 1))
    # fleshy pale lips, a dark slit above the lower jaw
    lip = step(0.012, 0.004, np.abs(y - np.interp(d, [0.04, 0.09], [0.090, 0.082]))) * (d < 0.10) * (k > 2.8)
    head = mix(head, (224, 178, 130), 0.55 * lip)
    head = mix(head, (92, 66, 44), 0.60 * step(0.006, 0.001, np.abs(y - np.interp(d, [0.04, 0.09], [0.0835, 0.0755]))) * (d < 0.10) * (k > 3))
    # Relief: the cheek muscle and the groove behind it.
    groove, _ = paintkit.polyline_distance(d, y, [(0.225, 0.215), (0.238, 0.165), (0.226, 0.110), (0.196, 0.070)])
    head *= (1 - 0.08 * step(0.014, 0.003, groove))[..., None]
    # rear membrane of the gill cover: paler, with a crease in front of it
    rim, side = GILL_RING - ring, step(1.4, 2.2, k) * step(5.6, 4.8, k)
    head = mix(head, (226, 200, 142), 0.48 * side * step(0.16, 0.05, rim))
    head *= (1 - 0.12 * side * step(0.07, 0.02, np.abs(rim - 0.25)))[..., None]
    # the eye sits in a dark ring; before it the nostril, whose front one is a little tube
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (92, 78, 50), 0.60 * step(1.55, 1.15, socket) * (k > 1))
    for at_d, at_y, size in ((0.080, 0.166, 0.010), (0.100, 0.176, 0.008)):
        head = mix(head, (54, 42, 30), 0.80 * (np.hypot(d - at_d, y - at_y) < size) * (k > 1) * (k < 3))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(214, 166, 122), (222, 190, 144), (234, 216, 174), (240, 226, 188)])
    colour = mix(colour, (232, 214, 170), step(0.085, 0.112, d + LENGTH / 2))   # behind the lips it is the throat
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
    """Dusky brown and paler towards the tip; those of the chin pale throughout."""
    s, w, kind = attrs[..., 0], attrs[..., 1], np.rint(attrs[..., 2])
    upper = ramp(s, [0.0, 0.2, 0.6, 1.0], [(150, 116, 74), (116, 90, 60), (124, 98, 66), (152, 124, 86)])
    chin = ramp(s, [0.0, 0.4, 1.0], [(206, 168, 122), (178, 142, 100), (186, 152, 110)])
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
    """Pale yellowish skin between darker rays, on which `rows` rows of small dark dots stand."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], colours)
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    colour = mix(colour, rays, strength * (m.ray < thickness) * step(0.0, 0.10, m.along))
    if rows:
        number = np.rint(m.position * (m.count - 1))
        # rows slightly out of step from ray to ray, as in life
        at = (m.along - first) / (0.94 - first) * rows + 0.45 * (paintkit.cell_random(number, 0 * number, seed) - 0.5)
        spot = (np.abs(at - np.floor(at) - 0.5) < 0.21) & (m.along > first - 0.02) & (m.along < 0.95) & (m.ray < thickness * 1.9)
        chance = paintkit.cell_random(number, np.floor(at), seed + 1)
        colour = mix(colour, (78, 62, 38), dots * spot * np.where(chance < 0.14, 0.15, 0.55 + 0.45 * chance))
    return colour


def paint_dorsal(m, p, q, fin):
    return membrane(m, [(196, 170, 108), (232, 208, 144), (240, 218, 156), (230, 208, 148)], 41, (168, 138, 84), rows=3, dots=0.78, first=0.16), rounded(m, 0.05)


def paint_anal(m, p, q, fin):
    return membrane(m, [(222, 196, 136), (228, 204, 146), (232, 210, 154), (226, 204, 148)], 51, (184, 150, 94), 0.40), rounded(m, 0.05)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, [(200, 172, 110), (228, 202, 136), (238, 214, 150), (228, 204, 142)], 71, (168, 136, 82), rows=4, dots=0.80, first=0.22)
    # the skin of the tail runs out over the root of the fin
    colour = mix(colour, tail_root(p, q), step(0.075, 0.01, p - 2.055))
    return black_spot(colour, p, q), rounded(m, 0.035)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(214, 178, 122), (216, 186, 128), (222, 196, 138), (216, 192, 138)], 81, (160, 126, 76), 0.48)
    return mix(colour, (176, 140, 88), 0.55 * step(0.12, 0.04, m.position)), rounded(m, 0.06)


def paint_pelvic(m, p, q, fin):
    return membrane(m, [(224, 194, 138), (226, 200, 144), (230, 208, 152), (224, 202, 148)], 91, (182, 146, 92), 0.42), rounded(m, 0.06)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 92, 78)), ("gills", (106, 84, 54)), ("lip", (222, 180, 132))):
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

BODY_PIVOT = 0.40


def eel_wave(clip, head, tail, wavelength=2.25, cycles=1.0):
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

    # Swimming like an eel, just above the ground: 1.7 beats a second, and even the head swings.
    swim = animkit.Clip(0.6, 18)
    eel_wave(swim, 0.040, 0.145)
    swim.hold("root", "position", (0, 0.05, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (24 + 3 * sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * (14 + 3 * sine(phase, 1, 90 * s)), 0))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 16 + 3 * sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: the same wave, wider and three times as fast, all fins laid against the body.
    dart = animkit.Clip(0.1667, 12)
    eel_wave(dart, 0.052, 0.180)
    dart.hold("root", "position", (0, 0.05, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.016 + 0.21 * max(0.0, -curl(phase, 25)), 0))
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
