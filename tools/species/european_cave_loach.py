"""European cave loach, the cave form of the stone loach (Barbatula barbatula) from the springs of the Danube and the
Aach: model, texture and animations.

    python tools/species/european_cave_loach.py            writes the three asset files
    python tools/species/european_cave_loach.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. It lies on its belly
most of the time, so belly and paired fins are just above the ground. The outline is measured on a photograph of a
living fish from the side, the width estimated from one in its cave seen from above.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_cave_loach"
WIDTH, HEIGHT = 256, 128
DENSITY = 190       # texels per unit: a texel is a third of a millimetre of fish
EYE_DENSITY = 380
LENGTH = 1.28


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Highest well before the dorsal
# fin, then an even, slender tail that is flattened from the sides.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.272, 0.175, 0.012, 0.084),
    (0.360, 0.186, 0.010, 0.088),
    (0.480, 0.187, 0.010, 0.087),
    (0.600, 0.181, 0.011, 0.081),
    (0.720, 0.160, 0.014, 0.070),
    (0.840, 0.143, 0.018, 0.055),
    (0.960, 0.133, 0.023, 0.041),
    (1.090, 0.131, 0.026, 0.024),
])
JOINTS = (0.360, 0.600, 0.840, 1.090)   # body | mid | rear | tail | caudal fin
AXIS = 0.078                            # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The belly is flat, as the fish lies on it.
BODY_SHAPE = [(0.52, 0.062), (0.89, 0.285), (1.00, 0.620), (0.70, 0.955)]
TAIL_SHAPE = [(0.44, 0.080), (0.90, 0.310), (1.00, 0.640), (0.50, 0.925)]
POINTS = 6      # of a half ring
WIDEST = 2      # index of the point where the texture is anchored
LIP = 3         # index of the lip on the ring of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Long and sloping, wider than high, with a blunt
# snout that juts out over the small mouth.
HEAD = [
    [(0.020, 0.000, 0.114), (0.018, 0.025, 0.108), (0.014, 0.041, 0.086), (0.018, 0.036, 0.061), (0.022, 0.018, 0.060), (0.022, 0.000, 0.060)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(0.076, 0.000, 0.139), (0.076, 0.031, 0.132), (0.076, 0.054, 0.104), (0.076, 0.059, 0.054), (0.080, 0.035, 0.030), (0.080, 0.000, 0.027)],
    [(0.165, 0.000, 0.163), (0.165, 0.040, 0.154), (0.165, 0.070, 0.119), (0.162, 0.078, 0.063), (0.156, 0.050, 0.018), (0.152, 0.000, 0.015)],
    # rear edge of the gill cover, swept forward to the throat
    [(0.262, 0.000, 0.175), (0.264, 0.046, 0.165), (0.276, 0.081, 0.127), (0.276, 0.092, 0.072), (0.248, 0.056, 0.019), (0.230, 0.000, 0.012)],
]
STEP = (0.0, 0.0, 0.008, 0.009, 0.003, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d, shape):
    """Half ring of the trunk."""
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.001, 0)], axis=1)
    between = (np.array(BODY_SHAPE) + np.array(TAIL_SHAPE)) / 2
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.026, 0.040, 0.056, 0.056, 0.040, 0.026)
    return [*head, shoulder, section(JOINTS[0], BODY_SHAPE), section(JOINTS[1], BODY_SHAPE), section(JOINTS[2], between),
            section(JOINTS[3], TAIL_SHAPE), end]


MOUTH_RING, GILL_RING, FIRST_MID, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 5, 6, 7, 8
EYE = dict(d=0.134, y=0.127, radius=0.0118)
EYE_RIM = 1.12
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 60), "dorsal": (62, 60), "pectoral": (106, 60), "pelvic": (152, 60), "anal": (152, 78),
          "barbel": (186, 60), "jaw": (186, 82), "eye": (218, 60), "mouth": (234, 60), "gills": (242, 60), "nostril": (234, 68)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, ANAL_START = 0.622, 0.885


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: nine rays on a short base over the middle of the body, the corner round.
    bases = np.linspace(DORSAL_START, 0.768, 9)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(0.738, 0.246), (0.758, 0.259), (0.780, 0.262), (0.799, 0.250), (0.808, 0.228), (0.808, 0.202), (0.802, 0.172)], 9))]
    # Anal: short, laid back.
    bases = np.linspace(ANAL_START, 0.955, 6)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(0.950, -0.014), (0.972, -0.021), (0.995, -0.014), (1.008, 0.002), (1.010, 0.016)], 6))]
    # Tail fin: broad, cut straight with a very slight notch and rounded corners.
    contour = [(1.215, 0.149), (1.248, 0.156), (1.270, 0.150), (1.280, 0.134), (1.274, 0.106), (1.267, AXIS), (1.274, 0.050), (1.280, 0.024),
               (1.270, 0.008), (1.248, 0.002), (1.215, 0.008)]
    caudal = [((1.092 + 0.018 * (1 - abs(s)), h), tuple(t)) for s, h, t in zip(np.linspace(-1, 1, 15), np.linspace(0.129, 0.028, 15), along_contour(contour, 15))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.128, 0.050), (0.156, 0.046), (0.172, 0.028), (0.174, 0.004), (0.162, -0.022), (0.140, -0.042), (0.108, -0.052), (0.080, -0.050)], 10)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.020, -0.020, 10), pectoral_tips)]
    pelvic_tips = along_contour([(0.074, 0.028), (0.094, 0.022), (0.101, 0.004), (0.094, -0.018), (0.076, -0.030), (0.054, -0.032)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.012, -0.012, 7), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], embed=0.016, pad=0.005),
        "anal": Fin(anal, [0, 2, 5], embed=0.012, pad=0.005),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], embed=0.028, pad=0.005),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.022, pad=0.005),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.018, pad=0.005),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are spread to the sides and
# nearly level, propped on the ground by their outer edge.
PECTORAL_ORIGIN = np.array([0.066, 0.042, z(0.296)])
PECTORAL_ALONG = unit([0.72, -0.07, 0.66])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, -0.34, -0.72]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.040, 0.021, z(0.665)])
PELVIC_ALONG = unit([0.56, -0.09, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.78, -0.10, -0.58]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.026, 0.033, 0.061, 0.046), (0.084, 0.060, 0.054, 0.024)]
JAW_PIVOT = (0, 0.050, z(0.082))

# The six barbels, those of the right side as points (d, x, y) from root to tip, and their width there: two at the tip
# of the snout, one at the corner of the mouth. They are wider than the real ones, or they would vanish.
BARBELS = {
    "inner": ([(0.022, 0.014, 0.068), (-0.030, 0.026, 0.054), (-0.074, 0.044, 0.018)], (0.013, 0.010, 0.006)),
    "outer": ([(0.024, 0.033, 0.066), (-0.006, 0.068, 0.050), (-0.022, 0.104, 0.012)], (0.013, 0.010, 0.006)),
    "corner": ([(0.074, 0.051, 0.050), (0.080, 0.090, 0.036), (0.112, 0.128, 0.008)], (0.014, 0.011, 0.006)),
}
BARBEL_ROW = {name: 6 * i for i, name in enumerate(BARBELS)}  # height of each one's strip on the texture

NOSTRIL = dict(d=0.088, x=0.026, radius=0.0100, height=0.010)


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
    model.bone("barbel_left", "body", (-0.028, 0.062, z(0.036)))
    model.bone("barbel_right", "body", (0.028, 0.062, z(0.036)))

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
    tip["n"] = np.array([0, 0.083, z(0.0)]), (flat[0] + flat[LIP]) / 2, 1.8, (girth[0] + girth[LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, 2, "n"), (2, 3, "n")):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)
    body.add([ring[LIP], ring[LIP] * (-1, 1, 1), tip["n"][0]], [flat[LIP] + corner + (dx, dy) for dx, dy in ((1.5, -0.5), (3, -0.5), (2, -2.5))],
             outward=(0, -0.3, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_MID, mid), (FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.006 + 0.42 * wide
        sleeve = Loft([(ring - centre) * (1 - 0.25 * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a small shallow trough of its own, so that the mouth can open.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip, z(d)), (w, lip, z(d + 0.003)), (0.72 * w, chin + 0.12 * depth, z(d + 0.002)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + (4, 0) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    jaw.add([front[1], front[2], front[2] * (-1, 1, 1), front[1] * (-1, 1, 1)], [chin.flat[0][j] + chin_corner + (dx, 0) for j, dx in ((1, 1), (2, 1), (2, 3), (1, 3))],
            outward=(0, 0, -1), island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in (1, 2, 2, 1)], mirrored=True)

    for name, side in (("right", 1), ("left", -1)):
        for barbel in BARBELS:
            add_barbel(model.mesh(f"barbel_{name}"), barbel, side)

    # The front nostrils end in little tubes, three-sided and open above.
    share = (NOSTRIL["d"] - HEAD[1][0][0]) / (HEAD[2][0][0] - HEAD[1][0][0])
    a, b = ((1 - share) * np.array(HEAD[1][j]) + share * np.array(HEAD[2][j]) for j in (0, 1))
    foot = np.array([NOSTRIL["x"], np.interp(NOSTRIL["x"], [a[1], b[1]], [a[2], b[2]]) - 0.003, z(NOSTRIL["d"])])
    lean = np.array([0.003, NOSTRIL["height"], -0.004])
    corners = [foot + NOSTRIL["radius"] * np.array([np.sin(t), 0, -np.cos(t)]) for t in np.radians([0, 120, 240])]
    x, y = LAYOUT["nostril"]
    for side in (1, -1):
        for a, b in zip(corners, corners[1:] + corners[:1]):
            wall = [a, b, b * 0.36 + foot * 0.64 + lean, a * 0.36 + foot * 0.64 + lean]
            body.add([p * (side, 1, 1) for p in wall], [(x + 1, y + 5), (x + 4, y + 5), (x + 4, y + 1), (x + 1, y + 1)], inside=(foot + lean / 2) * (side, 1, 1), island="nostril")

    # Eyes: low domes on the side of the head, looking where that face looks.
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
    outer = [eye_point(EYE["radius"] * EYE_RIM * 1.36, a, -0.001) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.80, a, 0.0025) for a in angles]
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
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.003)[:2] for a in angles], keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    # From afar one quad is enough for a barbel, a little wider.
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        for barbel in BARBELS:
            add_barbel(far, barbel, side, stations=(0, 2), wide=1.3, mirrored=True)
    return model, parts


FAR_TOLERANCE = 0.0100

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Hardly any pigment: skin and fat are creamy peach, and where the muscle is thin over the vessels the blood shows.
BACK_TO_BELLY = ([0.00, 0.14, 0.28, 0.40, 0.50, 0.60, 0.72, 0.84, 1.00],
                 [(243, 200, 170), (248, 208, 178), (253, 209, 180), (252, 190, 160), (250, 170, 144), (254, 182, 156), (255, 192, 168), (255, 206, 184), (254, 222, 204)])
BLOOD = (206, 70, 60)
ROSE = (240, 138, 116)
CREAM = (254, 228, 202)
FIN = [(250, 214, 190), (250, 226, 206), (247, 232, 216), (242, 232, 220)]
RAY = (226, 180, 154)


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin. The painters of both use it, so no edge shows."""
    share = np.clip((y - bot(1.09)) / (top(1.09) - bot(1.09)), 0, 1)
    colour = ramp(share, [0.0, 0.25, 0.50, 0.75, 1.0], [(252, 214, 190), (250, 190, 162), (246, 172, 144), (251, 198, 170), (250, 210, 182)])
    # The end of the muscle is marked by an arc of blood vessels, the one distinct mark behind the head.
    arc = 1.112 + 0.020 * (1 - ((y - AXIS) / 0.05) ** 2)
    red = step(0.013, 0.003, np.abs(d - arc)) * step(0.046, 0.030, np.abs(y - AXIS + 0.004))
    return mix(colour, (205, 100, 78), 0.62 * red)


def pores(d, v, seed, size, chance):
    """Tiny specks, one texel each, scattered evenly but never in rows."""
    iu, iv = np.floor(d * DENSITY / size), np.floor(v * DENSITY / size)
    a, b, c = (paintkit.cell_random(iu, iv, seed + n) for n in range(3))
    hit = (np.floor(d * DENSITY - iu * size) == np.floor(a * size)) & (np.floor(v * DENSITY - iv * size) == np.floor(b * size))
    return hit * (c < chance) * (0.6 + 0.4 * a)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    v = t * np.interp(d, [0.0, 0.27, 0.6, 1.09], [0.10, 0.21, 0.21, 0.13])

    wave = 0.05 * (noise(d * 11, t * 4, 1) - 0.5) + 0.03 * (noise(d * 34, t * 9, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.05, 0.3, t), 0, 1), *BACK_TO_BELLY)
    # The lighting shades each flat face: painted form only rounds the edges between them a little.
    colour *= (1 + 0.05 * (noise(d * 16, t * 5, 3) - 0.5) + 0.03 * (noise(d * 70, t * 26, 4) - 0.5))[..., None]
    # a dusky pink breath over the back, where the last pigment is
    colour = mix(colour, (226, 172, 150), 0.34 * step(0.22, 0.02, t) * step(0.20, 0.34, d) * (0.6 + 0.8 * noise(d * 14, v * 20, 5)))
    # blood along the lateral line, in uneven stretches, and the muscle segments faintly on either side of it
    line = np.interp(d, [0.28, 0.60, 1.09], [0.46, 0.48, 0.50])
    colour = mix(colour, ROSE, 0.50 * step(0.085, 0.0, np.abs(t - line)) * (0.55 + 0.7 * noise(d * 9, 1, 6)) * step(0.27, 0.32, d))
    colour = mix(colour, (226, 112, 92), 0.30 * step(0.022, 0.006, np.abs(t - line)) * step(0.28, 0.36, d))
    chevron = np.abs(((d + 0.10 * np.abs(t - line)) / 0.030) % 1 - 0.5)
    colour = mix(colour, (236, 146, 122), 0.13 * step(0.36, 0.50, chevron) * step(0.40, 0.55, d) * step(0.34, 0.20, np.abs(t - line)))
    # the entrails shine through the thin wall of the belly, rosy, with yellowish fat below
    gut = step(0.27, 0.34, d) * step(0.72, 0.52, d)
    colour = mix(colour, (232, 126, 106), 0.42 * gut * step(0.55, 0.66, t) * step(0.88, 0.74, t) * (0.5 + 0.8 * noise(d * 22, v * 30, 7)))
    colour = mix(colour, (254, 222, 172), 0.40 * gut * step(0.70, 0.78, t) * step(0.92, 0.86, t) * step(0.45, 0.65, noise(d * 46, v * 60, 8)))
    colour = mix(colour, (236, 150, 128), 0.28 * step(0.09, 0.0, np.abs(t - 0.86)) * step(0.5, 0.65, d) * step(1.05, 0.9, d))
    # flushed at the foot of the dorsal fin
    colour = mix(colour, (242, 154, 120), 0.42 * step(0.12, 0.02, t) * step(0.60, 0.64, d) * step(0.80, 0.76, d))
    # fine brownish dots on the back, dying out on the flank
    dots = np.maximum(pores(d, v, 60, 3, 0.60), pores(d, v, 70, 6, 0.55))
    colour = mix(colour, (176, 116, 92), 0.30 * dots * step(0.44, 0.20, t) * step(1.08, 0.95, d))

    colour = mix(colour, tail_root(d, y), step(0.98, 1.07, d))
    # behind the gill cover: its shadow, a warm one
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (214, 104, 86), 0.50 * step(0.42, 0.04, behind) * step(1.0, 1.8, k) * step(4.7, 3.9, k))
    # root of the pectoral fin
    colour = mix(colour, CREAM, 0.55 * step(1.0, 0.3, np.hypot((d - 0.300) / 0.026, (y - 0.044) / 0.018)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def paint_head(x, y, d, k, ring, t):
    """Creamy and nearly clear on snout and crown; the gills glow blood red through the cover."""
    colour = ramp(t, [0.0, 0.25, 0.42, 0.60, 0.80, 1.0], [(249, 214, 186), (253, 214, 188), (254, 194, 168), (255, 188, 164), (255, 200, 180), (253, 216, 198)])
    colour = mix(colour, CREAM, 0.42 * step(0.12, 0.02, d) * step(0.62, 0.30, t))
    colour *= (1 + 0.05 * (noise(d * 26, y * 30, 21) - 0.5) + 0.03 * (noise(d * 80, y * 80, 22) - 0.5))[..., None]
    # Gills: a deep core, a wide soft rim that reaches forward to the cheek and down to the throat.
    ragged = 0.30 * (noise(d * 34, y * 40, 23) - 0.5)
    far = np.hypot((d - 0.222) / np.where(d < 0.222, 0.092, 0.075), (y - 0.070) / 0.062) + ragged
    colour = mix(colour, (236, 118, 98), 0.72 * step(1.10, 0.45, far) * (k > 1))
    colour = mix(colour, BLOOD, 0.66 * step(0.72, 0.10, far) * (k > 1))
    # arches: slightly darker curves through the red
    arch = np.abs(((d + 0.9 * (y - 0.07) ** 2 / 0.06) / 0.021) % 1 - 0.5)
    colour = mix(colour, (184, 52, 48), 0.24 * step(0.30, 0.48, arch) * step(0.75, 0.40, far) * (k > 1))
    colour = mix(colour, (246, 160, 140), 0.40 * step(0.15, 0.24, d) * step(0.80, 0.95, t))
    # rear membrane of the gill cover: paler, with a crease in front of it
    rim, side = GILL_RING - ring, step(1.2, 1.9, k) * step(4.4, 3.8, k)
    colour = mix(colour, (252, 196, 174), 0.62 * side * step(0.13, 0.04, rim))
    colour = mix(colour, (190, 74, 64), 0.34 * side * step(0.07, 0.02, np.abs(rim - 0.19)))
    # cheek: the muscle below the eye, a groove behind it
    groove, _ = paintkit.polyline_distance(d, y, [(0.158, 0.110), (0.166, 0.082), (0.158, 0.052), (0.140, 0.032)])
    colour = mix(colour, (226, 128, 108), 0.24 * step(0.011, 0.002, groove) * (k > 1.5))
    # the brain shows as a rosy shade under the thin skull
    colour = mix(colour, (240, 164, 142), 0.42 * step(1.0, 0.2, np.hypot((d - 0.185) / 0.050, x / 0.026)) * (k < 1.2))
    # fleshy lip above the mouth line
    on_lip = (d < 0.075) & (k > 2.3) & (k < 3.3)
    colour = mix(colour, (250, 180, 160), 0.60 * step(2.45, 2.75, k) * on_lip)
    colour = mix(colour, (196, 104, 88), 0.55 * step(2.84, 2.96, k) * on_lip)
    # a faint shade round the eye, and one before it at the rear nostril
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (214, 140, 118), 0.42 * step(2.0, 1.1, socket) * (k > 0.6))
    colour = mix(colour, (190, 118, 98), 0.60 * step(0.009, 0.003, np.hypot(d - 0.108, y - 0.135)) * (k > 0.4) * (k < 2))
    v = t * 0.21
    return mix(colour, (176, 116, 92), 0.27 * pores(d, v, 80, 4, 0.55) * step(0.34, 0.18, t) * step(0.06, 0.10, d))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.3, 2.0, 3.0], [(238, 158, 138), (250, 196, 174), (252, 214, 194), (253, 222, 206)])
    return colour * (1 + 0.04 * (noise(d * 60, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Very small: all pupil, dark brown, a little paler at its rim."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b * 1.12)
    colour = ramp(radius, [0.0, 0.55, 0.85, 1.05], [(34, 24, 24), (42, 28, 26), (84, 54, 46), (140, 88, 74)])
    colour = np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.30)) < 0.16)[..., None], (150, 128, 120), colour)
    return colour, radius <= 1.05


def paint_barbel(attrs):
    """White and fleshy, those of the snout; at the corner of the mouth a vessel shows red."""
    s, kind = attrs[..., 0], np.rint(attrs[..., 2])
    front = ramp(s, [0.0, 0.3, 0.7, 1.0], [(252, 208, 186), (254, 224, 208), (252, 228, 216), (250, 230, 222)])
    corner = ramp(s, [0.0, 0.3, 0.7, 1.0], [(246, 178, 156), (234, 134, 122), (232, 140, 130), (244, 194, 182)])
    return np.where((kind < 2)[..., None], front, corner)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def membrane(m, seed, colours=FIN, strength=0.60):
    """Clear, creamy skin; the rays stand a little denser in it."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], colours)
    colour *= (1 + 0.04 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    return mix(colour, RAY, strength * step(0.0062, 0.0010, m.ray) * step(1.1, 0.5, m.along) * step(0.0, 0.10, m.along))


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, 41)
    return mix(colour, (246, 176, 146), 0.60 * step(0.20, 0.0, m.along)), m.inside


def paint_anal(m, p, q, fin):
    return membrane(m, 51), m.inside


def paint_caudal(m, p, q, fin):
    colour = membrane(m, 71, [(250, 204, 180), (249, 216, 196), (247, 228, 212), (242, 230, 218)], 0.55)
    # vessels run out between the middle rays
    colour = mix(colour, (242, 172, 152), 0.40 * step(0.13, 0.03, np.abs(m.position - 0.62)) * step(0.9, 0.3, m.along))
    return mix(colour, tail_root(p, q), step(1.170, 1.130, p)), m.inside


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, 81)
    return mix(colour, (254, 236, 220), 0.60 * step(0.16, 0.05, m.position)), m.inside


def paint_pelvic(m, p, q, fin):
    return membrane(m, 91), m.inside


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 112, 100)), ("gills", (196, 84, 72))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["nostril"]
    for row, shade in enumerate([(236, 176, 154), (250, 208, 184), (253, 216, 192), (251, 208, 182), (244, 192, 164), (244, 192, 164)]):
        colour[py + row, px:px + PATCH], alpha[py + row, px:px + PATCH] = shade, True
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

BODY_PIVOT = 0.24


def winding(clip, head, tail, wavelength, cycles=1.0):
    """A wave that runs down the whole body. Every point swings sideways, by `head` at the snout and by `tail` at
    the tip of the tail, later the further back it lies; each bone is the chord of that curve between its joints,
    so the bones follow one smooth line instead of angles guessed for each."""
    def swing(d):
        return (head + (tail - head) * (d / LENGTH) ** 1.4) * np.exp(-2j * np.pi * d / wavelength)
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

    # Lying on belly and pectorals: it breathes, the barbels feel about, each side in its own time, one pectoral
    # shifts on the ground, and the tip of the tail stirs.
    idle = animkit.Clip(3.0, 60)
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("barbel_right", lambda phase: (3 * sine(phase, 1, 40) + 2 * sine(phase, 3, 200), 6 * sine(phase, 1) + 3 * sine(phase, 2, 70), 0))
    idle.rotate("barbel_left", lambda phase: (3 * sine(phase, 1, 230) + 2 * sine(phase, 2, 20), 6 * sine(phase, 1, 130) + 3 * sine(phase, 3, 310), 0))
    idle.rotate("pectoral_right", lambda phase: (0, 4 * max(0.0, sine(phase, 1, 60)) ** 2, 0))
    idle.rotate("pectoral_left", lambda phase: (0, -3 * max(0.0, sine(phase, 1, 220)) ** 2, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 3 * sine(phase, 1, 90)))
    animkit.yaw_wave(idle, [("tail", 1.0, 0), ("caudal_fin", 2.6, 60)])
    idle.hold("anal_fin", "rotation", (0, 0, 60))   # it lies on its side under the tail
    clips["idle"] = idle

    # Cruising low over the ground, one and a half beats a second, the whole body winding.
    swim = animkit.Clip(0.6667, 20)
    winding(swim, 0.026, 0.100, 1.18)
    swim.hold("root", "position", (0, 0.035, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (17 + 5 * sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * (12 + 3 * sine(phase, 1, 90 * s)), 0))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 14 + 4 * sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: the same wave, wider and four times as fast, all fins laid against the body.
    dart = animkit.Clip(0.1667, 12)
    winding(dart, 0.032, 0.125, 1.25)
    dart.hold("root", "position", (0, 0.035, 0))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 40, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.80, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 28, 0))
        dart.hold(f"barbel_{side}", "rotation", (0, sign * 34, 0))
    dart.hold("dorsal_fin_1", "rotation", (-9, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("anal_fin", "scale", (1, 0.6, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: it writhes in two bursts, then lies still but for a twitch, gasping.
    flop = animkit.Clip(1.2, 36)

    def curl(phase, lag=0.0):
        beat = np.sin(2 * np.pi * 3 * phase - np.radians(lag)) * np.sin(np.pi * min(1.0, phase * 1.5)) ** 0.5
        return beat * (1.0 if beat > 0 else 0.45) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.002 + 0.12 * max(0.0, -curl(phase, 25)), 0))
    for bone, degrees, lag in (("body", 9, 0), ("mid", -13, 0), ("rear", -17, 20), ("tail", -19, 40), ("caudal_fin", -14, 60)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * curl(phase, l), 0))
    flop.rotate("jaw", lambda phase: (4 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for name in ("pectoral", "pelvic"):   # those underneath are pressed flat
        flop.hold(f"{name}_left", "scale", (0.15, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 30 - 14 * max(0.0, curl(phase)), 0))
    flop.hold("barbel_left", "scale", (0.45, 1, 1))
    clips["flop"] = flop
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
