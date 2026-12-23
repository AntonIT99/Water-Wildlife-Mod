"""Atlantic mackerel (Scomber scombrus): model, texture and animations.

    python tools/species/atlantic_mackerel.py            writes the three asset files
    python tools/species/atlantic_mackerel.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs exactly from the
side: the body is 18 % of the total length deep and three quarters of that wide, the head takes up
21 %, the first dorsal fin begins at 29 %, the second at 61 %, and the stalk of the tail is 2 % high.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_mackerel"
WIDTH, HEIGHT = 512, 256
DENSITY = 112       # texels per unit: a texel is a little more than half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 4.8


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk with the mouth closed: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.626, 0.548, 0.036),
    (0.12, 0.716, 0.482, 0.086),
    (0.36, 0.818, 0.388, 0.152),
    (0.62, 0.905, 0.338, 0.217),
    (0.96, 1.000, 0.290, 0.286),
    (1.42, 1.055, 0.216, 0.316),
    (1.90, 1.066, 0.200, 0.320),
    (2.42, 1.050, 0.240, 0.303),
    (2.90, 1.000, 0.312, 0.263),
    (3.28, 0.920, 0.392, 0.206),
    (3.64, 0.824, 0.476, 0.142),
    (3.95, 0.744, 0.552, 0.088),
    (4.22, 0.704, 0.600, 0.050),
    (4.40, 0.704, 0.600, 0.050),
])
MOUTH_CORNER = 0.36
JOINTS = (2.90, 3.64, 4.22)       # body | rear | tail | caudal fin
AXIS = 0.652                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Nearly an ellipse: the fish is a spindle.
# The widest point lies a little low, so that the silver above it leans back and catches light.
BODY_SHAPE = [(0.37, 0.036), (0.69, 0.140), (0.90, 0.300), (1.00, 0.54), (0.93, 0.780), (0.57, 0.950)]
TAIL_SHAPE = [(0.42, 0.05), (0.74, 0.17), (0.93, 0.33), (1.00, 0.53), (0.90, 0.74), (0.55, 0.92)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.004, 0.014, 0.024, 0.024, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a long cleft, sloping down to below the eye."""
    return 0.586 - d * (0.586 - 0.468) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.42 * (m - b), z(d)), (0.50 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.15], [0.030, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate."""
    w, m = half_width(d), mouth(d)
    return rounded([(0, top(d), z(d)), *((x, y, z(d)) for x, y in sides), (w * 0.98, m, z(d)),
                    (0.6 * w, m + 0.004, z(d)), (0.3 * w, m + 0.006, z(d)), (0, m + 0.006, z(d))], d)


def rings():
    # On the head the points 2 and 3 are the edges of the flat that carries the eye: the dark crown
    # lies above it, the silvery band of the upper jaw below.
    corner = np.array([(0, 0.818, z(0.36)), (0.070, 0.810, z(0.36)), (0.118, 0.784, z(0.36)), (0.150, 0.566, z(0.36)), *chin_points(MOUTH_CORNER)])
    cheek = np.array([(x, y, z(d)) for d, x, y in [
        (0.62, 0.000, 0.905), (0.62, 0.090, 0.894), (0.62, 0.163, 0.852), (0.63, 0.216, 0.625), (0.64, 0.222, 0.486), (0.61, 0.186, 0.402), (0.55, 0.106, 0.354), (0.50, 0.0, 0.361)]])
    gill = np.array([(x, y, z(d)) for d, x, y in [
        (0.95, 0.000, 0.998), (0.95, 0.107, 0.973), (0.955, 0.200, 0.905), (0.985, 0.268, 0.785), (1.050, 0.296, 0.600), (1.020, 0.264, 0.450), (0.880, 0.158, 0.330), (0.74, 0.0, 0.322)]])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.02
    fork[:, 2] += (0.03, 0.06, 0.11, 0.15, 0.16, 0.12, 0.07, 0.03)
    return [
        snout(0.00, [(0.017, 0.621), (0.029, 0.609), (0.036, 0.597)]),
        snout(0.12, [(0.036, 0.709), (0.062, 0.683), (0.082, 0.604)]),
        corner,
        cheek,
        gill,
        shoulder,
        section([1.42, 1.42, 1.42, 1.44, 1.46, 1.44, 1.40, 1.36], BODY_SHAPE),
        section(1.90, BODY_SHAPE),
        section(2.42, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.28, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(3.95, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 9, 11, 13
EYE = dict(d=0.408, y=0.692, radius=0.098)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.24    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 138), "dorsal_1": (84, 140), "dorsal_2": (84, 192), "anal": (84, 222), "pectoral": (166, 142), "pelvic": (166, 178),
          "eye": (236, 142), "jaw": (284, 142), "finlet_up": (150, 206), "finlet_down": (150, 220), "keel": (150, 234), "mouth": (236, 190), "gills": (246, 190)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (1.38, 1.95)
DORSAL_2 = (2.95, 3.30)
ANAL = (3.03, 3.35)
# Five finlets behind each of these two fins, a little closer to each other towards the tail. No
# finlet stands across a joint.
FINLETS_UP = (3.40, 3.54, 3.68, 3.83, 3.98)
FINLETS_DOWN = (3.41, 3.545, 3.68, 3.83, 3.98)
FINLET = np.array([(-0.015, -0.024), (0.085, -0.032), (0.138, 0.052)])   # along the back, up from it


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Twelve thin spines, the second the longest; the edge falls steeply behind them.
    dorsal_1 = lean(np.linspace(*DORSAL_1, 12), [0.385, 0.405, 0.375, 0.330, 0.283, 0.238, 0.196, 0.158, 0.122, 0.090, 0.064, 0.042],
                    np.interp(np.arange(12), [0, 1, 11], [31, 33, 58]))
    lengths = [0.070, 0.140, 0.165, 0.150, 0.125, 0.106, 0.094, 0.088, 0.088, 0.094]
    angles = np.interp(np.arange(10), [0, 2, 9], [50, 50, 68])
    dorsal_2 = lean(np.linspace(*DORSAL_2, 10), lengths, angles)
    anal = lean(np.linspace(*ANAL, 10), np.array(lengths) * 0.92, angles, down=True)

    # Tail fin: stiff, deeply forked, both lobes pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.88, 1.0], [4.485, 4.505, 4.565, 4.645, 4.724, 4.784, LENGTH + 0.004])
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.88, 1.0], [0, 0.040, 0.120, 0.222, 0.326, 0.418, 0.468]) * np.where(spread < 0, 1.02, 1.0)
    caudal = [((4.225 + 0.05 * (1 - s), AXIS + 0.052 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # short, a pointed triangle
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [0.150, 0.215, 0.290, 0.365, 0.425, 0.455])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -13, 2]))
        base = np.array([0.0, 0.055 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.285, 0.050), (0.290, 0.020), (0.262, -0.012), (0.225, -0.042), (0.180, -0.066), (0.130, -0.080)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.028, -0.028, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 6, 11], pad=0.018),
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
PECTORAL_ORIGIN = np.array([0.272, 0.735, z(1.075)])
PECTORAL_ALONG = unit([0.24, -0.09, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.072, 0.236, z(1.30)])
PELVIC_ALONG = unit([0.24, -0.22, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.70, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.63, 0))
    body = model.bone("body", "root", (0, 0.63, z(1.70)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.462, z(0.40)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_1[0])), z(DORSAL_1[0])))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_2[0])), z(DORSAL_2[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[0])), z(ANAL[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.86, 0.92, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.020):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    end = jaw_ring(0.385, 1.03) - np.outer([0, 0.003, 0.005, 0.006, 0.006], [0, 1, 0])
    chin = Loft([jaw_ring(0.004, 0.94, tongue=0.002), jaw_ring(0.12), end], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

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
    add_keels(caudal)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "finlet_up", "finlet_down"), without=("jaw",), tolerance=0.008)
    return model, parts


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


def add_keels(caudal):
    """Two low keels on each side of the root of the tail fin, running together towards the fork."""
    x, y = LAYOUT["keel"]
    uvs = [(x + 1, y + 1), (x + 15, y + 1), (x + 15, y + 5)]
    for side in (1, -1):
        for up in (1, -1):
            points = [(0.030 * side, AXIS + 0.036 * up, z(4.225)), (0.050 * side, AXIS + 0.032 * up, z(4.325)), (0.0, AXIS + 0.022 * up, z(4.46))]
            caudal.add([points[0], points[1], points[2]], uvs, outward=(0, 1, 0), island="keel", mirrored=side < 0 or up < 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    centre = (loft.rings[CORNER_RING][2] + loft.rings[CORNER_RING][3]) / 2   # the flat bends a little there: this is its outermost place
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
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

    foot, rim, dome = circle(SOCKET, -0.016), circle(EYE_RIM, 0.007), circle(0.66, 0.018)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# `depth` is how far below the back a place lies, as a share of the height of the body there.
# The silver is painted almost white: a flank that faces east or west shows less than half of it.
FLANK = ([0.00, 0.05, 0.14, 0.28, 0.38, 0.46, 0.60, 0.78, 1.00],
         [(26, 72, 102), (34, 90, 124), (50, 116, 152), (88, 152, 184), (182, 214, 230), (224, 238, 250), (234, 246, 255), (240, 249, 255), (246, 252, 255)])
BAR = (14, 36, 60)
BARS = 26
FIRST_BAR, LAST_BAR = 1.12, 4.16


def girth_at(ring):
    """Half the girth of the body, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def bars(d, s, depth):
    """How dark the bars of the back are at a place, 0..1; `s` is the way round the body from the middle of
    the back. They slant forwards on their way down, so that they meet in a zigzag on the back, and
    bend a little, each in its own way. Edges are a texel soft and no more."""
    period = (LAST_BAR - FIRST_BAR) / BARS
    bend = 0.12 * (noise(d * 2.3, s * 6.0 + 3, 21) - 0.5) + 0.016 * np.sin(s * 19 + d * 2.3)
    place = (d + 0.30 * s + bend * step(0.03, 0.12, s) - FIRST_BAR) / period
    number = np.floor(place)
    off = np.abs(place - number - 0.5) * period
    luck = paintkit.cell_random(number, 0, 22)
    # Each ends at its own height, just above the middle of the flank, with a rounded tip.
    end = np.interp(d, [1.1, 3.0, 3.7, 4.2], [0.375, 0.385, 0.45, 0.56]) + 0.075 * (luck - 0.5)
    half = period * np.interp(s, [0.0, 0.10, 0.22], [0.30, 0.25, 0.215]) * np.sqrt(np.clip((end - depth) / 0.07, 0, 1))
    dark = np.clip((half - off) * DENSITY + 0.5, 0, 1) * (half > 0)
    # Here and there two neighbours touch: the labyrinth of the upper back.
    gap = np.floor(place + 0.5)
    link = paintkit.cell_random(gap, 1, 23)
    at = 0.12 + 0.17 * paintkit.cell_random(gap, 2, 24) + 0.9 * (place - gap) * period * np.where(link > 0.86, 1, -1)
    bridge = (link > 0.72) * (d < 3.2) * np.clip((0.021 - np.abs(s - at)) * DENSITY + 0.5, 0, 1)
    ridge = np.clip((0.034 - s) * DENSITY + 0.5, 0, 1)
    return np.maximum(np.maximum(dark, bridge * (depth < end - 0.08)), ridge) * (d > FIRST_BAR - 0.05)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    depth = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    s = t * girth_at(ring)

    colour = ramp(depth, *FLANK)
    # the back turns from steel blue to blue-green in large soft patches
    colour = mix(colour, colour * (0.90, 1.08, 0.90), step(0.45, 0.30, depth) * step(0.25, 0.75, noise(d * 1.6, s * 3, 8)))
    # a faint shimmer of blue in front and of pink further back on the silver
    colour = mix(colour, (190, 224, 255), 0.55 * step(0.44, 0.56, depth) * step(0.84, 0.66, depth) * np.interp(d, [1.0, 1.3, 1.9, 2.3], [0.7, 1, 0.5, 0]))
    pink = step(0.50, 0.60, depth) * step(0.80, 0.68, depth) * np.interp(d, [1.5, 2.0, 2.7, 3.2], [0, 1, 0.8, 0])
    colour = mix(colour, (255, 214, 236), 0.60 * pink * (0.5 + 0.5 * noise(d * 3, s * 6, 9)))
    # tiny scales: no net to be seen, only a fine glitter
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)
    colour = mix(colour, (255, 255, 255), 0.30 * (glitter > 0.80) * step(0.16, 0.42, depth))
    colour *= (1 + 0.035 * (glitter - 0.5) + 0.05 * (noise(d * 5, s * 6, 1) - 0.5))[..., None]
    # below the bars a brassy sheen, then the dusky line along the flank
    line = np.interp(d, [1.0, 2.0, 3.0, 3.8, 4.2], [0.455, 0.450, 0.475, 0.560, 0.62])
    run = step(1.25, 1.5, d) * step(3.95, 3.5, d)
    colour = mix(colour, (236, 226, 184), 0.55 * run * step(0.055, 0.03, np.abs(depth - line + 0.030)))
    colour = mix(colour, (128, 150, 170), 0.60 * run * step(2.3, 1.2, np.abs(depth - line) * (top(d) - bot(d)) * DENSITY))
    colour = mix(colour, BAR, 0.96 * bars(d, s, depth))
    # behind the head the bars run together, above a bright patch at the shoulder
    colour = mix(colour, (18, 42, 64), 0.85 * step(1.22, 1.08, d + 0.25 * s) * step(0.24, 0.18, depth))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(depth, [0.0, 0.10, 0.30, 0.50, 0.72, 0.86, 0.94, 1.0], [0.92, 1.0, 1.04, 1.02, 1.0, 0.98, 0.985, 1.0])[..., None]
    # shadow behind the gill cover, and the dark skin at the root of the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.12, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.6))[..., None]
    root = np.hypot((d - 1.095) / 0.055, (y - 0.745) / 0.062)
    colour = mix(colour, (70, 96, 116), 0.70 * step(1.1, 0.5, root))
    # the stalk of the tail is dusky above and at its end
    colour = mix(colour, (44, 66, 84), 0.60 * step(4.16, 4.34, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


CROWN = (20, 42, 62)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """A blue-black crown and snout over bright silver cheeks and gill covers."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 14, block(t) * 11, 2)
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    head = ramp(y, [0.32, 0.45, 0.60, 0.80], [(255, 255, 253), (246, 250, 254), (234, 242, 250), (216, 230, 240)])
    # the cheek and the gill cover shimmer in blue and a trace of pink
    head = mix(head, (188, 222, 250), 0.55 * step(0.45, 0.70, noise(d * 5 + 2, y * 6, 4)) * step(0.50, 0.72, d) * sides)
    head = mix(head, (250, 218, 236), 0.45 * step(0.50, 0.75, noise(d * 5, y * 7 + 5, 6)) * step(0.50, 0.72, d) * sides)
    # the edge of the dark crown runs from the snout over the eye to the upper corner of the gill cover
    crown = np.interp(d, [0.0, 0.10, 0.24, 0.32, 0.50, 0.62, 0.80, 0.96, 1.06], [0.592, 0.640, 0.722, 0.775, 0.795, 0.835, 0.845, 0.800, 0.770])
    head = mix(head, (120, 160, 184), 0.75 * step(crown - 0.045, crown - 0.012, y))
    head = mix(head, CROWN, step(crown - 0.006, crown + 0.006, y))
    lit = (y > crown + 0.01)
    head = mix(head, (34, 72, 98), 0.55 * lit * step(0.52, 0.66, fleck))
    head *= (1 + 0.06 * (fleck - 0.5))[..., None]

    # The round, clear lid in front of and behind the eye, brassy, with a pale rim.
    lid = np.hypot((d - 0.485) / 0.215, (y - 0.700) / 0.140)
    head = mix(head, (206, 204, 186), 0.42 * step(1.0, 0.9, lid) * (d > 0.42) * (y < crown - 0.01))
    head = mix(head, (255, 255, 250), 0.70 * (np.abs(lid - 1.02) < 0.05) * (d > 0.44) * (y < crown - 0.01))
    head = mix(head, (84, 104, 118), 0.55 * (np.abs(lid - 1.12) < 0.035) * (d > 0.56) * (y < crown - 0.01))
    # dark skin before the eye, and the dusky smudge behind the corner of the mouth
    before, _ = paintkit.segment_distance(d, y, (0.235, 0.722), (0.312, 0.672))
    head = mix(head, (44, 66, 84), 0.70 * step(0.026, 0.014, before))
    smudge, _ = paintkit.polyline_distance(d, y, [(0.385, 0.480), (0.43, 0.500), (0.47, 0.520)])
    head = mix(head, (104, 126, 144), 0.60 * step(0.042, 0.0, smudge) * step(0.56, 0.42, d) * sides)

    # Edge of the preopercle, the seam under the gill cover, and the free edge of the gill cover.
    edge = [(0.765, 0.800), (0.785, 0.700), (0.800, 0.600), (0.835, 0.510), (0.800, 0.440), (0.700, 0.400), (0.600, 0.392)]
    crease, _ = paintkit.polyline_distance(d, y, edge)
    behind = d > np.interp(y, [0.40, 0.44, 0.51, 0.60, 0.70, 0.80], [0.70, 0.80, 0.835, 0.80, 0.785, 0.765])
    head *= (1 - 0.13 * sides * ~behind * step(0.055, 0.008, crease) * (d > 0.58))[..., None]
    head = mix(head, (255, 255, 255), 0.75 * sides * behind * step(0.045, 0.015, crease) * (y < crown - 0.02))
    head = mix(head, (92, 116, 136), 0.75 * sides * (crease < 0.0065) * (y < crown - 0.02) * (y > 0.41))
    head = mix(head, (120, 140, 156), 0.55 * sides * (crease < 0.0065) * (y <= 0.41))
    head = mix(head, (255, 255, 255), 0.85 * (ring > GILL_RING - 0.13) * (y < crown) * (k < 6.7))
    head = mix(head, (96, 120, 140), 0.45 * (np.abs(ring - GILL_RING + 0.165) < 0.026) * (y < crown) * (k < 6.3))

    # Lips: a pale band along the upper jaw with a thin dark line above it, and the dark cleft itself.
    cleft = mouth(d)
    jaw = (d < MOUTH_CORNER + 0.06) & (y > cleft - 0.02)
    head = mix(head, (238, 244, 248), 0.85 * jaw * (y < cleft + 0.030) * (d > 0.05))
    head = mix(head, (110, 134, 150), 0.60 * jaw * (np.abs(y - cleft - 0.036) < 0.0055) * (d > 0.06))
    head = mix(head, (46, 50, 60), 0.88 * (d < MOUTH_CORNER + 0.025) * (y > cleft - 0.02) * (y < cleft + 0.0085))
    # nostril
    head = mix(head, (232, 240, 244), 0.55 * (np.abs(d - 0.215) < 0.010) * (np.abs(y - 0.682) < 0.010))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(226, 234, 240), (236, 242, 248), (244, 248, 252), (252, 253, 254), (255, 255, 253)])
    colour = mix(colour, (126, 146, 160), 0.45 * (np.abs(k - 1.55) < 0.10) * step(0.08, 0.14, d))      # fold under the lower lip
    colour = mix(colour, (58, 76, 92), 0.75 * step(0.105, 0.045, d) * (k < 2.6))                          # dusky tip of the chin
    colour *= (1 + 0.04 * (noise(d * 14, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (70, 78, 90), 0.55 * (k < 1.14))


def paint_eye(attrs):
    """Large and round: a big black pupil in a silvery-white iris, dusky at the top, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.3, 0.35, 0.9], [(255, 255, 252), (250, 252, 252), (228, 236, 238), (150, 172, 184)])
    colour = np.where(((radius > 0.60) & (radius < 0.69))[..., None], (255, 246, 214), colour)
    colour = np.where((radius <= 0.60)[..., None], (8, 10, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (52, 68, 82), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.5, 0.35, 0.8], [(232, 238, 240), (196, 208, 214), (110, 134, 150), (28, 50, 68)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.022), np.abs(b - 0.026)) < 0.0095)[..., None], (250, 252, 252), colour)


THIN = 0.0046   # half the thickness of a drawn ray


def cut(m, dip=0.04):
    """Outline of a fin: slightly scalloped between its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal_1(m):
    """Clear, smoky membrane between dark spines, darkest along the front."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(72, 98, 116), (98, 124, 140), (82, 106, 124)])
    colour = mix(colour, (30, 46, 64), 0.72 * (m.ray < 0.0060))
    colour = mix(colour, (26, 42, 60), 0.90 * (m.position < 0.10) + 0.45 * (m.along > 0.93) * (m.position >= 0.10))
    return colour, cut(m, 0.13)


def paint_dorsal_2(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(34, 60, 80), (52, 80, 98), (40, 58, 76)])
    colour *= (1 - 0.30 * (m.ray < THIN))[..., None]
    return colour, cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(236, 242, 246), (214, 224, 232), (190, 202, 212)])
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    return colour, cut(m)


def paint_pelvic(m):
    """Whitish."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(186, 198, 206), (172, 185, 194), (154, 168, 178)])
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    return colour, cut(m, 0.05)


def paint_caudal(m):
    """Dusky and stiff, darkest along the outer edges and in the fork, a little paler inside the lobes."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.6, 0.9, 1.0], [(50, 72, 90), (72, 92, 106), (88, 104, 112), (72, 86, 96), (50, 62, 74)])
    colour = mix(colour, (34, 52, 70), 0.80 * step(0.80, 0.92, outer))
    colour *= (1 - 0.24 * (m.ray < 0.0050) * step(0.10, 0.30, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Blackish, a little lighter towards the rear edge."""
    colour = ramp(m.position, [0.0, 0.35, 1.0], [(24, 40, 58), (36, 56, 74), (66, 88, 104)])
    colour *= (1 - 0.22 * (m.ray < THIN) * step(0.10, 0.25, m.along))[..., None]
    return colour, cut(m, 0.03)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain, size in (("mouth", (120, 96, 100), (PATCH, PATCH)), ("gills", (56, 66, 78), (PATCH, PATCH)), ("keel", (66, 86, 104), (16, 6))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    for name, root, tip in (("finlet_up", (26, 50, 70), (52, 74, 90)), ("finlet_down", (226, 234, 240), (180, 196, 208))):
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

    # Without a swim bladder it sinks when it stops: even at its slowest it beats its tail and carries
    # itself on its pectoral fins, spread like wings. They trim a little and hardly scull.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 2.2, 40), ("tail", 5.0, 95), ("caudal_fin", 7.5, 150)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-34 + 4 * animkit.sine(phase, 1, l)), s * (6 + 4 * animkit.sine(phase, 1, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 2 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.5 + 1.5 * animkit.sine(phase, 1), 0, 0))
    fold_dorsal(idle, 12, 0.0)
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (-1.5 + 0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three quick, small beats a second. The front stays stiff, the stalk and the fin do the work.
    swim = animkit.Clip(0.333, 12)
    animkit.yaw_wave(swim, [("body", -1.1, 0), ("rear", 4.2, 40), ("tail", 10.0, 95), ("caudal_fin", 13.5, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * -12, sign * 4))
        swim.hold(f"pelvic_{side}", "rotation", (14, sign * 5, sign * 4))
    fold_dorsal(swim, 26, 0.01)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.167, 8)
    animkit.yaw_wave(dart, [("body", -2.2, 0), ("rear", 7.5, 40), ("tail", 15.0, 95), ("caudal_fin", 19.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 5, sign * -2))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 12, sign * 8))
    fold_dorsal(dart, 56, 0.06)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, fast as in all its kind, then a pause with a twitch; gasping all the while.
    # The root is lowered so that the flank rests on the ground, and lifts when the fish arches the other way.
    flop = animkit.Clip(0.9, 27)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.14 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.31 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 - 12 * max(0.0, curl(phase)) * (s > 0)), 0))
    fold_dorsal(flop, 30, 0.02)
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
