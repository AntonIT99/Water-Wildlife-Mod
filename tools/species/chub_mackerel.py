"""Pacific chub mackerel (Scomber japonicus): model, texture and animations.

    python tools/species/chub_mackerel.py            writes the three asset files
    python tools/species/chub_mackerel.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs from the side:
the body is 17 % of the total length deep, the head takes up 24 %, the eye 5.6 %, the first dorsal fin
begins at 31.5 %, the second at 61 %, and the stalk of the tail is 2.3 % high. What tells it from the
Atlantic mackerel: the longer head with the much larger eye, the higher, leaning first dorsal fin of only
ten spines, the paler green back with a labyrinth of wavy lines instead of bars, and the olive yellow tail.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "chub_mackerel"
WIDTH, HEIGHT = 512, 256
DENSITY = 110       # texels per unit: a texel is a little more than half a millimetre of fish
EYE_DENSITY = 124
LENGTH = 5.12


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk with the mouth closed: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.692, 0.612, 0.038),
    (0.14, 0.775, 0.540, 0.094),
    (0.47, 0.897, 0.418, 0.170),
    (0.80, 0.966, 0.336, 0.238),
    (1.20, 1.020, 0.264, 0.288),
    (1.68, 1.056, 0.212, 0.312),
    (2.18, 1.068, 0.200, 0.316),
    (2.66, 1.050, 0.222, 0.302),
    (3.10, 1.004, 0.288, 0.264),
    (3.50, 0.932, 0.378, 0.205),
    (3.88, 0.848, 0.482, 0.140),
    (4.15, 0.786, 0.560, 0.092),
    (4.40, 0.742, 0.622, 0.054),
    (4.60, 0.742, 0.622, 0.054),
])
MOUTH_CORNER = 0.47
JOINTS = (3.10, 3.88, 4.40)       # body | rear | tail | caudal fin
AXIS = 0.682                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A round spindle whose widest point lies
# low, so that the silver above it leans back and catches the light.
BODY_SHAPE = [(0.37, 0.034), (0.68, 0.130), (0.89, 0.290), (1.00, 0.570), (0.92, 0.795), (0.56, 0.952)]
TAIL_SHAPE = [(0.42, 0.05), (0.74, 0.17), (0.93, 0.33), (1.00, 0.54), (0.90, 0.75), (0.55, 0.92)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.004, 0.013, 0.024, 0.024, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a long cleft, sloping down to below the front of the eye."""
    return 0.650 - d * (0.650 - 0.500) / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, 0.17], [0.032, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate."""
    w, m = half_width(d), mouth(d)
    return rounded([(0, top(d), z(d)), *((x, y, z(d)) for x, y in sides), (w * 0.98, m, z(d)),
                    (0.6 * w, m + 0.004, z(d)), (0.3 * w, m + 0.006, z(d)), (0, m + 0.006, z(d))], d)


def rings():
    # On the head the points 2 and 3 are the edges of the tall flat that carries the big eye, which
    # nearly reaches the outline of the back.
    corner = np.array([(0, 0.897, z(0.47)), (0.082, 0.889, z(0.47)), (0.132, 0.862, z(0.47)), (0.172, 0.592, z(0.47)), *chin_points(MOUTH_CORNER)])
    cheek = np.array([(x, y, z(d)) for d, x, y in [
        (0.80, 0.000, 0.966), (0.80, 0.100, 0.954), (0.80, 0.178, 0.908), (0.81, 0.234, 0.680), (0.82, 0.243, 0.520), (0.79, 0.204, 0.424), (0.72, 0.116, 0.362), (0.66, 0.0, 0.370)]])
    gill = np.array([(x, y, z(d)) for d, x, y in [
        (1.17, 0.000, 1.017), (1.17, 0.110, 0.992), (1.175, 0.202, 0.924), (1.210, 0.266, 0.800), (1.280, 0.294, 0.600), (1.245, 0.264, 0.444), (1.080, 0.160, 0.316), (0.90, 0.0, 0.318)]])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.02
    fork[:, 2] += (0.03, 0.06, 0.11, 0.15, 0.16, 0.12, 0.07, 0.03)
    return [
        snout(0.00, [(0.018, 0.687), (0.030, 0.675), (0.038, 0.662)]),
        snout(0.14, [(0.040, 0.768), (0.068, 0.742), (0.090, 0.656)]),
        corner,
        cheek,
        gill,
        shoulder,
        section([1.68, 1.68, 1.68, 1.70, 1.72, 1.70, 1.66, 1.62], BODY_SHAPE),
        section(2.18, BODY_SHAPE),
        section(2.66, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.50, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(4.15, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 9, 11, 13
EYE = dict(d=0.515, y=0.722, radius=0.139)
EYE_RIM = 1.07   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 137), "dorsal_1": (97, 140), "dorsal_2": (97, 196), "anal": (97, 226), "pectoral": (172, 142), "pelvic": (172, 186),
          "eye": (240, 142), "jaw": (292, 142), "finlet_up": (172, 220), "finlet_down": (172, 234), "keel": (172, 246), "mouth": (240, 194), "gills": (250, 194)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (1.62, 2.20)
DORSAL_2 = (3.13, 3.50)
ANAL = (3.19, 3.51)
# Five finlets behind each of these two fins. No finlet stands across a joint.
FINLETS_UP = (3.575, 3.725, 3.90, 4.045, 4.185)
FINLETS_DOWN = (3.575, 3.725, 3.90, 4.045, 4.185)
FINLET = np.array([(-0.012, -0.024), (0.100, -0.030), (0.136, 0.014), (0.062, 0.064)])   # along the back, up from it


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Ten thin parallel spines, leaning far back; the edge falls almost upright behind the longest.
    dorsal_1 = lean(np.linspace(*DORSAL_1, 10), [0.445, 0.520, 0.490, 0.415, 0.335, 0.260, 0.190, 0.130, 0.085, 0.050],
                    np.interp(np.arange(10), [0, 1, 9], [40, 42, 60]))
    lengths = [0.075, 0.155, 0.205, 0.200, 0.172, 0.146, 0.126, 0.112, 0.102, 0.096, 0.094, 0.096]
    angles = np.interp(np.arange(12), [0, 2, 11], [50, 48, 70])
    dorsal_2 = lean(np.linspace(*DORSAL_2, 12), lengths, angles)
    anal = lean(np.linspace(*ANAL, 12), np.array(lengths) * 0.95, angles, down=True)

    # Tail fin: stiff, deeply forked, both lobes broad and only bluntly pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.1, 0.3, 0.5, 0.7, 0.88, 1.0], [4.715, 4.735, 4.822, 4.920, 5.020, 5.100, LENGTH + 0.002])
    wide = np.interp(share, [0, 0.1, 0.3, 0.5, 0.7, 0.88, 1.0], [0, 0.036, 0.128, 0.234, 0.346, 0.440, 0.484]) * np.where(spread < 0, 1.02, 1.0)
    caudal = [((4.405 + 0.05 * (1 - s), AXIS + 0.056 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # short, a pointed triangle
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [0.165, 0.235, 0.320, 0.410, 0.480, 0.505])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -13, 2]))
        base = np.array([0.0, 0.058 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.365, 0.062), (0.378, 0.020), (0.345, -0.026), (0.295, -0.066), (0.235, -0.095), (0.165, -0.105)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 4, 9], pad=0.018),
        "dorsal_2": Fin(dorsal_2, [0, 2, 6, 11], pad=0.015),
        "anal": Fin(anal, [0, 2, 6, 11], pad=0.015),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16, 20], pad=0.015, embed=0.05),
        "pectoral": Fin(pectoral, [0, 5, 12], pad=0.018, embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.015, embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.268, 0.735, z(1.315)])
PECTORAL_ALONG = unit([0.24, -0.09, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.074, 0.244, z(1.52)])
PELVIC_ALONG = unit([0.24, -0.24, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.70, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.65, 0))
    body = model.bone("body", "root", (0, 0.65, z(1.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.495, z(0.51)))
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
    end = jaw_ring(0.50, 1.03) - np.outer([0, 0.003, 0.005, 0.006, 0.006], [0, 1, 0])
    chin = Loft([jaw_ring(0.004, 0.94, tongue=0.002), jaw_ring(0.14), end], DENSITY, anchor=1)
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
            size = 1.0 - 0.04 * i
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
            points = [(0.030 * side, AXIS + 0.036 * up, z(4.41)), (0.052 * side, AXIS + 0.032 * up, z(4.52)), (0.0, AXIS + 0.022 * up, z(4.68))]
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
FLANK = ([0.00, 0.06, 0.16, 0.28, 0.38, 0.46, 0.60, 0.78, 1.00],
         [(84, 138, 128), (98, 156, 142), (126, 182, 162), (168, 210, 186), (208, 228, 206), (232, 242, 240), (246, 250, 255), (250, 252, 255), (253, 254, 255)])
LINE = (22, 52, 60)
PERIOD = 0.112      # from one dark line to the next, 2.2 % of the length
CELL = 0.0125       # of the grid on which the lines grow
SPAN = (400, 128)   # cells along the fish and around it, the back in the middle of the latter


@lru_cache(maxsize=1)
def labyrinth():
    """Dark lines as they grow on the skin itself: from chance, by sharpening whatever has the right width
    again and again (a Turing pattern). On the back they wind freely, on the flank they run downwards. The
    left half mirrors the right one. Values -1 (pale) to 1 (dark)."""
    along, around = np.meshgrid(np.arange(SPAN[0]), np.arange(SPAN[1]), indexing="ij")
    field = paintkit.cell_random(along // 3, np.abs(around - SPAN[1] // 2) // 3, 54) - 0.5
    kx, ky = np.meshgrid(np.fft.fftfreq(SPAN[0], CELL), np.fft.fftfreq(SPAN[1], CELL), indexing="ij")
    k = np.hypot(kx, ky)
    ring = np.exp(-((k * PERIOD - 1) / 0.45) ** 2)
    downwards = np.where(k > 0, np.abs(kx) / np.maximum(k, 1e-9), 0) ** 2
    free, strict = ring, ring * (0.62 + 0.38 * downwards)
    s = np.abs(around - SPAN[1] // 2) * CELL
    flank = step(0.12, 0.30, s)
    mirror = (SPAN[1] - np.arange(SPAN[1])) % SPAN[1]
    for _ in range(8):
        waves = np.fft.fft2(field)
        grown = np.real(np.fft.ifft2(waves * free)) * (1 - flank) + np.real(np.fft.ifft2(waves * strict)) * flank
        grown = (grown + grown[:, mirror]) / 2
        field = np.tanh(2.2 * grown / np.std(grown))
    return field


def lines(d, s, depth):
    """How dark the lines of the back are at a place, 0..1; `s` is the way round the body from the middle of
    the back. They slant forwards on their way down, thin out just above the middle of the flank and
    end there in single dots. Edges are a texel soft and no more."""
    field = labyrinth()
    u = np.clip((d + 0.26 * s) / CELL, 0, SPAN[0] - 1.001)
    v = np.clip(s / CELL + SPAN[1] // 2, 0, SPAN[1] - 1.001)
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    value = (field[i, j] * (1 - a) + field[i + 1, j] * a) * (1 - b) + (field[i, j + 1] * (1 - a) + field[i + 1, j + 1] * a) * b
    end = np.interp(d, [1.2, 3.1, 3.9, 4.4], [0.425, 0.435, 0.50, 0.60])
    limit = 0.02 + 0.50 * step(end - 0.12, end, depth) + 3 * step(end, end + 0.035, depth)
    return np.clip((value - limit) * 1.5 + 0.5, 0, 1)


def girth_at(ring):
    """Half the girth of the body, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    depth = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    s = t * girth_at(ring)

    colour = ramp(depth, *FLANK)
    # the back shifts between steel blue and green in large soft patches
    blue = step(0.35, 0.70, noise(d * 1.3 + 4, s * 2.5, 8)) * step(1.2, 2.0, d)
    colour = mix(colour, colour * (0.92, 0.99, 1.13), step(0.40, 0.26, depth) * blue)
    colour = mix(colour, colour * (1.06, 1.05, 0.88), step(0.40, 0.26, depth) * (1 - blue) * 0.8)
    # a faint shimmer of blue in front and of lilac pink further back on the silver
    colour = mix(colour, (206, 230, 255), 0.55 * step(0.48, 0.58, depth) * step(0.84, 0.66, depth) * np.interp(d, [1.2, 1.5, 2.1, 2.6], [0.7, 1, 0.5, 0]))
    pink = step(0.52, 0.62, depth) * step(0.84, 0.70, depth) * np.interp(d, [1.7, 2.2, 3.0, 3.6], [0, 1, 0.8, 0])
    colour = mix(colour, (250, 222, 244), 0.60 * pink * (0.5 + 0.5 * noise(d * 3, s * 6, 9)))
    # tiny scales: no net to be seen, only a fine glitter
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)
    colour = mix(colour, (255, 255, 255), 0.25 * (glitter > 0.80) * step(0.16, 0.42, depth))
    colour *= (1 + 0.03 * (glitter - 0.5) + 0.04 * (noise(d * 5, s * 6, 1) - 0.5))[..., None]
    # an olive yellow sheen where the lines end, with a row of dusky dots, and few pale grey ones below
    line = np.interp(d, [1.2, 3.1, 3.9, 4.4], [0.440, 0.450, 0.515, 0.61])
    run = step(1.35, 1.6, d) * step(4.40, 4.1, d)
    colour = mix(colour, (208, 216, 164), 0.55 * run * step(0.060, 0.015, np.abs(depth - line)))
    colour = mix(colour, (104, 126, 118), 0.42 * run * step(0.026, 0.010, np.abs(depth - line - 0.012)) * step(0.42, 0.62, noise(d * 17, 3.5 + 0 * d, 12)))
    speck = noise(d * 19, s * 19, 14) * step(1.5, 1.9, d) * step(3.9, 3.3, d) * step(0.50, 0.54, depth) * step(0.74, 0.62, depth)
    colour = mix(colour, (172, 188, 198), 0.40 * step(0.70, 0.80, speck))
    # On the crown and at the nape the lines go on.
    colour = mix(colour, LINE, 0.92 * lines(d, s, depth))
    colour = mix(colour, LINE, 0.55 * step(0.022, 0.008, s) * step(1.0, 1.4, d))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(depth, [0.0, 0.10, 0.30, 0.50, 0.72, 0.86, 0.94, 1.0], [0.94, 1.0, 1.03, 1.02, 1.0, 0.985, 0.985, 1.0])[..., None]
    # shadow behind the gill cover, and the dark skin at the root of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.12, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.6))[..., None]
    root = np.hypot((d - 1.345) / 0.065, (y - 0.750) / 0.066)
    colour = mix(colour, (44, 62, 62), 0.80 * step(1.1, 0.5, root))
    # two olive blotches where the stalk runs out on the tail fin
    colour = mix(colour, (120, 128, 74), 0.55 * step(4.34, 4.46, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, s, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, s, xs, ys):
    """A dusky green crown on which the lines of the back begin, over bright silver cheeks and gill covers."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 14, block(t) * 11, 2)
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    head = ramp(y, [0.34, 0.48, 0.64, 0.86], [(255, 255, 254), (250, 252, 255), (242, 247, 252), (226, 238, 240)])
    # the cheek and the gill cover shimmer in blue and a trace of pink
    head = mix(head, (200, 228, 250), 0.50 * step(0.45, 0.70, noise(d * 4.4 + 2, y * 6, 4)) * step(0.66, 0.90, d) * sides)
    head = mix(head, (250, 222, 238), 0.45 * step(0.50, 0.75, noise(d * 4.4, y * 7 + 5, 6)) * step(0.66, 0.90, d) * sides)
    # the edge of the crown runs from the snout over the eye to the upper corner of the gill cover
    crown = np.interp(d, [0.0, 0.12, 0.28, 0.40, 0.62, 0.76, 0.95, 1.15, 1.30], [0.655, 0.712, 0.800, 0.862, 0.888, 0.890, 0.880, 0.850, 0.815])
    head = mix(head, (150, 190, 182), 0.75 * step(crown - 0.055, crown - 0.012, y))
    head = mix(head, ramp(d, [0.0, 0.25, 0.7, 1.2], [(66, 78, 74), (92, 114, 102), (92, 134, 120), (102, 158, 144)]), step(crown - 0.008, crown + 0.008, y))
    dark = lines(d, s, 0 * d) * step(0.10, 0.22, d)
    head = mix(head, LINE, 0.88 * dark * (y > crown - 0.004))
    head = mix(head, (32, 46, 50), 0.60 * step(0.16, 0.06, d) * (y > crown))
    # the clear window over the brain, between and behind the eyes
    head = mix(head, (196, 178, 160), 0.38 * step(0.034, 0.016, s) * step(0.42, 0.50, d) * step(0.76, 0.68, d))
    head *= (1 + 0.05 * (fleck - 0.5))[..., None]

    # The fatty eyelid: round, clear, reaching far in front of and behind the eye, with a pale rim.
    lid = np.hypot((d - 0.545) / 0.270, (y - 0.715) / 0.182)
    under = y < crown - 0.012
    head = mix(head, (204, 214, 200), 0.42 * step(1.0, 0.9, lid) * under)
    head = mix(head, (255, 255, 252), 0.70 * (np.abs(lid - 1.03) < 0.04) * (d > 0.60) * under)
    head = mix(head, (132, 154, 158), 0.30 * (np.abs(lid - 1.11) < 0.026) * (d > 0.70) * under)
    # dusky smudge behind the corner of the mouth
    smudge, _ = paintkit.polyline_distance(d, y, [(0.49, 0.508), (0.54, 0.520), (0.58, 0.535)])
    head = mix(head, (130, 148, 158), 0.50 * step(0.036, 0.0, smudge) * step(0.68, 0.52, d) * sides)

    # Edge of the preopercle, the seam under the gill cover, and the free edge of the gill cover.
    edge = [(0.945, 0.850), (0.965, 0.740), (0.985, 0.630), (1.015, 0.530), (0.970, 0.450), (0.850, 0.405), (0.740, 0.400)]
    crease, _ = paintkit.polyline_distance(d, y, edge)
    behind = d > np.interp(y, [0.405, 0.45, 0.53, 0.63, 0.74, 0.85], [0.85, 0.97, 1.015, 0.985, 0.965, 0.945])
    head *= (1 - 0.11 * sides * ~behind * step(0.060, 0.008, crease) * (d > 0.74))[..., None]
    head = mix(head, (255, 255, 255), 0.70 * sides * behind * step(0.045, 0.015, crease) * (y < crown - 0.02))
    head = mix(head, (120, 142, 154), 0.70 * sides * (crease < 0.0062) * (y < crown - 0.03) * (y > 0.42))
    head = mix(head, (150, 166, 176), 0.50 * sides * (crease < 0.0062) * (y <= 0.42))
    head = mix(head, (255, 255, 255), 0.85 * (ring > GILL_RING - 0.12) * (y < crown) * (k < 6.7))
    head = mix(head, (124, 146, 158), 0.45 * (np.abs(ring - GILL_RING + 0.145) < 0.022) * (y < crown) * (k < 6.3))
    # a dark notch at the upper end of the gill slit
    head = mix(head, (50, 78, 80), 0.55 * (ring > GILL_RING - 0.10) * (np.abs(y - 0.850) < 0.035))

    # Upper jaw: a long pale bone with a thin line above it, widening to the back, and the dark cleft itself.
    cleft = mouth(d)
    jaw = (d < MOUTH_CORNER + 0.05) & (y > cleft - 0.02)
    bone = 0.026 + 0.05 * d
    head = mix(head, (244, 248, 250), 0.85 * jaw * (y < cleft + bone) * (d > 0.06))
    head = mix(head, (122, 144, 154), 0.60 * jaw * (np.abs(y - cleft - bone - 0.004) < 0.0055) * (d > 0.07))
    head = mix(head, (50, 54, 62), 0.86 * (d < MOUTH_CORNER + 0.025) * (y > cleft - 0.02) * (y < cleft + 0.0085))
    # nostril
    return mix(head, (62, 80, 84), 0.75 * (np.abs(d - 0.265) < 0.011) * (np.abs(y - 0.758) < 0.008))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(232, 238, 242), (242, 246, 250), (248, 251, 254), (254, 254, 255), (255, 255, 254)])
    colour = mix(colour, (138, 156, 168), 0.40 * (np.abs(k - 1.55) < 0.10) * step(0.10, 0.17, d))      # fold under the lower lip
    colour = mix(colour, (84, 96, 104), 0.70 * step(0.12, 0.045, d) * (k < 2.6))                          # dusky tip of the chin
    colour *= (1 + 0.03 * (noise(d * 14, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (74, 82, 92), 0.55 * (k < 1.14))


def paint_eye(attrs):
    """Very large: a black pupil of half its width in a pale iris with a brassy inner ring, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.95, -0.3, 0.35, 0.95], [(255, 255, 254), (250, 251, 250), (234, 236, 228), (166, 178, 168)])
    colour = np.where(((radius > 0.52) & (radius < 0.65))[..., None], (246, 222, 162), colour)
    colour = np.where((radius <= 0.53)[..., None], (8, 10, 16), colour)
    colour = np.where((radius > 0.92)[..., None], (66, 96, 100), colour)
    rim = ramp(high, [-1.2, -0.5, 0.35, 0.8], [(220, 232, 234), (186, 206, 208), (118, 152, 150), (36, 66, 70)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.028), np.abs(b - 0.030)) < 0.0125)[..., None], (250, 252, 252), colour)


THIN = 0.0046   # half the thickness of a drawn ray


def cut(m, dip=0.04):
    """Outline of a fin: slightly scalloped between its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal_1(m):
    """Smoky membrane between spines that are paler than it, dusky along the outer edge."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(104, 124, 126), (122, 142, 146), (92, 110, 116)])
    colour = mix(colour, (172, 188, 190), 0.70 * (m.ray < 0.0060))
    colour = mix(colour, (60, 78, 84), 0.70 * (m.position < 0.05) + 0.40 * (m.along > 0.93) * (m.position >= 0.05))
    return colour, cut(m, 0.10)


def paint_dorsal_2(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(96, 120, 102), (124, 138, 112), (92, 106, 94)])
    colour *= (1 - 0.18 * (m.ray < THIN))[..., None]
    return colour, cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(240, 245, 248), (220, 229, 235), (196, 208, 216)])
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    return colour, cut(m)


def paint_pelvic(m):
    """Whitish."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(226, 234, 238), (206, 217, 224), (184, 197, 206)])
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    return colour, cut(m, 0.05)


def paint_caudal(m):
    """Olive yellow inside the lobes, dusky along the outer and the hind edge and at the tips."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.6, 0.85, 1.0], [(142, 148, 96), (176, 176, 106), (168, 168, 104), (132, 136, 98), (88, 96, 82)])
    colour = mix(colour, (86, 96, 82), 0.75 * step(0.80, 0.93, outer))
    colour *= (1 - 0.17 * (m.ray < 0.0050) * step(0.10, 0.30, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Dusky at the root and along the leading edge, clear olive grey behind."""
    colour = ramp(m.position, [0.0, 0.25, 1.0], [(70, 88, 86), (134, 146, 126), (182, 190, 168)])
    colour = mix(colour, (52, 70, 70), 0.75 * step(0.34, 0.06, m.along))
    colour *= (1 - 0.16 * (m.ray < THIN) * step(0.10, 0.25, m.along))[..., None]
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
    for name, plain, size in (("mouth", (132, 108, 110), (PATCH, PATCH)), ("gills", (64, 78, 84), (PATCH, PATCH)), ("keel", (130, 134, 88), (16, 6))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    for name, root, tip in (("finlet_up", (70, 104, 92), (118, 132, 108)), ("finlet_down", (236, 242, 245), (196, 208, 214))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = mix(np.array(root, float), tip, step(0.0, 0.05, attrs[mask][:, 1])[:, None])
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

    # Never still: even at its slowest it beats its tail and carries itself on its spread pectoral fins.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.8, 40), ("tail", 4.6, 95), ("caudal_fin", 7.0, 150)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-30 + 6 * animkit.sine(phase, 2, l)), s * (6 + 5 * animkit.sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 2 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 1.2 * animkit.sine(phase, 1), 0, 0))
    fold_dorsal(idle, 10, 0.0)
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (-1.2 + 0.7 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: five narrow beats in two seconds. The front stays stiff, the stalk and the fin do the work.
    swim = animkit.Clip(0.4, 12)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.4, 40), ("tail", 8.6, 95), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * -10, sign * 4))
        swim.hold(f"pelvic_{side}", "rotation", (14, sign * 5, sign * 4))
    fold_dorsal(swim, 24, 0.02)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.167, 8)
    animkit.yaw_wave(dart, [("body", -2.0, 0), ("rear", 7.0, 40), ("tail", 14.0, 95), ("caudal_fin", 18.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 5, sign * -2))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 12, sign * 8))
    fold_dorsal(dart, 46, 0.09)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while.
    # The root is lowered so that the flank rests on the ground, and lifts when the fish arches the other way.
    flop = animkit.Clip(0.9, 27)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.14 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.33 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 - 12 * max(0.0, curl(phase)) * (s > 0)), 0))
    fold_dorsal(flop, 30, 0.04)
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
