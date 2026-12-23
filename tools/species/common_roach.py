"""Common roach (Rutilus rutilus): model, texture and animations.

    python tools/species/common_roach.py            writes the three asset files
    python tools/species/common_roach.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the scales end at 80 % of the total length, the tail is forked to 88 %, the
body is 25 % of the total length deep, and the dorsal fin begins right above the pelvic fins, at 42 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_roach"
WIDTH, HEIGHT = 512, 256
DENSITY = 128       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 192
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.566, 0.500, 0.046),
    (0.030, 0.602, 0.462, 0.080),
    (0.078, 0.640, 0.428, 0.105),
    (0.160, 0.694, 0.388, 0.126),
    (0.245, 0.738, 0.352, 0.140),
    (0.400, 0.806, 0.310, 0.159),
    (0.560, 0.870, 0.273, 0.173),
    (0.640, 0.898, 0.255, 0.178),
    (0.800, 0.943, 0.226, 0.186),
    (0.950, 0.968, 0.208, 0.190),
    (1.150, 0.989, 0.200, 0.190),
    (1.340, 0.979, 0.205, 0.185),
    (1.600, 0.913, 0.236, 0.168),
    (1.840, 0.832, 0.287, 0.142),
    (2.080, 0.752, 0.357, 0.111),
    (2.280, 0.692, 0.398, 0.082),
    (2.460, 0.668, 0.396, 0.054),
    (2.600, 0.668, 0.396, 0.030),
])
MOUTH_CORNER = 0.078
JOINTS = (1.84, 2.28, 2.46)       # body | rear | tail | caudal fin
AXIS = 0.532                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face. The
# upper flank leans back enough to catch light from above, or the silver would turn grey.
BODY_SHAPE = [(0.33, 0.030), (0.64, 0.115), (0.855, 0.265), (1.00, 0.49), (0.91, 0.71), (0.57, 0.93)]
REAR_SHAPE = [(0.36, 0.038), (0.67, 0.135), (0.87, 0.285), (1.00, 0.50), (0.90, 0.71), (0.56, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.007, 0.016, 0.022, 0.015, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, sloping down only a little."""
    return 0.530 - d * (0.530 - 0.505) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.52 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.05], [0.022, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.015), (0.77, 0.055), (0.97, 0.135), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.40, 0.40, 0.40, 0.395, 0.385, 0.375, 0.33, 0.29], [(0.38, 0.022), (0.72, 0.075), (0.93, 0.175), (1.0, 0.62), (0.86, 0.80), (0.50, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.245, 0.245, 0.245, 0.245, 0.245, 0.24, 0.21, 0.19], [(0.40, 0.018), (0.75, 0.065), (0.95, 0.165), (1.0, 0.62), (0.88, 0.80), (0.50, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.245 - MOUTH_CORNER) / (0.39 - MOUTH_CORNER)
    gill = section([0.540, 0.540, 0.542, 0.572, 0.624, 0.624, 0.540, 0.44], [(0.35, 0.028), (0.68, 0.105), (0.89, 0.24), (1.0, 0.475), (0.90, 0.70), (0.55, 0.92)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.03, 0.065, 0.11, 0.14, 0.145, 0.115, 0.07, 0.03)
    return [
        snout(0.000, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(0.030, [(0.45, 0.05), (0.80, 0.18), (0.97, 0.46)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.94, 0.94, 0.94, 0.95, 0.96, 0.96, 0.92, 0.86], BODY_SHAPE),
        section(1.15, BODY_SHAPE),
        section(1.36, BODY_SHAPE),
        section(1.60, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.08, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 13, 14
EYE = dict(d=0.245, y=0.584, radius=0.075)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.25    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (346, 2), "eye": (468, 2), "jaw": (468, 46), "mouth": (482, 52), "gills": (492, 52),
          "dorsal": (2, 134), "anal": (106, 134), "pectoral": (182, 134), "pelvic": (262, 134)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 1.345, 1.805
ANAL_START, ANAL_END = 1.94, 2.245


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front, the last of them the longest of the fin.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.028], np.linspace(DORSAL_START + 0.058, DORSAL_END, 11)])
    dorsal = lean(bases, [0.15, 0.30, 0.45, 0.442, 0.398, 0.350, 0.308, 0.272, 0.243, 0.220, 0.202, 0.188, 0.176],
                  np.interp(np.arange(13), [0, 2, 12], [40, 43, 63]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.022], np.linspace(ANAL_START + 0.045, ANAL_END, 11)])
    anal = lean(bases, [0.10, 0.205, 0.315, 0.312, 0.284, 0.252, 0.222, 0.197, 0.177, 0.161, 0.149, 0.140, 0.132],
                np.interp(np.arange(13), [0, 2, 12], [36, 40, 62]), down=True)

    # Tail fin: deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0], [2.81, 2.855, 2.945, 3.04, 3.12, 3.180, LENGTH + 0.012, 3.175])
    wide = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0], [0, 0.022, 0.066, 0.130, 0.196, 0.254, 0.292, 0.316]) * np.where(spread < 0, 1.12, 1.0)
    caudal = [((2.47 + 0.03 * (1 - s), AXIS + 0.128 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # pointed, but shorter and rounder than in seabreams
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.15, 0.215, 0.29, 0.355, 0.41, 0.435, 0.405])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 3]))
        base = np.array([0.01 * t, 0.036 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.27, 0.098), (0.35, 0.098), (0.362, 0.060), (0.352, 0.020), (0.332, -0.018), (0.302, -0.052), (0.265, -0.080), (0.222, -0.098), (0.175, -0.104)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.034, -0.034, 9), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 12]),
        "anal": Fin(anal, [0, 2, 5, 12]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 3, 8], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.150, 0.372, z(0.660)])
PECTORAL_ALONG = unit([0.33, -0.10, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.070, 0.228, z(1.340)])
PELVIC_ALONG = unit([0.30, -0.40, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.58, 0))
    body = model.bone("body", "root", (0, 0.58, z(1.15)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.495, z(0.092)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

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
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.016):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.006, 0.96, tongue=0.002), jaw_ring(0.034), jaw_ring(0.090, 1.05) - (0, 0.004, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.492, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 3, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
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

    foot, rim, dome = circle(SOCKET, -0.006), circle(EYE_RIM, 0.009), circle(0.66, 0.022)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The silver is painted almost white: a flank that faces east or west shows less than half of it.
BACK_TO_BELLY = ([0.00, 0.08, 0.15, 0.22, 0.31, 0.42, 0.56, 0.76, 1.00],
                 [(44, 54, 50), (54, 68, 64), (84, 102, 100), (146, 165, 168), (204, 219, 226), (228, 239, 248), (240, 246, 254), (250, 251, 254), (255, 254, 252)])
NET = ([0.00, 0.08, 0.15, 0.22, 0.31, 0.42, 0.56, 0.76, 1.00],
       [(28, 36, 34), (30, 40, 40), (36, 50, 52), (52, 68, 72), (80, 96, 102), (120, 132, 140), (164, 170, 176), (206, 208, 210), (240, 240, 238)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.75, 3.12, 3.45, 4.0, 5.2, 7.0],
                  [(42, 50, 45), (46, 55, 48), (56, 65, 56), (78, 85, 74), (168, 170, 156), (208, 209, 198), (226, 226, 217), (242, 241, 235), (253, 252, 248)])
LATERAL_LINE = ([0.50, 0.60, 0.80, 1.00, 1.20, 1.50, 1.80, 2.10, 2.50],
                [0.660, 0.612, 0.535, 0.487, 0.466, 0.470, 0.494, 0.515, 0.530])
FIRST_SCALE = 0.56                              # where the lateral line starts
COLUMNS = ((10, 7), (22, 6), (10, 5))           # scales along it and their length in texels: 42, shorter towards the tail
ROW = ([0.6, 1.3, 1.9, 2.4], [0.066, 0.070, 0.060, 0.046])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, d, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    start = LAYOUT["skin"][0] + FIRST_SCALE * DENSITY
    x = xs - np.floor(start)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.select([place < COLUMNS[0][0], place < COLUMNS[0][0] + COLUMNS[1][0]], [COLUMNS[0][1], COLUMNS[1][1]], COLUMNS[-1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, d, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    colour = ramp(t, *BACK_TO_BELLY)
    # a cool shimmer above, a brassy one along the middle, both in large soft patches
    colour = mix(colour, (140, 190, 196), 0.18 * step(0.10, 0.22, t) * step(0.46, 0.30, t) * (0.5 + 0.5 * noise(d * 3, t * 4, 8)))
    colour = mix(colour, (250, 226, 206), 0.30 * step(0.36, 0.50, t) * step(0.78, 0.62, t) * noise(d * 2.6 + 3, t * 5, 9))
    # Each scale is a bright plate that darkens where it comes out from under the others, with a dark rear edge.
    dark = ramp(t, *NET)
    colour *= (1 + 0.07 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    colour = mix(colour, (255, 255, 255), 0.55 * step(0.35, 0.60, u) * step(0.45, 0.20, v) * step(0.10, 0.26, t) * step(0.85, 0.65, t))
    colour = mix(colour, dark, 0.34 * step(0.30, 0.05, u))
    colour = mix(colour, dark, 0.60 * (rim <= 1.0))
    # lateral line: one dark dot to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 1.0) & (j == 0) & (d > FIRST_SCALE + 0.05) & (d < 2.54)
    colour = mix(colour, (92, 94, 90), 0.52 * on_line * (rim > 1.6) * (rim < 3.7))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.84, 0.94, 1.0, 1.04, 1.02, 0.99, 0.94, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the yellowish skin at the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    root = np.hypot((d - 0.668) / 0.050, (y - 0.372) / 0.060)
    colour = mix(colour, (222, 190, 132), 0.55 * step(1.05, 0.8, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark crown, a silvery cheek and gill cover with a brassy tinge.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 17, block(t) * 13, 2)
    head = ramp(k + 0.35 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (84, 88, 74), 0.70 * step(0.20, 0.03, d) * (y > mouth(d) - 0.01))     # the darker snout
    head *= (1 + 0.09 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.392, 0.715), (0.404, 0.60), (0.396, 0.52), (0.372, 0.44), (0.322, 0.385), (0.25, 0.365)]
    crease, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.365, 0.385, 0.44, 0.52, 0.60, 0.715], [0.25, 0.322, 0.372, 0.396, 0.404, 0.392])) & (y < 0.735)
    cheek = ~behind & (d > 0.17) & (y < 0.60)
    head *= (1 + cheek * sides * (0.07 * step(0.10, 0.02, np.hypot(d - 0.315, (y - 0.47) * 1.1)) - 0.16 * step(0.034, 0.005, crease)))[..., None]
    fade = step(0.735, 0.66, y)
    head = mix(head, (255, 252, 240), 0.50 * fade * behind * sides * step(0.006, 0.016, crease) * step(0.055, 0.025, crease))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 11, block(y) * 11, 4)) * 3) / 3
    head = mix(head, (170, 192, 198), 0.32 * fade * behind * sheen * sides)
    head = mix(head, (206, 184, 132), 0.16 * behind * (1 - sheen) * step(0.42, 0.55, y))
    head = mix(head, (92, 90, 78), 0.66 * sides * (crease < 0.0055) * step(0.725, 0.68, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(0.385, 0.425), (0.47, 0.372), (0.56, 0.375)])
    head = mix(head, (150, 146, 130), 0.45 * (seam < 0.0050) * sides)
    # pale brassy skin along the free edge of the gill cover, folds of the throat
    head = mix(head, (196, 176, 134), 0.55 * (ring > GILL_RING - 0.13) * (k > 3.0) * (k < 6.7))
    head = mix(head, (124, 116, 94), 0.50 * (np.abs(ring - GILL_RING + 0.16) < 0.03) * (k > 3.0) * (k < 6.4))

    # Lips around a small mouth, a fold behind them, a nostril in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.03, 0.078, 0.10], [0.026, 0.016, 0.006])
    front = (y > cleft - 0.012) & (d < 0.098)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.008)
    head = mix(head, (168, 160, 138), 0.75 * lip)
    head = mix(head, (62, 64, 54), 0.55 * fold)
    head = mix(head, (70, 54, 52), 0.85 * (d < 0.090) * (y > cleft - 0.02) * (y < cleft + 0.0078))
    head = mix(head, (28, 30, 28), 0.85 * (np.abs(d - 0.122) < 0.0125) * (np.abs(y - 0.632) < 0.0085))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(186, 180, 158), (206, 201, 182), (222, 218, 202), (242, 239, 228), (250, 248, 241)])
    colour = mix(colour, (134, 128, 108), 0.40 * (np.abs(k - 1.62) < 0.14) * step(0.02, 0.04, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 20, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (96, 78, 72), 0.35 * (k < 1.12))


def paint_eye(attrs):
    """The mark that gives the fish its German name: an iris of orange and deep red, most intense above,
    paler and golden below, with a thin golden ring around the round pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.55, -0.1, 0.35, 0.9], [(226, 172, 84), (240, 152, 52), (244, 108, 30), (232, 62, 20), (196, 30, 14)])
    colour = mix(colour, (120, 22, 14), 0.50 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.47) & (radius < 0.57))[..., None], (255, 214, 104), colour)
    colour = np.where((radius <= 0.47)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (52, 44, 38), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(226, 222, 204), (196, 192, 172), (134, 134, 116), (66, 72, 62)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.0165), np.abs(b - 0.0165)) < 0.0075)[..., None], (250, 250, 246), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.0042   # half the thickness of a drawn ray


def cut(m, dip=0.04):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal(m):
    """Grey-brown and smoky, with a reddish glow at the base of the rear half and a darker front edge and tip."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(182, 146, 112), (178, 148, 116), (156, 134, 110), (122, 110, 96)])
    colour = mix(colour, (206, 122, 76), 0.45 * step(0.25, 0.7, m.position) * step(0.95, 0.2, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.22 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (96, 82, 68), THIN, 0.50, branch=0.66, first=3)
    colour = np.where(((m.ray < 0.0085) & (m.cell + m.across < 2.5))[..., None], (108, 98, 82), colour)
    return colour, cut(m)


def paint_anal(m):
    """Orange-red, strongest in the front half, paler and nearly clear behind."""
    colour = ramp(m.position, [0.0, 0.2, 0.55, 1.0], [(226, 74, 30), (232, 84, 34), (228, 118, 62), (224, 164, 118)])
    colour = mix(colour, (236, 188, 146), 0.45 * step(0.25, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (168, 52, 28), 0.50 * (m.ray < THIN))
    colour = np.where(((m.ray < 0.0080) & (m.cell + m.across < 2.4))[..., None], (240, 168, 118), colour)
    return colour, cut(m)


def paint_pelvic(m):
    """The reddest of the fins."""
    colour = ramp(m.position, [0.0, 0.3, 0.65, 1.0], [(204, 48, 26), (208, 58, 28), (214, 92, 48), (218, 142, 98)])
    colour = mix(colour, (240, 190, 150), 0.40 * step(0.22, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (164, 36, 22), THIN, 0.50, first=1)
    colour = np.where(((m.ray < 0.0080) & (m.cell == 0) & (m.across < 0.5))[..., None], (244, 176, 130), colour)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.84 * colour, cut(m, 0.05)


def paint_caudal(m):
    """Grey-brown with a reddish tint that grows towards the lower lobe, and a dusky rear edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 0.88, 1.0], [(176, 160, 126), (186, 158, 116), (192, 146, 102), (172, 128, 94), (128, 102, 84)])
    colour = mix(colour, (220, 110, 62), 0.42 * step(0.55, 0.05, m.position) * step(0.1, 0.5, m.along))
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (112, 98, 80), 0.50 * step(0.84, 0.98, outer))
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.26 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Pale yellowish orange, translucent."""
    colour = ramp(m.along, [0.0, 0.15, 0.5, 1.0], [(190, 142, 88), (194, 156, 104), (194, 168, 124), (190, 174, 144)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = mix(colour, (176, 140, 92), 0.40 * (m.ray < THIN) * step(0.10, 0.25, m.along))
    colour = np.where(((m.ray < 0.0085) & (m.cell + m.across < 0.45))[..., None], (150, 118, 78), colour)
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
    for name, plain in (("mouth", (128, 84, 80)), ("gills", (52, 46, 42))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.70 + 0.28 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.6, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 15 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. More supple than a seabream: the wave takes in the whole rear half.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 50), ("tail", 11.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 8, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.15, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 16.5, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 33, 0.03)
    dart.hold("anal_fin", "position", (0, 0.04, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.39 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
