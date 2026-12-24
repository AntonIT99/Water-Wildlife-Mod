"""Sharpsnout seabream (Diplodus puntazzo): model, texture and animations.

    python tools/species/sharpsnout_seabream.py            writes the three asset files
    python tools/species/sharpsnout_seabream.py --layout   writes a texture that shows the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the scales end at 80 % of the total length, the tail is forked to 90 %, the
body is 36 % of the total length deep, and the forehead sinks in before the eye to a drawn-out snout.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "sharpsnout_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 86        # texels per unit: a texel is about 0.73 millimetres of fish
EYE_DENSITY = 148
LENGTH = 4.48


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.826, 0.742, 0.042),
    (0.06, 0.884, 0.692, 0.080),
    (0.15, 0.938, 0.655, 0.112),
    (0.32, 1.060, 0.603, 0.158),
    (0.46, 1.192, 0.540, 0.190),
    (0.60, 1.332, 0.462, 0.220),
    (0.88, 1.552, 0.335, 0.266),
    (1.10, 1.672, 0.270, 0.292),
    (1.30, 1.748, 0.230, 0.306),
    (1.52, 1.795, 0.206, 0.314),
    (1.75, 1.812, 0.200, 0.314),
    (1.95, 1.806, 0.202, 0.306),
    (2.18, 1.775, 0.212, 0.292),
    (2.40, 1.715, 0.232, 0.272),
    (2.62, 1.620, 0.276, 0.244),
    (2.82, 1.500, 0.352, 0.208),
    (3.04, 1.325, 0.490, 0.162),
    (3.24, 1.165, 0.640, 0.116),
    (3.42, 1.085, 0.700, 0.078),
    (3.60, 1.080, 0.700, 0.044),
])
MOUTH_CORNER = 0.32
JOINTS = (2.40, 3.24, 3.60)       # body | rear | tail | caudal fin
AXIS = 0.89                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.36, 0.032), (0.70, 0.125), (0.92, 0.275), (1.00, 0.46), (0.88, 0.69), (0.55, 0.93)]
REAR_SHAPE = [(0.38, 0.04), (0.72, 0.14), (0.93, 0.29), (1.00, 0.47), (0.89, 0.69), (0.55, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.016, 0.028, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth below the tip of the snout that slopes down."""
    return 0.780 - d * (0.780 - 0.688) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.08], [0.028, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.014), (0.78, 0.050), (0.97, 0.120), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.90, 0.90, 0.89, 0.88, 0.88, 0.84, 0.73, 0.62], [(0.38, 0.022), (0.72, 0.075), (0.95, 0.175), (1.0, 0.70), (0.86, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.60, 0.60, 0.60, 0.60, 0.60, 0.57, 0.52, 0.46], [(0.40, 0.018), (0.75, 0.062), (0.96, 0.16), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.60 - MOUTH_CORNER) / (0.88 - MOUTH_CORNER)
    gill = section([1.17, 1.17, 1.165, 1.165, 1.18, 1.185, 1.01, 0.79], [(0.36, 0.03), (0.70, 0.115), (0.92, 0.27), (1.0, 0.47), (0.90, 0.69), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.11, 0.13, 0.17, 0.20, 0.20, 0.17, 0.13, 0.11)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.06, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.874, z(0.036)), (0.036, 0.869, z(0.040)), (0.062, 0.856, z(0.048)), (0.079, mouth(0.06) + 0.050, z(0.061))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.15, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.54, 1.54, 1.54, 1.54, 1.55, 1.56, 1.50, 1.42], BODY_SHAPE),
        section(1.96, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.82, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.42, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.590, y=1.030, radius=0.122)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (340, 2), "eye": (446, 2), "jaw": (446, 62), "mouth": (480, 64), "gills": (492, 64),
          "pectoral": (350, 152), "pelvic": (350, 202), "dorsal_1": (2, 184), "dorsal_2": (138, 175), "anal": (247, 178)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 14           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.14, 0.235, 0.300, 0.330, 0.338, 0.334, 0.324, 0.312, 0.300, 0.288, 0.278]
    soft = [0.274, 0.272, 0.27, 0.267, 0.264, 0.26, 0.255, 0.249, 0.242, 0.233, 0.222, 0.208, 0.19, 0.168]
    bases = np.concatenate([np.linspace(1.36, 2.33, SPINES), np.linspace(2.40, 3.22, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 24], [18, 38, 46, 52, 66]))


def anal_rays():
    lengths = [0.10, 0.175, 0.215, 0.25, 0.258, 0.26, 0.258, 0.254, 0.248, 0.241, 0.233, 0.223, 0.211, 0.196, 0.178]
    bases = np.concatenate([[2.60, 2.65, 2.70], np.linspace(2.75, 3.22, 12)])
    return lean(bases, lengths, np.interp(np.arange(15), [0, 3, 14], [40, 50, 68]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [4.03, 4.06, 4.16, 4.32, 4.43, LENGTH + 0.02, 4.47])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.08, 0.235, 0.465, 0.645, 0.730, 0.770])
    caudal = [((3.59 + 0.03 * (1 - abs(t)), AXIS + 0.186 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # short for a seabream, but pointed as in the others
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.20, 0.32, 0.47, 0.60, 0.73, 0.81, 0.77])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -9, 2]))
        base = np.array([0.017 * t, 0.064 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.50, 0.175), (0.64, 0.135), (0.64, 0.045), (0.59, -0.035), (0.50, -0.100), (0.39, -0.145)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.052, -0.052, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 9, SPINES]),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 8, 14]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.246, 0.665, z(1.262)])
PECTORAL_ALONG = unit([0.31, -0.09, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.100, 0.250, z(1.42)])
PELVIC_ALONG = unit([0.26, -0.29, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.0, 0))
    body = model.bone("body", "root", (0, 1.0, z(1.68)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.66, z(0.35)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.36)), z(1.36)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(2.60)), z(2.60)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.1, z(0.20)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):  # back and belly of the slender tail do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.022):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.010, 0.96, tongue=0.002), jaw_ring(0.07), jaw_ring(0.17), jaw_ring(0.345, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(np.mean([p[2] for p in points]) + LENGTH / 2) - 0.010, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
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

    foot, rim, dome = circle(SOCKET, -0.006), circle(EYE_RIM, 0.011), circle(0.66, 0.030)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.25, 0.02)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLACK = (24, 24, 29)
LINE = (138, 126, 98)      # the fine lines between the rows of scales
BAR = (52, 47, 42)
BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.00],
                 [(116, 121, 113), (154, 160, 150), (198, 204, 194), (224, 229, 222), (237, 241, 239), (242, 245, 245), (246, 247, 247), (249, 249, 247)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(104, 109, 100), (132, 138, 128), (172, 178, 170), (202, 209, 209), (220, 227, 232), (234, 238, 242), (246, 247, 246)])
LATERAL_LINE = ([1.05, 1.20, 1.40, 1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00, 3.24, 3.60],
                [1.180, 1.265, 1.345, 1.395, 1.405, 1.390, 1.355, 1.300, 1.235, 1.155, 1.065, 0.965, 0.893])
ROWS_ABOVE = 7      # lines between the lateral line and the back
ROW = 0.108         # distance of the lines below it at the shoulder
SCALE_LENGTH = 0.066

# The bars: place, strength, half width, and the height at which each has faded away. Strong and
# weak ones take turns; the first strong one runs down to the root of the pectoral fin, and before
# it a broad shade lies over the nape.
BARS = [(0.985, 0.90, 0.078, 0.98), (1.310, 1.00, 0.046, 0.56), (1.545, 0.64, 0.032, 0.86), (1.770, 1.00, 0.044, 0.46), (1.990, 0.64, 0.031, 0.76),
        (2.205, 0.98, 0.043, 0.46), (2.410, 0.62, 0.030, 0.72), (2.610, 0.95, 0.041, 0.48), (2.790, 0.58, 0.027, 0.70), (2.965, 0.82, 0.036, 0.56)]
# The band round the stalk of the tail, by girth: it lies over the back and ends short of the lower edge.
SADDLE_FRONT = ([0.0, 0.15, 0.35, 0.60, 0.80, 0.94], [3.130, 3.145, 3.165, 3.180, 3.205, 3.260])
SADDLE_REAR = ([0.0, 0.15, 0.35, 0.60, 0.80, 0.94], [3.430, 3.445, 3.455, 3.450, 3.425, 3.360])


def ragged(d, y, seed):
    """Irregular edges, as wide as a scale or two."""
    return 0.030 * (noise(d * 9, y * 17, seed) - 0.5) + 0.022 * (paintkit.cell_random(np.floor(d * 36), np.floor(y * 24), seed) - 0.5)


def saddle(d, y, t):
    """Strength 0..1 of the black blotch before the tail."""
    dark = step(-0.012, 0.016, d - np.interp(t, *SADDLE_FRONT) + ragged(d, y, 22)) * step(-0.012, 0.016, np.interp(t, *SADDLE_REAR) - d + ragged(d, y, 23))
    dark = dark * step(0.93, 0.87, t + 0.8 * ragged(d, y, 25))
    # scales show faintly in the black, or it would look like a hole
    return dark * (0.93 + 0.07 * paintkit.cell_random(np.floor(d * 26), np.floor(y * 26), 24))


def bars(d, y, t):
    """Strength 0..1 of the soft bars on the upper flank."""
    strength = np.zeros_like(d)
    for at, power, wide, end in BARS:
        middle = at + 0.018 * (noise(y * 6, np.full_like(y, at * 7), 26) - 0.5)
        beads = 0.016 * (paintkit.cell_random(np.floor(d / SCALE_LENGTH * 2), np.floor(y / ROW * 2), 27) - 0.5)
        across = step(wide + 0.026, wide - 0.012, np.abs(d - middle) + beads)
        strength = np.maximum(strength, power * across * step(end, end + 0.36, y))
    return strength * np.interp(t, [0.0, 0.05, 0.12], [0.55, 0.85, 1.0])


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it. The fine
    lines run between the rows: parallel to the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.6, 2.35, 3.24], [1.0, 0.92, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE, left=1, right=1) + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.05, 0.75, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: silver from back to belly, then the rows of scales with the fine lines between them.
    colour = ramp(t, *BACK_TO_BELLY)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 on the line
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.97, 0.80, t) * step(3.58, 3.40, d)
    # The silver: a cool sheen along the flank below the lateral line, bright scales strewn over it.
    colour = mix(colour, (226, 242, 250), 0.60 * step(0.24, 0.0, np.abs(t - 0.50 - 0.05 * (noise(d * 3, t * 2, 8) - 0.5))) * step(3.10, 2.60, d))
    colour *= (1 + scaled * (0.045 * step(0.75, 0.2, np.hypot((cx - 0.45) * 1.6, across)) - 0.028 * step(0.16, 0.04, np.abs(cx - 0.98 + 0.42 * across ** 2)) + 0.02 * (chance - 0.5)))[..., None]
    colour = mix(colour, (250, 252, 252), scaled * 0.24 * (chance > 0.74) * (across < 0.62) * step(0.08, 0.25, t))
    fade = np.interp(t, [0.0, 0.05, 0.45, 0.65, 0.80, 0.93], [0.4, 0.8, 0.75, 0.62, 0.36, 0.0]) * step(3.22, 2.95, d) * np.interp(d, [1.2, 1.4], [0.6, 1])
    faint = np.where(row < 0.5, 0.24, 0.32)     # only felt close up, or lines and bars would look woven
    colour = mix(colour, LINE, faint * fade * step(0.64, 0.92, across) * (0.80 + 0.20 * (cx < 0.7)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat: dark
    # along the ridge of the back, bright on the upper flank, a gentle turn before the pale belly.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.82, 0.92, 1.0, 1.04, 1.02, 0.99, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    colour = mix(colour, BAR, 0.80 * bars(d, y, t) * (1 - 0.16 * step(0.55, 0.85, across)))
    # lateral line: a thin row of pale dashes, one to a scale, with a hint of shadow below
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0060) & (d > 1.20) & (d < 3.62)
    colour = mix(colour, (250, 251, 246), 0.80 * line * (cx < 0.68))
    colour = mix(colour, (120, 122, 112), 0.30 * (height < -0.0060) * (height > -0.0165) * (d > 1.20) * (d < 3.20))
    # behind the band the root of the tail fin is pale with a tinge of yellow
    colour = mix(colour, (234, 226, 196), 0.75 * step(3.40, 3.52, d) * step(0.0, 0.2, t))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > 1.36) * (d < 3.24) - 0.06 * (t > 0.985) * (d > 2.60) * (d < 3.24))[..., None]
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with its black spot
    colour *= (1 - 0.30 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    root = np.hypot((d - 1.275) / 0.085, (y - 0.655) / 0.105)
    colour = mix(colour, (240, 240, 234), 0.6 * step(1.05, 0.85, root))
    colour = mix(colour, BLACK, saddle(d, y, t))
    spot = np.hypot((d - 1.275) / 0.076, (y - 0.765 - 0.25 * (d - 1.275)) / 0.064)
    colour = mix(colour, BLACK, 0.95 * step(1.12, 0.92, spot))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Silver without lines, olive grey on top; its shapes are the bones under the skin. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 13, block(t) * 13, 2)
    head = mix(ramp(t, *HEAD_TO_THROAT), ramp(t, *BACK_TO_BELLY), step(0.78, 1.14, d))    # no seam at the nape
    head = mix(head, (112, 118, 118), 0.45 * step(0.60, 0.10, d) * step(0.60, 0.30, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.86, 0.95, 1.03, 1.0, 0.99, 0.95, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    # a cool, faintly violet gleam on snout and cheek
    head = mix(head, (212, 216, 236), 0.38 * step(0.20, 0.34, t) * step(0.92, 0.74, t) * step(1.0, 0.75, d) * (0.7 + 0.6 * fleck))
    # an olive tinge on the bone below and before the eye
    head = mix(head, (184, 188, 150), 0.25 * step(1.0, 0.45, np.hypot((d - 0.46) / 0.22, (y - 0.89) / 0.12)) * (0.75 + 0.5 * fleck))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.915, 1.28), (0.932, 1.08), (0.926, 0.85), (0.890, 0.690), (0.79, 0.580), (0.63, 0.560)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.55, 0.580, 0.690, 0.85, 1.08, 1.28], [0.64, 0.79, 0.890, 0.926, 0.932, 0.915])) & (y < 1.28)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.36) & (y < 1.08) & (y > 0.55)
    head *= (1 + cheek * sides * (0.07 * step(0.20, 0.02, np.hypot(d - 0.72, (y - 0.77) * 1.2)) - 0.11 * step(0.060, 0.009, cheek_line)))[..., None]
    head = mix(head, (236, 241, 246), 0.45 * behind * sides * step(0.012, 0.03, cheek_line) * step(0.10, 0.04, cheek_line))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 7, block(y) * 8, 4)) * 3) / 3
    head = mix(head, (204, 220, 236), 0.42 * behind * sheen)
    head = mix(head, (132, 138, 144), 0.34 * sides * (cheek_line < 0.0100) * step(1.28, 1.12, y))
    # scales on the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(0.76, 0.92, d) * step(0.90, 0.80, t) * (0.03 - 0.07 * rim))[..., None]
    head = mix(head, BAR, 0.72 * bars(d, y, t))
    # pale membrane along the lower edge of the gill cover, the dark one at its upper corner, folds of the throat
    head = mix(head, (240, 240, 236), 0.55 * (ring > GILL_RING - 0.09) * (k > 5.0) * (k < 6.6))
    rim_width = np.interp(y, [0.74, 0.84, 0.95, 1.10], [0.05, 0.12, 0.13, 0.0])
    head = mix(head, (44, 42, 44), 0.88 * (ring > GILL_RING - rim_width) * (y > 0.74) * (y < 1.09))
    head *= (1 - 0.06 * step(0.84, 0.88, t) * step(0.52, 0.66, d) * ((t * 26) % 1 < 0.3))[..., None]

    # Thin pale lips around a small mouth, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.06, 0.15, 0.24, 0.32], [0.045, 0.036, 0.024, 0.011])   # a strip that narrows to the corner
    front = (y > cleft - 0.013) & (d < 0.34)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.012)
    head = mix(head, (222, 220, 222), 0.80 * lip)
    head = mix(head, (120, 124, 128), 0.42 * fold)
    head = mix(head, (92, 80, 84), 0.8 * step(0.35, 0.315, d) * (y > cleft - 0.022) * (y < cleft + 0.0095))
    for at in ((0.395, 1.040), (0.432, 1.070)):
        head = mix(head, (56, 58, 60), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0125))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(206, 205, 206), (206, 206, 208), (206, 211, 215), (230, 232, 233), (242, 243, 242)])
    colour = mix(colour, (122, 124, 136), 0.42 * (np.abs(k - 1.72) < 0.13) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (112, 98, 100), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Bronze iris, darker above, with a golden ring around the large black pupil, one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(196, 182, 150), (208, 194, 156), (190, 168, 122), (140, 118, 84)])
    colour = mix(colour, (134, 128, 114), 0.40 * step(0.72, 0.92, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.61))[..., None], (236, 206, 140), colour)
    colour = np.where((radius <= 0.50)[..., None], (13, 13, 18), colour)
    colour = np.where((radius > 0.94)[..., None], (82, 82, 82), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(214, 218, 220), (188, 194, 196), (158, 163, 158), (128, 133, 124)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0108)[..., None], (250, 250, 248), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: clear grey
    between pale pointed spines, with a black edge that grows broader on the soft rays."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(168, 168, 164), (174, 174, 172), (150, 150, 150)])
    colour *= (1 + 0.08 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.20 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, (198, 200, 196), 0.0060, 0.45, first=SPINES), colour)
    spine = (m.ray < 0.0110) & (m.cell + m.across < SPINES - 0.5)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 7, SPINES], [0.36, 0.26, 0.05])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    edge = np.interp(m.cell + m.across, [0, 6, SPINES, SPINES + 5], [0.10, 0.12, 0.20, 0.34])
    colour = mix(colour, (30, 30, 37), 0.90 * step(limit - edge - 0.06, limit - edge + 0.06, m.along))
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 0.9, 1.0], [(214, 216, 210), (222, 224, 220), (150, 150, 152), (70, 70, 76)]), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.0060, 0.0110)) & (m.along <= 1.04))


def paint_anal(m):
    """Pale at the base, black over the outer half, with a bluish white leading edge."""
    colour = ramp(m.along, [0.0, 0.28, 0.55, 1.0], [(176, 178, 180), (140, 142, 148), (52, 52, 62), (28, 28, 36)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (120, 124, 134), 0.0060, 0.30, first=3)
    front = (m.ray < 0.0100) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (206, 216, 226), colour)
    colour = mix(colour, (196, 214, 236), 0.85 * step(0.86, 0.93, m.along) * step(6.5, 3.5, m.cell + m.across))
    limit = 1 - np.where(m.cell < 3, 0.18, 0.04) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint_pelvic(m):
    """Blue grey, dark between the rays towards the tips; the spine and the first ray are bluish white."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(190, 196, 206), (142, 152, 176), (92, 102, 132), (58, 64, 90)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (162, 182, 222), 0.0065, 0.65, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.62))[..., None], ramp(m.along, [0.0, 0.5, 1.0], [(226, 230, 232), (206, 222, 240), (188, 210, 240)]), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint_caudal(m):
    """Pale with a tinge of yellow at the root and a broad black rear edge that runs out into the tips."""
    colour = ramp(m.along, [0.0, 0.25, 0.60], [(232, 224, 194), (222, 220, 206), (206, 210, 210)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0060) | ((np.abs(m.across - 0.5) * m.gap < 0.0060) & (m.along > 0.5))
    colour = np.where(lines[..., None], colour * (1 - 0.12 * step(0.15, 0.45, m.along))[..., None], colour)
    colour = mix(colour, (164, 168, 172), 0.45 * step(0.86, 1.0, outer))
    # the black reaches a little further in along the rays
    start = np.interp(outer, [0.0, 0.3, 0.7, 1.0], [0.56, 0.62, 0.72, 0.78]) - 0.05 * lines
    colour = mix(colour, (28, 29, 35), 0.94 * step(start - 0.02, start + 0.07, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint_pectoral(m):
    """Clear: close to the colour of the flank, so that it reads as translucent."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(206, 206, 196), (218, 221, 216), (224, 228, 226), (230, 233, 232)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (194, 199, 198), 0.0060, 0.6, branch=0.62)
    colour = np.where(((m.ray < 0.0115) & (m.cell + m.across < 0.45))[..., None], (172, 176, 174), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (120, 84, 84)), ("gills", (86, 82, 86))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(mask)
    beyond[:, int(np.nonzero(mask)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~mask)
    alpha &= ~(attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 1.36
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 15 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. The deep front stays stiff and the drive comes from the
    # rear; the pectoral fins row along with every beat.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 11.0, 105), ("caudal_fin", 15.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 8 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.12, 0.045)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.25, 0.12)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.685 + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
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
