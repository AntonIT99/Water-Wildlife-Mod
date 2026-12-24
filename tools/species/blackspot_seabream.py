"""Blackspot seabream (Pagellus bogaraveo): model, texture and animations.

    python tools/species/blackspot_seabream.py            writes the three asset files
    python tools/species/blackspot_seabream.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs from the side:
the scales end at 82 % of the total length, the tail is forked to 89 %, the body is 31 % of the total
length deep, the eye 9 % wide, and the snout before it only 6 % long. The forehead rises steeply from the
blunt snout in one even curve.

Fish on market stalls are faded or flushed red; the colours here are those of freshly caught ones.
Only the grown fish has the black spot on the shoulder; the slimmer young without it are not shown.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blackspot_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: a texel is about 0.8 millimetres of fish, a scale four texels long
EYE_DENSITY = 100
LENGTH = 5.12
THIN = 0.0068       # half the thickness of a soft ray, a good half texel
THICK = 0.0125      # and of a spine


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.915, 0.765, 0.078),
    (0.06, 1.058, 0.712, 0.130),
    (0.15, 1.190, 0.655, 0.180),
    (0.30, 1.322, 0.580, 0.232),
    (0.50, 1.428, 0.505, 0.276),
    (0.72, 1.520, 0.436, 0.311),
    (0.95, 1.600, 0.375, 0.337),
    (1.20, 1.690, 0.315, 0.354),
    (1.55, 1.778, 0.250, 0.369),
    (1.90, 1.800, 0.212, 0.371),
    (2.25, 1.762, 0.200, 0.361),
    (2.55, 1.686, 0.210, 0.340),
    (2.78, 1.598, 0.238, 0.314),
    (3.15, 1.420, 0.340, 0.254),
    (3.45, 1.270, 0.468, 0.200),
    (3.68, 1.162, 0.592, 0.158),
    (3.84, 1.106, 0.670, 0.131),
    (4.02, 1.080, 0.720, 0.101),
    (4.20, 1.096, 0.710, 0.058),
])
MOUTH_CORNER = 0.30
JOINTS = (2.78, 3.84, 4.20)       # body | rear | tail | caudal fin
AXIS = 0.903                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.33, 0.027), (0.67, 0.112), (0.91, 0.260), (1.00, 0.46), (0.91, 0.71), (0.58, 0.93)]
REAR_SHAPE = [(0.38, 0.04), (0.72, 0.14), (0.93, 0.29), (1.00, 0.47), (0.89, 0.69), (0.55, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.020, 0.032, 0.022, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth that slopes down towards its corner."""
    return 0.832 - d * (0.832 - 0.712) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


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
    ring[:, 2] += np.interp(d, [0.0, 0.10], [0.045, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.77, 0.060), (0.95, 0.140), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([1.02, 1.02, 1.015, 1.005, 0.99, 0.93, 0.81, 0.69], [(0.38, 0.025), (0.72, 0.085), (0.94, 0.200), (1.0, 0.68), (0.86, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.60, 0.60, 0.60, 0.60, 0.60, 0.57, 0.52, 0.47], [(0.40, 0.02), (0.75, 0.070), (0.95, 0.16), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.60 - MOUTH_CORNER) / (1.0 - MOUTH_CORNER)
    gill = section([1.31, 1.31, 1.305, 1.30, 1.375, 1.355, 1.17, 0.92], [(0.36, 0.03), (0.70, 0.112), (0.92, 0.262), (1.0, 0.47), (0.90, 0.69), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.11, 0.13, 0.16, 0.19, 0.19, 0.16, 0.13, 0.11)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.06, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.978, z(0.024)), (0.064, 0.970, z(0.029)), (0.106, 0.946, z(0.042)), (0.128, mouth(0.06) + 0.062, z(0.062))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.15, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.72, 1.72, 1.72, 1.73, 1.74, 1.75, 1.72, 1.66], BODY_SHAPE),
        section(2.26, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.32, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.02, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.520, y=1.078, radius=0.236)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.15    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (454, 2), "jaw": (454, 64), "mouth": (497, 64), "gills": (504, 64),
          "pectoral": (366, 126), "pelvic": (366, 180), "dorsal_1": (2, 168), "dorsal_2": (160, 164), "anal": (276, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 12           # rays of the dorsal fin
SHARED = 9                      # both parts show the membrane behind this ray, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.27, 0.41, 0.49, 0.505, 0.49, 0.47, 0.445, 0.42, 0.395, 0.37, 0.35, 0.335]
    soft = [0.33, 0.33, 0.33, 0.325, 0.32, 0.31, 0.30, 0.285, 0.265, 0.24, 0.21, 0.17]
    bases = np.concatenate([np.linspace(1.50, 3.00, SPINES), np.linspace(3.08, 3.74, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 23], [16, 28, 37, 47, 62]))


def anal_rays():
    lengths = [0.12, 0.20, 0.25, 0.285, 0.295, 0.295, 0.29, 0.282, 0.272, 0.26, 0.245, 0.228, 0.208, 0.185, 0.155]
    bases = np.concatenate([[2.93, 2.99, 3.05], np.linspace(3.11, 3.70, 12)])
    return lean(bases, lengths, np.interp(np.arange(15), [0, 3, 14], [36, 45, 66]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 21)
    knots = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), knots, [4.555, 4.575, 4.695, 4.890, 5.045, LENGTH + 0.045, 5.10])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), knots, [0, 0.080, 0.235, 0.450, 0.600, 0.668, 0.705])
    caudal = [((4.19 + 0.03 * (1 - abs(t)), AXIS + 0.176 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long and pointed: the upper rays reach five times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.19, 0.26, 0.38, 0.58, 0.92, 1.25, 1.36])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-22, -9, -1, 1]))
        base = np.array([0.018 * t, 0.075 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.60, 0.170), (0.75, 0.125), (0.71, 0.03), (0.62, -0.06), (0.51, -0.13), (0.39, -0.17)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.06, -0.06, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 4, 7, SHARED + 1]),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1]),
        "anal": Fin(anal, [0, 2, 8, 14]),
        "caudal": Fin(caudal, [0, 1, 3, 7, 10, 13, 17, 19, 20], embed=0.11),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], embed=0.055),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.055),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.336, 0.800, z(1.50)])
PECTORAL_ALONG = unit([0.25, -0.05, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.120, 0.262, z(1.66)])
PELVIC_ALONG = unit([0.22, -0.24, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(1.82)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.672, z(0.325)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.50)), z(1.50)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(2.93)), z(2.93)))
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
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.08)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.15, z(0.20)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.115), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):  # back and belly of the slender tail do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.028):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.012, 0.96, tongue=0.002), jaw_ring(0.07), jaw_ring(0.16), jaw_ring(0.33, 1.015) - (0, 0.010, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0115)
    return model, parts


def skin_at(loft, y, along):
    """How far out the right side of the head lies at a height and a z."""
    best = 0.0
    for a, b in zip(loft.rings[CORNER_RING - 1:GILL_RING], loft.rings[CORNER_RING:GILL_RING + 1]):
        for k in range(POINTS - 1):
            for corners in ((a[k], b[k], b[k + 1]), (a[k], b[k + 1], a[k + 1])):
                table = np.array([[p[1], p[2], 1.0] for p in corners]).T
                if abs(np.linalg.det(table)) < 1e-9:
                    continue
                share = np.linalg.solve(table, [y, along, 1.0])
                if share.min() > -1e-6:
                    best = max(best, float(share @ [p[0] for p in corners]))
    return best


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. It is so large
    that it reaches the bend of the forehead, so the rim of its socket runs down to the skin wherever that is.
    Returns a flat square that stands for the right one from afar."""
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

    foot, rim, dome = circle(SOCKET, 0.0), circle(EYE_RIM, 0.012), circle(0.62, 0.042)
    for point, _, _ in foot:
        point[0] = min(point[0], skin_at(loft, point[1], point[2])) - 0.010
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    corners = []
    for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1)):       # as wide as the iris; paint() fills the corners of its picture
        a, b = 0.82 * EYE["radius"] * a, 0.82 * EYE["radius"] * b
        corners.append((spot + a * back + b * up + 0.022 * normal, eye_corner + EYE_DENSITY * np.array([a, -b])))
    return corners


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SPOT = dict(d=1.545, y=1.315, length=0.200, height=0.140)     # the mark: centre and half axes
BLACK = (34, 26, 32)
SILVER = (250, 250, 253)    # scales that catch the light
GIRTH = [0.00, 0.08, 0.20, 0.32, 0.46, 0.62, 0.80, 1.00]
FLANK = [(142, 90, 88), (162, 108, 105), (194, 146, 143), (225, 191, 190), (242, 222, 224), (248, 236, 239), (251, 247, 249), (253, 252, 252)]
HEAD_GIRTH = [0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00]
HEAD = [(138, 84, 74), (158, 100, 87), (198, 150, 140), (234, 210, 207), (246, 232, 234), (250, 243, 246), (253, 250, 251)]
LATERAL_LINE = ([1.25, 1.50, 1.90, 2.35, 2.78, 3.20, 3.55, 3.84, 4.05, 4.20],
                [1.310, 1.395, 1.448, 1.422, 1.340, 1.205, 1.078, 0.980, 0.925, 0.908])
ROWS_ABOVE = 7      # rows of scales between the lateral line and the back
ROW = 0.052         # height of those below it at the shoulder
SCALE_LENGTH = 4 / DENSITY


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, nearly level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.7, 2.7, 3.85], [1.0, 0.90, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.60 * step(0.06, 0.83, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: greyish rose back, silver flank with a pink tinge, silvery white belly.
    colour = ramp(t + 0.030 * (noise(d * 3, t * 5, 8) - 0.5), GIRTH, FLANK)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.88, t) * step(4.18, 4.00, d) * (t > 0.03)
    # The sheen: patches of cool silver and of pink over the flank, whole groups of scales at a time.
    patch = noise(column * 0.14, number * 0.40, 9)
    sheen = step(0.24, 0.40, t) * step(0.90, 0.66, t) * step(4.1, 3.5, d)
    colour = mix(colour, (238, 242, 252), 0.50 * sheen * step(0.40, 0.75, patch))
    colour = mix(colour, (240, 196, 200), 0.34 * sheen * step(0.45, 0.18, patch))
    # Scales: a bright middle and a rosy grey hind edge.
    colour *= (1 + scaled * (0.030 * step(0.8, 0.2, np.hypot((cx - 0.45) * 1.6, across)) + 0.035 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.30, 0.12, np.abs(cx - 0.90 + 0.30 * across ** 2)), 0.5 * step(0.72, 0.98, across))
    colour = mix(colour, (140, 84, 88), scaled * np.interp(t, [0.0, 0.30, 0.62, 0.90], [0.24, 0.18, 0.10, 0.03]) * edge)
    glint = (chance > 0.66) * (across < 0.6) * (cx < 0.75)
    colour = mix(colour, SILVER, scaled * np.interp(t, [0.05, 0.20, 0.40, 0.90], [0.06, 0.16, 0.45, 0.45]) * glint)
    # faint lines along every second row of scales below the lateral line
    stripe = (number > 0) * (number < 14) * (number % 2 == 0) * step(0.62, 0.30, across)
    colour = mix(colour, (176, 142, 150), 0.30 * stripe * scaled * step(0.80, 0.62, t) * step(1.45, 1.75, d) * step(3.9, 3.4, d))
    # lateral line: dark all along, two texels wide, with the scales showing through
    height = y - np.interp(d, *LATERAL_LINE)
    behind = (d > 1.36) & (d < 4.22)
    colour = mix(colour, (104, 54, 54), np.where(cx < 0.75, 0.72, 0.50) * step(0.0200, 0.0115, np.abs(height)) * behind * np.interp(d, [3.6, 4.2], [1.0, 0.6]))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.88, 0.95, 1.0, 1.02, 1.02, 1.0, 0.975, 0.985, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 4, t * 7, 1) - 0.5))[..., None]
    # the stalk of the tail turns into the red of the fin
    colour = mix(colour, (226, 134, 108), 0.62 * step(3.80, 4.28, d) * step(1.05, 0.70, t))
    # the black spot on the shoulder: whole scales, dense in the middle, frayed at the edge
    centre = (column + 0.5 - 0.5 * (number % 2)) * SCALE_LENGTH
    way = np.hypot((0.5 * d + 0.5 * centre - SPOT["d"]) / SPOT["length"], (y - SPOT["y"]) / SPOT["height"])
    dark = step(1.16, 0.72, way + 0.40 * (chance - 0.5)) * (1 - 0.16 * edge) * (1 - 0.10 * glint)
    colour = mix(colour, (132, 88, 92), 0.45 * step(1.45, 1.0, way))
    colour = mix(colour, BLACK, 0.95 * dark)
    # a dark line where the dorsal fin stands
    colour *= (1 - 0.14 * (t < 0.018) * (d > 1.50) * (d < 3.78))[..., None]
    # shadow behind the gill cover, the dusky axil of the pectoral fin in bare pale skin
    colour *= (1 - 0.20 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    colour = mix(colour, (244, 222, 220), 0.60 * step(1.10, 0.75, np.hypot((d - 1.52) / 0.100, (y - 0.785) / 0.115)))
    colour = mix(colour, (150, 74, 66), 0.65 * step(1.20, 0.75, np.hypot((d - 1.525) / 0.060, (y - 0.875) / 0.026)))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 1.0, GILL_RING - 0.1, ring) * step(0.34, 0.26, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Coppery forehead and snout, silvery cheek; its shapes are the bones under the skin."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 10, block(t) * 13, 2)
    head = mix(ramp(t, HEAD_GIRTH, HEAD), ramp(t, GIRTH, FLANK), step(0.90, 1.30, d))    # no seam at the nape
    head = mix(head, (186, 122, 106), 0.50 * step(0.36, 0.08, d) * step(0.85, 0.40, t))     # the darker, bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.90, 0.96, 1.02, 1.0, 0.99, 0.97, 1.0])[..., None]
    head *= (1 + 0.05 * (fleck - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (190, 134, 126), 0.34 * step(1.55, 1.20, away))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.975, 1.28), (1.025, 1.08), (1.030, 0.86), (0.985, 0.68), (0.860, 0.555), (0.66, 0.525)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.520, 0.555, 0.68, 0.86, 1.08, 1.28], [0.66, 0.860, 0.985, 1.030, 1.025, 0.975])) & (y < 1.28)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.34) & (y < 1.0) & (y > 0.50)
    head = mix(head, (244, 243, 250), 0.55 * cheek * sides * step(0.26, 0.10, np.hypot(d - 0.80, (y - 0.74) * 1.1)))
    head *= (1 - 0.11 * cheek * sides * step(0.065, 0.010, cheek_line))[..., None]
    head = mix(head, (250, 249, 252), 0.55 * behind * sides * step(0.012, 0.032, cheek_line) * step(0.130, 0.055, cheek_line) * step(1.28, 1.0, y))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 6, block(y) * 7, 4)) * 3) / 3
    head = mix(head, (232, 234, 246), 0.45 * behind * sheen * step(1.28, 1.0, y))
    head = mix(head, (158, 100, 100), 0.46 * sides * (cheek_line < 0.0095) * step(1.28, 1.05, y))
    # scales on the cheek, the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 4.0 + 0.5 * (scale_row % 2)
    rim = (scale_along - np.floor(scale_along) > 0.70) & (np.abs(ys / 4.0 - scale_row - 0.5) < 0.4)
    head = mix(head, (150, 96, 98), 0.13 * rim * step(0.84, 0.92, d) * step(0.92, 0.82, t))
    # the hind edge of the gill cover: a pale skin with a dusky line before it
    width = np.interp(y, [0.42, 0.60, 0.85, 1.10, 1.26, 1.34], [0.0, 0.08, 0.13, 0.15, 0.10, 0.0])
    head = mix(head, (166, 108, 104), 0.45 * (ring > GILL_RING - width - 0.10) * (width > 0.02))
    head = mix(head, (246, 226, 222), 0.75 * (ring > GILL_RING - width * 0.75) * (width > 0.02))

    # Orange lips around the small, low mouth, a fold behind them that runs down with the upper jaw bone, two nostrils.
    cleft = mouth(d)
    height = np.interp(d, [0.06, 0.15, 0.25, 0.33], [0.062, 0.060, 0.050, 0.024])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.017) & (d < 0.33)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.16) | (y < cleft + height + 0.016))
    head = mix(head, (226, 134, 108), 0.88 * lip)
    head = mix(head, (240, 178, 154), 0.55 * lip * (y < cleft + 0.55 * height))
    head = mix(head, (138, 74, 64), 0.45 * fold)
    head = mix(head, (118, 42, 34), 0.85 * step(0.34, 0.295, d) * (y > cleft - 0.026) * (y < cleft + 0.0110))
    for at in ((0.170, 1.060), (0.222, 1.100)):
        head = mix(head, (80, 40, 40), 0.85 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.0135))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 168, 146), (238, 190, 176), (244, 222, 218), (249, 240, 241), (252, 248, 249)])
    colour = mix(colour, (176, 104, 90), 0.42 * (np.abs(k - 1.72) < 0.14) * step(0.04, 0.08, d))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 11, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (232, 176, 160), 0.70 * step(0.09, 0.02, d) * step(4.0, 2.4, k))      # the tip of the lip
    return mix(colour, (150, 60, 46), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Golden iris that turns coppery red towards its edge, a bright ring around the large pupil, one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.85], [(246, 212, 158), (246, 206, 140), (236, 184, 108), (210, 142, 74)])
    colour = mix(colour, (190, 84, 56), 0.78 * step(0.70, 0.94, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.585))[..., None], (253, 230, 160), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 13, 22), colour)
    colour = np.where((radius > 0.95)[..., None], (134, 66, 56), colour)
    rim = ramp(up, [-1.2, -0.4, 0.5, 1.2], [(238, 226, 226), (206, 178, 175), (184, 138, 129), (164, 108, 97)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.050), np.abs(b - 0.050)) < 0.0205)[..., None], (252, 252, 250), colour)


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the soft rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 5 / DENSITY)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: rose skin between
    pale spines, with an orange red margin all along."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(220, 158, 150), (238, 184, 174), (232, 142, 118)])
    soft = m.cell + m.across >= SPINES - 0.5
    colour *= (1 + 0.07 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.12 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (202, 112, 94), 0.45, first=SPINES - 1), colour)
    spine = (m.ray < THICK) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(242, 214, 208), (250, 230, 224), (222, 112, 84)]), colour)
    colour = mix(colour, (218, 82, 50), 0.70 * soft * step(0.80, 0.90, m.along))
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 8, SPINES - 1], [0.34, 0.28, 0.22, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (216, 80, 48), 0.72 * ~soft * ~spine * step(0.16, 0.07, limit - m.along))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, THICK)) & (m.along <= 1.04))


def paint_anal(m):
    """Pale rose with whitish rays, orange towards the edge."""
    colour = ramp(m.along, [0.0, 0.45, 0.80, 1.0], [(242, 212, 206), (244, 206, 196), (240, 180, 160), (230, 138, 108)])
    colour *= (1 + 0.06 * (noise(m.position * 34, m.along * 5, 11) - 0.5) - 0.08 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (252, 234, 228), 0.55, first=3)
    colour = np.where(((m.ray < THICK) & (m.cell + m.across < 2.5))[..., None], (250, 238, 236), colour)
    limit = 1 - np.where(m.cell < 3, 0.18, 0.05) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m):
    """Whitish rose with a white spine in front, a little orange in the middle."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(244, 220, 216), (244, 204, 194), (240, 182, 164), (242, 196, 182)])
    colour *= (1 + 0.05 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (224, 156, 136), 0.45, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.40))[..., None], (250, 236, 232), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_caudal(m, rays):
    """Red-orange, paler at the foot, deepest along the hind margin."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(232, 150, 130), (234, 128, 106), (228, 102, 80), (216, 78, 58)])
    colour *= (1 + 0.06 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5) & (m.gap > 5 / DENSITY))
    colour = mix(colour, (198, 74, 46), 0.38 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, (190, 46, 36), 0.60 * step(0.095, 0.035, left))
    colour, _ = paintkit.bleed(colour, m.inside, 3)      # the outermost rays lie half outside the fan: they take the colour beside them
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pectoral(m):
    """Clear reddish orange, stronger along the long upper rays."""
    colour = ramp(m.along, [0.0, 0.10, 0.45, 1.0], [(238, 170, 146), (246, 178, 150), (246, 162, 128), (240, 138, 100)])
    colour = mix(colour, (250, 214, 196), 0.55 * step(0.45, 0.95, m.position))
    colour *= (1 + 0.05 * (noise(m.position * 26, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (222, 118, 84), 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.016) & (m.cell + m.across < 0.45))[..., None], (228, 116, 78), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 92, 62)), ("gills", (150, 84, 80))):     # the inside of the mouth is orange in this species
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["eye"]        # the corners round the eye, which the square seen from afar shows, take the colour of the cheek
    box = np.s_[y:y + EYE_SIZE, x:x + EYE_SIZE]
    colour[box] = np.where(alpha[box][..., None], colour[box], (226, 190, 186))
    alpha[box] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_2"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rows_shown, columns_shown = np.nonzero(mask)
        box = np.s_[rows_shown.min():rows_shown.max() + 1, columns_shown.min():columns_shown.max() + 1]     # the rest of the texture costs time only
        mask, attrs = mask[box], attrs[box]
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 1.50
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one body length a second: two easy tail beats. The deep front stays stiff, the
    # drive comes from the tail; the long pectoral fins trail along the flanks.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 10.0, 105), ("caudal_fin", 14.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (1 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.17, 0.08)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 3.5, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 11, sign * 10))
    fold_dorsal(dart, 0.38, 0.20)
    dart.hold("anal_fin", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.575 + 0.27 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 4 * max(0.0, curl(phase))), 0))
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
