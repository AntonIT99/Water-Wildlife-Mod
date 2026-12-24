"""Zebra seabream (Diplodus cervinus): model, texture and animations.

    python tools/species/zebra_seabream.py            writes the three asset files
    python tools/species/zebra_seabream.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the lips to
the tips of the tail. Lengths below are `d`, units behind the tip of the lips; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the scales end at 80 % of the total length, the tail is forked to 91 %, the
body is 37 % of the total length deep and highest above the root of the pectoral fin, and the
forehead runs down in one steep, nearly straight line to a small, low mouth with very thick lips.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "zebra_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.74 millimetres of fish
EYE_DENSITY = 148
LENGTH = 5.12


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.060, 0.806, 0.552, 0.060),
    (0.100, 0.880, 0.532, 0.104),
    (0.170, 0.985, 0.516, 0.134),
    (0.256, 1.090, 0.498, 0.160),
    (0.410, 1.275, 0.472, 0.198),
    (0.512, 1.398, 0.454, 0.222),
    (0.768, 1.672, 0.388, 0.284),
    (1.024, 1.893, 0.322, 0.325),
    (1.280, 2.030, 0.262, 0.350),
    (1.536, 2.098, 0.222, 0.366),
    (1.792, 2.120, 0.202, 0.372),
    (2.048, 2.108, 0.200, 0.368),
    (2.304, 2.060, 0.200, 0.355),
    (2.560, 1.978, 0.202, 0.334),
    (2.816, 1.862, 0.212, 0.303),
    (3.072, 1.712, 0.244, 0.262),
    (3.328, 1.520, 0.356, 0.212),
    (3.584, 1.306, 0.522, 0.158),
    (3.700, 1.228, 0.590, 0.136),
    (3.840, 1.182, 0.632, 0.104),
    (4.070, 1.172, 0.638, 0.056),
])
MOUTH_CORNER = 0.41
JOINTS = (2.75, 3.70, 4.07)       # body | rear | tail | caudal fin
AXIS = 0.905                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# back is a narrow ridge, the widest point lies at half height and the belly is broad.
BODY_SHAPE = [(0.32, 0.030), (0.66, 0.125), (0.90, 0.285), (1.00, 0.49), (0.90, 0.72), (0.57, 0.935)]
REAR_SHAPE = [(0.35, 0.040), (0.70, 0.145), (0.92, 0.300), (1.00, 0.49), (0.90, 0.71), (0.56, 0.925)]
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
    """Height of the line where the jaws meet: it slopes down from the tip of the snout."""
    return 0.640 - d * (0.640 - 0.552) / MOUTH_CORNER


def percent(y):
    """Height in hundredths of the total length above the tip of the snout, as measured on the photographs."""
    return (y - 0.2) / 0.0512 - 11


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    return np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.018), (0.76, 0.065), (0.96, 0.150), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.98, 0.98, 0.97, 0.95, 0.95, 0.91, 0.80, 0.68], [(0.34, 0.022), (0.68, 0.085), (0.93, 0.205), (1.0, 0.70), (0.87, 0.85), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.64, 0.64, 0.64, 0.64, 0.64, 0.62, 0.57, 0.52], [(0.37, 0.020), (0.72, 0.075), (0.95, 0.18), (1.0, 0.7), (0.88, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.64 - MOUTH_CORNER) / (0.95 - MOUTH_CORNER)
    gill = section([1.10, 1.10, 1.105, 1.12, 1.175, 1.165, 1.03, 0.88], [(0.33, 0.03), (0.67, 0.115), (0.91, 0.27), (1.0, 0.50), (0.91, 0.72), (0.56, 0.925)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.11, 0.13, 0.17, 0.20, 0.20, 0.17, 0.13, 0.11)
    return [
        snout(0.06, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        snout(0.17, [(0.42, 0.040), (0.78, 0.15), (0.97, 0.40)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.60, 1.60, 1.60, 1.60, 1.61, 1.62, 1.56, 1.48], BODY_SHAPE),
        section(2.15, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.24, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.88, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.560, y=0.965, radius=0.118)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (362, 2), "eye": (464, 2), "jaw": (464, 52), "mouth": (500, 68), "gills": (500, 78), "lip_upper": (464, 92), "lip_lower": (464, 108),
          "pectoral": (366, 181), "pelvic": (370, 215), "dorsal_1": (2, 192), "dorsal_2": (262, 162), "anal": (158, 188)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 13           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them

# The lips are rolls of their own around the jaws, from the middle to the corner of the mouth: half
# width and `d` of their front, then how high they are.
LIP_UPPER = [(0.0, 0.0, 0.118), (0.076, 0.020, 0.114), (0.154, 0.140, 0.094), (0.210, 0.405, 0.036)]
LIP_LOWER = [(0.0, 0.028, 0.092), (0.070, 0.046, 0.090), (0.146, 0.160, 0.076), (0.207, 0.400, 0.032)]


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.20, 0.335, 0.425, 0.455, 0.455, 0.442, 0.425, 0.405, 0.388, 0.372, 0.360]
    soft = [0.358, 0.360, 0.362, 0.362, 0.360, 0.355, 0.347, 0.336, 0.321, 0.300, 0.272, 0.236, 0.190]
    bases = np.concatenate([np.linspace(1.34, 2.66, SPINES), np.linspace(2.75, 3.62, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 23], [14, 32, 42, 50, 70]))


def anal_rays():
    lengths = [0.13, 0.23, 0.285, 0.365, 0.385, 0.388, 0.382, 0.372, 0.358, 0.340, 0.318, 0.290, 0.255, 0.210]
    bases = np.concatenate([[2.93, 2.99, 3.05], np.linspace(3.11, 3.66, 11)])
    return lean(bases, lengths, np.interp(np.arange(14), [0, 3, 13], [34, 42, 68]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [4.64, 4.67, 4.78, 4.95, 5.06, LENGTH + 0.02, 5.10])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.10, 0.30, 0.59, 0.82, 0.930, 0.975])
    caudal = [((4.06 + 0.03 * (1 - abs(t)), AXIS + 0.245 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed, reaching the third bar
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.26, 0.42, 0.64, 0.87, 1.11, 1.26, 1.22])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 1]))
        base = np.array([0.020 * t, 0.078 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.60, 0.215), (0.79, 0.170), (0.80, 0.060), (0.74, -0.045), (0.63, -0.130), (0.49, -0.185)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.062, -0.062, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 9, SPINES]),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 8, 13]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.272, 0.655, z(1.375)])
PECTORAL_ALONG = unit([0.27, 0.13, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.125, 0.258, z(1.640)])
PELVIC_ALONG = unit([0.22, -0.37, 0.90])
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
    body = model.bone("body", "root", (0, 1.0, z(1.92)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.530, z(0.45)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.34)), z(1.34)))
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
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.1, z(0.25)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout, behind the upper lip.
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
        return np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below])
    chin = Loft([jaw_ring(0.09, 0.78, tongue=0.002), jaw_ring(0.18), jaw_ring(0.44, 1.012) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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

    add_lip(body, "lip_upper", LIP_UPPER, 1)
    add_lip(jaw, "lip_lower", LIP_LOWER, -1)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.015)
    return model, parts


def add_lip(mesh, name, path, up):
    """A lip: a roll of three facets around the jaw. `up` tells on which side of the mouth it lies. A
    painter gets the way along the lip and the way across it, 0 at the mouth and 1 at the fold behind the lip."""
    def across(x, d, height):
        inward = unit([-1, 0, 1.0 - 0.7 * min(1.0, d / 0.3)]) if x else np.array([0, 0, 1.0])
        points = []
        for share, depth in ((0.02, 0.036), (0.30, 0.0), (0.70, 0.002), (1.0, 0.046)):
            point = np.array([x, mouth(d) + up * share * height, z(d)]) + depth * inward
            point[0] = max(point[0], 0.0)
            points.append(point)
        return points

    lines, along = [across(*point) for point in path], 0.0
    x, y = LAYOUT[name]
    for a, b in zip(lines, lines[1:]):
        further = along + np.linalg.norm(np.subtract(b[1], a[1]))
        for k in range(3):
            corners = [(a[k], along, k), (b[k], further, k), (b[k + 1], further, k + 1), (a[k + 1], along, k + 1)]
            uvs = [(x + 1 + s * DENSITY, y + 1 + 4 * (3 - j if up > 0 else j)) for _, s, j in corners]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], uvs, inside=(0, mouth(0.3) + up * 0.05, z(0.30)),
                         island=name, attrs=[(s, j / 3) for _, s, j in corners], mirrored=side < 0)
        along = further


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

BLACK = (30, 26, 27)
SILVER_TO_BELLY = ([0.00, 0.06, 0.20, 0.40, 0.55, 0.70, 0.84, 1.00],
                   [(186, 182, 158), (212, 212, 198), (238, 241, 239), (241, 244, 245), (236, 235, 231), (220, 208, 187), (202, 186, 160), (208, 201, 188)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(150, 152, 142), (170, 174, 170), (194, 200, 202), (206, 212, 217), (214, 219, 224), (220, 224, 226), (226, 227, 225)])
LATERAL_LINE = ([1.18, 1.36, 1.54, 1.79, 2.05, 2.30, 2.56, 2.82, 3.07, 3.33, 3.58, 3.80, 4.07],
                [1.330, 1.400, 1.440, 1.462, 1.462, 1.440, 1.395, 1.330, 1.250, 1.155, 1.060, 0.980, 0.940])
ROWS_ABOVE = 7      # rows between the lateral line and the back
ROW = 0.108         # height of the rows below it at the shoulder
SCALE_LENGTH = 0.075

# The five bars. For each: heights in hundredths of the total length above the snout, and there the
# front and rear edge in hundredths of the total length behind it, read off photographs of five fish.
BARS = [
    ([-12, -5, 0, 5, 10, 15, 20, 26], [23.5, 23.6, 23.5, 22.8, 22.0, 20.8, 19.3, 17.6], [29.6, 30.6, 31.2, 31.2, 30.6, 29.4, 28.0, 26.4]),
    ([-11, -5, 0, 5, 10, 15, 20, 27], [41.5, 39.8, 38.3, 36.8, 35.5, 34.2, 33.0, 31.0], [49.6, 49.0, 48.4, 47.6, 46.8, 46.0, 45.2, 43.8]),
    ([-11, -5, 0, 5, 10, 15, 20, 26], [54.6, 53.8, 53.0, 52.6, 52.2, 51.7, 51.0, 49.8], [59.0, 61.2, 61.9, 62.2, 62.0, 61.2, 59.8, 57.0]),
    ([-11, -5, 0, 5, 10, 15, 20], [61.5, 64.6, 65.6, 65.8, 65.2, 64.0, 62.4], [64.0, 68.0, 69.3, 69.5, 68.7, 67.0, 65.0]),
    ([-6, 0, 5, 10, 14], [70.4, 71.2, 71.6, 71.2, 70.4], [76.4, 76.6, 76.8, 76.8, 76.6]),
]


def bars(d, y, d_scale, y_scale):
    """Strength 0..1 of the dark bars, and the same for a seam of a scale's width around them. Their edges
    follow the scales: each scale is dark or pale as a whole, softened by the place itself."""
    d, y, d_scale, y_scale = d / 0.0512, percent(y), d_scale / 0.0512, percent(y_scale)
    strength, seam = np.zeros_like(d), np.zeros_like(d)
    for number, (heights, front, rear) in enumerate(BARS):
        def depth(d, y):
            wave = 0.7 * (noise(y * 0.30, np.full_like(y, number * 7.0), 26) - 0.5)
            return np.minimum(d - np.interp(y, heights, front) - wave, np.interp(y, heights, rear) + wave - d)
        inside = 0.60 * depth(d, y) + 0.40 * depth(d_scale, y_scale)
        # the first bar ends at the root of the pectoral fin
        fade = step(-6.5, -1.0, y) if number == 0 else step(-10.5, -4.5, y + 1.1 * (d - 41.5)) if number == 1 else 1.0
        strength = np.maximum(strength, step(-0.45, 0.45, inside) * fade)
        seam = np.maximum(seam, step(-1.5, -0.2, inside) * fade)
    # a short wedge low between the second and third bar
    wedge = np.interp(y, [-11, -9, -4], [1.15, 0.95, 0.25])
    streak = step(wedge + 0.35, wedge - 0.35, np.abs(d - 51.6 - 0.10 * (y + 8))) * step(-3.0, -7.0, y) * step(-11.1, -10.0, y)
    return np.maximum(strength, 0.70 * streak), seam


def scales(d, ring, t):
    """The rows of scales: number of the row at a place, 0 at the lateral line and negative above it. They run
    parallel to the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.85, 2.70, 3.70], [1.0, 0.92, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.05, 0.75, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    high = percent(y)

    row = scales(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2) + 0.42 * across ** 2      # the free edge of a scale is round
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    d_scale = (column + 0.45 - 0.5 * (number % 2)) * SCALE_LENGTH
    y_scale = y + (row - number) * ROW * 0.75
    scaled = step(1.0, 0.90, t) * step(4.05, 3.85, d)
    rear_edge = step(0.76, 0.92, cx)                      # shaded, where the next scale begins
    centre = step(0.95, 0.35, np.hypot((cx - 0.42) * 1.7, across * 0.9))

    # The pale ground: silver above, a warm golden tinge low on the flank, a coppery sheen behind the pectoral fin.
    pale = ramp(t, *SILVER_TO_BELLY)
    copper = step(1.5, -4.0, high) * step(2.95, 1.75, d) * step(1.0, 0.90, t)
    pale = mix(pale, (150, 108, 68), 0.74 * copper)
    pale = mix(pale, (206, 158, 100), 0.42 * copper * centre * (chance > 0.35))
    pale *= (1 + scaled * (0.05 * centre - 0.11 * rear_edge + 0.05 * (chance - 0.5)))[..., None]
    pale = mix(pale, (246, 249, 249), 0.30 * scaled * (chance > 0.62) * centre * step(0.72, 0.5, t) * step(0.04, 0.12, t))
    pale *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.84, 1.0], [0.84, 0.93, 1.0, 1.03, 1.01, 0.98, 0.95, 0.98])[..., None]
    pale *= (1 + 0.04 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]

    # The bars: dark brown scales with a darker edge, more golden towards the nape, more coppery low down.
    dark = ramp(t, [0.0, 0.10, 0.35, 0.65, 0.85, 1.0], [(50, 42, 33), (62, 50, 38), (62, 49, 40), (64, 48, 39), (82, 59, 44), (104, 82, 66)])
    gold = step(1.95, 1.05, d) * step(6, 16, high)
    dark = mix(dark, (126, 102, 50), (0.24 + 0.46 * centre) * gold)
    dark = mix(dark, (98, 77, 58), 0.42 * scaled * centre * (0.5 + 0.8 * chance))
    dark = mix(dark, (34, 27, 25), 0.55 * scaled * rear_edge)
    dark *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.55, 0.80, 1.0], [0.88, 0.95, 1.02, 1.06, 1.0, 0.95, 1.0])[..., None]

    strength, seam = bars(d, y, d_scale, y_scale)
    pale = mix(pale, (150, 128, 78), 0.45 * seam * np.interp(high, [-6, 4, 14, 22], [0.45, 0.25, 0.7, 1.0]))   # brownish golden scales along the edges
    colour = mix(pale, dark, strength * np.interp(t, [0.84, 0.97], [1.0, 0.72]))

    # Lateral line: a thin row of dashes, one to a scale, pale on the bars and grey on the silver between.
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0062) & (d > 1.20) & (d < 4.09) & (cx < 0.70)
    colour = np.where(line[..., None], mix(mix(colour, (158, 156, 146), 0.55), mix(colour, (190, 166, 118), 0.62), strength), colour)
    # Behind the last bar the root of the tail fin is pale with a dusky shade in it.
    colour = mix(colour, (206, 201, 195), 0.65 * step(76.8, 78.5, d / 0.0512))
    colour = mix(colour, (126, 114, 106), 0.24 * step(1.5, 0.3, np.abs(d / 0.0512 - 80.6)))
    # a dark line where the fins stand on the body, and the reddish brown sheath of the anal fin
    colour *= (1 - 0.25 * (t < 0.020) * (d > 1.36) * (d < 3.70))[..., None]
    colour = mix(colour, (112, 74, 56), 0.70 * step(0.115, 0.05, y - np.interp(d, OUTLINE.at, OUTLINE.columns["bot"])) * step(2.92, 3.02, d) * step(3.76, 3.66, d))
    # shadow behind the gill cover, brownish skin around the root of the pectoral fin with a dark spot above
    colour *= (1 - 0.34 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.6))[..., None]
    root = np.hypot((d - 1.385) / 0.100, (y - 0.650) / 0.125)
    colour = mix(colour, (150, 118, 88), 0.55 * step(1.10, 0.80, root))
    spot = np.hypot((d - 1.400) / 0.080, (y - 0.745) / 0.050)
    colour = mix(colour, BLACK, 0.85 * step(1.20, 0.85, spot))
    head = paint_head(mask, y, d, k, ring, t, xs, ys, colour)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys, trunk):
    """Silver, brightest on the gill cover, with a dusky band from the forehead through the eye to the
    corner of the mouth. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 12, block(t) * 13, 2)
    high, far = percent(y), d / 0.0512
    head = ramp(t, *HEAD_TO_THROAT)
    # the pale bar between eye and first dark bar, golden on the nape
    head = mix(head, (228, 231, 230), 0.65 * step(13.0, 16.5, far) * step(0.0, 0.10, t))
    head = mix(head, (186, 164, 98), 0.62 * step(15.0, 21.0, high) * step(12.5, 16.0, far))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.02, 1.0, 0.99, 0.96, 1.0])[..., None]
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    # the snout: grey, with a cool gleam before the eye, darkest on its ridge
    head = mix(head, (132, 136, 142), 0.60 * step(10.5, 7.5, far) * step(-3.0, 1.0, high))
    head = mix(head, (92, 90, 92), 0.45 * step(0.24, 0.06, t) * step(12.0, 8.0, far))
    head = mix(head, (196, 200, 208), 0.45 * step(1.0, 0.35, np.hypot((far - 5.6) / 2.6, (high + 0.6) / 2.2)))
    # the band through the eye
    middle = np.interp(high, [-7, -4, 0, 4, 9, 14, 19], [11.8, 11.4, 11.0, 10.9, 11.0, 12.0, 14.4])
    wide = np.interp(high, [-7, -4, 0, 4, 9, 14, 19], [1.4, 2.1, 2.6, 3.1, 3.0, 2.6, 2.2])
    band = step(wide + 1.2, wide - 0.9, np.abs(far - middle) + 1.4 * (fleck - 0.5)) * step(-7.4, -4.6, high)
    head = mix(head, (64, 57, 54), 0.76 * band * np.interp(high, [-6, -2, 5, 12, 18], [0.8, 1.0, 1.0, 0.85, 0.60]))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.880, 1.24), (0.898, 1.02), (0.888, 0.78), (0.850, 0.600), (0.755, 0.500), (0.62, 0.475)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.475, 0.500, 0.600, 0.78, 1.02, 1.24], [0.62, 0.755, 0.850, 0.888, 0.898, 0.880])) & (y < 1.24)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.45) & (y < 1.05) & (y > 0.46)
    head *= (1 - 0.13 * cheek * sides * step(0.060, 0.009, cheek_line))[..., None]
    head = mix(head, (238, 241, 243), 0.45 * behind * sides * step(0.012, 0.03, cheek_line) * step(0.10, 0.04, cheek_line))
    head = mix(head, (122, 122, 126), 0.45 * sides * (cheek_line < 0.0100) * step(1.24, 1.08, y))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 7, block(y) * 8, 4)) * 3) / 3
    head = mix(head, (224, 208, 212), 0.40 * behind * sheen)      # a rosy gleam
    # scales on the gill cover, the nape and the rear of the cheek
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(0.72, 0.86, d) * step(0.92, 0.80, t) * (0.035 - 0.085 * rim))[..., None]
    # The first bar reaches onto the nape; the skin along the edge of the gill cover is black below.
    strength, _ = bars(d, y, d, y)
    head = mix(head, trunk, strength * step(8.5, 10.5, high))
    rim_width = np.interp(high, [-10, -7, -2, 3, 7, 10], [0.10, 0.17, 0.15, 0.12, 0.10, 0.0])
    head = mix(head, (46, 36, 33), 0.88 * (ring > GILL_RING - rim_width) * (high < 10) * (t < 0.95))
    head *= (1 - 0.06 * step(0.84, 0.88, t) * step(0.60, 0.74, d) * ((t * 26) % 1 < 0.3))[..., None]

    # Under the thick lips the skin has their colour, as the simpler skin seen from afar has no lips of its own.
    cleft = mouth(d)
    height = np.interp(d, [0.04, 0.10, 0.22, 0.40], [0.092, 0.088, 0.068, 0.024])
    front = (y > cleft - 0.013) & (d < 0.42)
    head = mix(head, (234, 224, 221), 0.92 * (front & (y < cleft + height)))
    head = mix(head, (84, 80, 84), 0.50 * (front & (y >= cleft + height) & (y < cleft + height + 0.024)))
    head = mix(head, (92, 76, 78), 0.8 * step(0.45, 0.415, d) * (y > cleft - 0.022) * (y < cleft + np.where(d < 0.12, 0.030, 0.0095)))
    for at in ((0.360, 1.045), (0.402, 1.078)):       # two nostrils before the eye
        head = mix(head, (46, 44, 47), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0130))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(196, 196, 198), (200, 201, 203), (216, 218, 218), (224, 225, 223)])
    below = mouth(d) - y - np.interp(d, *np.transpose(LIP_LOWER)[1:])
    colour = mix(colour, (112, 104, 108), 0.42 * step(0.030, 0.012, below) * (k < 2.8))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (98, 82, 84), 0.45 * (k < 1.09))


def paint_lip(attrs, upper):
    """Pale, fleshy, faintly rosy; darker towards the mouth and in the fold behind."""
    s, across = attrs[..., 0], attrs[..., 1]
    tone = (222, 211, 208) if upper else (214, 203, 201)
    colour = ramp(across, [0.0, 0.10, 0.26, 0.55, 0.80, 0.90, 1.0],
                  [(112, 92, 94), np.multiply(tone, 0.84), np.multiply(tone, 0.96), np.multiply(tone, 1.06), np.multiply(tone, 0.98), np.multiply(tone, 0.80), (118, 112, 116)])
    colour *= (1 + 0.06 * (noise(s * 26, across * 3, 9 + upper) - 0.5))[..., None]
    return mix(colour, (150, 140, 142), 0.45 * step(0.36, 0.47, s))


def paint_eye(attrs):
    """Copper iris, darker above, with a golden ring around the black pupil, one highlight; around it
    the raised rim of the socket in the dusk of the band that crosses it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(196, 142, 84), (190, 130, 72), (156, 102, 58), (104, 72, 48)])
    colour = mix(colour, (74, 54, 44), 0.55 * step(0.72, 0.92, radius))
    colour = np.where(((radius > 0.52) & (radius < 0.64))[..., None], (240, 200, 122), colour)
    colour = np.where((radius <= 0.52)[..., None], (13, 13, 19), colour)
    colour = np.where((radius > 0.94)[..., None], (44, 40, 42), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(112, 104, 100), (106, 99, 96), (98, 92, 89), (90, 85, 82)])
    rim = mix(rim, (142, 140, 142), 0.45 * step(0.5, 1.2, np.abs(a) / EYE["radius"]))
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0108)[..., None], (250, 250, 248), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky brown, with
    pale golden spines and a membrane cut in deeply behind each of them."""
    colour = ramp(m.along, [0.0, 0.45, 0.85, 1.0], [(104, 86, 66), (124, 104, 78), (100, 82, 64), (66, 54, 46)])
    colour *= (1 + 0.10 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.18 * step(0.14, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, (76, 60, 48), 0.0062, 0.60, first=SPINES), colour)
    spine = (m.ray < 0.0118) & (m.cell + m.across < SPINES - 0.5)
    # behind each spine the membrane falls away from its tip: the toothed edge of the front half
    notch = np.interp(m.cell, [0, 7, SPINES], [0.42, 0.30, 0.06])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (62, 50, 44), 0.60 * step(limit - 0.16, limit - 0.04, m.along))
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(178, 160, 122), (196, 178, 138), (150, 130, 98)]), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.0060, 0.0110)) & (m.along <= 1.04))


def paint_anal(m):
    """Reddish brown, nearly black along the edge, with darker rays and paler spines."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(118, 80, 60), (102, 67, 51), (66, 44, 38), (40, 30, 30)])
    colour *= (1 + 0.12 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (54, 37, 33), 0.0062, 0.55, first=3)
    front = (m.ray < 0.0110) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (156, 130, 108), colour)
    limit = 1 - np.where(m.cell < 3, 0.22, 0.04) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint_pelvic(m):
    """Dark brown to black, with a pale leading edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(122, 86, 64), (88, 58, 45), (60, 41, 36), (36, 28, 28)])
    colour *= (1 + 0.12 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (44, 31, 29), 0.0066, 0.60, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.36))[..., None], ramp(m.along, [0.0, 0.5, 1.0], [(206, 192, 176), (164, 142, 124), (92, 74, 66)]), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint_caudal(m):
    """Plain grey, pale at the root, a little darker towards the edge, with fine rays."""
    colour = ramp(m.along, [0.0, 0.22, 0.50, 0.85, 1.0], [(204, 199, 193), (178, 177, 177), (146, 149, 155), (126, 130, 138), (104, 107, 116)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0060) | ((np.abs(m.across - 0.5) * m.gap < 0.0060) & (m.along > 0.5))
    colour = np.where(lines[..., None], colour * (1 - 0.14 * step(0.10, 0.35, m.along))[..., None], colour)
    colour = mix(colour, (112, 112, 118), 0.40 * step(0.88, 1.0, outer))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint_pectoral(m):
    """Clear with a brownish tinge, the rays darker, and a dark spot at the upper end of the root."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(158, 134, 112), (178, 158, 140), (190, 176, 162), (196, 186, 176)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (142, 118, 102), 0.0062, 0.60, branch=0.62)
    colour = np.where(((m.ray < 0.0120) & (m.cell + m.across < 0.45))[..., None], (122, 100, 88), colour)
    colour = mix(colour, BLACK, 0.75 * step(0.13, 0.06, m.along) * step(0.62, 0.40, m.position))
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0060)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("lip_upper", lambda a: paint_lip(a, True)), ("lip_lower", lambda a: paint_lip(a, False)), ("eye", lambda a: paint_eye(a)[0])):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (128, 88, 86)), ("gills", (70, 56, 54))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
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
    reach = JOINTS[0] - 1.34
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
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-1 + 7 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.15, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 3, sign * -5))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 5, sign * 8))
    fold_dorsal(dart, 0.32, 0.16)
    dart.hold("anal_fin", "position", (0, 0.09, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.628 + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 5 * max(0.0, curl(phase))), 0))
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
