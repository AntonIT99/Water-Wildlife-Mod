"""Roman seabream (Chrysoblephus laticeps): model, texture and animations.

    python tools/species/roman_seabream.py            writes the three asset files
    python tools/species/roman_seabream.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from a photograph of a living fish
exactly from the side, and the fins and marks are checked against other living ones: the body is 41 % of
the total length deep, the forehead steep and full, the tail stalk 13 % deep, the scales end at
84 % and the tail is forked to 95 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "roman_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 72        # texels per unit: a texel is about 0.9 millimetres of fish, a scale five texels long
EYE_DENSITY = 116
LENGTH = 5.60


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.370, 1.190, 0.110),
    (0.08, 1.490, 1.095, 0.168),
    (0.20, 1.640, 0.985, 0.222),
    (0.36, 1.820, 0.860, 0.278),
    (0.54, 1.990, 0.735, 0.326),
    (0.76, 2.150, 0.610, 0.372),
    (1.00, 2.300, 0.515, 0.408),
    (1.30, 2.440, 0.400, 0.442),
    (1.65, 2.530, 0.300, 0.466),
    (2.00, 2.550, 0.245, 0.472),
    (2.40, 2.500, 0.215, 0.462),
    (2.75, 2.405, 0.200, 0.436),
    (3.05, 2.300, 0.208, 0.402),
    (3.40, 2.125, 0.275, 0.345),
    (3.75, 1.835, 0.500, 0.270),
    (4.10, 1.590, 0.715, 0.196),
    (4.42, 1.510, 0.765, 0.142),
    (4.72, 1.545, 0.740, 0.088),
])
MOUTH_CORNER = 0.44
JOINTS = (3.05, 4.10, 4.72)       # body | rear | tail | caudal fin
AXIS = 1.142                      # height of the middle of the tail
DORSAL_START, ANAL_START = 1.60, 2.98
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a blunt ridge, the widest
# point lies above half height, and the belly is broad. Each of the seven facets looks another way.
BODY_SHAPE = [(0.33, 0.030), (0.66, 0.120), (0.90, 0.275), (1.00, 0.48), (0.91, 0.72), (0.59, 0.94)]
REAR_SHAPE = [(0.36, 0.035), (0.69, 0.13), (0.91, 0.29), (1.00, 0.49), (0.90, 0.71), (0.55, 0.93)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.030, 0.052, 0.038, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at half the height of the head at the tip, falling steeply to the
    corner below the front of the eye."""
    return 1.270 - d * (1.270 - 1.050) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.92 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.004, z(d)), (0.3 * w, m - 0.005, z(d)), (0, m - 0.005, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.13], [0.050, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    # In front of the eye the ring at the corner of the mouth leans forward, so that the whole eye finds
    # room on the flat cheek behind it.
    corner = section([0.31, 0.32, 0.33, 0.35, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER],
                     [(0.42, 0.016), (0.76, 0.042), (0.96, 0.088), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.94, 0.94, 0.93, 0.92, 0.94, 0.94, 0.80, 0.69], [(0.36, 0.024), (0.70, 0.080), (0.94, 0.180), (1.0, 0.66), (0.89, 0.85), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.60, 0.60, 0.60, 0.60, 0.66, 0.64, 0.58, 0.53], [(0.39, 0.02), (0.74, 0.068), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * 0.45
    gill = section([1.14, 1.14, 1.14, 1.17, 1.30, 1.24, 1.02, 0.86], [(0.34, 0.028), (0.68, 0.115), (0.92, 0.265), (1.0, 0.49), (0.91, 0.715), (0.55, 0.925)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.007, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.16, 0.19, 0.23, 0.27, 0.27, 0.23, 0.19, 0.16)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.08, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 1.425, z(0.028)), (0.084, 1.416, z(0.034)), (0.138, 1.390, z(0.052)), (0.167, mouth(0.08) + 0.110, z(0.083))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.18, [(0.45, 0.035), (0.80, 0.12), (0.97, 0.33)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.72, 1.72, 1.72, 1.72, 1.76, 1.78, 1.68, 1.55], BODY_SHAPE),
        section(2.38, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.42, REAR_SHAPE),
        section(3.76, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.42, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(d=0.552, y=1.652, radius=0.146)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.28    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (412, 2), "eye": (362, 2), "jaw": (362, 50), "mouth": (400, 50), "gills": (400, 60),
          "pectoral": (138, 205), "pelvic": (428, 210), "dorsal_1": (2, 203), "dorsal_2": (246, 182), "anal": (344, 158)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 10           # rays of the dorsal fin
SHARED = 9                      # the bones part behind this spine; both show its membrane, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """One long fin: low spines, the fourth and fifth highest, then a taller, rounded lobe of soft rays."""
    spines = [0.20, 0.34, 0.43, 0.47, 0.475, 0.465, 0.455, 0.445, 0.44, 0.44, 0.45]
    soft = [0.48, 0.52, 0.56, 0.59, 0.605, 0.605, 0.59, 0.56, 0.50, 0.40]
    bases = np.concatenate([np.linspace(DORSAL_START, 3.00, SPINES), np.linspace(3.10, 3.84, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 5, 11, 20], [22, 38, 45, 49, 86]))


def anal_rays():
    lengths = [0.18, 0.33, 0.43, 0.53, 0.575, 0.595, 0.60, 0.59, 0.57, 0.52, 0.43]
    bases = np.concatenate([[ANAL_START, 3.09, 3.20], np.linspace(3.31, 3.86, 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [40, 50, 80]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    shares = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), shares, [5.30, 5.320, 5.415, 5.500, 5.560, LENGTH + 0.02, 5.575])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), shares, [0, 0.135, 0.390, 0.740, 1.000, 1.135, 1.200])
    caudal = [((4.66 + 0.05 * (1 - abs(t)), AXIS + 0.375 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long and pointed: the upper rays reach over three times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.34, 0.50, 0.70, 0.92, 1.16, 1.30, 1.27])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-38, -13, -1, 2]))
        base = np.array([0.025 * t, 0.105 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.80, 0.27), (0.93, 0.19), (0.92, 0.05), (0.83, -0.09), (0.69, -0.20), (0.50, -0.26)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.08, -0.08, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    more = dict(pad=0.034)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 5, SHARED + 1], embed=0.09, **more),
        "dorsal_2": Fin(second, [0, 3, 6, 9, len(second) - 1], embed=0.09, **more),
        "anal": Fin(anal, [0, 2, 5, 8, 10], embed=0.09, **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.17, **more),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], embed=0.09, **more),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.09, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.398, 0.985, z(1.40)])
PECTORAL_ALONG = unit([0.29, 0.0, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.20, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.150, 0.330, z(1.60)])
PELVIC_ALONG = unit([0.30, -0.38, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.30, 0))
    body = model.bone("body", "root", (0, 1.30, z(2.05)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 1.02, z(0.46)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.1)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.6, z(0.25)), island="mouth")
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
    for index, mesh, narrow in ((FIRST_REAR, rear, 0.85), (FIRST_TAIL, tail, 0.76), (FIRST_CAUDAL, caudal, 0.70)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, 0.95, 1) + centre - (0, 0, 0.16), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if mesh is caudal else None):  # on the stalk the fin itself closes ridge and keel
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.040):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *below], d)
    chin = Loft([jaw_ring(0.012, 0.98, tongue=0.004), jaw_ring(0.10), jaw_ring(0.22), jaw_ring(MOUTH_CORNER + 0.02, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        centre = np.mean([chin.rings[i][1:], chin.rings[i + 1][1:]], axis=(0, 1)) * (0, 1, 1)     # the jaw slopes, so its middle does too
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=centre, island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.020)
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

    foot, rim, dome = circle(SOCKET, -0.010), circle(EYE_RIM, 0.020), circle(0.66, 0.044)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.035)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

WHITE = (253, 249, 244)
BLUE = (122, 176, 232)
BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.80, 1.00],
                 [(158, 50, 30), (182, 56, 30), (212, 66, 30), (232, 82, 32), (250, 102, 38), (254, 120, 44), (255, 134, 54), (252, 160, 92)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(160, 62, 36), (178, 70, 38), (202, 82, 42), (216, 92, 48), (226, 110, 66), (240, 172, 142), (249, 216, 196)])
SHOULDER = ([1.20, 1.60, 1.95, 2.20, 2.55], [(238, 198, 188), (230, 188, 186), (214, 162, 160), (190, 122, 116), (160, 82, 68)])
LATERAL_LINE = ([1.18, 1.40, 1.70, 2.00, 2.40, 2.80, 3.10, 3.40, 3.80, 4.10, 4.42, 4.72],
                [1.900, 2.010, 2.085, 2.100, 2.040, 1.890, 1.750, 1.580, 1.350, 1.235, 1.170, 1.150])
ROWS_ABOVE = 5      # rows of scales between the lateral line and the back
ROW = 0.098         # height of those below it at the shoulder
SCALE_LENGTH = 0.070
# The saddle, from the back downwards: at which height it reaches from where to where. It ends on the middle of the flank.
SADDLE = ([1.36, 1.44, 1.60, 1.90, 2.20, 2.50], [2.45, 2.42, 2.40, 2.37, 2.34, 2.31], [2.58, 2.65, 2.71, 2.77, 2.83, 2.88])
# The bar on the gill cover, in the same way; a tongue of it points at the eye, and the last line closes it above.
BAR = ([1.07, 1.20, 1.35, 1.50, 1.58, 1.70, 1.88, 1.91], [1.075, 1.015, 0.980, 0.955, 0.880, 0.950, 1.060, 1.100], [1.085, 1.140, 1.160, 1.155, 1.145, 1.125, 1.070, 1.040])


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.9, 2.9, 4.0], [1.0, 0.92, 0.70])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.09, 1.2, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def band(d, y, marks, soft):
    """How far a place lies inside a mark that is given by its front and hind edge at several heights."""
    heights, front, hind = marks
    inside = np.minimum(d - np.interp(y, heights, front), np.interp(y, heights, hind) - d)
    return step(-soft, soft, np.minimum(inside, np.minimum(y - heights[0], 1.0)))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    # The marks end with whole scales: their edges ask where the scale lies, not the texel.
    scale_d = (column + 0.5 - 0.5 * (number % 2)) * SCALE_LENGTH * 0.7 + d * 0.3 + 0.05 * (chance - 0.5)
    scale_y = y + 0.05 * (chance - 0.5)

    # Trunk: brick red back, bright orange flank.
    colour = ramp(t + 0.03 * (noise(d * 2.2, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    # shoulder: a silvery rose shield between gill cover and saddle, darker towards the back
    floor = np.interp(d, [1.15, 1.45, 1.75, 2.20], [1.42, 1.24, 1.26, 1.44])
    shield = step(-0.07, 0.07, scale_y - floor) * step(2.27, 2.17, scale_d + 0.03 * np.sin(y * 9))
    shield *= np.maximum(step(1.12, 1.46, scale_d + 0.10 * (chance - 0.5)), step(1.98, 1.84, scale_y))     # over the nape it begins scale by scale
    colour = mix(colour, ramp(y, *SHOULDER), 0.88 * shield)
    # white belly up to the lower flank, from the gill cover to the anal fin
    edge = np.interp(d, [0.9, 1.25, 1.6, 2.5, 3.05, 3.5, 3.9], [0.88, 0.72, 0.58, 0.52, 0.52, 0.58, 0.66])
    belly = step(0.07, -0.09, scale_y - edge) * step(4.15, 3.70, d)
    colour = mix(colour, ramp(y, [0.2, 0.5, 0.7], [(254, 243, 234), (252, 230, 214), (250, 212, 186)]), 0.94 * belly)

    # each scale: a bright middle and a darker hind edge
    scaled = step(0.99, 0.86, t) * step(4.75, 4.50, d) * (t > 0.02)
    colour *= (1 + scaled * (0.05 * step(0.80, 0.25, np.hypot((cx - 0.48) * 1.6, across)) + 0.05 * (chance - 0.5)))[..., None]
    rim = np.minimum(step(0.24, 0.05, np.abs(cx - 0.95 + 0.42 * across ** 2)) + 0.4 * step(0.80, 0.98, across), 1)
    strength = np.interp(t, [0.0, 0.35, 0.62, 0.86], [0.26, 0.24, 0.17, 0.05])
    colour = mix(colour, (170, 48, 22), scaled * strength * rim * (1 - 0.35 * shield) * (1 - 0.8 * belly))
    # silver specks on the scales of the shoulder
    colour = mix(colour, (250, 226, 220), (0.10 + 0.14 * chance) * scaled * shield * (across < 0.55) * (cx > 0.15) * (cx < 0.70) * step(1.70, 2.05, y))
    # warm yellow light on single scales of the lower flank
    colour = mix(colour, (255, 172, 62), scaled * 0.30 * (chance > 0.62) * (across < 0.6) * (cx < 0.8) * step(0.40, 0.55, t) * (1 - belly) * (1 - shield))

    # The saddle: white over the back and halfway down the flank, a redder margin before and behind it.
    saddle = band(scale_d, scale_y, SADDLE, 0.022)
    colour = mix(colour, (206, 62, 26), 0.45 * step(1.32, 1.50, y) * step(0.13, 0.0, np.abs(d - np.interp(y, SADDLE[0], SADDLE[1]) + 0.08)))
    colour = mix(colour, ramp(y, [1.3, 1.6, 2.5], [(250, 236, 226), WHITE, (246, 238, 234)]), 0.96 * saddle)
    colour = mix(colour, (222, 206, 204), 0.40 * saddle * rim * scaled)

    # lateral line: a thin row of dashes, one to a scale
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0085) & (d > 1.22) & (d < 4.70)
    colour = mix(colour, (142, 44, 26), (0.50 - 0.30 * saddle) * line * (cx < 0.75))
    # Form, painted softly and the same on both sides, because the game lights each facet flat: dark
    # along the ridge of the back, bright on the upper flank, a gentle turn before the pale belly.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.86, 0.94, 1.0, 1.04, 1.03, 1.0, 0.96, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(d * 2.8, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: orange all round, turning into the red of the fin
    colour = mix(colour, (240, 96, 36), 0.70 * step(3.95, 4.85, d))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.16 * (t < 0.0095) * (d > DORSAL_START) * (d < 3.90))[..., None]
    # shadow behind the gill cover, a dark red axil above the root of the pectoral fin, two pale blue scales over it
    colour *= (1 - 0.30 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    axil = np.hypot((d - 1.405) / 0.085, (y - 1.110 - 0.35 * (d - 1.405)) / 0.050)
    colour = mix(colour, (112, 22, 16), 0.80 * step(1.25, 0.70, axil))
    colour = mix(colour, (150, 188, 214), 0.70 * step(1.2, 0.8, np.hypot((d - 1.455) / 0.038, (y - 1.195) / 0.038)))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 0.9, GILL_RING - 0.1, ring) * step(0.32, 0.22, t)     # no seam: the scales of the back run on over the nape
    colour = np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)
    # blue spots in a row over the upper corner of the gill cover
    for at, size in (((1.165, 1.955), 0.044), ((1.110, 2.075), 0.032), ((1.050, 2.170), 0.026)):
        colour = mix(colour, BLUE, 0.88 * (np.hypot(d - at[0], (y - at[1]) * 0.8) < size))
    return colour


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Orange red with a smooth, paler snout; its shapes are the bones under the skin. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 8, block(t) * 13, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    # cheek and side of the snout: a paler, rosy orange that ends in a slanting line behind the eye
    slant = np.interp(y, [0.62, 0.85, 1.10, 1.30, 1.45, 1.60], [0.84, 0.78, 0.71, 0.66, 0.60, 0.48])
    cheek = step(0.03, -0.03, d - slant) * step(1.68, 1.48, y)
    head = mix(head, ramp(y, [0.60, 0.85, 1.10, 1.45], [(250, 218, 198), (248, 196, 162), (244, 156, 108), (236, 126, 70)]), 0.90 * cheek)
    # behind it the brick red band over the preopercle and the gill cover
    band_red = step(-0.03, 0.03, d - slant) * step(1.66, 1.50, y) * step(0.58, 0.72, y)
    head = mix(head, (188, 58, 28), 0.72 * band_red)
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.04, 1.0, 0.99, 0.97, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # Edge of the preopercle and swelling of the cheek: relief from soft light and shade.
    sides = step(0.95, 0.84, t)     # on the level throat a height says nothing about the place
    crease, _ = paintkit.polyline_distance(d, y, [(0.900, 1.50), (0.945, 1.32), (0.975, 1.12), (0.955, 0.92), (0.870, 0.76), (0.72, 0.68)])
    head *= (1 + sides * (0.08 * step(0.30, 0.05, np.hypot(d - 0.60, y - 1.18)) - 0.10 * step(0.085, 0.015, crease)))[..., None]
    head = mix(head, (132, 34, 20), 0.42 * sides * (crease < 0.0125))
    # scales on cheek and nape
    scale_row = np.floor(ys / 6.0)
    in_row = np.abs(ys / 6.0 - scale_row - 0.5) * 2
    scale_along = (xs + 0.5) / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.26, 0.06, np.abs(scale_along - np.floor(scale_along) - 0.90 + 0.42 * in_row ** 2))
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    scaly = sides * (away > 1.7) * np.maximum(step(0.74, 0.86, d) * (y > 1.45), band_red * (crease > 0.05))
    head = mix(head, (140, 40, 22), 0.20 * scaly * rim)

    # the white bar on the gill cover
    head = mix(head, (250, 244, 240), 0.96 * band(d + 0.03 * (noise(d * 30, y * 22, 21) - 0.5), y, BAR, 0.014))
    # hind edge of the gill cover: brick red, dark at the very rim, orange on the throat below
    head = mix(head, (196, 56, 26), 0.75 * step(GILL_RING - 0.50, GILL_RING - 0.36, ring) * (k > 3.2) * (k < 5.6) * (1 - band(d, y, BAR, 0.014)))
    head = mix(head, (128, 32, 18), 0.55 * step(GILL_RING - 0.14, GILL_RING - 0.04, ring) * (k > 3.1) * (k < 5.8))
    head *= (1 - 0.06 * step(0.88, 0.92, t) * step(0.60, 0.80, d) * ((t * 26) % 1 < 0.3))[..., None]

    # The narrow blue line from eye to eye across the forehead, and a blue-green glance under the eye.
    bridge, _ = paintkit.polyline_distance(d, y, [(0.420, 1.720), (0.340, 1.762), (0.285, 1.800)])
    head = mix(head, (112, 150, 226), 0.88 * (bridge < 0.021) * (y > 1.69) * (d < 0.45))
    below = np.hypot((d - 0.405) / 0.052, (y - 1.520 + 0.8 * (d - 0.405)) / 0.028)
    head = mix(head, (138, 176, 196), 0.75 * (below < 1.0))

    # Thick lips, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.08, 0.20, 0.31, 0.45], [0.110, 0.095, 0.072, 0.034])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.022) & (d < 0.452)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (y < cleft + height + 0.019))
    head = mix(head, (226, 134, 90), 0.88 * lip)
    head = mix(head, (244, 172, 132), 0.45 * lip * (y > cleft + 0.55 * height))
    head = mix(head, (150, 60, 36), 0.50 * fold)
    head = mix(head, (112, 34, 26), 0.80 * step(0.462, 0.405, d) * (y > cleft - 0.034) * (y < cleft + 0.0135))
    for at in ((0.318, 1.655), (0.362, 1.672)):
        head = mix(head, (92, 26, 18), 0.80 * (np.hypot(d - at[0], y - at[1]) < 0.0165))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 158, 118), (239, 172, 134), (243, 188, 156), (247, 206, 180), (250, 222, 202)])
    colour = mix(colour, (190, 104, 74), 0.42 * (np.abs(k - 1.62) < 0.10) * step(0.05, 0.10, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 8, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (140, 56, 40), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """A large dark pupil in a silvery white ring, orange red around it, one highlight; blue in front, where
    the line over the forehead begins."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.85], [(244, 128, 62), (236, 104, 46), (214, 78, 34)])
    colour = np.where((radius < 0.74)[..., None], ramp(b / EYE["radius"], [-0.7, 0.2, 0.7], [(252, 246, 236), (250, 236, 220), (240, 206, 180)]), colour)
    colour = np.where((radius <= 0.50)[..., None], (14, 12, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (150, 44, 24), colour)
    rim = ramp(b / EYE["radius"], [-1.3, 0.0, 1.3], [(228, 130, 84), (218, 98, 52), (190, 72, 38)])
    forward = np.hypot((a / EYE["radius"] + 1.10) / 0.30, (b / EYE["radius"] - 0.42) / 0.19) < 1
    rim = np.where(forward[..., None], (112, 150, 226), rim)
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.032)) < 0.0135)[..., None], (252, 250, 246), colour)
    return colour, radius <= SOCKET


RAY = 0.0082        # half the width of a fin ray, just over a texel in all


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: rosy lilac skin with a
    bluish white edge between the spines, orange red with a narrower pale edge behind them."""
    where = m.cell + m.across
    soft = where >= SPINES - 0.5
    spiny = ramp(m.along, [0.0, 0.40, 0.78, 1.0], [(214, 96, 66), (220, 138, 124), (222, 176, 182), (232, 222, 242)])
    lobe = ramp(m.along, [0.0, 0.40, 0.88, 1.0], [(228, 78, 34), (222, 82, 44), (208, 90, 72), (204, 124, 132)])
    colour = mix(spiny, lobe, step(SPINES - 3, SPINES + 1.5, where))
    # over the saddle the root of the fin is white like the body below it
    colour = mix(colour, (246, 228, 224), 0.65 * step(4.6, 5.6, where) * step(9.4, 8.4, where) * step(0.55, 0.15, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (178, 50, 26), RAY, 0.55, first=SPINES - 1), colour)
    colour = np.where((soft & (m.along > 0.93))[..., None], mix(colour, (222, 206, 236), 0.75), colour)
    thick = np.interp(m.along, [0, 1], [0.0175, 0.0100])
    spine = (m.ray < thick) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(206, 84, 54), (208, 108, 86), (226, 184, 188)]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 7, SPINES - 1], [0.42, 0.36, 0.26, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = np.where((~soft & ~spine & (m.along > limit - 0.13))[..., None], (222, 222, 248), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, thick)) & (m.along <= 1.03))


def paint_anal(m):
    """Pale at the root, orange red outside with a lilac gloss between the rays; three stout spines in front."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.88, 1.0], [(248, 206, 176), (238, 160, 124), (218, 108, 84), (202, 86, 74), (208, 140, 158)])
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (206, 140, 176), 0.35 * step(0.45, 0.70, noise(m.position * 22, m.along * 2, 15)) * step(0.25, 0.5, m.along))
    colour = rays_of(m, colour, (184, 66, 44), RAY, 0.50, first=3)
    front = (m.ray < 0.0145) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (246, 206, 190), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m):
    """Orange red, rosy between the rays, with a pale front edge along the spine."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(216, 126, 92), (196, 84, 60), (180, 62, 48), (164, 54, 48)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (142, 38, 30), RAY, 0.45, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.42))[..., None], (220, 150, 124), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m, rays):
    """Orange red like the stalk, rosier towards the hind margin and at the tips of the lobes."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(236, 88, 34), (232, 82, 36), (222, 78, 46), (202, 78, 66)])
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.45))
    colour = mix(colour, (180, 48, 28), 0.40 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, (208, 118, 128), 0.55 * step(0.16, 0.05, left))
    outer = np.minimum(m.position, 1 - m.position) * (len(rays) - 1) * m.gap         # distance from the upper or lower edge
    colour = mix(colour, (186, 48, 30), 0.45 * (outer < 0.05) * step(0.0, 0.2, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pectoral(m):
    """Orange red, dark at the root and along the upper edge, paler and rosier below."""
    where = (m.cell + m.across) / (m.count - 1)
    colour = ramp(where, [0.0, 0.25, 0.6, 1.0], [(204, 58, 28), (222, 78, 36), (232, 106, 64), (238, 142, 118)])
    colour *= np.interp(m.along, [0, 0.10, 0.4, 1.0], [0.72, 0.88, 1.0, 1.04])[..., None]
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (164, 40, 22), RAY, 0.48, branch=0.62)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (186, 92, 80)), ("gills", (96, 26, 20))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 4, 0, 31)
    beyond = (xs > np.nonzero(mask)[1].max() - 4) & paintkit.grow(mask, 3)
    alpha &= ~(beyond & ~mask)
    alpha &= ~(mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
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
    reach = JOINTS[0] - DORSAL_START
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.9 tail beats a second for one length. The deep front stays stiff and the drive
    # comes from the rear; the pectoral fins, half spread, give a little with every beat.
    swim = animkit.Clip(0.53, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.11, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 6, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 10))
    fold_dorsal(dart, 0.32, 0.20)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.83 + 0.40 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 4 * max(0.0, curl(phase))), 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.09)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
