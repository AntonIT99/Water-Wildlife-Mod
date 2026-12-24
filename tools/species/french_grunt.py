"""French grunt (Haemulon flavolineatum): model, texture and animations.

    python tools/species/french_grunt.py            writes the three asset files
    python tools/species/french_grunt.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the
tips of the tail. Outline, fins and the course of every stripe are measured on four fish seen from the
side, two of them in the water, in percent of the total length: `u` behind the tip of the snout, `v`
above the axis of the body. In units these are `d` behind the snout and `y` above the entity's origin.
The stripes above the lateral line run along the body, those below it climb backwards. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "french_grunt"
WIDTH, HEIGHT = 512, 256
DENSITY = 135       # texels per unit: a texel is just under half a millimetre of fish, a scale 5 of them
EYE_DENSITY = 180
LENGTH = 2.88
LONG = LENGTH / 100     # units per percent
AXIS = 0.555            # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


def percent(d, y):
    return d / LONG, (y - AXIS) / LONG


def place(points):
    return np.asarray(points, float) * LONG + (0, AXIS)


# Outline of head and trunk: height of back and belly in percent, half width in units. The nape rises
# steeply to a high arched back, the belly is much flatter.
STATIONS = [
    (0.0, 1.0, -1.7, 0.036),
    (1.5, 2.7, -2.8, 0.062),
    (3.5, 4.8, -4.0, 0.084),
    (6.0, 7.1, -5.3, 0.107),
    (10.0, 10.3, -6.9, 0.135),
    (15.0, 13.3, -8.4, 0.160),
    (20.0, 15.6, -9.7, 0.180),
    (25.0, 17.2, -10.8, 0.194),
    (30.0, 18.1, -11.7, 0.203),
    (35.0, 18.4, -12.2, 0.206),
    (40.0, 18.1, -12.3, 0.203),
    (45.0, 17.3, -12.1, 0.194),
    (50.0, 16.0, -11.6, 0.180),
    (55.0, 14.2, -10.7, 0.160),
    (60.0, 11.8, -9.3, 0.136),
    (65.0, 8.8, -7.4, 0.110),
    (70.0, 6.1, -5.5, 0.084),
    (75.0, 4.8, -4.6, 0.066),
    (80.0, 4.5, -4.4, 0.054),
    (84.0, 4.8, -4.7, 0.044),
]
OUTLINE = Profile(("top", "bot", "w"), [(u * LONG, AXIS + t * LONG, AXIS + b * LONG, w) for u, t, b, w in STATIONS])
MOUTH = (AXIS - 0.4 * LONG, 7.4 * LONG, AXIS - 3.7 * LONG)      # height of the cleft at the tip, then length and height of its corner
JOINTS = (53 * LONG, 73.5 * LONG, 84 * LONG)      # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.34, 0.030), (0.69, 0.125), (0.92, 0.285), (1.00, 0.49), (0.90, 0.73), (0.58, 0.940)]
REAR_SHAPE = [(0.38, 0.040), (0.72, 0.140), (0.94, 0.290), (1.00, 0.49), (0.90, 0.72), (0.57, 0.94)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.330), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.008, 0.016, 0.019, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, sloping down to below the front of the eye."""
    return MOUTH[0] - d * (MOUTH[0] - MOUTH[2]) / MOUTH[1]


def section(us, shape):
    """Half ring. Each point may sit at its own length, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(us, float) * LONG, (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides, back):
    """Half ring of the upper jaw. It ends at the mouth: its last three points are one, in the middle
    of the palate. `sides` gives three points as shares of the half width and of the height above the
    mouth, `back` how far the sides sweep back, which makes the lips round when seen from above."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[(0, m - 0.001, z(d))] * 3])
    ring[:, 2] += back * ring[:, 0] / w
    return ring


def rings():
    corner = section(7.4, [(0.42, 0.018), (0.77, 0.060), (0.95, 0.120), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH[1])
    cheek = section([17.4, 17.4, 17.4, 17.4, 17.4, 16.6, 14.4, 12.4], [(0.37, 0.025), (0.71, 0.085), (0.94, 0.190), (1.0, 0.66), (0.87, 0.84), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([11.8, 11.8, 11.8, 11.8, 11.8, 11.4, 10.4, 9.4], [(0.40, 0.02), (0.75, 0.075), (0.96, 0.2), (1.0, 0.66), (0.89, 0.84), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (11.8 - 7.4) / (17.4 - 7.4)
    gill = section([22.6, 22.6, 23.4, 24.8, 25.0, 23.2, 18.8, 15.4], [(0.35, 0.028), (0.69, 0.115), (0.93, 0.27), (1.0, 0.49), (0.90, 0.73), (0.57, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(84, TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.055, 0.065, 0.080, 0.095, 0.095, 0.080, 0.065, 0.055)
    return [
        snout(0.4 * LONG, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)], 0.018),
        snout(2.4 * LONG, [(0.44, 0.035), (0.80, 0.14), (0.97, 0.36)], 0.010),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34, 34, 34, 34, 34, 34, 33, 31.5], BODY_SHAPE),
        section(44, BODY_SHAPE),
        section(53, BODY_SHAPE),
        section(64, REAR_SHAPE),
        section(73.5, TAIL_SHAPE),
        section(84, TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=11.3 * LONG, y=AXIS + 3.6 * LONG, radius=0.102)
EYE_FOOT, EYE_TOP = 1.13, 0.76      # the dome stands on a slope between these shares of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_FOOT * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (356, 2), "dorsal": (2, 146), "anal": (206, 146), "pectoral": (290, 146),
          "pelvic": (290, 206), "eye": (440, 2), "jaw": (440, 52), "mouth": (490, 52), "gills": (490, 62)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 14           # rays of the dorsal fin


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright; all in percent."""
    rays = []
    for u, length, angle in zip(bases, np.asarray(lengths) * LONG, np.radians(angles)):
        d = u * LONG
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Twelve strong spines, the fourth the longest, then after a shallow notch a rounded soft part."""
    spines = [3.6, 6.8, 9.4, 10.6, 10.6, 10.1, 9.4, 8.6, 7.9, 7.3, 6.9, 6.7]
    soft = [7.2, 7.9, 8.4, 8.7, 8.8, 8.8, 8.7, 8.5, 8.2, 7.8, 7.3, 6.7, 6.0, 5.0]
    bases = np.concatenate([np.linspace(28.8, 53.4, SPINES), np.linspace(55.4, 70.6, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 3, 11, 18, 25], [34, 44, 50, 52, 64]))


def anal_rays():
    """Three spines, the second very strong, and eight soft rays."""
    lengths = [3.4, 8.6, 8.6, 9.8, 9.4, 8.6, 7.8, 7.0, 6.3, 5.7, 5.2]
    return lean([58.6, 59.8, 61.0, 62.2, 63.3, 64.4, 65.5, 66.6, 67.7, 68.8, 69.8], lengths, np.interp(np.arange(11), [0, 1, 3, 10], [44, 47, 50, 66]), down=True)


def caudal_fin():
    """Forked, the lobes pointed and the upper one a little longer."""
    spread = np.linspace(-1, 1, 19)
    away = np.abs(spread)
    far = np.interp(away, [0, 0.15, 0.4, 0.7, 0.88, 1.0], [92.6, 93.0, 95.2, 98.4, 100.0, 100.2]) - np.where(spread < 0, 1.4 * away, 0)
    wide = np.interp(away, [0, 0.15, 0.4, 0.7, 0.88, 1.0], [0, 1.8, 5.0, 9.2, 11.8, 13.6]) * np.sign(spread) * np.where(spread < 0, 1.0, 0.97)
    rays = [tuple(map(tuple, place([(83.6 + 1.0 * (1 - abs(t)), 4.5 * t), (d, v)]))) for t, d, v in zip(spread, far, wide)]
    return Fin(rays, [0, 5, 9, 13, 18], pad=0.014, embed=0.07)


def pectoral_fin():
    """Long and pointed: the upper rays reach more than twice as far as the lowest."""
    rays = []
    for t in np.linspace(1, -1, 14):
        length = LONG * np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.0, 7.0, 10.5, 14.5, 18.8, 21.4, 20.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -8, 3]))
        base = np.array([0.010 * t, 0.050 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return Fin(rays, [0, 4, 8, 13], pad=0.014, embed=0.03)


def pelvic_fin():
    tips = np.array([(14.6, 3.2), (16.2, 1.6), (15.4, -0.6), (13.6, -2.4), (11.4, -3.6), (8.8, -4.3)]) * LONG
    return Fin([((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.034, -0.034, 6), tips)], [0, 2, 5], pad=0.014, embed=0.04)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.182, AXIS - 1.2 * LONG, z(26.6 * LONG)])
PECTORAL_ALONG = unit([0.30, 0.07, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.14, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.068, AXIS - 10.9 * LONG, z(31.0 * LONG)])
PELVIC_ALONG = unit([0.26, -0.40, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [-0.55, 0.83, 0]), PELVIC_ALONG))       # the edge with the spine looks up and inwards


def envelope(points, cuts, room):
    """Heights of a line of straight pieces between `cuts` that passes above every point."""
    points = np.asarray(points, float)
    heights = np.interp(cuts, points[:, 0], points[:, 1]) + room
    for _ in range(40):
        over = points[:, 1] + room - np.interp(points[:, 0], cuts, heights)
        worst = int(np.argmax(np.where((points[:, 0] >= cuts[0]) & (points[:, 0] <= cuts[-1]), over, -1)))
        if over[worst] <= 1e-4:
            break
        i = int(np.clip(np.searchsorted(cuts, points[worst, 0]), 1, len(cuts) - 1))
        share = (points[worst, 0] - cuts[i - 1]) / (cuts[i] - cuts[i - 1])
        heights[i - 1] += over[worst] * (1 - share)
        heights[i] += over[worst] * share
    return heights


def dorsal_faces():
    """Slabs between upright cuts, one of them at the joint of body and rear, about which they turn: so
    no gap opens there. The front part reaches a little beyond it, for when the fin is folded."""
    tips = np.array([tip for _, tip in dorsal_rays()])
    order = np.argsort(tips[:, 0])
    tips, end = tips[order], tips[-1]
    last = tips[:, 0].max()
    joint = JOINTS[0]
    cuts = np.array([27.4 * LONG, 37 * LONG, 45 * LONG, joint, 62.5 * LONG, 71.6 * LONG, last + 0.012])
    dense = np.linspace(tips[0, 0], last, 200)
    high = envelope(np.stack([dense, np.interp(dense, tips[:, 0], tips[:, 1])], axis=1), cuts, 0.012)
    low = np.array([top(d) - 0.040 for d in cuts])
    low[6] = end[1] - 0.05
    high[6] = max(high[6], low[6] + 0.02)
    faces = [[(cuts[i], low[i]), (cuts[i + 1], low[i + 1]), (cuts[i + 1], high[i + 1]), (cuts[i], high[i])] for i in range(6)]
    beyond = joint + 0.02
    edge = [np.interp(beyond, cuts, low), np.interp(beyond, cuts, high)]
    return faces[:3], faces[3:], [[(joint, low[3]), (beyond, edge[0]), (beyond, edge[1]), (joint, high[3])]]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS + 0.08, 0))
    body = model.bone("body", "root", (0, AXIS + 0.08, z(1.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH[2] - 0.012, z(8.2 * LONG)))
    model.bone("dorsal_fin_1", "body", (0, float(top(28.8 * LONG)), z(28.8 * LONG)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(58.6 * LONG)), z(58.6 * LONG)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH[1])) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    girths = [np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])).sum() / LONG for ring in loft.rings]

    def around(attrs):
        return (*attrs, attrs[5] * girths[attrs[4]])

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the way round the girth from the middle of the back, in percent."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[around(a) for a in attrs], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), inside=(0, AXIS + 0.2, z(0.10)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[around((*tip[j], j, 0, loft.girth[0][j])) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the flank
    # when the joint bends. Back and belly lie on the hinge, where none opens.
    for index, mesh, some, narrow in ((FIRST_REAR, rear, [1, 2, 3, 4, 6], 0.90), (FIRST_TAIL, tail, [1, 2, 3, 4, 6], 0.75), (FIRST_CAUDAL, caudal, [2, 5], 0.72)):
        ring, flat = loft.rings[index][some], loft.flat[index][some]
        centre = np.array([0, loft.rings[index][:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.94, 1) + centre - (0, 0, 0.065)
        for k in range(len(some) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [uv + corner for uv in (flat[k] - (4, 0), flat[k], flat[k + 1], flat[k + 1] - (4, 0))], inside=centre, island="skin", mirrored=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((0, 2), (2, 5), (5, 7)):
        caudal.add([ring[j] * (side, 1, 1) for j, side in ((a, 1), (b, 1), (b, -1), (a, -1))], [flat[j] + corner for j in (a, b, b, a)], outward=(0, 0, 1),
                   island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, back=0.0):
        ring = np.array(chin_points(d, scale))
        ring[0, 1] += 0.003       # the lower lip covers the edge of the upper one, so that no slit stays open
        ring[:, 2] += back * ring[:, 0] / ring[0, 0]
        return ring
    chin = Loft([jaw_ring(0.4 * LONG, 0.98, 0.018), jaw_ring(2.4 * LONG, 1.01, 0.010), jaw_ring(8.0 * LONG, 1.03) - (0, 0.0035, 0)], DENSITY, anchor=0)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH[1])) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(0.08), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in ((0, 1), (1, 2)):
        jaw.add([chin.rings[i][0] * (side, 1, 1) - (0, 0.005, 0) for i, side in ((a, 1), (b, 1), (b, -1), (a, -1))], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 3)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in (0, 1, 2, 3)], mirrored=side < 0)
    jaw.add([chin.rings[0][j] * (side, 1, 1) for j, side in ((0, 1), (3, 1), (0, -1))], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 3, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins on the midline.
    def flat_part(mesh, name, faces, start, borrowed=False):
        for face in faces:
            mesh.add([(0, y, z(d)) for d, y in face], [start + (d * DENSITY, -y * DENSITY) for d, y in face], outward=(-1, 0, 0), island=name, attrs=face, mirrored=borrowed)

    front, hind, lap = dorsal_faces()
    every = np.concatenate([np.asarray(face) for face in front + hind])
    start = np.array(LAYOUT["dorsal"]) - np.floor([every[:, 0].min() * DENSITY, -every[:, 1].max() * DENSITY])
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", front, start)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", lap, start, borrowed=True)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", hind, start)
    parts = {"anal": Fin(anal_rays(), [0, 3, 6, 10], pad=0.012, embed=0.035), "caudal": caudal_fin(), "pectoral": pectoral_fin(), "pelvic": pelvic_fin()}
    for name, mesh in (("anal", model.mesh("anal_fin")), ("caudal", caudal)):
        parts[name].add_to(mesh, (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT[name], name, outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0145)
    # one face closes the tip of the snout, which add_far leaves open
    lip, chin_drop = tip[WIDEST], 0.4 * (loft.rings[CORNER_RING][-1, 1] - loft.rings[CORNER_RING][WIDEST, 1])
    model.far["body"].add([tip[0], lip, (0, lip[1] + chin_drop, lip[2]), lip * (-1, 1, 1)], [loft.flat[0][WIDEST] + corner + (1.5, -1.5)] * 4, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns
    a flat square that stands for the right one from afar."""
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

    foot, dome = circle(EYE_FOOT, -0.004), circle(EYE_TOP, 0.022)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    reach = 0.88 * EYE["radius"]
    return [(spot + a * back + b * up + 0.014 * normal, eye_corner + EYE_DENSITY * np.array([a, -b]))
            for a, b in ((reach, reach), (-reach, reach), (-reach, -reach), (reach, -reach))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

YELLOW = (255, 208, 22)
GOLD = (232, 168, 14)       # the same in the shade: the hind edge of a yellow scale
GIRTH = [0.0, 0.07, 0.18, 0.34, 0.55, 0.74, 0.88, 1.0]
SILVER = [(148, 186, 212), (164, 202, 226), (182, 220, 242), (194, 230, 250), (204, 236, 254), (220, 243, 255), (230, 245, 255), (240, 249, 255)]

# The yellow stripes: line through (u, v), then the half width along it (first, middle, last).
# Those on the back keep to a way round the girth, counted from its middle: (u, way) instead of (u, v).
BACK = [
    ([(7, 1.0), (16, 1.3), (30, 1.4), (50, 1.3), (66, 0.9)], (0.30, 0.46, 0.25)),
    ([(3.2, 2.0), (8, 3.0), (14, 3.9), (22, 4.3), (36, 4.3), (50, 4.0), (62, 3.3), (73, 2.3), (85, 1.9)], (0.35, 0.88, 0.45)),
]
LONGWAYS = [
    ([(8.8, 8.2), (14, 9.3), (19, 10.9), (25, 12.4), (31, 13.0), (37, 12.9), (44, 11.8), (52, 9.5), (60, 6.5), (68, 3.6), (76, 2.1), (85, 1.8)], (0.40, 1.15, 0.70)),
    ([(14.6, 6.8), (20, 7.9), (26, 8.9), (32, 9.5), (38, 9.3), (44, 8.2), (52, 5.9), (59, 3.4), (66, 1.1), (74, -0.4), (85, -0.8)], (0.45, 0.95, 0.60)),
]
DIAGONAL = [
    ([(25.6, 4.3), (29, 5.2), (32.5, 7.1), (35.5, 8.8)], (0.75, 0.92, 0.60)),
    ([(25.6, 1.5), (30, 2.2), (34, 4.2), (38, 6.9), (41.5, 8.2)], (0.75, 0.98, 0.60)),
    ([(28.0, -0.7), (33.5, 0.1), (38.5, 2.5), (43.5, 5.8), (47.5, 6.8)], (0.60, 0.98, 0.55)),
    ([(25.4, -3.4), (35, -2.5), (41, 0.0), (47, 3.6), (53, 5.1)], (0.50, 0.94, 0.50)),
    ([(24.6, -5.7), (36, -4.9), (43, -2.5), (50, 1.1), (58, 3.1)], (0.45, 0.86, 0.45)),
    ([(25.0, -7.8), (38, -6.9), (46, -4.7), (54, -1.1), (62, 1.0), (68, 0.4)], (0.40, 0.80, 0.40)),
    ([(30.0, -9.3), (40, -8.9), (49, -6.9), (57, -3.5), (65, -1.5), (76, -2.0)], (0.35, 0.70, 0.40)),
    ([(38.0, -10.7), (47, -9.7), (55, -7.2), (62, -4.7), (70, -3.4)], (0.30, 0.55, 0.30)),
]
# On the gill cover they break into dashes, on the cheek into spots.
HEAD_LINES = [
    ([(2.4, 2.0), (4.4, 3.8), (7.4, 6.4)], (0.30, 0.42, 0.35)),
    ([(3.4, 0.8), (5.4, 1.6), (7.2, 3.2)], (0.40, 0.50, 0.35)),
    ([(15.8, 5.0), (18, 4.5), (19.4, 5.2)], (0.45, 0.60, 0.55)), ([(20.6, 5.4), (22.6, 4.9), (24.4, 5.6)], (0.55, 0.60, 0.50)),
    ([(15.4, 2.3), (17.6, 1.4), (20.4, 2.2), (23.6, 1.8)], (0.45, 0.62, 0.50)),
    ([(14.4, -0.4), (16.6, -1.0)], (0.45, 0.50, 0.45)), ([(18.6, -0.6), (20.4, -1.2), (22.8, -0.7)], (0.50, 0.55, 0.45)),
]
HEAD_SPOTS = [(5.2, -1.2, 0.62), (7.6, -1.0, 0.62), (7.0, -2.7, 0.42), (9.8, -1.9, 0.62), (9.2, -3.6, 0.45), (11.6, -3.0, 0.52), (13.0, -1.7, 0.52), (13.8, -3.4, 0.50),
              (15.6, -2.8, 0.50), (12.2, -4.8, 0.42), (14.8, -5.0, 0.42), (19.0, -3.2, 0.52), (21.2, -3.0, 0.52), (20.2, -4.9, 0.45), (18.6, -6.0, 0.36)]
SCALE = 1.29        # length of a scale in percent: 5 texels


def smooth(line):
    """A stripe's height at every length, its corners rounded."""
    at, height = np.array(line, float).T
    us = np.linspace(at[0], at[-1], 200)
    vs = np.interp(us, at, height)
    reach = max(1, int(1.8 / (us[1] - us[0])))
    padded = np.concatenate([2 * vs[0] - vs[reach:0:-1], vs, 2 * vs[-1] - vs[-2:-reach - 2:-1]])
    return us, np.convolve(padded, np.ones(2 * reach + 1) / (2 * reach + 1), "valid")


def stripes(u, v, lines, toothed=True):
    """Strength 0..1 of the yellow. On the body a stripe follows the scales: it climbs from one to the next in small
    steps, and each scale bulges a little."""
    yellow = np.zeros(u.shape)
    column = np.floor(u / SCALE)
    bulge = 1 - np.abs(u / SCALE - column - 0.5) * 2
    at = u + 0.7 * ((column + 0.5) * SCALE - u) if toothed else u
    for number, (line, half) in enumerate(lines):
        us, vs = smooth(line)
        share = (u - us[0]) / (us[-1] - us[0])
        wide = np.interp(share, [0, 0.22, 0.60, 1], [half[0], half[1], half[1], half[2]])
        if toothed:
            wide = wide - 0.22 + 0.42 * bulge + 0.24 * (paintkit.cell_random(column, number, 41) - 0.5)
        slope = np.interp(u, us, np.gradient(vs, us))
        away = np.abs(v - np.interp(at, us, vs)) / np.sqrt(1 + slope ** 2)
        yellow = np.maximum(yellow, (share >= 0) * (share <= 1) * step(wide + 0.13, wide - 0.13, away))
    return yellow


def paint_skin(attrs):
    x, y, d, k, ring, t, down = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    u, v = percent(d, y)

    # Trunk: bright silver with a blue cast, white on the belly; each scale catches light on its front.
    colour = ramp(t, GIRTH, SILVER)
    row = np.floor(v / 1.45 + 0.03 * u)
    along = u / SCALE + 0.5 * (row % 2)
    cx, chance = along - np.floor(along), paintkit.cell_random(np.floor(along), row + 40, 5)
    scaled = step(0.96, 0.86, t) * step(86, 82, u)
    colour = mix(colour, (255, 255, 255), scaled * 0.30 * (cx < 0.45) * (0.4 + 0.6 * chance) * step(0.04, 0.2, t))
    colour = mix(colour, (142, 180, 212), scaled * 0.30 * (cx > 0.78) * step(0.80, 0.55, t))
    # a yellow breath over the lower flank, where the last stripes fade out
    colour = mix(colour, (255, 236, 150), 0.22 * step(0.60, 0.74, t) * step(0.93, 0.80, t) * step(26, 34, u))
    yellow = np.maximum(np.maximum(stripes(u, v, LONGWAYS), 0.94 * stripes(u, v, DIAGONAL)), 0.96 * stripes(u, down, BACK))
    bulge = 1 - np.abs(u / SCALE - np.floor(u / SCALE) - 0.5) * 2
    tone = mix(np.broadcast_to(np.array(YELLOW, float), colour.shape), GOLD, 0.42 * (bulge < 0.36) + 0.35 * step(0.20, 0.04, t))
    colour = mix(colour, tone, yellow)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.34, 0.55, 0.72, 0.84, 0.93, 1.0], [0.86, 0.93, 1.00, 1.02, 1.00, 0.97, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 7, t * 6, 1) - 0.5))[..., None]
    # stalk of the tail: into the colour of the fin
    colour = mix(colour, CAUDAL[0], 0.90 * step(80.5, 85.5, u + 0.4 * np.abs(v)))
    # where the fins stand on the body, and the shadow behind the gill cover
    colour *= (1 - 0.13 * (t < 0.022) * step(27, 30, u) * step(72, 69, u) - 0.06 * (t > 0.982) * step(57, 60, u) * step(71, 69, u))[..., None]
    colour *= (1 - 0.26 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 2.8) * (k < 6))[..., None]
    # the root of the pectoral fin
    root = np.hypot((u - 26.8) / 1.7, (v + 1.2) / 2.3)
    colour = mix(colour, (255, 218, 70), 0.75 * step(1.10, 0.80, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, y, k, ring, t, down), colour)


def paint_head(d, y, k, ring, t, down):
    """Pale blue, with wavy yellow lines that break into spots on the cheek."""
    u, v = percent(d, y)
    sides = step(0.94, 0.86, t)     # on the level throat a height says nothing about the place
    head = ramp(t, GIRTH, [(140, 172, 192), (158, 192, 212), (178, 214, 236), (190, 226, 248), (202, 234, 253), (218, 242, 255), (238, 249, 255), (246, 252, 255)])
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.90, 0.96, 1.01, 1.02, 1.00, 0.97, 1.0])[..., None]
    head *= (1 + 0.07 * (noise(d * 24, y * 24, 2) - 0.5))[..., None]
    # a dusky veil over snout and forehead
    head = mix(head, (124, 140, 128), 0.34 * step(0.26, 0.05, t) * step(20, 9, u))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(18.0, 5.2), (17.6, 1.5), (17.5, -2.6), (16.8, -5.2), (14.6, -6.9), (11.0, -6.6)]
    line, _ = paintkit.polyline_distance(u, v, edge)
    behind = (u > np.interp(v, [-6.9, -5.2, -2.6, 1.5, 5.2], [14.6, 16.8, 17.5, 17.6, 18.0])) & (v < 5.6)
    head *= (1 - sides * (0.10 * ~behind * step(1.3, 0.2, line) * (v < 5.0)))[..., None]
    head = mix(head, (255, 255, 255), 0.45 * sides * behind * step(1.3, 0.4, line))

    wave = 0.26 * np.sin(u * 1.9) + 0.22 * np.sin(u * 3.7 + v)
    yellow = np.maximum(stripes(u, v + wave * step(5, 9, u), HEAD_LINES, toothed=False), np.maximum(stripes(u, v + 0.5 * wave, LONGWAYS), stripes(u, down + 0.6 * wave, BACK)))
    for a, b, size in HEAD_SPOTS:
        yellow = np.maximum(yellow, 0.92 * step(size + 0.24, size - 0.16, np.hypot((u - a) * 0.80, (v - b) * 1.05)))
    head = mix(head, mix(np.broadcast_to(np.array(YELLOW, float), head.shape), GOLD, 0.45 * step(0.24, 0.05, t)), 0.94 * yellow * sides)
    head = mix(head, (124, 150, 166), 0.60 * sides * step(0.28, 0.16, line))
    # the yellow ring in which the eye stands
    round_eye = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (252, 208, 48), 0.90 * step(1.26, 1.16, round_eye))
    # pale edge of the gill cover, yellow above
    head = mix(head, (250, 252, 254), 0.70 * (ring > GILL_RING - 0.08) * (k > 3.4) * (k < 6.4))

    # Pale lips, a groove behind them, two nostrils.
    cleft = mouth(d)
    height = np.interp(u, [0.6, 2.4, 5.0, 7.4], [1.10, 1.05, 0.85, 0.45]) * LONG
    front = (y > cleft - 0.008) & (u < 7.9)
    lip = front & ((ring < 0.5) & (y < cleft + 0.052) | (y < cleft + height))
    fold = front & ~lip & (y < cleft + height + 0.0090)
    head = mix(head, (232, 236, 246), 0.90 * lip)
    head = mix(head, (118, 140, 158), 0.55 * fold)
    head = mix(head, (138, 92, 96), 0.80 * step(7.8, 7.0, u) * (y > cleft - 0.010) * (y < cleft + 0.0062))
    for a, b in ((6.3, 4.9), (7.2, 5.7)):
        head = mix(head, (62, 72, 78), 0.75 * (np.hypot(u - a, v - b) < 0.28))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0, 3.0], [(236, 238, 246), (226, 236, 246), (222, 236, 246), (240, 247, 251), (248, 251, 253)])
    colour = mix(colour, (146, 170, 188), 0.50 * (np.abs(k - 0.72) < 0.15) * step(0.02, 0.05, d))      # fold under the lower lip
    colour = mix(colour, (212, 236, 250), 0.85 * step(4.5, 8.0, d / LONG) * (k < 2))      # into the cheek behind it
    colour *= (1 + 0.05 * (noise(d * 24, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (138, 92, 96), 0.40 * (k < 0.10))


def paint_eye(attrs):
    """A big eye: black pupil in a thin golden ring, the iris silver above and below and blue across, with a dark rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.95, -0.55, -0.1, 0.35, 0.65, 0.95], [(196, 226, 238), (128, 196, 220), (72, 150, 190), (92, 164, 200), (210, 232, 242), (120, 140, 156)])
    colour = np.where((radius > 0.90)[..., None], ramp(high, [-1, 0, 1], [(84, 112, 126), (58, 80, 96), (44, 58, 70)]), colour)
    colour = np.where((radius > 1.01)[..., None], ramp(high, [-1.1, 0.0, 1.1], [(255, 216, 62), (246, 200, 40), (222, 176, 36)]), colour)
    colour = np.where((radius < 0.57)[..., None], (226, 196, 120), colour)
    colour = np.where((radius < 0.49)[..., None], (12, 14, 20), colour)
    return np.where((np.maximum(np.abs(a + 0.019), np.abs(b - 0.022)) < 0.0088)[..., None], (246, 250, 252), colour)


THIN = 0.0040   # half a ray, a little more than half a texel
RAY = (222, 164, 12)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


CAUDAL = [(250, 204, 32), (253, 208, 34), (244, 194, 26)]


def paint_dorsal(m):
    """Front part clear bluish white with yellow streaks behind pale spines and a yellow edge; soft part yellow."""
    position = m.cell + m.across
    soft = position >= SPINES - 1
    front = ramp(m.along, [0.0, 0.35, 0.70, 0.88, 1.0], [(236, 206, 84), (222, 232, 222), (226, 230, 196), (250, 212, 60), (246, 200, 34)])
    front = mix(front, (250, 208, 48), 0.60 * (np.abs(m.across - 0.42 - 0.2 * m.along) < 0.17) * (m.along > 0.12))
    back = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(244, 200, 48), (252, 214, 66), (253, 212, 48), (244, 194, 28)])
    colour = np.where(soft[..., None], rays_of(m, back, RAY, THIN, 0.45, first=SPINES), front)
    colour *= (1 + 0.05 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.08 * step(0.15, 0.0, m.along))[..., None]
    spine = (m.ray < 0.0052) & (position < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(246, 238, 196), (252, 240, 180), (250, 216, 90)]), colour)
    # behind each spine the membrane falls away from its tip: the jagged edge of the front part
    notch = np.interp(m.cell, [0, 5, SPINES - 1], [0.30, 0.22, 0.10])
    limit = np.where(soft, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    return colour, m.inside & ((m.along <= limit) | spine & (m.along <= 1.02))


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(250, 218, 96), (254, 212, 44), (246, 198, 24)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, THIN, 0.45, first=3)
    colour = np.where(((m.ray < 0.0062) & (m.cell + m.across < 2.5))[..., None], (253, 240, 176), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    """Yellow, with the bluish white edge that the spine gives it."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(248, 228, 140), (253, 216, 66), (252, 206, 34), (246, 198, 26)])
    colour *= (1 + 0.05 * (noise(m.position * 20, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, THIN, 0.45, first=1)
    colour = np.where((m.ray < 0.0125)[..., None] & (m.cell == 0)[..., None] & (m.across < 0.5)[..., None], (236, 246, 252), colour)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_caudal(m):
    """Plain yellow, a little paler in the middle, deeper along the outer rays."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], CAUDAL)
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (255, 224, 104), 0.40 * step(0.55, 0.15, outer) * step(0.05, 0.5, m.along))
    colour = mix(colour, (236, 180, 18), 0.40 * step(0.84, 1.0, outer))
    colour *= (1 + 0.05 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, THIN, 0.42, branch=0.45)
    return colour, m.inside & (m.along <= 1 - 0.025 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Clear in life: pale yellow, so that it reads as a veil and not as a plate."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(250, 210, 70), (252, 222, 104), (250, 230, 148), (246, 236, 184)])
    colour *= (1 + 0.04 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (236, 200, 84), THIN, 0.45, branch=0.62)
    return colour, m.inside & (m.along <= 1 - 0.04 * (1 - np.abs(2 * m.across - 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_jaw(attrs)[mask], True
    for name, plain in (("mouth", (222, 78, 54)), ("gills", (112, 134, 150))):       # the red mouth of the grunts
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    # what the square eye of the far version shows beside the round one
    x, y = LAYOUT["eye"]
    box = np.zeros_like(mask)
    box[y:y + EYE_SIZE, x:x + EYE_SIZE] = True
    colour[box & ~mask], alpha[box & ~mask] = (236, 206, 90), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 3, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    painters = {"dorsal": (paint_dorsal, dorsal_rays()), "anal": (paint_anal, parts["anal"].rays), "pectoral": (paint_pectoral, parts["pectoral"].rays),
                "caudal": (paint_caudal, parts["caudal"].rays), "pelvic": (paint_pelvic, parts["pelvic"].rays)}
    for name, (painter, rays) in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, amount):
    """Lays the dorsal fin down: its height shrinks by `amount`. Behind the joint its base slopes down
    with the back, so that part is turned until the flattened base lies on the back again."""
    height = 1 - amount
    start = 28.8 * LONG
    rise = float((top(JOINTS[0]) - top(start)) / (JOINTS[0] - start))       # of the back below the front part
    lift = np.degrees(np.arctan(rise * height) - np.arctan(rise))
    slope = float((top(JOINTS[0]) - top(70 * LONG)) / (70 * LONG - JOINTS[0]))
    turn = np.degrees(np.arctan(slope) - np.arctan(slope * height))
    clip.hold("dorsal_fin_1", "scale", (1, height, 1)).hold("dorsal_fin_1", "rotation", (-float(lift), 0, 0))
    clip.hold("dorsal_fin_2", "scale", (1, height, 1)).hold("dorsal_fin_2", "rotation", (-float(turn), 0, 0))


def animations():
    clips = {}

    # Drifting in the daytime shoal beside the coral, nearly still: the pectoral fins scull in turn.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.4, 50), ("tail", 3.0, 100), ("caudal_fin", 4.6, 155)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 15 * animkit.sine(phase, 5, l)), s * 9 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 40), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 150), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, two beats a second: the front stays stiff, the drive comes from the tail, the spines lie
    # half folded and the pectoral fins rest near the body.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.6, 50), ("tail", 10.5, 105), ("caudal_fin", 15.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 3))
    fold_dorsal(swim, 0.40)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 15.5, 105), ("caudal_fin", 19.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 8, sign * 4))
    fold_dorsal(dart, 0.66)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.21 - AXIS - 0.08 + 0.15 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 4 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (12, 0, 0))
    fold_dorsal(flop, 0.45)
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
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
        every = np.concatenate([face.points for face in fish.faces()])
        print("space", every.min(axis=0).round(3), every.max(axis=0).round(3))
    check_layout(fish)
