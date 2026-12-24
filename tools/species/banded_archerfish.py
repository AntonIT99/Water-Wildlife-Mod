"""Banded archerfish (Toxotes jaculatrix): model, texture and animations.

    python tools/species/banded_archerfish.py            writes the three asset files
    python tools/species/banded_archerfish.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the tip of the
lower jaw to the tips of the tail. Places are given as shares of that length: `d` behind the tip of the
jaw and `h` above it, on the line from the snout to the middle of the tail. The belly is at y = 0.2, which
puts the snout at y = SNOUT. Proportions are measured from four photographs exactly from the side: the back
runs straight from the snout to the dorsal fin, which stands behind the middle of the fish, the body is
36 % of the total length deep, and the middles of the five bars lie 20, 32, 49, 66 and 78 % behind the snout.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "banded_archerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 140       # texels per unit: a texel is 0.45 mm of fish, and a scale of the flank 9 texels long
EYE_DENSITY = 170
LENGTH = 2.88
SNOUT = 0.820


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.002, -0.016, 0.0125),
    (0.010, 0.009, -0.024, 0.0165),
    (0.055, 0.028, -0.062, 0.0310),
    (0.085, 0.039, -0.089, 0.0380),
    (0.130, 0.055, -0.119, 0.0465),
    (0.175, 0.069, -0.145, 0.0535),
    (0.230, 0.083, -0.171, 0.0595),
    (0.300, 0.099, -0.195, 0.0650),
    (0.380, 0.115, -0.210, 0.0680),
    (0.460, 0.130, -0.216, 0.0680),
    (0.530, 0.142, -0.213, 0.0650),
    (0.570, 0.144, -0.203, 0.0620),
    (0.610, 0.136, -0.186, 0.0575),
    (0.660, 0.114, -0.157, 0.0500),
    (0.710, 0.084, -0.122, 0.0405),
    (0.755, 0.057, -0.084, 0.0310),
    (0.790, 0.047, -0.066, 0.0245),
    (0.830, 0.045, -0.062, 0.0180),
    (0.880, 0.050, -0.068, 0.0140),
])
MOUTH_CORNER = 0.085
JOINTS = (0.550, 0.755, 0.830)    # body | rear | tail | caudal fin
AXIS = -0.009                     # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. In front of the dorsal fin the back is broad and
# level, as in all fish that live right under the surface; the flank is fullest high up and the belly rounds in.
BODY_SHAPE = [(0.44, 0.014), (0.77, 0.062), (0.95, 0.170), (1.00, 0.38), (0.91, 0.665), (0.56, 0.940)]
REAR_SHAPE = [(0.36, 0.035), (0.70, 0.125), (0.93, 0.270), (1.00, 0.46), (0.86, 0.710), (0.47, 0.935)]
TAIL_SHAPE = [(0.60, 0.085), (0.60, 0.085), (0.95, 0.300), (1.00, 0.52), (0.60, 0.93), (0.60, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point, on the head that of the lip: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.005, 0.020, 0.024, 0.016, 0.0)  # how far the gill cover stands out from the shoulder, in units


def top(d):
    return OUTLINE("top", d) * LENGTH + SNOUT


def bot(d):
    return OUTLINE("bot", d) * LENGTH + SNOUT


def half_width(d):
    return OUTLINE("w", d) * LENGTH


def mouth(d):
    """Height of the line where the jaws meet. The mouth opens upwards: it falls steeply from the tip to below the eye."""
    return SNOUT + LENGTH * (-0.001 - d * 0.061 / MOUTH_CORNER)


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.05], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d):
    """Half ring of the upper lip, a little behind the tip of the lower jaw: behind it all points meet in the
    middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m - 0.0015, z(d))
    return rounded([(0, t, z(d)), (0.52 * w, t - 0.06 * (t - m), z(d)), (0.84 * w, t - 0.26 * (t - m), z(d)), (0.98 * w, t - 0.62 * (t - m), z(d)),
                    (0.98 * w, m, z(d)), middle, middle, middle], d)


def rings():
    # The upper points of this ring lie further forward than the corner of the mouth, which reaches below the eye:
    # so one flat face between the points 3 and 4 is left for the whole eye.
    corner = section([0.052, 0.052, 0.050, 0.050, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER],
                     [(0.50, 0.015), (0.86, 0.045), (1.02, 0.125), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.178, 0.178, 0.178, 0.178, 0.175, 0.165, 0.150, 0.145], [(0.46, 0.012), (0.78, 0.035), (0.94, 0.085), (1.0, 0.64), (0.88, 0.83), (0.48, 0.96)])
    gill = section([0.252, 0.252, 0.255, 0.268, 0.284, 0.272, 0.225, 0.200], [(0.45, 0.014), (0.77, 0.055), (0.95, 0.160), (1.0, 0.48), (0.92, 0.73), (0.51, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = SNOUT + AXIS * LENGTH + (fork[:, 1] - SNOUT - AXIS * LENGTH) * 0.96
    fork[:, 2] += (0.060, 0.080, 0.080, 0.100, 0.100, 0.080, 0.080, 0.060)
    return [
        snout(0.010),
        corner,
        cheek,
        gill,
        shoulder,
        section([0.41, 0.41, 0.41, 0.41, 0.41, 0.40, 0.375, 0.36], BODY_SHAPE),
        section([0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.54, 0.53], BODY_SHAPE),
        section(0.612, REAR_SHAPE),
        section(0.685, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 6, 9, 10
EYE = dict(d=0.113, h=-0.007, radius=0.0355 * LENGTH)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (446, 2), "jaw": (446, 40), "mouth": (446, 84), "gills": (456, 84), "stalk": (466, 84), "lip": (476, 84),
          "dorsal": (2, 174), "anal": (366, 146), "pectoral": (120, 184), "pelvic": (206, 184)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES = 4                      # of the dorsal fin; twelve soft rays follow


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d * LENGTH, y), ((d + length * np.sin(angle)) * LENGTH, y + LENGTH * length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Four strong spines, the last ones the longest, then soft rays that shorten to a rounded end."""
    lengths = [0.046, 0.084, 0.104, 0.103, 0.100, 0.098, 0.096, 0.094, 0.091, 0.087, 0.082, 0.076, 0.069, 0.061, 0.052, 0.042]
    bases = np.concatenate([[0.560, 0.578, 0.598, 0.618], np.linspace(0.632, 0.768, 12)])
    return lean(bases, lengths, np.interp(np.arange(16), [0, 3, 8, 15], [40, 49, 57, 74]))


def anal_rays():
    """Three spines and fifteen soft rays, the foremost the longest: a fin larger than the one above it."""
    lengths = [0.032, 0.058, 0.080, 0.094, 0.099, 0.100, 0.100, 0.099, 0.097, 0.094, 0.090, 0.086, 0.081, 0.075, 0.068, 0.060, 0.051, 0.042]
    bases = np.concatenate([[0.512, 0.526, 0.541], np.linspace(0.556, 0.766, 15)])
    return lean(bases, lengths, np.interp(np.arange(18), [0, 3, 9, 17], [44, 44, 52, 74]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y)."""
    spread = np.linspace(-1, 1, 21)
    share = [0, 0.15, 0.40, 0.65, 0.85, 1.0]     # the corners of the fin are rounded, its edge hardly hollowed
    far = np.interp(np.abs(spread), share, [0.966, 0.968, 0.978, 0.991, 0.9995, 0.984])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.022, 0.060, 0.104, 0.140, 0.163])
    caudal = [(((0.833 + 0.005 * (1 - abs(t))) * LENGTH, SNOUT + (AXIS + 0.050 * t) * LENGTH), (d * LENGTH, SNOUT + (AXIS + y) * LENGTH)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 12):  # the upper rays are the longest, which gives a pointed fin
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.130, 0.185, 0.265, 0.360, 0.445, 0.495, 0.480])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -13, 2]))
        base = np.array([0.010 * t, 0.044 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.270, 0.050), (0.310, 0.030), (0.290, -0.010), (0.250, -0.050), (0.205, -0.078), (0.150, -0.086)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.028, -0.028, 6), pelvic_tips)]
    more = dict(pad=0.016, embed=0.040)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 6, 11, 15], **more),
        "anal": Fin(anal_rays(), [0, 3, 8, 13, 17], **more),
        "caudal": Fin(caudal, [0, 2, 7, 13, 18, 20], pad=0.014, embed=0.06),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectoral fins stand high and point
# up and back.
PECTORAL_ORIGIN = np.array([0.178, SNOUT - 0.052 * LENGTH, z(0.296)])
PECTORAL_ALONG = unit([0.40, 0.24, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.060, SNOUT - 0.193 * LENGTH, z(0.335)])
PELVIC_ALONG = unit([0.20, -0.26, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.92, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.75, 0))
    body = model.bone("body", "root", (0, 0.75, z(0.37)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(0.09)) - 0.01, z(0.09)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.56)), z(0.56)))
    model.bone("anal_fin", "rear", (0, float(bot(0.55)), z(0.55)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) / LENGTH + 0.5
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.04)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            continue
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # Inside of the mouth: a roof level with its line, and a wall behind it.
    back = np.array([0, mouth(0.080) + 0.004, z(0.080)])
    throat = loft.rings[CORNER_RING]
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p in (tip[4], throat[4], back, tip[5])], patch("mouth", 4), outward=(0, -1, 0), island="mouth")
        for k in (4, 5, 6):
            body.add([p * (side, 1, 1) for p in (throat[k], throat[k + 1], back)], patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.075)
        flats = [Loft.unroll(loft, inner), loft.flat[index]]
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 4, 5, 7]     # the slender tail has five facets
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring = loft.rings[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], patch("stalk", 4), outward=(0, 0, 1), island="stalk")

    # Lower jaw: a wedge of its own that juts out beyond the upper lip.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, tongue=0.001), jaw_ring(0.045), jaw_ring(0.089, 1.02) - (0, 0.004, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):       # the slope is taken out of its texture, which saves room
        flat[:, 1] += ring[1, 1] * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("lip" if i == 0 else "mouth", 4), outward=(0, 1, 0), island="lip" if i == 0 else "mouth")     # its tip shows in front of the upper lip
        else:
            d = np.mean([p[2] for p in points]) / LENGTH + 0.5
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(d) - 0.005, z(d)), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0145)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 1, 3), (CORNER_RING + 1, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"] * LENGTH, z(EYE["d"])])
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

    foot, dome = circle(SOCKET, -0.007), circle(0.80, 0.032)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.014)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so silver is painted as bright as it goes.

BLACK = (24, 22, 24)
# From the back to the belly, between the bars: a dusky olive back, a yellowish upper flank, white silver below.
SILVER = ([0.00, 0.13, 0.20, 0.28, 0.38, 0.50, 0.65, 0.82, 1.00],
          [(92, 87, 64), (106, 100, 72), (170, 164, 112), (226, 224, 172), (238, 238, 206), (242, 246, 244), (242, 247, 252), (238, 242, 248), (248, 250, 252)])
HEAD = ([0.00, 0.12, 0.20, 0.30, 0.42, 0.58, 0.76, 0.90, 1.00],
        [(92, 88, 68), (108, 104, 82), (164, 166, 146), (206, 212, 206), (222, 232, 238), (230, 238, 245), (236, 242, 247), (240, 244, 248), (246, 248, 250)])

# The bars: by height, where the middle lies and how far it reaches to either side: broad at the back, a wedge below. Then
# the lower end with the length over which it narrows, and how black the bar is.
BARS = [
    ([-0.060, 0.000, 0.080], [0.194, 0.200, 0.210], [0.012, 0.022, 0.029], (-0.052, 0.045), 0.88),
    ([-0.060, 0.000, 0.110], [0.312, 0.318, 0.326], [0.024, 0.037, 0.045], (-0.056, 0.040), 1.0),
    ([-0.090, 0.000, 0.140], [0.488, 0.490, 0.494], [0.022, 0.040, 0.054], (-0.088, 0.060), 1.0),
    ([-0.030, 0.040, 0.130], [0.676, 0.668, 0.650], [0.020, 0.036, 0.047], (-0.024, 0.036), 1.0),
    ([-0.020, 0.020, 0.060], [0.788, 0.787, 0.784], [0.012, 0.018, 0.022], (-0.014, 0.018), 0.96),
]

# The rows of scales run level along the flank and close ranks towards the tail. All in units, not shares.
ROW_ZERO = ([0.80, 1.60, 2.10, 2.45], [0.020, 0.010, -0.030, -0.030])
ROW_WIDTH = ([0.40, 0.90, 1.60, 1.90, 2.18, 2.50], [0.0560, 0.0660, 0.0660, 0.0560, 0.0440, 0.0400])
SCALE_LENGTH = ([0.0, 0.40, 0.90, 1.60, 2.18, 2.50], [0.0520, 0.0520, 0.0640, 0.0640, 0.0500, 0.0420])
_AT = np.linspace(0, 2.8, 1401)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([0.290, 0.350, 0.430, 0.520, 0.610, 0.690, 0.760, 0.830], [0.006, 0.030, 0.056, 0.064, 0.046, 0.016, -0.004, -0.009])
ARC = 0.75      # how far the round free edge of a scale reaches behind its middle, in lengths of a scale


def scales(length, height):
    """The scale that lies uppermost at a place: its row and column, how far inside its round free edge the
    place lies, in lengths of a scale, and how far from the middle of its row, -1..1. Each scale is two
    rows high and covers the front of those behind it, as shingles do, so their edges form a net of arcs."""
    row = (height - SNOUT - np.interp(length, *ROW_ZERO)) / np.interp(length, *ROW_WIDTH)
    along, low = np.interp(length, _AT, _COLUMNS), np.floor(row)
    best = None
    for number in (low, low + 1):
        across = row - number
        edge = ARC * np.sqrt(np.clip(1 - across ** 2, 0, 1))
        shift = 0.5 * (number % 2)
        place = np.ceil(along - shift - edge) + shift           # the foremost scale of this row that reaches so far
        found = (number, place, place + edge - along, across)
        best = found if best is None else tuple(np.where(found[1] < best[1], new, old) for new, old in zip(found, best))
    number, place, inside, across = best
    return number, np.floor(place), inside, across


def bar_cover(d, h, number, soft=0.0024):
    """How black the bars make each place, 0..1. Their edges step a little from one row of scales to the next."""
    cover = np.zeros(np.shape(d))
    for index, (heights, middles, halves, (end, fade), strength) in enumerate(BARS):
        half = np.interp(h, heights, halves) * (0.30 + 0.70 * np.sqrt(step(end, end + fade, h)))
        off = d - np.interp(h, heights, middles)
        half = half + 0.30 * halves[-1] * (paintkit.cell_random(number + 40, 2 * index + (off > 0), 17) - 0.5)
        inside = step(half + soft, half - soft, np.abs(off))
        cover = np.maximum(cover, strength * inside * (h > end))
    return cover


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, u = (attrs[..., i] for i in range(7))
    d = d / LENGTH + 0.5
    h = (y - SNOUT) / LENGTH
    number, column, inside, across = scales(d * LENGTH, u)
    chance = paintkit.cell_random(column, number + 40, 5)
    rim = step(0.19, 0.10, inside)

    # the dusky back is a cap of even width, whatever the girth below it
    cap = np.interp(d, [0.28, 0.42, 0.55, 0.66, 0.76, 0.83], [1.0, 1.0, 1.05, 1.25, 1.5, 1.6])
    colour = ramp(np.clip(t / cap + 0.018 * (chance - 0.5), 0, 1), *SILVER)
    colour = mix(colour, (226, 216, 140), 0.45 * step(0.68, 0.82, d) * step(0.75, 0.35, t))
    # scales: a thin shaded edge, and a hint of light on the exposed middle
    visible = step(0.985, 0.90, t) * step(0.86, 0.84, d)
    shade = ramp(t, [0.0, 0.16, 0.40, 1.0], [(74, 70, 50), (150, 146, 96), (176, 184, 176), (176, 186, 198)])
    colour = mix(colour, shade, visible * rim * np.interp(t, [0, 0.55, 0.9], [0.46, 0.52, 0.30]))
    colour *= (1 + 0.040 * (chance - 0.5) * visible)[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.94, 0.98, 1.01, 1.03, 1.02, 0.99, 0.95, 0.96, 0.98])[..., None]
    colour *= (1 + 0.04 * (noise(d * 22, t * 6, 1) - 0.5))[..., None]
    line = np.interp(d, *LATERAL_LINE)
    pores = (np.abs(h - line) < 0.0017) & (d > 0.295) & (d < 0.80) & (inside > 0.30) & (inside < 0.75)
    colour = mix(colour, (140, 138, 104), 0.45 * pores)

    # The bars, scalloped by the edges of the scales. Up on the back they sink into its dusk.
    cover = bar_cover(d + 0.0025 * across ** 2 - 0.001, h, number)
    black = mix(np.broadcast_to(BLACK, colour.shape), (54, 50, 46), (0.30 + 0.4 * chance) * step(0.16, 0.30, inside) * step(0.62, 0.40, inside))
    colour = mix(colour, black, cover * np.interp(t, [0.0, 0.06, 0.15], [0.42, 0.58, 1.0]))

    # stalk of the tail: into the yellow of the fin
    colour = mix(colour, (232, 202, 92), 0.80 * step(0.822, 0.850, d))
    # a darker line where the fins stand on the body
    colour *= (1 - 0.13 * (t < 0.022) * (d > 0.56) * (d < 0.77) - 0.08 * (t > 0.978) * (d > 0.51) * (d < 0.77))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.8) * (k < 6.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, h, y, k, ring, t, u), colour)


def paint_head(d, h, y, k, ring, t, u):
    """Dusky above, polished silver below; its shapes are the bones under the skin."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # above the lips the way round the girth means little, so the snout goes by the height below its edge
    depth = (OUTLINE("top", np.maximum(d, 0.01)) - h) / 0.215
    tone = np.where(ring < CORNER_RING + 1, mix(depth[..., None] * 0.8 + 0.06, t[..., None], step(CORNER_RING, CORNER_RING + 1, ring))[..., 0], t)
    head = ramp(np.clip(tone, 0, 1), *HEAD)
    head = mix(head, (140, 138, 118), 0.45 * step(0.060, 0.015, d))
    head *= (1 + 0.05 * (noise(d * 60, u * 20, 2) - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.94, 0.98, 1.03, 1.02, 1.0, 0.96, 0.98])[..., None]
    sides = step(0.93, 0.82, t)

    # scales on the nape and, faintly, on cheek and gill cover
    number, column, inside, across = scales(d * LENGTH, u)
    chance = paintkit.cell_random(column, number + 40, 5)
    rim = step(0.19, 0.10, inside)
    away = np.hypot(d - EYE["d"], h - EYE["h"]) > 0.050
    scaled = step(0.13, 0.17, d) * step(0.94, 0.86, t) * away
    head = mix(head, mix(np.broadcast_to((168, 182, 196), head.shape), (74, 72, 56), step(0.30, 0.14, t)), scaled * rim * 0.36)

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.188, 0.030), (0.190, -0.030), (0.184, -0.075), (0.164, -0.104), (0.148, -0.116)]
    line, _ = paintkit.polyline_distance(d, h, edge)
    behind = (d > np.interp(h, [-0.104, -0.075, -0.030, 0.030], [0.164, 0.184, 0.190, 0.188])) & (h < 0.050)
    head = mix(head, (250, 252, 254), 0.55 * behind * sides * step(0.002, 0.005, line) * step(0.020, 0.008, line))
    head *= (1 - 0.12 * sides * ~behind * (d > 0.10) * step(0.013, 0.002, line))[..., None]
    head = mix(head, (120, 130, 140), 0.60 * sides * (line < 0.0018) * step(0.035, 0.015, h))
    # a breath of blue on the gill cover and below the eye
    head = mix(head, (168, 204, 236), 0.42 * sides * step(1.0, 0.3, np.hypot((d - 0.232) / 0.034, (h + 0.030) / 0.050)))
    head = mix(head, (176, 206, 230), 0.35 * sides * step(1.0, 0.4, np.hypot((d - 0.125) / 0.045, (h + 0.066) / 0.020)))
    # the first bar crosses the upper gill cover
    cover = bar_cover(d + 0.0025 * across ** 2 - 0.001, h, number)
    head = mix(head, (34, 32, 34), cover * np.interp(t, [0.0, 0.06, 0.16], [0.40, 0.62, 1.0]))
    # edge of the gill cover: a pale skin with a dark seam
    seam = (k > 3.0) & (k < 6.6)
    head = mix(head, (246, 249, 251), 0.5 * (ring > GILL_RING - 0.26) * (ring <= GILL_RING - 0.13) * seam)
    head = mix(head, (112, 118, 122), 0.60 * (ring > GILL_RING - 0.09) * seam)

    # The upper jaw: a pale bone along the steep mouth, a fold above it, and the nostrils before the eye.
    above = (y - mouth(d)) / LENGTH
    front = (d < 0.094) & (t > 0) & (k <= WIDEST + 0.05)
    bone = np.interp(d, [0.0, 0.03, 0.085], [0.007, 0.010, 0.016])
    head = mix(head, (214, 218, 216), 0.80 * front * (above < bone))
    head = mix(head, (104, 106, 98), 0.55 * front * (above >= bone) * (above < bone + 0.0032))
    head = mix(head, (70, 62, 62), 0.85 * front * (above < 0.0032))
    head = mix(head, (52, 50, 44), 0.85 * (np.hypot(d - 0.054, h - 0.012) < 0.0030))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(196, 196, 188), (222, 226, 226), (234, 239, 243), (240, 244, 247), (246, 248, 250)])
    colour = mix(colour, (140, 146, 150), 0.40 * (np.abs(k - 1.75) < 0.14) * step(0.006, 0.014, d))      # fold under the lower lip
    colour = mix(colour, (136, 134, 114), 0.70 * step(0.024, 0.004, d) * step(3.0, 1.6, k))             # the dusky tip
    colour *= (1 + 0.05 * (noise(d * 60, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (96, 88, 86), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """A large black pupil in a thin golden ring; the iris is dark brown above and silver below; one highlight, and around it
    the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.9, -0.2, 0.25, 0.6, 0.9], [(240, 242, 240), (224, 222, 206), (156, 142, 106), (88, 76, 56), (58, 51, 40)])
    colour = np.where((radius < 0.66)[..., None], (214, 178, 96), colour)
    colour = np.where((radius <= 0.55)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (118, 116, 104), colour)
    rim = ramp(height, [-1.2, -0.4, 0.4, 1.2], [(226, 234, 240), (212, 220, 224), (170, 170, 152), (124, 121, 98)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.024), np.abs(b - 0.024)) < 0.0100)[..., None], (248, 248, 246), colour)


THIN = 0.0040   # half a ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays, as a share of the length of the fish."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1) / LENGTH
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def paint_dorsal(m, rays):
    """Olive yellow; the fourth bar runs up into it, and a black blotch lies on the last rays."""
    place = m.cell + m.across
    foot = np.interp(place, np.arange(len(rays)), [base[0] / LENGTH for base, _ in rays])
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(196, 186, 104), (206, 190, 84), (186, 170, 74), (150, 138, 66)])
    colour = mix(colour, (128, 122, 82), 0.55 * step(4.5, 1.0, place))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, (148, 134, 62), 0.55, first=SPINES), colour)
    bar = step(0.050, 0.042, np.abs(foot + 0.012 * m.along - 0.655)) * step(0.72, 0.52, m.along + 0.14 * (paintkit.cell_random(np.floor(place * 2), 3, 23) - 0.5))
    colour = mix(colour, (32, 30, 30), 0.90 * bar)
    blotch = step(0.715, 0.728, foot + 0.030 * m.along) * step(0.16, 0.34, m.along)
    colour = mix(colour, (34, 31, 30), 0.88 * blotch)
    spine = (m.ray < 0.0075) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(214, 204, 156), (198, 190, 148), (164, 156, 124)]), colour)
    # behind each spine the membrane falls away from its tip
    limit = np.where(soft, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - 0.30 * np.clip(m.across, 0, 1) ** 0.8 * np.clip(1.6 - 1.6 * m.across + 0.3, 0, 1) * 1.6)
    colour = mix(colour, (60, 54, 44), 0.60 * step(0.0060, 0.0045, from_edge(m, rays) - (1 - limit) * 0.09) * soft)
    return colour, m.inside & ((m.along <= limit) | spine & (m.along <= 1.02))


def paint_anal(m, rays):
    """Yellow on its base, olive further out, with a broad black edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(238, 232, 186), (232, 212, 104), (204, 180, 64), (150, 136, 52)])
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (164, 146, 60), 0.50, first=2)
    colour = mix(colour, (232, 226, 190), 0.7 * ((m.ray < 0.0065) & (m.cell + m.across < 2.4)))
    wave = 0.004 * (paintkit.cell_random(m.cell, 1, 29) - 0.5)
    band = np.interp(m.cell + m.across, [0, 3, 8, 17], [0.012, 0.022, 0.026, 0.022]) + wave
    colour = mix(colour, (30, 28, 28), 0.93 * step(band + 0.004, band - 0.002, from_edge(m, rays)))
    limit = 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    """Whitish with a breath of yellow, a milky spine in front."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(236, 234, 212), (230, 222, 168), (212, 198, 126)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (186, 176, 126), 0.45, first=1)
    colour = mix(colour, (242, 240, 226), 0.85 * (m.inside & (m.cell == 0) & (m.across < 0.62)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m):
    """Yellow, greener towards the edge."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(236, 206, 96), (242, 202, 52), (228, 192, 44), (190, 172, 58)])
    colour = mix(colour, (176, 156, 48), 0.50 * step(0.86, 1.0, outer) * step(0.05, 0.3, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5))
    colour = mix(colour, (184, 146, 36), 0.45 * lines * step(0.12, 0.40, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_pectoral(m):
    """Clear in life with yellowish rays: painted close to the flank, so that it reads as a veil and not as a plate."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(214, 212, 186), (232, 230, 196), (228, 222, 170), (214, 206, 146)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (184, 174, 116), 0.50, branch=0.62)
    colour = np.where(((m.ray < 0.0075) & (place < 0.6))[..., None], (176, 166, 112), colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (168, 120, 118)), ("gills", (128, 130, 132)), ("stalk", (226, 200, 104)), ("lip", (176, 174, 156))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    painters = {"dorsal": lambda m: paint_dorsal(m, dorsal_rays()), "anal": lambda m: paint_anal(m, anal_rays()),
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Waiting under the surface with the snout a little raised, as archerfish do: the pectoral fins scull, the
    # body hangs almost still and the tail only trails after.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.6, 50), ("tail", 3.0, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-18 + 22 * animkit.sine(phase, 4, l)), s * 12 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (-6.0 + 1.4 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second from a stiff, deep body, the pectoral fins held half open.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.2, 50), ("tail", 10.0, 105), ("caudal_fin", 15.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 7 * animkit.sine(phase, 1, l)), s * 6 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    swim.hold("dorsal_fin_2", "position", (0, -0.055, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 10, sign * 8))
    dart.hold("dorsal_fin_2", "position", (0, -0.110, 0))
    dart.hold("anal_fin", "position", (0, 0.045, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.545 + 0.14 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -19)):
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
    check_layout(fish)
