"""Sergeant major (Abudefduf saxatilis): model, texture and animations.

    python tools/species/sergeant_major.py            writes the three asset files
    python tools/species/sergeant_major.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout, and heights are `h`,
units above it; the belly is at y = 0.2, which puts the snout at y = SNOUT. Proportions are measured
from three photographs exactly from the side, one of them of a fish swimming: the body is 42 % of the
total length deep, the scales end at 76 %, and the middles of the five bars lie 23, 34, 47, 58 and
66 % behind the snout.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "sergeant_major"
WIDTH, HEIGHT = 512, 256
DENSITY = 160       # texels per unit: a texel is 0.4 mm of fish, and a scale of the flank 10 x 11 texels
EYE_DENSITY = 210
LENGTH = 2.4
SNOUT = 0.628


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.034, -0.030, 0.040),
    (0.040, 0.102, -0.062, 0.062),
    (0.085, 0.178, -0.092, 0.084),
    (0.130, 0.240, -0.126, 0.103),
    (0.190, 0.310, -0.170, 0.123),
    (0.270, 0.390, -0.244, 0.143),
    (0.360, 0.460, -0.316, 0.160),
    (0.460, 0.518, -0.372, 0.174),
    (0.560, 0.554, -0.402, 0.183),
    (0.660, 0.574, -0.418, 0.188),
    (0.780, 0.582, -0.428, 0.189),
    (0.900, 0.572, -0.428, 0.186),
    (1.010, 0.548, -0.420, 0.180),
    (1.110, 0.516, -0.410, 0.171),
    (1.210, 0.470, -0.398, 0.158),
    (1.300, 0.416, -0.374, 0.143),
    (1.390, 0.348, -0.322, 0.124),
    (1.480, 0.262, -0.246, 0.102),
    (1.550, 0.188, -0.194, 0.085),
    (1.620, 0.140, -0.168, 0.071),
    (1.720, 0.122, -0.158, 0.056),
    (1.815, 0.124, -0.164, 0.041),
    (1.930, 0.140, -0.180, 0.032),
])
MOUTH_CORNER = 0.085
JOINTS = (1.21, 1.62, 1.815)      # body | rear | tail | caudal fin
AXIS = -0.020                     # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a narrow arch, the flank full
# above its middle, and the belly rounds in below. Seven facets a side, each looking a clearly different
# way, keep the deep flank from looking like a plate under the game's one normal per face. The slender
# tail makes do with five: there two pairs of points fall together.
BODY_SHAPE = [(0.33, 0.030), (0.66, 0.120), (0.90, 0.265), (1.00, 0.46), (0.88, 0.715), (0.48, 0.940)]
REAR_SHAPE = [(0.36, 0.040), (0.70, 0.145), (0.93, 0.300), (1.00, 0.48), (0.86, 0.72), (0.47, 0.940)]
TAIL_SHAPE = [(0.60, 0.085), (0.60, 0.085), (0.95, 0.300), (1.00, 0.52), (0.60, 0.93), (0.60, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.004, 0.016, 0.020, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very tip, sloping down a little."""
    return SNOUT + 0.004 - d * 0.046 / MOUTH_CORNER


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
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m - 0.0015, z(d))
    return rounded(np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), middle, middle, middle]), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.05], [0.020, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.78, 0.080), (0.96, 0.200), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.36, 0.36, 0.355, 0.35, 0.35, 0.34, 0.29, 0.235], [(0.36, 0.025), (0.70, 0.095), (0.93, 0.225), (1.0, 0.68), (0.87, 0.85), (0.47, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 0.205
    eye = section([at, at, at, at, at, 0.200, 0.18, 0.155], [(0.40, 0.02), (0.75, 0.08), (0.96, 0.2), (1.0, 0.7), (0.89, 0.85), (0.47, 0.965)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (0.35 - MOUTH_CORNER)
    gill = section([0.435, 0.435, 0.430, 0.440, 0.458, 0.430, 0.365, 0.33], [(0.34, 0.03), (0.67, 0.115), (0.91, 0.270), (1.0, 0.47), (0.91, 0.71), (0.50, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = SNOUT + AXIS + (fork[:, 1] - SNOUT - AXIS) * 0.96
    fork[:, 2] += (0.060, 0.080, 0.080, 0.095, 0.095, 0.080, 0.080, 0.060)
    return [
        snout(0.004, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(0.040, [(0.46, 0.05), (0.82, 0.18), (0.98, 0.46)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.67, 0.67, 0.67, 0.67, 0.67, 0.65, 0.60, 0.55], BODY_SHAPE),
        section([0.96, 0.96, 0.96, 0.96, 0.95, 0.94, 0.90, 0.86], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section([1.42, 1.42, 1.42, 1.42, 1.42, 1.42, 1.41, 1.40], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=0.178, h=0.082, radius=0.076)
SOCKET = 1.28    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (314, 2), "eye": (432, 2), "jaw": (476, 2), "mouth": (476, 40), "gills": (486, 40), "stalk": (496, 40),
          "dorsal_2": (314, 128), "dorsal_1": (2, 188), "anal": (138, 188), "pectoral": (232, 206), "pelvic": (328, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES, SOFT = 13, 12           # rays of the dorsal fin
SPLIT = 11                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Spines of even height, the first two shorter, then soft rays that run out into a pointed lobe."""
    spines = [0.070, 0.118, 0.148, 0.162, 0.168, 0.170, 0.170, 0.168, 0.166, 0.164, 0.163, 0.164, 0.168]
    soft = [0.184, 0.214, 0.252, 0.296, 0.338, 0.362, 0.300, 0.232, 0.182, 0.148, 0.122, 0.100]
    bases = np.concatenate([np.linspace(0.580, JOINTS[0], SPLIT + 1), [1.268], np.linspace(1.312, 1.562, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 18, 24], [24, 36, 42, 50, 60, 72]))


def anal_rays():
    """Two spines, the first tiny, and twelve soft rays with a lobe opposite that of the dorsal fin."""
    lengths = [0.046, 0.122, 0.166, 0.200, 0.234, 0.270, 0.304, 0.332, 0.318, 0.250, 0.196, 0.156, 0.122]
    bases = np.concatenate([[1.236, 1.266], np.linspace(1.296, 1.575, 11)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 2, 7, 12], [36, 44, 58, 76]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [2.026, 2.062, 2.150, 2.256, 2.352, 2.396, LENGTH + 0.002])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.018, 0.070, 0.148, 0.240, 0.298, 0.346])
    caudal = [((1.818 + 0.02 * (1 - abs(t)), SNOUT + AXIS + 0.138 * t), (d, SNOUT + AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # the upper rays are the longest, which gives a rounded point
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.150, 0.225, 0.315, 0.400, 0.470, 0.505, 0.485])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -14, 2]))
        base = np.array([0.010 * t, 0.044 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.350, 0.066), (0.490, 0.052), (0.350, -0.006), (0.285, -0.046), (0.225, -0.074), (0.165, -0.088)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, 6), pelvic_tips)]
    more = dict(pad=0.016, embed=0.035)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 6, SPLIT], **more),
        "dorsal_2": Fin(second, [0, 4, 8, 10, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 7, 9, 12], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.014, embed=0.06),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.150, SNOUT - 0.142, z(0.522)])
PECTORAL_ALONG = unit([0.36, -0.27, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.058, SNOUT - 0.392, z(0.625)])
PELVIC_ALONG = unit([0.22, -0.30, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.92, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.70, 0))
    body = model.bone("body", "root", (0, 0.70, z(0.85)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, SNOUT - 0.055, z(0.092)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.58)), z(0.58)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.236)), z(1.236)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.04)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, SNOUT + 0.2, z(0.06)), island="mouth")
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

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.065)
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

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.96, tongue=0.001), jaw_ring(0.042), jaw_ring(0.096, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.03, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.017)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"], z(EYE["d"])])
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

    foot, dome = circle(SOCKET, -0.006), circle(0.80, 0.025)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.010)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so white and yellow are painted as bright
# as they go; in that light they come out as on a living fish.

BLACK = (23, 21, 27)
YELLOW = (255, 220, 22)
GREY = (180, 187, 197)          # the fins
# From the back to the belly, between the bars.
SILVER = ([0.00, 0.10, 0.25, 0.40, 0.60, 0.80, 1.00],
          [(196, 206, 176), (214, 222, 200), (232, 238, 232), (240, 246, 250), (242, 247, 253), (238, 242, 248), (246, 248, 250)])
HEAD = ([0.00, 0.10, 0.24, 0.40, 0.58, 0.76, 0.90, 1.00],
        [(112, 122, 92), (128, 140, 108), (152, 166, 142), (180, 194, 192), (204, 216, 224), (220, 230, 238), (234, 238, 242), (242, 245, 247)])

# The bars: by height above the snout, where the middle lies and how far it reaches to either side. The last number is
# how black the bar is.
BARS = [
    ([-0.08, 0.10, 0.52], [0.560, 0.548, 0.552], [0.030, 0.044, 0.054], (-0.062, 0.050), 0.93),
    ([-0.32, 0.00, 0.56], [0.836, 0.816, 0.806], [0.034, 0.060, 0.078], (-0.262, 0.060), 1.0),
    ([-0.32, 0.00, 0.50], [1.128, 1.122, 1.104], [0.034, 0.060, 0.080], (-0.300, 0.060), 1.0),
    ([-0.28, 0.00, 0.40], [1.396, 1.386, 1.356], [0.026, 0.046, 0.060], (-0.255, 0.060), 1.0),
    ([-0.14, 0.05, 0.22], [1.584, 1.574, 1.548], [0.020, 0.034, 0.038], (-0.125, 0.040), 0.96),
    ([-0.10, 0.05, 0.14], [1.716, 1.716, 1.712], [0.010, 0.019, 0.022], (-0.030, 0.060), 0.55),
]

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another.
ROW_ZERO = ([0.45, 0.90, 1.21, 1.60, 2.00], [0.060, 0.070, 0.050, -0.010, -0.020])
ROW_WIDTH = ([0.45, 0.90, 1.21, 1.42, 1.62, 1.90], [0.0720, 0.0720, 0.0660, 0.0540, 0.0420, 0.0360])
SCALE_LENGTH = ([0.0, 0.50, 1.21, 1.62, 1.90], [0.0560, 0.0620, 0.0600, 0.0480, 0.0380])
_AT = np.linspace(0, 2.2, 1101)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([0.47, 0.62, 0.80, 1.00, 1.20, 1.38, 1.47], [0.225, 0.300, 0.332, 0.318, 0.268, 0.190, 0.140])


ARC = 0.75      # how far the round free edge of a scale reaches behind its middle, in lengths of a scale


def scales(d, h):
    """The scale that lies uppermost at a place: its row and column, how far inside its round free edge the
    place lies, in lengths of a scale, and how far from the middle of its row, -1..1. Each scale is two
    rows high and covers the front of those behind it, as shingles do, so their edges form a net of arcs."""
    row = (h - SNOUT - np.interp(d, *ROW_ZERO)) / np.interp(d, *ROW_WIDTH)
    along, low = np.interp(d, _AT, _COLUMNS), np.floor(row)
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


def bar_cover(d, h, number, soft=0.005):
    """How black the bars make each place, 0..1. Their edges step a little from one row of scales to the next."""
    cover = np.zeros(np.shape(d))
    for index, (heights, middles, halves, (end, fade), strength) in enumerate(BARS):
        half = np.interp(h, heights, halves) * (0.45 + 0.55 * step(end, end + fade, h))
        off = d - np.interp(h, heights, middles)
        half = half + 0.11 * np.interp(1.0, heights, halves) * 2 * (paintkit.cell_random(number + 40, 2 * index + (off > 0), 17) - 0.55)
        inside = step(half + soft, half - soft, np.abs(off))
        cover = np.maximum(cover, strength * inside * (h > end))
    return cover


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, u = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    h = y - SNOUT
    number, column, inside, across = scales(d, u)
    chance = paintkit.cell_random(column, number + 40, 5)
    rim = step(0.19, 0.10, inside)

    colour = ramp(t, *SILVER)
    colour = mix(colour, (224, 232, 226), 0.6 * step(1.45, 1.75, d) * step(0.6, 0.3, t))
    # the yellow back between the bars, that ends scale by scale a little below the lateral line
    line = np.interp(d, *LATERAL_LINE)
    reach = (h - line) + 0.050 * (chance - 0.5)
    yellow = step(-0.115, 0.010, reach) * np.interp(d, [0.47, 0.60, 0.72, 1.25, 1.42, 1.56, 1.70], [0.30, 0.72, 1.0, 1.0, 0.78, 0.40, 0.12])
    colour = mix(colour, mix(np.broadcast_to(YELLOW, colour.shape), (255, 200, 14), 0.5 * (chance > 0.62)), yellow * (0.93 - 0.10 * chance))
    colour = mix(colour, (188, 192, 86), 0.42 * step(0.09, 0.0, t) * (d > 0.5) * (d < 1.56))
    # nape: olive, from the head up to the first bar
    colour = mix(colour, ramp(t, *HEAD), step(0.60, 0.50, d) * 0.85)
    # scales: a thin shaded edge, and a hint of light on the exposed middle
    visible = step(0.985, 0.90, t) * step(1.92, 1.82, d) * step(0.0, 0.02, t)
    shade = mix(np.broadcast_to((172, 184, 198), colour.shape), (222, 172, 10), yellow)
    colour = mix(colour, shade, visible * rim * np.interp(t, [0, 0.55, 0.9], [0.52, 0.46, 0.24]))
    colour *= (1 + 0.035 * (chance - 0.5) * visible)[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.95, 1.01, 1.03, 1.02, 0.98, 0.93, 0.95, 0.98])[..., None]
    colour *= (1 + 0.04 * (noise(d * 8, t * 6, 1) - 0.5))[..., None]
    # the lateral line: a row of faint pores
    pores = (np.abs(h - line) < 0.0045) & (d > 0.49) & (d < 1.45) & (inside > 0.30) & (inside < 0.75)
    colour = mix(colour, (150, 140, 70), 0.40 * pores)

    # The bars, scalloped by the edges of the scales.
    cover = bar_cover(d + 0.007 * across ** 2 - 0.003, h, number)
    black = mix(np.broadcast_to(BLACK, colour.shape), (50, 45, 49), (0.35 + 0.4 * chance) * step(0.16, 0.30, inside) * step(0.62, 0.40, inside) * step(0.02, 0.14, t))
    colour = mix(colour, black, cover)

    # stalk of the tail: into the grey of the fin
    colour = mix(colour, (176, 183, 193), 0.85 * step(1.74, 1.88, d))
    # a darker line where the fins stand on the body
    colour *= (1 - 0.13 * (t < 0.022) * (d > 0.58) * (d < 1.57) - 0.08 * (t > 0.978) * (d > 1.23) * (d < 1.58))[..., None]
    # shadow behind the gill cover, and the black spot at the upper root of the pectoral fin
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.8) * (k < 6.5))[..., None]
    spot = np.hypot((d - 0.524) / 0.032, (h + 0.104) / 0.026)
    colour = mix(colour, (16, 17, 28), 0.97 * step(1.12, 0.90, spot))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, u), colour)


def paint_head(mask, y, d, k, ring, t, u):
    """Olive grey above, silvery with a breath of blue below; its shapes are the bones under the skin."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = y - SNOUT
    head = ramp(t, *HEAD)
    head = mix(head, (128, 134, 128), 0.55 * step(0.13, 0.03, d) * step(0.60, 0.34, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.04, 1.02, 1.0, 0.95, 0.98])[..., None]
    head *= (1 + 0.06 * (noise(d * 22, u * 20, 2) - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place

    # scales on the nape, the cheek and the gill cover
    number, column, inside, across = scales(d, u)
    chance = paintkit.cell_random(column, number + 40, 5)
    rim = step(0.19, 0.10, inside)
    away = np.hypot(d - EYE["d"], h - EYE["h"]) > EYE["radius"] * 1.5
    scaled = step(0.18, 0.28, d) * step(0.94, 0.86, t) * away
    head = mix(head, mix(np.broadcast_to((150, 168, 186), head.shape), (96, 108, 78), step(0.45, 0.25, t)), scaled * rim * 0.42)
    head = mix(head, (196, 204, 150), scaled * (1 - rim) * 0.20 * step(0.36, 0.20, t) * chance)

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.300, 0.120), (0.304, 0.030), (0.300, -0.070), (0.280, -0.140), (0.232, -0.172), (0.160, -0.140)]
    line, _ = paintkit.polyline_distance(d, h, edge)
    behind = (d > np.interp(h, [-0.172, -0.140, -0.070, 0.030, 0.120], [0.232, 0.280, 0.300, 0.304, 0.300])) & (h < 0.20)
    cheek = ~behind & (d > 0.09) & (h < 0.10)
    head *= (1 + sides * cheek * (0.05 * step(0.10, 0.01, np.hypot(d - 0.225, (h + 0.070) * 1.2)) - 0.11 * step(0.034, 0.004, line)))[..., None]
    head = mix(head, (246, 250, 252), 0.45 * behind * sides * step(0.006, 0.014, line) * step(0.052, 0.022, line))
    head = mix(head, (112, 124, 134), 0.62 * sides * (line < 0.0046) * step(0.125, 0.06, h))
    # a trace of blue below the eye
    head = mix(head, (150, 190, 226), 0.35 * sides * step(1.0, 0.4, np.hypot((d - 0.150) / 0.075, (h + 0.045) / 0.030)))
    # edge of the gill cover: a pale skin with a dark seam
    seam = (k > 2.4) & (k < 6.6)
    head = mix(head, (240, 244, 246), 0.5 * (ring > GILL_RING - 0.26) * (ring <= GILL_RING - 0.12) * seam)
    head = mix(head, (118, 124, 128), 0.60 * (ring > GILL_RING - 0.085) * seam)

    # Lips around a small mouth, a fold behind them, one nostril a side as in all damselfishes.
    cleft = mouth(d)
    height = np.interp(d, [0.018, 0.050, 0.075, 0.095], [0.034, 0.024, 0.016, 0.008])
    front = (y > cleft - 0.006) & (d < 0.092)
    lip = front & ((ring < 0.75) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.0) | (y < cleft + height + 0.0075))
    head = mix(head, (186, 184, 182), 0.80 * lip)
    head = mix(head, (92, 98, 98), 0.50 * fold)
    head = mix(head, (62, 52, 56), 0.85 * step(0.096, 0.086, d) * (y > cleft - 0.010) * (y < cleft + 0.0055))
    head = mix(head, (58, 62, 58), 0.85 * (np.hypot(d - 0.092, h - 0.104) < 0.0078))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(192, 190, 190), (200, 204, 206), (208, 216, 220), (226, 232, 236), (238, 242, 244)])
    colour = mix(colour, (124, 130, 134), 0.45 * (np.abs(k - 1.72) < 0.16) * step(0.014, 0.030, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 24, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (178, 176, 176), step(0.9, 0.3, ring))      # the foremost facet is the lip, and catches the most light
    return mix(colour, (110, 96, 98), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """Large black pupil in a thin golden ring, a silvery iris, dusky above, one highlight; around it the
    raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.5, 0.9], [(238, 240, 226), (228, 228, 204), (186, 180, 128), (128, 122, 86)])
    colour = np.where((radius < 0.64)[..., None], (250, 232, 160), colour)
    colour = np.where((radius <= 0.52)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.97)[..., None], (112, 118, 114), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(206, 218, 226), (190, 202, 208), (160, 172, 160), (136, 148, 122)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.0165), np.abs(b - 0.0165)) < 0.0072)[..., None], (248, 248, 246), colour)
    return colour


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


THIN = 0.0034   # half a ray, a little more than half a texel


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: grey with a dark
    edge. At its base the yellow of the back and the black of the bars run on between the rays."""
    rays = dorsal_rays()
    place = m.cell + m.across
    foot = np.interp(place, np.arange(len(rays)), [base[0] for base, _ in rays])     # where the back lies below this ray
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(204, 210, 196), (192, 199, 200), (174, 182, 193), (150, 158, 175)])
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, (146, 154, 166), THIN, 0.55, first=SPINES), colour)
    colour = np.where(((m.ray < 0.0044) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(206, 206, 178), (188, 194, 196), (150, 160, 180)]), colour)
    yellow = step(0.72, 0.34, m.along) * np.interp(foot, [0.56, 0.66, 1.15, 1.40, 1.52], [0.45, 0.92, 0.95, 0.60, 0.0]) * np.where(soft, step(0.50, 0.15, m.along), 1.0)
    colour = mix(colour, (250, 214, 40), yellow)
    # the bars, narrowing and paling outwards
    for index, length, strength in ((1, 0.62, 0.90), (2, 0.62, 0.90), (3, 0.28, 0.84), (4, 0.50, 0.92)):
        heights, middles, halves, _, _ = BARS[index]
        half = halves[-1] * np.interp(m.along, [0, length], [1.0, 0.62])
        end = length * (0.80 + 0.40 * paintkit.cell_random(np.floor(place * 2), index, 23))
        cover = step(half + 0.006, half - 0.006, np.abs(foot - middles[-1])) * step(end, end * 0.72, m.along)
        colour = mix(colour, (34, 32, 40), strength * cover)
    # behind each spine the membrane falls away from its tip: the jagged edge of the front part
    notch = np.interp(m.cell, [0, 5, SPINES - 2], [0.34, 0.28, 0.20])
    limit = np.where(soft, 1 - 0.05 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    limit = np.where(m.cell >= SPINES + 5, 1 - 0.10 * np.sin(np.pi * np.clip(m.across, 0, 1)), limit)
    border = from_edge(m, rays) - (1 - limit) * 0.16
    colour = mix(colour, (72, 80, 104), 0.75 * step(0.0170, 0.0135, border) * step(SPINES + 7.5, SPINES + 4.5, place))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0044)) & (m.along <= 1.02))


def paint_anal(m):
    """Whitish on its scaly base, grey towards the edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(238, 243, 246), (222, 229, 234), (190, 198, 207), (152, 160, 174)])
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (158, 166, 177), THIN, 0.50, first=2)
    colour = mix(colour, (224, 230, 236), 0.7 * ((m.ray < 0.005) & (m.cell + m.across < 1.4)))
    limit = np.where(m.cell >= 8, 1 - 0.10 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m):
    """White, with a milky spine in front and grey between the rays."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(206, 211, 215), (186, 192, 197), (158, 166, 175)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 148, 158), THIN, 0.45, first=1)
    colour = mix(colour, (222, 226, 230), 0.85 * (m.inside & (m.cell == 0) & (m.across < 0.62)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m):
    """Grey with a hint of violet, darker along the edge of each lobe."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(212, 218, 224), (202, 208, 217), GREY, (150, 157, 171)])
    colour = mix(colour, (136, 143, 158), 0.55 * step(0.80, 1.0, outer) * step(0.05, 0.3, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5))
    colour = mix(colour, (146, 153, 168), 0.45 * lines * step(0.12, 0.40, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: here close to the silver of the flank, with greyer rays, so that it reads as a veil
    and not as a plate. The black spot of the shoulder covers the root of its uppermost rays."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(206, 212, 214), (230, 236, 238), (224, 231, 235), (206, 214, 222)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (180, 189, 199), THIN, 0.50, branch=0.62)
    colour = np.where(((m.ray < 0.0065) & (place < 0.6))[..., None], (184, 192, 200), colour)
    colour = mix(colour, (20, 21, 32), 0.95 * step(0.080, 0.055, m.along) * step(5.2, 4.2, place))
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
    for name, plain in (("mouth", (168, 120, 118)), ("gills", (132, 134, 138)), ("stalk", (190, 198, 206))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_1"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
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
    reach = JOINTS[0] - 0.58
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering in midwater, as the shoals do all day: the pectoral fins scull busily, five strokes in
    # two seconds, while the body hangs almost still and the tail only trails after.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.6, 50), ("tail", 3.0, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-22 + 24 * animkit.sine(phase, 5, l)), s * 13 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second from a stiff, deep body, the pectoral fins still rowing at their own pace.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 3.6, 50), ("tail", 10.0, 105), ("caudal_fin", 16.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 18 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.030, 0.018)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.5, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 10, sign * 8))
    fold_dorsal(dart, 0.105, 0.080)
    dart.hold("anal_fin", "position", (0, 0.030, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.505 + 0.12 * max(0.0, -curl(phase)), 0))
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
