"""Pumpkinseed (Lepomis gibbosus): model, texture and animations.

    python tools/species/pumpkinseed.py            writes the three asset files
    python tools/species/pumpkinseed.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout, and heights are `h`,
units above it; the belly is at y = 0.2, which puts the snout at y = SNOUT. Proportions are measured
from a photograph of a fresh fish exactly from the side, checked against living ones: the body is
43 % of the total length deep, the scales end at 81 %, and the ear flap lies 30 % behind the snout.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pumpkinseed"
WIDTH, HEIGHT = 512, 256
DENSITY = 160       # texels per unit: a texel is 0.4 mm of fish, and a scale of the flank 7 x 9 texels
EYE_DENSITY = 210
LENGTH = 2.4
SNOUT = 0.597


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.048, -0.034, 0.042),
    (0.05, 0.106, -0.078, 0.068),
    (0.12, 0.184, -0.130, 0.096),
    (0.20, 0.274, -0.185, 0.122),
    (0.26, 0.338, -0.230, 0.139),
    (0.35, 0.426, -0.288, 0.159),
    (0.43, 0.490, -0.328, 0.173),
    (0.52, 0.552, -0.358, 0.185),
    (0.60, 0.594, -0.376, 0.192),
    (0.69, 0.622, -0.389, 0.198),
    (0.80, 0.636, -0.396, 0.201),
    (0.90, 0.638, -0.397, 0.200),
    (1.00, 0.632, -0.396, 0.195),
    (1.10, 0.616, -0.391, 0.186),
    (1.24, 0.578, -0.370, 0.166),
    (1.33, 0.534, -0.338, 0.147),
    (1.43, 0.462, -0.286, 0.123),
    (1.53, 0.364, -0.228, 0.099),
    (1.62, 0.258, -0.186, 0.079),
    (1.72, 0.202, -0.164, 0.063),
    (1.82, 0.180, -0.156, 0.052),
    (1.93, 0.178, -0.158, 0.038),
    (2.05, 0.196, -0.176, 0.030),
])
MOUTH_CORNER = 0.12
JOINTS = (1.24, 1.62, 1.93)       # body | rear | tail | caudal fin
AXIS = 0.010                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, keep the deep flank from looking like a plate under the game's one normal
# per face. The slender tail makes do with five: there two pairs of points fall together.
BODY_SHAPE = [(0.34, 0.032), (0.67, 0.130), (0.91, 0.285), (1.00, 0.47), (0.89, 0.71), (0.45, 0.978)]
REAR_SHAPE = [(0.36, 0.040), (0.70, 0.145), (0.93, 0.300), (1.00, 0.48), (0.88, 0.71), (0.45, 0.975)]
TAIL_SHAPE = [(0.62, 0.090), (0.62, 0.090), (0.96, 0.310), (1.00, 0.52), (0.60, 0.94), (0.60, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.018, 0.022, 0.015, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and oblique, its corner in front of the eye."""
    return SNOUT + 0.010 - d * 0.080 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, 0.06], [0.022, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.78, 0.080), (0.96, 0.200), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.44, 0.44, 0.435, 0.43, 0.43, 0.42, 0.35, 0.28], [(0.36, 0.025), (0.70, 0.10), (0.93, 0.235), (1.0, 0.68), (0.88, 0.85), (0.46, 0.975)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 0.26
    eye = section([at, at, at, at, at, 0.255, 0.23, 0.20], [(0.40, 0.02), (0.75, 0.08), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.46, 0.975)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (0.43 - MOUTH_CORNER)
    gill = section([0.67, 0.67, 0.665, 0.668, 0.684, 0.650, 0.520, 0.36], [(0.34, 0.03), (0.67, 0.125), (0.91, 0.285), (1.0, 0.47), (0.91, 0.71), (0.48, 0.970)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = SNOUT + AXIS + (fork[:, 1] - SNOUT - AXIS) * 0.96
    fork[:, 2] += (0.070, 0.095, 0.095, 0.110, 0.110, 0.095, 0.095, 0.070)
    return [
        snout(0.006, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(0.05, [(0.46, 0.05), (0.82, 0.18), (0.98, 0.46)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.88, 0.88, 0.88, 0.88, 0.88, 0.87, 0.84, 0.80], BODY_SHAPE),
        section([1.06, 1.06, 1.06, 1.06, 1.06, 1.06, 1.05, 1.04], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.44, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=0.214, h=0.108, radius=0.075)
SOCKET = 1.30    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# The ear flap, a stiff flat tongue that the gill cover runs out into: where its middle and its upper and
# lower edge lie by length. Its front half belongs to the skin of the head, the rear half is a sheet.
FLAP = ([0.500, 0.560, 0.620, 0.670, 0.700, 0.720, 0.734], [0.168, 0.166, 0.162, 0.157, 0.153, 0.150, 0.148], [0.034, 0.047, 0.053, 0.051, 0.044, 0.031, 0.012])
FLAP_BOX = (0.600, 0.750, 0.090, 0.228)     # the sheet: front, rear, lower and upper edge

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (334, 2), "pelvic": (432, 2), "eye": (432, 40), "jaw": (478, 40), "flap": (432, 88), "mouth": (478, 88), "gills": (488, 88), "stalk": (498, 88),
          "dorsal_2": (404, 160), "dorsal_1": (2, 200), "pectoral": (130, 200), "anal": (238, 198)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES, SOFT = 11, 11           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Low spines, then without any notch the soft rays of a high, round lobe."""
    spines = [0.092, 0.138, 0.164, 0.176, 0.180, 0.178, 0.174, 0.170, 0.168, 0.170, 0.178]
    soft = [0.198, 0.232, 0.262, 0.286, 0.302, 0.306, 0.300, 0.284, 0.255, 0.215, 0.165]
    bases = np.concatenate([np.linspace(0.69, 1.235, SPINES), np.linspace(1.275, 1.605, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 5, 10, 12, 16, 21], [26, 36, 43, 45, 48, 62, 80]))


def anal_rays():
    """Three spines, each longer than the one before, and a round lobe opposite the soft dorsal fin."""
    lengths = [0.055, 0.098, 0.142, 0.190, 0.232, 0.262, 0.280, 0.286, 0.280, 0.264, 0.236, 0.196, 0.150]
    bases = np.concatenate([[1.215, 1.262, 1.308], np.linspace(1.350, 1.605, 10)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 2, 7, 12], [38, 46, 61, 81]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [2.292, 2.302, 2.352, 2.396, LENGTH + 0.002, 2.360, 2.285])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.050, 0.150, 0.250, 0.345, 0.418, 0.445])
    caudal = [((1.935 + 0.02 * (1 - abs(t)), SNOUT + AXIS + 0.150 * t), (d, SNOUT + AXIS + 0.010 + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach far past the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.130, 0.215, 0.330, 0.435, 0.530, 0.585, 0.560])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -13, 2]))
        base = np.array([0.012 * t, 0.046 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.285, 0.070), (0.355, 0.050), (0.325, -0.010), (0.282, -0.052), (0.232, -0.082), (0.176, -0.100)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.032, -0.032, 6), pelvic_tips)]
    more = dict(pad=0.016, embed=0.035)
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 6, SPINES], **more),
        "dorsal_2": Fin(second, [0, 4, 7, 9, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 7, 10, 12], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 18], pad=0.014, embed=0.06),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.158, SNOUT - 0.118, z(0.690)])
PECTORAL_ALONG = unit([0.33, -0.07, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.062, SNOUT - 0.352, z(0.735)])
PELVIC_ALONG = unit([0.26, -0.36, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.70, 0))
    body = model.bone("body", "root", (0, 0.70, z(0.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, SNOUT - 0.085, z(0.130)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.69)), z(0.69)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.215)), z(1.215)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, SNOUT + 0.2, z(0.08)), island="mouth")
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

    # Lower jaw: a wedge of its own, so that the mouth can open. It juts out a hair beyond the upper one.
    def jaw_ring(d, scale=1.0, tongue=0.014):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.96, tongue=0.001), jaw_ring(0.055), jaw_ring(0.133, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.04, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)
    add_flaps(body)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "flap"), without=("jaw",), tolerance=0.02)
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

    foot, dome = circle(SOCKET, -0.006), circle(0.80, 0.027)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.010)[::2]]


def add_flaps(body):
    """The ear flaps: a sheet each side that lies on the gill cover in front and stands off behind."""
    front, rear, low, high = FLAP_BOX
    x, y = LAYOUT["flap"]
    corners = [(front, high), (rear, high), (rear, low), (front, low)]
    for side in (1, -1):
        body.add([(side * (half_width(d) - 0.004 if d == front else half_width(d) + 0.022) * (0.985 if h == high else 1.0), SNOUT + h, z(d)) for d, h in corners],
                 [(x + (d - front) * DENSITY, y + (high - h) * DENSITY) for d, h in corners], outward=(side, 0, 0), island="flap", attrs=corners, mirrored=side < 0)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as rich as they should.

INK = (22, 23, 31)              # the ear flap
RED = (255, 52, 20)
PALE = (206, 214, 176)          # its rim
# From the back to the belly: the skin itself, the flecks along the edges of the scales, the spots in their middles.
SKIN = ([0.00, 0.12, 0.26, 0.38, 0.50, 0.62, 0.74, 0.84, 0.92, 1.00],
        [(52, 46, 28), (60, 54, 32), (84, 74, 40), (124, 106, 54), (174, 143, 66), (214, 168, 62), (244, 187, 60), (252, 198, 62), (255, 212, 80), (255, 220, 96)])
FLECK = ([0.00, 0.20, 0.34, 0.46, 0.58, 0.70, 0.84],
         [(56, 66, 52), (62, 92, 88), (82, 154, 160), (118, 212, 222), (130, 214, 214), (164, 202, 160), (236, 204, 104)])
SPOT = ([0.00, 0.12, 0.26, 0.40, 0.56, 0.70, 0.86],
        [(34, 31, 21), (38, 34, 22), (56, 42, 26), (100, 68, 30), (146, 92, 32), (186, 114, 36), (226, 152, 48)])
OLIVE_SPOT = ([0.00, 0.26, 0.56, 0.86], [(34, 32, 21), (54, 50, 27), (112, 98, 42), (208, 158, 54)])     # some of them are not rusty
BARS = 7        # faint dark bars down the flank, in which the spots run together

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another.
ROW_ZERO = ([0.60, 0.90, 1.24, 1.60, 2.00], [0.100, 0.105, 0.085, 0.030, 0.010])
ROW_WIDTH = ([0.60, 0.95, 1.24, 1.44, 1.62, 1.80, 2.00], [0.0600, 0.0600, 0.0560, 0.0500, 0.0430, 0.0390, 0.0380])
SCALE_LENGTH = ([0.0, 0.60, 1.24, 1.62, 2.00], [0.0480, 0.0480, 0.0470, 0.0420, 0.0380])
_AT = np.linspace(0, 2.2, 1101)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([0.68, 0.85, 1.05, 1.25, 1.45, 1.65, 1.80, 1.95], [0.262, 0.318, 0.336, 0.292, 0.186, 0.080, 0.032, 0.014])

# Wavy bright lines across cheek and gill cover, from the snout backwards.
CHEEK_LINES = [     # and how strongly each shows: faint in front of the eye and on the dark skin
    ([(0.310, 0.158), (0.350, 0.172), (0.400, 0.156), (0.450, 0.166), (0.500, 0.190)], 0.60),
    ([(0.305, 0.068), (0.350, 0.056), (0.395, 0.074), (0.440, 0.086), (0.485, 0.070), (0.530, 0.044), (0.580, 0.040), (0.625, 0.062)], 0.9),
    ([(0.125, 0.022), (0.150, 0.014), (0.200, 0.010), (0.250, 0.004), (0.295, -0.012), (0.330, -0.034), (0.380, -0.030), (0.430, -0.010),
      (0.480, -0.018), (0.530, -0.044), (0.580, -0.048), (0.640, -0.026)], 1.0),
    ([(0.150, -0.058), (0.195, -0.048), (0.240, -0.066), (0.280, -0.092), (0.325, -0.104), (0.375, -0.090), (0.425, -0.080), (0.475, -0.096), (0.520, -0.124),
      (0.570, -0.128), (0.615, -0.112)], 1.0),
    ([(0.165, -0.116), (0.215, -0.124), (0.260, -0.146), (0.310, -0.166), (0.360, -0.160), (0.410, -0.150), (0.460, -0.166), (0.510, -0.190)], 0.9),
    ([(0.062, 0.058), (0.090, 0.040), (0.125, 0.022)], 0.55),
    ([(0.082, 0.094), (0.108, 0.076), (0.134, 0.068)], 0.50),
    ([(0.150, 0.040), (0.185, 0.026), (0.225, 0.026), (0.268, 0.034), (0.300, 0.026)], 0.50),
]


def scales(d, h):
    """The scale a place lies on, by row and column, and how the place lies on it: its distance from the
    middle, about 0.5 at the edge, and how close the edges are to the scales in the same row and in the
    rows above and below, 0 on the edge. No scale sits quite where the pattern wants it."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    found = []
    for near_row in (-1, 0, 1):
        r = np.round(row) + near_row
        shift = 0.5 * (r % 2)
        for near_column in (-1, 0, 1):
            c = np.floor(along + shift) + near_column
            u = c + 0.5 - shift + 0.34 * (paintkit.cell_random(c, r + 40, 61) - 0.5)
            v = r + 0.26 * (paintkit.cell_random(c, r + 40, 62) - 0.5)
            found.append((np.hypot(along - u, (row - v) * 0.92), r, c))
    away = np.stack([f[0] for f in found])
    best = away.argmin(axis=0)
    pick = lambda i: np.take_along_axis(np.stack([f[i] for f in found]), best[None], axis=0)[0]
    nearest, r, c = pick(0), pick(1), pick(2)
    others = np.where(np.arange(9).reshape(-1, *(1,) * np.ndim(d)) == best, 9.0, away) - nearest
    same = np.stack([f[1] for f in found]) == r
    return r, c, nearest, np.where(same, others, 9.0).min(axis=0), np.where(same, 9.0, others).min(axis=0)


def jewels(colour, d, h, t, shown):
    """What makes the fish: glints of blue-turquoise on the edges of the scales, brightest in the middle of
    the flank and broken up everywhere, and rusty and olive spots in their middles, of very different size.
    All of it in patches some texels wide, as single ones would flicker in the game."""
    number, column, middle, beside, above = scales(d, h)
    chance, second, third = (paintkit.cell_random(column, number + 40, seed) for seed in (5, 9, 13))
    # the back and the stalk of the tail are dark and nearly without glints
    tone = np.clip(t - 0.24 * step(1.38, 1.80, d), 0, 1)
    place = (d + 0.05 * (noise(h * 5, d * 3, 25) - 0.5) - 0.66) / 0.170
    bar = step(0.25, 0.85, 0.5 + 0.5 * np.cos(2 * np.pi * (place - 0.5))) * (place > 0) * (place < BARS) * np.interp(t, [0.2, 0.35, 0.65, 0.85], [0.3, 1, 1, 0])
    colour = colour * (1 - 0.16 * bar * shown)[..., None]
    glint = 0.62 * noise(d * 9, h * 10, 21) + 0.55 * noise(d * 34, h * 34, 27) + 0.35 * (chance - 0.5) - 0.18 * bar
    fleck = (beside < 0.36) | (above < 0.17)
    bright = np.interp(glint, [0.36, 0.50, 0.76], [0.0, 0.50, 0.90]) * np.interp(tone, [0.12, 0.28, 0.42], [0.10, 0.45, 1.0])
    colour = mix(colour, ramp(tone, *FLECK), shown * fleck * bright)
    strong = noise(d * 7 + 9, h * 9, 22) + 0.9 * (second - 0.5) + 0.28 * bar
    size = np.interp(strong, [0.1, 0.5, 1.0], [0.16, 0.35, 0.58])
    spot = mix(ramp(tone, *SPOT), ramp(tone, *OLIVE_SPOT), 0.9 * step(0.50, 0.70, third))
    ragged = middle + 0.22 * (noise(d * 70, h * 55, 24) - 0.5)
    return mix(colour, spot, shown * (ragged < size) * np.interp(strong, [0.05, 0.5], [0.40, 0.84]))


def flap_shape(d, h):
    """How far inside the edge of the ear flap a place lies (negative outside), and whether it is on the red at its tip."""
    at, middle, half = FLAP
    b = h - np.interp(d, at, middle)
    inside = np.minimum(np.interp(d, at, half) - np.abs(b), 1.4 * (at[-1] - d))
    red = (np.hypot((d - 0.742) / 0.055, (b + 0.006) / 0.055) < 1) & (inside > 0)
    return inside, red


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + LENGTH / 2, y - SNOUT, h - SNOUT

    colour = ramp(t, *SKIN)
    # The stalk of the tail is as dark and green as the flank above, not as golden as the belly.
    colour = mix(colour, mix(ramp(np.clip(t - 0.22, 0, 1), *SKIN), (112, 104, 56), 0.35), 0.9 * step(1.38, 1.75, d) * step(1.0, 0.86, t))
    shown = step(0.93, 0.80, t + 0.05 * (noise(d * 9, h * 9, 3) - 0.5)) * step(0.015, 0.04, t)
    colour = jewels(colour, d, h, t, shown)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.82, 0.92, 1.02, 1.07, 1.04, 0.99, 0.96, 0.99, 1.0])[..., None]
    colour *= (1 + 0.08 * (noise(d * 6, t * 6, 1) - 0.5))[..., None]
    # the lateral line: a faint row of dashes that follows the back
    line = np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.0055
    colour = mix(colour, (158, 156, 110), 0.30 * line * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.55) * (d > 0.70) * (d < 1.92) * (t < 0.7))
    # the last scales take on the tone of the fin they end on
    colour = mix(colour, (92, 88, 52), 0.45 * step(1.88, 2.03, d))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.025) * (d > 0.68) * (d < 1.62) )[..., None]
    # shadow behind the gill cover, a golden root of the pectoral fin
    colour = mix(colour, (214, 170, 72), 0.65 * step(1.1, 0.75, np.hypot((d - 0.700) / 0.050, (y + 0.118) / 0.075)))
    colour *= (1 - 0.36 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, h), colour)


def paint_head(mask, y, d, k, ring, t, h):
    """Dark olive above, orange-brown on the cheek, a yellow-orange throat, and the bright lines."""
    head = ramp(t, [0.00, 0.10, 0.26, 0.42, 0.58, 0.74, 0.86, 1.00],
                [(54, 48, 30), (62, 56, 34), (80, 72, 42), (124, 94, 46), (172, 122, 46), (200, 144, 50), (244, 188, 60), (255, 212, 84)])
    head = mix(head, (92, 80, 54), 0.65 * step(0.15, 0.03, d) * step(0.75, 0.40, t))     # the darker snout
    # the dark bluish skin between eye and ear flap, which runs out into the flap
    dusk = step(0.30, 0.46, d) * step(0.045, 0.125, y + 0.03 * (noise(d * 18, y * 18, 26) - 0.5)) * step(0.290, 0.215, y)
    head = mix(head, (58, 66, 74), 0.80 * dusk)
    throat = step(-0.180, -0.230, y - 0.35 * np.maximum(0.0, d - 0.30) * 0.5) * step(0.16, 0.26, d)
    head = mix(head, (255, 200, 66), 0.9 * throat)
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.03, 1.03, 1.0, 0.96, 1.0])[..., None]
    head *= (1 + 0.14 * (noise(d * 20, h * 18, 2) - 0.5))[..., None]
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place

    # Scales of the nape, small flecks of green among them.
    nape = step(0.26, 0.42, d + 0.10 * (noise(d * 16, h * 16, 23) - 0.5)) * step(0.170, 0.215, y) * step(0.015, 0.04, t)
    head = mix(head, jewels(ramp(t, *SKIN), d, h, t, 1.0), nape)

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.372, 0.160), (0.378, 0.060), (0.372, -0.060), (0.345, -0.135), (0.290, -0.182), (0.262, -0.182)]
    line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [-0.185, -0.135, -0.060, 0.060, 0.160], [0.290, 0.345, 0.372, 0.378, 0.372])) & (y < 0.20)
    cheek = ~behind & (d > 0.13) & (y < 0.10)
    head *= (1 + sides * cheek * (0.10 * step(0.12, 0.01, np.hypot(d - 0.285, (y + 0.07) * 1.2)) - 0.12 * step(0.032, 0.004, line)))[..., None]
    head = mix(head, (214, 156, 66), 0.35 * behind * sides * step(0.007, 0.016, line) * step(0.060, 0.022, line))

    # The bright lines, wavy, swelling and thinning along their way and broken here and there.
    glow, shade = np.zeros(d.shape), np.zeros(d.shape)
    for index, (points, strength) in enumerate(CHEEK_LINES):
        away, along = paintkit.polyline_distance(d, y + 0.020 * (noise(d * 26, y * 6, 30 + index) - 0.5), points)
        thick = 0.0088 + 0.0085 * (noise(d * 24, 0 * d, 40 + index) - 0.45)
        broken = noise(d * 21, y * 4, 50 + index) > 0.36
        glow = np.maximum(glow, strength * (away < thick) * broken)
        shade = np.maximum(shade, strength * step(0.020, 0.010, away))
    clear = (np.hypot(d - EYE["d"], y - EYE["h"]) > EYE["radius"] * 1.12)
    head = mix(head, (112, 70, 34), 0.38 * shade * sides)
    head = mix(head, ramp(y, [-0.18, 0.0, 0.2], [(150, 212, 232), (124, 200, 246), (108, 176, 226)]), 0.95 * glow * sides * clear)
    head = mix(head, (90, 62, 36), 0.55 * sides * (line < 0.0045) * step(0.160, 0.10, y))

    # A pale membrane edges the gill cover; its hindmost corner is the ear flap, whose shadow and root lie here.
    head = mix(head, (240, 214, 134), 0.60 * (ring > GILL_RING - 0.055) * (k > 4.2) * (k < 6.7))
    inside, _ = flap_shape(d, y)
    head = mix(head, INK, step(0.470, 0.590, d) * step(-0.012, 0.004, inside) * (d < 0.70))

    # Lips around a small mouth, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0.0, 0.05, 0.09, 0.132], [0.040, 0.034, 0.028, 0.012])
    front = (y > cleft - 0.010) & (d < 0.132)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.0085)
    head = mix(head, (188, 158, 112), 0.80 * lip)
    head = mix(head, (78, 56, 38), 0.55 * fold)
    head = mix(head, (60, 38, 32), 0.85 * step(0.140, 0.124, d) * (y > cleft - 0.016) * (y < cleft + 0.0065))
    for at in ((0.112, 0.128), (0.136, 0.152)):
        head = mix(head, (46, 38, 28), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0080))
    return head


def paint_flap(attrs):
    """Flat black to its rear; the pale rim is a thin line above and below that ends at the red tip."""
    d, h = attrs[..., 0], attrs[..., 1]
    inside, red = flap_shape(d, h)
    colour = np.zeros((*d.shape, 3)) + INK
    colour = np.where(((inside < 0.0066) & (d > 0.612))[..., None], PALE, colour)
    return np.where(red[..., None], RED, colour), inside > 0


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(196, 166, 118), (204, 160, 96), (214, 158, 78), (238, 172, 62), (246, 178, 54)])
    colour = mix(colour, (120, 78, 44), 0.45 * (np.abs(k - 1.72) < 0.17) * step(0.020, 0.040, d))      # fold under the lower lip
    colour *= (1 + 0.08 * (noise(d * 22, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (200, 172, 126), 0.8 * step(0.35, 0.0, ring) * (k < 2.2))      # the lip
    return mix(colour, (92, 58, 44), 0.55 * (k < 1.10))


def paint_eye(attrs):
    """Large dark pupil in a thin fire-red ring, a dusky bronze iris with a golden rim, one highlight;
    around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 160, 84), (172, 116, 62), (118, 80, 50)])
    colour = np.where((radius > 0.84)[..., None], ramp(b, [-0.9, 0.9], [(240, 202, 116), (184, 144, 82)]), colour)
    colour = np.where((radius < 0.68)[..., None], ramp(b, [-0.6, 0.6], [(244, 112, 44), (206, 74, 34)]), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 13, 20), colour)
    rim = ramp(b, [-1.3, -0.4, 0.5, 1.3], [(198, 116, 48), (158, 100, 46), (112, 88, 46), (88, 80, 44)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.97) & (radius <= 1.05))[..., None], (92, 64, 38), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.095)[..., None], (246, 246, 240), colour)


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


def spotted(m, rays, colour, strength, size=0.040, seed=0, first=0, tone=(172, 78, 28)):
    """Rusty spots between the rays of a soft fin, each some texels across, in loose rows."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    out = m.along * np.interp(m.cell + m.across, np.arange(len(rays)), lengths) / size + 0.5 * (m.cell % 2)
    row = np.floor(out)
    chance = paintkit.cell_random(m.cell + 90, row, seed)
    round_ = np.hypot((out - row - 0.5) / 0.42, (m.across - 0.5) / 0.60) < 0.35 + 0.75 * chance
    loose = step(0.30, 0.62, noise(m.position * 7, m.along * 4, seed + 1) + 0.3 * chance)
    return mix(colour, tone, strength * round_ * loose * (m.cell >= first) * step(0.95, 0.70, m.along))


EDGE = (196, 214, 186)          # the thin pale edge of the soft fins


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: olive, dusky among
    the spines, amber with rusty spots behind them."""
    place = m.cell + m.across
    rays = dorsal_rays()
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(104, 100, 50), (128, 116, 58), (122, 104, 60), (108, 92, 62)])
    colour = mix(colour, ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(124, 112, 52), (182, 138, 58), (176, 128, 58), (132, 108, 66)]), step(SPINES - 3, SPINES + 3, place))
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.16 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES - 1
    colour = spotted(m, rays, colour, 0.80, seed=51, first=SPINES - 2)
    colour = np.where(soft[..., None], rays_of(m, colour, (214, 176, 92), THIN, 0.42, first=SPINES), colour)
    colour = np.where(((m.ray < 0.0046) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(150, 134, 76), (168, 150, 92), (206, 200, 150)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.34, 0.26, 0.18])
    limit = np.where(soft, 1 - 0.035 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    border = from_edge(m, rays) - (1 - limit) * 0.17
    colour = mix(colour, EDGE, np.where(soft, 0.85, 0.45) * (border < 0.0115))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0046)) & (m.along <= 1.02))


def paint_anal(m):
    rays = anal_rays()
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(196, 158, 64), (206, 150, 56), (172, 118, 50), (128, 98, 56)])
    colour *= (1 + 0.10 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    colour = spotted(m, rays, colour, 0.65, seed=52, first=2)
    colour = rays_of(m, colour, (232, 190, 96), THIN, 0.42, first=3)
    limit = np.where(m.cell < 3, 1 - 0.30 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.035 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = mix(colour, EDGE, 0.85 * (from_edge(m, rays) - (1 - limit) * 0.2 < 0.0115))
    colour = np.where(((m.ray < 0.0046) & (m.cell + m.across < 2.4))[..., None], (222, 196, 130), colour)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02)


def paint_pelvic(m):
    """Yellow-orange, with a pale spine in front."""
    colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(196, 134, 38), (184, 118, 34), (160, 98, 34), (144, 110, 58)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (176, 104, 34), THIN, 0.40, first=1)
    colour = mix(colour, (204, 176, 108), 0.80 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m, rays):
    """Green-olive where it leaves the scales, then amber with rows of rusty spots, a thin pale edge."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.22, 0.6, 0.88, 1.0], [(84, 84, 50), (138, 122, 62), (190, 152, 62), (156, 124, 58), (126, 108, 64)])
    colour *= (1 + 0.10 * (noise(m.position * 36, m.along * 6, 13) - 0.5) - 0.10 * step(0.75, 1.0, outer))[..., None]
    colour = spotted(m, rays, colour, 0.70, size=0.040, seed=53)
    colour = rays_of(m, colour, (218, 180, 94), THIN, 0.38, branch=0.45)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    colour = mix(colour, EDGE, 0.85 * (from_edge(m, rays) < 0.0125))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m, attrs):
    """Clear in life: it shows, softly, the very pattern of the flank that lies behind it at rest, under a
    breath of amber and with soft rays."""
    p, q = attrs[..., 0], attrs[..., 1]
    spot = PECTORAL_ORIGIN + p[..., None] * PECTORAL_ALONG + q[..., None] * PECTORAL_ACROSS
    d, h = spot[..., 2] + LENGTH / 2, spot[..., 1] - SNOUT
    t = np.interp(h, [-0.40, -0.25, -0.10, 0.10], [0.96, 0.80, 0.66, 0.50])
    behind = jewels(ramp(t, *SKIN), d, h, t, 0.62 * step(0.93, 0.80, t))
    colour = mix(behind, (206, 166, 76), np.interp(m.along, [0.0, 0.15, 0.6, 1.0], [0.75, 0.45, 0.28, 0.22]))
    colour = rays_of(m, colour, (150, 108, 48), THIN, 0.18, branch=2.0)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (168, 92, 80)), ("gills", (146, 92, 50)), ("stalk", (66, 80, 44))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_1"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": lambda m: paint_pectoral(m, attrs)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "flap", WIDTH, HEIGHT)
    flap_colour, flap_alpha = paint_flap(attrs)
    colour[mask], alpha[mask] = flap_colour[mask], flap_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.69
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering, as sunfish do between plants: large slow strokes of the pectoral fins in turn, while
    # the soft dorsal, the anal and the tail fin ripple against each other to hold the fish in place.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 7.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-24 + 26 * animkit.sine(phase, 2, l)), s * 16 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.5 * animkit.sine(phase, 2, 40), 2.5 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.5 * animkit.sine(phase, 2, 70), 4.0 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two unhurried tail beats a second, carried by the rear body, the pectoral fins still rowing.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.5, 50), ("tail", 9.5, 100), ("caudal_fin", 15.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 18 * animkit.sine(phase, 2, l)), s * 10 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 5))
    fold_dorsal(swim, 0.045, 0.022)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, sign * 8))
    fold_dorsal(dart, 0.115, 0.080)
    dart.hold("anal_fin", "position", (0, 0.035, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.500 + 0.12 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -19), ("caudal_fin", -18)):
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
