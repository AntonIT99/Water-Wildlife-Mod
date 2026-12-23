"""Nile tilapia (Oreochromis niloticus): model, two textures and animations.

    python tools/species/nile_tilapia.py            writes the four asset files
    python tools/species/nile_tilapia.py --layout   writes textures that show the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the lips to the end
of the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d` is the
way behind the tip of the snout, `h` the height above it. The outline is measured on a photograph of a
fresh fish exactly from the side, the spread fins on two others: the body is 35 % of the total length
deep, the gill cover ends at 27 %, the dorsal fin stands from 26 to 75 %, the scales end at 83 %. Fin
counts are the species' usual ones (D XVII,12; A III,9).

One model carries two textures: females and young fish are olive-grey and silver with faint bars, large
males in breeding colours slate with a red flush on throat, breast and fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "nile_tilapia"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 4.48
DENSITY = 400       # texels per length of the fish: a texel is 0.7 mm of it, a scale of the flank 9 x 9 texels
EYE_DENSITY = 530
BELLY = 0.2 / LENGTH
SNOUT = BELLY + 0.134   # height of the tip of the snout above the entity's origin
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.019, -0.016, 0.0180),
    (0.020, 0.037, -0.037, 0.0300),
    (0.050, 0.062, -0.061, 0.0430),
    (0.080, 0.088, -0.075, 0.0530),
    (0.112, 0.113, -0.085, 0.0610),
    (0.150, 0.142, -0.095, 0.0680),
    (0.200, 0.173, -0.106, 0.0750),
    (0.250, 0.196, -0.117, 0.0795),
    (0.300, 0.209, -0.126, 0.0815),
    (0.350, 0.215, -0.132, 0.0815),
    (0.400, 0.215, -0.134, 0.0800),
    (0.450, 0.211, -0.134, 0.0770),
    (0.500, 0.203, -0.131, 0.0725),
    (0.560, 0.187, -0.124, 0.0650),
    (0.600, 0.172, -0.113, 0.0585),
    (0.645, 0.150, -0.096, 0.0500),
    (0.690, 0.124, -0.073, 0.0415),
    (0.725, 0.106, -0.053, 0.0350),
    (0.760, 0.094, -0.042, 0.0290),
    (0.800, 0.088, -0.037, 0.0220),
    (0.825, 0.088, -0.038, 0.0150),
    (0.860, 0.092, -0.042, 0.0120),
])
MOUTH_CORNER = 0.052
JOINTS = (0.560, 0.725, 0.825)      # body | rear | tail | caudal fin
AXIS = 0.025                        # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Eight facets a side, each looking a clearly
# different way, keep the deep flank from looking like a disc under the game's one normal per face.
BODY_SHAPE = [(0.37, 0.024), (0.68, 0.096), (0.90, 0.220), (1.00, 0.420), (0.945, 0.635), (0.73, 0.835), (0.41, 0.962)]
REAR_SHAPE = [(0.38, 0.030), (0.70, 0.115), (0.91, 0.250), (1.00, 0.440), (0.930, 0.650), (0.71, 0.840), (0.41, 0.962)]
# The slender tail makes do with six facets: there two pairs of points fall together.
TAIL_SHAPE = [(0.58, 0.075), (0.58, 0.075), (0.93, 0.270), (1.00, 0.490), (0.930, 0.720), (0.58, 0.925), (0.58, 0.925)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.0075, 0.0085, 0.0080, 0.0055, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and oblique, its corner well in front of the eye."""
    return SNOUT + 0.005 - d * 0.030 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.95 * w, b + 0.55 * (m - b), z(d)), (0.75 * w, b + 0.22 * (m - b), z(d)), (0.42 * w, b + 0.04 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m - 0.0006, z(d))
    return rounded(np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[middle] * 4]), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.026], [0.0100, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.070), (0.96, 0.165), *[(1.0, 0.0)] * 4])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.176, 0.176, 0.174, 0.172, 0.171, 0.171, 0.162, 0.140, 0.112],
                    [(0.37, 0.022), (0.70, 0.085), (0.93, 0.190), (1.0, 0.655), (0.955, 0.80), (0.76, 0.920), (0.42, 0.985)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 0.112
    eye = section([at, at, at, at, at, 0.111, 0.104, 0.092, 0.080], [(0.40, 0.020), (0.76, 0.075), (0.96, 0.170), (1.0, 0.7), (0.95, 0.82), (0.76, 0.93), (0.42, 0.988)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (0.1715 - MOUTH_CORNER)
    gill = section([0.262, 0.262, 0.262, 0.266, 0.272, 0.264, 0.243, 0.200, 0.150],
                   [(0.37, 0.024), (0.68, 0.096), (0.90, 0.222), (1.0, 0.430), (0.965, 0.660), (0.78, 0.850), (0.43, 0.968)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = SNOUT + AXIS + (fork[:, 1] - SNOUT - AXIS) * 0.97
    fork[:, 2] += (0.026, 0.034, 0.034, 0.038, 0.040, 0.038, 0.034, 0.034, 0.026)
    return [
        snout(0.0025, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(0.021, [(0.46, 0.05), (0.82, 0.18), (0.98, 0.44)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.360, 0.360, 0.360, 0.360, 0.362, 0.358, 0.350, 0.335, 0.325], BODY_SHAPE),
        section(0.460, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.645, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(0.772, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.112, h=0.047, radius=0.0278)
SOCKET = 1.22    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (428, 2), "eye": (344, 2), "jaw": (384, 2), "pelvic": (400, 220),
          "dorsal_2": (170, 172), "dorsal_1": (2, 172), "anal": (296, 172), "pectoral": (374, 126), "mouth": (400, 2), "throat": (390, 2), "gills": (408, 2), "stalk": (416, 2)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES, SOFT = 17, 12           # rays of the dorsal fin
SPLIT = 14                      # both parts show the membrane behind this spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A long row of strong spines that passes without a notch into soft rays, which end in a point over the tail stalk."""
    spines = [0.036, 0.058, 0.075, 0.086, 0.092, 0.095, 0.096, 0.095, 0.093, 0.091, 0.089, 0.088, 0.088, 0.088, 0.090, 0.093, 0.097]
    soft = [0.105, 0.116, 0.130, 0.148, 0.172, 0.206, 0.164, 0.130, 0.106, 0.087, 0.071, 0.056]
    bases = np.concatenate([np.linspace(0.264, 0.598, SPINES), np.linspace(0.611, 0.746, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 3, 8, 16, 22, 28], [20, 30, 38, 48, 65, 74]))


def anal_rays():
    """Three spines, each longer than the one before, and soft rays that end in a point like those of the dorsal fin."""
    lengths = [0.034, 0.056, 0.076, 0.090, 0.106, 0.126, 0.150, 0.164, 0.126, 0.097, 0.076, 0.058]
    bases = np.concatenate([[0.588, 0.604, 0.620], np.linspace(0.635, 0.738, 9)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 3, 7, 11], [34, 46, 64, 74]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail fin is cut off almost straight, its corners a little rounded.
    spread = np.linspace(-1, 1, 21)
    share = [0, 0.30, 0.60, 0.80, 0.92, 1.0]
    far = np.interp(np.abs(spread), share, [0.997, 1.0, 1.0, 0.990, 0.974, 0.946])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.038, 0.078, 0.106, 0.121, 0.127])
    caudal = [((0.826 + 0.008 * (1 - abs(t)), SNOUT + AXIS + 0.059 * t), (d, SNOUT + AXIS - 0.002 + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 8):  # long and pointed: the upper rays reach nearly to the anal fin
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.060, 0.092, 0.140, 0.200, 0.262, 0.308, 0.300])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-24, -8, 0]))
        base = np.array([0.004 * t, 0.021 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.165, 0.026), (0.215, 0.020), (0.190, -0.008), (0.160, -0.028), (0.128, -0.042), (0.092, -0.048)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.015, -0.015, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 2, 5, 10, SPLIT + 1], **more),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 5, 7, 8, 10, SPINES + SOFT - SPLIT - 1], **more),
        "anal": Fin(anal, [0, 3, 6, 7, 9, 11], **more),
        "caudal": Fin(caudal, [0, 2, 6, 14, 18, 20], pad=0.006, embed=0.024),
        "pectoral": Fin(pectoral, [0, 1, 4, 7], **more),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0665, SNOUT - 0.040, z(0.284)])
PECTORAL_ALONG = unit([0.24, -0.05, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.026, SNOUT - 0.119, z(0.322)])
PELVIC_ALONG = unit([0.20, -0.17, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, -0.70, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.04, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.04, z(0.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, SNOUT - 0.040, z(0.056)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.264)), z(0.264)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.588)), z(0.588)))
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
        d = float(np.mean([p[2] for p in points])) + 0.5
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.017)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # The wall below the corner of the mouth is seen from both ends: inside the mouth it is red, but its outer edge shows under the chin when the jaw drops.
            name = "throat" if i == CORNER_RING - 1 and k > WIDEST else "mouth"
            mesh.add(points, patch(name, 4), inside=(0, SNOUT + 0.08, z(0.035)), island=name)
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            if STEP[k] or STEP[k + 1]:
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, POINTS - 1]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.95, 1) + centre - (0, 0, 0.027)
        flats = [Loft.unroll(loft, inner), loft.flat[index]]
        chosen = range(POINTS) if index == FIRST_REAR else [0, 2, 3, 4, 5, 6, 8]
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
    def jaw_ring(d, scale=1.0, tongue=0.0055):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.98, tongue=0.0004), jaw_ring(0.021), jaw_ring(0.0575, 1.025) - (0, 0.0024, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.016, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


def enlarge(model):
    """From shares of the length to the size in the game. Only once everything is painted, as the painters think in shares."""
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():    # near and far skin share some
        face.points = [tuple(c * LENGTH for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * LENGTH for c in bone.pivot)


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

    foot, dome = circle(SOCKET, -0.0030), circle(0.80, 0.0095)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.004)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as they should.

# From the back to the belly, by the share of the girth.
SKIN_AT = [0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.80, 0.90, 1.00]
SKIN = {
    "female": [(58, 60, 50), (69, 72, 60), (108, 112, 95), (182, 184, 162), (213, 214, 195), (227, 227, 211), (240, 238, 226), (250, 247, 237), (253, 250, 243)],
    "male": [(58, 56, 64), (70, 68, 78), (108, 106, 120), (168, 166, 182), (200, 188, 200), (226, 186, 190), (240, 172, 168), (248, 162, 152), (250, 170, 160)],
}
HEAD = {
    "female": [(58, 59, 48), (69, 70, 57), (106, 108, 89), (166, 167, 143), (200, 200, 176), (220, 218, 199), (242, 237, 220), (252, 248, 238)],
    "male": [(50, 48, 54), (58, 55, 62), (88, 82, 92), (146, 128, 138), (192, 144, 146), (228, 138, 128), (246, 132, 118), (250, 146, 130)],
}
HEAD_AT = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00]
BASE = {"female": (76, 70, 60), "male": (66, 62, 84)}       # the dark root of each scale
RIM = {"female": (240, 238, 216), "male": (224, 222, 236)}  # its pale edge
BAR = {"female": (58, 60, 54), "male": (66, 66, 80)}

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.045, 0.045, 0.036, 0.027, 0.025])
ROW_WIDTH = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.0208, 0.0205, 0.0178, 0.0145, 0.0130])
SCALE_LENGTH = ([0.0, 0.30, 0.55, 0.72, 0.85], [0.0192, 0.0192, 0.0182, 0.0162, 0.0145])
_AT = np.linspace(0, 1, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])
# Two lateral lines, as in all cichlids: one follows the back, the other the middle of the tail.
LATERAL_LINES = [([0.28, 0.36, 0.46, 0.56, 0.63], [0.120, 0.142, 0.144, 0.126, 0.104]), ([0.56, 0.66, 0.74, 0.82], [0.036, 0.030, 0.026, 0.025])]
BAR_AT = np.array([0.300, 0.362, 0.425, 0.488, 0.550, 0.612, 0.672, 0.732, 0.795])     # the middles of the bars


BULGE = 0.95     # how far the middle of a scale's free edge reaches beyond its corners, in scale lengths


def scales(d, h):
    """Scales lie like tiles in alternating rows, each covering the root of the next one behind. Returns the
    row and column of the scale on top at each place, how far the place lies behind the edge of the scale in
    front, and how far before the free edge of its own, both as shares of a scale's length."""
    rows = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    shape = np.shape(d)
    root, ahead, row, column = np.full(shape, 9.0), np.full(shape, 9.0), np.zeros(shape), np.zeros(shape)
    for near in (-1, 0, 1):
        r = np.round(rows) + near
        off = rows - r
        behind = along + 0.5 * (r % 2) + BULGE * off ** 2     # behind the round edges of this row
        seen = np.abs(off) < 0.5 + 0.25 / BULGE     # there the edge of the next row takes over
        share = behind - np.floor(behind)
        closer = seen & (share < root)
        row, column = np.where(closer, r, row), np.where(closer, np.floor(behind), column)
        root = np.where(closer, share, root)
        ahead = np.where(seen, np.minimum(ahead, 1 - share), ahead)
    return row, column, root, ahead


def scaled(form, colour, d, h, t, shown):
    """Large scales as a calm net: a dark root behind the edge of the scale in front, a pale free edge. The
    contrast stays low where single texels decide, and fades towards the belly."""
    row, column, root, ahead = scales(d, h)
    chance = paintkit.cell_random(column, row + 40, 5)
    colour = colour * (1 + 0.08 * (chance - 0.5) * shown)[..., None]
    dark = step(0.52, 0.10, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.80, 0.90], [0.22, 0.34, 0.44, 0.40, 0.18, 0.05])
    pale = step(0.50, 0.15, ahead) * step(0.12, 0.30, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.85], [0.08, 0.14, 0.28, 0.30, 0.12])
    colour = mix(colour, BASE[form], shown * dark * (0.80 + 0.4 * chance))
    return mix(colour, RIM[form], shown * pale)


def bars(d, y, t):
    """How strongly the dark bars show: soft, nine of them, darkest where they cross the middle of the flank."""
    place = d + 0.010 * (noise(y * 22, d * 6, 25) - 0.5) + 0.05 * np.maximum(0, y - 0.05)
    away = np.abs(place[..., None] - BAR_AT).min(axis=-1)
    blotch = np.exp(-((y - np.interp(d, [0.3, 0.8], [0.070, 0.032])) / 0.026) ** 2)
    return step(0.023, 0.008, away) * (0.55 + 0.45 * blotch) * np.interp(t, [0.0, 0.08, 0.55, 0.78], [0.5, 1, 1, 0])


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT

    colour = ramp(t, SKIN_AT, SKIN[form])
    # The stalk of the tail is no paler than the flank above it, not white as the belly.
    colour = mix(colour, ramp(np.clip(t - 0.20, 0, 1), SKIN_AT, SKIN[form]), 0.8 * step(0.62, 0.76, d))
    if form == "male":      # the flush of the breast fades backwards into slate
        colour = mix(colour, ramp(np.clip(t, 0, 0.62), SKIN_AT, SKIN["male"]), 0.60 * step(0.40, 0.62, d) * step(0.5, 0.7, t))
        colour = mix(colour, (168, 184, 210), 0.30 * step(0.15, 0.3, t) * step(0.66, 0.45, t) * noise(d * 14, h * 14, 41))
    colour = mix(colour, BAR[form], (0.66 if form == "female" else 0.34) * bars(d, y, t))
    colour = scaled(form, colour, d, h, t, step(0.94, 0.86, t) * step(0.012, 0.03, t))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.02, 1.05, 1.03, 0.99, 0.96, 0.97, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    for number, line in enumerate(LATERAL_LINES):
        near = (np.abs(y - np.interp(d, *line)) < 0.0024) & (d > line[0][0]) & (d < line[0][-1])
        colour = mix(colour, RIM[form], 0.24 * near * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.55))
    colour = mix(colour, CAUDAL[form][0], 0.40 * step(0.815, 0.85, d))   # the last scales take on the tone of the fin
    colour *= (1 - 0.16 * step(0.03, 0.0, t) * (d > 0.264) * (d < 0.746))[..., None]     # the foot of the dorsal fin
    # shadow behind the gill cover, the fleshy root of the pectoral fin
    root = step(1.1, 0.7, np.hypot((d - 0.288) / 0.018, (y + 0.040) / 0.030))
    colour = mix(colour, (196, 176, 130) if form == "female" else (226, 138, 122), 0.55 * root)
    colour *= (1 - 0.30 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.0) * (k < 7.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, mask, y, d, k, ring, t, h), colour)


PREOPERCLE = [(0.166, 0.082), (0.171, 0.040), (0.171, -0.010), (0.166, -0.045), (0.150, -0.068), (0.122, -0.078)]


def paint_head(form, mask, y, d, k, ring, t, h):
    male = form == "male"
    head = ramp(t, HEAD_AT, HEAD[form])
    head = mix(head, (96, 96, 78) if not male else (92, 78, 78), 0.45 * step(0.075, 0.02, d) * step(0.62, 0.34, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.85, 0.95, 1.03, 1.03, 1.0, 0.97, 1.0])[..., None]
    head *= (1 + 0.10 * (noise(d * 46, h * 42, 2) - 0.5))[..., None]
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place

    # The nape is scaled like the flank, cheek and gill cover only faintly.
    nape = step(0.150, 0.205, d) * step(0.086, 0.104, y + 0.10 * (d - 0.17)) * step(0.012, 0.03, t)
    head = mix(head, scaled(form, ramp(t, SKIN_AT, SKIN[form]), d, h, t, 1.0), nape)

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.078, -0.068, -0.045, -0.010, 0.040, 0.082], [0.122, 0.150, 0.166, 0.171, 0.171, 0.166])) & (y < 0.098)
    cheek = ~behind & (d > 0.055) & (y < 0.045)
    glow = step(0.055, 0.01, np.hypot(d - 0.128, (y + 0.030) * 1.2))
    head *= (1 + sides * cheek * (0.09 * glow - 0.10 * step(0.014, 0.002, line)))[..., None]
    _, _, root, _ = scales(d + 0.01, h)
    patch = np.maximum(cheek * step(1.0, 0.6, np.hypot((d - 0.132) / 0.040, (y + 0.028) / 0.036)), behind * step(0.0, 0.03, y))
    head *= (1 - 0.13 * sides * patch * step(0.52, 0.10, root))[..., None]
    # the gill cover shines golden to bronze
    shine = behind * sides * step(0.004, 0.012, line)
    gold = step(0.055, 0.015, np.hypot(d - 0.205, (y - 0.012) * 0.85)) * (0.55 + 0.6 * noise(d * 50, y * 50, 28))
    head = mix(head, (222, 196, 118) if not male else (228, 158, 132), 0.42 * shine * gold)
    head = mix(head, (66, 56, 44) if not male else (92, 46, 46), 0.42 * sides * (line < 0.0019) * step(0.090, 0.060, y))
    head = mix(head, RIM[form], 0.28 * sides * behind * (line > 0.0028) * (line < 0.0068) * step(0.080, 0.05, y))

    # The mark of the species' kin: a dark blotch on the upper corner of the gill cover.
    spot = np.hypot((d - 0.248) / 0.0185, (y - 0.066) / 0.0225) + 0.24 * (noise(d * 90, y * 90, 26) - 0.5)
    head = mix(head, (48, 54, 58) if not male else (44, 42, 54), 0.86 * step(1.08, 0.78, spot) * (ring < GILL_RING - 0.03))
    # A pale membrane edges the gill cover.
    head = mix(head, (232, 226, 200) if not male else (240, 170, 158), 0.45 * (ring > GILL_RING - 0.055) * (k > 3.6) * (k < 7.3))

    # Thick pale lips around a small mouth, a fold behind them, a nostril on each side.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0.0, 0.020, 0.040, 0.057], [0.0150, 0.0145, 0.0125, 0.0055])
    front = (y > cleft - 0.004) & (d < 0.057)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.0036)
    head = mix(head, LIP[form], 0.82 * lip)
    head = mix(head, LIP[form] + np.array([18, 18, 16]), 0.45 * lip * (y > cleft + 0.35 * height) * (y < cleft + 0.75 * height))
    head = mix(head, (70, 60, 44) if not male else (80, 50, 48), 0.50 * fold)
    head = mix(head, (74, 48, 40), 0.85 * step(0.060, 0.054, d) * (y > cleft - 0.006) * (y < cleft + 0.0024))
    return mix(head, (46, 42, 32), 0.80 * (np.hypot(d - 0.071, y - 0.048) < 0.0034))


LIP = {"female": np.array((206, 192, 160)), "male": np.array((236, 160, 142))}


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0, 5.0], [(196, 187, 160), (206, 199, 174), (224, 218, 200), (240, 235, 222), (250, 246, 236)] if form == "female"
                  else [(232, 146, 128), (240, 138, 120), (246, 136, 118), (250, 144, 126), (250, 148, 130)])
    colour = mix(colour, (116, 98, 72) if form == "female" else (156, 74, 66), 0.42 * (np.abs(k - 1.86) < 0.15) * step(0.006, 0.014, d))      # fold under the lower lip
    colour *= (1 + 0.07 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, LIP[form] + np.array([8, 6, 4]), 0.8 * (k < 1.72))
    colour *= (1 - 0.20 * step(0.12, 0.0, ring))[..., None]     # the front looks into the light
    return mix(colour, (84, 54, 44), 0.55 * (k < 1.12))


def paint_eye(form, attrs):
    """A large dark pupil in a thin golden ring; the iris around it is dusky, olive-gold, darkest above; around it
    the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    male = form == "male"
    colour = ramp(b, [-0.9, 0.0, 0.9], [(164, 142, 82), (122, 104, 62), (70, 60, 44)] if not male else [(148, 112, 82), (106, 78, 62), (60, 48, 46)])
    colour = np.where((radius > 0.86)[..., None], ramp(b, [-0.9, 0.9], [(170, 156, 108), (86, 78, 56)] if not male else [(156, 126, 100), (78, 64, 58)]), colour)
    colour = np.where((radius < 0.66)[..., None], ramp(b, [-0.6, 0.6], [(252, 208, 104), (222, 170, 76)]), colour)
    colour = np.where((radius < 0.53)[..., None], (13, 13, 18), colour)
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(200, 198, 172), (178, 176, 150), (138, 138, 114), (112, 112, 92)] if not male else [(204, 140, 130), (166, 126, 122), (112, 98, 98), (80, 74, 76)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.96) & (radius <= 1.06))[..., None], (92, 84, 62) if not male else (92, 72, 70), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.09)[..., None], (246, 246, 240), colour)


THIN = 0.0016   # half a ray, a little more than half a texel
# Tone of the tail fin at its root, in its middle and at its edge, and that of its stripes.
CAUDAL = {"female": ((132, 130, 104), (192, 187, 152), (166, 156, 134), (64, 62, 52)), "male": ((150, 100, 92), (230, 124, 106), (228, 86, 72), (96, 46, 56))}
EDGE = {"female": (54, 50, 42), "male": (62, 58, 66)}       # the narrow dark edge of the dorsal fin


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 * TEXEL, 3.2 * TEXEL, m.gap))


def ray_lengths(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays))


def banded(m, rays, colour, tone, strength, size, first, start=0.012):
    """Dark spots between the soft rays, side by side in rows: together they read as slanting stripes."""
    out = (m.along * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays)) - start) / size
    wave = 0.5 + 0.5 * np.cos(2 * np.pi * (out + 0.10 * (m.cell % 2)))
    return mix(colour, tone, strength * step(0.42, 0.70, wave) * step(first - 1.5, first + 1, m.cell + m.across) * (out > -0.3) * (0.35 + 0.65 * (np.abs(m.across - 0.5) < 0.36)))


def paint_dorsal(form, m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky between the
    spines with a paler streak on each membrane, striped between the soft rays."""
    male = form == "male"
    place = m.cell + m.across
    rays = dorsal_rays()
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(118, 117, 96), (142, 140, 118), (122, 119, 100), (92, 89, 76)] if not male else [(140, 112, 112), (178, 118, 114), (176, 100, 96), (132, 80, 82)])
    colour = mix(colour, ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(134, 132, 106), (182, 178, 142), (164, 157, 126), (126, 118, 96)] if not male else
                              [(156, 112, 106), (218, 128, 112), (220, 102, 88), (184, 80, 74)]), step(SPINES - 4, SPINES + 2, place))
    colour *= (1 + 0.10 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.14 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES - 1
    # a slanting dark window on each membrane, pale in front of it
    window = step(0.30, 0.48, m.across + 0.10 * m.along) * step(1.02, 0.84, m.across) * step(0.06, 0.20, m.along) * step(0.86, 0.66, m.along)
    colour = mix(colour, (72, 70, 56) if not male else (96, 58, 66), 0.52 * window * ~soft * step(SPINES + 1, SPINES - 3, place))
    colour = banded(m, rays, colour, (70, 66, 50) if not male else (104, 48, 56), 0.72, 0.0185, SPINES - 1)
    colour = np.where(soft[..., None], rays_of(m, colour, (204, 200, 168) if not male else (232, 144, 124), THIN, 0.34, first=SPINES), colour)
    spine = 0.0020
    colour = np.where(((m.ray < spine) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(168, 165, 138), (182, 178, 150), (150, 144, 120)] if not male else [(176, 140, 134), (212, 142, 130), (170, 110, 106)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.34, 0.24, 0.15])
    limit = np.where(soft, 1 - 0.030 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    border = from_edge(m, rays) - (1 - limit) * 0.095
    colour = mix(colour, EDGE[form], 0.80 * (border < 0.0055) * (m.cell >= 0))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, spine)) & (m.along <= 1.02))


def paint_anal(form, m):
    male = form == "male"
    rays = anal_rays()
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(172, 168, 140), (176, 171, 138), (146, 139, 114), (104, 99, 84)] if not male else [(214, 140, 130), (206, 128, 118), (176, 98, 98), (118, 76, 84)])
    colour *= (1 + 0.10 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    colour = banded(m, rays, colour, (76, 72, 56) if not male else (108, 58, 70), 0.55, 0.0185, 3)
    colour = rays_of(m, colour, (196, 188, 148) if not male else (232, 160, 146), THIN, 0.34, first=3)
    limit = np.where(m.cell < 3, 1 - 0.28 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.030 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = np.where(((m.ray < 0.0020) & (m.cell + m.across < 2.4))[..., None], (206, 198, 164) if not male else (230, 176, 164), colour)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


def paint_pelvic(form, m):
    """Pale greyish with a dusky hind part, or flushed red; the spine in front is pale."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(172, 168, 150), (148, 143, 124), (116, 112, 94), (94, 90, 76)] if not male else [(170, 108, 104), (150, 84, 82), (124, 66, 70), (96, 56, 64)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (118, 110, 88) if not male else (164, 84, 82), THIN, 0.40, first=1)
    colour = mix(colour, (190, 186, 168) if not male else (180, 130, 124), 0.70 * (m.inside & (m.cell == 0) & (m.across < 0.40)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


STRIPES = 9


def paint_caudal(form, m, d, rays):
    """The mark of the species: narrow dark stripes across the whole height of the tail fin."""
    root, middle, edge, stripe = CAUDAL[form]
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.22, 0.70, 0.92, 1.0], [root, middle, middle, edge, edge])
    colour *= (1 + 0.08 * (noise(m.position * 36, m.along * 6, 13) - 0.5) - 0.08 * step(0.75, 1.0, outer))[..., None]
    colour = rays_of(m, colour, tuple(min(255, c + 26) for c in middle), THIN, 0.40, branch=0.45)
    # a little uneven from ray to ray, as every membrane is coloured on its own
    upright = 0.55 * (d - 0.832) / 0.168 + 0.45 * m.along      # between upright lines and the curve the rays would give
    place = (upright + 0.012 * (paintkit.cell_random(m.cell, 0 * m.cell, 17) - 0.5) - 0.075) * (STRIPES + 0.6)
    wave = 0.5 + 0.5 * np.cos(2 * np.pi * place)
    colour = mix(colour, stripe, np.interp(m.across, [0, 0.12, 0.88, 1], [0.60, 0.80, 0.80, 0.60]) * step(0.50, 0.72, wave) * (upright > 0.03) * step(0.97, 0.92, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(form, m):
    """Clear in life, with a brownish tinge: only a little darker than the flank behind it, with fine rays."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(196, 178, 134), (198, 188, 152), (194, 188, 158), (176, 170, 142)] if not male else [(224, 136, 120), (206, 138, 128), (192, 146, 144), (176, 140, 142)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (122, 108, 78) if not male else (142, 86, 84), THIN, 0.55, branch=0.45)
    colour = mix(colour, (120, 106, 74) if not male else (150, 92, 90), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


PLAIN = {"female": (("mouth", (186, 128, 112)), ("throat", (214, 208, 190)), ("gills", (124, 104, 78)), ("stalk", (112, 108, 80))),
         "male": (("mouth", (186, 98, 90)), ("throat", (232, 132, 118)), ("gills", (140, 78, 72)), ("stalk", (134, 92, 86)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(form, skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
        if name == "throat":    # only the edge towards the outside is skin
            colour[y:y + PATCH, x:x + PATCH - 2] = dict(PLAIN[form])["mouth"]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    last = int(np.nonzero(skin)[1].max())
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys > 40) & (ys < 150) & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(form, m, 0, SPLIT), "dorsal_2": lambda m: paint_dorsal(form, m, SPLIT, len(whole)),
                "anal": lambda m: paint_anal(form, m), "pelvic": lambda m: paint_pelvic(form, m),
                "caudal": lambda m: paint_caudal(form, m, attrs[..., 0], parts["caudal"].rays), "pectoral": lambda m: paint_pectoral(form, m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Distances are shares of the length here as well.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.264
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}

    # Hovering: slow strokes of the long pectoral fins in turn, while the soft dorsal, the anal and the
    # tail fin ripple against each other to hold the fish in place.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.2, 50), ("tail", 2.6, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-26 + 24 * animkit.sine(phase, 2, l)), s * 15 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 40), 2.0 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.5 * animkit.sine(phase, 2, 70), 3.5 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.008 * LENGTH * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.3 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.8 unhurried tail beats a second. The deep front half stays stiff, the tail does the work,
    # and the pectoral fins keep sculling.
    swim = animkit.Clip(1.1, 32)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 3.8, 50), ("tail", 9.0, 100), ("caudal_fin", 14.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 17 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 4))
    fold_dorsal(swim, 0.018, 0.010)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, sign * 6))
    fold_dorsal(dart, 0.056, 0.046)
    dart.hold("anal_fin", "position", (0, 0.020 * LENGTH, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.082 - SNOUT - 0.04 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (5 + 3 * max(0.0, curl(phase))), 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    check_layout(fish)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
