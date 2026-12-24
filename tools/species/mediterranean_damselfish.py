"""Mediterranean damselfish (Chromis chromis), adult and young: model, textures and animations.

    python tools/species/mediterranean_damselfish.py            writes the asset files, with a second texture for the young
    python tools/species/mediterranean_damselfish.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the scales end at 75 % of the total length, the body is 30 % of it deep, and
the tail is forked down to its scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "mediterranean_damselfish"
WIDTH, HEIGHT = 512, 128
DENSITY = 160       # texels per unit: a texel is 0.4 mm of fish, and a scale of the flank 7 x 9 texels
EYE_DENSITY = 230
LENGTH = 1.92


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.466, 0.426, 0.030),
    (0.018, 0.500, 0.406, 0.045),
    (0.042, 0.540, 0.388, 0.058),
    (0.072, 0.577, 0.369, 0.070),
    (0.150, 0.640, 0.331, 0.087),
    (0.250, 0.698, 0.294, 0.101),
    (0.350, 0.737, 0.262, 0.109),
    (0.430, 0.757, 0.241, 0.113),
    (0.520, 0.769, 0.222, 0.115),
    (0.600, 0.771, 0.209, 0.115),
    (0.700, 0.763, 0.201, 0.112),
    (0.780, 0.748, 0.200, 0.108),
    (0.880, 0.720, 0.206, 0.100),
    (0.960, 0.690, 0.221, 0.091),
    (1.040, 0.655, 0.246, 0.081),
    (1.110, 0.620, 0.275, 0.071),
    (1.180, 0.585, 0.307, 0.060),
    (1.250, 0.552, 0.335, 0.049),
    (1.320, 0.532, 0.349, 0.038),
    (1.385, 0.528, 0.352, 0.026),
])
MOUTH_CORNER = 0.072
JOINTS = (0.96, 1.25, 1.385)      # body | rear | tail | caudal fin
AXIS = 0.44                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.36, 0.030), (0.70, 0.120), (0.93, 0.270), (1.00, 0.46), (0.89, 0.69), (0.56, 0.92)]
REAR_SHAPE = [(0.38, 0.040), (0.72, 0.140), (0.94, 0.290), (1.00, 0.47), (0.89, 0.69), (0.55, 0.915)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.330), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.004, 0.009, 0.013, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, sloping down steeply."""
    return 0.440 - d * (0.440 - 0.400) / MOUTH_CORNER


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
                     (0.6 * w, m - 0.001, z(d)), (0.3 * w, m - 0.0015, z(d)), (0, m - 0.0015, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.03], [0.014, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.070), (0.97, 0.175), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.26, 0.26, 0.256, 0.25, 0.25, 0.24, 0.205, 0.17], [(0.38, 0.025), (0.72, 0.09), (0.95, 0.215), (1.0, 0.70), (0.87, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.15, 0.15, 0.15, 0.15, 0.15, 0.145, 0.13, 0.115], [(0.40, 0.02), (0.75, 0.075), (0.96, 0.2), (1.0, 0.7), (0.89, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.15 - MOUTH_CORNER) / (0.25 - MOUTH_CORNER)
    gill = section([0.425, 0.425, 0.423, 0.426, 0.436, 0.430, 0.355, 0.265], [(0.36, 0.03), (0.70, 0.115), (0.93, 0.27), (1.0, 0.47), (0.91, 0.69), (0.55, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.045, 0.055, 0.065, 0.070, 0.070, 0.065, 0.055, 0.045)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.018, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.480, z(0.007)), (0.021, 0.478, z(0.0085)), (0.036, 0.473, z(0.013)), (0.044, mouth(0.018) + 0.022, z(0.020))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.042, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.60, 0.60, 0.60, 0.60, 0.605, 0.61, 0.59, 0.55], BODY_SHAPE),
        section(0.78, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.11, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(1.32, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.147, y=0.478, radius=0.054)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.32    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (238, 2), "pectoral": (347, 2), "eye": (418, 2), "jaw": (456, 2), "mouth": (478, 4), "gills": (488, 4),
          "dorsal_1": (238, 72), "dorsal_2": (348, 72), "anal": (438, 72), "pelvic": (440, 44)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 14, 10           # rays of the dorsal fin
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
    """Low spines of even height, then soft rays that run out into a pointed lobe."""
    spines = [0.066, 0.098, 0.120, 0.132, 0.136, 0.137, 0.136, 0.134, 0.132, 0.130, 0.129, 0.129, 0.130, 0.133]
    soft = [0.148, 0.174, 0.210, 0.252, 0.288, 0.222, 0.162, 0.122, 0.094, 0.076]
    bases = np.concatenate([np.linspace(0.52, 0.52 + 0.04 * (SPINES - 1), SPINES), np.linspace(1.066, 1.245, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 13, 18, 23], [28, 40, 46, 56, 70, 76]))


def anal_rays():
    """Two spines, the first tiny, and ten soft rays with a pointed lobe like the one above."""
    lengths = [0.034, 0.082, 0.112, 0.138, 0.164, 0.192, 0.224, 0.254, 0.196, 0.144, 0.108, 0.080]
    bases = np.concatenate([[0.972, 0.994], np.linspace(1.018, 1.245, 10)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 2, 7, 11], [40, 49, 64, 75]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [1.472, 1.486, 1.580, 1.715, 1.830, 1.885, LENGTH + 0.001])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.009, 0.026, 0.056, 0.102, 0.138, 0.172])
    caudal = [((1.375 + 0.02 * (1 - abs(t)), AXIS + 0.080 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # the upper rays are the longest, which gives a rounded point
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.100, 0.155, 0.220, 0.285, 0.340, 0.365, 0.345])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -14, 1]))
        base = np.array([0.008 * t, 0.034 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.300, 0.050), (0.375, 0.040), (0.275, -0.002), (0.228, -0.032), (0.185, -0.054), (0.138, -0.068)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.022, -0.022, 6), pelvic_tips)]
    more = dict(pad=0.014, embed=0.028)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 8, SPLIT], **more),
        "dorsal_2": Fin(second, [0, 4, 8, 10, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 7, 9, 11], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.014, embed=0.05),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.092, 0.352, z(0.452)])
PECTORAL_ALONG = unit([0.34, -0.08, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.036, 0.254, z(0.535)])
PELVIC_ALONG = unit([0.20, -0.23, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.485, 0))
    body = model.bone("body", "root", (0, 0.485, z(0.68)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.385, z(0.080)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.52)), z(0.52)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.972)), z(0.972)))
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
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.03)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.60, z(0.05)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.045), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j], 0) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.010):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.002, 0.96, tongue=0.001), jaw_ring(0.020), jaw_ring(0.045), jaw_ring(0.081, 1.015) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.41, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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

    foot, rim, dome = circle(SOCKET, -0.003), circle(EYE_RIM, 0.0065), circle(0.66, 0.0155)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.012)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the browns are painted brighter
# than they look on a living fish; in that light they come out as dark as they should.

NIGHT = (47, 39, 53)            # the violet black of the fins
BLUE = (84, 88, 196)            # the edge of the dorsal fin
GOLD = (240, 190, 84)
NET = ([0.00, 0.10, 0.28, 0.50, 0.72, 0.88, 1.00],
       [(56, 47, 45), (63, 51, 51), (68, 53, 55), (67, 51, 53), (74, 57, 56), (104, 85, 78), (132, 114, 105)])
HEAD = ([0.00, 0.10, 0.28, 0.48, 0.66, 0.82, 1.00],
        [(66, 60, 43), (78, 70, 47), (90, 79, 51), (99, 85, 57), (112, 96, 69), (134, 118, 98), (154, 141, 127)])

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another. Row 0 passes over the root of the pectoral fin.
ROW_ZERO = ([0.45, 0.90, 1.15, 1.40], [0.462, 0.460, 0.449, 0.440])
ROW_WIDTH = ([0.45, 0.85, 1.10, 1.25, 1.40], [0.0565, 0.0555, 0.0455, 0.0390, 0.0340])
SCALE_LENGTH = ([0.0, 0.45, 0.90, 1.40], [0.0440, 0.0440, 0.0420, 0.0330])
_AT = np.linspace(0, 1.6, 801)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h):
    """Row and column of the scale at a place, and where on it the place lies: from its middle, -1..1
    across the row, and 0..1 from its front to its free rear edge."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = np.interp(d, _AT, _COLUMNS) + 0.5 * (number % 2)
    column = np.floor(along)
    return number, column, (row - number) * 2, along - column


def scale_shape(across, cx, high, long):
    """Below 1 inside the bright middle of a scale: straight in front, rounded towards its free edge."""
    return (np.abs(across) / high) ** 3 + (np.abs(cx - 0.50) / long) ** 3 + 0.35 * step(0.50, 0.85, cx) * np.abs(across) / high


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)

    # The dark net first, then the middle of every scale on it.
    colour = mix(ramp(t, *HEAD) * 0.94, ramp(t, *NET), step(0.40, 0.66, d + 0.05 * (noise(d * 12, h * 12, 8) - 0.5)))
    colour = mix(colour, (72, 56, 70), 0.35 * step(1.0, 1.3, d))
    golden = np.interp(number, [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], [0.0, 0.06, 0.18, 0.42, 0.78, 1.0, 1.0, 0.95, 0.70, 0.35, 0.10]) \
        * np.interp(d, [0.43, 0.52, 0.66, 1.08, 1.26, 1.40], [0.25, 0.60, 1.0, 1.0, 0.55, 0.20])
    far = scale_shape(across, cx, np.interp(golden, [0, 0.5, 1], [0.82, 0.68, 0.60]), np.interp(golden, [0, 0.5, 1], [0.41, 0.36, 0.33]))
    spot, core = far < 1.0, far < 0.50
    plain = colour * 1.22 + (5, 4, 0)
    fill = mix(plain, GOLD, np.clip(golden * (0.80 + 0.30 * chance), 0, 1) * 0.86)
    shown = step(0.965, 0.86, t) * step(1.44, 1.36, d) * step(0.0, 0.03, t)
    colour = mix(colour, fill, shown * (0.70 * spot + 0.30 * core))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.92, 1.02, 1.07, 1.03, 0.98, 0.94, 0.98, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 9, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: into the black of the fin
    colour = mix(colour, NIGHT, 0.85 * step(1.30, 1.43, d))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.03) * (d > 0.51) * (d < 1.25) - 0.12 * (t > 0.975) * (d > 0.97) * (d < 1.25))[..., None]
    # shadow behind the gill cover, and the black spot at the root of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.8) * (k < 6.5))[..., None]
    spot = np.hypot((d - 0.452) / 0.034, (y - 0.382) / 0.030)
    colour = mix(colour, (24, 20, 26), 0.95 * step(1.10, 0.92, spot))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, h), colour)


def paint_head(mask, y, d, k, ring, t, h):
    """Olive brown and plain; its shapes are the bones under the skin."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    head = ramp(t, *HEAD)
    head = mix(head, (74, 61, 54), 0.55 * step(0.12, 0.02, d) * step(0.62, 0.30, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.86, 0.95, 1.04, 1.02, 0.99, 0.95, 1.0])[..., None]
    head *= (1 + 0.08 * (noise(d * 26, h * 24, 2) - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    sides = step(0.92, 0.80, t)     # on the level throat a height says nothing about the place

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.296, 0.545), (0.302, 0.470), (0.298, 0.390), (0.280, 0.335), (0.235, 0.316), (0.18, 0.330)]
    line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.316, 0.335, 0.390, 0.470, 0.545], [0.235, 0.280, 0.298, 0.302, 0.296])) & (y < 0.60)
    cheek = ~behind & (d > 0.09) & (y < 0.52)
    head *= (1 + sides * cheek * (0.10 * step(0.10, 0.01, np.hypot(d - 0.235, (y - 0.395) * 1.2)) - 0.12 * step(0.030, 0.004, line)))[..., None]
    head = mix(head, (134, 112, 82), 0.34 * behind * sides * step(0.006, 0.014, line) * step(0.050, 0.020, line))
    head = mix(head, (62, 50, 46), 0.55 * sides * (line < 0.0042) * step(0.545, 0.49, y))
    # scales: on the nape and the gill cover, and a few on the cheek, where they catch an olive gold
    number, column, across, cx = scales(d, h)
    rim = scale_shape(across, cx, 0.82, 0.41) > 1
    scaled = step(0.17, 0.27, d) * step(0.93, 0.84, t) * (np.hypot(d - EYE["d"], y - EYE["y"]) > EYE["radius"] * 1.45)
    head *= (1 + scaled * (0.05 - 0.15 * rim) * np.interp(d, [0.17, 0.40], [0.4, 1.0]))[..., None]
    head = mix(head, (172, 142, 78), scaled * ~rim * 0.30 * step(0.62, 0.30, np.hypot((d - 0.37) / 0.16, (y - 0.43) / 0.15) * 0.62) * paintkit.cell_random(column, number + 40, 5))
    # dark edge of the gill cover, folds of the throat
    head = mix(head, (54, 42, 42), 0.30 * (ring > GILL_RING - 0.055) * (k > 2.4) * (k < 6.6))
    head = mix(head, (24, 20, 26), 0.92 * step(1.10, 0.92, np.hypot((d - 0.440) / 0.030, (y - 0.382) / 0.030)))

    # Lips around a small mouth, a fold behind them, one nostril a side as in all damselfishes.
    cleft = mouth(d)
    height = np.interp(d, [0.018, 0.042, 0.062, 0.080], [0.022, 0.017, 0.013, 0.006])
    front = (y > cleft - 0.006) & (d < 0.080)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.2) | (y < cleft + height + 0.007))
    head = mix(head, (116, 96, 94), 0.75 * lip)
    head = mix(head, (58, 46, 46), 0.50 * fold)
    head = mix(head, (44, 32, 36), 0.85 * step(0.084, 0.074, d) * (y > cleft - 0.010) * (y < cleft + 0.0050))
    head = mix(head, (34, 27, 30), 0.85 * (np.hypot(d - 0.074, y - 0.510) < 0.0070))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(114, 97, 92), (116, 99, 88), (122, 106, 86), (138, 123, 106), (154, 141, 127)])
    colour = mix(colour, (76, 60, 56), 0.45 * (np.abs(k - 1.72) < 0.16) * step(0.012, 0.024, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 28, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (84, 69, 64), step(1.1, 0.4, ring))      # the foremost facet is the lip, and catches the most light
    return mix(colour, (70, 52, 54), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """Large black pupil in a thin golden ring, a dusky iris around it, one highlight; around it the
    raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(142, 122, 84), (122, 102, 66), (88, 74, 52)])
    colour = np.where((radius < 0.72)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(246, 214, 118), (232, 186, 78)]), colour)
    colour = np.where((radius <= 0.57)[..., None], (14, 13, 20), colour)
    colour = np.where((radius > 0.97)[..., None], (66, 54, 46), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(116, 96, 78), (102, 84, 66), (90, 75, 58), (78, 66, 52)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.0125), np.abs(b - 0.0125)) < 0.0055)[..., None], (244, 244, 240), colour)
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
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky brown at
    the base, violet black above, with a blue edge."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(76, 62, 60), (66, 54, 64), (55, 46, 68), (52, 45, 74)])
    colour = mix(colour, NIGHT, 0.6 * step(SPINES - 2, SPINES + 4, place))
    colour *= (1 + 0.10 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.16 * step(0.20, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, (76, 65, 82), THIN, 0.45, first=SPINES), colour)
    colour = np.where(((m.ray < 0.0044) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(96, 80, 74), (88, 74, 82), (90, 84, 122)]), colour)
    # behind each spine the membrane falls away from its tip: the jagged edge of the front part
    notch = np.interp(m.cell, [0, 5, SPINES - 2], [0.32, 0.24, 0.20])
    limit = np.where(soft, 1 - 0.05 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    # and the short hindmost rays stand free at their tips
    limit = np.where(m.cell >= SPINES + 4, 1 - 0.30 * np.sin(np.pi * np.clip(m.across, 0, 1)), limit)
    border = from_edge(m, dorsal_rays()) - (1 - limit) * 0.13
    colour = mix(colour, BLUE, 0.85 * step(0.0165, 0.0135, border) * step(SPINES + 5.5, SPINES + 3.5, place))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0044)) & (m.along <= 1.02))


def paint_anal(m):
    """Violet black with a brown base and a faint blue line along the front edge."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(92, 76, 70), (62, 50, 60), NIGHT])
    colour *= (1 + 0.12 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (80, 67, 80), THIN, 0.40, first=2)
    limit = np.where(m.cell >= 7, 1 - 0.30 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = mix(colour, (78, 82, 168), 0.65 * (from_edge(m, anal_rays()) < 0.0095) * step(8.0, 6.5, place))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m):
    """Dusky, with the pale bluish spine and first ray that show from afar."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(84, 67, 65), (70, 57, 64), (55, 46, 60)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (98, 84, 92), THIN, 0.4, first=1)
    colour = mix(colour, (118, 112, 132), 0.85 * (m.inside & (m.cell == 0) & (m.across < 0.62)) * step(0.0, 0.25, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m):
    """Two black lobes; what lies between them is clear in life and left out here, but for the
    ends of the rays that fray its edge."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(66, 54, 60), (54, 45, 57), NIGHT, (42, 35, 50)])
    colour = mix(colour, (98, 86, 100), 0.50 * step(0.50, 0.15, outer) * step(0.35, 0.8, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5))
    colour = mix(colour, (74, 63, 80), 0.35 * lines * step(0.12, 0.40, m.along))
    colour = mix(colour, (72, 72, 128), 0.55 * (outer > 0.955) * step(0.1, 0.3, m.along))      # a bluish outer edge
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: here close to the tone of the flank behind it, with paler rays, so that it reads
    as a veil and not as a plate."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(56, 45, 47), (88, 71, 67), (94, 78, 76), (102, 88, 92)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (126, 108, 102), THIN, 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.0065) & (m.cell + m.across < 0.6))[..., None], (76, 62, 66), colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


# ---------------------------------------------------------------------------------------------
# The young, on the same model: near-black blue with electric blue lines and rows of blue scales, as in photographs of
# living fish of a few centimetres. The marks are drawn by the place on the girth `t`, 0 on the back and 1 under the
# belly, so they run on over the joints, and are broader than in life, or the fish would be a black one from afar.

INK = (13, 16, 46)              # back, belly and fins
DEEP = (13, 28, 152)            # between the rows of the flank: blue already, for a small picture blends it with them
GLOW = ([0.0, 0.40, 1.0], [(24, 92, 255), (30, 138, 255), (100, 204, 255)])     # from the edge of a line to its middle
SPOT = ([0.0, 0.40, 1.0], [(28, 70, 255), (36, 98, 255), (62, 140, 255)])     # the same for the scales, nearer to cobalt
FLASH = (66, 180, 255)          # leading edges of the fins
ROWS = 6                        # rows of blue scales between the line along the back and the belly

# The line from the snout over the eye along the back, and the lower end of the rows, which becomes a line on the tail.
UPPER = ([0.075, 0.15, 0.25, 0.40, 0.55, 0.70, 0.90, 1.10, 1.25, 1.40], [0.285, 0.290, 0.245, 0.180, 0.130, 0.110, 0.110, 0.125, 0.150, 0.200])
LOWER = ([0.20, 0.45, 0.80, 1.00, 1.25, 1.40], [0.80, 0.90, 0.93, 0.93, 0.90, 0.84])
SNOUT = [(0.000, 0.462), (0.030, 0.490), (0.080, 0.531)]                                        # its start, on the side view
CHEEK = [(0.030, 0.396), (0.080, 0.386), (0.150, 0.381), (0.215, 0.396), (0.280, 0.425)]        # the line below the eye


def girth_at(d):
    """Way from the middle of the back round to the middle of the belly."""
    return np.interp(d, [0.075, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00, 1.20, 1.40], [0.313, 0.418, 0.507, 0.582, 0.637, 0.612, 0.494, 0.300, 0.181])


def paint_young_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    girth = girth_at(d)
    upper, lower = np.interp(d, *UPPER), np.interp(d, *LOWER)
    along = np.interp(d, _AT, _COLUMNS)

    # The ground: blue on the flank, nearly black on back and belly.
    flank = step(upper - 0.02, upper + 0.04, t) * step(lower + 0.05, lower - 0.04, t) * step(0.20, 0.36, d)
    colour = mix(np.broadcast_to(np.array(INK, float), (*d.shape, 3)), DEEP, flank)
    colour *= (1 + 0.25 * (noise(d * 26, h * 26, 41) - 0.5))[..., None]

    # Rows of scales, parallel to the line above them. The first is broken, which leaves that line standing free.
    place = (t - upper) / (lower - upper) * ROWS
    number = np.round(place)
    across = (place - number) * 2
    shifted = along + 0.5 * (number % 2)
    column, cx = np.floor(shifted), shifted - np.floor(shifted)
    chance = paintkit.cell_random(column, number + 60, 43)
    size = np.where(number == 1, 0.60 + 0.26 * (chance > 0.35), 0.80 + 0.18 * chance)
    size = size * np.where((number == 1) & (chance < 0.18), 0, 1) * np.interp(d, [0.20, 0.30, 0.42], [0.95, 1.12, 1.0])
    reach = (np.abs(across) / np.maximum(size, 0.01)) ** 2.4 + (np.abs(cx - 0.5) / 0.50) ** 2.8
    # On the cheek they are loose patches, which begin behind the eye scale by scale and not at a straight edge.
    front = d - (cx - 0.5) * 0.044 - 0.07 * (chance - 0.5)
    shown = (number >= 1) & (number <= ROWS) & (front > np.interp(t, [0.2, 0.5, 0.9], [0.250, 0.250, 0.290])) & (d < 1.40)
    light = np.clip(1.15 - reach, 0, 1) * (0.55 + 0.45 * chance)
    colour = np.where((shown & (reach < 1))[..., None], ramp(light, *SPOT), colour)

    # The line along the back, notched by the scales it runs over; on the snout both sides meet.
    behind = np.abs(t - upper) * girth
    ahead, _ = paintkit.polyline_distance(d, y, SNOUT)
    width = np.interp(d, [0.0, 0.08, 0.16, 0.40, 0.70, 1.10, 1.30, 1.40], [0.018, 0.019, 0.021, 0.030, 0.032, 0.029, 0.024, 0.024])
    notch = np.where(d > 0.24, 1 - 0.22 * (np.abs(along - np.floor(along) - 0.5) > 0.36), 1)
    line = np.where(d < 0.078, ahead, behind) / (width * notch)
    colour = np.where((line < 1)[..., None], ramp(1 - line, *GLOW), colour)
    # below the eye across the cheek
    cheek, _ = paintkit.polyline_distance(d, y, CHEEK)
    cheek = cheek / np.interp(d, [0.03, 0.10, 0.16, 0.28], [0.012, 0.020, 0.024, 0.016])
    colour = np.where(((cheek < 1) & (ring > 2.4) & (k > 2))[..., None], ramp(1.25 - cheek, *GLOW), colour)
    # Both lines close round the end of the tail, on which the blue ends.
    colour = mix(colour, ramp(0.35 + 0.65 * paintkit.cell_random(column, number, 47), *GLOW), 0.85 * step(1.31, 1.35, d) * (t > 0.10) * (t < 0.90))
    colour = mix(colour, INK, step(1.40, 1.43, d))
    # a patch of blue scales on the nape, wider behind
    nape = (t * girth < np.interp(d, [0.29, 0.33, 0.41, 0.43], [0.008, 0.016, 0.040, 0.030])) & (d > 0.29) & (d < 0.43)
    colour = np.where(nape[..., None], ramp(0.35 + 0.5 * chance, *GLOW), colour)

    # Form, softly, and the little relief of the head: gill cover, mouth and nostril.
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.72, 0.90, 1.0], [1.0, 1.0, 1.04, 1.02, 0.96, 0.88, 0.88])[..., None]
    colour = mix(colour, INK, 0.38 * (ring > GILL_RING - 0.03) * (ring < GILL_RING + 1.06) * (k > 2.6) * (k < 6.5))
    colour = mix(colour, INK, 0.95 * step(1.15, 0.90, np.hypot((d - 0.447) / 0.030, (y - 0.382) / 0.028)))
    colour = mix(colour, INK, 0.9 * step(0.084, 0.074, d) * (y > mouth(d) - 0.010) * (y < mouth(d) + 0.0050))
    return colour


def paint_young_jaw(attrs):
    """Dark, with the beginning of the line across the cheek."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = np.broadcast_to(np.array(INK, float), (*d.shape, 3))
    return np.where(((k > 1.18) & (k < 1.95) & (d > 0.010))[..., None], ramp(1 - np.abs(k - 1.55) / 0.40, *GLOW), colour)


def paint_young_eye(attrs):
    """Dark, with a narrow blue ring round the pupil and a blue rim, brightest above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(24, 34, 84), (18, 24, 62)])
    colour = np.where(((radius > 0.55) & (radius < 0.68))[..., None], (92, 128, 196), colour)
    colour = np.where((radius <= 0.55)[..., None], (9, 9, 18), colour)
    rim = ramp(b / EYE["radius"], [-1.2, -0.3, 0.3, 1.1], [(26, 92, 236), (18, 40, 128), (28, 96, 240), (84, 184, 255)])
    colour = np.where((radius > 1.00)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.0125), np.abs(b - 0.0125)) < 0.0055)[..., None], (236, 244, 255), colour)


def young_fin(m, first=0):
    """Dark membrane, a little bluer at the root, with rays that just show."""
    colour = ramp(m.along, [0.0, 0.25, 1.0], [(22, 48, 150), (17, 26, 78), (15, 18, 52)])
    colour *= (1 + 0.14 * (noise(m.position * 44, m.along * 6, 51) - 0.5))[..., None]
    return rays_of(m, colour, (34, 52, 118), THIN, 0.6, first=first)


def paint_young_dorsal(m, first, last):
    """Dark, with blue at the root and on the edge between the spines."""
    alpha = paint_dorsal(m, first, last)[1]
    place = m.cell + m.across
    colour = young_fin(m, first=SPINES)
    colour = mix(colour, (30, 96, 246), 0.85 * step(0.20, 0.08, m.along + 0.10 * (np.abs(m.across - 0.5) > 0.3)))
    colour = mix(colour, FLASH, 0.75 * step(0.0200, 0.0150, from_edge(m, dorsal_rays()) - 0.02 * (m.cell < SPINES - 1) * m.across) * step(SPINES + 5.5, SPINES + 3.5, place))
    return colour, alpha


def paint_young_anal(m):
    alpha = paint_anal(m)[1]
    colour = young_fin(m, first=2)
    colour = mix(colour, (30, 96, 246), 0.8 * step(0.16, 0.06, m.along))
    return mix(colour, FLASH, 0.95 * (from_edge(m, anal_rays()) < 0.034) * step(8.5, 7.0, m.cell + m.across)), alpha


def paint_young_pelvic(m):
    alpha = paint_pelvic(m)[1]
    return mix(young_fin(m, first=1), FLASH, 0.95 * (m.cell + m.across < 0.85)), alpha


def paint_young_caudal(m):
    """Dark lobes with a blue outer edge that fades towards the tips."""
    alpha = paint_caudal(m)[1]
    outer = np.abs(m.position * 2 - 1)
    colour = mix(young_fin(m), (30, 96, 246), 0.7 * step(0.18, 0.06, m.along))
    return mix(colour, (38, 124, 255), 0.9 * (outer > 0.92) * step(0.85, 0.45, m.along)), alpha


def paint_young_pectoral(m):
    """Clear in life. Here it is as blue as the flank behind it on average, so that it does not lie on the rows as a dark plate."""
    alpha = paint_pectoral(m)[1]
    colour = ramp(m.along, [0.0, 0.15, 1.0], [INK, (28, 70, 220), (32, 82, 236)])
    return rays_of(m, colour, (56, 122, 255), THIN, 0.7, branch=0.62), alpha


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = (paint_young_skin(attrs) if young else paint_skin(skin, attrs))[skin]
    alpha |= skin
    ring = attrs[..., 4]
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = (paint_young_jaw if young else paint_jaw)(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (112, 74, 76)), ("gills", (18, 30, 92) if young else (88, 74, 60))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = (paint_young_eye if young else paint_eye)(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    if young:
        painters = {"dorsal_1": lambda m: paint_young_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_young_dorsal(m, SHARED, len(whole)),
                    "anal": paint_young_anal, "pelvic": paint_young_pelvic, "caudal": paint_young_caudal, "pectoral": paint_young_pectoral}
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
    reach = JOINTS[0] - 0.52
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering in midwater, as the schools do all day: the pectoral fins scull busily, three strokes
    # a second, while the body hangs almost still and the tail only trails after.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-20 + 22 * animkit.sine(phase, 6, l)), s * 12 * animkit.sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second from a stiff body, the pectoral fins still rowing at their own pace.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 50), ("tail", 11.0, 105), ("caudal_fin", 17.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.030, 0.018)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 10, sign * 8))
    fold_dorsal(dart, 0.088, 0.070)
    dart.hold("anal_fin", "position", (0, 0.025, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.365 + 0.11 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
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
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
