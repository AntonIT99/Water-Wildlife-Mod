"""Blacksmith (Chromis punctipinnis), adult and young: model, textures and animations.

    python tools/species/blacksmith.py            writes the asset files, with a second texture for the young
    python tools/species/blacksmith.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from a photograph of a fresh adult
exactly from the side: the scales end at 80 % of the total length, the body is a little over 30 % of it
deep, so more slender than most damselfishes, and the tail is forked by a third of its length only.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blacksmith"
WIDTH, HEIGHT = 512, 256
DENSITY = 120       # texels per unit: a texel is 0.5 mm of fish, and a scale of the flank 11 x 11 texels
EYE_DENSITY = 170
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.632, 0.545, 0.055),
    (0.050, 0.702, 0.495, 0.085),
    (0.130, 0.785, 0.440, 0.112),
    (0.200, 0.860, 0.400, 0.130),
    (0.300, 0.956, 0.352, 0.150),
    (0.420, 1.036, 0.306, 0.171),
    (0.560, 1.098, 0.264, 0.189),
    (0.720, 1.144, 0.230, 0.203),
    (0.880, 1.170, 0.210, 0.211),
    (1.020, 1.180, 0.201, 0.213),
    (1.180, 1.182, 0.200, 0.211),
    (1.340, 1.168, 0.208, 0.205),
    (1.500, 1.138, 0.226, 0.194),
    (1.640, 1.098, 0.252, 0.180),
    (1.780, 1.044, 0.288, 0.162),
    (1.900, 0.988, 0.326, 0.144),
    (2.030, 0.922, 0.372, 0.124),
    (2.160, 0.852, 0.416, 0.104),
    (2.260, 0.806, 0.443, 0.089),
    (2.380, 0.768, 0.460, 0.071),
    (2.480, 0.752, 0.462, 0.055),
    (2.570, 0.752, 0.458, 0.040),
])
MOUTH_CORNER = 0.130
JOINTS = (1.64, 2.18, 2.51)       # body | rear | tail | caudal fin
AXIS = 0.605                      # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.50, 0.045), (0.87, 0.190), (1.00, 0.44), (0.86, 0.72), (0.48, 0.930)]
REAR_SHAPE = [(0.52, 0.060), (0.88, 0.215), (1.00, 0.46), (0.86, 0.72), (0.48, 0.925)]
TAIL_SHAPE = [(0.58, 0.080), (0.92, 0.250), (1.00, 0.50), (0.90, 0.75), (0.54, 0.920)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.007, 0.018, 0.021, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, sloping down to a corner well before the eye."""
    return 0.588 - d * (0.588 - 0.532) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.50 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate.
    `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.0015, z(d)), (0.3 * w, m - 0.002, z(d)), (0, m - 0.002, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.07], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.52, 0.035), (0.90, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    cheek = section([0.47, 0.47, 0.465, 0.455, 0.435, 0.375, 0.31], [(0.50, 0.040), (0.90, 0.200), (1.0, 0.66), (0.85, 0.85), (0.46, 0.958)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.275, 0.275, 0.275, 0.275, 0.265, 0.24, 0.21], [(0.52, 0.035), (0.90, 0.20), (1.0, 0.66), (0.87, 0.85), (0.48, 0.955)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.275 - MOUTH_CORNER) / (0.46 - MOUTH_CORNER)
    gill = section([0.70, 0.70, 0.705, 0.730, 0.735, 0.62, 0.48], [(0.50, 0.045), (0.87, 0.180), (1.0, 0.46), (0.87, 0.72), (0.48, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.055, 0.075, 0.100, 0.110, 0.100, 0.075, 0.055)
    return [
        snout(0.00, [(0.62, 0.14), (0.95, 0.48)]),
        snout(0.050, [(0.60, 0.10), (0.94, 0.40)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.98, 0.98, 0.98, 0.99, 1.00, 0.97, 0.92], BODY_SHAPE),
        section(1.31, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.91, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.34, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.282, y=0.708, radius=0.079)
EYE_RIM = 1.06   # the ball reaches this far beyond the iris itself
SOCKET = 1.34    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (330, 2), "pectoral": (420, 104), "pelvic": (420, 150), "eye": (330, 104), "jaw": (376, 104),
          "mouth": (400, 104), "gills": (410, 104), "dorsal_1": (2, 176), "dorsal_2": (150, 176), "anal": (290, 176)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 13, 11           # rays of the dorsal fin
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
    """Spines of even height, then soft rays that run out into a lobe swept back."""
    spines = [0.130, 0.178, 0.208, 0.220, 0.222, 0.220, 0.216, 0.212, 0.208, 0.205, 0.204, 0.206, 0.212]
    soft = [0.226, 0.250, 0.284, 0.328, 0.382, 0.436, 0.400, 0.300, 0.196, 0.116, 0.060]
    bases = np.concatenate([np.linspace(0.80, 0.80 + (JOINTS[0] - 0.80) / SPLIT * (SPINES - 1), SPINES), np.linspace(1.775, 2.17, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 18, 23], [22, 30, 36, 46, 62, 72]))


def anal_rays():
    """Two spines, the first tiny, and eleven soft rays with a lobe like the one above."""
    lengths = [0.070, 0.168, 0.218, 0.250, 0.282, 0.316, 0.354, 0.388, 0.384, 0.304, 0.204, 0.122, 0.064]
    bases = np.concatenate([[1.650, 1.690], np.linspace(1.735, 2.165, 11)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 2, 7, 12], [34, 44, 60, 72]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [2.885, 2.896, 2.955, 3.045, 3.145, LENGTH + 0.001, 3.165])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.024, 0.082, 0.156, 0.238, 0.290, 0.322])
    caudal = [((2.50 + 0.03 * (1 - abs(t)), AXIS + 0.140 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 17):  # the upper rays are the longest, which gives a rounded point
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.20, 0.30, 0.41, 0.52, 0.61, 0.645, 0.600])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -13, 1]))
        base = np.array([0.015 * t, 0.062 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.375, 0.070), (0.490, 0.050), (0.420, -0.002), (0.355, -0.046), (0.290, -0.080), (0.215, -0.100)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.035, -0.035, 6), pelvic_tips)]
    more = dict(pad=0.020, embed=0.046)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 8, SPLIT], **more),
        "dorsal_2": Fin(second, [0, 5, 8, 10, len(second) - 1], **more),
        "anal": Fin(anal, [0, 2, 7, 9, 12], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.020, embed=0.08),
        "pectoral": Fin(pectoral, [0, 4, 10, 16], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.176, 0.520, z(0.800)])
PECTORAL_ALONG = unit([0.34, -0.06, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.066, 0.246, z(0.960)])
PELVIC_ALONG = unit([0.20, -0.25, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.69, 0))
    body = model.bone("body", "root", (0, 0.69, z(1.15)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.505, z(0.145)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.80)), z(0.80)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.65)), z(1.65)))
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
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.95, z(0.05)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 6]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.075), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.016):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0015, z(d)), *below], d)
    chin = Loft([jaw_ring(0.004, 0.97, tongue=0.0015), jaw_ring(0.050), jaw_ring(0.145, 1.015) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.53, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.013)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided ball inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))]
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

    foot, ball = circle(SOCKET, -0.006), circle(EYE_RIM * 0.94, 0.017)
    faces = [[foot[j], foot[(j + 1) % 8], ball[(j + 1) % 8], ball[j]] for j in range(8)]
    faces += [[ball[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.020)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the slate blues are painted brighter
# than they look on a living fish. Each painter takes `young` and paints either coat on the same shapes.

GIRTH = [0.00, 0.08, 0.22, 0.42, 0.62, 0.82, 1.00]
SLATE = [(62, 80, 120), (70, 91, 134), (88, 116, 162), (108, 146, 198), (124, 163, 214), (148, 184, 226), (172, 199, 228)]
FACE = [(62, 80, 120), (72, 92, 136), (92, 118, 162), (112, 146, 196), (128, 163, 210), (152, 184, 222), (174, 199, 226)]
SPOT = (24, 28, 46)
BLUE = (112, 200, 255)          # the bright edges of the fins
FIN = (74, 92, 130)             # the membranes of a grown fish

VIOLET = [(58, 100, 136), (68, 110, 152), (92, 118, 176), (116, 130, 194), (132, 142, 198), (146, 154, 200), (156, 164, 202)]
ORANGE = [(214, 134, 36), (230, 142, 32), (244, 152, 30), (250, 160, 34), (250, 166, 44), (246, 174, 66), (240, 180, 86)]
GLINT = (140, 190, 244)
YELLOW = (240, 186, 48)

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another.
ROW_ZERO = ([0.75, 1.50, 1.95, 2.55], [0.640, 0.640, 0.622, 0.606])
ROW_WIDTH = ([0.75, 1.40, 1.85, 2.15, 2.60], [0.093, 0.090, 0.075, 0.060, 0.050])
SCALE_LENGTH = ([0.0, 0.75, 1.60, 2.55], [0.090, 0.092, 0.088, 0.068])
_AT = np.linspace(0, 2.8, 1401)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h):
    """Row and column of the scale at a place, and where on it the place lies: from its middle, -1..1
    across the row, and 0..1 from its front to its free rear edge."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = np.interp(d, _AT, _COLUMNS) + 0.5 * (number % 2)
    column = np.floor(along)
    return number, column, (row - number) * 2, along - column


def free_edge(across, cx):
    """Whether a place lies in the dark crescent along the free rear edge of its scale."""
    edge = 0.97 - 0.34 * np.abs(across) ** 2.2
    return (cx < edge + 0.02) & (cx > edge - 0.15)


def yellowness(d, h):
    """How far the young have turned orange at a place: from below the first soft rays backwards, a little earlier on the back."""
    return step(1.36, 1.86, d + 0.10 * (h - 0.6) + 0.10 * (noise(d * 9, h * 9, 8) - 0.5))


def form(t):
    """Form, painted softly and the same on both sides, because the game lights each facet flat."""
    return np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.86, 0.93, 1.01, 1.05, 1.03, 0.99, 0.95, 0.97, 1.0])[..., None]


def paint_skin(attrs, young):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)
    edge = free_edge(across, cx)
    shown = step(0.97, 0.90, t) * step(0.0, 0.03, t)
    if young:
        turned = yellowness(d, h)
        colour = mix(ramp(t, GIRTH, VIOLET), ramp(t, GIRTH, ORANGE), turned)
        colour = mix(colour, (250, 168, 42), 0.75 * step(2.30, 2.56, d))      # into the yellow of the fin
        colour *= (1 - 0.15 * edge * shown * (1 - 0.6 * turned))[..., None]
        glint = (across / 0.68) ** 2 + ((cx - 0.52) / 0.21) ** 2 < 1
        strength = np.interp(t, [0.05, 0.20, 0.40, 0.70, 0.85], [0.25, 0.60, 0.85, 0.70, 0.15]) * step(1.90, 1.30, d) * (0.65 + 0.35 * chance)
        colour = mix(colour, GLINT, 0.62 * strength * glint)
    else:
        colour = ramp(t, GIRTH, SLATE)
        colour = mix(colour, (92, 112, 146), 0.35 * step(2.2, 2.6, d))
        colour *= (1 - 0.11 * edge * shown + 0.05 * (chance - 0.5) * shown)[..., None]
        # The black spots: one on a scale, small and apart, from the stalk of the tail forward to mid-body,
        # where they shrink and fade; none on the belly.
        reach = step(1.12, 1.66, d - 0.45 * np.clip(t - 0.45, 0, 1) + 0.10 * (chance - 0.5))
        reach = reach * np.interp(t + 0.10 * (chance - 0.5), [0.02, 0.06, 0.62, 0.80], [0, 1, 1, 0])
        size = 0.70 + 0.30 * reach
        rows, columns = np.interp(d, *ROW_WIDTH) / 2, np.interp(d, *SCALE_LENGTH)
        spot = np.hypot(across * rows / (0.0135 * size), (cx - 0.42) * columns / (0.0190 * size))
        colour = mix(colour, SPOT, (spot < 1.0) * np.clip(reach * 0.9, 0, 0.68))
    colour *= form(t)
    colour *= (1 + 0.06 * (noise(d * 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.025) * (d > 0.79) * (d < 2.18) - 0.12 * (t > 0.98) * (d > 1.65) * (d < 2.18))[..., None]
    # shadow behind the gill cover, and the dark spot at the root of the pectoral fin
    colour *= (1 - 0.26 * step(GILL_RING + 1.18, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.5))[..., None]
    root = np.hypot((d - 0.800) / 0.048, (y - 0.528) / 0.072)
    colour = mix(colour, (30, 34, 58), (0.60 if young else 0.88) * step(1.12, 0.90, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, young), colour)


def paint_head(y, d, k, ring, t, h, young):
    """Plain slate, darkest on the nape and between the eyes; its shapes are the bones under the skin."""
    head = ramp(t, GIRTH, VIOLET if young else FACE)
    head = mix(head, (60, 84, 116) if young else (74, 92, 130), 0.45 * step(0.26, 0.05, d) * step(0.60, 0.30, t))     # the darker snout
    head *= form(t)
    head *= (1 + 0.07 * (noise(d * 15, h * 14, 2) - 0.5))[..., None]
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.500, 0.830), (0.512, 0.700), (0.500, 0.560), (0.462, 0.470), (0.385, 0.425), (0.30, 0.440)]
    line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.425, 0.470, 0.560, 0.700, 0.830], [0.385, 0.462, 0.500, 0.512, 0.500])) & (y < 0.90)
    cheek = ~behind & (d > 0.16) & (y < 0.64)
    head *= (1 + sides * cheek * (0.08 * step(0.17, 0.02, np.hypot(d - 0.40, (y - 0.56) * 1.2)) - 0.10 * step(0.050, 0.006, line)))[..., None]
    head *= (1 + 0.09 * behind * sides * step(0.010, 0.024, line) * step(0.085, 0.035, line))[..., None]
    head *= (1 - 0.22 * sides * (line < 0.0062) * step(0.830, 0.72, y))[..., None]
    # scales on the nape and the gill cover, and fainter ones on the cheek
    number, column, across, cx = scales(d, h)
    rim = free_edge(across, cx)
    scaled = step(0.32, 0.50, d) * step(0.94, 0.85, t) * (np.hypot(d - EYE["d"], y - EYE["y"]) > EYE["radius"] * 1.5)
    head *= (1 + scaled * (0.01 - 0.11 * rim))[..., None]
    if young:
        glint = (across / 0.62) ** 2 + ((cx - 0.52) / 0.19) ** 2 < 1
        head = mix(head, GLINT, 0.50 * scaled * glint * paintkit.cell_random(column, number + 40, 9) * step(0.12, 0.25, t))
        # a pale blue line over the eye, and another from it to the lip
        bow = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
        head = mix(head, (92, 186, 232), 0.70 * (np.abs(bow - 1.47) < 0.085) * step(0.700, 0.740, y))
        head = mix(head, (92, 150, 232), 0.55 * (paintkit.segment_distance(d, y, (0.10, 0.640), (0.185, 0.690))[0] < 0.007))
    # dark edge of the gill cover, and the root of the pectoral fin where it reaches under it
    head = mix(head, (52, 62, 96), 0.38 * (ring > GILL_RING - 0.055) * (k > 1.5) * (k < 5.6))

    # Thick pale lips around a small mouth, a fold behind them, one nostril a side as in all damselfishes.
    cleft = mouth(d)
    height = np.interp(d, [0.03, 0.07, 0.11, 0.145], [0.046, 0.040, 0.030, 0.014])
    front = (y > cleft - 0.012) & (d < 0.142)
    lip = front & ((ring < 0.02) | (y < cleft + height))
    fold = front & ~lip & (ring > 0.5) & (y < cleft + height + 0.013)
    head = mix(head, (120, 128, 168) if young else (166, 180, 202), 0.80 * lip)
    head = mix(head, (56, 66, 98), 0.45 * fold)
    head = mix(head, (46, 48, 72), 0.80 * step(0.150, 0.138, d) * (y > cleft - 0.018) * (y < cleft + 0.0075))
    head = mix(head, (34, 40, 62), 0.85 * (np.hypot(d - 0.155, y - 0.742) < 0.0090))
    return head


def paint_jaw(attrs, young):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip, chin = ((116, 124, 164), VIOLET[-1]) if young else ((160, 175, 198), FACE[-1])
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [lip, lip, mix(np.array(lip, float), chin, 0.7), chin, chin])
    colour = mix(colour, (72, 84, 116), 0.42 * (np.abs(k - 1.80) < 0.13) * step(0.02, 0.05, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 17, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, np.array(lip) * 1.05, step(0.6, 0.1, ring))
    return mix(colour, (60, 62, 90), 0.45 * (k < 1.10))


def paint_eye(attrs, young):
    """Black pupil in a bright ring; around it an iris of orange-brown in the adult, dusky blue in the
    young, whose ring is silvery; then the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    up = b / EYE["radius"]
    if young:
        iris, ring = ramp(up, [-0.9, 0.9], [(104, 112, 156), (64, 92, 136)]), (226, 214, 206)
    else:
        iris, ring = ramp(up, [-0.9, 0.0, 0.9], [(190, 128, 62), (170, 108, 50), (118, 78, 50)]), (252, 200, 92)
    colour = np.where((radius < 0.70)[..., None], ring, iris)
    colour = np.where((radius <= 0.55)[..., None], (12, 13, 22), colour)
    colour = np.where((radius > 0.93)[..., None], (50, 56, 80), colour)
    rim = ramp(up, [-1.3, 0.0, 1.3], [(112, 134, 170), (92, 114, 152), (74, 94, 132)]) if not young else ramp(up, [-1.3, 0.0, 1.3], [(108, 114, 164), (86, 104, 150), (66, 98, 134)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.019), np.abs(b - 0.019)) < 0.0075)[..., None], (240, 246, 250), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


THIN = 0.0046   # half a ray, a little more than half a texel


def lengths_of(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def from_edge(m, rays, limit=1.0):
    """Distance of a place from the edge of a fin, along its rays; the edge lies at `limit` of their length."""
    return (limit - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths_of(rays))


def fin_spots(m, length, rows, first, last, reach=0.86):
    """Small dark spots on the membrane between the rays `first` to `last`, in rows along the fin."""
    way = m.along * length / rows
    row = np.floor(way)
    near = np.hypot((m.across - 0.5) * m.gap, (way - row - 0.5) * rows)
    odd = (m.cell + row) % 2 == 0
    return m.inside & odd & (m.cell >= first) & (m.cell <= last) & (m.along < reach) & (m.along > 0.04) & (near < 0.0125)


def paint_dorsal(m, first, last, young):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    place = m.cell + m.across
    long = np.interp(place, np.arange(SPINES + SOFT), lengths_of(dorsal_rays()))
    if young:
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(78, 104, 136), (92, 104, 138), (98, 112, 150)])
        turned = step(SPINES - 5, SPINES + 1, place + 1.5 * (1 - m.along))
        colour = mix(colour, ramp(m.along, [0.0, 0.5, 1.0], [(238, 166, 40), YELLOW, (232, 200, 80)]), turned)
        rays, spine = mix(np.full((*m.along.shape, 3), (112, 126, 162), float), (212, 150, 36), turned), (120, 136, 172)
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(70, 88, 126), FIN, (70, 88, 128), (74, 96, 142)])
        colour = mix(colour, (92, 110, 144), 0.5 * step(SPINES - 2, SPINES + 4, place))
        rays, spine = np.array((104, 124, 158), float), (100, 120, 156)
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.14 * step(0.20, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, rays, THIN, 0.55, first=SPINES), colour)
    colour = mix(colour, spine, 0.75 * ((m.ray < 0.0058) & ~soft))
    if not young:
        colour = mix(colour, SPOT, 0.6 * fin_spots(m, long, 0.050, SPINES - 4, SPINES + SOFT))
    # behind each spine the membrane falls away from its tip: the serrated edge of the front part
    notch = np.interp(m.cell, [0, 5, SPINES - 2], [0.30, 0.22, 0.12])
    limit = np.where(soft, 1 - 0.05 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    border = (limit - m.along) * long
    colour = mix(colour, BLUE, 0.88 * (border < 0.0175) * step(SPINES + 6.5, SPINES + (0.0 if young else 4.5), place))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0058)) & (m.along <= 1.02))


def paint_anal(m, young):
    """Paler than the dorsal fin, with a blue front and lower edge."""
    place = m.cell + m.across
    if young:
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(126, 130, 160), (108, 122, 164), (98, 116, 166)])
        turned = step(3.5, 9.0, place)
        colour = mix(colour, YELLOW, turned)
        rays = mix(np.full((*m.along.shape, 3), (132, 146, 186), float), (212, 150, 36), turned)
    else:
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(134, 158, 188), (112, 136, 170), (90, 112, 152)])
        rays = np.array((144, 168, 196), float)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, rays, THIN, 0.50, first=2)
    limit = 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1))
    colour = mix(colour, BLUE, 0.88 * ((from_edge(m, anal_rays(), limit) < 0.0175) | (place < 1.35) & (m.cell >= 1)) * step(9.5, 7.5, place))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.0)


def paint_pelvic(m, young):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(98, 118, 152), (84, 106, 146), (72, 92, 134)] if not young else [(90, 96, 136), (78, 88, 134), (70, 80, 126)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 134, 168), THIN, 0.45, first=1)
    colour = mix(colour, BLUE, 0.88 * (m.inside & (m.cell == 0) & (m.across < 0.42)))      # the spine
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m, rays, young):
    outer = np.abs(m.position * 2 - 1)
    if young:
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(250, 164, 40), (246, 180, 44), (236, 196, 72)])
        lines = (216, 152, 36)
    else:
        colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(100, 126, 162), (90, 114, 150), (98, 120, 150), (112, 134, 160)])
        lines = (122, 146, 176)
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, lines, 0.50 * ((m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5))) * step(0.12, 0.40, m.along))
    if not young:
        long = np.interp(m.cell + m.across, np.arange(len(rays)), lengths_of(rays))
        colour = mix(colour, SPOT, 0.5 * fin_spots(m, long, 0.058, 1, 16, reach=0.74))
    # bright outer edges; in the young only their front half
    colour = mix(colour, BLUE, 0.88 * (outer > 0.935) * step(0.06, 0.14, m.along) * (step(0.75, 0.5, m.along) if young else 1.0))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m, young):
    """Nearly clear in life: here close to the tone of the flank behind it, with paler rays, so that it reads
    as a veil and not as a plate. Its root is dark."""
    stops = [(50, 56, 92), (106, 112, 154), (118, 124, 164), (130, 138, 172)] if young else [(34, 40, 64), (92, 114, 150), (102, 126, 162), (114, 138, 172)]
    colour = ramp(m.along, [0.0, 0.13, 0.5, 1.0], stops)
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, np.array(stops[3]) + 18, THIN, 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.010) & (m.cell + m.across < 0.6))[..., None], np.array(stops[1]) * 0.80, colour)
    return colour, m.inside & (m.along <= 1 - 0.04 * (1 - np.abs(2 * m.across - 1)))


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, young)[mask], True
    for name, plain in (("mouth", (126, 92, 104)), ("gills", (62, 74, 106))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED, young), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole), young),
                "anal": lambda m: paint_anal(m, young), "pelvic": lambda m: paint_pelvic(m, young),
                "caudal": lambda m: paint_caudal(m, parts["caudal"].rays, young), "pectoral": lambda m: paint_pectoral(m, young)}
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
    reach = JOINTS[0] - 0.80
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering in midwater, picking plankton: the pectoral fins row busily, two and a half strokes a
    # second, while the body hangs almost still and the tail only trails after.
    idle = animkit.Clip(2.4, 72)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-20 + 22 * animkit.sine(phase, 6, l)), s * 12 * animkit.sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.028 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: two tail beats a second behind a stiff front, the
    # pectoral fins still rowing at their own pace.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 50), ("tail", 10.0, 105), ("caudal_fin", 15.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.045, 0.026)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.5, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 10, sign * 8))
    fold_dorsal(dart, 0.135, 0.100)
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
    flop.track("root", "position", lambda phase: (0, -0.475 + 0.18 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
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
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    check_layout(fish)
