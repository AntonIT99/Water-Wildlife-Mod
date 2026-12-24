"""Blue-green chromis (Chromis viridis), with the coat of the nesting male: model, textures and animations.

    python tools/species/blue_green_chromis.py            writes the asset files, with a second texture for the male
    python tools/species/blue_green_chromis.py --layout   writes a texture that shows the layout instead

7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the tips of the
tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the entity's
origin, with the belly at 0.2. Proportions are measured from photographs of living fish from the side:
the scales end at 73 % of the total length, the body is 35 % of it deep, and the tail is forked by
nearly half its length into pointed lobes. The fish lives in large shoals, so it has few faces: scales,
fin rays, lips and the edge of the cheek are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blue_green_chromis"
WIDTH, HEIGHT = 256, 128
DENSITY = 190       # texels per unit: a texel is 0.33 mm of fish, and a scale of the flank 5 x 6 texels
EYE_DENSITY = 270
LENGTH = 1.12


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.421, 0.387, 0.018),
    (0.022, 0.451, 0.367, 0.0276),
    (0.046, 0.477, 0.346, 0.038),
    (0.075, 0.502, 0.324, 0.046),
    (0.105, 0.525, 0.302, 0.053),
    (0.150, 0.553, 0.274, 0.062),
    (0.200, 0.573, 0.248, 0.070),
    (0.250, 0.585, 0.227, 0.075),
    (0.310, 0.590, 0.210, 0.078),
    (0.370, 0.584, 0.202, 0.078),
    (0.430, 0.569, 0.200, 0.075),
    (0.500, 0.544, 0.207, 0.069),
    (0.580, 0.509, 0.223, 0.059),
    (0.660, 0.468, 0.255, 0.046),
    (0.710, 0.441, 0.277, 0.037),
    (0.750, 0.425, 0.292, 0.030),
    (0.785, 0.418, 0.301, 0.024),
    (0.820, 0.418, 0.303, 0.018),
])
MOUTH_CORNER = 0.046
JOINTS = (0.58, 0.75, 0.82)       # body | rear | tail | caudal fin
AXIS = 0.360                      # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.46, 0.045), (0.85, 0.185), (1.00, 0.44), (0.87, 0.71), (0.50, 0.925)]
REAR_SHAPE = [(0.50, 0.055), (0.87, 0.205), (1.00, 0.46), (0.87, 0.72), (0.50, 0.925)]
TAIL_SHAPE = [(0.58, 0.080), (0.92, 0.250), (1.00, 0.50), (0.90, 0.75), (0.54, 0.920)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.002, 0.007, 0.008, 0.003, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very tip, sloping down to its corner."""
    return 0.404 - d * (0.404 - 0.388) / MOUTH_CORNER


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
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate, one
    face a side. `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[(0, m - 0.001, z(d))] * 3])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.030], [0.010, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.52, 0.035), (0.90, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    gill = section([0.245, 0.245, 0.248, 0.257, 0.254, 0.215, 0.165], [(0.47, 0.045), (0.86, 0.180), (1.0, 0.47), (0.87, 0.73), (0.49, 0.930)])
    # The ring behind the eye bends forehead and throat only; between the points 2 and 3 the cheek
    # stays flat from the mouth to the gill cover, so that the eye can sit on it.
    eye = section([0.120, 0.120, 0.120, 0.120, 0.116, 0.105, 0.090], [(0.52, 0.035), (0.90, 0.20), (1.0, 0.66), (0.88, 0.84), (0.50, 0.955)])
    for k in (2, 3):
        eye[k] = corner[k] + (gill[k] - corner[k]) * (0.120 - MOUTH_CORNER) / (0.250 - MOUTH_CORNER)
        eye[k, 0] += 0.0035
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0015, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.020, 0.032, 0.046, 0.052, 0.046, 0.032, 0.020)
    return [
        snout(0.00, [(0.62, 0.14), (0.95, 0.48)]),
        snout(0.022, [(0.58, 0.07), (0.94, 0.32)]),
        corner,
        eye,
        gill,
        shoulder,
        section([0.355, 0.36, 0.38, 0.41, 0.42, 0.42, 0.41], BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 8, 9
EYE = dict(d=0.103, y=0.420, radius=0.0385)
EYE_RIM = 1.06   # the ball reaches this far beyond the iris itself
SOCKET = 1.32    # and the rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (168, 2), "pectoral": (168, 71), "pelvic": (198, 102), "eye": (225, 71), "jaw": (246, 2),
          "mouth": (248, 24), "gills": (248, 32), "dorsal_1": (2, 90), "dorsal_2": (84, 90), "anal": (146, 97)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 10           # rays of the dorsal fin
SPLIT = 10                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
DORSAL = 0.265                  # where the dorsal fin begins


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Low spines of even height, then soft rays that run out into a pointed lobe."""
    spines = [0.036, 0.056, 0.068, 0.074, 0.077, 0.078, 0.078, 0.078, 0.078, 0.079, 0.082, 0.087]
    soft = [0.096, 0.112, 0.132, 0.150, 0.156, 0.128, 0.098, 0.074, 0.056, 0.042]
    bases = np.concatenate([np.linspace(DORSAL, DORSAL + (JOINTS[0] - DORSAL) / SPLIT * (SPINES - 1), SPINES), np.linspace(0.632, 0.748, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 16, 21], [30, 40, 42, 46, 58, 66]))


def anal_rays():
    """Two spines, the first tiny, and ten soft rays with a lobe like the one above."""
    lengths = [0.028, 0.066, 0.086, 0.102, 0.116, 0.130, 0.140, 0.130, 0.104, 0.080, 0.060, 0.044]
    bases = np.concatenate([[0.584, 0.598], np.linspace(0.613, 0.745, 10)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 2, 7, 11], [36, 44, 58, 70]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 17)
    share = [0, 0.125, 0.375, 0.625, 0.8, 0.9, 1.0]
    far = np.interp(np.abs(spread), share, [0.930, 0.938, 0.978, 1.036, 1.086, 1.112, LENGTH + 0.001])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.010, 0.034, 0.070, 0.106, 0.130, 0.152])
    caudal = [((0.812 + 0.012 * (1 - abs(t)), AXIS + 0.054 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 11):  # the upper rays are the longest, which gives a rounded point
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.075, 0.110, 0.150, 0.190, 0.222, 0.236, 0.222])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -15, 2]))
        base = np.array([0.005 * t, 0.022 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # the first soft ray of the pelvic fin runs out into a thread
    pelvic_tips = [(0.150, 0.026), (0.212, 0.018), (0.150, -0.006), (0.122, -0.022), (0.096, -0.032)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.013, -0.013, 5), pelvic_tips)]
    more = dict(pad=0.010, embed=0.022)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, 6, SPLIT], **more),
        "dorsal_2": Fin(second, [0, 4, 7, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 6, 11], **more),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=0.012, embed=0.035),
        "pectoral": Fin(pectoral, [0, 5, 10], **more),
        "pelvic": Fin(pelvic, [0, 4], pad=0.010, embed=0.034),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.068, 0.343, z(0.266)])
PECTORAL_ALONG = unit([0.36, -0.10, 0.93])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.026, 0.232, z(0.300)])
PELVIC_ALONG = unit([0.20, -0.19, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.36, -0.93, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.395, 0))
    body = model.bone("body", "root", (0, 0.395, z(0.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.378, z(0.052)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL)), z(DORSAL)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.584)), z(0.584)))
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
        if i < CORNER_RING and k >= WIDEST:     # palate, one face a side
            if k == WIDEST:
                (a, b), centre = (loft.rings[j][WIDEST] for j in (i, i + 1)), (0, 1, 1)
                mesh.add([a * (side, 1, 1), b * (side, 1, 1), b * centre - (0, 0.001, 0), a * centre - (0, 0.001, 0)], patch("mouth", 4), outward=(0, -1, 0), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        elif i < FIRST_CAUDAL:
            skin(mesh, points, flat, attrs, side, axis(points))

    # The end of the flesh on the tail fin, three facets a side. It begins a hair wider than the
    # rounder stalk, so that no crack shows along its straight edges.
    start = Loft([(loft.rings[FIRST_CAUDAL] - (0, AXIS, 0)) * (1.12, 1.05, 1) + (0, AXIS, -0.002), loft.rings[-1]], DENSITY, anchor=WIDEST)
    for a, b in ((0, 2), (2, 4), (4, 6)):
        corners = [(0, a), (1, a), (1, b), (0, b)]
        for side in (1, -1):
            skin(caudal, [start.rings[i][k] * (side, 1, 1) for i, k in corners], [start.flat[i][k] for i, k in corners],
                 [(*start.rings[i][k], k, FIRST_CAUDAL + i, start.girth[i][k]) for i, k in corners], side, (0, AXIS, z(0.83)))

    # The back of the mouth, a wall behind the lower jaw.
    ring = loft.rings[CORNER_RING] + (0, 0, 0.001)
    for side in (1, -1):
        body.add([(0, ring[WIDEST, 1], ring[WIDEST, 2])] + [ring[j] * (side, 1, 1) for j in (WIDEST, WIDEST + 1, POINTS - 1)], patch("mouth", 4), outward=(0, 0, -1), island="mouth")

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 6]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends. At the root of the caudal fin the fin itself reaches into the stalk and does that.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.032), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.006):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0006, z(d)), *below], d)
    chin = Loft([jaw_ring(0.001, 0.97, tongue=0.0006), jaw_ring(0.052, 1.02) - (0, 0.001, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.385, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.032)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided ball inside the rim of the socket, on the flat of the cheek and looking
    where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 1, 2), (CORNER_RING + 1, 3), (CORNER_RING, 3))]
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

    foot, ball = circle(SOCKET, -0.004), circle(EYE_RIM * 0.92, 0.0085)
    faces = [[foot[j], foot[(j + 1) % 8], ball[(j + 1) % 8], ball[j]] for j in range(8)]
    faces += [[ball[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.009)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the greens are painted brighter
# than they look on a living fish.

GIRTH = [0.00, 0.08, 0.22, 0.42, 0.62, 0.80, 0.91, 1.00]
FLANK = [(78, 206, 158), (88, 224, 170), (104, 244, 184), (114, 254, 204), (126, 254, 222), (136, 252, 240), (150, 246, 252), (164, 242, 255)]
HEAD = [(78, 210, 176), (88, 224, 188), (106, 240, 204), (126, 246, 218), (140, 248, 238), (154, 244, 250), (166, 240, 255), (174, 240, 255)]
LEAF = (150, 240, 128)          # the yellow green sheen along the back
AQUA = (84, 218, 226)           # root of the tail and the lobes of its fin
BLUE = (52, 142, 255)           # lips, the line to the eye, the edges of the fins
VEIL = (150, 210, 226)          # membranes

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another.
ROW_ZERO = ([0.25, 0.55, 0.70, 0.85], [0.390, 0.386, 0.368, 0.360])
ROW_WIDTH = ([0.25, 0.48, 0.65, 0.75, 0.86], [0.0320, 0.0310, 0.0250, 0.0200, 0.0180])
SCALE_LENGTH = ([0.0, 0.25, 0.55, 0.85], [0.0264, 0.0264, 0.0262, 0.0210])
_AT = np.linspace(0, 1.0, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h):
    """Row and column of the scale at a place, and where on it the place lies: from its middle, -1..1
    across the row, and 0..1 from its front to its free rear edge."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = np.interp(d, _AT, _COLUMNS) + 0.5 * (number % 2)
    column = np.floor(along)
    return number, column, (row - number) * 2, along - column


def free_edge(across, cx):
    """Whether a place lies in the crescent along the free rear edge of its scale."""
    edge = 0.98 - 0.42 * np.abs(across) ** 2.0
    return (cx <= edge) & (cx > edge - 0.22)


def form(t):
    """Form, painted softly and the same on both sides, because the game lights each facet flat."""
    return np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.88, 0.94, 1.0, 1.03, 1.02, 0.99, 0.96, 0.98, 1.0])[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)

    colour = ramp(t, GIRTH, FLANK)
    # the back behind the nape shines yellow green, the stalk of the tail turns to aqua
    colour = mix(colour, LEAF, 0.60 * step(0.24, 0.38, d) * step(0.76, 0.62, d) * step(0.50, 0.14, t))
    colour = mix(colour, AQUA, 0.75 * step(0.66, 0.85, d) * step(1.0, 0.7, t))
    # every scale a little lighter in its middle and with a soft edge behind
    shown = step(0.97, 0.80, t) * step(0.86, 0.80, d) * step(0.01, 0.04, t)
    edge = free_edge(across, cx)
    lit = ~edge & (np.abs(across) < 0.72) & (cx > 0.12) & (cx < 0.70)
    colour = mix(colour, colour * 0.5 + np.array((112, 126, 118)), shown * lit * (0.15 + 0.30 * chance))
    colour = mix(colour, colour * (0.76, 0.87, 0.90), shown * edge * np.interp(t, [0.0, 0.5, 0.85], [0.80, 0.62, 0.30]))
    colour *= form(t)
    colour *= (1 + 0.05 * (noise(d * 16, t * 7, 1) - 0.5))[..., None]
    # shadow behind the gill cover, a line where the fins stand on the body
    colour *= (1 - 0.12 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 5.6))[..., None]
    colour *= (1 - 0.06 * (t < 0.025) * (d > DORSAL) * (d < 0.75) - 0.05 * (t > 0.975) * (d > 0.585) * (d < 0.75))[..., None]
    # Root of the pectoral fin: a white gleam below a small dusky fold. The black spot that the
    # black-axil chromis has there is missing in this species.
    colour = mix(colour, (244, 252, 255), 0.80 * step(1.15, 0.85, np.hypot((d - 0.270) / 0.013, (y - 0.338) / 0.022)))
    colour = mix(colour, (52, 128, 142), 0.75 * step(1.15, 0.85, np.hypot((d - 0.270) / 0.012, (y - 0.369) / 0.008)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h), colour)


def paint_head(y, d, k, ring, t, h):
    """Paler and bluer than the flank, silvery below, with blue lips and the blue line to the eye."""
    head = ramp(t, GIRTH, HEAD)
    head = mix(head, ramp(t, GIRTH, FLANK), 0.8 * step(0.13, 0.23, d))
    head = mix(head, (186, 214, 236), 0.45 * step(0.09, 0.02, d) * step(0.25, 0.45, t))        # the greyish blue snout
    head *= form(t)
    head *= (1 + 0.05 * (noise(d * 45, h * 45, 2) - 0.5))[..., None]
    sides = step(0.94, 0.82, t)     # on the level throat a height says nothing about the place

    # scales on nape and gill cover
    number, column, across, cx = scales(d, h)
    scaled = step(0.09, 0.16, d) * step(0.93, 0.84, t) * (np.hypot(d - EYE["d"], y - EYE["y"]) > EYE["radius"] * 1.5)
    head *= (1 + scaled * (0.03 - 0.10 * free_edge(across, cx)) * np.interp(d, [0.10, 0.22], [0.5, 1.0]))[..., None]
    # edge of the preopercle and of the gill cover
    line, _ = paintkit.polyline_distance(d, y, [(0.176, 0.440), (0.180, 0.390), (0.174, 0.345), (0.150, 0.316), (0.110, 0.312)])
    head = mix(head, head * (0.68, 0.80, 0.86), 0.75 * sides * (line < 0.0036))
    head = mix(head, (236, 250, 252), 0.35 * sides * step(0.004, 0.006, line) * step(0.016, 0.008, line) * (d > 0.15))
    head = mix(head, head * (0.62, 0.76, 0.82), 0.45 * (ring > GILL_RING - 0.045) * (k > 2.3) * (k < 5.6))
    # a few blue dots on the cheek below the eye
    for spot_d, spot_y in ((0.086, 0.364), (0.106, 0.358), (0.126, 0.366), (0.096, 0.343), (0.118, 0.341), (0.140, 0.350)):
        head = mix(head, (96, 186, 255), 0.62 * (np.maximum(np.abs(d - spot_d), np.abs(y - spot_y)) < 0.0045))

    # The line from the eye to the snout, and the lip, on which it ends.
    # It is told by the rows of the texture, which keeps it straight.
    head = mix(head, BLUE, 0.92 * (np.abs(h - 0.4245) < 0.0053) * (d > 0.012) * (d < 0.072))
    cleft = mouth(d)
    lip = (d < 0.036) & ((ring < 0.05) | (y < cleft + np.interp(d, [0.0, 0.036], [0.013, 0.007])))
    head = mix(head, (82, 164, 255), 0.85 * lip * (y > cleft - 0.004))
    head = mix(head, (56, 92, 132), 0.70 * (d < 0.050) * (y > cleft - 0.006) * (y < cleft + 0.0030) * (ring > 0.05))
    head = mix(head, (60, 130, 130), 0.75 * (np.hypot(d - 0.048, y - 0.443) < 0.0042))        # nostril
    return head


def paint_jaw(attrs):
    """Silver white, with a blue lip."""
    d, k, ring = attrs[..., 2] + LENGTH / 2, attrs[..., 3], attrs[..., 4]
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(158, 216, 246), (164, 230, 248), (170, 238, 254), (174, 240, 255)])
    colour = mix(colour, (82, 164, 255), 0.85 * (k < 1.55) * (d < 0.034))
    return mix(colour, (150, 182, 210), 0.5 * (k > 1.55) * (k < 1.95) * (d < 0.040))


def paint_eye(attrs):
    """Large black pupil in a thin silver ring, a silvery green iris around it with an aqua arc above, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, 0.0, 0.5, 0.9], [(206, 238, 236), (170, 224, 220), (104, 214, 226), (64, 190, 236)])
    colour = np.where((radius < 0.66)[..., None], (232, 244, 236), colour)
    colour = np.where((radius <= 0.54)[..., None], (14, 16, 26), colour)
    colour = np.where((radius > 0.93)[..., None], (92, 168, 176), colour)
    rim = ramp(up, [-1.3, -0.4, 0.5, 1.3], [(200, 236, 236), (168, 232, 220), (126, 226, 200), (100, 218, 184)])
    colour = np.where((radius > 1.08)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.0090), np.abs(b - 0.0090)) < 0.0042)[..., None], (248, 252, 255), colour)


THIN = 0.0029   # half a ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, first=0):
    """Draws the rays over a membrane; where they stand closer than the texels can tell apart, they are left out."""
    return mix(colour, ray_colour, strength * ((m.ray < THIN) & (m.cell >= first)) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: green from the
    back at its root, a bluish veil above, with a blue edge."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(106, 220, 160), (124, 218, 186), (142, 210, 208), VEIL])
    colour *= (1 + 0.06 * (noise(m.position * 40, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES - 1
    colour = rays_of(m, colour, (84, 166, 172), 0.60)
    # behind each spine the membrane falls away from its tip: the jagged edge of the front part
    limit = np.where(soft, 1 - 0.05 * np.sin(np.pi * m.across), 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8)
    colour = mix(colour, (74, 156, 246), 0.80 * step(0.0110, 0.0085, from_edge(m, dorsal_rays()) - (1 - limit) * 0.077) * step(SPINES + 6.5, SPINES + 4.5, place))
    return colour, (m.cell >= first) & (m.cell <= last) & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02))


def paint_anal(m):
    """Lilac blue, silvery at its root, with a blue line along the front edge."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(198, 230, 238), (166, 200, 240), (142, 172, 236)])
    colour = rays_of(m, colour, (112, 146, 212), 0.55, first=2)
    colour = mix(colour, (82, 136, 250), 0.75 * (from_edge(m, anal_rays()) < 0.0075) * step(8.0, 6.5, m.cell + m.across))
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m):
    """Pale, with the bluish white front edge that shows from afar."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(168, 214, 232), (146, 192, 226), (132, 176, 224)])
    colour = rays_of(m, colour, (116, 158, 212), 0.5, first=2)
    colour = mix(colour, (196, 228, 252), 0.9 * (m.inside & (m.cell == 0)))
    return colour, m.inside & (m.along <= 1.0)


def paint_caudal(m):
    """Aqua lobes with bluish outer edges and tips; towards the fork the membrane fades and the rays fray."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [AQUA, (94, 222, 222), (104, 214, 228), (92, 186, 244)])
    colour = mix(colour, (164, 222, 232), 0.65 * step(0.62, 0.20, outer) * step(0.25, 0.8, m.along))
    colour *= (1 + 0.06 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (62, 160, 184), 0.55 * (m.ray < THIN) * step(0.12, 0.40, m.along) * step(1.0, 0.8, outer))
    colour = mix(colour, (70, 152, 250), 0.80 * (outer > 0.945) * step(0.10, 0.35, m.along))
    limit = 1 - np.interp(outer, [0.0, 0.5, 0.8], [0.20, 0.10, 0.0]) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: here close to the tone of the flank behind it, so that it reads as a veil and not as a plate."""
    colour = ramp(m.along, [0.0, 0.14, 0.5, 1.0], [(196, 238, 238), (152, 232, 218), (158, 236, 222), (176, 236, 232)])
    colour = rays_of(m, colour, (112, 200, 194), 0.55)
    colour = np.where(((m.cell + m.across < 0.42) & m.inside)[..., None], (126, 214, 214), colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


# ---------------------------------------------------------------------------------------------
# The nesting male, on the same model: yellow with a green back, black from the hind body to the tail. The
# black grows out of dark spots, one on each scale. Dorsal fin black with a yellow edge and a yellow lobe behind.

GOLD = [(120, 226, 132), (142, 236, 116), (190, 246, 78), (242, 238, 54), (255, 224, 48), (255, 212, 54), (255, 214, 82), (255, 220, 104)]
AMBER = (255, 194, 36)
SOOT = (34, 30, 44)


def paint_male_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)
    colour = ramp(t, GIRTH, GOLD)
    colour = mix(colour, (112, 216, 166), 0.65 * step(0.26, 0.10, d) * step(0.34, 0.16, t))      # nape and forehead
    colour = mix(colour, (164, 240, 84), 0.55 * step(0.42, 0.60, d) * step(0.95, 0.75, t))       # greener towards the tail

    # the edges of the scales, and the free middles that stay green longest in the black
    shown = step(0.97, 0.80, t) * step(0.10, 0.20, d) * (np.hypot(d - EYE["d"], y - EYE["y"]) > EYE["radius"] * 1.5)
    colour = mix(colour, colour * (0.86, 0.84, 0.80), shown * free_edge(across, cx) * 0.75)
    black = step(0.50, 0.74, d + 0.10 * (0.5 - np.abs(t - 0.45)) + 0.03 * (chance - 0.5))
    spot = (np.abs(across) < 0.25 + 0.95 * black) & (np.abs(cx - 0.72) < 0.20 + 0.42 * black)
    colour = mix(colour, SOOT, 0.92 * spot * step(0.06, 0.22, black) * step(0.97, 0.84, t + 0.10 * (1 - black)))
    colour = mix(colour, SOOT, 0.95 * step(0.66, 0.72, d))
    # blue green flecks on the gill cover and behind it
    fleck = (d > 0.155) & (d < 0.40) & (t > 0.50) & (t < 0.76) & (ring < FIRST_REAR) & (np.abs(across) < 0.6) & (cx > 0.2) & (cx < 0.75)
    colour = mix(colour, (92, 206, 176), 0.70 * fleck * (chance > 0.35))
    colour *= form(t)
    colour *= (1 + 0.05 * (noise(d * 16, t * 7, 1) - 0.5))[..., None]
    colour *= (1 - 0.12 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.4) * (k < 5.6))[..., None]
    root = ring > GILL_RING
    colour = mix(colour, (226, 236, 255), 0.80 * root * step(1.15, 0.85, np.hypot((d - 0.270) / 0.013, (y - 0.338) / 0.022)))
    colour = mix(colour, (72, 112, 214), 0.80 * root * step(1.15, 0.85, np.hypot((d - 0.270) / 0.012, (y - 0.369) / 0.008)))

    # The head: the same lines as in the other coat, but the lips and the line to the eye are pale lilac.
    head, sides = ring <= GILL_RING, step(0.94, 0.82, t)
    line, _ = paintkit.polyline_distance(d, y, [(0.176, 0.440), (0.180, 0.390), (0.174, 0.345), (0.150, 0.316), (0.110, 0.312)])
    colour = mix(colour, colour * (0.84, 0.76, 0.62), 0.75 * head * sides * (line < 0.0036))
    colour = mix(colour, colour * (0.80, 0.72, 0.60), 0.45 * head * (ring > GILL_RING - 0.045) * (k > 2.3) * (k < 5.6))
    for spot_d, spot_y in ((0.086, 0.364), (0.106, 0.358), (0.126, 0.366), (0.096, 0.343), (0.118, 0.341), (0.140, 0.350)):
        colour = mix(colour, (190, 240, 190), 0.75 * head * (np.maximum(np.abs(d - spot_d), np.abs(y - spot_y)) < 0.0045))
    colour = mix(colour, (222, 216, 248), 0.85 * head * (np.abs(h - 0.4245) < 0.0053) * (d > 0.012) * (d < 0.072))
    cleft = mouth(d)
    lip = (d < 0.036) & ((ring < 0.05) | (y < cleft + np.interp(d, [0.0, 0.036], [0.013, 0.007])))
    colour = mix(colour, (214, 206, 244), 0.85 * lip * (y > cleft - 0.004))
    colour = mix(colour, (134, 96, 62), 0.70 * (d < 0.050) * (y > cleft - 0.006) * (y < cleft + 0.0030) * (ring > 0.05))
    return mix(colour, (120, 122, 60), 0.75 * (np.hypot(d - 0.048, y - 0.443) < 0.0042))


def paint_male_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 4.0], [(255, 210, 74), (255, 212, 76), (255, 220, 104)])
    return mix(colour, (214, 206, 244), 0.85 * (k < 1.55) * (d < 0.034))


def paint_male_eye(attrs):
    """As the other, with an olive gold iris."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, 0.0, 0.9], [(214, 196, 84), (176, 170, 72), (128, 158, 92)])
    colour = np.where((radius < 0.66)[..., None], (246, 214, 104), colour)
    colour = np.where((radius <= 0.54)[..., None], (14, 16, 26), colour)
    colour = np.where((radius > 0.93)[..., None], (112, 116, 62), colour)
    colour = np.where((radius > 1.08)[..., None], ramp(up, [-1.3, 0.2, 1.3], [(255, 214, 72), (240, 218, 84), (170, 226, 116)]), colour)
    return np.where((np.maximum(np.abs(a + 0.0090), np.abs(b - 0.0090)) < 0.0042)[..., None], (248, 252, 255), colour)


def paint_male_dorsal(m, first, last):
    place = m.cell + m.across
    colour = rays_of(m, np.broadcast_to(np.array(SOOT, float), (*m.along.shape, 3)), (74, 62, 52), 0.55)
    yellow = mix(np.broadcast_to(np.array(AMBER, float), colour.shape), (222, 150, 24), 0.5 * (m.ray < THIN))
    limit = np.where(m.cell >= SPINES - 1, 1.0, 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8)
    edge = from_edge(m, dorsal_rays()) - (1 - limit) * 0.077 < 0.0125
    colour = mix(colour, yellow, np.maximum(edge, step(SPINES + 0.5, SPINES + 3.5, place + 1.5 * (m.along - 0.5))))
    return colour, paint_dorsal(m, first, last)[1]


def male_fin(painter, colours, ray, first=0):
    """A fin of the other coat, cut out in the same shape."""
    def painted(m):
        return rays_of(m, ramp(m.along, [0.0, 0.4, 1.0], colours), ray, 0.5, first=first), painter(m)[1]
    return painted


def paint_male_caudal(m):
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.5, 1.0], [SOOT, (38, 33, 52), (58, 48, 92)])
    colour = mix(colour, (92, 82, 108), 0.45 * step(0.5, 0.1, outer) * step(0.3, 0.8, m.along))
    return mix(colour, (74, 64, 132), 0.6 * (outer > 0.945) * step(0.10, 0.35, m.along)), paint_caudal(m)[1]


def paint(model, parts, male=False):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = model.faces()
    for name, painter in (("skin", paint_male_skin), ("jaw", paint_male_jaw), ("eye", paint_male_eye)) if male else (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, wider = paintkit.bleed(np.where(mask[..., None], painter(attrs), 0), mask, 2)
        colour[wider], alpha[wider] = part[wider], True
    for name, plain in (("mouth", (206, 150, 160)), ("gills", (142, 116, 40) if male else (66, 134, 138))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SPLIT - 1), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    if male:
        painters = {"dorsal_1": lambda m: paint_male_dorsal(m, 0, SPLIT - 1), "dorsal_2": lambda m: paint_male_dorsal(m, SHARED, len(whole)),
                    "anal": male_fin(paint_anal, [(255, 214, 84), AMBER, (248, 180, 28)], (222, 150, 24), first=2),
                    "pelvic": male_fin(paint_pelvic, [(255, 222, 110), (255, 206, 70), (252, 190, 44)], (228, 160, 36)),
                    "pectoral": male_fin(paint_pectoral, [(250, 232, 130), (238, 236, 112), (232, 238, 136)], (196, 194, 84)), "caudal": paint_male_caudal}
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
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering above the coral: the pectoral fins scull busily, while the body hangs almost still and
    # nods a little as the fish picks plankton.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-18 + 22 * animkit.sine(phase, 6, l)), s * 12 * animkit.sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second from a stiff body, the pectoral fins still rowing at their own pace.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.5, 50), ("tail", 11.0, 105), ("caudal_fin", 17.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 5))
    fold_dorsal(swim, 0.018, 0.010)
    clips["swim"] = swim

    # Fleeing into the coral: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 10, sign * 8))
    fold_dorsal(dart, 0.050, 0.038)
    dart.hold("anal_fin", "position", (0, 0.015, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.310 + 0.065 * max(0.0, -curl(phase)), 0))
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
        paintkit.save(ASSETS / f"textures/entity/{NAME}_male.png", *paint(fish, fin_parts, male=True))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
