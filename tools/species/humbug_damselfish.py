"""Humbug damselfish (Dascyllus aruanus): model, texture and animations.

    python tools/species/humbug_damselfish.py            writes the asset files
    python tools/species/humbug_damselfish.py --layout   writes a texture that shows the layout instead

7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the tips of the
tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the entity's
origin, with the belly at 0.2 and the tips of the pelvic fins below it. Proportions are measured from photographs of
fish from the side: the scales end at 77 % of the total length, and the body is 1.6 times as long to there as it is
deep. The three bars run on into the fins. A small fish of large groups, so it has few faces: scales, fin rays, lips
and the edge of the cheek are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "humbug_damselfish"
WIDTH, HEIGHT = 256, 256
DENSITY = 210       # texels per unit: a texel is 0.3 mm of fish
EYE_DENSITY = 270
LENGTH = 1.12


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.432, 0.392, 0.020),
    (0.022, 0.462, 0.374, 0.033),
    (0.046, 0.494, 0.354, 0.044),
    (0.080, 0.538, 0.326, 0.055),
    (0.120, 0.582, 0.293, 0.066),
    (0.170, 0.630, 0.258, 0.077),
    (0.220, 0.669, 0.230, 0.085),
    (0.280, 0.704, 0.209, 0.091),
    (0.340, 0.724, 0.201, 0.094),
    (0.400, 0.730, 0.200, 0.093),
    (0.460, 0.725, 0.200, 0.089),
    (0.520, 0.708, 0.205, 0.082),
    (0.580, 0.680, 0.220, 0.073),
    (0.660, 0.628, 0.264, 0.058),
    (0.720, 0.571, 0.317, 0.046),
    (0.765, 0.528, 0.356, 0.038),
    (0.800, 0.516, 0.365, 0.032),
    (0.860, 0.518, 0.362, 0.021),
])
MOUTH_CORNER = 0.046
JOINTS = (0.58, 0.765, 0.86)      # body | rear | tail | caudal fin
AXIS = 0.440                      # height of the middle of the tail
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
    return 0.412 - d * (0.412 - 0.396) / MOUTH_CORNER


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
    gill = section([0.265, 0.268, 0.275, 0.285, 0.278, 0.235, 0.180], [(0.47, 0.045), (0.86, 0.175), (1.0, 0.52), (0.87, 0.76), (0.49, 0.935)])
    # The ring behind the eye bends forehead and throat only; between the points 2 and 3 the cheek
    # stays flat from the mouth to the gill cover, so that the eye can sit on it.
    eye = section([0.165, 0.165, 0.165, 0.165, 0.158, 0.140, 0.115], [(0.52, 0.035), (0.90, 0.20), (1.0, 0.66), (0.88, 0.84), (0.50, 0.955)])
    for k in (2, 3):
        eye[k] = corner[k] + (gill[k] - corner[k]) * (0.165 - MOUTH_CORNER) / (0.280 - MOUTH_CORNER)
        eye[k, 0] += 0.0035
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0015, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.014, 0.026, 0.038, 0.044, 0.038, 0.026, 0.014)
    return [
        snout(0.00, [(0.62, 0.14), (0.95, 0.48)]),
        snout(0.022, [(0.58, 0.07), (0.94, 0.32)]),
        corner,
        eye,
        gill,
        shoulder,
        section([0.40, 0.405, 0.415, 0.43, 0.435, 0.435, 0.43], BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 8, 9
EYE = dict(d=0.118, y=0.474, radius=0.0480)
EYE_RIM = 1.06   # the ball reaches this far beyond the iris itself
SOCKET = 1.26    # and the rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (194, 4), "eye": (194, 50), "jaw": (232, 50), "mouth": (232, 90), "gills": (242, 90),
          "dorsal_1": (2, 132), "dorsal_2": (90, 132), "caudal": (170, 132), "pelvic": (2, 194), "anal": (92, 196)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 11           # rays of the dorsal fin
SPLIT = 10                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
DORSAL = 0.290                  # where the dorsal fin begins


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Stout spines of even height, then soft rays that make a blunt corner with an upright rear edge."""
    spines = [0.046, 0.070, 0.084, 0.090, 0.092, 0.092, 0.091, 0.090, 0.090, 0.092, 0.096, 0.102]
    soft = [0.112, 0.124, 0.136, 0.146, 0.152, 0.150, 0.140, 0.124, 0.104, 0.084, 0.064]
    bases = np.concatenate([np.linspace(DORSAL, DORSAL + (JOINTS[0] - DORSAL) / SPLIT * (SPINES - 1), SPINES), np.linspace(0.630, 0.752, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 16, 22], [14, 28, 34, 40, 45, 58]))


def anal_rays():
    """Two spines, the first tiny, and eleven soft rays that make a broad round lobe."""
    lengths = [0.030, 0.066, 0.092, 0.112, 0.130, 0.146, 0.158, 0.165, 0.164, 0.152, 0.132, 0.106, 0.078]
    bases = np.concatenate([[0.545, 0.562], np.linspace(0.580, 0.752, 11)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 2, 7, 12], [42, 48, 52, 64]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 17)
    share = [0, 0.25, 0.5, 0.75, 0.9, 1.0]
    far = np.interp(np.abs(spread), share, [1.062, 1.069, 1.089, 1.112, LENGTH + 0.001, 1.112])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.036, 0.074, 0.112, 0.135, 0.150])
    caudal = [((0.850 + 0.012 * (1 - abs(t)), AXIS + 0.073 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 11):  # the upper rays are the longest, which gives a rounded point
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.090, 0.128, 0.168, 0.200, 0.222, 0.226, 0.206])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -15, 8]))
        base = np.array([0.005 * t, 0.026 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # a broad blade: the first soft ray is the longest and gives the fin its point
    pelvic_tips = [(0.180, 0.040), (0.282, 0.026), (0.238, -0.010), (0.192, -0.036), (0.146, -0.052), (0.100, -0.056)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.024, -0.024, 6), pelvic_tips)]
    more = dict(pad=0.010, embed=0.022)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 6, SPLIT], **more),
        "dorsal_2": Fin(second, [0, 5, 8, len(second) - 1], **more),
        "anal": Fin(anal, [0, 4, 8, 12], **more),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=0.012, embed=0.035),
        "pectoral": Fin(pectoral, [0, 5, 10], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.010, embed=0.034),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.083, 0.372, z(0.302)])
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.030, 0.222, z(0.325)])
PELVIC_ALONG = unit([0.20, -0.60, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.75, -0.60]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.455, 0))
    body = model.bone("body", "root", (0, 0.455, z(0.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.386, z(0.052)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL)), z(DORSAL)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(JOINTS[0])), z(JOINTS[0])))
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
                 [(*start.rings[i][k], k, FIRST_CAUDAL + i, start.girth[i][k]) for i, k in corners], side, (0, AXIS, z(0.87)))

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
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.392, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    # From afar the lower jaw borrows the skin behind the mouth, where the white of the cheek begins. It has to stay black.
    chin_texel = loft.flat[CORNER_RING][WIDEST + 1] + corner
    for face in model.far["body"].faces:
        spots = np.array(face.points)
        if face.island == "skin" and spots[:, 2].max() < z(MOUTH_CORNER) + 1e-6 and spots[:, 1].max() <= loft.rings[0][WIDEST, 1] + 1e-6:
            face.uvs = [tuple(chin_texel)] * len(face.uvs)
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
# White and black are both tinted a little: the game halves the light on a flank that faces east or
# west, where pure tones would turn into flat grey and a hole.

GIRTH = [0.00, 0.08, 0.22, 0.42, 0.62, 0.80, 0.91, 1.00]
WHITE = [(236, 240, 232), (244, 248, 240), (251, 253, 247), (255, 255, 250), (255, 255, 250), (252, 252, 249), (247, 247, 246), (242, 243, 244)]
BLACK = [(38, 37, 50), (36, 35, 47), (32, 31, 42), (28, 27, 37), (25, 24, 33), (24, 23, 31), (25, 24, 32), (28, 27, 35)]
INK = (27, 26, 36)
BLUE = (58, 92, 206)            # the shine along the edges of the black fins

# Edges of the bars as (y, d), from below: rear edge of the first, both of the second and third.
FIRST_BACK = ([0.24, 0.32, 0.385, 0.430, 0.480, 0.565, 0.660, 0.730, 0.80], [0.082, 0.086, 0.106, 0.146, 0.190, 0.240, 0.282, 0.300, 0.315])
SECOND_FRONT = ([0.18, 0.30, 0.40, 0.48, 0.55, 0.62, 0.70, 0.80], [0.276, 0.276, 0.290, 0.317, 0.346, 0.375, 0.404, 0.430])
SECOND_BACK = ([0.18, 0.32, 0.45, 0.57, 0.70, 0.80], [0.452, 0.452, 0.464, 0.486, 0.514, 0.532])
THIRD_FRONT = ([0.14, 0.20, 0.26, 0.33, 0.40, 0.55, 0.68, 0.80], [0.720, 0.690, 0.668, 0.652, 0.645, 0.637, 0.636, 0.640])
THIRD_BACK = ([0.34, 0.40, 0.44, 0.49, 0.54], [0.766, 0.774, 0.776, 0.772, 0.764])

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.55, 0.70, 0.86], [0.440, 0.440, 0.440, 0.440])
ROW_WIDTH = ([0.25, 0.50, 0.68, 0.77, 0.87], [0.0390, 0.0370, 0.0290, 0.0220, 0.0200])
SCALE_LENGTH = ([0.0, 0.25, 0.55, 0.86], [0.0300, 0.0300, 0.0290, 0.0220])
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
    return (cx <= edge) & (cx > edge - 0.20)


def bars(d, y, ripple=0.0):
    """Whether a place is black. `ripple` shifts the edges a little, by whole scales, as on the living fish."""
    at = lambda edge: np.interp(y, *edge) + ripple
    return (d < at(FIRST_BACK)) | (d > at(SECOND_FRONT)) & (d < at(SECOND_BACK)) | (d > at(THIRD_FRONT)) & (d < np.interp(y, *THIRD_BACK))


def forehead(d, x):
    """The pale patch between snout and first bar: an oval saddle over the steep forehead, which ends in front of the eye."""
    return np.abs((d - 0.075) / 0.042) ** 2.4 + np.abs(x / 0.048) ** 2.4 < 1


def form(t):
    """Form, painted softly and the same on both sides, because the game lights each facet flat."""
    return np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.92, 0.96, 1.0, 1.0, 1.0, 0.99, 0.965, 0.96, 0.97])[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    edge, head = free_edge(across, cx), ring <= GILL_RING
    ripple = 0.0050 * (paintkit.cell_random(number, number * 0 + 3, 9) - 0.5) + 0.0030 * (np.abs(across) - 0.5)
    ripple = np.where((t > 0.93) | (d < 0.15), 0, ripple)
    shown = step(0.96, 0.84, t) * step(0.87, 0.82, d) * step(0.02, 0.06, t) * np.where(head, step(0.16, 0.22, d), 1.0)

    white = ramp(t, GIRTH, WHITE)
    white = mix(white, (206, 214, 214), shown * edge * 0.62)
    white = mix(white, paint_cheek(white, d, y, k, ring, t), head * 1.0)
    # shadow behind the gill cover
    white = white * (1 - 0.10 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * ~head * (k > 2.4) * (k < 5.6))[..., None]
    white = white * form(t)

    black = ramp(t, GIRTH, BLACK)
    black = mix(black, (50, 50, 70), shown * edge * 0.55)
    colour = np.where(bars(d, y, ripple)[..., None], black, white)

    # The white patch has a breath of brown towards the nape.
    colour = np.where((forehead(d, x) & (t < 0.5) & (y > 0.468 + 0.25 * np.abs(x)))[..., None], ramp(d, [0.034, 0.060, 0.116], [(206, 196, 190), (244, 240, 232), (214, 204, 192)]), colour)
    # Lips, dark brownish grey, and the line where they meet.
    cleft = mouth(d)
    lip = (d < 0.040) & ((ring < 0.05) | (y < cleft + np.interp(d, [0.0, 0.040], [0.016, 0.008])))
    colour = mix(colour, (84, 76, 84), 0.85 * lip * (y > cleft - 0.004))
    colour = mix(colour, (14, 12, 18), 0.90 * (d < 0.050) * (y > cleft - 0.006) * (y < cleft + 0.0030) * (ring > 0.05))
    colour = mix(colour, (92, 84, 92), 0.80 * (np.hypot(d - 0.058, y - 0.462) < 0.0042))        # nostril
    # a deeper black at the root of the pectoral fin
    colour = mix(colour, (12, 11, 18), 0.80 * ~head * (np.hypot((d - 0.303) / 0.012, (y - 0.372) / 0.034) < 1))
    return colour * (1 + 0.025 * (noise(d * 18, t * 8, 1) - 0.5))[..., None]


def paint_cheek(white, d, y, k, ring, t):
    """Relief of the cheek: the edges of preopercle and gill cover as soft creases."""
    sides = step(0.95, 0.86, t)
    line, _ = paintkit.polyline_distance(d, y, [(0.214, 0.500), (0.222, 0.440), (0.214, 0.370), (0.184, 0.322), (0.130, 0.306)])
    white = mix(white, (196, 196, 194), 0.85 * sides * (line < 0.0034))
    white = mix(white, (186, 190, 194), 0.80 * (ring > GILL_RING - 0.050) * (k > 2.0) * (k < 5.6))
    return white


def paint_jaw(attrs):
    """Black like the chin, with a dark grey lip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 4.0], [(30, 28, 38), (27, 26, 35), (30, 29, 38)])
    return mix(colour, (78, 70, 78), 0.85 * (k < 1.6) * (d < 0.036))


def paint_eye(attrs):
    """Large black pupil; the iris is nearly as dark, with a thin bronze ring, and is told from the bar by its paler rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, 0.0, 0.9], [(82, 72, 74), (66, 58, 64), (50, 46, 60)])
    colour = np.where((radius < 0.62)[..., None], (142, 122, 104), colour)
    colour = np.where((radius <= 0.52)[..., None], (8, 8, 14), colour)
    colour = np.where((radius > 0.92)[..., None], (40, 37, 48), colour)
    colour = np.where((radius > 1.06)[..., None], INK, colour)
    return np.where((np.maximum(np.abs(a + 0.0120), np.abs(b - 0.0120)) < 0.0056)[..., None], (244, 248, 255), colour)


THIN = 0.0026   # half a ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, first=0):
    """Draws the rays over a membrane; where they stand closer than the texels can tell apart, they are left out."""
    return mix(colour, ray_colour, strength * ((m.ray < THIN) & (m.cell >= first)) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def black_fin(m):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(30, 29, 40), (28, 27, 38), (34, 33, 48)])
    return rays_of(m, colour, (52, 52, 74), 0.75)


CLEAR = (206, 220, 226)         # membrane without colour


def clear_edge(m, colour, start, share):
    """The last rays of the dorsal and anal fins lose their black towards the rear edge. Returns colour and what is cut away there."""
    place = m.cell + m.across
    clear = m.along > np.interp(place, [start, start + 1.5, m.count - 1], [1.1, *share])
    colour = np.where(clear[..., None], mix(np.broadcast_to(np.array(CLEAR, float), colour.shape), (150, 166, 178), 0.8 * (m.ray < THIN)), colour)
    return colour, clear & (m.ray > THIN) & (m.along > 0.93)


def paint_dorsal(m, first, last, d, y):
    """Black along the top. The white bars reach onto the scaled foot of the fin, and end there in points between the rays."""
    place = m.cell + m.across
    colour = black_fin(m)
    soft = m.cell >= SPINES - 1
    foot = (place > 1.6) & (m.along < np.interp(place, [0, 4, 11, 14], [0.36, 0.40, 0.42, 0.30]) - 0.16 * np.abs(2 * m.across - 1))
    colour = np.where((foot & ~bars(d, y))[..., None], (240, 244, 236), colour)
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - 0.22 * np.clip(m.across, 0, 1) ** 0.8)
    colour = mix(colour, BLUE, 0.45 * ((from_edge(m, dorsal_rays()) - (1 - limit) * 0.09) < 0.0065) * (place < SPINES + 5))
    colour, frayed = clear_edge(m, colour, SPINES + 6.0, (0.72, 0.45))
    return colour, (m.cell >= first) & (m.cell <= last) & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02)) & ~frayed


def paint_anal(m, d, y):
    """The white bar covers the front of the fin down to a black edge; behind it a black lobe."""
    white = (d < np.interp(y, *THIRD_FRONT)) & (from_edge(m, anal_rays()) > 0.020) & (m.cell > 0)
    colour = np.where(white[..., None], rays_of(m, np.broadcast_to(np.array((240, 243, 240), float), (*m.along.shape, 3)), (208, 216, 218), 0.7), black_fin(m))
    colour = mix(colour, BLUE, 0.60 * (from_edge(m, anal_rays()) < 0.0065) * (m.cell < 9))
    colour, frayed = clear_edge(m, colour, 10.2, (0.86, 0.70))
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1))) & ~frayed


def paint_pelvic(m):
    """Black, with the blue shine of its front edge."""
    colour = mix(black_fin(m), (52, 80, 176), 0.60 * (m.inside & (m.cell == 0) & (m.across > 0.62) & (m.along > 0.30) & (m.along < 0.92)))
    return colour, m.inside & (m.along <= 1.0)


def paint_caudal(m):
    """White at its scaled root, then clear: a pale bluish grey with rays, fraying at the edge."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.16, 0.34, 0.65, 1.0], [(252, 253, 249), (246, 248, 246), (202, 214, 222), (210, 222, 230), (224, 234, 240)])
    colour = mix(colour, (240, 246, 248), 0.55 * step(0.75, 0.95, outer))
    colour = mix(colour, (178, 194, 206), 0.50 * (m.ray < THIN) * step(0.14, 0.40, m.along) * step(1.0, 0.85, outer))
    limit = 1 - np.interp(outer, [0.0, 0.5, 0.85], [0.05, 0.04, 0.0]) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: only its rays are drawn, joined at the root, so that the bars show between them."""
    colour = ramp(m.along, [0.0, 0.16, 0.5, 1.0], [(40, 40, 52), (112, 122, 134), (158, 172, 182), (188, 202, 210)])
    rays = (m.ray < 0.0031) & (m.along > 0) & (m.along < 1)
    return colour, rays | m.inside & (m.along < 0.17)


def paint(model, parts):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = model.faces()
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, wider = paintkit.bleed(np.where(mask[..., None], painter(attrs), 0), mask, 2)
        colour[wider], alpha[wider] = part[wider], True
    for name, plain in (("mouth", (150, 104, 112)), ("gills", (196, 192, 190))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, d, y: paint_dorsal(m, 0, SPLIT - 1, d, y), "dorsal_2": lambda m, d, y: paint_dorsal(m, SHARED, len(whole), d, y),
                "anal": paint_anal, "pelvic": lambda m, *_: paint_pelvic(m), "caudal": lambda m, *_: paint_caudal(m), "pectoral": lambda m, *_: paint_pectoral(m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), p, q)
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

    # Cruising: the pectoral fins row, and the tail behind the stiff deep body beats little.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.0, 50), ("tail", 7.5, 105), ("caudal_fin", 13.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 24 * animkit.sine(phase, 3, l)), s * 13 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 5))
    fold_dorsal(swim, 0.014, 0.008)
    clips["swim"] = swim

    # Fleeing into the coral: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 10, sign * 8))
    fold_dorsal(dart, 0.056, 0.046)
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
    flop.track("root", "position", lambda phase: (0, -0.365 + 0.070 * max(0.0, -curl(phase)), 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
