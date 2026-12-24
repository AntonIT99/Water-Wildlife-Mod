"""Capelin (Mallotus villosus), an adult of 16 cm total length: model, texture and animations.

    python tools/species/capelin.py            writes the model, the animations and the textures of both sexes
    python tools/species/capelin.py --layout   writes textures that show the layout instead

16 units to the block, so 2.56 units from the lower jaw, which juts out, to the tips of the tail. Lengths below are
`d`, units behind the tip of the lower jaw; heights are `y` above the entity's origin, with the belly at 0.2. Outline
and fins are measured on three drawings and on photographs of fresh fish from the side: head 21 % of the total
length, greatest depth 14 %, tail stalk 5.4 %, dorsal fin from 47 to 57 %, long low adipose fin from 71 to 78 %, anal
fin from 62 to 80 %.

One model carries two textures. The sheets of the fins have the size of a spawning male's, whose anal fin bulges
outwards; the female's is lower with a straight edge, and her texture leaves the rest of the sheet clear. The two
velvety ridges along the male's flank stand out by less than a millimetre, so they are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "capelin"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 128
DENSITY = 130        # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 200
LENGTH = 2.56
AXIS = 0.381         # half way between back and belly where the fish is deepest


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline: height of back and belly above the axis, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.000, -0.032, 0.022),
    (0.03, 0.013, -0.050, 0.033),
    (0.10, 0.046, -0.088, 0.055),
    (0.20, 0.086, -0.130, 0.079),
    (0.32, 0.119, -0.156, 0.096),
    (0.50, 0.149, -0.173, 0.112),
    (0.95, 0.178, -0.181, 0.123),
    (1.18, 0.176, -0.180, 0.121),
    (1.48, 0.162, -0.162, 0.108),
    (1.78, 0.131, -0.107, 0.080),
    (2.06, 0.099, -0.053, 0.047),
    (2.18, 0.089, -0.048, 0.034),
    (2.27, 0.090, -0.049, 0.023),
    (2.34, 0.097, -0.056, 0.015),
])
MOUTH_CORNER = 0.19
JOINTS = (1.48, 2.06, 2.27)     # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The widest point lies below the middle, so that most of the silver flank
# looks up a little into the light and keeps its shine.
BODY_SHAPE = [(0.42, 0.030), (0.72, 0.115), (0.90, 0.275), (1.00, 0.620), (0.90, 0.830), (0.54, 0.960)]
TAIL_SHAPE = [(0.42, 0.040), (0.72, 0.145), (0.89, 0.305), (1.00, 0.610), (0.92, 0.800), (0.56, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.006, 0.013, 0.015, 0.013, 0.007, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return AXIS + OUTLINE("top", d)


def bot(d):
    return AXIS + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it rises to the tip of the snout."""
    return AXIS - 0.014 - d * 0.062 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.44 * (m - b), z(d)), (0.46 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return np.array([(0, t, z(d)), (0.46 * w, t - 0.06 * (t - m), z(d)), (0.76 * w, t - 0.24 * (t - m), z(d)), (0.92 * w, t - 0.58 * (t - m), z(d)), (w, m, z(d)),
                     (0.6 * w, m + 0.002, z(d)), (0.3 * w, m + 0.003, z(d)), (0, m + 0.003, z(d))])


GILL_SWEEP = [0.440, 0.445, 0.475, 0.520, 0.540, 0.520, 0.455, 0.390]  # the rear edge of the gill cover
TRUNK_RINGS = (0.95, JOINTS[0], 1.78, JOINTS[1], JOINTS[2])


def rings():
    corner = snout(MOUTH_CORNER)
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0.0)], axis=1)
    # the tail stalk ends in an upright edge between the rays, a little higher than the stalk itself
    end = section([2.300, 2.312, 2.328, 2.340, 2.340, 2.328, 2.312, 2.300], TAIL_SHAPE) * (0, 1, 1)
    return [
        snout(0.018),
        snout(0.095),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([0.320, 0.320, 0.325, 0.330, 0.330, 0.325, 0.310, 0.290], [(0.42, 0.025), (0.74, 0.090), (0.91, 0.200), (1.0, 0.600), (0.86, 0.790), (0.48, 0.945)]),
        gill,
        shoulder,
        section(TRUNK_RINGS[0], BODY_SHAPE),
        section(TRUNK_RINGS[1], BODY_SHAPE),
        section(TRUNK_RINGS[2], BODY_SHAPE),
        section(TRUNK_RINGS[3], TAIL_SHAPE),
        section(TRUNK_RINGS[4], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10
EYE = dict(d=0.236, y=AXIS + 0.018, radius=0.064)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (324, 2), "dorsal": (2, 72), "anal": (61, 72), "pectoral": (137, 72), "pelvic": (196, 72), "eye": (249, 72),
          "adipose": (284, 72), "jaw": (323, 72), "mouth": (284, 98), "gills": (294, 98), "crease": (304, 98)}
PATCH = 6           # side of the plain patches


def back_edge(d):
    """The back and the belly as the mesh has them, straight between its rings: there the fins stand."""
    at = np.array((0.45, *TRUNK_RINGS))
    return np.interp(d, at, top(at))


def belly_edge(d):
    at = np.array((0.45, *TRUNK_RINGS))
    return np.interp(d, at, bot(at))


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL, ANAL, ADIPOSE = (1.205, 1.458), (1.600, 2.045), (1.825, 1.985)     # first and last ray


def fins():
    """The fins in their own planes; for those on the midline that plane is (d, y)."""
    def standing(edge, ends, count, contour):
        return [((d, float(edge(d))), tuple(tip)) for d, tip in zip(np.linspace(*ends, count), along_contour(contour, count))]

    dorsal = standing(back_edge, DORSAL, 10, [(1.285, AXIS + 0.310), (1.335, AXIS + 0.358), (1.385, AXIS + 0.368), (1.435, AXIS + 0.345), (1.505, AXIS + 0.285), (1.560, AXIS + 0.215)])
    # The male's anal fin: a rounded lobe that bulges outwards.
    anal = standing(belly_edge, ANAL, 17, [(1.625, AXIS - 0.198), (1.680, AXIS - 0.246), (1.745, AXIS - 0.274), (1.815, AXIS - 0.278), (1.885, AXIS - 0.258),
                                           (1.960, AXIS - 0.215), (2.030, AXIS - 0.155), (2.090, AXIS - 0.088)])
    adipose = standing(back_edge, ADIPOSE, 6, [(1.862, AXIS + 0.146), (1.900, AXIS + 0.166), (1.950, AXIS + 0.166), (1.995, AXIS + 0.154), (2.030, AXIS + 0.138)])
    # Tail fin: deeply forked, both lobes pointed.
    half = [(2.440, 0.0), (2.452, 0.030), (2.488, 0.090), (2.524, 0.150), (2.552, 0.196), (2.560, 0.212), (2.540, 0.218)]
    tips = along_contour([(d, -h) for d, h in half[::-1]] + half[1:], 13)
    middle = AXIS + 0.020
    caudal = [((2.285, middle + h), (tip[0], middle + tip[1])) for h, tip in zip(np.linspace(-0.066, 0.066, 13), tips)]

    # Paired fins: p runs along the fin, q across it, the leading edge at +q. Both are large and rounded.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.042, -0.042, 13), along_contour(
        [(0.255, 0.104), (0.305, 0.082), (0.330, 0.040), (0.328, -0.010), (0.300, -0.062), (0.250, -0.102), (0.185, -0.122), (0.130, -0.116)], 13))]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.026, -0.026, 8), along_contour(
        [(0.215, 0.074), (0.255, 0.052), (0.270, 0.010), (0.252, -0.036), (0.205, -0.072), (0.140, -0.080)], 8))]
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 9], pad=0.012, embed=0.045),
        "adipose": Fin(adipose, [0, 2, 5], pad=0.008, embed=0.035),
        "anal": Fin(anal, [0, 3, 7, 11, 16], pad=0.012, embed=0.045),
        "caudal": Fin(caudal, [0, 2, 6, 10, 12], pad=0.010, embed=0.045),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.012, embed=0.030),
        "pelvic": Fin(pelvic, [0, 3, 7], pad=0.012, embed=0.030),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.094, AXIS - 0.105, z(0.560)])
PECTORAL_ALONG = unit([0.46, -0.20, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.050, float(bot(1.24)) + 0.016, z(1.235)])
PELVIC_ALONG = unit([0.34, -0.52, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, -0.60, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", middle(0.75))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER + 0.01)))
    for name, (parent, edge, (start, _)) in STANDING.items():
        model.bone(name, parent, (0, float(edge(start)), z(start)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, 0.2), island="mouth")
        elif i == GILL_RING:                    # the open crease behind the gill cover
            if max(STEP[k], STEP[k + 1]) > 0:
                name = "crease" if k < 2 else "gills"
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            heights = [(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]
            mesh.add(points, [uv + corner for uv in flat], inside=(0, float(np.mean(heights)), float(np.mean([p[2] for p in points]))), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [loft.flat[0][j] + corner + (0.8, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
        body.add([tip[j] * (side, 1, 1) for j in (0, 3, 4, 7)], [loft.flat[0][j] + corner + (0.8, 0) for j in (0, 3, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends. On the
    # midline nothing opens, so back and belly need one face each.
    left = np.array([-1, 1, 1])
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.010 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, reach)
        flat = loft.flat[index] + corner
        on = np.array([reach * DENSITY, 0])     # it shows the skin just behind the joint
        for k in range(1, POINTS - 2):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] + on, flat[k], flat[k + 1], flat[k + 1] + on], inside=centre, island="skin", mirrored=True)
        for k, way in ((1, 1), (POINTS - 2, -1)):
            mesh.add([front[k], ring[k], ring[k] * left, front[k] * left], [flat[k] + on, flat[k], flat[k], flat[k] + on], outward=(0, way, 0), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own whose tip stands out a little in front of the upper jaw.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        drop = 0.0015 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.0, tongue=0.0), jaw_ring(0.085, 1.03), jaw_ring(MOUTH_CORNER + 0.004, 1.02)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (1, 2, 3, 4)], [chin.flat[0][j] + chin_corner + (0.8, 0) for j in (1, 2, 3, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 4)], [chin.flat[0][j] + chin_corner + (0.8, 0) for j in (1, 1, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 1, 3), (CORNER_RING + 1, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.007) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.011) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * 1.30, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, parts


FAR_TOLERANCE = 0.0105
# Fins that stand on the midline: the bone each hangs on, the edge its foot follows, its first and last ray.
STANDING = {"dorsal_fin_1": ("body", back_edge, DORSAL), "dorsal_fin_2": ("rear", back_edge, ADIPOSE), "anal_fin": ("rear", belly_edge, ANAL)}


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half. So the back is painted as dark as it is to appear, and
# the flanks close to white with a warm tint, which keeps the silver from turning grey.

# Colours by the ring coordinate: 0 the middle of the back, 4 the widest point, 7 the middle of the belly.
SHADES = {
    "female": ([0.0, 0.8, 1.6, 2.2, 2.55, 2.85, 3.3, 4.0, 5.0, 6.0, 7.0],
               [(62, 68, 52), (66, 78, 64), (76, 98, 86), (104, 130, 122), (172, 180, 182), (232, 218, 236), (242, 230, 246), (250, 244, 250), (255, 252, 250), (255, 254, 250), (250, 250, 246)]),
    "male": ([0.0, 0.8, 1.6, 2.2, 2.75, 3.0, 3.3, 4.0, 5.0, 6.0, 7.0],
             [(38, 44, 40), (40, 54, 48), (42, 74, 64), (56, 98, 84), (84, 104, 92), (176, 152, 140), (214, 206, 204), (236, 232, 232), (244, 240, 238), (240, 236, 232), (232, 228, 224)]),
}
SCALE = (3.0, 3.0)  # texels: the scales are tiny
SIDE_LINE = 3.45


def unclipped(colour, limit=254):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def ridge(form_k, low, high, d, start, end):
    """0..1 inside a band along the fish between two ring coordinates, thinning out towards both ends."""
    middle, half = (low + high) / 2, (high - low) / 2
    half = half * np.clip(np.minimum((d - start) / 0.12, (end - d) / 0.30), 0, 1)
    return np.where(half > 0, step(half + 0.06, half - 0.06, np.abs(form_k - middle)), 0.0)


def paint_skin(form, mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    male = form == "male"
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = np.floor((ys + 0.5) / SCALE[1])
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    chance = paintkit.cell_random(column, row, 5)

    colour = ramp(k + 0.12 * (noise(d * 9, k * 1.5, 1) - 0.5), *SHADES[form])
    back = step(2.6, 2.1, k)
    flank = step(2.7, 3.2, k) * step(6.6, 5.8, k)
    # the back shimmers green, in single scales
    colour = mix(colour, (66, 122, 98) if male else (112, 142, 124), (0.42 if male else 0.26) * (chance > 0.66) * back * step(0.5, 1.2, k))
    colour = mix(colour, (30, 38, 38), (0.30 if male else 0.12) * (chance < 0.24) * back)
    # silver, changing softly between a violet and a warm white tone
    sheen = noise(d * 3.2, k * 0.8, 9)
    colour = mix(colour, (226, 218, 252), 0.45 * step(0.50, 0.24, sheen) * flank)
    colour = mix(colour, (255, 252, 246), 0.50 * step(0.52, 0.80, sheen) * flank)
    # fine slanting folds of the muscles show through the skin
    fold = ((xs + 0.9 * np.abs(k - 4.4) * 5) % 6) < 1.2
    colour *= (1 - (0.05 if male else 0.065) * fold * flank * step(5.9, 5.0, k) * step(0.6, 0.75, d))[..., None]
    # the side line: a row of fine points
    line = (np.abs(k - SIDE_LINE) < 0.075) & (d < 2.24)
    colour = mix(colour, (150, 144, 160), 0.55 * line * (xs % 3 < 1))
    if male:
        # Two ridges of long, hairlike scales: one above the side line, one along the edge of the belly.
        for low, high, start, end, tone in ((2.72, 3.30, 0.56, 2.22, ((84, 72, 68), (152, 120, 106))), (5.05, 5.72, 0.62, 1.66, ((122, 110, 112), (176, 162, 160)))):
            band = ridge(k, low, high, d, start, end)
            hair = paintkit.cell_random(xs - np.floor((k - low) * 3.2), 0 * ys, 31)
            pile = mix(np.broadcast_to(np.array(tone[0], float), colour.shape), tone[1], step(0.15, 0.85, hair))
            colour = mix(colour, pile, 0.88 * band)
            # light on the upper edge, shade below: the ridge stands out
            colour = mix(colour, (226, 190, 168), 0.42 * band * (k < low + 0.17))
            colour *= (1 - 0.20 * (k > high) * (k < high + 0.16) * step(start, start + 0.15, d) * step(end, end - 0.30, d))[..., None]
        colour = mix(colour, (252, 246, 242), 0.65 * step(3.52, 3.66, k) * step(4.95, 4.7, k) * step(2.20, 2.0, d))    # the light band between
    else:
        colour = mix(colour, (255, 246, 240), 0.60 * (k > 2.80) * (k < 3.05) * step(0.5, 0.7, d))      # a bright seam under the back
    # a dark point at the foot of each ray of the anal fin
    colour = mix(colour, (112, 104, 116), 0.45 * (t > 0.92) * (t < 0.965) * (xs % 4 < 1) * (d > ANAL[0]) * (d < ANAL[1]))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.30, 0.50, 0.75, 0.90, 1.0], [0.95, 1.0, 1.02, 1.0, 0.98, 0.98, 1.0])[..., None]
    # the shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (116, 112, 124), 0.55 * step(0.075, 0.01, behind) * (ring > GILL_RING) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    # dusky at the root of the tail fin
    root = step(2.215, 2.270, d + 0.03 * (noise(d * 30, y * 30, 23) - 0.5))
    colour = mix(colour, (72, 70, 66) if male else (98, 100, 98), (0.85 if male else 0.50) * root)
    return unclipped(np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, xs, ys), colour))


# Edge of the preopercle, from behind the eye down and forward below it.
PREOPERCLE = [(0.362, AXIS + 0.050), (0.384, AXIS - 0.010), (0.376, AXIS - 0.072), (0.336, AXIS - 0.112), (0.262, AXIS - 0.120)]


def paint_head(form, y, d, k, ring, t, xs, ys):
    """Dark crown and snout over silver cheeks. A spawning male has a black gill cover."""
    male = form == "male"
    fleck = noise(xs / 3, ys / 3, 2)
    crown = ramp(k, [0.0, 1.0, 2.4], [(44, 46, 42), (48, 52, 48), (62, 68, 64)] if male else [(66, 76, 68), (72, 86, 80), (98, 112, 110)])
    crown *= (1 + 0.14 * (fleck - 0.5))[..., None]
    plate = ramp(k, [2.6, 3.6, 5.0, 7.0], [(196, 188, 184), (224, 216, 212), (238, 232, 228), (236, 230, 224)] if male
                 else [(234, 228, 240), (246, 240, 248), (255, 250, 250), (250, 248, 244)])
    border = np.interp(d, [0.0, 0.16, 0.24, 0.34, 0.54], [AXIS - 0.02, AXIS + 0.040, AXIS + 0.070, AXIS + 0.076, AXIS + 0.080])
    head = mix(plate, crown, step(-0.010, 0.012, y - border + 0.010 * (fleck - 0.5)))
    # the snout before the eye, dark towards its tip
    muzzle = step(0.200, 0.130, d + 0.30 * (AXIS - 0.03 - y) * (y < AXIS - 0.03))
    tones = [(48, 44, 40), (70, 64, 56), (104, 96, 84), (150, 142, 132)] if male else [(66, 66, 64), (88, 88, 86), (128, 130, 130), (190, 190, 196)]
    head = mix(head, ramp(d, [0.0, 0.05, 0.11, 0.20], tones) * np.interp(k, [1.2, 3.2], [0.72, 1.0])[..., None], 0.92 * muzzle)
    head = mix(head, (34, 34, 34), 0.80 * (np.hypot((d - 0.108) / 1.4, y - AXIS - 0.018) < 0.0085))  # nostril

    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    side = (y < border - 0.012) & (k < 6.3) & (d > 0.2)
    behind = side & (d > edge_d)
    # relief: the cheek falls away to the edge of the preopercle, the gill cover rises behind it
    head *= (1 - 0.13 * side * ~behind * step(0.040, 0.006, line))[..., None]
    facet = noise(d * 20, y * 24, 4)
    if male:    # black, breaking up into silver towards the throat
        soot = step(AXIS - 0.150, AXIS - 0.105, y + 0.05 * (facet - 0.5)) * (d > edge_d - 0.010 + 0.055 * (noise(d * 26, y * 30, 14) - 0.4)) * (k < 6.0) * (y < border + 0.02)
        head = mix(head, (40, 36, 42), 0.90 * soot)
        head = mix(head, (92, 84, 98), 0.55 * soot * (facet > 0.62))
        head = mix(head, (120, 112, 108), 0.40 * side * ~behind * (facet > 0.52))
        head = mix(head, (120, 108, 112), 0.45 * behind * (line < 0.012))
    else:
        head = mix(head, (255, 253, 252), 0.75 * behind * (facet > 0.54))
        head = mix(head, (214, 206, 226), 0.50 * behind * (facet < 0.36))
        head = mix(head, (92, 92, 98), 0.45 * step(0.36, 0.46, d) * (y < border) * step(border - 0.060, border - 0.020, y + 0.03 * (fleck - 0.5)))  # dusky upper corner
        head = mix(head, (255, 253, 250), 0.70 * behind * (line >= 0.0055) * (line < 0.017))
    head = mix(head, (156, 150, 162) if not male else (78, 72, 76), 0.62 * side * (line < 0.0055))
    # hind edge of the gill cover: a pale rim
    head = mix(head, (124, 116, 124) if male else (255, 252, 250), 0.60 * (ring > GILL_RING - 0.13) * (k > 2.8) * (k < 6.3))
    # rays of the gill membrane under the throat
    head *= (1 - 0.07 * (t > 0.86) * (d > 0.26) * ((t * 24) % 1 < 0.4))[..., None]
    head = mix(head, (40, 38, 36) if male else (62, 62, 62), 0.60 * (d < MOUTH_CORNER) * (y < mouth(d) + 0.0088) * (k < WIDEST + 0.1))  # lip
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(head, (70, 66, 66) if male else (118, 116, 124), 0.62 * step(1.28, 1.10, socket))


def paint_jaw(form, attrs):
    """The lower jaw: dark at its tip and along the lip, silver behind."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    tones = [(46, 42, 38), (74, 66, 58), (124, 114, 102), (206, 198, 192)] if form == "male" else [(70, 70, 68), (112, 112, 112), (186, 186, 190), (240, 236, 240)]
    colour = ramp(d, [0.0, 0.05, 0.11, 0.20], tones)
    colour = mix(colour, (246, 242, 240), 0.35 * step(2.0, 3.2, k) * step(0.05, 0.14, d))
    return mix(colour, (48, 46, 46), 0.45 * (k < 1.35))


def paint_eye(form, attrs):
    """A large eye: silver-white iris, dusky above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.5, 0.95], [(255, 252, 248), (255, 252, 246), (240, 236, 232), (158, 154, 152)])
    colour = mix(colour, (196, 186, 166), 0.65 * (np.abs(radius - 0.58) < 0.05))
    colour = np.where((radius < 0.47)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.94)[..., None], (76, 72, 74) if form == "male" else (110, 106, 112), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.17)) < 0.085)[..., None], (248, 251, 255), colour)
    return colour, radius <= 1.07


# Fins: glassy membranes with fine rays, painted opaque and pale. Root, membrane, ray.
GLASS = {"male": ((140, 134, 128), (212, 206, 200), (120, 114, 112)), "female": ((172, 176, 170), (224, 226, 222), (162, 166, 164))}
RAY = 0.0046


def paint_fin(form, name, m):
    root, film, ray = GLASS[form]
    # The share of each ray that is there: all of the male's sheet; the female's fins are a little smaller, and her anal
    # fin is highest in front and falls in a straight line.
    reach = np.ones(m.position.shape)
    if form == "female" and name == "anal":
        reach = np.interp(m.position, [0.0, 0.10, 0.22, 0.40, 0.60, 0.80, 1.0], [0.95, 0.80, 0.63, 0.49, 0.42, 0.40, 0.48])
    elif form == "female" and name in ("pectoral", "pelvic", "dorsal"):
        reach = reach * {"pectoral": 0.84, "pelvic": 0.84, "dorsal": 0.90}[name]
    along = m.along / reach
    colour = ramp(along, [0.0, 0.30, 1.0], [root, mix(np.array(root, float), film, 0.6), film])
    colour = mix(colour, ray, 0.55 * (m.ray < RAY))
    if name == "caudal":
        colour = mix(colour, (76, 74, 70) if form == "male" else (112, 114, 112), 0.75 * step(0.34, 0.06, along))
        colour = mix(colour, ray, 0.35 * step(0.90, 0.96, np.abs(m.position - 0.5) * 2))
    if name == "anal" and form == "male":   # dusky rays between white skin, pale at the foot
        colour = mix(colour, (232, 226, 222), 0.45 * step(0.30, 0.10, along))
    if name == "adipose":
        return ramp(along, [0.0, 1.0], [(84, 92, 84), (150, 152, 144)] if form == "male" else [(110, 124, 116), (178, 188, 182)]), m.inside & (m.along <= 1.0)
    depth = {"caudal": 0.05, "anal": 0.10}.get(name, 0.07)
    return colour, (m.inside & (along <= 1 - depth * np.sin(np.pi * m.across))) | (m.ray < RAY * 0.8) & (along <= 1.0) & (m.inside | (reach == 1))


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(form, mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (84, 74, 72)), ("gills", (120, 104, 112)), ("crease", (62, 62, 62))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(form, attrs))]
    for name, part in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_map = paintkit.FinMap(attrs[..., 0], attrs[..., 1], part.rays)
        part_colour, part_alpha = paint_fin(form, name, fin_map)
        # What the sheet has below the foot of the rays lies in the body and closes the joint.
        foot = (fin_map.along < 0.05) & fin_map.inside
        painted.append((mask, part_colour, part_alpha | foot))
    for mask, part_colour, part_alpha in painted:
        colour[mask], alpha[mask] = part_colour[mask], part_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, share, names=tuple(STANDING)):
    """Lowers the fins on the midline to a share of their height. The foot of a long fin follows the slope of the
    body, so each is also turned a little, which keeps its foot on the body."""
    for bone in names:
        _, edge, (start, end) = STANDING[bone]
        slope = float((edge(end) - edge(start)) / (end - start))
        clip.hold(bone, "scale", (1, share, 1))
        clip.hold(bone, "rotation", (float(np.degrees(np.arctan(slope) - np.arctan(slope * share))), 0, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull and a faint wave runs through the tail.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 60), ("tail", 3.4, 115), ("caudal_fin", 5.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 13 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.3 lengths a second: two beats a second, the wave growing towards the tail.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.8, 55), ("tail", 9.5, 112), ("caudal_fin", 12.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * sine(phase, 1, 90)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 8, 0))
    fold(swim, 0.88, ("dorsal_fin_1", "anal_fin"))
    clips["swim"] = swim

    # Fleeing: six beats a second, the fins on the midline laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.4, 0), ("rear", 12.0, 55), ("tail", 15.0, 112), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 16, 0))
    fold(dart, 0.45, ("dorsal_fin_1",))
    fold(dart, 0.65, ("anal_fin",))
    clips["dart"] = dart

    # Out of the water: on its side. Two bursts in which head and tail curl up off the ground and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.125 - AXIS + 0.17 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 10), ("rear", -19), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (18 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (20, -sign * 14, 0))
    fold(flop, 0.5)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        low, high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", high - low, "eye", EYE_SIZE, {name: fin.size(DENSITY) for name, fin in fin_parts.items()})
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.75, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(sex, fish, fin_parts)))
