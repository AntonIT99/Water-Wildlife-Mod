"""European smelt (Osmerus eperlanus), an adult of 18 cm total length: model, texture and animations.

    python tools/species/european_smelt.py            writes the model, the animations and the texture
    python tools/species/european_smelt.py --layout   writes a texture that shows the layout instead

16 units to the block, so 2.88 units from the lower jaw, which juts out, to the tips of the tail. Lengths below are
`d`, units behind the tip of the lower jaw; heights are `y` above the entity's origin, with the belly at 0.2. Outline
and fins are measured on photographs of fresh fish from the side, in shares of the total length: head 20.5 %, greatest
depth 14.5 %, tail stalk 5.2 %, eye 3.9 %, dorsal fin from 45 to 52 %, pelvic fins at 44.5 %, anal fin from 64 to 76.5 %,
adipose fin at 74 %, the scales end at 87 % and the tail is forked to 92.5 %. The mouth reaches back to the hind edge
of the eye. Both sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_smelt"
WIDTH, HEIGHT = 416, 128
DENSITY = 130        # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 200
LENGTH = 2.88
AXIS = 0.409         # half way between back and belly where the fish is deepest


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline: height of back and belly above the axis, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.006, -0.036, 0.022),
    (0.04, 0.034, -0.060, 0.036),
    (0.12, 0.074, -0.096, 0.058),
    (0.22, 0.109, -0.126, 0.079),
    (0.34, 0.139, -0.152, 0.096),
    (0.46, 0.160, -0.172, 0.108),
    (0.60, 0.176, -0.187, 0.117),
    (1.00, 0.201, -0.209, 0.127),
    (1.30, 0.207, -0.207, 0.126),
    (1.52, 0.196, -0.196, 0.119),
    (1.85, 0.158, -0.156, 0.098),
    (2.20, 0.106, -0.092, 0.062),
    (2.42, 0.082, -0.068, 0.039),
    (2.52, 0.081, -0.068, 0.026),
    (2.60, 0.086, -0.073, 0.016),
])
MOUTH_CORNER = 0.262
JOINTS = (1.56, 2.20, 2.50)     # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The widest point lies below the middle, so that most of the silver flank
# looks up a little into the light and keeps its shine.
BODY_SHAPE = [(0.40, 0.030), (0.67, 0.110), (0.84, 0.250), (1.00, 0.660), (0.90, 0.850), (0.54, 0.965)]
TAIL_SHAPE = [(0.40, 0.040), (0.68, 0.130), (0.84, 0.275), (1.00, 0.650), (0.92, 0.830), (0.56, 0.945)]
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
    return AXIS - 0.008 - d * 0.066 / MOUTH_CORNER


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
    return np.array([(0, t, z(d)), (0.44 * w, t - 0.05 * (t - m), z(d)), (0.78 * w, t - 0.18 * (t - m), z(d)), (0.97 * w, t - 0.70 * (t - m), z(d)), (w, m, z(d)),
                     (0.6 * w, m + 0.002, z(d)), (0.3 * w, m + 0.003, z(d)), (0, m + 0.003, z(d))])


GILL_SWEEP = [0.480, 0.487, 0.520, 0.572, 0.592, 0.572, 0.505, 0.430]  # the rear edge of the gill cover
TRUNK_RINGS = (1.08, JOINTS[0], 1.88, JOINTS[1], JOINTS[2])


def rings():
    corner = snout(MOUTH_CORNER)
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0.0)], axis=1)
    # the tail stalk ends in an upright edge between the rays, a little higher than the stalk itself
    end = section([2.556, 2.568, 2.584, 2.596, 2.596, 2.584, 2.568, 2.556], TAIL_SHAPE) * (0, 1, 1)
    return [
        snout(0.030),
        snout(0.128),
        corner,         # the eye sits on the flat between this ring and the one before
        section([0.375, 0.378, 0.385, 0.395, 0.395, 0.385, 0.365, 0.345], [(0.42, 0.028), (0.75, 0.105), (0.94, 0.300), (1.0, 0.630), (0.86, 0.820), (0.48, 0.955)]),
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
EYE = dict(d=0.212, y=AXIS + 0.035, radius=0.055)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (352, 2), "dorsal": (2, 77), "anal": (64, 77), "pectoral": (130, 77), "pelvic": (190, 77), "eye": (242, 77),
          "adipose": (274, 77), "jaw": (304, 77), "mouth": (274, 104), "gills": (284, 104), "crease": (294, 104)}
PATCH = 6           # side of the plain patches


def back_edge(d):
    """The back and the belly as the mesh has them, straight between its rings: there the fins stand."""
    at = np.array((0.50, *TRUNK_RINGS))
    return np.interp(d, at, top(at))


def belly_edge(d):
    at = np.array((0.50, *TRUNK_RINGS))
    return np.interp(d, at, bot(at))


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL, ANAL, ADIPOSE = (1.300, 1.495), (1.845, 2.195), (2.085, 2.165)     # first and last ray


def fins():
    """The fins in their own planes; for those on the midline that plane is (d, y)."""
    def standing(edge, ends, count, contour):
        return [((d, float(edge(d))), tuple(tip)) for d, tip in zip(np.linspace(*ends, count), along_contour(contour, count))]

    dorsal = standing(back_edge, DORSAL, 11, [(1.440, AXIS + 0.395), (1.490, AXIS + 0.440), (1.525, AXIS + 0.440), (1.570, AXIS + 0.375), (1.610, AXIS + 0.310), (1.645, AXIS + 0.258)])
    anal = standing(belly_edge, ANAL, 14, [(1.905, AXIS - 0.270), (1.955, AXIS - 0.312), (1.995, AXIS - 0.308), (2.050, AXIS - 0.255), (2.120, AXIS - 0.205), (2.200, AXIS - 0.168), (2.270, AXIS - 0.140)])
    # The adipose fin: a small fleshy flap, free at its rounded rear end.
    adipose = standing(back_edge, ADIPOSE, 5, [(2.110, AXIS + 0.140), (2.150, AXIS + 0.164), (2.195, AXIS + 0.166), (2.228, AXIS + 0.148), (2.218, AXIS + 0.124)])
    # Tail fin: deeply forked, both lobes pointed.
    half = [(2.690, 0.0), (2.700, 0.030), (2.735, 0.080), (2.785, 0.130), (2.845, 0.178), (2.896, 0.208), (2.888, 0.215), (2.750, 0.182)]
    tips = along_contour([(d, -h) for d, h in half[::-1]] + half[1:], 15)
    middle = AXIS + 0.006
    caudal = [((2.510, middle + h), (tip[0], middle + tip[1])) for h, tip in zip(np.linspace(-0.076, 0.076, 15), tips)]

    # Paired fins: p runs along the fin, q across it, the leading edge at +q. Both are rather narrow and pointed.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.030, -0.030, 11), along_contour(
        [(0.292, 0.056), (0.320, 0.042), (0.322, 0.020), (0.290, -0.014), (0.240, -0.042), (0.180, -0.058), (0.120, -0.060)], 11))]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.026, -0.026, 8), along_contour(
        [(0.255, 0.070), (0.282, 0.052), (0.284, 0.020), (0.250, -0.026), (0.195, -0.062), (0.130, -0.074)], 8))]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], pad=0.012, embed=0.045),
        "adipose": Fin(adipose, [0, 2, 4], pad=0.008, embed=0.035),
        "anal": Fin(anal, [0, 2, 6, 13], pad=0.012, embed=0.045),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], pad=0.010, embed=0.045),
        "pectoral": Fin(pectoral, [0, 3, 6, 10], pad=0.012, embed=0.030),
        "pelvic": Fin(pelvic, [0, 3, 7], pad=0.012, embed=0.030),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.096, AXIS - 0.128, z(0.612)])
PECTORAL_ALONG = unit([0.44, -0.22, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.056, float(bot(1.28)) + 0.016, z(1.285)])
PELVIC_ALONG = unit([0.30, -0.36, 0.88])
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
                name = "crease" if k < 3 else "gills"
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
    chin = Loft([jaw_ring(0.0, tongue=0.0), jaw_ring(0.115, 1.03), jaw_ring(MOUTH_CORNER + 0.004, 1.02)], DENSITY, anchor=1)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 2), (CORNER_RING, 2), (CORNER_RING, 3), (CORNER_RING - 1, 3))])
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
SHADES = ([0.0, 0.8, 1.5, 2.0, 2.35, 2.6, 3.1, 4.0, 5.0, 6.0, 7.0],
          [(96, 100, 74), (100, 106, 78), (112, 120, 90), (134, 144, 114), (176, 180, 158), (250, 246, 246), (252, 249, 253), (253, 251, 254), (254, 251, 250), (253, 250, 246), (248, 246, 240)])
SCALE = (4.0, 4.0)  # texels: about 60 scales along the fish


def unclipped(colour, limit=254):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = np.floor((ys + 0.5) / SCALE[1])
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    chance = paintkit.cell_random(column, row, 5)
    dust = paintkit.cell_random(xs, ys, 11)

    colour = ramp(k + 0.10 * (noise(d * 9, k * 1.5, 1) - 0.5), *SHADES)
    back = step(2.5, 2.0, k)
    flank = step(2.5, 2.9, k) * step(6.4, 5.4, k)
    # the glassy back: a few scales lighter or greener, and fine dark dots along their edges
    colour = mix(colour, (142, 154, 116), 0.28 * (chance > 0.70) * back)
    colour = mix(colour, (62, 64, 48), 0.30 * back * (dust > 0.80) * step(0.35, 0.65, noise(xs / 5, ys / 4, 3) + 0.15))
    # the silver band: a thin sheen of pink and violet along its whole upper part, a breath of blue below it
    band = step(2.45, 2.75, k) * step(4.9, 4.2, k) * step(0.5, 0.62, d)
    drift = noise(d * 5.0, k * 0.7, 9)
    upper = step(2.75, 3.0, k) * step(3.75, 3.2, k)
    colour = mix(colour, mix(np.broadcast_to(np.array((255, 218, 240), float), colour.shape), (222, 206, 255), step(0.25, 0.75, drift)), 0.62 * upper * band)
    colour = mix(colour, (222, 236, 255), 0.45 * step(3.2, 3.8, k) * band)
    # a bright seam where the silver begins under the back
    colour = mix(colour, (255, 253, 246), 0.75 * (k > 2.52) * (k < 2.86) * step(0.55, 0.7, d))
    # the edges of the scales and the slanting folds of the muscles show in the band
    fold = ((xs + 5.0 * (k - 3.5) + 1.5 * (noise(xs / 9, 0 * ys, 27) - 0.5)) % 5) < 1.1
    colour *= (1 - 0.085 * fold * band * step(2.85, 3.1, k) * step(0.62, 0.78, d))[..., None]
    colour *= (1 - 0.05 * (chance < 0.3) * flank)[..., None]
    # below the band the flank is plain and milky, a little warmer over the belly
    colour = mix(colour, (228, 222, 226), 0.30 * step(4.2, 4.7, k) * step(5.8, 5.2, k) * step(0.62, 0.75, d))
    # a dark point at the foot of each ray of the anal fin
    colour = mix(colour, (112, 108, 104), 0.50 * (t > 0.92) * (t < 0.965) * (xs % 4 < 1) * (d > ANAL[0]) * (d < ANAL[1]))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.30, 0.50, 0.75, 0.90, 1.0], [0.95, 1.0, 1.02, 1.0, 0.98, 0.98, 1.0])[..., None]
    # the shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (124, 112, 122), 0.55 * step(0.065, 0.01, behind) * (ring > GILL_RING) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    # back, silver and belly run on to the foot of the tail fin and only fade towards its colour
    root = step(2.44, 2.60, d + 0.03 * (noise(d * 30, y * 30, 23) - 0.5))
    colour = mix(colour, (190, 190, 168), 0.45 * root * step(1.8, 2.6, k))
    return unclipped(np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, xs, ys), colour))


# Edge of the preopercle, from behind the eye down and forward below it.
PREOPERCLE = [(0.392, AXIS + 0.060), (0.418, AXIS + 0.000), (0.410, AXIS - 0.070), (0.372, AXIS - 0.112), (0.290, AXIS - 0.126)]


def paint_head(y, d, k, ring, t, xs, ys):
    """Olive crown, a rosy glassy snout, and mirrors of silver on cheek and gill cover."""
    fleck = noise(xs / 3, ys / 3, 2)
    dust = paintkit.cell_random(xs, ys, 11)
    crown = ramp(k, [0.0, 1.0, 2.4], [(92, 92, 72), (100, 102, 80), (128, 126, 108)])
    crown *= (1 + 0.12 * (fleck - 0.5))[..., None]
    crown = mix(crown, (54, 54, 46), 0.45 * (dust > 0.80) * (k < 2.2))
    plate = ramp(k, [2.4, 3.6, 5.0, 7.0], [(226, 214, 218), (240, 232, 238), (250, 244, 244), (246, 240, 236)])
    border = np.interp(d, [0.0, 0.14, 0.24, 0.36, 0.60], [AXIS - 0.01, AXIS + 0.045, AXIS + 0.080, AXIS + 0.092, AXIS + 0.112])
    head = mix(plate, crown, step(-0.012, 0.012, y - border + 0.010 * (fleck - 0.5)))
    # the snout before the eye, darkest at its tip
    muzzle = step(0.215, 0.135, d + 0.30 * (AXIS - 0.03 - y) * (y < AXIS - 0.03))
    head = mix(head, ramp(d, [0.0, 0.05, 0.12, 0.21], [(98, 88, 78), (134, 122, 108), (178, 164, 152), (218, 206, 202)]) * np.interp(k, [1.2, 3.2], [0.80, 1.0])[..., None], 0.90 * muzzle)
    head = mix(head, (52, 48, 44), 0.80 * (np.hypot((d - 0.118) / 1.4, y - AXIS - 0.036) < 0.0085))  # nostril

    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    side = (y < border - 0.012) & (k < 6.3) & (d > 0.2)
    behind = side & (d > edge_d)
    # relief: the cheek falls away to the edge of the preopercle, the gill cover rises behind it
    head *= (1 - 0.12 * side * ~behind * step(0.040, 0.006, line))[..., None]
    facet = noise(d * 18, y * 22, 4)
    head = mix(head, (212, 192, 200), 0.45 * side * step(AXIS - 0.085, AXIS - 0.125, y))                       # rosy where it is glassy
    cheek = np.hypot((d - 0.335) / 0.052, (y - AXIS + 0.030) / 0.066)
    cover = np.hypot((d - 0.500) / 0.066, (y - AXIS + 0.020) / 0.092)
    head = mix(head, (255, 254, 255), 0.90 * side * np.maximum(step(1.10, 0.85, cheek), step(1.10, 0.85, cover)))
    head = mix(head, (206, 214, 250), 0.45 * behind * (facet < 0.42))
    head = mix(head, (255, 220, 232), 0.40 * behind * (facet > 0.62))
    head = mix(head, (128, 118, 118), 0.42 * step(0.42, 0.50, d) * (y < border) * step(border - 0.055, border - 0.020, y + 0.03 * (fleck - 0.5)))  # dusky upper corner
    head = mix(head, (158, 140, 150), 0.65 * side * (line < 0.0058))
    # hind edge of the gill cover: a pale rim
    head = mix(head, (255, 252, 250), 0.60 * (ring > GILL_RING - 0.13) * (k > 2.8) * (k < 6.3))
    # rays of the gill membrane under the throat
    head *= (1 - 0.07 * (t > 0.86) * (d > 0.30) * ((t * 24) % 1 < 0.4))[..., None]
    # the long upper jaw: a pale bone along the mouth, dark at the lip
    bone = (d < MOUTH_CORNER + 0.01) * (k < WIDEST + 0.1)
    head = mix(head, (226, 210, 206), 0.55 * bone * (d > 0.07) * (y < mouth(d) + 0.030))
    head = mix(head, (170, 154, 152), 0.55 * bone * (d > 0.07) * (np.abs(y - mouth(d) - 0.032) < 0.0045))
    head = mix(head, (78, 64, 62), 0.70 * bone * (y < mouth(d) + 0.0090))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(head, (120, 112, 112), 0.60 * step(1.30, 1.12, socket))


def paint_jaw(attrs):
    """The lower jaw: rosy and dusky at its tip and along the lip, silver behind."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(d, [0.0, 0.05, 0.12, 0.24], [(120, 98, 92), (166, 140, 134), (214, 194, 190), (244, 234, 232)])
    colour = mix(colour, (248, 242, 238), 0.35 * step(2.0, 3.2, k) * step(0.05, 0.14, d))
    return mix(colour, (84, 66, 64), 0.50 * (k < 1.35))


def paint_eye(attrs):
    """A large eye: silver-white iris, dusky above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.5, 0.95], [(255, 253, 248), (255, 252, 244), (240, 236, 226), (166, 164, 148)])
    colour = mix(colour, (190, 184, 160), 0.65 * (np.abs(radius - 0.58) < 0.05))
    colour = np.where((radius < 0.48)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.94)[..., None], (108, 102, 100), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.17)) < 0.095)[..., None], (248, 251, 255), colour)
    return colour, radius <= 1.07


# Fins: glassy membranes with fine rays, painted opaque and pale. Root, membrane, ray.
GLASS = ((202, 204, 184), (238, 240, 232), (176, 180, 170))
RAY = 0.0046


def paint_fin(name, m):
    root, film, ray = GLASS
    along = m.along
    colour = ramp(along, [0.0, 0.30, 1.0], [root, mix(np.array(root, float), film, 0.6), film])
    if name in ("pectoral", "pelvic"):  # their rays stand closer than the texels, so every other gap is shaded instead
        colour = mix(colour, ray, 0.45 * (m.cell % 2) * step(0.05, 0.25, along))
    else:
        colour = mix(colour, ray, 0.55 * (m.ray < RAY))
    if name == "caudal":
        lobe = np.abs(m.position - 0.5) * 2
        colour = mix(colour, (176, 176, 148), 0.80 * step(0.45, 0.05, along))
        colour = mix(colour, (112, 116, 116), 0.80 * step(0.62, 0.94, along))      # dusky hind edge
        colour = mix(colour, (124, 128, 122), 0.45 * step(0.88, 0.95, lobe))
    if name in ("dorsal", "anal"):      # dusky at the front edge
        colour = mix(colour, (132, 134, 120), 0.50 * step(0.12, 0.04, m.position))
    if name in ("pectoral", "pelvic"):  # they lie in the light, the fins on the midline do not
        colour = colour * 0.80
    if name == "adipose":
        return ramp(along, [0.0, 1.0], [(134, 142, 114), (186, 192, 174)]), m.inside & (along <= 1.0)
    depth = {"caudal": 0.05, "anal": 0.10}.get(name, 0.07)
    return colour, (m.inside & (along <= 1 - depth * np.sin(np.pi * m.across))) | (m.ray < RAY * 0.8) & (along <= 1.0)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (124, 94, 90)), ("gills", (150, 112, 118)), ("crease", (84, 84, 66))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(attrs))]
    for name, part in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_map = paintkit.FinMap(attrs[..., 0], attrs[..., 1], part.rays)
        part_colour, part_alpha = paint_fin(name, fin_map)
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
    flop.track("root", "position", lambda phase: (0, 0.130 - AXIS + 0.18 * max(0.0, -curl(phase)), 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        low, high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", high - low, "eye", EYE_SIZE, {name: fin.size(DENSITY) for name, fin in fin_parts.items()})
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.75, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
