"""Atlantic herring (Clupea harengus): model, texture and animations.

    python tools/species/atlantic_herring.py            writes the three asset files
    python tools/species/atlantic_herring.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the lower
jaw to the tips of the tail. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y`
above the entity's origin, with the belly at 0.2. Outline and fins are the mean of two photographs exactly
from the side: the body is a fifth of the length deep and half as wide as deep, the head takes up 19 %, the
dorsal fin begins at 45 % and the small pelvic fins sit below its middle. The fish comes in large shoals,
so it is built from few faces.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_herring"
WIDTH, HEIGHT = 512, 160
DENSITY = 112       # texels per unit: a texel is a little more than half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 4.0
AXIS = 0.64         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without the fins: height of back and belly, half width. The belly is curved a
# little deeper than the back.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.682, 0.630, 0.030),
    (0.03, 0.698, 0.594, 0.050),
    (0.09, 0.742, 0.540, 0.078),
    (0.17, 0.783, 0.482, 0.103),
    (0.30, 0.824, 0.416, 0.130),
    (0.46, 0.866, 0.362, 0.153),
    (0.72, 0.920, 0.302, 0.182),
    (1.00, 0.964, 0.244, 0.201),
    (1.35, 0.998, 0.202, 0.209),
    (1.75, 1.016, 0.206, 0.204),
    (2.05, 0.996, 0.242, 0.188),
    (2.32, 0.956, 0.292, 0.166),
    (2.66, 0.898, 0.376, 0.132),
    (3.00, 0.824, 0.470, 0.093),
    (3.22, 0.778, 0.504, 0.069),
    (3.42, 0.774, 0.506, 0.050),
])
MOUTH_CORNER = 0.17
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (2.32, 3.04, 3.42)
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Compressed, but with a round back and a
# belly that narrows to a blunt keel.
BODY_SHAPE = [(0.40, 0.030), (0.74, 0.125), (0.94, 0.275), (1.00, 0.530), (0.88, 0.765), (0.48, 0.940)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.320), (1.00, 0.500), (0.90, 0.700), (0.56, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.006, 0.018, 0.022, 0.020, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth that points upward, so it falls steeply."""
    return 0.677 - d * (0.677 - 0.556) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.82 * w, b + 0.42 * (m - b), z(d)), (0.44 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), *((x * w, y, z(d)) for x, y in sides), (w, m, z(d)),
                     (0.6 * w, m + 0.003, z(d)), (0.3 * w, m + 0.004, z(d)), (0, m + 0.004, z(d))])


GILL_SWEEP = [0.58, 0.59, 0.61, 0.665, 0.735, 0.750, 0.66, 0.55]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.80, 0.10), (0.96, 0.24), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.40, 0.03), (0.74, 0.125), (0.95, 0.27), (1.0, 0.53), (0.89, 0.76), (0.50, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.14
    fork[:, 2] += (0.07, 0.10, 0.13, 0.15, 0.15, 0.13, 0.10, 0.07)
    return [
        snout(0.030, [(0.50, 0.694), (0.86, 0.684), (1.0, 0.671)]),
        snout(0.090, [(0.50, 0.735), (0.86, 0.713), (1.0, 0.672)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([0.44, 0.44, 0.45, 0.46, 0.46, 0.45, 0.40, 0.35], [(0.42, 0.025), (0.77, 0.095), (0.95, 0.205), (1.0, 0.57), (0.88, 0.77), (0.50, 0.94)]),
        gill,
        shoulder,
        section([1.00, 1.00, 1.00, 1.01, 1.02, 1.02, 0.98, 0.94], BODY_SHAPE),
        section(1.36, BODY_SHAPE),
        section(1.76, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.68, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 9, 11, 12
EYE = dict(d=0.287, y=0.674, radius=0.089)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "eye": (420, 110), "mouth": (460, 110), "gills": (470, 110), "crease": (480, 110), "cap": (490, 110), "throat": (500, 110), "jaw": (460, 122),
          "dorsal": (2, 115), "anal": (86, 115), "pectoral": (161, 115), "pelvic": (236, 115)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL = (1.81, 2.29)
ANAL = (2.60, 3.03)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A single short dorsal fin, triangular, with a hollow rear edge.
    dorsal = lean(np.linspace(*DORSAL, 15), [0.10, 0.235, 0.355, 0.385, 0.345, 0.300, 0.262, 0.230, 0.205, 0.183, 0.165, 0.150, 0.138, 0.128, 0.122], np.linspace(55, 66, 15))
    anal = lean(np.linspace(*ANAL, 15), [0.06, 0.090, 0.102, 0.100, 0.094, 0.088, 0.083, 0.079, 0.076, 0.073, 0.071, 0.070, 0.070, 0.073, 0.078], np.linspace(48, 66, 15), down=True)

    # Tail fin: deeply forked, with narrow pointed lobes.
    spread = np.linspace(-1, 1, 21)
    reach = np.interp(np.abs(spread), [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0.225, 0.255, 0.325, 0.430, 0.570, 0.650, 0.700])
    angle = np.radians(37 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((3.435, AXIS + 0.125 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.85, 1], [0.17, 0.26, 0.36, 0.45, 0.48, 0.46])
        a = np.radians(-5 + 9 * t)
        base = np.array([0.015 * t, 0.045 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.026, -0.026, 5), [(0.240, 0.044), (0.245, 0.018), (0.215, -0.010), (0.170, -0.034), (0.120, -0.046)])]
    return {
        "dorsal": Fin(dorsal, [0, 3, 14]),
        "anal": Fin(anal, [0, 2, 14], embed=0.06),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.09),
        "pectoral": Fin(pectoral, [0, 4, 8], embed=0.04),
        "pelvic": Fin(pelvic, [0, 4], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.143, 0.385, z(0.775)])
PECTORAL_ALONG = unit([0.24, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.060, 0.246, z(1.96)])
PELVIC_ALONG = unit([0.16, -0.17, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(1.35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.545, z(0.19)))
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL[1])) - 0.02, z(DORSAL[1])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[1])) + 0.02, z(ANAL[1])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, 0.2), island="mouth")
        elif i == GILL_RING:                    # the step under the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 6 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], min(j, 4), 0, loft.girth[0][min(j, 4)]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.09), (FIRST_TAIL, tail, 0.06), (FIRST_CAUDAL, caudal, 0.035)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end = loft.rings[FIRST_CAUDAL] - (0, 0, 0.004)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("cap"), outward=(0, 0, 1), island="cap")

    # Lower jaw: a wedge of its own whose tip stands out in front of the upper jaw, as in every herring.
    def jaw_ring(d, scale=1.0, tongue=0.02):
        lip, *below = chin_points(d, scale)
        drop = 0.002 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.0, tongue=0.0), jaw_ring(0.09, 1.03), jaw_ring(MOUTH_CORNER + 0.006, 1.02)], DENSITY, anchor=1)  # a hair wider than the head: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], max(j, 1), 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.014) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.007)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter, always tinted blue, never as neutral grey.

# The edge between the blue back and the silver flank: height at each length.
EDGE = [(0.00, 0.690), (0.30, 0.765), (0.55, 0.772), (0.80, 0.782), (1.20, 0.800), (1.60, 0.812), (2.00, 0.806), (2.50, 0.770), (3.00, 0.712), (3.42, 0.684)]
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in units.
BACK = ([0.00, 0.045, 0.10, 0.20, 0.34], [(52, 106, 140), (32, 78, 116), (22, 60, 98), (18, 48, 80), (17, 43, 70)])
FLANK = ([0.00, 0.020, 0.040, 0.075, 0.18, 0.34, 0.48, 0.60],
         [(176, 212, 230), (240, 244, 214), (226, 242, 242), (204, 234, 255), (184, 220, 255), (194, 226, 255), (204, 232, 255), (224, 242, 255)])
SCALE = (6.0, 5.0)  # texels: about 60 large scales along the body


def edge(d):
    return np.interp(d, *zip(*EDGE))


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Large thin scales in rows along the fish. Each has nearly one tone, which it takes from its middle, so
    # the edge of the back follows the scales.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    # The rear end of a scale is round: at its corners the next one shows.
    column = np.floor(along)
    column += (np.abs(rows - row - 0.5) > 0.35) * (along % 1 > 1 - 1.01 / SCALE[0])
    cx, cy = along - column, rows - row
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    above = y - edge(d)
    whole = np.where(mask[mid_y, mid_x], above[mid_y, mid_x], above)
    above = 0.45 * above + 0.55 * whole

    dark = above > 0
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(-above, *FLANK))
    # a tinge of green over the back, in large soft patches
    colour = np.where(dark[..., None], mix(colour, (24, 78, 86), 0.45 * step(0.35, 0.75, noise(d * 2.4, t * 6, 9))), colour)

    scaled = step(0.97, 0.86, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.01 / SCALE[0] - (np.abs(cy - 0.5) > 0.35) / SCALE[0]).astype(float)
    shine = (cx > 0.30) * (cx < 0.75) * (np.abs(cy - 0.5) < 0.35)
    colour *= (1 + scaled * np.where(dark, 0.04 - 0.27 * rim + 0.12 * (chance - 0.5), 0.01 - 0.075 * rim + 0.05 * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 255, 255), scaled * shine * np.where(dark, 0.05 * chance, 0.32 * chance))
    # faint sheens on the silver: rose towards the tail, blue in the middle
    colour = np.where(dark[..., None], colour, mix(colour, (178, 212, 252), 0.35 * step(0.40, 0.80, noise(d * 2.0, t * 5, 12)) * step(-0.08, -0.14, above) * step(0.80, 0.60, t)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.84, 0.93, 1.0], [0.94, 1.0, 1.02, 1.02, 1.0, 0.98, 0.99, 1.0])[..., None]
    # the keel: a row of small pointed scales along the middle of the belly
    colour *= (1 - 0.07 * (t > 0.972) * (xs % 6 < 2) * (d > 0.75) * (d < 2.6))[..., None]

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.18 * (t < 0.02) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.12 * (t > 0.980) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((y * 28) % 1 < 0.42) | (noise(y * 34, d * 7, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak))
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(y * 28), 0, 24)) & mask

    # shadow under the edge of the gill cover, and the dusky corner above it
    behind = step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.28 * behind * (k > 1.8) * (k < 6.2))[..., None]

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (112, 134, 134)
PREOPERCLE = [(0.440, 0.790), (0.468, 0.700), (0.476, 0.610), (0.462, 0.530), (0.415, 0.465), (0.340, 0.440)]  # its edge, from the temple down and forward
MAXILLA = [(0.060, 0.626), (0.130, 0.588), (0.190, 0.548), (0.232, 0.505)]  # lower edge of the bone of the upper jaw


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Dark blue crown and snout, bright plates below with a sheen of brass. Mottling comes in clusters of
    2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = noise(bd * 14, by * 14, 2)
    above = y - edge(d) + 0.018 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.03, 0.09], [(46, 88, 110), (30, 66, 94), (21, 50, 78)])
    plate = ramp(-above, [0.0, 0.05, 0.16, 0.28, 0.40], [(196, 224, 238), (194, 225, 252), (200, 230, 255), (214, 237, 255), (236, 247, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    low, high = PREOPERCLE[-1][1], PREOPERCLE[0][1]
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 0.20) & (y > low - 0.02)
    # brass on the cheek and in the upper half of the gill cover
    brass = np.round(step(0.30, 0.80, noise(bd * 7, by * 7, 4)) * 3) / 3
    head = mix(head, (250, 232, 168), (0.55 * behind * step(0.50, 0.64, y) + 0.45 * cheek) * brass)
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.12 * cheek * step(0.05, 0.008, line) - 0.08 * behind * step(0.05, 0.01, line))[..., None]
    crease = (y < high - 0.02) & silver
    head = mix(head, (118, 138, 152), 0.62 * (line < 0.0075) * crease)
    head = mix(head, (255, 253, 240), 0.55 * (line > 0.0075) * (line < 0.019) * behind * crease)
    # fine grooves fan out over the lower gill cover: the mark of a herring's head
    fan = np.degrees(np.arctan2(d - 0.47, y - 0.80))
    groove = behind & (y < 0.60) & (y > 0.40) & (np.abs((fan / 13) % 1 - 0.5) < 0.16)
    head *= (1 - 0.09 * groove)[..., None]
    # rays of the gill membrane under the throat
    head *= (1 - 0.08 * (t > 0.86) * (t < 0.98) * (d > 0.30) * ((t * 26) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (252, 252, 246), 0.55 * step(GILL_RING - 0.16, GILL_RING - 0.10, ring) * (k > 2.8) * (k < 6.4) * silver)
    head = mix(head, (76, 92, 112), 0.62 * (ring > GILL_RING - 0.06) * (k > 2.4) * step(6.4, 5.4, k))

    # The snout is dark to its tip; below it the pale bone of the upper jaw reaches back under the eye.
    snout_dark = step(0.22, 0.13, d) * step(-0.085, -0.045, above + 0.25 * np.minimum(d - 0.1, 0))
    head = mix(head, (30, 60, 86), 0.88 * snout_dark)
    jaw_line, _ = paintkit.polyline_distance(d, y, MAXILLA)
    head = mix(head, (110, 128, 142), 0.60 * (jaw_line < 0.0075) * (d > MOUTH_CORNER - 0.01))
    head = mix(head, (70, 80, 96), 0.75 * (d < MOUTH_CORNER) * (y < mouth(d) + 0.010) * (k < WIDEST + 0.1))
    head = mix(head, (16, 32, 52), 0.80 * (np.hypot((d - 0.115) / 1.3, y - 0.708) < 0.011))  # nostril
    # the eye sits in a shallow dusky ring
    head = mix(head, (74, 92, 106), 0.60 * (socket < 1.06))
    head *= (1 - 0.13 * (socket >= 1.06) * step(1.40, 1.06, socket) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: dusky at its tip and along the lip, silver below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(150, 170, 184), (206, 222, 234), (222, 236, 246), (240, 247, 251), (250, 252, 252)])
    colour = mix(colour, (50, 76, 98), 0.90 * step(0.075, 0.035, d + 0.016 * (k - 1)))
    colour *= (1 + 0.05 * (noise(d * 24, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (96, 112, 128), 0.55 * (k < 1.16) * (d > 0.06))


def paint_eye(attrs):
    """A large eye: silver iris with a breath of gold, a round black pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.2, 0.4, 0.9], [(236, 244, 246), (234, 240, 232), (226, 222, 188), (136, 146, 140)])
    colour = mix(colour, (255, 232, 160), 0.8 * (radius < 0.66))
    colour = np.where((radius < 0.56)[..., None], (8, 12, 22), colour)
    colour = np.where((radius > 0.93)[..., None], (92, 106, 116), colour)
    colour = np.where((np.maximum(np.abs(a + 0.020), np.abs(b - 0.020)) < 0.0095)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, 0.0050, strength, branch=0.6)
    if leading is not None:
        colour = mix(colour, leading, 0.75 * (m.position < 0.07))
    keep = m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))
    return colour, keep | (m.ray < 0.0050)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(92, 124, 130), (124, 152, 150), (106, 130, 132)]), (70, 98, 106), 0.55, leading=(58, 84, 94))


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(228, 238, 246), (212, 226, 234), (204, 218, 226)]), (164, 180, 190), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(160, 178, 194), (150, 169, 186), (142, 160, 176)]), (122, 140, 156), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(210, 226, 238), (204, 221, 234), (188, 207, 220)]), (158, 178, 194), 0.6, leading=(104, 128, 146), seed=10)


def paint_caudal(m):
    """Dusky grey-green, darker along the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE, (132, 156, 150), (116, 140, 134), (84, 108, 110)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (76, 100, 104), 0.0050, 0.5, branch=0.45)
    colour = mix(colour, (70, 94, 100), 0.70 * step(0.88, 0.94, outer))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < 0.0050)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (62, 74, 90)), ("gills", (88, 100, 116)), ("cap", (88, 108, 110)), ("crease", (22, 50, 76)), ("throat", (160, 188, 214))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body and leans the dorsal fin back."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: a herring never quite stops, so a light beat keeps running through the tail while the
    # pectoral fins scull in turn.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.6, 105), ("caudal_fin", 5.5, 160)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three small quick beats a second. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.32, 10)
    animkit.yaw_wave(swim, [("body", -1.1, 0), ("rear", 3.6, 60), ("tail", 7.5, 115), ("caudal_fin", 11.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.03, 0.01)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.13, 0.05)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.43 + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.05, 0.02)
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
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
