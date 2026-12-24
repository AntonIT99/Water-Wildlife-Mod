"""Common pandora (Pagellus erythrinus): model, texture and animations.

    python tools/species/common_pandora.py            writes the three asset files
    python tools/species/common_pandora.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
from the side: the scales end at 82 % of the total length, the tail is forked to 90 %, the body is
27.5 % of the total length deep, deepest a little behind the first dorsal spine. The profile runs
almost straight from the pointed snout to the nape, and the belly is nearly level.

The colours are those of the day; the red bars of the night are left out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_pandora"
WIDTH, HEIGHT = 512, 256
DENSITY = 104       # texels per unit: a texel is about 0.6 millimetres of fish, a scale four texels long
EYE_DENSITY = 140
LENGTH = 4.0
THIN = 0.0052       # half the thickness of a soft ray, a good half texel
THICK = 0.0095      # and of a spine


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.535, 0.452, 0.050),
    (0.05, 0.592, 0.412, 0.086),
    (0.13, 0.680, 0.378, 0.124),
    (0.27, 0.820, 0.328, 0.170),
    (0.44, 0.968, 0.290, 0.208),
    (0.58, 1.066, 0.268, 0.230),
    (0.72, 1.146, 0.248, 0.248),
    (0.95, 1.242, 0.222, 0.270),
    (1.20, 1.295, 0.205, 0.282),
    (1.45, 1.292, 0.200, 0.282),
    (1.70, 1.262, 0.200, 0.274),
    (1.95, 1.204, 0.203, 0.257),
    (2.12, 1.146, 0.211, 0.238),
    (2.40, 1.015, 0.250, 0.198),
    (2.60, 0.902, 0.306, 0.164),
    (2.80, 0.782, 0.366, 0.127),
    (2.98, 0.700, 0.402, 0.097),
    (3.14, 0.676, 0.412, 0.075),
    (3.28, 0.690, 0.402, 0.044),
])
MOUTH_CORNER = 0.27
JOINTS = (2.12, 2.98, 3.28)       # body | rear | tail | caudal fin
AXIS = 0.545                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.35, 0.030), (0.69, 0.120), (0.92, 0.270), (1.00, 0.46), (0.90, 0.70), (0.58, 0.93)]
REAR_SHAPE = [(0.38, 0.04), (0.72, 0.14), (0.93, 0.29), (1.00, 0.47), (0.89, 0.69), (0.55, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.016, 0.026, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth that slopes down towards its corner."""
    return 0.488 - d * (0.488 - 0.402) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.08], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.065), (0.97, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.74, 0.74, 0.735, 0.725, 0.715, 0.67, 0.58, 0.49], [(0.38, 0.025), (0.72, 0.09), (0.95, 0.225), (1.0, 0.70), (0.86, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.47, 0.47, 0.47, 0.47, 0.47, 0.45, 0.41, 0.37], [(0.40, 0.02), (0.75, 0.075), (0.96, 0.2), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.47 - MOUTH_CORNER) / (0.72 - MOUTH_CORNER)
    gill = section([0.94, 0.94, 0.935, 0.925, 0.965, 0.955, 0.82, 0.64], [(0.36, 0.03), (0.70, 0.115), (0.92, 0.27), (1.0, 0.47), (0.90, 0.69), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.09, 0.11, 0.14, 0.17, 0.17, 0.14, 0.11, 0.09)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.05, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.576, z(0.022)), (0.042, 0.570, z(0.026)), (0.070, 0.557, z(0.036)), (0.085, mouth(0.05) + 0.046, z(0.051))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.13, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.24, 1.24, 1.24, 1.25, 1.26, 1.27, 1.24, 1.18], BODY_SHAPE),
        section(1.68, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.55, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.14, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.462, y=0.712, radius=0.130)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (461, 2), "jaw": (462, 56), "mouth": (497, 56), "gills": (504, 56),
          "pectoral": (366, 150), "pelvic": (366, 205), "dorsal_1": (2, 170), "dorsal_2": (160, 160), "anal": (280, 175)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 10           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.17, 0.27, 0.335, 0.345, 0.34, 0.33, 0.318, 0.305, 0.292, 0.28, 0.268, 0.26]
    soft = [0.262, 0.265, 0.268, 0.268, 0.264, 0.256, 0.244, 0.228, 0.205, 0.17]
    bases = np.concatenate([np.linspace(1.04, 2.05, SPINES), np.linspace(2.12, 2.70, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 21], [18, 32, 40, 48, 62]))


def anal_rays():
    lengths = [0.10, 0.165, 0.205, 0.225, 0.232, 0.232, 0.228, 0.22, 0.208, 0.19, 0.16]
    bases = np.concatenate([[2.17, 2.225, 2.28], np.linspace(2.335, 2.78, 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [38, 48, 66]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [3.590, 3.605, 3.690, 3.830, 3.940, LENGTH + 0.015, 3.985])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.065, 0.195, 0.385, 0.530, 0.600, 0.632])
    caudal = [((3.27 + 0.025 * (1 - abs(t)), AXIS + 0.140 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach four times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.17, 0.26, 0.41, 0.62, 0.86, 1.01, 1.03])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-23, -9, -1, 1]))
        base = np.array([0.014 * t, 0.055 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.43, 0.125), (0.54, 0.09), (0.52, 0.02), (0.46, -0.045), (0.385, -0.095), (0.30, -0.125)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.045, -0.045, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 5, 8, SPINES]),
        "dorsal_2": Fin(second, [0, 4, 8, len(second) - 1]),
        "anal": Fin(anal, [0, 2, 6, 10]),
        "caudal": Fin(caudal, [0, 1, 3, 6, 9, 12, 15, 17, 18], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.045),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.045),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.232, 0.425, z(1.085)])
PECTORAL_ALONG = unit([0.28, -0.07, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.095, 0.240, z(1.22)])
PELVIC_ALONG = unit([0.24, -0.30, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.72, 0))
    body = model.bone("body", "root", (0, 0.72, z(1.42)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.375, z(0.29)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.04)), z(1.04)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(2.17)), z(2.17)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.70, z(0.17)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):  # back and belly of the slender tail do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.022):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.010, 0.96, tongue=0.002), jaw_ring(0.06), jaw_ring(0.135), jaw_ring(0.295, 1.015) - (0, 0.008, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(np.mean([p[2] for p in points]) + LENGTH / 2) - 0.010, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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

    foot, rim, dome = circle(SOCKET, -0.006), circle(EYE_RIM, 0.011), circle(0.66, 0.030)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.25, 0.02)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLUE = (52, 164, 250)       # the dots on the scales
BLOOD = (178, 34, 46)       # edge of the gill opening, foot of the last dorsal rays
SILVER = (244, 244, 250)    # scales that catch the light
GIRTH = [0.00, 0.08, 0.20, 0.34, 0.48, 0.64, 0.80, 1.00]
FLANK = [(142, 80, 91), (160, 96, 108), (189, 128, 141), (220, 164, 177), (238, 194, 205), (244, 214, 223), (248, 232, 238), (251, 245, 247)]
HEAD_GIRTH = [0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00]
HEAD = [(138, 80, 92), (155, 95, 108), (188, 135, 150), (226, 184, 198), (240, 210, 220), (246, 228, 235), (250, 242, 245)]
LATERAL_LINE = ([0.88, 1.00, 1.20, 1.45, 1.70, 1.95, 2.20, 2.50, 2.80, 3.00, 3.28],
                [0.840, 0.888, 0.930, 0.942, 0.925, 0.886, 0.825, 0.732, 0.630, 0.578, 0.548])
ROWS_ABOVE = 6      # rows of scales between the lateral line and the back
ROW = 0.050         # height of those below it at the shoulder
SCALE_LENGTH = 4 / DENSITY


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, nearly level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.3, 2.1, 3.0], [1.0, 0.90, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.60 * step(0.05, 0.65, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: rose-red back, pink flank with a silver sheen, silvery white belly.
    colour = ramp(t + 0.035 * (noise(d * 4, t * 5, 8) - 0.5), GIRTH, FLANK)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.88, t) * step(3.26, 3.12, d) * (t > 0.03)
    # The sheen: cool silver patches over the middle of the flank, whole groups of scales at a time.
    patch = noise(column * 0.16, number * 0.45, 9)
    sheen = step(0.24, 0.40, t) * step(0.86, 0.62, t) * step(3.2, 2.7, d)
    colour = mix(colour, (240, 236, 250), 0.48 * sheen * step(0.35, 0.72, patch))
    colour = mix(colour, (228, 158, 176), 0.24 * sheen * step(0.42, 0.18, patch))
    # Scales: a bright middle and a rosy hind edge.
    colour *= (1 + scaled * (0.035 * step(0.8, 0.2, np.hypot((cx - 0.45) * 1.6, across)) + 0.040 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.30, 0.12, np.abs(cx - 0.90 + 0.30 * across ** 2)), 0.55 * step(0.72, 0.98, across))
    colour = mix(colour, (150, 74, 92), scaled * np.interp(t, [0.0, 0.35, 0.62, 0.90], [0.20, 0.17, 0.12, 0.04]) * edge)
    glint = (chance > 0.66) * (across < 0.6) * (cx < 0.75)
    colour = mix(colour, SILVER, scaled * np.interp(t, [0.05, 0.20, 0.40, 0.90], [0.05, 0.13, 0.40, 0.40]) * glint)
    # lateral line: a row of pale dashes with a hint of shadow below
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0080) & (d > 0.97) & (d < 3.30)
    colour = mix(colour, (250, 226, 224), 0.62 * line * (cx < 0.72))
    colour = mix(colour, (142, 62, 76), 0.30 * (height < -0.0080) * (height > -0.0180) * (d > 0.97) * (d < 3.1))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.86, 0.94, 1.0, 1.03, 1.03, 1.0, 0.96, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    # the stalk of the tail is rosier, turning into the fin
    colour = mix(colour, (220, 142, 152), 0.55 * step(2.95, 3.35, d) * step(1.0, 0.75, t))
    colour = dots(colour, mask & (ring > GILL_RING), d, t, row, column, number, xs, ys)
    # a dark line where the dorsal fin stands, and the red spot at the foot of its last rays
    colour *= (1 - 0.14 * (t < 0.018) * (d > 1.04) * (d < 2.72))[..., None]
    colour = mix(colour, BLOOD, 0.80 * step(1.15, 0.70, np.hypot((d - 2.685) / 0.085, t / 0.105)))
    # shadow behind the gill cover, the red axil of the pectoral fin in bare pale skin
    colour *= (1 - 0.22 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    colour = mix(colour, (242, 214, 216), 0.60 * step(1.10, 0.75, np.hypot((d - 1.10) / 0.080, (y - 0.415) / 0.090)))
    colour = mix(colour, (184, 58, 62), 0.75 * step(1.20, 0.75, np.hypot((d - 1.115) / 0.055, (y - 0.480 - 0.2 * (d - 1.115)) / 0.024)))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 1.0, GILL_RING - 0.1, ring) * step(0.34, 0.26, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def dots(colour, where, d, t, row, column, number, xs, ys):
    """The blue dots, one to a scale at most, in short strings along the rows of scales: most around the lateral
    line, on the stalk also low on the flank. Two texels wide with a faint glow, so that from afar they
    melt into a blue sheen instead of flickering."""
    where = where & (t > 0.10) & (t < 0.86) & (d > 1.02) & (d < 3.12)
    cells = np.unique(np.stack([number[where], column[where]], axis=1), axis=0)
    for n, c in cells:
        # which rows carry dots, and where along them a string begins and ends
        share = {-3: 0.22, -2: 0.40, -1: 0.12, 1: 0.62, 2: 0.10, 3: 0.52, 4: 0.12, 5: 0.52, 7: 0.42, 9: 0.40, 10: 0.10, 11: 0.36}.get(int(n), 0.0)
        at = c * SCALE_LENGTH
        if n >= 7:
            share *= np.interp(at, [1.3, 2.0, 2.5], [0.25, 0.9, 1.5])
        if float(noise(np.array(c * 0.19 + 0.37 * n), np.array(n * 5.3), 17)) > 0.24 + 0.56 * share or paintkit.cell_random(c, n + 70, 18) > 0.86 or share == 0:
            continue
        here = where & (number == n) & (column == c)
        if here.sum() < 7:
            continue
        px, py = int(xs[here].mean()), int(np.round(ys[here].mean() - 0.5))
        strong = 0.92 if paintkit.cell_random(c, n, 19) > 0.4 else 0.62
        wide, tall = 2, 2 if paintkit.cell_random(c, n, 20) > 0.45 and n < 7 else 1
        glow = np.s_[py - 1:py + tall + 1, px - 1:px + wide + 1]
        colour[glow] = mix(colour[glow], BLUE, np.full(colour[glow].shape[:2], 0.14 * strong))
        area = np.s_[py:py + tall, px:px + wide]
        colour[area] = mix(colour[area], BLUE, np.full(colour[area].shape[:2], strong))
    return colour


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Rose-red forehead, violet pink snout, silvery cheek; its shapes are the bones under the skin."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 13, block(t) * 13, 2)
    head = mix(ramp(t, HEAD_GIRTH, HEAD), ramp(t, GIRTH, FLANK), step(0.62, 0.95, d))    # no seam at the nape
    head = mix(head, (186, 112, 136), 0.50 * step(0.46, 0.10, d) * step(0.80, 0.40, t))     # the darker, bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.95, 1.03, 1.0, 0.99, 0.95, 1.0])[..., None]
    head *= (1 + 0.06 * (fleck - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (176, 116, 132), 0.30 * step(1.75, 1.30, away))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.688, 0.86), (0.715, 0.70), (0.712, 0.53), (0.678, 0.405), (0.585, 0.318), (0.46, 0.305)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.300, 0.318, 0.405, 0.53, 0.70, 0.86], [0.47, 0.585, 0.678, 0.712, 0.715, 0.688])) & (y < 0.86)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.30) & (y < 0.70) & (y > 0.29)
    head = mix(head, (240, 232, 242), 0.45 * cheek * sides * step(0.20, 0.06, np.hypot(d - 0.56, (y - 0.46) * 1.1)))
    head *= (1 - 0.10 * cheek * sides * step(0.050, 0.008, cheek_line))[..., None]
    head = mix(head, (248, 244, 249), 0.50 * behind * sides * step(0.010, 0.025, cheek_line) * step(0.10, 0.04, cheek_line) * step(0.86, 0.66, y))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 8, block(y) * 9, 4)) * 3) / 3
    head = mix(head, (224, 220, 240), 0.45 * behind * sheen * step(0.86, 0.66, y))
    head = mix(head, (170, 98, 116), 0.50 * sides * (cheek_line < 0.0075) * step(0.86, 0.72, y))
    # scales on the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 4.0 + 0.5 * (scale_row % 2)
    rim = (scale_along - np.floor(scale_along) > 0.70) & (np.abs(ys / 4.0 - scale_row - 0.5) < 0.4)
    head = mix(head, (166, 92, 110), 0.13 * rim * step(0.72, 0.78, d) * step(0.92, 0.82, t))
    # a few blue dots on the gill cover, as on the flank behind it
    for at in ((0.795, 0.655), (0.835, 0.650), (0.875, 0.655), (0.80, 0.50), (0.84, 0.495)):
        head = mix(head, BLUE, 0.60 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.0092))
    # the blood red edge of the gill opening: widest above the pectoral fin, running out at both ends
    width = np.interp(y, [0.36, 0.46, 0.60, 0.74, 0.84, 0.88], [0.0, 0.07, 0.14, 0.16, 0.10, 0.0])
    head = mix(head, (240, 214, 220), 0.45 * (ring > GILL_RING - width - 0.13) * (y > 0.36) * (y < 0.86))
    head = mix(head, BLOOD, 0.88 * (ring > GILL_RING - width))
    head = mix(head, (236, 196, 204), 0.55 * (ring > GILL_RING - 0.08) * (k > 5.4) * (k < 6.7))

    # Lips around the small, low mouth, a fold behind them that runs down with the upper jaw bone, two nostrils.
    cleft = mouth(d)
    height = np.interp(d, [0.05, 0.13, 0.22, 0.29], [0.048, 0.046, 0.038, 0.018])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.013) & (d < 0.29)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (y < cleft + height + 0.011))
    head = mix(head, (226, 164, 176), 0.85 * lip)
    head = mix(head, (244, 214, 220), 0.55 * lip * (y < cleft + 0.55 * height))
    head = mix(head, (142, 72, 92), 0.50 * fold)
    head = mix(head, (112, 50, 64), 0.80 * step(0.30, 0.265, d) * (y > cleft - 0.020) * (y < cleft + 0.0085))
    for at in ((0.232, 0.700), (0.270, 0.730)):
        head = mix(head, (84, 40, 56), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0120))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(248, 226, 230), (244, 218, 224), (238, 216, 224), (243, 230, 235), (247, 240, 243)])
    colour = mix(colour, (176, 116, 132), 0.42 * (np.abs(k - 1.72) < 0.14) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (132, 66, 80), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Silvery yellow iris, golden above, a bright ring around the large pupil, one highlight; around it
    the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.85], [(244, 236, 216), (244, 232, 196), (236, 208, 128), (204, 160, 66)])
    colour = mix(colour, (160, 122, 74), 0.30 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.56) & (radius < 0.67))[..., None], (250, 236, 178), colour)
    colour = np.where((radius <= 0.56)[..., None], (13, 13, 20), colour)
    colour = np.where((radius > 0.96)[..., None], (142, 92, 100), colour)
    rim = ramp(up, [-1.3, -0.4, 0.5, 1.3], [(238, 214, 222), (226, 190, 202), (200, 142, 156), (174, 104, 116)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.032), np.abs(b - 0.032)) < 0.0112)[..., None], (252, 252, 250), colour)


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the soft rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 5 / DENSITY)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: pink skin with
    blue streaks between pale spines, plainly pink behind, with a red margin all along."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(222, 158, 172), (228, 172, 188), (230, 160, 174)])
    soft = m.cell + m.across >= SPINES - 0.5
    streak = (np.abs(m.across - 0.45) < 0.27) * step(0.08, 0.25, m.along) * step(SPINES + 1, SPINES - 5, m.cell)
    colour = mix(colour, (96, 172, 240), 0.62 * streak * ~soft)
    colour *= (1 + 0.07 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.12 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (196, 110, 128), 0.45, first=SPINES - 1), colour)
    spine = (m.ray < THICK) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(238, 200, 206), (244, 212, 216), (214, 96, 104)]), colour)
    colour = mix(colour, (208, 62, 74), 0.62 * soft * step(0.84, 0.92, m.along))
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 8, SPINES - 1], [0.38, 0.32, 0.24, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (206, 72, 84), 0.45 * ~soft * ~spine * step(0.12, 0.05, limit - m.along))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, THICK)) & (m.along <= 1.04))


def paint_anal(m):
    """Pale pink with whitish rays and a blue edge."""
    colour = ramp(m.along, [0.0, 0.45, 0.75, 1.0], [(236, 200, 208), (234, 206, 218), (204, 204, 234), (124, 176, 244)])
    colour *= (1 + 0.07 * (noise(m.position * 34, m.along * 5, 11) - 0.5) - 0.08 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (250, 236, 240), 0.55, first=3)
    colour = np.where(((m.ray < THICK) & (m.cell + m.across < 2.5))[..., None], (250, 238, 240), colour)
    limit = 1 - np.where(m.cell < 3, 0.18, 0.05) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m):
    """Whitish pink at the foot, blue towards the edge, with a white spine in front."""
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [(226, 190, 198), (200, 184, 204), (146, 170, 216), (104, 152, 218)])
    colour *= (1 + 0.06 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (206, 208, 228), 0.50, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.40))[..., None], (222, 214, 228), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_caudal(m, rays):
    """Pink, redder towards the hind margin and the upper edge; the lower lobe is paler. The first ray is the lowest."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(236, 176, 184), (238, 170, 180), (234, 150, 162), (228, 124, 138)])
    colour = mix(colour, (232, 176, 196), 0.45 * step(0.42, 0.12, m.position) * step(0.15, 0.4, m.along))
    colour *= (1 + 0.06 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5) & (m.gap > 5 / DENSITY))
    colour = mix(colour, (204, 104, 120), 0.32 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, (200, 46, 58), 0.66 * step(0.070, 0.028, left) * step(0.05, 0.2, m.position))
    colour = mix(colour, (204, 62, 74), 0.55 * step(0.93, 0.98, m.position) * step(0.1, 0.5, m.along))
    colour, _ = paintkit.bleed(colour, m.inside, 3)      # the outermost rays lie half outside the fan: they take the colour beside them
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pectoral(m):
    """Clear pink, redder along the upper edge and at the root."""
    colour = ramp(m.along, [0.0, 0.10, 0.45, 1.0], [(224, 134, 138), (240, 180, 182), (246, 204, 206), (248, 214, 218)])
    colour *= (1 + 0.05 * (noise(m.position * 26, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (226, 160, 166), 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.0125) & (m.cell + m.across < 0.45))[..., None], (232, 154, 160), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (92, 48, 58)), ("gills", (168, 92, 102))):     # the inside of the mouth is dark in this species
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_2"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rows_shown, columns_shown = np.nonzero(mask)
        box = np.s_[rows_shown.min():rows_shown.max() + 1, columns_shown.min():columns_shown.max() + 1]     # the rest of the texture costs time only
        mask, attrs = mask[box], attrs[box]
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 1.04
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 15 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. The deep front stays stiff and the drive comes from the
    # rear; the pectoral fins row along with every beat.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 11.0, 105), ("caudal_fin", 15.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 8 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.12, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.27, 0.14)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.435 + 0.21 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
