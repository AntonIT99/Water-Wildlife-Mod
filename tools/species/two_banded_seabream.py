"""Common two-banded seabream (Diplodus vulgaris): model, texture and animations.

    python tools/species/two_banded_seabream.py            writes the three asset files
    python tools/species/two_banded_seabream.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the scales end at 78 % of the total length, the tail is forked to 86 %, and
the body is 37 % of the total length deep.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "two_banded_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 112       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 3.52


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.628, 0.582, 0.058),
    (0.045, 0.700, 0.540, 0.094),
    (0.11, 0.790, 0.508, 0.126),
    (0.21, 0.915, 0.474, 0.158),
    (0.40, 1.140, 0.420, 0.204),
    (0.62, 1.340, 0.340, 0.238),
    (0.66, 1.368, 0.325, 0.242),
    (0.80, 1.436, 0.275, 0.254),
    (0.95, 1.477, 0.230, 0.259),
    (1.15, 1.492, 0.203, 0.258),
    (1.35, 1.486, 0.200, 0.252),
    (1.50, 1.466, 0.206, 0.243),
    (1.70, 1.425, 0.228, 0.224),
    (1.86, 1.372, 0.262, 0.204),
    (2.00, 1.310, 0.310, 0.182),
    (2.18, 1.212, 0.388, 0.148),
    (2.35, 1.090, 0.486, 0.113),
    (2.50, 0.982, 0.570, 0.084),
    (2.64, 0.920, 0.603, 0.058),
    (2.78, 0.914, 0.606, 0.034),
])
MOUTH_CORNER = 0.21
JOINTS = (1.86, 2.50, 2.78)       # body | rear | tail | caudal fin
AXIS = 0.76                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.36, 0.032), (0.70, 0.125), (0.92, 0.275), (1.00, 0.46), (0.88, 0.69), (0.55, 0.93)]
REAR_SHAPE = [(0.38, 0.04), (0.72, 0.14), (0.93, 0.29), (1.00, 0.47), (0.89, 0.69), (0.55, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.016, 0.028, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, sloping down only a little."""
    return 0.602 - d * (0.602 - 0.549) / MOUTH_CORNER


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
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.07], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.065), (0.97, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.65, 0.65, 0.64, 0.62, 0.62, 0.60, 0.52, 0.44], [(0.38, 0.025), (0.72, 0.09), (0.95, 0.225), (1.0, 0.70), (0.86, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.40, 0.40, 0.40, 0.40, 0.40, 0.38, 0.35, 0.32], [(0.40, 0.02), (0.75, 0.075), (0.96, 0.2), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.40 - MOUTH_CORNER) / (0.62 - MOUTH_CORNER)
    gill = section([0.86, 0.86, 0.855, 0.855, 0.868, 0.872, 0.735, 0.56], [(0.36, 0.03), (0.70, 0.115), (0.92, 0.27), (1.0, 0.47), (0.90, 0.69), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.10, 0.12, 0.15, 0.18, 0.18, 0.15, 0.12, 0.10)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.045, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.660, z(0.018)), (0.044, 0.656, z(0.021)), (0.074, 0.648, z(0.030)), (0.092, mouth(0.045) + 0.050, z(0.046))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.11, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.15, 1.15, 1.15, 1.15, 1.16, 1.17, 1.13, 1.06], BODY_SHAPE),
        section(1.50, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.18, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.64, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.392, y=0.765, radius=0.120)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (340, 2), "eye": (446, 2), "jaw": (446, 62), "mouth": (480, 64), "gills": (492, 64),
          "pectoral": (350, 152), "pelvic": (350, 202), "dorsal_1": (2, 184), "dorsal_2": (138, 170), "anal": (247, 178)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 15           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.16, 0.245, 0.31, 0.335, 0.335, 0.325, 0.31, 0.295, 0.28, 0.268, 0.256, 0.246]
    soft = [0.243, 0.243, 0.242, 0.24, 0.238, 0.235, 0.232, 0.228, 0.223, 0.217, 0.209, 0.198, 0.184, 0.166, 0.145]
    bases = np.concatenate([np.linspace(0.94, 1.80, SPINES), np.linspace(1.86, 2.50, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 26], [14, 36, 45, 50, 68]))


def anal_rays():
    lengths = [0.085, 0.15, 0.19, 0.215, 0.222, 0.224, 0.222, 0.219, 0.215, 0.21, 0.204, 0.197, 0.189, 0.18, 0.168, 0.153, 0.135]
    bases = np.concatenate([[1.88, 1.925, 1.97], np.linspace(2.015, 2.51, 14)])
    return lean(bases, lengths, np.interp(np.arange(17), [0, 3, 16], [38, 48, 70]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [3.07, 3.095, 3.20, 3.365, 3.49, LENGTH + 0.02, 3.50])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.055, 0.155, 0.305, 0.425, 0.482, 0.512])
    caudal = [((2.77 + 0.03 * (1 - abs(t)), AXIS + 0.150 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach three times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.17, 0.30, 0.48, 0.645, 0.80, 0.91, 0.86])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -9, 2]))
        base = np.array([0.015 * t, 0.056 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.37, 0.150), (0.46, 0.115), (0.465, 0.04), (0.43, -0.03), (0.37, -0.085), (0.29, -0.12)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.045, -0.045, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 9, SPINES]),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 9, 16]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.218, 0.565, z(0.925)])
PECTORAL_ALONG = unit([0.31, -0.09, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.085, 0.232, z(1.10)])
PELVIC_ALONG = unit([0.30, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.80, 0))
    body = model.bone("body", "root", (0, 0.80, z(1.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.515, z(0.235)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.94)), z(0.94)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.88)), z(1.88)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.85, z(0.15)), island="mouth")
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
    chin = Loft([jaw_ring(0.010, 0.96, tongue=0.002), jaw_ring(0.055), jaw_ring(0.12), jaw_ring(0.232, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.56, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLACK = (26, 26, 32)
GOLD = (180, 154, 62)
BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.00],
                 [(112, 114, 90), (138, 142, 118), (174, 179, 160), (202, 206, 192), (218, 220, 206), (226, 227, 215), (236, 236, 227), (245, 244, 238)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(76, 84, 100), (98, 108, 128), (138, 148, 170), (168, 176, 194), (190, 196, 208), (214, 217, 222), (240, 240, 238)])
LATERAL_LINE = ([0.80, 0.95, 1.15, 1.45, 1.70, 1.86, 2.00, 2.18, 2.35, 2.50, 2.78],
                [0.955, 1.000, 1.045, 1.075, 1.060, 1.028, 0.985, 0.915, 0.840, 0.785, 0.762])
ROWS_ABOVE = 6      # golden lines between the lateral line and the back
ROW = 0.096         # distance of the lines below it at the shoulder; together about 15
SCALE_LENGTH = 0.062

# The first band: its front and rear edge by height, down to where only a strip along the gill cover is left.
BAND_FRONT = ([0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.15, 1.35], [0.742, 0.788, 0.806, 0.800, 0.775, 0.735, 0.700, 0.665, 0.620])
BAND_REAR = ([0.86, 0.93, 1.00, 1.20, 1.50], [0.868, 0.900, 0.945, 0.955, 0.925])
# The second, by girth: broad where it runs out along the bases of the fins, narrower in the middle.
SADDLE_FRONT = ([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0], [2.06, 2.15, 2.215, 2.235, 2.225, 2.19, 2.13])
SADDLE_REAR = ([0.0, 0.2, 0.5, 0.8, 1.0], [2.515, 2.50, 2.475, 2.485, 2.515])


def ragged(d, y, seed):
    """Irregular edges, as wide as a scale or two."""
    return 0.030 * (noise(d * 9, y * 17, seed) - 0.5) + 0.022 * (paintkit.cell_random(np.floor(d * 40), np.floor(y * 24), seed) - 0.5)


def bands(d, y, t, ring):
    """Strength 0..1 of the two black bands."""
    wobble = ragged(d, y, 21)
    front, rear = np.interp(y, *BAND_FRONT), np.interp(y, *BAND_REAR)
    broad = step(-0.010, 0.012, d - front + wobble) * step(-0.010, 0.014, rear - d + wobble) * step(0.875, 0.92, y + wobble)
    strip = step(-0.008, 0.012, d - front + 0.5 * wobble) * (ring <= GILL_RING + 0.02) * step(0.44, 0.50, y) * step(0.99, 0.94, y)
    saddle = step(-0.012, 0.014, d - np.interp(t, *SADDLE_FRONT) + ragged(d, y, 22)) * step(-0.006, 0.012, np.interp(t, *SADDLE_REAR) - d + 0.7 * ragged(d, y, 23))
    # scales show faintly in the black, or it would look like a hole
    grain = 0.93 + 0.07 * paintkit.cell_random(np.floor(d * 28), np.floor(y * 28), 24)
    return np.maximum(np.maximum(broad, strip), saddle) * grain


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it. The golden
    lines run between the rows: parallel to the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.2, 1.8, 2.5], [1.0, 0.92, 0.72])
    below = (t - line) * girth
    level = below + np.interp(d, *LATERAL_LINE, left=1, right=1) * -1 + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.05, 0.65, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    dark = bands(d, y, t, ring)

    # Trunk: back to belly, then the rows of scales with the golden lines between them.
    colour = ramp(t, *BACK_TO_BELLY)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 on the line
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.97, 0.80, t) * step(2.76, 2.60, d)
    colour *= (1 + scaled * (0.050 * step(0.75, 0.2, np.hypot((cx - 0.45) * 1.6, across)) - 0.05 * step(0.16, 0.04, np.abs(cx - 0.98 + 0.42 * across ** 2)) + 0.03 * (chance - 0.5)))[..., None]
    colour = mix(colour, (244, 246, 240), scaled * 0.16 * (chance > 0.78) * (across < 0.6) * step(0.1, 0.25, t))
    fade = np.interp(t, [0.0, 0.05, 0.60, 0.80, 0.93], [0.45, 0.72, 0.85, 0.55, 0.0]) * step(2.62, 2.44, d) * np.interp(d, [0.9, 1.1], [0.7, 1])
    colour = mix(colour, GOLD, 0.88 * fade * step(0.56, 0.82, across) * (0.88 + 0.12 * (cx < 0.7)))
    colour = mix(colour, (214, 190, 104), 0.05 * step(0.75, 0.45, t))    # the golden sheen over all of it
    # lateral line: a thin row of dashes, one to a scale
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0062) & (d > 0.93) & (d < 2.80)
    colour = mix(colour, (104, 108, 100), 0.62 * line * (cx < 0.66))
    colour = mix(colour, (238, 240, 232), 0.35 * (height > 0.0062) * (height < 0.0152) * (cx < 0.5) * (d > 0.93) * (d < 2.5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat: dark
    # along the ridge of the back, bright on the upper flank, a gentle turn before the pale belly.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.80, 0.90, 1.0, 1.05, 1.02, 0.98, 0.93, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: silvery, turning yellow towards the fin
    colour = mix(colour, (200, 192, 144), 0.95 * step(2.56, 2.86, d))
        # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > 0.94) * (d < 2.5) - 0.06 * (t > 0.985) * (d > 1.88) * (d < 2.52))[..., None]
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with its black spot
    colour *= (1 - 0.34 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    root = np.hypot((d - 0.935) / 0.075, (y - 0.560) / 0.095)
    colour = mix(colour, (226, 220, 196), 0.6 * step(1.05, 0.85, root))
    colour = mix(colour, BLACK, dark)
    spot = np.hypot((d - 0.950) / 0.050, (y - 0.636 - 0.25 * (d - 0.95)) / 0.030)
    colour = mix(colour, BLACK, 0.95 * step(1.12, 0.92, spot))
    head = paint_head(mask, y, d, k, ring, t, xs, ys, dark)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys, dark):
    """Bluish silver without lines; its shapes are the bones under the skin. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 15, block(t) * 13, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    head = mix(head, (92, 98, 116), 0.62 * step(0.34, 0.06, d) * step(0.62, 0.30, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.04, 1.0, 0.98, 0.94, 1.0])[..., None]
    head *= (1 + 0.10 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # golden brown above the eye and in front of the band
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    brow = step(0.60, 0.15, np.abs(d - EYE["d"] - 0.02) / 0.24) * step(EYE["y"] + 0.08, EYE["y"] + 0.15, y)
    head = mix(head, (156, 126, 66), 0.46 * brow * (0.7 + 0.5 * fleck) * step(0.02, 0.10, t))
    head = mix(head, (170, 146, 84), 0.40 * step(0.075, 0.02, np.interp(y, *BAND_FRONT) - d) * step(0.70, 0.90, y) * (fleck > 0.42))
    head = mix(head, (184, 166, 98), 0.32 * step(0.055, 0.02, np.abs(d - 0.575)) * step(0.12, 0.05, np.abs(y - 0.76)))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.665, 1.02), (0.672, 0.80), (0.668, 0.62), (0.640, 0.505), (0.56, 0.432), (0.44, 0.430)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.42, 0.432, 0.505, 0.62, 0.80, 1.02], [0.45, 0.56, 0.640, 0.668, 0.672, 0.665])) & (y < 1.02)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.24) & (y < 0.80) & (y > 0.42)
    head = mix(head, (178, 176, 190), 0.30 * cheek * sides)
    head *= (1 + cheek * sides * (0.09 * step(0.17, 0.02, np.hypot(d - 0.50, (y - 0.56) * 1.2)) - 0.13 * step(0.055, 0.008, cheek_line)))[..., None]
    head = mix(head, (222, 228, 236), 0.36 * behind * sides * step(0.012, 0.03, cheek_line) * step(0.09, 0.04, cheek_line))
    sheen = np.round(step(0.42, 0.78, noise(block(d) * 8, block(y) * 9, 4)) * 3) / 3
    head = mix(head, (190, 206, 226), 0.30 * behind * sheen)
    head = mix(head, (104, 110, 126), 0.62 * sides * (cheek_line < 0.0075) * step(1.02, 0.90, y))
    # scales on the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(0.52, 0.64, d) * step(0.90, 0.80, t) * (0.03 - 0.075 * rim))[..., None]
    # pale membrane along the lower edge of the gill cover, folds of the throat
    head = mix(head, (232, 230, 222), 0.55 * (ring > GILL_RING - 0.09) * (k > 5.0) * (k < 6.6))
    head *= (1 - 0.07 * step(0.84, 0.88, t) * step(0.36, 0.46, d) * ((t * 26) % 1 < 0.3))[..., None]
    head = mix(head, BLACK, dark)

    # Fleshy pale lips around a small mouth, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.045, 0.11, 0.17, 0.228], [0.050, 0.040, 0.028, 0.012])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.012) & (d < 0.228)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (y < cleft + height + 0.0105))
    head = mix(head, (190, 189, 197), 0.85 * lip)
    head = mix(head, (112, 116, 132), 0.45 * fold)
    head = mix(head, (84, 72, 78), 0.8 * step(0.236, 0.205, d) * (y > cleft - 0.020) * (y < cleft + 0.0085))
    for at in ((0.232, 0.838), (0.262, 0.858)):
        head = mix(head, (48, 50, 60), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0105))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(206, 204, 208), (204, 203, 207), (198, 201, 208), (226, 227, 228), (240, 240, 238)])
    colour = mix(colour, (122, 124, 136), 0.42 * (np.abs(k - 1.72) < 0.13) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (112, 98, 100), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Silvery iris with a golden-brown upper half, a bright ring around the large dark pupil, one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(196, 192, 176), (216, 213, 200), (206, 194, 152), (164, 136, 84)])
    colour = mix(colour, (128, 118, 96), 0.45 * step(0.70, 0.92, radius))
    colour = np.where(((radius > 0.47) & (radius < 0.58))[..., None], (244, 236, 204), colour)
    colour = np.where((radius <= 0.47)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (74, 74, 80), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(204, 207, 214), (176, 181, 194), (146, 146, 148), (112, 103, 84)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.026)) < 0.0095)[..., None], (250, 250, 246), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: translucent gold
    between pointed spines in front, dusky behind, black where the second band runs out into it."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(156, 152, 122), (156, 148, 106), (154, 134, 70)])
    behind = step(SPINES - 5, SPINES + 3, m.cell + m.across)
    colour = mix(colour, ramp(m.along, [0.0, 0.5, 1.0], [(134, 130, 112), (116, 112, 96), (78, 74, 66)]), behind)
    colour *= (1 + 0.10 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.24 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, (138, 130, 106), 0.0048, 0.55, first=SPINES), colour)
    colour = mix(colour, BLACK, 0.92 * step(SPINES + 5.0, SPINES + 11.0, m.cell + m.across + 4.0 * (1 - np.clip(m.along, 0, 1))))
    spine = (m.ray < 0.0088) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(214, 202, 146), (206, 188, 112), (188, 160, 66)]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 7, SPINES], [0.34, 0.24, 0.05])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.0048, 0.0088)) & (m.along <= 1.04))


def paint_anal(m):
    """Dark, with a brownish golden glow between the front rays; black at the rear, where the band runs out."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(112, 96, 70), (92, 76, 58), (54, 48, 46)])
    colour *= (1 + 0.12 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (132, 110, 78), 0.0048, 0.5, first=3)
    colour = mix(colour, BLACK, 0.90 * step(7.0, 13.5, m.cell + m.across + 4.0 * (1 - np.clip(m.along, 0, 1))))
    front = (m.ray < 0.0085) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (168, 152, 116), colour)
    limit = 1 - np.where(m.cell < 3, 0.18, 0.04) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint_pelvic(m):
    """Dark reddish brown, blackish towards the edge, with a pale spine in front."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(138, 112, 90), (108, 76, 58), (78, 54, 45), (46, 37, 36)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (56, 42, 38), 0.0052, 0.6, first=1)
    colour = np.where(((m.ray < 0.0095) & (m.cell == 0) & (m.across < 0.5))[..., None], (182, 164, 146), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint_caudal(m):
    """Grey, yellowish at the base, with a dark rear edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.55, 0.82, 0.94, 1.0], [(200, 192, 144), (198, 190, 142), (182, 179, 152), (164, 164, 152), (118, 120, 119), (82, 84, 88)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (120, 122, 116), 0.35 * step(0.80, 1.0, outer))
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0048) | ((np.abs(m.across - 0.5) * m.gap < 0.0048) & (m.along > 0.5))
    colour = np.where(lines[..., None], colour * (1 - 0.13 * step(0.15, 0.45, m.along))[..., None], colour)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint_pectoral(m):
    """Pale gold and close to the colour of the flank, so that it reads as translucent."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(196, 172, 120), (214, 200, 158), (222, 214, 184), (226, 223, 206)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.16 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (198, 184, 144), 0.0048, 0.5, branch=0.62)
    colour = np.where(((m.ray < 0.010) & (m.cell + m.across < 0.45))[..., None], (190, 160, 98), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0048)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (120, 84, 84)), ("gills", (44, 40, 44))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(mask)
    beyond[:, int(np.nonzero(mask)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~mask)
    alpha &= ~(attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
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
    reach = JOINTS[0] - 0.94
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
    fold_dorsal(swim, 0.075, 0.035)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.215, 0.105)
    dart.hold("anal_fin", "position", (0, 0.05, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.54 + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape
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
