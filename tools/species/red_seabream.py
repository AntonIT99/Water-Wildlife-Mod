"""Red seabream, madai (Pagrus major): model, texture and animations.

    python tools/species/red_seabream.py            writes the three asset files
    python tools/species/red_seabream.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs exactly from
the side, and the posture from living fish: the scales end at 83 % of the total length, the tail is
forked to 90 %, and the body is 37 % of the total length deep, deepest just behind the head.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_seabream"
WIDTH, HEIGHT = 512, 512
DENSITY = 88        # texels per unit: a texel is about 0.7 millimetres of fish
EYE_DENSITY = 100
LENGTH = 6.40


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.055, 0.835, 0.105),
    (0.08, 1.235, 0.775, 0.172),
    (0.20, 1.450, 0.725, 0.226),
    (0.42, 1.745, 0.635, 0.292),
    (0.70, 2.000, 0.545, 0.352),
    (1.10, 2.275, 0.425, 0.412),
    (1.58, 2.490, 0.300, 0.462),
    (2.05, 2.568, 0.226, 0.488),
    (2.40, 2.570, 0.203, 0.488),
    (2.70, 2.545, 0.200, 0.480),
    (3.00, 2.500, 0.202, 0.462),
    (3.38, 2.400, 0.222, 0.424),
    (3.90, 2.180, 0.300, 0.345),
    (4.30, 1.960, 0.475, 0.255),
    (4.64, 1.735, 0.715, 0.170),
    (4.96, 1.568, 0.930, 0.112),
    (5.32, 1.550, 0.935, 0.066),
])
MOUTH_CORNER = 0.42
JOINTS = (3.38, 4.64, 5.32)       # body | rear | tail | caudal fin
AXIS = 1.245                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a blunt ridge, the widest
# point lies above half height, and the belly is broad. Each of the seven facets looks another way.
BODY_SHAPE = [(0.33, 0.028), (0.67, 0.115), (0.91, 0.265), (1.00, 0.45), (0.91, 0.71), (0.59, 0.94)]
REAR_SHAPE = [(0.36, 0.035), (0.70, 0.13), (0.92, 0.28), (1.00, 0.46), (0.89, 0.70), (0.54, 0.925)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.030, 0.052, 0.038, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, sloping down to the corner."""
    return 0.935 - d * (0.935 - 0.815) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.92 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.004, z(d)), (0.3 * w, m - 0.005, z(d)), (0, m - 0.005, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.13], [0.050, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.052), (0.97, 0.115), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([1.12, 1.12, 1.11, 1.09, 1.10, 1.08, 0.94, 0.80], [(0.36, 0.024), (0.70, 0.072), (0.94, 0.165), (1.0, 0.68), (0.88, 0.85), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.72, 0.72, 0.72, 0.72, 0.72, 0.70, 0.64, 0.58], [(0.39, 0.02), (0.74, 0.068), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.72 - MOUTH_CORNER) / (1.10 - MOUTH_CORNER)
    gill = section([1.55, 1.55, 1.55, 1.56, 1.63, 1.62, 1.33, 1.02], [(0.34, 0.028), (0.68, 0.112), (0.92, 0.260), (1.0, 0.46), (0.91, 0.70), (0.55, 0.92)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.007, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.17, 0.20, 0.25, 0.30, 0.30, 0.25, 0.20, 0.17)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.08, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 1.150, z(0.030)), (0.082, 1.142, z(0.036)), (0.138, 1.120, z(0.054)), (0.170, mouth(0.08) + 0.108, z(0.084))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.20, [(0.45, 0.035), (0.80, 0.12), (0.97, 0.33)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([2.12, 2.12, 2.12, 2.12, 2.14, 2.16, 2.08, 1.95], BODY_SHAPE),
        section(2.74, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.90, REAR_SHAPE),
        section(4.30, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.96, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(d=0.715, y=1.550, radius=0.180)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.30    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (387, 252), "eye": (4, 448), "jaw": (60, 438), "mouth": (112, 452), "gills": (122, 452),
          "pectoral": (150, 454), "pelvic": (332, 456), "dorsal_1": (4, 256), "dorsal_2": (166, 270), "anal": (254, 366)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 10           # rays of the dorsal fin
SHARED = 8                      # the bones part behind this spine; both show its membrane, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.24, 0.42, 0.56, 0.585, 0.575, 0.555, 0.535, 0.515, 0.495, 0.475, 0.46, 0.45]
    soft = [0.455, 0.465, 0.47, 0.47, 0.465, 0.455, 0.435, 0.405, 0.36, 0.29]
    bases = np.concatenate([np.linspace(1.98, 3.76, SPINES), np.linspace(3.88, 4.74, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 21], [16, 34, 43, 49, 66]))


def anal_rays():
    lengths = [0.15, 0.30, 0.38, 0.44, 0.45, 0.445, 0.435, 0.42, 0.395, 0.36, 0.30]
    bases = np.concatenate([[3.70, 3.79, 3.89], np.linspace(3.99, 4.68, 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [36, 47, 68]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [5.84, 5.850, 5.950, 6.150, 6.315, LENGTH + 0.03, 6.38])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.125, 0.370, 0.715, 0.965, 1.085, 1.145])
    caudal = [((5.30 + 0.05 * (1 - abs(t)), AXIS + 0.285 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long, pointed and curved: the upper rays reach over four times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.32, 0.54, 0.80, 1.10, 1.50, 1.88, 1.96])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-34, -11, -0.5, 2]))
        base = np.array([0.025 * t, 0.105 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.82, 0.22), (0.96, 0.15), (0.93, 0.04), (0.83, -0.06), (0.69, -0.155), (0.52, -0.21)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.08, -0.08, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    more = dict(pad=0.035)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 5, SHARED + 1], embed=0.09, **more),
        "dorsal_2": Fin(second, [0, 4, 9, len(second) - 1], embed=0.09, **more),
        "anal": Fin(anal, [0, 2, 5, 10], embed=0.09, **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.18, **more),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], embed=0.09, **more),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.09, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.408, 0.955, z(1.76)])
PECTORAL_ALONG = unit([0.26, 0.05, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.20, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.165, 0.262, z(2.02)])
PELVIC_ALONG = unit([0.30, -0.17, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.40, 0))
    body = model.bone("body", "root", (0, 1.40, z(2.35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.76, z(0.46)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.98)), z(1.98)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(3.70)), z(3.70)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.1)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.5, z(0.27)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.16), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # the ridge of the back and the keel of the belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.040):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *below], d)
    chin = Loft([jaw_ring(0.012, 0.98, tongue=0.004), jaw_ring(0.10), jaw_ring(0.23), jaw_ring(0.45, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.86, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.015)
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

    foot, rim, dome = circle(SOCKET, -0.012), circle(EYE_RIM, 0.022), circle(0.66, 0.050)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.035)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

DOT_BLUE = (138, 214, 255)
BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.68, 0.84, 1.00],
                 [(150, 66, 66), (173, 86, 84), (204, 116, 112), (236, 160, 156), (248, 194, 190), (249, 216, 212), (247, 229, 225), (251, 244, 241)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(148, 66, 66), (168, 84, 82), (198, 116, 113), (224, 151, 148), (238, 183, 179), (246, 217, 213), (248, 239, 236)])
LATERAL_LINE = ([1.56, 1.85, 2.30, 2.80, 3.38, 3.90, 4.30, 4.64, 4.96, 5.32],
                [1.905, 2.000, 2.050, 2.020, 1.900, 1.715, 1.555, 1.420, 1.305, 1.255])
ROWS_ABOVE = 6      # rows of scales between the lateral line and the back
ROW = 0.108         # height of those below it at the shoulder
SCALE_LENGTH = 0.074
DOTS = 0.86         # share of the scales on the upper side without a blue dot


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [2.2, 3.3, 4.6], [1.0, 0.92, 0.70])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.09, 1.2, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: coppery red back, rosy silver flank, white belly.
    colour = ramp(t + 0.03 * (noise(d * 2.2, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.86, t) * step(5.30, 5.05, d) * (t > 0.02)
    # each scale: a bright silvery middle, a soft red mark at its root, a darker hind edge
    colour *= (1 + scaled * (0.055 * step(0.80, 0.25, np.hypot((cx - 0.48) * 1.6, across)) + 0.05 * (chance - 0.5)))[..., None]
    edge = step(0.20, 0.05, np.abs(cx - 0.97 + 0.42 * across ** 2)) + 0.5 * step(0.80, 0.98, across)
    colour = mix(colour, (176, 74, 68), scaled * np.interp(t, [0.0, 0.35, 0.62, 0.86], [0.26, 0.27, 0.17, 0.05]) * np.minimum(edge, 1))
    colour = mix(colour, (255, 240, 234), scaled * 0.20 * (chance > 0.72) * (across < 0.6) * (cx < 0.8) * step(0.14, 0.32, t))    # single scales catch the light
    root = (cx > 0.05) & (cx < 0.45) & (across < 0.42)
    colour = mix(colour, (198, 72, 66), scaled * 0.30 * root * step(0.24, 0.32, t) * step(0.74, 0.55, t) * step(4.9, 4.4, d))
    # a violet glance over the shoulder and faint darker bars, as the living fish shows them
    colour = mix(colour, (186, 130, 178), 0.17 * step(0.30, 0.75, noise(d * 1.7, t * 5, 9)) * step(0.62, 0.40, t))
    # lateral line: a thin row of dashes, one to a scale
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0080) & (d > 1.64) & (d < 5.30)
    colour = mix(colour, (128, 44, 44), 0.60 * line * (cx < 0.75))
    colour = mix(colour, (250, 214, 204), 0.30 * (height > 0.0080) * (height < 0.021) * (cx < 0.5) * (d > 1.64) * (d < 5.1))
    # Form, painted softly and the same on both sides, because the game lights each facet flat: dark
    # along the ridge of the back, bright on the upper flank, a gentle turn before the pale belly.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.82, 0.92, 1.0, 1.05, 1.03, 0.99, 0.94, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(d * 2.8, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: coppery rose all round, turning into the red of the fin
    colour = mix(colour, (214, 122, 108), 0.80 * step(4.55, 5.45, d) * step(1.0, 0.70, t) + 0.35 * step(4.9, 5.4, d) * step(0.70, 1.0, t))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.16 * (t < 0.0095) * (d > 1.98) * (d < 4.76))[..., None]
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with the dark red axil above it
    colour *= (1 - 0.32 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    colour = mix(colour, (244, 220, 212), 0.65 * step(1.05, 0.75, np.hypot((d - 1.75) / 0.13, (y - 0.940) / 0.170)))
    axil = np.hypot((d - 1.775) / 0.070, (y - 1.085 - 0.40 * (d - 1.775)) / 0.042)
    colour = mix(colour, (112, 34, 36), 0.72 * step(1.25, 0.70, axil))
    colour = blue_dots(colour, mask & (ring > GILL_RING + 1.15), d, t, column, number, xs, ys)
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 0.9, GILL_RING - 0.1, ring) * step(0.36, 0.28, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def blue_dots(colour, where, d, t, column, number, xs, ys):
    """Small sky-blue dots, each of two by two texels in the middle of a scale. Never two close together."""
    where = where & (t > 0.045) & (t < 0.47) & (d > 1.72) & (d < 4.65)
    taken = []
    cells = np.unique(np.stack([number[where], column[where]], axis=1), axis=0)
    order = np.argsort(paintkit.cell_random(cells[:, 1], cells[:, 0] + 90, 17))
    limit = int(len(cells) * (1 - DOTS))
    for n, c in cells[order]:
        here = where & (number == n) & (column == c)
        cx, cy = xs[here].mean(), ys[here].mean()
        share = float(t[here].mean())
        # fewer below the lateral line and towards the tail
        if paintkit.cell_random(c, n + 70, 18) > np.interp(share, [0.05, 0.30, 0.47], [1.0, 0.95, 0.35]) * np.interp(float(d[here].mean()), [3.6, 4.6], [1.0, 0.6]):
            continue
        if here.sum() < 12 or any(np.hypot(cx - a, cy - b) < 9 for a, b in taken):
            continue
        taken.append((cx, cy))
        px, py = int(cx), int(cy)
        strong = 0.95 if paintkit.cell_random(c, n, 19) > 0.35 else 0.70
        for border, strength in ((1, 0.28 * strong), (0, strong)):     # a faint glow keeps the dot alive when the fish is small on the screen
            area = np.s_[py - border:py + 2 + border, px - border:px + 2 + border]
            colour[area] = mix(colour[area], DOT_BLUE, np.full(colour[area].shape[:2], strength))
        if len(taken) >= limit:
            break
    return colour


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Rosy red with a bare, smooth snout; its shapes are the bones under the skin. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 8, block(t) * 13, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    snout_part = step(0.86, 0.50, d) * step(0.68, 0.40, t)
    head = mix(head, (198, 108, 112), 0.55 * snout_part)     # the darker, bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.04, 1.0, 0.98, 0.95, 1.0])[..., None]
    head *= (1 + 0.09 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # the blue glance above the eye, and a softer violet around the socket
    away = np.hypot(block(d) - EYE["d"], block(y) - EYE["y"]) / EYE["radius"]
    head = mix(head, (176, 122, 152), 0.38 * step(1.75, 1.30, away))
    above = (block(y) - EYE["y"]) / EYE["radius"] / np.maximum(away, 0.1)
    head = mix(head, (126, 142, 218), 0.60 * np.round(3 * step(1.72, 1.36, away) * step(0.45, 0.85, above)) / 3)

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(1.165, 1.62), (1.175, 1.35), (1.165, 1.05), (1.115, 0.82), (0.97, 0.665), (0.76, 0.640)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.62, 0.665, 0.82, 1.05, 1.35, 1.62], [0.80, 0.97, 1.115, 1.165, 1.175, 1.165])) & (y < 1.62)
    sides = step(0.92, 0.80, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.44) & (y < 1.36) & (y > 0.62)
    head = mix(head, (228, 164, 152), 0.35 * cheek * sides * step(0.60, 0.80, d))
    head *= (1 + cheek * sides * (0.08 * step(0.36, 0.05, np.hypot(d - 0.90, (y - 1.02) * 0.9)) - 0.12 * step(0.10, 0.015, cheek_line)))[..., None]
    head = mix(head, (250, 226, 222), 0.42 * behind * sides * step(0.014, 0.03, cheek_line) * step(0.13, 0.06, cheek_line) * step(1.62, 1.40, y))
    sheen = np.round(step(0.42, 0.78, noise(block(d) * 4.5, block(y) * 5, 4)) * 3) / 3
    head = mix(head, (250, 214, 206), 0.28 * behind * sheen)
    head = mix(head, (138, 58, 58), 0.55 * sides * (cheek_line < 0.0115) * step(1.60, 1.25, y))
    # scales on cheek, gill cover and nape; snout and the flange of the preopercle are bare
    scale_row = np.floor(ys / 7.0)
    in_row = np.abs(ys / 7.0 - scale_row - 0.5) * 2
    scale_along = (xs + 0.5) / 6.0 + 0.5 * (scale_row % 2)
    rim = step(0.24, 0.06, np.abs(scale_along - np.floor(scale_along) - 0.92 + 0.42 * in_row ** 2))
    scaly = step(0.92, 0.80, t) * np.maximum(step(0.92, 1.02, d) * (y > EYE["y"] - 0.25), (cheek & (away > 1.6) & (d > 0.86) & (cheek_line > 0.10)) | (behind & (cheek_line > 0.11)))
    head *= (1 + 0.045 * scaly)[..., None]
    head = mix(head, (176, 84, 78), 0.24 * scaly * rim)
    # upper hind corner of the gill cover: a dark red edge; below it the pale membrane
    head = mix(head, (118, 38, 38), 0.55 * step(GILL_RING - 0.16, GILL_RING - 0.05, ring) * (k > 3.1) * (k < 4.7))
    head = mix(head, (246, 226, 220), 0.55 * (ring > GILL_RING - 0.10) * (k > 4.7) * (k < 6.6))
    head *= (1 - 0.06 * step(0.86, 0.90, t) * step(0.66, 0.86, d) * ((t * 26) % 1 < 0.3))[..., None]

    # Thick pale lips, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.08, 0.20, 0.31, 0.43], [0.108, 0.098, 0.072, 0.030])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.022) & (d < 0.435)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (y < cleft + height + 0.018))
    head = mix(head, (232, 170, 160), 0.88 * lip)
    head = mix(head, (252, 214, 204), 0.45 * lip * (y > cleft + 0.55 * height))
    head = mix(head, (124, 52, 54), 0.55 * fold)
    head = mix(head, (112, 48, 50), 0.80 * step(0.450, 0.390, d) * (y > cleft - 0.034) * (y < cleft + 0.0125))
    for at in ((0.448, 1.585), (0.496, 1.620)):
        head = mix(head, (74, 28, 34), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0165))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(244, 208, 200), (243, 212, 205), (240, 218, 213), (246, 234, 230), (250, 243, 240)])
    colour = mix(colour, (190, 122, 116), 0.42 * (np.abs(k - 1.72) < 0.13) * step(0.05, 0.10, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 8, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (150, 80, 78), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """Pale golden iris, coppery above, a bright ring around the large dark pupil, one highlight;
    around it the raised rim of the socket, blue on top."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(230, 206, 180), (238, 216, 186), (224, 176, 126), (178, 96, 72)])
    colour = mix(colour, (150, 78, 66), 0.45 * step(0.72, 0.94, radius))
    colour = np.where(((radius > 0.485) & (radius < 0.61))[..., None], (252, 226, 158), colour)
    colour = np.where((radius <= 0.485)[..., None], (14, 13, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (92, 50, 58), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.35, 0.8, 1.3], [(232, 184, 176), (208, 148, 146), (172, 118, 150), (98, 142, 236), (92, 128, 224)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.040), np.abs(b - 0.040)) < 0.0155)[..., None], (252, 250, 246), colour)
    return colour, radius <= SOCKET


RAY = 0.0068        # half the width of a fin ray, just over a texel in all


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: pink skin between
    strong red spines, paler and rounded behind."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(214, 126, 116), (226, 150, 140), (232, 164, 154)])
    colour = mix(colour, (190, 156, 176), 0.28 * step(0.45, 0.75, noise(m.position * 26, m.along * 3, 15)) * (m.cell < SPINES - 1))
    colour *= (1 + 0.08 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.20 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell + m.across >= SPINES - 0.5
    colour = np.where(soft[..., None], rays_of(m, colour, (202, 98, 88), RAY, 0.62, first=SPINES - 1), colour)
    colour = mix(colour, (190, 74, 68), 0.50 * step(0.86, 0.98, m.along) * soft)
    thick = np.interp(m.along, [0, 1], [0.0165, 0.0095])
    spine = (m.ray < thick) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(202, 90, 78), (188, 66, 58), (164, 46, 44)]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 7, SPINES - 1], [0.42, 0.36, 0.26, 0.12])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, thick)) & (m.along <= 1.03))


def paint_anal(m):
    """Pink with red rays and a pale, bluish edge; three stout spines in front."""
    colour = ramp(m.along, [0.0, 0.45, 0.85, 1.0], [(230, 162, 152), (232, 166, 158), (232, 188, 188), (236, 214, 226)])
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 11) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (208, 116, 106), RAY, 0.55, first=3)
    front = (m.ray < 0.0135) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (244, 214, 208), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m):
    """Pink, with a pale bluish front edge along the spine."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(222, 172, 166), (214, 150, 144), (206, 132, 128), (198, 120, 118)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (182, 94, 90), RAY, 0.55, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.42))[..., None], (210, 212, 234), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m, rays):
    """Rosy red. The hind margin is black, the lower edge white: the marks by which the species is told
    from its relatives. The first ray is the lowest."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(214, 126, 116), (222, 130, 122), (218, 118, 112), (200, 96, 92)])
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.45))
    colour = mix(colour, (184, 72, 66), 0.42 * lines * step(0.10, 0.40, m.along))
    ragged = 0.018 * (paintkit.cell_random(np.floor(m.position * 40), 0, 33) - 0.5)
    colour = mix(colour, (120, 44, 46), 0.70 * (left < 0.135 + ragged))
    colour = mix(colour, (30, 20, 26), 0.95 * (left < 0.090 + ragged))
    lower = m.position * (len(rays) - 1) * m.gap         # distance from the lower edge
    colour = mix(colour, (246, 200, 194), 0.55 * (lower < 0.115) * (left > 0.10) * step(0.0, 0.2, m.along))
    colour = np.where(((lower < 0.075) & (m.along > 0.06))[..., None], (252, 246, 246), colour)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pectoral(m):
    """Pale translucent pink, redder along the upper edge and at the root."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(222, 134, 122), (232, 162, 150), (238, 182, 172), (242, 198, 190)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (208, 116, 104), RAY, 0.50, branch=0.62)
    colour = np.where(((m.ray < 0.016) & (m.cell + m.across < 0.45))[..., None], (216, 124, 112), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (176, 92, 92)), ("gills", (92, 34, 36))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 4, 0, 31)
    beyond = (xs > np.nonzero(mask)[1].max() - 4) & (ys < LAYOUT["dorsal_1"][1] - 2)
    alpha &= ~(beyond & ~mask)
    alpha &= ~(mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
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
    reach = JOINTS[0] - 1.98
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.8 tail beats a second for 0.8 lengths. The deep front stays stiff and the drive
    # comes from the rear; the pectoral fins, half spread, give a little with every beat.
    swim = animkit.Clip(0.56, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.13, 0.06)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 6, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 10))
    fold_dorsal(dart, 0.38, 0.21)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.91 + 0.40 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 4 * max(0.0, curl(phase))), 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.09)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
