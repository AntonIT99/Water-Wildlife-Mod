"""Regal blue tang (Paracanthurus hepatus): model, texture and animations.

    python tools/species/regal_blue_tang.py            writes the three asset files
    python tools/species/regal_blue_tang.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
exactly from the side: the body without fins is 41 % of the total length deep, the tail fin starts at
82 %, the eye sits at 15 % and high up, and the pectoral fin springs from below the level of the mouth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "regal_blue_tang"
WIDTH, HEIGHT = 512, 256
DENSITY = 120       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 176
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.835, 0.775, 0.044),
    (0.035, 0.892, 0.726, 0.070),
    (0.07, 0.968, 0.682, 0.086),
    (0.12, 1.050, 0.622, 0.106),
    (0.20, 1.156, 0.536, 0.138),
    (0.34, 1.305, 0.416, 0.180),
    (0.47, 1.408, 0.334, 0.204),
    (0.60, 1.472, 0.282, 0.218),
    (0.76, 1.507, 0.242, 0.225),
    (0.90, 1.517, 0.221, 0.225),
    (1.05, 1.516, 0.206, 0.220),
    (1.20, 1.508, 0.200, 0.213),
    (1.36, 1.494, 0.202, 0.203),
    (1.55, 1.466, 0.222, 0.187),
    (1.70, 1.430, 0.258, 0.171),
    (1.86, 1.382, 0.322, 0.151),
    (2.02, 1.320, 0.408, 0.129),
    (2.20, 1.232, 0.522, 0.103),
    (2.36, 1.138, 0.632, 0.082),
    (2.50, 1.076, 0.702, 0.066),
    (2.64, 1.026, 0.760, 0.043),
    (2.78, 1.022, 0.764, 0.032),
])
MOUTH_CORNER = 0.12
JOINTS = (1.70, 2.36, 2.64)       # body | rear | tail | caudal fin
AXIS = 0.893                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.30, 0.026), (0.61, 0.105), (0.87, 0.245), (1.00, 0.45), (0.85, 0.70), (0.48, 0.925)]
REAR_SHAPE = [(0.33, 0.035), (0.66, 0.125), (0.90, 0.27), (1.00, 0.47), (0.86, 0.69), (0.50, 0.92)]
TAIL_SHAPE = [(0.40, 0.07), (0.80, 0.14), (0.90, 0.32), (1.00, 0.50), (0.84, 0.80), (0.42, 0.90)]
END_SHAPE = [(0.50, 0.015), (1.00, 0.03), (1.00, 0.265), (1.00, 0.50), (1.00, 0.97), (0.50, 0.985)]    # flat sides, lit as the fin behind them
POINTS = 8      # of a half ring
SLENDER = (0, 2, 4, 5, 7)   # the points that count on the tail stalk; the others lie on the lines between them
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the very tip, sloping down only a little."""
    return 0.805 - d * (0.805 - 0.778) / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.36, 0.02), (0.68, 0.075), (0.88, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between the points 3 and 4 the head has one flat face from in front of the eye to behind it, on
    # which the eye sits. Below it the rings sweep forward, as the gill cover of a tang does.
    face = section([0.34, 0.34, 0.34, 0.34, 0.34, 0.29, 0.25, 0.23], [(0.32, 0.022), (0.60, 0.055), (0.79, 0.100), (1.0, 0.44), (0.90, 0.72), (0.52, 0.93)])
    cheek = section([0.60, 0.60, 0.60, 0.60, 0.60, 0.39, 0.33, 0.32], [(0.32, 0.024), (0.62, 0.066), (0.82, 0.112), (1.0, 0.43), (0.91, 0.71), (0.52, 0.93)])
    gill = section([0.80, 0.80, 0.80, 0.785, 0.728, 0.500, 0.450, 0.46], [(0.30, 0.026), (0.61, 0.100), (0.86, 0.24), (1.0, 0.45), (0.88, 0.70), (0.49, 0.925)])
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], END_SHAPE) * (0.14, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += 0.17
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.035, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.868, z(0.010)), (0.034, 0.864, z(0.013)), (0.056, 0.856, z(0.021)), (0.069, mouth(0.035) + 0.042, z(0.036))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        corner,
        face,
        cheek,
        gill,
        section([0.93, 0.93, 0.93, 0.93, 0.92, 0.80, 0.74, 0.70], BODY_SHAPE),
        section([1.12, 1.12, 1.12, 1.12, 1.11, 1.06, 1.02, 1.00], BODY_SHAPE),
        section(1.38, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.02, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=0.470, y=1.180, radius=0.070)
SOCKET = 1.34    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (384, 2), "caudal": (342, 78), "eye": (420, 84), "jaw": (462, 84), "mouth": (488, 84),
          "pectoral": (342, 176), "pelvic": (440, 180), "dorsal_1": (2, 208), "anal": (200, 170)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT = 9, 19            # rays of the dorsal fin
SHARED = SPINES + 5             # both parts show the membrane behind this ray, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    count = SPINES + SOFT
    lengths = np.interp(np.arange(count), [0, 1, 3, 6, 9, 16, 22, 25, 27], [0.085, 0.135, 0.180, 0.205, 0.215, 0.228, 0.232, 0.205, 0.150])
    bases = np.concatenate([np.linspace(0.72, 1.29, SPINES), np.linspace(1.36, 2.50, SOFT)])
    return lean(bases, lengths, np.interp(np.arange(count), [0, 3, 9, 20, 27], [40, 48, 52, 56, 64]))


def anal_rays():
    lengths = np.interp(np.arange(21), [0, 1, 2, 5, 14, 18, 20], [0.075, 0.120, 0.150, 0.180, 0.205, 0.185, 0.140])
    bases = np.concatenate([[1.66, 1.70, 1.745], np.linspace(1.79, 2.50, 18)])
    return lean(bases, lengths, np.interp(np.arange(21), [0, 3, 20], [44, 50, 62]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # Nearly straight behind, the two tips drawn out to points.
    spread = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(spread), [0, 0.5, 0.8, 0.93, 1.0], [3.112, 3.122, 3.150, 3.190, LENGTH + 0.012])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.5, 0.8, 0.93, 1.0], [0, 0.160, 0.272, 0.330, 0.362])
    caudal = [((2.63 + 0.03 * (1 - abs(t)), AXIS + 0.128 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # a wing to row with: broad, the upper rays longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.24, 0.34, 0.45, 0.54, 0.61, 0.645, 0.62])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-44, -13, 10]))
        base = np.array([0.012 * t, 0.062 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.31, 0.070), (0.285, 0.025), (0.235, -0.020), (0.17, -0.055)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.034, -0.034, 4), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 6, 11, SHARED + 1]),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1]),
        "anal": Fin(anal, [0, 4, 12, 20]),
        "caudal": Fin(caudal, [0, 3, 8, 13, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 3], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.192, 0.775, z(0.780)])
PECTORAL_ALONG = unit([0.42, 0.02, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.060, 0.262, z(0.98)])
PELVIC_ALONG = unit([0.14, -0.20, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def strips(loft, segments, points):
    """As `Loft.quads`, but with faces that span from one of the given points of a ring to the next."""
    for i in segments:
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            for side in (1, -1):
                yield (i, k, side, [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners],
                       [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.85, 0))
    body = model.bone("body", "root", (0, 0.85, z(1.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.745, z(0.125)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.72)), z(0.72)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.70)), z(1.70)))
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

    for i, k, side, points, flat, attrs in (*strips(loft, [0], (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)), *strips(loft, [FIRST_TAIL], SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.05, z(0.10)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # Back and belly of the slender stalk do not open.
    for index, mesh, points in ((FIRST_REAR, rear, range(POINTS)), (FIRST_TAIL, tail, SLENDER), (FIRST_CAUDAL, caudal, (2, 4, 5))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (0.09 * DENSITY, 0), loft.flat[index]]     # so that no edge of the pattern jumps at the joint
        for _, k, side, points, flat, attrs in strips(sleeve, [0], points):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat, girth = loft.rings[-1], loft.flat[-1], loft.girth[-1]
    end = [(2, 1), (5, 1), (5, -1), (2, -1)]
    caudal.add([ring[j] * (side, 1, 1) for j, side in end], [flat[j] + corner - (1, 0) for j, _ in end], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.018):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.006, 0.96, tongue=0.002), jaw_ring(0.045), jaw_ring(0.132, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.76, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
        outward = (1, 0.2, 0) if name == "pectoral" else (0.3, -1, 0)     # the pelvic fins are lit as the belly they lie on
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the head and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING + 1, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING + 1, 4))]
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

    foot, dome = circle(SOCKET, -0.006), circle(0.86, 0.024)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.1, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# All blues share one hue and all blacks lean to navy, so that shading never turns to grey. The game
# gives a flank at most two thirds of its light, so the colours here are brighter than on a photograph.

BLACK = (15, 17, 36)            # the deepest tone of the black mark
BLACK_LIT = (38, 45, 84)        # where it turns to the light
YELLOW = (255, 234, 24)
YELLOW_DEEP = (238, 196, 10)
BACK_TO_BELLY = ([0.00, 0.06, 0.16, 0.32, 0.50, 0.68, 0.84, 1.00],
                 [(18, 50, 200), (22, 62, 226), (30, 80, 252), (28, 74, 250), (23, 63, 240), (24, 65, 246), (23, 62, 242), (23, 61, 234)])

# The black mark, "the palette": outline of its lower edge from the eye over the lobe of the cheek, down in
# front of the oval and back to the tail stalk. Its upper edge follows the back.
PALETTE = [(0.30, 1.60), (0.335, 1.33), (0.365, 1.22), (0.385, 1.13), (0.43, 1.085), (0.50, 1.085), (0.545, 1.12), (0.575, 1.20), (0.63, 1.285), (0.71, 1.325),
           (0.79, 1.305), (0.845, 1.235), (0.875, 1.13), (0.92, 1.03), (1.00, 0.955), (1.12, 0.895), (1.30, 0.850), (1.52, 0.822), (1.76, 0.805),
           (2.00, 0.782), (2.20, 0.750), (2.38, 0.700), (2.50, 0.62)]
OVAL = [(0.945, 1.235), (0.975, 1.290), (1.06, 1.318), (1.20, 1.316), (1.36, 1.292), (1.50, 1.252), (1.60, 1.200), (1.635, 1.140), (1.595, 1.090),
        (1.48, 1.070), (1.32, 1.076), (1.16, 1.092), (1.03, 1.125), (0.965, 1.175)]
# Width of the blue strip between the black and the ridge of the back, measured round the body.
STRIP = ([0.30, 0.42, 0.52, 0.62, 0.75, 0.95, 1.60, 2.20, 2.45, 2.52], [0.27, 0.215, 0.165, 0.115, 0.074, 0.042, 0.032, 0.026, 0.012, 0.0])


# Edge of the gill cover, one round sweep from behind the eye down and forward under the cheek.
GILL_EDGE = [(0.782, 1.200), (0.774, 1.110), (0.752, 1.010), (0.716, 0.910), (0.660, 0.815), (0.580, 0.735), (0.490, 0.682), (0.400, 0.655)]


def curve(points, closed=False, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate(line if closed else [*line, p[-2:-1]])


def within(px, py, line):
    """Signed distance to a closed outline, positive inside."""
    inside = np.zeros(np.shape(px), bool)
    for (ax, ay), (bx, by) in zip(line, np.roll(line, -1, axis=0)):
        if ay != by:
            inside ^= ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / (by - ay) + ax)
    distance, _ = paintkit.polyline_distance(px, py, [tuple(p) for p in np.concatenate([line, line[:1]])])
    return np.where(inside, distance, -distance)


def yellow_half(d):
    """Half height of the yellow wedge that opens from the tail stalk into the fin."""
    return np.interp(d, [2.33, 2.45, 2.64, 2.90, 3.20], [0.0, 0.034, 0.088, 0.180, 0.290])


def tail_colours(d, y):
    """Yellow wedge between black margins, the same on the skin of the stalk and on the fin."""
    height = np.abs(y - AXIS)
    depth = step(0.0, 0.75, height / np.maximum(yellow_half(d), 0.02))
    yellow = mix(np.broadcast_to(np.array(YELLOW, float), (*np.shape(d), 3)), YELLOW_DEEP, 0.55 * depth ** 2 + 0.25 * step(2.70, 2.36, d) * (1 - depth))
    share = step(-0.004, 0.005, yellow_half(d) - height) * (d > 2.33)
    return yellow, share


def around(ring, t):
    """How far a place lies from the ridge of the back, measured round the body."""
    girth = [np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))) for p in rings()]
    return t * np.interp(ring, np.arange(len(girth)), girth)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ridge = around(ring, t)

    # Blue: several tones of one hue from back to belly, lighter towards the face.
    blue = ramp(t, *BACK_TO_BELLY)
    blue = mix(blue, (44, 100, 255), 0.55 * step(0.80, 0.10, d) * step(0.02, 0.12, t))
    patches = np.round(noise(d * 7, t * 9, 1) * 4) / 4
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)
    blue *= (1 + 0.07 * (patches - 0.5) + 0.035 * (grain - 0.5))[..., None]
    blue = mix(blue, (18, 50, 214), 0.25 * step(0.80, 0.70, t) * step(0.52, 0.66, t) * step(1.0, 1.5, d))     # the flank turns under

    # Black: lit along the upper flank, deepest along its lower edge.
    lit = np.interp(t, [0.0, 0.05, 0.14, 0.26, 0.38, 0.52, 0.70], [0.35, 0.70, 1.0, 0.72, 0.42, 0.20, 0.05])
    lit = np.clip(lit + 0.22 * (np.round(noise(d * 6, t * 8, 5) * 3) / 3 - 0.5) + 0.10 * (grain - 0.5), 0, 1)
    black = mix(np.broadcast_to(np.array(BLACK, float), blue.shape), BLACK_LIT, lit)

    outline = np.concatenate([curve(PALETTE), [(2.9, 0.62), (2.9, 1.9), (0.30, 1.9)]])
    edge = np.minimum(within(d, y, outline), ridge - np.interp(d, *STRIP))
    hole = within(d, y, curve(OVAL, closed=True))
    dark = step(-0.004, 0.005, edge) * step(0.004, -0.005, hole)
    dark = np.maximum(dark, step(2.44, 2.54, d + 0.10 * (np.abs(y - AXIS) > 0.12)))
    colour = paint_head(blue, y, d, k, ring, t, xs, ys)
    # a darker seam of blue along the black, so that the edge is crisp but not cut out
    colour = colour * (1 - 0.16 * step(-0.028, -0.006, edge) * (hole < 0) - 0.14 * step(0.024, 0.004, hole) * (hole > 0))[..., None]
    colour = mix(colour, black, dark)

    # The gill cover ends in a soft crease: a lighter edge in front, then a darker tone of the same blue that
    # fades out behind. Both ends run out into the skin.
    line = curve(GILL_EDGE)
    crease, along = paintkit.polyline_distance(d, y, [tuple(p) for p in line])
    behind = d > np.interp(y, line[::-1, 1], line[::-1, 0])
    shown = step(0.0, 0.22, along) * step(1.0, 0.80, along) * step(0.93, 0.85, t) * (1 - 0.6 * dark)
    colour *= (1 + shown * (0.13 * ~behind * step(0.007, 0.014, crease) * step(0.042, 0.018, crease) - 0.27 * step(0.0150, 0.005, crease) - 0.12 * behind * step(0.060, 0.010, crease)))[..., None]

    # shadow under the root of the pectoral fin
    root = np.hypot((d - 0.80) / 0.075, (y - 0.775) / 0.090)
    colour = mix(colour, (18, 40, 140), 0.55 * step(1.15, 0.6, root) * behind)
    colour *= (1 - 0.20 * (t > 0.985) * (d > 1.68) * (d < 2.50))[..., None]

    # The yellow wedge with the folded spine in it, sharp as a scalpel, that gives surgeonfish their name.
    # Towards the fin it takes the tone that the rays give the fin; the narrow facet on top is darker,
    # since it faces the light.
    yellow, share = tail_colours(d, y)
    yellow = mix(yellow, YELLOW_DEEP, 0.34 * step(2.50, 2.78, d))
    yellow *= (1 - 0.36 * (ring > FIRST_CAUDAL) * (k < 2.1))[..., None]
    colour = mix(colour, yellow, share)
    spine = (d > 2.42) & (d < 2.555) & (np.abs(y - AXIS) < 0.0125)
    colour = np.where((spine & (y > AXIS - 0.003))[..., None], (255, 246, 176), colour)
    return np.where((spine & (y <= AXIS - 0.003))[..., None], (150, 96, 14), colour)


def paint_head(colour, y, d, k, ring, t, xs, ys):
    """Relief of the head: cheek, freckles on the snout, lips and nostrils."""
    here = ring <= GILL_RING
    sides = step(0.93, 0.82, t)
    crease, _ = paintkit.polyline_distance(d, y, [(0.560, 1.02), (0.545, 0.90), (0.490, 0.79), (0.390, 0.715), (0.27, 0.70)])      # edge of the cheek
    front = d < np.interp(y, [0.70, 0.79, 0.90, 1.02], [0.36, 0.490, 0.545, 0.560])
    form = 1 + sides * (0.07 * step(0.17, 0.03, np.hypot(d - 0.36, (y - 0.90) * 1.1)) - 0.13 * front * step(0.050, 0.004, crease) + 0.06 * ~front * step(0.004, 0.02, crease) * step(0.07, 0.03, crease))
    head = colour * form[..., None]
    # a dark smudge below the eye, in which the black mark fades out on the cheek
    head = mix(head, (16, 28, 104), 0.55 * step(0.12, 0.03, np.hypot((d - 0.455), (y - 1.075) * 1.1)))
    # freckles over snout and forehead, in clusters of texels and only a few shades darker
    fleck = paintkit.cell_random(xs // 2, ys // 2 + (xs // 2) % 2, 9)
    head = mix(head, (20, 34, 146), 0.28 * (fleck > 0.70) * step(0.06, 0.13, d) * step(0.52, 0.36, d) * step(0.80, 0.92, y) * step(0.03, 0.08, t))
    for at in ((0.352, 1.150), (0.374, 1.176)):
        head = mix(head, (14, 22, 74), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0105))

    cleft = mouth(d)
    height = np.interp(d, [0.035, 0.08, 0.125], [0.046, 0.030, 0.010])
    zone = (y > cleft - 0.012) & (d < 0.128)
    lip = zone & ((ring < 1) | (y < cleft + height))
    fold = zone & ~lip & (y < cleft + height + 0.013)
    pale = step(0.125, 0.045, d)
    head = mix(head, (186, 202, 250), 0.86 * lip * pale)
    head = mix(head, (18, 40, 164), 0.45 * fold * pale)
    head = mix(head, (52, 44, 92), 0.80 * (d < 0.128) * (y > cleft - 0.020) * (y < cleft + 0.0085))
    return np.where(here[..., None], head, colour)


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(38, 88, 254), (34, 82, 252), (28, 70, 242), (23, 62, 240), (23, 61, 234)])
    lip = k < np.interp(d, [0.0, 0.02, 0.05, 0.13], [2.3, 2.1, 1.50, 1.10])
    colour = mix(colour, (190, 203, 244), 0.86 * lip * step(0.125, 0.045, d))
    colour = mix(colour, (20, 44, 168), 0.50 * ~lip * (k < np.interp(d, [0.0, 0.05, 0.13], [2.6, 1.72, 1.28])))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (52, 44, 92), 0.45 * (k < 1.07))


def paint_eye(attrs):
    """A dark eye in the black mark: brown-black iris with a thin bronze ring around the pupil and one
    highlight, inside a socket of the colour that surrounds it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.85], [(62, 54, 78), (48, 42, 64), (34, 32, 54)])
    colour = np.where(((radius > 0.56) & (radius < 0.70))[..., None], (112, 86, 66), colour)
    colour = np.where((radius <= 0.56)[..., None], (6, 7, 16), colour)
    colour = np.where((radius > 0.94)[..., None], (12, 14, 34), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.5, 1.3], [(22, 34, 92), (26, 32, 70), (34, 40, 76), (44, 52, 94)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.022), np.abs(b - 0.024)) < 0.0090)[..., None], (236, 242, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


FIN_BLUE = ([0.0, 0.35, 0.80, 1.0], [(20, 56, 212), (32, 84, 252), (28, 74, 242), (18, 50, 194)])


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: blue with darker rays
    and a thin black margin, which widens towards the rear."""
    place = m.cell + m.across
    colour = ramp(m.along, *FIN_BLUE)
    colour *= (1 + 0.08 * (noise(m.position * 60, m.along * 4, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, (15, 40, 170), 0.0050, 0.60, branch=0.7, first=SPINES)
    margin = np.interp(place, [0, 6, 18, 27], [0.80, 0.84, 0.80, 0.62])
    colour = np.where((m.along > margin)[..., None], BLACK, colour)
    colour = mix(colour, BLACK, 0.9 * step(25.2, 26.6, place + 1.2 * np.clip(m.along, 0, 1)))
    limit = 1 - np.where(m.cell < SPINES - 1, 0.07, 0.02) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= limit)


def paint_anal(m):
    """As the dorsal fin: blue, striped by its rays, with a black margin."""
    place = m.cell + m.across
    colour = ramp(m.along, *FIN_BLUE)
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 4, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (15, 40, 170), 0.0050, 0.60, branch=0.7, first=2)
    colour = np.where((m.along > np.interp(place, [0, 8, 20], [0.82, 0.82, 0.66]))[..., None], BLACK, colour)
    limit = 1 - 0.02 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    """Small and blue with a dark edge in front."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(28, 72, 244), (34, 86, 252), (20, 54, 206)])
    colour = rays_of(m, colour, (15, 40, 170), 0.0055, 0.6, branch=2)
    colour = np.where(((m.cell == 0) & (m.across < 0.42) | (m.along > 0.90))[..., None], BLACK, colour)
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, attrs):
    """Bright yellow between black margins that run out into the tips."""
    d, y = attrs[..., 0], attrs[..., 1]
    yellow, share = tail_colours(d, y)
    yellow *= (1 + 0.05 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0050) | ((np.abs(m.across - 0.5) * m.gap < 0.0045) & (m.along > 0.55))
    yellow = mix(yellow, YELLOW_DEEP, 0.55 * lines * step(0.05, 0.35, m.along))
    outer = np.abs(m.position * 2 - 1)
    black = mix(np.broadcast_to(np.array(BLACK, float), yellow.shape), BLACK_LIT, 0.6 * step(0.98, 0.80, outer) + 0.2 * lines)
    limit = 1 - 0.015 * np.sin(np.pi * m.across)
    return mix(black, yellow, share), m.inside & (m.along <= limit)


def paint_pectoral(m):
    """Blue at the root with dark rays, the outer part yellow, and a black leading edge."""
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.2, 0.6], [(15, 38, 158), (26, 68, 232), (36, 88, 252)])
    colour = rays_of(m, colour, (14, 32, 138), 0.0070, 0.55, branch=2)
    yellow = ramp(m.along, [0.45, 0.75, 1.0], [YELLOW_DEEP, YELLOW, (255, 232, 84)])
    yellow = rays_of(m, yellow, YELLOW_DEEP, 0.0050, 0.55, branch=0.7)
    border = np.interp(place, [0, 5, 9, 13], [0.46, 0.50, 0.62, 0.86])
    colour = mix(colour, yellow, step(-0.02, 0.03, m.along - border))
    colour = np.where((place < 0.62)[..., None], BLACK, colour)
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (96, 60, 96), True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, a: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m, a: paint_dorsal(m, SHARED, len(whole)),
                "anal": lambda m, a: paint_anal(m), "pelvic": lambda m, a: paint_pelvic(m), "caudal": paint_caudal, "pectoral": lambda m, a: paint_pectoral(m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays), attrs)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.72
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the body hardly moves, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.0, 50), ("tail", 2.2, 100), ("caudal_fin", 3.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 13 * animkit.sine(phase, 4, l)), s * 11 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the pectoral fins are the engine. They beat like wings twice a second, swept forward on the
    # downstroke; over two seconds the two sides drift from beating together to beating in turn and
    # back. The body stays stiff and lifts a little with every common stroke; the tail only trails.
    swim = animkit.Clip(2.0, 64)
    animkit.yaw_wave(swim, [("body", -0.4, 0), ("rear", 0.9, 50), ("tail", 2.6, 105), ("caudal_fin", 4.5, 165)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        def stroke(phase, s=sign):
            lag = s * 45 * (1 - np.cos(2 * np.pi * phase))
            return 0, s * (-24 + 13 * animkit.sine(phase, 4, lag + 90)), s * (4 + 34 * animkit.sine(phase, 4, lag))
        swim.rotate(f"pectoral_{side}", stroke)
        swim.hold(f"pelvic_{side}", "rotation", (12, 0, sign * 6))
    swim.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 4, 100) * (1 + np.cos(2 * np.pi * phase)) / 2, 0))
    fold_dorsal(swim, 0.075, 0.055)
    clips["swim"] = swim

    # Fleeing: now the tail does the work. Dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.026, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 10, sign * 8))
    fold_dorsal(dart, 0.12, 0.12)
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
    flop.track("root", "position", lambda phase: (0, -0.62 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
