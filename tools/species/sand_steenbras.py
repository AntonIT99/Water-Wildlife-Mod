"""Sand steenbras (Lithognathus mormyrus): model, texture and animations.

    python tools/species/sand_steenbras.py            writes the three asset files
    python tools/species/sand_steenbras.py --layout   writes a texture that shows the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs from the side,
above all of a living fish in open water: the scales end at 83 % of the total length, the body is
27.5 % of it deep, deepest behind the pectoral fins, and the head takes 29 %. The long snout slopes
to a low mouth with thick lips, and the eye sits high and far back, close under the profile.

Fourteen dark bars, by turns long and short, run down from the back; none is on the head.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "sand_steenbras"
WIDTH, HEIGHT = 512, 256
DENSITY = 88        # texels per unit: a texel is about 0.7 millimetres of fish, a scale four texels long
EYE_DENSITY = 130
LENGTH = 4.48
THIN = 0.0062       # half the thickness of a soft ray, a good half texel
THICK = 0.0105      # and of a spine


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.638, 0.532, 0.062),
    (0.06, 0.692, 0.502, 0.100),
    (0.14, 0.800, 0.474, 0.134),
    (0.23, 0.893, 0.450, 0.160),
    (0.36, 0.998, 0.420, 0.190),
    (0.52, 1.103, 0.385, 0.216),
    (0.67, 1.182, 0.348, 0.236),
    (0.93, 1.292, 0.290, 0.260),
    (1.16, 1.368, 0.246, 0.274),
    (1.35, 1.410, 0.222, 0.281),
    (1.60, 1.434, 0.204, 0.285),
    (1.95, 1.424, 0.200, 0.282),
    (2.25, 1.386, 0.208, 0.268),
    (2.55, 1.324, 0.228, 0.243),
    (2.90, 1.210, 0.318, 0.198),
    (3.15, 1.108, 0.432, 0.154),
    (3.35, 1.040, 0.545, 0.120),
    (3.55, 1.004, 0.610, 0.092),
    (3.73, 1.008, 0.616, 0.055),
])
MOUTH_CORNER = 0.36
JOINTS = (2.55, 3.35, 3.73)       # body | rear | tail | caudal fin
AXIS = 0.812                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.36, 0.028), (0.70, 0.115), (0.92, 0.260), (1.00, 0.46), (0.91, 0.70), (0.60, 0.92)]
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
    """Height of the line where the jaws meet: low on the head, it slopes down towards its corner."""
    return 0.584 - d * (0.584 - 0.488) / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.44, 0.018), (0.80, 0.060), (0.96, 0.140), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.93, 0.93, 0.93, 0.93, 0.93, 0.88, 0.77, 0.66], [(0.38, 0.022), (0.74, 0.060), (0.94, 0.135), (1.0, 0.66), (0.88, 0.84), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.65, 0.65, 0.65, 0.65, 0.65, 0.62, 0.56, 0.50], [(0.42, 0.018), (0.79, 0.050), (0.95, 0.12), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.65 - MOUTH_CORNER) / (0.93 - MOUTH_CORNER)
    gill = section([1.17, 1.17, 1.18, 1.22, 1.30, 1.24, 1.07, 0.86], [(0.36, 0.028), (0.70, 0.095), (0.92, 0.225), (1.0, 0.47), (0.91, 0.70), (0.56, 0.92)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.09, 0.11, 0.14, 0.17, 0.17, 0.14, 0.11, 0.09)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides, and the snout rises behind it.
    lip = snout(0.07, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.676, z(0.036)), (0.056, 0.670, z(0.040)), (0.092, 0.652, z(0.052)), (0.112, mouth(0.07) + 0.050, z(0.068))]
    lip[4:, 0] *= (1.06, 1, 1, 1)
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.15, [(0.46, 0.035), (0.80, 0.13), (0.96, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.60, 1.60, 1.60, 1.61, 1.62, 1.63, 1.60, 1.53], BODY_SHAPE),
        section(2.08, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.97, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.55, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.672, y=1.018, radius=0.113)
EYE_RIM = 1.07   # the dome reaches this far beyond the eye itself
SOCKET = 1.19    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (352, 2), "eye": (446, 2), "jaw": (446, 46), "mouth": (488, 2), "gills": (498, 2),
          "pectoral": (352, 128), "pelvic": (352, 160), "dorsal_1": (2, 160), "dorsal_2": (130, 160), "anal": (225, 172)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 12           # rays of the dorsal fin
SHARED = 9                      # both parts show the membrane behind this spine, so no slit opens between them
FIRST_SPINE, FIRST_ANAL = 1.54, 2.66


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.19, 0.30, 0.365, 0.375, 0.365, 0.35, 0.335, 0.315, 0.295, 0.275, 0.262]
    soft = [0.262, 0.262, 0.262, 0.260, 0.256, 0.250, 0.243, 0.234, 0.224, 0.212, 0.196, 0.17]
    bases = np.concatenate([np.linspace(FIRST_SPINE, 2.65, SPINES), np.linspace(2.725, 3.20, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 22], [20, 34, 42, 49, 60]))


def anal_rays():
    lengths = [0.09, 0.16, 0.20, 0.225, 0.232, 0.232, 0.228, 0.222, 0.214, 0.204, 0.192, 0.175, 0.15]
    bases = np.concatenate([[FIRST_ANAL, 2.715, 2.77], np.linspace(2.825, 3.24, 10)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 3, 12], [36, 46, 60]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    reach = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), reach, [4.075, 4.090, 4.170, 4.305, 4.415, LENGTH + 0.015, 4.462])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), reach, [0, 0.062, 0.185, 0.365, 0.500, 0.572, 0.602])
    caudal = [((3.72 + 0.025 * (1 - abs(t)), AXIS + 0.190 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # pointed, but shorter than the head
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.19, 0.28, 0.42, 0.60, 0.78, 0.88, 0.89])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-24, -9, -1, 1]))
        base = np.array([0.018 * t, 0.068 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.47, 0.130), (0.585, 0.095), (0.565, 0.02), (0.495, -0.05), (0.41, -0.105), (0.32, -0.135)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.05, -0.05, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 4, 7, len(first) - 1]),
        "dorsal_2": Fin(second, [0, 4, 9, len(second) - 1]),
        "anal": Fin(anal, [0, 2, 6, 12]),
        "caudal": Fin(caudal, [0, 1, 3, 6, 9, 12, 15, 17, 18], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], embed=0.045),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.045),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.256, 0.680, z(1.385)])
PECTORAL_ALONG = unit([0.27, -0.08, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.100, 0.236, z(1.50)])
PELVIC_ALONG = unit([0.24, -0.28, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.82, 0))
    body = model.bone("body", "root", (0, 0.82, z(1.70)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.470, z(0.38)))
    model.bone("dorsal_fin_1", "body", (0, float(top(FIRST_SPINE)), z(FIRST_SPINE)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(FIRST_ANAL)), z(FIRST_ANAL)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.95, z(0.22)), island="mouth")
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
    chin = Loft([jaw_ring(0.012, 0.96, tongue=0.002), jaw_ring(0.07), jaw_ring(0.17), jaw_ring(0.385, 1.015) - (0, 0.004, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0) if name == "pectoral" else (-0.6, -1, 0),     # the pelvic fins look down, so that they are no brighter than the belly
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def on_skin(loft, y, at):
    """How far the right flank stands out at a height and a place along the head."""
    found = [0.0]
    for ring, following in zip(loft.rings[CORNER_RING:GILL_RING], loft.rings[CORNER_RING + 1:GILL_RING + 1]):
        for k in range(POINTS - 1):
            quad = np.array([ring[k], following[k], following[k + 1], ring[k + 1]])
            for corners in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                system = np.vstack([corners[:, 1], corners[:, 2], np.ones(3)])
                if abs(np.linalg.det(system)) > 1e-9:
                    weights = np.linalg.solve(system, [y, at, 1.0])
                    if weights.min() > -1e-6:
                        found.append(float(weights @ corners[:, 0]))
    return max(found)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. The foot of the rim follows the skin, because the eye reaches up to
    the curve of the forehead; above it stands a little higher, to clear the edge where the cheek ends. Returns a flat square that stands for the right one from afar."""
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

    foot, rim, dome = circle(SOCKET, 0.0), circle(EYE_RIM, 0.012), circle(0.66, 0.030)
    foot = [(np.array([on_skin(loft, p[1], p[2]) + (0.018 if a[1] > 0 else 0.002), p[1], p[2]]), uv, a) for p, uv, a in foot]
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.2, 0.02)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SILVER = (252, 253, 250)    # scales that catch the light
BAR = (64, 54, 43)
GIRTH = [0.00, 0.08, 0.20, 0.34, 0.48, 0.64, 0.80, 1.00]
FLANK = [(116, 121, 98), (140, 146, 120), (178, 184, 160), (208, 213, 194), (226, 230, 218), (239, 242, 235), (247, 249, 246), (251, 252, 250)]
HEAD_GIRTH = [0.00, 0.10, 0.22, 0.36, 0.55, 0.78, 1.00]
HEAD = [(118, 121, 103), (142, 146, 126), (184, 188, 174), (220, 224, 218), (238, 241, 238), (246, 248, 246), (250, 251, 249)]
LATERAL_LINE = ([1.15, 1.30, 1.55, 1.82, 2.10, 2.54, 2.87, 3.17, 3.45, 3.73],
                [1.105, 1.150, 1.200, 1.215, 1.200, 1.120, 1.035, 0.945, 0.880, 0.850])
ROWS_ABOVE = 6      # rows of scales between the lateral line and the back
ROW = 0.050         # height of those below it at the shoulder
SCALE_LENGTH = 4 / DENSITY
# The bars: where each crosses the back, the height it reaches down to, half its width, its strength.
BARS = [(1.10, 1.15, 0.022, 0.50), (1.255, 0.98, 0.026, 0.66), (1.455, 0.72, 0.031, 0.88), (1.65, 0.92, 0.026, 0.66), (1.85, 0.63, 0.034, 0.92),
        (2.05, 0.88, 0.026, 0.66), (2.25, 0.61, 0.034, 0.92), (2.45, 0.86, 0.026, 0.66), (2.65, 0.66, 0.032, 0.90), (2.84, 0.86, 0.025, 0.64),
        (3.03, 0.72, 0.033, 0.88), (3.20, 0.87, 0.024, 0.58), (3.36, 0.77, 0.028, 0.72), (3.52, 0.86, 0.022, 0.46)]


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
    narrow = np.interp(d, [1.6, 2.6, 3.5], [1.0, 0.90, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.60 * step(0.05, 0.65, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def bars(colour, y, d, chance, number):
    """Narrow upright bars. Those in front run a little forward on their way down, and the edge steps
    from one row of scales to the next, by less than a texel, so that it stays calm from afar."""
    drop = np.clip(top(d) - y, 0, 1.2)
    lean_forward = np.interp(d, [1.2, 2.0, 2.9], [0.15, 0.07, 0.0])
    place = d + lean_forward * drop + 0.005 * (2 * (number % 2) - 1)
    for at, low, half, strength in BARS:
        taper = step(low - 0.05, low + 0.16, y)                     # it thins out towards its end
        off = np.abs(place - at) / (half * (0.60 + 0.40 * taper))
        cover = step(1.30, 0.80, off) * step(low - 0.04, low + 0.07, y)
        colour = mix(colour, (190, 166, 118), 0.22 * strength * step(2.2, 1.2, off) * taper)     # a breath of gold beside the bar
        colour = mix(colour, BAR, strength * cover * (0.94 + 0.12 * (chance - 0.5)) * (0.80 + 0.20 * taper))
    return colour


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: greenish grey back, bright silver flank, white belly.
    colour = ramp(t + 0.035 * (noise(d * 4, t * 5, 8) - 0.5), GIRTH, FLANK)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.88, t) * step(3.71, 3.57, d) * (t > 0.03)
    # The sheen: cool and faintly golden patches over the flank, whole groups of scales at a time.
    patch = noise(column * 0.16, number * 0.45, 9)
    sheen = step(0.20, 0.36, t) * step(0.90, 0.66, t) * step(3.65, 3.1, d)
    colour = mix(colour, (238, 244, 250), 0.45 * sheen * step(0.45, 0.80, patch))
    colour = mix(colour, (218, 216, 180), 0.26 * sheen * step(0.45, 0.20, patch))
    # Scales: a bright middle and a grey hind edge.
    colour *= (1 + scaled * (0.030 * step(0.8, 0.2, np.hypot((cx - 0.45) * 1.6, across)) + 0.035 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.30, 0.12, np.abs(cx - 0.90 + 0.30 * across ** 2)), 0.55 * step(0.72, 0.98, across))
    colour = mix(colour, (112, 114, 94), scaled * np.interp(t, [0.0, 0.35, 0.62, 0.90], [0.22, 0.19, 0.13, 0.05]) * edge)
    glint = (chance > 0.66) * (across < 0.6) * (cx < 0.75)
    colour = mix(colour, SILVER, scaled * np.interp(t, [0.05, 0.20, 0.40, 0.90], [0.08, 0.18, 0.40, 0.40]) * glint)
    # lateral line: thin and grey, a dash to each scale
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0085) & (d > 1.20) & (d < 3.72)
    colour = mix(colour, (98, 98, 80), 0.42 * line * (cx < 0.78))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.88, 0.95, 1.0, 1.02, 1.02, 1.0, 0.965, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    colour = mix(colour, (206, 206, 186), 0.45 * step(3.45, 3.85, d) * step(1.0, 0.75, t))     # the stalk turns into the fin
    colour = bars(colour, y, d, chance, number)
    # a dark line where the dorsal fin stands
    colour *= (1 - 0.16 * (t < 0.018) * (d > FIRST_SPINE) * (d < 3.22))[..., None]
    # shadow behind the gill cover, the dusky axil of the pectoral fin in bare pale skin
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    colour = mix(colour, (240, 234, 224), 0.55 * step(1.10, 0.75, np.hypot((d - 1.41) / 0.090, (y - 0.680) / 0.115)))
    colour = mix(colour, (120, 88, 74), 0.72 * step(1.20, 0.75, np.hypot((d - 1.415) / 0.050, (y - 0.690) / 0.082)))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 1.0, GILL_RING - 0.1, ring) * step(0.32, 0.24, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Olive grey forehead, bright silver cheek; its shapes are the bones under the skin."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 12, block(t) * 13, 2)
    head = mix(ramp(t, HEAD_GIRTH, HEAD), ramp(t, GIRTH, FLANK), step(0.90, 1.20, d))    # no seam at the nape
    head = mix(head, (162, 164, 146), 0.40 * step(0.60, 0.16, d) * step(0.55, 0.25, t))     # the bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.90, 0.96, 1.02, 1.0, 0.99, 0.96, 1.0])[..., None]
    head *= (1 + 0.05 * (fleck - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (138, 136, 114), 0.34 * step(1.75, 1.25, away))

    # A groove from the eye to the nostrils, with the bright bone of the snout below it.
    groove, _ = paintkit.polyline_distance(d, y, [(0.560, 1.005), (0.480, 0.972), (0.350, 0.900)])
    bone, _ = paintkit.polyline_distance(d, y, [(0.780, 0.880), (0.660, 0.866), (0.540, 0.890), (0.420, 0.858), (0.250, 0.760)])
    head = mix(head, (104, 100, 82), 0.62 * step(0.030, 0.008, groove))
    head = mix(head, (252, 253, 251), 0.62 * step(0.048, 0.014, bone))
    for at in ((0.452, 0.958), (0.400, 0.930)):
        head = mix(head, (62, 56, 50), 0.80 * (np.hypot(d - at[0], y - at[1]) < 0.0130))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.930, 1.085), (0.975, 0.940), (0.968, 0.790), (0.920, 0.640), (0.830, 0.535), (0.690, 0.485)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.470, 0.535, 0.640, 0.790, 0.940, 1.085], [0.69, 0.830, 0.920, 0.968, 0.975, 0.930])) & (y < 1.085)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.42) & (y < 0.90) & (y > 0.46)
    head = mix(head, (184, 190, 190), 0.46 * cheek * sides * step(0.17, 0.03, np.hypot((d - 0.62) * 0.7, y - 0.735)))     # the hollow of the long cheek
    head *= (1 - 0.13 * cheek * sides * step(0.060, 0.008, cheek_line))[..., None]
    head = mix(head, SILVER, 0.60 * behind * sides * step(0.010, 0.025, cheek_line) * step(0.10, 0.04, cheek_line) * step(1.08, 0.90, y))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 7, block(y) * 8, 4)) * 3) / 3
    head = mix(head, (222, 226, 206), 0.45 * behind * sides * sheen * step(1.08, 0.90, y))
    head = mix(head, (122, 122, 108), 0.52 * sides * (cheek_line < 0.0085) * step(1.08, 0.95, y))
    # scales on the gill cover and in rows on the cheek
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 4.0 + 0.5 * (scale_row % 2)
    rim = (scale_along - np.floor(scale_along) > 0.70) & (np.abs(ys / 4.0 - scale_row - 0.5) < 0.4)
    head = mix(head, (118, 120, 104), 0.14 * rim * np.maximum(step(1.00, 1.05, d), 0.8 * cheek * step(0.68, 0.76, d)) * step(0.92, 0.82, t))
    # the dusky, thin edge of the gill opening, darkest at its upper corner, with a pale seam before it
    width = np.interp(y, [0.36, 0.46, 0.70, 0.95, 1.08, 1.13], [0.05, 0.07, 0.085, 0.12, 0.17, 0.0])
    head = mix(head, (248, 249, 246), 0.45 * (ring > GILL_RING - width - 0.13) * (y < 1.08) * (k < 6.6))
    head = mix(head, (104, 86, 72), np.interp(y, [0.36, 0.60, 1.0], [0.34, 0.50, 0.72]) * (ring > GILL_RING - width) * (k < 6.7))

    # Thick pale lips, a fold behind them that runs down with the upper jaw bone.
    cleft = mouth(d)
    height = np.interp(d, [0.07, 0.15, 0.28, 0.38], [0.075, 0.072, 0.060, 0.030])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.013) & (d < 0.385)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.16) | (y < cleft + height + 0.014))
    head = mix(head, (250, 226, 212), 0.95 * lip)
    head = mix(head, (255, 246, 238), 0.70 * lip * (y < cleft + 0.60 * height))
    head = mix(head, (112, 100, 84), 0.58 * fold)
    return mix(head, (118, 84, 72), 0.80 * step(0.385, 0.35, d) * (y > cleft - 0.020) * (y < cleft + 0.0095))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(255, 246, 238), (253, 234, 222), (246, 240, 232), (246, 247, 244), (250, 251, 249)])
    colour = mix(colour, (170, 150, 134), 0.36 * (np.abs(k - 2.05) < 0.14) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (150, 112, 98), 0.25 * (k < 1.06))


def paint_eye(attrs):
    """Pale silvery gold iris, dusky above, a bright ring around the large pupil, one highlight; around it
    the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.85], [(238, 234, 218), (232, 224, 196), (206, 186, 138), (146, 122, 82)])
    colour = mix(colour, (120, 98, 68), 0.32 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.49) & (radius < 0.62))[..., None], (250, 244, 214), colour)
    colour = np.where((radius <= 0.49)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.96)[..., None], (136, 126, 106), colour)
    rim = ramp(up, [-1.3, -0.4, 0.5, 1.3], [(232, 234, 228), (212, 214, 204), (164, 164, 144), (134, 136, 116)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0118)[..., None], (252, 252, 250), colour)


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the soft rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 5 / DENSITY)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: pale yellowish grey
    skin between whitish spines, with a dusky margin."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(212, 214, 196), (232, 233, 218), (220, 219, 200)])
    soft = m.cell + m.across >= SPINES - 0.5
    colour *= (1 + 0.06 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.12 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (178, 177, 152), 0.45, first=SPINES - 1), colour)
    spine = (m.ray < THICK) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(246, 247, 238), (252, 252, 246), (214, 211, 192)]), colour)
    colour = mix(colour, (146, 142, 120), 0.45 * soft * step(0.84, 0.94, m.along))
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 8, SPINES - 1], [0.38, 0.32, 0.24, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (136, 131, 110), 0.45 * ~soft * ~spine * step(0.14, 0.05, limit - m.along))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, THICK)) & (m.along <= 1.04))


def paint_anal(m):
    """Whitish, washed with yellow."""
    colour = ramp(m.along, [0.0, 0.45, 0.80, 1.0], [(226, 220, 196), (230, 212, 168), (232, 214, 176), (238, 232, 216)])
    colour *= (1 + 0.06 * (noise(m.position * 34, m.along * 5, 11) - 0.5) - 0.08 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (196, 182, 142), 0.42, first=3)
    colour = np.where(((m.ray < THICK) & (m.cell + m.across < 2.5))[..., None], (244, 241, 230), colour)
    limit = 1 - np.where(m.cell < 3, 0.18, 0.05) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m):
    """Pale yellow with an orange tinge in the middle, a white spine in front and white tips."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(246, 242, 230), (250, 232, 198), (252, 240, 216), (254, 252, 246)])
    colour *= (1 + 0.05 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (226, 204, 164), 0.40, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.40))[..., None], (246, 242, 232), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_caudal(m, rays):
    """Greenish grey with a dusky hind edge; the lower lobe is paler and faintly pink at its tip. The first ray is the lowest."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(232, 234, 217), (230, 232, 213), (219, 221, 201), (202, 203, 183)])
    colour = mix(colour, (236, 226, 216), 0.50 * step(0.40, 0.10, m.position) * step(0.15, 0.5, m.along))
    colour *= (1 + 0.05 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5) & (m.gap > 5 / DENSITY))
    colour = mix(colour, (152, 152, 128), 0.38 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, (96, 92, 78), 0.62 * step(0.085, 0.030, left) * step(0.03, 0.2, m.position))
    colour = mix(colour, (110, 107, 90), 0.45 * step(0.93, 0.98, m.position) * step(0.1, 0.5, m.along))
    colour, _ = paintkit.bleed(colour, m.inside, 3)      # the outermost rays lie half outside the fan: they take the colour beside them
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pectoral(m):
    """Pale, faintly yellowish grey, dusky at the root."""
    colour = ramp(m.along, [0.0, 0.10, 0.45, 1.0], [(160, 140, 118), (206, 202, 178), (234, 233, 215), (243, 243, 230)])
    colour *= (1 + 0.05 * (noise(m.position * 26, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (184, 181, 150), 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.0135) & (m.cell + m.across < 0.45))[..., None], (190, 187, 160), colour)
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
    for name, plain in (("mouth", (206, 168, 154)), ("gills", (120, 98, 86))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_1"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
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
    reach = JOINTS[0] - FIRST_SPINE
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering over the sand: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.7, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 14 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one body length a second, driven by the tail with two beats a second; the pectoral
    # fins lie nearly still at the sides.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.5, 50), ("tail", 12.0, 105), ("caudal_fin", 16.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.17, 0.07)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 12, sign * 10))
    fold_dorsal(dart, 0.29, 0.14)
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
    flop.track("root", "position", lambda phase: (0, -0.530 + 0.23 * max(0.0, -curl(phase)), 0))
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
