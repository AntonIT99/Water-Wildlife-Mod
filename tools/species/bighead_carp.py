"""Bighead carp (Hypophthalmichthys nobilis): model, texture and animations.

    python tools/species/bighead_carp.py            writes the three asset files
    python tools/species/bighead_carp.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the tip of the
lower jaw to the tip of the tail fin. Lengths below are `d`, units behind the tip of the jaw; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured from a photo of a fresh adult
exactly from the side and compared with two more: the body is 24 % of the total length deep, the gill cover
ends at 28 %, which is a third of the fish without its tail fin, the eye stands at 7 % and below the corner of the
mouth, the dorsal fin at 47 to 57 % and the anal fin at 60 to 72 %, and the pectoral fin reaches 46 %.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bighead_carp"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is not quite two millimetres of fish
EYE_DENSITY = 90
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The snout is blunt and very broad, the forehead rises
# evenly to a high shoulder, and the head is as wide as the trunk.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 2.040, 1.850, 0.430),
    (0.08, 2.130, 1.740, 0.490),
    (0.27, 2.370, 1.480, 0.600),
    (0.46, 2.490, 1.310, 0.680),
    (0.90, 2.640, 1.085, 0.800),
    (1.50, 2.850, 0.875, 0.900),
    (2.30, 3.100, 0.670, 0.975),
    (3.20, 3.260, 0.440, 1.000),
    (3.84, 3.300, 0.280, 1.000),
    (4.50, 3.315, 0.200, 0.990),
    (5.10, 3.310, 0.225, 0.965),
    (5.85, 3.260, 0.365, 0.900),
    (6.90, 3.060, 0.590, 0.760),
    (8.00, 2.810, 0.960, 0.570),
    (9.20, 2.555, 1.360, 0.350),
    (9.90, 2.490, 1.425, 0.250),
    (10.75, 2.460, 1.405, 0.170),
    (11.40, 2.460, 1.405, 0.080),
])
MOUTH_CORNER = 0.46
MOUTH_SLOPE = -0.64
JOINTS = (5.85, 9.20, 10.75)      # body | rear | tail | caudal fin
AXIS = 1.933                      # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Back and breast are broad and round; only
# from the pelvic fins to the vent does the belly run down to a keel.
BODY_SHAPE = [(0.34, 0.020), (0.64, 0.085), (0.85, 0.205), (0.965, 0.365), (1.00, 0.560), (0.86, 0.790), (0.50, 0.950)]
KEEL_SHAPE = [(0.32, 0.022), (0.62, 0.092), (0.84, 0.215), (0.96, 0.370), (1.00, 0.550), (0.80, 0.770), (0.37, 0.920)]
REAR_SHAPE = [(0.31, 0.025), (0.61, 0.100), (0.83, 0.225), (0.955, 0.380), (1.00, 0.550), (0.83, 0.760), (0.43, 0.920)]
TAIL_SHAPE = [(0.36, 0.035), (0.64, 0.120), (0.84, 0.240), (0.96, 0.375), (1.00, 0.525), (0.91, 0.700), (0.56, 0.895)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the point where the jaws meet, behind the head the widest: the texture is anchored there
STEP = (0.0, 0.0, 0.018, 0.036, 0.052, 0.068, 0.078, 0.050, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: the mouth is turned up, so the line falls towards its corner."""
    return 1.985 + d * MOUTH_SLOPE


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale * 0.94, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.42 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives four points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.93, m, z(d)),
                     (0.6 * w, m - 0.006, z(d)), (0.3 * w, m - 0.009, z(d)), (0, m - 0.009, z(d))])
    return rounded(ring, d, t)


def rounded(ring, d, far_edge):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above. What is swept back also
    sinks as the line of the mouth does, the more the nearer it is to the lips and the farther from `far_edge`, a height."""
    ring = np.array(ring, float)
    sweep = np.interp(d, [0.0, 0.46], [0.300, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    ring[:, 1] += sweep * MOUTH_SLOPE * np.clip((ring[:, 1] - far_edge) / (mouth(d) - far_edge), 0, 1)
    ring[:, 2] += sweep
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.38, 0.030), (0.72, 0.105), (0.93, 0.260), (1.0, 0.450), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    # The cheek leans in below the middle of the head: the eye, low on it, looks down.
    cheek = section([1.55, 1.55, 1.55, 1.55, 1.54, 1.50, 1.42, 1.30, 1.18], [(0.38, 0.026), (0.71, 0.095), (0.92, 0.235), (1.0, 0.45), (0.90, 0.845), (0.66, 0.935), (0.34, 0.985)])
    # The ring through the eye bends forehead and throat only; between the points 4 and 5 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.88, 0.82, 0.76], [(0.39, 0.026), (0.73, 0.095), (0.94, 0.240), (1.0, 0.45), (0.95, 0.80), (0.70, 0.92), (0.37, 0.975)])
    for k in (4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.92 - MOUTH_CORNER) / (1.52 - MOUTH_CORNER)
    cover = section([2.35, 2.35, 2.36, 2.38, 2.40, 2.36, 2.16, 1.90, 1.72], [(0.35, 0.024), (0.67, 0.092), (0.89, 0.220), (0.99, 0.400), (0.985, 0.690), (0.76, 0.875), (0.38, 0.965)])
    gill = section([3.05, 3.08, 3.20, 3.42, 3.60, 3.64, 3.22, 2.72, 2.35], [(0.33, 0.022), (0.64, 0.090), (0.87, 0.210), (0.98, 0.370), (1.0, 0.585), (0.86, 0.800), (0.44, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.97
    fork[:, 2] += (0.06, 0.13, 0.21, 0.27, 0.31, 0.32, 0.26, 0.16, 0.06)
    return [
        snout(0.080, [(0.50, 0.05), (0.82, 0.20), (0.94, 0.45), (0.99, 0.72)]),
        snout(0.270, [(0.42, 0.04), (0.75, 0.15), (0.94, 0.36), (1.0, 0.64)]),
        corner,
        eye,
        cheek,
        cover,
        gill,
        shoulder,
        section([4.40, 4.40, 4.40, 4.42, 4.46, 4.46, 4.40, 4.36, 4.30], BODY_SHAPE),
        section(5.10, BODY_SHAPE),
        section(JOINTS[0], KEEL_SHAPE),
        section(6.90, KEEL_SHAPE),
        section(8.00, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 10, 13, 14
EYE = dict(d=0.915, y=1.555, radius=0.170)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.25    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "dorsal": (404, 130), "anal": (296, 188), "pectoral": (2, 190), "pelvic": (124, 190),
          "eye": (206, 190), "jaw": (248, 190), "mouth": (274, 190), "gills": (284, 190)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 5.98, 7.28
ANAL_START, ANAL_END = 7.70, 9.17


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # III 7: three unbranched rays lean on each other in front, the last of them the longest; a hollow hind edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.07], np.linspace(DORSAL_START + 0.15, DORSAL_END, 8)])
    dorsal = lean(bases, [0.65, 1.22, 1.76, 1.66, 1.38, 1.13, 0.94, 0.80, 0.71, 0.66],
                  np.interp(np.arange(10), [0, 2, 9], [46, 49, 62]))
    # III 12 on a long base: high in front, hollowed, a low hem behind.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.06], np.linspace(ANAL_START + 0.13, ANAL_END, 14)])
    anal = lean(bases, [0.50, 0.94, 1.36, 1.33, 1.20, 1.06, 0.93, 0.82, 0.73, 0.66, 0.60, 0.56, 0.52, 0.49, 0.47, 0.45],
                np.interp(np.arange(16), [0, 2, 15], [36, 38, 62]), down=True)

    # Tail fin: deeply forked, both lobes pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [11.80, 11.88, 12.14, 12.43, 12.62, 12.75, LENGTH + 0.045, 12.66])
    wide = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [0, 0.12, 0.36, 0.66, 0.93, 1.16, 1.34, 1.41]) * np.where(spread < 0, 1.03, 0.98)
    caudal = [((10.78 + 0.10 * (1 - s), AXIS + 0.480 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 16):  # very long and pointed: it reaches far past the base of the pelvic fin
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.66, 0.96, 1.42, 1.94, 2.48, 2.86, 2.90])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-20, -7, 1]))
        base = np.array([0.03 * t, 0.150 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.36, 0.36), (1.62, 0.35), (1.62, 0.23), (1.54, 0.08), (1.41, -0.07), (1.24, -0.19), (1.05, -0.28), (0.86, -0.34), (0.66, -0.36)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.12, -0.12, 9), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 9], embed=0.15),
        "anal": Fin(anal, [0, 2, 5, 9, 15], embed=0.15),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=0.26),
        "pectoral": Fin(pectoral, [0, 3, 8, 15], embed=0.16),
        "pelvic": Fin(pelvic, [0, 3, 8], embed=0.14),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.770, 0.790, z(3.130)])
PECTORAL_ALONG = unit([0.30, -0.13, 0.94])
# It leans in at the top, so that the side one sees does not face the ground, where the game leaves it almost black.
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.330, 0.345, z(5.200)])
PELVIC_ALONG = unit([0.28, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.75, 0))
    body = model.bone("body", "root", (0, 1.75, z(4.10)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 1.640, z(0.520)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            # drawn in below the lip, so that the closed jaw covers it whichever way the game splits its bent quads
            tucked = [p * (0.80, 1, 1) + (0, 0.05, 0) if j > WIDEST else p for p, j in zip(points, (k, k, k + 1, k + 1))]
            mesh.add(tucked, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([8, 0, 1, 2], [8, 2, 3, 4], [8, 4, 5]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, 0.10 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.060):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.006, z(d)), *below], d, bot(d))
    chin = Loft([jaw_ring(0.000, 1.0, tongue=0.050), jaw_ring(0.210, 1.02, tongue=0.020), jaw_ring(0.515, 1.045) - (0, 0.014, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]

    def chin_axis(i):
        """The middle of the jaw between two of its rings: the mouth slopes, so its height changes along the jaw."""
        pair = np.array(chin.rings[i:i + 2])
        return 0.0, float((pair[..., 1].min(axis=1) + pair[..., 1].max(axis=1)).mean() / 2), float(pair[..., 2].mean())

    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            for corners in ((0, 1, 3), (1, 2, 3)):  # split by hand along the hollow, the same on both sides
                jaw.add([points[j] for j in corners], patch("mouth", 3), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=chin_axis(i), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][:, 0].max() + 1.5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(blunt(loft), corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0095)
    return model, parts


def blunt(loft):
    """The same skin for the view from afar, where a straight front closes the snout instead of the lips that are swept back."""
    plain = copy.copy(loft)
    plain.rings = [ring.copy() for ring in loft.rings]
    for ring, d in zip(plain.rings, (0.0, 0.27)):
        ring[:, 2] = z(d)
        ring[WIDEST:, 1] = mouth(d)
    front = plain.rings[0]
    front[:, 0] *= 0.30
    front[:WIDEST, 1] = mouth(0.0) + 0.45 * (front[:WIDEST, 1] - mouth(0.0))
    return plain


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 4), (CHEEK_RING, 4), (CHEEK_RING, 5), (CORNER_RING, 5))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    spot -= 0.028 * normal       # the cheek is a little bent there: sunk in, no edge of the socket stands off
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

    foot, rim, dome = circle(SOCKET, -0.040), circle(EYE_RIM, 0.030), circle(0.66, 0.054)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.045)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Painted lighter than the fish: a flank that faces east or west shows less than half of it.
BACK_TO_BELLY = ([0.00, 0.07, 0.14, 0.23, 0.33, 0.45, 0.58, 0.76, 0.90, 1.00],
                 [(62, 64, 64), (70, 72, 71), (92, 94, 91), (142, 144, 139), (192, 193, 185), (222, 223, 214), (234, 233, 219), (243, 240, 224), (249, 245, 228), (250, 246, 230)])
# On the head by the corners of the rings instead of by girth: crown 0, eye between 3 and 4, throat 7.
HEAD_TO_THROAT = ([0.0, 1.0, 1.7, 2.3, 2.9, 3.4, 4.0, 5.0, 7.0],
                  [(76, 77, 72), (87, 87, 78), (116, 113, 97), (160, 153, 126), (198, 190, 158), (222, 214, 184), (238, 231, 206), (248, 243, 226), (250, 247, 235)])
# The lateral line falls from the top of the gill cover and runs along the middle of the tail stalk.
LATERAL_LINE = ([3.20, 3.70, 4.20, 4.90, 5.80, 7.00, 8.30, 9.60, 10.75],
                [2.690, 2.290, 1.950, 1.810, 1.770, 1.860, 1.930, 1.950, 1.940])
FIRST_SCALE = 3.55                              # where the lateral line comes out from under the gill cover
COLUMN, ROW = 3, 3.0 / DENSITY                  # texels from scale to scale along the fish, units from row to row


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / ROW


def tones(field, xs, ys, edges, seed):
    """Turns a smooth field into flat tones, 0..1 in equal steps, one for each of the `edges`; single texels fray the borders."""
    frayed = field + 0.050 * (paintkit.cell_random(xs, ys, seed) - 0.5)
    return sum((frayed > edge).astype(float) for edge in edges) / len(edges)


def blotches(u, v, xs, ys):
    """The mark of the species: irregular dark clouds, darker towards their middle and drawn out along the body.
    `u` runs along the fish and `v` round it, both in units."""
    # bent coordinates, for otherwise the grid of the noise shows as bars
    a = u + 0.26 * (noise(u * 1.3, v * 1.6 + 40, 31) - 0.5) + 0.10 * (noise(u * 3.6, v * 4.2 + 40, 33) - 0.5)
    b = v + 0.16 * (noise(u * 1.4 + 60, v * 1.5 + 40, 32) - 0.5) + 0.07 * (noise(u * 3.4 + 60, v * 4.0 + 40, 34) - 0.5)
    field = (0.24 * noise(0.75 * a + 0.20 * b, 1.15 * b - 0.10 * a + 50, 21) + 0.40 * noise(2.5 * a + 0.9 * b + 20, 4.2 * b - 0.7 * a + 90, 22)
             + 0.36 * noise(5.2 * a - 1.8 * b + 90, 8.4 * b + 1.3 * a + 90, 23))
    return tones(field, xs, ys, (0.465, 0.525, 0.585), 35)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    k = np.interp(k, [0, 2, 3, 4, 8], [0, 2, 2.5, 3, 7])     # back 0, upper flank 3, the line of the jaws 4, belly 7
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    j = np.floor(row + 0.5)
    place = xs + (j % 2) * 1.5
    i, rim = np.floor(place / COLUMN), np.floor(place % COLUMN)
    chance = paintkit.cell_random(i, j + 60, 5)

    colour = ramp(t, *BACK_TO_BELLY)
    # large soft sheens: brassy yellow on the shoulder and along the flank, a cool one between them
    flank = step(0.16, 0.30, t) * step(0.95, 0.75, t)
    colour = mix(colour, (232, 208, 140), 0.32 * step(0.10, 0.24, t) * step(0.90, 0.42, t) * step(11.0, 7.0, d) * step(0.36, 0.78, noise(d * 0.7 + 1, t * 3, 8)))
    colour = mix(colour, (200, 212, 224), 0.42 * flank * step(0.42, 0.80, noise(d * 0.8 + 3, t * 4, 9)))
    reach = np.interp(t, [0.0, 0.10, 0.30, 0.60, 0.80, 0.93], [0.50, 0.85, 1.0, 0.90, 0.40, 0.0])
    colour = mix(colour, (72, 74, 74), 0.46 * blotches(d, row * ROW, xs, ys) * reach)
    # Tiny scales, about a hundred in a row on the fish: each is one bright spot with a slightly darker rim.
    net = np.interp(t, [0.0, 0.15, 0.4, 0.7, 0.9, 1.0], [0.14, 0.13, 0.10, 0.08, 0.05, 0.02])
    colour *= (1 + 0.75 * net * (chance - 0.5) - net * (rim == 0) + 0.35 * net * (rim == 1))[..., None]
    # lateral line: a fine row of dark pores
    on_line = (np.abs(row) < 0.5) & (d > FIRST_SCALE + 0.10) & (d < 10.85)
    colour = mix(colour, (116, 118, 112), on_line * (0.16 + 0.26 * (rim == 1)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.14, 0.30, 0.45, 0.58, 0.72, 0.84, 0.93, 1.0], [0.90, 0.97, 1.0, 1.02, 1.03, 1.0, 0.965, 0.94, 0.96, 1.0])[..., None]
    # the darker line where the fins stand on the body, and the slightly dusky stalk of the tail
    colour *= (1 - 0.18 * (t < 0.016) * (d > DORSAL_START) * (d < DORSAL_END) - 0.16 * step(0.965, 0.985, t) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - 0.10 * step(9.4, 10.6, d) - 0.12 * step(10.78, 10.92, d))[..., None]
    colour *= (1 - 0.20 * (ring > FIRST_CAUDAL) * (k > 4))[..., None]     # these facets look backwards and catch more light
    # shadow behind the gill cover, and the pale skin at the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 1.4) * (k < 6.6))[..., None]
    root = np.hypot((d - 3.22) / 0.17, (y - 0.80) / 0.22)
    colour = mix(colour, (222, 206, 176), 0.50 * step(1.05, 0.8, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


# Edges of the head's bones, seen from the side.
OPERCLE_FRONT = [(2.14, 2.92), (2.23, 2.45), (2.25, 1.92), (2.17, 1.45), (1.98, 1.10), (1.72, 0.88)]
OPERCLE_REAR = [(2.94, 3.00), (3.16, 2.60), (3.27, 2.20), (3.29, 1.84), (3.20, 1.38), (2.95, 1.02), (2.52, 0.75)]
CHEEK_FLOOR = [(0.70, 1.26), (1.00, 1.12), (1.40, 1.00), (1.80, 0.90), (2.15, 0.82), (2.52, 0.75)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark grey crown, a cheek clouded in grey and brass, a large grey gill cover and
    the dusky skin along its free edge. Mottling comes in clusters of 2 x 2 texels."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt = block(d), block(t)
    by = 3.3 - 3.2 * bt     # how far round the head, not the height: on the crown that hardly changes
    fleck = noise(bd * 4.4, bt * 14, 2)
    head = ramp(k + 0.35 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.07 * (fleck - 0.5))[..., None]
    sides = step(0.94, 0.86, t)     # on the level throat a height says nothing about the place
    line = lambda points: paintkit.polyline_distance(d, y, points)[0]
    front_at = np.interp(y, [p[1] for p in OPERCLE_FRONT[::-1]], [p[0] for p in OPERCLE_FRONT[::-1]])
    rear_at = np.interp(y, [p[1] for p in OPERCLE_REAR[::-1]], [p[0] for p in OPERCLE_REAR[::-1]])
    floor_at = np.interp(d, *zip(*CHEEK_FLOOR))
    front, rear, floor = line(OPERCLE_FRONT), line(OPERCLE_REAR), line(CHEEK_FLOOR)
    plate = (d > front_at) & (d < rear_at) & (y > floor_at) & (y < 2.98)
    membrane = (d >= rear_at) & (k > 1.0) & (k < 6.3) & (d > 2.52)
    cheek = (d <= front_at) & (d > 1.15) & (y > floor_at) & (y < 2.7)

    # brass on cheek and cover, then the grey clouds that run on from the flank over both
    brass = noise(bd * 1.9 + 1, by * 2.6, 4)
    head = mix(head, (222, 178, 92), 0.55 * step(2.85, 2.55, y) * step(1.05, 1.35, y) * step(1.50, 1.85, d) * step(2.32, 2.18, d) * sides * step(0.22, 0.60, brass))
    head = mix(head, (226, 216, 172), 0.45 * plate * sides * step(0.40, 0.75, noise(bd * 2.1 + 7, by * 2.1, 6)) * step(2.5, 2.1, y))
    round_head = 3.3 - 3.2 * t
    bend = 0.35 * (noise(d * 2.6, round_head * 2.6 + 20, 27) - 0.5)
    cloud = (0.55 * noise(d * 1.5 + bend + 4, round_head * 2.0 + bend + 3, 24) + 0.45 * noise(d * 3.6 + 2 * bend, round_head * 4.6 - 2 * bend, 25))
    high = step(1.35, 1.95, y) * sides * step(0.75, 1.15, d)
    head = mix(head, (86, 86, 80), 0.36 * high * tones(cloud, xs, ys, (0.46, 0.54, 0.62), 26))
    # relief: a light ridge in front of each groove, the plate darkening towards its edges
    head *= (1 - 0.14 * plate * sides * step(0.26, 0.03, np.minimum(front, rear)))[..., None]
    head = mix(head, (250, 242, 216), 0.38 * cheek * sides * step(0.12, 0.05, front) * step(2.55, 2.2, y))
    head = mix(head, (92, 86, 70), 0.68 * sides * (front < 0.020) * step(2.92, 2.75, y))
    head = mix(head, (150, 136, 108), 0.22 * sides * (floor < 0.016) * step(0.75, 1.1, d))
    head = mix(head, (128, 123, 114), 0.72 * membrane * sides)
    head = mix(head, (78, 72, 60), 0.60 * sides * (rear < 0.020) * (y < 2.95))
    head = mix(head, (78, 74, 64), 0.50 * membrane * (ring > GILL_RING - 0.055))

    # the socket's soft shade above and before the eye
    around = np.hypot(d - EYE["d"], y - EYE["y"])
    head *= (1 - 0.16 * step(0.36, 0.21, around) * step(-0.05, 0.10, y - EYE["y"]))[..., None]
    # The broad upper lip with a fold above it, painted by the corners of the rings, as they sweep back; a nostril high before the eye.
    front_part = ring < CORNER_RING + 0.02
    head = mix(head, (204, 186, 168), 0.70 * front_part * step(3.42, 3.52, k))
    head = mix(head, (92, 86, 74), 0.32 * front_part * step(3.30, 3.36, k) * step(3.52, 3.44, k))
    head = mix(head, (84, 64, 56), 0.85 * front_part * (k > 3.90) * (k < 4.3))
    head = mix(head, (46, 45, 42), 0.80 * (np.abs(d - 0.60) < 0.050) * (np.abs(y - 2.26) < 0.030))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.5, 3.0, 4.0], [(236, 206, 188), (238, 214, 198), (238, 230, 214), (242, 236, 222), (247, 243, 232)])
    colour = mix(colour, (240, 233, 212), step(0.30, 0.50, d))     # the lip fades into the cheek behind it
    colour = mix(colour, (170, 148, 124), 0.40 * (np.abs(k - 1.60) < 0.10) * step(0.10, 0.18, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 6, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.28 * step(0.36, 0.10, d))[..., None]      # the front looks up and forward, into the light
    return mix(colour, (140, 104, 90), 0.38 * (k < 1.08))


def paint_eye(attrs):
    """A dull silver iris, dusky above, a brassy ring around the large round pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.5, 0.0, 0.45, 0.9], [(240, 238, 226), (228, 226, 210), (198, 194, 172), (142, 138, 120), (92, 90, 80)])
    colour = mix(colour, (84, 80, 66), 0.50 * step(0.80, 0.95, radius))
    colour = np.where(((radius > 0.54) & (radius < 0.65))[..., None], (236, 218, 160), colour)
    colour = np.where((radius <= 0.54)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (74, 71, 60), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(226, 222, 206), (202, 196, 174), (148, 143, 122), (108, 104, 88)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.042), np.abs(b - 0.042)) < 0.0170)[..., None], (250, 250, 246), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.0130   # half the thickness of a drawn ray


def cut(m, dip=0.025):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# All fins are dark grey, darkest towards tip and hem.
GREY = [(182, 182, 172), (164, 165, 161), (138, 140, 141), (98, 100, 105)]


def paint_dorsal(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], GREY)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.16 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (66, 68, 70), THIN, 0.50, branch=0.62, first=3)
    colour = np.where(((m.ray < 0.0250) & (m.cell + m.across < 2.5))[..., None], (104, 106, 104), colour)
    return 0.92 * colour, cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(196, 194, 182), (170, 170, 164), (136, 137, 139), (94, 96, 102)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (70, 72, 76), 0.42 * (m.ray < 0.0118))
    colour = np.where(((m.ray < 0.0240) & (m.cell + m.across < 2.4))[..., None], (134, 134, 132), colour)
    return colour, cut(m, 0.03)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(210, 202, 184), (176, 172, 160), (136, 134, 130), (92, 92, 96)])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (96, 96, 98), THIN, 0.42, first=1)
    colour = np.where(((m.ray < 0.0245) & (m.cell == 0) & (m.across < 0.5))[..., None], (188, 182, 170), colour)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.68 * colour, cut(m, 0.05)


def paint_caudal(m):
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.88, 1.0], [(184, 182, 170), (170, 169, 162), (152, 152, 151), (124, 125, 129), (90, 92, 99)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (70, 72, 78), 0.40 * step(0.82, 0.98, outer))
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.26 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Its strong first ray is brownish, the rest grey with a dusky tip."""
    colour = ramp(m.along, [0.0, 0.15, 0.55, 0.85, 1.0], [(198, 180, 150), (178, 166, 142), (146, 142, 132), (108, 108, 107), (80, 81, 85)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = mix(colour, (104, 100, 90), 0.42 * (m.ray < THIN) * step(0.10, 0.25, m.along))
    colour = np.where(((m.ray < 0.0260) & (m.cell + m.across < 0.45))[..., None], (124, 106, 82), colour)
    return 0.82 * colour, cut(m, 0.015)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (172, 134, 122)), ("gills", (74, 64, 50))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.70 + 0.28 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, and the filter feeder pumps water through its gills.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 body lengths a second: one and a third tail beats, a wave that lives in the hind part.
    swim = animkit.Clip(0.76, 14)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 50), ("tail", 11.0, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 8, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.22, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 17.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 6, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 10))
    fold_dorsal(dart, 33, 0.10)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.75 + 0.58 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (2 + 3 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
