"""Silver carp (Hypophthalmichthys molitrix): model, texture and animations.

    python tools/species/silver_carp.py            writes the three asset files
    python tools/species/silver_carp.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the tip of the
lower jaw to the tip of the tail fin. Lengths below are `d`, units behind the tip of the jaw; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured from a photo of a fresh adult
exactly from the side, with its fins spread, and compared with a second one: the body is 26 % of the total length
deep, the gill cover ends at 26 %, the dorsal fin stands at 45 to 56 % and the anal fin at 60 to 71 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "silver_carp"
WIDTH, HEIGHT = 512, 256
DENSITY = 42        # texels per unit: a texel is one and a half millimetres of fish
EYE_DENSITY = 98
LENGTH = 11.2


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The snout is blunt and rises steeply, the
# back is gently arched; the throat sinks evenly, for the head is as deep below the eye as above it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.720, 1.535, 0.230),
    (0.07, 1.810, 1.470, 0.290),
    (0.24, 2.050, 1.325, 0.395),
    (0.42, 2.210, 1.215, 0.480),
    (0.76, 2.385, 1.040, 0.550),
    (1.30, 2.610, 0.810, 0.635),
    (1.80, 2.765, 0.640, 0.705),
    (2.35, 2.920, 0.480, 0.770),
    (2.90, 3.030, 0.350, 0.790),
    (3.45, 3.090, 0.265, 0.795),
    (4.25, 3.130, 0.200, 0.790),
    (5.05, 3.105, 0.215, 0.745),
    (5.90, 2.940, 0.390, 0.645),
    (6.80, 2.745, 0.800, 0.490),
    (7.95, 2.450, 1.300, 0.300),
    (8.50, 2.345, 1.390, 0.215),
    (9.00, 2.310, 1.385, 0.150),
    (9.60, 2.310, 1.385, 0.070),
])
MOUTH_CORNER = 0.42
JOINTS = (5.05, 7.95, 9.00)       # body | rear | tail | caudal fin
AXIS = 1.848                      # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is broad and round, the belly
# runs down to a sharp keel from the throat to the vent.
BODY_SHAPE = [(0.31, 0.022), (0.61, 0.092), (0.83, 0.215), (0.955, 0.375), (1.00, 0.565), (0.83, 0.775), (0.41, 0.925)]
REAR_SHAPE = [(0.31, 0.025), (0.61, 0.100), (0.83, 0.225), (0.955, 0.380), (1.00, 0.550), (0.83, 0.760), (0.43, 0.920)]
TAIL_SHAPE = [(0.36, 0.035), (0.64, 0.120), (0.84, 0.240), (0.96, 0.375), (1.00, 0.525), (0.91, 0.700), (0.56, 0.895)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the point where the jaws meet, behind the head the widest: the texture is anchored there
STEP = (0.0, 0.0, 0.014, 0.028, 0.040, 0.055, 0.065, 0.040, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: the mouth is turned up, so the line falls towards its corner."""
    return 1.665 - d * (1.665 - 1.430) / MOUTH_CORNER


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
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.40], [0.200, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.38, 0.030), (0.72, 0.105), (0.93, 0.260), (1.0, 0.450), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    # The head is widest above the eye, and the cheek leans in below that: the eye looks down a little.
    cheek = section([1.34, 1.34, 1.34, 1.34, 1.32, 1.30, 1.24, 1.14, 1.04], [(0.36, 0.028), (0.69, 0.100), (0.92, 0.245), (1.0, 0.45), (0.975, 0.755), (0.68, 0.895), (0.34, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 4 and 5 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.76, 0.72, 0.68], [(0.37, 0.028), (0.71, 0.100), (0.93, 0.250), (1.0, 0.45), (0.975, 0.74), (0.72, 0.88), (0.37, 0.965)])
    for k in (4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.78 - MOUTH_CORNER) / (1.31 - MOUTH_CORNER)
    gill = section([2.32, 2.34, 2.44, 2.62, 2.80, 2.91, 2.64, 2.22, 1.88], [(0.32, 0.024), (0.62, 0.092), (0.86, 0.215), (0.97, 0.375), (1.0, 0.585), (0.86, 0.790), (0.42, 0.940)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.97
    fork[:, 2] += (0.06, 0.13, 0.21, 0.27, 0.31, 0.32, 0.26, 0.16, 0.06)
    return [
        snout(0.070, [(0.42, 0.06), (0.74, 0.22), (0.92, 0.46), (0.99, 0.72)]),
        snout(0.240, [(0.39, 0.04), (0.72, 0.15), (0.93, 0.36), (1.0, 0.64)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([3.55, 3.55, 3.55, 3.56, 3.58, 3.60, 3.55, 3.50, 3.45], BODY_SHAPE),
        section(4.25, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.90, REAR_SHAPE),
        section(6.80, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 12, 13
EYE = dict(d=0.785, y=1.560, radius=0.165)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.25    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "dorsal": (404, 130), "anal": (296, 188), "pectoral": (2, 190), "pelvic": (110, 190),
          "eye": (180, 190), "jaw": (232, 190), "mouth": (270, 190), "gills": (282, 190)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 5.07, 6.22
ANAL_START, ANAL_END = 6.74, 7.92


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
    dorsal = lean(bases, [0.60, 1.12, 1.58, 1.46, 1.18, 0.95, 0.79, 0.68, 0.61, 0.57],
                  np.interp(np.arange(10), [0, 2, 9], [40, 43, 60]))
    # III 13 on a long base: high in front, hollowed, a low hem behind.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.06], np.linspace(ANAL_START + 0.13, ANAL_END, 14)])
    anal = lean(bases, [0.42, 0.78, 1.08, 1.04, 0.92, 0.79, 0.68, 0.59, 0.52, 0.47, 0.43, 0.40, 0.375, 0.355, 0.34, 0.33],
                np.interp(np.arange(16), [0, 2, 15], [36, 38, 62]), down=True)

    # Tail fin: deeply forked, both lobes pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [10.04, 10.14, 10.40, 10.72, 10.95, 11.10, LENGTH + 0.045, 11.03])
    wide = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [0, 0.11, 0.35, 0.68, 0.96, 1.17, 1.30, 1.31]) * np.where(spread < 0, 1.03, 0.98)
    caudal = [((9.02 + 0.09 * (1 - s), AXIS + 0.450 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 16):  # long and pointed: it reaches the pelvic fin
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.58, 0.82, 1.18, 1.56, 1.92, 2.14, 2.12])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 2]))
        base = np.array([0.03 * t, 0.130 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.10, 0.30), (1.31, 0.29), (1.31, 0.19), (1.25, 0.07), (1.15, -0.05), (1.02, -0.15), (0.87, -0.23), (0.71, -0.28), (0.55, -0.30)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.105, -0.105, 9), pelvic_tips)]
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
PECTORAL_ORIGIN = np.array([0.585, 0.985, z(2.860)])
PECTORAL_ALONG = unit([0.30, -0.13, 0.94])
# It leans in at the top, so that the side one sees does not face the ground, where the game leaves it almost black.
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.235, 0.375, z(4.560)])
PELVIC_ALONG = unit([0.28, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.70, 0))
    body = model.bone("body", "root", (0, 1.70, z(3.50)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 1.400, z(0.470)))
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 8]):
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
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.006, z(d)), *below], d)
    chin = Loft([jaw_ring(0.000, 1.0, tongue=0.008), jaw_ring(0.170, 1.02), jaw_ring(0.470, 1.05) - (0, 0.014, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0095)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 4), (CHEEK_RING, 4), (CHEEK_RING, 5), (CORNER_RING, 5))])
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

    foot, rim, dome = circle(SOCKET, -0.014), circle(EYE_RIM, 0.026), circle(0.66, 0.054)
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
BACK_TO_BELLY = ([0.00, 0.06, 0.13, 0.21, 0.31, 0.42, 0.55, 0.75, 1.00],
                 [(74, 79, 68), (86, 92, 80), (116, 123, 112), (160, 167, 160), (201, 208, 205), (226, 231, 231), (240, 243, 243), (248, 249, 247), (250, 249, 244)])
# On the head by the corners of the rings instead of by girth: the dark crown ends above the eye.
HEAD_TO_THROAT = ([0.0, 1.0, 1.7, 2.25, 2.75, 3.2, 4.0, 5.2, 7.0],
                  [(68, 68, 50), (76, 75, 54), (100, 96, 68), (150, 142, 106), (206, 200, 172), (240, 238, 225), (249, 248, 241), (250, 249, 243), (250, 249, 244)])
# The lateral line curves far down behind the gill cover and rises to the middle of the tail stalk.
LATERAL_LINE = ([2.85, 3.20, 3.70, 4.30, 5.00, 5.80, 6.60, 7.40, 8.20, 9.00],
                [2.020, 1.760, 1.460, 1.270, 1.200, 1.270, 1.430, 1.620, 1.770, 1.848])
FIRST_SCALE = 2.88                              # where the lateral line starts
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
    # large soft sheens on the plain silver: a cool one behind the shoulder, a faint warm one above it
    flank = step(0.18, 0.32, t) * step(0.92, 0.75, t)
    colour = mix(colour, (196, 212, 230), 0.42 * flank * step(0.35, 0.8, noise(d * 0.9 + 3, t * 4, 9)))
    colour = mix(colour, (226, 218, 188), 0.30 * step(0.10, 0.22, t) * step(0.52, 0.34, t) * step(0.30, 0.75, noise(d * 0.8, t * 3, 8)))
    # Tiny scales, over a hundred in a row on the fish: each is one bright spot with a slightly darker rim.
    net = np.interp(t, [0.0, 0.15, 0.4, 0.7, 0.9, 1.0], [0.14, 0.12, 0.085, 0.065, 0.045, 0.02])
    colour *= (1 + 0.75 * net * (chance - 0.5) - net * (rim == 0) + 0.35 * net * (rim == 1))[..., None]
    # lateral line: a fine row of dark pores
    on_line = (np.abs(row) < 0.5) & (d > FIRST_SCALE + 0.10) & (d < 9.10)
    colour = mix(colour, (130, 136, 134), on_line * (0.14 + 0.24 * (rim == 1)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.14, 0.30, 0.45, 0.58, 0.72, 0.84, 0.93, 1.0], [0.88, 0.96, 1.0, 1.02, 1.03, 1.0, 0.965, 0.93, 0.955, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 1.5, t * 7, 1) - 0.5))[..., None]
    # the darker line where the fins stand on the body, and the slightly dusky stalk of the tail
    colour *= (1 - 0.18 * (t < 0.016) * (d > DORSAL_START) * (d < DORSAL_END) - 0.16 * step(0.965, 0.985, t) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - 0.08 * step(8.2, 9.0, d) - 0.12 * step(9.02, 9.14, d))[..., None]
    colour *= (1 - 0.20 * (ring > FIRST_CAUDAL) * (k > 4))[..., None]     # these facets look backwards and catch more light
    # shadow behind the gill cover, and the skin at the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.4) * (k < 6.6))[..., None]
    root = np.hypot((d - 2.88) / 0.15, (y - 0.985) / 0.20)
    colour = mix(colour, (214, 196, 170), 0.50 * step(1.05, 0.8, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


# Edges of the head's bones, seen from the side.
OPERCLE_FRONT = [(1.80, 2.26), (1.80, 1.95), (1.85, 1.62), (1.96, 1.30), (2.10, 1.02)]
OPERCLE_REAR = [(2.40, 2.55), (2.63, 2.20), (2.70, 1.86), (2.62, 1.48), (2.42, 1.17), (2.14, 0.94)]
CHEEK_FLOOR = [(0.62, 1.265), (0.90, 1.155), (1.30, 1.040), (1.70, 0.965), (2.14, 0.94)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive crown with brassy clouds, a silver cheek and gill cover, and the
    dusky skin along the free edge of the cover. Mottling comes in clusters of 2 x 2 texels."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 5, block(t) * 13, 2)
    head = ramp(k + 0.25 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.07 * (fleck - 0.5))[..., None]
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place
    line = lambda points: paintkit.polyline_distance(d, y, points)[0]
    front_at = np.interp(y, [p[1] for p in OPERCLE_FRONT[::-1]], [p[0] for p in OPERCLE_FRONT[::-1]])
    rear_at = np.interp(y, [p[1] for p in OPERCLE_REAR[::-1]], [p[0] for p in OPERCLE_REAR[::-1]])
    floor_at = np.interp(d, *zip(*CHEEK_FLOOR))
    front, rear, floor = line(OPERCLE_FRONT), line(OPERCLE_REAR), line(CHEEK_FLOOR)
    plate = (d > front_at) & (d < rear_at) & (y > floor_at) & (y < 2.52)
    membrane = (d >= rear_at) & (k > 1.2) & (k < 6.3) & (d > 2.10)
    cheek = (d <= front_at) & (d > 1.0) & (y > floor_at) & (y < 2.4)

    # brassy clouds between crown and cheek, and a cool silver plate below them
    cloud = noise(block(d) * 2.4 + 1, block(y) * 3.2, 4)
    gold = step(1.90, 2.12, y) * step(2.62, 2.40, y) * step(0.65, 1.05, d) * step(2.75, 2.45, d)
    head = mix(head, (204, 172, 104), 0.72 * gold * step(0.30, 0.60, cloud))
    head = mix(head, (110, 108, 82), 0.60 * step(1.05, 0.6, np.hypot((d - 1.82) / 0.30, (y - 2.36) / 0.22)))
    head = mix(head, (226, 230, 228), 0.75 * plate * sides * step(2.16, 1.98, y))
    head = mix(head, (232, 214, 164), 0.45 * step(1.0, 1.4, d) * (d < rear_at) * step(2.45, 2.15, y) * step(0.0, 0.1, y - floor_at) * sides * step(0.50, 0.80, noise(block(d) * 3.1 + 7, block(y) * 3.1, 6)))
    # relief: a light ridge in front of each groove, the plate darkening towards its edges
    head *= (1 - 0.13 * plate * sides * step(0.22, 0.03, np.minimum(front, rear)))[..., None]
    head = mix(head, (255, 252, 240), 0.55 * cheek * sides * step(0.10, 0.05, front) * step(2.14, 1.85, y))
    head = mix(head, (128, 118, 90), 0.62 * sides * (front < 0.017) * step(2.26, 2.14, y))
    head = mix(head, (176, 160, 124), 0.55 * sides * (floor < 0.017) * (d > 0.66))
    head = mix(head, (168, 153, 120), 0.72 * membrane * sides)
    head = mix(head, (96, 86, 62), 0.55 * sides * (rear < 0.017) * (y < 2.5))
    head = mix(head, (90, 82, 62), 0.50 * membrane * (ring > GILL_RING - 0.045))

    # the socket's soft shade above and before the eye
    around = np.hypot(d - EYE["d"], y - EYE["y"])
    head *= (1 - 0.16 * step(0.34, 0.20, around) * step(-0.05, 0.10, y - EYE["y"]))[..., None]
    # The thin upper lip with a fold above it, a nostril high before the eye.
    cleft = mouth(d)
    lip = (d < 0.47) & (y > cleft - 0.05) & (y < cleft + 0.085)
    head = mix(head, (226, 200, 174), 0.60 * lip)
    head = mix(head, (120, 104, 78), 0.55 * (d < 0.50) * (y >= cleft + 0.085) * (y < cleft + 0.112))
    head = mix(head, (120, 92, 76), 0.80 * (d < 0.45) * (y > cleft - 0.05) * (y < cleft + 0.012))
    head = mix(head, (62, 58, 44), 0.75 * (np.abs(d - 0.50) < 0.036) * (np.abs(y - 1.965) < 0.024))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.25, 1.5, 3.0, 4.0], [(236, 202, 180), (238, 212, 194), (246, 240, 230), (242, 237, 227), (247, 244, 236)])
    colour = mix(colour, (248, 246, 238), step(0.24, 0.42, d))     # the lip fades into the cheek behind it
    colour = mix(colour, (190, 170, 144), 0.35 * (np.abs(k - 1.60) < 0.10) * step(0.10, 0.18, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 6, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.34 * step(0.30, 0.10, d))[..., None]      # the front looks up and forward, into the light
    return mix(colour, (150, 112, 94), 0.35 * (k < 1.08))


def paint_eye(attrs):
    """A pale golden iris, dusky above, a bright ring around the round pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.5, 0.0, 0.45, 0.9], [(240, 234, 206), (238, 228, 188), (222, 206, 156), (180, 162, 112), (124, 112, 78)])
    colour = mix(colour, (104, 92, 60), 0.50 * step(0.78, 0.95, radius))
    colour = np.where(((radius > 0.46) & (radius < 0.58))[..., None], (255, 240, 186), colour)
    colour = np.where((radius <= 0.46)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (92, 86, 64), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(228, 222, 204), (206, 199, 174), (156, 150, 122), (120, 114, 88)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.036), np.abs(b - 0.036)) < 0.0155)[..., None], (250, 250, 246), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.0130   # half the thickness of a drawn ray


def cut(m, dip=0.025):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# All fins are plain grey, dusky towards tip and hem.
GREY = [(200, 202, 194), (186, 189, 186), (160, 163, 164), (116, 119, 124)]


def paint_dorsal(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], GREY)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.16 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (82, 84, 86), THIN, 0.50, branch=0.62, first=3)
    colour = np.where(((m.ray < 0.0250) & (m.cell + m.across < 2.5))[..., None], (104, 106, 104), colour)
    return 0.92 * colour, cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(214, 212, 204), (186, 187, 184), (150, 152, 154), (108, 110, 116)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (92, 94, 98), 0.42 * (m.ray < 0.0118))
    colour = np.where(((m.ray < 0.0240) & (m.cell + m.across < 2.4))[..., None], (134, 134, 132), colour)
    return colour, cut(m, 0.03)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(214, 206, 192), (178, 174, 166), (138, 137, 136), (98, 99, 104)])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (96, 96, 98), THIN, 0.42, first=1)
    colour = np.where(((m.ray < 0.0245) & (m.cell == 0) & (m.across < 0.5))[..., None], (188, 182, 170), colour)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.76 * colour, cut(m, 0.05)


def paint_caudal(m):
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.88, 1.0], [(206, 207, 198), (190, 192, 188), (174, 177, 178), (142, 145, 150), (102, 105, 112)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (90, 93, 98), 0.40 * step(0.82, 0.98, outer))
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.26 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Its strong first ray is brownish, the rest grey with a dusky tip."""
    colour = ramp(m.along, [0.0, 0.15, 0.55, 0.85, 1.0], [(196, 180, 152), (182, 174, 154), (156, 154, 146), (118, 119, 120), (90, 92, 96)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = mix(colour, (104, 100, 90), 0.42 * (m.ray < THIN) * step(0.10, 0.25, m.along))
    colour = np.where(((m.ray < 0.0260) & (m.cell + m.across < 0.45))[..., None], (124, 106, 82), colour)
    return 0.82 * colour, cut(m, 0.03)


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
    for name, plain in (("mouth", (206, 164, 146)), ("gills", (74, 64, 50))):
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

    # Cruising at 0.8 body lengths a second: one and a half tail beats, a wave that lives in the hind part.
    swim = animkit.Clip(0.68, 14)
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
    flop.track("root", "position", lambda phase: (0, -0.90 + 0.62 * max(0.0, -curl(phase)), 0))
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
