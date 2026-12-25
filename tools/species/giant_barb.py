"""Giant barb or Siamese giant carp (Catlocarpio siamensis): model, texture and animations.

    python tools/species/giant_barb.py            writes the three asset files
    python tools/species/giant_barb.py --layout   writes a texture that shows the layout instead

An adult of 120 cm total length at real size: 16 units to the block, so 19.2 units from the tip of the
lower jaw to the tips of the tail fin. Lengths below are `d`, units behind the tip of the jaw; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured from photographs of large fish held
or lying flat to the camera and compared with living ones in an aquarium: the head is a third of the length
without the tail fin, the body 31 % of the total length deep, the dorsal fin stands at 42 to 57 %, the
pelvic fins below its front, the anal fin at 69 to 75 %, and the scales end at 85 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "giant_barb"
WIDTH, HEIGHT = 512, 512
DENSITY = 29        # texels per unit: a texel is about two millimetres of fish, one scale about 10 x 14 texels
EYE_DENSITY = 58
LENGTH = 19.2
FAR_TOLERANCE = 0.0105


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width. The forehead is high and rounded, the head
# nearly as broad as the massive trunk, the throat as deep below the eye as the crown is high above it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 3.260, 2.620, 0.700),
    (0.14, 3.460, 2.300, 0.900),
    (0.30, 3.640, 2.060, 1.000),
    (0.60, 3.900, 1.810, 1.120),
    (1.35, 4.350, 1.440, 1.330),
    (2.04, 4.650, 1.180, 1.450),
    (2.90, 5.030, 0.900, 1.560),
    (4.00, 5.430, 0.630, 1.640),
    (5.40, 5.830, 0.390, 1.690),
    (6.70, 6.090, 0.250, 1.730),
    (8.00, 6.210, 0.200, 1.720),
    (9.50, 6.050, 0.260, 1.590),
    (11.00, 5.660, 0.550, 1.340),
    (12.30, 5.270, 1.030, 1.030),
    (13.40, 4.960, 1.600, 0.770),
    (14.50, 4.720, 2.060, 0.550),
    (15.30, 4.640, 2.180, 0.410),
    (16.10, 4.640, 2.180, 0.310),
    (17.00, 4.640, 2.180, 0.170),
])
MOUTH_CORNER = 1.35
JOINTS = (11.00, 14.50, 16.10)    # body | rear | tail | caudal fin
AXIS = 3.41                       # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A barrel: broad back, full flanks, round belly.
BODY_SHAPE = [(0.37, 0.026), (0.69, 0.105), (0.90, 0.240), (0.99, 0.400), (1.00, 0.585), (0.85, 0.795), (0.51, 0.952)]
REAR_SHAPE = [(0.37, 0.030), (0.69, 0.115), (0.90, 0.250), (0.99, 0.405), (1.00, 0.575), (0.84, 0.780), (0.49, 0.935)]
TAIL_SHAPE = [(0.42, 0.040), (0.72, 0.140), (0.91, 0.270), (0.99, 0.410), (1.00, 0.560), (0.86, 0.760), (0.50, 0.930)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the point where the jaws meet, behind the head the widest: the texture is anchored there
STEP = (0.0, 0.0, 0.030, 0.065, 0.100, 0.120, 0.120, 0.060, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: the wide mouth slants steeply down to its corner, in front of and below the eye."""
    return 3.080 - d * (3.080 - 2.200) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale * 0.97, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.44 * (m - b), z(d)), (0.55 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives four points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.95, m, z(d)),
                     (0.6 * w, m - 0.010, z(d)), (0.3 * w, m - 0.015, z(d)), (0, m - 0.015, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.20], [0.52, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.030), (0.74, 0.115), (0.93, 0.255), (1.0, 0.430), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([2.96, 2.96, 2.96, 2.94, 2.90, 2.86, 2.72, 2.50, 2.30], [(0.38, 0.028), (0.71, 0.110), (0.92, 0.255), (1.0, 0.450), (0.985, 0.735), (0.76, 0.890), (0.42, 0.968)])
    # The ring through the eye bends forehead and throat only; between the points 4 and 5 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([2.04, 2.04, 2.04, 2.04, 2.04, 2.04, 1.98, 1.88, 1.78], [(0.39, 0.028), (0.73, 0.112), (0.93, 0.255), (1.0, 0.45), (0.985, 0.72), (0.78, 0.88), (0.43, 0.965)])
    for k in (4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (2.04 - MOUTH_CORNER) / (2.88 - MOUTH_CORNER)
    opercle = section([3.90, 3.92, 3.98, 4.06, 4.14, 4.16, 3.86, 3.38, 3.00], [(0.37, 0.026), (0.70, 0.105), (0.92, 0.245), (1.01, 0.420), (1.02, 0.660), (0.83, 0.855), (0.45, 0.957)])
    gill = section([4.50, 4.56, 4.80, 5.14, 5.42, 5.54, 5.12, 4.34, 3.70], [(0.36, 0.024), (0.69, 0.098), (0.92, 0.225), (1.01, 0.390), (1.02, 0.600), (0.87, 0.805), (0.48, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.022, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.12, 0.28, 0.44, 0.56, 0.62, 0.62, 0.50, 0.30, 0.12)
    return [
        snout(0.10, [(0.45, 0.08), (0.78, 0.28), (0.93, 0.52), (0.98, 0.76)]),
        snout(0.28, [(0.43, 0.06), (0.76, 0.22), (0.92, 0.44), (0.98, 0.70)]),
        snout(0.62, [(0.40, 0.04), (0.74, 0.16), (0.93, 0.36), (1.0, 0.63)]),
        corner,
        eye,
        cheek,
        opercle,
        gill,
        shoulder,
        section([6.70, 6.70, 6.70, 6.74, 6.80, 6.80, 6.70, 6.56, 6.44], BODY_SHAPE),
        section(8.00, BODY_SHAPE),
        section(9.50, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(12.30, REAR_SHAPE),
        section(13.40, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(15.30, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 7, 12, 15, 17
EYE = dict(d=2.080, y=2.700, radius=0.245)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.30    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 256), "dorsal": (126, 256), "anal": (290, 256), "pectoral": (126, 380), "pelvic": (290, 380),
          "eye": (400, 256), "jaw": (400, 310), "mouth": (460, 256), "gills": (472, 256)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 8.00, 10.90
ANAL_START, ANAL_END = 13.25, 14.40


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three simple rays lean on each other in front, nine branched ones follow; the hind edge is hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.16], np.linspace(DORSAL_START + 0.36, DORSAL_END, 10)])
    dorsal = lean(bases, [0.75, 1.80, 2.86, 2.84, 2.58, 2.26, 1.98, 1.74, 1.54, 1.38, 1.27, 1.20],
                  np.interp(np.arange(12), [0, 2, 11], [44, 46, 62]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.10], np.linspace(ANAL_START + 0.22, ANAL_END, 6)])
    anal = lean(bases, [0.75, 1.70, 2.62, 2.60, 2.26, 1.86, 1.50, 1.20],
                np.interp(np.arange(8), [0, 2, 7], [38, 42, 58]), down=True)

    # Tail fin: large and deeply forked, with broad lobes.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [17.30, 17.56, 18.10, 18.62, 18.98, LENGTH + 0.03, 19.16, 18.84])
    wide = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [0, 0.28, 0.82, 1.48, 2.06, 2.52, 2.82, 2.92]) * np.where(spread < 0, 1.03, 1.0)
    caudal = [((16.16 + 0.20 * (1 - s), AXIS + 1.12 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [1.10, 1.50, 2.05, 2.60, 3.05, 3.25, 3.10])
        angle = np.radians(np.interp(t, [-1, -0.4, 0.4, 1], [-36, -17, -1, 6]))
        base = np.array([0.06 * t, 0.36 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 9):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [1.20, 1.65, 2.12, 2.50, 2.66, 2.54])
        angle = np.radians(np.interp(t, [-1, -0.4, 0.4, 1], [-34, -16, 0, 7]))
        base = np.array([0.04 * t, 0.28 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 3, 6, 11], pad=0.08, embed=0.28),
        "anal": Fin(anal, [0, 2, 3, 5, 7], pad=0.08, embed=0.28),
        "caudal": Fin(caudal, [0, 2, 5, 8, 12, 15, 18, 20], pad=0.08, embed=0.46),
        "pectoral": Fin(pectoral, [0, 2, 5, 9, 13], pad=0.07, embed=0.28),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], pad=0.07, embed=0.26),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.360, 1.260, z(5.36)])
PECTORAL_ALONG = unit([0.46, -0.40, 0.79])
PECTORAL_ACROSS = unit(np.cross([0.80, 0.60, 0.10], PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.780, 0.440, z(8.60)])
PELVIC_ALONG = unit([0.40, -0.52, 0.76])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 3.20, 0))
    body = model.bone("body", "root", (0, 3.20, z(6.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 2.10, z(1.50)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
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
            tucked = [p * (0.80, 1, 1) + (0, 0.08, 0) if j > WIDEST else p for p, j in zip(points, (k, k, k + 1, k + 1))]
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
        sleeve = Loft([(ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, 0.17 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a broad scoop of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.120):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.010, z(d)), *below], d)
    chin = Loft([jaw_ring(0.00, 1.0, tongue=0.03), jaw_ring(0.14, 1.02), jaw_ring(0.40, 1.03), jaw_ring(0.85, 1.03), jaw_ring(1.46, 1.04) - (0, 0.022, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    add_far_mouth(model, loft, corner, chin, chin_corner)
    return model, parts


def add_far_mouth(model, loft, corner, chin, chin_corner):
    """The pale scoop of the lower jaw marks this fish from afar too, so it stays there in a few faces, and the
    blunt front of the snout above it is closed."""
    head, jaw = model.far["body"], model.far["jaw"]
    first, second, last = 0, 2, len(chin.rings) - 1
    lip, side_of_chin, low = 1, 2, 4
    for side in (1, -1):
        for a, b in ((first, second), (second, last)):
            pair = np.array([chin.rings[a], chin.rings[b]])
            inside = (0, float((pair[..., 1].min(axis=1) + pair[..., 1].max(axis=1)).mean() / 2), float(pair[..., 2].mean()))
            for j, k in ((lip, side_of_chin), (side_of_chin, low)):
                corners = [(a, j), (b, j), (b, k), (a, k)]
                jaw.add([chin.rings[i][n] * (side, 1, 1) for i, n in corners], [chin.flat[i][n] + chin_corner for i, n in corners], inside=inside, island="jaw", mirrored=True)
        corners = [0, lip, side_of_chin, low]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + (1.5, 0) + chin_corner for j in corners], outward=(0, 0, -1), island="jaw", mirrored=True)
        tip = loft.rings[0]
        corners = [0, 3, WIDEST, POINTS - 1]
        head.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)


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

    foot, rim, dome = circle(SOCKET, -0.024), circle(EYE_RIM, 0.045), circle(0.66, 0.090)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.080)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# A scale from back to belly, in three tones: its dark base, the plate, its pale hind edge. A flank that faces
# east or west shows only half of what is painted, the back all of it, so the flank is painted brighter.
GIRTH = [0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.74, 0.88, 1.00]
BASE = [(40, 35, 37), (44, 38, 40), (56, 47, 49), (66, 52, 53), (72, 55, 55), (76, 58, 55), (88, 70, 64), (120, 104, 92), (150, 138, 124)]
PLATE = [(60, 53, 54), (68, 59, 60), (92, 78, 77), (128, 107, 102), (174, 146, 131), (190, 164, 143), (196, 175, 153), (184, 170, 152), (188, 176, 158)]
EDGE = [(86, 76, 73), (104, 92, 86), (146, 128, 115), (212, 188, 160), (243, 222, 188), (252, 235, 203), (250, 236, 210), (224, 212, 192), (212, 202, 184)]
# On the head by the corners of the rings instead of by girth: dark down to the eye, creamy white on cheek and throat.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 3.0, 4.0, 4.55, 5.0, 5.35, 6.0, 8.0],
                  [(56, 50, 54), (62, 55, 58), (82, 72, 75), (112, 98, 100), (136, 119, 118), (146, 128, 124), (166, 148, 138), (206, 192, 174), (222, 210, 192), (216, 205, 190)])
LATERAL_LINE = ([5.30, 6.80, 8.60, 10.60, 12.60, 14.40, 16.40],
                [3.560, 3.180, 2.980, 3.020, 3.200, 3.350, 3.410])
FIRST_SCALE = 5.30                              # where the lateral line starts
COLUMNS = ((12, 11), (12, 10), (8, 9))          # scales along it and their length in texels, shorter towards the tail
ROW = ([5.4, 8.0, 11.0, 14.0, 16.2], [0.480, 0.510, 0.450, 0.350, 0.310])   # distance of the rows of scales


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
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `size`, its length in texels, `v` its
    distance from the middle of the row, and the numbers of row and column. Scales are rounded behind and each
    covers the one after it. Their columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.select([place < COLUMNS[0][0], place < COLUMNS[0][0] + COLUMNS[1][0]], [COLUMNS[0][1], COLUMNS[1][1]], COLUMNS[-1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.9
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, size, v, j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, size, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    base, plate, edge = (ramp(t, GIRTH, tones) for tones in (BASE, PLATE, EDGE))
    # bronze and purple sheens that change slowly over the flank
    flank = step(0.12, 0.26, t) * step(0.95, 0.75, t)
    sheen = noise(d * 0.42 + 5, t * 3.2, 9)
    plate = mix(plate, plate * (1.13, 0.95, 0.80), flank * step(0.45, 0.80, sheen))
    plate = mix(plate, plate * (1.00, 0.91, 1.09), flank * step(0.50, 0.20, sheen))
    # Dark where the scale comes out from under the one before it; a pale shield behind, which ends in the
    # bright free edge. The dark bases join to the net that marks this fish.
    share = np.clip(rim / size, 0, 1)            # 0 at the free edge, 1 at the base
    colour = mix(plate, base, step(0.52, 0.72, share + 0.26 * step(0.22, 0.58, v)))
    colour = mix(colour, edge, 0.85 * step(0.50, 0.22, share) * step(0.56, 0.38, v))
    colour = mix(colour, base, 0.62 * step(0.42, 0.56, v))
    behind = (np.roll(j, 1, axis=1) != j) | (np.roll(i, 1, axis=1) != i)
    colour = mix(colour, base, 0.65 * (behind & np.roll(mask, 1, axis=1)))
    colour *= (1 + 0.16 * (chance - 0.5))[..., None]
    # lateral line: a short pale tube on each scale of its row
    colour = mix(colour, edge, 0.28 * (np.abs(row - j) < 0.07) * (j == 0) * (share > 0.30) * (share < 0.85))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.78, 0.90, 1.0], [0.86, 0.95, 1.0, 1.04, 1.04, 1.0, 0.94, 0.92, 0.96])[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.8, t * 6, 1) - 0.5))[..., None]
    # the stalk of the tail darkens into the fin
    colour = mix(colour, (84, 70, 70), 0.40 * step(15.0, 16.5, d))
    colour *= (1 - 0.25 * (t < 0.016) * (d > DORSAL_START) * (d < DORSAL_END) - 0.20 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and bare skin at the root of the pectoral fin
    colour *= (1 - 0.42 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 7.2))[..., None]
    root = np.hypot((d - 5.42) / 0.36, (y - 1.30) / 0.42)
    colour = mix(colour, (150, 122, 112), 0.55 * step(1.05, 0.8, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


# Edges of the head's bones, seen from the side.
PREOPERCLE = [(3.30, 4.05), (3.42, 3.50), (3.50, 2.90), (3.46, 2.30), (3.24, 1.78), (2.80, 1.40), (2.30, 1.26)]
OPERCLE_REAR = [(4.36, 4.98), (4.76, 4.52), (5.05, 3.75), (5.16, 2.75), (4.80, 1.78), (4.10, 1.14)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark crown, a creamy cheek below the eye, a bronze-grey gill cover with a
    pale hem. Mottling comes in clusters of 2 x 2 texels."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 2.6, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.10 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place
    line = lambda points: paintkit.polyline_distance(d, y, points)[0]
    at = lambda points: np.interp(y, [p[1] for p in points[::-1]], [p[0] for p in points[::-1]])
    crease, rear = line(PREOPERCLE), line(OPERCLE_REAR)
    plate = (d > at(PREOPERCLE)) & (d < at(OPERCLE_REAR)) & (y > 1.2) & (y < 4.9)
    membrane = (d >= at(OPERCLE_REAR)) & (k > 1.5) & (k < 7.3) & (d > 4.0)
    cheek = (d <= at(PREOPERCLE)) & (d > 1.35)

    # the gill cover: bronze grey, paler downwards, with a soft swelling in its middle
    cover = ramp(y + 0.25 * (fleck - 0.5), [1.2, 1.9, 2.8, 3.8, 4.8], [(196, 180, 158), (178, 157, 136), (156, 133, 118), (126, 108, 102), (90, 78, 80)])
    head = mix(head, cover, 0.85 * plate * sides * step(4.85, 4.10, y))
    head *= (1 + 0.12 * plate * sides * step(0.95, 0.15, np.hypot(d - 4.25, (y - 3.0) * 0.7)))[..., None]
    # The creamy cheek has a clear upper border from the corner of the mouth back to the preopercle.
    border = np.interp(d, [1.35, 1.80, 2.40, 3.00, 3.45], [2.16, 2.10, 2.12, 2.30, 2.60]) + 0.10 * (fleck - 0.5)
    head = mix(head, (236, 225, 206), 0.88 * cheek * sides * step(border + 0.05, border - 0.05, y))
    head = mix(head, (176, 158, 142), 0.45 * cheek * sides * step(1.62, 1.36, y))
    # dusky shade behind the eye, which sets it off, and a faint warm bloom on the forehead
    head *= (1 - 0.14 * cheek * step(0.75, 0.30, np.hypot(d - 2.75, (y - 2.80) * 1.2)))[..., None]
    head = mix(head, head * (1.04, 0.97, 1.00), step(3.2, 1.5, k))
    # relief: a light ridge before the crease of the preopercle, the crease itself, the seam below the cover
    head = mix(head, (232, 216, 194), 0.30 * cheek * sides * step(0.05, 0.09, crease) * step(0.22, 0.10, crease) * step(3.9, 3.2, y))
    head = mix(head, (64, 52, 54), 0.70 * sides * (crease < 0.032) * step(4.05, 3.6, y))
    head *= (1 - 0.18 * plate * sides * step(0.26, 0.03, crease))[..., None]
    seam = line([(3.36, 1.84), (4.00, 1.60), (4.70, 1.70)])
    head = mix(head, (104, 86, 80), 0.55 * (seam < 0.026) * sides)
    # the soft hem of the cover: a pale band with a dark edge
    head = mix(head, ramp(y, [1.0, 2.4, 3.8, 5.0], [(204, 194, 182), (186, 178, 172), (136, 126, 124), (74, 66, 68)]), 0.85 * membrane * sides)
    head = mix(head, (62, 52, 54), 0.70 * sides * (rear < 0.026) * (y < 4.95))
    head = mix(head, (70, 60, 64), 0.60 * membrane * (ring > GILL_RING - 0.055))

    # Upper lip: a thin dark rim over the pale lower jaw, a fold behind it, a nostril high before the eye.
    cleft = mouth(d)
    lip = (d < 1.45) & (y > cleft - 0.10) & (y < cleft + 0.17)
    head = mix(head, (184, 152, 144), 0.70 * lip)
    head = mix(head, (52, 44, 48), 0.60 * step(0.40, 0.65, d) * (d < 1.50) * (y >= cleft + 0.17) * (y < cleft + 0.225))
    head = mix(head, (92, 52, 50), 0.80 * (d < 1.36) * (y > cleft - 0.10) * (y < cleft + 0.040))
    nostril = np.hypot(d - 1.36, (y - 3.40) * 1.0)
    head = mix(head, (190, 178, 172), 0.75 * (nostril < 0.115))
    return mix(head, (30, 26, 28), 0.90 * (np.hypot(d - 1.38, y - 3.39) < 0.060))


def paint_jaw(attrs):
    """The thick pale lower lip shines out from afar; the chin is creamy with soft folds."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 1.7, 2.6, 4.0], [(250, 222, 212), (254, 238, 226), (244, 230, 212), (228, 214, 196), (218, 206, 190)])
    colour = mix(colour, (164, 136, 122), 0.50 * (np.abs(k - 1.62) < 0.10) * step(0.30, 0.55, d))
    colour = mix(colour, (184, 162, 146), 0.30 * (np.abs(k - 2.35) < 0.09) * step(0.60, 0.90, d))
    colour *= (1 + 0.06 * (noise(d * 3, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.07 * step(0.75, 1.30, d))[..., None]      # it fades into the cheek behind it
    return mix(colour, (150, 96, 92), 0.40 * (k < 1.07))


def paint_eye(attrs):
    """A silvery white iris around a round dark pupil, with one highlight, in a dusky socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.2, 0.9], [(240, 232, 214), (244, 238, 224), (224, 214, 200), (170, 156, 146)])
    colour = np.where(((radius > 0.48) & (radius < 0.58))[..., None], (226, 196, 142), colour)
    colour = np.where((radius <= 0.48)[..., None], (14, 13, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (74, 62, 64), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(178, 160, 150), (154, 137, 132), (122, 108, 106), (98, 86, 88)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.060), np.abs(b - 0.060)) < 0.026)[..., None], (250, 250, 248), colour)


THIN = 0.0185   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def cut(m, dip=0.018):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.005)


def dusky(m, seed, warmth=1.0, first=2, leading=2.4):
    """All fins are blackish brown with a reddish glow in the membranes, darker towards the hem."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(112, 90, 86), (118, 86, 80), (102, 74, 72), (70, 54, 58)])
    glow = step(0.35, 0.75, noise(m.position * 6, m.along * 2.4, seed + 20)) * step(0.05, 0.3, m.along) * step(1.0, 0.75, m.along)
    colour = mix(colour, (168, 98, 80), 0.34 * warmth * glow)
    colour *= (1 + 0.09 * (noise(m.position * 28, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (52, 41, 45), 0.34, branch=0.60, first=first)
    return np.where(((m.ray < 0.045) & (m.cell + m.across < leading))[..., None], (72, 58, 60), colour)


def paint_dorsal(m):
    return dusky(m, 7), cut(m)


def paint_anal(m):
    """The base of the hind rays is orange red."""
    colour = dusky(m, 11, 1.2)
    patch = step(0.30, 0.12, m.along + 0.10 * (noise(m.position * 9, m.along * 6, 41) - 0.5)) * step(0.12, 0.35, m.position)
    colour = mix(colour, (216, 100, 72), 0.80 * patch)
    return colour * 1.08, cut(m)


def paint_pelvic(m):
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.68 * dusky(m, 12, 1.0, first=1, leading=0.5), cut(m)


def paint_pectoral(m):
    return 0.68 * dusky(m, 14, 0.7, first=1, leading=0.5), cut(m)


def paint_caudal(m):
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.88, 1.0], [(122, 98, 92), (126, 94, 86), (116, 84, 78), (92, 68, 68), (70, 54, 58)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (170, 100, 80), 0.38 * step(0.35, 0.75, noise(m.position * 7, m.along * 2.2, 33)) * step(0.15, 0.4, m.along) * step(1.0, 0.8, m.along))
    colour = mix(colour, (62, 50, 54), 0.50 * step(0.84, 0.98, outer))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.22 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    return colour, cut(m, 0.02)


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
    for name, plain in (("mouth", (212, 160, 150)), ("gills", (44, 36, 38))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 4, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 1, int(np.nonzero(skin)[1].max()) - 5:] = True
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
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water: broad pectoral fins scull slowly in turn, the tail sways, and the mouth pumps water.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.7, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 11 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.09 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at half a body length a second: not quite one slow, heavy tail beat. The massive front stays
    # almost still, the wave takes in the hind half.
    swim = animkit.Clip(1.1, 16)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 5.0, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5, s * (6 + 4 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, three and a half beats a second, as fast as so large a fish can; fins folded and pressed on.
    dart = animkit.Clip(0.28, 10)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (15, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 30, 0.20)
    dart.hold("anal_fin", "position", (0, 0.14, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.7, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 0.90 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


FLOP_HEIGHT = 1.73 - 3.20   # rolled about a pivot at 3.20, the flank, 1.73 wide, comes to lie at 0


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
