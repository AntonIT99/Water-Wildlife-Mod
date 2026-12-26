"""Yellowback fusilier (Caesio xanthonota): model, texture and animations.

    python tools/species/yellowback_fusilier.py            writes the three asset files
    python tools/species/yellowback_fusilier.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the snout to the
tips of the tail. The fish is described in hundredths of its total length, as measured on photographs, and
scaled at the end of `build`. `d` is the way behind the tip of the snout, `h` the height above the line
through the snout; `y` counts from the entity's origin. Proportions are those of a photograph of a living
fish exactly from the side, whose folded dorsal fin was taken off the height of the back: the scales end at
81 %, the tail is forked to 86 %, and the body is 24 % deep, 3.4 times in the length without the tail
fin. It is a slender spindle with a long head and a large eye. The two sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellowback_fusilier"
WIDTH, HEIGHT = 512, 256
UNIT = 0.0512       # a hundredth of the length, in units of the model
DENSITY = 4.4       # texels per hundredth: a texel is about 0.7 mm of fish
EYE_DENSITY = 7.0
AXIS = 16.4         # height of the snout, which lets the lower tip of the tail just touch the ground
STALK = AXIS + 0.6  # height of the middle of the tail


def z(d):
    return d - 50.0


# Outline of head and trunk: height of back and belly above the snout, half width.
OUTLINE = Profile(("top", "bot", "w"), [(d, AXIS + t, AXIS + b, w) for d, t, b, w in [
    (0.0, 0.5, -1.2, 0.95),
    (1.1, 1.7, -2.0, 1.50),
    (2.6, 2.9, -3.1, 2.15),
    (4.0, 3.8, -4.0, 2.65),
    (7.0, 5.5, -5.9, 3.55),
    (10.8, 7.4, -7.7, 4.35),
    (14.0, 8.8, -8.9, 4.85),
    (17.5, 10.0, -9.9, 5.25),
    (21.0, 11.0, -10.6, 5.55),
    (25.0, 11.8, -11.0, 5.80),
    (30.0, 12.3, -11.3, 5.90),
    (36.0, 12.4, -11.3, 5.85),
    (42.0, 12.0, -11.1, 5.65),
    (48.0, 11.2, -10.6, 5.30),
    (54.0, 10.0, -9.7, 4.75),
    (60.0, 8.5, -8.3, 4.00),
    (65.0, 7.0, -6.6, 3.25),
    (70.0, 5.4, -4.7, 2.50),
    (75.0, 4.2, -3.1, 1.80),
    (80.5, 4.0, -2.8, 1.15),
]])
MOUTH_CORNER = 4.0
JOINTS = (51.0, 69.0, 80.5)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the slender body its roundness under the game's one normal per face.
BODY_SHAPE = [(0.33, 0.030), (0.66, 0.120), (0.91, 0.290), (1.00, 0.50), (0.88, 0.73), (0.55, 0.930)]
REAR_SHAPE = [(0.38, 0.040), (0.72, 0.145), (0.93, 0.300), (1.00, 0.49), (0.88, 0.71), (0.54, 0.925)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.330), (1.00, 0.50), (0.94, 0.67), (0.62, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.18, 0.42, 0.62, 0.45, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet, sloping down to a corner in front of the eye."""
    return AXIS - 0.20 - 1.80 * np.asarray(d) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, float(mouth(d)), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.05, z(d)), (0.3 * w, m - 0.08, z(d)), (0, m - 0.08, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.6], [0.75, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.76, 0.060), (0.96, 0.135), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([17.6, 17.6, 17.5, 17.2, 17.0, 16.2, 14.4, 12.6], [(0.36, 0.025), (0.70, 0.085), (0.94, 0.195), (1.0, 0.64), (0.87, 0.82), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([10.4, 10.4, 10.4, 10.4, 10.4, 9.8, 8.8, 7.8], [(0.40, 0.02), (0.74, 0.070), (0.95, 0.17), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (10.4 - MOUTH_CORNER) / (17.1 - MOUTH_CORNER)
    gill = section([23.4, 23.4, 23.8, 24.3, 24.8, 24.0, 21.0, 16.8], [(0.35, 0.028), (0.67, 0.115), (0.89, 0.27), (1.0, 0.50), (0.89, 0.73), (0.55, 0.925)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, 0.35, 0)], axis=1)     # the trunk begins under the edge of the cover, which hides the joint from the side
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = STALK + (fork[:, 1] - STALK) * 0.96
    fork[:, 2] += (1.8, 2.2, 2.8, 3.3, 3.3, 2.8, 2.2, 1.8)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(1.1, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, top(0.7), z(0.7)), (0.72, top(0.7) - 0.07, z(0.8)), (1.22, top(0.7) - 0.30, z(0.95)), (1.47, mouth(1.1) + 0.80, z(1.15))]
    return [
        snout(0.3, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(2.6, [(0.44, 0.035), (0.79, 0.125), (0.97, 0.34)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([30.4, 30.4, 30.4, 30.4, 30.6, 30.8, 29.8, 28.0], BODY_SHAPE),
        section(36.5, BODY_SHAPE),
        section(43.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.5, REAR_SHAPE),
        section(64.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 14, 16
EYE = dict(d=10.3, y=AXIS + 0.85, radius=2.65)
SOCKET = 1.21    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (396, 2), "eye": (396, 184), "jaw": (448, 184), "mouth": (448, 226),
          "pectoral": (246, 156), "pelvic": (246, 204), "dorsal_1": (2, 156), "dorsal_2": (130, 154), "anal": (2, 204)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SPINES, SOFT = 10, 15           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [2.4, 4.4, 5.9, 6.3, 6.2, 5.9, 5.5, 5.1, 4.7, 4.4]
    soft = np.linspace(4.2, 2.9, SOFT)
    bases = np.concatenate([np.linspace(28.6, 49.6, SPINES), np.linspace(51.4, 71.0, SOFT)])
    return lean(bases, [*spines, *soft], np.interp(np.arange(SPINES + SOFT), [0, 2, 5, 10, 18, 24], [32, 40, 46, 54, 66, 78]))


def anal_rays():
    lengths = [1.4, 2.6, 3.5, 4.3, 4.4, 4.2, 4.0, 3.7, 3.5, 3.3, 3.1, 3.0, 2.9, 2.8, 2.8]
    bases = np.concatenate([[53.6, 54.8, 56.0], np.linspace(57.4, 71.0, 12)])
    return lean(bases, lengths, np.interp(np.arange(15), [0, 3, 14], [40, 48, 82]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail: two long, narrow, pointed lobes, the upper a little longer. The rays crowd towards their tips.
    spread = np.linspace(-1, 1, 21)
    away = np.abs(spread)
    far = np.interp(away, [0, 0.10, 0.30, 0.50, 0.70, 0.85, 0.95, 1.0], [86.6, 87.1, 88.8, 91.4, 94.8, 97.6, 99.5, 100.0]) - 1.3 * step(0.0, -1.0, spread)
    wide = np.sign(spread) * np.interp(away, [0, 0.10, 0.30, 0.50, 0.70, 0.85, 0.95, 1.0], [0, 1.7, 4.1, 7.0, 10.6, 13.6, 15.8, 16.9])
    caudal = [((81.4 + 0.8 * (1 - abs(t)), STALK + 3.4 * t), (d, STALK + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach three times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [3.8, 6.2, 9.8, 13.2, 16.4, 18.2, 17.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 0]))
        base = np.array([0.3 * t, 1.15 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.4, 2.3), (10.9, 1.6), (10.4, 0.4), (9.2, -0.7), (7.7, -1.6), (6.0, -2.1)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.9, -0.9, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    room = dict(pad=0.5, embed=1.2)
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPINES], **room),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1], **room),
        "anal": Fin(anal, [0, 3, 8, 14], **room),
        "caudal": Fin(caudal, [0, 1, 5, 15, 19, 20], pad=0.4, embed=2.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], **room),
        "pelvic": Fin(pelvic, [0, 2, 5], **room),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.30, AXIS - 4.9, z(26.0)])
PECTORAL_ALONG = unit([0.24, -0.10, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, AXIS - 10.3, z(29.6)])
PELVIC_ALONG = unit([0.26, -0.20, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.38, -0.92, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(4.2)) - 0.5, z(4.2)))
    model.bone("dorsal_fin_1", "body", (0, float(top(28.6)), z(28.6)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(53.6)), z(53.6)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    # The trunk's hidden front edge must not claim the texels of the gill cover above it.
    loft.flat[GILL_RING + 1][:, 0] = loft.flat[GILL_RING][:, 0]
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, AXIS + 5, z(3.0)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            # It shows the skin just behind it: a colour of its own would run over the flank as a dark hairline.
            behind = [loft.flat[GILL_RING + 1][j] + corner + (shift, 0) for j, shift in ((k, 1.5), (k, 2.5), (k + 1, 2.5), (k + 1, 1.5))]
            mesh.add(points, behind, outward=(0, 0, 1), island="skin", attrs=attrs, mirrored=True)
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
        sleeve = Loft([(ring - centre) * (0.82 if index == FIRST_REAR else 0.70, 0.88, 1) + centre - (0, 0, 2.3), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if index == FIRST_CAUDAL else None):  # back and belly of the slender stalk do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. It is a little longer than the upper one.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.05, z(d)), *below], d)
    chin = Loft([jaw_ring(0.05, 1.0, tongue=0.0) + (0, 0.05, 0), jaw_ring(1.1) + (0, 0.06, 0), jaw_ring(2.5),
                 jaw_ring(4.35, 1.015) - (0, 0.07, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            middle_d = float(np.mean([p[2] for p in points])) + 50
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(middle_d)) - 0.5, z(middle_d)), island="jaw", attrs=attrs, mirrored=side < 0)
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
    to_units(model)
    return model, parts


def to_units(model):
    """From hundredths of the length to units. The far skin shares some faces with the near one."""
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c) * UNIT for c in bone.pivot)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome whose slope is the rim of the socket, on the flat of the cheek and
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

    foot, dome = circle(SOCKET, -0.25), circle(0.84, 0.60)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.06, 0.45)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, in
# hundredths of the length; `h` is the height above the snout.

YELLOW = (255, 226, 34)
DEEP = (222, 178, 8)        # the same yellow at the edge of a scale and on the ridge of the back

# Lower edge of the yellow: from between the eyes along the upper flank, then down to the underside of the tail stalk.
YELLOW_LOW = [(6.5, 5.0), (9, 4.6), (13, 4.9), (18, 5.5), (23, 5.2), (30, 4.6), (40, 3.5), (50, 2.3), (60, 0.8), (65, -0.2), (69, -1.6), (73, -3.2), (77, -5.0)]
LATERAL = [(21, 4.9), (26, 6.2), (33, 7.0), (42, 6.7), (52, 5.4), (60, 3.7), (66, 2.1), (72, 1.0), (81, 0.6)]
SPOT = (26.3, -3.7)         # the black spot in the armpit of the pectoral fin
SCALE_LONG, SCALE_HIGH = 6, 4   # texels a scale takes


def along(d, table):
    at, value = zip(*table)
    return np.interp(d, at, value)


def scales(xs, ys):
    """The scales, on the grid of texels: column and row of each, the strength of its dark hind edge, and
    of the gleam in front of it."""
    row = ys // SCALE_HIGH
    shifted = xs + (row % 2) * (SCALE_LONG // 2)
    column = shifted // SCALE_LONG
    cx, cy = shifted % SCALE_LONG, ys % SCALE_HIGH
    corner = (cy == 0) | (cy == SCALE_HIGH - 1)
    rim = np.where(corner, ((cx == SCALE_LONG - 3) | (cx == SCALE_LONG - 2)) * 0.75, (cx == SCALE_LONG - 1) * 1.0)
    gleam = np.where(corner, (cx == SCALE_LONG - 4) * 0.6, ((cx == SCALE_LONG - 2) | (cx == SCALE_LONG - 3)) * 1.0)
    return column, row, rim, gleam


def yellow(d, h, xs, ys, column, row):
    """Strength 0..1 of the yellow. Its edge runs from scale to scale, each wholly or half yellow, and
    is softest on the smooth head."""
    scale_d = (column + 0.5 - (row % 2) * 0.5) * SCALE_LONG
    middle_d = d + (scale_d - xs) / DENSITY
    middle_h = h + (ys % SCALE_HIGH - 1.5) / DENSITY
    over = middle_h - along(middle_d, YELLOW_LOW) + 0.9 * (paintkit.cell_random(column, row, 41) - 0.5)
    width = np.interp(d, [7, 14, 22, 40, 66], [2.6, 1.8, 1.3, 0.9, 0.6])
    return np.round(step(-0.5, 0.5, over / width) * 4) / 4


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    h = y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    column, row, rim, gleam = scales(xs, ys)
    chance = paintkit.cell_random(column, row, 5)
    scaled = step(0.95, 0.86, t) * step(83, 81, d)

    # Below the yellow: a bright pale blue that thins out through silver into the rosy white of the
    # belly. `under` runs from the edge of the yellow, 0, to the keel, 1.
    cloud = noise(d * 0.13, t * 5, 21) - 0.5
    edge = along(d, YELLOW_LOW)
    under = np.clip((edge - h) / (edge + AXIS - bot(d)), 0, 1)
    level = under + 0.08 * cloud + 0.03 * (chance - 0.5)
    colour = ramp(level, [0.0, 0.14, 0.30, 0.46, 0.60, 0.76, 1.0],
                  [(88, 168, 252), (100, 180, 255), (130, 198, 255), (174, 216, 255), (214, 230, 253), (244, 232, 244), (255, 240, 244)])
    blue = step(0.72, 0.40, under)
    colour *= (1 - scaled * ((0.05 + 0.08 * blue) * rim + 0.05 * (chance - 0.5)))[..., None]
    colour = mix(colour, (214, 238, 255), scaled * gleam * (0.24 + 0.20 * cloud) * step(0.95, 0.75, under))
    colour = mix(colour, (255, 214, 226), 0.30 * step(0.55, 0.72, under) * step(1.0, 0.86, under) * step(22, 32, d))    # a rosy sheen low on the flank

    gold = ramp(t, [0.0, 0.08, 0.22, 1.0], [(238, 194, 10), (248, 210, 16), YELLOW, YELLOW])
    gold = mix(gold, (255, 212, 20), 0.5 * step(68, 80, d))      # warmer on the tail root
    gold = mix(gold, DEEP, scaled * (0.42 * rim + 0.18 * (chance - 0.5)))
    gold = mix(gold, (255, 236, 96), scaled * gleam * 0.28)
    share = yellow(d, h, xs, ys, column, row) * (ring > GILL_RING)
    # Half yellow scales are painted by way of a light green, not of the grey between the two colours.
    middle = mix(colour * np.array([1.06, 1.12, 0.74]), gold, share)
    colour = np.where((share > 0)[..., None], middle, colour)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.70, 0.82, 0.92, 1.0], [0.92, 0.96, 1.0, 1.0, 0.98, 0.985, 1.0])[..., None]
    # the lateral line, a fine dark arch
    lateral = (np.abs(h - along(d, LATERAL)) < 0.13) * step(24.5, 27, d) * step(80, 73, d)
    colour *= (1 - 0.24 * lateral)[..., None]
    # shadow behind the gill cover, and the black spot at the root of the pectoral fin
    colour *= (1 - 0.14 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 3.4) * (k < 6.5))[..., None]
    spot = np.hypot((d - SPOT[0]) / 1.75, (h - SPOT[1]) / 1.15)
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, colour, h, d, ring, t, xs, ys), colour)
    colour = mix(colour, (20, 22, 38), 0.95 * (spot < 1) * (h > -4.4) * (ring > GILL_RING))
    return paint_lips(colour, d, y, ring)


def paint_head(mask, trunk, h, d, ring, t, xs, ys):
    """Yellow from between the eyes on, a dull blue snout, a silvery cheek. Mottling comes in clusters
    of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 0.55, block(t) * 13, 2)
    snout_top = ramp(t, [0.0, 0.12, 0.30, 0.45], [(118, 136, 176), (130, 152, 198), (146, 178, 226), (156, 198, 250)])
    cheek = ramp(h, [-10, -7.5, -4.5, -1.5, 2.0, 5.0], [(255, 242, 246), (248, 240, 250), (226, 234, 252), (190, 216, 252), (140, 192, 252), (104, 172, 250)])
    head = mix(cheek, snout_top, step(-1.0, 1.4, h - np.interp(d, [0, 4, 10, 14], [-0.6, 0.6, 3.4, 5.0]) + 0.7 * (fleck - 0.5)) * step(15, 10, d))
    head *= (1 + 0.05 * (fleck - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # The yellow cap: smooth over the eyes, scaled from the nape on.
    column, row, rim, gleam = scales(xs, ys)
    nape = step(11.5, 15, d + 1.5 * (fleck - 0.5))
    cap = ramp(t, [0.0, 0.08, 0.24, 1.0], [(228, 186, 16), (242, 204, 22), (252, 220, 36), (252, 220, 36)])
    cap = mix(cap, (188, 164, 52), 0.55 * step(11.0, 7.0, d))      # it dims towards the snout
    cap = mix(cap, DEEP, nape * (0.42 * rim + 0.18 * (paintkit.cell_random(column, row, 5) - 0.5)))
    cap = mix(cap, (255, 236, 96), nape * gleam * 0.28)
    over = h - along(d, YELLOW_LOW) + 0.8 * (fleck - 0.5)
    share = np.round(step(-0.5, 0.5, over / np.interp(d, [7, 14, 24], [1.8, 1.5, 1.2])) * step(6.0, 8.6, d + 1.2 * (fleck - 0.5)) * 5) / 5
    head = np.where((share > 0)[..., None], mix(head * np.array([1.05, 1.08, 0.78]), cap, share), head)

    # The preopercle, a smooth crease, and the bone behind it.
    line, _ = paintkit.polyline_distance(d, h, [(17.0, 3.6), (17.8, 1.2), (18.0, -1.8), (17.6, -4.4), (16.2, -6.5), (13.4, -7.4), (10.6, -6.8)])
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place
    reach = np.interp(h, [-7.4, -6.5, -4.4, -1.8, 1.2, 3.6], [13.4, 16.2, 17.6, 18.0, 17.8, 17.0])
    head *= (1 - 0.07 * (d < reach) * (d > 7) * (h < 1.5) * sides * step(1.4, 0.2, line))[..., None]
    head = mix(head, (250, 252, 255), 0.45 * (d > reach) * (h < 2.4) * sides * step(0.2, 0.5, line) * step(1.8, 0.7, line))
    head = mix(head, (120, 142, 194), 0.45 * sides * (line < 0.17) * step(3.6, 1.2, h))
    # scales on cheek and gill cover
    plate = step(13.0, 15.0, d) * step(0.90, 0.80, t) * (over < -1) * (h > -7)
    head *= (1 - 0.06 * rim * plate)[..., None]
    head = mix(head, (248, 252, 255), 0.28 * gleam * plate)
    # the skin along the edge of the gill cover; folds of the throat
    head = mix(head, (244, 248, 255), 0.40 * (ring > GILL_RING - 0.10) * step(0.36, 0.52, t) * (t < 0.88))
    head *= (1 - 0.04 * step(0.88, 0.92, t) * step(8, 10, d) * ((t * 26) % 1 < 0.3))[..., None]
    for at in ((4.6, 2.5), (5.5, 3.0)):     # two nostrils in front of the eye
        head = mix(head, (48, 58, 104), 0.75 * (np.hypot(d - at[0], h - at[1]) < 0.18))
    return head


def paint_lips(colour, d, y, ring):
    """Pale lips that narrow towards the corner of the small mouth, and the fold above them."""
    cleft = mouth(d)
    height = np.interp(d, [0.8, 2.0, 3.3, 4.2], [0.65, 0.65, 0.55, 0.28])
    front = (y > cleft - 0.3) & (d < 4.3) & (ring < CORNER_RING + 0.12)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.24)
    colour = mix(colour, (202, 206, 232), 0.88 * lip)
    colour = mix(colour, (72, 92, 150), 0.42 * fold)
    return mix(colour, (92, 88, 126), 0.75 * (y > cleft - 0.5) * (y < cleft + 0.20) * (d < 4.5) * step(4.5, 3.9, d))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(204, 204, 234), (214, 214, 242), (228, 226, 250), (242, 234, 252), (252, 238, 249)])
    colour = mix(colour, (164, 160, 200), 0.42 * (np.abs(k - 1.62) < 0.13) * step(0.4, 1.0, d))      # fold under the lower lip
    colour *= (1 + 0.03 * (noise(d * 0.55, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.18 * step(1.2, 0.4, d))[..., None]     # the front of the lip looks forward and up, into the light
    return mix(colour, (124, 118, 154), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """Large black pupil in a bright ring, a silvery iris, darker above, and a pale blue socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.9], [(240, 244, 252), (222, 232, 248), (170, 194, 230), (104, 134, 186)])
    colour = np.where(((radius > 0.60) & (radius < 0.71))[..., None], ramp(up, [-0.6, 0.6], [(255, 252, 240), (236, 236, 226)]), colour)
    colour = np.where((radius <= 0.60)[..., None], (12, 12, 20), colour)
    colour = np.where((radius > 0.90)[..., None], (74, 98, 150), colour)
    rim = ramp(up, [-1.2, -0.4, 0.5, 1.2], [(226, 236, 252), (184, 212, 250), (116, 168, 232), (112, 142, 186)])
    colour = np.where((radius > 0.98)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.22)[..., None], (246, 248, 252), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


RAY = (228, 178, 14)


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: yellow, a little paler
    than the back, with a fine dusky edge."""
    soft = m.cell >= SPINES
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [(248, 208, 18), (252, 220, 34), (250, 224, 62), (234, 210, 66)])
    colour *= (1 + 0.05 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, RAY, 0.12, 0.45, first=SPINES), colour)
    colour = np.where(((m.ray < 0.20) & (place < SPINES - 0.5))[..., None], (255, 236, 136), colour)
    notch = np.interp(m.cell, [0, 6, SPINES], [0.22, 0.14, 0.04])   # the membrane falls away behind each spine
    limit = np.where(soft, 1 - 0.015 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (120, 100, 40), 0.55 * (m.along > limit - 0.075) * step(24, 17, place))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.12, 0.20)) & (m.along <= 1.0))


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(255, 236, 240), (252, 226, 234), (250, 234, 242), (250, 248, 255)])
    colour *= (1 + 0.04 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (226, 192, 210), 0.12, 0.50, 0.6, first=3)
    front = (m.ray < 0.20) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (255, 246, 250), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.015) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    """White, a breath of rose between the rays."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(255, 232, 238), (252, 224, 234), (248, 230, 242), (246, 246, 255)])
    colour *= (1 + 0.03 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (232, 186, 204), 0.13, 0.45, 0.6, first=1)
    colour = np.where(((m.ray < 0.24) & (m.cell == 0) & (m.across < 0.5))[..., None], (250, 250, 255), colour)
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m):
    """Yellow all over: warmer at the root and along the outer rays, no dark marks on the lobes."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.20, 0.6, 1.0], [(255, 214, 24), (255, 222, 34), (255, 228, 50), (252, 222, 42)])
    colour = mix(colour, (238, 184, 10), 0.35 * step(0.84, 1.0, outer))
    colour *= (1 + 0.05 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.13) & (outer < 0.93)
    colour = mix(colour, RAY, 0.42 * lines * step(0.10, 0.40, m.along))
    streak = (np.abs(m.across - 0.5) < 0.22) & (outer < 0.55)
    colour = mix(colour, (222, 172, 16), 0.45 * streak * step(0.25, 0.55, m.along) * step(0.55, 0.30, outer))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_pectoral(m):
    """Clear in life, here a pale silver; black only at the upper root, where it meets the spot on the flank."""
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(236, 222, 240), (240, 230, 246), (244, 234, 248), (252, 238, 246)])
    colour *= (1 + 0.03 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (208, 200, 230), 0.12, 0.55, branch=2)
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (206, 210, 240), colour)
    colour = mix(colour, (26, 28, 46), 0.92 * (m.along < 0.08) * (m.position < 0.28))
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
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
    for name, plain in (("mouth", (188, 122, 132)),):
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
    beyond[:LAYOUT["dorsal_1"][1] - 4, int(np.nonzero(mask)[1].max()) - 4:LAYOUT["caudal"][0]] = True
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
# Animations. Positions here are in units.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = (JOINTS[0] - 28.6) * UNIT
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Picking plankton in the open water above the reef: the pectoral fins scull in turn, the tail sways slowly.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 13 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    fold_dorsal(idle, 0.05, 0.02)
    clips["idle"] = idle

    # Cruising at two lengths a second, two and a half quick, even beats a second: the front half stays stiff,
    # the drive comes from the stalk and the large tail; the spines lie low and the pectoral fins rest near the body.
    swim = animkit.Clip(0.4, 12)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.8, 50), ("tail", 10.5, 105), ("caudal_fin", 17.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 2.5 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.13, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 10, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 10))
    fold_dorsal(dart, 0.21, 0.10)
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
    rest = 0.31 - AXIS * UNIT       # half the width of the fish above the ground
    flop.track("root", "position", lambda phase: (0, rest + 0.29 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 4 * max(0.0, curl(phase))), 0))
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
