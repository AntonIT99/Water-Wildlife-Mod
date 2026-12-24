"""Northern red snapper (Lutjanus campechanus): model, texture and animations.

    python tools/species/northern_red_snapper.py            writes the asset files, with a second texture for the young
    python tools/species/northern_red_snapper.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the tips
of the tail. The fish is described in hundredths of its total length, as measured on photographs, and
scaled at the end of `build`. `d` is the way behind the tip of the snout, `h` the height above the line
through the snout; `y` counts from the entity's origin. Outline and fins are measured on a living fish held
exactly from the side: the scales end at 81 %, the body is 31 % deep, deepest where the dorsal fin begins,
and forehead and snout are one long, almost straight slope. The tail is only slightly forked. The two sexes look alike.
The young, up to about 35 cm, are paler and have a dark spot on the back, below the first soft rays of the dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "northern_red_snapper"
WIDTH, HEIGHT = 512, 256
UNIT = 0.08         # a hundredth of the length, in units of the model
DENSITY = 4.5       # texels per hundredth: a texel is about 1.1 mm of fish
EYE_DENSITY = 7.0
AXIS = 14.0         # height of the snout, which leaves the belly at 0.2 units
STALK = AXIS + 2.0  # height of the middle of the tail


def z(d):
    return d - 50.0


# Outline of head and trunk: height of back and belly above the snout, half width.
OUTLINE = Profile(("top", "bot", "w"), [(d, AXIS + t, AXIS + b, w) for d, t, b, w in [
    (0.0, 2.3, -1.9, 1.60),
    (1.5, 3.8, -2.9, 2.65),
    (4.5, 6.4, -4.7, 3.85),
    (9.0, 9.9, -6.9, 5.00),
    (12.0, 12.1, -7.95, 5.50),
    (15.0, 14.1, -8.8, 5.95),
    (20.0, 16.9, -9.9, 6.55),
    (25.0, 18.8, -10.6, 7.00),
    (30.0, 19.9, -11.15, 7.25),
    (34.0, 20.2, -11.45, 7.25),
    (39.0, 20.0, -11.5, 7.10),
    (44.0, 19.4, -11.3, 6.80),
    (49.0, 18.2, -10.7, 6.35),
    (53.5, 16.7, -9.7, 5.75),
    (58.0, 14.8, -8.1, 5.00),
    (62.0, 12.8, -6.3, 4.25),
    (66.0, 10.8, -4.6, 3.55),
    (70.5, 8.6, -3.3, 2.85),
    (75.5, 7.1, -2.85, 2.20),
    (80.5, 6.9, -3.1, 1.45),
]])
MOUTH_CORNER = 9.0
JOINTS = (53.5, 70.5, 80.5)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.30, 0.030), (0.63, 0.125), (0.90, 0.285), (1.00, 0.53), (0.89, 0.75), (0.56, 0.940)]
REAR_SHAPE = [(0.35, 0.040), (0.68, 0.145), (0.92, 0.310), (1.00, 0.51), (0.89, 0.72), (0.55, 0.925)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.330), (1.00, 0.50), (0.94, 0.67), (0.62, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.25, 0.55, 0.80, 0.55, 0.0)  # how far the gill cover stands out from the shoulder
GAPE = 30           # degrees the lower jaw drops when the fish snaps at prey


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet, sloping down to a corner in front of the eye."""
    return AXIS - 0.30 - 3.00 * np.asarray(d) / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, 2.2], [0.75, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.34, 0.012), (0.63, 0.042), (0.84, 0.100), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Behind the cheek the preopercle ends in an almost upright edge.
    cheek = section([19.8, 19.8, 19.8, 19.7, 19.6, 18.8, 16.6, 14.0], [(0.31, 0.018), (0.60, 0.070), (0.86, 0.178), (1.0, 0.66), (0.88, 0.83), (0.53, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([13.6, 13.6, 13.6, 13.6, 13.6, 13.0, 12.0, 11.0], [(0.33, 0.014), (0.61, 0.052), (0.85, 0.13), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (13.6 - MOUTH_CORNER) / (19.65 - MOUTH_CORNER)
    gill = section([24.6, 24.8, 25.6, 27.6, 29.2, 28.0, 24.0, 19.0], [(0.30, 0.026), (0.62, 0.115), (0.88, 0.252), (1.0, 0.54), (0.90, 0.75), (0.56, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, 0.35, 0)], axis=1)     # the trunk begins under the edge of the cover, which hides the joint from the side
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = STALK + (fork[:, 1] - STALK) * 0.96
    fork[:, 2] += (1.8, 2.2, 2.9, 3.5, 3.5, 2.9, 2.2, 1.8)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(1.6, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, top(1.0), z(1.0)), (1.15, top(1.0) - 0.12, z(1.1)), (2.05, top(1.0) - 0.50, z(1.35)), (2.60, mouth(1.6) + 1.45, z(1.7))]
    return [
        snout(0.45, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(4.6, [(0.38, 0.025), (0.70, 0.095), (0.92, 0.29)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([36.0, 36.0, 36.0, 36.2, 36.6, 36.6, 35.6, 34.0], BODY_SHAPE),
        section(45.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=12.4, y=AXIS + 6.95, radius=2.20)
SOCKET = 1.22    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (402, 2), "eye": (468, 150), "jaw": (404, 128), "mouth": (500, 128),
          "pectoral": (140, 198), "pelvic": (278, 200), "dorsal_1": (2, 184), "dorsal_2": (294, 131), "anal": (410, 194)}
PATCH = 6  # side of the plain patches for the inside of the mouth
TOOTH = (506, 128)

SPINES, SOFT = 10, 14           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Low first spines, the fourth the longest; the soft part is a little higher and ends in an angle."""
    spines = [3.0, 5.0, 6.4, 6.9, 6.8, 6.6, 6.3, 6.1, 5.9, 5.9]
    soft = [6.1, 6.2, 6.3, 6.4, 6.6, 6.8, 7.0, 7.3, 7.6, 7.9, 8.1, 7.6, 6.2, 5.0]
    bases = np.concatenate([np.linspace(31.0, 52.6, SPINES), np.linspace(54.3, 70.0, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 5, 10, 18, 21, 23], [28, 36, 41, 47, 54, 62, 74]))


def anal_rays():
    """Angular: the middle rays run out into a point, which tells this snapper from its relatives."""
    lengths = [2.4, 4.3, 5.8, 7.8, 9.8, 11.4, 12.0, 10.0, 7.8, 6.2, 5.2, 4.6]
    bases = np.concatenate([[56.6, 57.8, 59.0], np.linspace(60.2, 69.2, 9)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 3, 6, 11], [34, 38, 41, 72]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail: broad, its hind edge only a shallow curve between two pointed corners.
    spread = np.linspace(-1, 1, 21)
    away = np.abs(spread)
    far = np.interp(away, [0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0], [94.6, 94.7, 95.3, 96.4, 98.0, 99.4, 100.0])
    wide = np.sign(spread) * np.interp(away, [0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0], [0, 1.9, 4.5, 7.1, 9.7, 11.6, 12.6])
    caudal = [((81.6 + 0.8 * (1 - abs(t)), STALK + 4.75 * t), (d, STALK + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long and pointed: the upper rays reach the level of the anal fin
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.5, 8.5, 12.5, 17.0, 21.5, 25.3, 28.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -12, -1]))
        base = np.array([0.35 * t, 1.6 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(13.8, 3.6), (16.4, 2.6), (15.4, 0.7), (13.5, -1.1), (11.2, -2.5), (8.6, -3.4)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    room = dict(pad=0.5, embed=1.4)
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPINES], **room),
        "dorsal_2": Fin(second, [0, 5, 9, 11, 13, len(second) - 1], **room),
        "anal": Fin(anal, [0, 3, 6, 8, 11], **room),
        "caudal": Fin(caudal, [0, 1, 6, 14, 19, 20], pad=0.4, embed=2.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], **room),
        "pelvic": Fin(pelvic, [0, 2, 5], **room),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.35, AXIS - 3.6, z(29.6)])
PECTORAL_ALONG = unit([0.24, -0.13, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3, AXIS - 9.6, z(32.6)])
PELVIC_ALONG = unit([0.28, -0.13, 0.94])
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
    body = model.bone("body", "root", (0, AXIS, z(37)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(9.3)) - 0.7, z(9.3)))
    model.bone("dorsal_fin_1", "body", (0, float(top(31.0)), z(31.0)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(56.6)), z(56.6)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, AXIS + 6, z(6.0)), island="mouth")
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
        sleeve = Loft([(ring - centre) * ({FIRST_REAR: 0.94, FIRST_TAIL: 0.85, FIRST_CAUDAL: 0.70}[index], 0.94 if index == FIRST_REAR else 0.88, 1) + centre - (0, 0, 2.3), ring], DENSITY, anchor=WIDEST)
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
    chin = Loft([jaw_ring(0.2, 1.0, tongue=0.0) + (0, 0.06, 0), jaw_ring(1.7) + (0, 0.08, 0), jaw_ring(4.8),
                 jaw_ring(9.5, 1.015) - (0, 0.07, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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

    # Two canine teeth a side hang from the upper jaw; the closed mouth hides them.
    for side in (1, -1):
        for d, share, long in ((2.0, 0.80, 0.85), (3.7, 0.86, 0.6)):
            x, y = share * float(half_width(d)), float(mouth(d))
            body.add([(side * x, y, z(d - 0.3)), (side * x, y, z(d + 0.3)), (side * x * 0.97, y - long, z(d + 0.1))],
                     [(TOOTH[0] + 1.5, TOOTH[1] + 1.5), (TOOTH[0] + 4.5, TOOTH[1] + 1.5), (TOOTH[0] + 3, TOOTH[1] + 4.5)], outward=(side, 0, 0), island="tooth", mirrored=True)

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

# From the middle of the back to the middle of the belly. The game gives a flank half the light, so the
# pale lower half is painted lighter than it looks.
TRUNK = ([0.00, 0.06, 0.16, 0.30, 0.44, 0.58, 0.70, 0.82, 1.00],
         [(174, 42, 34), (196, 52, 40), (220, 70, 54), (244, 98, 78), (252, 130, 110), (255, 164, 146), (255, 192, 179), (255, 214, 206), (255, 234, 231)])
NET = (166, 38, 32)         # the hind edges of the scales, which draw a net over back and flank
SCARLET = (250, 92, 66)     # the bare skin of the head
LATERAL_LINE = ([27, 32, 38, 45, 53, 60, 66, 72, 81], [11.2, 12.7, 13.0, 12.3, 10.4, 7.9, 5.6, 3.7, 2.4])
SCALE_LONG, SCALE_HIGH = 6, 4   # texels a scale takes


def scales(xs, ys, slant):
    """The scales, on the grid of texels: column and row of each, the strength of its dark hind edge, and its pale
    middle. `slant` marks the texels above the lateral line, where the rows climb obliquely towards the back."""
    lifted = np.where(slant, ys + xs // 3, ys)
    row = lifted // SCALE_HIGH
    shifted = xs + (row % 2) * (SCALE_LONG // 2)
    column = shifted // SCALE_LONG
    cx, cy = shifted % SCALE_LONG, lifted % SCALE_HIGH
    corner = (cy == 0) | (cy == SCALE_HIGH - 1)
    rim = np.where(corner, ((cx == SCALE_LONG - 3) | (cx == SCALE_LONG - 2)) * 0.8, (cx == SCALE_LONG - 1) * 1.0)
    return column, row, rim, (cx >= 1) & (cx <= 3) & ~corner


YOUNG_SPOT = (57.5, 9.3, 3.5, 2.9)     # its middle and its half length and height


def paint_young(attrs, colour):
    """Silvery flanks and the dark spot, which lies mostly above the lateral line."""
    h, d, ring, t = attrs[..., 1] - AXIS, attrs[..., 2] + 50, attrs[..., 4], attrs[..., 5]
    body = step(GILL_RING, GILL_RING + 1.0, ring) * step(80, 72, d)
    colour = mix(colour, (250, 206, 200), body * np.interp(t, [0.0, 0.15, 0.45, 0.8], [0.12, 0.26, 0.42, 0.30]))
    away = np.hypot((d - YOUNG_SPOT[0]) / YOUNG_SPOT[2], (h - YOUNG_SPOT[1]) / YOUNG_SPOT[3]) + 0.16 * (noise(d * 0.9, h * 0.9, 21) - 0.5)
    return mix(colour, (46, 24, 28), 0.90 * step(1.12, 0.78, away))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    h = y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    line = np.interp(d, *LATERAL_LINE)
    column, row, rim, middle = scales(xs, ys, (h > line) | (t < 0.2))
    chance = paintkit.cell_random(column, row, 5)
    scaled = step(0.97, 0.88, t) * step(82, 80, d)

    # The red goes deeper on the nape and along the dorsal fin, paler over the belly, in uneven clouds.
    place = t + 0.05 * (noise(d * 0.16, t * 5, 8) - 0.5) + np.interp(d, [30, 45, 66, 76], [0.0, 0.0, -0.05, -0.12])
    colour = ramp(np.clip(place, 0, 1), *TRUNK)
    colour *= (1 + scaled * 0.07 * (chance - 0.5))[..., None]
    colour = mix(colour, NET, scaled * rim * np.interp(t, [0.0, 0.25, 0.55, 0.72, 0.9], [0.40, 0.44, 0.34, 0.16, 0.03]))
    colour = mix(colour, (255, 214, 204), scaled * middle * np.interp(t, [0.0, 0.10, 0.28, 0.55, 0.75], [0.05, 0.16, 0.40, 0.42, 0.22]) * (0.7 + 0.6 * chance))
    # broken rosy lines along the rows of the lower flank, and silver between them
    rosy = (row % 2 == 0) & (h < line - 5)
    colour = mix(colour, (246, 140, 124), 0.26 * rosy * step(0.52, 0.62, t) * step(0.86, 0.74, t) * step(30, 34, d))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.70, 0.82, 0.92, 1.0], [0.88, 0.94, 1.0, 1.0, 0.975, 0.985, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 0.25, t * 7, 1) - 0.5))[..., None]
    # the lateral line, a fine dark arch along the back
    colour *= (1 - 0.20 * (np.abs(h - line) < 0.12) * (d > 28) * (d < 80))[..., None]
    # a dark seam where the dorsal fin stands on the back
    colour *= (1 - 0.18 * (t < 0.016) * (d > 31) * (d < 70))[..., None]
    # the stalk turns into the red of the tail
    colour = mix(colour, (240, 88, 64), 0.95 * step(72, 81.5, d) * step(1.0, 0.72, t) + 0.95 * step(76, 81.5, d) * step(0.72, 1.0, t))
    # shadow behind the gill cover, and the scarlet root of the pectoral fin with its dark axil
    colour *= (1 - 0.20 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 3.0) * (k < 6.5))[..., None]
    colour = mix(colour, (226, 84, 64), 0.80 * step(1.05, 0.80, np.hypot((d - 30.0) / 1.7, (h + 3.4) / 2.1)))
    colour = mix(colour, (134, 30, 32), 0.70 * step(1.1, 0.8, np.hypot((d - 30.6) / 1.3, (h + 1.35) / 0.42)))
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, colour, h, d, k, ring, t, xs, ys), colour)
    return paint_lips(colour, d, y, ring)


def paint_head(mask, trunk, h, d, k, ring, t, xs, ys):
    """Bare scarlet forehead and snout, a cheek with a silvery sheen, a white throat. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 0.55, block(t) * 13, 2)
    crown = ramp(t, [0.0, 0.08, 0.20, 0.36, 0.50], [(178, 40, 34), (196, 48, 38), (230, 70, 50), SCARLET, (254, 114, 88)])
    crown = mix(crown, trunk, 0.9 * step(19.5, 23.5, d + 2.0 * (fleck - 0.5)) * step(0.34, 0.26, t))        # the scales begin on the nape
    cheek = ramp(h, [-9.5, -7.0, -4.5, -1.5, 2.5, 6.0], [(255, 246, 249), (255, 236, 238), (255, 208, 200), (255, 172, 156), (255, 138, 114), (252, 106, 80)])
    edge = np.interp(d, [0, 5, 10, 20, 28], [0.8, 1.5, 2.6, 4.2, 5.0])
    head = mix(cheek, crown, step(-1.8, 1.8, h - edge + 1.4 * (fleck - 0.5)))
    head *= (1 + 0.06 * (fleck - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place

    # Silvery sheen below the eye and on the gill cover.
    sheen = np.round(step(0.50, 0.78, noise(block(d) * 0.42, block(h) * 0.50, 4)) * 3) / 3
    head = mix(head, (255, 226, 222), 0.20 * sheen * sides * step(6.0, 3.0, h) * step(8, 11, d))
    # The orbit: a darker hollow in front of and below the eye.
    away = np.hypot(block(d) - EYE["d"], block(h) + AXIS - EYE["y"]) / EYE["radius"]
    head = mix(head, (204, 52, 42), 0.28 * step(1.75, 1.25, away))

    # The edge of the preopercle, almost upright and with the notch of the snappers, and the bone behind it.
    crease = [(19.4, 8.0), (19.7, 5.0), (19.5, 2.4), (18.8, 1.2), (19.6, 0.0), (19.5, -3.0), (18.6, -5.4), (16.8, -6.9)]
    line, _ = paintkit.polyline_distance(d, h, crease)
    reach = np.interp(h, [-7.2, -5.6, -3, 0, 1.2, 2.4, 5, 8], [15.8, 18.4, 19.5, 19.6, 18.8, 19.5, 19.7, 19.4])
    head *= (1 - 0.10 * (d < reach) * (d > 10) * (h < 5) * sides * step(1.6, 0.2, line))[..., None]
    head = mix(head, (255, 226, 218), 0.36 * (d > reach) * (h < 7) * sides * step(0.15, 0.4, line) * step(1.5, 0.6, line))
    head = mix(head, (172, 48, 44), 0.42 * sides * (line < 0.17) * step(8.5, 6, h))
    # scales on cheek and gill cover
    column, row, rim, _ = scales(xs, ys, np.zeros(d.shape, bool))
    scaly = sides * (h < 7) * np.maximum(step(20.6, 21.4, d), step(12.5, 14, d) * (d < reach - 1.6) * (h < 3.6))
    head = mix(head, (196, 56, 48), 0.24 * rim * scaly * step(-7.5, -2, h))
    # the flat spine of the gill cover, the dark upper corner of its edge, the pale skin below
    lap = ring > GILL_RING - 0.13
    head = mix(head, (156, 34, 34), 0.45 * lap * (k > 2.6) * (k < 3.9))
    head = mix(head, (255, 232, 226), 0.55 * lap * (k >= 3.9) * (k < 6.6))
    # folds of the gill skin on the throat
    head *= (1 - 0.05 * step(0.88, 0.92, t) * step(10.5, 13, d) * ((t * 26) % 1 < 0.3))[..., None]
    for at in ((7.6, 6.2), (8.8, 7.0)):     # two nostrils in front of the eye
        head = mix(head, (92, 20, 24), 0.80 * (np.hypot(d - at[0], h - at[1]) < 0.19))
    return head


def paint_lips(colour, d, y, ring):
    """Thick rosy lips, behind them the long bone of the upper jaw, which widens to the corner of the mouth."""
    cleft = mouth(d)
    height = np.interp(d, [1.2, 4.0, 7.0, 8.4, 9.6], [1.35, 1.25, 1.55, 1.75, 1.3])
    front = (y > cleft - 0.3) & (d < 9.6) & (ring < CORNER_RING + 0.30)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.26)
    bone = ramp(d, [0, 5.0, 6.5, 9.0], [(246, 134, 116), (244, 130, 114), (255, 188, 176), (255, 204, 196)])
    colour = mix(colour, bone, 0.90 * lip)
    colour = mix(colour, (176, 56, 50), 0.45 * fold)
    return mix(colour, (120, 34, 36), 0.75 * (y > cleft - 0.5) * (y < cleft + 0.20) * (d < 9.4) * step(9.6, 8.8, d))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [1.0, 1.4, 1.8, 2.4, 3.0, 4.0], [(248, 150, 134), (252, 176, 162), (255, 214, 206), (255, 234, 234), (255, 242, 244), (255, 246, 249)])
    colour = mix(colour, (206, 92, 84), 0.42 * (np.abs(k - 1.62) < 0.11) * step(0.7, 1.5, d))      # fold under the lower lip
    colour *= (1 + 0.03 * (noise(d * 0.55, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.12 * step(1.6, 0.6, d))[..., None]     # the front of the lip looks forward and up, into the light
    return mix(colour, (140, 44, 44), 0.45 * (k < 1.09))


def paint_eye(attrs):
    """Red iris, deeper above, with a thin golden ring around the black pupil; a red socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.9], [(250, 92, 48), (240, 66, 40), (214, 40, 32), (196, 32, 30)])
    colour = np.where(((radius > 0.48) & (radius < 0.59))[..., None], ramp(up, [-0.6, 0.6], [(255, 206, 120), (255, 168, 88)]), colour)
    colour = np.where((radius <= 0.48)[..., None], (12, 10, 16), colour)
    colour = np.where((radius > 0.92)[..., None], (150, 26, 28), colour)
    rim = ramp(up, [-1.2, -0.4, 0.5, 1.2], [(246, 138, 118), (232, 98, 78), (204, 58, 46), (184, 44, 38)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.52), np.abs(b - 0.52)) < 0.22)[..., None], (250, 244, 244), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = (m.ray < thickness) & (m.along > 0.12)      # at the root they stand too close to tell apart
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: red, the membrane
    paler in the middle, a darker edge all along."""
    soft = m.cell >= SPINES
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.85, 1.0], [(206, 58, 46), (240, 102, 82), (255, 144, 122), (248, 110, 86), (222, 62, 48)])
    colour *= (1 + 0.06 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (218, 68, 52), 0.12, 0.55, first=SPINES), colour)
    spine = (m.ray < 0.21) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(228, 80, 62), (248, 122, 100), (255, 178, 158)]), colour)
    colour = np.where((~spine & ~soft & (np.abs(m.across - 0.90) < 0.12))[..., None], colour * 0.90, colour)
    # behind each spine the membrane falls away from its tip: the notched edge of the front half
    notch = np.interp(m.cell, [0, 6, SPINES], [0.28, 0.20, 0.07])
    limit = np.where(soft, 1 - 0.02 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (164, 30, 32), 0.60 * (m.along > limit - 0.07) * ~spine)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.12, 0.21)) & (m.along <= 1.0))


def paint_anal(m):
    """Orange-red, its spines and front edge pale, the last rays whitish."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(255, 200, 190), (255, 152, 130), (254, 124, 98), (250, 108, 82)])
    colour = mix(colour, (255, 208, 200), 0.45 * step(0.62, 0.95, m.position))
    colour *= (1 + 0.04 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (232, 84, 64), 0.12, 0.50, 0.6, first=3)
    front = (m.ray < 0.21) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (255, 226, 218), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.015) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    """Rosy, with a white front edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(255, 186, 172), (250, 158, 142), (246, 124, 106), (246, 142, 126)])
    colour *= (1 + 0.03 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (226, 88, 74), 0.13, 0.45, 0.6, first=1)
    colour = np.where(((m.ray < 0.26) & (m.cell == 0) & (m.across < 0.5))[..., None], (255, 238, 234), colour)
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m):
    """Red all over, the hind edge a little darker."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(242, 90, 66), (250, 104, 78), (254, 114, 86), (240, 90, 68)])
    colour = mix(colour, (228, 68, 52), 0.50 * step(0.84, 1.0, outer))
    colour *= (1 + 0.05 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.13) & (outer < 0.93)
    colour = mix(colour, (222, 66, 50), 0.50 * lines * step(0.10, 0.40, m.along))
    gap = (np.abs(m.across - 0.5) < 0.20) & (outer < 0.9)
    colour = mix(colour, (252, 150, 128), 0.40 * gap * step(0.35, 0.60, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    colour = mix(colour, (158, 30, 34), 0.60 * (m.along > 0.945))
    return colour, m.inside & (m.along <= limit)


def paint_pectoral(m):
    """Pink and paler than the flank behind it, so that it reads as translucent."""
    colour = ramp(m.along, [0.0, 0.10, 0.25, 0.6, 1.0], [(230, 88, 68), (244, 128, 108), (252, 172, 158), (255, 194, 184), (255, 204, 198)])
    colour *= (1 + 0.03 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (242, 128, 110), 0.12, 0.42, branch=2)
    colour = np.where(((m.ray < 0.26) & (m.cell + m.across < 0.45))[..., None], (232, 100, 84), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit)


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    skin = paint_skin(mask, attrs)
    colour[mask] = (paint_young(attrs, skin) if young else skin)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for (x, y), plain in ((LAYOUT["mouth"], (214, 104, 98)), (TOOTH, (255, 250, 240))):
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
    `rear` where the two parts meet, at the tip of the last spine: there they have to stay level."""
    reach = (dorsal_rays()[SHARED][1][0] - 31.0) * UNIT
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hanging above a reef or wreck: the long pectoral fins scull in turn, the tail sways slowly.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 12 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising calmly at 0.7 lengths a second, 1.6 tail beats a second: the deep front half stays stiff, the
    # drive comes from the rear half and the broad tail; the spines lie lower and the pectoral fins near the body.
    swim = animkit.Clip(0.625, 14)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.5, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 2.5 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, 0, sign * 5))
    fold_dorsal(swim, 0.16, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 12, sign * 10))
    fold_dorsal(dart, 0.34, 0.14)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    rest = 0.60 - AXIS * UNIT       # half the width of the fish above the ground
    flop.track("root", "position", lambda phase: (0, rest + 0.42 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 4 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Snapping at prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
