"""Red steenbras (Petrus rupestris): model, textures of the adult and the young, animations.

    python tools/species/red_steenbras.py            writes the four asset files
    python tools/species/red_steenbras.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the snout to
the tips of the tail. Proportions are measured from photographs of living fish from the side, in per
cent of the total length: head 28 to 29, greatest depth 30.5 above the pelvic fins, tail stalk 10, mouth
to 10.5, dorsal fin from 29 to 76, anal fin from 62 to 74.5, tail forked to 94. Young and old fish differ
in colour far more than in shape, so both share one model.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_steenbras"
WIDTH, HEIGHT = 512, 256
DENSITY = 32        # texels per unit: a texel is about 2 millimetres of fish, a scale four texels long
EYE_DENSITY = 43
LENGTH = 14.40
PART = LENGTH / 100     # a hundredth of the length: the measure of everything below
SNOUT = 1.86            # height of the tip of the snout above the entity's origin; the belly is at 0.2


def z(d):
    return d - LENGTH / 2


def at(*points):
    """Points measured in hundredths of the length, from the tip of the snout: back and up."""
    return [(d * PART, SNOUT + y * PART) for d, y in points]


# Outline of head and trunk in hundredths of the length: height of back and belly against the snout, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.2, -1.3, 1.50),
    (1.2, 3.0, -2.9, 2.70),
    (3.5, 5.0, -4.3, 3.80),
    (6.5, 7.0, -5.6, 4.65),
    (10.5, 9.4, -6.9, 5.50),
    (14.5, 11.8, -8.1, 6.20),
    (20.0, 14.5, -9.5, 6.90),
    (25.0, 16.5, -10.5, 7.30),
    (30.0, 18.0, -11.1, 7.50),
    (36.0, 19.0, -11.5, 7.45),
    (42.0, 18.9, -11.5, 7.20),
    (47.0, 18.3, -11.3, 6.80),
    (52.0, 17.2, -11.0, 6.25),
    (57.5, 15.4, -10.2, 5.50),
    (63.5, 12.8, -8.6, 4.60),
    (69.5, 9.8, -6.3, 3.60),
    (75.0, 7.7, -4.2, 2.80),
    (80.5, 6.6, -3.2, 2.15),
    (86.0, 6.9, -3.6, 1.35),
])
MOUTH_CORNER = 10.5 * PART
MOUTH_DROP = 3.9 * PART                                 # how far the corner of the mouth lies below the tip of the snout
JOINTS = (52.0 * PART, 75.0 * PART, 86.0 * PART)        # body | rear | tail | caudal fin
AXIS = SNOUT + 1.65 * PART                              # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a blunt ridge, the widest
# point lies above half height, and the belly is broad. Each of the eight facets looks another way.
BODY_SHAPE = [(0.32, 0.024), (0.64, 0.098), (0.89, 0.240), (1.00, 0.44), (0.95, 0.64), (0.75, 0.835), (0.42, 0.962)]
REAR_SHAPE = [(0.35, 0.032), (0.68, 0.118), (0.91, 0.262), (1.00, 0.45), (0.94, 0.64), (0.73, 0.83), (0.41, 0.955)]
TAIL_SHAPE = [(0.44, 0.050), (0.77, 0.155), (0.95, 0.310), (1.00, 0.48), (0.96, 0.65), (0.79, 0.82), (0.46, 0.945)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.0, 0.0, 0.075, 0.105, 0.100, 0.070, 0.0])     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + PART * OUTLINE("top", np.asarray(d) / PART)


def bot(d):
    return SNOUT + PART * OUTLINE("bot", np.asarray(d) / PART)


def half_width(d):
    return PART * OUTLINE("w", np.asarray(d) / PART)


def mouth(d):
    """Height of the line where the jaws meet, sloping down to the corner in front of and far below the eye."""
    return SNOUT - d * MOUTH_DROP / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float) * PART, (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.97 * w, b + 0.60 * (m - b), z(d)), (0.79 * w, b + 0.25 * (m - b), z(d)), (0.44 * w, b + 0.055 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last five points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.70 * w, m - 0.006, z(d)), (0.45 * w, m - 0.007, z(d)), (0.2 * w, m - 0.007, z(d)), (0, m - 0.007, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.36], [0.120, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(10.5, [(0.42, 0.016), (0.78, 0.050), (0.97, 0.105), (1.0, 0.0), (0.9, 0.0), (0.7, 0.0), (0.4, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([20.4, 20.4, 20.3, 20.0, 19.8, 19.6, 18.6, 16.6, 14.8], [(0.37, 0.022), (0.72, 0.070), (0.95, 0.145), (1.0, 0.60), (0.95, 0.75), (0.77, 0.875), (0.43, 0.968)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([14.4, 14.4, 14.4, 14.4, 14.4, 14.2, 13.6, 12.8, 12.0], [(0.40, 0.018), (0.75, 0.060), (0.96, 0.13), (1.0, 0.7), (0.96, 0.78), (0.79, 0.89), (0.44, 0.972)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (14.4 - 10.5) / (19.9 - 10.5)
    gill = section([26.0, 26.0, 26.1, 26.8, 28.7, 28.9, 27.4, 23.8, 19.6], [(0.33, 0.026), (0.66, 0.100), (0.90, 0.240), (1.0, 0.48), (0.95, 0.655), (0.76, 0.835), (0.43, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.018, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(86.0, TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.24, 0.28, 0.35, 0.42, 0.44, 0.42, 0.35, 0.28, 0.24)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(1.2 * PART, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    m = mouth(1.2 * PART)
    lip[:4] = [(0, m + 0.350, z(0.110)), (0.185, m + 0.328, z(0.128)), (0.315, m + 0.265, z(0.170)), (0.385, m + 0.165, z(0.230))]
    return [
        snout(0.0, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(3.5 * PART, [(0.43, 0.030), (0.78, 0.115), (0.97, 0.32)]),
        snout(6.5 * PART, [(0.42, 0.022), (0.77, 0.085), (0.965, 0.21)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([36.0, 36.0, 36.0, 36.0, 36.2, 36.4, 36.0, 34.6, 33.6], BODY_SHAPE),
        section(41.6, BODY_SHAPE),
        section(46.8, BODY_SHAPE),
        section(52.0, BODY_SHAPE),
        section(57.5, REAR_SHAPE),
        section(63.5, REAR_SHAPE),
        section(69.5, REAR_SHAPE),
        section(75.0, TAIL_SHAPE),
        section(80.5, TAIL_SHAPE),
        section(86.0, TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 12, 16, 18
EYE = dict(zip("dy", at((14.6, 6.9))[0]), radius=0.262)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.28    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "eye": (410, 156), "jaw": (446, 150), "mouth": (503, 150), "gills": (503, 160), "lip": (503, 170), "teeth": (410, 192),
          "dorsal_1": (2, 175), "dorsal_2": (147, 175), "anal": (290, 174), "pectoral": (290, 217), "pelvic": (403, 220)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 10           # rays of the dorsal fin
SHARED = 7                      # the bones part behind this spine; both show its membrane, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(np.asarray(bases) * PART, np.asarray(lengths) * PART, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [2.5, 4.6, 6.2, 6.9, 6.9, 6.7, 6.3, 5.9, 5.5, 5.2, 5.0]
    soft = [5.3, 5.7, 5.9, 6.0, 6.0, 5.8, 5.5, 5.0, 4.3, 3.3]
    bases = np.concatenate([np.linspace(29.0, 60.0, SPINES), np.linspace(61.8, 76.0, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 20], [16, 32, 42, 50, 66]))


def anal_rays():
    lengths = [1.8, 3.3, 4.4, 5.8, 6.2, 6.2, 6.0, 5.6, 5.0, 4.3, 3.3]
    bases = np.concatenate([[62.0, 63.4, 64.8], np.linspace(66.2, 74.5, 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [32, 42, 64]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    marks = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), marks, [94.2, 94.4, 95.5, 97.5, 99.1, 100.1, 99.6]) * PART      # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), marks, [0, 1.6, 4.9, 9.4, 12.9, 14.6, 15.3]) * PART
    caudal = [((JOINTS[2] + 0.10 * (1 - abs(t)), AXIS + 0.70 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long and pointed: the upper rays reach four times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.66, 1.04, 1.48, 1.98, 2.56, 2.98, 3.00])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-36, -13, -1, 1.5]))
        base = np.array([0.05 * t, 0.230 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.52, 0.38), (1.84, 0.26), (1.76, 0.03), (1.54, -0.15), (1.26, -0.29), (0.95, -0.38)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.16, -0.16, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    more = dict(pad=0.066)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 3, 5, SHARED + 1], embed=0.18, **more),
        "dorsal_2": Fin(second, [0, 4, 8, 11, len(second) - 1], embed=0.18, **more),
        "anal": Fin(anal, [0, 2, 4, 7, 10], embed=0.18, **more),
        "caudal": Fin(caudal, [0, 1, 3, 6, 9, 12, 15, 17, 18], embed=0.36, **more),
        "pectoral": Fin(pectoral, [0, 2, 5, 9, 14], embed=0.18, **more),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.18, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_D, PECTORAL_Y = at((30.6, -2.6))[0]
PECTORAL_ORIGIN = np.array([1.000, PECTORAL_Y, z(PECTORAL_D)])
PECTORAL_ALONG = unit([0.25, 0.03, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.20, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.400, 0.360, z(36.6 * PART)])
PELVIC_ALONG = unit([0.24, -0.14, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.24, -0.97, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.35, 0))
    body = model.bone("body", "root", (0, 2.35, z(36 * PART)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(MOUTH_CORNER) - 0.06, z(MOUTH_CORNER + 0.10)))
    model.bone("dorsal_fin_1", "body", (0, float(top(29 * PART)), z(29 * PART)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(62 * PART)), z(62 * PART)))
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
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 2.7, z(0.68)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, POINTS - 1]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)
    add_lip(body, loft, corner, "skin", LIP, WIDEST, WIDEST - 1)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, reach, share in ((FIRST_REAR, rear, 0.33, 0.70), (FIRST_TAIL, tail, 0.30, 0.70), (FIRST_CAUDAL, caudal, 0.15, 0.62)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (share, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.090):
        lip, *below = chin_points(d, scale)
        ring = rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.007, z(d)), *below], d)
        ring[2:, 2] += np.interp(d, [0.0, 0.24], [1, 0]) * np.array([0.015, 0.045, 0.075, 0.085])      # the chin recedes under the lip
        return ring
    # a hair wider than the head at its end: covers the back of the mouth
    chin = Loft([jaw_ring(0.0, 0.99, tongue=0.007), jaw_ring(1.7 * PART), jaw_ring(5.0 * PART), jaw_ring(MOUTH_CORNER + 0.075, 1.015) - (0, 0.010, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i == 0:       # the front edge of the lip, seen as soon as the mouth opens a little
            jaw.add(points, patch("lip", 4), outward=(0, 1, 0), island="lip")
        elif k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 1.66, z(0.75)) if i == 0 else (0, 1.45, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    add_lip(jaw, chin, chin_corner, "jaw", LOWER_LIP, 1, 2)
    add_teeth(body, jaw)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0125)
    return model, parts


# The ridges of both lips: length `d`, height above or depth below the mouth, how far they stand out.
LIP = [(0.24, 0.165, 0.00), (0.50, 0.245, 0.050), (0.94, 0.260, 0.065), (1.50, 0.170, 0.045)]
LOWER_LIP = [(0.245, 0.120, 0.00), (0.72, 0.150, 0.045), (1.45, 0.110, 0.030)]


def lip_height(d):
    return np.interp(d, [row[0] for row in LIP], [row[1] for row in LIP])


def add_lip(mesh, loft, corner, island, rows, foot, edge):
    """A thick lip stands out from the jaw as a low ridge along the mouth, between the points `foot` and
    `edge` of the rings. It shows the texels of the skin it covers."""
    ds = [ring[foot, 2] + LENGTH / 2 for ring in loft.rings[:CORNER_RING + 3]]

    def on_skin(d, height):
        i = int(np.clip(np.searchsorted(ds, d, side="right") - 1, 0, len(ds) - 2))
        share = (d - ds[i]) / (ds[i + 1] - ds[i])
        found = []
        for ring, flat in zip(loft.rings[i:i + 2], loft.flat[i:i + 2]):
            part = np.clip(height / abs(ring[edge, 1] - ring[foot, 1]), 0, 1)
            found.append((ring[foot] + part * (ring[edge] - ring[foot]), flat[foot] + part * (flat[edge] - flat[foot])))
        return found[0][0] + share * (found[1][0] - found[0][0]), found[0][1] + share * (found[1][1] - found[0][1])

    lines = []
    for d, height, out in rows:
        (start, uv), (end, beyond) = on_skin(d, 0.0), on_skin(d, height)
        lines.append([(start + (out, 0, 0), uv), (start + 0.5 * (end - start) + (out, 0, 0), uv + 0.5 * (beyond - uv)), (end - (0.004, 0, 0), beyond)])
    for a, b in zip(lines, lines[1:]):
        for k in range(2):
            quad = [a[k], b[k], b[k + 1], a[k + 1]]
            for side in (1, -1):
                mesh.add([point * (side, 1, 1) for point, _ in quad], [uv + corner for _, uv in quad], outward=(side, 0, -0.2), island=island, mirrored=True)


TOOTH_ROWS = [(0.0, 0.205), (0.215, 0.252), (0.365, 0.375), (0.540, 0.750)]    # half width and length `d` of the row behind the lips
TOOTH_HEIGHT = 0.300


def add_teeth(body, jaw):
    """A row of teeth in each jaw, on one narrow cut-out strip: long canines in front, smaller cones behind.
    With the mouth closed each strip is hidden in the other jaw. The lower one leans back, which also gives it light."""
    left, up = LAYOUT["teeth"]
    along = np.concatenate([[0.0], np.cumsum([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(TOOTH_ROWS, TOOTH_ROWS[1:])])])
    height = TOOTH_HEIGHT * DENSITY
    for mesh, sign, inset, top_row in ((body, -1, 1.0, up), (jaw, 1, 0.90, up + 12)):
        for i in range(len(TOOTH_ROWS) - 1):
            points, uvs = [], []
            for j, tip in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1)):
                x, d = TOOTH_ROWS[j]
                points.append((x * inset, mouth(d) + sign * (tip * TOOTH_HEIGHT - 0.018), z(d + (0.05 + 0.13 * tip if sign > 0 else 0.0))))
                uvs.append((left + along[j] * DENSITY, top_row + (height * tip if sign < 0 else height * (1 - tip))))
            for side in (1, -1):
                mesh.add([(x * side, y, at_z) for x, y, at_z in points], uvs, outward=(side * 0.4, 0, -1), island="teeth", attrs=[(0, 0)] * 4, mirrored=side < 0)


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

    foot, rim, dome = circle(SOCKET, -0.018), circle(EYE_RIM, 0.048), circle(0.66, 0.092)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.065)[::2]]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The adult is copper-red with a violet back and a golden and silvery sheen; the young are mauve above a
# lemon yellow belly and tail. Both have the dark mark on the front of the tail stalk, in the adult maroon.

SHARES = [0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00]
HEAD_SHARES = [0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00]
FIN_SHARES = [0.0, 0.35, 0.70, 1.0]
ADULT = dict(
    trunk=[(104, 48, 44), (124, 56, 50), (156, 74, 62), (198, 104, 82), (222, 130, 102), (232, 146, 114), (238, 172, 140), (244, 204, 180)],
    head=[(92, 46, 46), (102, 51, 51), (146, 78, 72), (208, 128, 108), (224, 152, 128), (234, 176, 152), (244, 208, 188)],
    snout=(158, 88, 88), scale_edge=(112, 48, 46), sheen=(240, 206, 176), violet=(176, 112, 134), warm=(190, 100, 66), line=(236, 196, 166),
    mark=(104, 26, 28), mark_edge=0.72, axil=(52, 24, 28), pectoral_root=(218, 150, 122),
    cheek=(228, 170, 132), flange=(236, 196, 172), opercle=(196, 128, 98), crease=(112, 54, 56), membrane=(240, 168, 90), lip=(192, 118, 110), lip_light=(210, 142, 130),
    jaw=[(210, 142, 132), (218, 154, 136), (230, 176, 152), (238, 196, 174), (244, 208, 188)],
    stalk=(206, 108, 78),
    dorsal=[(158, 78, 70), (176, 90, 78), (196, 104, 88), (212, 122, 104)], spine=[(128, 58, 58), (150, 74, 68), (222, 176, 162)], soft=(206, 92, 72), ray=(142, 54, 48),
    anal=[(222, 142, 88), (220, 128, 80), (212, 104, 76), (206, 92, 74)], pelvic=[(228, 158, 122), (222, 132, 104), (212, 108, 92), (206, 96, 86)],
    caudal=[(206, 108, 78), (204, 94, 68), (192, 78, 62), (172, 64, 58)], caudal_low=(222, 124, 74), hem=(240, 208, 192), hem_strength=0.75,
    pectoral=[(222, 152, 122), (220, 126, 88), (218, 116, 80), (222, 136, 102)], pectoral_edge=(168, 70, 50),
    iris=[(214, 138, 88), (206, 112, 70), (184, 84, 54), (142, 56, 44)], iris_ring=(244, 192, 128), socket=[(214, 160, 136), (178, 118, 108), (136, 78, 82), (118, 62, 68)],
)
YOUNG = dict(
    trunk=[(144, 118, 104), (158, 130, 122), (182, 150, 146), (204, 172, 164), (222, 190, 150), (238, 204, 84), (244, 214, 78), (242, 236, 214)],
    head=[(138, 118, 106), (150, 130, 120), (172, 156, 146), (196, 186, 176), (212, 206, 196), (228, 222, 206), (242, 238, 226)],
    snout=(158, 142, 124), scale_edge=(134, 100, 78), sheen=(250, 240, 226), violet=(206, 172, 186), warm=(222, 176, 112), line=(240, 222, 204),
    mark=(38, 22, 20), mark_edge=0.95, axil=(48, 32, 28), pectoral_root=(236, 208, 150),
    cheek=(214, 206, 190), flange=(234, 228, 214), opercle=(204, 192, 172), crease=(132, 112, 100), membrane=(238, 206, 92), lip=(188, 168, 148), lip_light=(220, 206, 184),
    jaw=[(214, 200, 180), (222, 212, 194), (232, 224, 206), (240, 234, 218), (242, 238, 226)],
    stalk=(250, 212, 44),
    dorsal=[(196, 170, 112), (204, 182, 118), (212, 190, 110), (222, 196, 100)], spine=[(152, 128, 98), (168, 144, 108), (226, 206, 160)], soft=(228, 200, 78), ray=(172, 132, 54),
    anal=[(246, 212, 60), (244, 206, 52), (236, 196, 58), (228, 190, 70)], pelvic=[(246, 226, 130), (244, 212, 80), (238, 200, 66), (234, 198, 82)],
    caudal=[(250, 212, 44), (246, 208, 50), (226, 194, 78), (192, 178, 112)], caudal_low=(246, 210, 62), hem=(240, 232, 200), hem_strength=0.35,
    pectoral=[(238, 212, 150), (240, 210, 116), (240, 210, 110), (242, 216, 130)], pectoral_edge=(204, 158, 66),
    iris=[(236, 220, 170), (232, 206, 142), (214, 178, 112), (168, 134, 92)], iris_ring=(252, 236, 180), socket=[(222, 212, 192), (188, 172, 154), (150, 132, 118), (132, 114, 102)],
)

LATERAL_LINE = tuple(np.array(at((26.5, 9.6), (30.0, 10.9), (35.0, 11.7), (41.0, 11.4), (50.0, 9.9), (60.0, 7.4), (69.5, 4.5), (75.0, 2.9), (80.5, 1.9), (86.0, 1.65))).T)
ROWS_ABOVE = 9      # rows of scales between the lateral line and the back
ROW = 0.160         # height of those below it at the shoulder
SCALE_LENGTH = 4 / DENSITY
MARK = at((72.6, 6.3))[0]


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
    narrow = np.interp(d / PART, [33, 52, 75], [1.0, 0.92, 0.75])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.18, 2.7, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs, look):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    p = d / PART                                          # hundredths of the length behind the snout
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    young = look is YOUNG

    colour = ramp(t + 0.035 * (noise(p * 0.17, t * 4, 8) - 0.5), SHARES, look["trunk"])
    if young:       # the yellow rises from the belly until it takes the whole tail stalk
        rise = np.interp(p, [30, 45, 62, 72, 80], [0.80, 0.70, 0.56, 0.34, 0.0])
        colour = mix(colour, look["stalk"], 0.90 * step(rise - 0.02, rise + 0.13, t) * step(1.02, 0.86, t) * step(29, 42, p))
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.86, t) * step(86.5, 83, p) * (t > 0.02)
    # clouds of copper and a violet sheen over the upper flank, a wide silvery and golden light behind the shoulder
    colour = mix(colour, look["warm"], 0.30 * step(0.35, 0.75, noise(p * 0.14, t * 5, 9)) * step(0.80, 0.50, t) * step(0.10, 0.25, t))
    band = step(0.06, 0.18, t) * step(0.46, 0.30, t) * step(27, 33, p) * step(78, 60, p)
    colour = mix(colour, look["violet"], 0.24 * band)
    light = step(1.0, 0.25, np.hypot((p - 42) / 21, (t - 0.46) / 0.20))
    colour = mix(colour, look["sheen"], 0.32 * light)
    # each scale: a lit middle and a darker hind edge
    colour *= (1 + scaled * (0.045 * step(0.80, 0.25, np.hypot((cx - 0.45) * 1.6, across)) + 0.05 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.30, 0.12, np.abs(cx - 0.90 + 0.30 * across ** 2)), 0.6 * step(0.72, 0.98, across))
    colour = mix(colour, look["scale_edge"], scaled * (0.6 if young else 1.0) * np.interp(t, [0.0, 0.35, 0.62, 0.86], [0.24, 0.25, 0.20, 0.07]) * edge)
    colour = mix(colour, look["sheen"], scaled * 0.26 * (chance > 0.70) * (across < 0.6) * (cx < 0.75) * step(0.22, 0.45, t))    # single scales catch the light
    # lateral line: a thin row, pale along each scale
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0175) & (p > 27) & (p < 85.5)
    colour = mix(colour, look["scale_edge"], 0.34 * (np.abs(height + 0.03) < 0.0175) * (p > 27) * (p < 85.5))
    colour = mix(colour, look["line"], 0.50 * line * (cx < 0.75))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.0, 1.05, 1.04, 1.0, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(p * 0.2, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail, turning into the fin
    colour = mix(colour, look["stalk"], (0.9 if young else 0.6) * step(75, 86, p) * step(1.0 if not young else 1.2, 0.70, t))
    # a dark line where the dorsal fin stands, and the mark on the front of the tail stalk
    colour *= (1 - 0.16 * (t < 0.0095) * (p > 29) * (p < 76))[..., None]
    away = np.maximum(np.abs(d - MARK[0]) / 0.40, np.abs(y - MARK[1]) / 0.30) * 0.45 + np.hypot((d - MARK[0]) / 0.42, (y - MARK[1]) / 0.32) * 0.55
    away += 0.22 * (paintkit.cell_random(column, number, 23) - 0.5)          # its edge follows the scales
    colour = mix(colour, look["mark"], look["mark_edge"] * step(1.16, 0.72, away))
    # shadow behind the gill cover, bare skin around the root of the pectoral fin with the dark axil above it
    colour *= (1 - 0.30 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 7.4))[..., None]
    colour = mix(colour, look["pectoral_root"], 0.60 * step(1.05, 0.75, np.hypot((d - PECTORAL_D) / 0.29, (y - PECTORAL_Y) / 0.36)))
    axil = np.hypot((d - PECTORAL_D - 0.08) / 0.19, (y - PECTORAL_Y - 0.29) / 0.075)
    colour = mix(colour, look["axil"], 0.80 * step(1.25, 0.75, axil))
    head = paint_head(mask, y, d, k, ring, t, xs, ys, look)
    nape = step(GILL_RING - 1.0, GILL_RING - 0.1, ring) * step(0.36, 0.28, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys, look):
    """Dark forehead and snout over a bright cheek. Its shapes are the bones under the skin."""
    p = d / PART
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 3.6, block(t) * 13, 2)
    head = ramp(t, HEAD_SHARES, look["head"])
    head = mix(head, look["snout"], 0.40 * step(16.5, 9.5, p) * step(0.66, 0.38, t))     # the darker, bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.04, 1.0, 0.98, 0.95, 1.0])[..., None]
    head *= (1 + 0.09 * (fleck - 0.5))[..., None]
    # the brow: the game lights the forehead far more than the cheek below it, so the colour runs the other way
    head *= (1 + (np.interp(k, [1.4, 2.8, 3.25, 4.2], [1.0, 0.76, 1.12, 1.0]) - 1) * step(1.0, 5.0, p) * step(GILL_RING, GILL_RING - 1.2, ring))[..., None]
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, look["snout"], 0.30 * step(1.95, 1.30, away))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = at((20.6, 8.6), (21.0, 5.0), (20.7, 0.0), (19.6, -4.4), (16.9, -7.2), (13.6, -7.9))
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    heights, lengths = np.array([q[1] for q in edge])[::-1], np.array([q[0] for q in edge])[::-1]
    behind = (d > np.interp(y, heights, lengths)) & (y < edge[0][1])
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    middle = SNOUT - 0.6 * PART
    cheek = (~behind & (p > 10.5) & (y > heights[0])) * step(SNOUT + 6.0 * PART, SNOUT + 1.0 * PART, y)
    head = mix(head, look["cheek"], 0.48 * cheek * sides * step(10.5, 14.5, p))
    head *= (1 + cheek * sides * (0.07 * step(0.80, 0.15, np.hypot(d - 16.4 * PART, (y - middle) * 0.9)) - 0.12 * step(0.20, 0.03, cheek_line)))[..., None]
    head = mix(head, look["flange"], 0.45 * behind * sides * step(0.03, 0.06, cheek_line) * step(0.26, 0.12, cheek_line) * step(edge[0][1], SNOUT + 5 * PART, y))
    head = mix(head, look["opercle"], 0.42 * behind * sides * step(0.20, 0.40, cheek_line) * step(SNOUT + 8 * PART, SNOUT + 5 * PART, y))
    head = mix(head, look["sheen"], 0.40 * behind * sides * step(1.0, 0.2, np.hypot((p - 24.6) / 2.6, (y - SNOUT - 2.5 * PART) / 0.62)))       # the plate shines
    head = mix(head, look["crease"], 0.52 * sides * (cheek_line < 0.021) * step(edge[0][1], SNOUT + 5 * PART, y))
    # scales on cheek and gill cover; snout and the flange of the preopercle are bare
    scale_row = np.floor(ys / 4.0)
    in_row = np.abs(ys / 4.0 - scale_row - 0.5) * 2
    scale_along = (xs + 0.5) / 4.0 + 0.5 * (scale_row % 2)
    rim = (scale_along - np.floor(scale_along) > 0.70) & (in_row < 0.8)
    scaly = sides * np.maximum(step(16.5, 19, p) * (y > edge[0][1]) * step(0.10, 0.2, t),
                               ((cheek > 0.4) & (away > 1.8) & (p > 13.2) & (cheek_line > 0.20)) | (behind & (cheek_line > 0.26)))
    head *= (1 + 0.02 * scaly)[..., None]
    head = mix(head, look["crease"], 0.17 * scaly * rim)
    # golden membrane along the hind edge of the gill cover, darker above it
    head = mix(head, look["membrane"], 0.75 * (ring > GILL_RING - 0.085) * (k > 3.6) * (k < 7.5))
    head = mix(head, look["crease"], 0.45 * (ring > GILL_RING - 0.14) * (k > 2.9) * (k <= 3.6))
    # the skin of the throat between the gill covers, in soft folds
    folds = np.abs((p * 0.55 + k * 1.3) % 1 - 0.5) < 0.16
    head = mix(head, look["crease"], 0.07 * folds * (k > 6.0) * (p > 12) * step(GILL_RING - 0.05, GILL_RING - 0.3, ring))

    # Thick lips, a fold behind them that runs down with the upper jaw bone, two nostrils in front of the eye.
    cleft = mouth(d)
    height = lip_height(d) - 0.01
    front = (y > cleft - 0.06) & (d < MOUTH_CORNER + 0.04)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.042) & (d > 0.15)
    head = mix(head, look["lip"], 0.85 * lip)
    head = mix(head, look["lip_light"], 0.50 * lip * (y < cleft + 0.65 * height))
    head = mix(head, look["crease"], 0.60 * fold)
    head = mix(head, np.multiply(look["crease"], 0.62), 0.85 * (d < MOUTH_CORNER + 0.03) * (y > cleft - 0.075) * (y < cleft + 0.016))
    for spot in at((9.9, 6.2), (11.1, 6.9)):
        head = mix(head, np.multiply(look["crease"], 0.45), 0.85 * (np.hypot(d - spot[0], (y - spot[1]) * 0.8) < 0.046))
    return head


def paint_jaw(attrs, look):
    """Pale lower jaw with a swollen lip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.2, 3.4, 5.0], look["jaw"])
    colour = mix(colour, look["crease"], 0.45 * (np.abs(k - 1.80) < 0.10) * step(0.12, 0.24, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 3.3, k * 5, 6) - 0.5))[..., None]
    return mix(colour, look["crease"], 0.50 * (k < 1.07))


def paint_eye(attrs, look):
    """Copper iris, darker above, a bright ring around the pupil, one highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], look["iris"])
    colour = mix(colour, np.multiply(look["iris"][3], 0.7), 0.45 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.54) & (radius < 0.66))[..., None], look["iris_ring"], colour)
    colour = np.where((radius <= 0.54)[..., None], (12, 11, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (52, 30, 36), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.3], look["socket"])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.062), np.abs(b - 0.062)) < 0.0235)[..., None], (252, 248, 244), colour)
    return colour, radius <= SOCKET


RAY = 0.0172        # half the width of a fin ray, just over a texel in all


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 5 / DENSITY)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last, look):
    """The whole fin, of which each part shows the membranes from `first` to `last`: strong spines with
    notched skin between them, the soft part brighter with a pale hem."""
    place = m.cell + m.across
    colour = ramp(m.along, FIN_SHARES, look["dorsal"])
    soft = place >= SPINES - 0.5
    colour = mix(colour, look["soft"], 0.70 * step(SPINES - 3, SPINES + 2, place))
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 4, 7) - 0.5) - 0.18 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, look["ray"], RAY, 0.45, first=SPINES - 1), colour)
    colour = mix(colour, look["hem"], look["hem_strength"] * 0.8 * soft * (m.along > 0.93))
    thick = np.interp(m.along, [0, 1], [0.036, 0.021])
    spine = (m.ray < thick) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], look["spine"]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front part
    notch = np.interp(m.cell, [0, 1, 7, SPINES - 1], [0.42, 0.34, 0.24, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, thick)) & (m.along <= 1.03))


def paint_anal(m, look):
    """Bright at the foot, with a pale hem; three stout spines in front."""
    colour = ramp(m.along, FIN_SHARES, look["anal"])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, look["ray"], RAY, 0.42, first=3)
    colour = mix(colour, look["hem"], look["hem_strength"] * (m.along > 0.93))
    front = (m.ray < 0.030) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], look["spine"][2], colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m, look):
    """A pale front edge along the spine and a pale hem."""
    colour = ramp(m.along, FIN_SHARES, look["pelvic"])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, look["ray"], RAY, 0.42, first=1)
    colour = mix(colour, look["hem"], look["hem_strength"] * ((m.along > 0.94) | ((m.cell == 0) & (m.across < 0.45))))
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m, rays, look):
    """Darkest towards the hind margin, which has a narrow pale hem. The first ray is the lowest."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, FIN_SHARES, look["caudal"])
    colour = mix(colour, look["caudal_low"], 0.55 * step(0.34, 0.06, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.5) & (m.gap > 5 / DENSITY))
    colour = mix(colour, look["ray"], 0.36 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, look["ray"], 0.40 * (left < 0.13) * (left >= 0.055))
    colour = mix(colour, look["hem"], look["hem_strength"] * (left < 0.055))
    colour, _ = paintkit.bleed(colour, m.inside, 3)      # the outermost rays lie half outside the fan: they take the colour beside them
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pectoral(m, look):
    """Orange-red, darker along the upper edge, with a pale root."""
    colour = ramp(m.along, [0.0, 0.12, 0.50, 1.0], look["pectoral"])
    colour *= (1 + 0.06 * (noise(m.position * 20, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, look["pectoral_edge"], RAY, 0.42, branch=0.62)
    colour = np.where(((m.ray < 0.036) & (m.cell + m.across < 0.45))[..., None], look["pectoral_edge"], colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_teeth(colour, alpha):
    """In front two long canines to a side, behind them a row of small cones; the upper row hangs, the lower stands."""
    left, up = LAYOUT["teeth"]
    ivory, root = (250, 244, 228), (226, 206, 178)
    for start, wide, tall in ((1, 3, 9), (5, 3, 8), (10, 2, 5), (13, 2, 4), (16, 2, 4), (19, 2, 3), (22, 2, 3), (25, 1, 2)):
        for upper in (True, False):
            for j in range(tall):
                here = max(1, int(np.ceil(wide * (1 - j / tall))))       # pointed
                place = up + j if upper else up + 12 + 9 - j
                colour[place, left + start:left + start + here] = root if j == 0 else ivory
                alpha[place, left + start:left + start + here] = True


def paint(model, parts, look):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs, look)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs, look)[mask]
    alpha |= mask
    for name, plain in (("mouth", (176, 96, 92)), ("gills", (92, 36, 36)), ("lip", np.multiply(look["lip"], 0.9))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs, look)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    beyond = (xs > np.nonzero(mask)[1].max() - 4) & (xs < LAYOUT["caudal"][0] - 1) & (ys < 150)
    alpha &= ~(beyond & ~mask)
    alpha &= ~(mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    paint_teeth(colour, alpha)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED, look), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole), look),
                "anal": lambda m: paint_anal(m, look), "pelvic": lambda m: paint_pelvic(m, look),
                "caudal": lambda m: paint_caudal(m, parts["caudal"].rays, look), "pectoral": lambda m: paint_pectoral(m, look)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

GAPE = 36     # degrees the lower jaw drops for a prey


def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 29 * PART
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.8, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 11 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.08 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: about 1.4 slow, strong tail beats a second for 0.9 lengths. The deep front stays stiff and the
    # drive comes from the rear; the pectoral fins trail half spread, the dorsal fin is lowered.
    swim = animkit.Clip(0.72, 16)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.8, 50), ("tail", 9.5, 105), ("caudal_fin", 13.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.58, 0.36)
    clips["swim"] = swim

    # Fleeing or striking: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.22, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 10, sign * 8))
    fold_dorsal(dart, 0.84, 0.54)
    dart.hold("anal_fin", "position", (0, 0.22, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 1.09 - 2.35 + 0.90 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 4 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # The mouth open around a prey, held with the bone of the lower jaw alone.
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 1, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, palette in (("", ADULT), ("_young", YOUNG)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, palette)))
    check_layout(fish)
