"""Axillary seabream (Pagellus acarne): model, texture and animations.

    python tools/species/axillary_seabream.py            writes the three asset files
    python tools/species/axillary_seabream.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs from the side,
of fresh and of living fish: the body is 24 % of the total length deep, deepest at a third of it, the
scales end at 83 %, the tail is forked to 90 %. It is slimmer and rounder than the common pandora,
its head is shorter and blunter, and the very large eye sits close under the profile.

The colours are those of the day; the pale blotches of the night are left out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "axillary_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 116       # texels per unit: a texel is about 0.55 millimetres of fish, a scale four texels long
EYE_DENSITY = 140
LENGTH = 3.52
THIN = 0.0047       # half the thickness of a soft ray, a good half texel
THICK = 0.0088      # and of a spine
PERCENT = LENGTH / 100
SNOUT = 0.2 + 10.2 * PERCENT      # height of the tip of the snout


def z(d):
    return d - LENGTH / 2


def height_of(percent):
    """Height of a point measured in per cent of the total length above the tip of the snout."""
    return SNOUT + percent * PERCENT


# Outline of head and trunk in per cent of the total length: place, height of back and belly above the
# tip of the snout, half width. The forehead is a little hollow in front of the eye.
OUTLINE = Profile(("top", "bot", "w"), [(d * PERCENT, height_of(t), height_of(b), w * PERCENT) for d, t, b, w in [
    (0.0, 1.1, -1.7, 1.45),
    (1.5, 3.2, -2.9, 2.45),
    (3.5, 5.2, -3.9, 3.40),
    (6.4, 7.15, -5.1, 4.30),
    (8.5, 8.1, -5.8, 4.75),
    (11.0, 9.4, -6.55, 5.15),
    (14.0, 10.7, -7.35, 5.60),
    (17.0, 11.7, -8.05, 5.95),
    (20.0, 12.5, -8.70, 6.20),
    (24.0, 13.3, -9.35, 6.50),
    (28.5, 13.9, -9.85, 6.70),
    (33.0, 14.1, -10.15, 6.75),
    (38.0, 13.9, -10.2, 6.65),
    (44.0, 13.3, -10.1, 6.35),
    (53.0, 11.6, -9.45, 5.50),
    (58.0, 10.3, -8.60, 4.85),
    (63.0, 8.8, -7.25, 4.15),
    (69.0, 6.7, -5.10, 3.30),
    (76.4, 5.00, -3.15, 2.30),
    (83.0, 4.60, -2.60, 1.20),
]])
MOUTH_CORNER = 0.225
JOINTS = (1.866, 2.690, 2.922)       # body | rear | tail | caudal fin
AXIS = float(height_of(1.0))         # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way. The trunk is a spindle: fuller at back and belly than that of deep seabreams.
BODY_SHAPE = [(0.38, 0.030), (0.72, 0.125), (0.94, 0.285), (1.00, 0.47), (0.91, 0.70), (0.60, 0.925)]
REAR_SHAPE = [(0.40, 0.04), (0.74, 0.145), (0.94, 0.30), (1.00, 0.48), (0.90, 0.69), (0.57, 0.915)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.014, 0.024, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small, nearly level mouth, low on the head."""
    return height_of(-0.45) - d / MOUTH_CORNER * 1.75 * PERCENT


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
    # Above the mouth the ring at its corner leans forward, to make room for the eye.
    corner = section([0.200, 0.198, 0.192, 0.184, 0.225, 0.225, 0.225, 0.225], [(0.42, 0.015), (0.78, 0.055), (0.98, 0.135), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.61, 0.61, 0.605, 0.60, 0.59, 0.55, 0.475, 0.40], [(0.40, 0.022), (0.74, 0.08), (0.96, 0.185), (1.0, 0.70), (0.87, 0.85), (0.52, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.385, 0.385, 0.385, 0.385, 0.385, 0.365, 0.33, 0.30], [(0.41, 0.018), (0.76, 0.065), (0.97, 0.17), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        share = (0.385 - (corner[k, 2] - z(0))) / (cheek[k, 2] - corner[k, 2])
        eye[k] = corner[k] + (cheek[k] - corner[k]) * share
    gill = section([0.80, 0.80, 0.80, 0.80, 0.850, 0.835, 0.735, 0.60], [(0.38, 0.028), (0.72, 0.115), (0.94, 0.275), (1.0, 0.49), (0.91, 0.70), (0.56, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.08, 0.10, 0.125, 0.15, 0.15, 0.125, 0.10, 0.08)
    # The upper lip is a low, fleshy collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.045, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    crest = float(height_of(2.25))
    lip[:4] = [(0, crest, z(0.020)), (0.042, crest - 0.005, z(0.024)), (0.071, crest - 0.018, z(0.033)), (0.085, mouth(0.045) + 0.042, z(0.046))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.115, [(0.45, 0.03), (0.80, 0.115), (0.98, 0.30)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.10, 1.10, 1.10, 1.105, 1.115, 1.12, 1.10, 1.05], BODY_SHAPE),
        section(1.49, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.29, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 13
EYE = dict(d=0.355, y=float(height_of(3.55)), radius=0.136)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.21    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (461, 2), "jaw": (462, 56), "mouth": (497, 56), "gills": (504, 56),
          "pectoral": (366, 140), "pelvic": (366, 195), "dorsal_1": (2, 165), "dorsal_2": (150, 165), "anal": (270, 165)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 11           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.150, 0.236, 0.280, 0.290, 0.285, 0.274, 0.262, 0.248, 0.234, 0.221, 0.210, 0.202]
    soft = [0.200, 0.202, 0.202, 0.200, 0.196, 0.190, 0.182, 0.173, 0.164, 0.158, 0.185]     # the last ray is strong and longer again
    bases = np.concatenate([np.linspace(1.00, 1.80, SPINES), np.linspace(1.866, 2.49, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 22], [16, 30, 38, 48, 64]))


def anal_rays():
    lengths = [0.075, 0.125, 0.152, 0.164, 0.167, 0.166, 0.162, 0.156, 0.149, 0.141, 0.134, 0.158]
    bases = np.concatenate([[1.99, 2.035, 2.08], np.linspace(2.125, 2.465, 9)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 3, 11], [38, 48, 66]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    at = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), at, [3.160, 3.172, 3.245, 3.370, 3.468, LENGTH + 0.015, 3.505])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), at, [0, 0.050, 0.150, 0.300, 0.415, 0.472, 0.496])
    caudal = [((2.915 + 0.022 * (1 - abs(t)), AXIS + 0.125 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach four times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.13, 0.20, 0.32, 0.48, 0.67, 0.79, 0.80])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-24, -10, -1, 1]))
        base = np.array([0.012 * t, 0.048 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.375, 0.105), (0.47, 0.075), (0.45, 0.015), (0.395, -0.040), (0.33, -0.082), (0.255, -0.108)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.039, -0.039, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 5, 8, SPINES]),
        "dorsal_2": Fin(second, [0, 4, 8, len(second) - 1]),
        "anal": Fin(anal, [0, 2, 6, 11]),
        "caudal": Fin(caudal, [0, 1, 3, 6, 9, 12, 15, 17, 18], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.040),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.040),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectoral fin starts
# behind the lower edge of the black spot in its axil, which therefore stays in sight.
SPOT = dict(d=0.952, y=float(height_of(0.55)), long=0.056, high=0.050)
PECTORAL_ORIGIN = np.array([0.208, height_of(-2.05), z(0.985)])
PECTORAL_ALONG = unit([0.27, -0.07, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.083, 0.246, z(1.01)])
PELVIC_ALONG = unit([0.24, -0.27, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.62, 0))
    body = model.bone("body", "root", (0, 0.62, z(1.25)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(height_of(-2.9)), z(0.24)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.00)), z(1.00)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.99)), z(1.99)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.62, z(0.14)), island="mouth")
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
    chin = Loft([jaw_ring(0.010, 0.96, tongue=0.002), jaw_ring(0.052), jaw_ring(0.115), jaw_ring(0.246, 1.015) - (0, 0.008, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
    return [(point, uv) for point, uv, _ in circle(1.25, 0.02)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SILVER = (252, 250, 254)    # scales that catch the light
SPOT_CORE, SPOT_RIM = (26, 10, 16), (112, 40, 44)       # the axil of the pectoral fin
ORANGE = (230, 116, 84)     # margins of the tail and the dorsal fin
GIRTH = [0.00, 0.07, 0.18, 0.28, 0.38, 0.52, 0.74, 1.00]
FLANK = [(126, 98, 101), (150, 117, 119), (184, 149, 150), (208, 175, 176), (229, 206, 211), (240, 231, 239), (245, 243, 250), (253, 252, 253)]
HEAD_GIRTH = [0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00]
HEAD = [(124, 98, 102), (147, 119, 123), (190, 165, 169), (226, 206, 214), (238, 230, 240), (246, 242, 248), (252, 250, 252)]
LATERAL_LINE = ([d * PERCENT for d in (22.5, 26, 30, 35, 42, 50, 58, 66, 74, 80, 85)],
                [float(height_of(h)) for h in (7.3, 8.0, 8.35, 8.45, 8.1, 7.1, 5.7, 3.9, 2.1, 1.25, 1.0)])
ROWS_ABOVE = 6      # rows of scales between the lateral line and the back
ROW = 0.043         # height of those below it at the shoulder
SCALE_LENGTH = 4 / DENSITY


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
    narrow = np.interp(d, [1.15, 1.85, 2.65], [1.0, 0.90, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.60 * step(0.05, 0.55, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: greyish rose back down to the lateral line, pinkish silver flank, white belly.
    colour = ramp(t + 0.025 * (noise(d * 4, t * 5, 8) - 0.5), GIRTH, FLANK)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.88, t) * step(2.90, 2.78, d) * (t > 0.03)
    # Whole groups of scales mirror the water: cool lilac here, a breath of pink there.
    patch = noise(column * 0.13, number * 0.40, 9)
    flank = step(0.30, 0.42, t) * step(0.90, 0.66, t) * step(2.85, 2.4, d)
    colour = mix(colour, (222, 224, 248), 0.50 * flank * step(0.45, 0.80, patch))
    colour = mix(colour, (240, 206, 214), 0.42 * flank * step(0.45, 0.18, patch))
    # Scales: a bright middle and a thin rosy hind edge, strongest on the back.
    colour *= (1 + scaled * (0.030 * step(0.8, 0.2, np.hypot((cx - 0.45) * 1.6, across)) + 0.030 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.30, 0.12, np.abs(cx - 0.90 + 0.30 * across ** 2)), 0.55 * step(0.72, 0.98, across))
    colour = mix(colour, (140, 92, 100), scaled * np.interp(t, [0.0, 0.25, 0.45, 0.65, 0.90], [0.24, 0.22, 0.14, 0.09, 0.03]) * edge)
    glint = (chance > 0.60) * (across < 0.6) * (cx < 0.75)
    colour = mix(colour, SILVER, scaled * np.interp(t, [0.05, 0.20, 0.40, 0.90], [0.08, 0.15, 0.48, 0.45]) * glint)
    # lateral line: a row of pale dashes with a thin brownish shadow below
    height = y - np.interp(d, *LATERAL_LINE)
    line = (d > 0.83) & (d < 2.94)
    colour = mix(colour, (134, 86, 92), 0.34 * line * (height < -0.0075) * (height > -0.0165))
    colour = mix(colour, (252, 238, 236), 0.72 * line * (np.abs(height) <= 0.0075) * (cx < 0.72))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.86, 0.94, 1.0, 1.02, 1.02, 1.0, 0.965, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    # the scales on the stalk of the tail shine pink
    colour = mix(colour, (244, 194, 190), 0.50 * step(2.55, 2.90, d) * step(1.0, 0.75, t))
    # a dark line where the dorsal fin stands
    colour *= (1 - 0.14 * (t < 0.018) * (d > 1.00) * (d < 2.51))[..., None]
    # shadow behind the gill cover, then bare pale skin around the root of the pectoral fin
    colour *= (1 - 0.18 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    colour = mix(colour, (250, 242, 244), 0.60 * step(1.10, 0.75, np.hypot((d - 0.955) / 0.085, (y - SPOT["y"] + 0.055) / 0.105)))
    # The mark of the species: a black spot with a wine red rim above the root of the pectoral fin. Its lower
    # end runs down behind the root, as the pocket of the axil does.
    ragged = 0.22 * (noise(d * 45, y * 45, 21) - 0.5)
    lean_back = (d - SPOT["d"]) - 0.35 * (SPOT["y"] - y)
    spot = np.hypot(lean_back / SPOT["long"], (y - SPOT["y"]) / SPOT["high"]) + ragged
    colour = mix(colour, SPOT_RIM, step(1.12, 0.98, spot))
    colour = mix(colour, SPOT_CORE, step(0.88, 0.72, spot))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 1.0, GILL_RING - 0.1, ring) * step(0.34, 0.26, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Dusky forehead and snout, silvery cheek with a lilac sheen; its shapes are the bones under the skin."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    up = (y - SNOUT) / PERCENT      # height in per cent, as measured
    long = d / PERCENT
    fleck = noise(block(d) * 13, block(t) * 13, 2)
    head = mix(ramp(t, HEAD_GIRTH, HEAD), ramp(t, GIRTH, FLANK), step(0.55, 0.84, d))    # no seam at the nape
    head = mix(head, (150, 112, 124), 0.62 * step(0.36, 0.12, d) * step(-1.2, 1.2, up))       # the bare snout
    head = mix(head, (104, 74, 84), 0.62 * step(0.17, 0.09, t) * step(0.10, 0.20, d) * step(0.58, 0.42, d))     # the dusky place between the eyes
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.92, 0.97, 1.02, 1.0, 0.99, 0.96, 1.0])[..., None]
    head *= (1 + 0.05 * (fleck - 0.5) + 0.02 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (158, 122, 134), 0.30 * step(1.60, 1.22, away))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(16.6, 7.6), (17.3, 4.4), (17.2, 0.2), (16.4, -3.4), (14.0, -5.9), (10.5, -6.4)]
    cheek_line, _ = paintkit.polyline_distance(long, up, edge)
    behind = (long > np.interp(up, [p[1] for p in edge[::-1]], [p[0] for p in edge[::-1]])) & (up < 7.6)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (long > 7.5) & (up < 3.5) & (up > -6.5)
    head = mix(head, (250, 246, 252), 0.55 * cheek * sides * step(4.6, 1.5, np.hypot(long - 13.4, (up + 3.0) * 1.2)))
    head = mix(head, (196, 194, 240), 0.38 * cheek * sides * step(2.2, 0.8, np.hypot((long - 10.5) * 0.6, up + 3.6)))
    head *= (1 - 0.13 * cheek * sides * step(1.3, 0.2, cheek_line))[..., None]
    head = mix(head, SILVER, 0.60 * behind * sides * step(0.25, 0.6, cheek_line) * step(2.4, 1.0, cheek_line) * step(7.0, 3.5, up))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 8, block(y) * 9, 4)) * 3) / 3
    head = mix(head, (206, 208, 244), 0.45 * behind * sheen * step(7.0, 3.0, up))
    head = mix(head, (146, 104, 116), 0.42 * sides * (cheek_line < 0.20) * step(7.6, 5.0, up))
    # scales on the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 4.0 + 0.5 * (scale_row % 2)
    rim = (scale_along - np.floor(scale_along) > 0.70) & (np.abs(ys / 4.0 - scale_row - 0.5) < 0.4)
    head = mix(head, (150, 106, 116), 0.13 * rim * step(0.61, 0.67, d) * step(0.92, 0.82, t))
    # the edge of the gill cover: a silvery seam before a thin dark line
    seam = np.interp(up, [-7.5, -4, 2, 6, 8.5], [0.0, 1.0, 1.0, 0.7, 0.0])
    head = mix(head, SILVER, 0.75 * seam * (ring > GILL_RING - 0.26))
    head = mix(head, (128, 84, 94), 0.50 * seam * (ring > GILL_RING - 0.07))

    # Fleshy pale pink lips around the small low mouth, a fold behind them, two nostrils before the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.045, 0.115, 0.19, 0.24], [0.044, 0.041, 0.033, 0.016])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.012) & (d < 0.24)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (y < cleft + height + 0.010))
    head = mix(head, (228, 184, 186), 0.90 * lip * step(1.6, 0.5, up))      # the crest of the lip is as dusky as the snout
    head = mix(head, (250, 226, 226), 0.60 * lip * (y < cleft + 0.6 * height))
    head = mix(head, (120, 80, 94), 0.45 * fold)
    head = mix(head, (112, 58, 64), 0.80 * step(0.25, 0.22, d) * (y > cleft - 0.018) * (y < cleft + 0.0076))
    for at in ((4.7, 3.5), (5.6, 4.4)):
        head = mix(head, (70, 44, 56), 0.85 * (np.hypot(long - at[0], up - at[1]) < 0.32))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(250, 228, 228), (246, 220, 222), (242, 230, 236), (247, 242, 246), (251, 248, 250)])
    colour = mix(colour, (160, 116, 128), 0.38 * (np.abs(k - 1.72) < 0.14) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (132, 72, 78), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Silvery iris with a golden arch above, a bright ring around the very large pupil, one highlight; around it
    the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.2, 0.35, 0.85], [(246, 242, 244), (242, 236, 236), (234, 218, 200), (206, 164, 116)])
    colour = mix(colour, (142, 108, 108), 0.32 * step(0.72, 0.94, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.61))[..., None], (254, 244, 216), colour)
    colour = np.where((radius <= 0.50)[..., None], (11, 11, 20), colour)
    colour = np.where((radius > 0.95)[..., None], (116, 82, 92), colour)
    rim = ramp(up, [-1.3, -0.4, 0.5, 1.3], [(244, 236, 242), (232, 216, 224), (194, 160, 168), (150, 112, 120)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.032), np.abs(b - 0.032)) < 0.0112)[..., None], (252, 252, 250), colour)


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the soft rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 5 / DENSITY)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: greyish pink skin
    between silvery spines, with an orange-red margin all along."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(196, 158, 163), (212, 178, 182), (224, 176, 172)])
    soft = m.cell + m.across >= SPINES - 0.5
    colour *= (1 + 0.06 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.10 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (238, 212, 210), 0.60, first=SPINES - 1), colour)
    spine = (m.ray < THICK) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(240, 226, 230), (246, 230, 230), (218, 120, 100)]), colour)
    colour = mix(colour, ORANGE, 0.60 * soft * step(0.80, 0.92, m.along))
    # the last ray is stronger than the others
    colour = np.where(((m.ray < THICK) & (m.position > 1 - 0.45 / (m.count - 1)))[..., None], (240, 206, 200), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 8, SPINES - 1], [0.36, 0.28, 0.20, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, ORANGE, 0.66 * ~soft * ~spine * step(0.15, 0.06, limit - m.along))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, THICK)) & (m.along <= 1.04))


def paint_anal(m):
    """Whitish with a touch of orange at the root and white rays."""
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(238, 196, 180), (238, 220, 220), (240, 232, 238)])
    colour *= (1 + 0.05 * (noise(m.position * 34, m.along * 5, 11) - 0.5) - 0.06 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (253, 248, 250), 0.65, first=3)
    colour = np.where(((m.ray < THICK) & ((m.cell + m.across < 2.5) | (m.position > 1 - 0.45 / (m.count - 1))))[..., None], (253, 248, 249), colour)
    limit = 1 - np.where(m.cell < 3, 0.18, 0.05) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m):
    """Pale, with a white spine in front."""
    colour = ramp(m.along, [0.0, 0.40, 1.0], [(244, 226, 228), (232, 224, 234), (224, 224, 238)])
    colour *= (1 + 0.05 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (252, 248, 252), 0.55, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.40))[..., None], (254, 252, 254), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_caudal(m, rays):
    """Greyish pink at the root, orange-pink further out, red-orange along the margins and the tips."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(226, 188, 188), (222, 178, 176), (228, 156, 142), (230, 130, 104)])
    colour *= (1 + 0.05 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5) & (m.gap > 5 / DENSITY))
    colour = mix(colour, (196, 104, 90), 0.30 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, ORANGE, 0.55 * step(0.12, 0.04, left))
    outer = np.abs(m.position - 0.5) * 2
    colour = mix(colour, (224, 98, 72), 0.60 * step(0.84, 0.95, outer) * step(0.10, 0.45, m.along))
    colour, _ = paintkit.bleed(colour, m.inside, 3)      # the outermost rays lie half outside the fan: they take the colour beside them
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pectoral(m):
    """Clear pale pink; only the strong upper ray is orange."""
    colour = ramp(m.along, [0.0, 0.12, 0.45, 1.0], [(236, 190, 182), (244, 212, 210), (247, 224, 224), (248, 228, 228)])
    colour *= (1 + 0.04 * (noise(m.position * 26, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (226, 182, 180), 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.0115) & (m.cell + m.across < 0.45))[..., None], (236, 166, 128), colour)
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
    for name, plain in (("mouth", (206, 84, 62)), ("gills", (150, 92, 98))):     # the inside of the mouth is orange-red
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_2"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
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
    reach = JOINTS[0] - 1.00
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

    # Cruising in the shoal: two tail beats a second. The front stays stiff and the drive comes from
    # the tail; the pectoral fins are half folded and hardly row.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 11.0, 105), ("caudal_fin", 15.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.12, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.27, 0.14)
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
    flop.track("root", "position", lambda phase: (0, -0.38 + 0.18 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 5 * max(0.0, curl(phase))), 0))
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
