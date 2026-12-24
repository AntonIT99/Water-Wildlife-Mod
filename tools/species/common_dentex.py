"""Common dentex, denti (Dentex dentex): model, texture and animations.

    python tools/species/common_dentex.py            writes the three asset files
    python tools/species/common_dentex.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
from the side: head 25 % of the total length, greatest depth 29.5 % above the pelvic fins, tail stalk
8 %, dorsal fin from 29 to 72 %, anal fin from 57 to 70 %, tail forked to 91 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_dentex"
WIDTH, HEIGHT = 512, 256
DENSITY = 48        # texels per unit: a texel is about 1.3 millimetres of fish, a scale four texels long
EYE_DENSITY = 64
LENGTH = 9.60


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.265, 0.985, 0.170),
    (0.14, 1.500, 0.835, 0.290),
    (0.36, 1.815, 0.720, 0.390),
    (0.60, 2.090, 0.625, 0.455),
    (0.86, 2.315, 0.540, 0.510),
    (1.10, 2.485, 0.480, 0.550),
    (1.70, 2.775, 0.375, 0.630),
    (2.40, 2.970, 0.285, 0.690),
    (3.15, 3.030, 0.220, 0.715),
    (4.05, 2.970, 0.200, 0.700),
    (4.95, 2.750, 0.240, 0.625),
    (5.70, 2.440, 0.390, 0.500),
    (6.30, 2.130, 0.610, 0.370),
    (6.85, 1.870, 0.835, 0.260),
    (7.35, 1.715, 0.945, 0.180),
    (7.80, 1.725, 0.940, 0.105),
])
MOUTH_CORNER = 0.86
JOINTS = (4.95, 6.85, 7.80)       # body | rear | tail | caudal fin
AXIS = 1.335                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a blunt ridge, the widest
# point lies above half height, and the belly is broad. Each of the seven facets looks another way.
BODY_SHAPE = [(0.33, 0.028), (0.67, 0.115), (0.91, 0.265), (1.00, 0.45), (0.91, 0.71), (0.59, 0.94)]
REAR_SHAPE = [(0.36, 0.035), (0.70, 0.13), (0.92, 0.28), (1.00, 0.46), (0.89, 0.70), (0.54, 0.925)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.050, 0.070, 0.050, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, sloping down to the corner below the eye."""
    return 1.115 - d * (1.115 - 0.800) / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, 0.24], [0.085, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.020), (0.76, 0.062), (0.97, 0.145), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([1.74, 1.74, 1.73, 1.70, 1.68, 1.64, 1.46, 1.26], [(0.36, 0.024), (0.70, 0.078), (0.94, 0.185), (1.0, 0.66), (0.88, 0.84), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([1.14, 1.14, 1.14, 1.14, 1.14, 1.12, 1.06, 1.00], [(0.38, 0.02), (0.73, 0.070), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (1.14 - MOUTH_CORNER) / (1.69 - MOUTH_CORNER)
    gill = section([2.22, 2.22, 2.22, 2.26, 2.45, 2.42, 2.10, 1.68], [(0.34, 0.028), (0.68, 0.112), (0.92, 0.265), (1.0, 0.50), (0.91, 0.74), (0.55, 0.93)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.16, 0.19, 0.24, 0.29, 0.29, 0.24, 0.19, 0.16)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.14, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 1.425, z(0.080)), (0.130, 1.410, z(0.092)), (0.225, 1.365, z(0.120)), (0.285, mouth(0.14) + 0.150, z(0.160))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.36, [(0.43, 0.035), (0.78, 0.13), (0.97, 0.36)]),
        snout(0.60, [(0.41, 0.027), (0.76, 0.115), (0.96, 0.30)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([3.25, 3.25, 3.25, 3.25, 3.28, 3.30, 3.20, 3.05], BODY_SHAPE),
        section(3.85, BODY_SHAPE),
        section(4.42, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.70, REAR_SHAPE),
        section(6.30, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(7.35, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 12, 15, 17
EYE = dict(d=1.115, y=1.840, radius=0.212)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.28    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "eye": (398, 156), "jaw": (440, 156), "mouth": (500, 156), "gills": (500, 166), "lip": (500, 176), "teeth": (400, 196),
          "dorsal_1": (2, 170), "dorsal_2": (150, 170), "anal": (276, 170), "pectoral": (276, 217), "pelvic": (403, 223)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 12           # rays of the dorsal fin
SHARED = 8                      # the bones part behind this spine; both show its membrane, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.30, 0.54, 0.72, 0.80, 0.79, 0.755, 0.72, 0.685, 0.65, 0.62, 0.60]
    soft = [0.605, 0.61, 0.61, 0.60, 0.59, 0.575, 0.56, 0.54, 0.515, 0.48, 0.43, 0.35]
    bases = np.concatenate([np.linspace(2.80, 5.42, SPINES), np.linspace(5.58, 6.92, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 22], [18, 34, 44, 52, 68]))


def anal_rays():
    lengths = [0.20, 0.36, 0.47, 0.56, 0.57, 0.56, 0.54, 0.51, 0.47, 0.42, 0.34]
    bases = np.concatenate([[5.45, 5.57, 5.70], np.linspace(5.83, 6.72, 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [36, 48, 70]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [8.74, 8.760, 8.900, 9.180, 9.440, LENGTH + 0.02, 9.57])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.140, 0.425, 0.830, 1.140, 1.292, 1.360])
    caudal = [((7.80 + 0.06 * (1 - abs(t)), AXIS + 0.365 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long and pointed: the upper rays reach over four times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.42, 0.68, 0.98, 1.34, 1.80, 2.17, 2.22])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-34, -12, -1, 1.5]))
        base = np.array([0.03 * t, 0.145 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.12, 0.27), (1.33, 0.18), (1.27, 0.03), (1.10, -0.10), (0.90, -0.20), (0.68, -0.27)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.11, -0.11, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    more = dict(pad=0.045)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 3, 5, 7, SHARED + 1], embed=0.12, **more),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1], embed=0.12, **more),
        "anal": Fin(anal, [0, 2, 5, 10], embed=0.12, **more),
        "caudal": Fin(caudal, [0, 1, 3, 6, 9, 12, 15, 17, 18], embed=0.24, **more),
        "pectoral": Fin(pectoral, [0, 2, 5, 9, 14], embed=0.12, **more),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.12, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.610, 0.960, z(2.66)])
PECTORAL_ALONG = unit([0.25, 0.00, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.20, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.240, 0.300, z(2.90)])
PELVIC_ALONG = unit([0.26, -0.07, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.55, 0))
    body = model.bone("body", "root", (0, 1.55, z(3.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.76, z(0.92)))
    model.bone("dorsal_fin_1", "body", (0, float(top(2.80)), z(2.80)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(5.45)), z(5.45)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 1.8, z(0.45)), island="mouth")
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
    for index, mesh, reach, share in ((FIRST_REAR, rear, 0.22, 0.70), (FIRST_TAIL, tail, 0.20, 0.70), (FIRST_CAUDAL, caudal, 0.10, 0.62)):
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
    def jaw_ring(d, scale=1.0, tongue=0.060):
        lip, *below = chin_points(d, scale)
        ring = rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.005, z(d)), *below], d)
        ring[2:, 2] += np.interp(d, [0.0, 0.16], [1, 0]) * np.array([0.015, 0.045, 0.055])      # the chin recedes under the lip
        return ring
    chin = Loft([jaw_ring(0.0, 0.99, tongue=0.005), jaw_ring(0.16), jaw_ring(0.42), jaw_ring(0.91, 1.015) - (0, 0.007, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i == 0:       # the front edge of the lip, seen as soon as the mouth opens a little
            jaw.add(points, patch("lip", 4), outward=(0, 1, 0), island="lip")
        elif k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.98, z(0.5)) if i == 0 else (0, 0.88, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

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


TOOTH_ROWS = [(0.0, 0.140), (0.150, 0.172), (0.255, 0.255), (0.370, 0.500)]    # half width and length `d` of the row behind the lips
TOOTH_HEIGHT = 0.200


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
                points.append((x * inset, mouth(d) + sign * (tip * TOOTH_HEIGHT - 0.012), z(d + (0.035 + 0.09 * tip if sign > 0 else 0.0))))
                uvs.append((left + along[j] * DENSITY, top_row + (height * tip if sign < 0 else height * (1 - tip))))
            for side in (1, -1):
                mesh.add([(x * side, y, at) for x, y, at in points], uvs, outward=(side * 0.4, 0, -1), island="teeth", attrs=[(0, 0)] * 4, mirrored=side < 0)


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

    foot, rim, dome = circle(SOCKET, -0.012), circle(EYE_RIM, 0.032), circle(0.66, 0.066)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.045)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

DOT_BLUE = (92, 224, 255)
BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00],
                 [(62, 74, 98), (76, 88, 114), (102, 112, 140), (152, 152, 178), (198, 186, 202), (222, 206, 212), (236, 224, 226), (246, 241, 239)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(66, 76, 96), (82, 88, 110), (118, 116, 136), (172, 154, 168), (204, 180, 186), (226, 208, 208), (242, 235, 233)])
LATERAL_LINE = ([2.40, 2.80, 3.30, 4.00, 4.95, 5.70, 6.30, 6.85, 7.35, 7.80],
                [2.080, 2.230, 2.320, 2.300, 2.110, 1.850, 1.640, 1.475, 1.370, 1.335])
ROWS_ABOVE = 7      # rows of scales between the lateral line and the back
ROW = 0.112         # height of those below it at the shoulder
SCALE_LENGTH = 4 / DENSITY
BLOTCH = 6.20       # the dark mark at the foot of the soft dorsal fin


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
    narrow = np.interp(d, [3.2, 5.0, 6.9], [1.0, 0.92, 0.75])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(0.12, 1.8, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: steel blue-grey back, rosy silver flank, pale belly.
    colour = ramp(t + 0.03 * (noise(d * 1.5, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.86, t) * step(7.85, 7.5, d) * (t > 0.02)
    # a rosy brown warmth over the shoulder and along the middle, a blue one over the upper flank
    colour = mix(colour, (150, 112, 122), 0.24 * step(0.35, 0.75, noise(d * 1.1, t * 5, 9)) * step(0.72, 0.45, t))
    band = step(0.12, 0.24, t) * step(0.52, 0.38, t) * step(2.5, 2.9, d) * step(7.4, 5.8, d)
    colour = mix(colour, (100, 148, 204), 0.36 * band)
    # each scale: a silvery middle and a darker hind edge
    colour *= (1 + scaled * (0.045 * step(0.80, 0.25, np.hypot((cx - 0.45) * 1.6, across)) + 0.05 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.30, 0.12, np.abs(cx - 0.90 + 0.30 * across ** 2)), 0.6 * step(0.72, 0.98, across))
    colour = mix(colour, (72, 70, 92), scaled * np.interp(t, [0.0, 0.35, 0.62, 0.86], [0.22, 0.21, 0.15, 0.05]) * edge)
    colour = mix(colour, (246, 242, 246), scaled * 0.22 * (chance > 0.70) * (across < 0.6) * (cx < 0.75) * step(0.30, 0.50, t))    # single scales catch the light
    # lateral line: a thin pale row
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0115) & (d > 2.46) & (d < 7.80)
    colour = mix(colour, (206, 204, 218), 0.38 * line * (cx < 0.75))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.0, 1.05, 1.04, 1.0, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(d * 1.9, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: rosy, turning into the fin
    colour = mix(colour, (172, 142, 156), 0.55 * step(6.9, 7.9, d) * step(1.0, 0.70, t))
    # a dark line where the dorsal fin stands, and the dark mark under its last rays
    colour *= (1 - 0.16 * (t < 0.0095) * (d > 2.80) * (d < 6.95))[..., None]
    colour = mix(colour, (52, 32, 40), 0.80 * step(1.15, 0.75, np.hypot((d - BLOTCH) / 0.27, t / 0.075)))
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with the black axil above it
    colour *= (1 - 0.30 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    colour = mix(colour, (222, 212, 216), 0.60 * step(1.05, 0.75, np.hypot((d - 2.66) / 0.19, (y - 0.940) / 0.235)))
    axil = np.hypot((d - 2.70) / 0.115, (y - 1.155 - 0.30 * (d - 2.70)) / 0.055)
    colour = mix(colour, (30, 24, 34), 0.85 * step(1.25, 0.75, axil))
    colour = dots(colour, mask & (ring > GILL_RING - 0.6), d, t, column, number, xs, ys)
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 1.0, GILL_RING - 0.1, ring) * step(0.36, 0.28, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def dots(colour, where, d, t, column, number, xs, ys):
    """The turquoise dots, one to a scale at most: strewn over the back, strung along the rows of scales
    on the upper flank. Between them on the back a few small black ones. All are two texels wide with a
    faint glow, so that from afar they melt into a blue sheen instead of flickering."""
    where = where & (t > 0.045) & (t < 0.53) & (d > 2.05) & (d < 7.5)
    cells = np.unique(np.stack([number[where], column[where]], axis=1), axis=0)
    order = np.argsort(paintkit.cell_random(cells[:, 1], cells[:, 0] + 90, 17))
    blue, black = [], []
    for n, c in cells[order]:
        here = where & (number == n) & (column == c)
        if here.sum() < 7:
            continue
        cx, cy = xs[here].mean(), ys[here].mean()
        share, at = float(t[here].mean()), float(d[here].mean())
        chance, kind = paintkit.cell_random(c, n + 70, 18), paintkit.cell_random(c, n + 7, 21)
        thin = np.interp(at, [2.1, 2.7, 5.4, 7.4], [0.35, 1.0, 1.0, 0.45])
        near = lambda taken, reach: any(abs(cx - a) < reach and abs(cy - b) < reach * 0.8 for a, b in taken)
        px, py = int(cx), int(cy)
        if share < 0.33 and kind < 0.17 * thin and not near(black, 9) and not near(blue, 4):
            black.append((cx, cy))
            area = np.s_[py:py + 2, px:px + 2]
            colour[area] = mix(colour[area], (32, 32, 50), np.full(colour[area].shape[:2], 0.72))
            continue
        # sparse on the back, dense between the eighth and the third row, thinning out below
        if chance > thin * np.interp(share, [0.05, 0.22, 0.29, 0.42, 0.53], [0.22, 0.30, 0.74, 0.66, 0.12]):
            continue
        string = share > 0.25
        if near(blue, 3.4 if string else 7) or near(black, 4):
            continue
        blue.append((cx, cy))
        strong = 0.95 if paintkit.cell_random(c, n, 19) > 0.5 else 0.66
        tall = 2 if not string or paintkit.cell_random(c, n, 20) > 0.55 else 1
        glow = np.s_[py - 1:py + tall + 1, px - 1:px + 3]
        colour[glow] = mix(colour[glow], DOT_BLUE, np.full(colour[glow].shape[:2], 0.16 * strong))
        area = np.s_[py:py + tall, px:px + 2]
        colour[area] = mix(colour[area], DOT_BLUE, np.full(colour[area].shape[:2], strong))
    return colour


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Dark slate forehead over a rosy violet cheek; bare, smooth snout. Its shapes are the bones under the skin."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 5.5, block(t) * 13, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    head = mix(head, (146, 134, 164), 0.50 * step(1.30, 0.75, d) * step(0.72, 0.42, t))     # the darker, bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.04, 1.0, 0.98, 0.95, 1.0])[..., None]
    head *= (1 + 0.09 * (fleck - 0.5))[..., None]
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (92, 88, 116), 0.40 * step(1.85, 1.30, away))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(1.720, 2.02), (1.745, 1.65), (1.735, 1.25), (1.660, 0.92), (1.460, 0.70), (1.20, 0.635)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.635, 0.70, 0.92, 1.25, 1.65, 2.02], [1.20, 1.46, 1.66, 1.735, 1.745, 1.72])) & (y < 2.02)
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    cheek = (~behind & (d > 0.86) & (y > 0.62)) * step(1.78, 1.30, y)
    head = mix(head, (214, 178, 184), 0.40 * cheek * sides * step(0.90, 1.20, d))
    head *= (1 + cheek * sides * (0.07 * step(0.55, 0.10, np.hypot(d - 1.38, (y - 1.18) * 0.9)) - 0.12 * step(0.14, 0.02, cheek_line)))[..., None]
    head = mix(head, (222, 208, 218), 0.45 * behind * sides * step(0.020, 0.04, cheek_line) * step(0.17, 0.08, cheek_line) * step(2.02, 1.75, y))
    head = mix(head, (160, 136, 116), 0.40 * behind * sides * step(0.14, 0.26, cheek_line) * step(1.95, 1.6, y))      # olive brown plate of the gill cover
    head = mix(head, (92, 74, 92), 0.50 * sides * (cheek_line < 0.014) * step(2.00, 1.60, y))
    # scales on cheek and gill cover; snout and the flange of the preopercle are bare
    scale_row = np.floor(ys / 4.0)
    in_row = np.abs(ys / 4.0 - scale_row - 0.5) * 2
    scale_along = (xs + 0.5) / 4.0 + 0.5 * (scale_row % 2)
    rim = (scale_along - np.floor(scale_along) > 0.70) & (in_row < 0.8)
    scaly = sides * np.maximum(step(1.42, 1.60, d) * (y > 2.0) * step(0.10, 0.2, t), ((cheek > 0.5) & (away > 1.7) & (d > 1.22) & (cheek_line > 0.13)) | (behind & (cheek_line > 0.17)))
    head *= (1 + 0.02 * scaly)[..., None]
    head = mix(head, (104, 84, 102), 0.15 * scaly * rim)
    # pale membrane along the hind edge of the gill cover, darker above it
    head = mix(head, (228, 222, 226), 0.70 * (ring > GILL_RING - 0.12) * (k > 3.6) * (k < 6.6))
    head = mix(head, (66, 56, 78), 0.40 * (ring > GILL_RING - 0.14) * (k > 2.9) * (k <= 3.6))
    # the yellow of the throat, on the membrane under the gill cover
    throat = step(0.76, 0.84, t) * step(1.0, 0.93, t) * step(1.20, 1.55, d) * step(GILL_RING - 0.02, GILL_RING - 0.25, ring)
    head = mix(head, (212, 180, 62), 0.62 * throat)
    # a yellowish tinge behind the corner of the mouth
    head = mix(head, (206, 180, 122), 0.28 * step(1.0, 0.2, np.hypot((d - 1.10) / 0.26, (y - 0.85) / 0.20)) * sides)

    # Thick lips, a fold behind them that runs down with the upper jaw bone, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.14, 0.36, 0.66, 0.88], [0.110, 0.125, 0.135, 0.080])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.04) & (d < 0.89)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.028) & (d > 0.10)
    head = mix(head, (186, 166, 180), 0.80 * lip)
    head = mix(head, (222, 210, 222), 0.50 * lip * (y < cleft + 0.5 * height))
    head = mix(head, (62, 50, 70), 0.60 * fold)
    head = mix(head, (60, 40, 54), 0.85 * step(0.93, 0.84, d) * (y > cleft - 0.05) * (y < cleft + 0.018))
    for at in ((0.735, 1.715), (0.815, 1.765)):
        head = mix(head, (34, 28, 42), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.024))
    return head


def paint_jaw(attrs):
    """Pale lower jaw with a bluish white, swollen lip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 234, 246), (230, 226, 238), (226, 216, 224), (234, 226, 228), (242, 238, 238)])
    colour = mix(colour, (128, 112, 132), 0.45 * (np.abs(k - 1.72) < 0.13) * step(0.08, 0.16, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 5, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (96, 74, 92), 0.45 * (k < 1.09))


def paint_eye(attrs):
    """Golden iris, coppery orange above, a bright ring around the pupil, one highlight; around it the
    dark raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(228, 200, 142), (234, 190, 104), (222, 140, 60), (176, 82, 42)])
    colour = mix(colour, (120, 60, 40), 0.40 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.64))[..., None], (248, 222, 150), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 12, 20), colour)
    colour = np.where((radius > 0.95)[..., None], (52, 40, 52), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.3], [(176, 156, 168), (136, 120, 140), (100, 94, 120), (84, 86, 112)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.047), np.abs(b - 0.047)) < 0.0157)[..., None], (252, 250, 246), colour)
    return colour, radius <= SOCKET


RAY = 0.0115        # half the width of a fin ray, just over a texel in all


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 5 / DENSITY)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: bluish skin with
    turquoise streaks between strong spines, greyer behind, with the dark mark at the foot of the last rays."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(136, 148, 176), (140, 172, 208), (132, 188, 226)])
    soft = m.cell + m.across >= SPINES - 0.5
    colour = mix(colour, (156, 152, 176), 0.65 * step(SPINES - 3, SPINES + 2, m.cell + m.across))
    streak = np.abs(m.across - 0.5) < 0.24
    colour = mix(colour, (92, 214, 250), 0.55 * streak * ~soft * step(0.12, 0.35, m.along) * step(SPINES, SPINES - 4, m.cell))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 4, 7) - 0.5) - 0.18 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (110, 104, 132), RAY, 0.50, first=SPINES - 1), colour)
    thick = np.interp(m.along, [0, 1], [0.024, 0.014])
    spine = (m.ray < thick) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(84, 90, 116), (92, 112, 142), (150, 176, 190)]), colour)
    centre = SPINES + (BLOTCH - 5.58) / 1.34 * (SOFT - 1)
    colour = mix(colour, (52, 32, 40), 0.85 * step(1.2, 0.8, np.hypot((m.cell + m.across - centre) / 2.4, m.along / 0.36)))
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 7, SPINES - 1], [0.42, 0.34, 0.24, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, thick)) & (m.along <= 1.03))


def paint_anal(m):
    """Yellowish grey at the foot, bright blue along the edge; three stout spines in front."""
    colour = ramp(m.along, [0.0, 0.40, 0.70, 1.0], [(170, 158, 152), (172, 166, 146), (122, 160, 196), (84, 146, 226)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (104, 116, 150), RAY, 0.50, first=3)
    front = (m.ray < 0.020) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (204, 208, 220), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m):
    """Blue with a pale front edge along the spine and a yellowish foot."""
    colour = ramp(m.along, [0.0, 0.3, 0.65, 1.0], [(186, 176, 168), (152, 160, 164), (100, 146, 190), (70, 124, 204)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 112, 160), RAY, 0.50, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.45))[..., None], (168, 198, 220), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m, rays):
    """Rosy grey, darker along the hind margin, the lower lobe blue. The first ray is the lowest."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(206, 178, 188), (192, 164, 180), (174, 152, 176), (150, 134, 166)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.5) & (m.gap > 5 / DENSITY))
    blue = step(0.34, 0.10, m.position) * step(0.15, 0.65, m.along)
    colour = mix(colour, (92, 140, 246), 0.80 * blue)
    colour = mix(colour, mix(np.broadcast_to((130, 108, 138), colour.shape), (62, 88, 178), blue), 0.38 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, (66, 56, 82), 0.60 * (left < 0.055) * step(0.12, 0.3, m.position))
    colour, _ = paintkit.bleed(colour, m.inside, 3)      # the outermost rays lie half outside the fan: they take the colour beside them
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pectoral(m):
    """Translucent rosy, redder along the upper edge, with a pale root."""
    colour = ramp(m.along, [0.0, 0.10, 0.45, 1.0], [(232, 216, 218), (226, 188, 184), (226, 182, 176), (230, 194, 190)])
    colour *= (1 + 0.06 * (noise(m.position * 20, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (164, 112, 112), RAY, 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.024) & (m.cell + m.across < 0.45))[..., None], (182, 122, 120), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_teeth(colour, alpha):
    """In front two stout canines to a side, behind them a row of small cones; the upper row hangs, the lower stands."""
    left, up = LAYOUT["teeth"]
    ivory, root = (250, 244, 228), (222, 204, 178)
    for start, wide, tall in ((1, 2, 6), (4, 3, 9), (8, 2, 6), (12, 2, 4), (15, 2, 4), (18, 2, 3), (21, 2, 3), (24, 1, 2)):
        for upper in (True, False):
            for j in range(tall):
                here = max(1, int(np.ceil(wide * (1 - j / tall))))       # pointed
                at = up + j if upper else up + 12 + 9 - j
                colour[at, left + start:left + start + here] = root if j == 0 else ivory
                alpha[at, left + start:left + start + here] = True


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (164, 98, 106)), ("gills", (86, 40, 48)), ("lip", (142, 128, 146))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    beyond = (xs > np.nonzero(mask)[1].max() - 4) & (xs < LAYOUT["caudal"][0] - 1) & (ys < LAYOUT["dorsal_1"][1] - 2)
    alpha &= ~(beyond & ~mask)
    alpha &= ~(mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    paint_teeth(colour, alpha)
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

GAPE = 34     # degrees the lower jaw drops for a prey


def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 2.80
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.8, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 12 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.9 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: one and a half tail beats a second for 0.8 lengths. The deep front stays stiff and the drive
    # comes from the rear; the pectoral fins trail half spread, the dorsal fin is lowered.
    swim = animkit.Clip(0.66, 16)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.4, 50), ("tail", 9.0, 105), ("caudal_fin", 13.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.40, 0.24)
    clips["swim"] = swim

    # Fleeing or striking: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 8, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 10, sign * 8))
    fold_dorsal(dart, 0.58, 0.36)
    dart.hold("anal_fin", "position", (0, 0.14, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.72 - 1.55 + 0.60 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -20), ("caudal_fin", -19)):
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
