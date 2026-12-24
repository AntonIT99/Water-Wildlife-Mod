"""Garibaldi (Hypsypops rubicundus), adult and young: model, textures and animations.

    python tools/species/garibaldi.py            writes the asset files, with a second texture for the young
    python tools/species/garibaldi.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin. Proportions are measured from photographs exactly from the side: the scales end at
77 % of the total length, the body is 39 % of it deep and, by photographs of the face, 17 % wide.
The fish has one colour, so its form has to come from the cross-section and from soft relief.
One model carries two textures: the orange adult and the young, deeper orange with electric-blue lines and spots.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "garibaldi"
WIDTH, HEIGHT = 512, 256
DENSITY = 96        # texels per unit: a texel is 0.65 mm of fish, and a scale of the flank 7 x 9 texels
EYE_DENSITY = 150
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The dent in the forehead above the
# eye, with the hump of the nape behind it, is what makes the face of an old garibaldi.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.925, 0.760, 0.090),
    (0.035, 0.965, 0.735, 0.118),
    (0.090, 1.020, 0.700, 0.143),
    (0.170, 1.105, 0.655, 0.168),
    (0.250, 1.195, 0.595, 0.202),
    (0.330, 1.270, 0.540, 0.232),
    (0.420, 1.450, 0.475, 0.256),
    (0.500, 1.545, 0.425, 0.272),
    (0.600, 1.630, 0.370, 0.288),
    (0.750, 1.722, 0.310, 0.310),
    (0.920, 1.770, 0.262, 0.328),
    (1.200, 1.790, 0.226, 0.338),
    (1.500, 1.765, 0.220, 0.334),
    (1.800, 1.700, 0.232, 0.308),
    (2.100, 1.565, 0.285, 0.258),
    (2.420, 1.340, 0.400, 0.190),
    (2.650, 1.150, 0.495, 0.142),
    (2.800, 1.080, 0.530, 0.115),
    (2.950, 1.050, 0.545, 0.088),
    (3.100, 1.045, 0.545, 0.056),
])
MOUTH_CORNER = 0.170
JOINTS = (2.10, 2.75, 3.08)       # body | rear | tail | caudal fin
AXIS = 0.795                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seen from the front the fish is an egg:
# widest low down, at the root of the pectoral fins, and narrowing evenly to the back.
BODY_SHAPE = [(0.32, 0.033), (0.56, 0.125), (0.78, 0.300), (1.00, 0.63), (0.91, 0.80), (0.56, 0.945)]
REAR_SHAPE = [(0.34, 0.038), (0.60, 0.135), (0.82, 0.300), (1.00, 0.59), (0.92, 0.77), (0.57, 0.935)]
TAIL_SHAPE = [(0.44, 0.050), (0.74, 0.165), (0.91, 0.330), (1.00, 0.54), (0.95, 0.70), (0.63, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.007, 0.018, 0.026, 0.022, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it slopes down to the corners, which looks grumpy."""
    return 0.848 - d * (0.848 - 0.735) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.94 * w, b + 0.45 * (m - b), z(d)), (0.60 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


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
    ring[:, 2] += np.interp(d, [0.0, 0.09], [0.040, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.018), (0.76, 0.070), (0.89, 0.175), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.42, 0.42, 0.46, 0.55, 0.58, 0.54, 0.44, 0.36], [(0.41, 0.022), (0.70, 0.09), (0.85, 0.225), (1.0, 0.70), (0.89, 0.85), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.335, 0.335, 0.340, 0.36, 0.36, 0.33, 0.28, 0.24], [(0.46, 0.018), (0.80, 0.075), (0.98, 0.2), (1.0, 0.7), (0.90, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.36 - MOUTH_CORNER) / (z(0) * -1 + cheek[k][2] - MOUTH_CORNER)
    gill = section([0.76, 0.76, 0.80, 0.865, 0.890, 0.830, 0.655, 0.50], [(0.34, 0.03), (0.60, 0.115), (0.82, 0.28), (1.0, 0.59), (0.92, 0.77), (0.56, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.95
    fork[:, 2] += (0.09, 0.11, 0.13, 0.14, 0.14, 0.13, 0.11, 0.09)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.035, [(0.48, 0.05), (0.84, 0.17), (1.0, 0.46)])
    lip[:4] = [(0, 0.942, z(0.012)), (0.056, 0.938, z(0.020)), (0.097, 0.924, z(0.040)), (0.121, mouth(0.05) + 0.050, z(0.062))]
    return [
        snout(0.00, [(0.50, 0.08), (0.86, 0.26), (1.0, 0.60)]),
        lip,
        snout(0.090, [(0.46, 0.035), (0.82, 0.13), (0.98, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.22, 1.22, 1.22, 1.24, 1.25, 1.25, 1.18, 1.10], BODY_SHAPE),
        section(1.65, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.42, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.93, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.378, y=1.005, radius=0.084)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
SOCKET = 1.42    # and the raised, fleshy rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (314, 2), "pectoral": (423, 2), "dorsal_2": (314, 119), "pelvic": (314, 210), "eye": (442, 84), "jaw": (482, 78),
          "mouth": (482, 126), "gills": (492, 126), "dorsal_1": (2, 179), "anal": (152, 178)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 14           # rays of the dorsal fin
SPLIT = 12                      # the ray that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def dorsal_rays():
    """Spines whose tips form a low, level edge, then soft rays that run out into a high, pointed lobe."""
    bases = np.linspace(0.93, 2.03, SPINES)
    tips = bases + np.interp(np.arange(SPINES), [0, 3, 11], [0.07, 0.13, 0.21])
    heights = np.interp(tips, [1.00, 1.11, 1.30, 1.60, 1.90, 2.24], [1.835, 1.925, 1.985, 1.985, 1.925, 1.838])
    rays = [((d, float(top(d))), (a, b)) for d, a, b in zip(bases, tips, heights)]
    lobe = [(2.36, 1.838), (2.50, 1.862), (2.64, 1.892), (2.78, 1.918), (2.92, 1.935), (3.06, 1.932), (3.185, 1.895), (3.265, 1.810),
            (3.195, 1.690), (3.105, 1.560), (3.025, 1.435), (2.955, 1.325), (2.89, 1.225), (2.83, 1.145)]
    return rays + [((d, float(top(d))), tip) for d, tip in zip(np.linspace(JOINTS[0], 2.70, SOFT), lobe)]


def anal_rays():
    """Two spines, the first short, and twelve soft rays with a pointed lobe like the one above."""
    tips = [(2.10, 0.205), (2.24, 0.128), (2.36, 0.080), (2.48, 0.050), (2.60, 0.030), (2.73, 0.014), (2.87, 0.005), (3.010, 0.004),
            (3.045, 0.075), (2.990, 0.170), (2.935, 0.260), (2.880, 0.345), (2.830, 0.420), (2.780, 0.480)]
    return [((d, float(bot(d))), tip) for d, tip in zip(np.linspace(1.99, 2.67, len(tips)), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # Two broad lobes with round ends; the outline from the notch to the outer edge.
    spread = np.linspace(-1, 1, 23)
    share = np.linspace(0, 1, 9)
    far = np.interp(np.abs(spread), share, [3.530, 3.730, 3.880, 3.960, 3.995, 4.001, 3.965, 3.870, 3.700])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.030, 0.085, 0.175, 0.275, 0.375, 0.465, 0.530, 0.550])
    caudal = [((3.06 + 0.03 * (1 - abs(t)), AXIS + 0.225 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 17):  # a large round fan, the rays above the middle the longest
        length = np.interp(t, [-1, -0.75, -0.4, 0, 0.4, 0.75, 1], [0.42, 0.54, 0.66, 0.745, 0.780, 0.755, 0.690])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-62, -20, 13]))
        base = np.array([0.022 * t, 0.080 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.52, 0.150), (0.665, 0.120), (0.620, 0.020), (0.530, -0.065), (0.425, -0.120), (0.310, -0.150)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.050, -0.050, 6), pelvic_tips)]
    more = dict(pad=0.026, embed=0.055)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 9, SPLIT], **more),
        "dorsal_2": Fin(second, [0, 4, 8, 11, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 7, 10, 13], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 19, 22], pad=0.026, embed=0.09),
        "pectoral": Fin(pectoral, [0, 4, 8, 12, 16], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.295, 0.715, z(1.00)])
PECTORAL_ALONG = unit([0.52, -0.10, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.32, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.110, 0.285, z(1.20)])
PELVIC_ALONG = unit([0.16, -0.26, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.95, 0))
    body = model.bone("body", "root", (0, 0.95, z(1.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.715, z(0.19)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.93)), z(0.93)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.99)), z(1.99)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.2, z(0.1)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, taper in ((FIRST_REAR, rear, (0.85, 0.94, 1)), (FIRST_TAIL, tail, (0.85, 0.94, 1)), (FIRST_CAUDAL, caudal, (0.70, 0.88, 1))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * taper + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j], 0) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.020):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.012, 0.97, tongue=0.002), jaw_ring(0.050), jaw_ring(0.105), jaw_ring(0.190, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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

    foot, rim, dome = circle(SOCKET, -0.008), circle(EYE_RIM, 0.024), circle(0.66, 0.038)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.026)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, and a dark orange is a brown. So red
# stays near its limit everywhere, and form is painted by turning the hue: towards yellow where the
# body swells, towards red where it falls away.

DEEP = (240, 62, 4)             # folds, bases of the fins, the back
RED = (255, 88, 8)
LIGHT = (255, 146, 30)          # where the form swells
LIPS = (255, 172, 82)
FLANK = ([0.00, 0.07, 0.18, 0.34, 0.52, 0.70, 0.86, 1.00],
         [(255, 84, 8), (255, 90, 8), (255, 100, 10), (255, 108, 12), (255, 110, 14), (255, 112, 16), (255, 120, 20), (255, 136, 30)])

# The rows of scales follow the flank and close ranks towards the tail. Row 0 passes over the root of
# the pectoral fin. By counts of 27 to 30 along the body the scales are large.
ROW_ZERO = ([0.85, 1.80, 2.40, 3.20], [0.800, 0.815, 0.800, 0.795])
ROW_WIDTH = ([0.85, 1.70, 2.20, 2.60, 3.20], [0.0980, 0.0960, 0.0820, 0.0660, 0.0560])
SCALE_LENGTH = ([0.0, 0.85, 1.80, 3.20], [0.0780, 0.0780, 0.0750, 0.0600])
_AT = np.linspace(0, 3.6, 1801)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h):
    """Row and column of the scale at a place, and where on it the place lies: from its middle, -1..1
    across the row, and 0..1 from its front to its free rear edge."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = np.interp(d, _AT, _COLUMNS) + 0.5 * (number % 2)
    column = np.floor(along)
    return number, column, (row - number) * 2, along - column


def blob(d, y, at, size):
    """1 in the middle of a soft oval, 0 outside it."""
    return np.clip(1 - ((d - at[0]) / size[0]) ** 2 - ((y - at[1]) / size[1]) ** 2, 0, 1)


def fold(d, y, points, width, taper=True):
    """A soft crease: 1 on the line, 0 beyond `width`; it runs out towards both ends."""
    line, way = paintkit.polyline_distance(d, y, points)
    return step(width, width * 0.25, line) * (np.clip(4 * np.minimum(way, 1 - way) + 0.35, 0, 1) if taper else 1)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)

    colour = ramp(t, *FLANK)
    colour = mix(colour, LIGHT, 0.34 * blob(d, y, (1.35, 1.02), (0.95, 0.52)))       # the swell of the flank
    colour = mix(colour, (255, 106, 10), 0.60 * step(2.35, 3.05, d))
    colour = mix(colour, RED, 0.30 * (noise(d * 3.2, h * 3.2, 1) - 0.35))
    # Scales: each a touch lighter in front, with a deeper free edge; the edges link up into upright bows.
    bow = cx + 0.30 * across ** 2
    edge = step(0.74, 0.88, bow) * step(1.24, 1.08, bow)
    shown = step(0.97, 0.90, t) * step(3.16, 3.02, d) * step(0.0, 0.04, t) * np.interp(t, [0.1, 0.5, 0.9], [1.0, 0.85, 0.55])
    colour = mix(colour, DEEP, 0.36 * edge * shown * (0.7 + 0.6 * chance))
    colour = mix(colour, LIGHT, 0.20 * step(0.10, 0.25, bow) * step(0.70, 0.45, bow) * shown * (0.5 + chance))
    # The lateral line climbs from the gill cover and follows the back; it ends below the soft dorsal fin.
    line = fold(d, h, [(0.92, 1.24), (1.15, 1.40), (1.50, 1.47), (1.90, 1.40), (2.25, 1.24)], 0.020)
    colour = mix(colour, DEEP, 0.40 * line)
    # redder along the bases of the fins
    colour = mix(colour, DEEP, 0.55 * step(0.075, 0.0, t) * step(0.86, 1.0, d) * step(2.85, 2.65, d))
    colour = mix(colour, DEEP, 0.35 * step(0.945, 1.0, t) * step(1.95, 2.05, d) * step(2.80, 2.65, d))
    colour = mix(colour, (236, 80, 8), 0.60 * step(3.00, 3.09, d))      # the last scales go over into the fin
    # shadow behind the gill cover and round the root of the pectoral fin
    colour = mix(colour, DEEP, 0.75 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 6.6))
    colour = mix(colour, DEEP, 0.45 * step(0.0, 0.8, blob(d, y, (1.03, 0.70), (0.16, 0.18))))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, h), colour)


def paint_head(mask, y, d, k, ring, t, h):
    """Bulges and folds of the heavy face: brow, cheek, gill cover, and the hump of the nape."""
    sides = step(0.93, 0.80, t)     # on the level throat a height says nothing about the place
    head = ramp(t, [0.0, 0.10, 0.28, 0.50, 0.75, 1.0], [(255, 88, 8), (255, 96, 8), (255, 104, 10), (255, 111, 14), (255, 118, 18), (255, 138, 30)])
    head = mix(head, (255, 138, 28), 0.65 * step(0.34, 0.08, d))                     # the snout is yellower
    head = mix(head, RED, 0.34 * (noise(d * 5, h * 5, 2) - 0.3))

    # the nape: a red hump behind a dent that runs down towards the upper edge of the eye
    head = mix(head, DEEP, 0.60 * step(0.075, 0.015, np.abs(d - 0.345 - 0.35 * t)) * step(0.36, 0.20, t))
    head = mix(head, LIGHT, 0.30 * step(0.10, 0.0, np.abs(d - 0.52 - 0.3 * t)) * step(0.34, 0.16, t))
    head = mix(head, DEEP, 0.34 * step(0.045, 0.010, np.abs(d - 0.155)) * step(0.42, 0.2, t))
    head = mix(head, LIGHT, 0.45 * sides * blob(d, y, (0.24, 1.08), (0.10, 0.07)))
    # the cheek swells below the eye, the gill cover behind it
    head = mix(head, LIGHT, 0.60 * sides * blob(d, y, (0.42, 0.72), (0.17, 0.15)))
    head = mix(head, LIGHT, 0.50 * sides * blob(d, y, (0.755, 0.80), (0.09, 0.24)))
    head = mix(head, DEEP, 0.55 * sides * fold(d, y, [(0.25, 0.905), (0.33, 0.868), (0.43, 0.868), (0.52, 0.91)], 0.030))   # below the eye
    head = mix(head, DEEP, 0.55 * sides * fold(d, y, [(0.18, 0.74), (0.225, 0.69), (0.28, 0.645)], 0.030))                  # from the corner of the mouth
    head = mix(head, DEEP, 0.80 * sides * fold(d, y, [(0.640, 1.02), (0.645, 0.86), (0.615, 0.70), (0.545, 0.585), (0.45, 0.53)], 0.026))  # preopercle
    head = mix(head, DEEP, 0.40 * sides * fold(d, y, [(0.50, 1.06), (0.66, 1.13), (0.84, 1.17)], 0.040))                    # above the gill cover
    # small scales on nape and gill cover
    number, column, across, cx = scales(d, h)
    bow = cx + 0.30 * across ** 2
    scaled = step(0.42, 0.62, d) * step(0.95, 0.86, t)
    head = mix(head, DEEP, 0.22 * step(0.74, 0.88, bow) * step(1.24, 1.08, bow) * scaled)
    # edge of the gill cover: a light brim before the slit
    brim = (k > 3.05) & (k < 6.6)
    head = mix(head, LIGHT, 0.45 * (ring > GILL_RING - 0.17) * brim)
    head = mix(head, DEEP, 0.55 * (ring > GILL_RING - 0.045) * brim)

    # Thick lips, a groove behind them, one nostril a side as in all damselfishes.
    cleft = mouth(d)
    height = np.interp(d, [0.035, 0.090, 0.135, 0.185], [0.062, 0.050, 0.038, 0.014])
    front = (y > cleft - 0.012) & (d < 0.180)
    lip = front & ((ring < 1) | (y < cleft + height))
    groove = np.maximum(step(1.9, 1.0, ring) * (k < 3.4), front * step(cleft + height + 0.034, cleft + height, y)) * ~lip * (d < 0.2)
    head = mix(head, LIPS, 0.88 * lip)
    head = mix(head, DEEP, 0.70 * groove)
    head = mix(head, (150, 44, 16), 0.80 * step(0.180, 0.160, d) * (y > cleft - 0.02) * (y < cleft + 0.0105))
    head = mix(head, (150, 36, 6), 0.75 * (np.hypot(d - 0.225, y - 1.035) < 0.0125))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.7, 2.2, 3.0, 4.0], [LIPS, (255, 158, 62), (255, 124, 20), (255, 126, 22), (255, 136, 28)])
    colour = mix(colour, DEEP, 0.40 * (np.abs(k - 1.95) < 0.17) * step(0.02, 0.05, d))      # fold under the lower lip
    colour = mix(colour, LIPS, 0.9 * step(1.1, 0.4, ring))      # the foremost facet is the lip
    return mix(colour, (170, 56, 20), 0.55 * (k < 1.12))


def paint_eye(attrs):
    """Dark pupil in a pale blue-grey iris with a yellowish tinge below, one highlight; around it the
    orange, fleshy rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.9], [(226, 214, 168), (198, 214, 214), (150, 182, 196)])
    colour = np.where((radius > 0.84)[..., None], (112, 118, 112), colour)
    colour = np.where((np.abs(radius - 0.56) < 0.07)[..., None], (236, 238, 224), colour)
    colour = np.where((radius <= 0.50)[..., None], (20, 20, 30), colour)
    rim = ramp(b, [-1.4, -0.5, 0.5, 1.4], [(255, 118, 10), (255, 128, 12), (255, 150, 30), (255, 134, 18)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = np.where(((radius > 1.0) & (radius < 1.10))[..., None], (222, 84, 8), colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.24)) < 0.105)[..., None], (248, 250, 248), colour)


THIN = 0.0062   # half a ray, a little more than half a texel


def membrane(m, base, middle, tip, seed, strength=0.36, groove=0.24, branch=0.45, first=0):
    """A glowing membrane with lighter rays and a deeper groove beside each. Soft rays split in two
    beyond `branch` of their length. Where rays stand closer than the texels can tell apart, they fade."""
    colour = ramp(m.along, [0.0, 0.12, 0.55, 1.0], [mix(np.array(base, float), DEEP, 0.5), base, middle, tip])
    colour = mix(colour, DEEP, 0.18 * (noise(m.position * 34, m.along * 4, seed) - 0.35))
    room = step(1.8 / DENSITY, 4.0 / DENSITY, m.gap)
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    colour = mix(colour, DEEP, groove * room * m.inside * (m.ray > THIN * 1.2) * (m.ray < THIN * 3.2))
    return mix(colour, LIGHT, strength * room * np.maximum(m.ray < THIN, 0.6 * twig))


def scallop(m, depth):
    return 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    soft = m.cell >= SPINES - 1
    colour = membrane(m, (255, 106, 10), (255, 120, 14), (255, 100, 10), 7, first=SPINES)
    colour = np.where(((m.ray < THIN * 1.2) & ~soft)[..., None], mix(colour, LIGHT, 0.40), colour)
    limit = np.where(soft, scallop(m, 0.025), 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8 * np.interp(m.cell, [0, 2, 10], [1.9, 1.0, 0.5]))
    colour = mix(colour, (255, 140, 30), 0.45 * step(0.90, 0.97, m.along / limit) * m.inside)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1.0))


def paint_anal(m):
    colour = membrane(m, (255, 110, 10), (255, 120, 14), (255, 100, 10), 11, first=2)
    colour = mix(colour, (255, 140, 30), 0.45 * step(0.92, 0.98, m.along) * m.inside)
    return colour, m.inside & (m.along <= scallop(m, 0.03))


def paint_pelvic(m):
    colour = membrane(m, (255, 114, 10), (255, 112, 10), (255, 92, 8), 12, first=1)
    colour = mix(colour, LIGHT, 0.45 * (m.inside & (m.cell == 0) & (m.across < 0.5)))
    return colour, m.inside & (m.along <= scallop(m, 0.04))


def paint_caudal(m):
    colour = membrane(m, (255, 118, 14), (255, 118, 14), (255, 94, 10), 13, strength=0.24, groove=0.14, branch=0.40)
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, LIGHT, 0.35 * step(0.93, 1.0, outer))
    colour = mix(colour, (255, 132, 26), 0.50 * step(0.955, 0.985, m.along) * m.inside)
    return colour, m.inside & (m.along <= scallop(m, 0.012)) & (m.along >= -0.1)


def paint_pectoral(m):
    """Yellower than the flank it stands before, with strong dark grooves between the rays."""
    colour = membrane(m, (255, 122, 14), (255, 134, 22), (255, 118, 14), 14, strength=0.60, branch=0.50)
    colour = mix(colour, DEEP, 0.45 * step(0.16, 0.0, m.along))
    return colour, m.inside & (m.along <= scallop(m, 0.030))


# ---------------------------------------------------------------------------------------------
# The young: the adult's relief in a deeper orange, with electric-blue marks. The marks are measured from photographs
# exactly from the side as (d, share), the share of the depth below the back, because a young fish is less deep than the
# model. They are painted by their distance in space, not on the texture: so spots stay round wherever the skin turns, and
# lines run on over the rings, the gill cover and the lower jaw. All are a little bolder than in life, to survive from afar.

BLUE = (88, 202, 255)
BLUE_RIM = (30, 62, 246)        # every mark has a narrow, darker outline
BLUE_DEEP = (24, 32, 176)       # ground of the blotch
CROWN = (46, 24, 84)            # ground between the lines on the top of the head
CLEAR = (178, 142, 138)         # membranes without colour of their own
YOUNG_TINT = (1.0, 0.80, 0.50)  # turns every orange of the adult towards red
RIM = 0.014                     # width of the outline

# Lines of a side: half width and points.
YOUNG_LINES = [
    (0.026, [(0.06, 0.40), (0.15, 0.25), (0.27, 0.165)]),                    # from the snout over the forehead
    (0.027, [(0.34, 0.22), (0.44, 0.215)]),
    (0.032, [(0.53, 0.225), (0.64, 0.215)]),
    (0.038, [(0.74, 0.20), (0.96, 0.135)]),
    (0.026, [(0.53, 0.44), (0.62, 0.415)]),                                 # behind the eye
    (0.021, [(0.235, 0.60), (0.275, 0.61)]),                                # before the eye
    (0.024, [(0.22, 0.86), (0.31, 0.80), (0.37, 0.765)]),                   # below the eye
    (0.020, [(0.07, 0.74), (0.13, 0.78)]),                                  # behind the lips
]
# The pair beside the middle of the forehead, seen from above: d and distance from the middle.
CROWN_LINE = (0.026, [(0.06, 0.055), (0.12, 0.075), (0.30, 0.095), (0.55, 0.105), (0.78, 0.090), (0.93, 0.045)])
# Spots: d, share, radius.
YOUNG_SPOTS = [
    (0.735, 0.415, 0.050), (0.84, 0.345, 0.034), (0.56, 0.58, 0.036), (0.76, 0.59, 0.045), (0.52, 0.73, 0.042), (0.70, 0.82, 0.028),
    (1.20, 0.185, 0.072), (1.55, 0.155, 0.056), (1.74, 0.175, 0.036), (1.34, 0.065, 0.034),
    (1.10, 0.43, 0.047), (1.52, 0.385, 0.047), (1.95, 0.34, 0.045), (2.30, 0.46, 0.045),
    (1.01, 0.665, 0.056), (1.32, 0.60, 0.034), (1.90, 0.62, 0.043), (1.49, 0.755, 0.036), (1.70, 0.50, 0.030), (2.16, 0.70, 0.032),
    (3.04, 0.22, 0.031), (3.07, 0.52, 0.034), (3.04, 0.78, 0.031),
]
STALK_PATCH = (2.84, 0.085)     # middle and half length of the patch on top of the tail stalk
# The big blotch at the rear of the dorsal fin: how deep it reaches below the back. The fin carries it on upwards.
BLOTCH = ([1.38, 1.50, 1.66, 1.85, 2.02, 2.16, 2.32, 2.46, 2.60], [-0.20, -0.02, 0.07, 0.15, 0.27, 0.27, 0.15, -0.02, -0.20])
BLOTCH_HEART = [(1.99, -0.17), (2.09, -0.06), (2.20, 0.10), (2.38, 0.36)]       # d and height above the back


def marked(colour, distance):
    """Blue where `distance` from the edge of a mark is negative, with the dark outline round it."""
    colour = np.where((distance < RIM)[..., None], BLUE_RIM, colour)
    return np.where((distance < 0)[..., None], BLUE, colour)


def space_distance(place, points):
    """Distance in space from a line through `points`, or from a single point."""
    best = np.linalg.norm(place - points[0], axis=-1)
    for a, b in zip(points, points[1:]):
        t = np.clip(((place - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
        best = np.minimum(best, np.linalg.norm(place - (a + t[..., None] * (b - a)), axis=-1))
    return best


def young_marks(mask, attrs):
    """The marks as half widths and points in space, each laid on the nearest texel of the skin."""
    skin = attrs[mask][:, :3] + (0, 0, LENGTH / 2)
    upper = skin[attrs[mask][:, 5] < 0.45]

    def beside(d, share):
        return skin[np.argmin(np.hypot(skin[:, 2] - d, skin[:, 1] - (top(d) - share * (top(d) - bot(d)))))]

    def above(d, x):
        return upper[np.argmin(np.hypot(upper[:, 2] - d, upper[:, 0] - x))]

    def finer(points):      # so that a line follows the round of the skin and does not cut through below it
        at = np.linspace(0, len(points) - 1, 6 * (len(points) - 1) + 1)
        return zip(*(np.interp(at, range(len(points)), values) for values in zip(*points)))
    marks = [(width, [beside(*p) for p in finer(points)]) for width, points in YOUNG_LINES]
    marks += [(radius, [beside(d, share)]) for d, share, radius in YOUNG_SPOTS]
    return marks + [(CROWN_LINE[0], [above(*p) for p in finer(CROWN_LINE[1])])]


def marks_distance(attrs, marks):
    place = attrs[..., :3] + (0, 0, LENGTH / 2)
    return np.min([space_distance(place, points) - width for width, points in marks], axis=0)


def eyebrow(a, b):
    """The blue arc over the eye, in radii of the eye: it lies half on the rim of the socket, half on the skin."""
    radius, angle = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    return np.maximum(np.abs(radius - 1.42) - 0.24, (np.abs(angle - 98) - 62) / 40) * EYE["radius"]


def blotch(colour, d, height):
    """The blotch at a place of the side view, `height` above the back: a dark ground that breaks up into dots at its edge."""
    inside = height + np.interp(d, *BLOTCH) - 0.05 * (noise(d * 16, height * 16, 41) - 0.5)
    colour = np.where((inside > 0)[..., None], BLUE_RIM, colour)
    colour = mix(colour, BLUE_DEEP, 0.9 * step(0.03, 0.07, inside))
    heart = paintkit.polyline_distance(d, height, BLOTCH_HEART)[0] - 0.062 + 0.045 * (noise(d * 14, height * 14, 42) - 0.5)
    return np.where(((heart < 0) & (inside > 0))[..., None], BLUE, np.where(((heart < RIM) & (inside > 0))[..., None], BLUE_RIM, colour))


def paint_young_skin(mask, attrs, marks):
    y, d, ring, t = attrs[..., 1], attrs[..., 2] + LENGTH / 2, attrs[..., 4], attrs[..., 5]
    colour = paint_skin(mask, attrs) * YOUNG_TINT
    colour = mix(colour, (196, 48, 12), 0.40 * step(0.34, 0.10, t) * step(2.5, 1.9, d))        # a duskier back
    # Dark over the top of the head, down to the eye; it fades out towards the dorsal fin.
    edge = np.interp(d, [0.0, 0.17, 0.38, 0.60, 1.00, 1.30], [0.86, 0.90, 0.97, 1.20, 1.52, 1.70])
    colour = mix(colour, CROWN, 0.92 * step(-0.05, 0.07, y - edge) * step(1.28, 0.88, d))
    colour = blotch(colour, d, y - top(d))
    distance = marks_distance(attrs, marks)
    patch = np.hypot((d - STALK_PATCH[0]) / STALK_PATCH[1], (top(d) - y) / 0.115) - 1
    distance = np.minimum(distance, patch * 0.09)
    distance = np.minimum(distance, np.where((ring < GILL_RING) & (attrs[..., 0] > 0.11), eyebrow((d - EYE["d"]) / EYE["radius"], (y - EYE["y"]) / EYE["radius"]), 1.0))
    return marked(colour, np.where(ring < 1.4, 1.0, distance))      # the lips stay plain


def paint_young_jaw(attrs, marks):
    return marked(paint_jaw(attrs) * YOUNG_TINT, marks_distance(attrs, marks))


def paint_young_eye(attrs):
    """A dark eye with a thin golden ring round the pupil, in a socket that is dark above and orange below."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius > 1.0)[..., None], ramp(b, [-1.2, -0.7, -0.3], [(255, 88, 8), (170, 54, 40), CROWN]), (52, 34, 58))
    colour = np.where((np.abs(radius - 0.66) < 0.085)[..., None], (246, 186, 84), colour)
    colour = np.where((radius <= 0.58)[..., None], (16, 16, 30), colour)
    colour = np.where((radius > 1.0)[..., None], marked(colour, eyebrow(a, b)), colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.24)) < 0.105)[..., None], (248, 250, 248), colour)


def paint_young_dorsal(p, q, m, first, last):
    """Orange with blue dashes in front, the blotch behind them, then clear soft rays on an orange foot with a row of
    spots along its edge. The whole front edge is blue."""
    base, alpha = paint_dorsal(m, first, last)
    colour = base * YOUNG_TINT
    place = m.cell + np.clip(m.across, 0, 1)
    height = q - top(p)
    soft = step(15.6, 16.6, place)
    colour = mix(colour, mix(np.array(CLEAR, float), base, 0.25), soft * step(0.24, 0.50, m.along))
    # dashes along the spines, more of them the nearer to the blotch
    dash = (np.abs(m.across - 0.5) < 0.24) & (paintkit.cell_random(np.floor(m.along * 5 + 0.5 * (m.cell % 2)), m.cell, 43) < np.interp(place, [1, 7], [0.25, 0.7]))
    colour = np.where((dash & (place < 8) & (m.along > 0.12))[..., None], BLUE, colour)
    shown = (place > np.interp(m.along, [0, 1], [6.0, 7.5])) & (place < 16.4 + 0.6 * (noise(p * 14, q * 14, 44) - 0.5))
    dark = blotch(np.broadcast_to(np.array(BLUE_DEEP, float), colour.shape), p, np.maximum(height, 0.0))
    dark = np.where(((np.abs(m.across - 0.5) < 0.30) & (m.along > 0.30 + 0.3 * paintkit.cell_random(m.cell, 0, 45)))[..., None], BLUE, dark)       # it breaks up into streaks above
    colour = np.where(shown[..., None], dark, colour)
    spots = np.min([np.hypot(p - d, q - top(d) - h) - 0.030 for d, h in ((2.42, 0.235), (2.52, 0.185), (2.61, 0.135), (2.68, 0.075))], axis=0)
    colour = marked(colour, np.where(m.inside, spots, 1.0))
    edge = np.interp(place, [0, 3, 14, 18, 19], [0.60, 0.72, 0.80, 0.93, 1.1])
    colour = np.where((m.along > edge - 0.07)[..., None], BLUE_RIM, colour)
    return np.where((m.along > edge)[..., None], BLUE, colour), alpha


def paint_young_anal(p, q, m):
    colour, alpha = paint_anal(m)
    colour = colour * YOUNG_TINT
    place = m.cell + np.clip(m.across, 0, 1)
    colour = marked(colour, np.where(m.inside, np.hypot(p - 2.60, q - bot(2.60) + 0.13) - 0.036, 1.0))
    edge = np.interp(place, [0, 1, 3, 7, 8], [0.0, 0.45, 0.72, 0.88, 1.1])
    colour = np.where((m.along > edge - 0.07)[..., None], BLUE_RIM, colour)
    return np.where((m.along > edge)[..., None], BLUE, colour), alpha


def paint_young_pelvic(m):
    colour, alpha = paint_pelvic(m)
    place = m.cell + np.clip(m.across, 0, 1)
    colour = np.where((place < 1.15)[..., None], BLUE_RIM, colour * YOUNG_TINT)
    return np.where((place < 0.95)[..., None], BLUE, colour), alpha


def paint_young_caudal(m):
    """The scaled foot is as orange as the stalk; beyond it the membranes are clear."""
    base, alpha = paint_caudal(m)
    colour = mix(base * YOUNG_TINT, mix(np.array(CLEAR, float), base, 0.25), step(0.20, 0.62, m.along))
    outer = np.abs(m.position * 2 - 1)
    return np.where(((outer > 0.93) & (m.along > 0.1))[..., None], (40, 104, 246), colour), alpha


def paint_young_pectoral(m):
    base, alpha = paint_pectoral(m)
    return mix(base * YOUNG_TINT, (255, 140, 70), 0.45 * step(0.45, 0.95, m.along)), alpha


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    marks = young_marks(skin, attrs) if young else []
    colour[skin] = (paint_young_skin(skin, attrs, marks) if young else paint_skin(skin, attrs))[skin]
    alpha |= skin
    ring = attrs[..., 4]
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = (paint_young_jaw(attrs, marks) if young else paint_jaw(attrs))[mask]
    alpha |= mask
    for name, plain in (("mouth", (190, 74, 44)), ("gills", (206, 58, 6))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = (paint_young_eye if young else paint_eye)(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    if young:       # the midline fins share marks with the body, so their painters need the place on the side view too
        painters = {"dorsal_1": lambda m: paint_young_dorsal(p, q, m, 0, SHARED), "dorsal_2": lambda m: paint_young_dorsal(p, q, m, SHARED, len(whole)),
                    "anal": lambda m: paint_young_anal(p, q, m), "pelvic": paint_young_pelvic, "caudal": paint_young_caudal, "pectoral": paint_young_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.93
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering over its home: slow, wide strokes of the large pectoral fins, one after the other, while
    # the heavy body rocks a little and the tail trails after.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 140)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 24 * animkit.sine(phase, 4, l)), s * 14 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.030 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second from a stiff, deep body, the pectoral fins still rowing.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.0, 50), ("tail", 10.0, 105), ("caudal_fin", 15.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 16 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold_dorsal(swim, 0.050, 0.030)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -19))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 10, sign * 6))
    fold_dorsal(dart, 0.160, 0.130)
    dart.hold("anal_fin", "position", (0, 0.050, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.605 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (20 + 6 * max(0.0, curl(phase))), 0))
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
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
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
