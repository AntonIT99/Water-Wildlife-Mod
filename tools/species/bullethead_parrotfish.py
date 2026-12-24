"""Bullethead parrotfish (Chlorurus spilurus): model, three textures and animations.

    python tools/species/bullethead_parrotfish.py            writes the five asset files
    python tools/species/bullethead_parrotfish.py --layout   writes textures that show the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4.0 units from the tip of the beak to
the end of the tail fin. Lengths below are `d`, units behind the tip of the beak; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is measured from a photograph of a living male seen
exactly from the side, the spread fins from freshly caught fish of the sister species C. sordidus; the fin
counts are those all parrotfishes share (D IX,10; A III,9), as are the few large scales (about 24 in a row).

One model carries three textures: the initial phase (females and small males) is red-brown with a salmon
muzzle and a pale tail with a dark spot, the terminal male turquoise and orange, and the young are striped lengthwise in dark brown and cream.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "bullethead_parrotfish"
TEXTURES = {"initial": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 224
DENSITY = 100       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 4.0
AXIS = 0.752        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The first 0.1 are the bare beak.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.846, 0.756, 0.074),
    (0.08, 0.944, 0.646, 0.136),
    (0.16, 1.022, 0.560, 0.158),
    (0.22, 1.084, 0.500, 0.186),
    (0.32, 1.162, 0.436, 0.220),
    (0.42, 1.222, 0.390, 0.246),
    (0.63, 1.308, 0.322, 0.288),
    (0.86, 1.376, 0.262, 0.318),
    (1.17, 1.420, 0.216, 0.338),
    (1.44, 1.434, 0.201, 0.345),
    (1.71, 1.428, 0.200, 0.342),
    (2.05, 1.396, 0.216, 0.322),
    (2.25, 1.360, 0.242, 0.302),
    (2.52, 1.288, 0.300, 0.264),
    (2.79, 1.186, 0.390, 0.216),
    (3.05, 1.076, 0.474, 0.168),
    (3.27, 1.016, 0.508, 0.134),
    (3.49, 0.992, 0.514, 0.102),
    (3.56, 0.992, 0.512, 0.090),
])
MOUTH_CORNER = 0.22
JOINTS = (2.05, 3.05, 3.56)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A thick, rounded barrel; seven facets
# a side, each looking a clearly different way.
BODY_SHAPE = [(0.42, 0.045), (0.77, 0.165), (0.965, 0.325), (1.00, 0.505), (0.89, 0.725), (0.54, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.006, 0.018, 0.030, 0.034, 0.030, 0.016, 0.0)  # how far the gill cover stands out from the shoulder
BEAK = 0.050    # length of the bare teeth in front of the lips


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very front, slanting down a little."""
    return 0.802 - d * (0.802 - 0.768) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    m = mouth(d)
    return [(w, m, z(d)), (0.86 * w, low + 0.40 * (m - low), z(d)), (0.50 * w, low + 0.09 * (m - low), z(d)), (0, low, z(d))]


def bow(ring, w, depth):
    """Draws the sides of a ring back, so that the front of the mouth is round when seen from above."""
    ring = np.asarray(ring, float)
    ring[:, 2] += depth * (ring[:, 0] / w) ** 2
    return ring


def snout(d, w, high, depth):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    m = mouth(d)
    rise = high - m
    return bow([(0, high, z(d)), (0.46 * w, m + 0.93 * rise, z(d)), (0.82 * w, m + 0.70 * rise, z(d)), (w, m + 0.34 * rise, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))], w, depth)


GILL_SWEEP = [1.02, 1.03, 1.08, 1.15, 1.17, 1.10, 0.94, 0.80]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.43, 0.040), (0.80, 0.150), (0.98, 0.320), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.42, 0.040), (0.76, 0.150), (0.96, 0.290), (1.0, 0.49), (0.89, 0.725), (0.54, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.005)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.06
    fan[:, 2] += (0.08, 0.11, 0.14, 0.15, 0.15, 0.14, 0.11, 0.08)
    return [
        # the beak: two plates of fused teeth that stand out of the lips
        snout(0.0, 0.082, 0.862, 0.040),
        snout(BEAK, 0.104, 0.898, 0.040),
        snout(0.082, 0.138, 0.946, 0.040),
        corner,
        # the eye sits on the flat between these two rings
        section([0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.41, 0.40], [(0.41, 0.030), (0.77, 0.115), (0.97, 0.205), (1.0, 0.475), (0.88, 0.735), (0.52, 0.935)]),
        section([0.84, 0.84, 0.85, 0.87, 0.87, 0.82, 0.70, 0.60], [(0.41, 0.034), (0.76, 0.125), (0.965, 0.225), (1.0, 0.47), (0.89, 0.725), (0.54, 0.935)]),
        gill,
        shoulder,
        section([1.58, 1.58, 1.58, 1.59, 1.59, 1.58, 1.52, 1.46], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.42, BODY_SHAPE),
        section(2.75, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.27, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 12, 14
EYE_QUAD = 4    # the segment that carries the eye
EYE = dict(d=0.640, y=1.000, radius=0.095)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (380, 2), "eye": (450, 2), "mouth": (484, 2), "gills": (484, 12), "crease": (494, 12), "jaw": (486, 30),
          "pectoral": (380, 78), "pelvic": (424, 151), "dorsal_1": (2, 158), "dorsal_2": (130, 158), "anal": (284, 158)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.10, 3.24, 2.14, 3.20
DORSAL_RAYS = 20                # IX,10 and the double last ray
DORSAL_SPLIT = 8                # the last spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 8, 13, 17, 19], [0.205, 0.245, 0.262, 0.272, 0.280, 0.285, 0.265, 0.225])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 2, 8, 19], [30, 36, 46, 62])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.06, ANAL_START + 0.12], np.linspace(ANAL_START + 0.20, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 9, 11, 12], [0.085, 0.145, 0.200, 0.245, 0.270, 0.265, 0.240, 0.205])
    anal = lean(bases, lengths, np.linspace(40, 60, 13), down=True)

    # Tail fin: a short, broad fan cut off almost straight, its corners a little rounded.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [LENGTH, LENGTH - 0.004, LENGTH - 0.014, LENGTH - 0.034, LENGTH - 0.080])
    caudal = [((3.60, AXIS + 0.238 * t), (tip, AXIS + 0.325 * np.sign(t) * abs(t) ** 0.96)) for t, tip in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad
    # wing: a long, straight leading edge, from which the hind edge slants back to the base.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [0.34, 0.42, 0.53, 0.68, 0.79, 0.83, 0.80])
        angle = np.radians(-14 + 27 * t)
        base = np.array([0.02 * t, 0.105 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.44, 0.110), (0.475, 0.070), (0.455, 0.015), (0.395, -0.035), (0.32, -0.075), (0.245, -0.100)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.048, -0.048, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 8], pad=0.022, embed=0.06),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 4, 8, 12], pad=0.022, embed=0.06),
        "anal": Fin(anal, [0, 3, 7, 12], pad=0.022, embed=0.06),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], pad=0.022, embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.022, embed=0.09),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.022, embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.300, 0.590, z(1.24)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.50, 0.02, 0.86], [-0.10, 1, -0.05])
PELVIC_ORIGIN = np.array([0.090, 0.232, z(1.30)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.24, -0.40, 0.88], [0.42, 0.90, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 1.380, z(1.6))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.03, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.03, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def fold_at(face, corner):
    """Turns the order of a quad's corners so that it is split into triangles through the given one."""
    first = min(range(4), key=lambda i: np.linalg.norm(np.subtract(face.points[i], corner)))
    face.points, face.uvs = face.points[first:] + face.points[:first], face.uvs[first:] + face.uvs[:first]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.80, 0))
    body = model.bone("body", "root", (0, 0.80, z(1.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.745, z(0.25)))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    SKIN_CORNER[:] = corner

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:            # palate and back of the mouth
            # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
            points = [p if ring < CORNER_RING or j == 4 else p * (0.86, 1, 1) + (0, 0.03, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth", 4), inside=(0, 0.90, z(0.10)), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.15), (FIRST_TAIL, tail, 0.10), (FIRST_CAUDAL, caudal, 0.06)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.82, 0.92, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The skin over the tail fin ends ragged: a wall behind it keeps one from looking into the fish.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL] + corner + (2, 0)
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) + (0, 0, 0.012) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open, with the lower plate of teeth in front.
    def jaw_ring(d, w, low, depth, tongue=0.02):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], w, depth)
    lower = Loft([jaw_ring(0.014, 0.074, 0.742, 0.038, tongue=0.002), jaw_ring(BEAK, 0.098, 0.704, 0.040), jaw_ring(0.082, 0.133, 0.644, 0.040),
                  jaw_ring(MOUTH_CORNER + 0.008, half_width(MOUTH_CORNER) * 1.025, bot(MOUTH_CORNER) - 0.005, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 0.74, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in corners], [lower.flat[0][j] + jaw_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*lower.rings[0][j], j, 0, lower.girth[0][j]) for j in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 3), (EYE_QUAD + 1, 3), (EYE_QUAD + 1, 4), (EYE_QUAD, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.016) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.022) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1 if name == "pelvic" else -1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.016)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 10.0, 7.0, 7.4  # texels: about 24 scales from the gill cover to the tail fin, as on the fish
STALK = 2.95                        # where the pale (initial phase) or turquoise (male) tail stalk begins
TAIL_SPOT = dict(d=3.36, y=0.755, along=0.150, across=0.122)
WHITE_SPOTS = [(2.25, 0.87, 0.026), (2.31, 0.66, 0.034), (2.24, 0.49, 0.022), (2.68, 0.92, 0.032), (2.74, 0.75, 0.020), (2.66, 0.60, 0.028)]  # and radius
PREOPERCLE = [(0.90, 1.02), (0.93, 0.90), (0.935, 0.78), (0.90, 0.66), (0.83, 0.56), (0.73, 0.49), (0.62, 0.46)]  # its edge, down and forward

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.93, 1.0, 1.04, 1.02, 0.98, 0.94, 0.98, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scales(d, xs, ys):
    """The net of large scales. Each lies over the one behind it, so its free edge is an arc open to the front.
    Returns how near a texel is to that edge (0..1), a random number per scale and the place within it."""
    squeeze = np.interp(d, [1.9, 3.2], [1.0, 0.72])
    v = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE_ROW * squeeze)
    u = xs / SCALE_COLUMN
    front, away, chance, along = np.full(u.shape, np.inf), np.ones(u.shape), np.zeros(u.shape), np.zeros(u.shape)
    for i in range(-1, 3):
        row = np.floor(v) + i
        shift = 0.5 * (row % 2)
        for j in range(-1, 3):
            column = np.floor(u) + j
            middle = column + shift
            distance = np.hypot((u - middle) * SCALE_COLUMN, (v - row) * SCALE_ROW) / SCALE_RADIUS
            over = (distance < 1) & (middle < front)
            front, away = np.where(over, middle, front), np.where(over, distance, away)
            chance = np.where(over, paintkit.cell_random(column, row, 5), chance)
            along = np.where(over, (u - middle) * SCALE_COLUMN / SCALE_RADIUS, along)
    return paintkit.step(0.66, 0.96, away), chance, along


def initial_trunk(d, y, h, net):
    """Light and flecked with yellow in front, red-brown behind, the tail stalk pale with a round dark spot."""
    rim, chance, along = net
    dark = paintkit.ramp(h, [0.0, 0.12, 0.40, 0.75, 1.0], [(88, 50, 47), (112, 60, 54), (142, 74, 68), (150, 75, 73), (154, 82, 80)])
    dark = dark * (1 - 0.22 * rim * paintkit.step(0.98, 0.90, h))[..., None]
    dark = paintkit.mix(dark, (172, 98, 72), 0.26 * (chance > 0.62) * (1 - rim) * paintkit.step(0.10, 0.25, h))  # single warmer scales keep it from being one flat brown
    light = paintkit.ramp(h, [0.10, 0.28, 0.55, 0.80, 1.0], [(160, 118, 78), (234, 198, 132), (252, 226, 164), (246, 184, 150), (226, 136, 124)])
    light = paintkit.mix(light, (112, 68, 52), 0.52 * rim * paintkit.step(0.90, 0.70, h))
    light = paintkit.mix(light, (250, 190, 52), 0.80 * (chance > 0.52) * (1 - rim) * (np.abs(along - 0.15) < 0.34) * paintkit.step(0.80, 0.60, h) * paintkit.step(2.0, 1.6, d))
    # the light part runs out scale by scale, and first along the back and the belly
    fade = np.interp(h, [0.0, 0.12, 0.30, 0.60, 0.80, 1.0], [0.55, 0.95, 1.95, 2.10, 1.85, 1.70]) + 0.30 * (chance - 0.5)
    colour = paintkit.mix(dark, light, paintkit.step(fade + 0.32, fade - 0.32, d))
    for sd, sy, size in WHITE_SPOTS:
        colour = paintkit.mix(colour, (255, 234, 212), 0.85 * paintkit.step(1.30, 0.70, np.hypot(d - sd + 0.4 * (y - sy), (y - sy) / 1.15) / size))
    edge = STALK + 0.07 * (chance - 0.5) - 0.05 * np.cos(np.clip((y - AXIS) / 0.30, -1, 1) * np.pi)
    pale = paintkit.ramp(d, [2.9, 3.12, 3.5], [(255, 236, 196), (255, 244, 234), (250, 224, 226)])
    pale = pale * (1 - 0.07 * rim)[..., None]
    pale = paintkit.mix(pale, (206, 146, 74), 0.70 * paintkit.step(0.075, 0.02, d - edge))
    colour = np.where((d > edge)[..., None], pale, colour)
    spot = np.hypot((d - TAIL_SPOT["d"]) / TAIL_SPOT["along"], (y - TAIL_SPOT["y"]) / TAIL_SPOT["across"]) + 0.16 * (chance - 0.5)
    colour = paintkit.mix(colour, (150, 92, 84), 0.7 * paintkit.step(1.22, 1.08, spot))
    return paintkit.mix(colour, (66, 32, 38), paintkit.step(1.06, 0.94, spot))


def male_trunk(d, y, h, net):
    """Blue-green in front with pink edges to the scales, orange behind, the tail stalk brilliant turquoise."""
    rim, chance, along = net
    flank = paintkit.ramp(d, [0.8, 1.2, 1.6, 2.1, 2.6, 2.9], [(76, 212, 188), (104, 214, 178), (200, 196, 124), (252, 166, 88), (255, 154, 66), (255, 178, 70)])
    back = paintkit.ramp(d, [0.8, 1.6, 2.4, 2.9], [(42, 158, 142), (66, 156, 132), (150, 142, 92), (196, 146, 72)])
    belly = paintkit.ramp(d, [0.8, 1.5, 2.3, 2.9], [(166, 226, 222), (244, 194, 208), (250, 178, 178), (255, 178, 120)])
    colour = paintkit.mix(back, flank, paintkit.step(0.08, 0.36, h))
    colour = paintkit.mix(colour, belly, paintkit.step(0.62, 0.86, h))
    bars = rim * paintkit.step(0.15, 0.50, along) * paintkit.step(0.94, 0.82, h)
    colour = paintkit.mix(colour, paintkit.ramp(d, [1.0, 2.0, 2.9], [(232, 132, 178), (246, 118, 128), (236, 104, 74)]), 0.62 * bars)
    colour = colour * (1 - 0.10 * rim * (along <= 0.25) * paintkit.step(0.94, 0.82, h))[..., None]
    edge = STALK + 0.08 * (chance - 0.5) - 0.04 * np.cos(np.clip((y - AXIS) / 0.30, -1, 1) * np.pi)
    stalk = paintkit.ramp(d, [2.92, 3.02, 3.12, 3.35, 3.56], [(248, 226, 92), (190, 238, 130), (62, 236, 196), (34, 226, 206), (34, 206, 222)])
    stalk = stalk * (1 - 0.10 * rim)[..., None]
    stalk = paintkit.mix(stalk, (166, 200, 226), 0.35 * (chance > 0.7) * (1 - rim))
    return np.where((d > edge)[..., None], stalk, colour)


# The young: cream lines on dark brown, each given by its middle and half its width in shares `h` of the depth, at places `d`
# along the fish; measured from photographs. Drawn on the side view, they run on over head, joints and stalk alike. The
# lines are a little broader than in life, for the young are small and must keep them when only 30 pixels long.
YOUNG_LINES = [
    ([(0.40, 0.058), (0.64, 0.066), (0.86, 0.082), (1.17, 0.112), (1.60, 0.135), (3.00, 0.145)], [(0.40, 0.004), (0.60, 0.024), (1.17, 0.034), (3.00, 0.040)]),  # along the back
    ([(0.10, 0.130), (0.22, 0.160), (0.42, 0.172), (0.64, 0.172), (0.86, 0.215), (1.17, 0.290), (1.60, 0.345), (3.00, 0.360)], [(0.10, 0.045), (0.42, 0.036), (0.64, 0.034), (1.17, 0.043), (3.00, 0.052)]),  # above the eye
    ([(0.10, 0.400), (0.22, 0.440), (0.42, 0.475), (0.64, 0.485), (0.86, 0.512), (1.17, 0.555), (1.60, 0.590), (3.00, 0.600)], [(0.10, 0.060), (0.42, 0.048), (1.17, 0.048), (3.00, 0.054)]),  # from the mouth below the eye
    ([(0.22, 0.700), (0.42, 0.690), (0.64, 0.695), (1.17, 0.755), (1.60, 0.785), (3.00, 0.810)], [(0.22, 0.050), (0.64, 0.043), (1.17, 0.044), (3.00, 0.050)]),  # low along the belly
]
YOUNG_CREAM = [(255, 246, 218), (255, 242, 204)]       # on the back, and warmer on the flank, which would look grey in its weak light
YOUNG_STALK, YOUNG_SPOT = (255, 243, 226), (50, 32, 36)


def young_trunk(d, y, h, net):
    """Dark brown with four cream lines and a whitish belly; the stripes end before a pale stalk with a dark spot."""
    rim, chance, _ = net
    # whole scales belong to a line or not, so its edge is a little toothed; the head is smooth
    tooth = 0.012 * (chance - 0.5) * paintkit.step(0.9, 1.3, d)
    dark = paintkit.ramp(h, [0.0, 0.15, 0.45, 0.80, 1.0], [(56, 38, 36), (62, 42, 38), (74, 50, 42), (84, 58, 48), (92, 66, 56)])
    dark = dark * (1 + 0.16 * (chance - 0.5) - 0.10 * rim)[..., None]
    dark = paintkit.mix(dark, (158, 96, 78), 0.75 * paintkit.step(0.44, 0.14, d))     # the muzzle is reddish
    belly = paintkit.ramp(h, [0.86, 1.0], [(250, 240, 226), (255, 250, 244)])
    # below the lowest line one more thin dark stripe, which begins on the cheek; the throat is pale right up to it
    low = np.interp(d, [0.20, 0.42, 0.60, 0.85, 1.25, 1.70, 3.00], [0.56, 0.72, 0.74, 0.825, 0.888, 0.905, 0.935])
    colour = paintkit.mix(dark, belly, paintkit.step(-0.008, 0.008, h + tooth - low))
    cream = paintkit.ramp(h, [0.18, 0.32], YOUNG_CREAM)
    for middle, half in YOUNG_LINES:
        away = np.abs(h + tooth - np.interp(d, *zip(*middle))) - np.interp(d, *zip(*half))
        colour = paintkit.mix(colour, cream, paintkit.step(0.007, -0.007, away) * (d > middle[0][0]))
    colour = colour * (1 - 0.05 * rim * paintkit.step(0.9, 1.3, d))[..., None]
    edge = STALK + 0.07 + 0.08 * (chance - 0.5) - 0.55 * np.abs(h - 0.48) ** 1.5    # the middle stripes reach furthest
    colour = np.where((d > edge)[..., None], np.array(YOUNG_STALK) * (1 - 0.06 * rim)[..., None], colour)
    spot = np.hypot((d - TAIL_SPOT["d"]) / 0.150, (y - TAIL_SPOT["y"]) / 0.112) + 0.14 * (chance - 0.5)
    colour = paintkit.mix(colour, YOUNG_SPOT, paintkit.step(1.06, 0.94, spot))
    # often it is the ends of two stripes with a pale gap between them, open to the front
    gap = np.hypot((d - TAIL_SPOT["d"] + 0.07) / 0.085, (y - TAIL_SPOT["y"]) / 0.018)
    return paintkit.mix(colour, (196, 164, 144), paintkit.step(1.1, 0.8, gap))


TRUNKS = {"initial": initial_trunk, "male": male_trunk, "young": young_trunk}
CAUDAL_BASE = {"male": (34, 196, 226), "initial": (244, 206, 212), "young": (232, 222, 218)}


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    net = scales(d, xs, ys)
    colour = TRUNKS[form](d, y, h, net)
    colour *= (1 + 0.05 * (paintkit.noise(d * 6, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.025) * (d > DORSAL_START) * (d < DORSAL_END + 0.03) - 0.12 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END + 0.03))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.0, 0.5, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.10 * paintkit.step(0.0, 0.3, into)) * (1 - 0.24 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 28), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * paintkit.step(1.6, 2.6, k) * (k < 6.2))[..., None]
    head = paint_head(form, y, d, k, ring, t, h, xs, ys, colour)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def initial_head(d, y, h, xs, ys):
    """Olive brown with yellow flecks round the eye; muzzle, lips and throat glow salmon red."""
    head = paintkit.ramp(h, [0.0, 0.12, 0.35, 0.60, 0.85, 1.0], [(122, 84, 62), (150, 108, 74), (186, 144, 98), (214, 160, 122), (234, 146, 130), (228, 134, 124)])
    # yellow flecks, drawn out into short strokes, round and behind the eye
    fleck = paintkit.noise(d * 15 + 4 * y, y * 27, 9) > 0.62
    head = paintkit.mix(head, (252, 198, 58), 0.78 * fleck * paintkit.step(0.44, 0.56, d) * paintkit.step(0.08, 0.14, h) * paintkit.step(0.56, 0.44, h))
    red = paintkit.ramp(d, [0.10, 0.40, 0.95], [(255, 108, 104), (255, 112, 104), (236, 134, 126)])
    reach = np.interp(h, [0.0, 0.25, 0.45, 0.60, 0.80, 1.0], [0.27, 0.34, 0.44, 0.58, 0.82, 0.92])
    return paintkit.mix(head, red, paintkit.step(reach + 0.16, reach - 0.16, d))


def male_head(d, y, h, xs, ys):
    """Green-turquoise with a lilac snout, a turquoise band from the mouth below the eye, a pink cheek and a turquoise chin."""
    turquoise, lilac = np.array((30, 226, 208), float), np.array((206, 144, 214), float)
    head = paintkit.ramp(h, [0.0, 0.15, 0.40], [(38, 146, 126), (44, 178, 148), (64, 208, 174)])
    # the forehead is washed with the orange of the flanks
    head = paintkit.mix(head, (196, 150, 104), 0.55 * paintkit.step(0.36, 0.60, d) * paintkit.step(0.17, 0.05, h))
    # the lilac field from the upper lip to the eye, and its short remains behind it
    low = np.interp(d, [0.10, 0.22, 0.40, 0.56], [0.880, 0.885, 0.925, 0.965])
    high = np.interp(d, [0.10, 0.22, 0.40, 0.56], [0.960, 1.030, 1.070, 1.040])
    head = paintkit.mix(head, lilac, 0.88 * (y > low) * (y < high) * (d < 0.57))
    head = paintkit.mix(head, lilac, 0.80 * (np.abs(y - 1.045 + 0.10 * (d - 0.74)) < 0.022) * (d > 0.72) * (d < 0.98))
    head = paintkit.mix(head, lilac, 0.75 * (np.abs(y - 0.955 + 0.06 * (d - 0.74)) < 0.018) * (d > 0.75) * (d < 0.92))
    # the band and the cheek below it
    band = np.interp(d, [0.10, 0.24, 0.42, 0.62, 0.90, 1.15], [0.826, 0.826, 0.866, 0.880, 0.880, 0.850])
    cheek = paintkit.ramp(h, [0.40, 0.62, 0.85, 1.0], [(255, 176, 150), (255, 152, 184), (246, 164, 212), (190, 208, 224)])
    head = np.where((y < band)[..., None], cheek, head)
    head = np.where((np.abs(y - band) < 0.034)[..., None], turquoise, head)
    # broken turquoise lines on the chin, and one that runs down behind the mouth
    for line in ([(0.10, 0.700), (0.22, 0.690), (0.36, 0.640), (0.50, 0.640)], [(0.16, 0.600), (0.28, 0.570), (0.44, 0.520)], [(0.235, 0.80), (0.265, 0.73), (0.25, 0.68)]):
        head = np.where((paintkit.polyline_distance(d, y, line)[0] < 0.021)[..., None], turquoise, head)
    # towards the shoulder the pink cheek gives way to the trunk's blue-green
    return paintkit.mix(head, (132, 214, 200), 0.55 * paintkit.step(0.95, 1.15, d) * (y < band - 0.03) * (h < 0.8))


def paint_head(form, y, d, k, ring, t, h, xs, ys, trunk):
    """A smooth head; the scales of the nape run on to a line above the eye."""
    male, young = form == "male", form == "young"
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    head = young_trunk(d, y, h, scales(d, xs, ys)) if young else (male_head if male else initial_head)(d, y, h, xs, ys)
    head *= (1 + 0.05 * fleck)[..., None]
    head *= np.interp(t, *FORM)[..., None]
    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 1.03) & (t < 0.9)
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 0.70, (y - 0.72) * 1.2) / 0.20, 0, 1) - 0.09 * lateral * ahead * paintkit.step(0.060, 0.006, edge))[..., None]
    head *= (1 - 0.12 * lateral * (edge < 0.0075))[..., None]
    if young:      # the same stripes on both, so nothing has to blend
        pass
    elif not male:   # the pale scales of the shoulder begin on the gill cover and the nape
        head = paintkit.mix(head, trunk, paintkit.step(0.80, 1.10, d + 0.15 * (0.35 - h)) * paintkit.step(0.72, 0.60, h))
    else:
        head = paintkit.mix(head, trunk, paintkit.step(0.92, 1.08, d) * paintkit.step(0.30, 0.20, h))
    # the free edge of the gill cover: a pale membrane, then the crease
    head *= (1 - 0.16 * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * paintkit.step(1.6, 2.6, k) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (150, 236, 226) if male else (240, 170, 130), (0.0 if young else 0.50) * (ring > GILL_RING - 0.09) * (k > 2.6) * (k < 6.5))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.42, 1.0, socket))[..., None]
    if male:   # two short bright strokes lead from the eye
        for line in ([(0.44, 0.93), (0.56, 0.965)], [(0.73, 0.995), (0.90, 1.00)], [(0.50, 1.085), (0.62, 1.115), (0.74, 1.095)]):
            head = np.where(((paintkit.polyline_distance(d, y, line)[0] < 0.014) & (socket > 1.05))[..., None], (40, 236, 200), head)
    # Lips, the cleft that runs on a little behind them, a nostril.
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    roll = lip + np.interp(d, [0.0, 0.12, 0.20, 0.25], [0.110, 0.100, 0.050, 0.010])
    fleshy = (ring >= 1) & (d < 0.25) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (255, 178, 186) if male else (246, 200, 186) if young else (255, 132, 122), 0.85 * fleshy)
    if male:
        head = np.where(((np.abs(y - roll - 0.012) < 0.014) & (d < 0.27) & (ring > 1.5))[..., None], (36, 150, 226), head)
    else:
        head *= (1 - 0.20 * (d < 0.25) * (np.abs(y - roll - 0.005) < 0.0065))[..., None]
    head = paintkit.mix(head, (92, 30, 40), 0.80 * (d > 0.11) * (d < MOUTH_CORNER + 0.035) * (np.abs(y - lip) < 0.011))
    head = paintkit.mix(head, (70, 40, 40), (0.0 if young else 0.65) * (np.hypot((d - 0.40) / 1.2, y - 1.075) < 0.012))
    # the upper plate of teeth, its root in the shadow of the lip
    return np.where((ring < 1.35)[..., None], teeth(form, ring, k > 3.75), head)


def teeth(form, root, edge):
    """The beak: ivory, in males washed with turquoise at the root; `edge` is where the plates meet."""
    colour = paintkit.ramp(root, [0.0, 0.6, 1.0], [(255, 253, 244), (252, 246, 230), (150, 226, 220) if form == "male" else (226, 178, 160)])
    return colour * (1 - 0.30 * edge)[..., None]


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    if form == "male":
        colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], [(255, 172, 182), (250, 160, 180), (240, 166, 206), (196, 206, 226)])
        colour = np.where(((np.abs(k - 1.62) < 0.20) & (d > 0.09))[..., None], (36, 190, 226), colour)
        colour = np.where(((np.abs(k - 2.55) < 0.22) & (d > 0.13))[..., None], (30, 226, 208), colour)
    elif form == "young":   # pinkish lips, behind them the whitish throat
        colour = paintkit.ramp(d, [0.10, 0.20], [(250, 204, 190), (254, 244, 232)])
        colour = colour * (1 - 0.10 * (np.abs(k - 1.60) < 0.10))[..., None]
    else:
        colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], [(255, 128, 118), (255, 106, 102), (246, 102, 98), (232, 108, 104)])
        colour = colour * (1 - 0.12 * (np.abs(k - 1.60) < 0.10))[..., None]  # the lower lip ends in a fold
    colour = np.where((ring < 1.35)[..., None], teeth(form, ring, k < 1.18), colour)
    return paintkit.mix(colour, (92, 30, 40), 0.6 * (k < 1.08) * (d > 0.11)) * np.where(d < 0.02, 0.90, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A dark pupil in a thin gold ring; the iris brown under a blue sheen, in males orange with a turquoise lid."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    iris = [(190, 112, 62), (160, 84, 52), (92, 112, 150)] if form == "initial" else [(255, 160, 84), (246, 124, 74), (232, 110, 84)] if form == "male" else [(132, 86, 66), (106, 68, 58), (92, 74, 80)]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.1, 0.8], iris)
    colour = paintkit.mix(colour, (255, 210, 110), 0.95 * (radius < 0.60))
    colour = np.where((radius < 0.47)[..., None], (14, 12, 18), colour)
    colour = np.where((radius > 0.86)[..., None], (32, 190, 176) if form == "male" else (84, 52, 48) if form == "initial" else (62, 42, 40), colour)
    colour = np.where((np.maximum(np.abs(a + 0.018), np.abs(b - 0.020)) < 0.0075)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


THIN = 0.0056  # half the width of a ray one texel thick


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with. In males a band of
    orange pink runs between a turquoise base and a blue edge; the initial phase has a plain, red-brown fin."""
    number = first + m.cell + m.across
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.26, 0.34, 0.60, 0.68, 0.88, 0.92, 1.0],
                               [(30, 190, 184), (40, 212, 200), (250, 146, 122), (252, 134, 136), (34, 204, 214), (30, 188, 226), (32, 110, 232), (30, 100, 226)])
        ray = (20, 128, 168)
    elif form == "young":   # clear in life: the dark ridge of the back runs out into a pale grey-brown
        colour = paintkit.ramp(m.along, [0.0, 0.16, 0.50, 1.0], [(84, 60, 52), (150, 122, 106), (212, 186, 168), (230, 208, 192)])
        colour = paintkit.mix(colour, (224, 202, 186), paintkit.step(14.5, 17.0, number))      # and beside the pale stalk it has no dark base
        ray = (138, 108, 94)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.45, 0.86, 0.90, 1.0], [(108, 50, 50), (132, 58, 58), (142, 62, 60), (206, 84, 70), (214, 92, 74)])
        ray = (84, 36, 38)
    colour = colour * (1 + 0.08 * (paintkit.noise(number * 2.2, m.along * 5, 7) - 0.5) - 0.18 * paintkit.step(0.14, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.40 * (m.ray < THIN))
    notch = np.interp(number, [0, 7.5, 9], [0.10, 0.08, 0.03])  # the membrane dips between the tips of the spines
    return colour, m.inside & (m.along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.26, 0.46, 0.54, 0.86, 0.90, 1.0],
                               [(60, 206, 200), (70, 214, 206), (252, 158, 152), (246, 146, 166), (34, 208, 218), (30, 190, 230), (32, 112, 234), (30, 100, 226)])
        ray = (20, 128, 168)
    elif form == "young":
        colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(250, 238, 224), (240, 220, 206), (228, 206, 192)])
        ray = (170, 144, 134)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.5, 0.88, 0.92, 1.0], [(138, 62, 60), (146, 60, 60), (150, 60, 60), (204, 82, 72), (210, 88, 76)])
        ray = (98, 40, 44)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 26, m.along * 5, 11) - 0.5) - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.40 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.80, 0.92, 1.0], [CAUDAL_BASE[form], (30, 178, 236), (28, 144, 240), (30, 104, 228), (30, 92, 216)])
        colour = paintkit.mix(colour, (32, 100, 226), 0.80 * paintkit.step(0.84, 0.92, outer))
        ray = (18, 92, 176)
    elif form == "young":
        colour = paintkit.ramp(m.along, [0.0, 0.4, 1.0], [CAUDAL_BASE[form], (228, 222, 224), (214, 208, 214)])
        ray = (158, 148, 152)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.4, 0.88, 1.0], [CAUDAL_BASE[form], (240, 194, 208), (228, 172, 194), (214, 150, 176)])
        ray = (196, 132, 156)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 34, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.38, branch=0.40)
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    """The wing that drives the fish: `position` runs from its stiff leading edge to the soft hind edge."""
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.12, 0.5, 0.86, 1.0], [(150, 226, 214), (60, 220, 200), (40, 214, 196), (40, 200, 214), (36, 160, 228)])
        colour = paintkit.mix(colour, (252, 146, 72), 0.90 * (m.position > 0.10) * (m.position < 0.27) * paintkit.step(0.08, 0.16, m.along) * paintkit.step(0.94, 0.86, m.along))
        colour = paintkit.mix(colour, (32, 140, 226), 0.85 * (m.position < 0.085))
        ray = (22, 140, 160)
    elif form == "young":
        colour = paintkit.ramp(m.along, [0.0, 0.14, 0.40, 1.0], [(206, 156, 124), (216, 180, 154), (216, 196, 182), (206, 190, 180)])
        ray = (168, 142, 128)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.14, 0.30, 0.65, 1.0], [(250, 188, 62), (246, 164, 62), (222, 112, 66), (196, 92, 70), (186, 96, 84)])
        colour = paintkit.mix(colour, (150, 54, 48), 0.75 * (m.position < 0.12) * paintkit.step(0.06, 0.2, m.along))
        ray = (142, 60, 50)
    colour = rays_of(m, colour, ray, THIN, 0.42, branch=0.55)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pelvic(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(190, 222, 226), (70, 216, 208), (36, 190, 224)])
        colour = paintkit.mix(colour, (32, 112, 232), 0.85 * (m.position < 0.16))
        ray = (24, 136, 176)
    elif form == "young":
        colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(248, 236, 226), (230, 212, 202), (212, 192, 184)])
        ray = (174, 148, 138)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(206, 104, 98), (188, 76, 72), (170, 62, 62)])
        ray = (120, 42, 46)
    colour = rays_of(m, colour, ray, THIN, 0.42, first_spines=1)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"mouth": {"initial": (150, 66, 66), "male": (150, 74, 84), "young": (160, 92, 88)}, "gills": {"initial": (128, 62, 52), "male": (40, 124, 118), "young": (128, 102, 86)},
         "crease": {"initial": (186, 104, 90), "male": (120, 178, 180), "young": (222, 206, 192)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(form, mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain[form], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            shared = parts[name].rays[-1]
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(attrs[..., 0], attrs[..., 1], *shared)
            seam = mask & ~fin_alpha & (near < 0.0088) & (up < 0.93)
            fin_colour[seam], fin_alpha = wide[seam], fin_alpha | seam
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

PRESSED = (0.12, -0.05, 1)  # the direction of a pectoral fin that lies on the flank


def fin_turn(side, along, across):
    """The rotation, in Bedrock's degrees, that brings a pectoral fin from its place in the model into the
    plane given by its direction and the direction across it, both for the right side.

    The game turns a bone about X, then Y, then Z. A paddling fin has to swing out, beat and tilt at once,
    so the three angles are worked out from the pose instead of guessed one by one."""
    frame = lambda a, b: np.stack([a, b, np.cross(a, b)], axis=1)
    turn = frame(*fin_axes(along, across)) @ frame(PECTORAL_ALONG, PECTORAL_ACROSS).T
    x, y, roll = np.arctan2(turn[2, 1], turn[2, 2]), np.arcsin(-turn[2, 0]), np.arctan2(turn[1, 0], turn[0, 0])
    sign = 1 if side == "right" else -1
    return tuple(np.degrees([-x, -y * sign, roll * sign]))


def paddle(clip, cycles, swing, beat, tilt, lift=0.0, offset=0.0):
    """Both pectoral fins beat up and down together, as wrasses and parrotfishes row: `swing` is how far they stand out
    from the flank, `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes
    backwards on the way down and on the way up."""
    for side in ("right", "left"):
        lag = offset if side == "left" else 0.0

        def pose(phase, side=side, lag=lag):
            up = np.radians(lift + beat * animkit.sine(phase, cycles, lag))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, lag + 180))
            lean = np.radians(48 + tilt * animkit.sine(phase, cycles, lag + 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(lean), -np.sin(lean)))
        clip.rotate(f"pectoral_{side}", pose)


def animations():
    clips = {}

    def fold(clip, spiny, below):
        """Lowers the dorsal and anal fins to the given shares of their height."""
        clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
        # the hind part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
        tip = dorsal_rays()[DORSAL_SPLIT][1][1]
        soft = (DORSAL_1_PIVOT[1] + (tip - DORSAL_1_PIVOT[1]) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
        clip.hold("dorsal_fin_2", "scale", (1, round(float(soft), 3), 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: small strokes of the pectoral fins, one a little after the other; the tail sways, the fish breathes.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.6, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    paddle(idle, 3, 46, 16, 14, lift=-4, offset=70)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    fold(idle, 0.85, 0.9)
    clips["idle"] = idle

    # Cruising: the parrotfish flies through the water. Both pectoral fins beat together, wide and
    # high, 1.7 strokes a second; each lifts the stiff body a hair and the tail only trails behind.
    swim = animkit.Clip(1.2, 36)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.2, 60), ("tail", 2.4, 115), ("caudal_fin", 4.0, 175)])
    paddle(swim, 2, 60, 44, 26)
    swim.track("root", "position", lambda phase: (0, -0.03 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.45, 0.6)
    clips["swim"] = swim

    # Fleeing: now the tail drives. A strong wave runs through the rear half, the fins lie folded, the wings are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 11.0, 55), ("tail", 17.0, 115), ("caudal_fin", 20.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, PRESSED, (-0.10, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 9, sign * 6))
    fold(dart, 0.16, 0.38)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.45 + 0.22 * max(0.0, -curl(phase)) + 0.08 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (PRESSED[0] + 0.35 * max(0.0, curl(phase)) if s == "right" else PRESSED[0], -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.6, 0.8)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    names = sorted({face.island for face in faces})
    for index, name in enumerate(names):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        picture = layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
