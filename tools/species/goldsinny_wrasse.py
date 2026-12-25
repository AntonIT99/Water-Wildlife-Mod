"""Goldsinny wrasse (Ctenolabrus rupestris): model, texture and animations.

    python tools/species/goldsinny_wrasse.py            writes the three asset files
    python tools/species/goldsinny_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the lips to the hind edge
of the tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y`
above the lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by
`place`. The outline is measured from a living fish seen exactly from the side and checked against two caught ones
with raised fins; no photo shows the fish from straight above, so its width is judged from slanting views. Fin
counts are the species' usual ones (D XVII,9; A III,8).

The common orange-brown look. Two black marks tell it from all other wrasses of its coasts: one on the upper edge
of the tail stalk, one on the first spines of the dorsal fin. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "goldsinny_wrasse"
WIDTH, HEIGHT = 512, 256
UNIT = 0.0224       # units in one hundredth of the length
GROUND = 0.20       # height of the belly in units
DENSITY = 4.5       # texels per hundredth: a texel is about 0.3 millimetres of fish
EYE_DENSITY = 6.0
AXIS = 12.5         # height of the middle of the tail stalk
MIDDLE = 13.5       # height about which the whole fish turns


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 13.6, 9.6, 1.5),
    (2.0, 15.1, 8.5, 2.4),
    (5.0, 16.7, 7.2, 3.4),
    (8.4, 18.2, 5.7, 4.3),
    (12.0, 19.6, 4.3, 5.0),
    (16.0, 20.8, 3.0, 5.5),
    (20.0, 21.9, 1.9, 5.9),
    (26.0, 23.3, 0.7, 6.2),
    (31.0, 24.1, 0.1, 6.3),
    (37.0, 24.5, 0.0, 6.3),
    (43.0, 24.4, 0.3, 6.1),
    (48.0, 24.0, 0.8, 5.8),
    (54.0, 23.1, 1.7, 5.3),
    (60.0, 21.9, 3.0, 4.6),
    (66.0, 20.4, 4.6, 3.8),
    (72.0, 19.0, 6.0, 3.0),
    (78.0, 18.3, 6.7, 2.3),
    (82.0, 18.3, 6.7, 1.9),
    (85.0, 18.6, 6.4, 1.5),
    (89.0, 19.2, 5.8, 1.2),
])
MOUTH_CORNER = 5.0
JOINTS = (48.0, 71.0, 84.6)       # body | rear | tail | caudal fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. A slim, compressed oval: six facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.52, 0.050), (0.90, 0.205), (1.00, 0.470), (0.88, 0.745), (0.52, 0.935)]
TAIL_SHAPE = [(0.56, 0.055), (0.92, 0.215), (1.00, 0.480), (0.92, 0.720), (0.58, 0.900)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.62, 0.55, 0.25, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the tip of the snout, slanting down backwards."""
    return 11.7 - d * 1.0 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of
    the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    m = mouth(d)
    return [(w, m, d), (0.90 * w, low + 0.42 * (m - low), d), (0.56 * w, low + 0.09 * (m - low), d), (0, low, d)]


def bow(ring, w, depth):
    """Draws the sides of a ring back, so that the front of the mouth is round when seen from above."""
    ring = np.asarray(ring, float)
    ring[:, 2] += depth * (ring[:, 0] / w) ** 2
    return ring


def snout(d, depth, shape):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the edge of the lip and the palate."""
    w, m = half_width(d), mouth(d)
    rise = top(d) - m
    return bow([(0, top(d), d), *((fx * w, m + fy * rise, d) for fx, fy in shape), (w, m, d),
                (0.6 * w, m - 0.04, d), (0.3 * w, m - 0.06, d), (0, m - 0.06, d)], w, depth)


GILL_SWEEP = [22.0, 22.8, 25.4, 26.6, 25.4, 21.0, 16.6]  # the rear edge of the gill cover


def rings():
    corner = section([6.2, 6.0, 5.6, *[MOUTH_CORNER] * 4], [(0.48, 0.035), (0.86, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.51, 0.048), (0.90, 0.200), (1.0, 0.470), (0.88, 0.740), (0.52, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.02
    fan[:, 2] += (3.0, 4.0, 4.6, 4.8, 4.6, 4.0, 3.0)
    return [
        # the fleshy upper lip is wider than the snout above it
        snout(0.0, 0.9, [(0.62, 0.90), (1.02, 0.50)]),
        snout(2.0, 0.6, [(0.50, 0.90), (0.84, 0.58)]),
        corner,
        # the eye sits high, on the flat between this ring and the next
        section([8.6, 8.6, 8.4, 8.3, 8.3, 8.0, 7.4], [(0.47, 0.035), (0.88, 0.105), (1.0, 0.530), (0.86, 0.760), (0.50, 0.935)]),
        section([16.0, 16.0, 15.9, 15.8, 15.4, 13.6, 11.6], [(0.48, 0.036), (0.90, 0.105), (1.0, 0.510), (0.88, 0.750), (0.52, 0.935)]),
        gill,
        shoulder,
        section([36.0, 36.0, 36.4, 36.8, 36.4, 34.6, 33.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 12
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=12.0, y=14.65, radius=3.05)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (426, 2), "pectoral": (426, 112), "pelvic": (440, 180), "jaw": (2, 146), "eye": (2, 200),
          "mouth": (48, 200), "gills": (48, 210), "crease": (48, 220), "dorsal_1": (60, 180), "dorsal_2": (180, 180), "anal": (342, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 28.5, 73.0, 56.5, 70.0
DORSAL_RAYS = 27                # XVII,9 and the double last ray
SPINES = 17
DORSAL_SPLIT = 10               # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a long, even row of spines, then a higher, rounded lobe that ends over the tail stalk
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 10, 15, 17, 19, 21, 23, 25, 26], [3.2, 4.5, 5.3, 5.7, 5.7, 5.9, 7.6, 9.4, 10.2, 10.0, 8.6, 6.6])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 10, 16, 21, 26], [26, 36, 42, 44, 47, 59])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.5, ANAL_START + 3.0], np.linspace(ANAL_START + 4.5, ANAL_END, 8)])
    lengths = np.interp(np.arange(11), [0, 1, 2, 3, 5, 7, 9, 10], [2.8, 4.2, 5.4, 6.6, 8.0, 8.4, 7.4, 5.6])
    angles = np.interp(np.arange(11), [0, 3, 7, 10], [38, 43, 49, 58])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: a broad fan, its hind edge nearly straight, slightly rounded.
    spread = np.linspace(-1, 1, 13)
    tips = np.interp(np.abs(spread), [0, 0.33, 0.66, 0.84, 1.0], [100.0, 99.8, 98.5, 96.9, 94.2])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.33, 0.66, 0.84, 1.0], [0, 3.8, 7.5, 9.3, 10.4])
    caudal = [((86.0, AXIS + 5.8 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad,
    # rounded paddle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [7.0, 9.6, 12.2, 13.8, 14.2, 13.4, 11.6])
        angle = np.radians(-4 + 31 * t)
        base = np.array([0.3 * t, 1.8 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.8, 2.2), (10.9, 0.9), (10.6, -0.6), (9.3, -2.0), (7.6, -3.0), (5.8, -3.4)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.0, -1.0, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 10], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 7, 11, 14, 17], pad=0.45, embed=1.1),
        "anal": Fin(anal, [0, 3, 7, 10], pad=0.45, embed=1.1),
        "caudal": Fin(caudal, [0, 2, 6, 10, 12], pad=0.45, embed=2.0),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], pad=0.45, embed=1.4),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.45, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.75, 8.2, 28.6])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.10, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.5, 0.75, 32.5])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.24, 0.94], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 23.0, 38.0)
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.7, DORSAL_END)
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.7, ANAL_END)
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def fold_at(face, corner):
    """Turns the order of a quad's corners so that it is split into triangles through the given one."""
    first = min(range(4), key=lambda i: np.linalg.norm(np.subtract(face.points[i], corner)))
    face.points, face.uvs = face.points[first:] + face.points[:first], face.uvs[first:] + face.uvs[:first]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, MIDDLE, 50))
    body = model.bone("body", "root", (0, MIDDLE, 33))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 10.2, 5.8))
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

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 3:            # palate and back of the mouth
            # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
            points = [p if ring < CORNER_RING or j == WIDEST else p * (0.86, 1, 1) + (0, 0.5, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth"), inside=(0, 13.6, 2.0), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING and 0 < k < 4:  # the step under the edge of the gill cover, in its own shadow; on nape and throat there is none
            name = "gills" if 2 <= k <= 3 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    lips = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 6)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [lips[j] for j in corners], outward=(0, 0, -1),
                     island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 3.4), (FIRST_TAIL, tail, 2.4), (FIRST_CAUDAL, caudal, 1.5)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.88, 0.95, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The skin over the tail fin ends ragged: a wall behind it keeps one from looking into the fish.
    ring = loft.rings[FIRST_CAUDAL]
    for a, b in ((0, 2), (2, 4), (4, 6)):
        corners = [(a, 1), (b, 1), (b, -1), (a, -1)]
        caudal.add([ring[j] * (0.86 * side, 1, 1) + (0, 0, 0.25) for j, side in corners], patch("crease"), outward=(0, 0, 1), island="crease", mirrored=True)

    # Lower jaw: a deep, rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.4):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below], w, depth)
    lower = Loft([jaw_ring(0.35, 1.45, 9.5, 0.9, tongue=0.04), jaw_ring(2.2, 2.45, 8.4, 0.6),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 9.6, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in corners], [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 2), (EYE_QUAD + 1, 2), (EYE_QUAD + 1, 3), (EYE_QUAD, 3))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.35) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.50) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], EYE["d"]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1 if name == "pelvic" else -1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.30)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))

    # Everything is in place: from hundredths of the length to units.
    faces = {id(face): face for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and more
# saturated than they are to appear. `h` is the height on the side of the fish as a share of its depth there:
# 0 on the back, 1 on the belly.

PITCH, ROW = 8, 5.0     # texels from scale to scale along a row, and from row to row; every other row is shifted by half
PREOPERCLE = [(17.4, 16.4), (18.6, 13.8), (19.0, 11.0), (18.4, 8.0), (16.6, 5.4), (13.8, 4.2)]  # its edge, downwards

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.90, 0.96, 1.02, 1.07, 1.05, 0.99, 0.94, 0.96, 1.0])
GIRTH = [0.0, 0.10, 0.24, 0.38, 0.56, 0.74, 0.88, 1.0]
SKIN = [(132, 78, 54), (146, 85, 58), (192, 110, 72), (218, 134, 88), (230, 152, 106), (240, 178, 138), (250, 210, 180), (252, 220, 196)]
RED = (164, 74, 50)
ROWS = (198, 100, 52)       # the rows of orange dashes behind the gill cover ...
PALE = (255, 220, 184)      # ... and the pale lines between them
BLACK = (24, 20, 26)
SPOT = dict(d=83.3, below=2.75, length=2.2, height=2.5)  # high on the tail stalk, just before the fin; `below` the middle of the back, round the girth


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def scales(xs, ys):
    """Each scale of the trunk: how near a texel lies to its hind edge (0 in the middle, 1 on the edge), how far
    back on the scale it is (-1..1), how far above or below its middle (-1..1), and a number of its own.
    The rows follow the bend of the fish and draw together towards the tail."""
    d = (xs + 0.5 - SKIN_CORNER[0]) / DENSITY
    axis = np.interp(d, [20.0, 34.0, 50.0, 64.0, 76.0, 90.0], [13.2, 13.4, 13.2, 12.8, 12.5, 12.5])
    middle, height = SKIN_CORNER[1] - axis * DENSITY, ROW * np.interp(d, [24.0, 50.0, 78.0], [1.0, 1.0, 0.80])
    best, back, off, chance = np.full(xs.shape, np.inf), np.zeros(xs.shape), np.zeros(xs.shape), np.zeros(xs.shape)
    v = (ys + 0.5 - middle) / height
    for step in (-1, 0, 1):
        row = np.floor(v) + step
        shift = 0.5 * (row % 2)
        column = np.rint((xs + 0.5) / PITCH - shift)
        a, b = (xs + 0.5) / PITCH - shift - column, v - row
        away = np.abs(a) * 2 + np.abs(b)
        closer = away < best
        best, back, off = np.where(closer, away, best), np.where(closer, 2 * a, back), np.where(closer, b, off)
        chance = np.where(closer, paintkit.cell_random(column, row, 5), chance)
    return best, back, off, chance


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    # towards the tail the colour of the flank reaches further down
    colour = paintkit.ramp(h * np.interp(d, [38.0, 62.0], [1.0, 0.84]), GIRTH, SKIN)
    # large, quiet clouds, redder and a little darker than the rest
    cloud = smooth(2.0 * (paintkit.noise(d / 8.0 + 0.4, y / 9.0, 33) - 0.35)) * paintkit.step(0.92, 0.60, h)
    colour = paintkit.mix(colour, RED, 0.34 * cloud)
    # ... and a few paler ones on the upper flank
    fair = smooth(2.4 * (paintkit.noise(d / 5.0 + 7.3, y / 4.0, 91) - 0.50)) * smooth((h - 0.08) / 0.15) * paintkit.step(0.75, 0.50, h)
    colour = paintkit.mix(colour, (240, 190, 160), 0.38 * fair)
    edge, back, off, chance = scales(xs, ys)
    # every scale is lighter in the middle, and darkest and reddest along its hind edge
    colour *= (1.03 + 0.05 * (chance - 0.5))[..., None]
    colour = paintkit.mix(colour, RED, 0.27 * paintkit.step(0.62, 0.95, edge) * paintkit.step(-0.5, 0.4, back) * paintkit.step(1.0, 0.72, h))
    # behind the gill cover the scales line up in rows: orange dashes with pale lines between them
    field = paintkit.step(25.0, 28.0, d) * paintkit.step(62.0, 40.0, d) * smooth((h - 0.26) / 0.14) * paintkit.step(0.90, 0.72, h)
    line = np.abs(off) < 0.30
    colour = paintkit.mix(colour, PALE, 0.27 * field * ~line)
    colour = paintkit.mix(colour, ROWS, (0.26 + 0.26 * chance) * field * line * (np.abs(back) < 0.52))
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [27.0, 36.0, 54.0, 64.0, 72.0, 85.0], [18.8, 19.4, 18.4, 16.4, 13.4, 12.6])
    colour = paintkit.mix(colour, (250, 196, 146), 0.24 * (np.abs(y - lateral) < 0.15) * (d > 27) * (d < 85))
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.14 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.10 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin lies in a soft hollow, with a dusky blue spot at its upper front
    root = np.hypot(d - PECTORAL_ORIGIN[2], (y - PECTORAL_ORIGIN[1]) / 1.35)
    colour *= (1 - 0.18 * paintkit.step(3.0, 1.3, root))[..., None]
    colour = paintkit.mix(colour, (84, 62, 82), 0.62 * paintkit.step(1.35, 0.75, np.hypot(d - 28.0, (y - 9.7) / 1.1)))
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE, 0.25 * paintkit.step(76.0, 85.5, d) + 0.45 * paintkit.step(0.0, 0.7, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.05 * (ring > FIRST_CAUDAL)) * (1 - 0.14 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # the black spot, crisp and round: it touches the upper edge and is not a band over the back. The half girth is 12.9 there.
    spot = (np.abs((d - SPOT["d"]) / SPOT["length"]) ** 2.1 + np.abs((t * 12.9 - SPOT["below"]) / SPOT["height"]) ** 2.1) ** (1 / 2.1)
    colour = paintkit.mix(colour, (112, 50, 38), 0.45 * (spot < 1.16))
    colour = paintkit.mix(colour, BLACK, 0.96 * (spot < 1.0))
    # ... and the skin ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.6 * paintkit.cell_random(np.floor(y * 1.6), 0, 24)) & (spot > 1.0) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.6) * (k < 5.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, colour), colour)


HEAD = [(144, 80, 56), (162, 88, 62), (204, 116, 82), (224, 144, 108), (240, 188, 156), (250, 220, 200)]
RIM = (255, 214, 182)       # an edge that catches the light
LIP, CHIN = (240, 160, 134), (254, 230, 214)


def paint_head(y, d, k, ring, t, h, trunk):
    """Redder than the trunk, a dusky band from the snout to the eye, throat and lower cheek nearly white."""
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = paintkit.noise(d / 1.6, y / 1.6, 41) - 0.5
    head = paintkit.ramp(h, [0.0, 0.14, 0.32, 0.52, 0.76, 1.0], HEAD)
    # the pale lower cheek begins at the corner of the mouth, passes under the eye and fades on the gill cover
    border = np.interp(d, [4.0, 8.0, 13.0, 18.0, 27.0], [11.2, 11.0, 10.0, 7.6, 4.0]) + 0.7 * wander
    head = paintkit.mix(head, CHIN, np.interp(d, [6.0, 18.0, 27.0], [0.90, 0.72, 0.45]) * paintkit.step(0.7, -0.9, y - border))
    # the band through the snout, and a paler line above it
    band = np.interp(d, [0.0, 10.0], [12.7, 14.2])
    head = paintkit.mix(head, (150, 60, 46), 0.50 * paintkit.step(1.25, 0.55, np.abs(y - band)) * (d < 10.5) * paintkit.step(0.5, 2.5, d))
    head = paintkit.mix(head, (248, 172, 126), 0.34 * paintkit.step(0.9, 0.3, np.abs(y - band - 1.7)) * (d < 10.0) * paintkit.step(1.5, 3.0, d))
    head *= np.interp(t, *FORM)[..., None]
    # short red strokes behind the eye
    for stroke in ([(16.2, 17.2), (18.2, 17.9), (19.6, 17.1)], [(16.6, 14.6), (19.0, 14.4), (20.8, 13.2)], [(20.6, 17.0), (22.4, 15.8)]):
        near, _ = paintkit.polyline_distance(d, y, stroke)
        head = paintkit.mix(head, RED, 0.50 * (near < 0.24))

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 16.6) & (y > 4.1)
    head *= (1 + 0.08 * np.clip(1 - np.hypot(d - 13.4, (y - 8.8) * 1.1) / 4.4, 0, 1) - 0.12 * lateral * ahead * paintkit.step(1.3, 0.15, edge))[..., None]
    head = paintkit.mix(head, (150, 66, 50), 0.55 * lateral * (edge < 0.18))
    head = paintkit.mix(head, RIM, 0.30 * lateral * ~ahead * (edge > 0.18) * (edge < 0.52))
    # the gill cover is a low cushion, dusky in its middle
    head = paintkit.mix(head, (164, 84, 74), 0.36 * smooth(1.5 * np.clip(1 - np.hypot((d - 22.4) / 2.6, (y - 10.6) / 3.6), 0, 1)))
    head *= (1 - 0.14 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.2) * (k < 5.4))[..., None]
    head = paintkit.mix(head, RIM, 0.42 * (ring > GILL_RING - 0.09) * (k > 1.4) * (k < 5.0))

    # The nape is scaled like the trunk
    head = paintkit.mix(head, trunk, paintkit.step(17.5, 21.0, d + 2.0 * wander) * paintkit.step(16.4, 18.0, y))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.32, 1.0, socket))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft with the front teeth; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.0, 4.2, 5.6, 6.4], [2.2, 1.7, 1.2, 0.6, 0.1])
    upper_lip = (d < 6.4) & (y > lip) & (y < roll)
    head = paintkit.mix(head, LIP, 0.85 * upper_lip)
    head = paintkit.mix(head, (255, 204, 180), 0.45 * upper_lip * (np.abs(y - lip - 0.85) < 0.24))
    head *= (1 - 0.18 * (d < 6.4) * (d > 1.4) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    cleft = (d < MOUTH_CORNER + 0.6) & (y > lip - 0.3) & (y < lip + 0.20)
    head = paintkit.mix(head, (112, 48, 42), 0.80 * cleft)
    teeth = (d < 3.0) & (y > lip - 0.3) & (y < lip + 0.42)
    head = paintkit.mix(head, (255, 244, 226), 0.92 * teeth * (np.floor(d * DENSITY / 2) % 2 == 0))
    for spot_d, spot_y in ((7.0, 15.6), (8.1, 16.5)):
        head = paintkit.mix(head, (96, 40, 32), 0.75 * (np.hypot(d - spot_d, y - spot_y) < 0.22))
    return head


def paint_jaw(attrs):
    """The lower lip is thick and pink, its fold darker; behind it the white chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = paintkit.ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(238, 162, 138), (242, 176, 152), (250, 216, 198), (252, 226, 210), (254, 230, 214)])
    colour = paintkit.mix(colour, (190, 104, 86), 0.30 * (np.abs(k - 1.62) < 0.13) * paintkit.step(5.6, 4.4, d))
    # the front of the lip catches the light of the sky
    colour = paintkit.mix(colour, (186, 104, 84), 0.60 * paintkit.step(0.36, 0.05, ring))
    return paintkit.mix(colour, (132, 60, 52), 0.55 * (k < 1.07))


def paint_eye(attrs):
    """Large: a red orange ring round a dark pupil, a thin bright line between them, the rim olive above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(255, 142, 74), (244, 108, 52), (206, 78, 42)])
    colour = paintkit.mix(colour, (255, 206, 150), 0.90 * (radius < 0.56))
    colour = np.where((radius < 0.45)[..., None], (14, 12, 18), colour)
    colour = paintkit.mix(colour, (112, 84, 48), 0.80 * (radius > np.interp(b / EYE["radius"], [-0.4, 0.6], [0.88, 0.76])))
    colour = np.where((np.maximum(np.abs(a + 0.52), np.abs(b - 0.56)) < 0.26)[..., None], (250, 248, 246), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = (210, 134, 96)
FIN, RAY = [(188, 116, 78), (208, 150, 104), (224, 184, 138)], (150, 84, 56)
THIN = 0.118    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def membrane(m, seed):
    """The skin between the rays, palest at the edge of the fin."""
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], FIN)
    return colour * (1.02 + 0.10 * (paintkit.noise((m.cell + m.across) / 2.2, m.along * 3, seed) - 0.5) - 0.14 * paintkit.step(0.16, 0.0, m.along)
                     + 0.06 * np.sin(np.pi * m.across))[..., None]


def paint_dorsal(m, rays, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    colour = membrane(m, 7)
    colour = paintkit.mix(colour, RAY, np.where(number < SPINES, 0.55, 0.42) * (m.ray < THIN))
    # the black mark on the first spines, with a blue glint; it leaves the edge of the fin free
    high = np.interp(number, [0, 1.5, 2.6, 3.6], [0.94, 0.80, 0.66, 0.36])
    mark = (along < high) & (number < 3.6)
    colour = paintkit.mix(colour, BLACK, 0.94 * mark)
    colour = paintkit.mix(colour, (46, 78, 124), 0.45 * mark * (np.abs(along - 0.30) < 0.08) * (m.across > 0.35) * (number > 1.0) * (number < 3.0))
    # behind each spine the membrane rises in a small tag and falls to the next one
    notch = np.interp(number, [0, 12, 17], [0.26, 0.22, 0.02])
    fall = np.where(m.across < 0.30, 0.0, (m.across - 0.30) / 0.70) ** 1.6 * paintkit.step(1.02, 0.94, m.across)
    return colour, m.inside & (along <= 1 - notch * fall)


def paint_anal(m, rays):
    colour = rays_of(m, membrane(m, 11), RAY, THIN, 0.42, branch=0.8, first_spines=3)
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 3, 0.14, 0.03) * np.sin(np.pi * m.across))


def paint_caudal(m, rays):
    """Like the stalk at its root, paler and more yellow behind, with a pale hind edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.25, 0.6, 0.90, 0.93, 1.0], [CAUDAL_BASE, CAUDAL_BASE, (212, 156, 104), (218, 176, 120), (238, 210, 168), (242, 214, 176)])
    colour = colour * (1.0 + 0.08 * (paintkit.noise((m.cell + m.across) / 2.2, m.along * 3, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, THIN, 0.40, branch=0.62)
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))


def paint_pectoral(m, rays):
    """Clear in life: pale, with fine orange rays and a deeper orange root."""
    colour = paintkit.ramp(m.along, [0.0, 0.12, 0.28, 0.6, 1.0], [(206, 96, 54), (214, 108, 62), (234, 156, 108), (242, 186, 144), (246, 206, 172)])
    colour = rays_of(m, colour, RAY, THIN, 0.46, branch=0.5)
    return colour, m.inside & (m.along <= 1 - 0.03 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(m, rays):
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [(236, 184, 152), (240, 200, 172), (246, 218, 196)])
    colour = rays_of(m, colour, RAY, THIN, 0.32, branch=0.8, first_spines=1)
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda m, rays: paint_dorsal(m, rays, 0), "dorsal_2": lambda m, rays: paint_dorsal(m, rays, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = (("mouth", (150, 92, 80)), ("gills", (96, 50, 38)), ("crease", (148, 86, 60)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in PLAIN:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), parts[name].rays)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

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
    """Both pectoral fins beat up and down together, as a wrasse rows: `swing` is how far they stand out
    from the flank, `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes
    backwards on the way down and on the way up."""
    for side in ("right", "left"):
        lag = offset if side == "left" else 0.0

        def pose(phase, side=side, lag=lag):
            up = np.radians(lift + beat * animkit.sine(phase, cycles, lag))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, lag + 180))
            tip = np.radians(46 + tilt * animkit.sine(phase, cycles, lag + 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(tip), -np.sin(tip)))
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

    # Hovering: the pectoral fins row slowly, one a little after the other; the tail only sways, the fish breathes.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 50), ("tail", 2.0, 100), ("caudal_fin", 3.2, 150)])
    paddle(idle, 3, 46, 22, 18, lift=-2, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.017 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.0 lengths in a second: the pectoral fins row, two strokes in a second, each lifting the
    # fish a hair; the tail helps, with a wave of the same beat.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.8, 60), ("tail", 5.0, 115), ("caudal_fin", 7.5, 172)], cycles=2)
    paddle(swim, 2, 50, 34, 26, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.010 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.60, 0.80)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.5, 55), ("tail", 15.0, 112), ("caudal_fin", 18.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.06, -0.02, 1), (-0.06, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 9, sign * 6))
    fold(dart, 0.15, 0.45)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the
    # ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.25, 25)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 6.3 * UNIT - (GROUND + MIDDLE * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.15 * max(0.0, -curl(phase)) + 0.05 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.06, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.55, 0.8)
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
