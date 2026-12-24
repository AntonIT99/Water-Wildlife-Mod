"""Ballan wrasse (Labrus bergylta): model, texture and animations.

    python tools/species/ballan_wrasse.py            writes the three asset files
    python tools/species/ballan_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the lips to the hind edge
of the tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y`
above the lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by
`place`. The outline is measured from a large, freshly caught fish seen exactly from the side with its hind fins
spread, and checked on a second one; the spiny part of the dorsal fin is taken from a third. Fin counts are the
species' usual ones (D XX,10; A III,10).

Hardly two of these fish have the same colours. This is the common look: an olive brown net with a pale spot in
every scale, darker clouds over it, an orange net on the head and orange, spotted fins. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "ballan_wrasse"
WIDTH, HEIGHT = 512, 256
UNIT = 0.056        # units in one hundredth of the length
GROUND = 0.20       # height of the belly in units
DENSITY = 4.5       # texels per hundredth: a texel is about 0.8 millimetres of fish
EYE_DENSITY = 6.0
AXIS = 12.05        # height of the middle of the tail stalk
MIDDLE = 13.5       # height about which the whole fish turns


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 12.3, 8.2, 1.9),
    (2.2, 13.9, 6.9, 3.1),
    (4.8, 15.6, 6.1, 3.6),
    (7.0, 17.1, 5.2, 4.2),
    (10.0, 19.1, 4.0, 4.9),
    (14.0, 21.7, 2.6, 5.6),
    (18.0, 24.0, 1.5, 6.2),
    (22.0, 25.7, 0.8, 6.6),
    (26.0, 26.7, 0.4, 6.75),
    (31.0, 27.2, 0.1, 6.8),
    (36.0, 27.2, 0.0, 6.75),
    (42.0, 26.7, 0.2, 6.5),
    (48.0, 25.7, 0.8, 6.1),
    (54.0, 24.3, 1.9, 5.5),
    (60.0, 22.5, 3.3, 4.8),
    (66.0, 20.5, 4.7, 4.1),
    (72.0, 18.9, 5.6, 3.5),
    (77.0, 18.3, 5.9, 2.9),
    (81.0, 18.2, 5.9, 2.4),
    (85.0, 18.5, 5.6, 1.8),
    (88.0, 18.8, 5.3, 1.5),
])
MOUTH_CORNER = 4.8
JOINTS = (47.5, 71.5, 85.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. A stout, high oval: seven facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.41, 0.036), (0.76, 0.145), (0.96, 0.315), (1.00, 0.52), (0.90, 0.745), (0.56, 0.935)]
TAIL_SHAPE = [(0.46, 0.045), (0.80, 0.160), (0.97, 0.320), (1.00, 0.50), (0.93, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.10, 0.60, 0.72, 0.66, 0.36, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the tip of the snout, slanting down backwards."""
    return 10.2 - d * 1.5 / MOUTH_CORNER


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
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m = half_width(d), mouth(d)
    rise = top(d) - m
    return bow([(0, top(d), d), *((fx * w, m + fy * rise, d) for fx, fy in shape), (w, m, d),
                (0.6 * w, m - 0.04, d), (0.3 * w, m - 0.06, d), (0, m - 0.06, d)], w, depth)


GILL_SWEEP = [20.4, 20.8, 22.2, 24.2, 24.9, 23.8, 20.0, 15.8]  # the rear edge of the gill cover


def rings():
    corner = section([6.2, 6.1, 5.8, *[MOUTH_CORNER] * 5], [(0.41, 0.030), (0.76, 0.115), (0.95, 0.250), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.41, 0.036), (0.76, 0.140), (0.955, 0.285), (1.0, 0.51), (0.90, 0.740), (0.56, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (3.2, 4.0, 4.6, 4.8, 4.8, 4.6, 4.0, 3.2)
    return [
        # the fleshy upper lip is wider than the snout above it
        snout(0.0, 1.1, [(0.50, 0.95), (0.88, 0.74), (1.06, 0.38)]),
        snout(2.2, 0.7, [(0.38, 0.95), (0.66, 0.79), (0.80, 0.52)]),
        corner,
        # the eye sits high, on the flat between this ring and the one before
        section([13.4, 13.5, 14.0, 14.8, 14.6, 14.0, 12.4, 10.8], [(0.40, 0.030), (0.74, 0.095), (0.945, 0.160), (1.0, 0.49), (0.90, 0.735), (0.55, 0.935)]),
        section([17.2, 17.3, 18.0, 19.4, 19.6, 18.6, 15.9, 13.2], [(0.41, 0.034), (0.75, 0.125), (0.95, 0.230), (1.0, 0.505), (0.90, 0.735), (0.56, 0.935)]),
        gill,
        shoulder,
        section([27.2, 27.2, 27.8, 29.4, 29.8, 29.0, 26.4, 24.0], BODY_SHAPE),
        section([37.0, 37.0, 37.1, 37.4, 37.4, 37.1, 36.4, 35.6], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(55.5, BODY_SHAPE),
        section(63.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(77.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 12, 14
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=10.2, y=15.2, radius=2.1)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 2), "pectoral": (426, 114), "pelvic": (438, 192), "jaw": (2, 146), "eye": (2, 200),
          "mouth": (36, 200), "gills": (36, 210), "crease": (36, 220), "dorsal_1": (48, 192), "dorsal_2": (172, 192), "anal": (316, 192)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 25.5, 72.8, 57.5, 71.5
DORSAL_RAYS = 31                # XX,10 and the double last ray
SPINES = 20
DORSAL_SPLIT = 14               # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a long, even row of many spines, then a higher, rounded lobe that ends over the tail stalk
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 5, 14, 19, 21, 23, 25, 27, 29, 30], [4.0, 5.0, 5.5, 5.9, 5.9, 6.4, 8.2, 9.8, 10.3, 9.8, 8.2, 6.4])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 14, 20, 25, 30], [16, 32, 42, 46, 50, 60])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.4, ANAL_START + 2.8], np.linspace(ANAL_START + 4.2, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 7, 9, 11, 12], [2.8, 4.6, 6.0, 7.6, 9.3, 9.9, 9.4, 7.6, 5.8])
    angles = np.interp(np.arange(13), [0, 3, 7, 12], [38, 42, 47, 58])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: short and broad, its hind edge gently rounded.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.92, 1.0], [100.0, 99.9, 99.4, 98.6, 97.6, 95.6])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.92, 1.0], [0, 3.4, 6.7, 8.8, 9.8, 10.1])
    caudal = [((86.2, AXIS + 5.9 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad,
    # rounded paddle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [8.0, 10.6, 13.0, 14.4, 14.7, 13.9, 12.2])
        angle = np.radians(-3 + 28 * t)
        base = np.array([0.3 * t, 2.0 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.6, 2.6), (10.9, 1.1), (10.9, -0.6), (9.9, -2.3), (8.2, -3.5), (6.2, -4.0)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 4, 9, 14], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 5, 9, 12, 15, 17], pad=0.45, embed=1.1),
        "anal": Fin(anal, [0, 3, 6, 10, 12], pad=0.45, embed=1.1),
        "caudal": Fin(caudal, [0, 1, 3, 7, 11, 13, 14], pad=0.45, embed=2.0),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], pad=0.45, embed=1.4),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], pad=0.45, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.1, 9.0, 26.3])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.10, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.7, 0.75, 30.5])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.24, 0.94], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 25.0, 37.0)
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
    jaw = model.bone("jaw", "body", (0, 8.3, 5.9))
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
        if i < CORNER_RING and k >= 4:            # palate and back of the mouth
            # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
            points = [p if ring < CORNER_RING or j == 4 else p * (0.86, 1, 1) + (0, 0.5, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth"), inside=(0, 12.0, 2.0), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    lips = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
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
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL] + corner + (2, 0)
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) + (0, 0, 0.25) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a deep, rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.4):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below], w, depth)
    lower = Loft([jaw_ring(0.25, 1.85, 8.1, 1.1, tongue=0.04), jaw_ring(2.3, 3.05, 6.8, 0.7),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 7.9, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in corners], [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 3), (EYE_QUAD + 1, 3), (EYE_QUAD + 1, 4), (EYE_QUAD, 4))]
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

SCALE = 6.0         # texels from one scale to the next, along and across: about 45 along the side, as on the fish
PREOPERCLE = [(15.4, 17.6), (16.7, 14.6), (17.3, 11.4), (17.0, 8.2), (15.6, 5.6), (13.2, 3.9)]  # its edge, downwards

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.90, 0.95, 1.0, 1.05, 1.03, 0.98, 0.93, 0.97, 1.0])
GIRTH = [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0]
NET = [(74, 76, 34), (92, 92, 40), (138, 126, 52), (164, 140, 56), (186, 148, 66), (210, 164, 90), (228, 194, 136)]
SPOT = [(130, 142, 78), (156, 166, 96), (220, 226, 150), (238, 240, 176), (248, 246, 200), (252, 248, 218), (252, 246, 224)]
CLOUD = [(50, 52, 28), (60, 58, 30), (88, 76, 36), (106, 86, 40), (130, 98, 48), (174, 128, 74), (212, 172, 120)]


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def scales(d, xs, ys):
    """Each scale of the trunk: how much a texel belongs to its pale middle (0..1) and a random number. The rows run
    straight along the fish and draw together towards the tail."""
    squeeze = np.interp(d, [50.0, 76.0], [1.0, 0.82])
    waver = 3.2 * (paintkit.noise(xs / 17, ys / 26, 9) - 0.5)
    rows = (ys + 0.5 + waver - (SKIN_CORNER[1] + 1 - AXIS * DENSITY)) / (SCALE * squeeze) + 0.5
    row = np.floor(rows)
    along = (xs + 0.5 + 3.0 * (paintkit.noise(xs / 23, ys / 13, 10) - 0.5)) / SCALE + 0.5 * (row % 2)
    column = np.floor(along)
    chance = paintkit.cell_random(column, row, 5)
    size = 1.45 + 1.15 * paintkit.cell_random(column, row, 6)      # no two spots are alike
    lean = 0.9 * (paintkit.cell_random(column, row, 8) - 0.5)
    a, b = (along - column - 0.5) * SCALE, (rows - row - 0.5) * SCALE * squeeze
    away = np.hypot(a / 1.10 + lean * b, b) - size
    return paintkit.step(0.55, -0.55, away), chance


def spots(d, y, pitch, seed, reach=(0.26, 0.40)):
    """Round spots strewn evenly but without rows, as on the head: one in every cell of `pitch`, moved about in it."""
    found = np.zeros(np.shape(d))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            row = np.floor(y / pitch) + dy
            column = np.floor(d / pitch + 0.5 * (row % 2)) + dx
            a, b, size, long = (paintkit.cell_random(column, row, seed + i) for i in range(4))
            middle_d = (column + 0.5 + 0.40 * (a - 0.5) - 0.5 * (row % 2)) * pitch
            middle_y = (row + 0.5 + 0.40 * (b - 0.5)) * pitch
            near = np.hypot((d - middle_d) / (1 + 0.6 * (long > 0.7)), y - middle_y) / pitch
            size = reach[0] + (reach[1] - reach[0]) * size
            found = np.maximum(found, paintkit.step(size + 0.07, size - 0.07, near))
    return found


def clouds(d, y, h):
    """Dark, frayed blotches that stand above one another like broken bars, 0..1."""
    amount = paintkit.noise(d / 5.2 + 0.6, y / 11.0 + 0.3, 33) + 0.55 * (paintkit.noise(d / 2.2, y / 2.6, 34) - 0.5)
    return smooth((amount - 0.46) / 0.26) * paintkit.step(0.96, 0.70, h)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    spot, chance = scales(d, xs, ys)
    dark = clouds(d, y, h)
    net = paintkit.mix(paintkit.ramp(h, GIRTH, NET), paintkit.ramp(h, GIRTH, CLOUD), 0.62 * dark)
    rusty = smooth(2.4 * (paintkit.noise(d / 8.0, y / 6.0, 51) - 0.40))   # warmer and greener patches
    net = paintkit.mix(net, net * (1.10, 0.92, 0.82), 0.6 * rusty * paintkit.step(0.95, 0.75, h))
    # the orange of the head runs out over the breast, and rises again on the tail stalk
    orange = np.maximum(paintkit.step(44.0, 24.0, d + 5 * rusty) * paintkit.step(0.36, 0.62, h), 0.8 * paintkit.step(66.0, 86.0, d))
    net = paintkit.mix(net, (222, 150, 64), 0.55 * orange * paintkit.step(0.0, 0.25, h))
    pale = paintkit.ramp(h, GIRTH, SPOT)
    strength = (0.52 + 0.42 * chance) * (1 - 0.40 * dark) * paintkit.step(0.0, 0.10, t) * paintkit.step(1.0, 0.90, t)
    colour = paintkit.mix(net, pale, strength * spot)
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [25.0, 34.0, 52.0, 63.0, 72.0, 85.0], [20.6, 21.6, 19.8, 16.8, 13.2, 12.3])
    colour *= (1 - 0.12 * (np.abs(y - lateral) < 0.13) * (d > 25) * (d < 85))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.14 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin lies in a soft hollow
    root = np.hypot(d - PECTORAL_ORIGIN[2], (y - PECTORAL_ORIGIN[1]) / 1.35)
    colour *= (1 - 0.18 * paintkit.step(3.0, 1.3, root))[..., None]
    # the stalk grows more orange and runs out over the bases of the fin's rays
    colour = paintkit.mix(colour, CAUDAL_BASE, 0.45 * paintkit.step(74.0, 85.5, d) * (1 - 0.8 * spot))
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE, 0.85 * paintkit.step(0.0, 0.7, into) * (1 - 0.5 * spot))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.11 * paintkit.step(0.0, 0.3, into)) * (1 - 0.18 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.6 * paintkit.cell_random(np.floor(y * 1.6), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, xs, ys, colour), colour)


HEAD = [(92, 84, 38), (120, 102, 42), (168, 136, 54), (214, 150, 58), (236, 160, 70), (242, 186, 120)]
HEAD_SPOT = [(138, 148, 82), (168, 178, 106), (218, 230, 168), (234, 244, 202), (246, 248, 220), (252, 248, 228)]
PALE = (240, 206, 138)      # a rim that catches the light
LIP, CHIN = (244, 178, 84), (246, 228, 194)


def paint_head(y, d, k, ring, t, h, xs, ys, trunk):
    """An orange net round pale spots, olive above; on the nape the scales of the trunk begin."""
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = paintkit.noise(d / 1.6, y / 1.6, 41) - 0.5
    at = [0.0, 0.14, 0.32, 0.54, 0.76, 1.0]
    head = paintkit.ramp(h, at, HEAD)
    marble = smooth(2.6 * (paintkit.noise(d / 2.8 + 0.5, y / 2.4, 61) - 0.45)) * paintkit.step(0.9, 0.7, h)
    head = paintkit.mix(head, head * (0.74, 0.64, 0.60), 0.70 * marble)
    # three dark streaks run back and down from the eye
    streaks = np.zeros(d.shape)
    for path in ([(12.2, 16.6), (15.5, 17.8), (19.0, 17.4)], [(12.0, 13.8), (14.4, 11.2), (16.2, 8.8)], [(8.2, 14.2), (6.0, 12.6), (4.2, 11.8)]):
        streaks = np.maximum(streaks, paintkit.step(0.95, 0.30, paintkit.polyline_distance(d, y, path)[0] + 0.7 * wander))
    head = paintkit.mix(head, (112, 66, 32), 0.50 * streaks)
    found = spots(xs / DENSITY + 0.5 * wander, ys / DENSITY, 1.62, 71)     # laid out over the skin, so that they stay round above and below
    strength = found * (0.80 - 0.25 * marble) * paintkit.step(2.4, 5.0, d) * (1 - 0.55 * streaks) * paintkit.step(0.0, 0.12, t)
    head = paintkit.mix(head, paintkit.ramp(h, at, HEAD_SPOT), strength)
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 17.8) & (y > 3.8)
    head *= (1 + 0.09 * np.clip(1 - np.hypot(d - 12.0, (y - 10.0) * 1.1) / 4.4, 0, 1) - 0.12 * lateral * ahead * paintkit.step(1.2, 0.15, edge))[..., None]
    head *= (1 - 0.24 * lateral * (edge < 0.16))[..., None]
    head = paintkit.mix(head, PALE, 0.32 * lateral * ~ahead * (edge > 0.16) * (edge < 0.48))
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 20.8, (y - 11.5) * 0.55) / 3.3, 0, 1))[..., None]   # the gill cover is a low cushion
    head *= (1 - 0.14 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.8) * (k < 6.4))[..., None]
    head = paintkit.mix(head, PALE, 0.42 * (ring > GILL_RING - 0.09) * (k > 2.0) * (k < 6.0))

    # The nape is scaled like the trunk
    head = paintkit.mix(head, trunk, paintkit.step(14.5, 18.0, d + 2.0 * wander) * paintkit.step(17.6, 19.0, y))
    # The throat is pale, with a few orange veins
    throat = paintkit.step(0.80, 0.95, h + 0.10 * wander)
    head = paintkit.mix(head, CHIN, 0.55 * throat)

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.4, 1.0, socket))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.2, 4.0, 5.2, 6.0], [1.5, 2.1, 1.7, 0.9, 0.2])
    upper_lip = (d < 6.0) & (y > lip) & (y < roll)
    head = paintkit.mix(head, LIP, 0.92 * np.maximum(upper_lip * paintkit.step(0.0, 0.6, y - lip), paintkit.step(1.0, 0.4, d)))
    head = paintkit.mix(head, PALE, 0.45 * upper_lip * (np.abs(y - lip - 1.0) < 0.35))
    head *= (1 - 0.30 * (d < 6.0) * (d > 1.6) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    head = paintkit.mix(head, (70, 36, 26), 0.85 * (d < MOUTH_CORNER + 0.5) * (y > lip - 0.3) * (y < lip + 0.16))
    for spot_d, spot_y in ((7.0, 15.4), (7.7, 16.2)):
        head = paintkit.mix(head, (52, 36, 24), 0.75 * (np.hypot(d - spot_d, y - spot_y) < 0.20))
    return head


def paint_jaw(attrs):
    """The lower lip is thick and pale, its fold dark; behind it the chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = paintkit.ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(250, 232, 190), (252, 236, 200), (240, 206, 156), (244, 222, 184), (246, 232, 204)])
    colour = paintkit.mix(colour, (214, 128, 56), 0.45 * (np.abs(k - 1.62) < 0.13) * paintkit.step(5.2, 4.2, d))
    colour *= (1 - 0.10 * paintkit.step(2.2, 1.2, d))[..., None]
    return paintkit.mix(colour, (104, 62, 44), 0.55 * (k < 1.09))


def paint_eye(attrs):
    """An orange red iris, a thin bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(238, 150, 70), (214, 104, 48), (160, 74, 40)])
    colour = paintkit.mix(colour, (252, 214, 126), 0.90 * (radius < 0.60))
    colour = np.where((radius < 0.47)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.86)[..., None], (96, 72, 40), colour)
    colour = np.where((np.maximum(np.abs(a + 0.36), np.abs(b - 0.40)) < 0.18)[..., None], (244, 248, 250), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = (188, 138, 56)
FIN, RAY = [(160, 126, 54), (196, 136, 54), (216, 126, 52)], (124, 80, 36)
FIN_SPOT, FIN_EDGE = (232, 238, 190), (238, 160, 76)
THIN = 0.118    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def spotted(m, rays, number, seed, pitch=2.0, size=0.44, last=0.95):
    """The orange skin between the rays, with a row of pale spots on each membrane, those of neighbours in turn."""
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], FIN)
    colour = colour * (1 + 0.10 * (paintkit.noise(number / 2.2, m.along * 3, seed) - 0.5) - 0.14 * paintkit.step(0.14, 0.0, m.along))[..., None]
    rays = np.asarray(rays, float)
    lengths = np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1)
    cell = np.clip(m.cell, 0, len(rays) - 2)
    length = (lengths[cell] + lengths[cell + 1]) / 2
    place_ = m.along * length / pitch + 0.5 * (cell % 2)
    which = np.floor(place_)
    chance = paintkit.cell_random(cell, which, seed)
    away = np.hypot((m.across - 0.5) * m.gap, (place_ - which - 0.5) * pitch / 1.15)
    spot = paintkit.step(size + 0.14, size - 0.10, away - 0.30 * (chance - 0.5)) * (m.along < last) * (m.along > 0.06) * m.inside
    return colour, spot * (0.50 + 0.36 * chance)


def paint_dorsal(m, rays, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    soft = paintkit.step(SPINES - 1.0, SPINES + 1.0, number)
    colour, spot = spotted(m, rays, number, 7)
    colour = paintkit.mix(colour, NET[3], 0.35 * paintkit.step(0.5, 0.0, along))
    colour = paintkit.mix(colour, FIN_EDGE, 0.45 * paintkit.step(0.86, 0.96, along))
    colour = paintkit.mix(colour, RAY, np.where(number < SPINES, 0.50, 0.42) * (m.ray < THIN))
    colour = paintkit.mix(colour, FIN_SPOT, spot * (m.ray >= THIN))
    # behind each spine the membrane rises in a small tag and falls to the next one
    notch = np.interp(number, [0, 14, 20], [0.24, 0.20, 0.03])
    fall = np.where(m.across < 0.30, 0.0, (m.across - 0.30) / 0.70) ** 1.6 * paintkit.step(1.02, 0.94, m.across)
    return colour, m.inside & (along <= 1 - notch * fall)


def paint_anal(m, rays):
    colour, spot = spotted(m, rays, m.cell + m.across, 11)
    colour = paintkit.mix(colour, FIN_EDGE, 0.45 * paintkit.step(0.86, 0.96, m.along))
    colour = rays_of(m, colour, RAY, THIN, 0.42, branch=0.8, first_spines=3)
    colour = paintkit.mix(colour, FIN_SPOT, spot * (m.ray >= THIN))
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 3, 0.16, 0.04) * np.sin(np.pi * m.across))


def paint_caudal(m, rays):
    colour, spot = spotted(m, rays, m.cell + m.across, 12, pitch=2.1)
    colour = paintkit.mix(colour, CAUDAL_BASE, 0.6 * paintkit.step(0.45, 0.10, m.along))
    colour = paintkit.mix(colour, FIN_EDGE, 0.45 * paintkit.step(0.90, 0.96, m.along))
    colour = rays_of(m, colour, RAY, THIN, 0.40, branch=0.84)
    colour = paintkit.mix(colour, FIN_SPOT, spot * (m.ray >= THIN))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(m, rays):
    """Clearer than the others, and without spots."""
    colour = paintkit.ramp(m.along, [0.0, 0.12, 0.45, 1.0], [(224, 158, 70), (178, 132, 58), (212, 162, 76), (224, 164, 82)])
    colour = paintkit.mix(colour, FIN_EDGE, 0.5 * paintkit.step(0.91, 0.99, m.along))
    return rays_of(m, colour, RAY, THIN, 0.45, branch=0.5), m.inside & (m.along <= 1 - 0.035 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(m, rays):
    colour, spot = spotted(m, rays, m.cell + m.across, 15)
    colour = paintkit.mix(colour, PALE, 0.40 * np.maximum(paintkit.step(0.10, 0.03, m.position), paintkit.step(0.88, 0.95, m.along)))
    colour = rays_of(m, colour, RAY, THIN, 0.42, branch=0.8, first_spines=1)
    colour = paintkit.mix(colour, FIN_SPOT, spot * (m.ray >= THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda m, rays: paint_dorsal(m, rays, 0), "dorsal_2": lambda m, rays: paint_dorsal(m, rays, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = (("mouth", (146, 82, 62)), ("gills", (92, 54, 40)), ("crease", (150, 104, 52)))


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
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the broad pectoral fins still row, two strokes in a second, each lifting the heavy fish a hair, and
    # a wave of the same beat runs through the thick hind body.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.2, 60), ("tail", 5.4, 115), ("caudal_fin", 7.6, 172)], cycles=2)
    paddle(swim, 2, 48, 30, 24, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.022 * animkit.sine(phase, 2, 60), 0))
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
    lying = 6.8 * UNIT - (GROUND + MIDDLE * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.37 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.06, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.55, 0.8)
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape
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
