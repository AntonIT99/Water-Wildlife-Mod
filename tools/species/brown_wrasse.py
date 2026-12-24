"""Brown wrasse (Labrus merula): model, texture and animations.

    python tools/species/brown_wrasse.py            writes the three asset files
    python tools/species/brown_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 34 cm total length at real size: 16 units to the block, so 5.44 units from the lips to the hind edge
of the tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y`
above the lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by
`place`. The outline is measured from two fish seen from the side, one of which bends its tail and one of which
is a little turned; the width from one seen from straight above. Fin counts are the species' usual ones
(D XVIII,12; A III,10).

The dark olive brown look with a small pale blue dot on every scale and bright blue edges on the fins. The sexes
look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "brown_wrasse"
WIDTH, HEIGHT = 512, 256
UNIT = 0.0544       # units in one hundredth of the length
GROUND = 0.20       # height of the belly in units
DENSITY = 4.5       # texels per hundredth: a texel is about 0.8 millimetres of fish
EYE_DENSITY = 6.0
AXIS = 12.5         # height of the middle of the tail stalk
MIDDLE = 13.5       # height about which the whole fish turns


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 11.4, 7.6, 2.1),
    (2.4, 13.7, 6.4, 3.6),
    (6.0, 16.3, 5.2, 4.8),
    (9.0, 18.1, 4.4, 5.5),
    (13.0, 20.2, 3.4, 6.3),
    (17.0, 21.9, 2.4, 6.9),
    (21.0, 23.6, 1.5, 7.4),
    (25.0, 25.0, 0.8, 7.8),
    (30.0, 26.1, 0.3, 8.0),
    (36.0, 26.7, 0.0, 8.0),
    (42.0, 26.6, 0.0, 7.8),
    (48.0, 25.9, 0.5, 7.4),
    (54.0, 24.7, 1.5, 6.8),
    (60.0, 23.2, 2.9, 6.0),
    (66.0, 21.4, 4.4, 5.0),
    (72.0, 19.8, 5.6, 4.0),
    (77.0, 18.9, 6.3, 3.2),
    (81.0, 18.6, 6.6, 2.6),
    (85.0, 18.8, 6.5, 2.0),
    (88.0, 19.1, 6.2, 1.6),
])
MOUTH_CORNER = 6.0
JOINTS = (48.0, 72.0, 85.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. A broad, full oval: seven facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.42, 0.040), (0.77, 0.150), (0.965, 0.320), (1.00, 0.53), (0.89, 0.750), (0.55, 0.935)]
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
    return 9.2 - d * 1.5 / MOUTH_CORNER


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


GILL_SWEEP = [22.6, 23.0, 24.4, 26.6, 27.4, 26.2, 22.0, 17.4]  # the rear edge of the gill cover


def rings():
    corner = section([7.6, 7.5, 7.1, *[MOUTH_CORNER] * 5], [(0.41, 0.030), (0.76, 0.115), (0.95, 0.250), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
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
        snout(2.4, 0.7, [(0.38, 0.95), (0.66, 0.79), (0.80, 0.52)]),
        corner,
        # the eye sits high, on the flat between this ring and the one before
        section([15.4, 15.5, 16.0, 16.8, 16.6, 15.8, 14.0, 12.2], [(0.40, 0.030), (0.74, 0.095), (0.945, 0.160), (1.0, 0.49), (0.90, 0.735), (0.55, 0.935)]),
        section([19.2, 19.3, 20.1, 21.7, 22.0, 20.8, 17.9, 14.8], [(0.41, 0.034), (0.75, 0.125), (0.95, 0.230), (1.0, 0.505), (0.90, 0.735), (0.56, 0.935)]),
        gill,
        shoulder,
        section([30.0, 30.0, 30.6, 32.0, 32.4, 31.6, 29.0, 26.4], BODY_SHAPE),
        section([38.6, 38.6, 38.7, 39.0, 39.0, 38.7, 38.0, 37.2], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, BODY_SHAPE),
        section(64.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 12, 14
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=11.9, y=15.5, radius=2.05)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 2), "pectoral": (426, 114), "pelvic": (448, 192), "jaw": (2, 148), "eye": (2, 200),
          "mouth": (36, 200), "gills": (36, 210), "crease": (36, 220), "dorsal_1": (48, 192), "dorsal_2": (172, 192), "anal": (342, 192)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 28.5, 75.6, 57.5, 72.4
DORSAL_RAYS = 31                # XVIII,12 and the double last ray
SPINES = 18
DORSAL_SPLIT = 12               # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a long, even row of many spines, then a higher, rounded lobe that ends over the tail stalk
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 5, 12, 17, 19, 21, 23, 26, 28, 30], [3.0, 4.0, 4.5, 4.9, 5.0, 5.3, 6.4, 7.7, 8.6, 8.8, 8.0, 5.6])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 12, 18, 25, 30], [24, 38, 46, 49, 53, 62])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.4, ANAL_START + 2.8], np.linspace(ANAL_START + 4.2, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 7, 9, 11, 12], [2.4, 3.8, 5.0, 6.4, 8.0, 8.9, 9.0, 8.0, 5.8])
    angles = np.interp(np.arange(13), [0, 3, 7, 12], [38, 42, 47, 58])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: broad, its hind edge almost straight, only the corners rounded off.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.92, 1.0], [100.0, 99.9, 99.5, 98.9, 98.0, 95.8])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.92, 1.0], [0, 3.2, 6.3, 8.3, 9.4, 9.7])
    caudal = [((86.2, AXIS + 6.0 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad,
    # rounded paddle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [8.6, 11.4, 14.0, 15.4, 15.6, 14.6, 12.6])
        angle = np.radians(-4 + 31 * t)
        base = np.array([0.3 * t, 2.0 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.6, 2.6), (10.9, 1.1), (10.9, -0.6), (9.9, -2.3), (8.2, -3.5), (6.2, -4.0)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 4, 8, 12], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 7, 11, 14, 17, 19], pad=0.45, embed=1.1),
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
PECTORAL_ORIGIN = np.array([7.3, 8.6, 28.8])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.10, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.9, 0.75, 34.0])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.24, 0.94], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 24.6, 39.0)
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
    jaw = model.bone("jaw", "body", (0, 7.6, 7.0))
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
            wall = mesh.add(points, patch("mouth"), inside=(0, 11.5, 2.4), island="mouth")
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
    ring = loft.rings[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (0.86 * side, 1, 1) + (0, 0, 0.25) for j, side in corners], patch("crease"), outward=(0, 0, 1), island="crease", mirrored=True)

    # Lower jaw: a deep, rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.4):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below], w, depth)
    lower = Loft([jaw_ring(0.45, 2.0, 7.35, 1.1, tongue=0.04), jaw_ring(2.6, 3.55, 6.1, 0.7),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 7.1, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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

PITCH, ROW = 10, 6.0    # texels from dot to dot along a row, and from row to row; every other row is shifted by half
PREOPERCLE = [(17.6, 17.0), (18.6, 14.2), (18.9, 11.0), (18.4, 7.8), (16.8, 5.2), (14.4, 3.9)]  # its edge, downwards

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.94, 1.02, 1.10, 1.06, 0.98, 0.92, 0.96, 1.0])
GIRTH = [0.0, 0.14, 0.27, 0.36, 0.54, 0.72, 0.86, 1.0]
SKIN = [(64, 66, 44), (78, 78, 50), (106, 100, 64), (138, 129, 92), (151, 139, 104), (167, 154, 120), (194, 184, 152), (204, 200, 180)]
RUST = (178, 108, 54)
DOT = [(112, 168, 190), (136, 194, 216), (168, 224, 244), (204, 244, 255), (212, 246, 255), (216, 244, 252), (220, 238, 242), (222, 232, 232)]
BLUE = (104, 214, 255)      # the edge of the fins; they are lit no better than the flanks


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rows_at(xs):
    """The rows of scales at a column of the texture: where the middle row lies and how far apart they are. They
    follow the bend of the fish and draw together towards the tail."""
    d = (xs - SKIN_CORNER[0]) / DENSITY
    axis = np.interp(d, [20.0, 34.0, 50.0, 64.0, 76.0, 90.0], [14.4, 14.8, 14.6, 13.4, 12.6, 12.5])
    return SKIN_CORNER[1] - axis * DENSITY, ROW * np.interp(d, [24.0, 50.0, 78.0], [1.0, 1.0, 0.80])


def scales(xs, ys):
    """Each scale of the trunk: how near a texel lies to its hind edge (0 in the middle, 1 on the edge), how far
    back on the scale it is (-1..1), and a number of its own."""
    middle, height = rows_at(xs + 0.5)
    best, back, chance = np.full(xs.shape, np.inf), np.zeros(xs.shape), np.zeros(xs.shape)
    v = (ys + 0.5 - middle) / height
    for step in (-1, 0, 1):
        row = np.floor(v) + step
        shift = 0.5 * (row % 2)
        column = np.rint((xs + 0.5) / PITCH - shift)
        a, b = (xs + 0.5) / PITCH - shift - column, v - row
        away = np.abs(a) * 2 + np.abs(b)
        closer = away < best
        best, back = np.where(closer, away, best), np.where(closer, 2 * a, back)
        chance = np.where(closer, paintkit.cell_random(column, row, 5), chance)
    return best, back, chance


def dots():
    """The pale dot in the middle of each scale: two by two whole texels, so that all are equally crisp. Returns
    the strength of the dots and that of the soft light round them."""
    dot, glow = np.zeros((HEIGHT, WIDTH)), np.zeros((HEIGHT, WIDTH))
    for row in range(-30, 40):
        for column in range(WIDTH // PITCH + 1):
            x = int((column + 0.5 * (row % 2)) * PITCH)
            middle, height = rows_at(float(x))
            y = int(np.rint(middle + row * height))
            if 2 <= x < WIDTH - 2 and 2 <= y < HEIGHT - 2:
                strength = 0.80 + 0.20 * paintkit.cell_random(column, row, 6)
                dot[y - 1:y + 1, x - 1:x + 1] = strength
                glow[y - 2:y + 2, x - 2:x + 2] = strength
    return dot, glow


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    colour = paintkit.ramp(h, GIRTH, SKIN)
    # large, quiet clouds, a little darker or browner than the rest
    cloud = smooth(2.2 * (paintkit.noise(d / 9.0 + 0.4, y / 7.0, 33) - 0.38)) * paintkit.step(0.95, 0.70, h)
    colour = paintkit.mix(colour, colour * (0.84, 0.82, 0.80), 0.55 * cloud)
    edge, back, chance = scales(xs, ys)
    # rust between the dots, strongest on the fore flank
    rust = paintkit.step(66.0, 32.0, d) * smooth(h / 0.30) * paintkit.step(0.90, 0.66, h)
    rust = rust * (0.55 + 0.45 * paintkit.noise(d / 4.0, y / 3.4, 51)) * paintkit.step(0.35, 0.80, edge)
    colour = paintkit.mix(colour, RUST, 0.38 * rust)
    # every scale is lighter in the middle, and darkest along its hind edge
    colour *= (1.05 + 0.05 * (chance - 0.5) - 0.17 * paintkit.step(0.62, 0.95, edge) * paintkit.step(-0.5, 0.4, back) * paintkit.step(1.12, 0.74, h))[..., None]
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [27.0, 36.0, 54.0, 65.0, 74.0, 85.0], [20.0, 20.8, 19.4, 16.8, 13.4, 12.6])
    colour *= (1 - 0.16 * (np.abs(y - lateral) < 0.13) * (d > 27) * (d < 85))[..., None]
    dot, glow = dots()
    strength = paintkit.step(0.015, 0.09, t) * np.interp(h, [0.0, 0.66, 0.86, 0.97], [1.0, 1.0, 0.50, 0.0]) * np.interp(d, [20.0, 60.0, 88.0], [1.0, 0.92, 0.62])
    pale = paintkit.ramp(h, GIRTH, DOT)
    colour = paintkit.mix(colour, pale, 0.16 * glow * strength)
    colour = paintkit.mix(colour, pale, 0.94 * dot * strength)
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.14 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin lies in a soft hollow, dark above
    root = np.hypot(d - PECTORAL_ORIGIN[2], (y - PECTORAL_ORIGIN[1]) / 1.35)
    colour *= (1 - 0.22 * paintkit.step(3.2, 1.3, root))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE, (0.35 * paintkit.step(76.0, 85.5, d) + 0.40 * paintkit.step(0.0, 0.7, into)) * (1 - 0.7 * dot))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.05 * (ring > FIRST_CAUDAL)) * (1 - 0.18 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.6 * paintkit.cell_random(np.floor(y * 1.6), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.28 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, xs, ys, colour), colour)


HEAD = [(66, 72, 48), (80, 85, 54), (138, 138, 88), (160, 148, 96), (182, 166, 122), (204, 198, 178)]
RIM = (206, 200, 164)       # an edge that catches the light
LIP, CHIN = (190, 182, 164), (212, 210, 200)


def head_dots(xs, ys, d, y):
    """Dots strewn over cheek, gill cover and nape: more loosely than on the trunk, but still whole texels."""
    found = np.zeros(xs.shape)
    pitch_x, pitch_y = 11, 8
    for row in range(HEIGHT // pitch_y):
        for column in range(160 // pitch_x):
            a, b, c = (paintkit.cell_random(column, row, 71 + i) for i in range(3))
            x = int((column + 0.5 * (row % 2)) * pitch_x + 4 * a)
            v = int(row * pitch_y + 3 * b)
            if c > 0.14 and 1 <= x and 1 <= v:
                found[v:v + 2, x:x + 2] = 0.80 + 0.20 * a
    # none on the forehead, the snout and the lips
    line = np.interp(d, [6.0, 10.0, 14.0, 20.0, 27.0], [9.5, 12.2, 16.8, 20.4, 23.5])
    return found * (y < line) * (d > 7.5) * (y > np.interp(d, [7.0, 16.0, 24.0], [7.0, 4.4, 3.4]))


def paint_head(y, d, k, ring, t, h, xs, ys, trunk):
    """Greener than the trunk, with rust on cheek and gill cover and a pale throat."""
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = paintkit.noise(d / 1.6, y / 1.6, 41) - 0.5
    head = paintkit.ramp(h, [0.0, 0.14, 0.32, 0.54, 0.76, 1.0], HEAD)
    rust = smooth(2.0 * (paintkit.noise(d / 3.0 + 0.5, y / 2.6, 61) - 0.28)) * paintkit.step(8.0, 13.0, d) * smooth((h - 0.16) / 0.2) * paintkit.step(0.92, 0.74, h)
    head = paintkit.mix(head, RUST, 0.42 * rust)
    head = paintkit.mix(head, (134, 116, 84), 0.45 * paintkit.step(9.5, 4.0, d) * paintkit.step(0.1, 0.4, h))     # the snout is browner
    # The throat is pale
    head = paintkit.mix(head, CHIN, np.interp(d, [6.0, 13.0], [0.92, 0.60]) * paintkit.step(np.interp(d, [6.0, 13.0], [0.52, 0.80]), np.interp(d, [6.0, 13.0], [0.80, 0.97]), h + 0.08 * wander))
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 17.2) & (y > 3.8)
    head *= (1 + 0.14 * np.clip(1 - np.hypot(d - 13.6, (y - 9.6) * 1.1) / 4.6, 0, 1) - 0.13 * lateral * ahead * paintkit.step(1.3, 0.15, edge))[..., None]
    head *= (1 - 0.26 * lateral * (edge < 0.16))[..., None]
    head = paintkit.mix(head, RIM, 0.24 * lateral * ~ahead * (edge > 0.16) * (edge < 0.48))
    head *= (1 + 0.10 * np.clip(1 - np.hypot(d - 23.0, (y - 11.5) * 0.55) / 3.5, 0, 1))[..., None]   # the gill cover is a low cushion
    head *= (1 - 0.16 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.8) * (k < 6.4))[..., None]
    head = paintkit.mix(head, RIM, 0.34 * (ring > GILL_RING - 0.09) * (k > 2.0) * (k < 6.0))

    # The nape is scaled like the trunk
    nape = paintkit.step(17.5, 21.0, d + 2.0 * wander) * paintkit.step(16.8, 18.4, y)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    dot = head_dots(xs, ys, d, y) * (nape < 0.5) * (socket > 1.35)
    head = paintkit.mix(head, paintkit.ramp(h, GIRTH, DOT), 0.92 * dot)
    head = paintkit.mix(head, trunk, nape)

    # The socket: a soft shadow round the eye.
    head *= (1 - 0.26 * paintkit.step(1.42, 1.0, socket))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.4, 5.0, 6.6, 7.6], [1.2, 1.7, 1.5, 0.8, 0.1])
    upper_lip = (d < 7.6) & (y > lip) & (y < roll)
    head = paintkit.mix(head, LIP, 0.85 * upper_lip * paintkit.step(0.0, 0.6, y - lip))
    head = paintkit.mix(head, (232, 228, 214), 0.45 * upper_lip * (np.abs(y - lip - 0.85) < 0.30))
    head *= (1 - 0.20 * (d < 7.6) * (d > 1.6) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    head = paintkit.mix(head, (54, 42, 36), 0.85 * (d < MOUTH_CORNER + 0.7) * (y > lip - 0.3) * (y < lip + 0.16))
    for spot_d, spot_y in ((8.3, 15.0), (9.0, 15.9)):
        head = paintkit.mix(head, (40, 38, 28), 0.75 * (np.hypot(d - spot_d, y - spot_y) < 0.20))
    return head


def paint_jaw(attrs):
    """The lower lip is thick and pale, its fold dark; behind it the chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = paintkit.ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(216, 210, 196), (222, 218, 206), (190, 184, 166), (206, 204, 192), (214, 212, 204)])
    colour = paintkit.mix(colour, (120, 108, 88), 0.24 * (np.abs(k - 1.62) < 0.13) * paintkit.step(6.6, 5.4, d))
    colour *= (1 - 0.10 * paintkit.step(2.4, 1.4, d))[..., None]
    return paintkit.mix(colour, (84, 66, 58), 0.55 * (k < 1.09))


def paint_eye(attrs):
    """An orange gold ring in a dark eye, brightest round the pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(250, 160, 62), (242, 136, 44), (196, 98, 36)])
    colour = paintkit.mix(colour, (255, 228, 140), 0.95 * (radius < 0.60))
    colour = np.where((radius < 0.47)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.84)[..., None], (70, 66, 48), colour)
    colour = np.where((np.maximum(np.abs(a + 0.36), np.abs(b - 0.40)) < 0.18)[..., None], (244, 248, 250), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = (104, 104, 76)
FIN, RAY = [(108, 106, 78), (94, 100, 88), (80, 94, 100)], (48, 52, 46)
THIN = 0.118    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def membrane(m, rays, seed):
    """The dark skin between the rays, and the length of the fin at each texel."""
    rays = np.asarray(rays, float)
    lengths = np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1)
    cell = np.clip(m.cell, 0, len(rays) - 2)
    length = lengths[cell] * (1 - m.across) + lengths[cell + 1] * m.across
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], FIN)
    colour = colour * (1.04 + 0.10 * (paintkit.noise((m.cell + m.across) / 2.2, m.along * 3, seed) - 0.5) - 0.18 * paintkit.step(0.16, 0.0, m.along)
                       + 0.10 * np.sin(np.pi * m.across))[..., None]
    return colour, length


def edged(colour, below, width=0.80):
    """The bright blue edge, `below` hundredths under the outline: a thin line, with a hint of blue before it."""
    colour = paintkit.mix(colour, BLUE, 0.22 * paintkit.step(width + 0.7, width, below))
    return paintkit.mix(colour, BLUE, 0.96 * (below < width))


def paint_dorsal(m, rays, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    colour, length = membrane(m, rays, 7)
    colour = paintkit.mix(colour, SKIN[2], 0.35 * paintkit.step(0.5, 0.0, along))
    colour = paintkit.mix(colour, RAY, np.where(number < SPINES, 0.40, 0.36) * (m.ray < THIN))
    # behind each spine the membrane rises in a small tag and falls to the next one
    notch = np.interp(number, [0, 12, 18], [0.24, 0.20, 0.02])
    fall = np.where(m.across < 0.30, 0.0, (m.across - 0.30) / 0.70) ** 1.6 * paintkit.step(1.02, 0.94, m.across)
    limit = 1 - notch * fall
    return edged(colour, (limit - along) * length, np.interp(number, [0, 16, 19], [0.66, 0.66, 0.80])), m.inside & (along <= limit)


def paint_anal(m, rays):
    colour, length = membrane(m, rays, 11)
    colour = rays_of(m, colour, RAY, THIN, 0.36, branch=0.8, first_spines=3)
    limit = 1 - np.where(m.cell < 3, 0.12, 0.03) * np.sin(np.pi * m.across)
    return edged(colour, (limit - m.along) * length), m.inside & (m.along <= limit)


def paint_caudal(m, rays):
    colour, length = membrane(m, rays, 12)
    colour = paintkit.mix(colour, CAUDAL_BASE, 0.6 * paintkit.step(0.45, 0.10, m.along))
    colour = rays_of(m, colour, RAY, THIN, 0.34, branch=0.70)
    limit = 1 - 0.015 * np.sin(np.pi * m.across)
    # the edge runs round the corners and a little way forward along the outer rays
    side = np.minimum(m.position, 1 - m.position) * 14 * m.gap / np.maximum(paintkit.step(0.42, 0.80, m.along), 1e-3) + 9 * (m.along < 0.42)
    return edged(colour, np.minimum((limit - m.along) * length, side), 0.92), m.inside & (m.along <= limit)


def paint_pectoral(m, rays):
    """Clearer than the others, a rusty patch at its root; only the faintest blue edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.10, 0.24, 0.6, 1.0], [(150, 96, 54), (138, 96, 58), (96, 90, 66), (104, 104, 84), (98, 104, 98)])
    colour = rays_of(m, colour, RAY, THIN, 0.46, branch=0.5)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return paintkit.mix(colour, (110, 150, 180), 0.45 * (m.along > limit - 0.04)), m.inside & (m.along <= limit)


def paint_pelvic(m, rays):
    colour, length = membrane(m, rays, 15)
    colour = rays_of(m, colour, RAY, THIN, 0.34, branch=0.8, first_spines=1)
    limit = 1 - 0.04 * np.sin(np.pi * m.across)
    return edged(colour, np.minimum((limit - m.along) * length, np.where(m.along > 0.3, m.position * 5 * m.gap, np.inf)), 0.70), m.inside & (m.along <= limit)


FIN_PAINTERS = {"dorsal_1": lambda m, rays: paint_dorsal(m, rays, 0), "dorsal_2": lambda m, rays: paint_dorsal(m, rays, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = (("mouth", (128, 84, 72)), ("gills", (66, 46, 38)), ("crease", (92, 80, 52)))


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

    # Cruising at 0.8 lengths in a second: the pectoral fins row, two strokes in a second, each lifting the heavy
    # fish a hair; the tail only helps, with a low wave of the same beat.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 2.2, 60), ("tail", 3.9, 115), ("caudal_fin", 6.0, 172)], cycles=2)
    paddle(swim, 2, 50, 34, 26, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.024 * animkit.sine(phase, 2, 60), 0))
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
    lying = 8.0 * UNIT - (GROUND + MIDDLE * UNIT)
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
