"""Tautog (Tautoga onitis): model, three textures and animations.

    python tools/species/tautog.py            writes the six asset files
    python tools/species/tautog.py --layout   writes textures that show the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the lips to the hind edge
of the tail fin. Everything below is given in hundredths of that length, as measured from the photographs: `d`
behind the tip of the snout, `y` above the lowest point of the belly, `x` from the middle. Only the finished
model is brought to size, by `place`. The outline follows a large living fish seen exactly from the side; the
spread fins are taken from one swimming over rocks and one held up to the light. Fin counts are the species'
usual ones (D XVI,10; A III,8).

One model carries three textures: the brown, barred one of females and most other fish, the charcoal one of large
males with their white chin, and the green one of the young that live among eelgrass and sea lettuce.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "tautog"
TEXTURES = {"female": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
UNIT = 0.064        # units in one hundredth of the length
GROUND = 0.32       # height of the belly in units: the anal and pelvic fins reach down to about 0
DENSITY = 4.5       # texels per hundredth: a texel is a little less than one millimetre of fish
EYE_DENSITY = 7.0
AXIS = 15.4         # height of the middle of the tail stalk
MIDDLE = 16.0       # height about which the whole fish turns


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 15.4, 11.6, 2.5),
    (2.0, 18.0, 10.4, 4.0),
    (4.6, 20.6, 8.8, 4.9),
    (7.5, 23.4, 7.1, 5.6),
    (9.5, 25.1, 6.0, 6.0),
    (12.0, 26.9, 4.7, 6.4),
    (15.5, 28.8, 3.2, 6.8),
    (19.5, 30.5, 2.0, 7.1),
    (23.0, 31.6, 1.3, 7.3),
    (27.0, 32.2, 0.8, 7.4),
    (33.0, 32.4, 0.1, 7.5),
    (38.0, 32.1, 0.0, 7.45),
    (44.0, 31.5, 0.5, 7.2),
    (51.0, 30.3, 1.6, 6.7),
    (57.0, 28.9, 2.8, 6.1),
    (62.5, 27.1, 4.0, 5.4),
    (68.0, 24.9, 5.6, 4.7),
    (73.0, 23.1, 7.3, 4.0),
    (78.0, 22.3, 8.4, 3.3),
    (81.0, 22.2, 8.6, 2.9),
    (85.0, 22.5, 8.3, 2.0),
    (88.0, 22.8, 8.0, 1.7),
])
MOUTH_CORNER = 6.9
JOINTS = (51.0, 72.0, 85.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. A thick, high oval: seven facets a side, each looking a clearly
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
    """Height of the line where the jaws meet: low on the head, slanting down a little."""
    return 13.4 - d * 1.0 / MOUTH_CORNER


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


GILL_SWEEP = [22.5, 23.0, 24.6, 27.2, 28.2, 26.8, 22.6, 18.4]  # the rear edge of the gill cover


def rings():
    corner = section([8.6, 8.5, 8.2, *[MOUTH_CORNER] * 5], [(0.40, 0.030), (0.74, 0.110), (0.93, 0.230), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.41, 0.036), (0.76, 0.140), (0.955, 0.285), (1.0, 0.51), (0.90, 0.740), (0.56, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (3.4, 4.2, 4.8, 5.0, 5.0, 4.8, 4.2, 3.4)
    return [
        snout(0.0, 1.5, [(0.50, 0.92), (0.86, 0.66), (1.0, 0.32)]),
        snout(2.0, 1.2, [(0.44, 0.93), (0.79, 0.74), (0.97, 0.44)]),
        snout(4.6, 0.6, [(0.42, 0.95), (0.76, 0.81), (0.94, 0.57)]),
        corner,
        # the eye sits high, on the flat between this ring and the one before
        section([14.6, 14.7, 15.2, 16.2, 16.0, 15.2, 13.8, 12.6], [(0.40, 0.032), (0.74, 0.110), (0.945, 0.195), (1.0, 0.50), (0.90, 0.735), (0.55, 0.935)]),
        section([19.2, 19.3, 19.8, 21.4, 21.6, 20.4, 17.8, 15.4], [(0.41, 0.034), (0.75, 0.125), (0.95, 0.240), (1.0, 0.505), (0.90, 0.735), (0.56, 0.935)]),
        gill,
        shoulder,
        section([37.0, 37.0, 37.2, 37.6, 37.6, 37.2, 36.2, 35.2], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(65.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 12, 14
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=11.6, y=21.2, radius=1.75)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (432, 2), "pectoral": (420, 114), "pelvic": (440, 192), "jaw": (2, 133), "eye": (2, 200),
          "mouth": (36, 200), "gills": (36, 210), "crease": (36, 220), "dorsal_1": (46, 192), "dorsal_2": (184, 192), "anal": (330, 192)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 26.0, 73.5, 55.5, 72.5
DORSAL_RAYS = 27                # XVI,10 and the double last ray
SPINES = 16
DORSAL_SPLIT = 14               # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a low, even row of many spines, then a high, rounded lobe
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 8, 14, 16, 18, 20, 22, 24, 25, 26], [4.2, 4.9, 5.2, 5.3, 5.6, 6.8, 9.0, 10.8, 11.4, 10.2, 8.8, 6.6])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 14, 18, 22, 26], [10, 24, 37, 42, 47, 58])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.6, ANAL_START + 3.2], np.linspace(ANAL_START + 4.9, ANAL_END, 9)])
    lengths = np.interp(np.arange(12), [0, 1, 2, 3, 5, 7, 8, 9, 10, 11], [3.0, 4.8, 6.2, 7.8, 9.6, 10.4, 10.2, 9.4, 8.0, 6.0])
    angles = np.interp(np.arange(12), [0, 3, 7, 11], [34, 38, 42, 54])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: broad, its hind edge nearly straight, its corners rounded off.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.72, 0.86, 1.0], [100.0, 99.9, 99.2, 98.0, 95.2])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.4, 0.72, 0.86, 1.0], [0, 4.9, 8.9, 10.6, 11.5])
    caudal = [((86.4, AXIS + 7.0 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad,
    # rounded paddle.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [9.0, 12.0, 14.9, 16.4, 16.6, 15.6, 13.6])
        angle = np.radians(-3 + 29 * t)
        base = np.array([0.3 * t, 2.2 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(11.6, 2.9), (12.9, 1.2), (12.8, -0.8), (11.6, -2.7), (9.7, -4.0), (7.4, -4.6)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.4, -1.4, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 4, 9, 14], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 3, 6, 9, 11, 13], pad=0.45, embed=1.1),
        "anal": Fin(anal, [0, 2, 4, 7, 9, 11], pad=0.45, embed=1.1),
        "caudal": Fin(caudal, [0, 1, 3, 7, 11, 13, 14], pad=0.45, embed=2.0),
        "pectoral": Fin(pectoral, [0, 2, 4, 7, 10, 12], pad=0.45, embed=1.4),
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
PECTORAL_ORIGIN = np.array([6.75, 11.4, 30.2])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.10, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.9, 0.75, 32.5])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.34, 0.92], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 29.9, 40.0)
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
    body = model.bone("body", "root", (0, MIDDLE, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 11.9, 8.4))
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
            points = [p if ring < CORNER_RING or j == 4 else p * (0.86, 1, 1) + (0, 0.7, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth"), inside=(0, 16.0, 3.0), island="mouth")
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
    lower = Loft([jaw_ring(0.12, 2.42, 11.7, 1.5, tongue=0.04), jaw_ring(1.9, 3.85, 9.6, 1.2), jaw_ring(4.5, 4.8, 8.4, 0.6),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 11.2, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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

    # From afar the lower jaw borrows the skin behind the mouth, whose upper part has the dark of the cheek: it
    # is to show the pale chin only, on males as on the others.
    corner_ring, behind = (loft.flat[i] + corner for i in (CORNER_RING, CORNER_RING + 1))
    chin_at = {(i, j): tuple(corner_ring[j] + (3 + 8 * i, 5 if j == WIDEST else 0)) for i in (0, 1) for j in range(WIDEST, POINTS)}
    for face in model.far["body"].faces:
        if max(d for _, _, d in face.points) < MOUTH_CORNER + 0.01 and np.mean([y - mouth(d) for _, y, d in face.points]) < 0:
            face.uvs = [next((chin_at[i, j] for i, j in chin_at if np.allclose(uv, (corner_ring, behind)[i][j])), uv) for uv in face.uvs]

    # Everything is in place: from hundredths of the length to units.
    faces = {id(face): face for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted much lighter than they
# are to appear; that also keeps the form of a dark fish readable. `h` is the height on the side of the fish as
# a share of its depth there: 0 on the back, 1 on the belly.

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 5.0, 3.6, 3.8   # texels: scales are small
PREOPERCLE = [(17.2, 22.0), (18.7, 18.6), (19.6, 14.6), (19.5, 10.6), (18.2, 7.4), (15.8, 5.2)]  # its edge, downwards
WHITE_CHIN = [(7.0, 12.0), (10.0, 11.9), (13.0, 11.0), (15.5, 9.2), (17.4, 6.6), (18.6, 2.0)]    # upper and hind border of the white
FLANK_SPOT = (62.5, 14.6)       # the small white spot of many large males

# The bars: where each crosses the middle of the flank, half its width, how far its upper end leans back.
BARS = [(31.6, 2.3, 1.0), (39.6, 2.6, 1.6), (48.8, 3.0, 1.8), (58.2, 2.6, 1.6), (67.0, 2.6, 0.8), (76.6, 2.3, 0.0)]

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.90, 0.95, 1.0, 1.05, 1.03, 0.98, 0.93, 0.97, 1.0])
GIRTH = [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0]
FLESH = {"female": [(92, 79, 60), (109, 93, 70), (164, 141, 108), (192, 166, 129), (200, 176, 139), (206, 187, 154), (208, 193, 164)],
         "male": [(54, 52, 56), (62, 60, 64), (92, 89, 93), (108, 104, 107), (110, 105, 107), (110, 105, 106), (116, 111, 111)],
         "young": [(70, 106, 62), (84, 126, 72), (130, 186, 112), (152, 214, 136), (168, 224, 154), (194, 232, 184), (212, 236, 204)]}
BLOTCH = {"female": [(50, 40, 31), (58, 47, 36), (84, 67, 51), (96, 77, 59), (104, 84, 65), (120, 100, 78), (136, 116, 92)],
          "male": [(36, 34, 38), (42, 40, 44), (60, 57, 61), (70, 66, 70), (74, 70, 73), (82, 77, 79), (90, 85, 86)],
          "young": [(36, 46, 28), (42, 54, 32), (60, 76, 44), (70, 88, 52), (80, 100, 60), (104, 130, 84), (130, 156, 108)]}
BLOTCH_STRENGTH = {"female": 0.88, "male": 0.55, "young": 0.94}


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scales(d, xs, ys):
    """The net of scales. Each lies over the one behind it, so its free edge is an arc open to the front.
    Returns how near a texel is to that edge (0..1), a random number per scale and the middle of the scale."""
    squeeze = np.interp(d, [55.0, 78.0], [1.0, 0.85])
    v = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE_ROW * squeeze)
    u = xs / SCALE_COLUMN
    front, away, chance = np.full(u.shape, np.inf), np.ones(u.shape), np.zeros(u.shape)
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
    centre = (np.where(np.isfinite(front), front, u) * SCALE_COLUMN - SKIN_CORNER[0]) / DENSITY
    return paintkit.step(0.55, 0.95, away), chance, centre


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def blotches(d, y, h):
    """How dark the bars are at a place, 0..1. Each bar is a pile of large, uneven blotches with soft edges: it
    swells, thins out and breaks, and frays towards the belly."""
    amount = np.zeros(np.shape(d))
    for index, (middle, half, back) in enumerate(BARS):
        sway = 3.0 * (paintkit.noise(y / 5.5, index * 7.3 + 0.5, 31) - 0.5)
        width = half * (0.55 + 0.95 * paintkit.noise(y / 5.0 + 11.7 * index, index + 0.5, 32))
        amount = np.maximum(amount, 1.25 - np.abs(d - middle - back * (y - 15) / 10 - sway) / width)
    # large holes and islands, and a finer unevenness of the edges
    amount += 2.6 * (paintkit.noise(d / 4.6 + 3.3, y / 4.2 + 0.4, 33) - 0.53) + 0.9 * (paintkit.noise(d / 1.7, y / 1.6, 34) - 0.5)
    return smooth(amount / 0.95) * paintkit.step(0.96, 0.66, h) * paintkit.step(83.5, 80.0, d)


def scatter(d, y, seed):
    """Spots of uneven size strewn without order."""
    found = np.zeros(np.shape(d))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            column, row = np.floor(d / 1.7) + dx, np.floor(y / 1.5) + dy
            a, b, size = (paintkit.cell_random(column, row, seed + i) for i in range(3))
            near = np.hypot(d - 1.7 * (column + a), (y - 1.5 * (row + b)) * 1.15)
            found = np.maximum(found, (size > 0.55) * (near < 0.10 + 0.50 * (size - 0.4)))
    return found


def specks(d, y, h):
    """Small dark spots low on the flank and on the breast."""
    return scatter(d, y, 71) * paintkit.step(0.66, 0.78, h) * paintkit.step(0.99, 0.94, h)


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    rim, chance, centre = scales(d, xs, ys)
    colour = paintkit.ramp(h, GIRTH, FLESH[form])
    if form == "young":     # patches of yellower green among the bluer ones
        colour = paintkit.mix(colour, colour * (1.08, 0.98, 0.70), 0.8 * smooth(2.4 * (paintkit.noise(d / 7, y / 6, 51) - 0.35)))
    elif form == "female":  # a warmer and an olive brown
        colour = paintkit.mix(colour, colour * (0.95, 0.97, 0.90), smooth(2.4 * (paintkit.noise(d / 8, y / 7, 51) - 0.35)))
    dark = paintkit.ramp(h, GIRTH, BLOTCH[form])
    amount = blotches(0.45 * centre + 0.55 * d, y, h) * BLOTCH_STRENGTH[form]
    colour = paintkit.mix(colour, dark, amount)
    colour = paintkit.mix(colour, dark, {"female": 0.55, "male": 0.25, "young": 0.75}[form] * specks(d, y, h) * (d > 20) * (d < 74))
    # the free edge of each scale is dark, its middle a little lighter, as on a living fish
    colour = colour * (1.03 - (0.17 if form == "male" else 0.13) * rim * paintkit.step(1.0, 0.84, t))[..., None]
    colour *= (1 + 0.07 * (chance - 0.5) * paintkit.step(1.0, 0.80, t))[..., None]
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [27.0, 36.0, 55.0, 66.0, 74.0, 85.0], [25.6, 26.6, 24.4, 20.4, 16.6, 15.6])
    colour *= (1 - 0.12 * (np.abs(y - lateral) < 0.13) * (xs % 7 < 4) * (d > 27) * (d < 85))[..., None]
    if form == "male":
        away = np.hypot((d - FLANK_SPOT[0]) / 1.25, y - FLANK_SPOT[1]) + 0.8 * (paintkit.noise(d / 0.9, y / 0.9, 81) - 0.5)
        colour = paintkit.mix(colour, (214, 208, 206), 0.85 * paintkit.step(1.45, 0.85, away))
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.13 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin lies in a soft hollow
    root = np.hypot((d - 30.2) / 1.0, (y - 11.4) / 1.35)
    colour *= (1 - 0.20 * paintkit.step(3.2, 1.4, root))[..., None]
    # the stalk runs out over the bases of the fin's rays
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.75 * paintkit.step(77.0, 85.5, d))
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.90 * paintkit.step(0.0, 0.6, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.11 * paintkit.step(0.0, 0.3, into)) * (1 - 0.18 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.6 * paintkit.cell_random(np.floor(y * 1.6), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys, colour), colour)


HEAD = {"female": [(96, 82, 60), (112, 96, 69), (156, 134, 99), (176, 152, 114), (184, 161, 124), (200, 180, 148)],
        "male": [(54, 52, 57), (62, 60, 65), (94, 91, 97), (108, 104, 110), (112, 107, 111), (124, 119, 120)],
        "young": [(74, 104, 60), (90, 122, 68), (142, 176, 100), (172, 200, 116), (182, 212, 142), (206, 230, 192)]}
PALE = {"female": (214, 192, 156), "male": (148, 143, 148), "young": (212, 226, 158)}      # a rim that catches the light
LIPS = {"female": (170, 148, 122), "male": (98, 94, 102), "young": (150, 180, 122)}
CHIN = {"female": (212, 194, 166), "male": (238, 235, 232), "young": (214, 234, 200)}
CHIN_STRENGTH = {"female": 0.45, "male": 0.95, "young": 0.45}


def paint_head(form, y, d, k, ring, t, h, xs, ys, trunk):
    """A smooth, velvety head without scales in front; on the nape the scales of the trunk begin."""
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = paintkit.noise(d / 1.6, y / 1.6, 41) - 0.5
    head = paintkit.ramp(h, [0.0, 0.14, 0.30, 0.54, 0.76, 1.0], HEAD[form])
    dark = paintkit.ramp(h, GIRTH, BLOTCH[form])
    # soft clouds, and two dark streaks that run back from the eye
    clouds = smooth(2.6 * (paintkit.noise(d / 3.0, y / 2.6, 61) - 0.46)) * paintkit.step(5.0, 9.0, d) * paintkit.step(0.85, 0.65, h)
    streaks = np.zeros(d.shape)
    for path in ([(12.6, 22.4), (16.5, 24.0), (20.5, 23.6)], [(12.4, 20.4), (15.5, 18.6), (18.0, 15.0)]):
        streaks = np.maximum(streaks, paintkit.step(1.25, 0.35, paintkit.polyline_distance(d, y, path)[0] + 0.7 * wander))
    head = paintkit.mix(head, dark, {"female": 0.50, "male": 0.30, "young": 0.55}[form] * np.maximum(clouds, 0.9 * streaks))
    head *= (1 + 0.025 * fleck)[..., None]
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 22.2) & (y > 5.0)
    head *= (1 + 0.10 * np.clip(1 - np.hypot(d - 13.8, (y - 14.6) * 1.1) / 5.0, 0, 1) - 0.12 * lateral * ahead * paintkit.step(1.3, 0.15, edge))[..., None]
    head *= (1 - 0.24 * lateral * (edge < 0.16))[..., None]
    head = paintkit.mix(head, PALE[form], 0.30 * lateral * ~ahead * (edge > 0.16) * (edge < 0.50))
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 23.8, (y - 15.0) * 0.55) / 3.6, 0, 1))[..., None]   # the gill cover is a low cushion
    head *= (1 - 0.14 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.8) * (k < 6.4))[..., None]
    head = paintkit.mix(head, PALE[form], 0.42 * (ring > GILL_RING - 0.09) * (k > 2.0) * (k < 6.0))

    # The nape is scaled like the trunk
    head = paintkit.mix(head, trunk, paintkit.step(17.5, 21.5, d + 2.0 * wander) * paintkit.step(22.4, 24.0, y))

    # The pale chin runs on from the lower jaw over the throat, on large males as a clear white; behind it frays into the dark.
    border = np.interp(d, *zip(*WHITE_CHIN)) + 1.6 * wander
    border = np.where(d < MOUTH_CORNER + 0.5, lip - 0.3, border)
    white = (d > 5.0) * paintkit.step(border + 0.45, border - 0.45, y) * paintkit.step(19.6, 15.6, d + 1.6 * wander)
    head = paintkit.mix(head, np.array(CHIN[form], float), CHIN_STRENGTH[form] * white)
    head = paintkit.mix(head, dark, 0.40 * scatter(d, y, 74) * (d > 9.5) * (h > 0.60) * (h < 0.95))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.5, 1.0, socket))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.0, 4.6, 6.6, 7.8], [1.55, 2.0, 1.9, 1.3, 0.3])
    upper_lip = (d < 7.8) & (y > lip) & (y < roll)
    head = paintkit.mix(head, LIPS[form], 0.75 * upper_lip * paintkit.step(0.0, 0.9, y - lip))
    head *= (1 - 0.14 * paintkit.step(2.4, 1.6, d))[..., None]     # the blunt front catches the light
    head *= (1 - 0.30 * (d < 7.8) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    head = paintkit.mix(head, (40, 28, 28), 0.85 * (d < MOUTH_CORNER + 0.6) * (y > lip - 0.3) * (y < lip + 0.16))
    # the stout front teeth show between the lips
    teeth = ((d > 2.0) & (d < 2.4) & (y < lip + 0.5)) | ((d > 2.9) & (d < 3.25) & (y < lip + 0.34))
    head = paintkit.mix(head, (244, 238, 220), 0.85 * teeth * (y > lip - 0.3))
    for spot_d, spot_y in ((8.3, 20.6), (9.1, 21.4)):
        head = paintkit.mix(head, BLOTCH[form][0], 0.70 * (np.hypot(d - spot_d, y - spot_y) < 0.20))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    front, rear = {"female": ((180, 160, 132), (206, 186, 155)), "male": ((236, 233, 230), (236, 233, 230)), "young": ((196, 218, 176), (214, 236, 200))}[form]
    base = paintkit.ramp(d, [2.0, 6.5], [front, rear])
    colour = paintkit.ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(250, 250, 250), (252, 252, 252), (238, 238, 238), (236, 236, 236), (230, 230, 230)]) / 250 * base
    colour *= (1 - 0.12 * (np.abs(k - 1.50) < 0.12) * paintkit.step(7.5, 5.0, d))[..., None]     # the lower lip ends in a fold
    colour *= (1 - 0.12 * paintkit.step(2.6, 1.6, d))[..., None]
    return paintkit.mix(colour, (96, 78, 70), 0.55 * (k < 1.09))


def paint_eye(form, attrs):
    """A brown to brassy iris, a thin bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    tones = {"female": [(176, 146, 88), (142, 112, 66), (92, 72, 46)], "male": [(150, 136, 116), (118, 104, 90), (76, 68, 64)],
             "young": [(196, 186, 92), (158, 146, 66), (100, 98, 48)]}[form]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], tones)
    colour = paintkit.mix(colour, {"female": (232, 204, 132), "male": (214, 200, 168), "young": (240, 224, 120)}[form], 0.85 * (radius < 0.61))
    colour = np.where((radius < 0.48)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.88)[..., None], np.array(BLOTCH[form][1], float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.32), np.abs(b - 0.36)) < 0.15)[..., None], (240, 246, 250), colour)
    return colour, radius <= 1.03


# Fins: colour at the base, in the middle and at the edge, and of the rays.
CAUDAL_BASE = {"female": (140, 117, 88), "male": (80, 76, 80), "young": (146, 186, 108)}
FIN = {"female": [(132, 112, 84), (128, 108, 82), (112, 95, 73)], "male": [(82, 78, 82), (72, 69, 73), (62, 59, 64)], "young": [(142, 168, 88), (198, 166, 78), (226, 154, 62)]}
RAY = {"female": (70, 57, 44), "male": (42, 40, 44), "young": (136, 98, 42)}
RIM = {"female": (166, 146, 112), "male": (222, 218, 216), "young": (240, 186, 98)}
THIN = 0.118    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def membrane(form, m, number, seed, mottled):
    """The skin between the rays, with large dark clouds that carry the bars of the flank on."""
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], FIN[form])
    cloud = smooth(2.8 * (paintkit.noise(number / 2.6, m.along * 2.2, seed) - 0.42))
    colour = paintkit.mix(colour, BLOTCH[form][3], mottled * cloud * (paintkit.step(1.0, 0.55, m.along) if form == "young" else 1.0))
    return colour * (1 - 0.12 * paintkit.step(0.14, 0.0, m.along))[..., None]


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    soft = paintkit.step(SPINES - 1.0, SPINES + 1.0, number)
    colour = membrane(form, m, number, 7, {"female": 0.75, "male": 0.30, "young": 0.65}[form])
    colour = paintkit.mix(colour, colour * 1.16, 0.7 * soft * paintkit.step(0.25, 0.7, along))   # the lobe is clearer
    colour = paintkit.mix(colour, RIM[form], (0.42 if form == "male" else 0.30) * soft * paintkit.step(0.88, 0.97, along))
    colour = paintkit.mix(colour, RAY[form], 0.55 * (m.ray < THIN))
    # behind each spine the membrane rises in a small round tag and falls to the next one
    notch = np.interp(number, [0, 14, 16.5], [0.24, 0.22, 0.03])
    fall = np.where(m.across < 0.30, 0.0, (m.across - 0.30) / 0.70) ** 1.6 * paintkit.step(1.02, 0.94, m.across)
    colour = paintkit.mix(colour, RIM[form], 0.38 * (1 - soft) * (along > 0.86 - notch * fall))
    return colour, m.inside & (along <= 1 - notch * fall)


def paint_anal(form, m):
    colour = membrane(form, m, m.cell + m.across, 11, {"female": 0.80, "male": 0.30, "young": 0.70}[form])
    colour = paintkit.mix(colour, RIM[form], (0.60 if form == "male" else 0.25) * paintkit.step(0.90, 0.97, m.along))
    colour = rays_of(m, colour, RAY[form], THIN, 0.50, branch=0.6, first_spines=3)
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 3, 0.16, 0.04) * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    colour = paintkit.ramp(m.along, [0.0, 0.45, 1.0], [CAUDAL_BASE[form], *FIN[form][1:]])
    cloud = smooth(2.8 * (paintkit.noise(m.position * 5, m.along * 2.5, 12) - 0.45))
    colour = paintkit.mix(colour, BLOTCH[form][3], {"female": 0.45, "male": 0.25, "young": 0.50}[form] * cloud * paintkit.step(0.85, 0.45, m.along))
    # a clear hind rim, frayed along the rays
    reach = 0.90 + 0.04 * paintkit.cell_random(m.cell * 2 + (m.across > 0.5), 0, 61) - 0.04 * (m.ray > 2 * THIN)
    colour = paintkit.mix(colour, RIM[form], {"female": 0.45, "male": 0.72, "young": 0.35}[form] * paintkit.step(reach - 0.03, reach + 0.03, m.along))
    return rays_of(m, colour, RAY[form], THIN, 0.50, branch=0.42), m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    tones = {"female": [(122, 101, 74), (152, 129, 97), (140, 119, 90)], "male": [(84, 80, 84), (94, 90, 94), (84, 80, 85)],
             "young": [(150, 176, 98), (186, 192, 108), (218, 178, 88)]}[form]
    colour = paintkit.ramp(m.along, [0.0, 0.45, 1.0], tones)
    colour = paintkit.mix(colour, BLOTCH[form][3], 0.35 * paintkit.step(0.30, 0.12, m.along))
    colour = paintkit.mix(colour, RIM[form], {"female": 0.40, "male": 0.70, "young": 0.35}[form] * paintkit.step(0.91, 0.99, m.along))
    return rays_of(m, colour, RAY[form], THIN, 0.45, branch=0.5), m.inside & (m.along <= 1 - 0.035 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m):
    colour = membrane(form, m, m.cell + m.across, 15, {"female": 0.55, "male": 0.25, "young": 0.55}[form])
    front = paintkit.step(0.10, 0.03, m.position)
    colour = paintkit.mix(colour, RIM[form], {"female": 0.40, "male": 0.88, "young": 0.35}[form] * np.maximum(front, paintkit.step(0.86, 0.94, m.along)))
    return rays_of(m, colour, RAY[form], THIN, 0.45, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": (("mouth", (128, 84, 76)), ("gills", (84, 58, 48)), ("crease", (116, 96, 72))),
         "male": (("mouth", (122, 88, 86)), ("gills", (62, 48, 50)), ("crease", (78, 74, 78))),
         "young": (("mouth", (150, 108, 92)), ("gills", (92, 86, 56)), ("crease", (112, 142, 84)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(form, mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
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
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.9, 50), ("tail", 1.6, 100), ("caudal_fin", 2.8, 150)])
    paddle(idle, 3, 46, 22, 18, lift=-2, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the broad pectoral fins still row, two strokes in a second, each lifting the heavy fish a hair, and
    # a wave of the same beat runs through the thick hind body.
    swim = animkit.Clip(1.05, 40)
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
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 7.5 * UNIT - (GROUND + MIDDLE * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.45 * max(0.0, -curl(phase)) + 0.15 * max(0.0, curl(phase)), 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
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
