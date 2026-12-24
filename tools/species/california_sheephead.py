"""California sheephead (Bodianus pulcher, long Semicossyphus pulcher): model, three textures and animations.

    python tools/species/california_sheephead.py            writes the six asset files
    python tools/species/california_sheephead.py --layout   writes textures that show the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the lips to the corners
of the tail fin. Everything below is given in hundredths of that length, as measured from the photographs: `d`
behind the tip of the snout, `y` above the lowest point of the belly, `x` from the middle. Only the finished
model is brought to size, by `place`. The outline follows two males seen exactly from the side, one with spread
fins, and a living female; the head with its mouth shut is taken from living fish. Fin counts are the species'
usual ones (D XII,10; A III,12).

One model carries three textures: grown fish all begin as rosy brown females, and turn into males with a black head, a red
middle and a black hind body. Both have the white chin. The forehead of old males bulges; this one is steep
enough for either sex. The young, up to about 20 cm, are orange-red with a white stripe along the flank and velvet
black spots on the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "california_sheephead"
TEXTURES = {"female": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
UNIT = 0.072        # units in one hundredth of the length
GROUND = 0.46       # height of the belly in units: the anal and pelvic fins reach down to about 0
DENSITY = 4.75      # texels per hundredth: a texel is about one millimetre of fish
EYE_DENSITY = 6.8
AXIS = 14.0         # height of the middle of the tail stalk


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 11.4, 7.8, 2.9),
    (2.0, 14.8, 5.4, 4.3),
    (5.2, 19.8, 3.9, 5.5),
    (8.0, 23.4, 3.2, 6.1),
    (9.5, 24.6, 2.9, 6.3),
    (11.5, 26.1, 2.6, 6.7),
    (14.0, 27.3, 2.3, 7.0),
    (16.5, 28.1, 2.0, 7.2),
    (21.0, 28.9, 1.3, 7.5),
    (25.0, 29.8, 0.7, 7.7),
    (30.0, 30.4, 0.2, 7.8),
    (36.0, 30.7, 0.0, 7.7),
    (44.0, 30.6, 0.0, 7.4),
    (51.0, 30.1, 0.4, 6.8),
    (57.0, 28.9, 1.4, 6.1),
    (62.0, 27.3, 2.8, 5.3),
    (67.0, 25.1, 4.7, 4.5),
    (72.0, 22.6, 6.6, 3.7),
    (76.0, 20.8, 7.6, 3.1),
    (80.0, 20.0, 8.0, 2.6),
    (85.0, 20.1, 7.9, 2.0),
    (88.0, 20.3, 7.7, 1.5),
])
MOUTH_CORNER = 9.5
JOINTS = (51.0, 72.0, 85.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. A thick oval with a broad back and a full belly; seven facets
# a side, each looking a clearly different way.
BODY_SHAPE = [(0.43, 0.040), (0.78, 0.155), (0.97, 0.325), (1.00, 0.52), (0.89, 0.740), (0.55, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.12, 0.64, 0.74, 0.66, 0.36, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, slanting down a little."""
    return 9.0 - d * 1.3 / MOUTH_CORNER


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


GILL_SWEEP = [23.5, 24.0, 25.6, 28.2, 29.0, 27.6, 23.4, 19.0]  # the rear edge of the gill cover


def rings():
    corner = section([10.6, 10.5, 10.2, *[MOUTH_CORNER] * 5], [(0.42, 0.035), (0.77, 0.150), (0.96, 0.350), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.43, 0.040), (0.77, 0.150), (0.965, 0.300), (1.0, 0.51), (0.89, 0.740), (0.55, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.05
    fan[:, 2] += (1.6, 2.2, 2.8, 3.0, 3.0, 2.8, 2.2, 1.6)
    return [
        snout(0.0, 1.5, [(0.50, 0.92), (0.86, 0.66), (1.0, 0.32)]),
        snout(2.0, 1.2, [(0.44, 0.92), (0.78, 0.70), (0.98, 0.36)]),
        snout(5.2, 0.6, [(0.42, 0.94), (0.76, 0.76), (0.97, 0.45)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([14.8, 14.9, 15.4, 16.5, 16.5, 16.2, 15.2, 14.0], [(0.42, 0.034), (0.77, 0.130), (0.965, 0.245), (1.0, 0.49), (0.90, 0.735), (0.54, 0.935)]),
        section([20.2, 20.3, 20.8, 22.0, 22.2, 21.0, 18.6, 16.2], [(0.42, 0.036), (0.77, 0.138), (0.965, 0.270), (1.0, 0.50), (0.90, 0.735), (0.55, 0.935)]),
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
EYE = dict(d=12.9, y=18.0, radius=1.95)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (428, 2), "pectoral": (418, 134), "pelvic": (340, 2), "jaw": (0, 134), "eye": (2, 202),
          "mouth": (47, 202), "gills": (47, 212), "crease": (47, 222), "dorsal_1": (55, 185), "dorsal_2": (284, 179), "anal": (186, 183)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 28.0, 75.0, 56.5, 73.0
DORSAL_RAYS = 23                # XII,10 and the double last ray
SPINES = 12
DORSAL_SPLIT = 9                # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a low row of spines, then a lobe drawn out to a point above the end of the fin
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 9, 11, 14, 17, 19, 20, 21, 22], [3.9, 5.2, 5.9, 6.2, 6.0, 6.2, 7.4, 9.6, 13.0, 10.8, 7.0, 4.2])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 11, 14, 17, 19, 20, 22], [16, 29, 46, 53, 49, 42, 40, 45])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.2, ANAL_START + 2.5], np.linspace(ANAL_START + 3.8, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 6, 9, 10, 11, 12, 13], [2.6, 4.6, 6.2, 7.5, 9.4, 12.5, 11.4, 9.2, 7.0, 5.0])
    angles = np.interp(np.arange(14), [0, 3, 6, 9, 13], [40, 43, 39, 33, 29])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: nearly straight behind, its corners a little drawn out.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [97.7, 97.8, 98.3, 99.0, 100.0])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [0, 5.0, 8.8, 11.2, 12.9])
    caudal = [((86.6, AXIS + 5.6 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad
    # wing: a long leading edge, from which the hind edge slants back to the base.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [8.4, 10.0, 12.2, 14.8, 16.6, 17.0, 16.4])
        angle = np.radians(-8 + 25 * t)
        base = np.array([0.3 * t, 1.9 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(15.4, 2.6), (14.6, 0.6), (12.8, -1.3), (10.8, -2.8), (8.8, -3.9), (6.8, -4.5)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.4, -1.4, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 3, 6, 9], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 3, 7, 11, 12, 14], pad=0.45, embed=1.1),
        "anal": Fin(anal, [0, 3, 6, 9, 11, 13], pad=0.45, embed=1.1),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.45, embed=2.0),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 12], pad=0.45, embed=1.4),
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
PECTORAL_ORIGIN = np.array([6.9, 9.6, 31.0])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.10, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.9, 0.75, 33.5])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.34, 0.92], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 29.6, 40.0)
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
    model.bone("root", None, (0, 15.0, 50))
    body = model.bone("body", "root", (0, 15.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 7.4, 10.4))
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
            wall = mesh.add(points, patch("mouth"), inside=(0, 12.0, 3.0), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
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
    lower = Loft([jaw_ring(0.25, 2.8, 7.2, 1.5, tongue=0.04), jaw_ring(2.1, 4.25, 4.9, 1.2), jaw_ring(5.4, 5.3, 3.7, 0.6),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 7.4, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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

    # From afar the lower jaw borrows the skin behind the mouth, which is white for a short way only: stay within it.
    behind, white = loft.flat[CORNER_RING + 1] + corner, loft.flat[CORNER_RING] + corner + (16, 0)
    for face in model.far["body"].faces:
        if max(d for _, _, d in face.points) < MOUTH_CORNER + 0.01:
            face.uvs = [next((tuple(white[j]) for j in range(WIDEST, POINTS) if np.allclose(uv, behind[j])), uv) for uv in face.uvs]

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
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 6.6, 4.6, 4.9   # texels: about 45 scales from the gill cover to the tail fin, as on the fish
PREOPERCLE = [(19.4, 20.5), (20.5, 16.5), (21.2, 12.5), (21.2, 8.6), (20.4, 5.6), (18.8, 3.4)]  # its edge, downwards
WHITE_CHIN = [(9.0, 8.4), (11.5, 7.9), (14.0, 7.0), (15.8, 5.4), (16.8, 3.6), (17.2, 1.0)]      # upper and hind border of the white
NAPE = [(31.0, 20.6), (26.5, 21.0), (24.0, 22.6), (22.6, 24.4), (21.0, 26.8), (19.0, 30.0)]     # height, and where the male's black ends there
REAR_BLACK = [(0.0, 61.6), (8.0, 61.4), (16.0, 60.4), (24.0, 59.4), (31.0, 58.0)]                # height, and where it begins again

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.90, 0.95, 1.0, 1.04, 1.02, 0.98, 0.94, 0.98, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scales(d, xs, ys):
    """The net of large scales. Each lies over the one behind it, so its free edge is an arc open to the front.
    Returns how near a texel is to that edge (0..1), a random number per scale and the middle of the scale."""
    squeeze = np.interp(d, [55.0, 78.0], [1.0, 0.80])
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
    return paintkit.step(0.62, 0.94, away), chance, centre


def black(h):
    """The males' black: charcoal, lighter where the game gives less light, so that the body keeps its form."""
    return paintkit.ramp(h, [0.0, 0.14, 0.34, 0.58, 0.80, 1.0], [(46, 42, 50), (54, 49, 57), (72, 64, 72), (82, 73, 80), (80, 72, 80), (76, 70, 78)])


def male_red(d, h):
    colour = paintkit.ramp(h, [0.0, 0.14, 0.32, 0.52, 0.70, 0.84, 1.0], [(196, 50, 40), (222, 60, 46), (255, 84, 62), (255, 104, 78), (255, 136, 106), (255, 178, 148), (255, 222, 203)])
    # redder at the breast, paler towards the black hind body
    colour = paintkit.mix(colour, (255, 112, 86), 0.50 * paintkit.step(0.55, 0.75, h) * paintkit.step(46.0, 32.0, d) * paintkit.step(1.0, 0.86, h))
    return paintkit.mix(colour, (255, 214, 184), 0.40 * paintkit.step(44.0, 58.0, d) * paintkit.step(0.40, 0.75, h))


def female_flesh(h):
    return paintkit.ramp(h, [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0], [(160, 78, 60), (182, 90, 67), (218, 114, 86), (240, 136, 104), (246, 157, 126), (250, 180, 151), (252, 200, 175)])


# The marks of the young, measured from photographs exactly from the side. They are places of the side view, (d, y), so
# that skin and fins agree on them and nothing breaks off at a joint or a fin base; all are a little bolder than in life,
# for a young one is mostly seen small.
YOUNG_STRIPE = [(8.6, 15.0, 0.5), (11.0, 14.9, 1.1), (16.0, 15.3, 1.5), (24.0, 16.4, 1.6), (36.0, 16.9, 1.6), (50.0, 16.1, 1.5), (62.0, 14.6, 1.35), (72.0, 13.4, 1.2), (79.0, 12.9, 1.0), (82.5, 12.6, 0.5)]  # middle, half the height
YOUNG_SPOTS = {"front": (33.8, 33.4, 4.3, 3.7), "rear": (61.6, 31.2, 4.7, 3.7), "tail": (84.9, 16.4, 3.7, 3.4), "anal": (66.0, -0.2, 4.9, 4.1)}    # middle, half length, half height
VELVET, CREAM = (34, 25, 34), (255, 250, 232)


def spot(name, d, y):
    """How far out a place is from the middle of a spot: 1 on its edge, which is not quite even."""
    middle_d, middle_y, length, height = YOUNG_SPOTS[name]
    return np.hypot((d - middle_d) / length, (y - middle_y) / height) + 0.16 * (paintkit.noise(d / 1.7, y / 1.7, 53) - 0.5)


def spotted(colour, d, y, *names):
    for name in names:
        colour = np.where((spot(name, d, y) < 1)[..., None], VELVET, colour)
    return colour


def young_red(h):
    """Orange-red, a little more golden below. Not as much as in life: in the little light down there gold turns to olive."""
    return paintkit.ramp(h, [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0], [(222, 58, 28), (240, 68, 32), (255, 88, 42), (255, 106, 54), (255, 128, 68), (255, 148, 84), (255, 178, 122)])


def young_marks(colour, d, y, ring):
    """The white stripe and those parts of the spots that lie on the skin."""
    middle, half = (np.interp(d, [p[0] for p in YOUNG_STRIPE], [p[i] for p in YOUNG_STRIPE]) for i in (1, 2))
    # ragged in steps of about a scale, above and below for themselves
    above = half + 0.9 * (paintkit.noise(d / 1.5, 0 * d, 57) - 0.5)
    below = half + 0.9 * (paintkit.noise(d / 1.5, 0 * d + 7, 58) - 0.5)
    stripe = (d > YOUNG_STRIPE[0][0]) & (d < YOUNG_STRIPE[-1][0]) & (y < middle + above) & (y > middle - below)
    # it runs over the edge of the gill cover, but keeps the shadow there
    shade = 1 - 0.20 * paintkit.step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (ring > GILL_RING) - 0.10 * (np.abs(ring - GILL_RING + 0.2) < 0.10)
    colour = np.where(stripe[..., None], np.array(CREAM, float) * shade[..., None], colour)
    return spotted(colour, d, y, "front", "rear", "tail", "anal")


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    rim, chance, centre = scales(d, xs, ys)
    if form == "male":
        red, dark = male_red(d, h), black(h)
        # the border runs straight down, scale by scale; at the belly the black thins out
        begin = np.interp(y, *zip(*REAR_BLACK)) + 1.2 * (chance - 0.5)
        amount = paintkit.step(begin - 0.5, begin + 0.5, 0.65 * centre + 0.35 * d)
        colour = paintkit.mix(red, dark, amount)
        colour = paintkit.mix(colour, (150, 126, 128), 0.40 * amount * paintkit.step(0.86, 1.0, h) * paintkit.step(74.0, 62.0, d))
        edge = np.where((amount > 0.5)[..., None], np.array([0.30, 0.32, 0.30]), np.array([0.11, 0.27, 0.27]))
        spread = np.where(amount > 0.5, 0.10, 0.06)
    elif form == "young":
        # small scales that hardly show, or they would drown the marks
        colour, edge, spread = young_red(h), np.array([0.07, 0.15, 0.15]), 0.05
        colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.75 * paintkit.step(66.0, 84.0, d) * paintkit.step(0.45, 0.75, h))   # the gold ends before the tail fin
    else:
        colour = female_flesh(h)
        colour = paintkit.mix(colour, (206, 104, 66), 0.40 * paintkit.step(60.0, 84.0, d))    # browner towards the tail
        edge, spread = np.array([0.20, 0.28, 0.28]), 0.07
    colour = colour * (1.03 - edge * (rim * paintkit.step(1.0, 0.84, t))[..., None])
    colour *= (1 + spread * (chance - 0.5) * paintkit.step(1.0, 0.80, t))[..., None]
    colour *= (1 + 0.05 * (paintkit.noise(d / 5, t * 8, 1) - 0.5))[..., None]
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [27.0, 36.0, 55.0, 66.0, 74.0, 85.0], [24.0, 25.2, 23.6, 19.6, 15.2, 14.2])
    colour *= (1 - 0.12 * (np.abs(y - lateral) < 0.13) * (xs % 7 < 4) * (d > 27) * (d < 85))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.13 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin: a flush of red in a soft hollow
    root = np.hypot((d - 31.0) / 1.0, (y - 9.6) / 1.35)
    colour = paintkit.mix(colour, {"male": (236, 58, 48), "female": (214, 104, 82), "young": (232, 66, 30)}[form], 0.60 * paintkit.step(3.4, 1.4, root))
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.90 * paintkit.step(0.0, 0.6, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.05 * paintkit.step(0.0, 0.3, into)) * (1 - 0.18 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.6 * paintkit.cell_random(np.floor(y * 1.6), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 6.4))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys, colour), colour)
    return young_marks(colour, d, y, ring) if form == "young" else colour


def paint_head(form, y, d, k, ring, t, h, xs, ys, trunk):
    """A smooth head without scales in front; on the nape the scales of the trunk begin."""
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = paintkit.noise(d / 1.6, y / 1.6, 41) - 0.5
    if form == "male":
        head = black(h)
        head = paintkit.mix(head, (88, 66, 84), 0.35 * paintkit.step(9.0, 1.0, d))              # the lips and snout have a breath of purple
        head = paintkit.mix(head, (92, 84, 92), 0.45 * paintkit.step(3.2, 0.0, np.abs(d - 8.5 - (y - 20) * 0.55)) * (y > 15) * paintkit.step(0.02, 0.16, h))  # light on the bulging brow
    elif form == "young":
        head = paintkit.mix(young_red(h), (240, 70, 40), 0.35 * paintkit.step(9.0, 1.0, d))
    else:
        head = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], [(164, 72, 58), (182, 84, 66), (222, 108, 86), (236, 122, 98), (238, 138, 114), (240, 168, 146)])
        head = paintkit.mix(head, (196, 92, 80), 0.35 * paintkit.step(9.0, 1.0, d))
        head *= (1 - 0.055 * (paintkit.noise(d / 0.55, y / 0.55, 47) > 0.72) * paintkit.step(1.0, 4.0, d))[..., None]   # fine freckles
    head *= (1 + 0.025 * fleck)[..., None]
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 20.8) & (y > 3.0)
    head *= (1 + 0.09 * np.clip(1 - np.hypot(d - 15.5, (y - 11.5) * 1.1) / 5.0, 0, 1) - 0.12 * lateral * ahead * paintkit.step(1.3, 0.15, edge))[..., None]
    head *= (1 - 0.24 * lateral * (edge < 0.16))[..., None]
    pale = {"male": (132, 116, 126), "female": (255, 178, 154), "young": (255, 164, 96)}[form]
    head = paintkit.mix(head, pale, 0.32 * lateral * ~ahead * (edge > 0.16) * (edge < 0.50))
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 24.8, (y - 13.0) * 0.55) / 3.6, 0, 1))[..., None]   # the gill cover is a low cushion
    head *= (1 - 0.14 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.8) * (k < 6.4))[..., None]
    head = paintkit.mix(head, pale, 0.42 * (ring > GILL_RING - 0.09) * (k > 2.0) * (k < 6.0))

    # The nape is scaled like the trunk; on males it is red behind the black
    behind = np.interp(y, *zip(*NAPE[::-1]))
    if form == "male":
        head = paintkit.mix(head, trunk, paintkit.step(behind - 0.35, behind + 0.35, d + 1.6 * wander) * paintkit.step(20.4, 21.4, y + 0.8 * wander))
    else:
        head = paintkit.mix(head, trunk, paintkit.step(behind - 3.0, behind + 1.0, d + 2.0 * wander) * paintkit.step(20.4, 22.0, y))

    # The white chin runs on from the lower jaw over the throat, with a sharp, uneven border.
    border = np.interp(d, *zip(*WHITE_CHIN)) + 1.3 * wander
    border = np.where(d < MOUTH_CORNER + 0.5, lip - 0.3, border)
    white = (d > 6.0) * (d < 18.4 + 1.2 * wander) * paintkit.step(border + 0.22, border - 0.22, y)
    head = paintkit.mix(head, WHITE_TONE[form] * np.interp(h, [0.75, 1.0], [1.0, 0.95])[..., None], white)

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.45, 1.0, socket))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.0, 6.0, 9.0, 10.2], [2.8, 2.5, 1.8, 1.2, 0.3])
    upper_lip = (d < 10.2) & (y > lip) & (y < roll)
    head = paintkit.mix(head, {"male": (112, 90, 106), "female": (232, 142, 124), "young": (255, 128, 84)}[form], 0.62 * upper_lip * paintkit.step(0.0, 0.9, y - lip))
    head *= (1 - 0.30 * (d < 10.2) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    head = paintkit.mix(head, (52, 26, 32), 0.85 * (d < MOUTH_CORNER + 0.7) * (y > lip - 0.3) * (y < lip + 0.16))
    # the strong front teeth show between the lips
    head = paintkit.mix(head, (255, 248, 232), 0.92 * (((d > 1.2) & (d < 1.7) & (y < lip + 0.55)) | ((d > 2.4) & (d < 2.85) & (y < lip + 0.38)) | ((d > 3.5) & (d < 3.9) & (y < lip + 0.25))) * (y > lip - 0.3))
    for spot_d, spot_y in ((9.2, 18.0), (10.1, 18.7)):
        head = paintkit.mix(head, (24, 18, 24) if form == "male" else (92, 40, 36), 0.65 * (np.hypot(d - spot_d, y - spot_y) < 0.19))
    return head


WHITE_TONE = {"male": np.array((248, 246, 250), float), "female": np.array((250, 240, 236), float),
              "young": np.array((255, 228, 192), float)}      # the chin is only a little paler


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = paintkit.ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(255, 250, 250), (255, 252, 254), (240, 238, 244), (238, 236, 242), (232, 230, 238)]) / 250 * WHITE_TONE[form]
    colour *= (1 - 0.08 * (np.abs(k - 1.50) < 0.10) * paintkit.step(9.0, 6.0, d))[..., None]     # the lower lip ends in a fold
    colour = paintkit.mix(colour, (226, 168, 162), 0.28 * (k < 1.42) * paintkit.step(5.0, 1.0, d))        # and is a little rosy in front
    return paintkit.mix(colour, (120, 74, 78), 0.55 * (k < 1.09))


def paint_eye(form, attrs):
    """A dark red iris, a thin bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    tones = [(206, 54, 56), (178, 36, 42), (126, 26, 36)] if form == "male" else [(206, 86, 62), (176, 60, 48), (120, 38, 38)]
    if form == "young":
        tones = [(255, 146, 72), (255, 104, 44), (244, 78, 36)]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], tones)
    colour = paintkit.mix(colour, {"male": (255, 176, 150), "female": (246, 190, 96), "young": (255, 214, 120)}[form], 0.90 * (radius < 0.60))
    colour = np.where((radius < 0.46)[..., None], (12, 12, 20), colour)
    colour = np.where((radius > 0.88)[..., None], {"male": (44, 32, 40), "female": (112, 48, 46), "young": (188, 48, 28)}[form], colour)
    colour = np.where((np.maximum(np.abs(a + 0.36), np.abs(b - 0.40)) < 0.155)[..., None], (244, 248, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"male": (66, 58, 66), "female": (198, 98, 66), "young": (255, 106, 60)}
THIN = 0.112    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, first, d, y):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    if form == "male":
        reds = paintkit.ramp(along, [0.0, 0.35, 0.62, 0.85, 1.0], [(214, 66, 54), (226, 92, 78), (176, 84, 80), (84, 58, 66), (58, 48, 58)])
        dark = paintkit.ramp(along, [0.0, 0.5, 1.0], [(62, 54, 62), (70, 61, 69), (58, 51, 60)])
        # black in front and behind, reddish between the middle spines
        amount = np.maximum(paintkit.step(2.4, 1.2, number), paintkit.step(9.6, 11.6, number + 0.8 * (along - 0.5)))
        colour = paintkit.mix(reds, dark, amount)
        # the hind rim is clear and looks pale
        colour = paintkit.mix(colour, (170, 160, 172), 0.60 * paintkit.step(0.80, 1.0, along) * paintkit.step(17.6, 19.4, number))
        ray = paintkit.mix(np.broadcast_to(np.array((138, 46, 44), float), colour.shape), (34, 29, 36), amount)
        strength = 0.55
    else:
        colour = paintkit.ramp(along, [0.0, 0.40, 0.80, 1.0], [(186, 90, 66), (208, 112, 82), (196, 104, 78), (138, 72, 60)])
        colour = paintkit.mix(colour, (226, 134, 94), 0.45 * paintkit.step(13, 17, number) * paintkit.step(0.95, 0.6, along))
        ray, strength = np.array((140, 62, 50), float), 0.50
    colour = colour * (1 + 0.08 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.14 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, strength * (m.ray < THIN))
    if form == "young":
        # clear orange between two black spots, bluish behind the second; the tips are white
        colour = paintkit.ramp(along, [0.0, 0.5, 1.0], [(248, 84, 36), (255, 128, 66), (255, 158, 104)])
        colour = paintkit.mix(colour, (176, 132, 146), 0.75 * paintkit.step(15.5, 18.5, number + along))
        colour = paintkit.mix(colour, (214, 74, 44), 0.45 * (m.ray < THIN))
        near = np.minimum(spot("front", d, y), spot("rear", d, y))
        white = (along > 0.86) & (number < 18) | (near < 1.22) & (along > 0.55)
        colour = np.where(white[..., None], CREAM, colour)
        colour = spotted(colour, d, y, "front", "rear")
    notch = np.interp(number, [0, 2, 9, 11, 12.5], [0.34, 0.34, 0.30, 0.20, 0.03])  # the membrane dips deeply behind each spine
    dip = np.where(m.across < 0.62, m.across / 0.62, (1 - m.across) / 0.38)
    return colour, m.inside & (along <= 1 - notch * dip)


def paint_anal(form, m, d, y):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.70, 1.0], [(112, 100, 108), (92, 84, 92), (70, 62, 72), (58, 52, 62)])
        colour = paintkit.mix(colour, (206, 178, 172), 0.60 * paintkit.step(0.28, 0.0, m.position) * paintkit.step(0.8, 0.2, m.along))    # pale in front, where it leaves the belly
        colour = paintkit.mix(colour, (178, 170, 182), 0.55 * paintkit.step(0.78, 0.95, m.position) * paintkit.step(0.3, 0.8, m.along))
        ray = (42, 37, 45)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.85, 1.0], [(236, 156, 124), (232, 142, 102), (206, 112, 82), (150, 80, 66)])
        ray = (164, 82, 62)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.10 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.45, branch=0.6, first_spines=3)
    if form == "young":     # one great black spot with a white border all round
        colour = paintkit.ramp(m.along, [0.0, 0.40, 1.0], [(255, 138, 62), (255, 164, 104), (214, 150, 150)])
        colour = paintkit.mix(colour, (232, 104, 66), 0.35 * (m.ray < THIN))
        colour = np.where(((spot("anal", d, y) < 1.30) | (m.along > 0.86) | (m.position < 0.10))[..., None], CREAM, colour)
        colour = spotted(colour, d, y, "anal")
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 3, 0.16, 0.04) * np.sin(np.pi * m.across))


def paint_caudal(form, m, d, y):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.86], [CAUDAL_BASE[form], (68, 59, 68), (60, 53, 62)])
        # a clear hind rim: pale, frayed along the rays
        reach = 0.88 + 0.05 * paintkit.cell_random(m.cell * 2 + (m.across > 0.5), 0, 61) - 0.05 * (m.ray > 2 * THIN)
        rim = paintkit.step(reach - 0.02, reach + 0.04, m.along) * paintkit.step(0.98, 0.84, outer)
        colour = paintkit.mix(colour, (186, 178, 192), 0.80 * rim)
        ray = (38, 33, 42)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.75, 1.0], [CAUDAL_BASE[form], (206, 108, 72), (160, 78, 60), (104, 52, 50)])
        colour = colour * (1 - 0.16 * paintkit.step(0.80, 1.0, outer))[..., None]
        ray = (124, 56, 46)
    colour = colour * (1 + 0.07 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    if form == "young":     # clear: red at the root, bluish grey towards the hind edge
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.70, 1.0], [CAUDAL_BASE[form], (250, 116, 84), (220, 138, 138), (176, 150, 176)])
        colour = spotted(rays_of(m, colour, (206, 78, 66), THIN, 0.45, branch=0.42), d, y, "tail")
        return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))
    return rays_of(m, colour, ray, THIN, 0.45, branch=0.42), m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))


def paint_pectoral(form, m, *_):
    if form == "young":     # clear reddish, and its clear outer part is left out, or it would cover the white stripe
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.55, 0.75], [(240, 76, 36), (255, 122, 62), (255, 158, 98), (255, 178, 126)])
        return rays_of(m, colour, (226, 88, 48), THIN, 0.40, branch=0.4), m.inside & (m.along <= 0.72 - 0.045 * (1 - np.abs(2 * m.across - 1)))
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.45, 0.75, 1.0], [(226, 46, 40), (244, 78, 64), (246, 122, 104), (226, 140, 128), (192, 134, 132)])
        dark = np.maximum(paintkit.step(0.26, 0.04, m.position) * paintkit.step(0.10, 0.45, m.along), 0.85 * paintkit.step(0.80, 1.0, m.along) * paintkit.step(0.95, 0.55, m.position))
        colour = paintkit.mix(colour, (66, 44, 54), 0.80 * dark)
        ray = (142, 40, 42)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(214, 100, 76), (230, 126, 98), (238, 156, 128), (226, 158, 136)])
        colour = paintkit.mix(colour, (140, 72, 62), 0.60 * paintkit.step(0.16, 0.02, m.position) * paintkit.step(0.10, 0.45, m.along))
        ray = (166, 78, 62)
    return rays_of(m, colour, ray, THIN, 0.50, branch=0.5), m.inside & (m.along <= 1 - 0.045 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m, *_):
    if form == "young":     # black with a white edge
        colour = paintkit.mix(np.broadcast_to(np.array(VELVET, float), (*m.along.shape, 3)), (70, 58, 72), 0.6 * (m.ray < THIN))
        colour = np.where((m.along < 0.12)[..., None], (255, 160, 84), colour)
        white = (m.along > 0.76) | (m.position < 0.10) | (m.position > 0.92)
        return np.where(white[..., None], CREAM, colour), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.4, 1.0], [(255, 214, 196), (236, 214, 208), (206, 198, 206)])
        colour = paintkit.mix(colour, (64, 54, 64), 0.85 * np.maximum(paintkit.step(0.30, 0.08, m.position) * paintkit.step(0.05, 0.35, m.along), 0.7 * paintkit.step(0.82, 1.0, m.along)))
        ray = (124, 108, 116)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.4, 1.0], [(246, 186, 160), (246, 190, 156), (232, 174, 142)])
        colour = paintkit.mix(colour, (176, 96, 76), 0.55 * paintkit.step(0.16, 0.02, m.position))
        ray = (190, 114, 92)
    return rays_of(m, colour, ray, THIN, 0.45, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m, *place: paint_dorsal(form, m, 0, *place), "dorsal_2": lambda form, m, *place: paint_dorsal(form, m, DORSAL_SPLIT - 1, *place),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (120, 62, 68)), ("gills", (150, 48, 44)), ("crease", (190, 116, 100))),
         "female": (("mouth", (132, 66, 66)), ("gills", (120, 56, 48)), ("crease", (176, 104, 86))),
         "young": (("mouth", (190, 92, 78)), ("gills", (176, 52, 26)), ("crease", (240, 132, 60)))}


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
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), attrs[..., 0], attrs[..., 1])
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
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.2, 100), ("caudal_fin", 3.6, 150)])
    paddle(idle, 3, 46, 22, 18, lift=-2, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the heavy fish rows with its broad pectoral fins, three strokes in two seconds, each lifting it a
    # hair, while a faint wave of the same beat runs through the hind body.
    swim = animkit.Clip(1.36, 44)
    animkit.yaw_wave(swim, [("body", -0.6, 0), ("rear", 2.2, 60), ("tail", 3.8, 115), ("caudal_fin", 5.4, 175)], cycles=2)
    paddle(swim, 2, 58, 38, 24, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.030 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.50, 0.80)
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
    lying = 7.8 * UNIT - (GROUND + 15.0 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.45 * max(0.0, -curl(phase)) + 0.15 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.06, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.55, 0.8)
    clips["flop"] = flop
    # Held open to crack an urchin or a crab.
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
