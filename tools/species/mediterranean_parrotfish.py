"""Mediterranean parrotfish (Sparisoma cretense): model, two textures and animations.

    python tools/species/mediterranean_parrotfish.py            writes the four asset files
    python tools/species/mediterranean_parrotfish.py --layout   writes textures that show the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the tip of the beak to
the tips of the tail fin. Lengths below are `d`, units behind the tip of the beak; heights are `y` above the
entity's origin, with the belly at 0.2. The outline was measured on living fish photographed from the side, a
female and two males: 30 % of the length deep, deepest a third of the way back, with a pointed head, a straight
forehead and a tail fin cut off nearly straight. D IX,10, A III,9, scales large, about 24 in a row.

One model carries two textures. Unlike in other parrotfishes the female is the colourful sex: red, with a grey
saddle and yellow marks. The male is brownish grey with a black blotch above the pectoral fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "mediterranean_parrotfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 86        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 130
LENGTH = 5.12
AXIS = 0.957        # height of the middle of the tail stalk
MOUTH = 0.97        # height of the mouth


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The first 0.04 are the bare beak.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.040, 0.918, 0.084),
    (0.10, 1.135, 0.800, 0.148),
    (0.205, 1.218, 0.728, 0.194),
    (0.31, 1.305, 0.660, 0.232),
    (0.41, 1.375, 0.600, 0.264),
    (0.51, 1.440, 0.545, 0.292),
    (0.67, 1.528, 0.470, 0.326),
    (0.82, 1.602, 0.405, 0.352),
    (1.02, 1.680, 0.322, 0.376),
    (1.28, 1.738, 0.240, 0.394),
    (1.54, 1.758, 0.203, 0.400),
    (1.84, 1.750, 0.200, 0.396),
    (2.15, 1.718, 0.228, 0.378),
    (2.56, 1.641, 0.312, 0.338),
    (2.97, 1.545, 0.425, 0.286),
    (3.33, 1.440, 0.535, 0.232),
    (3.69, 1.322, 0.628, 0.178),
    (3.94, 1.250, 0.668, 0.143),
    (4.12, 1.228, 0.684, 0.119),
    (4.32, 1.226, 0.686, 0.096),
])
MOUTH_CORNER = 0.205
JOINTS = (2.55, 3.50, 4.12)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A thick, rounded barrel; seven facets
# a side, each looking a clearly different way.
BODY_SHAPE = [(0.40, 0.040), (0.76, 0.155), (0.96, 0.315), (1.00, 0.505), (0.88, 0.735), (0.52, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.036, 0.046, 0.042, 0.022, 0.0)  # how far the gill cover stands out from the shoulder
BEAK = 0.034    # length of the bare teeth in front of the lips


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a very small mouth at the tip of the snout, slanting down a little."""
    return 0.984 - d * (0.984 - 0.952) / MOUTH_CORNER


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


GILL_SWEEP = [1.04, 1.05, 1.12, 1.21, 1.23, 1.14, 0.95, 0.79]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.030), (0.76, 0.120), (0.95, 0.270), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.41, 0.036), (0.75, 0.140), (0.95, 0.275), (1.0, 0.49), (0.89, 0.725), (0.54, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, 0.020, 0)], axis=1)  # the trunk begins under the edge of the cover
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.06
    fan[:, 2] += (0.10, 0.14, 0.18, 0.20, 0.20, 0.18, 0.14, 0.10)
    return [
        # the beak: two plates of fused teeth that stand out of the lips
        snout(0.0, 0.088, 1.040, 0.045),
        snout(BEAK, 0.114, 1.080, 0.045),
        snout(0.105, 0.156, 1.140, 0.045),
        corner,
        # the eye sits high on the head, on the flat between these two rings
        section([0.38, 0.38, 0.38, 0.38, 0.38, 0.38, 0.37, 0.36], [(0.38, 0.020), (0.68, 0.058), (0.89, 0.125), (1.0, 0.500), (0.88, 0.735), (0.52, 0.935)]),
        section([0.82, 0.82, 0.83, 0.85, 0.86, 0.82, 0.70, 0.60], [(0.40, 0.024), (0.74, 0.085), (0.94, 0.180), (1.0, 0.48), (0.89, 0.725), (0.54, 0.935)]),
        gill,
        shoulder,
        section([1.52, 1.52, 1.54, 1.57, 1.57, 1.52, 1.42, 1.35], BODY_SHAPE),
        section(2.02, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.88, BODY_SHAPE),
        section(3.20, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.80, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
# For each covered joint: the length of its collar, and how much narrower and lower the part behind begins.
COLLARS = {FIRST_REAR: (0.17, (0.975, 0.985)), FIRST_TAIL: (0.09, (0.95, 0.97))}
EYE_QUAD = 4    # the segment that carries the eye
EYE = dict(d=0.585, y=1.232, radius=0.106)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (378, 2), "eye": (478, 114), "mouth": (494, 2), "jaw": (480, 150),
          "pectoral": (378, 98), "pelvic": (378, 168), "dorsal_1": (2, 200), "dorsal_2": (150, 180), "anal": (316, 202)}
PATCH = 6  # side of the plain patches for the inside of the mouth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.28, 3.86, 2.66, 3.82
DORSAL_RAYS = 20                # IX,10 and the double last ray
DORSAL_SPLIT = 8                # the last spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 8, 13, 17, 19], [0.210, 0.275, 0.305, 0.325, 0.345, 0.375, 0.355, 0.290])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 2, 8, 19], [34, 40, 48, 62])
    return lean(bases, lengths, angles)


# The tail fin's outline, its upper half: (d, height above the axis). First the outer edge from the base to the
# rounded corner, then the hind edge from there to the middle, hollowed by no more than a hair.
CAUDAL_OUTER = [(4.06, 0.268), (4.25, 0.284), (4.50, 0.338), (4.80, 0.428), (5.02, 0.500), (5.08, 0.508)]
CAUDAL_HIND = [(5.08, 0.508), (5.115, 0.470), (5.12, 0.420), (5.09, 0.270), (5.065, 0.130), (5.06, 0.0)]


def caudal_rays():
    """Rays of the painted fin: they fan out from the base and end on the hind edge."""
    hind = np.array(CAUDAL_HIND[::-1])
    share = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(hind, axis=0).T))])
    rays = []
    for t in np.linspace(-1, 1, 15):
        at = share[-1] * abs(t)
        rays.append(((4.12, AXIS + 0.255 * t), (np.interp(at, share, hind[:, 0]), AXIS + np.sign(t) * np.interp(at, share, hind[:, 1]))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.08, ANAL_START + 0.16], np.linspace(ANAL_START + 0.25, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 9, 11, 12], [0.100, 0.175, 0.245, 0.300, 0.340, 0.335, 0.305, 0.250])
    anal = lean(bases, lengths, np.linspace(42, 62, 13), down=True)

    # Tail fin: a plain sheet, the outline is cut out of it.
    caudal = [((4.20, AXIS + 0.290 * t), (LENGTH, AXIS + 0.500 * t)) for t in (-1, 0, 1)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad
    # wing: a long, straight leading edge, from which the hind edge slants back to the base.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [0.38, 0.48, 0.61, 0.76, 0.87, 0.91, 0.87])
        angle = np.radians(-14 + 27 * t)
        base = np.array([0.02 * t, 0.105 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.61, 0.140), (0.655, 0.085), (0.630, 0.010), (0.555, -0.060), (0.45, -0.110), (0.345, -0.138)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.062, -0.062, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 8], pad=0.026, embed=0.08),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 4, 8, 12], pad=0.026, embed=0.08),
        "anal": Fin(anal, [0, 3, 7, 12], pad=0.026, embed=0.08),
        "caudal": Fin(caudal, [0, 1, 2], pad=0.020, embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.026, embed=0.11),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.026, embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.350, 0.755, z(1.27)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.50, 0.10, 0.86], [-0.10, 1, -0.10])
PELVIC_ORIGIN = np.array([0.110, 0.258, z(1.36)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.24, -0.34, 0.90], [0.42, 0.90, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, float(top(JOINTS[0])), z(1.95))  # the lowest point of its base, which must not lift off the back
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
    model.bone("root", None, (0, 1.00, 0))
    body = model.bone("body", "root", (0, 1.00, z(1.85)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.925, z(0.25)))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The trunk's hidden front edge must not claim the texels of the gill cover above it.
    loft.flat[GILL_RING + 1][:, 0] = loft.flat[GILL_RING][:, 0]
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
            wall = mesh.add(points, patch("mouth", 4), inside=(0, 1.08, z(0.12)), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING:    # the hidden step under the edge of the gill cover shows the scales just behind it
            behind = [loft.flat[GILL_RING + 1][j] + corner + (shift, 0) for j, shift in ((k, 1.5), (k, 2.5), (k + 1, 2.5), (k + 1, 1.5))]
            mesh.add(points, behind, outward=(0, 0, 1), island="skin", mirrored=True)
        else:
            inside = axis(i, points)
            if i in COLLARS:    # the hind part begins a little inside the collar that covers the joint
                points = [(p - inside) * (*COLLARS[i][1], 1) + inside if ring == i else p for p, (*_, ring, _) in zip(points, attrs)]
            skin(mesh, points, flat, attrs, side, inside)

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A collar over the joints of the trunk: the skin of the part in front runs on over the part behind, with the same
    # scales, so that a bend opens no gap and shows no seam.
    for index, mesh in ((FIRST_REAR, body), (FIRST_TAIL, rear)):
        reach = COLLARS[index][0] / (loft.rings[index + 1][0, 2] - loft.rings[index][0, 2])
        for _, k, side, points, flat, attrs in loft.quads(segments=[index]):
            over = lambda v: [v[0], v[0] + reach * (v[1] - v[0]), v[3] + reach * (v[2] - v[3]), v[3]]
            skin(mesh, over(points), over(flat), attrs, side, axis(index, points), borrowed=True)

    # A sleeve inside the joints that open widest, moving with the hind part, fills what a collar leaves open.
    for index, mesh, depth, narrow in ((FIRST_REAR, rear, 0.10, 0.93), (FIRST_CAUDAL, caudal, 0.05, 0.85)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        edge = (ring - centre) * (*COLLARS[index][1], 1) + centre if index in COLLARS else ring
        sleeve = Loft([(ring - centre) * (narrow, 0.96, 1) + centre - (0, 0, depth), edge], DENSITY, anchor=WIDEST)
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
    lower = Loft([jaw_ring(0.016, 0.079, 0.912, 0.043, tongue=0.002), jaw_ring(BEAK + 0.010, 0.109, 0.868, 0.045), jaw_ring(0.105, 0.151, 0.788, 0.045),
                  jaw_ring(MOUTH_CORNER + 0.010, half_width(MOUTH_CORNER) * 1.025, bot(MOUTH_CORNER) - 0.005, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 0.92, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.022) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.028) for a in angles]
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
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.020)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly. `f` and `g` are the length behind the snout and the height
# above the mouth as shares of the total length, as they were measured on photographs.

SCALE_COLUMN, SCALE_ROW = 11.0, 14.0    # texels: about 24 scales from the gill cover to the tail fin
SCALE_POINT = 0.80                      # below 1 the tops and bottoms of the scales run out to a point
PREOPERCLE = [(0.90, 1.12), (0.93, 0.98), (0.92, 0.84), (0.87, 0.71), (0.79, 0.61), (0.68, 0.54), (0.56, 0.52)]  # its edge, down and forward

# The female's grey saddle, over height `g`: its front, its hind edge, and the front of the yellow band ahead of it.
SADDLE_G = [-0.10, -0.06, -0.04, -0.02, 0.0, 0.03, 0.06, 0.085, 0.11, 0.155]
SADDLE_FRONT = [0.245, 0.226, 0.213, 0.190, 0.166, 0.146, 0.104, 0.086, 0.084, 0.084]
SADDLE_REAR = [0.345, 0.362, 0.372, 0.380, 0.384, 0.386, 0.380, 0.368, 0.350, 0.322]
BAND_FRONT = [0.215, 0.176, 0.152, 0.142, 0.137, 0.126, 0.110, 0.098, 0.096, 0.096]
SADDLE_LOW = -0.082
YELLOW_SPOT = dict(f=0.754, g=0.036, along=0.047, across=0.037)
BLOTCH = dict(f=0.256, g=0.052, along=0.034, across=0.042)     # of the male

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.88, 0.94, 1.0, 1.04, 1.02, 1.0, 1.0, 1.0, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


class Scales:
    """The large scales: tall hexagons in rows that draw together towards the tail.

    edge   distance to the border of the scale, in texels
    chance a random number per scale
    along  place within the scale, -0.5 at its front, 0.5 at its hind end
    free   1 on its hind half, whose rim lies bare, 0 where the scale before covers it
    f, g   the middle of the scale, as shares of the length
    """

    def __init__(self, d, y, xs, ys, mask):
        squeeze = np.clip((top(d) - bot(d)) / 1.55, 0.62, 1)
        v = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE_ROW * squeeze)
        u = xs + 0.5 - 0.75 * np.cos(2 * np.pi * v)  # every hind edge bulges backwards
        tall = SCALE_ROW * SCALE_POINT
        candidates = []
        for i in range(-1, 3):
            row = np.floor(v) + i
            shift = 0.5 * (row % 2)
            for j in range(-1, 3):
                column = np.floor(u / SCALE_COLUMN) + j
                candidates.append(((column + shift) * SCALE_COLUMN, row, column))
        middles, rows, columns = (np.stack([c[i] for c in candidates]) for i in range(3))
        away = (u - middles) ** 2 + ((v - rows) * tall) ** 2
        nearest = away.argmin(axis=0)[None]
        pick = lambda values: np.take_along_axis(values, nearest, 0)[0]
        gap = np.hypot(middles - pick(middles), (rows - pick(rows)) * tall)
        with np.errstate(divide="ignore", invalid="ignore"):
            border = np.where(gap > 1e-6, (away - pick(away)) / (2 * gap), np.inf)
        self.edge = border.min(axis=0)
        self.chance = paintkit.cell_random(pick(columns), pick(rows), 5)
        self.along = (u - pick(middles)) / SCALE_COLUMN
        self.free = paintkit.step(-0.16, 0.10, self.along)
        # the place of the scale's middle is looked up there, so that all of its texels agree on it
        row = np.clip(np.round(pick(rows) * SCALE_ROW * squeeze + SKIN_CORNER[1] - AXIS * DENSITY - 0.5), 0, HEIGHT - 1).astype(int)
        column = np.clip(np.round(pick(middles) - 0.5), 0, WIDTH - 1).astype(int)
        known = mask[row, column]
        self.f = np.where(known, d[row, column], d) / LENGTH
        self.g = (np.where(known, y[row, column], y) - MOUTH) / LENGTH


def female_skin(f, g, h, net, scaly, xs, ys):
    """Bright red; a blue-grey saddle from the nape to behind the pectoral fin, a yellow band before and below it, a yellow
    patch on the tail stalk. `scaly` is 0 on the smooth head: there the borders run free, behind it they follow the scales."""
    wobble = 0.010 * (paintkit.noise(f * 60, g * 60, 4) - 0.5)
    sf, sg = f + scaly * (net.f - f) + (1 - scaly) * wobble, g + scaly * (net.g - g) + (1 - scaly) * wobble
    line = paintkit.step(1.7, 0.6, net.edge) * scaly * (0.22 + 0.78 * net.free)
    shade = paintkit.step(0.05, -0.45, net.along) * scaly

    red = paintkit.ramp(h, [0.0, 0.10, 0.30, 0.60, 0.85, 1.0], [(196, 40, 34), (222, 40, 32), (250, 48, 36), (255, 60, 46), (255, 80, 60), (255, 104, 80)])
    red = red * (0.95 + 0.09 * net.chance * scaly - 0.07 * shade)[..., None]
    red = paintkit.mix(red, (150, 20, 26), 0.62 * line * (1 - 0.55 * paintkit.step(0.62, 0.86, h)))
    # the snout and the forehead are duskier, the cheek is clear
    red = paintkit.mix(red, (176, 44, 48), 0.55 * paintkit.step(0.075, 0.02, f) * paintkit.step(-0.02, 0.03, g))

    grey = paintkit.ramp(h, [0.0, 0.12, 0.35, 0.70, 1.0], [(124, 136, 156), (152, 166, 188), (186, 200, 222), (206, 214, 234), (214, 216, 232)])
    grey = grey * (0.95 + 0.08 * net.chance * scaly - 0.06 * shade)[..., None]
    grey = paintkit.mix(grey, (112, 118, 146), 0.55 * line)

    yellow = paintkit.ramp(h, [0.0, 0.25, 0.6, 1.0], [(222, 184, 44), (250, 206, 40), (255, 200, 46), (255, 178, 54)])
    yellow = paintkit.mix(yellow, (214, 132, 24), 0.38 * line)

    front, rear, band = (np.interp(sg, SADDLE_G, edge) for edge in (SADDLE_FRONT, SADDLE_REAR, BAND_FRONT))
    colour = red
    # the band runs down from the eye over the cheek to the root of the pectoral fin, and on, fainter, under the saddle
    in_band = (sf > band) & (sf < front + 0.004) & (g < 0.075) & (g > -0.066)
    colour = np.where(in_band[..., None], yellow, colour)
    below = paintkit.step(SADDLE_LOW - 0.034, SADDLE_LOW - 0.012, sg) * (sf > 0.215) * paintkit.step(0.365, 0.325, sf)
    colour = paintkit.mix(colour, yellow, 0.85 * below * (sg < SADDLE_LOW + 0.01))
    # yellow on the forehead between the eyes, cloudy, dusky along the middle, running into the ring round the eye
    cloud = paintkit.noise(f * 70 + 2, h * 9, 17)
    brow = paintkit.step(0.050, 0.068, f + 0.016 * (cloud - 0.5)) * paintkit.step(0.106, 0.094, f + 0.012 * (cloud - 0.5))
    brow = brow * (g > np.interp(f, [0.05, 0.08, 0.10, 0.13], [0.046, 0.062, 0.066, 0.052]))
    dusky = paintkit.mix(yellow, (150, 124, 92), 0.75 * paintkit.step(0.13, 0.03, h + 0.10 * (cloud - 0.5)))
    colour = paintkit.mix(colour, dusky, 0.88 * brow)
    in_saddle = (sf > front) & (sf < rear) & (sg > SADDLE_LOW)
    colour = np.where((in_saddle & (brow < 0.5))[..., None], grey, colour)
    # the saddle fades into the red over a thin mauve seam
    colour = paintkit.mix(colour, (214, 110, 124), 0.45 * (np.abs(sf - rear) < 0.005) * (sg > SADDLE_LOW))

    sf, sg = f + 0.6 * (net.f - f), g + 0.6 * (net.g - g)
    spot = np.hypot((sf - YELLOW_SPOT["f"]) / YELLOW_SPOT["along"], (sg - YELLOW_SPOT["g"]) / YELLOW_SPOT["across"])
    bright = paintkit.mix(np.full(colour.shape, (255.0, 224, 36)), (226, 164, 24), 0.55 * line)
    colour = paintkit.mix(colour, bright, paintkit.step(1.12, 0.92, spot))
    return colour


def male_skin(f, g, h, net, scaly, xs, ys):
    """Brownish grey, a paler belly; every scale dark in its middle, with a pale rim and a thin dark line before the next one."""
    colour = paintkit.ramp(h, [0.0, 0.10, 0.30, 0.55, 0.72, 0.84, 1.0],
                           [(110, 103, 96), (136, 128, 118), (174, 164, 151), (200, 190, 177), (230, 222, 210), (250, 246, 236), (255, 252, 244)])
    fade = 1 - 0.85 * paintkit.step(0.70, 0.88, h)
    colour = colour * (0.96 + 0.07 * net.chance * scaly)[..., None]
    core = paintkit.step(1.7, 3.8, net.edge) * paintkit.step(0.42, 0.10, net.along) * scaly * fade
    colour = paintkit.mix(colour, (88, 80, 76), (0.14 + 0.24 * paintkit.step(0.20, 0.55, h)) * core * (0.7 + 0.5 * net.chance))
    colour = paintkit.mix(colour, (228, 223, 210), 0.42 * paintkit.step(2.7, 1.6, net.edge) * scaly * fade * net.free)
    colour = paintkit.mix(colour, (70, 63, 62), 0.60 * paintkit.step(1.25, 0.45, net.edge) * scaly * fade * (0.18 + 0.82 * net.free))
    # the blotch: whole black scales, barely parted
    inside = np.hypot((net.f - BLOTCH["f"]) / BLOTCH["along"], (net.g - BLOTCH["g"]) / BLOTCH["across"]) < 1.0 + 0.25 * (net.chance - 0.5)
    colour = paintkit.mix(colour, (30, 27, 32), 0.94 * inside * scaly * (1 - 0.45 * paintkit.step(0.7, 0.3, net.edge) * net.free))
    return colour


SKINS = {"female": female_skin, "male": male_skin}
CAUDAL_BASE = {"female": (232, 48, 40), "male": (164, 156, 146)}


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h, f, g = share(d, y), d / LENGTH, (y - MOUTH) / LENGTH
    net = Scales(d, y, xs, ys, mask)
    # scales cover the trunk and run on over the nape and the gill cover, but not over cheek and snout
    scaly = np.where(ring > GILL_RING, 1.0, paintkit.step(0.135, 0.165, f + 0.25 * np.clip(g - 0.04, 0, 0.1)))
    colour = SKINS[form](f, g, h, net, scaly, xs, ys)
    colour *= (1 + 0.05 * (paintkit.noise(d * 6, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.025) * (d > DORSAL_START) * (d < DORSAL_END + 0.03) - 0.12 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END + 0.03))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.10, 0.60, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.10 * paintkit.step(0.0, 0.3, into)) * (1 - 0.30 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 22), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.16 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * paintkit.step(1.6, 2.6, k) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, f, g, xs, ys, colour), colour)


def paint_head(form, y, d, k, ring, t, h, f, g, xs, ys, head):
    """Relief and marks of the head over the colours of the skin."""
    male = form == "male"
    head = head * (1 + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    if male:
        # clouded cheeks, a paler band from the corner of the mouth along the throat, a dusky chin behind it
        cloud = paintkit.noise(d * 6 + 3, y * 6, 9)
        head = paintkit.mix(head, (216, 208, 194), 0.45 * paintkit.step(0.50, 0.72, cloud) * paintkit.step(0.40, 0.62, h) * paintkit.step(0.24, 0.50, d))
        head = paintkit.mix(head, (112, 102, 96), 0.40 * paintkit.step(0.46, 0.28, cloud) * paintkit.step(0.35, 0.55, h) * paintkit.step(0.24, 0.60, d))
        head = paintkit.mix(head, (120, 112, 104), 0.35 * paintkit.step(0.10, 0.03, f) * (h < 0.6))
    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 1.14) & (t < 0.9)
    head *= (1 + 0.05 * np.clip(1 - np.hypot(d - 0.68, (y - 0.84) * 1.2) / 0.24, 0, 1) - 0.08 * lateral * ahead * paintkit.step(0.075, 0.008, edge))[..., None]
    head *= (1 - 0.13 * lateral * (edge < 0.009))[..., None]

    # The free edge of the gill cover: `behind` counts from it forwards.
    behind = np.interp(k, np.arange(POINTS), GILL_SWEEP) - d
    free = (k > 2.2) & (k < 6.4)
    if male:    # the blotch of the shoulder begins on the hind edge of the gill cover
        head = paintkit.mix(head, (30, 27, 32), 0.92 * (behind < 0.085 * np.sqrt(np.clip(1 - ((g - 0.040) / 0.052) ** 2, 0, 1)) + 0.05 * (paintkit.noise(y * 14, d * 9, 6) - 0.5)) * (np.abs(g - 0.040) < 0.052))
    head = paintkit.mix(head, (92, 34, 40) if not male else (72, 64, 64), 0.42 * free * (behind < 0.016))
    head *= (1 - 0.07 * free * paintkit.step(0.10, 0.03, behind))[..., None]

    # The socket: a ring of its own colour round the eye, and a soft shadow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    if not male:
        head = paintkit.mix(head, (255, 200, 36), 0.85 * (socket + 0.15 * (paintkit.noise(d * 18, y * 18, 13) - 0.5) < 1.27))
    head *= (1 - 0.22 * paintkit.step(1.32, 1.0, socket))[..., None]
    # Lips, the cleft that runs on a little behind them, a nostril.
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    roll = lip + np.interp(d, [0.0, 0.13, 0.19, 0.24], [0.090, 0.080, 0.045, 0.012])
    fleshy = (ring >= 0.62) & (d < 0.24) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (182, 174, 162) if male else (244, 96, 84), 0.75 * fleshy)
    head *= (1 - 0.16 * (d < 0.24) * (np.abs(y - roll - 0.006) < 0.008))[..., None]
    head = paintkit.mix(head, (50, 22, 28), 0.78 * (d > 0.10) * (d < MOUTH_CORNER + 0.03) * (np.abs(y - lip) < 0.012))
    head = paintkit.mix(head, (50, 30, 34), 0.60 * (np.hypot((d - 0.40) / 1.2, y - 1.225) < 0.013))
    # the upper plate of teeth, its root in the shadow of the lip
    return np.where((ring < 0.62)[..., None], teeth(form, ring, k > 3.75), head)


def teeth(form, root, edge):
    """The beak, whitish; `edge` is where the plates meet."""
    colour = paintkit.ramp(root, [0.0, 0.35, 0.62], [(255, 253, 244), (250, 246, 236), (206, 196, 182) if form == "male" else (232, 190, 178)])
    return colour * (1 - 0.30 * edge)[..., None]


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    if form == "male":
        colour = paintkit.ramp(k, [1.0, 1.7, 3.0, 4.0], [(204, 197, 186), (222, 216, 204), (232, 227, 216), (234, 230, 220)])
    else:
        colour = paintkit.ramp(k, [1.0, 1.7, 3.0, 4.0], [(250, 92, 80), (240, 62, 52), (246, 66, 54), (250, 84, 66)])
    colour = colour * (1 - 0.12 * (np.abs(k - 1.60) < 0.10))[..., None]  # the lower lip ends in a fold
    colour = np.where((ring < 0.62)[..., None], teeth(form, ring, k < 1.18), colour)
    return paintkit.mix(colour, (50, 22, 28), 0.6 * (k < 1.08) * (d > 0.12)) * np.where(d < 0.026, 0.90, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A dark pupil in a fine pale ring. Female: a yellow to orange iris; male: a dull, brownish one."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    if form == "male":
        colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.1, 0.8], [(150, 128, 112), (134, 112, 98), (118, 104, 92)])
        colour = np.where((radius > 0.84)[..., None], (74, 66, 64), colour)
        colour = paintkit.mix(colour, (206, 190, 150), 0.80 * (radius < 0.58))
    else:
        colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.1, 0.8], [(255, 168, 40), (255, 158, 30), (250, 176, 32)])
        colour = np.where((radius > 0.86)[..., None], (206, 92, 30), colour)
        colour = paintkit.mix(colour, (255, 226, 110), 0.80 * (radius < 0.58))
    colour = np.where((radius < 0.46)[..., None], (14, 12, 18), colour)
    colour = np.where((np.maximum(np.abs(a + 0.020), np.abs(b - 0.023)) < 0.0085)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


THIN = 0.0068  # half the width of a ray one texel thick


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with. The female's is grey over the saddle and
    red to violet behind it."""
    number = first + m.cell + m.across
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.20, 0.45, 0.88, 1.0], [(98, 91, 84), (128, 120, 108), (164, 155, 138), (172, 162, 146), (208, 200, 186)])
        ray, strength = (92, 84, 78), 0.50
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.25, 0.60, 0.90, 1.0], [(196, 40, 40), (222, 58, 58), (212, 66, 84), (178, 62, 100), (216, 130, 156)])
        grey = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [(140, 148, 170), (164, 168, 190), (176, 160, 184)])
        colour = paintkit.mix(colour, grey, paintkit.step(3.2, 1.6, number))
        ray, strength = (134, 32, 48), 0.42
    colour = colour * (1 + 0.10 * (paintkit.noise(number * 2.2, m.along * 5, 7) - 0.5) - 0.16 * paintkit.step(0.14, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, strength * (m.ray < THIN) * (m.along < 0.92))
    notch = np.interp(number, [0, 7.5, 9], [0.12, 0.09, 0.03])  # the membrane dips between the tips of the spines
    return colour, m.inside & (m.along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.4, 0.9, 1.0], [(212, 205, 193), (190, 182, 170), (186, 178, 168), (226, 220, 210)])
        ray = (128, 119, 110)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.45, 0.88, 1.0], [(250, 70, 58), (232, 66, 72), (190, 64, 100), (226, 150, 172)])
        ray = (150, 36, 54)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 26, m.along * 5, 11) - 0.5) - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.40 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m, d, y):
    """The outline is cut out of a plain sheet. A narrow pale seam runs along the hind edge."""
    up = np.abs(y - AXIS)
    alpha = (up <= np.interp(d, *np.array(CAUDAL_OUTER).T)) & (d <= np.interp(up, *np.array(CAUDAL_HIND[::-1])[:, ::-1].T)) & (d > 4.06)
    trailing, _ = paintkit.polyline_distance(d, up, CAUDAL_HIND)
    margin, _ = paintkit.polyline_distance(d, up, CAUDAL_OUTER)
    if form == "male":
        colour = paintkit.ramp(d, [4.15, 4.45, 4.85, 5.1], [CAUDAL_BASE[form], (156, 148, 138), (176, 168, 158), (184, 176, 166)])
        seam, side, ray, strength = (226, 221, 212), (132, 124, 116), (104, 96, 90), 0.40
    else:
        colour = paintkit.ramp(d, [4.15, 4.45, 4.85, 5.1], [CAUDAL_BASE[form], (232, 50, 44), (210, 48, 56), (182, 46, 72)])
        seam, side, ray, strength = (222, 134, 150), (176, 40, 62), (138, 26, 42), 0.42
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 34, d * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, ray, THIN, strength, branch=0.45)
    colour = np.where(((margin < 0.028) & (d > 4.3))[..., None], side, colour)
    return np.where((trailing < 0.017)[..., None], seam, colour), alpha


def paint_pectoral(form, m):
    """The wing that drives the fish: `position` runs from its stiff leading edge to the soft hind edge."""
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.14, 0.40, 1.0], [(196, 172, 160), (206, 178, 166), (196, 180, 168), (190, 180, 168)])
        colour = paintkit.mix(colour, (216, 158, 148), 0.60 * (m.position < 0.10))
        ray = (134, 112, 104)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.14, 0.40, 1.0], [(250, 128, 70), (244, 150, 116), (226, 176, 170), (208, 180, 192)])
        colour = paintkit.mix(colour, (236, 112, 92), 0.65 * (m.position < 0.10))
        ray = (176, 104, 112)
    colour = rays_of(m, colour, ray, THIN, 0.45, branch=0.55)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pelvic(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(240, 236, 226), (236, 231, 220), (222, 216, 204)])
        ray = (170, 160, 150)
    else:   # red, with rows of whitish flecks across the soft rays
        colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(255, 74, 60), (240, 58, 54), (214, 56, 74)])
        fleck = (np.sin(m.along * 21 + 1.2 * m.position) > 0.35) & (m.position > 0.22) & (m.along > 0.30) & (m.along < 0.94)
        colour = paintkit.mix(colour, (255, 206, 196), 0.62 * fleck)
        ray = (170, 40, 50)
    colour = rays_of(m, colour, ray, THIN, 0.42, first_spines=1)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"mouth": {"female": (150, 60, 62), "male": (150, 96, 92)}}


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
    mask, attrs = paintkit.bake(faces, "caudal", WIDTH, HEIGHT)
    p, q = attrs[..., 0], attrs[..., 1]
    fin_colour, fin_alpha = paint_caudal(form, paintkit.FinMap(p, q, caudal_rays()), p, q)
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            shared = parts[name].rays[-1]
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(attrs[..., 0], attrs[..., 1], *shared)
            seam = mask & ~fin_alpha & (near < 0.0108) & (up < 0.93)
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
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    fold(idle, 0.85, 0.9)
    clips["idle"] = idle

    # Cruising: the parrotfish flies through the water. Both pectoral fins beat together, wide and
    # high, 1.7 strokes a second; each lifts the stiff body a hair and the tail only trails behind.
    swim = animkit.Clip(1.2, 36)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.2, 60), ("tail", 2.4, 115), ("caudal_fin", 4.0, 175)])
    paddle(swim, 2, 60, 44, 26)
    swim.track("root", "position", lambda phase: (0, -0.04 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.52, 0.6)
    clips["swim"] = swim

    # Fleeing: now the tail drives. A strong wave runs through the rear half, the fins lie folded, the wings are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 11.0, 55), ("tail", 17.0, 115), ("caudal_fin", 20.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, PRESSED, (-0.10, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 9, sign * 6))
    fold(dart, 0.30, 0.38)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.60 + 0.27 * max(0.0, -curl(phase)) + 0.11 * max(0.0, curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.07)))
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
