"""Eastern blue groper (Achoerodus viridis): model, two textures and animations.

    python tools/species/eastern_blue_groper.py            writes the four asset files
    python tools/species/eastern_blue_groper.py --layout   writes textures that show the layout instead

A fish of 55 cm total length at real size: 16 units to the block, so 8.8 units from the lips to the end of the tail
fin. Everything below is given in hundredths of that length, as measured from the photographs: `d` behind the tip of
the snout, `y` above the lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by
`place`. The outline is a mean of a male and a female seen exactly from the side, a little deeper than either, as fish
at rest are; the width follows living males seen from the front. Fin counts are the species' usual ones
(D XI,10; A III,10).

One model carries two textures: all begin as brown females with a reddish mark on every scale, and the few that change
sex turn blue. Both have the thick lips, the small eye that stands out like a turret, and the lines round it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "eastern_blue_groper"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 512
UNIT = 0.088        # units in one hundredth of the length
GROUND = 0.36       # height of the belly in units: the anal and pelvic fins reach down to about 0
DENSITY = 5.5       # texels per hundredth: a texel is one millimetre of fish
EYE_DENSITY = 7.6
AXIS = 15.9         # height of the middle of the tail stalk


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 15.2, 8.8, 3.7),
    (1.6, 17.7, 7.4, 5.2),
    (4.0, 20.1, 6.0, 6.3),
    (8.0, 23.7, 4.3, 7.2),
    (12.0, 26.6, 3.1, 7.8),
    (16.0, 28.9, 2.1, 8.2),
    (20.0, 30.6, 1.3, 8.5),
    (25.0, 32.0, 0.6, 8.7),
    (30.0, 32.8, 0.2, 8.8),
    (36.0, 33.0, 0.0, 8.7),
    (42.0, 32.6, 0.0, 8.3),
    (48.0, 31.6, 0.2, 7.7),
    (54.0, 30.0, 0.9, 6.9),
    (60.0, 27.7, 2.4, 6.0),
    (66.0, 25.1, 5.0, 5.1),
    (71.0, 23.3, 7.6, 4.4),
    (76.0, 22.5, 9.3, 3.6),
    (81.0, 22.4, 9.5, 2.7),
    (86.0, 22.8, 9.0, 1.65),
    (89.0, 23.1, 8.7, 1.3),
])
MOUTH_CORNER = 7.8
JOINTS = (51.0, 72.0, 86.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. A heavy oval, broad on the back and full in the belly; seven
# facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.45, 0.038), (0.80, 0.150), (0.97, 0.320), (1.00, 0.53), (0.90, 0.750), (0.57, 0.940)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.12, 0.60, 0.78, 0.72, 0.42, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, slanting down a little."""
    return 11.3 - d * 1.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of
    the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    m = mouth(d)
    return [(w, m, d), (0.92 * w, low + 0.42 * (m - low), d), (0.58 * w, low + 0.09 * (m - low), d), (0, low, d)]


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


GILL_SWEEP = [22.5, 23.0, 24.6, 27.0, 28.0, 26.6, 22.6, 18.6]  # the rear edge of the gill cover


def rings():
    # the front of the upper lip is one blunt face, flat across the middle and leaning back a little
    tip = snout(-0.5, 1.5, [(0.50, 0.93), (0.86, 0.68), (1.0, 0.32)])
    tip[:4, 2] += (1.35, 0.75, 0.40, 0.1)
    tip[5:, 2] = tip[5, 2]
    corner = section([8.8, 8.8, 8.8, *[MOUTH_CORNER] * 5], [(0.44, 0.035), (0.79, 0.140), (0.97, 0.330), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3, 2] = 8.6
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.45, 0.038), (0.79, 0.145), (0.97, 0.300), (1.0, 0.53), (0.90, 0.750), (0.57, 0.940)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.05
    fan[:, 2] += (2.6, 3.4, 4.3, 4.9, 4.9, 4.3, 3.4, 2.6)
    return [
        tip,
        snout(1.9, 1.0, [(0.46, 0.94), (0.82, 0.71), (1.0, 0.36)]),
        snout(3.6, 0.8, [(0.44, 0.95), (0.79, 0.75), (0.98, 0.42)]),
        snout(5.3, 0.5, [(0.44, 0.955), (0.78, 0.80), (0.97, 0.50)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([14.6, 14.7, 15.2, 16.2, 16.2, 15.6, 14.4, 13.2], [(0.44, 0.034), (0.79, 0.120), (0.97, 0.215), (1.0, 0.47), (0.91, 0.735), (0.56, 0.935)]),
        section([19.4, 19.5, 20.2, 21.6, 21.8, 20.6, 18.0, 15.8], [(0.44, 0.036), (0.79, 0.135), (0.97, 0.260), (1.0, 0.50), (0.91, 0.740), (0.57, 0.938)]),
        gill,
        shoulder,
        section([31.5, 31.6, 32.0, 32.8, 33.0, 32.4, 31.0, 29.6], BODY_SHAPE),
        section([40.5, 40.5, 40.6, 40.8, 40.8, 40.6, 40.3, 40.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(65.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 11, 14, 16
EYE_QUAD = 4    # the segment that carries the eye
EYE = dict(d=12.0, y=18.9, radius=1.72)    # of the whole turret; the iris is the inner part of it
IRIS = 0.66     # of that radius
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 236), "pectoral": (90, 236), "dorsal_2": (194, 236), "anal": (368, 236),
          "dorsal_1": (2, 370), "pelvic": (162, 370), "jaw": (252, 370), "eye": (360, 370), "mouth": (400, 370), "gills": (400, 380), "crease": (400, 390), "teeth": (400, 400)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 28.0, 72.5, 56.5, 71.0
DORSAL_RAYS = 22                # XI,10 and the double last ray
SPINES = 11
DORSAL_SPLIT = 8                # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a low, even row of short spines, then a higher, rounded lobe
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 8, 10, 12, 14, 16, 18, 19, 20, 21], [3.0, 4.2, 4.8, 5.1, 5.2, 5.5, 7.2, 8.7, 9.6, 9.5, 8.7, 7.0, 4.6])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 10, 13, 16, 19, 21], [18, 30, 42, 47, 49, 54, 62])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.3, ANAL_START + 2.7], np.linspace(ANAL_START + 4.1, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 6, 9, 11, 12, 13], [2.4, 4.2, 5.8, 7.2, 9.2, 9.9, 9.4, 7.8, 5.2])
    angles = np.interp(np.arange(14), [0, 3, 6, 9, 13], [40, 44, 46, 50, 62])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: broad, cut straight with a slight curve outwards, its corners rounded.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.7, 0.86, 1.0], [100.0, 99.9, 99.4, 98.7, 97.2])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.4, 0.7, 0.86, 1.0], [0, 4.4, 7.6, 9.2, 10.3])
    caudal = [((87.6, AXIS + 7.0 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a big round paddle.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.75, 1], [9.8, 12.0, 13.9, 15.2, 15.7, 15.2, 13.6])
        angle = np.radians(-4 + 35 * t)
        base = np.array([0.3 * t, 2.3 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(11.6, 3.4), (12.6, 1.6), (12.2, -0.4), (10.8, -2.2), (8.8, -3.6), (6.6, -4.3)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.5, -1.5, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 3, 5, 8], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 3, 6, 9, 11, 13, 14], pad=0.45, embed=1.1),
        "anal": Fin(anal, [0, 3, 6, 9, 11, 13], pad=0.45, embed=1.1),
        "caudal": Fin(caudal, [0, 1, 3, 7, 11, 13, 14], pad=0.45, embed=2.0),
        "pectoral": Fin(pectoral, [0, 2, 4, 7, 10, 12, 14], pad=0.45, embed=1.4),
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
PECTORAL_ORIGIN = np.array([7.9, 11.6, 30.0])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.44, 0.08, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([2.2, 0.85, 32.5])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.22, -0.30, 0.92], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 31.6, 40.0)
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
    model.bone("root", None, (0, 16.0, 50))
    body = model.bone("body", "root", (0, 16.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 8.6, 8.8))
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
            wall = mesh.add(points, patch("mouth"), inside=(0, 14.0, 3.0), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip. No edge runs down its middle, where the light would split it in two.
    tip = loft.rings[0]
    lips = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for corners in ([(0, 1), (1, 1), (1, -1)], [(1, 1), (5, 1), (5, -1), (1, -1)], *([(1, side), (2, side), (3, side), (4, side)] for side in (1, -1)), *([(1, side), (4, side), (5, side)] for side in (1, -1))):
        body.add([tip[j] * (side, 1, 1) for j, side in corners], [lips[j] for j, _ in corners], outward=(0, 0, -1), island="skin", mirrored=True)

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
        caudal.add([(ring[j] - (0, AXIS, 0)) * (0.84 * side, 0.96, 1) + (0, AXIS, 0.25) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a deep, rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.4, recede=0.0):
        lip, *below = chin(d, w, low)
        ring = bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below], w, depth)
        ring[2:, 2] += np.array((0.35, 0.8, 1.5)) * recede      # the chin recedes under the lower lip
        return ring
    lower = Loft([jaw_ring(0.45, 3.4, 8.4, 0.55, tongue=0.04, recede=0.7), jaw_ring(2.6, 5.2, 6.4, 1.1, recede=0.5), jaw_ring(5.0, 6.45, 5.3, 0.6),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 8.6, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for corners in ([(1, 1), (2, 1), (2, -1), (1, -1)], [(2, 1), (3, 1), (3, -1), (2, -1)], [(3, 1), (4, 1), (3, -1)]):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j, side in corners], [lower.flat[0][j] + jaw_corner + (1, 0) for j, _ in corners], outward=(0, 0, -1),
                island="jaw", mirrored=True)

    # Strong, blunt teeth stand forwards in both jaws; they show whenever the mouth opens a little.
    for mesh, row in ((body, [(0.50, 0.55, 0.02, -0.55), (1.50, 0.60, 0.02, -0.44)]), (jaw, [(0.95, 1.35, -0.45, 0.35)])):
        for x, d, foot, end in row:
            for side in (1, -1):
                m = mouth(d)
                corners = [(x - 0.40, foot), (x + 0.40, foot), (x + 0.36, end), (x - 0.36, end)]
                mesh.add([(a * side, m + b, d) for a, b in corners], patch("teeth"), outward=(0, 0, -1), island="teeth")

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
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.72) for a in angles]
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
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.45)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0145)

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

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 8.4, 6.0, 6.3   # texels: about 40 large scales from the gill cover to the tail fin
PREOPERCLE = [(18.6, 19.6), (18.7, 15.5), (18.4, 11.0), (17.8, 7.2), (16.8, 5.0), (14.6, 4.1), (11.8, 4.7)]  # its edge, downwards and then forwards
STOPS = [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0]
TRUNK = {"male": [(54, 86, 138), (66, 105, 166), (92, 141, 206), (106, 158, 221), (115, 168, 234), (130, 182, 246), (154, 202, 255)],
         "female": [(106, 80, 52), (130, 98, 62), (174, 131, 82), (197, 152, 98), (214, 171, 118), (232, 194, 148), (244, 212, 176)]}
HEAD = {"male": [(38, 74, 150), (46, 92, 184), (62, 118, 232), (70, 130, 244), (84, 144, 250), (112, 168, 252), (146, 192, 255)],
        "female": [(110, 84, 56), (136, 104, 68), (184, 143, 97), (207, 165, 117), (224, 181, 135), (239, 202, 162), (248, 217, 186)]}
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.90, 0.95, 1.0, 1.04, 1.02, 0.98, 0.94, 0.98, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scales(d, xs, ys):
    """The net of large scales. Each lies over the one behind it, so its free edge is an arc open to the front.
    Returns how near a texel is to that edge (0..1), a random number per scale and how much it belongs to the mark in
    the middle of the part of the scale that shows."""
    squeeze = np.interp(d, [55.0, 78.0], [1.0, 0.82])
    v = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE_ROW * squeeze)
    u = xs / SCALE_COLUMN
    front, away, chance, mark = np.full(u.shape, np.inf), np.ones(u.shape), np.zeros(u.shape), np.zeros(u.shape)
    for i in range(-1, 3):
        row = np.floor(v) + i
        shift = 0.5 * (row % 2)
        for j in range(-1, 3):
            column = np.floor(u) + j
            middle = column + shift
            across, down = (u - middle) * SCALE_COLUMN, (v - row) * SCALE_ROW
            distance = np.hypot(across, down) / SCALE_RADIUS
            over = (distance < 1) & (middle < front)
            front, away = np.where(over, middle, front), np.where(over, distance, away)
            chance = np.where(over, paintkit.cell_random(column, row, 5), chance)
            mark = np.where(over, paintkit.step(1.25, 0.75, np.hypot((across - 2.9 - 0.25 * down) / 1.7, down / 2.7)), mark)
    return paintkit.step(0.72, 0.96, away), chance, mark


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    rim, chance, mark = scales(d, xs, ys)
    colour = paintkit.ramp(h, STOPS, TRUNK[form])
    cloud = paintkit.noise(d / 7, t * 5, 1) - 0.5
    fade = paintkit.step(1.0, 0.82, t)      # the scales of the belly hardly show
    if form == "male":
        colour = paintkit.mix(colour, paintkit.ramp(h, STOPS, HEAD[form]), 0.75 * paintkit.step(42.0, 26.0, d + 6 * cloud))   # the head and shoulders are the bluest
        colour = paintkit.mix(colour, (112, 162, 222), 0.30 * paintkit.step(62.0, 84.0, d) * paintkit.step(0.05, 0.3, h))
        edge, spot, strength = np.array([0.24, 0.19, 0.11]), np.array((72, 86, 126), float), 0.44
    else:
        colour = paintkit.mix(colour, (158, 108, 72), 0.32 * paintkit.step(58.0, 86.0, d))     # browner towards the tail
        edge, spot, strength = np.array([0.13, 0.17, 0.17]), np.array((176, 72, 40), float), 0.44
    colour = colour * (1.02 - edge * (rim * fade)[..., None])
    colour *= (1 + 0.07 * (chance - 0.5) * fade)[..., None]
    shown = strength * (0.8 + 0.4 * chance) * fade * paintkit.step(27.0, 40.0 if form == "male" else 34.0, d) * paintkit.step(0.0, 0.10, h)
    colour = paintkit.mix(colour, spot, mark * shown)
    colour *= (1 + 0.09 * cloud)[..., None]
    # the lateral line follows the back and drops under the end of the dorsal fin
    lateral = np.interp(d, [27.0, 36.0, 50.0, 60.0, 68.0, 76.0, 86.0], [25.4, 26.6, 25.6, 22.8, 19.0, 16.6, 15.9])
    colour *= (1 - 0.12 * (np.abs(y - lateral) < 0.13) * (xs % 8 < 5) * (d > 27) * (d < 86))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.13 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin: a soft hollow, violet on both
    root = np.hypot((d - 30.0) / 1.0, (y - 11.6) / 1.35)
    colour = paintkit.mix(colour, (54, 78, 178) if form == "male" else (150, 92, 104), 0.50 * paintkit.step(3.4, 1.4, root))
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.90 * paintkit.step(0.0, 0.6, into))
    colour *= ((1 - 0.03 * paintkit.step(0.0, 0.3, into)) * (1 - 0.18 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.5 * paintkit.cell_random(np.floor(y * 1.6), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys, colour), colour)


def paint_head(form, y, d, k, ring, t, h, xs, ys, trunk):
    """A smooth head without scales in front; on the nape and the gill cover the scales of the trunk begin."""
    male = form == "male"
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = paintkit.noise(d / 1.6, y / 1.6, 41) - 0.5
    head = paintkit.ramp(h, STOPS, HEAD[form])
    head *= (1 + 0.025 * fleck + 0.06 * (paintkit.noise(d / 4, y / 4, 43) - 0.5))[..., None]
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek is a low cushion that falls away to the edge of the preopercle, the gill cover another behind it.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    line = PREOPERCLE[:5][::-1]
    ahead = d < np.interp(y, [p[1] for p in line], [p[0] for p in line])
    lateral = (y < 20.0) & (y > 3.2)
    head *= (1 + 0.07 * np.clip(1 - np.hypot(d - 13.4, (y - 11.0) * 1.1) / 5.0, 0, 1) - 0.09 * lateral * ahead * paintkit.step(1.2, 0.15, edge))[..., None]
    fine = paintkit.step(19.8, 17.5, y)
    head *= (1 - 0.34 * lateral * fine * paintkit.step(12.4, 15.0, d) * (edge < 0.15))[..., None]
    pale = (142, 190, 255) if male else (255, 214, 176)
    head = paintkit.mix(head, pale, 0.30 * lateral * fine * ~ahead * (edge > 0.15) * (edge < 0.42))
    head *= (1 + 0.05 * np.clip(1 - np.hypot(d - 23.2, (y - 12.0) * 0.5) / 3.8, 0, 1))[..., None]
    head *= (1 - 0.14 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.8) * (k < 6.4))[..., None]
    # the skin along the edge of the gill cover is bright blue on males, violet with an orange line on females
    border = (k > 2.4) * (k < 6.0)
    head = paintkit.mix(head, (96, 164, 255) if male else (146, 112, 168), 0.55 * (ring > GILL_RING - 0.13) * border)
    if not male:
        head = paintkit.mix(head, (236, 120, 52), 0.55 * (ring > GILL_RING - 0.22) * (ring < GILL_RING - 0.13) * border)

    # The nape is scaled like the trunk, the scales setting in gradually
    behind = np.interp(y, [18.0, 21.0, 24.0, 27.0, 30.0], [29.0, 23.0, 20.0, 18.0, 17.0])
    head = paintkit.mix(head, trunk, paintkit.step(behind - 1.5, behind + 3.5, d + 2.0 * wander) * paintkit.step(18.5, 21.0, y))

    # Fine wavy lines run out from the eye, orange on females and dull ochre on males, with bright blue between them.
    out, turn = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"], np.arctan2(y - EYE["y"], d - EYE["d"])
    ragged = 0.55 * (paintkit.noise(turn * 3.2 + 11, out * 0.6, 51) - 0.5)
    reach = np.interp(np.degrees(turn), [-180, -120, -60, 0, 50, 90, 140, 180], [2.9, 2.7, 2.6, 2.6, 1.9, 1.5, 1.9, 2.9]) + 1.3 * ragged
    wave = np.cos(15 * turn + 9 * (paintkit.noise(d * 0.95, y * 0.95, 53) - 0.5) + 4 * ragged)
    halo = paintkit.step(1.05, 1.18, out) * paintkit.step(reach, reach - 0.35, out)
    head = paintkit.mix(head, (92, 164, 255) if male else (160, 142, 196), (0.42 if male else 0.40) * halo * (wave < -0.1))
    head = paintkit.mix(head, (206, 146, 104) if male else (240, 104, 34), (0.50 if male else 0.82) * halo * (wave > 0.48))
    head = paintkit.mix(head, (46, 78, 168) if male else (130, 78, 66), 0.38 * paintkit.step(1.22, 1.04, out))     # the turret stands in a soft shadow

    # The thick upper lip: a rounded roll of the same skin, set off by a soft groove, a little paler and rosy at its lowest edge.
    height, roll = y - lip, np.interp(d, [0.0, 1.5, 4.0, 6.5, 8.2], [4.9, 4.9, 3.9, 2.2, 0.2])
    on_lip = (d < 8.2) & (height > 0) & (height < roll)
    wrinkle = paintkit.noise(d * 1.9 + y * 0.8, y * 0.35, 57) - 0.5
    head *= (1 + on_lip * (0.07 * wrinkle + 0.05 * np.sin(np.pi * np.clip(height / np.maximum(roll, 0.1), 0, 1))))[..., None]
    head *= (1 - 0.15 * paintkit.step(0.55, 0.0, np.abs(height - roll)) * paintkit.step(8.2, 6.8, d))[..., None]
    head = paintkit.mix(head, (188, 182, 232) if male else (232, 180, 168), 0.60 * on_lip * paintkit.step(1.9, 0.1, height))
    head = paintkit.mix(head, (52, 34, 56) if male else (84, 44, 46), 0.85 * paintkit.step(MOUTH_CORNER + 1.0, MOUTH_CORNER - 0.2, d) * (y > lip - 0.3) * (y < lip + 0.17))
    for spot_d, spot_y in ((8.3, 18.4), (9.3, 19.1)):       # the nostrils
        head = paintkit.mix(head, (24, 34, 78) if male else (92, 50, 40), 0.62 * (np.hypot(d - spot_d, y - spot_y) < 0.19))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    male = form == "male"
    colour = paintkit.ramp(share(d, y), STOPS, HEAD[form])      # the skin of the head runs on
    colour = paintkit.mix(colour, (168, 202, 250) if male else (250, 220, 194), 0.45 * paintkit.step(2.4, 3.6, k))
    # the thick lower lip, rosy at its edge, ends in a fold; it thins out towards the corner of the mouth
    thick = np.interp(d, [0.0, 2.0, 5.0, 7.6], [1.7, 2.1, 1.9, 0.2])
    below = mouth(d) - y
    wrinkle = paintkit.noise(d * 1.9 - y * 0.6, y * 0.35, 58) - 0.5
    lip = (below < thick) * paintkit.step(7.8, 5.5, d)
    colour = paintkit.mix(colour, (200, 190, 234) if male else (236, 186, 174), 0.60 * lip * paintkit.step(1.9, 0.2, below))
    colour *= (1 + 0.08 * wrinkle * lip)[..., None]
    colour *= (1 - 0.15 * paintkit.step(0.40, 0.0, np.abs(below - thick)) * paintkit.step(7.4, 5.5, d))[..., None]
    return paintkit.mix(colour, (72, 56, 104) if male else (130, 78, 74), 0.55 * (k < 1.09))


def paint_eye(form, attrs):
    """A turret of pale skin, a small golden iris, a round pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    male = form == "male"
    radius = np.hypot(a, b) / EYE["radius"]
    lid = [(106, 154, 242), (136, 182, 252), (164, 202, 255)] if male else [(120, 128, 206), (138, 150, 226), (166, 178, 238)]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], lid)
    if not male:    # an orange streak round the turret
        colour = paintkit.mix(colour, (240, 122, 42), 0.75 * (radius > 0.84) * (np.sin(5 * np.arctan2(b, a) + 0.6) > -0.2))
    iris = radius / IRIS
    colour = np.where((iris < 1.0)[..., None], (226, 196, 62) if male else (240, 158, 40), colour)
    colour = np.where(((iris > 0.86) & (iris < 1.06))[..., None], (52, 66, 72) if male else (104, 56, 40), colour)
    colour = np.where((iris < 0.55)[..., None], (14, 18, 22), colour)
    colour = np.where((np.maximum(np.abs(a + 0.30), np.abs(b - 0.34)) < 0.15)[..., None], (246, 250, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"male": (106, 158, 230), "female": (186, 138, 92)}
THIN = 0.097    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def edged(form, m, colour, width=0.10, strength=0.70):
    """The rim of a male's fins is a brighter blue; a female's is a dull violet grey."""
    rim = paintkit.step(1 - width - 0.03, 1 - width + 0.03, m.along)
    return paintkit.mix(colour, (112, 184, 255) if form == "male" else (150, 112, 116), strength * rim)


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.35, 0.80, 1.0], [(92, 144, 220), (88, 140, 226), (74, 122, 212), (78, 128, 224)])
        ray, strength = np.array((44, 70, 128), float), 0.55
    else:
        colour = paintkit.ramp(along, [0.0, 0.35, 0.80, 1.0], [(178, 132, 86), (184, 136, 86), (158, 112, 74), (136, 98, 78)])
        # a row of reddish spots at the foot of the soft rays
        colour = paintkit.mix(colour, (196, 92, 50), 0.32 * (np.abs(along - 0.28) < 0.07) * (np.abs(m.across - 0.5) < 0.3))
        ray, strength = np.array((96, 60, 48), float), 0.55
    colour = colour * (1 + 0.08 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.14 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, strength * (m.ray < THIN))
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (along > 0.5) & (number > SPINES - 1)
    colour = paintkit.mix(colour, ray, 0.45 * strength * twig)
    colour = edged(form, m, colour, 0.10)
    # each spine ends in a pale, fleshy tag
    colour = paintkit.mix(colour, (176, 206, 244) if form == "male" else (222, 184, 150), 0.65 * (number < SPINES - 0.4) * (along > 0.84) * ((m.across < 0.30) | (m.across > 0.9)))
    notch = np.interp(number, [0, 2, 8, 10, 11.5], [0.30, 0.30, 0.27, 0.20, 0.03])  # the membrane dips behind each spine
    dip = np.where(m.across < 0.62, m.across / 0.62, (1 - m.across) / 0.38)
    return colour, m.inside & (along <= 1 - notch * dip)


def paint_anal(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.75, 1.0], [(116, 160, 220), (108, 156, 224), (84, 132, 212), (76, 122, 206)])
        ray = (60, 94, 160)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.85, 1.0], [(206, 152, 102), (200, 140, 86), (166, 112, 72), (134, 92, 72)])
        colour = paintkit.mix(colour, (204, 98, 52), 0.32 * (np.abs(m.along - 0.35) < 0.06) * (np.abs(m.across - 0.5) < 0.3))
        ray = (118, 72, 54)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.10 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = edged(form, m, rays_of(m, colour, ray, THIN, 0.50, branch=0.55, first_spines=3))
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.85, 1.0], [CAUDAL_BASE[form], (102, 156, 234), (92, 144, 228), (82, 134, 222)])
        ray = (52, 82, 146)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.75, 1.0], [CAUDAL_BASE[form], (172, 126, 84), (136, 100, 76), (112, 84, 78)])
        ray = (86, 56, 48)
    colour = colour * (1 - 0.10 * paintkit.step(0.80, 1.0, outer))[..., None]
    colour = colour * (1 + 0.09 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    colour = edged(form, m, rays_of(m, colour, ray, THIN, 0.55, branch=0.38), 0.07)
    return colour, m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.50, 0.85, 1.0], [(76, 120, 214), (88, 142, 234), (96, 152, 236), (78, 130, 222), (70, 118, 210)])
        colour = paintkit.mix(colour, (44, 70, 150), 0.60 * paintkit.step(0.14, 0.03, m.position))
        ray = (42, 70, 146)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.50, 0.85, 1.0], [(202, 122, 78), (228, 156, 92), (228, 172, 116), (192, 144, 112), (156, 116, 112)])
        colour = paintkit.mix(colour, (112, 76, 84), 0.55 * paintkit.step(0.14, 0.03, m.position))
        ray = (134, 84, 62)
    colour = edged(form, m, rays_of(m, colour, ray, THIN, 0.55, branch=0.5), 0.07)
    return colour, m.inside & (m.along <= 1 - 0.035 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.4, 1.0], [(150, 190, 240), (126, 174, 240), (100, 152, 228)])
        ray = (70, 108, 180)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.4, 1.0], [(238, 188, 146), (222, 164, 120), (180, 128, 104)])
        ray = (150, 100, 78)
    return edged(form, m, rays_of(m, colour, ray, THIN, 0.45, first_spines=1), 0.08), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (150, 92, 104)), ("gills", (40, 54, 116)), ("crease", (92, 126, 184)), ("teeth", (250, 244, 228))),
         "female": (("mouth", (150, 84, 84)), ("gills", (112, 58, 62)), ("crease", (170, 122, 88)), ("teeth", (250, 244, 228)))}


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
    swim = animkit.Clip(1.3333, 44)
    animkit.yaw_wave(swim, [("body", -0.6, 0), ("rear", 2.2, 60), ("tail", 3.8, 115), ("caudal_fin", 5.4, 175)], cycles=2)
    paddle(swim, 2, 58, 38, 24, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.030 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.50, 0.80)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.5, 55), ("tail", 15.0, 112), ("caudal_fin", 18.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (-0.03, -0.02, 1), (-0.03, 1, 0)))
        dart.hold(f"pectoral_{side}", "position", (-sign * 1.15 * UNIT, 0, 0))     # out onto the bulging flank, or it would sink in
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
    lying = 8.8 * UNIT - (GROUND + 16.0 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.45 * max(0.0, -curl(phase)) + 0.15 * max(0.0, curl(phase)), 0))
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
