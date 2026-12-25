"""Moon wrasse (Thalassoma lunare): model, textures and animations.

    python tools/species/moon_wrasse.py            writes the geometry, the animations and three textures
    python tools/species/moon_wrasse.py --layout   writes pictures that show the texture's layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the tips
of the tail fin. Everything below is in hundredths of that length: `d` lies behind the tip of the snout, `y`
above the middle of the tail stalk; `to_units` turns it into game units at the end. Outline, head bands and
tail are measured from photographs of living fish seen exactly from the side; D VIII,13, A III,11.

One model carries three textures: the usual adult is green with a dark red line on every scale, a large male
is blue all over, and a young fish is ochre above and pale blue below, with a black spot in the dorsal fin
and one at the root of the tail. The long lobes of the tail grow with age, so the texture of the young leaves
their ends clear. From afar the narrow lines would flicker, so the skin seen from afar has a small, evenly
blended picture of its own on the same texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "moon_wrasse"
TEXTURES = {"adult": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
LENGTH = 100.0
UNIT = 20 * 0.16 / LENGTH   # game units in a hundredth of the length
GROUND = -15.25             # the entity's origin: the belly hangs 0.2 units above it
DENSITY = 5.0               # texels per hundredth: a texel is 0.4 mm of fish
FAR_SHRINK = 3              # so many texels of the skin become one of the skin seen from afar
EYE_DENSITY = 7.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.3, -1.9, 1.1),
    (1.65, 2.6, -3.2, 2.0),
    (3.3, 4.4, -4.0, 2.75),
    (5.5, 5.9, -4.8, 3.55),
    (8.0, 7.2, -5.5, 4.25),
    (11.3, 8.7, -6.2, 4.9),
    (15.5, 10.0, -7.0, 5.5),
    (19.6, 10.8, -7.7, 5.8),
    (25.0, 11.3, -8.4, 5.95),
    (31.0, 11.4, -8.8, 5.95),
    (38.0, 11.2, -9.0, 5.8),
    (46.0, 10.5, -8.9, 5.4),
    (54.0, 9.4, -8.4, 4.8),
    (62.0, 8.0, -7.5, 4.0),
    (69.0, 6.8, -6.6, 3.15),
    (75.0, 6.05, -6.0, 2.35),
    (80.0, 5.9, -5.9, 1.6),
])
MOUTH_CORNER = 3.0
JOINTS = (48.0, 71.0, 80.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Compressed, but full and round: seven facets a side.
BODY_SHAPE = [(0.42, 0.040), (0.77, 0.150), (0.97, 0.315), (1.00, 0.50), (0.88, 0.725), (0.54, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = np.array((0.0, 0.0, 0.0, 0.0, 0.45, 0.60, 0.40, 0.0))  # how far the gill cover stands out from the shoulder; on the nape there is no edge


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down a little."""
    return -1.05 - d * 0.8 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.10, z(d)), (0.3 * w, m - 0.15, z(d)), (0, m - 0.15, z(d))])


def caudal_tip(spread):
    """Where the ray at this place ends, from 1 at the upper edge of the tail fin to -1 at the lower one: a
    crescent, its two horns drawn out to points."""
    size = np.abs(spread)
    return np.interp(size, [0, 0.35, 0.55, 0.70, 0.85, 1.0], [92.8, 93.2, 94.2, 95.5, 97.6, LENGTH]), 8.9 * np.sign(spread) * size ** 0.95


def caudal_rays():
    return [((82.0 - 0.8 * t * t, 5.3 * t), tuple(float(c) for c in caudal_tip(t))) for t in np.linspace(-1, 1, 15)]


# The rear edge of the gill cover: furthest back at the pectoral fin, from there it slants far forward to the throat.
GILL_SWEEP = [15.4, 15.6, 16.7, 18.3, 19.5, 17.0, 14.0, 12.4]
FAN = (1.0, 0.90, 0.70, 0.36, 0.0, -0.42, -0.84, -1.0)     # the rays on which the strips of the tail fin meet


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.040), (0.80, 0.16), (0.98, 0.36), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.42, 0.038), (0.77, 0.145), (0.965, 0.30), (1.0, 0.56), (0.89, 0.76), (0.55, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), -0.15 * (STEP > 0)], axis=1)
    # The tail fin is the end of the skin and not a sheet of its own: the stalk runs out thin to the tips of its rays.
    # So there is no edge where the one ends and the other begins, neither in colour nor in shade.
    fan = np.array([(0, y, z(d)) for d, y in map(caudal_tip, FAN)])
    return [
        snout(0.2, (0.50, 0.27), (0.95, 0.0), -0.45),
        corner,
        section(4.2, [(0.42, 0.036), (0.79, 0.105), (0.96, 0.175), (1.0, 0.52), (0.87, 0.76), (0.52, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([9.2, 9.2, 9.2, 9.2, 9.2, 9.0, 8.4, 7.9], [(0.41, 0.032), (0.77, 0.125), (0.965, 0.235), (1.0, 0.55), (0.89, 0.76), (0.54, 0.94)]),
        gill,
        shoulder,
        section([25.5, 25.5, 25.7, 26.2, 26.4, 25.8, 24.6, 24.0], BODY_SHAPE),
        section([37.0] * 5 + [36.8, 36.4, 36.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 8, 10, 12
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=6.45, y=1.95, radius=1.72)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "far": (320, 136), "pectoral": (320, 184), "jaw": (420, 184), "eye": (420, 222),
          "mouth": (460, 212), "pelvic": (452, 184),
          "dorsal": (2, 136), "anal": (2, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 19.0, 73.5, 44.0, 72.5
DORSAL_RAYS = 21                # VIII,13
DORSAL_SPLIT = 8                # the first soft ray ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 8, 13, 18, 20], [2.2, 3.1, 3.7, 4.3, 5.0, 5.5, 5.8, 5.2])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 8, 20], [42, 46, 64])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.6, ANAL_START + 3.2], np.linspace(ANAL_START + 5.2, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 5, 9, 12, 13], [1.6, 2.8, 3.8, 4.6, 5.1, 5.4, 5.2, 4.6])
    anal = lean(bases, lengths, np.linspace(42, 64, 14), down=True)

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # pointed wing: its upper rays are the longest, as in every fish that rows with it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.7, 0.9, 1], [5.2, 7.4, 10.0, 12.6, 14.0, 14.2, 13.2])
        angle = np.radians(-5 + 20 * t)
        base = np.array([0.3 * t, 1.5 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(8.0, 1.7), (8.6, 0.9), (7.4, 0.05), (6.2, -0.7), (5.0, -1.25), (3.9, -1.6)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.8, -0.8, 6), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, DORSAL_SPLIT, 12, 16, 20], pad=0.5, embed=1.8),
        "anal": Fin(anal, [0, 3, 8, 13], pad=0.5, embed=1.8),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], pad=0.5, embed=1.0),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.5, embed=1.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.35, -1.5, z(20.2)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.38, 0.22, 0.90], [-0.05, 1, -0.10])
PELVIC_ORIGIN = np.array([1.4, -7.55, z(22.0)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.34, 0.92], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base and pivot at its hind end; they fold
# by shrinking towards it.
DORSAL_1_PIVOT = (0, 10.2, z(37.0))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.8, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.8, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin


def build():
    """The model in hundredths of the length."""
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(34.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -2.0, z(3.3)))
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
        if i < 1 and k >= 4:            # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 4.0, z(1.6)), island="mouth")
        elif i == GILL_RING:            # the step under the edge of the gill cover: a dark crease
            mesh.add(points, patch("mouth", 4), outward=(side, 0, 1), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),   # below the lip the skin has no texels
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It narrows just enough to stay under the skin in front at a bend of 20 degrees: the steeper it is, the more its
    # shade differs from that skin and shows as a line.
    for index, mesh, depth, narrow, lower in ((FIRST_REAR, rear, 2.5, 0.893, 0.93), (FIRST_TAIL, tail, 1.4, 0.893, 0.94), (FIRST_CAUDAL, caudal, 0.8, 0.893, 0.96)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, lower, 1) + centre - (0, 0, depth)
        flat = loft.flat[index]
        for a, b in zip(range(POINTS), range(1, POINTS)):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                         [uv + corner for uv in (flat[a] - (depth * DENSITY, 0), flat[a], flat[b], flat[b] - (depth * DENSITY, 0))],
                         inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.4):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.06, z(d)), *below]
    chin = Loft([jaw_ring(0.1, tongue=0.1), jaw_ring(MOUTH_CORNER + 0.15, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -2.0, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.40) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.62, a, 0.50) for a in angles]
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
    parts["anal"].add_to(model.mesh("anal_fin"), corner=LAYOUT["anal"], island="anal", **midline)
    # The dorsal fin is one picture on two bones. It is cut upright over the joint, not along a ray: that line is
    # the axis the joint turns about, so the two parts stay together however far the body bends.
    dorsal = parts["dorsal"]

    def sheet(bone, corners):
        model.mesh(bone).add([(0, y, z(d)) for d, y in corners], [dorsal.pixel(p, DENSITY, LAYOUT["dorsal"]) for p in corners], outward=(-1, 0, 0),
                             island="dorsal", attrs=[tuple(p) for p in corners])

    def upright(a, b, d):
        """Where the line from a to b passes over the joint."""
        return a + (b - a) * (d - a[0]) / (b[0] - a[0])
    for quad, (a, b) in zip(dorsal.quads(), zip(dorsal.columns, dorsal.columns[1:])):
        if b != DORSAL_SPLIT:
            sheet("dorsal_fin_1" if b < DORSAL_SPLIT else "dorsal_fin_2", quad)
            continue
        inner_a, inner_b, outer_b, outer_a = quad
        low, high = upright(inner_b, outer_b, JOINTS[0]), upright(outer_a, outer_b, JOINTS[0])
        sheet("dorsal_fin_1", [inner_a, inner_b, low, high])
        sheet("dorsal_fin_1", [inner_a, high, outer_a])
        sheet("dorsal_fin_2", [low, outer_b, high])
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1 if name == "pelvic" else -1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar the skin shows its own small picture, FAR_SHRINK times smaller and without the narrow bars.
    small = Loft(loft.rings, DENSITY / FAR_SHRINK, anchor=WIDEST)
    model.add_far(small, corner / FAR_SHRINK + LAYOUT["far"],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=1, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",))
    return model, parts


def to_units(model):
    """Turns hundredths of the length into the game's units, with the origin on the ground below the belly."""
    place = lambda p: tuple(float(c) * UNIT for c in (p[0], p[1] - GROUND, p[2]))
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():    # both skins share some faces
        face.points = [place(p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

COLUMN, ROW = 1.36, 3.3     # each scale carries one upright line; the rows are staggered, so there are two columns to a scale

# The bands of the head, measured on two photographs: half width, then the points of the line. They are green on a pink ground.
BANDS = [
    (0.50, [(0.4, 0.4), (1.5, 2.2), (3.2, 2.35), (4.8, 2.7)]),                                      # over the snout to the eye
    (0.55, [(5.2, 5.6), (5.3, 3.5)]),
    (0.38, [(7.2, 3.8), (7.8, 5.6), (8.2, 7.2)]),                                                   # from the eye to the crown
    (0.60, [(8.0, 3.6), (9.5, 5.4), (11.0, 5.6), (13.3, 5.5), (15.0, 5.9)]),
    (0.72, [(8.2, 2.4), (9.9, 3.1), (11.9, 3.3), (13.8, 2.7), (15.2, 1.4), (16.2, -0.2), (16.7, -1.4)]),    # from the eye over the cheek
    (0.62, [(0.4, -0.75), (2.5, -0.85), (4.4, -0.1), (6.1, 0.05), (8.3, -0.2), (10.2, -0.3), (12.4, -0.1), (14.0, -1.1), (15.5, -2.7)]),    # below the eye
    (0.78, [(9.2, -0.55), (11.2, -1.9), (13.0, -3.2), (14.2, -4.3)]),
    (0.58, [(5.0, -4.7), (5.0, -3.2), (6.4, -2.75), (8.3, -3.05), (10.0, -3.9), (12.0, -4.9), (13.6, -5.7)]),   # the lower cheek
    (0.60, [(15.8, 4.0), (16.8, 2.8), (17.8, 0.7), (18.3, -0.6)]),                                  # along the edge of the gill cover
]
NAPE = [(16.6, 9.0), (16.2, 6.5), (16.9, 4.4), (18.1, 2.2), (19.3, 0.0), (21.0, -3.0)]    # behind this line the head is over
FLAP = [(19.5, 0.2), (18.0, -0.6), (16.4, -1.8), (15.0, -3.8), (13.8, -5.2), (12.3, -6.4)]

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.84, 0.90, 0.97, 1.03, 1.03, 1.0, 0.96, 0.97, 0.97])

LOOK = {
    "adult": dict(
        ground=[(142, 170, 66), (148, 196, 80), (150, 226, 104), (156, 242, 126), (150, 240, 150), (144, 232, 188), (156, 206, 228), (176, 196, 236)],
        shoulder=(112, 150, 214), line=(230, 74, 98), strength=0.84, stalk=(224, 96, 150),
        band=(44, 220, 178), pink=[(255, 138, 208), (255, 144, 216), (255, 128, 178)], crown=(156, 118, 214), snout=(52, 158, 232),
        breast=(112, 226, 192), stripe=(240, 144, 206), blue=(48, 172, 240)),
    "male": dict(
        ground=[(34, 78, 196), (38, 96, 216), (44, 122, 232), (50, 154, 250), (48, 148, 252), (54, 136, 255), (74, 124, 255), (98, 124, 250)],
        shoulder=(40, 120, 250), line=(182, 76, 176), strength=0.66, stalk=(156, 80, 206),
        band=(42, 160, 255), pink=[(176, 132, 255), (186, 134, 255), (196, 126, 248)], crown=(58, 108, 240), snout=(38, 126, 248),
        breast=(44, 134, 244), stripe=(136, 112, 236), blue=(34, 108, 244)),
    "young": dict(
        ground=[(150, 122, 54), (168, 142, 62), (184, 160, 74), (190, 176, 104), (164, 194, 172), (132, 206, 240), (148, 218, 250), (184, 232, 252)],
        shoulder=(180, 156, 72), line=(166, 104, 96), strength=0.42, stalk=(116, 188, 236),
        band=(112, 180, 128), pink=[(240, 128, 120), (242, 120, 118), (236, 116, 104)], crown=(178, 128, 82), snout=(166, 150, 108),
        breast=(132, 208, 244), stripe=(180, 196, 244), blue=(104, 196, 246)),
}


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def lines(d, y, h, form):
    """How strongly each texel belongs to one of the upright lines: segments one scale high, thickest in their middle and staggered from column to column."""
    lean_ = 0.30 * paintkit.step(36, 20, d) * (y - 1)
    place = (d + lean_) / COLUMN
    column = np.floor(place + 0.5)
    beat = np.cos(2 * np.pi * (y / ROW + 0.5 * (column % 2)))
    away = np.abs((place - column) * COLUMN + 0.13 * beat)
    # near the back and on the tail stalk the lines break up into single marks
    loose = np.maximum(paintkit.step(0.30, 0.08, h), np.maximum(paintkit.step(62, 74, d), 0.8 * paintkit.step(30, 21, d)))
    half = 0.20 + 0.07 * beat - loose * (0.17 - 0.17 * beat)
    chance = 0.10 * (paintkit.cell_random(column, np.floor(y / ROW + 0.5 * (column % 2) + 0.5), 5) - 0.5)
    line = paintkit.step(half + chance + 0.15, half + chance - 0.09, away)
    fade = np.interp(h, [0.03, 0.10, 0.80, 0.93], [0.0, 1.0, 1.0, 0.0]) * paintkit.step(17, 25, d) * paintkit.step(81.5, 77, d)
    if form == "young":
        fade = fade * paintkit.step(0.66, 0.50, h) * paintkit.step(0.10, 0.28, h)
    return line * fade, fade


def trunk(form, d, y, h, t, blend):
    look = LOOK[form]
    colour = paintkit.ramp(h, [0.0, 0.10, 0.26, 0.48, 0.66, 0.80, 0.92, 1.0], look["ground"])
    if form == "young":     # the ochre of the back ends in a rather sharp edge, which sinks towards the head and climbs towards the tail
        edge = np.interp(d, [16, 30, 60, 76], [0.52, 0.58, 0.56, 0.50]) + 0.02 * (paintkit.noise(d * 0.7, y * 0, 3) - 0.5)
        colour = paintkit.mix(paintkit.ramp(h, [0.0, 0.2, 0.5], [(148, 118, 52), (192, 158, 60), (222, 188, 86)]),
                              paintkit.ramp(h, [0.5, 0.75, 1.0], [(84, 196, 255), (104, 208, 255), (176, 232, 255)]), paintkit.step(edge - 0.05, edge + 0.05, h))
    if form == "male":      # the hind half has a breath of green in it
        colour = paintkit.mix(colour, (54, 176, 204), 0.55 * paintkit.step(36, 58, d) * paintkit.step(0.10, 0.30, h) * paintkit.step(0.85, 0.6, h))
    shoulder = paintkit.step(28, 17, d) * paintkit.step(0.42, 0.10, h)
    colour = paintkit.mix(colour, look["shoulder"], 0.75 * shoulder)
    line, fade = lines(d, y, h, form)
    if blend:               # what the eye makes of lines too narrow to see
        line = 0.17 * fade
    behind = paintkit.step(73, 81, d) if form != "young" else 0.0 * d
    colour = paintkit.mix(colour, look["stalk"], 0.95 * behind)
    if form == "young":
        colour = paintkit.mix(colour, look["stalk"], paintkit.step(74, 80, d))
    colour = paintkit.mix(colour, look["line"], line * look["strength"] * (1 - 0.5 * behind))
    if form == "young":
        # short pale bars that come down from the dorsal fin
        for at, long in ((20, 0.20), (25, 0.13), (31, 0.24), (37, 0.13), (43, 0.22), (49.5, 0.20), (57, 0.22), (63, 0.13), (69, 0.18)):
            bar = paintkit.step(0.75, 0.40, np.abs(d - at - 0.10 * (10 - y))) * paintkit.step(long + 0.04, long - 0.02, h)
            colour = paintkit.mix(colour, (170, 224, 240), 0.80 * bar)
        # the black spot at the root of the tail
        spot = np.hypot((d - 79.6) / 2.3, (y - 0.7) / 2.7) + 0.16 * (paintkit.noise(d * 0.9, y * 0.9, 8) - 0.5)
        colour = paintkit.mix(colour, (24, 28, 48), paintkit.step(1.12, 0.86, spot))
        # and the foot of the one in the fin
        spot = np.hypot((d - 53.6) / 2.2, (y - top(53.5) - 0.6) / 1.9)
        colour = paintkit.mix(colour, (150, 220, 246), 0.85 * paintkit.step(1.75, 1.45, spot))
        colour = paintkit.mix(colour, (24, 24, 36), paintkit.step(1.12, 0.92, spot))
    # the breast behind the gill cover: a pink band and a blue line that run back from the throat
    chest = paintkit.step(31, 22, d)
    if form != "young":
        colour = paintkit.mix(colour, look["breast"], 0.8 * paintkit.step(26, 18, d) * paintkit.step(0.56, 0.66, h))
        away, _ = paintkit.polyline_distance(d, y, [(14.0, -3.7), (17, -4.7), (22, -5.4), (31, -6.4)])
        colour = paintkit.mix(colour, look["stripe"], 0.9 * chest * paintkit.step(0.75, 0.50, away))
        colour = paintkit.mix(colour, look["stripe"], 0.8 * chest * paintkit.step(0.88, 0.93, h))
        away, _ = paintkit.polyline_distance(d, y, [(13.8, -5.3), (17, -6.0), (21, -6.8), (31, -7.8)])
        colour = paintkit.mix(colour, look["blue"], 0.95 * chest * paintkit.step(0.52, 0.30, away))
        away, _ = paintkit.polyline_distance(d, y, [(18.8, -0.9), (19.4, -2.4), (21.3, -4.2)])
        colour = paintkit.mix(colour, look["stripe"], 0.8 * paintkit.step(0.40, 0.22, away))
    return colour


def head(form, d, y, h, t):
    look = LOOK[form]
    colour = paintkit.ramp(d, [2, 9, 17], look["pink"])
    # the crown has no bands: purple that runs out into the back
    crown = paintkit.step(5.9, 7.0, y - 0.05 * (d - 12)) * paintkit.step(8.6, 10.2, d)
    # A gentle unsteadiness, so that the bands look grown and not drawn with a compass.
    sway = 0.42 * (paintkit.noise(d * 0.65, y * 0.65, 23) - 0.5)
    near = np.full(d.shape, np.inf)
    for index, (thick, band) in enumerate(BANDS):
        away, along = paintkit.polyline_distance(d + 0.5 * sway, y + sway, band)
        near = np.minimum(near, away - thick * (0.86 + 0.30 * paintkit.noise(along * 7, index * 7.0 + d * 0, 17)))
    colour = paintkit.mix(colour, look["crown"], 0.9 * crown)
    band = np.broadcast_to(np.array(look["band"], float), colour.shape)
    band = paintkit.mix(band, look["snout"], paintkit.step(5.5, 2.5, d))
    if form == "adult":     # towards the gill cover edge the green gets lighter and yellower
        band = paintkit.mix(band, (112, 240, 140), 0.75 * paintkit.step(11, 16, d))
    green = paintkit.step(0.14, -0.10, near)
    if form == "young":     # only the upper half of the head has bands
        green = green * paintkit.step(-1.2, 0.0, y)
        colour = paintkit.mix(colour, (112, 208, 255), paintkit.step(-0.4, -1.6, y))
        colour = paintkit.mix(colour, (196, 176, 226), 0.7 * paintkit.step(0.7, 0.4, np.abs(y + 2.0 + 0.10 * (d - 6))) * paintkit.step(3.5, 5, d) * paintkit.step(15, 12, d))
        colour = paintkit.mix(colour, (190, 160, 84), 0.65 * paintkit.step(9, 15, d) * paintkit.step(-0.5, 0.5, y))
    colour = paintkit.mix(colour, band, green)
    # a rim of blue over the forehead, from the lips to the nape
    rim = paintkit.step(np.interp(d, [0, 3, 8, 18], [0.34, 0.24, 0.13, 0.06]) + 0.04, np.interp(d, [0, 3, 8, 18], [0.34, 0.24, 0.13, 0.06]) - 0.02, t)
    return paintkit.mix(colour, look["snout"], (0.85 if form != "young" else 0.6) * rim)


def paint_skin(form, mask, attrs, blend=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = share(d, y)
    colour = trunk(form, d, y, h, t, blend)
    # The head ends at the nape line; on the crown it melts into the back.
    line_d = np.interp(y, [p[1] for p in NAPE[::-1]], [p[0] for p in NAPE[::-1]])
    soft = np.interp(y, [4.5, 7.5], [0.15, 2.8])
    front = paintkit.step(line_d + 0.15, line_d - soft, d) * (ring <= GILL_RING)
    colour = paintkit.mix(colour, head(form, d, y, h, t), front)
    if form != "young":     # the last pink line of the head
        away, _ = paintkit.polyline_distance(d, y, [(16.9, 4.7), (18.1, 2.3), (19.1, 0.3)])
        colour = paintkit.mix(colour, LOOK[form]["line"] if form == "adult" else (150, 110, 238), 0.8 * paintkit.step(0.36, 0.16, away) * (ring <= GILL_RING))
    colour *= (1 + 0.05 * (paintkit.noise(d * 0.5, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.014) * (d > DORSAL_START) * paintkit.step(73, 66, d) - 0.10 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the fin behind it stands upright and gets less light than the back of the stalk: the shades meet half way
    colour *= (1 - 0.32 * paintkit.step(70, 80, d) * paintkit.step(0.34, 0.24, t))[..., None]
    fan = caudal_map(d, y, np.array(caudal_rays()))
    fin, _ = paintkit.bleed(paint_caudal(form, fan, d, y), fan.inside, 8)
    into = paintkit.step(JOINTS[2] - 0.6, JOINTS[2] + 2.2, d)
    colour = paintkit.mix(colour, fin, into * (d > 78))
    # shadow under the edge of the gill cover, on the skin behind it only
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * paintkit.step(3.0, 4.0, k) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], relief(form, colour, d, y, k, ring, t), colour)


def tail_cut(form, attrs):
    """The texels of the skin behind the hind edge of the tail fin."""
    d, y = attrs[..., 2] + LENGTH / 2, np.abs(attrs[..., 1])
    if form == "young":     # cut straight, with rounded corners
        return d > np.interp(y, [0, 4.5, 6.4, 7.6], [91.4, 91.8, 91.4, 89.0])
    ends, heights = caudal_tip(np.linspace(0, 1, 40))
    return d > np.interp(y, heights, ends)


def relief(form, colour, d, y, k, ring, t):
    """Form of the head: the cheek bulges below and behind the eye; the socket, the lips, the nostril and the free edge of the gill cover."""
    colour = colour * (1 + 0.05 * np.clip(1 - np.hypot(d - 11, (y + 1.0) * 1.2) / 4, 0, 1))[..., None]
    edge, _ = paintkit.polyline_distance(d, y, FLAP)
    colour *= (1 - 0.10 * paintkit.step(0.9, 0.2, edge))[..., None]
    colour = paintkit.mix(colour, (44, 62, 92), 0.72 * (ring > GILL_RING - 0.050) * (k > 3.95) * (k < 6.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour *= (1 - 0.18 * paintkit.step(1.36, 1.08, socket))[..., None]
    # Fleshy lips: a pale roll over the mouth, set off by a line; the cleft; a nostril.
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    roll = lip + np.interp(d, [0.0, 1.8, 3.3], [0.62, 0.66, 0.15])
    colour = paintkit.mix(colour, {"adult": (246, 164, 208), "male": (92, 158, 250), "young": (236, 222, 206)}[form], 0.8 * (d < 3.2) * (y > lip) * (y < roll))
    colour *= (1 - 0.16 * (d < 3.3) * (np.abs(y - roll - 0.1) < 0.11))[..., None]
    colour = paintkit.mix(colour, (50, 48, 76), 0.75 * (d > 0.3) * (d < MOUTH_CORNER + 0.4) * (y > lip - np.where(d > MOUTH_CORNER, 0.14, 0.6)) * (y < lip + 0.09))
    return paintkit.mix(colour, (40, 60, 90), 0.55 * (np.hypot((d - 4.0) / 1.2, y - 3.15) < 0.22))


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip, chin, throat = {"adult": ((244, 150, 204), (70, 186, 232), (255, 138, 208)), "male": ((104, 160, 250), (44, 128, 248), (176, 132, 255)),
                         "young": ((220, 226, 232), (150, 214, 246), (112, 208, 255))}[form]
    colour = paintkit.ramp(k, [1.0, 1.55, 1.7, 3.0, 4.0], [lip, lip, chin, chin, throat])
    colour = paintkit.mix(colour, throat, paintkit.step(1.6, 2.4, d) * (k > 1.5))
    colour *= (1 - 0.12 * (np.abs(k - 1.6) < 0.12) * (d > 0.5))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (70, 66, 96), 0.5 * (k < 1.10) * (d > 0.4)) * np.where(d < 0.4, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A blue-green iris with a fine warm ring round a dark pupil that sits a little forward; one highlight. The young have a white ring."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    outer = {"adult": [(214, 132, 200), (120, 196, 206), (60, 170, 200)], "male": [(120, 130, 240), (70, 160, 240), (48, 120, 236)], "young": [(190, 220, 238), (150, 206, 214), (120, 150, 150)]}[form]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], outer)
    colour = np.where((radius < 0.74)[..., None], np.array({"adult": (82, 214, 214), "male": (120, 214, 250), "young": (240, 248, 250)}[form], float), colour)
    pupil = np.hypot(a + 0.08, b + 0.05) / EYE["radius"]
    colour = np.where((pupil < (0.55 if form == "young" else 0.50))[..., None], np.array({"adult": (244, 176, 130), "male": (232, 170, 150), "young": (236, 240, 236)}[form], float), colour)
    colour = np.where((pupil < (0.44 if form == "young" else 0.38))[..., None], np.array((14, 16, 26), float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.36), np.abs(b - 0.36)) < 0.15)[..., None], np.array((246, 252, 250), float), colour)
    return colour, radius <= 1.03


THIN = 0.115  # half the width of a ray one texel thick


def paint_dorsal(form, m, d, y):
    """Pink with a blue edge and a clear greenish margin; in the young thin and brownish, with the black spot."""
    along = m.along
    if form == "adult":
        colour = paintkit.ramp(along, [0.0, 0.10, 0.18, 0.44, 0.50, 0.55, 0.60, 0.80, 0.86, 1.0],
                               [(120, 128, 66), (176, 110, 80), (228, 82, 112), (232, 84, 128), (120, 62, 140), (44, 92, 206), (48, 146, 240), (56, 172, 238), (150, 214, 130), (190, 224, 120)])
    elif form == "male":
        colour = paintkit.ramp(along, [0.0, 0.12, 0.42, 0.48, 0.55, 0.62, 0.90, 1.0],
                               [(40, 70, 180), (92, 52, 160), (196, 62, 142), (150, 54, 150), (34, 62, 200), (36, 118, 246), (52, 142, 250), (90, 178, 250)])
    else:
        colour = paintkit.ramp(along, [0.0, 0.30, 0.62, 0.70, 0.86, 1.0], [(170, 140, 70), (206, 146, 92), (222, 140, 96), (228, 196, 160), (150, 200, 216), (176, 214, 214)])
    number = m.cell + m.across
    colour = colour * (1 + 0.06 * (paintkit.noise(number * 2.2, along * 5, 7) - 0.5) - 0.14 * paintkit.step(0.12, 0.0, along))[..., None]
    colour = paintkit.mix(colour, (110, 70, 110) if form != "young" else (150, 110, 90), 0.24 * (m.ray < THIN))
    if form == "young":
        spot = np.hypot((d - 54.2) / 2.2, (y - top(53.5) - 1.0) / 1.9)
        colour = paintkit.mix(colour, (150, 220, 246), 0.9 * paintkit.step(1.65, 1.40, spot))
        colour = paintkit.mix(colour, (24, 24, 36), paintkit.step(1.12, 0.92, spot))
    notch = np.interp(number, [0, 7.5, 9], [0.10, 0.08, 0.03])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m, d, y):
    if form == "adult":
        colour = paintkit.ramp(m.along, [0.0, 0.08, 0.44, 0.52, 0.58, 0.80, 0.87, 1.0],
                               [(190, 110, 150), (240, 104, 138), (244, 100, 132), (150, 80, 160), (44, 134, 236), (62, 184, 238), (156, 220, 140), (196, 230, 130)])
    elif form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.08, 0.32, 0.40, 0.50, 0.90, 1.0],
                               [(140, 70, 170), (226, 84, 134), (220, 84, 140), (96, 64, 180), (38, 112, 244), (52, 144, 250), (96, 184, 250)])
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.12, 0.30, 0.40, 0.75, 1.0], [(150, 214, 246), (226, 150, 176), (232, 156, 176), (178, 214, 226), (196, 226, 200), (206, 230, 214)])
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = paintkit.mix(colour, (120, 84, 130), 0.22 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def caudal_map(p, q, rays):
    """The strips between the outermost rays are so skewed that they also claim single texels in the middle
    of the fin. So the middle strips are asked first."""
    every, middle = paintkit.FinMap(p, q, rays), paintkit.FinMap(p, q, rays[2:-2])
    known = middle.inside
    every.cell[known] = middle.cell[known] + 2
    for value in ("across", "along", "gap"):
        getattr(every, value)[known] = getattr(middle, value)[known]
    every.position = (every.cell + every.across) / (every.count - 1)
    return every


def paint_caudal(form, m, d, y):
    """The moon: a yellow field with a round front edge between two lobes, which are pink inside a blue rim."""
    outer = np.abs(m.position - 0.5) * 2
    streak = paintkit.noise(m.position * 34, m.along * 4, 12) - 0.5
    if form == "young":
        colour = paintkit.ramp(outer, [0.0, 0.5, 0.8, 1.0], [(182, 218, 232), (150, 206, 238), (84, 164, 240), (64, 140, 236)])
        colour = paintkit.mix(colour, (112, 190, 240), 0.8 * paintkit.step(0.35, 0.0, m.along))
        colour = colour * (1 + 0.08 * streak)[..., None]
        return paintkit.mix(colour, (96, 150, 196), 0.34 * (m.ray < THIN))
    lobe, rim = ((214, 80, 138), (48, 146, 240)) if form == "adult" else ((190, 74, 170), (38, 124, 250))
    colour = paintkit.mix(np.broadcast_to(np.array(LOOK[form]["stalk"], float), (*outer.shape, 3)), lobe, paintkit.step(0.05, 0.40, m.along))
    colour = colour * (1 + 0.10 * streak)[..., None]
    colour = paintkit.mix(colour, (124, 66, 150), 0.25 * (m.ray < THIN))
    # the upper and lower rim of the fin, broadening towards the points
    colour = paintkit.mix(colour, rim, paintkit.step(0.03, 0.07, outer - np.interp(m.along, [0.0, 0.5, 1.0], [0.84, 0.80, 0.84])))
    # the field: `into` is how far a texel lies inside it, in hundredths of the length
    limit = np.interp(d, [80, 81.2, 81.8, 82.8, 84.2, 87, 90, 94, 100], [-3, 0.0, 1.7, 3.0, 3.8, 4.25, 4.65, 5.3, 6.4])
    into = np.minimum(limit - np.abs(y), (d - 81.0) * 1.2)
    colour = paintkit.mix(colour, rim, 0.85 * paintkit.step(-0.62, -0.40, into) * paintkit.step(83.0, 85.0, d))
    yellow = paintkit.ramp(d, [81, 84, 90, 95], [(222, 214, 60), (252, 236, 40), (255, 240, 44), (250, 240, 96)]) * (1 + 0.07 * streak)[..., None]
    yellow = paintkit.mix(yellow, (206, 186, 30), 0.45 * (m.ray < THIN))
    return paintkit.mix(colour, yellow, paintkit.step(-0.12, 0.14, into))


def paint_pectoral(form, m, p, q):
    """A long pink patch from the base almost to the tip, framed in blue; the lower rays are blue."""
    if form == "young":
        colour = paintkit.ramp(m.along, [0.0, 0.2, 1.0], [(150, 208, 236), (196, 226, 236), (184, 216, 232)])
        colour = paintkit.mix(colour, (150, 190, 214), 0.45 * (m.ray < THIN))
        slit = (m.along > 0.45) & (m.along < 0.90) & (m.ray > 0.36)
        return colour, m.inside & (m.along <= 0.97) & ~slit
    dark, light, patch = ((26, 74, 206), (52, 176, 242), (250, 92, 132)) if form == "adult" else ((22, 48, 190), (44, 142, 250), (234, 84, 166))
    colour = paintkit.ramp(m.position, [0.0, 0.10, 0.30, 1.0], [light, light, dark, light])
    colour = paintkit.mix(colour, dark, 0.8 * paintkit.step(0.72, 0.88, m.along) * paintkit.step(0.10, 0.18, m.position))
    colour = paintkit.mix(colour, light, 0.9 * paintkit.step(0.93, 0.97, m.along))
    colour = paintkit.mix(colour, (120, 190, 244), 0.35 * (m.ray < THIN))
    # the patch follows the upper rays: a spindle about the line from the base to just below the tip
    a, b = np.array([1.0, 0.30]), np.array([11.2, 2.15])
    along = np.clip(((p - a[0]) * (b - a)[0] + (q - a[1]) * (b - a)[1]) / np.sum((b - a) ** 2), 0, 1)
    away = np.hypot(p - a[0] - along * (b - a)[0], q - a[1] - along * (b - a)[1])
    inside = np.interp(along, [0, 0.12, 0.45, 0.75, 1.0], [0.55, 0.95, 1.35, 1.15, 0.42]) - away
    tone = paintkit.mix(np.broadcast_to(np.array(patch, float), colour.shape), (255, 160, 60), 0.85 * paintkit.step(0.74, 0.92, along))
    tone = paintkit.mix(tone, (226, 60, 110), 0.22 * (m.ray < THIN))
    colour = paintkit.mix(colour, tone, paintkit.step(-0.08, 0.14, inside))
    return colour, m.inside & (m.along <= 1 - 0.04 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m, p, q):
    colour = {"adult": [(214, 150, 200), (150, 206, 236), (110, 196, 240)], "male": [(90, 120, 238), (64, 140, 248), (70, 170, 252)], "young": [(180, 226, 246), (200, 230, 242), (196, 222, 236)]}[form]
    colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], colour)
    colour = paintkit.mix(colour, (96, 130, 190), 0.35 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
MOUTH = {"adult": (128, 72, 104), "male": (74, 66, 132), "young": (160, 110, 116)}


def shrink(colour, mask, cut):
    """The skin at 1 / FAR_SHRINK of its size: each texel is the mean of those it stands for. Returns it at the corner of the picture."""
    n = FAR_SHRINK
    rows, columns = HEIGHT // n, WIDTH // n
    blocks = lambda a: a[:rows * n, :columns * n].reshape(rows, n, columns, n, *a.shape[2:]).sum(axis=(1, 3))
    whole, weight = blocks(mask.astype(float)), blocks((mask & ~cut).astype(float))
    return blocks(colour * (mask & ~cut)[..., None]) / np.maximum(weight, 1)[..., None], (weight > 0) & (weight >= 0.45 * whole)


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, places = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    cut = tail_cut(form, places) & skin
    colour[skin] = paint_skin(form, skin, places)[skin]
    alpha |= skin
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = MOUTH[form], True
    small, small_mask = shrink(np.clip(paint_skin(form, skin, places, blend=True), 0, 255), skin, cut)
    rows, columns = np.nonzero(small_mask)
    x, y = LAYOUT["far"]
    colour[rows + y, columns + x], alpha[rows + y, columns + x] = small[rows, columns], True
    _, every = shrink(colour, skin, np.zeros_like(skin))
    far, gone = np.zeros_like(skin), np.zeros_like(skin)
    far[y:y + every.shape[0], x:x + every.shape[1]] = every[:HEIGHT - y, :WIDTH - x]
    gone[y:y + every.shape[0], x:x + every.shape[1]] = (every & ~small_mask)[:HEIGHT - y, :WIDTH - x]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for away, whole in ((cut, skin), (gone, far)):      # what is cut away stays clear, and so does the margin beside it
        alpha &= ~(away | paintkit.grow(away, 3) & ~whole)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(p, q, parts[name].rays), p, q)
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
    """Both pectoral fins beat up and down together: `swing` is how far they stand out from the flank,
    `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes backwards on the
    way down and on the way up."""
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

    def fold(clip, height, below):
        """Lowers the dorsal and anal fins to the given shares of their height. Shrinking also flattens the slope of
        the hind part's base; a turn about its hind end brings the front end back up to where the two parts meet."""
        clip.hold("dorsal_fin_1", "scale", (1, height, 1))
        clip.hold("dorsal_fin_2", "scale", (1, height, 1))
        base, length = float(top(JOINTS[0])), DORSAL_END - JOINTS[0]
        rise = height * (base - DORSAL_2_PIVOT[1])
        wanted = DORSAL_1_PIVOT[1] + height * (base - DORSAL_1_PIVOT[1]) - DORSAL_2_PIVOT[1]
        turn = np.arcsin(wanted / np.hypot(length, rise)) - np.arctan2(rise, length)
        middle = rise + height * 2.4   # half way up the cut
        clip.hold("dorsal_fin_2", "rotation", (-np.degrees(turn), 0, 0))
        clip.hold("dorsal_fin_2", "position", (0, 0, (-length * (1 - np.cos(turn)) - middle * np.sin(turn)) * UNIT))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: small strokes of the pectoral fins, one a little after the other; the tail sways, the fish breathes.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 5.0, 150)])
    paddle(idle, 5, 46, 20, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    fold(idle, 0.85, 0.95)
    clips["idle"] = idle

    # Cruising: the fish rows. Three strong strokes of the pectoral fins a second lift it a hair each time; the
    # body stays almost straight and the folded tail only trails.
    swim = animkit.Clip(1.0, 42)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.2, 60), ("tail", 2.2, 115), ("caudal_fin", 4.0, 175)], cycles=2)
    paddle(swim, 3, 62, 48, 26)
    swim.track("root", "position", lambda phase: (0, -0.018 * animkit.sine(phase, 3, 60), 0))
    swim.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 3, 150), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.55, 0.72)
    clips["swim"] = swim

    # Fleeing: now the tail drives it; the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 11.0, 55), ("tail", 16.0, 115), ("caudal_fin", 19.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.08, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 9, sign * 6))
    fold(dart, 0.22, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (GROUND + half_width(28)) * UNIT + 0.20 * max(0.0, -curl(phase)) + 0.07 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.10, -0.05, 1), (-0.1, 1, 0)))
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


def far_island(model):
    """The texels of the small skin."""
    skin, _ = paintkit.bake(model.faces(), "skin", WIDTH, HEIGHT)
    _, small = shrink(np.zeros((HEIGHT, WIDTH, 3)), skin, np.zeros_like(skin))
    rows, columns = np.nonzero(small)
    assert rows.max() + LAYOUT["far"][1] + 2 < HEIGHT and columns.max() + LAYOUT["far"][0] + 2 < WIDTH, "the small skin leaves the texture"
    mask = np.zeros((HEIGHT, WIDTH), bool)
    mask[rows + LAYOUT["far"][1], columns + LAYOUT["far"][0]] = True
    return paintkit.grow(mask, 1)


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT) + far_island(model)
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
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    else:
        check_layout(fish)
    for look, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(look, fish, fin_parts)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", to_units(fish).json(bounds=(1, 1, 0.05)))
