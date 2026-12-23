"""Klunzinger's wrasse (Thalassoma rueppellii): model, texture and animations.

    python tools/species/klunzingers_wrasse.py            writes the three asset files
    python tools/species/klunzingers_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to the
tips of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.1. The outline is measured from photographs of living fish seen from
the side, the spread fins from a freshly caught one; fin counts are the usual ones (D VIII,13; A III,11).

The sexes look alike, so there is one texture. The narrow bars of the flank would flicker once a pixel of
the screen covers more than half a bar, so the version seen from afar has a small, evenly blended skin of
its own on the same texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "klunzingers_wrasse"
WIDTH, HEIGHT = 512, 256
DENSITY = 240       # texels per unit: a texel is about a quarter of a millimetre of fish
FAR_SHRINK = 3      # so many texels of the skin become one of the skin seen from afar
EYE_DENSITY = 330
LENGTH = 1.92
AXIS = 0.323        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.347, 0.298, 0.022),
    (0.04, 0.378, 0.277, 0.038),
    (0.08, 0.407, 0.255, 0.052),
    (0.16, 0.450, 0.219, 0.074),
    (0.26, 0.492, 0.180, 0.092),
    (0.36, 0.523, 0.147, 0.103),
    (0.46, 0.542, 0.122, 0.109),
    (0.58, 0.554, 0.106, 0.111),
    (0.72, 0.555, 0.100, 0.110),
    (0.86, 0.545, 0.104, 0.105),
    (1.00, 0.523, 0.120, 0.096),
    (1.14, 0.492, 0.147, 0.082),
    (1.28, 0.456, 0.183, 0.064),
    (1.40, 0.430, 0.212, 0.049),
    (1.48, 0.421, 0.225, 0.040),
    (1.54, 0.421, 0.226, 0.033),
    (1.62, 0.427, 0.220, 0.022),
])
MOUTH_CORNER = 0.085
JOINTS = (0.92, 1.29, 1.54)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Compressed, but full and round: seven facets a side.
BODY_SHAPE = [(0.42, 0.040), (0.77, 0.150), (0.97, 0.315), (1.00, 0.50), (0.88, 0.725), (0.54, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = np.array((0.0, 0.0, 0.0, 0.003, 0.009, 0.012, 0.008, 0.0))  # how far the gill cover stands out from the shoulder; on the nape there is no edge


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down a little."""
    return 0.322 - d * (0.322 - 0.302) / MOUTH_CORNER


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
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])


def caudal_tip(spread):
    """Where the ray at this place ends, from 1 at the upper edge of the tail fin to -1 at the lower one: a short fan between two long points."""
    size = abs(spread)
    return float(np.interp(size, [0, 0.30, 0.58, 0.72, 0.86, 1.0], [1.758, 1.762, 1.782, 1.812, 1.866, LENGTH])), AXIS + 0.158 * np.sign(spread) * size ** 0.95


def caudal_rays():
    return [((1.574 - 0.016 * t * t, AXIS + 0.0987 * t), caudal_tip(t)) for t in np.linspace(-1, 1, 15)]


# The rear edge of the gill cover: furthest back above the pectoral fin, from there it slants far forward to the throat.
GILL_SWEEP = [0.40, 0.41, 0.43, 0.452, 0.464, 0.428, 0.355, 0.325]


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.040), (0.80, 0.16), (0.98, 0.36), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.42, 0.038), (0.77, 0.145), (0.965, 0.290), (1.0, 0.48), (0.89, 0.725), (0.55, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), -0.003 * (STEP > 0)], axis=1)
    # The tail fin is the end of the skin and not a sheet of its own: the stalk runs out thin to the tips of its rays.
    # So there is no edge where the one ends and the other begins, neither in colour nor in shade.
    fan = section(JOINTS[2], TAIL_SHAPE)
    fan[:] = [(0, y, z(d)) for d, y in (caudal_tip(1 - 2 * share) for share in (0.0, *(fy for _, fy in TAIL_SHAPE), 1.0))]
    return [
        snout(0.004, (0.010, 0.3465), (0.019, 0.340), 0.333),
        corner,
        section(0.145, [(0.42, 0.036), (0.79, 0.135), (0.97, 0.215), (1.0, 0.50), (0.87, 0.745), (0.52, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([0.275, 0.275, 0.275, 0.275, 0.275, 0.27, 0.25, 0.235], [(0.41, 0.032), (0.77, 0.120), (0.965, 0.205), (1.0, 0.46), (0.89, 0.725), (0.54, 0.94)]),
        gill,
        shoulder,
        section([0.60, 0.60, 0.60, 0.61, 0.61, 0.60, 0.56, 0.54], BODY_SHAPE),
        section([0.77, 0.77, 0.77, 0.77, 0.77, 0.77, 0.76, 0.75], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.10, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(1.42, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 8, 10, 12
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=0.206, y=0.383, radius=0.040)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "far": (346, 196), "pectoral": (302, 140), "jaw": (390, 140), "eye": (416, 140),
          "mouth": (448, 140), "pelvic": (448, 154),
          "dorsal": (2, 138), "anal": (2, 208)}
PATCH = 6  # side of the plain patches for the inside of the mouth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 0.52, 1.40, 0.90, 1.37
DORSAL_RAYS = 21                # VIII,13
DORSAL_SPLIT = 8                # the first soft ray ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 8, 13, 18, 20], [0.050, 0.068, 0.080, 0.090, 0.098, 0.104, 0.104, 0.092])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 8, 20], [38, 44, 66])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.03, ANAL_START + 0.06], np.linspace(ANAL_START + 0.10, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 5, 9, 12, 13], [0.034, 0.056, 0.074, 0.088, 0.096, 0.096, 0.090, 0.082])
    anal = lean(bases, lengths, np.linspace(38, 66, 14), down=True)

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # pointed wing: its upper rays are the longest, as in every fish that rows with it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.7, 0.9, 1], [0.105, 0.150, 0.205, 0.265, 0.308, 0.318, 0.300])
        angle = np.radians(-6 + 21 * t)
        base = np.array([0.006 * t, 0.028 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.150, 0.034), (0.168, 0.018), (0.150, 0.001), (0.128, -0.014), (0.104, -0.025), (0.080, -0.032)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.016, -0.016, 6), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, DORSAL_SPLIT, 12, 16, 20], pad=0.010, embed=0.035),
        "anal": Fin(anal, [0, 3, 8, 13], pad=0.010, embed=0.035),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], pad=0.010, embed=0.02),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.010, embed=0.03),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.101, 0.262, z(0.495)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.40, -0.14, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.026, 0.126, z(0.53)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.36, 0.92], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base and pivot at its hind end; they fold
# by shrinking towards it.
DORSAL_1_PIVOT = (0, 0.535, z(0.72))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.015, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.015, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.32, 0))
    body = model.bone("body", "root", (0, 0.32, z(0.66)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.295, z(0.095)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.40, z(0.04)), island="mouth")
        elif i == GILL_RING:            # the step under the edge of the gill cover: the pattern beside it runs on over it
            mesh.add(points, [uv + corner for uv in flat], outward=(side, 0, 1), island="skin", mirrored=True)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It narrows just enough to stay under the skin in front at a bend of 20 degrees: the steeper it is, the more its
    # shade differs from that skin and shows as a line.
    for index, mesh, depth, narrow, lower in ((FIRST_REAR, rear, 0.0495, 0.893, 0.93), (FIRST_TAIL, tail, 0.0295, 0.893, 0.94), (FIRST_CAUDAL, caudal, 0.0157, 0.893, 0.96)):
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
    def jaw_ring(d, scale=1.0, tongue=0.008):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0015, z(d)), *below]
    chin = Loft([jaw_ring(0.002, tongue=0.002), jaw_ring(MOUTH_CORNER + 0.003, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.30, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.008) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.62, a, 0.011) for a in angles]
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
                  mouth=1, lip=WIDEST, eye=[eye_point(EYE["radius"], a, -0.005)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

GREEN, YELLOW_GREEN, TEAL = (136, 234, 104), (170, 230, 96), (56, 156, 140)
MAGENTA, PURPLE, RED = (250, 78, 158), (188, 110, 207), (252, 46, 100)
BAR = 0.0392                        # one bar and one gap: a row of scales
BARS_FROM, BARS_TO = 0.47, 1.36
STRIPE = 0.319                      # height of the red stripe, which runs level into the middle of the tail stalk
STRIPE_HALF = ([0.50, 0.58, 0.70, 1.00, 1.30, 1.46, 1.55], [0.003, 0.011, 0.0175, 0.0185, 0.016, 0.012, 0.004])

# The green bands of the head, drawn on magenta: measured on two photographs.
SNOUT = [(0.112, 0.430), (0.085, 0.410), (0.068, 0.385), (0.063, 0.355), (0.069, 0.322), (0.085, 0.300)]   # green in front of this line
BANDS = [
    # snout, below the eye, over the cheek and down to the gill cover edge
    [(0.080, 0.306), (0.120, 0.335), (0.165, 0.347), (0.206, 0.346), (0.240, 0.345), (0.285, 0.334), (0.330, 0.322), (0.366, 0.300), (0.386, 0.268), (0.398, 0.232)],
    # from the eye back, down along the gill cover edge
    [(0.236, 0.384), (0.290, 0.389), (0.340, 0.397), (0.380, 0.388), (0.416, 0.374), (0.434, 0.340), (0.440, 0.290)],
    # over the eye and up the nape
    [(0.080, 0.388), (0.120, 0.394), (0.165, 0.406), (0.205, 0.425), (0.240, 0.429), (0.285, 0.429), (0.330, 0.441), (0.370, 0.453), (0.425, 0.466), (0.480, 0.476)],
    # its branch, which bends down behind the head and is the first bar of the trunk
    [(0.350, 0.447), (0.395, 0.432), (0.445, 0.424), (0.478, 0.380), (0.488, 0.320), (0.490, 0.292)],
    # the arc on the lower cheek
    [(0.200, 0.212), (0.158, 0.240), (0.138, 0.270), (0.152, 0.294), (0.205, 0.300), (0.262, 0.286), (0.305, 0.256), (0.330, 0.222), (0.350, 0.182)],
    # and the short one inside it
    [(0.212, 0.254), (0.248, 0.246), (0.280, 0.214), (0.304, 0.176)],
]
PREOPERCLE = [(0.352, 0.40), (0.362, 0.35), (0.355, 0.29), (0.330, 0.245), (0.285, 0.215)]  # its edge, down and forward

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.84, 0.90, 0.97, 1.03, 1.03, 1.0, 0.96, 0.97, 0.97])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def bar_phase(d, y):
    """Position within the bars, which lean forward at the shoulder and stand upright further back; none is quite straight."""
    slant = np.interp(d, [0.47, 0.90], [0.26, 0.02])
    wobble = 0.007 * (paintkit.noise(y * 26, d * 5, 21) - 0.5)
    return (d + slant * (y - STRIPE) + wobble - BARS_FROM) / BAR


def trunk(d, y, h, t, blend):
    """Bars of purple on green from the back to the red stripe, their ends fading out below it, over a pale blue-green belly.
    With `blend` the bars melt into each other, as they do from afar."""
    phase = bar_phase(d, y)
    wave = np.cos(2 * np.pi * phase)                    # 1 in the middle of a purple bar
    # Near the dorsal fin the bars bend aside, break up and join into a loose net; the gaps get narrower there.
    net = paintkit.step(0.200, 0.135, t) * paintkit.step(0.49, 0.58, d)
    bent = np.cos(2 * np.pi * (phase + net * 0.75 * (paintkit.noise(phase * 0.7, t * 13, 31) - 0.5)))
    bridges = net * paintkit.step(0.60, 0.76, paintkit.noise(phase * 1.0 + 40, t * 24, 33))
    ground = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.50, 0.62, 0.76, 0.90, 1.0],
                           [(150, 196, 80), (152, 206, 98), (146, 214, 112), (158, 230, 146), (186, 246, 204), (192, 244, 236), (184, 236, 246), (206, 242, 248)])
    # the green cools towards the tail
    ground = paintkit.mix(ground, (128, 218, 158), 0.45 * paintkit.step(1.05, 1.45, d) * paintkit.step(0.55, 0.40, h))
    purple = paintkit.ramp(h, [0.0, 0.20, 0.42, 0.56, 0.80], [(146, 84, 172), PURPLE, (200, 104, 194), (230, 88, 154), (206, 150, 214)])
    width = np.interp(h, [0.15, 0.45, 0.60, 0.74], [0.14, 0.02, -0.12, -1.2]) + 0.22 * net
    bars = paintkit.step(-0.50, 0.50, bent + width + 1.1 * bridges)
    if blend:
        bars = 0.84 * paintkit.step(-1.5, 1.5, width + 0.3 * net) + 0.16 * paintkit.step(-0.5, 0.5, wave + width)
    strength = np.interp(h, [0.0, 0.55, 0.62, 0.74], [0.96, 0.92, 0.66, 0.0]) * paintkit.step(BARS_TO + 0.05, BARS_TO - 0.10, d + 0.10 * (h > 0.12) * (h < 0.5))
    colour = paintkit.mix(ground, purple, bars * strength)
    if blend:   # the mean of purple and green is a dull brown; the eye sees more purple above and more green below
        melted = paintkit.ramp(h, [0.02, 0.24, 0.40, 0.54], [(170, 142, 164), (178, 142, 180), (154, 184, 156), (140, 214, 142)])
        within = strength * paintkit.step(0.62, 0.52, h)
        colour = paintkit.mix(colour, melted * (1 - 0.10 * wave)[..., None], 0.92 * within)

    # the red stripe: its edge bulges where a bar crosses it
    half = np.interp(d, *STRIPE_HALF) + 0.0032 * wave * (0 if blend else 1) * paintkit.step(0.55, 0.7, d)
    away = np.abs(y - STRIPE)
    stripe = paintkit.step(half + 0.004, half - 0.002, away) * paintkit.step(0.52, 0.66, d)
    tone = paintkit.ramp(d, [0.55, 0.75, 1.38, 1.55], [(232, 66, 140), RED, (240, 44, 104), (190, 70, 176)])
    colour = paintkit.mix(colour, tone, stripe)

    # a fainter pink stripe low on the flank, and the oblique mark below the pectoral fin
    low = np.interp(d, [0.50, 0.70, 1.00, 1.30], [0.200, 0.180, 0.188, 0.222])
    colour = paintkit.mix(colour, (240, 132, 184), 0.62 * paintkit.step(0.014, 0.006, np.abs(y - low)) * paintkit.step(0.54, 0.64, d) * paintkit.step(1.26, 1.0, d))
    mark, _ = paintkit.segment_distance(d, y, (0.468, 0.236), (0.556, 0.142))
    colour = paintkit.mix(colour, (232, 110, 172), 0.75 * paintkit.step(0.0125, 0.0050, mark))
    # purple along the base of the anal fin
    colour = paintkit.mix(colour, (214, 124, 200), 0.85 * paintkit.step(0.930, 0.955, h) * paintkit.step(0.84, 0.92, d) * paintkit.step(1.42, 1.34, d))

    # On the stalk the edges of the tail fin begin: magenta inside, yellow outside.
    edge = np.minimum(h, 1 - h)
    behind = paintkit.step(1.30, 1.44, d)
    colour = paintkit.mix(colour, paintkit.ramp(d, [1.32, 1.42, 1.54], [(196, 112, 204), (222, 84, 172), (242, 58, 120)]), 0.95 * behind * paintkit.step(0.075, 0.10, edge) * paintkit.step(0.225, 0.19, edge))
    return paintkit.mix(colour, (214, 226, 76), 0.9 * paintkit.step(1.36, 1.46, d) * paintkit.step(0.095, 0.07, edge))


def head(d, y, h, t):
    """Magenta, wound round with green bands that have a thin darker edge."""
    colour = paintkit.ramp(d + 0.35 * (y - 0.30), [0.06, 0.24, 0.40, 0.50], [(250, 66, 122), MAGENTA, (226, 74, 172), PURPLE])
    colour = paintkit.mix(colour, (184, 92, 184), 0.8 * paintkit.step(0.40, 0.50, y))
    # the steep side of the head gets half the light of the crown or less: a lighter pink there still reads as pink
    colour = paintkit.mix(colour, paintkit.ramp(d, [0.06, 0.24, 0.46], [(255, 132, 188), (255, 138, 206), (252, 146, 224)]), 0.95 * paintkit.step(0.20, 0.32, t))
    near = np.full(d.shape, np.inf)
    # a gentle unsteadiness, so that the bands look grown and not drawn with a compass
    sway = 0.0085 * (paintkit.noise(d * 34, y * 34, 23) - 0.5)
    for index, band in enumerate(BANDS):
        away, along = paintkit.polyline_distance(d + 0.5 * sway, y + sway, band)
        thick = (0.0095, 0.0100, 0.0105, 0.0105, 0.0090, 0.0070)[index] * (0.90 + 0.35 * paintkit.noise(along * 11, index * 7.0 + d * 0, 17))
        near = np.minimum(near, away - thick)
    # the snout, and the crown between the eyes, joined to the green back; a magenta bridge crosses in front of the crown
    limit = np.interp(y, [p[1] for p in SNOUT[::-1]], [p[0] for p in SNOUT[::-1]])
    near = np.minimum(near, d - limit)
    crown = np.interp(d, [0.10, 0.112, 0.120, 0.140, 0.150, 0.175, 0.25, 0.34, 0.48, 0.60], [0.22, 0.10, -0.05, -0.05, 0.06, 0.125, 0.120, 0.080, 0.050, 0.045])
    near = np.minimum(near, (t - crown) * 0.30 + 0.005 * (paintkit.noise(d * 45, t * 0, 19) - 0.5))
    green = paintkit.ramp(y, [0.18, 0.30, 0.42, 0.52], [(128, 236, 164), GREEN, YELLOW_GREEN, (140, 204, 92)])
    green = paintkit.mix(green, (206, 226, 96), 0.65 * paintkit.step(0.09, 0.03, d))
    colour = paintkit.mix(colour, TEAL, 0.28 * paintkit.step(0.0062, 0.0030, near))
    return paintkit.mix(colour, green, paintkit.step(0.0020, -0.0010, near))


def scales(d, xs, ys):
    """Large scales, one row to a bar: a soft rim and a little chance."""
    size = BAR * DENSITY
    rows = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (size * 0.82)
    row = np.floor(rows)
    along = (d - BARS_FROM) / BAR + 0.5 * (row % 2)
    column = np.floor(along)
    rim = paintkit.step(0.44, 0.62, np.hypot(along - column - 0.36, (rows - row - 0.5) * 0.98))
    return rim, paintkit.cell_random(column, row, 5)


def paint_skin(mask, attrs, blend=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    colour = trunk(d, y, h, t, blend)
    rim, chance = scales(d, xs, ys)
    colour *= (1.01 - 0.05 * rim * paintkit.step(0.10, 0.25, h) + 0.05 * (chance - 0.5))[..., None]
    front = head(d, y, h, t)
    # the pattern of the head runs on over the shoulder and gives way to the bars; the breast behind the gill cover is pale
    # They meet in the middle of a purple bar.
    onto = (bar_phase(d, y) < 1) * paintkit.step(0.282, 0.304, y)
    colour = paintkit.mix(colour, front, np.where(ring <= GILL_RING, 1.0, onto))
    # the back is green under the fin, too: a narrow strip that goes on from the crown
    colour = paintkit.mix(colour, (142, 208, 90), 0.90 * (t < np.interp(d, [0.44, 0.60, 1.2, 1.4], [0.055, 0.020, 0.018, 0.0])) * (d >= 0.44))
    colour *= (1 + 0.04 * (paintkit.noise(d * 9, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.014) * (d > DORSAL_START) * paintkit.step(1.35, 1.15, d) - 0.10 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END + 0.02))[..., None]
    # behind the stalk the skin is the tail fin, and the green runs out softly into its clear middle
    fan = caudal_map(d, y, np.array(caudal_rays()))
    fin, _ = paintkit.bleed(paint_caudal(fan), fan.inside, 6)
    into = paintkit.step(JOINTS[2], JOINTS[2] + 0.09, d)
    colour = paintkit.mix(colour, fin, into * into * (3 - 2 * into))
    # shadow under the edge of the gill cover, on the skin behind it only
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * paintkit.step(3.0, 4.0, k) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], relief(colour, d, y, k, ring, t), colour)


def relief(colour, d, y, k, ring, t):
    """Form of the head: the cheek bulges below and behind the eye and falls away to the edge of the
    preopercle and of the gill cover; the socket, the lips, the nostril."""
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead, lateral = d < edge_d, (y < 0.40) & (y > 0.21)
    colour = colour * (1 + 0.05 * np.clip(1 - np.hypot(d - 0.27, (y - 0.30) * 1.2) / 0.08, 0, 1) - 0.06 * lateral * ahead * paintkit.step(0.024, 0.003, edge))[..., None]
    colour *= (1 - 0.06 * lateral * (edge < 0.0032))[..., None]
    # the free edge of the gill cover: a pale membrane, then the crease
    behind = (k > 3.4) * (k < 6.8)
    colour *= (1 - 0.14 * paintkit.step(GILL_RING - 0.30, GILL_RING - 0.10, ring) * behind)[..., None]
    colour = paintkit.mix(colour, (186, 236, 226), 0.60 * (ring > GILL_RING - 0.055) * behind)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour *= (1 - 0.20 * paintkit.step(1.38, 1.05, socket))[..., None]
    # Fleshy lips: a pale roll over the mouth, set off by a line; the cleft; a nostril.
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    roll = lip + np.interp(d, [0.0, 0.05, 0.095], [0.013, 0.014, 0.003])
    colour = paintkit.mix(colour, (232, 240, 200), 0.75 * (d < 0.092) * (y > lip) * (y < roll))
    colour *= (1 - 0.20 * (d < 0.095) * (np.abs(y - roll - 0.002) < 0.0024))[..., None]
    colour = paintkit.mix(colour, (72, 66, 62), 0.75 * (d > 0.006) * (d < MOUTH_CORNER + 0.008) * (y > lip - np.where(d > MOUTH_CORNER, 0.003, 0.012)) * (y < lip + 0.0018))
    return paintkit.mix(colour, (52, 74, 60), 0.6 * (np.hypot((d - 0.136) / 1.2, y - 0.398) < 0.0052))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], [(214, 240, 234), (188, 232, 206), (184, 236, 226), (206, 242, 244)])
    colour = paintkit.mix(colour, (242, 88, 146), 0.75 * paintkit.step(0.062, 0.078, d) * (k < 3.2) * (k > 1.35))
    colour *= (1 - 0.10 * (np.abs(k - 1.55) < 0.12) * (d > 0.012))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (110, 120, 116), 0.5 * (k < 1.10) * (d > 0.008)) * np.where(d < 0.010, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(attrs):
    """Turquoise and green round a pale ring and a dark pupil that sits a little forward; one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.1, 0.6, 1.0], [(150, 232, 168), (86, 206, 164), (44, 158, 168), (34, 122, 168)])
    colour = np.where((radius > 0.88)[..., None], np.array((44, 120, 104), float), colour)
    pupil = np.hypot(a + 0.0015, b + 0.001) / EYE["radius"]
    colour = np.where((pupil < 0.54)[..., None], np.array((200, 230, 164), float), colour)
    colour = np.where((pupil < 0.42)[..., None], np.array((14, 18, 22), float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.0085), np.abs(b - 0.0085)) < 0.0034)[..., None], np.array((246, 252, 250), float), colour)
    return colour, radius <= 1.03


THIN = 0.0024  # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < THIN
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < THIN) & (fin_map.along > branch) & fin_map.inside
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(m):
    """Green at the base, a
    magenta line along the middle with a thin blue shadow below it, and a broad yellow edge."""
    number, along = m.cell + m.across, m.along
    colour = paintkit.ramp(along, [0.0, 0.26, 0.30, 0.36, 0.40, 0.57, 0.62, 0.90, 1.0],
                           [(150, 196, 76), (196, 226, 88), (108, 150, 170), (150, 90, 170), (244, 60, 120), (240, 62, 110), (248, 236, 76), (255, 244, 84), (226, 240, 130)])
    colour = colour * (1 + 0.06 * (paintkit.noise(number * 2.2, along * 5, 7) - 0.5) - 0.14 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, (170, 140, 60), 0.26 * (m.ray < THIN))
    notch = np.interp(number, [0, 7.5, 9], [0.10, 0.08, 0.03])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(m):
    colour = paintkit.ramp(m.along, [0.0, 0.12, 0.22, 0.30, 0.80, 1.0], [(206, 92, 176), (196, 116, 190), (150, 206, 190), (206, 232, 92), (232, 238, 78), (206, 236, 130)])
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = paintkit.mix(colour, (166, 190, 70), 0.34 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def caudal_colour(along, outer):
    """`outer` is 0 in the middle of the fin, 1 at its upper and lower edge."""
    middle = paintkit.ramp(along, [0.0, 0.25, 0.55, 0.8, 1.0], [(138, 224, 134), (152, 224, 158), (178, 220, 198), (190, 214, 218), (206, 224, 226)])
    middle = paintkit.mix(middle, (196, 224, 108), 0.75 * paintkit.step(0.36, 0.60, outer))
    middle = paintkit.mix(middle, (242, 58, 120), paintkit.step(0.60, 0.65, outer) * paintkit.step(0.88, 0.83, outer))
    return paintkit.mix(middle, (232, 230, 70), paintkit.step(0.83, 0.88, outer) * paintkit.step(1.15, 0.9, along * paintkit.step(0.8, 1.0, outer)))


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


def paint_caudal(m):
    outer = np.abs(m.position - 0.5) * 2
    colour = caudal_colour(m.along, outer)
    # the points of the lobes are magenta to the edge
    colour = paintkit.mix(colour, (240, 66, 128), paintkit.step(0.80, 0.92, m.along) * paintkit.step(0.70, 0.80, outer))
    colour = colour * (1 + 0.05 * (paintkit.noise(m.position * 34, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (142, 178, 170), 0.42 * (1 - 0.7 * paintkit.step(0.55, 0.65, outer)), branch=0.40)
    return colour


def paint_pectoral(m):
    """Clear: pale bluish rays with slits between them that let the flank show through; the tip bright blue, the base turquoise."""
    colour = paintkit.ramp(m.along, [0.0, 0.10, 0.20, 0.60, 1.0], [(52, 168, 200), (110, 200, 212), (186, 214, 220), (184, 208, 226), (172, 200, 232)])
    # the tip of the wing: beyond a line across the longest rays
    tip = paintkit.step(0.64, 0.80, m.along - 0.9 * np.maximum(0, m.position - 0.30))
    colour = rays_of(m, colour, (142, 164, 184), 0.5, branch=0.6)
    colour = paintkit.mix(colour, (84, 138, 250), 0.90 * tip)
    slit = (m.along > 0.42) & (m.along < 0.92) & (m.ray > 0.0052) & (tip < 0.2)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit


def paint_pelvic(m):
    colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(206, 240, 246), (208, 232, 240), (190, 216, 234)])
    colour = rays_of(m, colour, (146, 176, 194), 0.5)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": paint_dorsal,
                "anal": paint_anal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def shrink(colour, mask):
    """The skin at 1 / FAR_SHRINK of its size: each texel is the mean of those it stands for. Returns it at the corner of the picture."""
    n = FAR_SHRINK
    rows, columns = HEIGHT // n, WIDTH // n
    blocks = lambda a: a[:rows * n, :columns * n].reshape(rows, n, columns, n, *a.shape[2:]).sum(axis=(1, 3))
    weight = blocks(mask.astype(float))
    return blocks(colour * mask[..., None]) / np.maximum(weight, 1)[..., None], weight > 0


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, places = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, places)[skin]
    alpha |= skin
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (126, 72, 84), True
    small, small_mask = shrink(np.clip(paint_skin(skin, places, blend=True), 0, 255), skin)
    rows, columns = np.nonzero(small_mask)
    x, y = LAYOUT["far"]
    colour[rows + y, columns + x], alpha[rows + y, columns + x] = small[rows, columns], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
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
        middle = rise + height * 0.05   # half way up the cut
        clip.hold("dorsal_fin_2", "rotation", (-np.degrees(turn), 0, 0))
        clip.hold("dorsal_fin_2", "position", (0, 0, -length * (1 - np.cos(turn)) - middle * np.sin(turn)))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: small strokes of the pectoral fins, one a little after the other; the tail sways, the fish breathes.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 5.0, 150)])
    paddle(idle, 5, 46, 20, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.015 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    fold(idle, 0.85, 0.95)
    clips["idle"] = idle

    # Cruising: the fish rows. Three strong strokes of the pectoral fins a second lift it a hair each time; the
    # body stays almost straight and the folded tail only trails.
    swim = animkit.Clip(1.0, 42)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.2, 60), ("tail", 2.2, 115), ("caudal_fin", 4.0, 175)], cycles=2)
    paddle(swim, 3, 62, 48, 26)
    swim.track("root", "position", lambda phase: (0, -0.012 * animkit.sine(phase, 3, 60), 0))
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
    flop.track("root", "position", lambda phase: (0, -0.205 + 0.12 * max(0.0, -curl(phase)) + 0.045 * max(0.0, curl(phase)), 0))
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
    _, small = shrink(np.zeros((HEIGHT, WIDTH, 3)), skin)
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    picture = layout_picture(fish) if args.layout else paint(fish, fin_parts)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *picture)
