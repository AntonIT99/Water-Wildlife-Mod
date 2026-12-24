"""Five-spotted wrasse (Symphodus roissali): model, two textures and animations.

    python tools/species/five_spotted_wrasse.py            writes the four asset files
    python tools/species/five_spotted_wrasse.py --layout   writes textures that show the layout instead

An adult of 13 cm total length at real size: 16 units to the block, so 2.08 units from the snout to the end of
the tail fin. The whole fish is authored in per cent of that length and brought to size at the end of build():
`d` is the way behind the tip of the snout, `y` the height above the entity's origin. The outline follows seven
photographs from the side, in which the body is 0.25 to 0.32 of the length deep. Fin counts are D XV,9 and A III,9.

One model carries two textures. Both sexes wear five dark blotches along the back, which run up into the dorsal
fin, and a black spot low on the tail stalk. Females are brown and olive with broken bands over a cream ground;
males in breeding dress are turquoise scales in a rusty net, with a green head.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "five_spotted_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 2.08
U = LENGTH / 100        # one per cent of the length, in units
DENSITY = 3.2           # texels per per cent: a texel is 0.4 millimetres of fish
EYE_DENSITY = 4.6
AXIS = 22.2             # height of the middle of the tail stalk


def z(d):
    return d - 50.0


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 22.7, 20.3, 0.9),
    (1.8, 24.7, 18.3, 2.3),
    (5.0, 27.1, 15.9, 3.6),
    (9.5, 30.3, 13.9, 4.8),
    (15.0, 33.2, 12.0, 5.7),
    (21.0, 35.6, 10.7, 6.4),
    (29.0, 37.5, 9.8, 6.9),
    (36.0, 37.9, 9.6, 6.9),
    (44.0, 37.5, 9.7, 6.7),
    (52.0, 36.1, 10.5, 6.1),
    (60.0, 33.7, 12.2, 5.2),
    (67.0, 31.1, 14.2, 4.3),
    (74.0, 28.6, 16.0, 3.4),
    (78.0, 27.9, 16.6, 2.8),
    (83.0, 28.0, 16.4, 1.9),
    (87.0, 28.3, 16.1, 1.0),
])
MOUTH_CORNER = 5.0
JOINTS = (52.0, 74.0, 83.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side.
BODY_SHAPE = [(0.38, 0.034), (0.74, 0.140), (0.95, 0.310), (1.00, 0.52), (0.89, 0.735), (0.55, 0.930)]
TAIL_SHAPE = [(0.46, 0.048), (0.80, 0.165), (0.96, 0.325), (1.00, 0.50), (0.92, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.10, 0.35, 0.60, 0.70, 0.62, 0.36, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the tip of the snout, slanting down a little."""
    return 21.5 - d * 1.0 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, so that a ring can sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.42 * (m - b), z(d)), (0.50 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return np.array([(0, t, z(d)), (0.45 * w, t - 0.04 * (t - m), z(d)), (0.84 * w, t - 0.24 * (t - m), z(d)), (w, t - 0.56 * (t - m), z(d)), (w, m, z(d)),
                     (0.6 * w, m, z(d)), (0.3 * w, m, z(d)), (0, m, z(d))])


GILL_SWEEP = [25.5, 26.0, 27.5, 29.8, 30.6, 29.4, 25.5, 21.5]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.035), (0.82, 0.12), (0.98, 0.28), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.38, 0.032), (0.73, 0.130), (0.95, 0.285), (1.0, 0.50), (0.90, 0.725), (0.56, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.15)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (2.0, 2.8, 3.4, 3.7, 3.7, 3.4, 2.8, 2.0)
    return [
        snout(0.1),
        snout(1.8),
        corner,
        section([9.8, 9.8, 9.8, 9.8, 9.6, 9.3, 9.0, 9.0], [(0.40, 0.026), (0.76, 0.080), (0.96, 0.150), (1.0, 0.52), (0.87, 0.75), (0.50, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([21.0, 21.0, 21.0, 21.0, 20.8, 20.0, 18.0, 16.0], [(0.38, 0.026), (0.74, 0.085), (0.955, 0.165), (1.0, 0.50), (0.90, 0.73), (0.54, 0.935)]),
        gill,
        shoulder,
        section([39.0, 39.0, 39.2, 39.6, 39.6, 39.2, 38.5, 38.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 8, 10, 11
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=15.2, y=25.6, radius=2.95)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (300, 2), "pectoral": (300, 84), "pelvic": (324, 140), "jaw": (40, 156), "eye": (2, 154),
          "mouth": (70, 156), "gills": (80, 156), "crease": (90, 156), "stump": (100, 156), "dorsal_1": (2, 114), "dorsal_2": (113, 114), "anal": (219, 140)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 27.5, 75.5, 53.0, 75.5
DORSAL_RAYS = 24                # XV,9
DORSAL_SPLIT = 11               # this spine ends the front part of the fin and begins the rear part
SPINES = 15


def dorsal_bases():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    return np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])


def dorsal_rays():
    numbers = np.arange(DORSAL_RAYS)
    lengths = np.interp(numbers, [0, 1, 2, 4, 7, 13, 15, 18, 20, 22, 23], [4.6, 6.4, 7.6, 8.5, 8.8, 8.9, 9.9, 11.4, 11.4, 9.6, 7.4])
    return lean(dorsal_bases(), lengths, np.interp(numbers, [0, 4, 14, 23], [30, 36, 43, 57]))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.8, ANAL_START + 3.6], np.linspace(ANAL_START + 5.6, ANAL_END, 9)])
    anal = lean(bases, np.interp(np.arange(12), [0, 1, 2, 3, 6, 8, 10, 11], [4.4, 6.4, 7.8, 9.0, 10.4, 10.4, 8.8, 7.0]), np.linspace(40, 60, 12), down=True)

    # Tail fin: a broad fan with an evenly rounded hind edge.
    spread = np.linspace(-1, 1, 13)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [100.0, 99.8, 98.9, 97.6, 95.9, 93.6])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 3.6, 7.2, 9.5, 10.8, 11.0])
    caudal = [((84.4, AXIS + 5.8 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad,
    # rounded paddle, longest just above its middle.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [8.0, 11.2, 13.4, 14.2, 13.8, 12.2])
        angle = np.radians(-3 + 29 * t)
        base = np.array([0.3 * t, 1.9 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(10.6, 2.6), (11.4, 1.5), (10.8, 0.3), (9.2, -0.9), (7.2, -1.8), (5.2, -2.3)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 11], pad=0.7, embed=1.6),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 4, 7, 9, 11, 12], pad=0.7, embed=1.6),
        "anal": Fin(anal, [0, 3, 6, 9, 11], pad=0.7, embed=1.6),
        "caudal": Fin(caudal, [0, 2, 4, 8, 10, 12], pad=0.7, embed=2.4),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.7, embed=1.2),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.7, embed=1.6),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.1, 18.9, z(32.6)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.16, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.7, 10.9, z(34.5)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.27, 0.94], [0.75, 0.66, 0.1])
# The dorsal and the anal fin stand on a sloping base. They fold by shrinking towards the height of the hind end of
# that base, so that a lowered fin sinks into the body and never lifts off it. Both parts of the dorsal fin share
# that height: shrunk by the same share they still meet along the whole ray that divides them.
DORSAL_1_PIVOT = (0, float(top(DORSAL_END)) - 0.8, z(39.0))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.8, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.8, z(ANAL_END))
ROOT_HEIGHT = 23.0
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def to_size(model):
    """From per cent of the length to units. A face may be shared by the skins for near and far."""
    faces = {id(face): face for mesh in [*(bone.mesh for bone in model.bones.values()), *model.far.values()] for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * U for c in p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * U for c in bone.pivot)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, ROOT_HEIGHT, 0))
    body = model.bone("body", "root", (0, ROOT_HEIGHT, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 20.0, z(5.8)))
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

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 2 and k >= WIDEST:       # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 25.0, z(2)), island="mouth")
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 4)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, and shows
    # the skin that lies over it.
    around = (0, 2, 4, 6, 7)
    for index, mesh, depth, slim in ((FIRST_REAR, rear, 3.6, 0.90), (FIRST_TAIL, tail, 2.6, 0.88), (FIRST_CAUDAL, caudal, 1.6, 0.78)):
        ring, flat = loft.rings[index], loft.flat[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        front = (ring - centre) * (slim, 0.93, 1) + centre - (0, 0, depth)
        for a, b in zip(around, around[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[a], ring[a], ring[b], front[b])],
                         [uv + corner for uv in (flat[a] - (depth * DENSITY, 0), flat[a], flat[b], flat[b] - (depth * DENSITY, 0))], inside=centre, island="skin", mirrored=True)

    # A wall across the end of the stalk: the skin behind it is cut ragged, and without the wall one would look
    # through those holes into the hollow fish.
    end = loft.rings[FIRST_CAUDAL]
    for side in (1, -1):
        for corners in ((0, 2, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("stump", 4), outward=(0, 0, 1), island="stump")

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.45):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.05, z(d)), *below]
    back = np.array(jaw_ring(MOUTH_CORNER + 0.15, 1.02))
    back[2:, 1] -= 0.15
    chin = Loft([jaw_ring(0.0, tongue=0.05), jaw_ring(1.8), back], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 20.0, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.35) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.65) for a in angles]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.25)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.0175)
    to_size(model)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, in per cent.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there, `t` the way over the skin: both 0 on the back, 1 on the belly.

BLOTCHES = [31.0, 41.5, 52.0, 62.5, 72.5]    # where the five blotches stand on the back
SPOT = dict(d=81.0, y=18.7, long=2.2, high=1.9)       # the black spot low on the tail stalk
SCALE = (8.0, 7.0)                           # texels: about 28 scales along the trunk
PREOPERCLE = [(22.4, 28.0), (23.4, 25.0), (23.6, 21.5), (22.8, 18.4), (20.8, 15.8), (18.0, 14.2)]
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.88, 0.94, 1.0, 1.04, 1.03, 0.99, 0.94, 0.97, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def smooth(line):
    """Rounds the corners of a line by cutting them off, twice."""
    line = np.asarray(line, float)
    for _ in range(2):
        a, b = line[:-1], line[1:]
        line = np.concatenate([line[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2), line[-1:]])
    return line


class Scales:
    """Which scale each texel belongs to, where on it the texel lies, and the place of the scale's middle on the fish."""

    def __init__(self, mask, xs, ys):
        # A column of the texture is one length of the fish, and its rows count the way over the skin.
        some = mask.any(axis=0)
        first, last = np.argmax(mask, axis=0), mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
        columns = np.arange(mask.shape[1])
        start, girth = np.interp(columns, columns[some], first[some]), np.interp(columns, columns[some], (last - first)[some])
        place = (columns + 0.5 - SKIN_CORNER[0]) / DENSITY + 50.0
        middle = start + girth * np.interp(place, [30, 60, 83], [0.42, 0.40, 0.42])     # the rows run along the middle of the side
        rows = (ys + 0.5 - middle[xs]) / SCALE[1]
        self.row = np.floor(rows).astype(int)
        shift = 0.5 * (self.row % 2)
        along = (xs + 0.5) / SCALE[0] + shift
        self.column = np.floor(along).astype(int)
        self.u, self.v = along - self.column - 0.5, rows - self.row - 0.5
        self.chance = paintkit.cell_random(self.column, self.row, 5)
        centre = np.clip(np.rint((self.column + 0.5 - shift) * SCALE[0]).astype(int), 0, mask.shape[1] - 1)
        self.d = place[centre]
        self.t = np.clip((middle[centre] + (self.row + 0.5) * SCALE[1] - start[centre]) / girth[centre], 0, 1)

    @property
    def rim(self):
        """The hind edge of each scale, a shallow arc one texel wide."""
        return np.abs(self.u - 0.42 + 1.1 * self.v ** 2) < 0.075

    def pearl(self, wide=0.30, high=0.32):
        return paintkit.step(1.12, 0.85, np.hypot(self.u / wide, self.v / high))


def blotches(d, t):
    """The five blotches on the back, 0..1: ragged, leaning back towards the fin, fading downwards."""
    ragged = paintkit.noise(d / 1.7, t * 22, 51) - 0.5 + 0.6 * (paintkit.noise(d / 0.8, t * 46, 53) - 0.5)
    strength = np.zeros(np.shape(d))
    for middle, long, deep in zip(BLOTCHES, (2.7, 3.0, 2.9, 3.0, 2.4), (0.30, 0.34, 0.31, 0.35, 0.34)):
        away = np.hypot((d - middle + 4.0 * t) / long, t / deep)
        strength = np.maximum(strength, paintkit.step(1.18, 0.72, away + 0.55 * ragged))
    return strength


def spot_distance(d, y):
    return np.hypot((d - SPOT["d"]) / SPOT["long"], (y - SPOT["y"]) / SPOT["high"]) + 0.5 * (paintkit.noise(d / 1.1, y / 1.1, 55) - 0.5)


def bands(d, t, seed):
    """The two dark bands along the side, broken into patches, 0..1: one from the eye to the middle of the tail stalk, one
    from the root of the pectoral fin to the spot."""
    patch = paintkit.noise(d / 4.4 + 0.4, t * 7.0, seed)
    wander = 0.030 * (paintkit.noise(d / 6.0, np.full(np.shape(d), 0.5), seed + 1) - 0.5)
    upper = 1 - np.abs(t + wander - np.interp(d, [28, 55, 85], [0.345, 0.350, 0.36])) / 0.090
    lower = 1 - np.abs(t - wander - np.interp(d, [28, 55, 85], [0.585, 0.580, 0.60])) / 0.095
    return np.clip(np.maximum(upper + 1.9 * (patch - 0.38), lower + 2.2 * (patch - 0.47)), 0, 1) * (np.maximum(upper, lower) > -0.35)


def female_trunk(d, y, t, scales):
    colour = paintkit.ramp(t, [0.0, 0.12, 0.24, 0.46, 0.66, 0.80, 1.0],
                           [(116, 96, 58), (134, 112, 68), (182, 158, 104), (222, 202, 148), (234, 220, 180), (242, 234, 212), (246, 242, 228)])
    # The bands follow the scales, but with soft edges: broken, not noisy.
    dark = paintkit.step(0.12, 0.66, 0.40 * bands(scales.d, scales.t, 31) + 0.60 * bands(d, t, 31) + 0.10 * (scales.chance - 0.5))
    brown = paintkit.ramp(t, [0.0, 0.35, 0.60, 0.75], [(72, 50, 32), (84, 56, 36), (98, 68, 46), (124, 94, 66)])
    colour = paintkit.mix(colour, brown, 0.86 * dark)
    # the back between the blotches is clouded, dark and pale olive
    cloud = 0.6 * paintkit.noise(d / 2.6, t * 15, 33) + 0.4 * scales.chance
    colour = paintkit.mix(colour, (88, 68, 40), 0.55 * paintkit.step(0.48, 0.72, cloud) * paintkit.step(0.30, 0.16, t))
    colour = paintkit.mix(colour, (186, 164, 112), 0.55 * paintkit.step(0.42, 0.26, cloud) * paintkit.step(0.30, 0.20, t))
    # brown clouds on the pale ground, few on the belly
    low = paintkit.noise(d / 3.0 + 7, t * 12, 35)
    colour = paintkit.mix(colour, (146, 114, 76), 0.62 * paintkit.step(0.56, 0.78, low) * paintkit.step(0.40, 0.48, t) * paintkit.step(0.90, 0.74, t))
    colour = paintkit.mix(colour, (222, 212, 168), 0.30 * scales.pearl(0.24, 0.28) * (scales.chance > 0.5) * paintkit.step(0.72, 0.58, t))
    colour = paintkit.mix(colour, (36, 25, 20), 0.92 * blotches(d, t))
    # the dark patch above the root of the pectoral fin
    colour = paintkit.mix(colour, (52, 36, 28), 0.82 * paintkit.step(1.25, 0.70, np.hypot((d - 34.0) / 3.2, (y - 22.6) / 2.0) + 0.5 * (low - 0.5)))
    colour = paintkit.mix(colour, (122, 96, 56), 0.75 * paintkit.step(31.0, 27.0, d) * paintkit.step(0.30, 0.15, t))
    colour = paintkit.mix(colour, (222, 202, 132), 0.55 * paintkit.step(80.5, 85.0, d))
    return colour


def male_trunk(d, y, t, scales):
    # A pale turquoise mark on every scale, higher than long, in a rusty net. Where the net is wide the rust joins into patches.
    cloud = paintkit.noise(scales.d / 4.4, scales.t * 7, 62)
    rusty = np.clip(0.45 * bands(scales.d, scales.t, 61) + 0.30 * bands(d, t, 61) + 0.9 * (cloud - 0.40) + 0.35 * (scales.chance - 0.5), 0, 1) * paintkit.step(0.96, 0.78, t)
    net = paintkit.ramp(t, [0.0, 0.25, 0.60, 0.80, 1.0], [(150, 90, 48), (188, 104, 58), (210, 126, 80), (226, 178, 138), (238, 222, 196)])
    pale = paintkit.ramp(t, [0.0, 0.20, 0.50, 0.75, 1.0], [(116, 160, 118), (128, 192, 158), (158, 214, 200), (196, 230, 222), (232, 238, 226)])
    wide = np.interp(rusty, [0, 0.35, 0.8], [0.44, 0.35, 0.22]) + 0.10 * (paintkit.cell_random(scales.column, scales.row, 8) - 0.5)
    inside = np.maximum(np.abs(scales.u) / wide, np.abs(scales.v) / (wide + 0.10)) * 0.6 + 0.4 * np.hypot(scales.u / wide, scales.v / (wide + 0.10))
    colour = paintkit.mix(net, pale, 0.86 * paintkit.step(1.22, 0.86, inside) * np.interp(rusty, [0.0, 0.45, 0.90], [1.0, 0.80, 0.22]))
    colour = paintkit.mix(colour, (146, 66, 40), 0.48 * paintkit.step(0.45, 1.0, rusty))
    colour = paintkit.mix(colour, (84, 40, 28), 0.80 * blotches(d, t))
    colour = paintkit.mix(colour, (134, 140, 82), 0.75 * paintkit.step(31.0, 27.0, d) * paintkit.step(0.30, 0.15, t))
    # the red mark at the root of the pectoral fin, with a pale edge
    ring = np.hypot((d - 31.8) / 2.3, (y - 19.2) / 2.8)
    colour = paintkit.mix(colour, (238, 226, 196), 0.75 * paintkit.step(1.45, 1.15, ring))
    colour = paintkit.mix(colour, (214, 62, 52), 0.85 * (paintkit.step(1.12, 0.95, ring) - 0.7 * paintkit.step(0.7, 0.5, ring)))
    return colour


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50.0
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    scales = Scales(mask, xs, ys)
    colour = (male_trunk if form == "male" else female_trunk)(d, y, t, scales)
    away = spot_distance(d, y)
    colour = paintkit.mix(colour, (236, 220, 160) if form == "female" else (190, 226, 200), 0.40 * paintkit.step(1.75, 1.25, away))
    colour = paintkit.mix(colour, (24, 18, 20) if form == "female" else (58, 28, 26), 0.94 * paintkit.step(1.10, 0.86, away))
    colour = colour * (1 - 0.08 * (scales.rim * paintkit.step(0.98, 0.78, t))[..., None])
    colour *= (1 + 0.05 * (paintkit.noise(d / 5, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the stalk runs out over the bases of the fin's rays and ends ragged: each strip between two rays at its own length
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.0, 0.7, into))
    colour *= ((1 - 0.12 * paintkit.step(0.0, 0.3, into)) * (1 - 0.20 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 0.9), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.18 * paintkit.step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, xs, ys), colour)


# Lines on the head, from the snout backwards.
SNOUT_MASK = [(4.0, 23.2), (8.0, 24.3), (12.5, 25.4)]                          # the dusky mark between lips and eye
BEHIND_EYE = [(18.0, 25.4), (22.0, 25.2), (26.0, 24.8), (30.6, 24.4)]
CHEEK = [   # rusty streaks below the eye, males; females show the first two, faint
    [(8.0, 20.3), (11.0, 21.3), (14.5, 20.9), (18.0, 21.7), (21.5, 21.2)],
    [(9.0, 17.7), (12.5, 18.7), (16.0, 18.3), (19.5, 19.1), (23.0, 18.5), (27.5, 19.6)],
    [(12.0, 15.8), (15.0, 16.4), (18.5, 15.8), (22.0, 16.5)],
]
NAPE = [
    [(17.5, 29.4), (21.0, 29.6), (25.0, 29.2), (29.0, 28.6)],
    [(17.0, 32.0), (21.0, 32.4), (26.0, 32.6)],
]


def paint_head(form, y, d, k, ring, t, xs, ys):
    fleck = paintkit.noise(d / 2.6, t * 14, 3) - 0.5
    line = lambda points: paintkit.polyline_distance(d, y, smooth(points))[0]
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    male = form == "male"
    if male:
        head = paintkit.ramp(t, [0.0, 0.14, 0.32, 0.50, 0.70, 0.85, 1.0],
                             [(128, 138, 66), (138, 160, 78), (150, 188, 112), (156, 206, 144), (176, 220, 174), (206, 230, 194), (228, 232, 206)])
        streak = (200, 96, 54)
        for points in CHEEK + NAPE:
            head = paintkit.mix(head, streak, 0.80 * paintkit.step(0.95, 0.40, line(points) + 0.7 * fleck) * paintkit.step(7.5, 10.5, d))
        head = paintkit.mix(head, (238, 186, 62), 0.88 * paintkit.step(9.0, 4.5, d - 0.25 * (y - lip)))      # the yellow snout
        head = paintkit.mix(head, (92, 84, 66), 0.66 * paintkit.step(1.5, 0.7, line(SNOUT_MASK)) * (d < 13))
        head = paintkit.mix(head, streak, 0.80 * paintkit.step(0.95, 0.45, line(BEHIND_EYE)) * (d > 17))
        head = paintkit.mix(head, (112, 34, 30), 0.90 * paintkit.step(1.15, 0.80, np.hypot((d - 25.4) / 2.5, (y - 24.3) / 1.35)))    # the dark patch on the gill cover
    else:
        head = paintkit.ramp(t, [0.0, 0.14, 0.32, 0.46, 0.62, 0.78, 1.0],
                             [(112, 88, 54), (124, 98, 60), (140, 110, 72), (182, 152, 108), (226, 206, 164), (240, 230, 208), (246, 242, 230)])
        head = paintkit.mix(head, (92, 66, 40), 0.75 * paintkit.step(0.10, 0.24, fleck) * paintkit.step(0.50, 0.36, t))
        head = paintkit.mix(head, (190, 162, 112), 0.38 * paintkit.step(-0.12, -0.26, fleck) * paintkit.step(0.50, 0.36, t))
        for points in CHEEK[:2]:
            head = paintkit.mix(head, (152, 92, 60), 0.58 * paintkit.step(0.85, 0.35, line(points) + 1.1 * fleck) * paintkit.step(8.5, 12.5, d))
        head = paintkit.mix(head, (232, 212, 166), 0.70 * paintkit.step(0.95, 0.45, line([(p, q + 2.1) for p, q in BEHIND_EYE])) * (d > 19))
        head = paintkit.mix(head, (72, 44, 32), 0.85 * paintkit.step(1.35, 0.85, line(BEHIND_EYE)) * (d > 17))
        head = paintkit.mix(head, (76, 50, 36), 0.80 * paintkit.step(1.35, 0.80, line(SNOUT_MASK)) * (d < 13))
    head = head * np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge = line(PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 28.0) & (t < 0.9)
    head *= (1 + 0.05 * np.clip(1 - np.hypot(d - 18.5, (y - 19.5) * 1.2) / 5, 0, 1) - 0.09 * lateral * ahead * paintkit.step(1.6, 0.2, edge))[..., None]
    head *= (1 - 0.16 * lateral * (edge < 0.20))[..., None]
    head *= (1 - 0.13 * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (190, 214, 150) if male else (232, 214, 172), 0.38 * (ring > GILL_RING - 0.055) * (k > 3.3) * (k < 6.5))
    # The socket: a soft shadow round the eye.
    head *= (1 - 0.24 * paintkit.step(1.42, 1.0, np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]))[..., None]
    # Thick lips: a roll over the mouth, set off by a line; the cleft; a nostril.
    roll = lip + np.interp(d, [0.0, 2.0, 4.2, 5.8], [0.80, 1.45, 1.25, 0.2])
    upper = (d < 5.8) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (244, 166, 100) if male else (206, 176, 130), 0.80 * upper)
    head *= (1 - 0.22 * (d < 5.9) * (np.abs(y - roll - 0.15) < 0.17))[..., None]
    head = paintkit.mix(head, (236, 196, 110) if male else (236, 222, 190), 0.80 * (k > WIDEST) * paintkit.step(12.0, 5.0, d))     # the colour of the lips runs out over the chin
    head = paintkit.mix(head, (84, 42, 34), 0.75 * (d > 0.3) * (d < MOUTH_CORNER + 0.5) * (y > lip - 0.4) * (y < lip + 0.22))
    head = paintkit.mix(head, (46, 34, 28), 0.60 * (np.hypot(d - 9.9, y - 26.6) < 0.32))
    return head


def paint_jaw(form, attrs):
    k, d = attrs[..., 3], attrs[..., 2] + 50.0
    tones = [(244, 172, 112), (240, 184, 108), (236, 200, 124), (232, 214, 160)] if form == "male" else [(212, 184, 140), (218, 196, 156), (238, 226, 196), (244, 236, 214)]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], tones)
    colour = paintkit.mix(colour, (232, 192, 112) if form == "male" else (236, 220, 188), 0.9 * paintkit.step(1.5, 4.6, d) * paintkit.step(1.1, 1.9, k))     # the skin of the head behind it
    colour *= (1 - 0.12 * (np.abs(k - 1.70) < 0.14) * (d > 0.5))[..., None]  # the lower lip ends in a fold
    return colour * np.where(d < 0.4, 0.86, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A dark pupil, a bright iris, a broad red ring round it, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    iris, ring, rim = ((234, 66, 36), (244, 194, 58), (150, 160, 74)) if form == "male" else ((226, 160, 74), (190, 70, 46), (112, 66, 46))
    colour = np.empty((*radius.shape, 3))
    colour[:] = ring
    colour = colour * (1 + 0.14 * b / EYE["radius"])[..., None]
    colour = np.where((radius < 0.62)[..., None], iris, colour)
    colour = np.where((radius < 0.42)[..., None], (12, 20, 18), colour)
    colour = np.where((radius > 0.86)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.55)) < 0.23)[..., None], (244, 250, 250), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"male": (206, 176, 104), "female": (222, 202, 124)}
RUST = (202, 98, 56)      # the stripes of the males' fins
THIN = 0.17     # half the width of a ray one texel thick


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    base = np.interp(number, np.arange(DORSAL_RAYS), dorsal_bases())     # where on the back the ray through this texel stands
    soft = paintkit.step(SPINES - 1.0, SPINES + 1.0, number)
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.30, 0.65, 0.90, 1.0], [(186, 128, 78), (196, 150, 92), (180, 172, 110), (150, 192, 146), (206, 140, 92)])
        colour = paintkit.mix(colour, (188, 150, 82), 0.60 * soft)
        stripe = paintkit.step(0.62, 0.80, 0.5 + 0.5 * np.sin(2 * np.pi * (along * 2.6 - number * 0.16)))
        colour = paintkit.mix(colour, RUST, 0.50 * stripe * (along < 0.94))
        ray, dark = (140, 84, 50), (84, 40, 28)
    else:
        colour = paintkit.ramp(along, [0.0, 0.35, 0.80, 1.0], [(196, 160, 86), (224, 198, 118), (226, 214, 150), (206, 204, 152)])
        ray, dark = (168, 134, 74), (52, 34, 24)
    colour = colour * (1 + 0.06 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.14 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, np.where(number < SPINES, 0.60, 0.42) * (m.ray < THIN) * (along < 0.96))
    # The blotches of the back run up along the rays. On males the last two become a pair of black spots in the soft part.
    ragged = 0.60 * (paintkit.noise(number * 1.7, along * 7, 52) - 0.5)
    for index, middle in enumerate(BLOTCHES):
        if form == "male" and index >= 3:
            away = np.hypot((base - middle) / (2.3 if index == 3 else 1.7), (along - 0.34) / (0.27 if index == 3 else 0.24))
            colour = paintkit.mix(colour, (26, 18, 20), 0.95 * paintkit.step(1.10, 0.90, away))
        else:
            away = np.hypot((base - middle) / 2.5, np.maximum(along, 0) / (0.62, 0.86, 0.74, 0.80, 0.60)[index]) + ragged
            colour = paintkit.mix(colour, dark, (0.80 if form == "male" else 0.90) * paintkit.step(1.12, 0.70, away))
    notch = np.interp(number, [0, 4, 13, 15.5], [0.20, 0.17, 0.13, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.25, 0.85, 0.93, 1.0], [(224, 200, 150), (216, 176, 122), (188, 170, 118), (120, 196, 206), (120, 196, 206)])
        stripe = paintkit.step(0.55, 0.78, 0.5 + 0.5 * np.sin(2 * np.pi * (m.along * 2.4 + m.position * 1.2)))
        colour, ray = paintkit.mix(colour, (214, 84, 54), 0.68 * stripe * (m.along < 0.88)), (170, 72, 48)
    else:
        colour, ray = paintkit.ramp(m.along, [0.0, 0.40, 0.84, 0.92, 1.0], [(236, 216, 150), (230, 206, 116), (218, 208, 130), (156, 190, 182), (156, 190, 182)]), (176, 144, 78)
        for place, long, reach in ((0.10, 0.10, 0.42), (0.36, 0.10, 0.50), (0.64, 0.09, 0.42)):      # clouds that rise from its base
            away = np.hypot((m.position - place) / long, m.along / reach) + 0.5 * (paintkit.noise(m.position * 14, m.along * 6, 15) - 0.5)
            colour = paintkit.mix(colour, (84, 58, 38), 0.70 * paintkit.step(1.15, 0.65, away))
    colour = colour * (1 - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.42 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    if form == "male":     # green and rust, in streaks along the rays that break up into spots
        colour = paintkit.ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE[form], (188, 172, 104), (180, 164, 96), (196, 144, 82)])
        spots = paintkit.noise(m.position * 13, m.along * 6.5, 19)
        colour = paintkit.mix(colour, RUST, 0.62 * paintkit.step(0.50, 0.68, spots) * (m.along > 0.08))
        colour, ray = paintkit.mix(colour, (132, 192, 160), 0.50 * paintkit.step(0.42, 0.26, spots) * (m.along > 0.2) * (m.along < 0.9)), (156, 92, 54)
    else:
        colour, ray = paintkit.ramp(m.along, [0.0, 0.40, 0.85, 1.0], [CAUDAL_BASE[form], (222, 204, 124), (218, 208, 138), (188, 186, 124)]), (174, 142, 70)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 6, 12) - 0.5))[..., None]
    return rays_of(m, colour, ray, 0.50, branch=0.5), m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    """Clear: rays with slits between them that let the flank show through."""
    tone = [(224, 110, 70), (214, 150, 82), (214, 178, 98), (196, 170, 96)] if form == "male" else [(220, 180, 126), (232, 206, 142), (234, 216, 156), (222, 208, 152)]
    colour = rays_of(m, paintkit.ramp(m.along, [0.0, 0.14, 0.45, 1.0], tone), (170, 108, 56) if form == "male" else (186, 150, 92), 0.5, branch=0.6)
    slit = (m.along > 0.52) & (m.along < 0.90) & (m.ray > 0.40)
    return colour, (m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit) | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m):
    if form == "male":
        colour, ray = paintkit.ramp(m.along, [0.0, 0.3, 0.80, 1.0], [(236, 226, 200), (216, 206, 170), (204, 168, 126), (120, 196, 216)]), (206, 96, 62)
    else:
        colour, ray = paintkit.ramp(m.along, [0.0, 0.3, 0.86, 1.0], [(242, 236, 216), (234, 222, 178), (222, 208, 148), (190, 200, 172)]), (184, 156, 104)
    return rays_of(m, colour, ray, 0.45, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (150, 78, 70)), ("gills", (112, 108, 70)), ("crease", (190, 190, 150)), ("stump", (190, 160, 96))),
         "female": (("mouth", (150, 88, 78)), ("gills", (100, 74, 48)), ("crease", (212, 198, 164)), ("stump", (206, 184, 112)))}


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
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(attrs[..., 0], attrs[..., 1], *parts[name].rays[-1])
            seam = mask & ~fin_alpha & (near < 0.28) & (up < 0.95)
            fin_colour[seam], fin_alpha = wide[seam], fin_alpha | seam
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
            tip = np.radians(48 + tilt * animkit.sine(phase, cycles, lag + 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(tip), -np.sin(tip)))
        clip.rotate(f"pectoral_{side}", pose)


def animations():
    clips = {}

    def fold(clip, above, below):
        """Lowers the dorsal and the anal fin, by shrinking them towards their pivots."""
        clip.hold("dorsal_fin_1", "scale", (1, above, 1))
        clip.hold("dorsal_fin_2", "scale", (1, above, 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering over the weed: the pectoral fins row, one a little after the other; the tail only sways.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.6, 50), ("tail", 2.6, 100), ("caudal_fin", 4.5, 150)])
    paddle(idle, 4, 50, 27, 20, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))      # it breathes
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.2 lengths a second: strong strokes of the pectoral fins, two a second, each lifting the fish a
    # hair, while a gentle wave of the same beat runs through the hind body.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 2.4, 60), ("tail", 4.0, 115), ("caudal_fin", 6.0, 175)], cycles=2)
    paddle(swim, 2, 58, 44, 25)
    swim.track("root", "position", lambda phase: (0, -0.011 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.88, 0.80)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 10.5, 55), ("tail", 15.5, 112), ("caudal_fin", 19.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.06, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 9, sign * 6))
    fold(dart, 0.58, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the
    # ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (6.9 - ROOT_HEIGHT) * U + 0.13 * max(0.0, -curl(phase)) + 0.045 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.12, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.80, 0.8)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        picture = layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
    if args.layout:
        check_layout(fish)
