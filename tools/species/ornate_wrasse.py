"""Ornate wrasse (Thalassoma pavo): model, two textures and animations.

    python tools/species/ornate_wrasse.py            writes the four asset files
    python tools/species/ornate_wrasse.py --layout   writes textures that show the layout instead

An adult of 16 cm total length at real size, 2.56 units from the snout to the tips of the tail fin.

Everything below is measured in hundredths of that length, which is how it was read off the photographs:
`d` behind the tip of the snout, `y` above the middle of the tail stalk. `to_units` turns the finished
model into game units. The outline follows a male taken exactly from the side, a little deepened by two
others with spread fins; fin counts are the species' usual ones (D VIII,13; A III,11).

One model carries two textures: females and young fish are golden with five blue bands and a black blotch
on the back, large males have a single blue collar and a tail with long lobes. The sheet of the tail fin
is as long as the male's lobes; the female's texture leaves their ends clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "ornate_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 216
LENGTH = 100.0
UNIT = 16 * 0.16 / LENGTH   # game units in a hundredth of the length
GROUND = -17.4              # the entity's origin: the belly hangs 0.2 units above it
DENSITY = 4.72              # texels per hundredth: a texel is a third of a millimetre of fish
EYE_DENSITY = 6.8


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.85, -1.30, 1.35),
    (1.8, 2.70, -2.40, 2.15),
    (3.7, 4.40, -3.45, 2.75),
    (7.0, 6.65, -4.80, 3.60),
    (10.0, 8.50, -5.90, 4.20),
    (13.0, 10.10, -7.00, 4.70),
    (17.0, 11.85, -7.90, 5.10),
    (21.0, 13.05, -8.80, 5.38),
    (25.0, 13.75, -9.35, 5.50),
    (29.0, 13.95, -9.60, 5.50),
    (33.0, 13.80, -9.60, 5.42),
    (40.0, 13.10, -9.15, 5.15),
    (47.0, 12.05, -8.35, 4.75),
    (56.0, 10.10, -7.05, 4.05),
    (65.0, 7.65, -5.80, 3.20),
    (73.0, 5.60, -5.10, 2.35),
    (79.0, 5.20, -5.05, 1.35),
])
MOUTH_CORNER = 3.7
JOINTS = (47.0, 73.0, 79.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A compressed oval, fuller below than
# above; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.42, 0.036), (0.75, 0.135), (0.93, 0.290), (1.00, 0.51), (0.92, 0.750), (0.57, 0.940)]
TAIL_SHAPE = [(0.46, 0.048), (0.80, 0.165), (0.965, 0.325), (1.00, 0.50), (0.92, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.30, 0.65, 0.78, 0.66, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the tip of the snout, slanting down a little."""
    return -0.25 - d * 0.85 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.42 * (m - b), z(d)), (0.50 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth; the palate runs straight across, so its last points coincide."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (w, m, z(d))] + 3 * [(0, m - 0.05, z(d))])


GILL_SWEEP = [19.4, 19.6, 20.5, 21.4, 21.9, 20.0, 16.6, 15.3]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.035), (0.80, 0.13), (0.98, 0.30), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.42, 0.036), (0.76, 0.14), (0.96, 0.275), (1.0, 0.49), (0.91, 0.735), (0.57, 0.935)])
    step = np.array(STEP)
    shoulder = gill - np.stack([step, np.zeros(POINTS), np.where(step > 0, -0.15, 0.0)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 0.99, 1)
    fan[:, 2] += (1.9, 2.7, 3.3, 3.6, 3.6, 3.3, 2.7, 1.9)
    return [
        snout(0.10, (0.62, 0.78), (1.15, 0.48), 0.08),
        snout(1.8, (0.95, 2.50), (1.75, 1.75), 0.70),
        corner,
        section(7.0, [(0.42, 0.030), (0.78, 0.110), (0.965, 0.190), (1.0, 0.56), (0.87, 0.77), (0.50, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([12.9, 12.9, 12.9, 12.9, 12.9, 12.6, 11.6, 10.6], [(0.42, 0.032), (0.77, 0.120), (0.96, 0.225), (1.0, 0.54), (0.90, 0.75), (0.55, 0.935)]),
        section([16.4, 16.4, 16.8, 17.4, 17.4, 16.2, 14.1, 12.9], [(0.42, 0.034), (0.76, 0.130), (0.96, 0.245), (1.0, 0.50), (0.90, 0.73), (0.56, 0.933)]),
        gill,
        shoulder,
        section([31.0, 31.0, 31.2, 31.8, 31.8, 31.4, 30.4, 29.6], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, BODY_SHAPE),
        section(65.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 12, 13
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=9.35, y=2.35, radius=1.85)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIDES = 6
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (394, 2), "pectoral": (394, 101), "pelvic": (112, 198), "jaw": (36, 180), "eye": (2, 180),
          "mouth": (70, 180), "gills": (80, 180), "crease": (90, 180), "stump": (100, 180), "dorsal_1": (2, 142), "dorsal_2": (137, 142), "anal": (288, 167)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 25.5, 71.5, 45.0, 72.5
DORSAL_RAYS = 21                # VIII,13
DORSAL_SPLIT = 9                # this ray ends the front part of the fin and begins the rear part
SPINES = 8


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 8, 14, 17, 19, 20], [1.7, 2.7, 3.5, 4.2, 4.8, 5.3, 5.5, 5.3, 4.5])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 9, 20], [40, 42, 44, 58])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.7, ANAL_START + 3.4], np.linspace(ANAL_START + 5.4, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 5, 10, 12, 13], [1.8, 3.0, 4.0, 4.7, 5.1, 5.2, 4.9, 4.1])
    anal = lean(bases, lengths, np.linspace(42, 60, 14), down=True)

    # Tail fin: a fan whose outer rays run out into the lobes of the male. Where it really ends is for
    # the textures to say, see `caudal_end`.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.55, 0.72, 0.86, 1.0], [95.6, 95.8, 97.4, 99.4, LENGTH])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.86, 1.0], [0, 2.7, 5.5, 8.1, 9.3])
    caudal = [((79.8, 4.95 * t), (tip, height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is broad and
    # cut off slantwise, its upper rays the longest.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [6.4, 8.6, 11.0, 13.2, 14.4, 14.0])
        angle = np.radians(-2 + 25 * t)
        base = np.array([0.3 * t, 1.55 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(8.8, 1.1), (7.8, 0.35), (6.7, -0.35), (5.6, -0.95), (4.6, -1.4)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.85, -0.85, 5), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 9], pad=0.5, embed=1.5),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 3, 6, 9, 11], pad=0.5, embed=1.5),
        "anal": Fin(anal, [0, 3, 6, 10, 13], pad=0.5, embed=1.5),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.5, embed=2.4),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.5, embed=1.1),
        "pelvic": Fin(pelvic, [0, 4], pad=0.5, embed=1.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.15, -0.6, z(23.9)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.5, -8.7, z(26.5)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.24, 0.93], [0.75, 0.66, 0.1])
DORSAL_1_PIVOT = (0, 12.6, z(36.0))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.8, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.8, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    """The model in hundredths of the length."""
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(35.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -1.5, z(4.4)))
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
        if i < 2 and k >= 4:            # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 3.5, z(2.0)), island="mouth")
        elif i == GILL_RING:            # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 3 <= k <= 4 else "crease"
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It is simpler than the skin over it, which it shows.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 3.4, (0, 2, 3, 4, 5, 7)), (FIRST_TAIL, tail, 2.4, (0, 2, 4, 5, 7)), (FIRST_CAUDAL, caudal, 1.6, (0, 2, 5, 7))):
        ring, flat = loft.rings[index], loft.flat[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, depth)
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                     [flat[a] - (depth * DENSITY, 0), flat[a], flat[b], flat[b] - (depth * DENSITY, 0)], None, side, centre, borrowed=True)

    # A wall across the end of the stalk: the skin behind it is cut ragged, and without the wall one would look
    # through those holes into the hollow fish.
    end = loft.rings[FIRST_CAUDAL]
    for side in (1, -1):
        for corners in ((0, 1, 3, 4), (0, 4, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("stump", 4), outward=(0, 0, 1), island="stump")

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.45):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.05, z(d)), *below]
    chin = Loft([jaw_ring(0.0, tongue=0.05), jaw_ring(1.8), jaw_ring(MOUTH_CORNER + 0.15, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.6, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = (1, 2, 3, 4)
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 4)], [chin.flat[0][1] + chin_corner + shift for shift in ((1, 0), (2, 0), (1, 1))], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low dome on the flat of the cheek, looking where that face looks.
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

    n = EYE_SIDES
    angles = np.radians(np.arange(n) * 360 / n)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.35) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.58) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % n], inner[(j + 1) % n], inner[j]] for j in range(n)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.25)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.016)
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

SKY = (72, 192, 255)
COLUMN, ROW = 9.0, 6.0      # texels: 26 scales along the trunk, as on the fish; one line stands on each
PREOPERCLE = [(15.6, 7.6), (16.5, 5.4), (16.8, 2.8), (16.3, 0.2), (15.2, -2.3), (13.2, -4.0), (11.0, -4.7)]  # its edge, down and forward

# The blue labyrinth of the head, read off a photograph: half width, then the points of the line.
HEAD_LINES = [
    (0.85, [(0.0, 0.9), (1.9, 2.7), (3.6, 4.1), (5.6, 4.9), (7.4, 4.5)]),                              # over the snout to the eye
    (0.80, [(8.3, 0.6), (7.5, -0.8), (6.6, -2.2), (5.6, -2.9)]),                                       # from the eye to the corner of the mouth
    (0.76, [(10.2, 0.9), (11.6, 0.2), (14.2, -0.2), (16.4, -0.7), (18.1, -1.7), (18.9, -2.9)]),        # below the cheek ...
    (0.98, [(18.9, -2.9), (17.6, -4.6), (16.2, -5.9), (14.6, -5.3), (13.1, -4.3), (11.8, -4.8), (10.4, -4.9)]),   # ... and in a hook forward again
    (0.70, [(11.0, 4.1), (12.5, 4.9), (13.7, 6.2), (15.6, 5.7), (17.2, 6.4), (18.3, 5.1), (19.5, 4.3), (20.4, 2.6), (21.1, 0.7), (21.3, -1.2)]),  # the arch over it
    (0.58, [(15.6, 5.6), (15.6, 4.4), (16.1, 3.5)]),
    (0.50, [(9.9, 4.8), (9.8, 6.3), (10.6, 7.6), (10.7, 9.6)]),                                        # up to the forehead
    (0.56, [(13.6, 6.2), (13.1, 7.7), (13.8, 9.2), (13.4, 11.2)]),
    (0.50, [(17.2, 6.3), (17.7, 7.6), (16.9, 9.0)]),
    (0.50, [(18.0, 1.5), (18.5, 1.7)]),                                                                # single spots
    (0.46, [(12.8, -2.2), (14.4, -2.5)]),
]

# The female's bands: `d` on the back and at the lower end, where it ends (h), half width.
BANDS = [(32.4, 35.0, 0.70, 1.15), (45.2, 46.4, 0.74, 1.15), (54.0, 55.0, 0.76, 1.05), (62.8, 63.2, 0.80, 1.00), (71.6, 71.6, 0.84, 1.00)]
BLOTCH = (49.4, 2.75, 3.6)          # the black one on the back: middle, half length, height
# The male's collar: height, its middle, half width.
COLLAR = ([-9.6, -5.0, 0.0, 6.0, 14.0], [32.6, 31.9, 30.7, 29.6, 28.6], [2.35, 2.05, 1.75, 1.60, 1.95])

FORM = ([0.0, 0.05, 0.16, 0.26, 0.36, 0.52, 0.70, 0.82, 0.91, 1.0], [0.74, 0.78, 0.86, 0.94, 1.04, 1.06, 1.04, 0.98, 0.99, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scale_lines(xs, ys):
    """How much a texel belongs to the dark line of its scale row, 0..1, and a random number for each scale.
    The lines stand upright and waver a little, as each scale sits half a step off the ones above and below."""
    rows = (ys - SKIN_CORNER[1]) / ROW
    row = np.floor(rows)
    bulge = 2.0 * np.abs(rows - row - 0.5) + 0.35 * (row % 2)
    # they arch backwards by more than their distance and are not quite evenly spaced: seen from afar,
    # upright even lines would add up to broad bars that no wrasse has
    arch = 0.0030 * (ys - SKIN_CORNER[1]) ** 2 + 7.0 * paintkit.noise(xs / 26, 0 * xs, 6)
    along = (xs + bulge + arch) / COLUMN
    column = np.floor(along)
    phase = along - column
    chance = paintkit.cell_random(column, row, 5)
    line = paintkit.step(0.06, 0.20, phase) * paintkit.step(0.66, 0.44, phase)
    return line * (0.75 + 0.25 * chance), chance


def soft_band(offset, half, edge=0.16):
    return paintkit.step(half + edge, half - edge, np.abs(offset))


def male_trunk(d, y, h, xs, ys):
    """Green above and behind, rust in front, every scale with a dark line; one blue collar behind the head."""
    line, chance = scale_lines(xs, ys)
    light = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.78, 0.92, 1.0], [(108, 186, 48), (138, 204, 52), (196, 220, 60), (250, 200, 66), (240, 206, 80), (204, 226, 150), (176, 222, 216)])
    dark = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.78, 0.92, 1.0], [(84, 142, 40), (128, 142, 40), (208, 112, 40), (236, 94, 40), (220, 118, 46), (180, 174, 106), (156, 202, 196)])
    green = np.clip(np.interp(d, [36, 52, 70, 78], [0.0, 0.25, 0.70, 0.9]), 0, 1)
    light = paintkit.mix(light, (150, 240, 84), 0.75 * green)
    dark = paintkit.mix(dark, (108, 172, 56), 0.65 * green)
    colour = paintkit.mix(light, dark, 0.92 * line)
    # behind the collar the scales are plain wine red; the hind edge follows them
    offset = d - np.interp(y, COLLAR[0], COLLAR[1])
    half = np.interp(y, COLLAR[0], COLLAR[2])
    reach = half + np.interp(h, [0.0, 0.45, 0.75, 0.92], [3.9, 3.3, 2.4, 0.3]) + 0.7 * (chance - 0.5)
    wine = paintkit.ramp(h, [0.0, 0.35, 0.75], [(120, 28, 48), (196, 42, 52), (250, 96, 44)])
    colour = paintkit.mix(colour, wine, 0.92 * paintkit.step(reach + 0.8, reach - 0.8, offset))
    # before it the shoulder is plain yellow-green
    shoulder = paintkit.ramp(h, [0.0, 0.25, 0.50, 0.70, 0.88, 1.0], [(150, 192, 44), (188, 226, 52), (238, 236, 62), (236, 242, 80), (212, 230, 150), (184, 214, 226)])
    shoulder = shoulder * (1 - 0.09 * line)[..., None]
    shoulder = paintkit.mix(shoulder, (255, 134, 52), 0.75 * paintkit.step(1.0, 0.4, np.hypot((offset + half + 0.6) / 2.4, (y - 1.5) / 8.0)))
    colour = np.where((offset < 0)[..., None], shoulder, colour)
    blue = paintkit.ramp(h, [0.0, 0.25, 1.0], [(62, 172, 246), (84, 202, 255), (76, 190, 255)])
    colour = paintkit.mix(colour, np.array(blue) * 0.45, 0.55 * soft_band(offset, half + 0.32))      # a thin dark seam
    collar = soft_band(offset, half)
    colour = paintkit.mix(colour, blue, collar)
    # the rows of the stalk run out turquoise into the fin
    colour = paintkit.mix(colour, (44, 186, 176), 0.60 * paintkit.step(74.0, 80.0, d + 1.5 * (chance - 0.5)))
    return colour, collar


def female_trunk(d, y, h, t, xs, ys):
    """Golden, orange towards the rear, paler below, with blue bands and a black blotch on the back."""
    line, chance = scale_lines(xs, ys)
    light = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.52, 0.70, 0.84, 1.0], [(196, 176, 34), (236, 204, 40), (255, 222, 52), (255, 210, 56), (255, 188, 96), (255, 204, 196), (246, 216, 246)])
    dark = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.52, 0.70, 0.84, 1.0], [(140, 116, 30), (172, 130, 30), (206, 142, 34), (228, 140, 36), (246, 146, 74), (250, 192, 184), (240, 210, 240)])
    rear = np.interp(d, [36, 50, 66, 76], [0.0, 0.45, 0.85, 0.9]) * paintkit.step(0.98, 0.66, h)
    light = paintkit.mix(light, (255, 172, 44), 0.75 * rear)
    dark = paintkit.mix(dark, (226, 82, 34), 0.85 * rear)
    nape = paintkit.step(33.0, 26.0, d + 8 * (h - 0.2)) * paintkit.step(0.65, 0.35, h)
    light = paintkit.mix(light, (198, 216, 46), 0.85 * nape)
    dark = paintkit.mix(dark, (156, 176, 40), 0.85 * nape)
    colour = paintkit.mix(light, dark, 0.92 * line)
    marked = np.zeros(d.shape)
    jag = 0.55 * (chance - 0.5)
    for above, below, last, half in BANDS:
        offset = d - np.interp(h, [0.0, last], [above, below]) + jag
        width = half * np.interp(h, [0.0, 0.5 * last, last], [1.10, 1.0, 0.72])
        fade = paintkit.step(last + 0.06, last - 0.10, h)
        colour = paintkit.mix(colour, (92, 74, 60), 0.40 * soft_band(offset, width + 0.32) * fade)
        band = soft_band(offset, width) * fade
        colour = paintkit.mix(colour, np.array((88, 194, 255), float) * np.interp(h, [0.0, 0.2], [0.90, 1.0])[..., None], band)
        marked = np.maximum(marked, band)
    # the mark lies between the second and the third band, against the fin
    centre, long, deep = BLOTCH
    away = (np.abs((d - centre) / long) ** 3 + (np.maximum(top(d) - y, 0) / deep) ** 3) ** (1 / 3) + 0.16 * (chance - 0.5)
    blotch = paintkit.step(1.06, 0.92, away)
    colour = paintkit.mix(colour, (26, 20, 40), 0.96 * blotch)
    # the fold behind the pectoral fin
    colour = paintkit.mix(colour, (255, 226, 110), 0.55 * paintkit.step(1.0, 0.5, np.hypot((d - 23.4) / 2.6, (y + 1.0) / 2.6)))
    colour = paintkit.mix(colour, (86, 196, 168), 0.55 * paintkit.step(75.0, 80.0, d + 1.5 * (chance - 0.5)))
    return colour, np.maximum(marked, blotch)


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    colour, plain = male_trunk(d, y, h, xs, ys) if form == "male" else female_trunk(d, y, h, t, xs, ys)
    colour = colour * (1 + 0.06 * (paintkit.noise(d / 5, t * 8, 1) - 0.5) * (1 - plain))[..., None]
    # the lateral line: high on the flank, it drops steeply under the end of the dorsal fin
    lateral = np.interp(d, [22, 30, 50, 61, 66, 79], [8.6, 9.6, 7.8, 4.6, 0.7, 0.2])
    colour *= (1 - 0.13 * (np.abs(y - lateral) < 0.13) * (xs % 9 < 6) * (1 - plain) * (d > 22) * (d < 78))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, caudal_base(form, y / 5.0), 0.95 * paintkit.step(0.0, 0.5, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.03 * paintkit.step(0.0, 0.3, into)) * (1 - 0.20 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 1.45), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys), colour)


def smooth(line):
    """Rounds the corners of a line by cutting them off, twice."""
    line = np.asarray(line, float)
    for _ in range(2):
        a, b = line[:-1], line[1:]
        line = np.concatenate([line[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2), line[-1:]])
    return line


def labyrinth(d, y, slim):
    """Signed distance to the edge of the blue lines, negative inside; lines that meet flow together."""
    wander = 0.16 * (paintkit.noise(d / 1.3, y / 1.3, 71) - 0.5)
    distance = np.stack([paintkit.polyline_distance(d, y, smooth(line))[0] - half * slim for half, line in HEAD_LINES])
    blend = 0.35
    return -blend * np.log(np.sum(np.exp(-distance / blend), axis=0)) + 0.10 + wander


def paint_head(form, y, d, k, ring, t, h, xs, ys):
    """Wine red or mauve, with blue lines that wind over it."""
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    away = labyrinth(d, y, 1.0 if form == "male" else 0.86)
    if form == "male":
        head = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.74, 0.88, 1.0],
                             [(126, 50, 80), (168, 56, 80), (228, 84, 88), (246, 104, 94), (248, 138, 110), (170, 178, 232), (140, 190, 255)])
        nape, blue, rim = np.array((146, 184, 44), float), np.array(SKY, float), (92, 28, 66)
    else:
        head = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.74, 0.88, 1.0],
                             [(176, 92, 96), (214, 98, 116), (244, 122, 128), (255, 140, 136), (255, 156, 156), (246, 180, 208), (226, 200, 240)])
        nape, blue, rim = np.array((190, 196, 44), float), np.array((90, 188, 255), float), (196, 88, 128)
    head = paintkit.mix(head, blue * 0.80, 0.55 * paintkit.step(5.0, 1.5, d) * (h < 0.8))       # the snout is bluer
    # The colour of the shoulder begins on the hind head, above and behind the arch.
    border = np.interp(d, [13.8, 15.5, 17.6, 19.5, 21.0, 22.5], [11.5, 9.9, 8.0, 6.4, 5.2, 3.4])
    behind = paintkit.step(border - 0.25, border + 0.35, y)
    head = paintkit.mix(head, nape * np.interp(h, [0.0, 0.25], [0.88, 1.10])[..., None], behind)
    lines = paintkit.step(0.14, -0.14, away) * (1 - behind)
    head = paintkit.mix(head, rim, 0.45 * paintkit.step(0.55, 0.15, away) * (1 - lines) * (1 - behind) * (h < 0.85))
    head = paintkit.mix(head, blue * np.interp(h, [0.05, 0.30], [0.78, 1.0])[..., None], lines)
    head *= (1 + 0.03 * fleck)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    head *= np.interp(t, *FORM)[..., None]
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 7.0) & (t < 0.9)
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 13.0, (y + 1.0) * 1.2) / 4.0, 0, 1) - 0.09 * lateral * ahead * paintkit.step(1.3, 0.15, edge))[..., None]
    head *= (1 - 0.13 * lateral * (edge < 0.15))[..., None]
    # the free edge of the gill cover: a dark hem, then the crease
    head *= (1 - 0.15 * paintkit.step(GILL_RING - 0.36, GILL_RING - 0.10, ring) * (k > 2.2) * (k < 5.8))[..., None]

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.30 * paintkit.step(1.40, 1.0, socket))[..., None]
    # Fleshy lips: a blue roll over the mouth, set off by a line; the cleft; two nostrils.
    roll = lip + np.interp(d, [0.0, 2.0, 3.6, 5.0], [0.75, 1.05, 0.90, 0.15])
    upper_lip = (d < 5.0) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (108, 194, 255) if form == "male" else (142, 200, 255), 0.90 * upper_lip)
    head *= (1 - 0.22 * (d < 5.0) * (np.abs(y - roll - 0.10) < 0.12))[..., None]
    head = paintkit.mix(head, (62, 48, 104), 0.72 * (d > 0.7) * (d < MOUTH_CORNER + 0.3) * (y > lip - np.where(d > MOUTH_CORNER, 0.16, 0.8)) * (y < lip + 0.24))
    for spot_d, spot_y in ((5.7, 3.3), (6.6, 3.7)):
        head = paintkit.mix(head, (44, 26, 50), 0.70 * (np.hypot(d - spot_d, y - spot_y) < 0.20))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(96, 184, 255), (72, 164, 250), (120, 176, 248), (150, 188, 250)] if form == "male" else [(136, 196, 255), (110, 180, 255), (184, 188, 246), (222, 198, 240)]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], tones)
    colour *= (1 - 0.15 * (np.abs(k - 1.62) < 0.13) * (d > 0.5))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (74, 100, 190), 0.35 * (k < 1.08) * (d > 0.7)) * np.where(d < 0.4, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A yellow ring with a reddish rim round the pupil, blue skin round that, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(110, 190, 255), (84, 164, 240), (64, 124, 200)])
    colour = np.where((radius < 0.70)[..., None], (226, 78, 40), colour)
    colour = np.where((radius < 0.58)[..., None], (255, 208, 70), colour)
    colour = np.where((radius < 0.40)[..., None], (12, 12, 20), colour)
    colour = np.where((radius > 0.89)[..., None], (74, 40, 76) if form == "male" else (150, 66, 100), colour)
    colour = np.where((np.maximum(np.abs(a + 0.36), np.abs(b - 0.38)) < 0.15)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


THIN = 0.115  # half the width of a ray one texel thick


def caudal_base(form, position):
    """Colour where the stalk runs out into the fin; `position` is -1 at its lower edge, 1 at its upper."""
    outer = np.abs(position)
    if form == "male":
        return paintkit.ramp(outer, [0.0, 0.50, 0.68, 1.0], [(40, 160, 214), (50, 160, 190), (176, 60, 58), (186, 50, 62)])
    return paintkit.ramp(position, [-1.0, -0.72, -0.45, 0.45, 0.74, 1.0], [(52, 146, 250), (70, 178, 226), (200, 204, 84), (250, 186, 66), (244, 140, 66), (70, 150, 246)])


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, first, p, q):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.10, 0.16, 0.72, 0.80, 1.0], [(176, 66, 40), (150, 52, 44), (24, 20, 42), (26, 22, 52), (76, 180, 255), (112, 208, 255)])
        ray = np.array((14, 12, 26), float)
    else:
        colour = paintkit.ramp(along, [0.0, 0.14, 0.30, 0.70, 0.78, 1.0], [(214, 120, 42), (170, 78, 52), (62, 44, 82), (48, 52, 112), (70, 158, 255), (118, 196, 255)])
        ray = np.array((34, 30, 66), float)
    colour = colour * (1 + 0.08 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5))[..., None]
    colour = paintkit.mix(colour, ray, 0.45 * (m.ray < THIN) * (along < 0.76))
    notch = np.interp(number, [0, 2, 8, 10], [0.10, 0.07, 0.05, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m, p, q):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.14, 0.20, 0.52, 0.60, 1.0], [(206, 78, 52), (196, 54, 60), (26, 30, 104), (34, 52, 156), (56, 172, 250), (112, 212, 255)])
        ray = np.array((24, 70, 180), float)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.26, 0.34, 0.60, 0.68, 0.84, 0.90, 1.0],
                               [(255, 176, 168), (250, 142, 128), (84, 170, 250), (92, 182, 255), (236, 226, 140), (206, 232, 160), (96, 190, 255), (120, 200, 255)])
        ray = np.array((84, 126, 176), float)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5))[..., None]
    colour = paintkit.mix(colour, ray, 0.34 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def caudal_end(form, outer):
    """How far back the tail fin reaches: `outer` is 0 at its middle ray and 1 at both edges."""
    if form == "male":      # a lyre
        return np.interp(outer, [0.0, 0.42, 0.58, 0.70, 0.82, 1.0], [91.4, 92.0, 93.4, 95.6, 98.4, 99.8])
    return np.interp(outer, [0.0, 0.5, 0.8, 1.0], [94.2, 94.3, 94.8, 95.9])


def paint_caudal(form, m, p, q):
    position = m.position * 2 - 1
    outer = np.abs(position)
    if form == "male":
        inside = paintkit.ramp(m.along, [0.0, 0.25, 0.85], [(56, 186, 220), (62, 164, 255), (96, 194, 255)])
        # some membranes carry reddish dashes
        dash = (np.abs(m.across - 0.5) < 0.30) & (paintkit.noise(m.along * 7 + 3.7 * m.cell, m.cell * 1.0, 62) > 0.62) & (m.along > 0.22) & (m.along < 0.80)
        inside = paintkit.mix(inside, (150, 88, 150), 0.55 * dash)
        band = paintkit.ramp(m.along, [0.0, 0.45, 0.80, 1.0], [(224, 72, 64), (214, 58, 76), (130, 56, 146), (50, 62, 196)])
        colour = paintkit.mix(inside, band, paintkit.step(0.54, 0.62, outer))
        colour = paintkit.mix(colour, (90, 190, 255), paintkit.step(0.85, 0.89, outer) * paintkit.step(0.0, 0.10, m.along))
        ray = np.where((outer > 0.58)[..., None], np.array((104, 30, 70), float), np.array((26, 88, 206), float))
        ray = np.where((outer > 0.84)[..., None], colour, ray)     # the hem is plain
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.80, 1.0], [(70, 170, 252), (72, 160, 252), (96, 184, 255), (150, 212, 255)])
        # the gold of the stalk runs out along the middle rays, one further than the next
        gold = np.interp(position, [-0.62, -0.30, 0.30, 0.62, 0.84], [0.0, 0.34, 0.56, 0.62, 0.0]) + 0.16 * (paintkit.cell_random(m.cell, 0, 61) - 0.5)
        colour = paintkit.mix(colour, paintkit.ramp(position, [-0.5, 0.2, 0.8], [(196, 206, 92), (252, 190, 70), (246, 144, 70)]), 0.92 * paintkit.step(gold + 0.10, gold - 0.14, m.along))
        ray = np.array((32, 92, 196), float)
    colour = colour * (1 + 0.07 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    return rays_of(m, colour, ray, THIN, 0.36, branch=0.45), m.inside & (p <= caudal_end(form, outer) - 0.25 * np.sin(np.pi * m.across)) & (m.along <= 1.03)


def paint_pectoral(form, m, p, q):
    """Clear, with fine rays and a bluish tip; slits between the rays let the flank show through."""
    tone = [(255, 190, 80), (244, 200, 120), (190, 186, 180), (128, 156, 214)] if form == "male" else [(255, 214, 120), (255, 214, 150), (228, 214, 206), (164, 194, 244)]
    colour = paintkit.ramp(m.along, [0.0, 0.25, 0.65, 0.95], tone)
    colour = paintkit.mix(colour, (150, 84, 60) if form == "male" else (214, 140, 80), 0.50 * (m.ray < THIN) * (m.along < 0.7))
    # the upper corner is dark blue
    colour = paintkit.mix(colour, (48, 70, 170) if form == "male" else (84, 126, 224), 0.75 * paintkit.step(0.34, 0.14, m.position) * paintkit.step(0.62, 0.86, m.along))
    fine = m.ray < 0.15
    slit = (m.along > 0.24) & (m.along < 0.90 - 0.06 * (m.position < 0.35)) & ~fine
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit | (m.inside & fine & (m.along <= 1))


def paint_pelvic(form, m, p, q):
    tone = [(196, 206, 176), (120, 186, 250), (70, 160, 255)] if form == "male" else [(250, 206, 214), (206, 200, 246), (132, 190, 255)]
    colour = paintkit.ramp(m.along, [0.0, 0.4, 1.0], tone)
    return rays_of(m, colour, (92, 124, 200), THIN, 0.4, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, *a: paint_dorsal(form, a[0], 0, *a[1:]), "dorsal_2": lambda form, *a: paint_dorsal(form, a[0], DORSAL_SPLIT, *a[1:]),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (120, 60, 84)), ("gills", (112, 66, 58)), ("crease", (140, 116, 70)), ("stump", (60, 130, 160))),
         "female": (("mouth", (150, 76, 92)), ("gills", (190, 104, 80)), ("crease", (206, 146, 110)), ("stump", (130, 170, 140)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin_mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin_mask] = paint_skin(form, skin_mask, attrs)[skin_mask]
    alpha |= skin_mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    ragged = SKIN_CUT.copy()    # and with the skin goes what the line above has spread beyond its hind edge
    for _ in range(2):
        ragged[:, 1:] |= ragged[:, :-1] & ~skin_mask[:, 1:]
    alpha &= ~ragged
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(p, q, parts[name].rays), p, q)
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(p, q, *parts[name].rays[-1])
            seam = mask & ~fin_alpha & (near < 0.19) & (up < 0.95)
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


def paddle(clip, cycles, swing, beat, tilt, lift=0.0):
    """Both pectoral fins beat up and down together, as a wrasse rows: `swing` is how far they stand out
    from the flank, `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes
    backwards on the way down and on the way up."""
    for side in ("right", "left"):
        def pose(phase, side=side):
            up = np.radians(lift + beat * animkit.sine(phase, cycles))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, 180))
            slant = np.radians(48 + tilt * animkit.sine(phase, cycles, 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(slant), -np.sin(slant)))
        clip.rotate(f"pectoral_{side}", pose)


def animations():
    clips = {}

    def fold(clip, dorsal, below):
        """Lowers the dorsal and anal fins to the given shares of their height by sinking them into the body.
        Both halves of the dorsal fin sink alike, so it stays one fin."""
        for bone, share_, height in (("dorsal_fin_1", dorsal, 4.2), ("dorsal_fin_2", dorsal, 4.2), ("anal_fin", below, -3.4)):
            clip.hold(bone, "position", (0, -(1 - share_) * height * UNIT, 0))

    # Hovering: the pectoral fins row gently in time; the tail only sways, the fish breathes.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.2, 100), ("caudal_fin", 3.4, 150)])
    paddle(idle, 4, 50, 27, 18, lift=-2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows, two and a half strokes a second, each lifting it a hair, with an almost
    # straight body; only the tail follows with a slight, slower wave.
    swim = animkit.Clip(1.2, 48)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.7, 60), ("tail", 3.4, 115), ("caudal_fin", 5.4, 175)], cycles=2)
    paddle(swim, 3, 60, 42, 26)
    swim.track("root", "position", lambda phase: (0, -0.012 * animkit.sine(phase, 3, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.70, 0.80)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 55), ("tail", 16.0, 112), ("caudal_fin", 19.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.09, -0.02, 1), (-0.12, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 9, sign * 6))
    fold(dart, 0.25, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = (GROUND + half_width(27)) * UNIT
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.16 * max(0.0, -curl(phase)) + 0.055 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.12, -0.05, 1), (-0.1, 1, 0)))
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
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    pictures = {file: layout_picture(fish) if args.layout else paint(form, fish, fin_parts) for form, file in TEXTURES.items()}
    for file, picture in pictures.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", to_units(fish).json(bounds=(1, 1, 0.05)))
    check_layout(fish)
