"""Pearly razorfish (Xyrichtys novacula): model, two textures and animations.

    python tools/species/pearly_razorfish.py            writes the four asset files
    python tools/species/pearly_razorfish.py --layout   writes textures that show the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the snout to the end
of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the entity's
origin, with the belly at 0.2. The outline is the middle of two females and two males photographed from the
side, whose depth is 0.27 to 0.30 of the length; fin counts are those of FishBase (D IX,12; A III,12), as is
the forehead, whose front is a sharp edge.

One model carries two textures: females are salmon pink with a red back and a patch of pearly scales behind
the pectoral fin; large males are pearly beige with a fine blue line on every scale and a blue labyrinth on
the orange anal and tail fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "pearly_razorfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 180       # texels per unit: a texel is about a third of a millimetre of fish
EYE_DENSITY = 230
LENGTH = 2.56
AXIS = 0.545        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The forehead rises almost straight from the
# lips, and the head is a wedge there: thin at the front, as wide as the trunk only at the gill cover.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.432, 0.362, 0.020),
    (0.020, 0.532, 0.330, 0.031),
    (0.050, 0.634, 0.308, 0.042),
    (0.080, 0.700, 0.290, 0.051),
    (0.115, 0.754, 0.272, 0.060),
    (0.180, 0.818, 0.247, 0.074),
    (0.255, 0.862, 0.229, 0.086),
    (0.360, 0.896, 0.213, 0.098),
    (0.500, 0.913, 0.203, 0.107),
    (0.700, 0.922, 0.200, 0.110),
    (0.960, 0.918, 0.203, 0.107),
    (1.200, 0.895, 0.225, 0.099),
    (1.400, 0.857, 0.256, 0.088),
    (1.600, 0.806, 0.296, 0.075),
    (1.860, 0.733, 0.352, 0.056),
    (2.000, 0.704, 0.380, 0.046),
    (2.140, 0.698, 0.392, 0.034),
    (2.240, 0.700, 0.390, 0.022),
])
MOUTH_CORNER = 0.115
JOINTS = (1.20, 1.86, 2.14)       # body | rear | tail | caudal fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Six facets a side: a blade, but a rounded one.
BODY_SHAPE = [(0.42, 0.045), (0.86, 0.220), (1.00, 0.500), (0.88, 0.755), (0.50, 0.940)]
TAIL_SHAPE = [(0.50, 0.060), (0.88, 0.230), (1.00, 0.500), (0.90, 0.740), (0.54, 0.930)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.002, 0.008, 0.013, 0.013, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and low, slanting down a little."""
    return 0.396 - d * (0.396 - 0.378) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.46 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, ridge, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*ridge, z(d)), (*side, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.002, z(d)), (0, m - 0.002, z(d))])


GILL_SWEEP = [0.455, 0.465, 0.505, 0.550, 0.525, 0.435, 0.375]  # the rear edge of the gill cover
GILL_SHAPE = [(0.40, 0.040), (0.82, 0.200), (1.00, 0.500), (0.90, 0.750), (0.52, 0.935)]


def rings():
    corner = section(MOUTH_CORNER, [(0.20, 0.022), (0.62, 0.150), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, GILL_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.005)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (0.045, 0.065, 0.085, 0.090, 0.085, 0.065, 0.045)
    return [
        snout(0.004, (0.009, 0.428), (0.017, 0.415)),
        snout(0.050, (0.010, 0.622), (0.031, 0.520)),
        corner,
        section([0.180, 0.180, 0.180, 0.180, 0.180, 0.172, 0.165], [(0.20, 0.018), (0.64, 0.075), (1.0, 0.550), (0.88, 0.770), (0.50, 0.940)]),
        # the eye sits on the flat between this ring and the one before
        section([0.360, 0.360, 0.360, 0.365, 0.345, 0.310, 0.280], [(0.32, 0.024), (0.72, 0.095), (1.0, 0.520), (0.89, 0.760), (0.51, 0.937)]),
        gill,
        shoulder,
        section([0.80, 0.80, 0.80, 0.81, 0.81, 0.79, 0.77], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.52, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 8, 10, 11
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=0.262, y=0.705, radius=0.054)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (412, 2), "pectoral": (412, 92), "pelvic": (190, 214), "jaw": (368, 164), "eye": (406, 164),
          "mouth": (442, 164), "gills": (454, 164), "crease": (466, 164), "stump": (478, 164), "tooth": (490, 164),
          "dorsal_1": (2, 148), "dorsal_2": (190, 148), "anal": (2, 192)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 0.37, 1.93, 1.14, 1.96
DORSAL_RAYS = 21                # IX,12
DORSAL_SPLIT = 10               # this ray ends the front part of the fin and begins the rear part
SPINES = 9


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 5, 9, 14, 18, 19, 20], [0.105, 0.130, 0.140, 0.150, 0.158, 0.178, 0.184, 0.172, 0.135])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 10, 20], [28, 40, 48, 60])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.linspace(ANAL_START, ANAL_END, 15)
    lengths = np.interp(np.arange(15), [0, 1, 2, 4, 8, 12, 13, 14], [0.060, 0.095, 0.120, 0.145, 0.165, 0.178, 0.168, 0.130])
    anal = lean(bases, lengths, np.linspace(42, 60, 15), down=True)

    # Tail fin: short, its hind edge almost straight, the corners hardly rounded.
    spread = np.linspace(-1, 1, 14)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.7, 0.9, 1.0], [LENGTH, LENGTH - 0.004, LENGTH - 0.016, LENGTH - 0.036, LENGTH - 0.075])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.4, 0.7, 0.9, 1.0], [0, 0.092, 0.160, 0.202, 0.212])
    caudal = [((2.165, AXIS + 0.146 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [0.18, 0.25, 0.320, 0.365, 0.375, 0.345])
        angle = np.radians(-2 + 24 * t)
        base = np.array([0.008 * t, 0.044 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # The pelvic is pointed: its first soft ray is much the longest.
    pelvic_tips = [(0.225, 0.040), (0.300, 0.026), (0.235, 0.002), (0.175, -0.018), (0.130, -0.034), (0.095, -0.045)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.024, -0.024, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 6, 10], pad=0.015, embed=0.045),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 4, 8, 10], pad=0.015, embed=0.045),
        "anal": Fin(anal, [0, 3, 8, 12, 14], pad=0.015, embed=0.045),
        "caudal": Fin(caudal, [0, 2, 6, 7, 11, 13], pad=0.015, embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], pad=0.015, embed=0.030),
        "pelvic": Fin(pelvic, [0, 1, 5], pad=0.015, embed=0.035),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.098, 0.425, z(0.590)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.40, -0.08, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.030, 0.222, z(0.600)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.16, -0.24, 0.94], [0.70, 0.70, 0.1])
# The dorsal and anal fins fold by shrinking in height. Both halves of the dorsal fin do so from the point on the
# back where they meet; a sloping base would lift off the body then, so the bone also turns to follow it again.
DORSAL_1_PIVOT = DORSAL_2_PIVOT = (0, float(top(JOINTS[0])), z(JOINTS[0]))
ANAL_PIVOT = (0, float(bot(ANAL_START)), z(ANAL_START))
ROOT_Y = 0.55
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, ROOT_Y, 0))
    body = model.bone("body", "root", (0, ROOT_Y, z(0.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.368, z(0.125)))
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
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 2 and k >= WIDEST:       # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.52, z(0.05)), island="mouth")
        elif i == GILL_RING and k > 0:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 1 <= k <= 3 else "crease"
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 3)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth, slim in ((FIRST_REAR, rear, 0.09, 0.84), (FIRST_TAIL, tail, 0.06, 0.82), (FIRST_CAUDAL, caudal, 0.045, 0.72)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (slim, 0.95, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # A wall across the end of the stalk: the skin behind it is cut ragged, and without the wall one would look
    # through those holes into the hollow fish.
    end = loft.rings[FIRST_CAUDAL]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (3, 4, 5, 6)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("stump", 4), outward=(0, 0, 1), island="stump")

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.010):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below]
    chin = Loft([jaw_ring(-0.006, tongue=0.001), jaw_ring(0.050, 1.02), jaw_ring(MOUTH_CORNER + 0.004, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.35, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # The canines at the front of each jaw stick out of the closed mouth, curving forward.
    lip = mouth(0.0)
    for side in (1, -1):
        body.add([(side * 0.004, lip + 0.006, z(0.010)), (side * 0.010, lip + 0.006, z(0.022)), (side * 0.007, lip - 0.016, z(-0.012))], patch("tooth", 3), outward=(side, 0, -1), island="tooth")
        jaw.add([(side * 0.011, lip - 0.004, z(0.008)), (side * 0.015, lip - 0.004, z(0.022)), (side * 0.013, lip + 0.016, z(-0.012))], patch("tooth", 3), outward=(side, 0, -1), island="tooth")

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 2), (EYE_QUAD + 1, 2), (EYE_QUAD + 1, 3), (EYE_QUAD, 3))]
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.016) for a in angles]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.0115)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there, `t` the way over the skin: both 0 on the back, 1 on the belly.

COLUMN, ROW = 10.0, 9.5             # texels of a scale: some 27 along the side, as on the fish
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.94, 1.0, 1.03, 1.03, 1.0, 0.96, 0.96, 0.99])
PATCH_AT = dict(d=0.93, h=0.67)     # the pearly scales


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


class Scales:
    """The scale each texel of the trunk belongs to and where on it the texel lies: `u` along the fish, `v` down it,
    both -0.5..0.5. `line` is the distance in texels from the upright line on each scale; the lines of the scales
    above and below join to a wavy one."""

    def __init__(self, mask, d, t, staggered):
        ys = np.mgrid[0:HEIGHT, 0:WIDTH][0]
        some = mask.any(axis=0)
        first, last = np.argmax(mask, axis=0), mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
        columns = np.arange(mask.shape[1])
        first, girth = np.interp(columns, columns[some], first[some]), np.interp(columns, columns[some], (last - first)[some])
        rows = (ys + 0.5 - first - 0.47 * girth) / ROW
        self.row = np.floor(rows).astype(int)
        self.v = rows - self.row - 0.5
        texel = d * DENSITY
        wander = 5.0 * (paintkit.noise(texel / 60, rows / 4.0, 51) - 0.5)
        slant = -1.7 * self.v          # each scale's line leans, the next begins a little further on
        along = (texel + slant + wander) / COLUMN + 0.045 * rows
        # behind `staggered` every other row is shifted by half a scale, as scales lie
        stagger = 0.5 * (self.row % 2) * (d > staggered)
        along = along + stagger
        self.column = np.floor(along).astype(int)
        self.u = along - self.column - 0.5
        self.line = np.abs(self.u) * COLUMN
        self.chance = paintkit.cell_random(self.column, self.row, 5)


def male_trunk(d, y, h, t, scales):
    colour = paintkit.ramp(h, [0.0, 0.10, 0.28, 0.50, 0.72, 0.88, 1.0],
                           [(188, 176, 164), (212, 196, 186), (240, 218, 210), (255, 234, 224), (255, 240, 232), (255, 246, 242), (255, 248, 246)])
    colour = paintkit.mix(colour, (214, 224, 178), 0.30 * paintkit.step(0.85, 0.45, h) * paintkit.step(0.6, 1.0, d) * paintkit.step(1.9, 1.5, d))
    colour = paintkit.mix(colour, CAUDAL_BASE["male"], 0.75 * paintkit.step(1.70, 2.16, d))
    # yellow behind the root of the pectoral fin
    colour = paintkit.mix(colour, (255, 236, 112), 0.85 * paintkit.step(1.15, 0.55, np.hypot((d - 0.585) / 0.060, (y - 0.440) / 0.095)))
    # the blue lines: weaker on the back; on the stalk they shorten to upright drops
    strength = np.interp(h, [0.02, 0.16, 0.36, 0.86, 0.96, 1.0], [0.24, 0.40, 0.70, 0.74, 0.45, 0.12]) * (0.82 + 0.18 * scales.chance)
    stalk = paintkit.step(1.60, 1.90, d)
    line = paintkit.step(1.45, 0.65, scales.line) * paintkit.step(0.62, 0.48, np.abs(scales.v)) * (1 - stalk)
    drop = paintkit.step(1.12, 0.78, np.hypot(scales.line / 2.1, scales.v * ROW / 3.4)) * stalk
    # a faint shade beside each line keeps the pattern calm from afar, where the game picks single texels
    colour = paintkit.mix(colour, (196, 200, 255), 0.42 * strength * paintkit.step(4.5, 1.5, scales.line) * (1 - stalk))
    colour = paintkit.mix(colour, (122, 152, 255), np.clip(strength * np.maximum(line, drop), 0, 0.95) * paintkit.step(2.20, 2.12, d))
    return colour


def female_trunk(d, y, h, t, scales):
    colour = paintkit.ramp(h, [0.0, 0.07, 0.18, 0.40, 0.62, 0.80, 0.92, 1.0],
                           [(218, 76, 72), (230, 98, 92), (250, 136, 126), (255, 160, 150), (255, 176, 164), (255, 192, 178), (255, 212, 200), (255, 226, 216)])
    # the belly before the anal fin is pale, almost lilac white, and the shoulder yellowish
    front = paintkit.step(1.16, 0.80, d)
    colour = paintkit.mix(colour, (255, 232, 196), 0.70 * front * paintkit.step(0.26, 0.52, h) * paintkit.step(1.05, 0.70, d))
    colour = paintkit.mix(colour, (255, 234, 244), 0.85 * front * paintkit.step(0.56, 0.74, h))
    # orange dots, one to a scale, on that belly
    dots = paintkit.step(2.5, 1.5, np.hypot(scales.u * COLUMN, scales.v * ROW))
    colour = paintkit.mix(colour, (255, 158, 74), 0.70 * dots * paintkit.step(1.12, 1.00, d) * paintkit.step(0.56, 0.66, h) * paintkit.step(0.97, 0.90, h))
    # fine pale blue dashes on the scales of the hind body
    dash = paintkit.step(1.35, 0.65, scales.line) * (np.abs(scales.v) < 0.34)
    colour = paintkit.mix(colour, (166, 216, 246), 0.62 * dash * paintkit.step(0.98, 1.18, d) * paintkit.step(2.05, 1.90, d) * np.interp(h, [0.22, 0.45, 0.92, 1.0], [0.0, 0.75, 1.0, 0.4]))
    # a row of pale scale edges below the dorsal fin
    way = h * (top(d) - bot(d)) * DENSITY
    scallop = 6.5 + 2.2 * np.abs(((d * DENSITY / COLUMN) % 1) - 0.5) * 2
    colour = paintkit.mix(colour, (255, 226, 178), 0.78 * paintkit.step(1.7, 0.8, np.abs(way - scallop)) * paintkit.step(0.46, 0.62, d) * paintkit.step(1.92, 1.78, d))
    # the red blot on the upper flank
    blot = np.hypot((d - 0.90) / 0.066, (h - 0.27) / 0.110) + 0.45 * (paintkit.noise(d / 0.035, y / 0.035, 31) - 0.5)
    colour = paintkit.mix(colour, (244, 62, 48), 0.74 * paintkit.step(1.15, 0.45, blot))
    # The pearly patch: some whole scales of shining white with silver blue rims, red between them.
    centre_d = d - scales.u * COLUMN / DENSITY
    centre_h = h - scales.v * ROW / DENSITY / (top(d) - bot(d))
    away = np.hypot((centre_d - PATCH_AT["d"] - 0.25 * (centre_h - PATCH_AT["h"])) / 0.155, (centre_h - PATCH_AT["h"]) / 0.115) + 0.35 * (scales.chance - 0.5)
    colour = paintkit.mix(colour, (250, 112, 100), 0.55 * paintkit.step(1.45, 0.95, np.hypot((d - PATCH_AT["d"]) / 0.155, (h - PATCH_AT["h"]) / 0.115)))
    ahead = scales.u + 0.9 * scales.v * scales.v       # the free edge of a scale is round and looks backwards
    pearl = away < 1.0
    colour = np.where(pearl[..., None], np.where((ahead > 0.34)[..., None], (246, 150, 150), np.where((ahead > 0.10)[..., None], (150, 218, 255), (255, 255, 255))), colour)
    # the root of the pectoral fin
    colour = paintkit.mix(colour, (255, 214, 176), 0.70 * paintkit.step(1.1, 0.6, np.hypot((d - 0.585) / 0.05, (y - 0.430) / 0.075)))
    return paintkit.mix(colour, CAUDAL_BASE["female"], 0.9 * paintkit.step(1.95, 2.18, d))


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = share(d, y)
    scales = Scales(mask, d, t, 1.78 if form == "male" else 0.0)
    colour = (male_trunk if form == "male" else female_trunk)(d, y, h, t, scales)
    colour *= (1 + 0.035 * (paintkit.noise(d * 9, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.018) * (d > DORSAL_START) * (d < DORSAL_END + 0.03) - 0.10 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 0.03))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.0, 0.7, into))
    colour *= ((1 - 0.08 * paintkit.step(0.0, 0.3, into)) * (1 - 0.18 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 45), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.15 * paintkit.step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 5.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h), colour)


def gill_edge(y):
    """Length at which the edge of the gill cover lies at a height."""
    ring = section(GILL_SWEEP, GILL_SHAPE)
    return np.interp(y, ring[::-1, 1], ring[::-1, 2] + LENGTH / 2)


def forehead(y):
    """Length at which the front edge of the head lies at a height."""
    way = np.linspace(0, 0.45, 91)
    front = np.interp(y, top(way), way)
    return np.where(y < mouth(0.0), np.interp(y, bot(way)[::-1], way[::-1]), front)


HEAD_LINES = {"male": 11.0, "female": 9.0}


def paint_head(form, y, d, k, ring, t, h):
    male = form == "male"
    if male:
        head = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.50, 0.75, 0.92, 1.0],
                             [(190, 182, 172), (212, 198, 186), (242, 212, 184), (255, 214, 164), (255, 220, 172), (255, 238, 222), (255, 246, 242)])
        tone, strength = (116, 146, 255), 0.80
    else:
        head = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.50, 0.75, 0.92, 1.0],
                             [(220, 112, 98), (236, 144, 124), (252, 188, 156), (255, 220, 172), (255, 230, 176), (255, 234, 226), (255, 238, 246)])
        # the front of the forehead is greyish olive
        head = paintkit.mix(head, (206, 176, 138), 0.60 * paintkit.step(0.115, 0.03, d - forehead(y)) * paintkit.step(0.42, 0.52, y))
        tone, strength = (112, 200, 238), 0.74
    head *= np.interp(t, *FORM)[..., None]

    # Lines from the eye and forehead down to the throat. In front they follow the forehead, behind the edge of
    # the gill cover, so their place is a share of the way from one to the other.
    front, hind = forehead(y), gill_edge(y)
    way = (d - front) / (hind - front)
    waver = 0.62 * (paintkit.noise(d / 0.16, y / 0.075, 61) - 0.5) * paintkit.step(0.02, 0.12, d)
    at = way * HEAD_LINES[form] + waver
    number = np.floor(at)
    width = (hind - front) * DENSITY / HEAD_LINES[form]
    off = np.abs(at - number - 0.5) * width
    thick = 1.10 if male else 1.35
    line = paintkit.step(thick + 0.45, thick - 0.45, off)
    # they begin at different heights: before the eye they reach up the forehead, behind it they end on the cheek
    before = way < 0.34
    ceiling = np.where(before, 0.755, np.interp(way, [0.34, 0.60, 0.80, 1.0], [0.640, 0.650, 0.610, 0.570]) + 0.05 * (paintkit.cell_random(number, 0, 8) - 0.5))
    floor = np.interp(way, [0.0, 0.15, 0.25, 0.6, 1.0], [0.470, 0.435, 0.330, 0.255, 0.285]) + 0.03 * (paintkit.cell_random(number, 0, 9) - 0.5)
    seen = paintkit.step(0.0, 0.012, ceiling - y) * paintkit.step(0.0, 0.012, y - floor) * (number >= 0) * (number < HEAD_LINES[form])
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    seen = seen * (socket > 1.22)
    head = paintkit.mix(head, tone, strength * line * seen)
    if male:    # loose strokes above the cheek and on the nape, as on the trunk
        texel = d * DENSITY + 8 * (paintkit.noise(d * 12, y * 14, 71) - 0.5) + 0.35 * y * DENSITY
        stroke = paintkit.step(1.6, 0.8, np.abs((texel / 9.0) % 1 - 0.5) * 9.0) * (paintkit.noise(texel / 9.0, y / 0.05, 72) > 0.36)
        head = paintkit.mix(head, tone, 0.45 * stroke * (d > EYE["d"] + 0.07) * (y > ceiling + 0.03) * (h > 0.05))

    # Form: the preopercle as a soft step, the free edge of the gill cover as a pale membrane before the crease.
    edge = np.abs(way - 0.74) * (hind - front)
    cheek = (y < 0.60) & (y > 0.27)
    head *= (1 - 0.07 * cheek * paintkit.step(0.030, 0.004, edge) * (way < 0.74))[..., None]
    head *= (1 + 0.04 * np.clip(1 - np.hypot(d - 0.30, y - 0.47) / 0.15, 0, 1))[..., None]
    head = paintkit.mix(head, (206, 214, 250) if male else (255, 236, 214), 0.65 * (ring > GILL_RING - 0.10) * (k > 1.6) * (k < 5.5))
    # The bow: the edge itself catches the light, in males it is lined with blue.
    bow = (d - front) * DENSITY
    head = paintkit.mix(head, (176, 200, 252) if male else (236, 200, 172), 0.60 * paintkit.step(2.2, 1.0, bow) * (y > 0.45))

    head *= (1 - 0.18 * paintkit.step(1.45, 1.0, socket))[..., None]
    # Pale lips, the cleft and two nostrils.
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    roll = np.interp(d, [0.0, 0.05, 0.12, 0.135], [0.034, 0.036, 0.024, 0.004])
    upper_lip = (d < 0.135) & (y > lip) & (y < lip + roll)
    head = paintkit.mix(head, (255, 224, 226) if male else (246, 206, 214), 0.90 * upper_lip)
    head *= (1 - 0.16 * (d < 0.130) * (np.abs(y - lip - roll - 0.004) < 0.004))[..., None]
    chin = (y < lip) * paintkit.step(0.24, 0.10, d)
    head = paintkit.mix(head, (255, 238, 236) if male else (246, 226, 240), 0.90 * chin)
    head = paintkit.mix(head, (120, 60, 66), 0.72 * (d > 0.004) * (d < MOUTH_CORNER + 0.010) * (y < lip + 0.0055) * (y > lip - np.where(d > MOUTH_CORNER, 0.005, 0.02)))
    for spot_d, spot_y in ((0.172, 0.728), (0.196, 0.752)):
        head = paintkit.mix(head, (90, 66, 70), 0.34 * (np.hypot(d - spot_d, y - spot_y) < 0.0050))
    return head


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    tones = [(255, 222, 224), (252, 214, 214), (255, 238, 236), (255, 246, 244)] if form == "male" else [(246, 204, 214), (240, 192, 204), (246, 226, 240), (250, 238, 246)]
    colour = paintkit.ramp(k, [1.0, 1.8, 3.0, 4.0], tones)
    colour *= (1 - 0.08 * (np.abs(k - 1.55) < 0.10) * (d > 0.01))[..., None]  # the lower lip ends in a fold
    return colour * np.where(d < 0.004, 0.90, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A golden ring round the pupil, then the iris: orange in females; blue in males, magenta above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    if form == "male":
        colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.1, 0.45, 0.9], [(236, 224, 176), (150, 160, 240), (196, 110, 220), (232, 96, 160)])
        inner, rim = (255, 240, 110), (150, 140, 170)
    else:
        colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(240, 176, 84), (238, 136, 48), (222, 92, 60)])
        inner, rim = (255, 214, 92), (150, 88, 72)
    colour = paintkit.mix(colour, inner, 0.95 * (radius < 0.62))
    colour = np.where((radius < 0.42)[..., None], (14, 16, 30), colour)
    colour = np.where((radius > 0.90)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.009), np.abs(b - 0.011)) < 0.0046)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


CAUDAL_BASE = {"male": (255, 206, 146), "female": (248, 160, 146)}
BLUE = (116, 158, 255)      # the males' labyrinth
THIN = 0.0032               # half the width of a ray one texel thick


def labyrinth(m, length, spacing, slope, seed, first=0):
    """Bands running obliquely over the fin that wander, join and break, as the males' labyrinth: 0..1. `length` is
    that of the rays, `spacing` the distance of two bands along the fin, both in units."""
    along = (first + m.cell + m.across)
    out = m.along * length
    wander = paintkit.noise(along * 0.9, out / 0.045, seed) - 0.5
    phase = along * m_gap(m) / spacing + slope * out / spacing + 1.15 * wander
    wave = np.abs(phase - np.floor(phase) - 0.5) * 2
    # bridges tie two bands together here and there
    bridge = paintkit.noise(along * 1.6 + 7, out / 0.022, seed + 1) > 0.80
    return paintkit.step(0.62, 0.40, wave) * ~bridge


def m_gap(m):
    """The membranes' usual width at the base: a constant, so that a pattern runs on over the rays."""
    return {15: 0.0586, 14: 0.030}.get(m.count, 0.075)


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.30, 0.75, 0.92, 0.94, 1.0], [(226, 214, 206), (240, 214, 188), (248, 204, 156), (250, 194, 140), (134, 160, 246), (142, 170, 250)])
        colour = paintkit.mix(colour, (252, 176, 112), 0.45 * paintkit.step(9, 19, number) * (along < 0.92))
        band = np.abs(((along * 3.3 + 0.42 * number + 0.5 * (paintkit.noise(number, along * 3, 91) - 0.5)) % 1) - 0.5) * 2
        colour = paintkit.mix(colour, (150, 176, 244), 0.60 * paintkit.step(0.46, 0.24, band) * (along > 0.10) * (along < 0.88) * paintkit.step(3, 11, number))
        ray = np.array((214, 172, 150), float)
    else:
        colour = paintkit.ramp(along, [0.0, 0.35, 0.90, 0.93, 1.0], [(214, 78, 74), (232, 84, 76), (226, 70, 66), (246, 150, 140), (248, 160, 150)])
        ray = np.array((190, 48, 54), float)
    colour = colour * (1 + 0.05 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.12 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, np.where(number < SPINES, 0.60, 0.42) * (m.ray < THIN) * (along < 0.93))
    notch = np.interp(number, [0, 4, 9, 11], [0.14, 0.09, 0.07, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    length = np.interp(m.cell + m.across, [0, 2, 4, 8, 12, 14], [0.06, 0.12, 0.145, 0.165, 0.178, 0.13])
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.70, 0.91, 0.93, 1.0], [(252, 220, 140), (255, 200, 110), (255, 172, 88), (250, 156, 84), (110, 130, 246), (120, 144, 250)])
        colour = paintkit.mix(colour, BLUE, 0.85 * labyrinth(m, length, 0.053, -0.75, 81) * (m.along > 0.03) * (m.along < 0.86))
        ray = np.array((230, 146, 76), float)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.90, 0.93, 1.0], [(248, 130, 122), (238, 96, 92), (230, 80, 80), (150, 206, 244), (160, 212, 246)])
        phase = (m.cell + m.across) * 0.92 - m.along * 0.85 + 0.35 * (paintkit.noise(m.position * 14, m.along * 2, 83) - 0.5)
        colour = paintkit.mix(colour, (150, 214, 246), 0.80 * paintkit.step(0.50, 0.32, np.abs(phase - np.floor(phase) - 0.5) * 2) * (m.along < 0.88))
        ray = np.array((206, 66, 72), float)
    colour = colour * (1 - 0.08 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.30 * (m.ray < THIN) * (m.along < 0.9))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.80, 1.0], [CAUDAL_BASE[form], (255, 186, 128), (255, 208, 122), (240, 224, 116)])
        # upright bars, broken where they cross a ray and shifted a little from membrane to membrane
        shift = 0.42 * (paintkit.cell_random(m.cell, 0, 85) - 0.5) + 0.10 * (m.cell % 2)
        phase = m.along * 7.2 + shift + 0.6 * (paintkit.noise(m.position * 5, m.along * 4, 86) - 0.5)
        bars = paintkit.step(0.62, 0.38, np.abs(phase - np.floor(phase) - 0.5) * 2) * (m.ray > 0.0020)
        colour = paintkit.mix(colour, BLUE, 0.78 * bars * (m.along > 0.06) * (m.along < 0.93) * paintkit.step(1.0, 0.84, outer))
        ray = np.array((240, 160, 96), float)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.62, 0.90, 1.0], [CAUDAL_BASE[form], (240, 150, 136), (216, 124, 112), (190, 92, 92), (178, 80, 84)])
        phase = m.along * 6.0 + 0.10 * (m.cell % 2) + 0.4 * (paintkit.noise(m.position * 5, m.along * 4, 87) - 0.5)
        colour = paintkit.mix(colour, (236, 176, 150), 0.32 * paintkit.step(0.5, 0.3, np.abs(phase - np.floor(phase) - 0.5) * 2) * (m.along > 0.10) * (m.along < 0.92))
        ray = np.array((180, 88, 86), float)
    colour = colour * (1 + 0.05 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    return paintkit.mix(colour, ray, 0.40 * (m.ray < THIN) * (m.along < 0.95)), m.inside & (m.along <= 1)


def paint_pectoral(form, m):
    """Clear: rays with slits between them that let the flank show through."""
    tone = [(255, 226, 130), (252, 226, 176), (246, 226, 206), (242, 224, 214)] if form == "male" else [(255, 206, 160), (255, 206, 172), (255, 208, 184), (255, 212, 192)]
    colour = paintkit.ramp(m.along, [0.0, 0.18, 0.50, 1.0], tone)
    colour = paintkit.mix(colour, (226, 184, 140) if form == "male" else (240, 160, 130), 0.55 * (m.ray < THIN))
    slit = (m.along > 0.30) & (m.along < 0.95) & (m.ray > 0.0050)
    return colour, (m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit) | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m):
    if form == "male":
        colour, ray = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(255, 244, 240), (232, 226, 246), (196, 206, 250)]), (142, 160, 244)
    else:
        colour, ray = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(255, 232, 226), (255, 214, 206), (250, 188, 180)]), (236, 150, 144)
    return paintkit.mix(colour, ray, 0.5 * (m.ray < THIN)), m.inside & (m.along <= 1)


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (170, 96, 100)), ("gills", (186, 160, 158)), ("crease", (232, 216, 212)), ("stump", (244, 190, 132)), ("tooth", (255, 255, 250))),
         "female": (("mouth", (170, 92, 96)), ("gills", (206, 140, 122)), ("crease", (240, 214, 206)), ("stump", (236, 146, 134)), ("tooth", (255, 255, 250)))}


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
            seam = mask & ~fin_alpha & (near < 0.0060) & (up < 0.95)
            fin_colour[seam], fin_alpha = wide[seam], fin_alpha | seam
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def angles_of(turn):
    """The rotation in Bedrock's degrees of a rotation matrix: the game turns a bone about X, then Y, then Z."""
    return tuple(np.degrees([-np.arctan2(turn[2, 1], turn[2, 2]), -np.arcsin(-turn[2, 0]), np.arctan2(turn[1, 0], turn[0, 0])]))


def fin_turn(side, along, across):
    """The rotation that brings a pectoral fin from its place in the model into the plane given by its
    direction and the direction across it, both for the right side."""
    frame = lambda a, b: np.stack([a, b, np.cross(a, b)], axis=1)
    x, y, roll = angles_of(frame(*fin_axes(along, across)) @ frame(PECTORAL_ALONG, PECTORAL_ACROSS).T)
    sign = 1 if side == "right" else -1
    return x, y * sign, roll * sign


def paddle(clip, cycles, swing, beat, tilt, lift=0.0, offset=0.0):
    """Both pectoral fins beat up and down together, as a wrasse rows: `swing` is how far they stand out
    from the flank, `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes
    backwards on the way down and on the way up."""
    for side in ("right", "left"):
        lag = offset if side == "left" else 0.0

        def pose(phase, side=side, lag=lag):
            up = np.radians(lift + beat * animkit.sine(phase, cycles, lag))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, lag + 180))
            lean_ = np.radians(48 + tilt * animkit.sine(phase, cycles, lag + 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(lean_), -np.sin(lean_)))
        clip.rotate(f"pectoral_{side}", pose)


# Asleep in the sand: rolled onto its left side, the head raised, sunk so far that y = 0 is the ground.
BURIED = dict(roll=60, pitch=12, sunk=0.775)


def animations():
    clips = {}

    def fold(clip, spiny, below):
        """Lowers the dorsal and anal fins to the given shares of their height."""
        def lower(bone, share_, start, end):
            slope = (end[1] - start[1]) / (end[0] - start[0])
            clip.hold(bone, "scale", (1, share_, 1))
            clip.hold(bone, "rotation", (float(np.degrees(np.arctan(slope) - np.arctan(share_ * slope))), 0, 0))
        clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
        lower("dorsal_fin_2", spiny, (JOINTS[0], top(JOINTS[0])), (DORSAL_END, top(DORSAL_END)))
        lower("anal_fin", below, (ANAL_START, bot(ANAL_START)), (ANAL_END, bot(ANAL_END)))

    # Hovering over the sand: the pectoral fins row, one a little after the other; a gentle wave runs through the rear.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.0, 50), ("tail", 3.2, 100), ("caudal_fin", 4.8, 150)])
    paddle(idle, 3, 46, 24, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))      # it breathes
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: strong strokes of the pectoral fins, two a second, while a wave of the same beat runs through the hind body.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.6, 60), ("tail", 5.6, 115), ("caudal_fin", 7.5, 175)], cycles=2)
    paddle(swim, 2, 56, 40, 24)
    swim.track("root", "position", lambda phase: (0, -0.011 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 4, sign * 4))
    fold(swim, 0.70, 0.82)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin is folded, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 10.5, 55), ("tail", 15.5, 112), ("caudal_fin", 19.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.06, -0.05, 1), (-0.06, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 8, sign * 6))
    fold(dart, 0.22, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.435 + 0.17 * max(0.0, -curl(phase)) + 0.055 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.05, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.6, 0.8)
    clips["flop"] = flop

    # Asleep in the sand. Only the breath moves it: a hair up and down, and the jaw a little.
    buried = animkit.Clip(4.0, 48)
    roll, pitch = np.radians(BURIED["roll"]), np.radians(BURIED["pitch"])
    over = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    raised = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    buried.hold("root", "rotation", angles_of(raised @ over))
    buried.track("root", "position", lambda phase: (0, -BURIED["sunk"] + 0.004 * animkit.sine(phase, 1), 0))
    # lying on its side, a turn to the left is a turn down: the hind body follows the slope into the sand
    for bone, degrees in (("rear", 5), ("tail", 6), ("caudal_fin", 4)):
        buried.hold(bone, "rotation", (0, degrees, 0))
    buried.rotate("jaw", lambda phase: (1.2 + 1.2 * animkit.sine(phase, 1, 60), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        buried.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.06, -0.05, 1), (-0.06, 1, 0)))
        buried.hold(f"pelvic_{side}", "rotation", (12, sign * 8, sign * 6))
    fold(buried, 0.22, 0.42)
    clips["buried"] = buried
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        picture = layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
    check_layout(fish)
