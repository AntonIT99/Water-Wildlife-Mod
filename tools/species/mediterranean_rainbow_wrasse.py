"""Mediterranean rainbow wrasse (Coris julis): model, two textures and animations.

    python tools/species/mediterranean_rainbow_wrasse.py            writes the four asset files
    python tools/species/mediterranean_rainbow_wrasse.py --layout   writes textures that show the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the snout to the
end of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is measured from a photograph of a living male seen
exactly from the side, the raised first spines from a freshly caught one; fin counts are the species' usual
ones (D IX,12; A III,12).

One model carries two textures: small fish and females are brown with a white band, large males green
with an orange zigzag. Only the males have the long first three dorsal spines; the other texture leaves them out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "mediterranean_rainbow_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 160
DENSITY = 160       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 230
LENGTH = 2.56
AXIS = 0.488        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.566, 0.496, 0.035),
    (0.05, 0.590, 0.464, 0.056),
    (0.10, 0.606, 0.436, 0.072),
    (0.20, 0.637, 0.384, 0.098),
    (0.30, 0.666, 0.333, 0.120),
    (0.40, 0.685, 0.293, 0.136),
    (0.50, 0.694, 0.262, 0.146),
    (0.64, 0.697, 0.229, 0.153),
    (0.81, 0.694, 0.210, 0.157),
    (0.98, 0.687, 0.202, 0.157),
    (1.15, 0.680, 0.200, 0.153),
    (1.25, 0.675, 0.202, 0.149),
    (1.40, 0.666, 0.222, 0.141),
    (1.57, 0.650, 0.261, 0.127),
    (1.74, 0.630, 0.305, 0.108),
    (1.90, 0.609, 0.346, 0.088),
    (2.00, 0.598, 0.369, 0.075),
    (2.08, 0.593, 0.381, 0.063),
    (2.16, 0.593, 0.383, 0.052),
    (2.22, 0.597, 0.379, 0.040),
])
MOUTH_CORNER = 0.10
JOINTS = (1.20, 1.88, 2.22)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A full, slightly compressed cigar;
# seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.43, 0.040), (0.78, 0.155), (0.97, 0.315), (1.00, 0.49), (0.89, 0.715), (0.55, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.004, 0.011, 0.018, 0.020, 0.018, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down a little."""
    return 0.528 - d * (0.528 - 0.511) / MOUTH_CORNER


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


GILL_SWEEP = [0.60, 0.61, 0.64, 0.675, 0.675, 0.62, 0.53, 0.46]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.035), (0.80, 0.13), (0.98, 0.30), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.42, 0.036), (0.77, 0.14), (0.965, 0.265), (1.0, 0.47), (0.89, 0.715), (0.55, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.08
    fan[:, 2] += (0.06, 0.08, 0.095, 0.10, 0.10, 0.095, 0.08, 0.06)
    return [
        snout(0.004, (0.015, 0.565), (0.029, 0.557), 0.544),
        snout(0.05, (0.026, 0.586), (0.046, 0.573), 0.550),
        corner,
        section(0.20, [(0.41, 0.030), (0.78, 0.115), (0.97, 0.185), (1.0, 0.50), (0.86, 0.75), (0.50, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([0.42, 0.42, 0.42, 0.42, 0.42, 0.41, 0.38, 0.34], [(0.41, 0.028), (0.77, 0.105), (0.965, 0.180), (1.0, 0.46), (0.89, 0.73), (0.54, 0.94)]),
        section([0.52, 0.52, 0.53, 0.55, 0.55, 0.52, 0.46, 0.40], [(0.42, 0.034), (0.78, 0.130), (0.97, 0.230), (1.0, 0.47), (0.89, 0.72), (0.55, 0.938)]),
        gill,
        shoulder,
        section([0.92, 0.92, 0.92, 0.93, 0.93, 0.92, 0.89, 0.86], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.42, BODY_SHAPE),
        section(1.66, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.06, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 12, 14
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=0.302, y=0.585, radius=0.054)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (377, 2), "pectoral": (446, 2), "pelvic": (446, 54), "jaw": (446, 80), "eye": (377, 72),
          "mouth": (411, 72), "gills": (411, 82), "crease": (421, 72), "dorsal_1": (2, 112), "dorsal_2": (118, 112), "anal": (279, 106)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 0.70, 2.00, 1.25, 2.02
DORSAL_RAYS = 21                # IX,12
DORSAL_SPLIT = 8                # the last spine ends the front part of the fin and begins the rear part
LONG_SPINES = (0.225, 0.220, 0.165)  # of a large male
SHORT_SPINES = (0.062, 0.086, 0.104)  # of females and small fish


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 3, 5, 8, 12, 16, 18, 20], [*LONG_SPINES, 0.124, 0.128, 0.134, 0.142, 0.136, 0.124, 0.100])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 3, 8, 20], [44, 45, 45, 47, 49, 60])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.04, ANAL_START + 0.08], np.linspace(ANAL_START + 0.135, ANAL_END, 12)])
    lengths = np.interp(np.arange(15), [0, 1, 2, 3, 5, 9, 12, 14], [0.055, 0.085, 0.112, 0.135, 0.146, 0.142, 0.128, 0.100])
    anal = lean(bases, lengths, np.linspace(42, 60, 15), down=True)

    # Tail fin: a short fan, its hind edge nearly straight with rounded corners.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 1.0], [LENGTH, LENGTH - 0.004, LENGTH - 0.018, LENGTH - 0.042, LENGTH - 0.085])
    caudal = [((2.24, AXIS + 0.104 * t), (tip, AXIS + 0.187 * np.sign(t) * abs(t) ** 0.92)) for t, tip in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # rounded paddle, longest just below its upper edge.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [0.15, 0.215, 0.275, 0.315, 0.325, 0.30])
        angle = np.radians(-4 + 24 * t)
        base = np.array([0.008 * t, 0.036 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.215, 0.052), (0.228, 0.030), (0.215, 0.006), (0.185, -0.018), (0.15, -0.036), (0.115, -0.048)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.024, -0.024, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 3, 5, 8], pad=0.016),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 3, 6, 9, 12], pad=0.016),
        "anal": Fin(anal, [0, 3, 6, 10, 14], pad=0.016),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.016, embed=0.07),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.016, embed=0.03),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.016, embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.140, 0.445, z(0.735)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.036, 0.236, z(0.70)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.34, 0.92], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 0.672, z(0.95))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.02, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.02, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.45, 0))
    body = model.bone("body", "root", (0, 0.45, z(0.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.495, z(0.115)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.62, z(0.05)), island="mouth")
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.09), (FIRST_TAIL, tail, 0.06), (FIRST_CAUDAL, caudal, 0.04)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(0.0, tongue=0.002), jaw_ring(0.05), jaw_ring(MOUTH_CORNER + 0.004, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.515, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.015) for a in angles]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, -0.006)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

TURQUOISE = (104, 248, 236)
SPOT = dict(d=0.638, y=0.552)       # the blue spot at the upper corner of the gill cover
SCALE = (4.0, 5.0)                  # texels: about 80 scales along the side, as on the fish
TOOTH = 0.076                       # length of one tooth of the males' zigzag
BAND = ([0.66, 0.90, 1.20, 1.50, 1.80, 2.00, 2.20], [0.547, 0.540, 0.529, 0.520, 0.512, 0.505, 0.498])   # its middle
BAND_HALF = ([0.66, 0.90, 1.30, 1.60, 1.85, 2.05, 2.20], [0.047, 0.042, 0.038, 0.034, 0.028, 0.019, 0.012])
BLOTCH = (0.80, 1.43)               # the long black blotch behind the pectoral fin
CHEEK_LOW = ([0.0, 0.10, 0.22, 0.36, 0.50, 0.62, 0.72], [0.528, 0.513, 0.513, 0.503, 0.484, 0.474, 0.474])  # lower edge of the males' orange cheek
PREOPERCLE = [(0.480, 0.60), (0.500, 0.55), (0.506, 0.49), (0.495, 0.43), (0.468, 0.38), (0.425, 0.343), (0.38, 0.33)]  # its edge, down and forward

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.93, 1.0, 1.04, 1.02, 0.98, 0.94, 0.98, 1.0])


def tooth_wave(phase):
    """A zigzag between -1 and 1."""
    return 2 * np.abs(2 * (phase - np.floor(phase)) - 1) - 1


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scales(d, xs, ys):
    """Rim, a random number and the height within each scale. The rows run straight along the fish and draw together towards the tail."""
    squeeze = np.interp(d, [1.2, 2.1], [1.0, 0.8])
    rows = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE[1] * squeeze) + 0.5
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    rim = paintkit.step(0.42, 0.80, np.hypot(along - column - 0.25, (rows - row - 0.5) * 0.95))
    return rim, paintkit.cell_random(column, row, 5)


def male_trunk(d, y, h, xs):
    """Green back barred with turquoise, the orange zigzag edged in turquoise, the black blotch, mint below."""
    phase = (d - 0.70) / TOOTH
    tooth = np.floor(phase)
    wave = tooth_wave(phase)
    colour = paintkit.ramp(h, [0.0, 0.08, 0.20, 0.40, 0.55, 0.70, 0.84, 0.94, 1.0],
                           [(50, 84, 66), (62, 112, 86), (84, 150, 114), (96, 226, 164), (108, 244, 170), (150, 250, 194), (212, 252, 230), (246, 254, 251), (255, 255, 255)])
    # the yellow-green glow under the front of the band
    colour = paintkit.mix(colour, (214, 246, 140), 0.70 * paintkit.step(0.50, 0.60, h) * paintkit.step(0.80, 0.66, h) * paintkit.step(1.65, 1.1, d))
    middle, half = np.interp(d, *BAND), np.interp(d, *BAND_HALF)
    # no two teeth are quite alike
    size = np.interp(d, [0.70, 0.95, 1.9, 2.15], [0.006, 0.020, 0.019, 0.009]) * (0.75 + 0.5 * paintkit.cell_random(np.floor(phase + 0.5), 0, 33))
    upper = middle + half + size * wave
    lower = middle - half + size * wave * np.interp(d, [1.35, 1.5], [0.35, 1.0])
    # flames of turquoise stand in the gaps of the teeth and run out narrow towards the back
    rise = (y - upper) / (0.062 + 0.026 * paintkit.cell_random(tooth, 0, 31))
    flame = (rise > 0) & (wave < 0.05 - 0.95 * rise)
    colour = paintkit.mix(colour, (112, 244, 206), 0.86 * flame * paintkit.step(1.15, 0.35, rise) * paintkit.step(0.72, 0.86, d) * paintkit.step(2.2, 1.95, d))
    # the band, brightest along its middle; it breaks up into spots before the tail fin
    inside = (y < upper) & (y > lower) & (d < 2.19) & ~((d > 1.99) & (wave < -0.35))
    orange = paintkit.ramp(np.abs(y - middle) / half, [0.0, 0.6, 1.2], [(255, 128, 38), (252, 102, 30), (238, 74, 28)])
    near = np.minimum(np.abs(y - upper), np.abs(y - lower))
    rim = ~inside & (near < 0.0115) & (d > 0.74) & (d < 2.05)
    colour = paintkit.mix(colour, TURQUOISE, 0.85 * rim)
    colour = np.where(inside[..., None], orange, colour)
    # The blotch lies under the band, ragged where the scales end, with a blue edge below.
    ragged = 0.012 * (paintkit.cell_random(np.floor(xs / 3), 0, 41) - 0.5) * 2
    centre = np.interp(d, [0.80, 1.10, 1.43], [0.468, 0.454, 0.458])
    thick = np.interp(d, [0.80, 0.86, 1.05, 1.30, 1.40, 1.43], [0.0, 0.018, 0.029, 0.034, 0.027, 0.0])
    black = (np.abs(y - centre + ragged) < thick) & (y < np.maximum(lower, centre))
    under = (y < centre) & (y > centre - thick - 0.017 - np.abs(ragged)) & (thick > 0.012)
    colour = paintkit.mix(colour, (52, 198, 232), 0.85 * under)
    colour = np.where(black[..., None], np.array((24, 24, 42), float), colour)
    # the stalk turns yellow-green towards the fin
    colour = paintkit.mix(colour, (190, 206, 84), 0.85 * paintkit.step(1.96, 2.22, d) * ~inside)
    return colour, inside | black


def female_trunk(d, y, h, xs):
    """Dark brown back with a row of pale dashes, a clean white band, a yellow-orange stripe, white belly."""
    colour = paintkit.ramp(h, [0.0, 0.08, 0.20, 0.34, 0.50], [(74, 61, 43), (86, 69, 48), (84, 62, 44), (58, 41, 33), (42, 30, 29)])
    # olive towards the tail
    colour = paintkit.mix(colour, (142, 124, 58), 0.85 * paintkit.step(1.75, 2.20, d))
    toothed = 0.009 * np.maximum(0, tooth_wave((d - 0.70) / 0.056)) * paintkit.step(0.74, 0.95, d)
    upper = np.interp(d, [0.60, 0.80, 1.20, 1.60, 1.90, 2.20], [0.498, 0.482, 0.468, 0.490, 0.502, 0.500]) + toothed
    white_low = np.interp(d, [0.60, 0.80, 1.20, 1.60, 1.90, 2.20], [0.402, 0.396, 0.386, 0.418, 0.444, 0.462])
    yellow_low = np.interp(d, [0.60, 0.80, 1.20, 1.60, 1.90, 2.20], [0.368, 0.338, 0.306, 0.346, 0.394, 0.400])
    dash_y = np.interp(d, [0.60, 0.80, 1.20, 1.60, 1.95], [0.626, 0.616, 0.594, 0.578, 0.565])
    dash = (d / 0.062) % 1
    on = (np.hypot((dash - 0.5) * 0.062 / 0.0205, (y - dash_y) / 0.0125) < 1) & (d > 0.72)
    colour = paintkit.mix(colour, (222, 222, 200), np.interp(d, [0.72, 1.5, 1.98, 2.02], [0.78, 0.66, 0.35, 0.0]) * on)
    colour = np.where((y < upper)[..., None], np.array((252, 251, 246), float), colour)
    yellow = paintkit.ramp(y, [0, 1], [(255, 192, 56), (255, 192, 56)])
    colour = paintkit.mix(colour, yellow, np.interp(d, [0.62, 0.85, 1.9, 2.2], [0.55, 0.92, 0.92, 0.8]) * paintkit.step(white_low + 0.007, white_low - 0.007, y))
    colour = paintkit.mix(colour, (246, 248, 250), paintkit.step(yellow_low + 0.012, yellow_low - 0.022, y))
    colour = paintkit.mix(colour, (214, 190, 78), 0.90 * paintkit.step(2.00, 2.22, d) * (y < upper))
    return colour, y < upper


def blue_spot(colour, d, y):
    """The mark both forms share: a brilliant blue spot with a black edge behind and above."""
    away = np.hypot((d - SPOT["d"]) / 0.75, y - SPOT["y"])
    dark = np.hypot((d - SPOT["d"] - 0.008) / 0.85, y - SPOT["y"] - 0.004)
    colour = paintkit.mix(colour, (18, 26, 52), 0.92 * (dark < 0.034))
    return paintkit.mix(colour, np.where((y > SPOT["y"] - 0.004)[..., None], np.array((30, 128, 255), float), np.array((60, 222, 236), float)), (away < 0.0215) * 1.0)


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    colour, plain = (male_trunk if form == "male" else female_trunk)(d, y, h, xs)
    rim, chance = scales(d, xs, ys)
    back = paintkit.step(0.42, 0.25, h)
    deep = np.where(plain, 0.07, 0.10 + 0.13 * back) * paintkit.step(0.98, 0.80, t)
    colour *= (1.02 - deep * rim + 0.06 * (chance - 0.5) * paintkit.step(0.95, 0.75, t))[..., None]
    colour *= (1 + 0.05 * (paintkit.noise(d * 6, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.25 * (t < 0.035) * (d > DORSAL_START) * (d < DORSAL_END + 0.03) - 0.12 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END + 0.03))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    base = CAUDAL_BASE[form]
    colour = paintkit.mix(colour, base, 0.95 * paintkit.step(0.0, 0.5, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.10 * paintkit.step(0.0, 0.3, into)) * (1 - 0.24 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 45), 0, 24)) & mask
    # shadow under the edge of the gill cover, and the pit of the pectoral fin
    colour *= (1 - 0.28 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    head = paint_head(form, y, d, k, ring, t, h, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(form, y, d, k, ring, t, h, xs, ys):
    """A smooth head without scales. The pattern of the trunk begins at the snout."""
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    if form == "male":
        head = paintkit.ramp(h, [0.0, 0.15, 0.35], [(56, 82, 60), (78, 112, 80), (104, 142, 96)])
        low = np.interp(d, *CHEEK_LOW) + 0.006 * tooth_wave((d + 0.02) / 0.10) * paintkit.step(0.30, 0.42, d)
        high = np.interp(d, [0.0, 0.12, 0.22, 0.32, 0.45, 0.56, 0.64, 0.70], [0.60, 0.612, 0.632, 0.632, 0.630, 0.618, 0.598, 0.592])
        orange = paintkit.ramp(d, [0.0, 0.25, 0.62], [(246, 96, 52), (255, 116, 48), (255, 134, 50)])
        head = paintkit.mix(head, orange, paintkit.step(high + 0.006, high - 0.006, y))
        # an olive bar runs back from the eye through the orange
        head = paintkit.mix(head, (134, 150, 74), 0.6 * (np.abs(y - 0.592 - 0.03 * (d - 0.36)) < 0.011) * (d > 0.35) * (d < 0.56))
        below = paintkit.ramp(low - y, [0.0, 0.022, 0.024, 0.07, 0.13], [(112, 240, 252), (120, 248, 246), (214, 255, 190), (240, 252, 236), (255, 255, 255)])
        head = np.where((y < low)[..., None], below, head)
    else:
        head = paintkit.ramp(h, [0.0, 0.12, 0.28, 0.42], [(92, 78, 54), (112, 92, 60), (118, 84, 56), (86, 56, 42)])
        low = np.interp(d, [0.0, 0.10, 0.22, 0.36, 0.50, 0.62, 0.72], [0.538, 0.530, 0.536, 0.530, 0.512, 0.503, 0.498])
        # a pale line over the eye leads into the row of dashes on the trunk
        line = np.interp(d, [0.24, 0.30, 0.36, 0.50, 0.70], [0.626, 0.647, 0.650, 0.640, 0.624])
        head = paintkit.mix(head, (206, 210, 186), 0.72 * (np.abs(y - line) < 0.0085) * (d > 0.25))
        below = paintkit.ramp(low - y, [0.0, 0.08, 0.14], [(252, 251, 247), (250, 250, 248), (255, 255, 255)])
        head = np.where((y < low)[..., None], below, head)
        wash = paintkit.step(0.030, 0.0, np.abs(y - np.interp(d, [0.30, 0.45, 0.70], [0.440, 0.412, 0.380]))) * paintkit.step(0.28, 0.44, d)
        head = paintkit.mix(head, (255, 178, 70), 0.75 * wash)
        head = paintkit.mix(head, (178, 112, 78), 0.45 * paintkit.step(0.16, 0.02, d) * (y >= low))
    head *= (1 + 0.06 * fleck * (y > low) + 0.02 * fleck)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    head *= np.interp(t, *FORM)[..., None]
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 0.60) & (t < 0.9)
    head *= (1 + 0.05 * np.clip(1 - np.hypot(d - 0.40, (y - 0.47) * 1.2) / 0.10, 0, 1) - 0.10 * lateral * ahead * paintkit.step(0.035, 0.004, edge))[..., None]
    head *= (1 - 0.12 * lateral * (edge < 0.0045))[..., None]
    head = paintkit.mix(head, (255, 255, 250), 0.22 * lateral * ~ahead * (edge > 0.0045) * (edge < 0.013))
    # the free edge of the gill cover: a pale membrane, then the crease
    head *= (1 - 0.16 * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (244, 250, 250), 0.45 * (ring > GILL_RING - 0.10) * (k > 4.1) * (k < 6.5))
    head = blue_spot(head, d, y)

    # The socket: a soft shadow round the eye, a pale lid line above.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.42, 1.0, socket))[..., None]
    # Fleshy lips: a paler roll over the mouth, set off by a line; the cleft; a nostril.
    roll = lip + np.interp(d, [0.0, 0.06, 0.115], [0.017, 0.020, 0.004])
    upper_lip = (d < 0.112) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (255, 188, 158) if form == "male" else (246, 236, 226), 0.75 * upper_lip)
    head *= (1 - 0.24 * (d < 0.115) * (np.abs(y - roll - 0.003) < 0.0035))[..., None]
    head = paintkit.mix(head, (84, 42, 40), 0.75 * (d > 0.008) * (d < MOUTH_CORNER + 0.012) * (y > lip - np.where(d > MOUTH_CORNER, 0.004, 0.02)) * (y < lip + 0.0025))
    head = paintkit.mix(head, (52, 40, 36), 0.7 * (np.hypot((d - 0.188) / 1.2, y - 0.604) < 0.0075))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], [(238, 244, 244), (246, 249, 248), (252, 253, 252), (255, 255, 255)])
    if form == "male":
        colour = paintkit.mix(colour, (120, 226, 232), 0.55 * paintkit.step(1.75, 1.3, k) * paintkit.step(0.03, 0.08, d))
    colour *= (1 - 0.10 * (np.abs(k - 1.55) < 0.12) * (d > 0.015))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (170, 140, 136), 0.5 * (k < 1.10) * (d > 0.01)) * np.where(d < 0.014, 0.80, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A small eye: a fiery ring, thin gold round the pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(255, 128, 52), (250, 98, 40), (206, 66, 34)])
    colour = paintkit.mix(colour, (255, 214, 96), 0.95 * (radius < 0.60))
    colour = np.where((radius < 0.44)[..., None], (12, 12, 18), colour)
    colour = np.where((radius > 0.88)[..., None], (118, 62, 44) if form == "male" else (104, 62, 50), colour)
    colour = np.where((np.maximum(np.abs(a + 0.010), np.abs(b - 0.011)) < 0.0046)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"male": (176, 196, 78), "female": (206, 184, 84)}


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


THIN = 0.0034  # half the width of a ray one texel thick


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with. In males a pale
    membrane below, a broad orange-red band above and a thin blue edge; the tall first spines carry a black spot."""
    number = first + m.cell + m.across
    along = m.along
    if form == "female":
        # the same rays, but the first three end at the height of the rest
        number_of = np.arange(4)
        along = along / np.interp(number, number_of, [*(s / l for s, l in zip(SHORT_SPINES, LONG_SPINES)), 1.0])
        colour = paintkit.ramp(along, [0.0, 0.45, 0.62, 0.86, 1.0], [(186, 164, 132), (206, 188, 160), (222, 160, 118), (226, 172, 134), (236, 226, 206)])
        ray = (170, 142, 110)
    else:
        colour = paintkit.ramp(along, [0.0, 0.34, 0.46, 0.86, 0.90, 1.0], [(166, 168, 158), (202, 186, 172), (246, 104, 52), (240, 78, 44), (96, 190, 220), (110, 206, 232)])
        front = paintkit.step(3.4, 2.4, number)
        colour = paintkit.mix(colour, paintkit.ramp(along, [0.0, 0.25, 0.7, 1.0], [(196, 124, 92), (232, 92, 52), (240, 66, 40), (250, 60, 40)]), front)
        colour = paintkit.mix(colour, (24, 26, 40), 0.94 * (np.hypot((number - 1.05) / 1.0, (along - 0.42) / 0.24) < 1))
        ray = (176, 66, 48)
    colour = colour * (1 + 0.08 * (paintkit.noise(number * 2.2, along * 5, 7) - 0.5) - 0.18 * paintkit.step(0.16, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, 0.42 * (m.ray < THIN))
    notch = np.interp(number, [2.5, 3.5, 7.5, 9], [0.11, 0.09, 0.08, 0.03])  # the membrane dips between the tips of the spines
    limit = 1 - notch * 4 * m.across * (1 - m.across)
    return colour, m.inside & (along <= limit)


def paint_anal(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.42, 0.80, 0.86, 1.0], [(236, 226, 228), (226, 208, 206), (246, 140, 82), (242, 112, 66), (92, 196, 228), (110, 212, 236)])
        ray = (196, 104, 80)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.45, 0.62, 1.0], [(238, 236, 228), (232, 226, 212), (238, 204, 158), (242, 236, 224)])
        ray = (206, 184, 150)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 5, 11) - 0.5) - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.42 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.25, 0.70, 0.92, 1.0], [CAUDAL_BASE[form], (212, 222, 80), (240, 228, 72), (236, 214, 72), (128, 212, 204)])
        colour = paintkit.mix(colour, (214, 120, 60), 0.55 * paintkit.step(0.55, 0.80, outer) * paintkit.step(0.98, 0.86, outer))
        colour = paintkit.mix(colour, (92, 190, 196), 0.75 * paintkit.step(0.88, 0.96, outer))
        ray = (128, 140, 48)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [CAUDAL_BASE[form], (222, 206, 104), (228, 218, 142)])
        ray = (176, 152, 70)
    colour = colour * (1 + 0.08 * (paintkit.noise(m.position * 34, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.40, branch=0.45)
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    """Clear: pale rays with slits between them that let the flank show through."""
    tone = [(236, 142, 88), (222, 188, 160), (204, 198, 184), (206, 208, 202)] if form == "male" else [(196, 164, 122), (208, 194, 168), (204, 198, 184), (208, 206, 196)]
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.45, 1.0], tone)
    colour = rays_of(m, colour, (168, 162, 150), THIN, 0.5, branch=0.6)
    slit = (m.along > 0.45) & (m.along < 0.90) & (m.ray > 0.0074)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m):
    colour = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(238, 240, 240), (232, 236, 240), (212, 222, 234) if form == "male" else (226, 226, 222)])
    colour = rays_of(m, colour, (160, 168, 176), THIN, 0.5, first_spines=1)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(form, mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (120, 62, 62)), ("gills", (146, 138, 138)), ("crease", (176, 184, 186))):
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
            shared = parts[name].rays[-1]
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(attrs[..., 0], attrs[..., 1], *shared)
            seam = mask & ~fin_alpha & (near < 0.0055) & (up < 0.93)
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
    idle = animkit.Clip(2.5, 50)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.0, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    paddle(idle, 5, 44, 17, 16, lift=-4, offset=70)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows. Three strong strokes of the pectoral fins a second lift it a hair each
    # time, while a gentle wave of two beats a second runs down the body.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 3.0, 60), ("tail", 5.0, 115), ("caudal_fin", 7.5, 175)], cycles=2)
    paddle(swim, 3, 58, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.012 * animkit.sine(phase, 3, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.55, 0.75)
    clips["swim"] = swim

    # Fleeing: the wave runs through the whole slender body, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 12.0, 55), ("tail", 16.0, 115), ("caudal_fin", 19.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.10, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 9, sign * 6))
    fold(dart, 0.16, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.29 + 0.16 * max(0.0, -curl(phase)) + 0.055 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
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
