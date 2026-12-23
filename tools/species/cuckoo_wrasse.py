"""Cuckoo wrasse (Labrus mixtus): model, two textures and animations.

    python tools/species/cuckoo_wrasse.py            writes the four asset files
    python tools/species/cuckoo_wrasse.py --layout   writes textures that show the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4.0 units from the snout to the
end of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is measured from two photographs taken exactly from
the side, a male with spread fins and a living female, which agree within a few percent; fin counts are
the species' usual ones (D XVII,12; A III,11).

One model carries two textures: females and young fish are salmon pink with three black blotches between
white ones on the hind back, large males orange with a dark front covered with blue lines.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "cuckoo_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 216
DENSITY = 118       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 170
LENGTH = 4.0
AXIS = 0.633        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.705, 0.626, 0.048),
    (0.08, 0.750, 0.572, 0.082),
    (0.16, 0.784, 0.529, 0.108),
    (0.30, 0.843, 0.462, 0.145),
    (0.45, 0.902, 0.405, 0.175),
    (0.60, 0.958, 0.357, 0.200),
    (0.80, 1.028, 0.294, 0.222),
    (0.95, 1.073, 0.256, 0.236),
    (1.10, 1.102, 0.231, 0.242),
    (1.30, 1.125, 0.210, 0.243),
    (1.50, 1.130, 0.200, 0.240),
    (1.70, 1.125, 0.200, 0.235),
    (1.90, 1.112, 0.213, 0.226),
    (2.10, 1.091, 0.242, 0.213),
    (2.30, 1.062, 0.275, 0.197),
    (2.50, 1.026, 0.311, 0.178),
    (2.70, 0.979, 0.352, 0.157),
    (2.90, 0.918, 0.393, 0.134),
    (3.05, 0.871, 0.417, 0.115),
    (3.20, 0.843, 0.428, 0.096),
    (3.34, 0.843, 0.422, 0.076),
    (3.46, 0.852, 0.412, 0.044),
])
MOUTH_CORNER = 0.20
JOINTS = (1.90, 2.94, 3.46)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A compressed oval, fuller below than
# above; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.40, 0.038), (0.75, 0.150), (0.96, 0.320), (1.00, 0.51), (0.90, 0.725), (0.56, 0.930)]
TAIL_SHAPE = [(0.44, 0.048), (0.78, 0.165), (0.96, 0.325), (1.00, 0.50), (0.92, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.006, 0.016, 0.026, 0.030, 0.027, 0.015, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the tip of a long snout, slanting down a little."""
    return 0.664 - d * (0.664 - 0.634) / MOUTH_CORNER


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


GILL_SWEEP = [0.92, 0.94, 0.99, 1.05, 1.06, 0.99, 0.85, 0.73]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.035), (0.80, 0.13), (0.98, 0.30), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.40, 0.036), (0.74, 0.14), (0.955, 0.275), (1.0, 0.48), (0.90, 0.720), (0.56, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (0.08, 0.11, 0.135, 0.145, 0.145, 0.135, 0.11, 0.08)
    return [
        snout(0.006, (0.022, 0.703), (0.040, 0.692), 0.678),
        snout(0.08, (0.036, 0.744), (0.067, 0.722), 0.692),
        corner,
        section(0.35, [(0.41, 0.030), (0.77, 0.115), (0.96, 0.200), (1.0, 0.50), (0.87, 0.75), (0.50, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([0.66, 0.66, 0.66, 0.66, 0.66, 0.65, 0.60, 0.54], [(0.40, 0.030), (0.75, 0.115), (0.955, 0.200), (1.0, 0.47), (0.90, 0.73), (0.54, 0.935)]),
        section([0.80, 0.80, 0.82, 0.86, 0.86, 0.82, 0.73, 0.63], [(0.40, 0.034), (0.75, 0.130), (0.96, 0.240), (1.0, 0.47), (0.90, 0.72), (0.55, 0.933)]),
        gill,
        shoulder,
        section([1.32, 1.32, 1.33, 1.35, 1.35, 1.33, 1.28, 1.24], BODY_SHAPE),
        section(1.62, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.26, BODY_SHAPE),
        section(2.62, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.18, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 10, 13, 15
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=0.495, y=0.768, radius=0.076)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 2), "pectoral": (434, 94), "pelvic": (446, 155), "jaw": (38, 175), "eye": (2, 175),
          "mouth": (80, 175), "gills": (90, 175), "crease": (100, 175), "stump": (110, 175), "dorsal_1": (2, 140), "dorsal_2": (140, 140), "anal": (316, 140)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.02, 3.08, 2.12, 3.02
DORSAL_RAYS = 29                # XVII,12
DORSAL_SPLIT = 11               # this spine ends the front part of the fin and begins the rear part
SPINES = 17


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 7, 11, 16, 19, 23, 25, 27, 28], [0.085, 0.125, 0.152, 0.180, 0.196, 0.202, 0.212, 0.244, 0.262, 0.254, 0.206, 0.150])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 16, 28], [40, 46, 50, 57])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.065, ANAL_START + 0.13], np.linspace(ANAL_START + 0.205, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 5, 9, 11, 13], [0.085, 0.135, 0.175, 0.212, 0.236, 0.236, 0.216, 0.165])
    anal = lean(bases, lengths, np.linspace(40, 60, 14), down=True)

    # Tail fin: a broad fan with a gently rounded hind edge.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [LENGTH, LENGTH - 0.008, LENGTH - 0.038, LENGTH - 0.085, LENGTH - 0.150, LENGTH - 0.240])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 0.112, 0.218, 0.284, 0.322, 0.328])
    caudal = [((3.50, AXIS + 0.208 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # rounded paddle, longest just above its middle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [0.25, 0.36, 0.455, 0.490, 0.485, 0.435])
        angle = np.radians(-3 + 26 * t)
        base = np.array([0.012 * t, 0.060 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.335, 0.076), (0.362, 0.044), (0.345, 0.008), (0.295, -0.028), (0.235, -0.056), (0.175, -0.074)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.036, -0.036, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 8, 11], pad=0.022, embed=0.06),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 4, 8, 12, 15, 17], pad=0.022, embed=0.06),
        "anal": Fin(anal, [0, 3, 6, 10, 13], pad=0.022, embed=0.06),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.022, embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], pad=0.022, embed=0.045),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.022, embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.214, 0.560, z(1.150)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.058, 0.240, z(1.24)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.30, 0.93], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 1.085, z(1.46))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.03, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.03, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.65, 0))
    body = model.bone("body", "root", (0, 0.65, z(1.42)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.615, z(0.225)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.80, z(0.08)), island="mouth")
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
    for index, mesh, depth in ((FIRST_REAR, rear, 0.14), (FIRST_TAIL, tail, 0.09), (FIRST_CAUDAL, caudal, 0.06)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # A wall across the end of the stalk: the skin behind it is cut ragged, and without the wall one would look
    # through those holes into the hollow fish.
    end = loft.rings[FIRST_CAUDAL]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("stump", 4), outward=(0, 0, 1), island="stump")

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.018):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(0.0, tongue=0.002), jaw_ring(0.08), jaw_ring(MOUTH_CORNER + 0.006, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.62, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.015) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.022) for a in angles]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.009)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

SKY, BLUE = (78, 172, 255), (36, 88, 250)     # the males' lines in front and behind
SCALE = (6.0, 6.0)                  # texels: about 50 scales along the side, as on the fish
PREOPERCLE = [(0.745, 0.80), (0.775, 0.72), (0.785, 0.63), (0.765, 0.54), (0.715, 0.46), (0.640, 0.405), (0.56, 0.385)]  # its edge, down and forward
# The female's mark, along the back: length `d`, distance from the middle of the back over the skin, half length, half height.
BLACK_BLOTCHES = [(2.425, 0.092, 0.138, 0.060), (2.745, 0.095, 0.098, 0.064), (3.015, 0.090, 0.080, 0.056)]
WHITE_BLOTCHES = [(2.262, 0.118, 0.046, 0.038), (2.598, 0.130, 0.056, 0.044), (2.876, 0.128, 0.048, 0.041), (3.118, 0.112, 0.040, 0.035)]
BACK_GAP = 0.036                    # the skin beside the fin that stays free of them

# The males' blue lines follow the rows of scales: height of the lowest one, distance from one to the next,
# and how far back each of them reaches, the lowest first.
LINE_AT = [1.00, 1.40, 1.80, 2.20, 2.60, 3.00, 3.50]
LOWEST_LINE = [0.668, 0.672, 0.682, 0.678, 0.660, 0.636, 0.614]
LINE_GAP = [0.0480, 0.0530, 0.0540, 0.0520, 0.0470, 0.0400, 0.0310]
LINE_ENDS = [3.30, 3.56, 3.58, 3.45, 3.15, 2.85, 2.55, 2.25]

# Faint lavender lines on the head of females, from the snout backwards.
HEAD_LINES = [
    [(0.09, 0.722), (0.20, 0.752), (0.31, 0.785), (0.38, 0.822), (0.45, 0.862), (0.56, 0.880), (0.64, 0.862), (0.72, 0.880), (0.80, 0.915), (0.90, 0.926), (1.02, 0.965)],
    [(0.17, 0.688), (0.25, 0.718), (0.33, 0.712), (0.41, 0.688), (0.50, 0.660), (0.59, 0.678), (0.65, 0.728), (0.73, 0.742), (0.80, 0.782), (0.90, 0.776), (1.02, 0.815)],
    [(0.60, 0.800), (0.67, 0.806), (0.74, 0.838), (0.82, 0.836)],
    [(0.89, 0.856), (0.95, 0.872), (1.03, 0.890)],
    [(0.65, 0.728), (0.67, 0.806)],
    [(0.24, 0.628), (0.32, 0.650), (0.40, 0.624), (0.47, 0.596), (0.56, 0.590), (0.63, 0.624), (0.70, 0.632), (0.76, 0.676)],
    [(0.80, 0.690), (0.88, 0.718), (0.95, 0.700), (1.06, 0.738)],
    [(0.33, 0.712), (0.32, 0.650)],
    [(0.36, 0.548), (0.47, 0.560), (0.56, 0.532)],
    [(0.63, 0.624), (0.68, 0.560), (0.77, 0.572), (0.85, 0.628), (0.95, 0.622), (1.05, 0.655)],
    [(0.575, 0.908), (0.63, 0.920), (0.68, 0.934)],
    [(0.68, 0.934), (0.76, 0.972), (0.88, 0.996), (1.00, 1.040)],
]

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.93, 1.0, 1.04, 1.03, 0.99, 0.94, 0.97, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def half_girth(d):
    """Length of the skin from the middle of the back to the middle of the belly."""
    at = np.linspace(1.0, JOINTS[2], 30)
    rings_ = [section(a, BODY_SHAPE) for a in at]
    return np.interp(d, at, [np.hypot(np.diff(r[:, 0]), np.diff(r[:, 1])).sum() for r in rings_])


def scales(d, xs, ys):
    """Rim and a random number for each scale. The rows run straight along the fish and draw together towards the tail."""
    squeeze = np.interp(d, [1.9, 3.3], [1.0, 0.8])
    rows = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE[1] * squeeze) + 0.5
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    rim = paintkit.step(0.42, 0.80, np.hypot(along - column - 0.25, (rows - row - 0.5) * 0.95))
    return rim, paintkit.cell_random(column, row, 5)


def flank_lines(d, y):
    """How blue a texel is, 0..1. Soft waves side by side, whole in front; further back, and lowest on the flank
    first, they break into dashes and then into rows of dots that fade away."""
    lines = np.zeros(d.shape)
    for i, last in enumerate(LINE_ENDS):
        middle = np.interp(d, LINE_AT, LOWEST_LINE) + i * np.interp(d, LINE_AT, LINE_GAP)
        level = np.full(d.shape, 4.0 * i)
        middle = middle + 0.0065 * np.sin(2 * np.pi * d / 0.47 + 0.55 * i) + 0.026 * (paintkit.noise(d / 0.12, level, 85) - 0.5) * np.interp(d, [2.4, 3.2], [1.0, 0.6])
        half = np.interp(d, [1.0, 2.0, 3.0, 3.6], [0.0135, 0.0135, 0.0120, 0.0100]) * (0.62 + 0.80 * paintkit.noise(d / 0.13, level, 81))
        # 0 where the line is whole, 1 where only dots are left
        broken = np.clip(np.interp(d, [1.05, 2.0, 2.7, 3.2], [0.26, 0.42, 0.68, 1.0]) + (0.34 if i == 0 else 0.14 if i == 1 else 0.0), 0, 1)
        gaps = paintkit.step(0.62 * broken - 0.10, 0.62 * broken + 0.10, paintkit.noise(d / 0.085 + 5.3 * i, level, 82) + 0.10)
        dots = paintkit.step(-0.35, 0.35, np.sin(2 * np.pi * d / 0.074 + 2.4 * i + 5.0 * paintkit.noise(d / 0.15, level, 86)) + 0.9 * (paintkit.noise(d / 0.07, level, 87) - 0.5))
        half = half * (1 - paintkit.step(0.62, 0.92, broken) * (0.55 - 0.55 * dots))     # round, not square
        whole = gaps * (1 - paintkit.step(0.62, 0.92, broken)) + dots * paintkit.step(0.62, 0.92, broken)
        strength = whole * (0.78 + 0.22 * paintkit.noise(d / 0.20, level, 83)) * paintkit.step(last, last - 0.45, d) ** 0.6
        lines = np.maximum(lines, strength * paintkit.step(half + 0.0075, half - 0.0055, np.abs(y - middle)))
    return lines


def male_trunk(d, y, h, chance):
    """Dark in front and above, orange below and behind, with blue lines over the dark."""
    orange = paintkit.ramp(h, [0.0, 0.15, 0.40, 0.70, 0.88, 1.0], [(222, 84, 26), (246, 104, 34), (255, 128, 44), (255, 144, 54), (255, 166, 82), (255, 186, 116)])
    dark = paintkit.ramp(h, [0.0, 0.10, 0.28, 0.60], [(74, 76, 92), (100, 90, 78), (138, 112, 56), (158, 116, 56)])
    dark = paintkit.mix(dark, (168, 98, 56), 0.65 * paintkit.step(1.4, 2.5, d))    # olive in front, brown behind
    # where the dark ends: below on the flank, and above on the hind back, which is orange again. Both borders wander.
    wander = paintkit.noise(d / 0.19, np.full(d.shape, 0.5), 84) - 0.5
    low = np.interp(d, [1.0, 1.3, 1.8, 2.4, 3.0, 3.5], [0.625, 0.640, 0.660, 0.655, 0.625, 0.610]) + 0.100 * wander + 0.055 * (chance - 0.5)
    amount = paintkit.step(low - 0.034, low + 0.034, y) * np.interp(d, [1.7, 2.5, 3.1, 3.5], [1.0, 0.80, 0.42, 0.0])
    high = np.interp(d, [1.6, 2.0, 2.5, 3.0, 3.4], [1.20, 1.10, 0.960, 0.835, 0.740]) + 0.050 * wander + 0.040 * (chance - 0.5)
    amount = amount * (1 - 0.85 * paintkit.step(high - 0.045, high + 0.045, y))
    colour = paintkit.mix(orange, dark, amount)
    lines = flank_lines(d, y)
    blue = paintkit.ramp(d, [1.05, 1.9, 2.8], [SKY, (52, 132, 255), BLUE]) * np.interp(h, [0.05, 0.30], [0.84, 1.0])[..., None]     # the back gets twice the light of the flank
    # the bright blue skin round the root of the pectoral fin, with a dark spot at its upper corner
    root = np.hypot((d - 1.13) / 0.085, (y - 0.565) / 0.115)
    colour = paintkit.mix(colour, (62, 150, 255), 0.90 * paintkit.step(1.08, 0.90, root))
    colour = paintkit.mix(colour, blue, 0.92 * lines)
    colour = paintkit.mix(colour, (20, 24, 52), 0.92 * (np.hypot((d - 1.135) / 1.2, y - 0.655) < 0.026))
    return colour, lines > 0.4


def female_trunk(d, y, h, t, chance):
    """Salmon, paler below, with the row of black and white blotches along the hind back."""
    colour = paintkit.ramp(h, [0.0, 0.12, 0.32, 0.55, 0.74, 0.88, 1.0],
                           [(226, 92, 62), (242, 108, 76), (255, 130, 98), (255, 150, 120), (255, 170, 146), (255, 196, 180), (255, 218, 208)])
    # a golden breath along the middle of the flank, as living ones have
    colour = paintkit.mix(colour, (255, 168, 92), 0.40 * paintkit.step(0.16, 0.0, np.abs(h - 0.60)) * paintkit.step(1.1, 1.5, d) * paintkit.step(3.2, 2.7, d))
    arc = t * half_girth(d)
    marked = np.zeros(d.shape, bool)
    ragged = 0.55 * (paintkit.noise(d / 0.045, arc / 0.045, 91) - 0.5)
    for tone, blotches, corner in (((30, 20, 26), BLACK_BLOTCHES, 2.8), ((255, 230, 218), WHITE_BLOTCHES, 2.0)):
        for centre, across, long, high in blotches:     # the white ones sit on the lower corners of the black ones
            away = (np.abs((d - centre) / long) ** corner + np.abs((arc - across) / high) ** corner) ** (1 / corner) + ragged * (0.6 if corner == 2.0 else 1.0)
            inside = paintkit.step(1.10, 0.92, away) * paintkit.step(BACK_GAP - 0.005, BACK_GAP + 0.005, arc)
            colour = paintkit.mix(colour, tone, inside)
            marked |= inside > 0.5
    # the root of the pectoral fin: a yellow crease with a dark edge
    colour = paintkit.mix(colour, (244, 152, 70), 0.60 * paintkit.step(0.095, 0.060, np.hypot((d - 1.13) / 0.55, y - 0.565)))
    colour = paintkit.mix(colour, (104, 52, 40), 0.75 * (np.hypot((d - 1.135) / 1.3, y - 0.650) < 0.018))
    return colour, marked


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    rim, chance = scales(d, xs, ys)
    colour, plain = male_trunk(d, y, h, chance) if form == "male" else female_trunk(d, y, h, t, chance)
    deep = np.where(plain, 0.03, 0.10 + 0.05 * paintkit.step(0.42, 0.25, h)) * paintkit.step(0.98, 0.80, t)
    # a scale's rim is a deeper tone of the same hue, not a greyer one
    colour = colour * (1.02 - deep[..., None] * rim[..., None] * np.array([0.7, 1.15, 1.2] if form == "female" else [0.9, 1.05, 1.0]))
    colour *= (1 + 0.05 * (chance - 0.5) * ~plain * paintkit.step(0.95, 0.75, t))[..., None]
    colour *= (1 + 0.05 * (paintkit.noise(d * 5, t * 8, 1) - 0.5) * ~plain)[..., None]
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [1.05, 1.4, 2.3, 2.75, 3.05, 3.46], [0.955, 0.985, 0.915, 0.800, 0.690, 0.640])
    colour *= (1 - 0.13 * (np.abs(y - lateral) < 0.0055) * (xs % 6 < 4) * ~plain * (d > 1.05) * (d < 3.44))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END + 0.04) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 0.04))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.0, 0.5, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.03 * paintkit.step(0.0, 0.3, into)) * (1 - 0.20 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 36), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - (0.04 if form == "male" else 0.28) * paintkit.step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys), colour)


def smooth(line):
    """Rounds the corners of a line by cutting them off, twice."""
    line = np.asarray(line, float)
    for _ in range(2):
        a, b = line[:-1], line[1:]
        line = np.concatenate([line[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2), line[-1:]])
    return line


def head_lines(d, y):
    best = np.full(d.shape, np.inf)
    for line in HEAD_LINES:
        best = np.minimum(best, paintkit.polyline_distance(d, y, smooth(line))[0])
    return best


def paint_head(form, y, d, k, ring, t, h, xs, ys):
    """A smooth head; its lines run on into those of the trunk."""
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    away = head_lines(d, y)
    if form == "male":
        head = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.72, 0.88, 1.0],
                             [(52, 66, 112), (84, 88, 92), (138, 122, 62), (152, 138, 66), (96, 146, 216), (96, 160, 250), (140, 180, 252)])
        head = paintkit.mix(head, (52, 82, 158), 0.70 * paintkit.step(0.42, 0.14, d) * (h < 0.7))   # the snout is bluer
        # Short winding bands, partly joined: the level lines of a soft noise, warped so that they lean back along the head.
        u, v = d / 0.092 + 0.9 * paintkit.noise(d / 0.16, y / 0.10, 72), (y - 0.18 * d) / 0.056 + 0.9 * paintkit.noise(d / 0.12, y / 0.12, 73)
        level = np.abs(paintkit.noise(u, v, 71) - 0.50)
        width = 0.080 + 0.085 * paintkit.noise(d / 0.10, y / 0.10, 74)
        bands = paintkit.step(width + 0.055, width - 0.030, level) * np.interp(h, [0.0, 0.10, 0.70, 0.86], [0.55, 0.85, 1.0, 0.5])
        head = paintkit.mix(head, np.array(SKY, float) * np.interp(h, [0.05, 0.30], [0.80, 0.97])[..., None], 0.90 * bands)
    else:
        head = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.74, 0.90, 1.0],
                             [(206, 88, 74), (222, 102, 84), (246, 126, 100), (255, 152, 124), (255, 174, 152), (255, 198, 184), (255, 216, 208)])
        head = paintkit.mix(head, (206, 122, 132), 0.45 * paintkit.step(0.50, 0.10, d))
        head = paintkit.mix(head, (150, 158, 240), 0.55 * paintkit.step(0.0125, 0.0065, away) * paintkit.step(0.05, 0.25, h) * paintkit.step(1.0, 0.75, d))
    head *= (1 + 0.03 * fleck)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    head *= np.interp(t, *FORM)[..., None]
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 0.80) & (t < 0.9)
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 0.62, (y - 0.60) * 1.2) / 0.16, 0, 1) - 0.11 * lateral * ahead * paintkit.step(0.055, 0.006, edge))[..., None]
    head *= (1 - 0.15 * lateral * (edge < 0.0065))[..., None]
    head = paintkit.mix(head, (126, 180, 255) if form == "male" else (255, 200, 178), 0.26 * lateral * ~ahead * (edge > 0.0065) * (edge < 0.020))
    # the free edge of the gill cover: a pale membrane, then the crease
    head *= (1 - (0.05 if form == "male" else 0.16) * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (96, 164, 255) if form == "male" else (255, 186, 164), 0.50 * (ring > GILL_RING - 0.10) * (k > 2.6) * (k < 6.5))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.26 * paintkit.step(1.42, 1.0, socket))[..., None]
    # Thick pale lips: a roll over the mouth, set off by a line; the cleft; two nostrils.
    roll = lip + np.interp(d, [0.0, 0.08, 0.17, 0.225], [0.030, 0.040, 0.034, 0.006])
    upper_lip = (d < 0.222) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (164, 196, 255) if form == "male" else (255, 196, 180), 0.85 * upper_lip)
    head *= (1 + 0.06 * upper_lip * (np.abs(y - lip - 0.022) < 0.007))[..., None]
    head *= (1 - 0.26 * (d < 0.226) * (np.abs(y - roll - 0.004) < 0.0045))[..., None]
    # a hint of the front teeth, then the dark cleft
    head = paintkit.mix(head, (70, 34, 44), 0.80 * (d > 0.012) * (d < MOUTH_CORNER + 0.022) * (y > lip - np.where(d > MOUTH_CORNER, 0.006, 0.03)) * (y < lip + 0.0045))
    head = paintkit.mix(head, (255, 250, 238), 0.70 * (d > 0.014) * (d < 0.075) * (xs % 3 < 2) * (y < lip + 0.0045))
    for spot_d, spot_y in ((0.335, 0.812), (0.385, 0.838)):
        head = paintkit.mix(head, (44, 30, 40), 0.70 * (np.hypot(d - spot_d, y - spot_y) < 0.0080))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(150, 186, 255), (100, 156, 250), (128, 180, 248), (168, 196, 252)] if form == "male" else [(255, 196, 180), (255, 176, 156), (255, 194, 178), (255, 214, 204)]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], tones)
    colour *= (1 - 0.13 * (np.abs(k - 1.62) < 0.13) * (d > 0.02))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (120, 80, 96), 0.45 * (k < 1.08) * (d > 0.015)) * np.where(d < 0.02, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """Orange-red iris, a thin bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(255, 122, 58), (246, 88, 42), (202, 56, 38)])
    colour = paintkit.mix(colour, (255, 206, 120), 0.95 * (radius < 0.60))
    colour = np.where((radius < 0.48)[..., None], (12, 12, 20), colour)
    colour = np.where((radius > 0.87)[..., None], (66, 40, 72) if form == "male" else (150, 60, 84), colour)
    colour = np.where((np.maximum(np.abs(a + 0.015), np.abs(b - 0.016)) < 0.0062)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"male": (255, 112, 34), "female": (255, 142, 104)}
THIN = 0.0046  # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.30, 0.70, 0.93, 0.95, 1.0], [(236, 116, 26), (255, 150, 30), (255, 172, 40), (255, 160, 36), (58, 128, 255), (72, 146, 255)])
        # the blue patch fills the front of the fin up to an orange hem; its hind edge follows the rays, each a step lower
        hem = np.interp(np.floor(number), [0, 1, 4, 6, 7, 8], [1.0, 0.88, 0.80, 0.72, 0.48, 0.0])
        patch = (along < hem) & (number < 8)
        colour = np.where(patch[..., None], paintkit.ramp(along, [0.0, 0.4, 0.9], [(24, 72, 214), (36, 108, 255), (64, 146, 255)]), colour)
        ray = np.where(patch[..., None], np.array((16, 50, 168), float), np.array((206, 92, 20), float))
    else:
        colour = paintkit.ramp(along, [0.0, 0.35, 0.80, 0.92, 0.94, 1.0], [(236, 104, 74), (250, 134, 100), (255, 158, 122), (255, 168, 134), (232, 226, 250), (226, 230, 255)])
        ray = np.array((204, 84, 62), float)
    colour = colour * (1 + 0.08 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.18 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, np.where(number < SPINES, 0.55, 0.42) * (m.ray < THIN))
    notch = np.interp(number, [0, 4, 16, 18], [0.12, 0.09, 0.07, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.72, 0.76, 0.90, 1.0], [(255, 138, 34), (255, 162, 40), (255, 172, 48), (52, 124, 255), (84, 158, 255), (130, 188, 255)])
        ray = np.where((m.along < 0.74)[..., None], np.array((214, 104, 24), float), np.array((34, 88, 226), float))
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.84, 0.87, 1.0], [(255, 176, 146), (255, 170, 128), (255, 184, 146), (164, 204, 255), (196, 222, 255)])
        ray = np.array((226, 126, 94), float)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.42 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.8], [CAUDAL_BASE[form], (255, 116, 32), (255, 132, 38)])
        # the blue hem reaches in along the membranes, one a little further than the next, and runs forward along both edges
        reach = np.interp(outer, [0.0, 0.55, 0.80, 0.90, 1.0], [0.64, 0.60, 0.42, 0.18, 0.0]) + 0.10 * (paintkit.cell_random(m.cell, 0, 61) - 0.5)
        reach = reach + 0.07 * (m.ray < 1.6 * THIN)
        blue = m.along > reach
        colour = np.where(blue[..., None], paintkit.ramp(m.along, [0.3, 0.8, 1.0], [(28, 84, 240), (42, 118, 255), (74, 152, 255)]), colour)
        # short dashes of blue lie before it, on the membranes between some of the rays
        start = 0.34 + 0.14 * paintkit.cell_random(m.cell, 1, 62)
        dash = (np.abs(m.across - 0.5) < 0.24) & (m.along > start) & (m.along < start + 0.12) & (paintkit.cell_random(m.cell, 2, 63) > 0.35) & (outer < 0.80)
        colour = paintkit.mix(colour, (54, 92, 224), 0.85 * (dash & ~blue))
        ray = np.where(blue[..., None], np.array((20, 58, 190), float), np.array((206, 72, 22), float))
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.90], [CAUDAL_BASE[form], (255, 128, 94), (255, 142, 110)])
        hem = (m.along > 0.935) | (outer > 0.965)
        colour = np.where(hem[..., None], np.array((196, 216, 255), float), colour)
        ray = np.where(hem[..., None], np.array((160, 184, 240), float), np.array((222, 84, 66), float))
    colour = colour * (1 + 0.07 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    return rays_of(m, colour, ray, THIN, 0.42, branch=0.45), m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    """Clear: orange rays with slits between them that let the flank show through."""
    tone = [(255, 138, 48), (255, 166, 84), (250, 184, 116), (244, 196, 140)] if form == "male" else [(255, 146, 92), (255, 168, 126), (255, 186, 150), (255, 202, 174)]
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.45, 1.0], tone)
    colour = rays_of(m, colour, (222, 112, 48) if form == "male" else (232, 122, 90), THIN, 0.5, branch=0.6)
    slit = (m.along > 0.42) & (m.along < 0.92) & (m.ray > 0.0105)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m):
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.62, 0.68, 1.0], [(255, 140, 44), (255, 124, 34), (48, 120, 255), (84, 158, 255)])
        ray = np.where((m.along < 0.65)[..., None], np.array((212, 90, 24), float), np.array((30, 80, 220), float))
    else:
        colour, ray = paintkit.ramp(m.along, [0.0, 0.3, 1.0], [(255, 196, 172), (255, 188, 160), (255, 214, 198)]), (232, 146, 118)
    return rays_of(m, colour, ray, THIN, 0.5, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (126, 62, 70)), ("gills", (116, 128, 142)), ("crease", (104, 146, 214)), ("stump", (226, 98, 32))),
         "female": (("mouth", (140, 66, 66)), ("gills", (178, 92, 78)), ("crease", (226, 146, 126)), ("stump", (232, 126, 94)))}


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
            seam = mask & ~fin_alpha & (near < 0.0075) & (up < 0.95)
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

    # Hovering: the pectoral fins row, one a little after the other; the tail only sways, the fish breathes.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.6, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    paddle(idle, 3, 48, 24, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows, 1.4 strokes a second, each lifting it a hair, while a gentle wave of the
    # same beat runs through the hind body.
    swim = animkit.Clip(1.43, 44)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.2, 60), ("tail", 5.2, 115), ("caudal_fin", 7.0, 175)], cycles=2)
    paddle(swim, 2, 58, 40, 24)
    swim.track("root", "position", lambda phase: (0, -0.018 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.60, 0.78)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 55), ("tail", 16.0, 112), ("caudal_fin", 19.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.10, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 9, sign * 6))
    fold(dart, 0.18, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.41 + 0.25 * max(0.0, -curl(phase)) + 0.085 * max(0.0, curl(phase)), 0))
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
