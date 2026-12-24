"""Green wrasse (Labrus viridis): model, two textures and animations.

    python tools/species/green_wrasse.py            writes the four asset files
    python tools/species/green_wrasse.py --layout   writes textures that show the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
end of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is measured from a photograph of a living fish taken
exactly from the side; the places of the fins are checked against a scientific drawing (D XVIII,12; A III,10).

One model carries two textures: the green dress, and the red one, a frequent colour form of either sex.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "green_wrasse"
TEXTURES = {"green": NAME, "red": f"{NAME}_red"}
WIDTH, HEIGHT = 512, 240
DENSITY = 88        # texels per unit: six texels are one scale
EYE_DENSITY = 130
LENGTH = 5.6
AXIS = 0.715        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.822, 0.664, 0.066),
    (0.08, 0.880, 0.608, 0.106),
    (0.15, 0.918, 0.572, 0.133),
    (0.36, 1.012, 0.492, 0.185),
    (0.61, 1.143, 0.412, 0.243),
    (0.91, 1.275, 0.345, 0.291),
    (1.21, 1.373, 0.285, 0.323),
    (1.52, 1.436, 0.240, 0.338),
    (1.82, 1.466, 0.212, 0.338),
    (2.12, 1.474, 0.200, 0.332),
    (2.43, 1.468, 0.200, 0.322),
    (2.73, 1.440, 0.202, 0.307),
    (3.04, 1.388, 0.216, 0.286),
    (3.34, 1.316, 0.248, 0.261),
    (3.64, 1.232, 0.298, 0.231),
    (3.94, 1.138, 0.355, 0.197),
    (4.15, 1.074, 0.390, 0.171),
    (4.45, 1.026, 0.408, 0.134),
    (4.74, 1.030, 0.400, 0.094),
])
MOUTH_CORNER = 0.36
JOINTS = (2.66, 4.12, 4.74)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.42, 0.040), (0.77, 0.155), (0.965, 0.325), (1.00, 0.51), (0.90, 0.725), (0.57, 0.930)]
TAIL_SHAPE = [(0.44, 0.048), (0.78, 0.165), (0.96, 0.325), (1.00, 0.50), (0.92, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.008, 0.020, 0.032, 0.038, 0.034, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the tip of a long snout, slanting down backwards."""
    return 0.735 - d * (0.735 - 0.664) / MOUTH_CORNER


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


GILL_SWEEP = [1.25, 1.27, 1.33, 1.40, 1.41, 1.33, 1.16, 1.00]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.035), (0.80, 0.13), (0.98, 0.30), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.41, 0.036), (0.75, 0.14), (0.955, 0.285), (1.0, 0.49), (0.90, 0.720), (0.56, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (0.09, 0.13, 0.165, 0.18, 0.18, 0.165, 0.13, 0.09)
    return [
        snout(0.008, (0.030, 0.818), (0.056, 0.800), 0.770),
        snout(0.15, (0.058, 0.908), (0.106, 0.866), 0.796),
        corner,
        section(0.47, [(0.41, 0.030), (0.77, 0.110), (0.96, 0.180), (1.0, 0.52), (0.87, 0.75), (0.50, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([0.80, 0.80, 0.80, 0.80, 0.80, 0.79, 0.74, 0.68], [(0.40, 0.030), (0.75, 0.115), (0.955, 0.205), (1.0, 0.50), (0.90, 0.73), (0.54, 0.935)]),
        section([1.03, 1.03, 1.06, 1.11, 1.11, 1.05, 0.94, 0.83], [(0.40, 0.034), (0.75, 0.130), (0.96, 0.250), (1.0, 0.49), (0.90, 0.72), (0.55, 0.933)]),
        gill,
        shoulder,
        section([1.76, 1.76, 1.78, 1.80, 1.80, 1.78, 1.72, 1.66], BODY_SHAPE),
        section(2.22, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.16, BODY_SHAPE),
        section(3.66, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.43, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 10, 13, 15
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=0.625, y=0.905, radius=0.095)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 146), "dorsal_1": (258, 146), "dorsal_2": (91, 146), "anal": (258, 180), "pectoral": (390, 146), "pelvic": (438, 2),
          "jaw": (438, 32), "eye": (438, 72), "mouth": (438, 108), "gills": (448, 108), "crease": (458, 108), "stump": (468, 108)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.56, 4.17, 3.06, 4.10
DORSAL_RAYS = 30                # XVIII,12
DORSAL_SPLIT = 12               # this spine ends the front part of the fin and begins the rear part
SPINES = 18


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 7, 12, 17, 20, 24, 26, 28, 29], [0.12, 0.175, 0.21, 0.225, 0.238, 0.244, 0.262, 0.335, 0.400, 0.390, 0.315, 0.225])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 17, 29], [38, 44, 49, 58])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.085, ANAL_START + 0.17], np.linspace(ANAL_START + 0.265, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 8, 10, 12], [0.12, 0.185, 0.235, 0.290, 0.335, 0.350, 0.320, 0.235])
    anal = lean(bases, lengths, np.linspace(38, 60, 13), down=True)

    # Tail fin: a broad fan with a rounded hind edge and rounded corners.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [LENGTH, LENGTH - 0.012, LENGTH - 0.055, LENGTH - 0.120, LENGTH - 0.215, LENGTH - 0.340])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 0.160, 0.312, 0.408, 0.464, 0.474])
    caudal = [((4.79, AXIS + 0.305 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # rounded paddle, longest just above its middle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [0.35, 0.52, 0.645, 0.685, 0.665, 0.570])
        angle = np.radians(-3 + 27 * t)
        base = np.array([0.017 * t, 0.085 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.46, 0.110), (0.505, 0.064), (0.485, 0.012), (0.415, -0.040), (0.33, -0.080), (0.245, -0.106)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.050, -0.050, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 8, 12], pad=0.030, embed=0.08),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 5, 9, 12, 15, 17], pad=0.030, embed=0.08),
        "anal": Fin(anal, [0, 3, 6, 9, 12], pad=0.030, embed=0.08),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.024, embed=0.12),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], pad=0.028, embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.028, embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.296, 0.660, z(1.510)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.085, 0.262, z(1.78)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.27, 0.93], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 1.415, z(2.05))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.04, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.04, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.85, 0))
    body = model.bone("body", "root", (0, 0.84, z(1.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.645, z(0.40)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.92, z(0.15)), island="mouth")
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
    for index, mesh, depth in ((FIRST_REAR, rear, 0.20), (FIRST_TAIL, tail, 0.13), (FIRST_CAUDAL, caudal, 0.08)):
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
    def jaw_ring(d, scale=1.0, tongue=0.024):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(0.0, tongue=0.002), jaw_ring(0.15), jaw_ring(MOUTH_CORNER + 0.008, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(np.mean([p[2] for p in points]) + LENGTH / 2), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.009)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

SCALE = 6       # texels: about 50 scales along the side, as on the fish. Whole texels keep every pearl spot alike.
PREOPERCLE = [(1.035, 1.03), (1.075, 0.92), (1.080, 0.80), (1.055, 0.69), (1.000, 0.59), (0.900, 0.51), (0.780, 0.46)]  # its edge, down and forward
# The broken whitish line of the green dress, from the eye to the tail.
PALE_LINE = [(0.74, 0.935), (1.05, 0.985), (1.40, 0.990), (2.00, 0.975), (2.66, 0.935), (3.30, 0.860), (3.90, 0.775), (4.60, 0.720)]
# The clouds of the red dress: length `d`, height as a share of the depth, half length, half height.
CLOUDS = [(1.56, 0.13, 0.13, 0.085), (1.93, 0.17, 0.12, 0.110), (2.27, 0.12, 0.14, 0.085), (2.68, 0.16, 0.14, 0.090), (3.02, 0.20, 0.13, 0.110), (3.42, 0.17, 0.12, 0.120), (3.80, 0.20, 0.12, 0.120),
          (1.62, 0.47, 0.17, 0.075), (2.12, 0.53, 0.13, 0.090), (2.42, 0.51, 0.12, 0.095), (2.86, 0.55, 0.11, 0.100), (3.18, 0.56, 0.10, 0.095), (3.70, 0.60, 0.17, 0.085), (4.30, 0.42, 0.13, 0.110)]

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.93, 1.0, 1.04, 1.03, 0.99, 0.94, 0.97, 1.0])

BACK = {"green": [(72, 104, 16), (90, 128, 20), (142, 190, 28), (186, 234, 40), (206, 240, 54), (228, 240, 88), (250, 244, 164)],
        "red": [(124, 88, 36), (150, 94, 40), (220, 104, 46), (255, 112, 58), (255, 112, 70), (255, 142, 110), (255, 206, 188)]}
PEARL = {"green": [(150, 214, 214), (186, 232, 236), (232, 246, 250), (255, 255, 252)], "red": [(206, 206, 178), (240, 226, 206), (255, 244, 232), (255, 250, 246)]}


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def pearls(xs, ys, jitter=False):
    """The spots, one on every scale: how much of the bright core of two by two texels and of the halo round it
    a texel shows, a random number for its scale, and the distance from the row's middle. On the head they are strewn less strictly."""
    row = ys // SCALE
    along = xs + SCALE // 2 * (row % 2)
    column = along // SCALE
    a, b = along % SCALE, ys % SCALE
    if jitter:
        a = a - np.floor(3 * paintkit.cell_random(column, row, 31)) + 1
        b = b - np.floor(3 * paintkit.cell_random(column, row, 32)) + 1
    u, v = np.abs(a - 2.5), np.abs(b - 2.5)
    core = (u < 1) & (v < 1)
    halo = (u < 2) & (v < 2) & (u + v < 2.5) & ~core
    return core, halo, paintkit.cell_random(column, row, 5), v


def paint_trunk(form, d, y, h, xs, ys):
    stops = [0.0, 0.12, 0.30, 0.50, 0.68, 0.86, 1.0]
    colour = paintkit.ramp(h, stops, BACK[form])
    core, halo, chance, v = pearls(xs, ys)
    if form == "red":
        away = np.full(d.shape, 9.0)
        for centre, at, long, high in CLOUDS:
            away = np.minimum(away, np.hypot((d - centre) / long, (h - at) / high))
        cloud = paintkit.step(1.25, 0.75, away + 1.3 * (paintkit.noise(d / 0.11, y / 0.11, 91) - 0.5) + 0.35 * (chance - 0.5))
        colour = paintkit.mix(colour, (104, 42, 26), 0.55 * cloud * np.interp(h, [0.3, 0.6], [1.0, 0.70]))
    else:
        # low on the flank the skin between the spots turns golden
        colour = paintkit.mix(colour, (255, 226, 70), 0.30 * paintkit.step(0.55, 0.80, h) * paintkit.step(1.3, 1.8, d) * paintkit.step(4.4, 3.6, d))
    # the skin is a little deeper between the scales
    colour *= (1 - 0.07 * (~core & ~halo))[..., None] * (1 + 0.04 * (chance - 0.5))[..., None]
    colour *= (1 + 0.06 * (paintkit.noise(d * 5, y * 6, 1) - 0.5))[..., None]
    pearl = paintkit.ramp(h, [0.05, 0.30, 0.55, 0.80], PEARL[form])
    if form == "green":
        away, _ = paintkit.polyline_distance(d, y, PALE_LINE)
        gaps = paintkit.step(0.30, 0.52, paintkit.noise(d / 0.15, np.full(d.shape, 0.5), 41))
        line = paintkit.step(0.050, 0.030, away) * gaps * np.interp(d, [1.4, 3.4, 4.6], [1.0, 0.8, 0.25])
        colour = paintkit.mix(colour, (236, 242, 222), line * np.where(v < 1, 0.62, 0.16))
    size = np.interp(h, [0.0, 0.25, 0.50, 0.75, 0.95], [0.16, 0.24, 0.40, 0.62, 0.70])
    strong = np.interp(h, [0.0, 0.25, 0.50], [0.56, 0.70, 0.84]) * (0.88 + 0.12 * chance)
    return paintkit.mix(colour, pearl, core * strong + halo * size)


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    colour = paint_trunk(form, d, y, h, xs, ys)
    # the lateral line: high on the flank, it drops under the end of the dorsal fin
    lateral = np.interp(d, [1.42, 1.9, 3.0, 3.6, 4.05, 4.74], [1.235, 1.285, 1.190, 1.020, 0.830, 0.740])
    colour *= (1 - 0.12 * (np.abs(y - lateral) < 0.0062) * (xs % 6 < 4) * (d > 1.42) * (d < 4.70))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.22 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 0.05) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 0.05))[..., None]
    # the root of the pectoral fin, a paler crease
    root = np.hypot((d - 1.49) / 0.045, (y - 0.665) / 0.115)
    colour = paintkit.mix(colour, (226, 226, 84) if form == "green" else (255, 156, 96), 0.60 * paintkit.step(1.15, 0.8, root))
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.0, 0.35, into))
    colour *= ((1 - 0.10 * into) * (1 - 0.22 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 26), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys), colour)


HEAD = {"green": [(78, 112, 18), (92, 134, 22), (138, 190, 30), (182, 234, 44), (204, 240, 64), (230, 242, 116), (240, 246, 172)],
        "red": [(124, 90, 40), (146, 98, 44), (212, 110, 54), (250, 118, 66), (255, 130, 88), (255, 180, 154), (255, 214, 198)]}
LIPS = {"green": (214, 226, 96), "red": (240, 176, 132)}


def paint_head(form, y, d, k, ring, t, h, xs, ys):
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    head = paintkit.ramp(h, [0.0, 0.14, 0.34, 0.56, 0.74, 0.90, 1.0], HEAD[form])
    if form == "green":     # gold on the cheek
        head = paintkit.mix(head, (236, 196, 56), 0.42 * np.clip(1.15 - np.hypot((d - 0.80) / 0.24, (y - 0.73) / 0.13), 0, 1))
    else:                   # a dusky mask through the eye and over the nape, as the clouds of the flank
        dusk = paintkit.step(0.42, 0.62, paintkit.noise(d / 0.13, y / 0.075, 93)) * paintkit.step(0.62, 0.40, h) * paintkit.step(0.15, 0.35, d)
        head = paintkit.mix(head, (104, 48, 28), 0.42 * dusk)
    # small spots everywhere but on the snout and the lips
    core, halo, chance, _ = pearls(xs, ys, jitter=True)
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    place = (socket > 1.35) * paintkit.step(0.16, 0.34, d) * (chance > 0.14)
    pearl = paintkit.ramp(h, [0.05, 0.30, 0.55, 0.80], PEARL[form])
    head = paintkit.mix(head, pearl, place * (0.74 * core + np.interp(h, [0.3, 0.8], [0.04, 0.26]) * halo))
    # a pale streak runs back from the eye, a shorter one forward
    streaks = np.minimum(paintkit.polyline_distance(d, y, PALE_LINE)[0], paintkit.polyline_distance(d, y, [(0.42, 0.875), (0.52, 0.888)])[0] + 0.002)
    broken = paintkit.noise(d / 0.07, np.full(d.shape, 0.5), 43) > 0.30
    head = paintkit.mix(head, (238, 236, 214), (0.72 if form == "green" else 0.40) * (streaks < 0.013) * broken * (socket > 1.12))
    head *= (1 + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    head *= np.interp(t, *FORM)[..., None]
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 1.03) & (t < 0.9)
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 0.84, (y - 0.72) * 1.2) / 0.22, 0, 1) - 0.11 * lateral * ahead * paintkit.step(0.075, 0.008, edge))[..., None]
    head *= (1 - 0.17 * lateral * (edge < 0.0085))[..., None]
    head = paintkit.mix(head, (222, 232, 128) if form == "green" else (255, 196, 160), 0.26 * lateral * ~ahead * (edge > 0.0085) * (edge < 0.026))
    # the free edge of the gill cover: a pale membrane, then the crease
    head *= (1 - 0.15 * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (220, 232, 110) if form == "green" else (255, 180, 144), 0.55 * (ring > GILL_RING - 0.10) * (k > 2.6) * (k < 6.5))
    head *= (1 - 0.24 * paintkit.step(1.42, 1.0, socket))[..., None]    # the socket: a soft shadow round the eye

    # Thick lips: a roll over the mouth, set off by a line; the cleft; two nostrils.
    roll = lip + np.interp(d, [0.0, 0.12, 0.30, 0.40], [0.036, 0.054, 0.046, 0.008])
    upper_lip = (d < 0.395) & (y > lip) & (y < roll)
    head = paintkit.mix(head, LIPS[form], 0.80 * upper_lip)
    head *= (1 - 0.24 * (d < 0.40) * (np.abs(y - roll - 0.005) < 0.0062))[..., None]
    head = paintkit.mix(head, (52, 44, 30) if form == "green" else (74, 34, 30), 0.62 * (d > 0.014) * (d < MOUTH_CORNER + 0.030) * (y > lip - np.where(d > MOUTH_CORNER, 0.008, 0.04)) * (y < lip + 0.0060))
    for spot_d, spot_y in ((0.400, 0.950), (0.470, 0.985)):
        head = paintkit.mix(head, (30, 34, 18), 0.70 * (np.hypot(d - spot_d, y - spot_y) < 0.0095))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(228, 236, 128), (200, 222, 82), (212, 228, 108), (222, 232, 150)] if form == "green" else [(252, 206, 176), (244, 160, 128), (248, 184, 160), (252, 196, 176)]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], tones)
    colour *= (1 - 0.14 * (np.abs(k - 1.62) < 0.13) * (d > 0.03))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (96, 84, 50), 0.40 * (k < 1.08) * (d > 0.02)) * np.where(d < 0.02, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A dusky iris between two thin rings of orange gold, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    iris = [(196, 178, 52), (150, 138, 36), (104, 104, 26)] if form == "green" else [(250, 132, 62), (226, 92, 44), (170, 62, 34)]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], iris)
    colour = paintkit.mix(colour, (255, 178, 52), 0.95 * (radius < 0.56))
    colour = np.where((radius < 0.42)[..., None], (12, 14, 16), colour)
    colour = paintkit.mix(colour, (250, 160, 48) if form == "green" else (255, 120, 64), 0.85 * (radius > 0.84))
    colour = np.where((np.maximum(np.abs(a + 0.018), np.abs(b - 0.019)) < 0.0080)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"green": (168, 204, 40), "red": (240, 104, 56)}
FIN_SKIN = {"green": [(158, 196, 36), (186, 220, 44), (204, 228, 58)], "red": [(240, 108, 56), (250, 122, 66), (255, 144, 82)]}
FIN_RAY = {"green": (104, 128, 22), "red": (190, 76, 46)}
FIN_PEARL = {"green": (196, 236, 232), "red": (255, 226, 206)}
HEM = {"green": (110, 196, 214), "red": (142, 184, 236)}
THIN = 0.0062  # half the width of a ray one texel thick


def fin_skin(form, m, fin, corner, first=0):
    """Membrane and rays, with a pale spot on the membrane at even steps, moved by half a step from one to the next."""
    colour = paintkit.ramp(m.along, [0.0, 0.45, 1.0], FIN_SKIN[form])
    colour = colour * (1 + 0.07 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.14 * paintkit.step(0.14, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, FIN_RAY[form], 0.50 * (m.ray < THIN))
    rays = np.asarray(fin.rays, float)
    long = np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1)
    cell = np.clip(m.cell, 0, len(rays) - 2)
    length = long[cell] + (long[cell + 1] - long[cell]) * m.across
    # every spot is a block of two by two whole texels, so that all are alike however the rays slant
    spot = np.zeros(m.cell.shape, bool)
    middles = (rays[:-1] + rays[1:]) / 2
    for i, (base, tip) in enumerate(middles):
        reach = np.linalg.norm(tip - base)
        narrow, wide = np.linalg.norm(rays[i + 1] - rays[i], axis=1)
        for way in np.arange(0.060 + 0.041 * ((i + first) % 2), reach - 0.045, 0.082):
            if narrow + (wide - narrow) * way / reach < 0.051:     # too close together at the base of a fan
                continue
            u, v = np.rint(fin.pixel(base + (tip - base) * way / reach, DENSITY, corner)).astype(int)
            spot[v - 1:v + 1, u - 1:u + 1] = True
    return paintkit.mix(colour, FIN_PEARL[form], 0.72 * spot), length


def paint_dorsal(form, m, fin, corner, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number = first + m.cell + m.across
    colour, length = fin_skin(form, m, fin, corner, first)
    colour = paintkit.mix(colour, HEM[form], 0.70 * ((1 - m.along) * length < 0.016))
    notch = np.interp(number, [0, 4, 17, 19], [0.13, 0.10, 0.08, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (m.along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m, fin, corner):
    colour, length = fin_skin(form, m, fin, corner)
    colour = paintkit.mix(colour, HEM[form], 0.80 * ((1 - m.along) * length < 0.026))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m, fin, corner):
    colour, length = fin_skin(form, m, fin, corner)
    outer = np.abs(m.position - 0.5) * 2
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.80)
    colour = paintkit.mix(colour, FIN_RAY[form], 0.22 * twig)
    colour = paintkit.mix(colour, HEM[form], 0.80 * (((1 - m.along) * length < 0.024) | (outer > 0.975)))
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))


def paint_pectoral(form, m, fin, corner):
    """Clear: coloured rays with slits between them that let the flank show through."""
    tone = [(196, 212, 44), (206, 220, 70), (214, 224, 100), (220, 226, 130)] if form == "green" else [(246, 128, 66), (250, 150, 92), (252, 172, 118), (252, 190, 144)]
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.45, 1.0], tone)
    colour = paintkit.mix(colour, (134, 146, 30) if form == "green" else (206, 92, 52), 0.55 * (m.ray < THIN))
    slit = (m.along > 0.45) & (m.along < 0.92) & (m.ray > 0.0165)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m, fin, corner):
    colour, length = fin_skin(form, m, fin, corner)
    colour = paintkit.mix(colour, HEM[form], 0.75 * ((1 - m.along) * length < 0.024))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m, fin, corner: paint_dorsal(form, m, fin, corner, 0), "dorsal_2": lambda form, m, fin, corner: paint_dorsal(form, m, fin, corner, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"green": (("mouth", (132, 78, 70)), ("gills", (150, 120, 60)), ("crease", (164, 186, 50)), ("stump", (156, 190, 40))),
         "red": (("mouth", (140, 66, 60)), ("gills", (172, 78, 58)), ("crease", (226, 120, 84)), ("stump", (226, 98, 54)))}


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
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), parts[name], LAYOUT[name])
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(attrs[..., 0], attrs[..., 1], *parts[name].rays[-1])
            seam = mask & ~fin_alpha & (near < 0.010) & (up < 0.95)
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
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows, 1.8 strokes a second, each lifting it a hair, while a gentle wave of the
    # same beat runs through the hind body.
    swim = animkit.Clip(1.1, 44)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.2, 60), ("tail", 5.2, 115), ("caudal_fin", 7.0, 175)], cycles=2)
    paddle(swim, 2, 58, 40, 24)
    swim.track("root", "position", lambda phase: (0, -0.025 * animkit.sine(phase, 2, 60), 0))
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
    flop.track("root", "position", lambda phase: (0, -0.512 + 0.36 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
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
