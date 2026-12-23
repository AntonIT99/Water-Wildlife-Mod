"""East Atlantic peacock wrasse (Symphodus tinca): model, two textures and animations.

    python tools/species/east_atlantic_peacock_wrasse.py            writes the four asset files
    python tools/species/east_atlantic_peacock_wrasse.py --layout   writes textures that show the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4.0 units from the snout to the
end of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is the middle of six photographs taken from the side,
three of males and three of females, whose depth is between 0.23 and 0.32 of the length; fin counts are the
species' usual ones (D XV,11; A III,10), as are the 35 or so scales along the side.

One model carries two textures: females and young fish are beige with brown bands of spotted scales, a dark
mask and a black spot on the tail stalk; large males are yellow-green with wine red bands and blue fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "east_atlantic_peacock_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 118       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 170
LENGTH = 4.0
AXIS = 0.725        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The forehead is hollow above the thick lips.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.796, 0.668, 0.064),
    (0.08, 0.842, 0.604, 0.104),
    (0.16, 0.864, 0.556, 0.130),
    (0.30, 0.901, 0.488, 0.160),
    (0.45, 0.967, 0.420, 0.189),
    (0.60, 1.055, 0.362, 0.216),
    (0.80, 1.160, 0.298, 0.245),
    (0.95, 1.219, 0.262, 0.261),
    (1.10, 1.259, 0.237, 0.272),
    (1.30, 1.290, 0.213, 0.280),
    (1.50, 1.300, 0.202, 0.280),
    (1.70, 1.295, 0.200, 0.275),
    (1.94, 1.272, 0.206, 0.263),
    (2.10, 1.247, 0.223, 0.250),
    (2.30, 1.204, 0.256, 0.231),
    (2.50, 1.150, 0.302, 0.208),
    (2.70, 1.084, 0.356, 0.181),
    (2.90, 1.014, 0.414, 0.152),
    (3.05, 0.972, 0.455, 0.130),
    (3.15, 0.957, 0.479, 0.115),
    (3.26, 0.954, 0.492, 0.098),
    (3.38, 0.962, 0.488, 0.072),
    (3.50, 0.970, 0.480, 0.044),
])
MOUTH_CORNER = 0.21
JOINTS = (1.94, 2.90, 3.38)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A compressed oval, fuller below than
# above; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.36, 0.034), (0.72, 0.140), (0.95, 0.310), (1.00, 0.52), (0.90, 0.735), (0.56, 0.930)]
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
    """Height of the line where the jaws meet: small, at the tip of the snout, slanting down a little."""
    return 0.730 - d * (0.730 - 0.694) / MOUTH_CORNER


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


GILL_SWEEP = [0.90, 0.92, 0.97, 1.03, 1.05, 0.99, 0.86, 0.74]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.035), (0.80, 0.12), (0.98, 0.28), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.37, 0.032), (0.72, 0.130), (0.95, 0.275), (1.0, 0.49), (0.90, 0.725), (0.56, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (0.07, 0.10, 0.125, 0.135, 0.135, 0.125, 0.10, 0.07)
    return [
        snout(0.006, (0.030, 0.793), (0.053, 0.779), 0.755),
        snout(0.08, (0.044, 0.835), (0.084, 0.810), 0.770),
        corner,
        section(0.35, [(0.40, 0.024), (0.76, 0.070), (0.96, 0.120), (1.0, 0.50), (0.87, 0.75), (0.50, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([0.69, 0.69, 0.69, 0.69, 0.68, 0.66, 0.61, 0.55], [(0.38, 0.024), (0.72, 0.075), (0.945, 0.140), (1.0, 0.47), (0.90, 0.73), (0.54, 0.935)]),
        section([0.80, 0.80, 0.82, 0.86, 0.86, 0.82, 0.74, 0.64], [(0.37, 0.030), (0.72, 0.110), (0.95, 0.215), (1.0, 0.48), (0.90, 0.725), (0.55, 0.933)]),
        gill,
        shoulder,
        section([1.30, 1.30, 1.31, 1.33, 1.33, 1.31, 1.27, 1.23], BODY_SHAPE),
        section(1.62, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.28, BODY_SHAPE),
        section(2.60, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.13, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 10, 13, 15
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=0.520, y=0.838, radius=0.086)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (418, 2), "pectoral": (434, 100), "pelvic": (446, 165), "jaw": (46, 202), "eye": (2, 202),
          "mouth": (90, 202), "gills": (100, 202), "crease": (110, 202), "stump": (120, 202), "dorsal_1": (2, 164), "dorsal_2": (140, 164), "anal": (316, 164)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.08, 3.00, 2.20, 2.98
DORSAL_RAYS = 26                # XV,11
DORSAL_SPLIT = 10               # this spine ends the front part of the fin and begins the rear part
SPINES = 15


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 7, 11, 14, 17, 20, 22, 24, 25], [0.090, 0.135, 0.165, 0.190, 0.205, 0.210, 0.222, 0.275, 0.305, 0.300, 0.245, 0.180])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 14, 25], [38, 44, 50, 60])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.065, ANAL_START + 0.13], np.linspace(ANAL_START + 0.200, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 8, 10, 12], [0.095, 0.150, 0.195, 0.235, 0.268, 0.275, 0.250, 0.180])
    anal = lean(bases, lengths, np.linspace(42, 62, 13), down=True)

    # Tail fin: a broad paddle with a gently rounded hind edge and rounded corners.
    spread = np.linspace(-1, 1, 14)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [LENGTH, LENGTH - 0.006, LENGTH - 0.026, LENGTH - 0.058, LENGTH - 0.110, LENGTH - 0.195])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 0.118, 0.232, 0.305, 0.348, 0.352])
    caudal = [((3.42, AXIS + 0.228 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # rounded paddle, longest just above its middle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [0.27, 0.39, 0.480, 0.520, 0.510, 0.455])
        angle = np.radians(-3 + 27 * t)
        base = np.array([0.012 * t, 0.066 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.400, 0.084), (0.425, 0.048), (0.400, 0.008), (0.340, -0.030), (0.265, -0.060), (0.190, -0.080)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.038, -0.038, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 4, 7, 10], pad=0.022, embed=0.06),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 4, 7, 11, 13, 15], pad=0.022, embed=0.06),
        "anal": Fin(anal, [0, 3, 6, 9, 12], pad=0.022, embed=0.06),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 13], pad=0.022, embed=0.10),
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
PECTORAL_ORIGIN = np.array([0.252, 0.560, z(1.145)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.062, 0.245, z(1.32)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.27, 0.94], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 1.245, z(1.50))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.03, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.03, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.74, 0))
    body = model.bone("body", "root", (0, 0.74, z(1.42)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.675, z(0.235)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.87, z(0.08)), island="mouth")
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
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 3)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth, slim in ((FIRST_REAR, rear, 0.14, 0.85), (FIRST_TAIL, tail, 0.09, 0.85), (FIRST_CAUDAL, caudal, 0.06, 0.72)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (slim, 0.92, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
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
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.68, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
# depth there, `t` the way over the skin: both 0 on the back, 1 on the belly.
#
# Both sexes wear the same three bands, made of whole scales: under the dorsal fin, along the upper flank into the
# tail fin, and from the gill cover to the black spot. The rows of scales run along the middle band.

SCALE = (7.8, 7.4)                  # texels: about 35 scales along the side, as on the fish
BAND_AT = [1.05, 1.40, 1.94, 2.40, 2.80, 3.10, 3.40]
BANDS = [   # way over the skin of each band's middle, at the lengths above; half its height in rows of scales
    ([0.175, 0.170, 0.165, 0.160, 0.150, 0.130, 0.110], [1.60, 1.50, 1.25, 1.00, 0.70, 0.00, 0.00]),
    ([0.395, 0.380, 0.365, 0.355, 0.350, 0.345, 0.340], [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
    ([0.600, 0.595, 0.585, 0.580, 0.580, 0.580, 0.580], [1.05, 1.05, 0.95, 0.80, 0.75, 0.75, 0.75]),
]
SPOT = dict(d=3.265, y=0.715, long=0.064, high=0.051)       # the black spot on the tail stalk
PREOPERCLE = [(0.745, 0.86), (0.775, 0.78), (0.785, 0.68), (0.765, 0.58), (0.715, 0.49), (0.640, 0.425), (0.56, 0.40)]  # its edge, down and forward
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.93, 1.0, 1.04, 1.03, 0.99, 0.94, 0.97, 1.0])
CYAN = (92, 214, 255)


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


class Scales:
    """Which scale each texel belongs to, where on it the texel lies, and how far the scale is inside a band."""

    def __init__(self, mask, xs, ys):
        # A column of the texture is one length of the fish, and its rows count the way over the skin.
        some = mask.any(axis=0)
        first, last = np.argmax(mask, axis=0), mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
        columns = np.arange(mask.shape[1])
        self.top, self.girth = np.interp(columns, columns[some], first[some]), np.interp(columns, columns[some], (last - first)[some])
        self.place = (columns + 0.5 - SKIN_CORNER[0]) / DENSITY + LENGTH / 2
        middle = self.top + self.girth * np.interp(self.place, BAND_AT, BANDS[1][0])
        rows = (ys + 0.5 - middle[xs]) / SCALE[1]
        self.row = np.floor(rows).astype(int)
        along = (xs + 0.5) / SCALE[0] + 0.5 * (self.row % 2)
        self.column = np.floor(along).astype(int)
        self.u, self.v = along - self.column - 0.5, rows - self.row - 0.5
        self.chance = paintkit.cell_random(self.column, self.row, 5)
        self.centre = np.clip(np.rint((self.column + 0.5 - 0.5 * (self.row % 2)) * SCALE[0]).astype(int), 0, mask.shape[1] - 1)
        self.d = self.place[self.centre]    # of the middle of the scale

    def band(self, number):
        """How far each scale lies inside a band, 0..1, by chance a little more or less; and the same for each texel,
        without the steps from scale to scale."""
        way, half = (np.interp(self.place, BAND_AT, line) for line in BANDS[number])
        middle = (way - np.interp(self.place, BAND_AT, BANDS[1][0])) * self.girth / SCALE[1]
        columns = np.arange(self.row.shape[1])
        rows = self.row + self.v + 0.5
        wander = paintkit.noise(self.place[columns] / 0.11, np.full(columns.shape, 0.5 + number), 41) - 0.5
        inside = (half[self.centre] + 0.55 - np.abs(self.row + 0.5 - middle[self.centre])) / 0.75 + 0.55 * (self.chance - 0.5)
        return np.clip(inside, 0, 1) * (half[self.centre] > 0), paintkit.step(half + 0.55 + 0.7 * wander, half - 0.25 + 0.7 * wander, np.abs(rows - middle)) * (half > 0)

    @property
    def rim(self):
        return paintkit.step(0.40, 0.62, np.hypot(self.u + 0.15, self.v * 0.95))


def spot_distance(d, y):
    return np.hypot((d - SPOT["d"]) / SPOT["long"], (y - SPOT["y"]) / SPOT["high"])


def marks(scales, size, wide=0.41, high=0.45):
    """The coloured middle of each scale, 0..1: a rounded block that leans back, `size` is its share of the full one."""
    shift = 0.16 * (paintkit.cell_random(scales.column, scales.row, 6) - 0.5)
    size = np.maximum(size, 1e-3)
    away = (np.abs((scales.u + 0.20 * scales.v + shift) / (wide * size)) ** 2.6 + np.abs(scales.v / (high * size)) ** 2.6) ** (1 / 2.6)
    return paintkit.step(1.16, 0.84, away) * (size > 0.35)


def pearls(scales):
    """A bright dot of two by two texels in the gap between two scales of a row."""
    return (np.abs(np.abs(scales.u) - 0.5) * SCALE[0] < 1.05) & (np.abs(scales.v) * SCALE[1] < 1.05)


def male_trunk(d, y, h, t, scales):
    colour = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.50, 0.66, 0.82, 1.0],
                           [(104, 132, 44), (132, 160, 48), (164, 200, 58), (188, 222, 62), (212, 230, 72), (228, 232, 104), (232, 228, 146)])
    # greener towards the head, as if the bluish cheeks ran out over the shoulder
    colour = paintkit.mix(colour, (112, 182, 128), 0.42 * paintkit.step(1.75, 1.05, d) * paintkit.step(0.80, 0.55, h))
    colour = paintkit.mix(colour, (48, 88, 172), 0.90 * paintkit.step(3.12, 3.44, d))     # the blue of the tail fin begins here
    plain = np.zeros(d.shape, bool)
    red = np.array((164, 34, 58), float) * np.interp(h, [0.02, 0.30], [0.80, 1.0])[..., None]
    for number in range(3):
        inside, ground = scales.band(number)
        if number == 2:         # the lowest band is broken into groups, and begins behind the blotch
            groups = lambda at: paintkit.step(0.26, 0.42, paintkit.noise(at / 0.17, np.full(at.shape, 0.5), 43))
            inside, ground = inside * groups(scales.d) * (scales.d > 1.46) * (scales.d < 3.20), ground * groups(d) * paintkit.step(1.42, 1.52, d) * paintkit.step(3.24, 3.12, d)
        if number == 0:         # and the highest begins as loose spots
            inside, ground = inside * np.interp(scales.d, [1.05, 1.45], [0.62, 1.0]), ground * paintkit.step(1.15, 1.55, d)
        # a warm shade below the scales ties them together, so that from afar a band is left and no dots
        colour = paintkit.mix(colour, (160, 48, 56), 0.76 * ground)
        colour = paintkit.mix(colour, red * (0.90 + 0.18 * scales.chance[..., None]), 0.94 * marks(scales, 0.55 + 0.45 * inside) * (inside > 0.36))
        dots = pearls(scales) * (inside > 0.45) * np.interp(scales.d, [1.3, 1.9], [0.0, 1.0]) * (0.55 + 0.45 * scales.chance)
        colour = paintkit.mix(colour, CYAN, (0.36 if number == 0 else 0.50) * dots)
        plain |= (ground > 0.5) | (inside > 0.36)
    # single red scales over the shoulder
    alone = ~plain & (scales.d < 1.34) & (h < 0.52) & (scales.chance > 0.62)
    colour = paintkit.mix(colour, red, 0.80 * alone * marks(scales, 0.62 + 0.25 * scales.chance))
    # the dark blue-green blotch above the pectoral fin
    blotch = (np.abs((d - 1.27) / 0.235) ** 2.0 + np.abs((y - 0.735 + 0.05 * (d - 1.27)) / 0.098) ** 2.0) ** 0.5 + 0.55 * (paintkit.noise(d / 0.07, y / 0.05, 31) - 0.5)
    colour = paintkit.mix(colour, (20, 72, 92), 0.94 * paintkit.step(1.16, 0.80, blotch))
    plain |= blotch < 1
    # the root of the pectoral fin
    colour = paintkit.mix(colour, (255, 186, 60), 0.75 * paintkit.step(1.1, 0.8, np.hypot((d - 1.12) / 0.06, (y - 0.56) / 0.095)))
    colour = paintkit.mix(colour, (30, 40, 92), 0.72 * paintkit.step(1.12, 0.88, spot_distance(d, y)))
    return colour, plain


def female_trunk(d, y, h, t, scales):
    colour = paintkit.ramp(h, [0.0, 0.12, 0.30, 0.48, 0.62, 0.76, 0.88, 1.0],
                           [(140, 122, 74), (168, 148, 92), (214, 196, 132), (234, 220, 160), (244, 234, 190), (252, 246, 222), (255, 251, 236), (252, 250, 240)])
    plain = np.zeros(d.shape, bool)
    for number, (brown, strength) in enumerate((((128, 88, 48), 0.72), ((132, 86, 52), 0.90), ((120, 74, 48), 0.92))):
        inside, ground = scales.band(number)
        last = 3.46 if number < 2 else 3.15
        inside, ground = inside * (scales.d < last), ground * paintkit.step(last + 0.02, last - 0.06, d)
        colour = paintkit.mix(colour, (178, 138, 92), strength * 0.62 * ground)
        colour = paintkit.mix(colour, np.array(brown, float) * (0.92 + 0.16 * scales.chance[..., None]), strength * marks(scales, 0.55 + 0.45 * inside) * (inside > 0.36))
        plain |= ground > 0.5
    # pale glints between the scales of the back
    colour = paintkit.mix(colour, (214, 228, 214), 0.34 * (pearls(scales) & (h > 0.05) & (h < 0.62)))
    colour = paintkit.mix(colour, CAUDAL_BASE["female"], 0.95 * paintkit.step(3.20, 3.42, d))
    # the root of the pectoral fin, with the small dark crescent over it
    colour = paintkit.mix(colour, (250, 206, 150), 0.60 * paintkit.step(1.1, 0.8, np.hypot((d - 1.12) / 0.06, (y - 0.56) / 0.09)))
    ring = np.hypot((d - 1.165) / 0.095, (y - 0.600) / 0.095)
    colour = paintkit.mix(colour, (96, 46, 40), 0.85 * ((np.abs(ring - 1.0) < 0.15) & (y > 0.615) & (d < 1.22)))
    away = spot_distance(d, y)
    colour = paintkit.mix(colour, (250, 240, 204), 0.55 * paintkit.step(1.55, 1.15, away))
    colour = paintkit.mix(colour, (18, 16, 26), 0.97 * (away < 0.97))
    return colour, plain | (away < 1.5)


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    scales = Scales(mask, xs, ys)
    colour, plain = (male_trunk if form == "male" else female_trunk)(d, y, h, t, scales)
    # a scale's rim is a deeper tone of the same hue, not a greyer one
    deep = np.where(plain, 0.0, 0.11) * paintkit.step(0.98, 0.78, t)
    colour = colour * (1.02 - deep[..., None] * scales.rim[..., None] * np.array([1.0, 0.8, 1.2]))
    colour *= (1 + 0.05 * (scales.chance - 0.5) * ~plain * paintkit.step(0.95, 0.75, t))[..., None]
    colour *= (1 + 0.05 * (paintkit.noise(d * 5, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END + 0.04) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 0.04))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    colour = paintkit.mix(colour, CAUDAL_BASE[form], 0.95 * paintkit.step(0.0, 0.7, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.12 * paintkit.step(0.0, 0.3, into)) * (1 - 0.20 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 36), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - (0.16 if form == "male" else 0.24) * paintkit.step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, t * scales.girth[xs] / DENSITY, k, ring, t, h, xs, ys), colour)


def smooth(line):
    """Rounds the corners of a line by cutting them off, twice."""
    line = np.asarray(line, float)
    for _ in range(2):
        a, b = line[:-1], line[1:]
        line = np.concatenate([line[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2), line[-1:]])
    return line


# Lines on the head, from the snout backwards.
MASK_ABOVE = [(0.115, 0.798), (0.20, 0.824), (0.30, 0.846), (0.40, 0.876), (0.46, 0.890)]       # the dark mask between lips and eye
MASK_BELOW = [(0.115, 0.796), (0.16, 0.778), (0.22, 0.756), (0.32, 0.748), (0.40, 0.772), (0.47, 0.796)]
BROW = [(0.16, 0.060), (0.28, 0.095), (0.38, 0.120), (0.47, 0.165)]       # a thin second line over the nostrils: length and way over the skin
BEHIND_EYE = [(0.60, 0.832), (0.72, 0.812), (0.84, 0.796), (0.96, 0.772), (1.06, 0.752)]
UNDER_EYE = [(0.34, 0.728), (0.42, 0.744), (0.50, 0.742), (0.58, 0.752), (0.66, 0.776), (0.78, 0.768)]
# The spots on nape and cheek, red in males: length `d`, way over the skin from the middle of the back in units, radius.
HEAD_SPOTS = [(0.60, 0.215, 0.014), (0.68, 0.150, 0.016), (0.665, 0.300, 0.017), (0.75, 0.235, 0.020), (0.755, 0.375, 0.016), (0.80, 0.100, 0.017), (0.825, 0.300, 0.022), (0.83, 0.175, 0.018), (0.845, 0.450, 0.017),
              (0.90, 0.235, 0.021), (0.905, 0.370, 0.022), (0.935, 0.480, 0.017), (0.965, 0.300, 0.021), (0.975, 0.420, 0.020), (0.99, 0.545, 0.016),
              (0.86, 0.700, 0.013), (0.93, 0.665, 0.015), (0.915, 0.765, 0.012), (0.985, 0.725, 0.014)]


def band_between(d, y, above, below):
    """1 between two lines that run from left to right, with an edge a texel wide."""
    above, below = np.asarray(above), np.asarray(below)
    return paintkit.step(-0.004, 0.004, np.interp(d, above[:, 0], above[:, 1]) - y) * paintkit.step(-0.004, 0.004, y - np.interp(d, below[:, 0], below[:, 1]))


def paint_head(form, y, d, way, k, ring, t, h, xs, ys):
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    male = form == "male"
    if male:
        head = paintkit.ramp(h, [0.0, 0.14, 0.32, 0.50, 0.66, 0.85, 1.0],
                             [(70, 118, 96), (92, 144, 112), (120, 182, 158), (142, 208, 214), (158, 218, 232), (190, 230, 222), (206, 230, 202)])
        head = paintkit.mix(head, (118, 176, 92), 0.45 * paintkit.step(0.50, 0.15, d) * (h < 0.6))
        dark, edge_tone = (22, 62, 88), (64, 176, 236)
    else:
        head = paintkit.ramp(h, [0.0, 0.14, 0.32, 0.50, 0.66, 0.85, 1.0],
                             [(136, 112, 72), (162, 138, 92), (212, 192, 146), (238, 230, 208), (238, 242, 242), (244, 248, 250), (248, 250, 250)])
        dark, edge_tone = (50, 32, 30), (236, 232, 214)
    head *= (1 + 0.03 * fleck)[..., None]
    head *= np.interp(t, *FORM)[..., None]
    for spot_d, spot_way, radius in HEAD_SPOTS:
        if male or spot_way < 0.42:     # females have a few on the nape only, faint and brown
            head = paintkit.mix(head, (164, 42, 58) if male else (124, 84, 50), (0.82 if male else 0.50) * paintkit.step(radius + 0.005, radius - 0.003, np.hypot((d - spot_d) * 0.9, way - spot_way + 0.3 * (d - spot_d))))

    # The mask runs from the upper lip to the eye and on behind it to the edge of the gill cover.
    mask = band_between(d, y, MASK_ABOVE, MASK_BELOW) * (d > 0.12) * (d < 0.50)
    head = paintkit.mix(head, dark, 0.93 * mask)
    behind = paintkit.polyline_distance(d, y, smooth(BEHIND_EYE))[0]
    if male:
        head = paintkit.mix(head, edge_tone, 0.80 * (np.minimum(np.abs(behind - 0.026), paintkit.polyline_distance(d, y, smooth(UNDER_EYE))[0]) < 0.0062) * (d > 0.33) * (d < 0.86))
        head = paintkit.mix(head, (196, 34, 56), 0.88 * (behind < 0.0175) * (d < 0.90))
    else:
        brow = paintkit.polyline_distance(d, way, smooth(BROW))[0]
        head = paintkit.mix(head, (74, 50, 40), 0.72 * paintkit.step(0.018, 0.010, brow))
        head = paintkit.mix(head, (112, 58, 44), 0.88 * paintkit.step(0.031, 0.022, behind))

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 0.86) & (t < 0.9)
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 0.62, (y - 0.63) * 1.2) / 0.17, 0, 1) - 0.11 * lateral * ahead * paintkit.step(0.055, 0.006, edge))[..., None]
    head *= (1 - 0.15 * lateral * (edge < 0.0065))[..., None]
    head = paintkit.mix(head, (206, 238, 246) if male else (255, 252, 240), 0.26 * lateral * ~ahead * (edge > 0.0065) * (edge < 0.020))
    # the free edge of the gill cover: a pale membrane, then the crease
    head *= (1 - 0.13 * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (150, 206, 226) if male else (240, 226, 200), 0.50 * (ring > GILL_RING - 0.10) * (k > 2.6) * (k < 6.5))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.40, 1.0, socket))[..., None]
    # Thick pale lips: a roll over the mouth, set off by a line; the cleft; two nostrils.
    roll = lip + np.interp(d, [0.0, 0.08, 0.17, 0.235], [0.050, 0.062, 0.050, 0.010])
    upper_lip = (d < 0.232) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (232, 240, 128) if male else (246, 248, 250), 0.92 * upper_lip)
    head *= (1 + 0.05 * upper_lip * (np.abs(y - lip - 0.030) < 0.008))[..., None]
    head *= (1 - 0.24 * (d < 0.236) * (np.abs(y - roll - 0.004) < 0.0045))[..., None]
    below = (k > 4.0) * paintkit.step(0.52, 0.20, d)     # the colour of the lips runs out over the chin
    head = paintkit.mix(head, (220, 236, 132) if male else (244, 248, 250), 0.85 * below)
    head = paintkit.mix(head, (74, 44, 46), 0.75 * (d > 0.012) * (d < MOUTH_CORNER + 0.018) * (y > lip - np.where(d > MOUTH_CORNER, 0.006, 0.03)) * (y < lip + 0.0075))
    for spot_d, spot_y in ((0.330, 0.872), (0.380, 0.892)):
        head = paintkit.mix(head, (40, 34, 34), 0.60 * (np.hypot(d - spot_d, y - spot_y) < 0.0080))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(236, 242, 136), (224, 236, 126), (204, 230, 160), (206, 230, 196)] if form == "male" else [(248, 250, 250), (238, 242, 244), (244, 248, 248), (248, 250, 250)]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], tones)
    colour *= (1 - 0.10 * (np.abs(k - 1.62) < 0.10) * (d > 0.02))[..., None]  # the lower lip ends in a fold
    return colour * np.where(d < 0.02, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A gold or orange ring round the pupil, a greenish iris with a pale upper rim, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    if form == "male":
        colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(112, 150, 92), (88, 128, 84), (206, 218, 138)])
        inner, rim = (236, 196, 84), (40, 74, 84)
    else:
        colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(206, 196, 96), (168, 168, 74), (222, 214, 118)])
        inner, rim = (236, 104, 48), (84, 62, 48)
    colour = paintkit.mix(colour, inner, 0.95 * (radius < 0.64))
    colour = np.where((radius < 0.46)[..., None], (12, 14, 20), colour)
    colour = np.where((radius > 0.87)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.015), np.abs(b - 0.016)) < 0.0062)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"male": (42, 84, 178), "female": (214, 202, 140)}
DEEP, BRIGHT, WINE = (36, 78, 186), (104, 190, 236), (140, 48, 110)    # the males' fins: ground, dots, and the redder dots
THIN = 0.0046  # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return paintkit.mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def dots(m, length, spacing, radius, shift=0.0, first=0):
    """Rows of round dots on the membranes, each a little further out than on the membrane before. `length` is that of
    the rays there; returns 0..1, some dots paler than others, and which ones are red."""
    number = first + m.cell
    way = m.along * length / spacing + 0.5 * (number % 2) + shift
    row = np.floor(way)
    away = np.hypot((m.across - 0.5) * m.gap, (way - row - 0.5) * spacing)
    chance = paintkit.cell_random(number, row, 17)
    return paintkit.step(radius + 0.004, radius - 0.002, away) * m.inside * (0.45 + 0.55 * chance) * (chance > 0.10), paintkit.cell_random(number, row, 18) < 0.16


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    length = np.interp(number, [0, 2, 7, 14, 20, 25], [0.10, 0.165, 0.205, 0.22, 0.305, 0.18])
    soft = paintkit.step(SPINES - 1.5, SPINES + 1.0, number)
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.35, 0.70, 0.93, 0.95, 1.0], [(44, 62, 170), DEEP, (42, 66, 236), (48, 82, 246), (82, 170, 255), (96, 186, 255)])
        # the skin between the bases of the soft rays is yellow-green like the back
        colour = paintkit.mix(colour, (176, 196, 62), 0.90 * soft * paintkit.step(0.46, 0.30, along) * paintkit.step(25.5, 23.5, number))
        spots, wine = dots(m, length, 0.062, 0.0115, 0.25, first)
        colour = paintkit.mix(colour, np.where(wine[..., None], np.array(WINE, float), np.array(BRIGHT, float)), 0.85 * spots * (along < 0.92))
        ray = np.array((22, 32, 142), float)
    else:
        colour = paintkit.ramp(along, [0.0, 0.40, 0.90, 1.0], [(188, 172, 112), (212, 202, 146), (222, 216, 168), (206, 204, 158)])
        spots, _ = dots(m, length, 0.070, 0.0115, 0.25, first)
        colour = paintkit.mix(colour, (148, 122, 80), 0.55 * spots * (along < 0.92))
        ray = np.array((166, 150, 96), float)
    colour = colour * (1 + 0.06 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.18 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, np.where(number < SPINES, 0.55, 0.42) * (m.ray < THIN) * (along < 0.94))
    notch = np.interp(number, [0, 4, 14, 16], [0.15, 0.12, 0.09, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    length = np.interp(m.cell + m.across, [0, 2, 5, 8, 12], [0.10, 0.195, 0.268, 0.275, 0.18])
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.18, 0.45, 0.91, 0.94, 1.0], [(120, 150, 96), (40, 80, 176), DEEP, (44, 72, 240), (82, 170, 255), (96, 186, 255)])
        spots, wine = dots(m, length, 0.064, 0.0120)
        colour = paintkit.mix(colour, np.where(wine[..., None], np.array(WINE, float), np.array(BRIGHT, float)), 0.85 * spots * (m.along < 0.90))
        ray = np.array((22, 32, 142), float)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.88, 0.92, 1.0], [(240, 238, 214), (228, 226, 184), (224, 224, 176), (170, 206, 226), (184, 214, 232)])
        spots, _ = dots(m, length, 0.074, 0.0115)
        colour = paintkit.mix(colour, (150, 186, 190), 0.55 * spots * (m.along < 0.88))
        ray = np.array((190, 184, 134), float)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.42 * (m.ray < THIN))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.25, 0.80, 0.93, 0.95, 1.0], [CAUDAL_BASE[form], DEEP, (38, 58, 232), (46, 76, 242), (76, 160, 255), (90, 178, 255)])
        spots, wine = dots(m, 0.56, 0.070, 0.0130)
        colour = paintkit.mix(colour, np.where(wine[..., None], np.array(WINE, float), np.array(BRIGHT, float)), 0.85 * spots * (m.along > 0.12) * (m.along < 0.92))
        ray = np.array((22, 32, 142), float)
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.40, 0.85, 1.0], [CAUDAL_BASE[form], (208, 204, 142), (214, 212, 148), (194, 194, 126)])
        spots, _ = dots(m, 0.56, 0.082, 0.0125)
        colour = paintkit.mix(colour, (160, 142, 92), 0.42 * spots * (m.along > 0.15) * (m.along < 0.90))
        ray = np.array((158, 152, 92), float)
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5) - 0.06 * (outer > 0.95))[..., None]
    lines = m.ray < THIN
    return paintkit.mix(colour, ray, 0.42 * lines * (m.along < 0.94)), m.inside & (m.along <= 1)


def paint_pectoral(form, m):
    """Clear: rays with slits between them that let the flank show through."""
    tone = [(255, 172, 40), (255, 190, 48), (255, 204, 66), (252, 214, 96)] if form == "male" else [(250, 206, 144), (246, 218, 158), (242, 224, 176), (240, 230, 194)]
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.45, 1.0], tone)
    colour = rays_of(m, colour, (222, 126, 24) if form == "male" else (212, 174, 108), THIN, 0.5, branch=0.6)
    slit = (m.along > (0.62 if form == "male" else 0.48)) & (m.along < 0.92) & (m.ray > 0.0105)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m):
    if form == "male":
        colour, ray = paintkit.ramp(m.along, [0.0, 0.25, 0.80, 1.0], [(96, 132, 190), DEEP, (46, 80, 244), (84, 172, 255)]), (22, 32, 142)
        spots, _ = dots(m, 0.38, 0.070, 0.0120)
        colour = paintkit.mix(colour, BRIGHT, 0.80 * spots * (m.along > 0.2) * (m.along < 0.9))
    else:
        colour, ray = paintkit.ramp(m.along, [0.0, 0.3, 0.86, 1.0], [(246, 246, 236), (238, 238, 216), (228, 232, 212), (186, 214, 228)]), (200, 198, 160)
    return rays_of(m, colour, ray, THIN, 0.45, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (126, 66, 70)), ("gills", (84, 124, 112)), ("crease", (150, 190, 170)), ("stump", (40, 80, 170))),
         "female": (("mouth", (150, 84, 80)), ("gills", (150, 128, 96)), ("crease", (212, 206, 188)), ("stump", (200, 188, 130)))}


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

    # Hovering over the weed: the pectoral fins row, one a little after the other; the tail only sways.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.6, 50), ("tail", 2.6, 100), ("caudal_fin", 4.2, 150)])
    paddle(idle, 3, 46, 24, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))      # it breathes
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: strong strokes of the pectoral fins, two a second, each lifting the fish a hair, while a gentle
    # wave of the same beat runs through the hind body.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 2.8, 60), ("tail", 4.6, 115), ("caudal_fin", 6.5, 175)], cycles=2)
    paddle(swim, 2, 58, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.018 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.60, 0.78)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 10.5, 55), ("tail", 15.5, 112), ("caudal_fin", 19.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.10, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 9, sign * 6))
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
    flop.track("root", "position", lambda phase: (0, -0.46 + 0.25 * max(0.0, -curl(phase)) + 0.085 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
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
