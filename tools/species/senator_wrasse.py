"""Senator wrasse (Pictilabrus laticlavius): model, two textures and animations.

    python tools/species/senator_wrasse.py            writes the four asset files
    python tools/species/senator_wrasse.py --layout   writes textures that show the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the
end of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Outline, fins and the course of the stripes are measured on
photographs of living fish from the side and on an old engraving of the species, whose depth is between 0.24
and 0.27 of the length. The scales are large, some 25 along the side.

One model carries two textures: females and young fish are reddish brown with rows of pale blue dots; large
males are green and yellow with the two purple stripes, joined by a bar, that gave the species its name.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "senator_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 140       # texels per unit: a texel is a little less than half a millimetre of fish
EYE_DENSITY = 210
LENGTH = 3.2
AXIS = 0.618        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. A long pointed head that runs evenly into the back.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.672, 0.606, 0.045),
    (0.05, 0.712, 0.574, 0.074),
    (0.11, 0.748, 0.533, 0.100),
    (0.18, 0.783, 0.493, 0.121),
    (0.27, 0.823, 0.450, 0.140),
    (0.39, 0.874, 0.400, 0.161),
    (0.53, 0.922, 0.345, 0.181),
    (0.70, 0.962, 0.285, 0.196),
    (0.85, 0.986, 0.243, 0.203),
    (1.00, 1.004, 0.218, 0.205),
    (1.20, 1.015, 0.202, 0.202),
    (1.38, 1.012, 0.200, 0.195),
    (1.55, 0.998, 0.209, 0.185),
    (1.80, 0.962, 0.253, 0.165),
    (2.00, 0.921, 0.305, 0.144),
    (2.20, 0.872, 0.364, 0.119),
    (2.35, 0.836, 0.402, 0.099),
    (2.50, 0.818, 0.419, 0.077),
    (2.64, 0.818, 0.420, 0.054),
    (2.76, 0.822, 0.414, 0.034),
])
MOUTH_CORNER = 0.15
JOINTS = (1.55, 2.32, 2.64)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A compressed oval, fuller below than
# above; seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.36, 0.034), (0.72, 0.140), (0.95, 0.310), (1.00, 0.52), (0.90, 0.735), (0.56, 0.930)]
TAIL_SHAPE = [(0.44, 0.048), (0.78, 0.165), (0.96, 0.325), (1.00, 0.50), (0.92, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.005, 0.012, 0.020, 0.023, 0.021, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the tip of the snout, slanting down."""
    return 0.640 - d * (0.640 - 0.602) / MOUTH_CORNER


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


GILL_SWEEP = [0.60, 0.61, 0.645, 0.700, 0.735, 0.715, 0.615, 0.53]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.050), (0.98, 0.090), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.37, 0.032), (0.72, 0.130), (0.95, 0.275), (1.0, 0.49), (0.90, 0.725), (0.56, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.005)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 0.99
    fan[:, 2] += (0.05, 0.07, 0.09, 0.10, 0.10, 0.09, 0.07, 0.05)
    return [
        snout(0.005, (0.022, 0.669), (0.038, 0.660), 0.651),
        snout(0.06, (0.034, 0.712), (0.062, 0.697), 0.665),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([0.44, 0.44, 0.44, 0.44, 0.43, 0.42, 0.38, 0.34], [(0.38, 0.024), (0.72, 0.065), (0.945, 0.115), (1.0, 0.48), (0.90, 0.73), (0.54, 0.935)]),
        section([0.53, 0.53, 0.55, 0.58, 0.60, 0.57, 0.50, 0.43], [(0.37, 0.030), (0.72, 0.105), (0.95, 0.205), (1.0, 0.48), (0.90, 0.725), (0.55, 0.933)]),
        gill,
        shoulder,
        section([1.06, 1.06, 1.06, 1.08, 1.08, 1.06, 1.04, 1.02], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.95, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 8, 10, 11
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=0.300, y=0.728, radius=0.064)
EYE_RIM = 1.20  # the dome has six sides: this far out they enclose the round eye
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (390, 2), "pectoral": (310, 141), "pelvic": (310, 210), "jaw": (46, 184), "eye": (2, 184),
          "mouth": (90, 184), "gills": (100, 184), "crease": (110, 184), "stump": (120, 184), "dorsal_1": (2, 141), "dorsal_2": (142, 141), "anal": (142, 197)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 0.79, 2.40, 1.46, 2.36
DORSAL_RAYS = 23                # twelve spines and eleven soft rays: about as many as the engraving shows
DORSAL_SPLIT = 10               # this spine ends the front part of the fin and begins the rear part
SPINES = 12


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 2, 4, 7, 11, 13, 16, 19, 21, 22], [0.085, 0.130, 0.155, 0.175, 0.185, 0.200, 0.232, 0.270, 0.272, 0.235, 0.175])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 12, 22], [34, 36, 42, 60])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.055, ANAL_START + 0.11], np.linspace(ANAL_START + 0.180, ANAL_END, 10)])
    lengths = np.interp(np.arange(13), [0, 1, 2, 3, 5, 8, 10, 12], [0.080, 0.130, 0.170, 0.205, 0.235, 0.250, 0.235, 0.165])
    anal = lean(bases, lengths, np.linspace(40, 62, 13), down=True)

    # Tail fin: a broad fan, cut off almost straight, with corners that are hardly rounded.
    spread = np.linspace(-1, 1, 14)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [LENGTH, LENGTH - 0.004, LENGTH - 0.016, LENGTH - 0.034, LENGTH - 0.085])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [0, 0.152, 0.264, 0.328, 0.352])
    caudal = [((2.66, AXIS + 0.190 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a
    # rounded paddle, longest above its middle.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [0.23, 0.33, 0.400, 0.425, 0.410, 0.355])
        angle = np.radians(-2 + 28 * t)
        base = np.array([0.010 * t, 0.055 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.330, 0.050), (0.365, 0.026), (0.320, -0.004), (0.265, -0.030), (0.205, -0.050), (0.150, -0.062)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 10], pad=0.018, embed=0.05),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 4, 8, 11, 12], pad=0.018, embed=0.05),
        "anal": Fin(anal, [0, 3, 6, 9, 12], pad=0.018, embed=0.05),
        "caudal": Fin(caudal, [0, 1, 4, 9, 12, 13], pad=0.018, embed=0.08),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], pad=0.018, embed=0.035),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.018, embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.188, 0.480, z(0.785)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.12, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([0.045, 0.262, z(0.87)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.52, 0.83], [0.75, 0.66, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 0.965, z(1.20))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.03, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.03, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.62, 0))
    body = model.bone("body", "root", (0, 0.62, z(1.13)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.590, z(0.17)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.80, z(0.06)), island="mouth")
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
    for index, mesh, depth, slim in ((FIRST_REAR, rear, 0.11, 0.85), (FIRST_TAIL, tail, 0.07, 0.85), (FIRST_CAUDAL, caudal, 0.045, 0.72)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (slim, 0.92, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        # further back the body is so thin that no gap opens along the belly
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=None if mesh is rear else range(POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # A wall across the end of the stalk: the skin behind it is cut ragged, and without the wall one would look
    # through those holes into the hollow fish.
    end = loft.rings[FIRST_CAUDAL]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("stump", 4), outward=(0, 0, 1), island="stump")

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.014, drop=0.0):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.0, tongue=0.002), jaw_ring(0.06), jaw_ring(MOUTH_CORNER + 0.010, 1.03, drop=0.004)], DENSITY, anchor=1)  # a hair wider and lower than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.59, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # Eyes: a low six-sided dome on the flat of the cheek, looking where that face looks.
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.003) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.016) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"] * 1.40, a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.013)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there, `t` the way over the skin: both 0 on the back, 1 on the belly.

SCALE = (10.8, 10.2)                # texels: about 25 scales along the side, as on the fish
# The male's stripes: upper and lower edge as `h`, along the length. The upper and the middle one run together
# on the hind body, which makes the fork; the lowest follows the anal fin. Between them yellow runs into the tail fin.
STRIPES = [
    [(0.44, 0.215, 0.235), (0.62, 0.205, 0.300), (0.85, 0.195, 0.315), (1.13, 0.190, 0.310), (1.45, 0.205, 0.330), (1.85, 0.235, 0.370), (2.08, 0.240, 0.415), (2.20, 0.240, 0.500), (2.40, 0.235, 0.510), (2.64, 0.225, 0.490), (2.80, 0.215, 0.475)],
    [(0.72, 0.440, 0.500), (0.85, 0.435, 0.510), (1.13, 0.450, 0.530), (1.45, 0.460, 0.560), (1.85, 0.465, 0.565), (2.08, 0.440, 0.555), (2.20, 0.400, 0.520), (2.30, 0.350, 0.500)],
    [(1.44, 1.030, 1.100), (1.56, 0.955, 1.100), (1.72, 0.870, 1.100), (1.90, 0.790, 1.100), (2.15, 0.750, 1.100), (2.40, 0.735, 1.100), (2.64, 0.720, 1.100), (2.80, 0.700, 1.100)],
]
BAR = dict(d=1.565, h=0.650, long=0.110, high=0.200)        # the dark bar that hangs from the middle stripe
PREOPERCLE = [(0.500, 0.760), (0.525, 0.690), (0.525, 0.610), (0.505, 0.530), (0.460, 0.465), (0.400, 0.425), (0.34, 0.415)]  # its edge, down and forward
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.88, 0.94, 1.0, 1.04, 1.03, 0.99, 0.94, 0.96, 1.0])
WINE, INK, RUST = (150, 44, 72), (66, 18, 42), (214, 78, 44)          # the stripes: usual tone, dark clots, their front
BLUE, CYAN = (52, 138, 255), (96, 214, 246)


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


class Scales:
    """Which scale each texel belongs to, and where on it the texel lies. The rows follow the middle of the side."""

    def __init__(self, mask, xs, ys):
        some = mask.any(axis=0)
        first, last = np.argmax(mask, axis=0), mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
        columns = np.arange(mask.shape[1])
        self.top, self.girth = np.interp(columns, columns[some], first[some]), np.interp(columns, columns[some], (last - first)[some])
        rows = (ys + 0.5 - (self.top + 0.42 * self.girth)[xs]) / SCALE[1]
        self.row = np.floor(rows).astype(int)
        along = (xs + 0.5) / SCALE[0] + 0.5 * (self.row % 2)
        self.column = np.floor(along).astype(int)
        self.u, self.v = along - self.column - 0.5, rows - self.row - 0.5
        self.chance = paintkit.cell_random(self.column, self.row, 5)

    @property
    def rim(self):
        return paintkit.step(0.40, 0.60, np.hypot(self.u + 0.15, self.v * 0.95))

    def dot(self, size=1.05):
        """A dot of two by two texels in the middle of each scale."""
        return (np.abs(self.u) * SCALE[0] < size) & (np.abs(self.v) * SCALE[1] < size)


def stripe(number, d, h, wander=0.0):
    """How far a place lies inside a stripe, as a share of the depth: below 0 outside."""
    at, upper, lower = np.array(STRIPES[number]).T
    inside = np.minimum(h - np.interp(d, at, upper), np.interp(d, at, lower) - h) + wander
    return np.where((d < at[0]) | (d > at[-1] + 0.1), -1.0, inside)


def male_trunk(d, y, h, t, scales):
    back = [(74, 142, 26), (98, 184, 26), (120, 222, 34), (124, 230, 44), (118, 226, 56), (134, 226, 104), (190, 232, 170)]
    hind = [(150, 168, 22), (204, 208, 26), (246, 226, 26), (255, 226, 26), (255, 222, 24), (255, 216, 40), (246, 214, 104)]
    stops = [0.0, 0.12, 0.28, 0.48, 0.68, 0.86, 1.0]
    # Green in front, yellow behind; on the back the green reaches further, and it gives way scale by scale.
    yellow = paintkit.step(0.0, 1.0, (d - np.interp(h, [0.0, 0.2, 0.4, 0.75, 1.0], [1.15, 0.98, 0.78, 0.82, 0.90])) / 0.52 + 0.22 * (scales.chance - 0.5))
    colour = paintkit.mix(paintkit.ramp(h, stops, back), paintkit.ramp(h, stops, hind), yellow)
    plain, nearest = np.zeros(d.shape, bool), np.full(d.shape, -1.0)
    wander = 0.016 * (paintkit.noise(d / 0.045, h / 0.12, 41) - 0.5)
    clots = paintkit.noise(d / 0.105, h / 0.16, 43) + 0.20 * (scales.chance - 0.5)
    for number in range(3):
        inside = stripe(number, d, h, wander)
        body = paintkit.step(-0.012, 0.012, inside)
        front = paintkit.step(1.35, 0.75, d)
        tone = paintkit.mix(np.broadcast_to(np.array(WINE, float), colour.shape), RUST, front)
        if number < 2:
            dark = paintkit.step(0.36, 0.56, clots + 0.42 * paintkit.step(1.15, 2.1, d) - 0.20) * paintkit.step(1.0, 1.35, d)
        else:
            tone = paintkit.mix(tone, (206, 70, 84), 0.45 * paintkit.step(0.82, 1.0, h))
            dark = 0.55 * paintkit.step(0.50, 0.70, clots) * paintkit.step(1.8, 2.1, d)
        tone = paintkit.mix(tone, INK, 0.92 * dark)
        # it fades in over the shoulder
        colour = paintkit.mix(colour, tone, body * (0.95 if number != 1 else np.interp(d, [0.72, 1.20], [0.60, 0.95])))
        nearest = np.maximum(nearest, inside)
    # a broken blue thread along their edges
    thread = (np.abs(nearest + 0.010) < 0.0085) & (scales.chance > 0.30) & (d < 2.6) & (h < 0.97)
    colour = paintkit.mix(colour, CYAN, 0.60 * thread * (1 - 0.45 * (h > 0.65)))
    plain |= nearest > -0.01
    # the bar: black at its core, wine red as it runs down to the belly
    long = np.interp(h, [0.45, 0.55, 0.66, 0.80, 0.90], [1.12, 1.05, 0.72, 0.78, 0.60]) * BAR["long"]
    bar = np.maximum(np.abs(d - BAR["d"] - 0.02 * np.sin(h * 14)) / long, np.abs(h - BAR["h"]) / BAR["high"]) + 0.35 * (paintkit.noise(d / 0.05, h / 0.08, 31) - 0.5)
    colour = paintkit.mix(colour, WINE, 0.95 * paintkit.step(1.12, 0.96, bar) * (h > 0.45))
    colour = paintkit.mix(colour, INK, 0.94 * paintkit.step(0.96, 0.80, bar) * paintkit.step(0.80, 0.70, h) * (h > 0.45))
    plain |= bar < 1.05
    # the light patch at the root of the pectoral fin
    colour = paintkit.mix(colour, (255, 214, 170), 0.80 * paintkit.step(1.1, 0.75, np.hypot((d - 0.765) / 0.050, (y - 0.485) / 0.080)))
    return colour, plain


def female_trunk(d, y, h, t, scales):
    colour = paintkit.ramp(h, [0.0, 0.12, 0.28, 0.46, 0.64, 0.78, 0.90, 1.0],
                           [(124, 66, 40), (152, 80, 46), (204, 98, 58), (234, 116, 70), (240, 132, 84), (238, 164, 116), (255, 216, 168), (255, 234, 194)])
    # vague blotches: saddles on the back that reach down as bands, darkest where the male has his bar
    bands = 0.5 + 0.5 * np.cos(2 * np.pi * (d - 1.56) / 0.375 + 1.3 * (paintkit.noise(d / 0.3, h / 0.4, 51) - 0.5))
    cloud = paintkit.noise(d / 0.13, h / 0.20, 52) + 0.16 * (scales.chance - 0.5)
    strength = np.interp(h, [0.0, 0.25, 0.55, 0.80, 0.92], [0.60, 0.55, 0.42, 0.24, 0.0]) * paintkit.step(0.75, 1.0, d)
    colour = paintkit.mix(colour, (98, 44, 36), strength * paintkit.step(0.80, 1.25, 0.55 * bands + 1.15 * cloud))
    bar = np.hypot((d - 1.565 - 0.05 * (h - 0.5)) / 0.080, (h - 0.54) / 0.20) + 0.6 * (paintkit.noise(d / 0.06, h / 0.09, 31) - 0.5) + 0.3 * (scales.chance - 0.5)
    colour = paintkit.mix(colour, (78, 34, 34), 0.62 * paintkit.step(1.1, 0.7, bar))
    # olive over the shoulder, as on the head
    colour = paintkit.mix(colour, (190, 142, 62), 0.38 * paintkit.step(1.15, 0.70, d) * (h < 0.8))
    colour = paintkit.mix(colour, CAUDAL_BASE["female"], 0.80 * paintkit.step(2.45, 2.74, d))
    # a pale blue dot on each scale, in rows along the side
    dots = scales.dot() * (h > 0.10) * (h < 0.95) * (scales.chance > 0.26)
    colour = paintkit.mix(colour, (190, 232, 240), dots * (0.36 + 0.42 * scales.chance))
    colour = paintkit.mix(colour, (255, 150, 108), 0.75 * paintkit.step(1.1, 0.75, np.hypot((d - 0.765) / 0.050, (y - 0.485) / 0.080)))
    return colour, np.zeros(d.shape, bool)


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    scales = Scales(mask, xs, ys)
    colour, plain = (male_trunk if form == "male" else female_trunk)(d, y, h, t, scales)
    # a scale's rim is a deeper tone of the same hue, not a greyer one
    deep = np.where(plain, 0.05, 0.13) * paintkit.step(0.98, 0.78, t)
    colour = colour * (1.02 - deep[..., None] * scales.rim[..., None] * np.array([1.0, 0.8, 1.2]))
    colour *= (1 + 0.06 * (scales.chance - 0.5) * ~plain * paintkit.step(0.95, 0.75, t))[..., None]
    colour *= (1 + 0.05 * (paintkit.noise(d * 6, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END + 0.04) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 0.04))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = paintkit.step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    base = tail_ground(1 - (y - AXIS + 0.198) / 0.396, 0.05) if form == "male" else CAUDAL_BASE[form]
    colour = paintkit.mix(colour, base, 0.95 * paintkit.step(0.0, 0.7, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.12 * paintkit.step(0.0, 0.3, into)) * (1 - 0.20 * into * paintkit.step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.25 + 0.6 * paintkit.cell_random(np.floor(y * 42), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.20 * paintkit.step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys), colour)


def smooth(line):
    """Rounds the corners of a line by cutting them off, twice."""
    line = np.asarray(line, float)
    for _ in range(2):
        a, b = line[:-1], line[1:]
        line = np.concatenate([line[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2), line[-1:]])
    return line


# Lines on the head. The spots on the nape are red: length `d`, `h`, radius.
NAPE_SPOTS = [(0.20, 0.09, 0.011), (0.27, 0.06, 0.013), (0.345, 0.075, 0.014), (0.425, 0.05, 0.014), (0.44, 0.125, 0.013), (0.505, 0.085, 0.015), (0.555, 0.14, 0.014), (0.60, 0.07, 0.014)]
BEHIND_EYE = [[(0.385, 0.750), (0.47, 0.752), (0.56, 0.758), (0.66, 0.772)], [(0.385, 0.712), (0.47, 0.706), (0.56, 0.704), (0.68, 0.708)]]
FAN = [(-168, 1.35, 2.35), (-146, 1.35, 2.30), (-122, 1.35, 2.20), (-98, 1.35, 2.10), (-74, 1.35, 2.15), (-50, 1.35, 2.20), (-26, 1.38, 2.10)]     # dashes round the lower eye: angle, from and to, in eye radii


def paint_head(form, y, d, k, ring, t, h, xs, ys):
    fleck = paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    male = form == "male"
    stops = [0.0, 0.14, 0.32, 0.50, 0.66, 0.85, 1.0]
    if male:
        head = paintkit.ramp(h, stops, [(92, 130, 32), (90, 172, 30), (92, 216, 40), (84, 222, 58), (86, 222, 76), (112, 226, 116), (170, 232, 170)])
        head = paintkit.mix(head, (70, 190, 60), 0.35 * paintkit.step(0.30, 0.08, d))
        red, red_strength, line, line_strength = (206, 74, 44), 0.46, (70, 214, 214), 0.50
    else:
        head = paintkit.ramp(h, stops, [(122, 78, 38), (156, 100, 44), (212, 132, 58), (240, 148, 72), (240, 168, 98), (238, 210, 164), (238, 232, 210)])
        head = paintkit.mix(head, (186, 168, 80), 0.45 * paintkit.step(0.30, 0.08, d) * (h < 0.7))
        red, red_strength, line, line_strength = (142, 48, 36), 0.55, (176, 232, 244), 0.80
    head *= (1 + 0.03 * fleck)[..., None]
    head *= np.interp(t, *FORM)[..., None]
    for spot_d, spot_h, radius in NAPE_SPOTS:
        head = paintkit.mix(head, red, red_strength * paintkit.step(radius + 0.004, radius - 0.003, np.hypot(d - spot_d, (h - spot_h) * 0.55)))
    # the beginnings of the upper stripe: two reddish lines behind the eye, with blue between them
    for way in BEHIND_EYE:
        head = paintkit.mix(head, red, (0.72 if male else 0.50) * (paintkit.polyline_distance(d, y, smooth(way))[0] < 0.0125))
    middle = paintkit.polyline_distance(d, y, smooth([(0.40, 0.730), (0.50, 0.728), (0.63, 0.738)]))[0]
    head = paintkit.mix(head, line, line_strength * (middle < 0.0048) * (np.floor(d / 0.045) % 3 != 0))
    # blue dashes round the lower half of the eye
    for angle, inner, outer in FAN:
        way = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * EYE["radius"]
        spoke = paintkit.segment_distance(d, y, (EYE["d"] + inner * way[0], EYE["y"] + inner * way[1]), (EYE["d"] + outer * way[0], EYE["y"] + outer * way[1]))[0]
        head = paintkit.mix(head, line, line_strength * (spoke < 0.0046) * (y > lip + 0.03))

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 0.765) & (t < 0.9)
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 0.40, (y - 0.56) * 1.2) / 0.13, 0, 1) - 0.12 * lateral * ahead * paintkit.step(0.045, 0.005, edge))[..., None]
    head *= (1 - 0.16 * lateral * (edge < 0.0055))[..., None]
    head = paintkit.mix(head, (170, 246, 130) if male else (255, 206, 140), 0.26 * lateral * ~ahead * (edge > 0.0055) * (edge < 0.017))
    if not male:    # a few pale dots over cheek and gill cover
        cell = np.floor(d / 0.062), np.floor(y / 0.058)
        speck = (np.abs(d / 0.062 - cell[0] - 0.5) * 0.062 < 0.0072) & (np.abs(y / 0.058 - cell[1] - 0.5) * 0.058 < 0.0072)
        head = paintkit.mix(head, line, 0.60 * speck * (paintkit.cell_random(*cell, 9) > 0.45) * (d > 0.36) * (y < 0.68) * (t < 0.93))
    # the free edge of the gill cover: a pale membrane, then the crease
    head *= (1 - 0.13 * paintkit.step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = paintkit.mix(head, (150, 230, 130) if male else (250, 196, 140), 0.50 * (ring > GILL_RING - 0.09) * (k > 2.6) * (k < 6.5))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.24 * paintkit.step(1.36, 1.0, socket))[..., None]
    # Thick lips: a pale roll over the mouth, set off by a line; the cleft; two nostrils.
    roll = lip + np.interp(d, [0.0, 0.06, 0.12, 0.165], [0.030, 0.036, 0.030, 0.006])
    upper_lip = (d < 0.165) & (y > lip) & (y < roll)
    head = paintkit.mix(head, (150, 228, 110) if male else (238, 208, 142), 0.85 * upper_lip)
    head *= (1 - 0.26 * (d < 0.170) * (np.abs(y - roll - 0.0035) < 0.0040))[..., None]
    below = (k > 4.0) * paintkit.step(0.36, 0.14, d)     # the colour of the lips runs out over the chin
    head = paintkit.mix(head, (140, 226, 120) if male else (240, 216, 164), 0.80 * below)
    head = paintkit.mix(head, (60, 40, 36), 0.72 * (d > 0.010) * (d < MOUTH_CORNER + 0.012) * (y > lip - np.where(d > MOUTH_CORNER, 0.005, 0.03)) * (y < lip + 0.0062))
    for spot_d, spot_y in ((0.190, 0.752), (0.222, 0.768)):
        head = paintkit.mix(head, (40, 34, 30), 0.60 * (np.hypot(d - spot_d, y - spot_y) < 0.0066))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(156, 230, 116), (126, 220, 96), (132, 224, 120), (166, 232, 164)] if form == "male" else [(242, 214, 152), (236, 200, 142), (240, 218, 172), (238, 230, 206)]
    colour = paintkit.ramp(k, [1.0, 2.0, 3.0, 4.0], tones)
    colour *= (1 - 0.12 * (np.abs(k - 1.62) < 0.10) * (d > 0.02))[..., None]  # the lower lip ends in a fold
    return colour * np.where(d < 0.015, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A yellow ring round the pupil, an orange iris, a blue rim, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    male = form == "male"
    colour = np.broadcast_to(np.array((238, 132, 44) if male else (226, 112, 44), float), (*radius.shape, 3)).copy()
    colour = np.where((radius > 0.68)[..., None], (70, 206, 240) if male else (214, 184, 92), colour)
    colour = np.where((radius < 0.56)[..., None], (255, 222, 72), colour)
    colour = np.where((radius < 0.43)[..., None], (16, 14, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (38, 104, 122) if male else (110, 74, 46), colour)
    colour = np.where((np.maximum(np.abs(a + 0.012), np.abs(b - 0.013)) < 0.0052)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.03


CAUDAL_BASE = {"female": (198, 128, 78)}
FIN_WINE, FIN_DEEP = (176, 62, 92), (112, 44, 104)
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


def tail_ground(h, along):
    """The male's tail fin near its root: the stripes of the stalk run out into it, two yellow wedges between them."""
    h, along = np.broadcast_arrays(np.asarray(h, float), np.asarray(along, float))
    colour = paintkit.ramp(along, [0.0, 0.45, 0.85, 1.0], [WINE, FIN_WINE, (142, 52, 100), FIN_DEEP])
    colour = paintkit.mix(colour, INK, 0.75 * paintkit.step(0.30, 0.05, along) * ((h > 0.24) & (h < 0.46) | (h > 0.76) & (h < 0.92)))
    upper = np.minimum(h + 0.03 - 0.10 * along, 0.225 - 0.02 * along - h) - 0.11 * (along / 0.74) ** 2
    lower = np.minimum(h - 0.490 + 0.03 * along, 0.715 - 0.10 * along - h) - 0.11 * (along / 0.70) ** 2
    return paintkit.mix(colour, (246, 214, 30), 0.95 * paintkit.step(-0.015, 0.012, np.maximum(upper, lower)))


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    length = np.interp(number, [0, 2, 7, 11, 17, 22], [0.09, 0.155, 0.185, 0.20, 0.27, 0.17])
    soft = paintkit.step(SPINES - 1.5, SPINES + 1.0, number)
    edge = 1 - 0.020 / length
    if form == "male":
        colour = paintkit.ramp(along, [0.0, 0.25, 0.60, 1.0], [(186, 74, 60), (184, 66, 76), FIN_WINE, (132, 50, 104)])
        colour = paintkit.mix(colour, (218, 88, 56), 0.55 * paintkit.step(3.5, 0.0, number))
        spots, _ = dots(m, length, 0.052, 0.0088, 0.25, first)
        colour = paintkit.mix(colour, BLUE, 0.62 * spots * soft * (along > 0.35))
        ray, rim, rim_strength = np.array((112, 34, 58), float), (44, 168, 226), 0.95
    else:
        colour = paintkit.ramp(along, [0.0, 0.40, 0.90, 1.0], [(168, 84, 54), (190, 92, 62), (182, 84, 66), (166, 74, 70)])
        spots, _ = dots(m, length, 0.052, 0.0088, 0.25, first)
        colour = paintkit.mix(colour, (170, 206, 240), 0.60 * spots * (0.35 + 0.65 * soft))
        # the black spot at the end of the fin
        near = np.hypot((number - 20.4) / 1.25, (along - 0.30) / 0.17)
        colour = paintkit.mix(colour, (36, 22, 34), 0.92 * paintkit.step(1.1, 0.85, near))
        ray, rim, rim_strength = np.array((126, 54, 42), float), (214, 126, 104), 0.45
    colour = colour * (1 + 0.06 * (paintkit.noise(number * 1.6, along * 5, 7) - 0.5) - 0.16 * paintkit.step(0.14, 0.0, along))[..., None]
    colour = paintkit.mix(colour, ray, np.where(number < SPINES, 0.55, 0.42) * (m.ray < THIN) * (along < edge))
    colour = paintkit.mix(colour, rim, rim_strength * (along > edge))
    notch = np.interp(number, [0, 4, 11, 13], [0.13, 0.10, 0.07, 0.02])  # the membrane dips between the tips of the spines
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m):
    length = np.interp(m.cell + m.across, [0, 2, 5, 8, 12], [0.08, 0.17, 0.235, 0.25, 0.165])
    edge = 1 - 0.025 / length
    if form == "male":
        colour = paintkit.ramp(m.along, [0.0, 0.10, 0.16, 0.40, 0.55, 1.0], [WINE, (190, 90, 80), (196, 194, 60), (172, 150, 70), (160, 66, 104), (126, 54, 122)])
        spots, _ = dots(m, length, 0.048, 0.0090)
        colour = paintkit.mix(colour, BLUE, 0.80 * spots * (m.along > 0.40) * (m.along < edge))
        ray, rim, strength = np.array((104, 40, 84), float), (46, 170, 255), 1.0
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.30, 0.65, 1.0], [(226, 178, 132), (200, 122, 84), (172, 82, 84), (136, 66, 102)])
        spots, _ = dots(m, length, 0.046, 0.0092)
        colour = paintkit.mix(colour, (184, 218, 248), 0.80 * spots * (m.along < edge))
        ray, rim, strength = np.array((142, 72, 62), float), (128, 132, 220), 0.70
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.12 * paintkit.step(0.12, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, ray, 0.42 * (m.ray < THIN) * (m.along < edge))
    colour = paintkit.mix(colour, rim, strength * (m.along > edge))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    spots, _ = dots(m, 0.54, 0.056, 0.0100)
    if form == "male":
        colour = tail_ground(1 - m.position, m.along)
        streak = (np.abs(m.across - 0.5) * m.gap < 0.0060) & (m.along > 0.26 + 0.10 * paintkit.cell_random(m.cell, 0, 3)) & (m.along < 0.52 + 0.12 * paintkit.cell_random(m.cell, 1, 3))
        colour = paintkit.mix(colour, BLUE, 0.85 * spots * (m.along > 0.62) * (m.along < 0.94))
        ray, rim, rim_strength = np.array((108, 36, 66), float), (40, 128, 214), 0.90
    else:
        colour = paintkit.ramp(m.along, [0.0, 0.35, 0.80, 1.0], [CAUDAL_BASE[form], (184, 126, 72), (172, 96, 66), (146, 68, 66)])
        streak = np.zeros(m.along.shape, bool)
        colour = paintkit.mix(colour, (170, 206, 240), 0.62 * spots * (m.along > 0.25) * (m.along < 0.94))
        ray, rim, rim_strength = np.array((130, 72, 46), float), (128, 60, 70), 0.60
    colour = colour * (1 + 0.06 * (paintkit.noise(m.position * 30, m.along * 6, 12) - 0.5) - 0.06 * (outer > 0.95))[..., None]
    colour = paintkit.mix(colour, ray, 0.38 * (m.ray < THIN) * (m.along < 0.95))
    colour = paintkit.mix(colour, (84, 150, 255), 0.72 * streak)
    colour = paintkit.mix(colour, rim, rim_strength * ((m.along > 0.955) | (outer > 0.965) & (m.along > 0.30)))
    return colour, m.inside & (m.along <= 1)


def paint_pectoral(form, m):
    """Clear: rays with slits between them that let the flank show through."""
    male = form == "male"
    colour = paintkit.ramp(m.along, [0.0, 0.10, 0.28, 0.60, 1.0], [(255, 206, 160), (236, 176, 116), (66, 132, 104), (150, 176, 62), (196, 206, 80)] if male
                           else [(255, 150, 104), (250, 148, 96), (236, 158, 92), (236, 176, 108), (232, 188, 128)])
    colour = rays_of(m, colour, (44, 92, 78) if male else (176, 92, 50), THIN, 0.55 if male else 0.40, branch=0.7)
    slit = (m.along > 0.64) & (m.along < 0.93) & (m.ray > 0.0095)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit | (m.inside & (m.ray < THIN) & (m.along <= 1))


def paint_pelvic(form, m):
    colour = paintkit.ramp(m.along, [0.0, 0.3, 0.80, 1.0], [(206, 224, 190), (232, 236, 232), (236, 240, 244), (150, 206, 240)] if form == "male"
                           else [(236, 214, 188), (240, 234, 224), (240, 240, 238), (200, 222, 236)])
    return rays_of(m, colour, (176, 186, 184), THIN, 0.45, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (150, 84, 80)), ("gills", (66, 128, 44)), ("crease", (120, 188, 96)), ("stump", (150, 60, 70))),
         "female": (("mouth", (156, 84, 76)), ("gills", (140, 78, 46)), ("crease", (212, 170, 126)), ("stump", (176, 106, 66)))}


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
    idle.track("root", "position", lambda phase: (0, 0.024 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: strong strokes of the pectoral fins, two a second, each lifting the fish a hair, while a gentle
    # wave of the same beat runs through the hind body.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 2.8, 60), ("tail", 4.6, 115), ("caudal_fin", 6.5, 175)], cycles=2)
    paddle(swim, 2, 58, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.015 * animkit.sine(phase, 2, 60), 0))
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
    flop.track("root", "position", lambda phase: (0, -0.40 + 0.20 * max(0.0, -curl(phase)) + 0.07 * max(0.0, curl(phase)), 0))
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
