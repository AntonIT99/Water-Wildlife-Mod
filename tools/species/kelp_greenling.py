"""Kelp greenling (Hexagrammos decagrammus): model, two textures and animations.

    python tools/species/kelp_greenling.py            writes the four asset files
    python tools/species/kelp_greenling.py --layout   writes textures that show the layout instead

An adult of 36 cm total length at real size: 16 units to the block, so 5.76 units from the snout to the
end of the tail fin. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is measured from two photographs taken from the side,
a large female with raised fins and a smaller, darker fish: head 24 % of the total length, greatest depth
22.5 %, tail stalk 7.5 %, dorsal fin from 21 to 77 % with its notch at 49 %, anal fin from 48 to 76 %.

One model carries two textures, because the sexes look like two species: females are grey to tan with rows of
orange-brown spots and yellow fins, males dark brown with sky-blue blotches in black-dotted rims on the
head and the front of the body.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "kelp_greenling"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 116
LENGTH = 5.76
AXIS = 0.875        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.835, 0.608, 0.112),
    (0.15, 0.960, 0.505, 0.202),
    (0.32, 1.054, 0.430, 0.254),
    (0.50, 1.126, 0.376, 0.288),
    (0.70, 1.196, 0.322, 0.320),
    (0.95, 1.288, 0.266, 0.354),
    (1.28, 1.390, 0.225, 0.383),
    (1.75, 1.478, 0.200, 0.400),
    (2.25, 1.500, 0.200, 0.388),
    (2.80, 1.465, 0.215, 0.348),
    (3.35, 1.390, 0.300, 0.288),
    (3.95, 1.262, 0.455, 0.210),
    (4.45, 1.135, 0.612, 0.145),
    (4.70, 1.095, 0.655, 0.115),
    (4.90, 1.100, 0.650, 0.090),
    (5.10, 1.130, 0.620, 0.050),
])
MOUTH_CORNER = 0.32
JOINTS = (2.80, 4.45, 4.90)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way; the back is broad, for a greenling is no flat fish.
BODY_SHAPE = [(0.42, 0.036), (0.77, 0.150), (0.96, 0.320), (1.00, 0.51), (0.91, 0.735), (0.58, 0.930)]
TAIL_SHAPE = [(0.44, 0.048), (0.78, 0.165), (0.96, 0.325), (1.00, 0.50), (0.92, 0.69), (0.60, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.008, 0.022, 0.036, 0.042, 0.038, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the tip of the snout, slanting down a little."""
    return 0.715 - np.minimum(d, MOUTH_CORNER) * (0.715 - 0.632) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, crease):
    """Half ring of the upper jaw: roof, shoulder, the crease above the rolled lip, the lip, and then the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (*crease, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])


GILL_SWEEP = [1.18, 1.20, 1.26, 1.36, 1.40, 1.31, 1.12, 0.96]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.36, 0.030), (0.70, 0.11), (0.93, 0.32), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.42, 0.036), (0.76, 0.14), (0.955, 0.290), (1.0, 0.50), (0.91, 0.730), (0.57, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.02
    fan[:, 2] += (0.10, 0.15, 0.20, 0.22, 0.22, 0.20, 0.15, 0.10)
    return [
        snout(0.010, (0.048, 0.830), (0.084, 0.808), (0.090, 0.780)),
        snout(0.15, (0.082, 0.945), (0.146, 0.900), (0.176, 0.782)),
        corner,
        # the eye sits on the flat between this ring and the next, close under the edge of the skull
        section(0.40, [(0.36, 0.020), (0.68, 0.075), (0.84, 0.165), (1.0, 0.54), (0.88, 0.76), (0.50, 0.935)]),
        section([0.69, 0.69, 0.69, 0.69, 0.70, 0.70, 0.66, 0.60], [(0.38, 0.022), (0.70, 0.080), (0.86, 0.170), (1.0, 0.52), (0.91, 0.74), (0.54, 0.935)]),
        section([0.93, 0.93, 0.94, 0.97, 0.99, 0.95, 0.85, 0.75], [(0.41, 0.032), (0.75, 0.120), (0.95, 0.245), (1.0, 0.50), (0.92, 0.73), (0.56, 0.933)]),
        gill,
        shoulder,
        section([1.74, 1.74, 1.76, 1.80, 1.81, 1.77, 1.70, 1.64], BODY_SHAPE),
        section(2.25, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.35, BODY_SHAPE),
        section(3.95, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.70, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 10, 13, 15
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=0.545, y=0.945, radius=0.106)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (428, 2), "pectoral": (416, 122), "dorsal_1": (2, 139), "dorsal_2": (150, 139), "anal": (2, 204),
          "pelvic": (168, 218), "jaw": (320, 180), "eye": (318, 142), "mouth": (354, 142), "gills": (364, 142), "crease": (374, 142), "stump": (384, 142),
          "snout": (386, 154), "chin": (400, 154), "cirrus": (354, 154), "nape_cirrus": (374, 154)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 1.22, 4.40, 2.80, 4.36
SPINES, SOFT_RAYS, ANAL_RAYS, PECTORAL_RAYS = 21, 24, 23, 18


def dorsal_rays():
    """One fin: slender spines, sinking to a deep notch, then the taller, rounded soft part."""
    share = np.linspace(0, 1, SPINES)
    bases = np.linspace(DORSAL_START, JOINTS[0], SPINES)
    lengths = np.interp(share, [0.0, 0.05, 0.12, 0.22, 0.36, 0.55, 0.75, 0.90, 1.0], [0.34, 0.46, 0.545, 0.590, 0.575, 0.490, 0.355, 0.230, 0.165])
    angles = np.radians(np.interp(share, [0, 0.3, 1], [14, 26, 44]))
    front = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(3.10, 1.86), (3.30, 1.955), (3.56, 1.985), (3.86, 1.930), (4.18, 1.780), (4.46, 1.575), (4.63, 1.400), (4.64, 1.300)], SOFT_RAYS)
    return front, [front[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.88, DORSAL_END, SOFT_RAYS), tips))]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    spiny, soft = dorsal_rays()
    tips = along_contour([(2.98, 0.085), (3.22, 0.030), (3.60, 0.055), (4.00, 0.170), (4.36, 0.330), (4.60, 0.480), (4.62, 0.560)], ANAL_RAYS)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(ANAL_START, ANAL_END, ANAL_RAYS), tips)]

    # Tail fin: cut off straight, its corners hardly rounded.
    half = along_contour([(LENGTH - 0.030, 0.0), (LENGTH - 0.022, 0.25), (LENGTH, 0.50), (LENGTH - 0.012, 0.60), (LENGTH - 0.070, 0.665), (LENGTH - 0.170, 0.660)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.98, AXIS + 0.225 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad
    # fan, longest a little above its middle, its lower rays thick and free at the tips.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [30, -52]))
    reach = np.interp(share, [0.0, 0.10, 0.25, 0.42, 0.60, 0.80, 1.0], [0.80, 0.94, 1.02, 1.03, 0.95, 0.77, 0.52])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.165, -0.165, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(0.60, 0.140), (0.665, 0.085), (0.650, 0.000), (0.565, -0.085), (0.440, -0.140), (0.320, -0.160)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.055, -0.055, 6), tips)]
    return {
        "dorsal_1": Fin(spiny, [0, 2, 5, 10, 15, 20], pad=0.028, embed=0.09),
        "dorsal_2": Fin(soft, [0, 1, 4, 9, 15, 20, 24], pad=0.028, embed=0.09),
        "anal": Fin(anal, [0, 3, 8, 14, 19, 22], pad=0.022, embed=0.09),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], pad=0.028, embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 14, 17], pad=0.028, embed=0.06),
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
PECTORAL_ORIGIN = np.array([0.350, 0.520, z(1.435)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.56, -0.06, 0.82], [-0.55, 0.83, 0.0])
PELVIC_ORIGIN = np.array([0.120, 0.235, z(1.66)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.24, -0.20, 0.93], [0.80, 0.55, 0.0])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 1.380, z(2.0))
DORSAL_2_PIVOT = (0, 1.220, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.04, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away
# The flaps of skin: a bushy one over each eye, a tiny one on each side of the nape. Foot in front and behind, width, height.
CIRRI = {"cirrus": ((0.140, 1.080, 0.505), (0.215, 1.100, 0.595), 0.12, 0.135), "nape_cirrus": ((0.075, 1.278, 0.960), (0.115, 1.284, 1.005), 0.06, 0.060)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.85, 0))
    body = model.bone("body", "root", (0, 0.85, z(2.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.62, z(0.40)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 0.95, z(0.16)), island="mouth")
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name, 4), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout, with texels of its own: on the unrolled skin its lower corners fall into one line.
    tip = loft.rings[0]
    snout_corner = np.array(LAYOUT["snout"], float) + 1
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [snout_corner + DENSITY * np.array([tip[j, 0], tip[0, 1] - tip[j, 1]]) for j in corners], outward=(0, 0, -1),
                     island="snout", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.21), (FIRST_TAIL, tail, 0.12), (FIRST_CAUDAL, caudal, 0.08)):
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
    def jaw_ring(d, scale=1.0, tongue=0.026):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below]
    chin = Loft([jaw_ring(0.0, tongue=0.002), jaw_ring(0.15), jaw_ring(MOUTH_CORNER + 0.010, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.60, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    front, front_corner = chin.rings[0], np.array(LAYOUT["chin"], float) + 1    # with texels of its own, as the snout
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([front[j] * (side, 1, 1) for j in corners], [front_corner + DENSITY * np.array([front[j, 0], front[1, 1] - front[j, 1]]) for j in corners], outward=(0, 0, -1),
                island="chin", attrs=[(*front[j], max(j, 1), 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.022) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.034) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The flaps of skin, turned a little so that they show from the side and from the front.
    for name, (first, last, wide, high) in CIRRI.items():
        first, last = (np.array([p[0], p[1], z(p[2])]) for p in (first, last))
        lifted = np.array([0.35, 1.0, 0.25]) * high
        flap_corner = np.array(LAYOUT[name], float) + 1
        corners = [(first, 0, 0), (last, wide, 0), (last + lifted, wide, high), (first + lifted, 0, high)]
        for side in (1, -1):
            body.add([p * (side, 1, 1) for p, _, _ in corners], [flap_corner + DENSITY * np.array([a, high - b]) for _, a, b in corners],
                     outward=(side, 0.2, -0.5), island=name, attrs=[(a / wide, b / high) for _, a, b in corners], mirrored=side < 0)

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
                  mouth=2, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.020)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "stump"), without=("jaw",), tolerance=0.0105)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `t` runs round the girth: 0 on the back, 1 on the belly.

PREOPERCLE = [(0.93, 1.00), (0.985, 0.89), (0.995, 0.77), (0.960, 0.64), (0.880, 0.52), (0.770, 0.445), (0.66, 0.425)]  # its edge, down and forward
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.88, 0.94, 1.0, 1.04, 1.03, 1.00, 0.95, 0.97, 1.0])
SCALE = (5.0, 4.6)                              # texels
SKY, SKY_PALE = (122, 212, 255), (186, 240, 255)  # the males' blotches: body and heart
RIM_BLACK, RIM_RUST = (28, 18, 18), (96, 44, 26)
DARK = (34, 24, 22)
# The male's blotches on the side, as crooked strokes in (d, y) with a half width.
MARKS = [
    ([(0.19, 0.905), (0.28, 0.930), (0.36, 0.890)], 0.021), ([(0.415, 0.790), (0.465, 0.765)], 0.019), ([(0.185, 0.722), (0.240, 0.706)], 0.026),
    ([(0.655, 0.790), (0.735, 0.720), (0.835, 0.690)], 0.030), ([(0.565, 0.610), (0.595, 0.560)], 0.027), ([(0.430, 0.520), (0.530, 0.488)], 0.020),
    ([(0.740, 0.500), (0.810, 0.470)], 0.022), ([(0.905, 0.560), (0.985, 0.520)], 0.023), ([(1.075, 0.660), (1.120, 0.610)], 0.026),
    ([(1.165, 0.800), (1.235, 0.760)], 0.030), ([(1.000, 0.850), (1.030, 0.810)], 0.020), ([(0.755, 0.960), (0.810, 0.995)], 0.020),
    ([(0.880, 1.130), (0.965, 1.085), (0.985, 1.000)], 0.027), ([(1.140, 1.040), (1.165, 0.980)], 0.021), ([(1.240, 0.480), (1.170, 0.430)], 0.024),
    ([(1.440, 0.985), (1.490, 1.050), (1.570, 1.070)], 0.026), ([(1.160, 1.230), (1.210, 1.190)], 0.024), ([(1.420, 1.250), (1.500, 1.215)], 0.024),
    ([(1.690, 1.160), (1.735, 1.135)], 0.020), ([(1.720, 0.830), (1.770, 0.850)], 0.022), ([(1.960, 1.030), (2.030, 1.050)], 0.022),
    ([(1.950, 0.660), (1.990, 0.640)], 0.018), ([(2.020, 1.270), (2.080, 1.250)], 0.019), ([(2.330, 0.860), (2.370, 0.880)], 0.017), ([(2.480, 1.130), (2.530, 1.115)], 0.017),
]
# Those on the crown, nape and back, in (d, distance from the middle of the back over the skin).
CROWN = [([(0.300, 0.020), (0.340, 0.050)], 0.018), ([(0.560, 0.045), (0.660, 0.090), (0.700, 0.150)], 0.026), ([(0.780, 0.020), (0.830, 0.080), (0.800, 0.140)], 0.030),
         ([(0.930, 0.060), (1.010, 0.100)], 0.027), ([(1.090, 0.020), (1.140, 0.050)], 0.022), ([(1.330, 0.150), (1.400, 0.120)], 0.024), ([(1.700, 0.110), (1.760, 0.130)], 0.019)]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def spots(a, b, size, seed, jitter=0.62):
    """Spots at irregular but even distances: how far a place lies from the middle of the nearest one, and two random numbers of that spot."""
    px, py = a / size, b / size
    ix, iy = np.floor(px), np.floor(py)
    away, luck, tone = np.full(px.shape, 9.0), np.zeros(px.shape), np.zeros(px.shape)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            mx = cx + 0.5 + jitter * (paintkit.cell_random(cx, cy, seed) - 0.5) + 0.25 * (cy % 2) - 0.125
            my = cy + 0.5 + jitter * (paintkit.cell_random(cx, cy, seed + 1) - 0.5)
            far = np.hypot(px - mx, py - my)
            nearer = far < away
            luck = np.where(nearer, paintkit.cell_random(cx, cy, seed + 2), luck)
            tone = np.where(nearer, paintkit.cell_random(cx, cy, seed + 3), tone)
            away = np.where(nearer, far, away)
    return away * size, luck, tone


def scales(xs, ys):
    """Rim of each of the small scales."""
    rows = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / SCALE[1] + 0.5
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    return step(0.42, 0.80, np.hypot(along - np.floor(along) - 0.25, (rows - row - 0.5) * 0.95))


def lateral_lines(d, t):
    """Greenlings have five lateral lines on each side. The one on the flank is the plainest."""
    result = np.zeros(d.shape)
    for at, first, last, strength in (([0.075, 0.075, 0.10], 1.3, 4.3, 0.5), ([0.17, 0.17, 0.22], 1.2, 4.6, 0.5), ([0.29, 0.30, 0.46], 1.35, 4.85, 1.0), ([0.83, 0.84, 0.86], 1.7, 4.5, 0.4)):
        result = np.maximum(result, strength * (np.abs(t - np.interp(d, [1.3, 2.8, 4.8], at)) < 0.0060) * (d > first) * (d < last))
    return result


def female_trunk(d, y, t, arc):
    """Grey to tan, covered with orange-brown spots, which grow dark towards the tail and golden low on the flank."""
    colour = ramp(t, [0.0, 0.12, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [(138, 118, 92), (156, 138, 112), (184, 170, 148), (206, 196, 176), (218, 208, 184), (226, 214, 184), (230, 222, 204), (232, 226, 212)])
    colour = mix(colour, (222, 176, 74), 0.50 * step(0.42, 0.70, noise(d * 3.2, arc * 4.0, 31)) * step(0.46, 0.60, t) * step(0.94, 0.80, t) * step(4.6, 3.6, d))
    warp = 0.035 * (noise(d * 7, arc * 7, 32) - 0.5)
    # Rows along the scales; on the back the spots stand closer and touch, so that dull saddles arise.
    away, luck, tone = spots((d + warp) * 0.88, arc - warp, 0.088, 41, 0.85)
    away = away + 0.020 * (noise(d / 0.026, arc / 0.026, 34) - 0.5)
    saddle = step(0.42, 0.68, noise(d * 1.9 + 0.7, arc * 2.2, 33))
    size = np.interp(t, [0.03, 0.25, 0.50, 0.72, 0.84, 0.92], [0.022, 0.029, 0.025, 0.020, 0.014, 0.0]) * (0.66 + 0.62 * luck) + 0.014 * saddle * step(0.62, 0.40, t)
    # the dark patch high behind the gill cover, where the spots swell and run together
    patch = step(1.2, 0.7, np.hypot((d - 1.55) / 0.150, (y - 1.10) / 0.095))
    size = size + 0.026 * patch
    inside = step(size + 0.006, size - 0.006, away) * (luck > 0.10 * (1 - patch))
    behind = np.maximum(step(1.7, 3.0, d + 1.0 * (t - 0.35) + 0.9 * (tone - 0.5)), patch)
    spot = mix(np.broadcast_to(np.array((190, 104, 46), float), colour.shape), (98, 58, 38), behind)
    colour = mix(colour, spot, 0.94 * inside)
    return colour, inside


def strokes(a, b, marks, seed):
    """How far a place lies outside the nearest of the crooked blotches; negative inside."""
    best = np.full(a.shape, 9.0)
    ragged = 0.030 * (noise(a / 0.040, b / 0.040, seed) - 0.5) + 0.016 * (noise(a / 0.022, b / 0.022, seed + 1) - 0.5)
    for points, half in marks:
        best = np.minimum(best, paintkit.polyline_distance(a, b, points)[0] - half)
    return best + ragged


def blue_marks(colour, d, y, arc):
    """The mark of the male: sky-blue blotches, each held by a broken chain of black and rust-brown spots."""
    away = np.where(arc < 0.23, strokes(d, arc, CROWN, 51), 9.0)
    away = np.minimum(away, np.where(arc > 0.12, strokes(d, y, MARKS, 53), 9.0))
    bead = noise(d / 0.036, (y + arc) / 0.036, 55)
    rim = (away > -0.004) & (away < 0.006 + 0.026 * step(0.42, 0.70, bead)) & (bead > 0.42)
    inside = away <= 0.002
    hind = step(1.3, 2.4, d)
    blue = mix(mix(np.broadcast_to(np.array(SKY, float), colour.shape), SKY_PALE, step(-0.004, -0.022, away)), (214, 190, 120), 0.35 * hind)
    lit = np.interp(arc, [0.05, 0.25], [0.86, 1.0])   # the crown gets twice the light of the cheek
    colour = np.where(inside[..., None], blue * lit[..., None], colour)
    colour = np.where((rim & ~inside)[..., None], np.where((bead > 0.52)[..., None], np.array(RIM_BLACK, float), np.array(RIM_RUST, float)), colour)
    return colour, inside | rim


def male_trunk(d, y, t, arc):
    """Dark brown, greyer behind and below, with small rusty and black dots."""
    colour = ramp(t, [0.0, 0.14, 0.32, 0.52, 0.72, 0.88, 1.0], [(96, 74, 58), (114, 86, 64), (146, 108, 78), (156, 120, 90), (152, 128, 106), (158, 144, 130), (170, 160, 150)])
    colour = mix(colour, ramp(t, [0.0, 0.3, 0.6, 1.0], [(78, 74, 72), (112, 106, 98), (128, 122, 114), (150, 148, 146)]), 0.80 * step(2.0, 4.4, d))
    colour = colour * (1 - 0.16 * step(0.50, 0.72, noise(d * 1.8, arc * 2.4, 36)) * step(0.70, 0.45, t))[..., None]
    away, luck, tone = spots(d * 0.80, arc, 0.092, 61)
    size = np.interp(t, [0.0, 0.7, 0.86, 0.95], [0.019, 0.018, 0.013, 0.0]) * (0.75 + 0.60 * luck)
    inside = step(size + 0.006, size - 0.005, away) * (luck > 0.22)
    colour = mix(colour, np.where((tone > 0.55)[..., None], np.array((206, 112, 54), float), np.array((52, 34, 30), float)), 0.90 * inside)
    return colour, inside


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    arc = t * np.interp(ring, np.arange(len(rings())), girths())
    colour, plain = male_trunk(d, y, t, arc) if form == "male" else female_trunk(d, y, t, arc)
    colour = colour * (1 - 0.085 * scales(xs, ys) * (1 - plain) * step(0.97, 0.80, t))[..., None]
    colour *= (1 + 0.06 * (noise(d * 5, t * 8, 1) - 0.5))[..., None]
    colour = mix(colour, (150, 146, 146) if form == "male" else (236, 226, 204), 0.42 * lateral_lines(d, t))
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END + 0.05) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 0.05))[..., None]
    # the fleshy base of the pectoral fin
    base = step(1.05, 0.75, np.hypot((d - 1.44) / 0.13, (y - 0.52) / 0.23))
    colour = mix(colour, (176, 164, 158) if form == "male" else (236, 190, 104), 0.62 * base)
    # the stalk runs out over the bases of the fin's rays
    colour = mix(colour, CAUDAL_BASE[form], (0.85 if form == "male" else 0.70) * step(4.78, 5.06, d + 0.16 * (noise(d * 12, y * 12, 8) - 0.5)))
    into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    # it slants back and catches more light than the fin behind it
    colour = colour * (1 - 0.22 * into * step(0.75, 0.40, t))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.45 + 0.5 * paintkit.cell_random(np.floor(y * 24), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.30 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.2))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, arc), colour)
    if form == "male":
        colour, _ = blue_marks(colour, d, y, arc)
    # the edge of the gill cover stays dark over everything
    return colour * (1 - 0.30 * (np.abs(ring - GILL_RING) < 0.05) * (k > 1.6) * (k < 6.4))[..., None]


def paint_head(form, y, d, k, ring, t, arc):
    lip = mouth(d)
    if form == "male":
        head = ramp(t, [0.0, 0.16, 0.36, 0.56, 0.74, 0.88, 1.0], [(98, 78, 64), (116, 90, 72), (148, 114, 90), (158, 124, 108), (164, 138, 130), (178, 160, 154), (194, 180, 174)])
        head = head * (1 + 0.14 * (noise(d * 7, y * 7, 71) - 0.5))[..., None]
    else:
        head = ramp(t, [0.0, 0.16, 0.36, 0.56, 0.74, 0.88, 1.0], [(140, 112, 86), (156, 128, 102), (188, 164, 142), (208, 188, 164), (224, 206, 180), (234, 222, 204), (236, 228, 214)])
        # orange-brown marbling and spots, loose on cheek and snout, dense on nape and gill cover
        away, luck, tone = spots(d + 0.03 * noise(d * 8, y * 8, 72), arc, 0.088, 73)
        size = np.interp(t, [0.0, 0.30, 0.60, 0.80, 0.90], [0.034, 0.030, 0.026, 0.018, 0.0]) * (0.65 + 0.65 * luck)
        head = mix(head, (192, 108, 52), 0.80 * step(size + 0.007, size - 0.006, away) * (luck > 0.24) * step(0.16, 0.36, d))
        head = mix(head, (232, 178, 76), 0.42 * step(0.50, 0.72, noise(d * 4.5, y * 4.5, 74)) * step(0.40, 0.60, t) * step(0.95, 0.8, t))

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    head = head * np.interp(t, *FORM)[..., None]
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    ahead = d < edge_d
    lateral = (y < 1.0) & (t < 0.92)
    head *= (1 + 0.08 * np.clip(1 - np.hypot(d - 0.82, (y - 0.68) * 1.2) / 0.22, 0, 1) - 0.12 * lateral * ahead * step(0.080, 0.010, edge))[..., None]
    head *= (1 - 0.30 * lateral * (edge < 0.0095))[..., None]
    head = mix(head, (188, 164, 154) if form == "male" else (246, 206, 130), 0.34 * lateral * ~ahead * (edge > 0.0095) * (edge < 0.032))
    head *= (1 - 0.14 * step(GILL_RING - 0.42, GILL_RING - 0.12, ring) * (k > 1.6) * (k < 6.3))[..., None]
    head = mix(head, (190, 172, 162) if form == "male" else (244, 214, 160), 0.45 * (ring > GILL_RING - 0.13) * (k > 2.2) * (k < 6.5))

    # The socket: a soft shadow round the eye, under the thick edge of the skull.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.26 * step(1.45, 1.05, socket))[..., None]
    # Fleshy lips: a thick roll over the mouth, set off by a dark crease, running down over its corner.
    roll = lip + np.interp(d, [0.0, 0.10, 0.22, 0.32, 0.38], [0.060, 0.070, 0.078, 0.046, 0.004])
    upper = (d < 0.37) & (y > lip - 0.03) & (y < roll) & (ring < 3.2)
    height = np.clip((y - lip) / np.maximum(roll - lip, 0.01), 0, 1)
    tones = [(120, 94, 90), (150, 122, 114), (170, 142, 132), (140, 112, 102)] if form == "male" else [(206, 160, 120), (238, 200, 160), (248, 218, 184), (220, 172, 128)]
    head = np.where(upper[..., None], mix(head, ramp(height, [0.0, 0.3, 0.7, 1.0], tones), 0.88), head)
    head *= (1 - 0.40 * (d < 0.375) * (np.abs(y - roll - 0.006) < 0.0068))[..., None]
    # the cleft of the mouth, and the fold behind its corner
    head = mix(head, (64, 38, 38), 0.85 * (d > 0.02) * (d < MOUTH_CORNER + 0.040) * (y > lip - np.where(d > MOUTH_CORNER, 0.010, 0.04)) * (y < lip + 0.008))
    fold = paintkit.polyline_distance(d, y, [(0.360, 0.690), (0.392, 0.625), (0.375, 0.565)])[0]
    head *= (1 - 0.24 * (fold < 0.008))[..., None]
    return mix(head, DARK, 0.75 * (np.hypot(d - 0.355, y - 0.965) < 0.0105))     # greenlings have one nostril on each side


def paint_jaw(form, attrs):
    """A thick lower lip, pale in males, with a fold under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(206, 172, 168), (236, 212, 206), (190, 166, 160), (184, 166, 160), (196, 182, 176)] if form == "male" else [(238, 196, 156), (252, 226, 194), (232, 200, 154), (236, 216, 184), (238, 228, 212)]
    colour = ramp(k, [1.0, 1.45, 2.0, 3.0, 4.0], tones)
    colour *= (1 - 0.24 * (np.abs(k - 1.82) < 0.12) * (d > 0.03))[..., None]
    colour = mix(colour, (96, 60, 58), 0.55 * (k < 1.10) * (d > 0.02))
    if form == "male":
        colour, _ = blue_marks(colour, d, y, np.full(d.shape, 1.0))
    return colour * np.where(d < 0.02, 0.86, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """Golden iris, orange at its edge, a bright ring round the pupil, one highlight; in males the lid is marked in pale blue and black."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(255, 206, 60), (252, 178, 40), (214, 130, 30)])
    colour = mix(colour, (206, 106, 24), 0.55 * step(0.62, 0.80, radius))
    colour = np.where((radius < 0.53)[..., None], (255, 232, 130), colour)
    colour = np.where((radius < 0.42)[..., None], (12, 13, 18), colour)
    lid = np.array((122, 100, 90) if form == "male" else (150, 118, 88), float)
    colour = np.where((radius > 0.84)[..., None], lid, colour)
    if form == "male":
        turn = np.floor((angle / np.pi + 1) * 7)
        marked = (radius > 0.84) & (turn % 7 != 2)
        colour = np.where((marked & (turn % 2 == 0))[..., None], np.array(SKY_PALE, float), np.where((marked & (turn % 4 == 1))[..., None], np.array(RIM_BLACK, float), colour))
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.10)[..., None], (246, 250, 252), colour), radius <= 1.06


def paint_cirrus(form, u, v):
    """A little bush of skin with a frayed upper edge."""
    colour = ramp(v, [0.0, 0.5, 1.0], [(92, 70, 58), (124, 96, 80), (150, 176, 190)] if form == "male" else [(140, 104, 72), (186, 140, 88), (228, 190, 128)])
    column = np.floor(u * 5)
    return colour, (np.abs(u - 0.5) < 0.24 + 0.34 * v) & (v < 0.45 + 0.60 * paintkit.cell_random(column, 0 * column, 7))


CAUDAL_BASE = {"male": (126, 122, 126), "female": (216, 164, 78)}
THIN = 0.0066  # half the width of a ray one texel thick


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, p, q, spiny):
    """One fin on two sheets, so the pattern goes by the place on the fish."""
    along = m.along
    slant = np.sin(2 * np.pi * (p * 2.9 - along * 0.85 + 0.45 * noise(p * 1.5, 0 * p, 81)))
    if form == "male":
        colour = ramp(along, [0.0, 0.30, 0.75, 1.0], [(146, 132, 124), (142, 144, 156), (124, 138, 164), (86, 98, 130)])
        colour = mix(colour, (178, 192, 210), 0.55 * step(0.25, 0.65, slant) * step(0.95, 0.75, along))
        away, luck, _ = spots(p, q, 0.105, 83)
        colour = mix(colour, (44, 34, 38), 0.80 * (away < 0.021) * (luck > 0.35) * step(0.62, 0.40, along))
        colour = mix(colour, (66, 66, 80), 0.50 * (m.ray < THIN))
    else:
        colour = ramp(along, [0.0, 0.25, 0.70, 1.0], [(206, 168, 104), (244, 184, 64), (255, 198, 54), (244, 172, 40)])
        colour = mix(colour, (190, 182, 166), 0.72 * step(0.10, 0.50, slant) * step(0.96, 0.80, along))
        away, luck, _ = spots(p, q, 0.090, 84, 0.8)
        colour = mix(colour, (134, 80, 42), 0.75 * step(0.028, 0.018, away) * (luck > 0.25) * step(0.62, 0.35, along + 0.3 * luck))
        # an orange glow in the middle of each half, as fresh fish show it
        glow = np.minimum(np.hypot((p - 2.15) / 0.36, (along - 0.45) / 0.42), np.hypot((p - 3.62) / 0.40, (along - 0.45) / 0.42))
        colour = mix(colour, (250, 118, 40), 0.55 * step(1.1, 0.4, glow))
        colour = mix(colour, (190, 112, 30), 0.55 * (m.ray < THIN))
    colour = colour * (1 - 0.16 * step(0.14, 0.0, along))[..., None]
    notch = 0.10 if spiny else 0.05     # the membrane dips between the tips of the rays
    return colour, m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))


def paint_anal(form, m, p, q):
    slant = np.sin(2 * np.pi * (p * 2.7 + m.along * 0.75))
    if form == "male":
        colour = ramp(m.along, [0.0, 0.5, 0.85, 1.0], [(146, 144, 148), (126, 144, 170), (128, 168, 196), (172, 212, 230)])
        colour, ray = mix(colour, (88, 98, 126), 0.55 * step(0.25, 0.65, slant)), (64, 72, 94)
    else:
        colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(228, 196, 128), (246, 200, 74), (255, 210, 66), (255, 226, 120)])
        colour, ray = mix(colour, (164, 106, 44), 0.62 * step(0.30, 0.70, slant)), (206, 140, 40)
    return rays_of(m, colour, ray, 0.50, branch=2), m.inside & (m.along <= 1 - 0.20 * np.sin(np.pi * m.across))


def paint_caudal(form, m, p, q):
    away, luck, _ = spots(p, q, 0.100, 87)
    if form == "male":
        colour = ramp(m.along, [0.0, 0.30, 0.75, 1.0], [CAUDAL_BASE[form], (108, 116, 142), (88, 102, 142), (66, 76, 114)])
        colour, ray = mix(colour, (44, 36, 42), 0.75 * (away < 0.020) * (m.along < 0.45) * (luck > 0.3)), (112, 130, 160)
        colour = mix(colour, (104, 128, 160), 0.40 * step(0.30, 0.70, np.sin(2 * np.pi * (m.along * 2.6 + 0.3 * noise(q * 6, p * 2, 88)))) * (m.along > 0.35))
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.80, 1.0], [CAUDAL_BASE[form], (238, 188, 78), (255, 200, 58), (246, 178, 44)])
        colour = mix(colour, (214, 196, 160), 0.55 * (np.abs(m.across - 0.5) < 0.22) * (m.along > 0.30) * (m.along < 0.88))
        colour, ray = mix(colour, (120, 66, 34), 0.85 * (away < 0.030) * (luck > 0.15) * step(0.48, 0.34, m.along + 0.2 * luck)), (204, 126, 34)
    return rays_of(m, colour, ray, 0.48, branch=0.5), m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_pectoral(form, m, p, q):
    """The broad fan. The male's is slate blue with rows of pale dots on its rays, the female's yellow to orange with faint bands."""
    low = m.position        # 0 at the upper ray, 1 at the lowest
    if form == "male":
        colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(164, 154, 150), (128, 130, 144), (110, 126, 160), (86, 102, 142)])
        colour = rays_of(m, colour, (66, 74, 102), 0.55, branch=2)
        dot = (m.ray < 1.35 * THIN) & ((m.along * 11 + 0.5 * (np.round(low * (PECTORAL_RAYS - 1)) % 2)) % 1 < 0.36) & (m.along > 0.18)
        colour = mix(colour, (214, 242, 255), 0.90 * dot)
        away, luck, _ = spots(p, q, 0.085, 91)
        colour = mix(colour, RIM_BLACK, 0.85 * (away < 0.021) * (m.along < 0.22))
    else:
        colour = ramp(m.along, [0.0, 0.15, 0.55, 1.0], [(240, 196, 116), (250, 190, 84), (255, 186, 62), (246, 156, 44)])
        colour = mix(colour, (206, 124, 44), 0.42 * step(0.20, 0.70, np.sin(2 * np.pi * (m.along * 4.2 + 0.4 * noise(low * 6, 0 * p, 92)))) * (m.along > 0.2))
        colour = rays_of(m, colour, (196, 104, 34), 0.60, branch=2)
    # the lower rays stand free of the membrane at their tips
    return colour, m.inside & (m.along <= 1 - np.interp(low, [0, 0.45, 1], [0.05, 0.09, 0.24]) * np.sin(np.pi * m.across))


def paint_pelvic(form, m, p, q):
    if form == "male":
        colour, ray = ramp(m.along, [0.0, 0.3, 1.0], [(164, 158, 158), (122, 134, 162), (80, 92, 126)]), (150, 180, 200)
        away, *_ = spots(p, q, 0.090, 95)
        colour = mix(colour, (190, 226, 244), 0.75 * (away < 0.018) * (m.along > 0.25))
        return rays_of(m, colour, ray, 0.22), m.inside & (m.along <= 1 - 0.08 * np.sin(np.pi * m.across))
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(236, 206, 140), (246, 196, 82), (232, 170, 60), (150, 112, 60)])
    return rays_of(m, colour, (188, 116, 40), 0.50), m.inside & (m.along <= 1 - 0.08 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m, p, q: paint_dorsal(form, m, p, q, True), "dorsal_2": lambda form, m, p, q: paint_dorsal(form, m, p, q, False),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (126, 72, 72)), ("gills", (74, 52, 46)), ("crease", (92, 74, 70)), ("stump", (104, 104, 116))),
         "female": (("mouth", (150, 84, 74)), ("gills", (120, 82, 58)), ("crease", (160, 122, 88)), ("stump", (214, 160, 80)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(form, mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "snout", WIDTH, HEIGHT)
    colour[mask] = paint_head(form, attrs[..., 1], attrs[..., 2] + LENGTH / 2, *(attrs[..., i] for i in (3, 4, 5)), attrs[..., 5] * 0.5)[mask]
    alpha |= mask
    for name in ("jaw", "chin"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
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
    for name in CIRRI:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        flap, shown = paint_cirrus(form, attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = flap[mask], shown[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(p, q, parts[name].rays), p, q)
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            wide, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 2)
            near, up = paintkit.segment_distance(p, q, *parts[name].rays[-1])
            seam = mask & ~fin_alpha & (near < 0.011) & (up < 0.95)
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
    """Both pectoral fins beat up and down together, as a greenling sculls: `swing` is how far they stand out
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
        tip = dorsal_rays()[0][-1][1][1]
        soft = (DORSAL_1_PIVOT[1] + (tip - DORSAL_1_PIVOT[1]) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
        clip.hold("dorsal_fin_2", "scale", (1, round(float(soft), 3), 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering low over the bottom: the broad pectoral fins scull, one a little after the other; the tail only sways.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.5, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    paddle(idle, 2, 50, 16, 18, lift=-12, offset=70)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second: an unhurried wave through the hind body, two beats a second, while the
    # pectoral fins, half laid back, give a slow stroke of their own.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.0, 55), ("tail", 8.0, 112), ("caudal_fin", 10.5, 172)], cycles=2)
    paddle(swim, 1, 30, 14, 14, lift=-4)
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 4, sign * 4))
    fold(swim, 0.55, 0.80)
    clips["swim"] = swim

    # Fleeing: the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 55), ("tail", 16.0, 112), ("caudal_fin", 19.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.06, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 9, sign * 6))
    # both halves sink into the back, so their common ray need not match
    dart.hold("dorsal_fin_1", "scale", (1, 0.20, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.30, 1))
    dart.hold("anal_fin", "scale", (1, 0.42, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.44 + 0.36 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else 0.02, -0.05, 1), (-0.1, 1, 0)))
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
