"""Brown comber (Serranus hepatus): model, texture and animations.

    python tools/species/brown_comber.py            writes the three asset files
    python tools/species/brown_comber.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the tip of the
lower jaw to the tips of the tail fin. Everything here is stated in hundredths of the total length: `d` is
the way behind that tip, `y` the height above the lowest point of the belly. `to_size` brings the finished
model to its real size. Proportions are measured on photographs of living fish and on an old plate: head
33 to 35 %, greatest depth 28 %, tail stalk 10 %, dorsal fin from 31 to 77 %, anal fin from 58 to 75 %,
eye 7.5 %. Every fish is male and female at once, so there is only one appearance.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "brown_comber"
WIDTH, HEIGHT = 256, 192
LENGTH = 1.92       # units
SIZE = LENGTH / 100
BELLY_HEIGHT = 0.2  # units above the entity's origin
DENSITY = 2.5       # texels per hundredth of the length: a texel is about 0.5 mm of fish
EYE_DENSITY = 3.0


def z(d):
    return d - 50.0


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (20.0, 24.0, 1.7, 5.7),
    (28.0, 27.2, 0.4, 6.8),
    (33.0, 28.3, 0.0, 7.1),
    (41.0, 29.0, 0.0, 7.4),
    (50.0, 28.4, 0.1, 7.0),
    (60.0, 25.8, 1.9, 5.6),
    (72.0, 20.6, 7.9, 3.1),
    (83.0, 20.1, 9.9, 1.6),
    (95.0, 20.1, 9.9, 1.6),
])
JOINTS = (60.0, 72.0, 83.0)         # body | rear | tail | caudal fin
AXIS = 15.0                         # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.034), (0.75, 0.145), (0.95, 0.320), (1.00, 0.530), (0.84, 0.760), (0.48, 0.935)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.335), (1.00, 0.530), (0.86, 0.735), (0.54, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to the
# sides. On rings 0 to 2 the points 4 and 5 are the crease above the lip and the lip's lower edge. Between
# points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(3.6, 0.0, 15.2), (2.8, 0.0, 14.6), (2.1, 0.0, 13.9), (1.6, 0.0, 13.1), (1.5, 0.0, 12.5),
     (1.0, 0.0, 11.1), (1.0, 0.0, 11.1), (3.2, 0.0, 11.5)],
    [(5.4, 0.0, 16.7), (5.2, 1.2, 16.4), (4.7, 2.1, 15.4), (3.9, 2.7, 13.5), (3.4, 2.8, 12.4),
     (2.9, 3.0, 10.8), (2.9, 3.0, 10.8), (4.0, 0.0, 11.1)],
    [(9.4, 0.0, 19.2), (9.4, 1.7, 18.9), (9.0, 3.0, 17.4), (8.4, 4.5, 11.5), (8.1, 4.7, 10.4),
     (7.6, 4.9, 8.8), (7.6, 4.9, 8.8), (8.2, 0.0, 9.3)],
    # behind the corner of the mouth, under the eye; the last points are the throat
    [(20.5, 0.0, 24.6), (20.5, 2.4, 24.2), (20.2, 4.2, 22.3), (19.6, 5.8, 13.0), (18.2, 5.8, 10.8),
     (15.6, 5.3, 7.9), (14.2, 3.1, 4.5), (13.4, 0.0, 3.9)],
    # the edge of the preopercle
    [(27.0, 0.0, 27.1), (27.0, 2.9, 26.6), (26.7, 5.4, 24.0), (26.5, 6.7, 17.2), (27.2, 6.95, 12.2),
     (26.0, 6.3, 6.5), (23.2, 3.8, 2.0), (20.5, 0.0, 1.4)],
    # the rear edge of the gill cover, with its blunt point
    [(33.0, 0.0, 28.2), (33.0, 3.0, 27.6), (32.6, 5.8, 24.8), (33.6, 7.2, 18.2), (34.9, 7.4, 13.2),
     (32.6, 6.7, 6.6), (29.6, 4.1, 1.4), (26.5, 0.0, 0.5)],
]
STEP = (0.0, 0.0, 0.0, 0.55, 0.65, 0.60, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.1 * np.array(STEP)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (1.4, 2.0, 3.0, 3.6, 3.9, 3.6, 2.8, 1.4)
    return [
        *head,
        shoulder,
        section([41.0, 41.0, 41.2, 42.2, 42.6, 41.4, 39.4, 38.0], BODY_SHAPE),
        section(50.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 9, 10, 11
EYE = dict(d=15.4, y=16.9, radius=3.75)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 2), "caudal": (198, 92), "pectoral": (2, 138), "dorsal_1": (2, 94), "dorsal_2": (94, 94), "anal": (122, 142),
          "pelvic": (58, 137), "jaw": (62, 154), "eye": (166, 94), "mouth": (240, 176), "gills": (248, 176)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 10
SOFT = 12


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: ten spines, the fourth the longest,
    # then the soft part, which rises a little again and is rounded behind.
    bases = np.linspace(31.5, 57.0, SPINES)
    lengths = [4.6, 7.4, 9.2, 9.8, 9.6, 9.2, 8.8, 8.4, 8.2, 8.2]
    angles = np.radians(np.linspace(26, 38, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(64.4, 32.9), (68.5, 33.0), (73.0, 31.8), (77.0, 29.2), (79.6, 26.0), (80.3, 23.6), (79.2, 21.8)], SOFT)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(58.6, 76.5, SOFT), soft))]
    # three spines, seven soft rays
    bases = np.concatenate([[58.0, 59.3, 60.6], np.linspace(62.0, 74.5, 7)])
    tips = np.concatenate([[(60.4, -1.4), (63.4, -3.4), (65.8, -4.0)], along_contour([(68.2, -4.2), (71.6, -4.0), (75.0, -2.4), (77.6, 0.4), (78.8, 3.8), (78.0, 6.6)], 7)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a fan with a nearly straight, only slightly hollow edge.
    half = along_contour([(99.0, 0.0), (99.1, 4.0), (99.5, 8.0), (100.0, 10.4), (99.2, 11.4), (95.0, 10.2), (90.5, 8.0)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((84.6, AXIS + 3.9 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a broad fan, the pelvic long and broad, with its point near the front.
    tips = along_contour([(11.5, 6.0), (14.5, 5.6), (16.8, 3.9), (17.6, 1.2), (17.0, -1.6), (15.2, -4.2), (12.6, -5.8), (9.5, -6.2), (6.6, -5.2)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.9, -1.9, 11), tips)]
    tips = [(13.6, 2.6), (16.2, 1.6), (15.6, -0.8), (13.0, -2.8), (9.8, -3.8), (6.6, -3.7)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), tips)]
    rim = dict(pad=1.0)
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9], embed=2.4, **rim),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 8, 10, 12], embed=2.4, **rim),
        "anal": Fin(anal[::-1], [0, 2, 4, 7, 9], embed=2.0, **rim),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=2.6, **rim),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 10], embed=1.6, **rim),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=1.8, **rim),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.5, 8.6, z(35.2)])
PECTORAL_ALONG = unit([0.55, -0.30, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, 1.0, z(33.0)])
PELVIC_ALONG = unit([0.24, -0.56, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(2.6, 0.0, 10.0), (0.5, 0.0, 11.35), (0.0, 0.0, 10.4), (0.7, 0.0, 9.1), (2.2, 0.0, 8.0)],
    [(4.0, 0.0, 9.5), (2.3, 2.75, 11.2), (2.0, 2.85, 9.5), (3.0, 2.1, 7.7), (4.1, 0.0, 6.9)],
    [(8.0, 0.0, 7.8), (7.4, 4.6, 8.8), (7.4, 4.8, 7.4), (7.6, 2.9, 5.5), (8.0, 0.0, 5.0)],
    [(16.0, 0.0, 6.6), (15.4, 5.1, 8.0), (15.3, 5.2, 6.8), (15.5, 3.2, 3.7), (15.5, 0.0, 3.0)],
]
JAW_PIVOT = np.array([0.0, 8.0, z(15.0)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def to_size(model):
    """From hundredths of the length above the belly to units above the entity's origin."""
    def place(point):
        return tuple(np.asarray(point, float) * SIZE + (0, BELLY_HEIGHT, 0))
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        # a face of a fin on the middle line may be shared between near and far: place each only once
        mesh.faces = [Face([place(p) for p in f.points], f.uvs, f.island, f.attrs, f.mirrored) for f in mesh.faces]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, 14.5, z(37.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(31.5), z(31.5)))
    model.bone("dorsal_fin_2", "rear", (0, top(57.5), z(57.5)))
    model.bone("anal_fin", "rear", (0, bot(58.0), z(58.0)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (3.0 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < THROAT and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 < k < POINTS - 2:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.8 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            height = float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]]))
            inside = (0, height, float(np.mean([p[2] for p in points])) + (2.4 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.30) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.85) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.018)
    to_size(model)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# On the flank the pattern follows the height `y`, as a photograph taken from the side shows it.

BAR = (104, 62, 43)
DARK_BAR = (68, 41, 33)        # the broad third bar and the one on the tail stalk
RUST = (164, 102, 68)
ORANGE = (208, 128, 58)
PALE_BLUE = (206, 220, 230)
CROWN = (142, 104, 78)
SCALE = (3.0, 3.0)             # texels

# The upright bars: middle and half width at half the height of the body, how dark. Between the third and
# the last, on the tail stalk, there is only a spot.
BARS = [(37.2, 2.6, 0.0), (49.2, 2.3, 0.2), (63.2, 4.8, 1.0), (82.2, 1.9, 0.9)]
LEAN = 4.0                     # how much further back a bar is at the belly than on the back


def line(d, y, points, half, soft=0.25):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50.0
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Small rough scales, in rows shifted by half a scale. The bars follow them, which frays their edges.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    single = paintkit.cell_random(column, row, 5) - 0.5
    rim = (along - column > 0.6).astype(float)
    fray = 1.0 * single + 0.9 * (noise(d * 0.32, y * 0.45, 50) - 0.5)

    height = np.clip((y - bot(d)) / (top(d) - bot(d)), 0, 1)     # 0 at the belly, 1 on the back
    colour = ramp(height, [0.0, 0.22, 0.45, 0.70, 0.90, 1.0], [(252, 246, 236), (249, 238, 221), (240, 221, 196), (222, 196, 166), (190, 156, 124), (156, 120, 92)])
    # warm clouds between the bars, most on the upper half
    clouds = step(0.52, 0.80, noise(d * 0.26, y * 0.30, 3)) * step(0.30, 0.60, height)
    colour = mix(colour, (190, 142, 106), 0.45 * clouds)
    colour = mix(colour, (250, 240, 226), 0.35 * step(0.55, 0.85, noise(d * 0.3, y * 0.3, 8)) * step(0.95, 0.75, height))

    # a broad, washed-out rusty bar on the nape, which does not reach the belly
    nape = step(3.6, 1.2, np.abs(d - 27.0 - LEAN * (0.5 - height)) + 1.2 * fray) * step(0.45, 0.80, height)
    colour = mix(colour, RUST, 0.75 * nape)
    for middle, half, dark in BARS:
        lean = LEAN * (0.5 - height) * (0.4 if middle > 80 else 1.0)
        # the third is broadest on the back, the others taper a little downwards
        inside = half * np.interp(height, [0.0, 0.5, 1.0], [0.72, 1.0, 1.22]) - np.abs(d - middle - lean) + 0.75 * fray + 0.7 * (noise(y * 0.28, d * 0.1, int(middle)) - 0.5)
        strength = step(-0.25, 0.45, inside) * np.interp(height, [0.0, 0.10, 0.28], [0.15 + 0.65 * dark, 0.55 + 0.4 * dark, 1.0])
        tone = mix(np.array(BAR, float), DARK_BAR, np.array(dark))
        shade = ramp(height, [0.0, 0.4, 1.0], [tone * 1.18 + 10, tone * 1.05, tone * 0.86])
        colour = mix(colour, shade * (1 + 0.22 * single[..., None]), 0.95 * strength)
    colour = mix(colour, (128, 82, 58), 0.75 * step(1.25, 0.75, np.hypot(d - 74.4, (y - 16.2) * 0.8) + 0.4 * fray))

    # The skin runs out over the base of the tail fin and takes on its colour.
    colour = mix(colour, CAUDAL_BASE, 0.9 * step(84.6, 85.6, d + 0.5 * fray))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0], [0.93, 0.96, 1.00, 1.01, 1.01, 1.03, 1.02, 1.04, 1.03, 1.06, 1.04, 1.03, 1.0])[..., None]
    white = step(0.25, 0.10, height)
    colour *= (1 + (0.025 - 0.065 * rim + 0.07 * single) * (1 - 0.7 * white))[..., None]
    # the lateral line, arched like the back
    arch = np.interp(d, [34, 41, 50, 60, 70, 78, 84], [22.6, 23.4, 22.4, 20.0, 17.0, 15.4, 15.0])
    colour *= (1 - 0.13 * (np.abs(y - arch) < 0.21) * (d > 35) * (rim < 0.5))[..., None]

    # Shadow behind the gill cover, and the warm base of the pectoral fin.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (204, 142, 92), 0.75 * step(1.0, 0.7, np.hypot((d - 35.6) / 1.5, (y - 8.9) / 2.0)))
    colour *= (1 - 0.32 * step(0.18, 0.02, behind) * step(1.8, 2.6, k) * step(6.2, 5.4, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, colour), colour)


def paint_head(x, y, d, k, ring, trunk):
    """Brown on the crown, washing out over the cheek, which is pale with slanting orange lines and blue gleams."""
    edge = np.interp(d, [0, 5, 11, 19, 27, 35], [12.6, 13.2, 14.4, 15.2, 16.4, 18.5]) + 1.2 * (noise(d * 0.45, y * 0.3, 60) - 0.5)
    crown = step(-1.6, 2.2, y - edge)

    cheek = ramp(np.clip(y / 16, 0, 1), [0.0, 0.25, 0.6, 1.0], [(250, 246, 240), (246, 236, 224), (240, 222, 202), (228, 200, 172)])
    # blue gleams, then the orange lines: three slanting rows that waver, thin out and break
    waver = 1.5 * (noise(d * 0.42, y * 0.42, 71) - 0.5)
    broken = noise(d * 0.55, y * 0.55, 72)
    cheek = mix(cheek, PALE_BLUE, 0.70 * line(d, y + waver, [(12.5, 11.6), (16.5, 11.3), (20.0, 10.4)], 0.4, 0.8) * step(0.25, 0.5, broken))
    cheek = mix(cheek, PALE_BLUE, 0.55 * line(d, y + waver, [(20.5, 13.4), (25.0, 11.2), (30.0, 8.2)], 0.4, 0.9) * step(0.65, 0.35, broken))
    for tone, points in ((ORANGE, [(17.5, 9.2), (21.5, 7.3), (25.4, 5.0)]),
                         (ORANGE, [(18.6, 12.2), (23.0, 9.9), (27.0, 7.4), (30.6, 5.4)]),
                         (RUST, [(21.0, 14.8), (25.6, 13.2), (29.4, 10.9), (32.6, 9.0)])):
        cheek = mix(cheek, tone, 0.80 * line(d, y + waver, points, 0.15 + 0.55 * broken, 0.45) * step(0.12, 0.35, broken))
    # rust-coloured mottling on the gill cover
    cheek = mix(cheek, RUST, 0.50 * step(0.55, 0.75, noise(d * 0.5, y * 0.5, 73)) * step(20, 25, d) * step(6, 10, y))

    brown = mix(np.broadcast_to(np.array(CROWN, float), cheek.shape), RUST, 0.75 * noise(d * 0.28, y * 0.28 + x * 0.25, 64))
    brown = mix(brown, (204, 170, 136), 0.50 * step(0.50, 0.75, noise(d * 0.40, y * 0.40 + x * 0.4, 65)) * step(26.5, 22.0, y))
    brown = mix(brown, (112, 80, 62), 0.50 * step(3.4, 1.0, x) * step(14, 19, y))     # darkest on top
    # a dark smudge runs from the eye back and down
    brown = mix(brown, (112, 68, 46), 0.65 * line(d, y, [(19.5, 17.4), (24.0, 16.6), (28.5, 15.4)], 0.7, 0.8))
    brown = mix(brown, trunk, 0.70 * step(25.0, 31.0, d))
    head = mix(cheek, brown, crown)

    # Relief: a crease at the preopercle, the pale edge of the gill cover.
    behind = ring - PREOPERCLE
    side = step(1.9, 2.6, k) * step(6.8, 6.0, k)
    head *= (1 - 0.17 * side * (behind >= 0) * (behind < 0.09))[..., None]
    head = mix(head, (252, 242, 224), 0.30 * side * (behind < 0) * (behind > -0.07))
    head = mix(head, (244, 226, 200), 0.35 * step(GILL_RING - 0.10, GILL_RING - 0.04, ring) * step(2.2, 3.0, k) * step(6.8, 6.0, k))
    head *= np.interp(k, [0.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 7.0], [0.97, 1.00, 1.01, 1.00, 1.02, 1.01, 1.03, 1.02, 1.04, 1.02, 1.0])[..., None]

    # The eye sits in a dark socket. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (104, 72, 56), 0.50 * step(1.40, 1.12, socket) * (k > 1.5))
    head = mix(head, (62, 42, 36), 0.80 * (np.hypot(d - 8.3, y - 16.0) < 0.34) * (k > 1.2))
    head = mix(head, (62, 42, 36), 0.60 * (np.hypot(d - 6.6, y - 15.4) < 0.28) * (k > 1.2))

    # Upper lip: a crease, then a pale roll, dark where it meets the lower one.
    lip = (ring < THROAT) * (k > 4.0) * step(THROAT - 0.05, THROAT - 0.4, ring)
    head = mix(head, ramp(k, [4.0, 4.25, 4.6, 4.85, 5.0], [(158, 116, 98), (216, 184, 164), (226, 198, 180), (190, 150, 134), (116, 76, 68)]), 0.92 * lip)
    # the maxilla ends in a blunt plate behind the corner of the mouth, below the eye
    head *= (1 - 0.26 * line(d, y, [(9.0, 10.6), (13.5, 9.6), (16.0, 8.4), (15.4, 7.0)], 0.12, 0.28) * (k > 3.4) * (ring > 2))[..., None]
    return head


def paint_jaw(attrs):
    """Pale lip and chin, dark where the mouth closes."""
    k = attrs[..., 3]
    return ramp(k, [1.0, 1.2, 1.6, 2.0, 2.6, 4.0], [(122, 80, 70), (206, 170, 150), (230, 204, 186), (226, 200, 180), (242, 226, 210), (250, 244, 236)])


def paint_eye(attrs):
    """A golden ring, silvery below, round a large blue-black pupil that comes to a point towards the snout."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(236, 226, 200), (222, 184, 116), (156, 112, 70)])
    pupil = np.hypot(np.where(a < 0, a * 0.80, a), b)
    colour = np.where((pupil < 0.66)[..., None], (246, 230, 186), colour)
    colour = np.where((pupil < 0.54)[..., None], (18, 18, 30), colour)
    colour = mix(colour, (44, 54, 88), 0.6 * (pupil < 0.48) * step(0.05, -0.40, b))
    colour = np.where((radius > 0.95)[..., None], (108, 78, 58), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.22)) < 0.11)[..., None], (236, 242, 248), colour)
    return colour, radius <= 1.04


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.22):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def dotted(p, q, fin, colour, tone, cells, rows, strength, size=0.36):
    """Rows of small pale dots across a fin, shifted from one membrane to the next."""
    rays = fin.rays
    for cell in cells:
        base, tip = rays[cell:cell + 2].mean(axis=0)
        for share in rows:
            at = base + (tip - base) * (share + (0.06 if (cell // 2) % 2 else 0.0))
            colour = mix(colour, tone, strength * (np.hypot(p - at[0], q - at[1]) < size))
    return colour


DOT = (240, 242, 236)
CAUDAL_BASE = (206, 172, 120)
MEMBRANE = [(188, 150, 114), (214, 184, 146), (226, 202, 166), (222, 194, 150)]


def paint_spines(m, p, q, fin):
    """Ten pale spines with white tips; the clear membrane is cut in behind each."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(188, 150, 114), (218, 194, 162), (232, 216, 192), (244, 236, 222)])
    colour = mix(colour, (168, 122, 88), 0.45 * step(0.50, 0.75, noise(p * 0.45, q * 0.45, 21)) * step(0.75, 0.4, m.along))
    root = p - 0.6 * (q - top(p))      # the bars of the back run a little way up the fin
    bars = np.max([step(-0.3, 0.3, 1.2 * half - np.abs(root - middle + 0.5 * LEAN)) for middle, half, _ in BARS[:3]], axis=0)
    colour = mix(colour, (112, 72, 52), 0.60 * bars * step(0.55, 0.25, m.along))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.30, 0.22])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.5, 1.0], [(196, 162, 128), (236, 220, 194), (252, 248, 238)]), colour)
    colour *= (1 - 0.15 * step(0.12, 0.0, m.along))[..., None]
    limit = np.interp(m.across, [0.0, 0.18, 0.6, 1.0], [0.98, 0.92, 0.74, 0.78])
    # towards the soft part the notches close, so that both parts are one fin
    limit = np.where(m.cell >= SPINES - 2, np.maximum(limit, 0.92), limit)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft_dorsal(m, p, q, fin):
    """Yellowish with rows of pale dots; at its front the black spot, the mark of the species."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], MEMBRANE)
    colour = rays_of(m, colour, (196, 160, 108), 0.45, branch=1.2)
    colour = dotted(p, q, fin, colour, DOT, range(4, SOFT, 1), (0.24, 0.44, 0.64, 0.82), 0.80)
    root = p - 0.6 * (q - top(p))
    colour = mix(colour, (84, 54, 42), 0.70 * step(-0.3, 0.3, 5.0 - np.abs(root - 60.8)) * step(0.34, 0.16, m.along))
    spot = np.hypot((p - 63.4 - 0.35 * (q - 29.4)) / 2.7, (q - 29.4) / 2.5)
    spot = spot + 0.35 * (noise(p * 0.7, q * 0.7, 33) - 0.5)
    colour = mix(colour, (244, 236, 222), 0.55 * step(1.40, 1.24, spot) * step(62.5, 65.5, p))
    colour = mix(colour, (22, 18, 20), step(1.08, 0.98, spot))
    colour *= (1 - 0.12 * step(0.12, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.014)


def paint_anal(m, p, q, fin):
    """Pale; the third bar of the flank runs out over its front."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(238, 218, 192), (228, 202, 164), (226, 198, 156), (240, 226, 206)])
    colour = rays_of(m, colour, (202, 170, 124), 0.45, branch=1.2)
    colour = mix(colour, (72, 48, 40), 0.85 * step(1.2, -1.2, p - 66.0 - 0.45 * (3.0 - q)) * step(1.05, 0.75, m.along))
    colour = rays_of(m, colour, (236, 220, 196), 0.18, branch=1.2)
    return colour, rounded(m, 0.02)


def paint_caudal(m, p, q, fin):
    """Yellowish beige with fine rows of pale dots and a thin pale edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [CAUDAL_BASE, (212, 180, 130), (218, 190, 142), (208, 176, 126)])
    colour = rays_of(m, colour, (182, 146, 96), 0.45, branch=0.5)
    colour = dotted(p, q, fin, colour, DOT, range(1, 16, 1), (0.26, 0.42, 0.58, 0.74, 0.89), 0.80)
    colour = mix(colour, (236, 220, 184), 0.6 * (m.along > 0.965))
    return colour, rounded(m, 0.012)


def paint_pectoral(m, p, q, fin):
    """A clear fan: strong yellowish rays, the membrane between them open towards the edge."""
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(204, 146, 94), (228, 194, 148), (240, 220, 182), (246, 234, 208)])
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.5, 1.0], [(176, 122, 74), (198, 158, 106), (212, 180, 132)]), 0.70, branch=1.2)
    return colour, rounded(m, 0.09)


def paint_pelvic(m, p, q, fin):
    """Black, with a pale spine in front."""
    colour = ramp(m.along, [0.0, 0.18, 0.4, 1.0], [(150, 116, 92), (62, 48, 44), (30, 26, 30), (24, 22, 28)])
    colour = rays_of(m, colour, (74, 64, 64), 0.50)
    front = paintkit.segment_distance(p, q, *fin.rays[0])[0]
    colour = mix(colour, (214, 200, 186), 0.75 * (front < 0.35))
    return colour, rounded(m, 0.04)


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_soft_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 150, 140)), ("gills", (112, 66, 58))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering just above the ground, the head a little up: the broad pectorals fan in turn, it breathes.
    idle = animkit.Clip(2.8, 36)
    idle.rotate("body", lambda phase: (-4 + 0.6 * animkit.sine(phase, 1, 90), 0.4 * animkit.sine(phase, 1, 0), 0))
    animkit.yaw_wave(idle, [("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * (-8 + 17 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # A short glide: two beats a second of tail stalk and tail, the front stiff, the spines half laid back.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (22 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (12, sign * 34, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 18, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.68, 1))
    dart.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.34 + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 12 * max(0.0, curl(phase))), 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
