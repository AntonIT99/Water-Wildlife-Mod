"""Hilsa (Tenualosa ilisha): model, texture and animations.

    python tools/species/hilsa_shad.py            writes the three asset files
    python tools/species/hilsa_shad.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the tips of
the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the entity's origin,
with the belly at 0.2. Outline and fins are measured on photographs exactly from the side: the body is 28 % of
the length deep, back and belly equally curved, and a little less than half as wide; the head takes up 23 %, the
dorsal fin stands from 40 to 54 %, the small pelvic fins sit below its front part at 42 %, the low anal fin runs
from 62 to 77 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "hilsa_shad"
WIDTH, HEIGHT = 512, 256
DENSITY = 70        # texels per unit: a texel is a little less than a millimetre of fish
EYE_DENSITY = 120
LENGTH = 6.4
AXIS = 1.10         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.215, 1.030, 0.074),
    (0.06, 1.298, 0.960, 0.120),
    (0.18, 1.382, 0.876, 0.178),
    (0.55, 1.505, 0.700, 0.262),
    (0.86, 1.635, 0.560, 0.312),
    (1.28, 1.785, 0.410, 0.360),
    (1.95, 1.945, 0.248, 0.396),
    (2.50, 1.990, 0.200, 0.400),
    (3.00, 1.945, 0.250, 0.384),
    (3.50, 1.835, 0.385, 0.342),
    (4.00, 1.695, 0.545, 0.280),
    (4.50, 1.550, 0.710, 0.208),
    (4.96, 1.410, 0.838, 0.140),
    (5.18, 1.350, 0.872, 0.110),
    (5.40, 1.332, 0.868, 0.082),
])
MOUTH_CORNER = 0.55     # below the rear edge of the eye
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (3.50, 4.96, 5.40)
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. An evenly rounded, compressed oval, whose belly runs out into
# the edge that carries the keel.
BODY_SHAPE = [(0.40, 0.026), (0.73, 0.110), (0.93, 0.260), (1.00, 0.500), (0.85, 0.765), (0.45, 0.930)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.96, 0.300), (1.00, 0.500), (0.90, 0.730), (0.54, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.012, 0.034, 0.042, 0.038, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it falls steeply from the tip of the snout to below the eye."""
    return 1.110 - d * (1.110 - 0.850) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.44 * (m - b), z(d)), (0.46 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides, notch=0.008):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate. `notch` is
    how much higher the edge is in the middle, where the tip of the lower jaw fits in."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), *((x * w, y, z(d)) for x, y in sides), (w, m, z(d)),
                     (0.6 * w, m + 0.3 * notch, z(d)), (0.3 * w, m + 0.8 * notch, z(d)), (0, m + notch, z(d))])


GILL_SWEEP = [1.14, 1.16, 1.23, 1.37, 1.46, 1.42, 1.22, 1.00]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.045), (0.82, 0.200), (0.98, 0.605), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.42, 0.03), (0.76, 0.120), (0.94, 0.27), (1.0, 0.52), (0.88, 0.775), (0.49, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.012)], axis=1)
    # the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.12
    fork[:, 2] += (0.10, 0.15, 0.20, 0.23, 0.23, 0.20, 0.15, 0.10)
    return [
        snout(0.00, [(0.50, 1.207), (0.86, 1.182), (1.0, 1.140)], notch=0.058),
        snout(0.06, [(0.50, 1.284), (0.87, 1.232), (1.0, 1.120)], notch=0.036),
        snout(0.18, [(0.48, 1.362), (0.84, 1.290), (1.0, 1.050)]),
        corner,         # the eye sits on the flat between this ring and the one before
        section([0.92, 0.92, 0.92, 0.94, 0.95, 0.94, 0.86, 0.76], [(0.44, 0.030), (0.79, 0.130), (0.97, 0.300), (1.0, 0.54), (0.88, 0.76), (0.50, 0.93)]),
        gill,
        shoulder,
        section([1.92, 1.92, 1.92, 1.94, 1.96, 1.94, 1.90, 1.82], BODY_SHAPE),
        section(2.50, BODY_SHAPE),
        section(3.00, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.20, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 10, 12, 13
EYE = dict(d=0.420, y=1.140, radius=0.120)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (412, 2), "eye": (2, 172), "jaw": (36, 172), "keel": (90, 172),
          "mouth": (90, 186), "gills": (100, 186), "crease": (110, 186), "cap": (120, 186), "throat": (130, 186),
          "dorsal": (320, 172), "anal": (150, 188), "pectoral": (420, 116), "pelvic": (420, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL = (2.60, 3.46)
ANAL = (3.98, 4.94)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A single short dorsal fin: a triangle with a hollow rear edge.
    dorsal = lean(np.linspace(*DORSAL, 17), [0.24, 0.48, 0.69, 0.735, 0.680, 0.60, 0.525, 0.455, 0.395, 0.345, 0.305, 0.275, 0.25, 0.235, 0.225, 0.225, 0.235], np.linspace(46, 66, 17))
    # A long, low anal fin, highest in front.
    anal = lean(np.linspace(*ANAL, 19), [0.09, 0.16, 0.205, 0.200, 0.185, 0.17, 0.158, 0.147, 0.138, 0.130, 0.124, 0.118, 0.114, 0.110, 0.108, 0.108, 0.11, 0.115, 0.125], np.linspace(40, 62, 19), down=True)

    # Tail fin: deeply forked, with pointed lobes.
    spread = np.linspace(-1, 1, 23)
    reach = np.interp(np.abs(spread), [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0.21, 0.29, 0.45, 0.67, 0.92, 1.04, 1.16])
    angle = np.radians(39 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((5.43, AXIS + 0.211 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.85, 1], [0.32, 0.52, 0.72, 0.89, 0.97, 0.94])
        a = np.radians(-5 + 9 * t)
        base = np.array([0.03 * t, 0.085 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, 7), [(0.47, 0.090), (0.495, 0.055), (0.47, 0.015), (0.41, -0.025), (0.35, -0.055), (0.29, -0.080), (0.23, -0.095)])]
    return {
        "dorsal": Fin(dorsal, [0, 3, 8, 16], embed=0.09),
        "anal": Fin(anal, [0, 2, 9, 18], embed=0.10),
        "caudal": Fin(caudal, [0, 3, 6, 11, 16, 19, 22], embed=0.10),
        "pectoral": Fin(pectoral, [0, 5, 10], embed=0.08),
        "pelvic": Fin(pelvic, [0, 6], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.246, 0.560, z(1.47)])
PECTORAL_ALONG = unit([0.31, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.22, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.115, 0.275, z(2.70)])
PELVIC_ALONG = unit([0.16, -0.15, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, -0.60, 0]), PELVIC_ALONG))
# The keel of scutes: a low sheet below the belly, from the throat to the anal fin, with teeth cut out of it.
KEEL_DEPTH, KEEL_ROOT, SCUTE = 0.045, 0.045, 7 / DENSITY
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(2.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.830, z(0.59)))
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL[1])) - 0.04, z(DORSAL[1])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[1])) + 0.04, z(ANAL[1])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, 0.2), island="mouth")
        elif i == GILL_RING:                    # the step under the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 6 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 4)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], min(j, 4), 0, loft.girth[0][min(j, 4)]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.17), (FIRST_TAIL, tail, 0.11), (FIRST_CAUDAL, caudal, 0.07)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end = loft.rings[FIRST_CAUDAL] - (0, 0, 0.008)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("cap"), outward=(0, 0, 1), island="cap")

    # Lower jaw: a wedge of its own. Its tip is highest in the middle and closes the notch in the middle of the upper jaw.
    def jaw_ring(d, scale=1.0, tongue=0.04):
        lip, *below = chin_points(d, scale)
        drop = 0.004 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.012, tongue=-0.054), jaw_ring(0.18, 1.03), jaw_ring(MOUTH_CORNER + 0.012, 1.02)], DENSITY, anchor=1)  # a hair wider than the head: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], max(j, 1), 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 2), (CORNER_RING, 2), (CORNER_RING, 3), (CORNER_RING - 1, 3))])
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
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.026) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The keel follows the middle of the belly from ring to ring.
    line = [(ring[7, 2] + LENGTH / 2, ring[7, 1]) for ring in loft.rings[GILL_RING + 1:FIRST_TAIL]]
    ds, ys = (np.array(values) for values in zip(*line))
    stops = [(body, [ds[0], *ds[1:FIRST_REAR - GILL_RING]]), (rear, [JOINTS[0], ANAL[0] + 0.06])]
    left, high = LAYOUT["keel"]
    for mesh, places in stops:
        for a, b in zip(places, places[1:]):
            corners = [(a, KEEL_ROOT), (b, KEEL_ROOT), (b, -KEEL_DEPTH), (a, -KEEL_DEPTH)]
            mesh.add([(0, float(np.interp(d, ds, ys)) + h, z(d)) for d, h in corners], [(left + (d - ds[0]) * DENSITY, high + (KEEL_ROOT - h) * DENSITY) for d, h in corners],
                     outward=(-1, 0, 0), island="keel", attrs=[(d, h) for d, h in corners])

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0095)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter: cool where it mirrors the water, with sheens of gold and purplish pink over it.

# The edge between the blue-green back and the silver flank: height at each length.
EDGE = [(0.00, 1.235), (0.40, 1.405), (0.80, 1.520), (1.28, 1.620), (1.95, 1.725), (2.50, 1.755), (3.00, 1.710), (3.50, 1.605), (4.00, 1.480), (4.96, 1.275), (5.40, 1.215)]
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in units.
BACK = ([0.00, 0.06, 0.13, 0.22, 0.36], [(142, 162, 166), (94, 122, 132), (62, 92, 106), (44, 72, 88), (38, 62, 78)])
FLANK = ([0.00, 0.07, 0.16, 0.30, 0.55, 0.90, 1.20, 1.50],
         [(176, 194, 198), (200, 214, 218), (226, 234, 236), (244, 246, 246), (246, 246, 252), (242, 248, 255), (247, 251, 255), (253, 254, 255)])
SCALE = (6.0, 6.0)  # texels: large, regular scales, about 45 along the body as on the real fish
# d, y, half length, half height, strength: the blotch behind the gill opening and what is left of a young one's row of spots
BLOTCHES = [(1.560, 1.440, 0.085, 0.130, 0.74), (2.05, 1.475, 0.045, 0.050, 0.34), (2.50, 1.480, 0.045, 0.050, 0.28), (2.95, 1.445, 0.042, 0.047, 0.23), (3.40, 1.385, 0.040, 0.044, 0.18)]


def edge(d):
    return np.interp(d, *zip(*EDGE))


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Large scales in rows along the fish. Each has nearly one tone, which it takes from its middle, so the
    # edge of the back follows the scales.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    # The rear end of a scale is round: at its corners the next one shows.
    column = np.floor(along)
    column += (np.abs(rows - row - 0.5) > 0.35) * (along % 1 > 1 - 1.01 / SCALE[0])
    cx, cy = along - column, rows - row
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    above = y - edge(d)
    whole = np.where(mask[mid_y, mid_x], above[mid_y, mid_x], above)
    above = 0.45 * above + 0.55 * whole

    dark = above > 0
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(-above, *FLANK))
    # a tinge of green over the back, in large soft patches
    colour = np.where(dark[..., None], mix(colour, (48, 96, 92), 0.40 * step(0.35, 0.75, noise(d * 1.5, t * 6, 9))), colour)

    scaled = step(0.985, 0.92, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.01 / SCALE[0] - (np.abs(cy - 0.5) > 0.35) / SCALE[0]).astype(float)
    shine = (cx > 0.30) * (cx < 0.75) * (np.abs(cy - 0.5) < 0.35)
    upper = step(-0.45, -0.05, above)       # the scales stand out most on the upper flank
    colour *= (1 + scaled * np.where(dark, 0.05 - 0.27 * rim + 0.14 * (chance - 0.5), 0.02 - (0.10 + 0.08 * upper) * rim + 0.06 * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 255, 250), scaled * shine * np.where(dark, 0.09 * chance, 0.38 * chance))
    # sheens on the silver: gold on the front of the upper flank, purplish pink along the middle, strongest behind
    gold = step(0.02, -0.08, above) * step(-0.52, -0.18, above) * step(3.6, 1.8, d) * (0.45 + 0.55 * step(0.30, 0.70, noise(d * 1.4, t * 5, 12)))
    colour = mix(colour, (255, 232, 176), 0.36 * gold)
    pink = step(-0.05, -0.22, above) * step(-0.78, -0.42, above) * np.interp(d, [1.3, 2.2, 3.4, 4.6, 5.2], [0.25, 0.60, 1.0, 0.9, 0.2]) * (0.55 + 0.45 * step(0.30, 0.70, noise(d * 1.1, t * 5, 31)))
    colour = mix(colour, (250, 196, 214), 0.46 * pink)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.84, 0.93, 1.0], [0.94, 1.0, 1.01, 1.02, 1.0, 0.97, 0.97, 1.0])[..., None]
    # The scutes of the keel reach up the belly as a row of narrow plates.
    scutes = (t > 0.935) * (d > 1.25) * (d < ANAL[0])
    colour *= (1 - 0.13 * scutes * ((d / SCUTE) % 1 < 0.20))[..., None]

    # the dark blotch behind the upper gill cover, and one or two hardly visible ones after it
    ragged = 0.55 * (noise(xs * 0.45, ys * 0.45, 17) - 0.5)
    for bd, by, long, high, strength in BLOTCHES:
        reach = np.hypot((d - bd) / long, (y - by) / high) + ragged
        colour = mix(colour, (48, 56, 68), strength * step(1.08, 0.86, reach))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.18 * (t < 0.02) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.12 * (t > 0.980) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((y * 15) % 1 < 0.42) | (noise(y * 18, d * 4, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak) * step(0.02, 0.30, t))
    colour *= (1 - 0.03 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(y * 24), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.25 * behind * (k > 1.8) * (k < 6.2))[..., None]

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (226, 232, 234)
PREOPERCLE = [(0.735, 1.430), (0.800, 1.270), (0.815, 1.080), (0.790, 0.910), (0.720, 0.790), (0.620, 0.735)]  # its edge, from the temple down and forward
MAXILLA_TOP = [(0.10, 1.095), (0.28, 1.010), (0.46, 0.935), (0.60, 0.885)]  # the bone of the upper jaw widens backwards like a paddle
MAXILLA_END = [(0.60, 0.885), (0.640, 0.835), (0.625, 0.785), (0.575, 0.765)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Dusky crown, bright plates below with a golden sheen, flesh-coloured snout. Mottling comes in clusters of 2 x 2
    texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = noise(bd * 7, by * 7, 2)
    above = y - edge(d) + 0.05 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.06, 0.14, 0.26], [(168, 172, 150), (116, 134, 126), (62, 90, 98), (42, 72, 88)])
    plate = ramp(-above, [0.0, 0.08, 0.28, 0.55, 0.90], [(184, 188, 168), (218, 218, 202), (238, 240, 236), (244, 247, 250), (252, 253, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.26, 0.08) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    low, high = PREOPERCLE[-1][1], PREOPERCLE[0][1]
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 0.40) & (y > low - 0.02)
    # gold on the cheek and in the upper half of the gill cover
    gold = np.round(step(0.25, 0.75, noise(bd * 3.5, by * 3.5, 4)) * 3) / 3
    head = mix(head, (250, 222, 140), (0.58 * behind * step(0.85, 1.35, y) + 0.40 * cheek * step(0.8, 1.1, y)) * (0.35 + 0.65 * gold) * step(0.02, -0.16, above))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.13 * cheek * step(0.10, 0.016, line) - 0.08 * behind * step(0.10, 0.02, line))[..., None]
    crease = (y < high - 0.02) & silver
    head = mix(head, (118, 126, 124), 0.62 * (line < 0.0125) * crease)
    head = mix(head, (255, 253, 240), 0.55 * (line > 0.0125) * (line < 0.032) * behind * crease)
    # The gill cover is smooth, without the ridges of the European shads: it only mirrors, in one broad soft patch.
    mirror = np.hypot((bd - 1.12) / 0.22, (by - 1.12) / 0.24)
    head = mix(head, (255, 255, 252), 0.55 * behind * step(1.0, 0.45, mirror))
    # a breath of rose where cheek and gill cover meet
    head = mix(head, (248, 206, 206), 0.38 * silver * step(0.13, 0.03, line) * (y < 1.25) * (line > 0.0125))
    # rays of the gill membrane under the throat
    head *= (1 - 0.08 * (t > 0.86) * (t < 0.98) * (d > 0.62) * ((t * 24) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (252, 252, 246), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.08, ring) * (k > 2.8) * (k < 6.4) * silver)
    head = mix(head, (80, 90, 98), 0.62 * (ring > GILL_RING - 0.045) * (k > 2.4) * step(6.4, 5.4, k))

    # The snout is flesh-coloured with a dusky top; below it the pale bone of the upper jaw reaches back under the eye.
    snout_flesh = step(0.36, 0.14, d) * step(0.14, 0.02, above)
    head = mix(head, (226, 188, 172), 0.62 * snout_flesh)
    head = mix(head, (74, 88, 94), 0.55 * step(0.10, 0.0, d) * (k < 1.6))
    line_top, _ = paintkit.polyline_distance(d, y, MAXILLA_TOP)
    line_end, _ = paintkit.polyline_distance(d, y, MAXILLA_END)
    top_y = np.interp(d, *zip(*MAXILLA_TOP))
    bone = (y < top_y) & (d > 0.10) & (d < 0.64 - 0.5 * np.maximum(0.83 - y, 0)) & (y > 0.765) & (k < 6)
    head = mix(head, (246, 246, 236), 0.60 * bone)
    head = mix(head, (118, 132, 134), 0.42 * np.maximum((line_top < 0.0125) * (d > 0.12), line_end < 0.0125))
    head = mix(head, (72, 84, 92), 0.75 * (d < MOUTH_CORNER) * (y < mouth(d) + 0.016) * (k < WIDEST + 0.1))
    head = mix(head, (20, 34, 42), 0.80 * (np.hypot((d - 0.190) / 1.3, y - 1.235) < 0.020))  # nostril
    # The eye sits in a shallow ring, and clear fatty lids lie over the skin before and behind it.
    head = mix(head, (120, 120, 112), 0.45 * (socket < 1.10))
    lid = np.hypot((d - EYE["d"] - 0.01) / 1.55, y - EYE["y"]) / EYE["radius"]
    head = mix(head, (226, 234, 226), 0.38 * (socket >= 1.10) * (lid < 1.05) * silver)
    head *= (1 - 0.14 * (np.abs(lid - 1.09) < 0.055) * (socket > 1.15) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: flesh-coloured at its tip, silver below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(168, 180, 180), (214, 222, 224), (230, 236, 240), (244, 248, 251), (252, 253, 253)])
    colour = mix(colour, (158, 134, 128), 0.80 * step(0.16, 0.03, d + 0.02 * (k - 1)))
    colour *= (1 + 0.05 * (noise(d * 12, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (100, 112, 118), 0.55 * (k < 1.16) * (d > 0.12))


def paint_eye(attrs):
    """A large eye: iris of pale copper and gold, a round black pupil, one highlight. The fatty lids veil
    its front and rear edge."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.9, -0.2, 0.4, 0.9], [(246, 236, 212), (244, 224, 178), (234, 198, 134), (156, 130, 100)])
    colour = mix(colour, (250, 204, 120), 0.7 * (radius < 0.64))
    colour = mix(colour, (208, 206, 192), 0.45 * (np.abs(a) / size > 0.74))
    colour = np.where((radius < 0.52)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.93)[..., None], (88, 100, 104), colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0140)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def paint_keel(attrs):
    """Scutes one behind the other, each running out into a point that looks backwards."""
    d, h = attrs[..., 0], attrs[..., 1]
    phase = (d / SCUTE) % 1
    colour = ramp(phase, [0.0, 0.2, 0.6, 1.0], [(176, 186, 194), (226, 232, 238), (250, 251, 253), (236, 240, 244)])
    grown = step(1.05, 1.60, d) * 0.6 + 0.4
    return colour, h > -(0.012 + (KEEL_DEPTH - 0.012) * phase * grown)


RAY = 0.0074    # half the thickness of a fin ray


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, RAY, strength, branch=0.6)
    if leading is not None:
        colour = mix(colour, leading, 0.75 * (m.position < 0.07))
    keep = m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))
    return colour, keep | (m.ray < RAY)


def paint_dorsal(m):
    """Almost clear, dusky along its edge and tip."""
    colour, keep = sheet(m, ([0.0, 0.5, 0.85, 1.0], [(188, 200, 202), (228, 234, 234), (210, 218, 220), (140, 152, 158)]), (166, 178, 182), 0.50, leading=(134, 148, 154))
    return mix(colour, (84, 98, 106), 0.50 * step(0.60, 0.95, m.along) * step(0.45, 0.15, m.position)), keep


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(236, 240, 242), (222, 228, 228), (206, 214, 214)]), (168, 178, 180), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(188, 194, 194), (176, 182, 182), (160, 168, 170)]), (142, 152, 154), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(255, 246, 240), (246, 242, 238), (222, 226, 226)]), (196, 200, 198), 0.6, leading=(172, 178, 178), seed=10)


def paint_caudal(m):
    """Pale grey, with a dusky edge along the fork, on the tips and along both margins."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.82, 1.0], [CAUDAL_BASE, (228, 234, 234), (206, 214, 216), (112, 124, 132), (56, 68, 78)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (124, 134, 138), RAY, 0.45, branch=0.45)
    colour = mix(colour, (72, 86, 94), 0.70 * step(0.84, 0.92, outer) * np.where(m.inside, step(0.05, 0.35, m.along), 1))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < RAY)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    skin = mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (78, 78, 86)), ("gills", (84, 92, 100)), ("cap", (120, 130, 132)), ("crease", (28, 60, 74)), ("throat", (190, 202, 210))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT & (skin | ~paintkit.grow(SKIN_CUT, 2))  # without the rim that bleeding left around the cuts
    for name, painter in (("eye", paint_eye), ("keel", paint_keel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, shape = painter(attrs)
        colour[mask], alpha[mask] = part[mask], shape[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        q = attrs[..., 1]
        if name == "caudal":    # both lobes from the lower one: FinMap misses a few texels where a row of them runs along a ray
            q = AXIS - np.abs(q - AXIS)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: a hilsa never quite stops, so a light beat keeps running through the tail while the pectoral
    # fins scull in turn.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.6, 105), ("caudal_fin", 5.5, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 11 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.3 lengths a second with a little over two beats. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.46, 16)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.6, 60), ("tail", 8.5, 115), ("caudal_fin", 13.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 7, 0))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 4, 0))
    fold(swim, 0.03, 0.01)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, 0))
        dart.hold(f"pelvic_{side}", "rotation", (8, sign * 9, 0))
    fold(dart, 0.28, 0.07)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.41 - AXIS + 0.45 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.10, 0.04)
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
