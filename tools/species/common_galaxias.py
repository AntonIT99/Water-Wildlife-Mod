"""Common galaxias, inanga or puyen (Galaxias maculatus): model, texture and animations.

    python tools/species/common_galaxias.py            writes the three asset files
    python tools/species/common_galaxias.py --layout   writes a texture that shows the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the tips of
the tail. Lengths `d` behind the snout and heights `h` above the axis of the body are given in percent of the
total length, as measured on photographs of living fish from the side: greatest depth 12 % at the pelvic fins,
eye at 5.6 % and 4 % across, edge of the gill cover at 17 %, pelvic fins at 41 %, the single dorsal fin from 62
to 73 % and the anal fin just behind it, tail stalk 6 %, tail fin only slightly forked, with low skirts of small
rays running forward onto the tail stalk.
The living fish has no scales and is half clear. The texture shows that opaque: amber flesh with the backbone
and the folds of the muscles in it, and the silver skin around the gut.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_galaxias"
WIDTH, HEIGHT = 256, 128
DENSITY = 150       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 250
LENGTH = 1.6
U = LENGTH / 100    # one percent of the length
AXIS = 10.3         # height of the axis above the ground, so that the tips of the lower fins just reach it


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return (h + AXIS) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.20, -1.30, 0.85),
    (2.6, 2.70, -2.75, 2.30),
    (5.6, 3.70, -3.65, 3.05),
    (9.0, 4.65, -4.55, 3.80),
    (16.5, 5.60, -5.30, 4.55),
    (27.0, 5.85, -5.75, 4.85),
    (41.0, 5.75, -5.95, 4.80),
    (54.0, 5.20, -5.50, 4.25),
    (62.5, 4.65, -4.90, 3.60),
    (70.0, 3.75, -3.95, 2.85),
    (78.0, 3.05, -3.10, 2.00),
    (87.5, 2.90, -2.90, 1.20),
])
MOUTH_CORNER = 2.6
JOINTS = (54.0, 78.0, 87.5)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The trunk is nearly a tube. Its widest point lies low, because what
# hangs below it gets no light from above, and there the silver of the gut has to shine.
BODY_SHAPE = [(0.46, 0.045), (0.83, 0.215), (1.00, 0.610), (0.87, 0.835), (0.47, 0.965)]
TAIL_SHAPE = [(0.70, 0.110), (0.70, 0.110), (1.00, 0.500), (0.70, 0.890), (0.70, 0.890)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there; on the snout it is the lip
STEP = (0.0, 0.0, 0.0045, 0.0085, 0.0070, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: at the tip of the snout, slanting down towards the eye."""
    return -0.15 - d * 1.35 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep, as the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side, edge and middle of the lower jaw; at the corner of the mouth they are points of the head."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.84 * w, y(b + 0.42 * (m - b)), z(d)), (0.46 * w, y(b + 0.08 * (m - b)), z(d)), (0, y(b), z(d))]


def swept(ring, back):
    """Moves the points of a ring back by the given lengths, so that the snout is round when seen from the side."""
    return np.array(ring, float) + np.outer(back, (0, 0, U))


def rings():
    d = 0.0
    m, t = mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    snout = swept([(0, y(t), z(d)), (0.55 * half_width(d), y(t - 0.10 * (t - m)), z(d)), (0.93 * half_width(d), y(t - 0.45 * (t - m)), z(d)),
                     (0.98 * half_width(d), y(m), z(d)), middle, middle, middle], [0.70, 0.50, 0.12, 0.0, 0.0, 0.0, 0.0])
    corner = section(MOUTH_CORNER, [(0.52, 0.035), (0.92, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([9.4, 9.4, 9.4, 9.4, 9.0, 7.8, 7.0], [(0.50, 0.040), (0.90, 0.175), (1.0, 0.690), (0.84, 0.870), (0.44, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays flat, for the eye to sit on.
    at = 5.6
    eye = section([at, at, at, at, 5.6, 5.2, 4.8], [(0.52, 0.038), (0.92, 0.17), (1.0, 0.7), (0.85, 0.865), (0.46, 0.965)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (9.4 - MOUTH_CORNER)
    gill = section([14.6, 14.9, 16.0, 17.3, 16.6, 13.6, 11.6], [(0.48, 0.042), (0.86, 0.205), (1.0, 0.625), (0.88, 0.840), (0.47, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a rounded edge between the rays of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(0) + (end[:, 1] - y(0)) * 0.94
    end[:, 2] += np.array([0.3, 1.5, 1.5, 2.2, 1.5, 1.5, 0.3]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([27.0, 27.0, 27.0, 27.0, 27.0, 26.0, 25.0], BODY_SHAPE),
            section(41.0, BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE),
            section(66.0, BODY_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 10, 11
EYE = dict(d=5.75, h=0.35, radius=2.15 * U)
EYE_RIM = 1.12      # the skin around the eye reaches this far; the texture is cut out round there
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 1.16 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (222, 2), "jaw": (222, 32), "mouth": (222, 50), "gills": (232, 50), "chin": (242, 50), "caudal": (2, 72),
          "dorsal": (52, 72), "anal": (100, 72), "pectoral": (150, 72), "pelvic": (186, 72)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 62.0, 72.5
ANAL_START, ANAL_END = 64.0, 75.5


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # Dorsal and anal fin: short at the base, rounded at the tip, the anal fin a little longer and fuller.
    dorsal = between(np.linspace(DORSAL_START, DORSAL_END, 9),
                     [(64.9, 8.4), (66.6, 10.2), (68.5, 11.0), (70.2, 10.9), (71.7, 10.1), (73.0, 8.9), (74.1, 7.5), (75.0, 6.0), (75.7, 4.7)])
    anal = between(np.linspace(ANAL_START, ANAL_END, 10),
                   [(66.7, -8.3), (68.4, -9.8), (70.3, -10.3), (72.2, -10.2), (73.9, -9.7), (75.4, -8.8), (76.7, -7.7), (77.8, -6.5), (78.6, -5.3), (79.2, -4.3)], down=True)

    # Tail fin: broad and slightly forked, with rounded lobes. The outermost rays are the skirts along the tail stalk.
    spread = np.linspace(-1, 1, 15)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 1], [97.2, 97.5, 98.3, 99.3, 100.0, 98.1])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 1], [0, 1.25, 2.65, 4.2, 5.75, 6.35])
    caudal = [((np.interp(s, [0, 0.8, 1], [88.6, 87.6, 84.8]) * U, y(2.75 * np.clip(t * 1.15, -1, 1))), (d * U, y(np.sign(t) * w)))
              for t, s, d, w in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.95, -0.95, 5), [(7.4, 1.5), (8.2, 0.2), (7.4, -1.4), (5.7, -2.5), (3.6, -2.8)])]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.75, -0.75, 4), [(6.0, 1.9), (6.5, 0.5), (5.3, -1.2), (3.5, -2.0)])]
    more = dict(pad=0.007, embed=0.022)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], **more),
        "anal": Fin(anal, [0, 2, 6, 9], **more),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.007, embed=0.028),
        "pectoral": Fin(pectoral, [0, 1, 4], **more),
        "pelvic": Fin(pelvic, [0, 1, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.75 * U, y(-3.5), z(17.9)])
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.70 * U, y(-5.85), z(41.0)])
PELVIC_ALONG = unit([0.26, -0.50, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, y(0), 0))
    body = model.bone("body", "root", (0, y(0), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER + 0.3))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL_START))), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    left = np.array([-1, 1, 1])

    def patch(name):
        a, b = LAYOUT[name]
        return [(a + 1.5, b + 1.5), (a + PATCH - 1.5, b + 1.5), (a + PATCH - 1.5, b + PATCH - 1.5), (a + 1.5, b + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:
            continue                            # the open mouth
        if i == GILL_RING:                      # the step behind the edge of the gill cover, where there is one
            if max(STEP[k], STEP[k + 1]) > 0:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Palate and back of the mouth.
    tip, back = loft.rings[0], loft.rings[1]
    inset = np.array([0.90, 1, 1])
    lip, hinge, floor = tip[3] * inset + (0, 0.003, 0.002), back[3] * inset + (0, 0.003, 0), back[4] * inset
    body.add([lip, lip * left, hinge * left, hinge], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge, hinge * left, floor * left, floor], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # Front of the snout: the upper lip.
    for a, b in ((0, 1), (1, 2), (2, 3)):
        points = [tip[a], tip[b], tip[b] * left, tip[a] * left]
        flat = [loft.flat[0][j] + (0.6, -0.6 * (j == WIDEST)) + corner for j in (a, b, b, a)]
        body.add(points, flat, outward=(0, 0, -1), island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in (a, b, b, a)], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # On the midline nothing opens, so back and belly need one face each.
    for index, mesh, chosen in ((FIRST_REAR, rear, (1, 2, 3, 4, 5)), (FIRST_TAIL, tail, (1, 3, 5)), (FIRST_CAUDAL, caudal, (1, 3, 5))):
        ring, flat, girth = loft.rings[index], loft.flat[index], loft.girth[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.012 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.76, 0.93, 1) + centre - (0, 0, reach)
        ahead = np.array([reach * DENSITY, 0])
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [flat[a] - ahead, flat[a], flat[b], flat[b] - ahead],
                     [(*ring[j], j, index, girth[j]) for j in (a, a, b, b)], side, centre, borrowed=True)
        for k, way in ((1, 1), (POINTS - 2, -1)):
            mesh.add([inner[k], ring[k], ring[k] * left, inner[k] * left], [flat[k] + corner - ahead, flat[k] + corner, flat[k] + corner, flat[k] + corner - ahead],
                     outward=(0, way, 0), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    chin = Loft([swept(chin_points(0.0, 0.96), (0.12, 0.25, 0.75, 1.05)), chin_points(3.0)], DENSITY, anchor=0)
    chin.rings[1] = chin.rings[1] * (1.02, 1, 1) - (0, 0.001, 0)     # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    front, rear_edge = chin.rings
    jaw.add([front[0], front[0] * left, rear_edge[0] * left, rear_edge[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for a, b in ((0, 1), (1, 2), (2, 3)):
        points = [front[a], front[b], front[b] * left, front[a] * left]
        if a == 0:
            jaw.add(points, patch("chin"), outward=(0, 0, -1), island="chin")
        else:
            jaw.add(points, [chin.flat[0][j] + chin_corner + (0.8, 0) for j in (a, b, b, a)], outward=(0, -1, -1), island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low six-sided dome on the flat of the cheek, looking where that face looks. Returns a flat square
    that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, count, turn=0.0):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(count) * 360 / count + turn):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    rim, dome = circle(EYE_RIM * 1.155, -0.001, 6), circle(0.74, 0.0075, 6)
    faces = [[rim[j], rim[(j + 1) % 6], dome[(j + 1) % 6], dome[j]] for j in range(6)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 5, 0))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.005, 4, 45)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. Lengths and
# heights are percent of the length again.

# From the back (0) round to the belly (1). Painted lighter than the living fish looks, because a flank that faces
# east or west shows only half of it.
FLESH = ([0.00, 0.10, 0.20, 0.32, 0.44, 0.54, 0.64, 0.76, 0.88, 1.00],
         [(112, 95, 44), (128, 109, 52), (164, 141, 72), (214, 188, 108), (236, 212, 132), (246, 226, 154), (250, 234, 178), (250, 238, 196), (248, 238, 202), (244, 234, 200)])
SILVER = ([0.44, 0.52, 0.62, 0.84, 1.00], [(244, 236, 200), (248, 246, 232), (250, 253, 253), (254, 255, 253), (250, 248, 238)])
SPOT = (70, 56, 26)


def spots(d, a, pitch, seed, chance, size, stretch):
    """Strength 0..1 of small irregular flecks, one at most in each cell of a jittered grid. `a` runs round the girth.
    `chance` gives the share of cells with a fleck for the place of its middle, `stretch` how much taller than long it is."""
    strength = np.zeros(np.shape(d))
    column, row = np.floor(d / pitch), np.floor(a / pitch)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            c, r = column + i, row + j
            mid_d = (c + 0.5 + 0.7 * (paintkit.cell_random(c, r, seed) - 0.5) + 0.5 * (r % 2 - 0.5)) * pitch
            mid_a = (r + 0.5 + 0.7 * (paintkit.cell_random(c, r, seed + 1) - 0.5)) * pitch
            radius = size * (0.65 + 0.7 * paintkit.cell_random(c, r, seed + 2))
            there = paintkit.cell_random(c, r, seed + 3) < chance(mid_d, mid_a)
            far = np.hypot((d - mid_d) * stretch, a - mid_a) / radius
            strength = np.maximum(strength, there * step(1.15, 0.80, far))
    return strength


def paint_skin(mask, attrs):
    x, v, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / U, v / U - AXIS
    depth = np.maximum(top(d) - bot(d), 1.0)
    a = t * 1.32 * depth                        # percent of the length round the girth from the back
    colour = ramp(t + 0.035 * (noise(d * 0.28, t * 5, 21) - 0.5), *FLESH)
    colour *= (1 + 0.06 * (noise(d * 0.5, t * 9, 1) - 0.5))[..., None]

    # The muscles shine through as folds, open towards the head: pale lines, one to each vertebra.
    line = 0.10 - 0.010 * (d - 20) / 70          # height of the lateral line
    fold = ((d - np.abs(h - line) * 0.62) / 2.15) % 1.0
    flank = step(0.14, 0.24, t) * step(17.5, 20, d) * step(87, 84, d)
    colour *= (1 - 0.075 * flank * (fold < 0.32) * step(0.92, 0.80, t))[..., None]
    colour = mix(colour, (252, 236, 176), 0.11 * flank * (fold > 0.70) * step(0.92, 0.80, t))

    # Silver skin around the gut: a bright gleam from the gill cover to the vent, thinning to a point behind.
    reach = np.interp(d, [15.0, 24.0, 44.0, 56.0, 64.0], [0.475, 0.480, 0.545, 0.68, 0.97])
    gut = step(reach - 0.035, reach + 0.045, t + 0.03 * (noise(d * 0.7, 3, 5) - 0.5)) * step(65.0, 60.0, d) * step(12.0, 15.0, d)
    silver = ramp(t, *SILVER)
    silver *= (1 - 0.055 * (fold < 0.30) * step(0.90, 0.78, t))[..., None]
    colour = mix(colour, silver, 0.94 * gut)
    # its brightest streak, broken where the skin folds
    streak = np.exp(-((t - reach - 0.115) / 0.040) ** 2) * step(17, 20, d) * step(58, 50, d)
    colour = mix(colour, (255, 255, 255), 0.75 * streak)
    # The dark lining of the gut shows above it as a row of small dots.
    row = np.exp(-((t - reach + 0.012) / 0.020) ** 2) * step(24, 28, d) * step(63, 58, d)
    colour = mix(colour, (120, 98, 62), 0.42 * row * ((d / 1.30) % 1.0 < 0.55))

    # The backbone and the lateral line: a fine reddish-brown thread.
    thread = step(0.52, 0.24, np.abs(h - line)) * step(17.5, 20, d) * step(88, 86, d)
    colour = mix(colour, (134, 92, 50), 0.60 * thread * (0.75 + 0.25 * ((d / 1.075) % 1.0 < 0.5)))

    # Flecks and blotches, dense on the back and thinning out downwards; the lowest sit just under the lateral line.
    size = np.interp(d, [17, 30, 80, 88], [0.45, 0.66, 0.62, 0.45])
    big = spots(d + 0.5 * noise(d * 1.4, a * 1.4, 43), a, 2.0, 41, lambda dd, aa: np.interp(aa, [0, 2, 5.5, 8.0, 9.4], [0.70, 0.68, 0.40, 0.16, 0.0]), size, 1.45)
    fine = spots(d, a, 1.05, 57, lambda dd, aa: np.interp(aa, [0, 5.5, 9.5, 12.0], [0.46, 0.40, 0.14, 0.0]), 0.34, 1.0)
    fade = step(15.0, 19.0, d) * step(89.0, 86.0, d)
    colour = mix(colour, SPOT, fade * np.maximum(0.46 * big, 0.36 * fine) * np.interp(t, [0, 0.2, 0.6], [0.78, 1.0, 0.80]))

    # A golden glow on the shoulder.
    colour = mix(colour, (250, 212, 84), 0.55 * np.exp(-((d - 20.5) / 2.6) ** 2 - ((h + 1.4) / 1.5) ** 2))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.20, 0.45, 0.70, 0.90, 1.0], [0.92, 0.97, 1.03, 1.03, 1.0, 0.97, 0.98])[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.30 * step(GILL_RING + 1.13, GILL_RING + 1.01, ring) * step(1.6, 2.1, k) * step(5.0, 4.3, k))[..., None]
    # the dark bar where the rays of the tail fin begin
    colour = mix(colour, (96, 70, 36), 0.50 * step(FIRST_CAUDAL - 0.02, FIRST_CAUDAL + 0.06, ring) * step(FIRST_CAUDAL + 0.75, FIRST_CAUDAL + 0.45, ring))
    colour = mix(colour, (170, 142, 84), 0.85 * step(FIRST_CAUDAL + 0.30, FIRST_CAUDAL + 0.60, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, h, k, ring, t), colour)


def paint_head(d, h, k, ring, t):
    """Olive crown, clear snout, silver gill cover with gold and the red of the gills shining through."""
    head = ramp(t + 0.03 * (noise(d * 0.6, t * 6, 12) - 0.5), [0.0, 0.14, 0.28, 0.40, 0.54, 0.68, 1.0],
                [(110, 92, 42), (124, 104, 50), (158, 134, 68), (198, 174, 102), (230, 214, 156), (246, 242, 218), (250, 248, 238)])
    # Two dark flecks of the brain on the crown, and dots on the snout.
    head = mix(head, (66, 50, 24), 0.55 * step(1.2, 0.8, np.hypot((d - 9.6) / 1.5, (t - 0.10) / 0.085)))
    head = mix(head, SPOT, 0.45 * spots(d, t * 9, 1.35, 71, lambda dd, aa: np.interp(aa, [0, 3.6, 5.0], [0.55, 0.35, 0.0]), 0.42, 1.0))
    side = step(1.7, 2.1, k) * step(5.1, 4.6, k)
    behind = d - np.interp(h, [-4.5, -3.0, -1.0, 1.5, 3.0], [8.4, 10.0, 10.7, 10.6, 9.6])       # behind the edge of the cheek
    high = np.interp(d, [10.4, 12.5, 15.0, 17.3], [1.9, 2.6, 2.4, 1.1])                         # upper edge of the gill cover
    plate = step(-0.1, 0.35, behind) * step(high + 0.45, high - 0.75, h)
    head = mix(head, (252, 246, 224), 0.78 * plate)
    head = mix(head, (250, 208, 92), 0.74 * plate * np.exp(-((d - 13.2) / 2.2) ** 2 - ((h - 0.8) / 1.0) ** 2))
    head = mix(head, (226, 140, 112), 0.46 * plate * np.exp(-((d - 12.4) / 1.5) ** 2 - ((h + 1.5) / 0.8) ** 2))
    # Relief: the crease behind the cheek, the light rim of the gill cover and its dark edge.
    head *= (1 - 0.26 * side * step(0.48, 0.20, np.abs(behind + 0.05)) * step(2.7, 1.8, h))[..., None]
    rim = GILL_RING - ring
    head = mix(head, (255, 253, 240), 0.55 * side * plate * step(0.27, 0.20, rim) * step(0.09, 0.14, rim))
    head = mix(head, (128, 96, 56), 0.50 * side * step(0.10, 0.05, rim))
    # The upper lip, and the line of the mouth along the last row above the jaw.
    above = h - mouth(d)
    head = mix(head, (214, 192, 130), 0.55 * (d < MOUTH_CORNER + 0.3) * step(1.0, 0.7, above) * (above > 0))
    head = mix(head, (92, 66, 38), 0.80 * (d > 0.35) * (d < MOUTH_CORNER + 0.55) * step(0.50, 0.38, np.abs(above - 0.10)))
    # nostril
    return mix(head, (58, 44, 24), 0.75 * (np.hypot(d - 2.55, h - 1.35) < 0.36))


def paint_jaw(attrs):
    """Pale and clear, with a dusky lip."""
    k = attrs[..., 3]
    return ramp(k, [0.0, 0.35, 1.0, 3.0], [(206, 184, 128), (232, 216, 168), (246, 240, 214), (250, 248, 236)])


def paint_eye(attrs):
    """A bright silver iris with a breath of gold above, a large black pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.45, 0.95], [(255, 255, 250), (250, 250, 238), (236, 222, 164), (188, 162, 92)])
    colour = mix(colour, (86, 70, 38), 0.78 * step(0.86, 0.98, radius))
    colour = np.where((radius < 0.52)[..., None], (12, 13, 16), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.13)[..., None], (244, 248, 248), colour)
    return colour, radius <= EYE_RIM


THIN = 0.0034       # half the thickness of a drawn ray


def cut(m, dip=0.04):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along >= -0.12) & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def paint_fin(seed, shades, ray, strength, root=0.0):
    """Clear membrane, painted pale and warm, with fine darker rays."""
    def painter(m):
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], shades)
        colour *= (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
        return mix(colour, ray, strength * (m.ray < THIN) * step(1.05, 0.75, m.along) * (m.along >= root)), cut(m)
    return painter


def paint_caudal(m):
    """Like the other fins, amber where the rays begin; the low skirts along the tail stalk are plain."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(204, 170, 96), (228, 202, 130), (242, 226, 168), (246, 236, 194)])
    colour = mix(colour, (158, 126, 66), 0.42 * (m.ray < THIN) * step(1.0, 0.7, m.along))
    return colour, cut(m, 0.02)


PAINTERS = {"dorsal": paint_fin(7, [(200, 174, 102), (226, 204, 138), (240, 226, 172), (244, 234, 190)], (136, 108, 54), 0.42),
            "anal": paint_fin(11, [(220, 200, 138), (232, 216, 160), (240, 228, 184), (244, 236, 202)], (170, 140, 78), 0.38),
            "pectoral": paint_fin(14, [(190, 166, 104), (200, 180, 122), (206, 192, 142), (210, 198, 156)], (142, 114, 62), 0.34, 0.25),
            "pelvic": paint_fin(12, [(208, 190, 136), (210, 194, 144), (214, 200, 156), (216, 206, 168)], (150, 122, 68), 0.34, 0.25),
            "caudal": paint_caudal}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 132, 112)), ("gills", (128, 92, 58)), ("chin", (168, 152, 108))):
        a, b = LAYOUT[name]
        colour[b:b + PATCH, a:a + PATCH], alpha[b:b + PATCH, a:a + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.minimum(colour, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(attrs))]
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        painted.append((mask, *painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))))
    for mask, part_colour, part_alpha in painted:
        colour[mask], alpha[mask] = part_colour[mask], part_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering in the shoal: the pectoral fins scull in turn, the tail sways.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 3.0, 55), ("tail", 4.6, 110), ("caudal_fin", 6.5, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 15 * animkit.sine(phase, 4, l)), s * 9 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, three beats a second: so slender a fish bends far forward, and its head answers the tail.
    swim = animkit.Clip(0.3333, 12)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 8.0, 50), ("tail", 12.5, 108), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 4 * animkit.sine(phase, 1, l)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    clips["swim"] = swim

    # Fleeing, a good six beats a second: dorsal fin folded, paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.4, 0), ("rear", 13.0, 50), ("tail", 18.0, 106), ("caudal_fin", 19.0, 162)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, 0))
    dart.hold("dorsal_fin_2", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.012, 0))
    dart.hold("anal_fin", "rotation", (16, 0, 0)).hold("anal_fin", "position", (0, 0.008, 0))
    clips["dart"] = dart

    # Out of the water, lying on its side: two bursts in which head and tail curl up and slap back, then a pause.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = 4.9 * U - y(0)       # lying on its flank
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 10), ("rear", -20), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        print("eye", EYE_SIZE, {name: tuple(fin.size(DENSITY)) for name, fin in fin_parts.items()})
        for part in sorted({face.island for face in fish.faces()}):
            uvs = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, uvs.min(axis=0).round(1), uvs.max(axis=0).round(1))
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
