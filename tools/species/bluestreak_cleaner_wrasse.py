"""Bluestreak cleaner wrasse (Labroides dimidiatus): model, texture and animations.

    python tools/species/bluestreak_cleaner_wrasse.py            writes the three asset files
    python tools/species/bluestreak_cleaner_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the end of the
tail fin. Lengths `d` behind the snout and heights `h` above the axis of the body are given in percent of the total
length, as measured on photographs of living fish from the side and of one in the hand: greatest depth 17 %, eye at
10.5 % and 4 % across, edge of the gill cover at 25 %, one long low dorsal fin from 27 to 70 %, anal fin from 43 to
72 %, tail stalk 11 %, tail fin cut straight. Fin counts are the usual ones of the species (D IX,11; A III,10).
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bluestreak_cleaner_wrasse"
WIDTH, HEIGHT = 256, 128
DENSITY = 160       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 250
LENGTH = 1.44
U = LENGTH / 100    # one percent of the length
AXIS = 22.3         # height of the axis above the ground, so that the belly is at 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return (h + AXIS) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.75, -1.45, 1.05),
    (1.5, 1.60, -2.00, 1.55),
    (3.0, 2.45, -2.70, 2.00),
    (6.0, 4.00, -3.90, 2.80),
    (10.5, 5.75, -5.40, 3.75),
    (16.0, 7.25, -6.75, 4.50),
    (24.0, 8.35, -7.90, 5.10),
    (36.0, 8.70, -8.40, 5.30),
    (52.0, 7.95, -7.85, 4.75),
    (60.0, 7.20, -7.20, 4.10),
    (70.0, 6.30, -6.30, 3.10),
    (78.0, 5.65, -5.70, 2.30),
    (87.5, 5.50, -5.55, 1.35),
])
MOUTH_CORNER = 3.0
JOINTS = (52.0, 78.0, 87.5)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. A cigar, slightly compressed. Its widest point lies low, because what
# hangs below it gets no light from above, and there the fish has to shine.
BODY_SHAPE = [(0.52, 0.045), (0.89, 0.195), (1.00, 0.600), (0.87, 0.830), (0.48, 0.966)]
TAIL_SHAPE = [(0.52, 0.055), (0.90, 0.205), (1.00, 0.680), (0.88, 0.870), (0.52, 0.965)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there; on the snout it is the lip
STEP = (0.0, 0.0, 0.0045, 0.0085, 0.0080, 0.0050, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, nearly level."""
    return -0.45 - d * 0.35 / MOUTH_CORNER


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
    # Thick lips: the snout ends blunt.
    snout = swept([(0, y(t), z(d)), (0.60 * half_width(d), y(t - 0.12 * (t - m)), z(d)), (0.96 * half_width(d), y(t - 0.45 * (t - m)), z(d)),
                     (1.0 * half_width(d), y(m), z(d)), middle, middle, middle], [0.55, 0.40, 0.12, 0.0, 0.0, 0.0, 0.0])
    corner = section(MOUTH_CORNER, [(0.52, 0.035), (0.92, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([16.5, 16.5, 16.5, 16.5, 16.0, 14.5, 13.5], [(0.52, 0.042), (0.90, 0.165), (1.0, 0.660), (0.85, 0.850), (0.46, 0.968)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays flat, for the eye to sit on.
    at = 9.0
    eye = section([at, at, at, at, 9.0, 8.5, 8.0], [(0.52, 0.038), (0.92, 0.16), (1.0, 0.66), (0.85, 0.850), (0.46, 0.965)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (16.5 - MOUTH_CORNER)
    gill = section([23.0, 23.2, 24.2, 25.6, 24.8, 22.0, 20.0], [(0.52, 0.045), (0.89, 0.190), (1.0, 0.600), (0.87, 0.820), (0.47, 0.964)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a rounded edge between the rays of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(0) + (end[:, 1] - y(0)) * 0.97
    end[:, 2] += np.array([1.0, 1.6, 2.4, 2.9, 2.4, 1.6, 1.0]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([38.0, 38.0, 38.0, 38.0, 38.0, 37.5, 37.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE),
            section(65.0, BODY_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10
EYE = dict(d=10.3, h=0.85, radius=1.95 * U)
EYE_RIM = 1.12      # the skin around the eye reaches this far; the texture is cut out round there
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 1.16 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (222, 2), "jaw": (222, 32), "mouth": (222, 54), "gills": (232, 54), "gills_dark": (222, 62), "chin": (242, 54), "caudal": (2, 70),
          "dorsal_1": (46, 70), "dorsal_2": (120, 70), "anal": (46, 92), "pectoral": (182, 70), "pelvic": (182, 104)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 27.0, 70.0, 43.5, 72.0
DORSAL_RAYS, DORSAL_SPLIT = 20, 11      # the ray that ends the front part of the fin and begins the rear part


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        h, way = (bot(d), -1) if down else (top(d), 1)
        rays.append(((float(d * U), float(y(h))), (float((d + length * np.sin(angle)) * U), float(y(h + way * length * np.cos(angle))))))
    return rays


def dorsal_rays():
    bases = np.concatenate([np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1), np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    number = np.arange(DORSAL_RAYS)
    return lean(bases, np.interp(number, [0, 1, 3, 9, 13, 16, 19], [2.0, 3.0, 3.7, 4.7, 5.7, 5.8, 4.6]), np.interp(number, [0, 9, 19], [46, 48, 60]))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    dorsal = dorsal_rays()
    number = np.arange(13)
    anal = lean(np.linspace(ANAL_START, ANAL_END, 13), np.interp(number, [0, 1, 3, 6, 10, 12], [2.2, 3.8, 5.8, 6.0, 5.4, 4.4]), np.interp(number, [0, 12], [44, 60]), down=True)

    # Tail fin: a short fan, cut straight, with corners that are only a little rounded.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.5, 0.86, 1.0], [99.4, 99.7, 100.0, 98.9])
    caudal = [((88.3 * U, y(5.2 * t)), (tip * U, y(8.2 * np.sign(t) * np.abs(t) ** 0.95))) for t, tip in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [6.5, 9.0, 11.4, 12.9, 13.2, 12.2]), np.radians(-3 + 25 * t)
        base = np.array([0.3 * t, 1.6 * t])
        pectoral.append((tuple(base * U), tuple((base + length * np.array([np.cos(angle), np.sin(angle)])) * U)))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.85, -0.85, 5), [(7.0, 1.9), (7.6, 0.8), (6.8, -0.5), (5.4, -1.4), (3.9, -1.9)])]
    more = dict(pad=0.008, embed=0.022)
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 3, 7, DORSAL_SPLIT], **more),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 5, 8], **more),
        "anal": Fin(anal, [0, 3, 8, 12], **more),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], pad=0.008, embed=0.030),
        "pectoral": Fin(pectoral, [0, 4, 8], **more),
        "pelvic": Fin(pelvic, [0, 2, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.75 * U, y(-1.9), z(26.6)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.46, -0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.6 * U, y(-7.7), z(29.5)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.26, 0.92], [0.80, 0.60, 0.0])
# The fins fold by shrinking towards a pivot at the hind end of their base, so that they sink into the body and never lift off it.
DORSAL_1_PIVOT = (0, float(y(7.9)), z(40.0))
DORSAL_2_PIVOT = (0, float(y(top(DORSAL_END) - 0.8)), z(DORSAL_END))
ANAL_PIVOT = (0, float(y(bot(ANAL_END) + 0.8)), z(ANAL_END))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, y(0), 0))
    body = model.bone("body", "root", (0, y(0), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER + 0.3))))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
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
                name = "gills_dark" if k == 2 else "gills"      # where the stripe crosses it
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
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
            seen = flat[0 if way > 0 else POINTS - 1] + corner + (0, 0.6 * way)      # the dark line of the back, not the pale band beside it
            mesh.add([inner[k], ring[k], ring[k] * left, inner[k] * left], [seen - ahead, seen, seen, seen - ahead],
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
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(-1 if name == "pectoral" else 0.2, 0.2 if name == "pectoral" else 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.013)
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
# heights are percent of the length again. Flanks are painted lighter than they look alive, because the game
# lights those that face east or west only by half.

BLACK = (23, 22, 34)
# Lower and upper edge of the black stripe: narrow on the head, over most of the tail.
STRIPE = ([0.0, 3.0, 7.0, 10.5, 16.0, 25.0, 36.0, 52.0, 68.0, 80.0, 88.0, 100.0],
          [-0.55, -0.75, -0.80, -0.70, -0.20, 0.75, 0.75, -0.55, -2.35, -3.25, -3.75, -6.0],
          [0.45, 1.05, 1.90, 2.45, 3.30, 4.45, 5.10, 5.15, 4.70, 4.10, 4.05, 6.1])


def in_stripe(d, h, seed=3):
    """Inside the black stripe; its edges are uneven by a scale here and there."""
    cell = np.floor(d / 1.15)
    rough = 0.42 * step(17, 26, d) * step(92, 84, d)
    low = np.interp(d, STRIPE[0], STRIPE[1]) + rough * (paintkit.cell_random(cell, 0, seed) - 0.5)
    high = np.interp(d, STRIPE[0], STRIPE[2]) + rough * (paintkit.cell_random(cell, 1, seed) - 0.5)
    return (h > low) & (h < high)


def blue(d):
    """The light ground: cream on head and breast, white behind the pectoral fin, brilliant blue on the tail."""
    return ramp(d, [0, 26, 40, 52, 66, 80, 100], [(250, 240, 208), (254, 247, 216), (244, 250, 250), (206, 236, 255), (140, 208, 255), (92, 178, 255), (72, 154, 255)])


def paint_skin(mask, attrs):
    x, v, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / U, v / U - AXIS
    colour = blue(d + 3.0 * (noise(d * 0.25, t * 4, 9) - 0.5))
    # yellow glow under the stripe, from the gill cover to the middle of the body
    low, high = np.interp(d, STRIPE[0], STRIPE[1]), np.interp(d, STRIPE[0], STRIPE[2])
    glow = step(0.2, 0.9, low - h) * step(5.2, 2.2, low - h) * step(15, 24, d) * step(54, 34, d)
    colour = mix(colour, (255, 220, 84), 0.80 * glow)
    # below the stripe the blue is paler than above it
    colour = mix(colour, (214, 240, 255), 0.32 * step(0.0, 1.2, low - h) * step(36, 56, d) * step(100, 80, d))
    # The white of the belly.
    colour = mix(colour, (255, 255, 252), 0.55 * step(0.84, 0.97, t) * step(74, 56, d))
    # The dark line along the back: a broad olive brown band on head and nape, a thin nearly black line behind.
    wide = np.interp(d, [0, 4, 14, 28, 44, 56, 70, 80, 90], [0.17, 0.185, 0.175, 0.16, 0.13, 0.105, 0.085, 0.05, 0.03])
    band = ramp(d, [0, 14, 34, 52, 70], [(116, 98, 72), (112, 98, 70), (84, 78, 70), (40, 44, 72), (26, 32, 66)])
    colour = mix(colour, band, 0.95 * step(wide + 0.018, wide - 0.018, t + 0.016 * (noise(d * 0.9, 2, 6) - 0.5)))
    # A thin dark line where the anal fin stands, which runs on along the tail stalk.
    colour = mix(colour, (52, 50, 72), 0.60 * step(0.955, 0.975, t) * step(ANAL_START - 0.5, ANAL_START + 1, d) * step(86, 80, d))
    # Fine scales: a hint of rims, only on the trunk.
    row = np.floor(h / 1.05)
    along = d / 1.15 + 0.5 * (row % 2)
    rim = step(0.30, 0.50, np.hypot(along % 1.0 - 0.5, h / 1.05 - row - 0.5))
    trunk = step(25, 30, d) * step(88, 82, d)
    colour *= (1 - 0.055 * rim * trunk * step(0.96, 0.86, t) + 0.035 * (paintkit.cell_random(np.floor(along), row, 8) - 0.5) * trunk)[..., None]
    # The stripe, a breath lighter along its upper half, where the round flank catches the light.
    middle = np.clip((h - low) / np.maximum(high - low, 0.1), 0, 1)
    black = mix(np.broadcast_to(np.array(BLACK, float), colour.shape), (50, 48, 70), 0.75 * np.exp(-((middle - 0.66) / 0.20) ** 2))
    black = black * (1 - 0.10 * rim * trunk)[..., None]
    head = ring <= GILL_RING
    ground = np.where(head[..., None], paint_head(colour, d, h, k, ring, t), colour)
    colour = np.where(in_stripe(d, h)[..., None], black, ground)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.06, 0.20, 0.45, 0.70, 0.90, 1.0], [0.94, 0.98, 1.02, 1.02, 1.0, 0.97, 0.98])[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.12, GILL_RING + 1.01, ring) * step(1.6, 2.1, k) * step(5.6, 5.0, k) * (ring > GILL_RING + 0.5))[..., None]
    return paint_mouth(colour, d, h)


def paint_head(head, d, h, k, ring, t):
    """Cream cheeks with a breath of yellow, the edge of the cheek and of the gill cover drawn as soft creases."""
    head = mix(head, (252, 238, 188), 0.30 * step(6, 12, d) * step(0.40, 0.55, t))
    side = step(3.0, 3.25, k) * step(5.8, 5.2, k)
    behind = d - np.interp(h, [-7.0, -5.0, -2.5, 0.0], [14.0, 16.6, 17.9, 18.0])       # behind the edge of the cheek
    head *= (1 - 0.13 * side * step(0.75, 0.25, np.abs(behind)) + 0.03 * side * np.exp(-((d - 13.5) / 2.6) ** 2 - ((h + 2.8) / 1.6) ** 2))[..., None]
    rim = GILL_RING - ring
    head = mix(head, (255, 254, 238), 0.70 * side * step(0.26, 0.18, rim) * step(0.07, 0.12, rim))
    head = mix(head, (176, 146, 88), 0.55 * side * step(0.10, 0.05, rim))
    # shadow of the eye socket
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * U / EYE["radius"]
    return head * (1 - 0.16 * step(1.75, 1.15, socket))[..., None]


def paint_mouth(head, d, h):
    """The upper lip, pale over the end of the stripe, the cleft of the mouth, and the nostril."""
    above = h - mouth(d)
    lip = np.interp(d, [0.0, 2.2, 3.4], [1.05, 0.85, 0.2])
    head = mix(head, (232, 222, 204), 0.80 * (d < 2.9) * (above > 0) * (above < lip))
    head = mix(head, (60, 44, 44), 0.75 * (d > 0.3) * (d < MOUTH_CORNER + 0.7) * step(0.42, 0.30, np.abs(above - 0.12)))
    return mix(head, (92, 78, 64), 0.60 * (np.hypot(d - 6.2, h - 2.55) < 0.32))


def paint_jaw(attrs):
    """A thick pale lower lip, dusky in front where the stripe ends, over a cream chin."""
    k = attrs[..., 3]
    return ramp(k, [0.0, 0.30, 0.55, 0.75, 3.0], [(212, 196, 176), (228, 214, 192), (204, 186, 158), (246, 236, 208), (252, 248, 232)])


def paint_eye(attrs):
    """The stripe runs right through the eye: a brown iris, thin gold round the pupil, pale above and below."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(np.abs(b), [0.0, 0.42, 0.62, 1.0], [(62, 46, 40), (84, 62, 48), (188, 180, 158), (222, 220, 204)])
    colour = mix(colour, (206, 166, 104), 0.80 * step(0.64, 0.56, radius))
    colour = mix(colour, (56, 46, 48), 0.85 * step(0.88, 0.98, radius))
    colour = np.where((radius < 0.47)[..., None], (10, 11, 16), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.14)[..., None], (244, 248, 252), colour)
    return colour, radius <= EYE_RIM


THIN = 0.0032       # half the thickness of a drawn ray


def cut(m, dip=0.05):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along >= -0.12) & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def paint_dorsal(first):
    """One fin on two sheets; `first` is the number of the ray the sheet begins with. Dark at the base, clear
    blue above, with a pale edge; dusky and brownish in front."""
    def painter(m, p, q):
        number = first + m.position * (m.count - 1)
        front = step(9, 2, number)
        colour = ramp(m.along, [0.0, 0.30, 0.50, 0.80, 0.92, 1.0], [(26, 30, 60), (32, 40, 82), (56, 104, 196), (92, 158, 240), (176, 220, 255), (196, 232, 255)])
        brown = ramp(m.along, [0.0, 0.40, 0.80, 1.0], [(74, 68, 62), (92, 88, 84), (138, 146, 158), (196, 214, 226)])
        colour = mix(colour, brown, 0.85 * front)
        return mix(colour, (30, 40, 84), 0.30 * (m.ray < THIN) * (m.along < 0.9)), cut(m, 0.10 * front + 0.04)
    return painter


def paint_anal(m, p, q):
    """A dark brown band along the base, below it pale blue and clear."""
    colour = ramp(m.along, [0.0, 0.26, 0.36, 0.60, 1.0], [(46, 34, 40), (84, 48, 36), (112, 146, 200), (150, 200, 248), (206, 234, 255)])
    return mix(colour, (232, 246, 255), 0.45 * (m.ray < THIN) * (m.along > 0.36)), cut(m, 0.06)


def paint_caudal(m, p, q):
    """The stripe fills the middle, brilliant blue above and below."""
    d, h = p / U, q / U - AXIS
    colour = blue(d)
    colour = mix(colour, (188, 226, 255), 0.45 * step(0.90, 0.99, np.abs(m.position - 0.5) * 2))
    colour = mix(colour, (52, 120, 226), 0.35 * (m.ray < THIN))
    black = mix(np.broadcast_to(np.array(BLACK, float), colour.shape), (44, 42, 62), 0.60 * (m.ray < THIN) * step(0.0, 0.3, m.along))
    return np.where(in_stripe(d, h)[..., None], black, colour), cut(m, 0.015)


def paint_pectoral(m, p, q):
    """Clear: pale rays with slits between them that let the flank show through."""
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(236, 206, 128), (240, 224, 172), (226, 226, 210), (214, 224, 228)])
    colour = mix(colour, (170, 162, 136), 0.40 * (m.ray < THIN))
    slit = (m.along > 0.38) & (m.along < 0.90) & (m.ray > 0.0062)
    return colour, cut(m) & ~slit


def paint_pelvic(m, p, q):
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(216, 208, 180), (196, 202, 198), (184, 200, 214)])
    return mix(colour, (148, 160, 172), 0.35 * (m.ray < THIN)), cut(m)


PAINTERS = {"dorsal_1": paint_dorsal(0), "dorsal_2": paint_dorsal(DORSAL_SPLIT), "anal": paint_anal, "caudal": paint_caudal,
            "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (104, 66, 66)), ("gills", (150, 128, 96)), ("gills_dark", (30, 28, 38)), ("chin", (190, 172, 150))):
        a, b = LAYOUT[name]
        colour[b:b + PATCH, a:a + PATCH], alpha[b:b + PATCH, a:a + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(attrs))]
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_map = paintkit.FinMap(p, q, parts[name].rays)
        fin_colour, fin_alpha = painter(fin_map, p, q)
        wide, _ = paintkit.bleed(fin_colour, fin_map.inside & (fin_map.along <= 1) & mask, 3)
        edge = fin_alpha & ~fin_map.inside       # the outer half of the first and last ray takes the colour beside it
        fin_colour[edge] = wide[edge]
        if name == "dorsal_1":   # the two halves of the fin meet on one ray: a texel of overlap leaves no gap between them
            near, up = paintkit.segment_distance(p, q, *parts[name].rays[-1])
            seam = mask & ~fin_alpha & (near < 0.0055) & (up < 0.93)
            fin_colour[seam], fin_alpha = wide[seam], fin_alpha | seam
        painted.append((mask, fin_colour, fin_alpha))
    for mask, part_colour, part_alpha in painted:
        colour[mask], alpha[mask] = part_colour[mask], part_alpha[mask]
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


def dance(clip, cycles, degrees, bob, wave, beats=1.0):
    """The dance of the cleaner: the whole fish rocks up and down and the hind body follows a little late, joined
    with a wave to the sides, given as (bone, amplitude, lag)."""
    clip.rotate("root", lambda phase: (degrees * animkit.sine(phase, cycles), 0, 0))
    clip.track("root", "position", lambda phase: (0, bob * animkit.sine(phase, cycles, 70), 0))
    late = {"rear": (0.55, 60), "tail": (0.65, 110), "caudal_fin": (0.75, 160)}
    for bone, amplitude, lag in wave:
        share, behind = late.get(bone, (0.0, 0))
        clip.rotate(bone, lambda phase, a=amplitude, l=lag, n=degrees * share, b=behind: (n * animkit.sine(phase, cycles, b), a * animkit.sine(phase, beats, l), 0))


def fold(clip, spiny, below):
    """Lowers the dorsal and anal fins to the given shares of their height."""
    clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
    # the hind part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
    tip = dorsal_rays()[DORSAL_SPLIT][1][1]
    soft = (DORSAL_1_PIVOT[1] + (tip - DORSAL_1_PIVOT[1]) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
    clip.hold("dorsal_fin_2", "scale", (1, round(float(soft), 3), 1))
    clip.hold("anal_fin", "scale", (1, below, 1))


def animations():
    clips = {}

    # Hovering at its station: quick small strokes of the pectoral fins, and the fish nods; the tail is nearly still.
    idle = animkit.Clip(2.4, 48)
    dance(idle, 2, 2.6, 0.016, [("body", 0.5, 0), ("rear", 1.0, 50), ("tail", 1.5, 100), ("caudal_fin", 2.2, 150)])
    paddle(idle, 6, 46, 18, 16, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising: it rows with the pectoral fins, four strokes a second, and bobs with every second one. Body and tail only sway.
    swim = animkit.Clip(1.0, 40)
    dance(swim, 2, 3.0, 0.020, [("body", -0.6, 0), ("rear", 1.6, 60), ("tail", 2.6, 115), ("caudal_fin", 4.0, 170)], beats=2)
    paddle(swim, 4, 56, 38, 24)
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 4, sign * 4))
    fold(swim, 0.60, 0.75)
    clips["swim"] = swim

    # Fleeing, six beats a second: now the whole body drives it, the dorsal fin lies down, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 12.0, 55), ("tail", 16.0, 115), ("caudal_fin", 18.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.04, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 9, sign * 6))
    fold(dart, 0.20, 0.40)
    clips["dart"] = dart

    # Out of the water, lying on its side: two bursts in which head and tail curl up and slap back, then a pause.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = 5.4 * U - y(0)       # lying on its flank
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.09 * max(0.0, -curl(phase)) + 0.03 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else 0.02, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.6, 0.8)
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
