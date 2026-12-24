"""Grey wrasse (Symphodus cinereus): model, two textures and animations.

    python tools/species/grey_wrasse.py            writes the four asset files
    python tools/species/grey_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the end of the
tail fin. Lengths `d` behind the snout and heights `h` above the axis of the body are given in percent of the total
length, as measured on a photograph of a nesting male exactly from the side and compared with four females: greatest
depth 26 %, eye at 10.5 % and 5 % across, edge of the gill cover at 23 %, one long dorsal fin from 23 to 67 %, anal
fin from 47 to 74 %, tail stalk 11 %. Fin counts are usual ones of the species (D XIV,9; A III,9).

One model carries two textures. Both sexes have the black spot on the lower edge of the tail root and the small dark one
at the front of the dorsal fin. Females and young are beige-grey with pale dots, and females have a dark
papilla before the anal fin; nesting males are golden with blue lines on the cheek and blue-green fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "grey_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 192
DENSITY = 160       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 230
LENGTH = 1.6
U = LENGTH / 100    # one percent of the length
AXIS = 23.2         # height of the axis above the ground, so that the belly is at 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return (h + AXIS) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width. A pointed snout, a nearly straight forehead, the
# back highest over the pectoral fins, and a dip where the dorsal fin ends.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.55, -2.00, 0.95),
    (2.2, 2.75, -3.20, 1.80),
    (4.4, 4.10, -4.30, 2.55),
    (10.3, 7.00, -6.15, 4.10),
    (15.7, 10.40, -7.80, 5.15),
    (22.5, 13.70, -9.40, 5.95),
    (30.0, 14.85, -10.35, 6.30),
    (36.0, 15.05, -10.70, 6.25),
    (41.0, 14.85, -10.55, 6.00),
    (48.0, 14.00, -9.95, 5.45),
    (53.0, 12.60, -9.40, 4.95),
    (58.6, 10.30, -8.70, 4.25),
    (64.5, 7.50, -7.65, 3.40),
    (70.0, 5.85, -6.45, 2.55),
    (74.0, 5.35, -5.90, 2.05),
    (80.0, 5.50, -6.15, 1.20),
])
MOUTH_CORNER = 4.4
JOINTS = (48.0, 74.0, 80.0)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. A compressed oval, widest below its middle, so that the flank leans
# towards the light.
BODY_SHAPE = [(0.44, 0.045), (0.79, 0.200), (1.00, 0.620), (0.86, 0.840), (0.48, 0.965)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.200), (1.00, 0.640), (0.88, 0.845), (0.52, 0.962)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there; on the snout it is the lip
STEP = (0.0, 0.0, 0.0060, 0.0115, 0.0105, 0.0065, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down a little."""
    return -1.15 - d * 1.05 / MOUTH_CORNER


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
    snout = swept([(0, y(t), z(d)), (0.60 * half_width(d), y(t - 0.12 * (t - m)), z(d)), (0.96 * half_width(d), y(t - 0.45 * (t - m)), z(d)),
                     (1.0 * half_width(d), y(m), z(d)), middle, middle, middle], [0.55, 0.40, 0.12, 0.0, 0.0, 0.0, 0.0])
    corner = section(MOUTH_CORNER, [(0.50, 0.035), (0.86, 0.180), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([17.0, 17.0, 17.0, 17.0, 16.5, 15.0, 14.0], [(0.45, 0.042), (0.80, 0.180), (1.0, 0.650), (0.84, 0.845), (0.46, 0.966)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays flat, for the eye to sit on.
    at = 10.3
    eye = section([at, at, at, at, 10.0, 9.4, 9.0], [(0.52, 0.036), (0.92, 0.17), (1.0, 0.66), (0.84, 0.850), (0.46, 0.965)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (17.0 - MOUTH_CORNER)
    gill = section([20.5, 20.8, 22.0, 23.6, 22.8, 20.2, 18.4], [(0.44, 0.045), (0.79, 0.190), (1.0, 0.630), (0.84, 0.825), (0.47, 0.964)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a rounded edge between the rays of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(-0.3) + (end[:, 1] - y(-0.3)) * 0.97
    end[:, 2] += np.array([0.9, 1.5, 2.3, 2.8, 2.3, 1.5, 0.9]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([34.5, 34.5, 34.5, 34.5, 34.5, 34.0, 33.5], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE),
            section(64.5, BODY_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10
EYE = dict(d=10.8, h=2.05, radius=2.45 * U)
EYE_RIM = 1.10      # the skin around the eye reaches this far; the texture is cut out round there
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 1.16 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (218, 2), "jaw": (218, 30), "mouth": (218, 48), "gills": (228, 48), "gills_dark": (238, 48), "chin": (218, 58), "caudal": (2, 84),
          "dorsal_1": (64, 85), "dorsal_2": (150, 85), "anal": (64, 127), "pectoral": (2, 136), "pelvic": (156, 127)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 23.0, 67.0, 47.0, 73.6
DORSAL_RAYS, DORSAL_SPLIT, SPINES = 23, 12, 14      # the ray that ends the front part of the fin and begins the rear part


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
    return lean(bases, np.interp(number, [0, 1, 2, 4, 11, 14, 17, 20, 22], [4.6, 6.2, 7.0, 7.3, 7.0, 7.7, 9.0, 8.6, 6.8]), np.interp(number, [0, 3, 12, 22], [36, 32, 38, 62]))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    dorsal = dorsal_rays()
    number = np.arange(12)
    anal = lean(np.linspace(ANAL_START, ANAL_END, 12), np.interp(number, [0, 1, 2, 5, 8, 11], [3.4, 5.2, 6.6, 7.9, 7.6, 5.4]), np.interp(number, [0, 11], [38, 62]), down=True)

    # Tail fin: a fan with a gently rounded hind edge and rounded corners.
    spread = np.linspace(-1, 1, 14)
    tips = np.interp(np.abs(spread), [0, 0.45, 0.75, 0.9, 1.0], [100.0, 99.6, 98.6, 97.4, 95.4])
    caudal = [((80.6 * U, y(-0.3 + 5.4 * t)), (tip * U, y(-0.3 + 8.7 * np.sign(t) * np.abs(t) ** 0.95))) for t, tip in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [7.0, 10.0, 12.6, 13.8, 13.8, 12.2]), np.radians(-3 + 26 * t)
        base = np.array([0.3 * t, 1.9 * t])
        pectoral.append((tuple(base * U), tuple((base + length * np.array([np.cos(angle), np.sin(angle)])) * U)))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.0, -1.0, 5), [(8.8, 2.5), (9.8, 1.1), (8.8, -0.5), (6.8, -1.7), (4.8, -2.3)])]
    more = dict(pad=0.008, embed=0.028)
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 5, DORSAL_SPLIT], **more),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 6, 10], **more),
        "anal": Fin(anal, [0, 5, 11], **more),
        "caudal": Fin(caudal, [0, 3, 10, 13], pad=0.008, embed=0.030),
        "pectoral": Fin(pectoral, [0, 4, 8], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.55 * U, y(-3.6), z(25.2)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.10, 0.90], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.9 * U, y(-9.7), z(29.0)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.18, -0.24, 0.94], [0.78, 0.62, 0.0])
# The fins fold by shrinking towards a pivot at the hind end of their base, so that they sink into the body and never lift off it.
DORSAL_1_PIVOT = (0, float(y(13.6)), z(36.0))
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
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat, girth = loft.rings[index], loft.flat[index], loft.girth[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.012 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.76, 0.93, 1) + centre - (0, 0, reach)
        ahead = np.array([reach * DENSITY, 0])
        for a, b in zip(range(1, POINTS - 2), range(2, POINTS - 1)):
            for side in (1, -1):
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [flat[a] - ahead, flat[a], flat[b], flat[b] - ahead],
                     [(*ring[j], j, index, girth[j]) for j in (a, a, b, b)], side, centre, borrowed=True)
        for k, way in ((1, 1), (POINTS - 2, -1)):
            seen = flat[0 if way > 0 else POINTS - 1] + corner + (0, 0.6 * way)      # the dark line of the back, not the pale band beside it
            mesh.add([inner[k], ring[k], ring[k] * left, inner[k] * left], [seen - ahead, seen, seen, seen - ahead],
                     outward=(0, way, 0), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    chin = Loft([swept(chin_points(0.0, 0.96), (0.12, 0.25, 0.75, 1.05)), chin_points(MOUTH_CORNER)], DENSITY, anchor=0)
    chin.rings[1] = chin.rings[1] * (1.02, 1, 1) - (0, 0.001, 0)     # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-2.3), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.017)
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
    return [(point, uv) for point, uv, _ in circle(1.38, 0.005, 4, 45)]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. Lengths and
# heights are percent of the length again. Flanks are painted lighter than they look alive, because the game
# lights those that face east or west only by half.

SPOT = dict(d=79.6, h=-4.35, long=2.75, high=2.35)     # the black spot at the lower edge of the tail root
SCALE = 2.25                                        # length of a scale: about 34 along the side, as on the fish


def spot_distance(d, h):
    return np.hypot((d - SPOT["d"]) / SPOT["long"], (h - SPOT["h"]) / SPOT["high"])


def with_spot(form, colour, d, h):
    """The tail-root spot, over skin and tail fin alike. In males it is blue-black and large, in females smaller."""
    away = spot_distance(d, h) * (1.0 if form == "male" else 1.15)
    colour = mix(colour, (255, 214, 92) if form == "male" else (246, 236, 212), 0.45 * step(1.75, 1.25, away) * (d < 81))
    dark, core = ((20, 22, 58), (34, 44, 122)) if form == "male" else ((28, 24, 38), (44, 42, 66))
    ink = mix(np.broadcast_to(np.array(dark, float), colour.shape), core, 0.9 * step(0.75, 0.25, away))
    return np.where((away < 1.08)[..., None], ink, colour)


class Scales:
    """Which scale each texel belongs to, and how far from its middle the texel lies."""

    def __init__(self, d, h):
        # The rows follow the flank: they draw together towards the tail stalk, as the scales themselves become smaller.
        middle, half = (top(d) + bot(d)) / 2, (top(d) - bot(d)) / 2
        rows = (h - middle) / half * 6.5
        self.row = np.floor(rows)
        along = d / SCALE + 0.5 * (self.row % 2)
        self.column = np.floor(along)
        self.u, self.v = (along - self.column - 0.5) * SCALE, (rows - self.row - 0.5) * half / 6.5
        self.chance = paintkit.cell_random(self.column, self.row, 5)
        self.rim = step(0.55, 1.05, np.hypot(self.u + 0.25, self.v))

    def dots(self, radius, seed=6):
        """A round pale dot in the middle of every scale, all of them a texel or two wide."""
        return step(radius + 0.22, radius - 0.12, np.hypot(self.u, self.v))


def male_trunk(d, h, t, scales):
    colour = ramp(t, [0.0, 0.10, 0.23, 0.29, 0.50, 0.70, 0.88, 1.0],
                  [(170, 132, 60), (196, 156, 72), (220, 180, 88), (255, 226, 124), (255, 228, 134), (255, 216, 138), (255, 214, 152), (255, 218, 166)])
    colour = mix(colour, (255, 200, 134), 0.45 * step(56, 78, d))                       # warmer towards the tail
    # two faint olive stripes along the upper flank
    for way, wide in ((0.21, 0.045), (0.43, 0.050)):
        colour = mix(colour, (200, 166, 62), 0.34 * np.exp(-((t - way) / wide) ** 2) * step(24, 32, d) * step(78, 66, d))
    # cloudy pale patches on the back, pearly dots in groups along the flank and behind
    cloud = noise(d / 5.5, h / 3.2, 12)
    colour = mix(colour, (255, 236, 168), 0.42 * step(0.50, 0.80, cloud) * step(0.42, 0.25, t) * step(0.02, 0.08, t))
    group = noise(scales.column * 0.42, scales.row * 0.62, 21)
    many = step(26, 40, d) * step(79, 74, d) * step(0.10, 0.20, t) * step(0.80, 0.68, t)
    colour = mix(colour, (255, 248, 226), 0.88 * scales.dots(0.52) * many * (0.55 * group + 0.45 * scales.chance > 0.50))
    return colour


def female_trunk(d, h, t, scales):
    colour = ramp(t, [0.0, 0.10, 0.23, 0.29, 0.46, 0.62, 0.78, 0.90, 1.0],
                  [(138, 120, 94), (162, 144, 114), (188, 170, 138), (240, 222, 184), (250, 234, 200), (255, 244, 218), (255, 250, 232), (255, 254, 246), (252, 250, 244)])
    colour = mix(colour, (222, 226, 190), 0.34 * step(44, 26, d) * step(0.12, 0.3, t) * step(0.72, 0.55, t))      # greenish in front
    colour = mix(colour, (244, 200, 168), 0.42 * step(54, 78, d) * step(0.95, 0.7, t))                          # warmer behind
    # the faint brown band along the middle and a second one under the dorsal fin, both cloudy
    cloud = noise(d / 6.0, h / 2.6, 14)
    colour = mix(colour, (164, 124, 84), (0.26 + 0.30 * cloud) * np.exp(-((t - 0.405) / 0.052) ** 2) * step(20, 27, d) * step(82, 72, d))
    colour = mix(colour, (138, 108, 78), (0.14 + 0.30 * cloud) * np.exp(-((t - 0.175) / 0.050) ** 2) * step(22, 30, d))
    # fine pale dots in rows
    many = step(22, 29, d) * step(80, 76, d) * step(0.06, 0.14, t) * step(0.74, 0.60, t)
    colour = mix(colour, (255, 252, 234), (0.45 + 0.50 * (scales.chance > 0.62)) * scales.dots(0.44) * many * (scales.chance > 0.25))
    # the dark papilla of a female, before the anal fin
    return mix(colour, (58, 54, 84), 0.88 * step(1.12, 0.80, np.hypot((d - 45.2) / 1.9, (t - 1.0) / 0.060)))


def paint_skin(form, attrs):
    x, v, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / U, v / U - AXIS
    scales = Scales(d, h)
    colour = (male_trunk if form == "male" else female_trunk)(d, h, t, scales)
    trunk = step(23, 28, d) * step(82, 78, d) * step(0.95, 0.80, t)
    colour *= 1 - ((0.075 if form == "male" else 0.105) * scales.rim * trunk)[..., None] * np.array([0.8, 1.0, 1.3])
    colour *= (1 + 0.035 * (scales.chance - 0.5) * trunk)[..., None]
    # the flesh runs out over the bases of the tail fin's rays
    into = step(FIRST_CAUDAL, FIRST_CAUDAL + 0.95, ring)
    colour = mix(colour, CAUDAL_BASE[form], 0.85 * into) * (1 - 0.20 * into)[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(form, colour, d, h, k, ring, t), colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.06, 0.20, 0.45, 0.70, 0.90, 1.0], [0.92, 0.97, 1.02, 1.03, 1.0, 0.95, 0.97])[..., None]
    # shadow behind the gill cover, and a soft one where the fins stand
    colour *= (1 - 0.22 * step(GILL_RING + 1.16, GILL_RING + 1.02, ring) * step(1.6, 2.1, k) * step(5.6, 5.0, k) * (ring > GILL_RING + 0.5))[..., None]
    colour *= (1 - 0.16 * step(0.060, 0.0, t) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * step(0.955, 1.0, t) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the root of the pectoral fin: a cream patch with a shadow before it
    root = np.hypot((d - 25.3) / 1.45, (h + 3.7) / 2.3)
    colour = mix(colour, (255, 240, 206) if form == "male" else (255, 242, 216), 0.80 * step(1.10, 0.75, root) * (ring > GILL_RING + 0.5))
    colour = with_spot(form, colour, d, h)
    return paint_mouth(form, colour, d, h)


# Blue lines on the cheek of a nesting male, traced on the photograph: (points, half the thickness, colour).
CHEEK_BLUE, CHEEK_VIOLET = (62, 186, 255), (196, 196, 255)
CHEEK_LINES = [
    ([(13.9, -1.25), (12.0, -2.10), (10.2, -3.25), (8.4, -3.85)], 0.50, CHEEK_BLUE),
    ([(13.4, -0.55), (11.2, -1.25), (8.6, -1.05)], 0.28, CHEEK_VIOLET),
    ([(7.2, -1.35), (6.0, -2.40), (5.2, -3.35)], 0.30, CHEEK_VIOLET),
    ([(16.4, -3.00), (15.0, -3.95), (13.6, -4.05)], 0.48, CHEEK_BLUE),
    ([(16.6, -1.05), (15.9, -1.95)], 0.36, CHEEK_BLUE),
    ([(18.6, -2.05), (18.1, -2.95)], 0.34, CHEEK_BLUE),
    ([(20.4, -4.60), (17.4, -5.70), (13.4, -5.85), (10.4, -5.15)], 0.32, (96, 200, 246)),
]


def paint_head(form, head, d, h, k, ring, t):
    """Form of the cheek and the gill cover, and what a nesting male wears on them."""
    side = step(2.2, 2.6, k) * step(5.8, 5.2, k)
    if form == "male":
        head = mix(head, (246, 190, 104), 0.45 * step(12, 4, d))
        ground = step(9.0, 13.5, d + 0.4 * h) * step(-7.6, -6.2, h) * step(1.8, -0.8, h - 0.10 * (d - 14))
        head = mix(head, (178, 246, 214), 0.72 * ground)
        head = mix(head, (232, 224, 110), 0.40 * step(12, 16, d) * np.exp(-((h - 0.6) / 1.6) ** 2))
    else:
        head = mix(head, (232, 198, 160), 0.35 * step(13, 5, d) * step(0.65, 0.40, t))
        head = mix(head, (255, 253, 246), 0.55 * step(0.50, 0.64, t))
        # a faint dusky line from the snout through the eye
        head = mix(head, (150, 112, 82), 0.40 * step(0.75, 0.35, np.abs(h - np.interp(d, [2, 8.5, 13, 20], [0.7, 1.7, 1.9, 1.5]))) * (d > 2.5) * step(20, 16, d))
    behind = d - np.interp(h, [-7.6, -5.4, -2.5, 1.0], [13.4, 16.4, 17.9, 18.2])       # behind the edge of the cheek
    head = head * (1 - 0.12 * side * step(0.75, 0.25, np.abs(behind)) * (h < -0.4) + 0.03 * side * np.exp(-((d - 13.5) / 2.6) ** 2 - ((h + 3.4) / 1.8) ** 2))[..., None]
    if form == "male":
        for points, half, tone in CHEEK_LINES:
            head = mix(head, tone, 0.92 * step(half + 0.22, half - 0.08, paintkit.polyline_distance(d, h, points)[0]))
    # the free edge of the gill cover: a pale rim, then the crease
    rim = GILL_RING - ring
    head = mix(head, (255, 246, 196) if form == "male" else (255, 252, 240), 0.55 * side * step(0.26, 0.18, rim) * step(0.07, 0.12, rim))
    head = mix(head, (150, 116, 62) if form == "male" else (142, 118, 90), 0.50 * side * step(0.10, 0.05, rim))
    # shadow of the eye socket
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * U / EYE["radius"]
    return head * (1 - 0.17 * step(1.65, 1.12, socket))[..., None]


def paint_mouth(form, head, d, h):
    """The pale roll of the upper lip, the cleft of the mouth, and the nostrils."""
    above = h - mouth(d)
    lip = np.interp(d, [0.0, 2.6, 4.6], [1.25, 1.15, 0.3])
    head = mix(head, (255, 212, 140) if form == "male" else (246, 226, 202), 0.75 * (d < 4.6) * (above > 0) * (above < lip))
    head = head * (1 - 0.14 * (d < 4.8) * (np.abs(above - lip - 0.2) < 0.24))[..., None]
    head = mix(head, (104, 62, 40), 0.70 * (d > 0.4) * (d < MOUTH_CORNER + 0.6) * step(0.44, 0.30, np.abs(above - 0.12)))
    return mix(head, (92, 70, 52), 0.60 * (np.minimum(np.hypot(d - 6.4, h - 3.0), np.hypot(d - 7.5, h - 3.8)) < 0.34))


def paint_jaw(form, attrs):
    """A pale lower lip over a chin in the colour of the throat."""
    tones = [(236, 186, 116), (255, 208, 136), (236, 172, 98), (255, 196, 120), (255, 200, 134)] if form == "male" else [(222, 196, 170), (246, 226, 204), (222, 202, 180), (250, 242, 230), (252, 250, 246)]
    return ramp(attrs[..., 3], [0.0, 0.30, 0.55, 0.80, 3.0], tones)


def paint_eye(form, attrs):
    """An orange-gold ring round the iris in females; in males a yellow lid over a grey-green iris with a thin pale ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if form == "male":
        colour = ramp(b, [-0.9, 0.0, 0.5, 0.95], [(206, 168, 92), (158, 150, 104), (226, 212, 110), (250, 232, 120)])
        colour = mix(colour, (255, 206, 132), 0.90 * step(0.62, 0.55, radius))
        pupil, edge = (14, 20, 52), (186, 132, 78)
    else:
        colour = ramp(b, [-0.9, 0.0, 0.95], [(244, 150, 78), (232, 132, 64), (255, 180, 98)])
        colour = mix(colour, (146, 158, 74), 0.90 * step(0.70, 0.62, radius))
        pupil, edge = (14, 18, 22), (176, 116, 82)
    colour = mix(colour, edge, 0.75 * step(0.92, 1.0, radius))
    colour = np.where((radius < 0.47)[..., None], pupil, colour)
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.13)[..., None], (244, 248, 252), colour)
    return colour, radius <= EYE_RIM


THIN = 0.0032       # half the thickness of a drawn ray
CAUDAL_BASE = {"male": (188, 160, 104), "female": (226, 180, 142)}


def cut(m, dip=0.05, teeth=0.0):
    """Outline of a fin: slightly scalloped between soft rays, and with `teeth` where the skin slopes down from the tip of each spine."""
    return m.inside & (m.along >= -0.12) & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)) - teeth * np.clip(m.across, 0, 1) ** 1.3) | (m.ray < THIN) & (m.along <= 1.0)


def fin_dots(m, length, spacing, first=0, radius=0.0062):
    """Rows of small pale dots on the membranes, set off from one membrane to the next. `length` is that of the rays, in percent."""
    number = first + m.cell
    way = m.along * length / spacing + 0.5 * (number % 2)
    row = np.floor(way)
    away = np.hypot((m.across - 0.5) * m.gap, (way - row - 0.5) * spacing * U)
    return step(radius + 0.003, radius - 0.002, away) * m.inside * (0.5 + 0.5 * paintkit.cell_random(number, row, 17))


def paint_dorsal(first):
    """One fin on two sheets; `first` is the number of the ray the sheet begins with."""
    def painter(form, m, p, q):
        number = first + m.position * (m.count - 1)
        spiny = step(SPINES + 1, SPINES - 1, number)
        front = step(3.7, 2.5, number)
        if form == "male":
            colour = ramp(m.along, [0.0, 0.18, 0.45, 0.80, 1.0], [(196, 168, 100), (104, 164, 144), (70, 170, 178), (92, 206, 172), (186, 246, 142)])
            colour = mix(colour, (140, 244, 255), 0.80 * fin_dots(m, 8.0, 1.9, first) * step(SPINES - 5, SPINES - 1, number))
            colour = mix(colour, (190, 206, 120), 0.50 * (m.ray < THIN) * spiny + 0.25 * (m.ray < THIN) * (1 - spiny))
            # the front: black below, a bright yellow-green stripe slanting over it
            ahead = ramp(m.along, [0.0, 0.40, 0.52, 1.0], [(26, 28, 34), (34, 50, 48), (226, 250, 70), (250, 255, 110)])
            colour = mix(colour, ahead, front)
        else:
            colour = ramp(m.along, [0.0, 0.30, 0.80, 1.0], [(214, 190, 154), (240, 216, 180), (248, 224, 188), (252, 200, 148)])
            colour = mix(colour, (255, 255, 248), 0.60 * fin_dots(m, 8.0, 2.0, first))
            colour = mix(colour, (196, 154, 114), 0.42 * (m.ray < THIN))
            colour = mix(colour, (44, 40, 52), 0.86 * step(1.12, 0.88, np.hypot((number - 0.9) / 1.5, (m.along - 0.26) / 0.36)))
        return colour, cut(m, 0.05, (0.30 if form == "male" else 0.20) * spiny)
    return painter


def paint_anal(form, m, p, q):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.25, 0.80, 0.94, 1.0], [(160, 156, 100), (44, 116, 128), (40, 130, 152), (80, 192, 196), (116, 220, 210)])
        colour = mix(colour, (86, 200, 220), 0.45 * fin_dots(m, 7.5, 2.0))
        return mix(colour, (164, 160, 88), 0.45 * (m.ray < THIN) * step(7, 2, m.cell)), cut(m, 0.08)
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(250, 228, 200), (246, 208, 170), (242, 190, 146)])
    colour = mix(colour, (240, 248, 244), 0.60 * fin_dots(m, 7.5, 2.0))
    return mix(colour, (178, 128, 88), 0.35 * (m.ray < THIN)), cut(m, 0.08)


def paint_caudal(form, m, p, q):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.20, 0.60, 1.0], [CAUDAL_BASE[form], (168, 172, 138), (138, 170, 158), (128, 176, 174)])
        colour = mix(colour, (200, 108, 68), 0.55 * (m.ray < THIN) * (m.along < 0.95))
        colour = mix(colour, (150, 246, 255), 0.85 * fin_dots(m, 19, 2.3, radius=0.0068) * (m.along > 0.14))
    else:
        colour = ramp(m.along, [0.0, 0.20, 0.65, 1.0], [CAUDAL_BASE[form], (238, 194, 152), (242, 184, 136), (244, 194, 148)])
        colour = mix(colour, (200, 136, 94), 0.42 * (m.ray < THIN) * (m.along < 0.95))
        colour = mix(colour, (248, 255, 255), 0.66 * fin_dots(m, 19, 2.3, radius=0.0064) * (m.along > 0.10))
    colour = mix(colour, (214, 240, 236), 0.35 * step(0.93, 0.98, m.along))
    return with_spot(form, colour, p / U, q / U - AXIS), cut(m, 0.02)


def paint_pectoral(form, m, p, q):
    """Clear: rays with slits between them that let the flank show through."""
    tones = [(255, 226, 170), (255, 206, 122), (250, 206, 128), (246, 214, 150)] if form == "male" else [(250, 232, 206), (240, 222, 192), (236, 220, 194), (234, 224, 204)]
    colour = mix(ramp(m.along, [0.0, 0.16, 0.45, 1.0], tones), (214, 140, 66) if form == "male" else (186, 154, 116), 0.42 * (m.ray < THIN))
    return colour, cut(m) & ~((m.along > 0.48) & (m.along < 0.90) & (m.ray > 0.0066))


def paint_pelvic(form, m, p, q):
    if form == "male":
        return mix(ramp(m.along, [0.0, 0.30, 0.90, 1.0], [(190, 160, 100), (50, 104, 100), (32, 92, 102), (74, 150, 144)]), (22, 60, 72), 0.40 * (m.ray < THIN)), cut(m)
    return mix(ramp(m.along, [0.0, 0.35, 1.0], [(206, 194, 174), (190, 176, 154), (180, 162, 138)]), (156, 132, 106), 0.35 * (m.ray < THIN)), cut(m)


PAINTERS = {"dorsal_1": paint_dorsal(0), "dorsal_2": paint_dorsal(DORSAL_SPLIT), "anal": paint_anal, "caudal": paint_caudal,
            "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (132, 78, 66)), ("gills", (176, 132, 66)), ("gills_dark", (176, 132, 66)), ("chin", (240, 192, 122))),
         "female": (("mouth", (140, 90, 82)), ("gills", (168, 146, 116)), ("gills_dark", (150, 130, 102)), ("chin", (232, 208, 184)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(form, attrs)[mask]
        alpha |= mask
    for name, plain in PLAIN[form]:
        a, b = LAYOUT[name]
        colour[b:b + PATCH, a:a + PATCH], alpha[b:b + PATCH, a:a + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(form, attrs))]
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_map = paintkit.FinMap(p, q, parts[name].rays)
        fin_colour, fin_alpha = painter(form, fin_map, p, q)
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


def fold(clip, spiny, below, soft=None):
    """Lowers the dorsal and anal fins to the given shares of their height. A fin laid down so far that the ray its two
    parts share is hidden in the back can have a share of its own for the hind part, `soft`."""
    clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
    # the hind part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
    tip = dorsal_rays()[DORSAL_SPLIT][1][1]
    soft = soft or (DORSAL_1_PIVOT[1] + (tip - DORSAL_1_PIVOT[1]) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
    clip.hold("dorsal_fin_2", "scale", (1, round(float(soft), 3), 1))
    clip.hold("anal_fin", "scale", (1, below, 1))


def animations():
    clips = {}

    # Hovering over the weed: the pectoral fins row, one a little after the other; the tail only sways.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.4, 50), ("tail", 2.2, 100), ("caudal_fin", 3.6, 150)])
    paddle(idle, 4, 46, 23, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))      # it breathes
    idle.track("root", "position", lambda phase: (0, 0.014 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two to three strong strokes of the pectoral fins a second, while a gentle wave runs through the hind body.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 2.6, 60), ("tail", 4.0, 115), ("caudal_fin", 6.0, 172)], cycles=2)
    paddle(swim, 2, 57, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.010 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 4, sign * 4))
    fold(swim, 0.62, 0.78)
    clips["swim"] = swim

    # Fleeing, six beats a second: now the tail drives, the dorsal fin lies down, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -4.8, 0), ("rear", 11.0, 55), ("tail", 15.5, 113), ("caudal_fin", 18.5, 173)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.05, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, sign * 6))
    fold(dart, 0.12, 0.40, 0.47)
    clips["dart"] = dart

    # Out of the water, lying on its side: two bursts in which head and tail curl up and slap back, then a pause.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = 6.4 * U - y(0)       # lying on its flank
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.10 * max(0.0, -curl(phase)) + 0.035 * max(0.0, curl(phase)), 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            uvs = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, uvs.min(axis=0).round(1), uvs.max(axis=0).round(1))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
