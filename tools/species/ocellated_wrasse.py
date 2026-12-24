"""Ocellated wrasse (Symphodus ocellatus): model, two textures and animations.

    python tools/species/ocellated_wrasse.py            writes the four asset files
    python tools/species/ocellated_wrasse.py --layout   writes textures that show the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the end of the
tail fin. Lengths `d` behind the snout and heights `h` above the axis of the body are given in percent of the total
length, as measured on photographs of a nesting male and a female seen exactly from the side: greatest depth 24 %,
eye at 13 %, edge of the gill cover at 29 %, one long dorsal fin from 26 to 73 %, anal fin from 48 to 73 %, tail
stalk 10.5 %, a rounded fan of a tail fin. Fin counts are usual ones of the species (D XIV,10; A III,9).

One model carries two textures: females are olive above and white below with a silver band, nesting males brick red
with a ringed eye-spot on the gill cover and blue edges to their fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "ocellated_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 1.44
U = LENGTH / 100    # one percent of the length
DENSITY = 3.0 / U   # texels per unit: three to the percent, so a texel is 0.3 mm of fish
EYE_DENSITY = 4.6 / U
AXIS = 26.7         # height of the axis above the ground, so that the belly is at 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return (h + AXIS) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.35, -1.00, 0.85),
    (1.5, 2.35, -2.05, 1.40),
    (4.0, 3.85, -3.65, 2.15),
    (8.0, 5.65, -6.00, 3.05),
    (13.0, 7.55, -8.60, 3.95),
    (18.0, 9.15, -10.30, 4.75),
    (24.0, 10.70, -11.65, 5.45),
    (30.0, 11.65, -12.45, 5.85),
    (37.0, 11.95, -12.75, 5.90),
    (48.0, 10.90, -12.00, 5.40),
    (60.0, 8.05, -9.30, 4.10),
    (72.0, 5.60, -6.10, 2.45),
    (77.0, 5.10, -5.40, 1.85),
    (82.0, 5.10, -5.40, 1.35),
])
MOUTH_CORNER = 4.0
JOINTS = (48.0, 72.0, 82.0)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. An oval, compressed from the sides, a little fuller below.
BODY_SHAPE = [(0.44, 0.045), (0.83, 0.205), (1.00, 0.550), (0.87, 0.800), (0.48, 0.960)]
TAIL_SHAPE = [(0.50, 0.055), (0.88, 0.225), (1.00, 0.560), (0.88, 0.800), (0.52, 0.950)]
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
    """Height of the line where the jaws meet: a small mouth at the tip of the pointed snout, slanting down."""
    return 0.35 - d * 1.75 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.48, 0.040), (0.88, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([20.0, 20.0, 20.0, 20.0, 18.5, 16.0, 14.5], [(0.45, 0.042), (0.84, 0.170), (1.0, 0.560), (0.87, 0.800), (0.48, 0.962)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays flat, for the eye to sit on.
    at = 12.5
    eye = section([at, at, at, at, 12.0, 11.0, 10.0], [(0.46, 0.040), (0.88, 0.20), (1.0, 0.56), (0.86, 0.800), (0.47, 0.962)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (20.0 - MOUTH_CORNER)
    gill = section([24.5, 25.0, 27.4, 29.3, 25.6, 21.6, 18.6], [(0.44, 0.045), (0.83, 0.180), (1.0, 0.540), (0.88, 0.800), (0.48, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a rounded edge between the rays of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(0) + (end[:, 1] - y(0)) * 0.97
    end[:, 2] += np.array([0.8, 1.4, 2.3, 2.9, 2.3, 1.4, 0.8]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([38.0, 38.0, 38.0, 38.0, 38.0, 37.0, 36.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE),
            section(60.0, BODY_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10
EYE = dict(d=13.2, h=1.05, radius=2.45 * U)
EYE_RIM = 1.12      # the skin around the eye reaches this far; the texture is cut out round there
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 1.16 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (262, 2), "jaw": (300, 2), "mouth": (326, 2), "gills": (336, 2), "gills_dark": (346, 2), "chin": (356, 2), "caudal": (262, 40),
          "dorsal_1": (2, 100), "dorsal_2": (92, 100), "anal": (92, 148), "pectoral": (327, 38), "pelvic": (330, 90)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 26.0, 73.0, 48.5, 73.0
DORSAL_RAYS, DORSAL_SPLIT = 24, 10      # the ray that ends the front part of the fin and begins the rear part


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
    return lean(bases, np.interp(number, [0, 1, 3, 8, 13, 16, 19, 21, 23], [2.6, 4.2, 5.2, 6.0, 6.7, 8.7, 9.7, 9.2, 7.0]), np.interp(number, [0, 9, 14, 23], [40, 46, 50, 60]))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    dorsal = dorsal_rays()
    number = np.arange(12)
    anal = lean(np.linspace(ANAL_START, ANAL_END, 12), np.interp(number, [0, 1, 2, 4, 8, 10, 11], [3.0, 5.0, 6.6, 7.8, 8.4, 7.8, 6.0]), np.interp(number, [0, 11], [38, 62]), down=True)

    # Tail fin: a fan with a rounded hind edge.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [100.0, 99.6, 97.8, 95.1, 91.9, 87.8])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 3.8, 7.3, 9.2, 10.0, 9.6])
    caudal = [((83.0 * U, y(-0.15 + 4.9 * t)), (tip * U, y(-0.15 + height))) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [7.0, 10.0, 13.0, 14.8, 14.8, 13.4]), np.radians(-3 + 27 * t)
        base = np.array([0.3 * t, 1.8 * t])
        pectoral.append((tuple(base * U), tuple((base + length * np.array([np.cos(angle), np.sin(angle)])) * U)))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.1, -1.1, 5), [(10.2, 2.5), (11.2, 1.0), (10.0, -0.9), (7.6, -2.1), (5.4, -2.7)])]
    more = dict(pad=0.008, embed=0.022)
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 3, 7, DORSAL_SPLIT], **more),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 5, 10, 13], **more),
        "anal": Fin(anal, [0, 2, 7, 11], **more),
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
PECTORAL_ORIGIN = np.array([5.05 * U, y(-5.2), z(29.3)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.44, -0.22, 0.88], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.7 * U, y(-11.8), z(30.5)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.26, 0.92], [0.80, 0.60, 0.0])
# The fins fold by shrinking towards a pivot at the hind end of their base, so that they sink into the body and never lift off it.
DORSAL_1_PIVOT = (0, float(y(10.6)), z(40.0))
DORSAL_2_PIVOT = (0, float(y(top(DORSAL_END) - 0.8)), z(DORSAL_END))
ANAL_PIVOT = (0, float(y(bot(ANAL_END) + 0.8)), z(ANAL_END))


SKIN_CORNER = np.zeros(2)   # set by build(): what to add to a coordinate of the unrolled skin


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
    SKIN_CORNER[:] = corner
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
                name = "gills_dark" if k <= 2 else "gills"      # under back and dark band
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
    chin = Loft([swept(chin_points(0.0, 0.96), (0.12, 0.25, 0.75, 1.05)), chin_points(MOUTH_CORNER)], DENSITY, anchor=0)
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
    return [(point, uv) for point, uv, _ in circle(1.12, 0.005, 4, 45)]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. Lengths and
# heights are percent of the length again. Flanks are painted lighter than they look alive, because the game
# lights those that face east or west only by half.

PALE = ([14.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 82.0], [2.8, 3.3, 3.9, 3.5, 2.5, 1.5, 0.8, 0.5])      # middle of the pale band
PALE_HALF = {"male": ([14.0, 20.0, 30.0, 45.0, 60.0, 72.0, 82.0], [0.8, 1.3, 1.9, 1.8, 1.4, 1.0, 0.7]),
             "female": ([14.0, 20.0, 30.0, 45.0, 60.0, 72.0, 82.0], [1.0, 1.5, 1.9, 1.9, 1.6, 1.3, 1.0])}
DARK_LOW = {"male": ([26.0, 32.0, 45.0, 55.0, 66.0, 76.0, 82.0], [-4.6, -5.6, -5.8, -5.0, -3.9, -2.7, -2.2]),     # lower edge of the dark band
            "female": ([26.0, 32.0, 45.0, 55.0, 66.0, 76.0, 82.0], [-2.7, -3.7, -4.2, -3.7, -3.0, -2.5, -2.2])}
TAIL_SPOT = dict(d=80.6, h=-0.5)
EAR = dict(d=25.6, h=-0.9)              # the eye-spot on the gill cover
TURQUOISE = (84, 232, 246)
BLUE = (74, 176, 255)
SCALE = (1.62, 1.72)                    # length and height of a scale of the flank: about 34 in a row
# The turquoise lines on the head of a male.
LINES = [[(3.6, 1.9), (10.2, 1.8)], [(5.2, -2.9), (9.0, -2.4), (12.5, -2.5), (16.0, -2.1), (19.0, -3.2), (22.0, -4.6)],
         [(7.6, -4.7), (12.0, -4.6), (16.0, -4.4), (17.4, -7.2)], [(9.4, -6.7), (15.4, -7.4)], [(18.0, -9.6), (18.8, -7.6), (22.0, -6.8)]]
FORM = ([0.0, 0.06, 0.20, 0.45, 0.70, 0.90, 1.0], [0.93, 0.98, 1.02, 1.03, 1.0, 0.97, 0.98])


def scales(d, h):
    """`h` is a height measured along the skin, so that scales are not drawn out on the back. How near the rim of its scale a point lies, how near its middle, and a random number for each scale."""
    squeeze = np.interp(d, [45, 80], [1.0, 0.72])           # the rows draw together towards the tail
    rows = h / (SCALE[1] * squeeze)
    row = np.floor(rows)
    along = d / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    a, b = along - column - 0.5, rows - row - 0.5
    return step(0.34, 0.56, np.hypot(a + 0.10, b)), np.hypot(a * SCALE[0], b * SCALE[1]), paintkit.cell_random(column, row, 5)


def even(colour, k):
    """The facets that look up are lit far more than the flank below them; paint takes part of that step back."""
    return colour * np.where(k < 2.14, 0.90, 1.26)[..., None]


def trunk(form, d, h, skin_h, k, t):
    """Back, pale band, dark band and belly, from above downwards."""
    rim, centre, chance = scales(d, skin_h)
    rim = rim * step(24, 31, d)                             # the scales begin softly behind the head
    rough = 0.55 * (chance - 0.5)                           # the bands end along scales
    middle, half = np.interp(d, *PALE), np.interp(d, *PALE_HALF[form])
    high, low, dark = middle + half + rough, middle - half + rough, np.interp(d, *DARK_LOW[form]) + 1.6 * rough
    if form == "male":
        back = ramp(t, [0.0, 0.10, 0.24, 0.40], [(206, 62, 36), (226, 80, 42), (232, 98, 52), (222, 100, 56)])
        back = mix(back, (222, 128, 62), 0.7 * step(56, 76, d))
        pale = ramp(d, [14, 26, 45, 62, 80], [(252, 222, 214), (240, 240, 255), (224, 238, 255), (188, 216, 250), (150, 200, 244)])
        band = ramp(d, [26, 45, 62, 80], [(134, 112, 46), (146, 118, 52), (164, 126, 58), (180, 130, 64)])
        belly = ramp(h, [-12.5, -9.0, -6.0], [(255, 176, 160), (255, 196, 164), (255, 212, 180)])
        belly = mix(belly, (244, 150, 92), 0.75 * step(52, 72, d))
    else:
        back = ramp(t, [0.0, 0.10, 0.24, 0.40], [(98, 94, 50), (120, 112, 60), (142, 130, 72), (150, 134, 74)])
        pale = ramp(d, [14, 30, 60, 82], [(255, 255, 250), (255, 255, 252), (246, 250, 244), (222, 226, 204)])
        band = ramp(d, [26, 45, 66, 80], [(148, 108, 48), (164, 124, 58), (172, 140, 76), (180, 156, 98)])
        belly = ramp(h, [-12.5, -9.0, -5.0], [(255, 255, 255), (250, 253, 250), (236, 240, 226)])
        belly = mix(belly, (216, 212, 176), 0.6 * step(60, 80, d))
    back = even(back, k)
    soft = 0.30
    colour = mix(belly, band, step(dark - 1.6 * soft, dark + 1.6 * soft, h))
    colour = mix(colour, pale, step(low - soft, low + soft, h))
    colour = mix(colour, back, step(high - soft, high + soft, h))
    in_pale = step(low - soft, low + soft, h) * step(high + soft, high - soft, h)
    colour = colour * (1.02 - np.where(h < dark, 0.07, 0.15 - 0.09 * in_pale) * rim * step(0.98, 0.85, t) + 0.07 * (chance - 0.5))[..., None]
    if form == "male":      # a small blue dot on each scale, faint enough not to flicker
        above = h > low
        colour = mix(colour, np.where(above[..., None], np.array((172, 158, 214), float), np.array((132, 168, 214), float)),
                     np.where(h < dark, 0.30, 0.42) * (0.6 + 0.6 * chance) * (centre < 0.40) * (1 - in_pale) * step(24, 31, d))
    spot = np.hypot((d - TAIL_SPOT["d"]) / (2.6 if form == "male" else 1.9), (h - TAIL_SPOT["h"]) / (1.85 if form == "male" else 1.55))
    return mix(colour, (20, 20, 40), 0.96 * step(1.10, 0.86, spot))


def paint_skin(form, mask, attrs):
    x, v, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / U, v / U - AXIS
    skin_h = (SKIN_CORNER[1] - np.mgrid[0:HEIGHT, 0:WIDTH][0] - 0.5) / (DENSITY * U) - AXIS
    colour = trunk(form, d, h, skin_h, k, t)
    # the stalk takes the colour of the fin between the bases of its rays
    into = step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL + 1.0, ring)
    spot = np.hypot((d - TAIL_SPOT["d"]) / 3.2, (h - TAIL_SPOT["h"]) / 2.3) < 1
    colour = mix(colour, CAUDAL_BASE[form], 0.85 * into * ~spot)
    head = ring <= GILL_RING
    colour = np.where(head[..., None], paint_head(form, d, h, skin_h, k, ring), colour)
    colour = colour * np.interp(t, *FORM)[..., None]
    # a darker line where the fins stand
    colour *= (1 - 0.18 * (t < 0.03) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * (t > 0.975) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.12, GILL_RING + 1.01, ring) * step(1.6, 2.1, k) * step(5.6, 5.0, k) * (ring > GILL_RING + 0.5))[..., None]
    return paint_mouth(form, colour, d, h)


def paint_head(form, d, h, skin_h, k, ring):
    """A smooth head: a dark line from the snout through the eye to the gill cover, the pale band above it."""
    fleck = noise(d * 0.75, skin_h * 0.75, 4)
    middle, half = np.interp(d, *PALE), np.interp(d, *PALE_HALF[form])
    pale = step(half + 0.3, half - 0.3, np.abs(h - middle)) * step(14.6, 16.2, d) * (k > 2.14)     # not onto the facet above, where it would glare
    line_high = np.interp(d, [0, 4, 11, 16, 24, 30], [0.9, 1.5, 1.7, 1.9, 2.2, 2.2])
    line_low = np.interp(d, [0, 4, 11, 16, 24, 30], [-0.6, -1.5, -1.9, -1.9, -3.2, -4.4])
    line = step(line_high + 0.3, line_high - 0.3, h) * step(line_low - 0.3, line_low + 0.3, h)
    side = step(2.9, 3.15, k) * step(5.8, 5.2, k)
    if form == "male":
        head = ramp(d, [0, 9, 17, 24], [(144, 150, 58), (162, 128, 62), (212, 88, 46), (224, 78, 42)])
        head = mix(head, (112, 150, 118), 0.60 * step(0.54, 0.66, fleck) * step(24, 17, d))
        head = mix(head, (212, 92, 48), 0.45 * step(0.44, 0.34, fleck) * step(3, 8, d))
        cheek = ramp(d, [0, 7, 18, 26], [(255, 196, 140), (240, 210, 88), (250, 192, 92), (210, 190, 72)])
        cheek = mix(cheek, (255, 190, 164), 0.55 * step(-6.5, -9.5, h))
        head = np.where((h < line_low)[..., None], cheek, even(head, k))
        head = mix(head, ramp(d, [0, 10, 18, 24], [(150, 140, 56), (150, 98, 52), (156, 88, 46), (128, 120, 46)]), 0.95 * line)
        head = mix(head, ramp(d, [15, 21, 28], [(255, 220, 206), (252, 230, 228), (240, 240, 255)]), 0.92 * pale)
    else:
        head = ramp(d, [0, 12, 24], [(104, 106, 56), (120, 112, 62), (134, 122, 68)])
        head = head * (1 + 0.16 * (fleck - 0.5))[..., None]
        head = np.where((h < line_low)[..., None], ramp(h, [-11, -5, -2], [(255, 255, 255), (252, 254, 250), (240, 242, 232)]), even(head, k))
        head = mix(head, ramp(d, [0, 9, 17, 26], [(70, 58, 44), (74, 56, 42), (128, 88, 50), (140, 100, 52)]), 0.95 * line)
        head = mix(head, (255, 255, 252), 0.95 * pale)
    # The cheek ends in a soft crease, the gill cover in a thin membrane.
    behind = d - np.interp(h, [-10.0, -7.5, -3.5, 1.5], [14.0, 18.0, 20.3, 20.6])
    head = head * (1 - 0.12 * side * step(0.55, 0.2, np.abs(behind)) + 0.04 * side * np.exp(-((d - 15.0) / 3.2) ** 2 - ((h + 4.5) / 2.2) ** 2))[..., None]
    edge = (GILL_RING - ring) * side
    if form == "male":
        for points in LINES:
            head = mix(head, TURQUOISE, 0.80 * step(0.42, 0.24, paintkit.polyline_distance(d, h, points)[0]))
        rear_edge = (GILL_RING - ring < 0.10) & (k > 3.15) & (k < 5.6)      # turquoise along the free edge of the gill cover, down to the throat
        head = mix(head, TURQUOISE, 0.90 * rear_edge)
    else:
        head = mix(head, (250, 250, 236), 0.5 * (edge > 0.04) * (edge < 0.12) * (k > 3.6))
    head = paint_ear(form, head, d, h)
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * U / EYE["radius"]
    return head * (1 - 0.14 * step(1.55, 1.10, socket))[..., None]


def paint_ear(form, head, d, h):
    """The mark that gives the species its name: dark green, ringed with red and turquoise in nesting males, a dull
    brown smudge in females."""
    a, b = d - EAR["d"], h - EAR["h"]
    if form == "female":
        return mix(head, (70, 54, 38), 0.90 * step(1.15, 0.85, np.hypot((a - 0.4) / 2.5, (b - 0.4) / 1.9)))
    # a rounded shape, a little square, with its upper hind corner drawn out
    away = (np.abs((a - 0.10 * b) / 3.15) ** 2.5 + np.abs(b / 3.05) ** 2.5) ** 0.4
    head = np.where((away < 1.13)[..., None], np.array(TURQUOISE, float), head)
    head = np.where((away < 0.91)[..., None], np.array((255, 62, 66), float), head)
    inner = np.hypot((a - 0.35) / 2.25, b / 2.10)
    green = ramp(inner, [0.0, 0.6, 1.0], [(12, 44, 26), (18, 58, 28), (62, 92, 26)])
    return np.where((inner < 1)[..., None], green, head)


def paint_mouth(form, head, d, h):
    """The thick upper lip, the cleft of the mouth, and the nostril."""
    above = h - mouth(d)
    lip = np.interp(d, [0.0, 3.0, 4.6], [0.95, 0.85, 0.2])
    head = mix(head, (232, 176, 120) if form == "male" else (196, 186, 160), 0.75 * (d < 4.2) * (above > 0) * (above < lip))
    head = mix(head, (70, 42, 36), 0.75 * (d > 0.3) * (d < MOUTH_CORNER + 0.7) * step(0.36, 0.24, np.abs(above - 0.10)))
    return mix(head, (70, 60, 40), 0.55 * (np.hypot(d - 8.6, h - 3.1) < 0.30))


def paint_jaw(form, attrs):
    """A thick pale lower lip over the chin."""
    k = attrs[..., 3]
    if form == "male":
        return ramp(k, [0.0, 0.50, 0.75, 1.6, 3.0], [(255, 196, 172), (255, 204, 178), (222, 150, 108), (246, 200, 116), (255, 196, 160)])
    return ramp(k, [0.0, 0.50, 0.75, 1.0, 3.0], [(236, 230, 214), (246, 242, 230), (206, 200, 180), (246, 246, 238), (255, 255, 255)])


def paint_eye(form, attrs):
    """A red ring close round the dark pupil, in males set with turquoise further out."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if form == "male":
        colour = ramp(radius, [0.0, 0.52, 0.62, 0.78, 0.90, 1.0], [(255, 214, 80), (255, 210, 76), (236, 120, 48), (226, 88, 44), (190, 96, 52), (150, 88, 52)])
        bead = (np.abs(np.sin(3 * np.arctan2(b, a) + 0.5)) > 0.90) & (radius > 0.62) & (radius < 0.84)
        colour = np.where(bead[..., None], np.array((110, 226, 240), float), colour)
    else:
        colour = ramp(b, [-0.9, -0.2, 0.3, 0.9], [(196, 176, 160), (150, 116, 92), (150, 116, 88), (236, 234, 220)])
        colour = mix(colour, (240, 78, 44), 0.95 * step(0.80, 0.70, radius))
        colour = mix(colour, (110, 92, 72), 0.7 * step(0.88, 1.0, radius))
    colour = np.where((radius < 0.48)[..., None], np.array((14, 24, 20), float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.12)[..., None], (244, 250, 250), colour)
    return colour, radius <= EYE_RIM


CAUDAL_BASE = {"male": (158, 160, 44), "female": (172, 164, 104)}
THIN = 0.0025       # half the thickness of a drawn ray


def cut(m, dip=0.05):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along >= -0.12) & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def beads(m, number, rows, size=0.17):
    """Blue dots on the membrane, one between two rays in each of the given heights."""
    return sum((np.hypot((m.across - 0.5) * m.gap / U / 0.42, (m.along - row) / size * 2) < 1) for row in rows) > 0


def paint_dorsal(first):
    """One fin on two sheets; `first` is the number of the ray the sheet begins with."""
    def painter(form, m, p, q):
        number = first + m.position * (m.count - 1)
        spiny = step(15, 11, number)
        if form == "male":
            red = ramp(m.along, [0.0, 0.18, 0.34, 0.60, 1.0], [(232, 90, 44), (250, 156, 116), (214, 70, 40), (190, 58, 42), (150, 50, 50)])
            green = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(214, 104, 44), (150, 134, 40), (134, 124, 48), (146, 82, 60)])
            colour = mix(green, red, spiny)
            colour = mix(colour, (86, 26, 28), 0.28 * (m.ray < THIN))
            colour = mix(colour, (120, 206, 244), 0.75 * beads(m, number, (0.50, 0.74), 0.12))
            colour = np.where((m.along > np.interp(number, [0, 10, 16, 23], [0.80, 0.86, 0.90, 0.90]))[..., None], np.array(BLUE, float), colour)
        else:
            colour = ramp(m.along, [0.0, 0.40, 1.0], [(142, 130, 72), (164, 154, 100), (186, 180, 136)])
            colour = mix(colour, (190, 184, 144), 0.6 * (1 - spiny) * step(0.1, 0.5, m.along))
            colour = mix(colour, (116, 104, 60), 0.35 * (m.ray < THIN))
            clear = (m.along > 0.55) & (m.along < 0.88) & (m.ray > 0.0085) & (number > 13)
            return colour, cut(m, 0.12 * spiny + 0.04) & ~clear
        return colour, cut(m, 0.12 * spiny + 0.04)
    return painter


def paint_anal(form, m, p, q):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(222, 122, 60), (168, 130, 52), (150, 108, 54), (134, 66, 62)])
        colour = mix(colour, (96, 60, 40), 0.30 * (m.ray < THIN))
        colour = mix(colour, (110, 190, 250), 0.70 * beads(m, m.position, (0.70,), 0.11))
        return np.where((m.along > 0.885)[..., None], np.array(BLUE, float), colour), cut(m, 0.05)
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(230, 228, 208), (214, 212, 184), (216, 218, 198)])
    colour = mix(colour, (164, 158, 120), 0.40 * (m.ray < THIN))
    return colour, cut(m, 0.06) & ~((m.along > 0.55) & (m.along < 0.86) & (m.ray > 0.0085))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position - 0.5) * 2
    d, h = p / U, q / U - AXIS
    if form == "male":
        colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], [CAUDAL_BASE[form], (176, 178, 42), (136, 136, 52), (96, 84, 70)])
        colour = mix(colour, (128, 84, 74), 0.55 * step(0.55, 0.95, outer) * step(0.1, 0.5, m.along))
        colour = mix(colour, (74, 78, 26), 0.42 * (m.ray < THIN))
        colour = mix(colour, (120, 214, 244), 0.70 * beads(m, m.position, (0.62, 0.80), 0.07) * step(0.2, 0.4, outer))
        colour = np.where(((m.along > 0.935) | (outer > 0.97) & (m.along > 0.55))[..., None], np.array(BLUE, float), colour)
    else:
        colour = ramp(m.along, [0.0, 0.5, 1.0], [CAUDAL_BASE[form], (178, 172, 108), (196, 192, 142)])
        colour = mix(colour, (122, 114, 64), 0.40 * (m.ray < THIN))
    spot = np.hypot((d - TAIL_SPOT["d"]) / (2.6 if form == "male" else 1.9), (h - TAIL_SPOT["h"]) / (1.85 if form == "male" else 1.55))
    colour = mix(colour, (20, 20, 40), 0.96 * step(1.10, 0.86, spot))
    return colour, cut(m, 0.015)


def paint_pectoral(form, m, p, q):
    """Clear: pale rays with slits between them that let the flank show through."""
    tones = [(250, 166, 120), (242, 170, 120), (232, 170, 128), (226, 176, 146)] if form == "male" else [(226, 206, 160), (222, 214, 184), (220, 218, 200), (222, 224, 212)]
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], tones)
    colour = mix(colour, (176, 96, 60) if form == "male" else (168, 160, 130), 0.45 * (m.ray < THIN))
    slit = (m.along > 0.26) & (m.along < 0.92) & (m.ray > 0.0058)
    return colour, cut(m) & ~slit


def paint_pelvic(form, m, p, q):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(200, 122, 104), (158, 72, 58), (138, 58, 54)])
        colour = mix(colour, BLUE, 0.40 * (m.ray < THIN) * step(0.2, 0.5, m.along))
        return np.where(((m.along > 0.90) | (m.position < 0.07))[..., None], np.array((56, 134, 214), float), colour), cut(m)
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(172, 170, 160), (160, 160, 146), (154, 156, 138)])
    return mix(colour, (146, 144, 122), 0.40 * (m.ray < THIN)), cut(m)


PAINTERS = {"dorsal_1": paint_dorsal(0), "dorsal_2": paint_dorsal(DORSAL_SPLIT), "anal": paint_anal, "caudal": paint_caudal,
            "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": {"mouth": (128, 84, 80), "gills": (186, 180, 160), "gills_dark": (112, 84, 50), "chin": (222, 216, 200)},
         "male": {"mouth": (128, 72, 66), "gills": (226, 92, 60), "gills_dark": (120, 92, 44), "chin": (250, 186, 160)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda form, mask, attrs: paint_jaw(form, attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(form, mask, attrs)[mask]
        alpha |= mask
    for name, plain in PLAIN[form].items():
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

    # Hovering among the weed: the pectoral fins scull, one a little after the other, the tail sways, the fish breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.6, 50), ("tail", 2.4, 100), ("caudal_fin", 3.6, 150)])
    paddle(idle, 5, 46, 21, 18, lift=-6, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows. Three strong strokes of the pectoral fins a second lift it a hair each time,
    # while a gentle wave of two beats a second runs down the body.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.4, 60), ("tail", 4.0, 115), ("caudal_fin", 6.0, 175)], cycles=2)
    paddle(swim, 3, 58, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.009 * animkit.sine(phase, 3, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 4, sign * 4))
    fold(swim, 0.65, 0.80)
    clips["swim"] = swim

    # Fleeing, six beats a second: now the whole body drives it, the dorsal fin lies down, paired fins are pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 11.0, 55), ("tail", 15.0, 115), ("caudal_fin", 18.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.05, -0.10, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 9, sign * 6))
    fold(dart, 0.20, 0.40)
    clips["dart"] = dart

    # Out of the water, lying on its side: two bursts in which head and tail curl up and slap back, then a pause.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = 6.0 * U - y(0)       # lying on its flank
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        print("eye", EYE_SIZE, {name: tuple(fin.size(DENSITY)) for name, fin in fin_parts.items()})
        for part in sorted({face.island for face in fish.faces()}):
            uvs = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, uvs.min(axis=0).round(1), uvs.max(axis=0).round(1))
        for file in TEXTURES.values():
            paintkit.save(ASSETS / f"textures/entity/{file}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        for colour_form, file in TEXTURES.items():
            paintkit.save(ASSETS / f"textures/entity/{file}.png", *paint(colour_form, fish, fin_parts))
