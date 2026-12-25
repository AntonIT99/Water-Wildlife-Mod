"""Corkwing wrasse (Symphodus melops): model, two textures and animations.

    python tools/species/corkwing_wrasse.py            writes the four asset files
    python tools/species/corkwing_wrasse.py --layout   writes textures that show the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the end of the
tail fin. Lengths `d` behind the snout and heights `h` above the axis of the body are given in percent of the total
length, as measured on photographs of three adults and a young one laid out exactly from the side: greatest depth
28.5 % at 40 %, eye at 14 %, edge of the gill cover at 27.5 %, one long dorsal fin from 27 to 71 %, anal fin from
52 to 71 %, a deep tail stalk of 12 %, a rounded tail fin. Fin counts are usual ones of the species (D XVI,9; A III,10).

One model carries two textures: females are brown with dark blotches and rows of dots, breeding males red brown with
rows of turquoise dots and wavy turquoise lines on the head. Both have the dark comma behind the eye and the black
spot on the tail stalk.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "corkwing_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 2.88
U = LENGTH / 100    # one percent of the length
DENSITY = 4.0 / U   # texels per unit: four to the percent, so a texel is 0.45 mm of fish
EYE_DENSITY = 5.5 / U
AXIS = 20.4         # height of the axis above the ground, so that the belly is at 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return (h + AXIS) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.85, -1.95, 1.00),
    (1.5, 2.15, -3.05, 1.65),
    (4.5, 4.30, -4.55, 2.55),
    (9.0, 7.25, -6.25, 3.60),
    (14.0, 10.00, -7.95, 4.55),
    (20.0, 12.40, -9.85, 5.40),
    (27.5, 14.35, -11.75, 6.20),
    (36.0, 15.20, -13.05, 6.50),
    (42.0, 15.05, -13.30, 6.40),
    (50.0, 13.85, -12.60, 5.75),
    (60.0, 10.60, -9.80, 4.30),
    (71.0, 6.60, -6.70, 2.70),
    (78.0, 5.75, -5.95, 2.00),
    (86.0, 6.05, -6.05, 1.45),
])
MOUTH_CORNER = 4.5
JOINTS = (50.0, 71.0, 86.0)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. An oval, compressed from the sides, a little fuller below.
BODY_SHAPE = [(0.44, 0.045), (0.83, 0.205), (1.00, 0.550), (0.87, 0.800), (0.48, 0.960)]
TAIL_SHAPE = [(0.50, 0.055), (0.88, 0.225), (1.00, 0.560), (0.88, 0.800), (0.52, 0.950)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there; on the snout it is the lip
STEP = (0.0, 0.0, 0.009, 0.017, 0.016, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the pointed snout, slanting down."""
    return -0.45 - d * 1.45 / MOUTH_CORNER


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
    middle = (0, y(m) - 0.002, z(d))
    # Thick lips: the snout ends blunt.
    snout = swept([(0, y(t), z(d)), (0.60 * half_width(d), y(t - 0.12 * (t - m)), z(d)), (0.96 * half_width(d), y(t - 0.45 * (t - m)), z(d)),
                     (1.0 * half_width(d), y(m), z(d)), middle, middle, middle], [0.55, 0.40, 0.12, 0.0, 0.0, 0.0, 0.0])
    corner = section(MOUTH_CORNER, [(0.48, 0.035), (0.88, 0.110), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([20.0, 20.0, 20.0, 20.0, 18.5, 15.5, 13.5], [(0.45, 0.042), (0.84, 0.140), (1.0, 0.560), (0.87, 0.800), (0.48, 0.962)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays flat, for the eye to sit on.
    at = 13.0
    eye = section([at, at, at, at, 12.0, 10.5, 9.5], [(0.46, 0.040), (0.88, 0.20), (1.0, 0.56), (0.86, 0.800), (0.47, 0.962)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (20.0 - MOUTH_CORNER)
    gill = section([23.4, 23.9, 25.9, 28.2, 25.2, 20.6, 17.6], [(0.44, 0.045), (0.83, 0.180), (1.0, 0.540), (0.88, 0.800), (0.48, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a rounded edge between the rays of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(0) + (end[:, 1] - y(0)) * 0.97
    end[:, 2] += np.array([0.8, 1.4, 2.3, 2.9, 2.3, 1.4, 0.8]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([38.0, 38.0, 38.0, 38.0, 38.0, 37.0, 36.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE),
            section(60.0, BODY_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(78.0, TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 11
EYE = dict(d=14.0, h=3.9, radius=2.75 * U)
EYE_RIM = 1.12      # the skin around the eye reaches this far; the texture is cut out round there
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 1.16 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (368, 2), "jaw": (410, 2), "mouth": (440, 2), "gills": (450, 2), "gills_dark": (460, 2), "chin": (470, 2), "caudal": (368, 46),
          "dorsal_1": (2, 168), "dorsal_2": (134, 168), "anal": (276, 168), "pectoral": (402, 132), "pelvic": (442, 46)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 27.0, 71.5, 52.0, 71.5
DORSAL_RAYS, DORSAL_SPLIT = 25, 12      # the ray that ends the front part of the fin and begins the rear part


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
    return lean(bases, np.interp(number, [0, 1, 3, 8, 15, 18, 21, 23, 24], [4.4, 5.8, 6.8, 7.3, 7.6, 9.4, 10.6, 9.6, 7.8]), np.interp(number, [0, 9, 15, 24], [28, 38, 46, 58]))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    dorsal = dorsal_rays()
    number = np.arange(13)
    anal = lean(np.linspace(ANAL_START, ANAL_END, 13), np.interp(number, [0, 1, 2, 4, 8, 11, 12], [4.2, 6.2, 7.4, 8.4, 9.6, 8.8, 7.2]), np.interp(number, [0, 12], [36, 62]), down=True)

    # Tail fin: a fan with a rounded hind edge.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [100.0, 99.9, 99.4, 98.6, 97.5, 95.6])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 2.6, 5.2, 7.0, 8.1, 8.5])
    caudal = [((86.6 * U, y(5.7 * t)), (tip * U, y(height))) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [8.0, 11.5, 14.6, 16.4, 16.4, 14.8]), np.radians(-3 + 27 * t)
        base = np.array([0.3 * t, 2.1 * t])
        pectoral.append((tuple(base * U), tuple((base + length * np.array([np.cos(angle), np.sin(angle)])) * U)))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.1, -1.1, 5), [(11.4, 2.6), (12.0, 0.9), (10.6, -1.1), (8.0, -2.4), (5.6, -2.9)])]
    more = dict(pad=0.014, embed=0.044)
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 4, 8, DORSAL_SPLIT], **more),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 5, 10, 12], **more),
        "anal": Fin(anal, [0, 3, 8, 12], **more),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], pad=0.014, embed=0.060),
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
PECTORAL_ORIGIN = np.array([5.75 * U, y(-3.6), z(29.0)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.44, -0.22, 0.88], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.9 * U, y(-12.2), z(31.5)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.26, 0.92], [0.80, 0.60, 0.0])
# The fins fold by shrinking towards a pivot at the hind end of their base, so that they sink into the body and never lift off it.
DORSAL_1_PIVOT = (0, float(y(13.0)), z(40.0))
DORSAL_2_PIVOT = (0, float(y(top(DORSAL_END) - 1.0)), z(DORSAL_END))
ANAL_PIVOT = (0, float(y(bot(ANAL_END) + 1.0)), z(ANAL_END))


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
    lip, hinge, floor = tip[3] * inset + (0, 0.006, 0.004), back[3] * inset + (0, 0.006, 0), back[4] * inset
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
        reach = 0.024 + 0.40 * ring[:, 0].max()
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
    chin.rings[1] = chin.rings[1] * (1.02, 1, 1) - (0, 0.002, 0)     # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-2.2), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat square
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

    rim, dome = circle(EYE_RIM * 1.082, -0.002, 8), circle(0.72, 0.017, 8)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.010, 4, 45)]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. Lengths and
# heights are percent of the length again. Flanks are painted lighter than they look alive, because the game
# lights those that face east or west only by half.

TURQUOISE = (92, 232, 206)              # on the head and back, bluer towards the belly
AZURE = (112, 214, 244)
SCALE = (1.85, 1.75)                    # length and height of a scale of the flank: some 32 in a row
TAIL_SPOT = dict(d=82.2, h=-0.9, a=1.75, b=1.55)
# The wavy lines on the head: from the snout under the eye to the gill cover, and across that.
LINES = [
    [(4.6, 3.6), (7.8, 3.8), (10.4, 4.6)],
    [(14.0, 7.3), (16.0, 6.6), (17.0, 4.6), (16.6, 2.2), (14.6, 0.7), (11.8, 0.1), (9.6, -1.1), (7.2, -2.0)],
    [(15.8, -0.4), (13.2, -1.2), (11.0, -2.6), (8.0, -3.7)],
    [(16.8, 8.0), (18.8, 6.8), (19.6, 4.4), (19.0, 1.8), (17.5, -0.2), (15.6, -1.9), (13.2, -2.9), (11.2, -4.4), (8.6, -5.2)],
    [(19.2, -1.4), (17.4, -2.7), (15.0, -3.8), (13.0, -5.2), (10.8, -6.1)],
    [(19.4, -3.4), (17.4, -4.6), (15.0, -5.7), (13.0, -6.8)],
    [(20.2, -5.4), (18.0, -6.5), (15.6, -7.5)],
    [(20.0, 7.1), (22.4, 7.4), (25.2, 8.6)],
    [(20.4, 5.3), (22.0, 5.7)],
    [(20.2, 3.1), (21.9, 3.4), (23.2, 4.9), (24.8, 6.4)],
    [(20.0, 1.0), (22.2, 1.4), (24.0, 2.6), (25.7, 2.4), (26.1, 1.0), (25.0, -0.6)],
    [(20.3, -0.8), (22.2, -0.5), (23.6, 0.6)],
    [(20.6, -2.5), (22.4, -2.3), (23.4, -1.0)],
    [(24.6, -2.0), (23.6, -3.8), (21.6, -4.1)],
    [(17.8, -8.7), (20.2, -7.4), (22.4, -5.8)]]
# Short strokes on forehead and nape, which break up into the dots of the back.
STROKES = [[(8.6, 5.7), (10.4, 6.4)], [(12.2, 8.1), (14.8, 8.7)], [(16.9, 9.5), (19.0, 9.3)], [(15.0, 10.0), (16.5, 10.7)], [(20.6, 10.6), (21.6, 9.3)], [(18.6, 11.2), (19.6, 11.6)]]
FORM = ([0.0, 0.06, 0.20, 0.45, 0.70, 0.90, 1.0], [0.93, 0.98, 1.02, 1.03, 1.0, 0.97, 0.98])


def scales(d, h):
    """`h` is a height measured along the skin, so that scales are not drawn out on the back. For each point the place
    within its scale, both ways from the middle in percent of the length, a random number for the scale, and the place
    of the middle of the scale."""
    squeeze = np.interp(d, [40, 74], [1.0, 0.74])           # the rows draw together towards the tail
    rows = h / (SCALE[1] * squeeze)
    row = np.floor(rows)
    along = d / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    # no two dots sit quite alike, or the fish would look printed
    a = along - column - 0.5 + 0.26 * (paintkit.cell_random(column, row, 6) - 0.5)
    b = rows - row - 0.5 + 0.30 * (paintkit.cell_random(column, row, 7) - 0.5)
    return a * SCALE[0], b * SCALE[1], paintkit.cell_random(column, row, 5), (column + 0.5 - 0.5 * (row % 2)) * SCALE[0], (row + 0.5) * SCALE[1] * squeeze


def even(colour, k):
    """The facets that look up are lit far more than the flank below them; paint takes part of that step back."""
    return colour * np.where(k < 2.05, 0.90, 1.18)[..., None]


def blotches(d, h, chance):
    """Five dark clouds under the dorsal fin and four between them on the lower flank, frayed along the scales. 0..1."""
    wide = 0.75 * (noise(d * 0.30, h * 0.30, 21) - 0.5) + 0.40 * (noise(d * 0.75, h * 0.75, 22) - 0.5) + 0.22 * (chance - 0.5)
    dark = np.zeros(np.shape(d))
    for at, high, a, b in ((31, 9.5, 3.3, 5.6), (42, 9.0, 3.5, 6.4), (53, 7.5, 3.4, 5.4), (64, 4.5, 3.2, 4.4), (75, 2.6, 2.6, 3.2),
                           (36.0, -3.4, 2.9, 2.7), (47.5, -4.0, 3.2, 3.2), (59.0, -2.8, 2.8, 2.5), (70.0, -2.2, 2.4, 2.0)):
        dark = np.maximum(dark, step(1.30, 0.55, np.hypot((d - at) / a, (h - high) / b) + wide))
    return dark


def trunk(form, d, h, skin_h, k, t):
    """Every scale carries a dot, so that rows of dots run along the flank, over dark clouds."""
    a, b, chance, mid_d, mid_h = scales(d, skin_h)
    rim = step(0.62, 0.95, np.hypot(a + 0.15, b))
    cloud = blotches(0.5 * (d + mid_d), 0.5 * (skin_h + mid_h), chance)
    ridge = step(0.03, 0.07, t)                             # no dots on the very edge of the back
    if form == "male":
        colour = ramp(t, [0.0, 0.12, 0.30, 0.46, 0.62, 0.80, 0.93, 1.0], [(150, 66, 38), (176, 78, 40), (208, 92, 42), (232, 112, 48), (246, 134, 62), (252, 156, 92), (250, 176, 130), (240, 186, 156)])
        colour = colour * (1 - (0.24 * cloud + 0.10 * rim) * step(0.95, 0.8, t))[..., None]
        size = np.interp(t, [0.0, 0.35, 0.70, 0.90, 1.0], [0.40, 0.46, 0.62, 0.66, 0.50]) * (0.62 + 0.62 * chance) * ridge + 0.01
        dot = step(1.18, 0.82, np.hypot(a / 0.82, b / 1.12) / size)
        tone = ramp(t, [0.0, 0.40, 0.75, 1.0], [(106, 214, 176), TURQUOISE, AZURE, (150, 214, 246)])
        low = step(0.58, 0.74, t)                           # below, the turquoise spreads until only orange dots are left of the ground
        colour = mix(colour, tone, dot * np.where(chance > 0.16, 0.86, 0.25) * (1 - 0.30 * cloud) * (1 - low))
        below = mix(ramp(t, [0.58, 0.78, 0.92, 1.0], [(132, 206, 186), (160, 220, 214), (196, 224, 214), (226, 214, 192)]), (120, 110, 84), 0.45 * cloud)
        below = mix(below, (232, 118, 50), 0.88 * step(0.80, 0.54, np.hypot(a / 0.95, b)) * np.where(chance > 0.12, 1.0, 0.4) * step(1.0, 0.90, t))
        colour = mix(colour, below, low)
    else:
        colour = ramp(t, [0.0, 0.12, 0.30, 0.46, 0.60, 0.76, 0.90, 1.0], [(104, 84, 50), (122, 98, 58), (150, 120, 74), (180, 146, 94), (208, 176, 124), (234, 212, 172), (250, 238, 214), (252, 246, 230)])
        colour = colour * (1 - 0.10 * rim * step(0.92, 0.8, t))[..., None]
        colour = mix(colour, (88, 58, 38), 0.66 * cloud * step(0.95, 0.80, t))
        # brown dots on the pale lower side, pale ones on the brown upper side
        dot = step(1.20, 0.76, np.hypot(a / 0.88, b / 1.10) / (0.42 + 0.26 * chance))
        low = step(0.44, 0.56, t)
        colour = mix(colour, (150, 92, 50), 0.52 * dot * low * step(0.97, 0.86, t) * np.where(chance > 0.2, 1.0, 0.4))
        colour = mix(colour, (222, 212, 170), 0.40 * ridge * step(0.56, 0.30, np.hypot(a, b)) * (1 - low) * np.where(chance > 0.3, 1.0, 0.35))
    return even(colour, k)


def tail_spot(colour, d, h):
    away = np.hypot((d - TAIL_SPOT["d"]) / TAIL_SPOT["a"], (h - TAIL_SPOT["h"]) / TAIL_SPOT["b"])
    return mix(colour, (18, 16, 22), 0.97 * step(1.12, 0.92, away))


def paint_skin(form, mask, attrs):
    x, v, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / U, v / U - AXIS
    skin_h = (SKIN_CORNER[1] - np.mgrid[0:HEIGHT, 0:WIDTH][0] - 0.5) / (DENSITY * U) - AXIS
    colour = trunk(form, d, h, skin_h, k, t)
    # the stalk takes the colour of the fin between the bases of its rays
    colour = mix(colour, even(np.array(CAUDAL_BASE[form], float), k) * 0.92, np.maximum(0.70 * step(81, 86, d), 0.85 * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL + 1.0, ring)))
    colour = colour * (1 - 0.17 * (ring > FIRST_CAUDAL) * (k > 2.05))[..., None]     # its rounded end looks back and would shine
    colour = tail_spot(colour, d, h)
    head = ring <= GILL_RING
    colour = np.where(head[..., None], paint_head(form, d, h, skin_h, k, ring, t), colour)
    colour = colour * np.interp(t, *FORM)[..., None]
    # a darker line where the fins stand
    colour *= (1 - 0.18 * (t < 0.03) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * (t > 0.975) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.30 * step(GILL_RING + 1.12, GILL_RING + 1.01, ring) * step(1.6, 2.1, k) * step(5.6, 5.0, k) * (ring > GILL_RING + 0.5))[..., None]
    return paint_mouth(form, colour, d, h)


def paint_head(form, d, h, skin_h, k, ring, t):
    fleck = noise(d * 0.6, skin_h * 0.6, 4)
    side = step(1.7, 2.1, k) * step(5.8, 5.2, k)
    if form == "male":
        head = ramp(t, [0.0, 0.16, 0.34, 0.50, 0.75, 1.0], [(140, 68, 42), (170, 78, 42), (212, 96, 42), (240, 124, 46), (250, 140, 56), (250, 160, 96)])
        head = mix(head, ramp(h, [-5, 0, 4, 7], [(250, 176, 120), (226, 156, 104), (170, 128, 88), (136, 104, 74)]), 0.85 * step(9.5, 3.5, d))     # a plain, paler snout
    else:
        head = ramp(t, [0.0, 0.16, 0.34, 0.50, 0.75, 1.0], [(108, 90, 54), (124, 104, 62), (156, 130, 78), (214, 186, 126), (240, 224, 180), (252, 246, 230)])
        head = mix(head, ramp(h, [-5, -1, 3, 7], [(240, 222, 180), (206, 176, 122), (146, 116, 70), (114, 92, 56)]), 0.7 * step(10, 4, d))
    head = head * (0.94 + 0.12 * fleck)[..., None]
    # The cheek ends in a soft crease, the gill cover in a thin membrane.
    behind = d - np.interp(h, [-9.0, -6.5, -2.5, 4.0], [14.0, 17.8, 19.9, 20.0])
    head = head * (1 - 0.13 * side * step(0.55, 0.2, np.abs(behind)) + 0.05 * side * np.exp(-((d - 15.0) / 3.2) ** 2 - ((h + 3.4) / 2.2) ** 2))[..., None]
    fade = step(5.5, 9.0, d)                                # the lines begin softly behind the lips
    # a slight tremble, so that no line runs as if ruled
    wave = 0.95 * (noise(d * 0.62, h * 0.62, 31) - 0.5), 1.25 * (noise(d * 0.62, h * 0.62, 32) - 0.5)
    near = np.min([paintkit.polyline_distance(d + wave[0], h + wave[1], points)[0] for points in LINES], axis=0)
    stroke = np.min([paintkit.polyline_distance(d, h, points)[0] for points in STROKES], axis=0) + 0.5 * step(0.09, 0.05, t)     # not across the ridge
    if form == "male":
        tone = ramp(h, [-9.0, -3.0, 2.0], [AZURE, (88, 224, 226), TURQUOISE])
        head = mix(head, (120, 190, 90), 0.45 * step(0.85, 0.45, near) * fade)
        head = mix(head, tone, 0.92 * step(0.46, 0.26, near) * (0.35 + 0.65 * fade))
        head = mix(head, TURQUOISE, 0.85 * step(0.52, 0.34, stroke))
        a, b, chance, _, _ = scales(d, skin_h)              # dots on nape and breast lead over to those of the trunk
        dots = step(0.62, 0.44, np.hypot(a, b)) * (chance > 0.3) * np.maximum((h > 9.6) * (d > 20.5), (h < np.interp(d, [15, 22, 27], [-9.4, -7.6, -5.0])) * (d > 14))
        head = mix(head, np.where((h > 0)[..., None], np.array(TURQUOISE, float), np.array(AZURE, float)), 0.80 * dots)
        comma, depth = (24, 92, 80), 0.92
    else:
        # brown lines between pale blue ones, much fainter than in males
        head = mix(head, (150, 98, 54), 0.42 * step(1.7, 1.1, near) * step(0.44, 0.70, near) * fade * step(8.0, 6.0, h))
        head = mix(head, (190, 208, 190), 0.50 * step(0.46, 0.26, near) * fade)
        head = mix(head, (74, 56, 36), 0.45 * step(0.50, 0.68, fleck) * step(0.36, 0.26, t) * step(7, 12, d))
        head = mix(head, (190, 182, 140), 0.42 * step(0.52, 0.34, stroke))
        comma, depth = (54, 40, 34), 0.90
    # The dark comma behind the eye: a crescent that hugs it and thins out downwards.
    crescent = step(0.25, -0.15, np.hypot(d - 15.7, h - 4.5) - 3.25) * step(2.95, 3.25, np.hypot(d - EYE["d"], h - EYE["h"])) * step(15.2, 15.9, d) * step(1.0, 1.7, h)
    head = mix(head, comma, depth * crescent)
    edge = (GILL_RING - ring) * side
    head = mix(head, TURQUOISE if form == "male" else (226, 216, 180), (0.70 if form == "male" else 0.40) * (edge > 0.005) * (edge < 0.07) * (k > 2.6))
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * U / EYE["radius"]
    return head * (1 - 0.16 * step(1.40, 1.08, socket) * (1 - crescent))[..., None] * even(np.ones(3), k)


def paint_mouth(form, head, d, h):
    """The thick upper lip, the cleft of the mouth, and the nostril."""
    above = h - mouth(d)
    lip = np.interp(d, [0.0, 3.4, 5.2], [1.15, 1.05, 0.2])
    head = mix(head, (250, 196, 148) if form == "male" else (222, 194, 146), 0.80 * (d < 4.9) * (above > 0) * (above < lip))
    head = mix(head, (120, 72, 50), 0.35 * (d < 4.9) * step(0.30, 0.12, np.abs(above - lip - 0.12)))
    head = mix(head, (70, 40, 34), 0.78 * (d > 0.3) * (d < MOUTH_CORNER + 0.6) * step(0.32, 0.20, np.abs(above - 0.08)))
    return mix(head, (60, 44, 32), 0.60 * (np.hypot(d - 9.4, h - 4.9) < 0.30))


def paint_jaw(form, attrs):
    """A thick pale lower lip over the chin."""
    k = attrs[..., 3]
    if form == "male":
        return ramp(k, [0.0, 0.50, 0.75, 1.6, 3.0], [(255, 208, 172), (255, 214, 180), (214, 142, 98), (250, 176, 120), (250, 180, 136)])
    return ramp(k, [0.0, 0.50, 0.75, 1.2, 3.0], [(236, 212, 170), (244, 224, 186), (196, 164, 116), (240, 222, 182), (252, 246, 230)])


def paint_eye(form, attrs):
    """A narrow orange ring round the pupil, in a wide olive one."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if form == "male":
        colour = ramp(radius, [0.40, 0.60, 0.68, 0.84, 0.96, 1.08], [(255, 150, 50), (255, 112, 36), (216, 170, 58), (170, 160, 62), (124, 126, 54), (150, 106, 50)])
    else:
        colour = ramp(radius, [0.40, 0.56, 0.66, 0.84, 0.96, 1.08], [(255, 170, 80), (238, 96, 48), (190, 160, 84), (162, 144, 80), (120, 104, 60), (134, 110, 68)])
    colour = colour * (1 + 0.10 * np.clip(b, -1, 1))[..., None]
    colour = np.where((radius < 0.41)[..., None], np.array((14, 20, 18), float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.11)[..., None], (240, 246, 244), colour)
    return colour, radius <= EYE_RIM


CAUDAL_BASE = {"male": (206, 122, 58), "female": (184, 156, 100)}
THIN = 0.17 * U     # half the thickness of a drawn ray


def cut(m, dip=0.05):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along >= -0.12) & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def saw(m, number):
    """Between the spines the skin is attached behind each tip and hangs down towards the next."""
    spiny = step(16.5, 14.5, number)
    return cut(m, 0.04) & (m.along <= 1 - spiny * 0.20 * np.clip(m.across, 0, 1) ** 0.7) | (m.ray < THIN) & (m.along <= 1.0) & (m.along > -0.12)


def beads(m, rows, size):
    """Dots on the membrane, one between two rays in each of the given heights, staggered from one ray to the next."""
    shift = np.where(m.cell % 2 == 0, 0.35, -0.35) * (rows[1] - rows[0]) + 0.05 * (paintkit.cell_random(m.cell, 3, 8) - 0.5)
    return sum((np.hypot((m.across - 0.5) * m.gap / U / 0.55, (m.along - row - shift) / size) < 1) for row in rows) > 0


def paint_dorsal(first):
    """One fin on two sheets; `first` is the number of the ray the sheet begins with."""
    def painter(form, m, p, q):
        number = first + m.position * (m.count - 1)
        soft = step(14, 18, number)
        outline = saw(m, number)
        if form == "male":
            colour = mix(ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(186, 84, 42), (200, 98, 50), (170, 92, 56), (110, 118, 100)]),
                         ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(204, 104, 48), (214, 132, 60), (180, 136, 70), (110, 140, 116)]), soft)
            colour = mix(colour, (104, 48, 32), 0.32 * (m.ray < THIN))
            colour = mix(colour, (96, 210, 206), 0.80 * beads(m, (0.24, 0.50, 0.74), 0.075))
            tip = m.along > np.interp(number, [0, 14, 18, 24], [0.76, 0.80, 0.91, 0.91])
            return np.where(tip[..., None], np.array((78, 176, 214), float), colour), outline
        colour = mix(ramp(m.along, [0.0, 0.40, 1.0], [(136, 108, 62), (172, 144, 92), (188, 150, 100)]), ramp(m.along, [0.0, 0.40, 1.0], [(170, 140, 84), (206, 182, 128), (222, 204, 156)]), soft)
        colour = mix(colour, (126, 74, 42), 0.45 * step(0.45, 0.62, noise(number * 0.42, m.along * 1.6, 9)) * step(0.05, 0.3, m.along))
        colour = mix(colour, (116, 76, 44), 0.42 * (m.ray < THIN))
        clear = (m.along > 0.45) & (m.along < 0.90) & (m.ray > 0.62 * U) & (number > 16)
        return colour, outline & ~clear
    return painter


def paint_anal(form, m, p, q):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [(236, 148, 86), (214, 132, 70), (160, 136, 92), (96, 146, 150)])
        colour = mix(colour, (120, 70, 44), 0.30 * (m.ray < THIN))
        colour = mix(colour, (100, 214, 222), 0.80 * beads(m, (0.24, 0.48, 0.71), 0.07))
        return np.where((m.along > 0.89)[..., None], np.array((74, 156, 230), float), colour), cut(m, 0.06)
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(222, 196, 142), (206, 176, 122), (214, 192, 146)])
    colour = mix(colour, (134, 82, 48), 0.45 * step(0.45, 0.62, noise(m.position * 5.5, m.along * 1.6, 12)) * step(0.05, 0.3, m.along))
    colour = mix(colour, (130, 88, 52), 0.40 * (m.ray < THIN))
    return colour, cut(m, 0.06) & ~((m.along > 0.55) & (m.along < 0.88) & (m.ray > 0.62 * U))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = ramp(m.along, [0.0, 0.40, 0.75, 1.0], [CAUDAL_BASE[form], (196, 140, 62), (160, 136, 76), (100, 140, 130)])
        colour = mix(colour, (124, 82, 40), 0.36 * (m.ray < THIN))
        colour = mix(colour, (98, 214, 210), 0.78 * beads(m, (0.20, 0.42, 0.64, 0.82), 0.055))
        colour = np.where(((m.along > 0.94) | (outer > 0.965) & (m.along > 0.4))[..., None], np.array((78, 172, 220), float), colour)
    else:
        colour = ramp(m.along, [0.0, 0.5, 1.0], [CAUDAL_BASE[form], (212, 190, 132), (226, 208, 158)])
        colour = mix(colour, (140, 98, 58), 0.42 * (m.ray < THIN))
        colour = mix(colour, (164, 116, 70), 0.40 * beads(m, (0.22, 0.46, 0.68), 0.05))
    return colour, cut(m, 0.02)


def paint_pectoral(form, m, p, q):
    """Clear: coloured rays with slits between them that let the flank show through."""
    tones = [(236, 140, 60), (240, 172, 66), (238, 190, 80), (232, 196, 104)] if form == "male" else [(206, 166, 104), (222, 190, 128), (228, 204, 150), (232, 214, 170)]
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], tones)
    colour = mix(colour, (190, 104, 40) if form == "male" else (160, 118, 72), 0.45 * (m.ray < THIN))
    slit = (m.along > 0.30) & (m.along < 0.92) & (m.ray > 0.42 * U)
    return colour, cut(m) & ~slit


def paint_pelvic(form, m, p, q):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(190, 120, 80), (106, 130, 118), (62, 130, 152)])
        colour = mix(colour, (48, 88, 104), 0.35 * (m.ray < THIN))
        return np.where(((m.along > 0.91) | (m.position < 0.07))[..., None], np.array((52, 116, 184), float), colour), cut(m)
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(196, 174, 134), (172, 146, 104), (166, 142, 104)])
    return mix(colour, (120, 86, 54), 0.40 * (m.ray < THIN)), cut(m)


PAINTERS = {"dorsal_1": paint_dorsal(0), "dorsal_2": paint_dorsal(DORSAL_SPLIT), "anal": paint_anal, "caudal": paint_caudal,
            "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": {"mouth": (128, 84, 74), "gills": (176, 144, 96), "gills_dark": (104, 78, 48), "chin": (236, 212, 170)},
         "male": {"mouth": (128, 72, 60), "gills": (196, 100, 56), "gills_dark": (126, 60, 38), "chin": (252, 200, 160)}}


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
            seam = mask & ~fin_alpha & (near < 0.38 * U) & (up < 0.93)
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
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows. Two strong strokes of the pectoral fins a second lift it a hair each time,
    # while a gentle wave of two beats a second runs down the body.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 3.0, 60), ("tail", 5.0, 115), ("caudal_fin", 7.5, 175)], cycles=2)
    paddle(swim, 2, 58, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.016 * animkit.sine(phase, 2, 60), 0))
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
    rest = 6.6 * U - y(0)       # lying on its flank
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.18 * max(0.0, -curl(phase)) + 0.06 * max(0.0, curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.5, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        for colour_form, file in TEXTURES.items():
            paintkit.save(ASSETS / f"textures/entity/{file}.png", *paint(colour_form, fish, fin_parts))
