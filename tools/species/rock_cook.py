"""Rock cook or small-mouthed wrasse (Centrolabrus exoletus): model, two textures and animations.

    python tools/species/rock_cook.py            writes the four asset files
    python tools/species/rock_cook.py --layout   writes textures that show the layout instead

An adult of 13 cm total length at real size: 16 units to the block, so 2.08 units from the snout to the end of the
tail fin. Lengths `d` behind the snout and heights `h` above the axis of the body are given in percent of the total
length, as measured on four photographs of fish seen exactly from the side: greatest depth 26 %, a mouth of less than
3 % at the tip of a pointed snout, eye at 10 %, edge of the gill cover at 23 %, one long dorsal fin from 23 to 73 %,
anal fin from 54 to 75 %, tail stalk 10.5 %, a fan of a tail fin with a slightly rounded edge. The fins have the usual
numbers of rays (D XIX,6; A V,7): five spines in the anal fin, where other wrasses of these coasts have three.

One model carries two textures. The usual one is a colourful adult without breeding colours: every scale carries a spot, red-brown on the back and golden
on the flank, in a net of lilac edges, blue lines run over snout and cheek, and the tail fin
has its dark crescent. The male wears the blue of the breeding season: a shining net on the back, a lilac belly, broad
blue lines on the head and blue streaks and edges on the fins, with the golden spots still showing.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "rock_cook"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 2.08
U = LENGTH / 100    # one percent of the length
DENSITY = 3.0 / U   # texels per unit: three to the percent, so a texel is 0.4 mm of fish
EYE_DENSITY = 4.6 / U
AXIS = 22.2         # height of the axis above the ground, so that the belly is at 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return (h + AXIS) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.95, -1.05, 1.25),
    (1.2, 3.75, -1.80, 1.60),
    (2.8, 4.60, -2.70, 2.00),
    (5.0, 6.00, -4.00, 2.60),
    (10.0, 8.60, -6.80, 3.75),
    (15.0, 10.65, -9.10, 4.70),
    (20.0, 12.05, -10.70, 5.45),
    (25.0, 12.95, -11.70, 5.95),
    (31.0, 13.35, -12.40, 6.20),
    (39.0, 13.40, -12.60, 6.20),
    (48.0, 12.60, -12.40, 5.80),
    (57.0, 10.80, -11.20, 4.95),
    (66.0, 8.20, -8.60, 3.80),
    (74.0, 5.90, -6.10, 2.55),
    (79.0, 5.20, -5.30, 1.95),
    (84.0, 5.40, -5.45, 1.45),
])
MOUTH_CORNER = 2.8
JOINTS = (48.0, 74.0, 84.0)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. An oval, compressed from the sides, a little fuller below.
BODY_SHAPE = [(0.44, 0.045), (0.83, 0.205), (1.00, 0.550), (0.87, 0.800), (0.48, 0.960)]
TAIL_SHAPE = [(0.50, 0.055), (0.88, 0.225), (1.00, 0.560), (0.88, 0.800), (0.52, 0.950)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there; on the snout it is the lip
STEP = (0.0, 0.0, 0.0065, 0.0120, 0.0115, 0.0070, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: a very small mouth at the tip of the snout, slanting down a little."""
    return 0.95 - d * 0.75 / MOUTH_CORNER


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
    middle = (0, y(m) - 0.0015, z(d))
    # Thick lips: the snout ends blunt.
    snout = swept([(0, y(t), z(d)), (0.60 * half_width(d), y(t - 0.12 * (t - m)), z(d)), (0.96 * half_width(d), y(t - 0.45 * (t - m)), z(d)),
                     (1.0 * half_width(d), y(m), z(d)), middle, middle, middle], [0.40, 0.18, 0.0, 0.0, 0.0, 0.0, 0.0])
    corner = section(MOUTH_CORNER, [(0.48, 0.040), (0.88, 0.140), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([16.0, 16.0, 16.0, 16.0, 14.8, 12.8, 11.5], [(0.45, 0.038), (0.84, 0.145), (1.0, 0.570), (0.87, 0.800), (0.48, 0.962)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays flat, for the eye to sit on.
    at = 9.6
    eye = section([at, at, at, at, 9.2, 8.4, 7.6], [(0.46, 0.038), (0.88, 0.16), (1.0, 0.56), (0.86, 0.800), (0.47, 0.962)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (16.0 - MOUTH_CORNER)
    gill = section([19.6, 20.0, 22.0, 23.4, 20.6, 17.2, 14.8], [(0.44, 0.045), (0.83, 0.175), (1.0, 0.550), (0.88, 0.800), (0.48, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a rounded edge between the rays of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(0) + (end[:, 1] - y(0)) * 0.97
    end[:, 2] += np.array([0.8, 1.3, 2.0, 2.4, 2.0, 1.3, 0.8]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([26.5, 28.5, 31.0, 31.0, 30.0, 28.5, 27.5], BODY_SHAPE),
            section(39.0, BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE),
            section(57.0, BODY_SHAPE),
            section(66.0, BODY_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(79.0, TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 11, 13
EYE = dict(d=9.9, h=2.60, radius=2.95 * U)
EYE_RIM = 1.12      # the skin around the eye reaches this far; the texture is cut out round there
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 1.16 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (268, 2), "jaw": (312, 2), "mouth": (336, 2), "gills": (346, 2), "gills_dark": (356, 2), "chin": (366, 2), "caudal": (268, 46),
          "dorsal_1": (2, 104), "dorsal_2": (104, 104), "anal": (104, 148), "pectoral": (326, 46), "pelvic": (330, 100)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 23.0, 73.0, 54.0, 75.0
DORSAL_RAYS, DORSAL_SPLIT = 25, 12      # the ray that ends the front part of the fin and begins the rear part
SPINES, ANAL_SPINES = 19, 5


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
    return lean(bases, np.interp(number, [0, 1, 3, 10, 17, 19, 21, 23, 24], [2.4, 3.8, 5.0, 5.6, 6.2, 7.8, 8.8, 8.4, 6.6]), np.interp(number, [0, 9, 17, 24], [36, 42, 50, 58]))


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    dorsal = dorsal_rays()
    number = np.arange(12)
    anal = lean(np.linspace(ANAL_START, ANAL_END, 12), np.interp(number, [0, 1, 2, 4, 6, 9, 10, 11], [2.6, 4.2, 5.2, 6.2, 8.0, 8.4, 7.6, 6.0]), np.interp(number, [0, 11], [36, 60]), down=True)

    # Tail fin: a fan with a slightly rounded hind edge.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [100.0, 99.7, 98.7, 97.3, 95.4, 92.0])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 0.93, 1.0], [0, 3.6, 7.0, 9.0, 10.0, 9.7])
    caudal = [((85.0 * U, y(-0.05 + 5.1 * t)), (tip * U, y(-0.05 + height))) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [7.0, 10.0, 12.6, 14.0, 13.8, 12.4]), np.radians(-3 + 27 * t)
        base = np.array([0.3 * t, 1.9 * t])
        pectoral.append((tuple(base * U), tuple((base + length * np.array([np.cos(angle), np.sin(angle)])) * U)))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.1, -1.1, 5), [(10.0, 2.6), (11.0, 1.1), (10.0, -0.9), (7.8, -2.2), (5.6, -2.8)])]
    more = dict(pad=0.0115, embed=0.032)
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 2, 5, 9, DORSAL_SPLIT], **more),
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT:], [0, 5, 7, 10, 12], **more),
        "anal": Fin(anal, [0, 2, 5, 8, 11], **more),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], pad=0.0115, embed=0.043),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], **more),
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
PECTORAL_ORIGIN = np.array([5.25 * U, y(-4.6), z(24.6)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.44, -0.10, 0.88], [-0.05, 1, 0.10])
PELVIC_ORIGIN = np.array([1.8 * U, y(-11.7), z(30.5)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.30, 0.92], [0.80, 0.60, 0.0])
# The fins fold by shrinking towards a pivot at the hind end of their base, so that they sink into the body and never lift off it.
DORSAL_1_PIVOT = (0, float(y(12.2)), z(40.0))
DORSAL_2_PIVOT = (0, float(y(top(DORSAL_END) - 0.8)), z(DORSAL_END))
ANAL_PIVOT = (0, float(y(bot(ANAL_END) + 0.8)), z(ANAL_END))


SKIN_CORNER = np.zeros(2)   # set by build(): what to add to a coordinate of the unrolled skin


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, y(0), 0))
    body = model.bone("body", "root", (0, y(0), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER + 0.2))))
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
                name = "gills_dark" if k <= 2 else "gills"      # under the brown of the back
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Palate and back of the mouth.
    tip, back = loft.rings[0], loft.rings[1]
    inset = np.array([0.90, 1, 1])
    lip, hinge, floor = tip[3] * inset + (0, 0.004, 0.003), back[3] * inset + (0, 0.004, 0), back[4] * inset
    body.add([lip, lip * left, hinge * left, hinge], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge, hinge * left, floor * left, floor], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # Front of the snout: the upper lip.
    for a, b in ((0, 1), (1, 2), (2, 3)):
        points = [tip[a], tip[b], tip[b] * left, tip[a] * left]
        flat = [loft.flat[0][j] + (0.6, -0.6 * (j == WIDEST)) + corner for j in (a, b, b, a)]
        body.add(points, flat, outward=(0, 0, -1), island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in (a, b, b, a)], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # On the midline nothing opens, so back and belly need one face each.
    for index, mesh, chosen in ((FIRST_REAR, rear, (1, 2, 3, 4, 5)), (FIRST_TAIL, tail, (1, 2, 3, 4, 5)), (FIRST_CAUDAL, caudal, (1, 3, 5))):
        ring, flat, girth = loft.rings[index], loft.flat[index], loft.girth[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.017 + 0.40 * ring[:, 0].max()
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
    chin = Loft([swept(chin_points(0.0, 0.96), (0.08, 0.16, 0.38, 0.55)), chin_points(MOUTH_CORNER)], DENSITY, anchor=0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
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

    rim, dome = circle(EYE_RIM * 1.155, -0.0015, 6), circle(0.74, 0.012, 6)
    faces = [[rim[j], rim[(j + 1) % 6], dome[(j + 1) % 6], dome[j]] for j in range(6)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 5, 0))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.008, 4, 45)]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. Lengths and
# heights are percent of the length again. Flanks are painted lighter than they look alive, because the game
# lights those that face east or west only by half.

BLUE = (134, 176, 255)
RIM = (156, 200, 246)                   # the pale blue edge of the fins
SCALE = (2.05, 2.05)                    # length and height of a scale of the flank: about 34 in a row
# The blue lines of the head: from the snout to the eye, below the eye round to its hind edge, over the cheek, over the eye and behind it.
LINES = [[(3.4, 1.9), (6.4, 2.3)], [(3.2, -0.9), (5.4, -1.4), (8.0, -2.6), (11.2, -2.6), (13.8, -0.6), (14.3, 1.6)],
         [(4.6, -2.9), (8.0, -4.6), (12.0, -4.9), (15.2, -3.4)], [(3.4, 3.7), (6.4, 5.4), (9.0, 6.6)], [(13.8, 4.0), (16.6, 5.6), (21.0, 5.9)]]
MALE_LINES = [[(17.6, 4.0), (18.4, 1.8), (17.8, -0.4)], [(17.8, -5.6), (19.6, -3.4), (19.4, -1.6)], [(12.6, 6.3), (14.6, 7.6), (18.6, 8.4)]]    # more of them on the gill cover and behind the eye
SHINE = (116, 208, 255)                 # the blue of a male
FORM = ([0.0, 0.06, 0.20, 0.45, 0.70, 0.90, 1.0], [0.92, 0.97, 1.02, 1.03, 1.0, 0.97, 0.98])


def scales(d, h):
    """`h` is a height measured along the skin, so that scales are not drawn out on the back. How much a point belongs to
    the spot in the middle of its scale, and a random number for each scale."""
    squeeze = np.interp(d, [45, 80], [1.0, 0.62])           # the rows draw together towards the tail
    rows = h / (SCALE[1] * squeeze)
    row = np.floor(rows)
    along = d / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    a, b = along - column - 0.5, rows - row - 0.5
    return step(0.56, 0.26, np.hypot(1.45 * a, 0.80 * b)), paintkit.cell_random(column, row, 5)


def even(colour, k):
    """The facets that look up are lit far more than the flank below them; paint takes part of that step back."""
    return colour * np.interp(k, [1.7, 2.0, 2.2], [0.73, 0.86, 1.0])[..., None]


def trunk(form, d, h, skin_h, k):
    """Back, flank and belly: spots of the scales and the net between them."""
    spot, chance = scales(d, skin_h)
    high = (h - bot(d)) / (top(d) - bot(d)) + 0.05 * (chance - 0.5)     # 0 on the belly, 1 on the back; the zones end along scales
    stops = [0.10, 0.25, 0.37, 0.62, 0.77, 0.94]
    spots = ramp(high, stops, [(255, 234, 230), (250, 214, 150), (244, 184, 36), (236, 160, 32), (194, 100, 56), (160, 80, 58)])
    net = ramp(high, stops, [(255, 240, 242), (255, 238, 236), (255, 238, 200), (250, 216, 180), (202, 156, 168), (158, 120, 164)])
    if form == "male":
        spots = ramp(high, stops, [(236, 208, 236), (240, 196, 160), (240, 176, 44), (226, 146, 40), (166, 74, 48), (138, 58, 50)])
        net = ramp(high, stops, [(218, 202, 255), (212, 200, 255), (206, 204, 255), (170, 202, 255), (104, 196, 255), (92, 172, 246)])
        # on the back the blue shines on some scales more than on others
        net = mix(net, (118, 82, 124), 0.55 * step(0.62, 0.80, high) * step(0.55, 0.35, noise(d * 0.22, skin_h * 0.40, 9)))
    # towards the tail the gold fades to brown
    hind = 0.55 * step(58, 84, d) * step(0.10, 0.40, high)
    spots, net = mix(spots, (190, 124, 72), hind), mix(net, (120, 176, 250) if form == "male" else (216, 178, 172), hind)
    spot = spot * step(18, 26, d)
    colour = mix(net, spots, (0.12 if form == "male" else 0.30) + (0.80 if form == "male" else 0.62) * spot)
    return even(colour * (1 + 0.06 * (chance - 0.5))[..., None], k)


def paint_skin(form, mask, attrs):
    x, v, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / U, v / U - AXIS
    skin_h = (SKIN_CORNER[1] - np.mgrid[0:HEIGHT, 0:WIDTH][0] - 0.5) / (DENSITY * U) - AXIS
    colour = trunk(form, d, h, skin_h, k)
    # the stalk takes the colour of the fin between the bases of its rays
    colour = mix(colour, CAUDAL_ROOT[form], 0.55 * step(82.5, 85.0, d)) * np.where(ring > FIRST_CAUDAL + 0.02, 0.78, 1.0)[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, skin_h, k, ring), colour)
    behind = ring > GILL_RING + 0.5
    # the orange crescent at the base of the pectoral fin, edged dark in front
    crescent = np.hypot((d - 25.9) / 2.5, (h + 4.3) / 3.1)
    colour = mix(colour, (242, 142, 40), 0.90 * step(1.05, 0.85, crescent) * step(26.2, 25.4, d) * behind)
    colour = colour * np.interp(t, *FORM)[..., None]
    # a darker line where the fins stand
    colour *= (1 - 0.16 * (t < 0.03) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * (t > 0.975) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.26 * step(GILL_RING + 1.16, GILL_RING + 1.01, ring) * step(1.6, 2.1, k) * step(5.6, 5.0, k) * behind)[..., None]
    return paint_mouth(colour, d, h)


def paint_head(form, d, h, skin_h, k, ring):
    """A smooth head: red-brown above, golden cheeks, a pale throat and blue lines."""
    fleck = noise(d * 0.75, skin_h * 0.75, 4)
    high = (h - bot(d)) / (top(d) - bot(d)) + 0.05 * (fleck - 0.5)
    head = ramp(high, [0.12, 0.30, 0.44, 0.60, 0.76, 0.95], [(255, 242, 240), (252, 228, 212), (240, 196, 146), (226, 146, 98), (192, 106, 70), (164, 88, 66)])
    if form == "male":
        head = ramp(high, [0.12, 0.30, 0.44, 0.60, 0.76, 0.95], [(220, 206, 255), (218, 200, 250), (222, 168, 164), (200, 112, 88), (170, 80, 66), (142, 66, 62)])
    gold = np.exp(-((d - 17.6) / 3.6) ** 2 - ((h + 0.4) / 3.8) ** 2)
    head = head * (1 + 0.20 * (fleck - 0.5) * step(0.5, 0.7, high))[..., None]
    head = mix(head, (252, 204, 48), (0.75 if form == "male" else 0.92) * np.clip(1.25 * gold, 0, 1))
    head = mix(head, (238, 176, 160), 0.55 * step(7.0, 2.0, d))         # a rosy snout
    # behind the head the colours of the trunk begin
    head = mix(even(head, k), trunk(form, d, h, skin_h, k), step(17.0, 22.5, d) * step(0.50, 0.66, high))
    side = step(1.95, 2.15, k) * step(5.8, 5.2, k)
    # The cheek ends in a soft crease, the gill cover in a thin membrane.
    behind = d - np.interp(h, [-8.5, -6.0, -2.5, 2.5], [11.5, 14.6, 16.4, 16.6])
    head = head * (1 - 0.13 * side * step(0.60, 0.2, np.abs(behind)))[..., None]
    edge = (GILL_RING - ring) * side
    head = mix(head, (255, 232, 196), 0.40 * (edge > 0.05) * (edge < 0.16) * (k > 2.6))
    for points in LINES + (MALE_LINES if form == "male" else []):
        away = paintkit.polyline_distance(d, skin_h, points)[0]
        head = mix(head, even(np.array(SHINE, float), k), 0.95 * step(0.62, 0.36, away)) if form == "male" else mix(head, BLUE, 0.80 * step(0.50, 0.26, away))
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * U / EYE["radius"]
    return head * (1 - 0.13 * step(1.45, 1.10, socket))[..., None]


def paint_mouth(head, d, h):
    """The thick upper lip, the cleft of the mouth, and the nostril."""
    above = h - mouth(d)
    lip = np.interp(d, [0.0, 1.6, 3.1], [1.45, 1.30, 0.45])
    head = mix(head, (120, 62, 54), 0.50 * (d < 3.2) * (above >= lip) * (above < lip + 0.36))      # the fold that sets the lip off
    head = mix(head, (255, 216, 204), 0.90 * (d < 3.2) * (above > 0) * (above < lip))
    head = mix(head, (96, 48, 44), 0.75 * (d > 0.2) * (d < MOUTH_CORNER + 0.5) * step(0.36, 0.24, np.abs(above - 0.10)))
    return mix(head, (96, 54, 46), 0.55 * (np.hypot(d - 5.7, h - 4.0) < 0.30))


def paint_jaw(attrs):
    """A thick pale lower lip over the chin."""
    return ramp(attrs[..., 3], [0.0, 0.50, 0.75, 1.2, 3.0], [(255, 220, 208), (255, 232, 222), (190, 128, 114), (246, 214, 204), (255, 240, 236)])


def paint_eye(attrs):
    """A coppery iris with a pale ring close round the dark pupil, and thin blue at its rim."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.0, 0.50, 0.60, 0.72, 0.86, 0.96, 1.1], [(255, 226, 170), (255, 224, 166), (232, 146, 96), (216, 122, 84), (222, 142, 92), (158, 146, 200), (190, 120, 90)])
    colour = np.where((radius < 0.45)[..., None], np.array((14, 26, 30), float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.18)) < 0.10)[..., None], (244, 250, 250), colour)
    return colour, radius <= EYE_RIM


CAUDAL_ROOT = {"female": (178, 122, 78), "male": (128, 84, 86)}
THIN = 0.0036       # half the thickness of a drawn ray


def cut(m, dip=0.05):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along >= -0.12) & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def paint_dorsal(first):
    """One fin on two sheets; `first` is the number of the ray the sheet begins with."""
    def painter(form, m, p, q):
        number = first + m.position * (m.count - 1)
        spiny = step(SPINES + 0.5, SPINES - 1.5, number)
        colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(164, 88, 58), (182, 112, 62), (168, 112, 70), (140, 100, 84)])
        # between the spines faint blue streaks lean with them, as in life
        streak = (np.abs(m.across - 0.5) < 0.17) & (m.along > 0.16) & (m.along < 0.62)
        colour = mix(colour, (120, 146, 226), 0.55 * streak)
        colour = mix(colour, (104, 58, 46), 0.35 * (m.ray < THIN))
        colour = np.where((m.along > 0.86)[..., None], np.array(RIM, float), colour)
        if form == "male":
            colour = ramp(m.along, [0.0, 0.30, 1.0], [(134, 66, 50), (150, 84, 58), (120, 76, 70)])
            colour = mix(colour, SHINE, 0.85 * (np.abs(m.across - 0.5) < 0.24) * (m.along > 0.12) * (m.along < 0.68))
            colour = np.where((m.along > 0.82)[..., None], np.array(SHINE, float), colour)
        return colour, cut(m, 0.24 * spiny + 0.05)
    return painter


def paint_anal(form, m, p, q):
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(238, 196, 170), (226, 158, 104), (204, 128, 84), (176, 110, 88)])
    streak = (np.abs(m.across - 0.5) < 0.17) & (m.along > 0.18) & (m.along < 0.66)
    colour = mix(colour, (140, 160, 236), 0.55 * streak)
    colour = mix(colour, (142, 82, 66), 0.30 * (m.ray < THIN))
    colour = np.where((m.along > 0.88)[..., None], np.array(RIM, float), colour)
    if form == "male":
        colour = ramp(m.along, [0.0, 0.30, 1.0], [(214, 180, 206), (196, 112, 78), (158, 84, 68)])
        colour = mix(colour, SHINE, 0.85 * (np.abs(m.across - 0.5) < 0.24) * (m.along > 0.10) * (m.along < 0.70))
        colour = np.where((m.along > 0.83)[..., None], np.array(SHINE, float), colour)
    return colour, cut(m, 0.05 + 0.16 * step(ANAL_SPINES, ANAL_SPINES - 1.5, m.position * (m.count - 1)))


def paint_caudal(form, m, p, q):
    """A brown root, pale golden rays, the dark crescent and a pale rim. The crescent reaches further forward at both corners."""
    outer = np.abs(m.position - 0.5) * 2
    at = m.along + 0.20 * outer ** 2.5
    colour = ramp(at, [0.0, 0.10, 0.22, 0.44], [CAUDAL_ROOT["female"], (188, 134, 82), (255, 232, 176), (246, 212, 146)])
    colour = mix(colour, (156, 104, 62), 0.42 * (m.ray < THIN) * step(0.05, 0.2, at))
    dark = mix(np.broadcast_to(np.array((46, 42, 56), float), colour.shape), (92, 72, 62), 0.7 * (m.ray < THIN))
    colour = mix(colour, dark, step(0.50, 0.72, at))
    rim = np.interp(outer, [0, 0.8, 1], [0.89, 0.89, 0.84])
    colour = np.where((m.along > rim)[..., None], np.array(RIM, float), colour)
    if form == "male":      # the pale base gives way to brown, set with blue streaks between the rays
        colour = ramp(at, [0.0, 0.25, 0.55, 0.80], [CAUDAL_ROOT[form], (172, 104, 70), (118, 66, 58), (58, 46, 62)])
        cell = np.floor(m.position * (m.count - 1)).astype(int) % 2
        start, end = 0.20 + 0.10 * cell, 0.62 + 0.10 * cell
        colour = mix(colour, SHINE, 0.90 * (np.abs(m.across - 0.5) < 0.26) * (m.along > start) * (m.along < end))
        colour = np.where((m.along > 0.875)[..., None] | (outer > 0.94)[..., None] & (m.along > 0.45)[..., None], np.array(SHINE, float), colour)
    return colour, cut(m, 0.015)


def paint_pectoral(form, m, p, q):
    """Clear: pale rays with slits between them that let the flank show through, orange at the root."""
    colour = ramp(m.along, [0.0, 0.14, 0.30, 1.0], [(240, 140, 44), (244, 172, 84), (244, 208, 154), (246, 224, 194)])
    colour = mix(colour, (206, 146, 96), 0.45 * (m.ray < THIN))
    slit = (m.along > 0.28) & (m.along < 0.92) & (m.ray > 0.0084)
    return colour, cut(m) & ~slit


def paint_pelvic(form, m, p, q):
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(160, 146, 172), (140, 150, 192), (96, 156, 214)] if form == "male" else [(168, 146, 142), (158, 146, 150), (142, 152, 174)])
    return mix(colour, (126, 112, 120), 0.40 * (m.ray < THIN)), cut(m)


PAINTERS = {"dorsal_1": paint_dorsal(0), "dorsal_2": paint_dorsal(DORSAL_SPLIT), "anal": paint_anal, "caudal": paint_caudal,
            "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": {"mouth": (140, 78, 74), "gills": (222, 170, 120), "gills_dark": (140, 74, 54), "chin": (246, 208, 196)},
         "male": {"mouth": (140, 78, 74), "gills": (190, 160, 200), "gills_dark": (118, 66, 66), "chin": (246, 208, 200)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda form, mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(form, mask, attrs)[mask]
        alpha |= mask
    for name, plain in PLAIN[form].items():
        a, b = LAYOUT[name]
        colour[b:b + PATCH, a:a + PATCH], alpha[b:b + PATCH, a:a + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(attrs))]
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
            seam = mask & ~fin_alpha & (near < 0.0080) & (up < 0.93)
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

    # Hovering before the rocks: the pectoral fins scull, one a little after the other, the tail sways, the fish breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.6, 50), ("tail", 2.4, 100), ("caudal_fin", 3.6, 150)])
    paddle(idle, 5, 46, 21, 18, lift=-6, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.016 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: the wrasse rows. Three strokes of the pectoral fins a second lift it a hair each time,
    # while a gentle wave of two beats a second runs down the body.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -1.1, 0), ("rear", 2.8, 60), ("tail", 4.6, 115), ("caudal_fin", 7.0, 175)], cycles=2)
    paddle(swim, 3, 58, 42, 24)
    swim.track("root", "position", lambda phase: (0, -0.012 * animkit.sine(phase, 3, 60), 0))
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
    rest = 6.3 * U - y(0)       # lying on its flank
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.13 * max(0.0, -curl(phase)) + 0.04 * max(0.0, curl(phase)), 0))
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
