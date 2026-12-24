"""Thicklip grey mullet (Chelon labrosus): model, texture and animations.

    python tools/species/thicklip_grey_mullet.py            writes the three asset files
    python tools/species/thicklip_grey_mullet.py --layout   writes a texture that shows the layout instead

A fish of rocky coasts, harbours and estuaries, 45 cm total length at real size: 16 units to the block, so 7.2 units
from the lip to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the tail, `x` to the right. Only `finish` turns that into units.
Proportions are measured on photographs from the side of a fresh fish and of living ones: the gill cover ends at
21.5 %, the body is 21 % deep, the four spines stand at 43.5 %, the soft dorsal fin at 64 % above the anal fin, which
begins at 61 %; the tail is forked to 92.5 %. The eye is bare, without a fatty lid. The upper lip is a thick,
even band along the front of the mouth, a little higher than half the eye; the profile of the head runs on into it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "thicklip_grey_mullet"
WIDTH, HEIGHT = 256, 192
UNIT = 7.2 / 100    # units of the game to one percent of the length
DENSITY = 2.8       # texels to one percent
EYE_DENSITY = 5.2

# Outline of head and trunk behind the lip: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.4, 2.4, -3.2, 3.6),
    (4.7, 3.8, -4.0, 4.4),
    (8.0, 5.5, -5.0, 5.5),
    (13.0, 7.5, -6.1, 6.7),
    (17.0, 8.7, -7.0, 7.3),
    (22.0, 9.8, -8.1, 7.7),
    (30.0, 10.9, -9.4, 7.9),
    (40.0, 11.2, -9.9, 7.7),
    (50.0, 10.8, -9.5, 6.9),
    (58.0, 9.8, -8.1, 5.8),
    (65.0, 8.3, -6.4, 4.7),
    (72.0, 6.5, -4.7, 3.6),
    (78.0, 5.2, -3.8, 2.7),
    (84.0, 4.8, -3.7, 1.9),
    (87.0, 4.9, -3.8, 1.6),
])
LOWEST = -9.9                     # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.7
JOINTS = (50.0, 72.0, 84.0)       # body | rear | tail | caudal fin
AXIS = 0.55                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The trunk is widest low down, so that nearly the whole silver flank
# leans to the light and only the white belly turns from it.
BODY_SHAPE = [(0.42, 0.030), (0.69, 0.100), (0.86, 0.235), (1.00, 0.60), (0.92, 0.80), (0.58, 0.945)]
REAR_SHAPE = [(0.41, 0.034), (0.69, 0.115), (0.85, 0.250), (1.00, 0.58), (0.92, 0.78), (0.58, 0.935)]
TAIL_SHAPE = [(0.46, 0.05), (0.76, 0.17), (0.92, 0.32), (1.00, 0.54), (0.92, 0.73), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.12, 0.34, 0.50, 0.48, 0.30, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It falls a little towards its corners."""
    return -0.75 - d * 1.15 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.90 * w, b + 0.45 * (m - b), d), (0.56 * w, b + 0.10 * (m - b), d), (0, b, d)]


def lip(points):
    """Half ring of the upper lip through five points, from the middle to the mouth. The lip runs round the snout, so
    each point lies further back than the last. The points after the fourth are the palate, along the line of the mouth."""
    ring = [tuple(point) for point in points]
    front, (w, back) = ring[0][2], ring.pop()
    for share in (1.0, 0.6, 0.3, 0.0):
        d = front + (back - front) * share ** 2
        ring.append((share * w, mouth(d), d))
    return np.array(ring, float)


def rings():
    # The skull is flat from eye to eye and turns down to the cheek in a rounded edge.
    corner = np.array([(0, 1.95, 1.45), (1.65, 1.85, 1.70), (2.95, 1.38, 2.40), (3.95, 0.25, 3.70), *chin_points(MOUTH_CORNER)])
    cheek = section([13.4, 13.4, 13.4, 13.3, 13.0, 12.4, 11.0, 9.8], [(0.47, 0.018), (0.81, 0.075), (0.965, 0.195), (1.0, 0.66), (0.89, 0.83), (0.54, 0.96)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([8.0, 8.0, 8.0, 8.0, 8.0, 7.7, 7.0, 6.4], [(0.49, 0.012), (0.84, 0.058), (0.985, 0.150), (1.0, 0.66), (0.89, 0.83), (0.54, 0.96)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (8.0 - corner[k][2]) / (cheek[k][2] - corner[k][2])
    gill = section([17.6, 17.9, 19.0, 20.8, 21.9, 20.9, 17.6, 14.6], [(0.43, 0.026), (0.75, 0.102), (0.93, 0.240), (1.0, 0.58), (0.94, 0.78), (0.60, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (2.2, 2.8, 3.6, 4.2, 4.3, 3.8, 3.0, 2.2)
    return [
        # the lip: its lower rim, its rounded front and its upper side, which goes on in the line of the snout
        lip([(0, -0.35, 0.22), (1.50, -0.40, 0.50), (2.70, -0.60, 1.25), (3.45, -0.95, 2.40), (3.60, 2.90)]),
        lip([(0, 0.38, 0.00), (1.60, 0.33, 0.30), (2.95, 0.06, 1.05), (3.82, -0.42, 2.35), (3.97, 3.30)]),
        lip([(0, 1.45, 0.72), (1.66, 1.37, 1.00), (3.02, 0.98, 1.72), (4.02, 0.06, 3.05), (4.24, 4.05)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([29.0, 29.0, 29.0, 29.2, 29.6, 29.4, 27.6, 26.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, REAR_SHAPE),
        section(65.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 10, 13, 15
EYE = dict(d=8.2, y=1.05, radius=1.85)
SOCKET = 1.16    # the skin round the eye is seen this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 94), "dorsal_1": (56, 94), "dorsal_2": (100, 94), "anal": (152, 94), "pectoral": (204, 94),
          "pelvic": (56, 138), "eye": (100, 138), "jaw": (128, 138), "mouth": (152, 138), "gills": (152, 148)}
LIP_ROOM = 4.58     # texels before the tip of the snout, for the skin of the lip
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES_START, SPINES_END = 43.5, 49.6
DORSAL_START, DORSAL_END = 64.0, 72.4
ANAL_START, ANAL_END = 61.0, 71.0


def slope(start, end):
    """How steeply the back falls along the base of a fin, in radians."""
    return np.arctan2(top(start) - top(end), end - start)


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Four spines close together, a low triangle; the membrane runs out behind the last one.
    dorsal_1 = lean([SPINES_START, 44.6, 45.9, 47.4, SPINES_END], [9.2, 9.0, 7.6, 5.4, 1.0], [42, 48, 55, 62, 70])
    # One spine and eight rays; the hind edge is deeply hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.8], np.linspace(DORSAL_START + 2.0, DORSAL_END, 7)])
    dorsal_2 = lean(bases, [6.0, 10.2, 9.8, 7.8, 6.0, 4.9, 4.3, 4.1, 4.5], [47, 50, 52, 53, 55, 58, 62, 67, 74])
    # Three spines and nine rays, larger than the fin above it and as hollow.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6, ANAL_START + 1.3], np.linspace(ANAL_START + 2.3, ANAL_END, 9)])
    anal = lean(bases, [3.2, 7.4, 11.0, 11.4, 10.0, 8.1, 6.6, 5.6, 5.0, 4.6, 4.5, 4.8], [38, 41, 42, 43, 45, 47, 50, 53, 57, 61, 66, 72], down=True)

    # Tail fin: broad, on a strong stalk; the lobes are wide and end in blunt points.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], [92.5, 92.7, 93.9, 95.9, 98.1, 99.5, 100.0, 98.6])
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], [0, 1.3, 3.8, 7.0, 10.1, 12.1, 13.1, 13.2])
    caudal = [((84.2 + 1.4 * (1 - s), AXIS + 4.1 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [4.4, 6.0, 8.2, 10.8, 13.0, 14.2, 14.2, 13.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 3]))
        base = np.array([0.3 * t, 1.45 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 8):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.4, 7.2, 9.0, 10.4, 10.6, 9.8])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 9]))
        base = np.array([0.0, 1.2 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4], pad=0.4, embed=1.4),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 8], pad=0.4, embed=1.4),
        "anal": Fin(anal, [0, 3, 6, 11], pad=0.4, embed=1.4),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 2, 4, 7], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.95, 3.3, 23.0])
PECTORAL_ALONG = unit([0.38, -0.07, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 1, -0.1]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.6, -9.1, 33.0])
PELVIC_ALONG = unit([0.34, -0.40, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 1.2, 50))
    body = model.bone("body", "root", (0, 1.2, 33))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -1.9, 5.0))
    model.bone("dorsal_fin_1", "body", (0, float(top(SPINES_START)), SPINES_START))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_START)), DORSAL_START))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), ANAL_START))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    # The front of the lip bends under itself, so along the head its texture follows the skin instead of Z.
    for i in reversed(range(CORNER_RING)):
        way = np.linalg.norm(loft.rings[i + 1] - loft.rings[i], axis=1)
        loft.flat[i][:, 0] = loft.flat[i + 1][:, 0] - np.minimum(way, way[0]) * DENSITY
    corner = np.array([LAYOUT["skin"][0] + LIP_ROOM, LAYOUT["skin"][1] - loft.bounds()[0][1]])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))


    # Front of the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + (0.5, -2.2 * (j >= WIDEST)) + corner for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It is nearly as wide as the skin over it, or it would catch the light at another angle and show as a line.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.91, 0.955, 1) + centre - (0, 0, 0.7 + 0.28 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. Its lip is thin and lies behind the upper one.
    def jaw_ring(front, back, w, low, tongue):
        """Half ring from the middle of the tongue to the middle of the chin, swept back like the lip above it."""
        m = mouth(back)
        return np.array([(0, mouth(front) - tongue, front), (w, m - 0.06, back), (0.90 * w, low + 0.45 * (m - low), back - 0.1), (0.56 * w, low + 0.10 * (m - low), (front + back) / 2), (0, low, front)])
    chin = Loft([jaw_ring(0.60, 2.6, 3.15, -2.10, 0.05), jaw_ring(1.6, 3.5, 3.92, -2.95, 0.4),
                 np.array([(0, mouth(5.0) - 0.4, 5.0), *(np.array(chin_points(5.0, 1.03)) - (0, 0.12, 0))])], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.9, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([front[j] * (side, 1, 1) for j in corners], [(chin.flat[0][1][0] + 1.0, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
    close_far_snout(model, loft, corner)
    finish(model)
    return model, parts


def close_far_snout(model, loft, corner):
    """From afar the lips have no front, and the swept lower one would leave the snout a beak: this sweeps the
    foremost points of the chin round like the lip above them and closes the front."""
    tip, mesh = loft.rings[0], model.far["body"]
    back = tip[WIDEST, 2]
    chin = set()
    for face in mesh.faces:
        for i, (x, y, d) in enumerate(face.points):
            if y < tip[WIDEST, 1] - 1e-6 and abs(d - back) < 1e-6:
                face.points[i] = (x, y, 1.0 + (back - 1.0) * (x / tip[WIDEST, 0]) ** 2)
                chin.add((round(abs(x), 6), y, face.points[i][2]))
    chin = sorted(chin)     # from the middle outwards
    front = lambda j: loft.flat[0][j] + corner + (1, -2.2 * (j == WIDEST))
    for side in (1, -1):
        mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[0], tip[3], tip[WIDEST], chin[0])], [front(j) for j in (0, 3, WIDEST, WIDEST)],
                 outward=(0, 0, -1), island="skin", mirrored=True)
        for inner, outer in zip(chin, chin[1:]):
            mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[WIDEST], outer, inner)], [front(1)] * 3,
                     outward=(0, 0, -1), island="skin", mirrored=True)


def in_game(point):
    x, y, d = point
    return x * UNIT, 0.2 + (y - LOWEST) * UNIT, (d - 50) * UNIT


def finish(model):
    """Turns percent of the length into units of the game, the middle of the fish at z = 0."""
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    # the simple skin shares some faces with the full one
    for face in {id(face): face for mesh in [*(bone.mesh for bone in model.bones.values()), *model.far.values()] for face in mesh.faces}.values():
        face.points = [in_game(point) for point in face.points]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. No fatty lid lies over
    them, only a narrow rim of skin round them. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.15), circle(0.72, 0.42)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.10, 0.70)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Slate above, bright silver on the flanks, white below. Painted bright: a flank that faces east or west shows
# little more than half of it.
GIRTH = [0.00, 0.08, 0.16, 0.23, 0.31, 0.42, 0.56, 0.72, 1.00]
BACK_TO_BELLY = (GIRTH, [(70, 80, 84), (78, 89, 93), (98, 110, 113), (142, 154, 156), (204, 213, 215), (236, 243, 246), (250, 254, 255), (255, 255, 255), (255, 255, 254)])
# The dark edges between the scales: a net on the back, hardly there on the silver.
NET = (GIRTH, [(34, 41, 46), (38, 46, 51), (50, 59, 64), (84, 95, 100), (150, 161, 166), (196, 205, 210), (222, 229, 232), (246, 248, 249), (255, 255, 254)])
# The stripes along the rows of scales.
STRIPE = (GIRTH, [(48, 56, 61), (50, 59, 64), (56, 66, 71), (74, 85, 91), (92, 103, 110), (108, 119, 127), (132, 143, 150), (200, 207, 211), (255, 255, 254)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.7, 3.05, 3.40, 3.9, 5.0, 7.0],
                  [(66, 76, 78), (70, 80, 81), (84, 94, 93), (132, 141, 138), (186, 192, 187), (232, 236, 233), (250, 252, 251), (255, 255, 255), (255, 255, 254)])
MIDDLE_ROW = ([21.0, 40.0, 60.0, 87.0], [2.2, 2.3, 1.7, 0.6])       # the stripe that the others run beside
FIRST_STRIPE, LAST_STRIPE = -4, 2               # seven of them, counted from the one in the middle
FIRST_SCALE, SCALE = 20.6, 4                    # where the scales begin, and their length in texels: about 46 along the flank
ROW = ([22.0, 45.0, 60.0, 72.0, 84.0], [1.90, 1.95, 1.75, 1.42, 1.26])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 in the middle of the flank and negative above it. The rows run
    parallel to each other and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2], *MIDDLE_ROW)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, and the numbers of row and column. Scales are rounded behind and
    each covers the one after it. They are whole texels long, which keeps the net regular."""
    place = (xs - np.floor(LAYOUT["skin"][0] + 5 + FIRST_SCALE * DENSITY)) / SCALE
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        shift = 0.5 * (j % 2)
        reach = 1 - 0.80 * np.abs((row - j) / 0.8) ** 1.35
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * SCALE, j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, j, i = best
    return rim, np.clip(1 - rim / SCALE, 0, 1), j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, j, i = scales(xs, row)
    _, _, before_j, before_i = scales(xs - 1, row)
    base = (before_j != j) | (before_i != i)    # the texel behind the edge of the scale before
    chance = paintkit.cell_random(i, j + 40, 5)

    colour = ramp(t, *BACK_TO_BELLY)
    # a cool blue sheen on the silver, a breath of brass where the back begins, both in large soft patches
    colour = mix(colour, (196, 218, 238), 0.34 * step(0.30, 0.46, t) * step(0.84, 0.62, t) * (0.2 + 0.8 * noise(d / 12, t * 4, 8)))
    colour = mix(colour, (196, 190, 150), 0.22 * step(0.10, 0.20, t) * step(0.36, 0.26, t) * (0.3 + 0.7 * noise(d / 9 + 3, t * 5, 9)))
    colour *= (1 + 0.06 * (chance - 0.5) * step(0.9, 0.6, t))[..., None]
    # The middle of each scale on the back is lighter, its edge dark.
    colour = mix(colour, (208, 220, 226), 0.24 * step(0.2, 0.7, u) * step(0.03, 0.14, t) * step(0.42, 0.28, t))
    colour = mix(colour, ramp(t, *NET), 0.40 * base * step(0.80, 0.50, t))
    # The stripes, a little lighter at the rim of every scale. Above them the back is too dark to show any.
    number = np.round(row)
    here = (number >= FIRST_STRIPE) & (number <= LAST_STRIPE)
    strength = np.interp(number, [FIRST_STRIPE, FIRST_STRIPE + 1, 0, LAST_STRIPE], [0.55, 0.78, 0.80, 0.50])
    along = np.interp(d, [22, 31, 80, 87], [0.30, 1.0, 1.0, 0.65])
    colour = mix(colour, ramp(t, *STRIPE), here * strength * along * step(0.36, 0.14, np.abs(row - number)) * (0.84 + 0.16 * (u < 0.75)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.16, 0.30, 0.62, 0.80, 1.0], [0.88, 0.96, 1.0, 1.0, 1.0, 0.97, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # the end of the stalk stands steeper than the belly side before it; this evens the step out
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL) * step(3.95, 4.05, k) * step(5.05, 4.95, k))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * ((d > SPINES_START) & (d < SPINES_END) | (d > DORSAL_START) & (d < DORSAL_END)) - 0.08 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - 0.12 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.6, ring))[..., None]   # the last scales are dusky like the fin
    # the shadow behind the gill cover, and the mere hint of a dark spot above the base of the pectoral fin
    colour *= (1 - 0.32 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.0) * (k < 6.4))[..., None]
    colour = mix(colour, (84, 94, 102), 0.55 * step(1.1, 0.5, np.hypot((d - 23.4) / 1.3, (y - 4.4) / 1.3)) * (k > 2))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """A slate crown, a silver cheek and gill cover with brassy flecks where the dark ends, white below, and
    the thick band of the lip."""
    fleck = noise(d / 1.9, t * 13, 2)
    head = ramp(k + 0.34 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs, ys, 3) - 0.5))[..., None]
    # scales cover the crown as far as the snout; towards the nape it takes on the tone of the back
    rim, u, j, i = scales(xs, rows(d, ring, t))
    head *= (1 + (0.10 * step(0.4, 0.9, u) - 0.14 * step(0.3, 0.1, u)) * step(6, 12, d) * step(3.0, 2.6, k))[..., None]
    head = mix(head, ramp(t, *BACK_TO_BELLY), 0.75 * step(13, 20, d) * step(3.05, 2.8, k))

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-5.4, -4.2, -1.8, 1.2, 3.8, 6.4], [9.4, 12.0, 14.0, 14.4, 14.0, 13.2]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 6.0)
    head *= (1 - 0.10 * ~behind * (d > 5) * (y < 4.5) * sides * step(1.3, 0.2, crease))[..., None]
    head = mix(head, (154, 162, 164), 0.55 * sides * (crease < 0.22) * step(5.4, 4.6, y))
    # brassy flecks behind the eye and over the top of the gill cover, never one golden spot
    brass = step(0.42, 0.72, noise(d / 1.5, y / 1.3, 4)) * step(5.6, 4.2, y) * step(-0.6, 1.4, y) * step(10.4, 11.6, d) * step(21.6, 20.0, d)
    head = mix(head, (204, 190, 138), 0.42 * brass)
    dusk = step(0.45, 0.75, noise(d / 1.7 + 9, y / 1.5, 12)) * step(6.4, 5.0, y) * step(1.4, 3.6, y) * step(10.4, 11.6, d)
    head = mix(head, (120, 128, 126), 0.45 * dusk)
    head = mix(head, (200, 220, 234), 0.40 * behind * sides * step(0.40, 0.75, noise(d / 2.6, y / 2.2, 6)) * step(2.4, 0.6, y))
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (250, 252, 252), 0.75 * (ring > GILL_RING - 0.10) * step(2.8, 3.3, k) * (k < 6.7))
    head = mix(head, (138, 148, 152), 0.50 * (np.abs(ring - GILL_RING + 0.14) < 0.035) * (k > 2.6) * (k < 6.4))

    # The lip: a greyish pink band, only a little lighter than the cheek, that fades into the grey of the snout. Its
    # front and upper side look into the light, so they are painted darker than the sides.
    lip_colour = ramp(ring, [0.0, 0.8, 1.6, 2.4, 3.0], [(208, 191, 185), (206, 192, 187), (190, 183, 178), (152, 155, 151), (112, 119, 116)])
    lip_colour *= np.interp(k, [0, 2, 3, 4], [0.90, 0.94, 1.10, 1.20])[..., None]
    head = np.where((ring < CORNER_RING)[..., None], lip_colour, head)
    head = mix(head, (92, 90, 88), 0.34 * (np.abs(ring - 2.45) < 0.40) * (k < 4.05))        # the fine crease behind it
    head = mix(head, (142, 104, 98), 0.62 * (ring < CORNER_RING) * (k > 3.88))
    # two nostrils between lip and eye
    for at, across in ((5.4, 2.55), (6.4, 2.62)):
        head = mix(head, (38, 44, 48), 0.62 * (np.hypot((d - at) / 0.34, (k - across) / 0.16) < 1))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(214, 197, 191), (226, 214, 209), (248, 246, 244), (255, 255, 255), (255, 255, 254)])
    # the front of the chin looks into the light, which the rest does not
    colour = mix(colour, (166, 153, 148), 0.9 * step(1.0, 0.5, ring))
    colour = mix(colour, (176, 170, 168), 0.35 * (np.abs(k - 1.7) < 0.14) * (ring > 0.3))      # fold under the lower lip
    return mix(colour, (150, 112, 106), 0.55 * (k < 1.12) * (ring > 0.2))


def paint_eye(attrs):
    """A dark slate eye: only a narrow ring round the pupil shines, as all over the photographs."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.2, 0.4, 0.95], [(150, 164, 174), (104, 118, 130), (72, 84, 96), (48, 58, 68)])
    colour = np.where((radius < 0.64)[..., None], ramp(b, [-0.6, 0.6], [(255, 255, 252), (226, 232, 230)]), colour)
    colour = np.where((radius < 0.47)[..., None], (10, 13, 20), colour)
    colour = np.where((radius > 0.93)[..., None], (40, 48, 56), colour)
    skin = ramp(b, [-1.2, -0.4, 0.4, 1.2], [(244, 247, 246), (222, 228, 226), (172, 180, 176), (108, 118, 116)])
    colour = np.where((radius > 1.03)[..., None], skin, colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.10)[..., None], (250, 250, 248), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.17   # half the thickness of a drawn ray


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_spines(m):
    """Four pale spines and a grey membrane, slightly cut out between their tips."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(142, 153, 157), (126, 137, 142), (98, 108, 114)])
    colour *= (1 + 0.06 * (noise(m.position * 14, m.along * 5, 21) - 0.5) - 0.16 * step(0.13, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.28, 0.19])) & (m.along <= 1.0) & (m.position < 0.80)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.8, 1.0], [(196, 204, 206), (182, 191, 194), (140, 150, 154)]), colour)
    return colour, (m.inside & (m.along <= 1 - 0.13 * np.sin(np.pi * m.across) * np.where(m.cell == 3, 0.4, 1.0))) | spines


def paint_dorsal(m):
    """Slate grey, darker at the tip, with a pale hind edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(142, 153, 157), (128, 140, 145), (108, 119, 125), (84, 94, 101)])
    colour *= (1 + 0.06 * (noise(m.position * 34, m.along * 5, 7) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (74, 84, 90), THIN, 0.40, branch=2, first=1)
    return mix(colour, (190, 200, 204), 0.45 * step(0.86, 0.94, m.along) * (m.position > 0.35)), cut(m)


def paint_anal(m):
    """Whitish, greyer towards its tip, the hind edge white."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(255, 255, 254), (240, 245, 247), (214, 222, 227), (190, 200, 206)])
    colour *= (1 + 0.05 * (noise(m.position * 22, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (166, 178, 186), THIN, 0.42, branch=2, first=2)
    return mix(colour, (255, 255, 255), 0.7 * step(0.84, 0.93, m.along) * (m.position > 0.4)), cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(238, 242, 243), (228, 233, 236), (212, 219, 223), (198, 206, 211)])
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.64 * rays_of(m, colour, (162, 173, 180), THIN, 0.40, branch=2, first=1), cut(m, 0.02)


def paint_caudal(m):
    """Blue-grey, dusky towards the hind edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.86, 1.0], [(214, 224, 229), (182, 196, 204), (160, 175, 185), (130, 145, 156), (84, 97, 108)])
    colour *= (1 + 0.06 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.13 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.18 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Grey with a dusky upper edge, pale at the root."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(160, 168, 171), (132, 141, 145), (112, 122, 127), (96, 106, 112)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (80, 90, 96), THIN, 0.34, branch=2, first=1)
    return np.where(((m.ray < 0.30) & (m.cell + m.across < 0.5))[..., None], (70, 80, 86), colour), cut(m, 0.015)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 116, 108)), ("gills", (120, 118, 112))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    ends = skin & (skin_attrs[..., 4] > FIRST_CAUDAL + 0.62 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2)
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 2, int(np.nonzero(skin)[1].max()) - 3:] = True
    alpha &= ~(beyond & ~skin) & ~ends
    painters = {"dorsal_1": paint_spines, "dorsal_2": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, spines, soft):
    """Lowers the dorsal fins to a share of their height. The slope of the base flattens with the fin, so it is
    turned by the difference and its base stays on the back."""
    for bone, height, fall in (("dorsal_fin_1", spines, slope(SPINES_START, SPINES_END)), ("dorsal_fin_2", soft, slope(DORSAL_START, DORSAL_END))):
        turn = np.degrees(fall - np.arctan(height * np.tan(fall)))
        clip.hold(bone, "scale", (1, height, 1)).hold(bone, "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins stand out and scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.80, 0.95)
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.8 lengths a second at two tail beats: the thick trunk stays stiff, the broad tail drives. The spines lie low.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.45, 0.85)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold_dorsal(dart, 0.16, 0.50)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 26)
    ground = (OUTLINE.columns["w"].max() - (1.2 - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.46 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    fold_dorsal(flop, 0.35, 0.60)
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
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
