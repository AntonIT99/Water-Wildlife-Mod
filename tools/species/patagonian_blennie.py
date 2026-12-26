"""Patagonian blennie (Eleginops maclovinus): model, texture and animations.

    python tools/species/patagonian_blennie.py            writes the three asset files
    python tools/species/patagonian_blennie.py --layout   writes a texture that shows the layout instead

No blenny but a cousin of the Antarctic icefishes, from the river mouths and cold coasts of southern South America. An
adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to the edge of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
that tip, `x` to the right. Only `finish` turns that into units.
Proportions are measured on photographs from the side of two fresh fish and checked on living ones held in the hand: the gill
cover ends at 23 %, the body is 17.5 % deep and nearly round, the tail stalk 6.7 % deep. The first dorsal fin stands from
30 to 38 %, the second from 39 to 82 %, highest in front, the anal fin from 46 to 78 %. The snout is blunt and hangs over a
small, low mouth with pink lips. Males and females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "patagonian_blennie"
WIDTH, HEIGHT = 512, 192
UNIT = 7.2 / 100    # units of the game to one percent of the length
DENSITY = 3.7       # texels to one percent
EYE_DENSITY = 6.0

# Outline of head and trunk behind the lip: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.4, 3.1, -3.4, 3.7),
    (4.9, 4.4, -4.2, 4.6),
    (8.0, 5.5, -5.3, 5.5),
    (13.0, 6.8, -6.8, 6.5),
    (18.0, 7.6, -7.9, 7.05),
    (24.0, 8.0, -8.9, 7.3),
    (32.0, 8.1, -9.5, 7.4),
    (40.0, 7.8, -9.4, 7.1),
    (46.0, 7.3, -8.9, 6.6),
    (54.0, 6.4, -7.7, 5.6),
    (62.0, 5.3, -6.2, 4.4),
    (70.0, 4.3, -4.7, 3.3),
    (77.0, 3.7, -3.5, 2.4),
    (84.0, 3.5, -3.1, 1.7),
    (87.0, 3.7, -3.2, 1.4),
])
LOWEST = -9.5                     # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.9
JOINTS = (46.0, 70.0, 84.0)       # body | rear | tail | caudal fin
HEART = -0.6                      # height at which root and body turn
AXIS = 0.2                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. A trunk nearly round, broad over the back; it is widest a little low, so
# that most of the flank leans to the light and only the white belly turns from it.
BODY_SHAPE = [(0.41, 0.034), (0.71, 0.120), (0.89, 0.275), (1.00, 0.63), (0.91, 0.82), (0.57, 0.952)]
REAR_SHAPE = [(0.42, 0.038), (0.71, 0.128), (0.88, 0.280), (1.00, 0.62), (0.91, 0.81), (0.57, 0.945)]
TAIL_SHAPE = [(0.46, 0.05), (0.76, 0.17), (0.91, 0.32), (1.00, 0.59), (0.92, 0.77), (0.60, 0.91)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.40, 0.56, 0.52, 0.32, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It lies low and falls towards its corners."""
    return -1.45 - d * 1.35 / MOUTH_CORNER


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
    each point lies further back than the last. The points after the fourth are the palate, the same for every ring:
    it begins behind the lowest rim of the lip, so that nothing of it shows under the snout."""
    ring = [tuple(point) for point in points]
    w, back = ring.pop()
    ring.append((w, mouth(back), back))
    ring += [(share * 3.6, -1.18 - 1.25 * share ** 2, 1.05 + 2.4 * share ** 2) for share in (0.6, 0.3, 0.0)]
    return np.array(ring, float)


def rings():
    corner = np.array([(0, 3.15, 1.9), (1.75, 3.0, 2.15), (3.15, 2.3, 2.95), (4.2, 0.9, 4.2), *chin_points(MOUTH_CORNER)])
    cheek = section([13.4, 13.4, 13.4, 13.3, 13.0, 12.4, 11.0, 9.8], [(0.44, 0.024), (0.77, 0.090), (0.95, 0.205), (1.0, 0.64), (0.89, 0.82), (0.54, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([8.0, 8.0, 8.0, 8.0, 8.0, 7.7, 7.0, 6.4], [(0.45, 0.020), (0.80, 0.075), (0.97, 0.150), (1.0, 0.64), (0.89, 0.82), (0.54, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (8.0 - corner[k][2]) / (cheek[k][2] - corner[k][2])
    # The gill cover: a blunt lobe above, from which the edge runs forward and down to the throat.
    gill = section([18.6, 19.2, 20.6, 22.4, 23.2, 21.6, 18.0, 15.0], [(0.42, 0.028), (0.73, 0.110), (0.90, 0.255), (1.0, 0.62), (0.92, 0.815), (0.58, 0.948)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.02
    fork[:, 2] += (2.0, 2.4, 2.9, 3.3, 3.4, 3.1, 2.6, 2.0)
    return [
        # the upper lip: its lower rim and its rounded front, then the blunt snout that hangs over it
        lip([(0, -1.25, 0.95), (1.55, -1.32, 1.20), (2.80, -1.60, 1.95), (3.55, -2.02, 3.10), (3.70, 3.55)]),
        lip([(0, -0.45, 0.42), (1.68, -0.54, 0.74), (3.05, -0.92, 1.60), (3.92, -1.52, 2.85), (4.08, 3.75)]),
        lip([(0, 0.95, 0.00), (1.72, 0.84, 0.34), (3.12, 0.34, 1.25), (4.05, -0.62, 2.75), (4.30, 4.25)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([29.5, 29.5, 29.5, 29.7, 30.0, 29.6, 27.8, 26.0], BODY_SHAPE),
        section(38.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(54.0, REAR_SHAPE),
        section(62.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(77.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 10, 13, 15
EYE = dict(d=7.9, y=2.05, radius=1.62)
SOCKET = 1.18    # the skin round the eye is seen this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (342, 2), "pectoral": (414, 2), "pelvic": (342, 62), "eye": (414, 62), "jaw": (446, 62), "mouth": (480, 62), "gills": (490, 62),
          "dorsal_2": (2, 116), "anal": (200, 116), "dorsal_1": (342, 116)}
LIP_ROOM = 12.4    # texels before the tip of the snout, for the skin of the lip
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINE_BASES = np.linspace(30.3, 37.6, 8)
SOFT_BASES = np.linspace(39.2, 81.5, 26)
ANAL_BASES = np.linspace(46.4, 77.5, 23)


def nearest(bases, d):
    return int(np.abs(bases - d).argmin())


# The long fins are cut where the body bends. For every part: its bone, the bone that carries it and its first ray.
DORSAL_PARTS = [("dorsal_fin_2_front", "body", 0), ("dorsal_fin_2", "rear", nearest(SOFT_BASES, JOINTS[0])), ("dorsal_fin_2_end", "tail", nearest(SOFT_BASES, JOINTS[1]))]
ANAL_PARTS = [("anal_fin", "rear", 0), ("anal_fin_end", "tail", nearest(ANAL_BASES, JOINTS[1]))]


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    count = np.arange(8)
    dorsal_1 = lean(SPINE_BASES, [5.6, 7.3, 7.6, 7.2, 6.4, 5.2, 3.8, 2.2], np.interp(count, [0, 7], [20, 62]))
    # Highest in front, then slowly lower: so it looks on every spread fin, not of one height.
    count = np.arange(len(SOFT_BASES))
    dorsal_2 = lean(SOFT_BASES, np.interp(count, [0, 1, 2, 5, 12, 20, 25], [7.6, 9.6, 9.8, 8.9, 7.4, 6.2, 4.6]), np.interp(count, [0, 4, 25], [24, 36, 56]))
    count = np.arange(len(ANAL_BASES))
    anal = lean(ANAL_BASES, np.interp(count, [0, 1, 3, 8, 16, 22], [2.8, 4.6, 6.4, 7.0, 6.4, 4.6]), np.interp(count, [0, 4, 22], [34, 42, 58]), down=True)

    # Tail fin: cut nearly straight, with a very shallow notch and rounded corners.
    spread = np.linspace(-1, 1, 15)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.3, 0.6, 0.85, 0.95, 1.0], [99.1, 99.3, 99.8, 100.1, 99.6, 98.2])
    wide = np.interp(share, [0, 0.3, 0.6, 0.85, 0.95, 1.0], [0, 2.2, 4.4, 6.2, 6.9, 7.1])
    caudal = [((84.2 + 1.2 * (1 - s), AXIS + 3.15 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):     # a broad fan, its upper rays the longest
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [7.0, 9.4, 12.2, 14.8, 16.8, 17.6, 17.2, 16.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -16, 4]))
        base = np.array([0.3 * t, 2.2 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [6.8, 9.2, 11.6, 13.2, 13.0, 11.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -10, 7]))
        base = np.array([0.0, 1.25 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 7], pad=0.35, embed=1.2),
        "dorsal_2": Fin(dorsal_2, [0, 1, DORSAL_PARTS[1][2], 11, DORSAL_PARTS[2][2], 25], pad=0.35, embed=1.2),
        "anal": Fin(anal, [0, 3, 9, ANAL_PARTS[1][2], 22], pad=0.35, embed=1.2),
        "caudal": Fin(caudal, [0, 1, 5, 9, 13, 14], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 11], pad=0.35, embed=1.3),
        "pelvic": Fin(pelvic, [0, 1, 3, 6], pad=0.35, embed=1.2),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.9, -0.6, 25.4])
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.45, 1, -0.1]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.9, -8.2, 24.0])
PELVIC_ALONG = unit([0.32, -0.30, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, HEART, 50))
    body = model.bone("body", "root", (0, HEART, 32))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -3.0, 5.2))
    model.bone("dorsal_fin_1", "body", (0, float(top(SPINE_BASES[0])), SPINE_BASES[0]))
    for parts_of, bases, outline in ((DORSAL_PARTS, SOFT_BASES, top), (ANAL_PARTS, ANAL_BASES, bot)):
        for name, parent, first in parts_of:
            model.bone(name, parent, (0, float(outline(bases[first])), float(bases[first])))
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
    chin = Loft([jaw_ring(1.25, 3.2, 3.38, -2.85, -0.40), jaw_ring(2.2, 4.0, 4.02, -3.62, 0.4),
                 np.array([(0, mouth(5.2) - 0.4, 5.2), *(np.array(chin_points(5.2, 1.03)) - (0, 0.12, 0))])], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -3.0, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([front[j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + (0.6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, bones in (("dorsal_2", DORSAL_PARTS), ("anal", ANAL_PARTS)):
        fin = parts[name]
        for first, following, quad in zip(fin.columns, fin.columns[1:], fin.quads()):
            index = [i for i, (_, _, start) in enumerate(bones) if start <= first][-1]
            model.mesh(bones[index][0]).add([(0.0, q, p) for p, q in quad], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in quad], outward=(-1, 0, 0),
                                            island=name, attrs=[tuple(pq) for pq in quad])
            if index and first == bones[index][2]:
                # The part before runs on for one ray, so that no slit opens between the two when the body bends.
                share = 1.2 / (following - first)
                a, b, c, d = np.asarray(quad)
                lap = [a, a + (b - a) * share, d + (c - d) * share, d]
                model.mesh(bones[index - 1][0]).add([(0.0, q, p) for p, q in lap], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in lap], outward=(-1, 0, 0),
                                                    island=name, mirrored=True)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.011)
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
                face.points[i] = (x, y, 1.5 + (back - 1.5) * (x / tip[WIDEST, 0]) ** 2)
                chin.add((round(abs(x), 6), y, face.points[i][2]))
    chin = sorted(chin)     # from the middle outwards
    pink = (loft.flat[0][2] + loft.flat[1][2]) / 2 + corner     # the middle of the upper lip
    for side in (1, -1):
        mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[0], tip[3], tip[WIDEST], chin[0])], [pink] * 4,
                 outward=(0, 0, -1), island="skin", mirrored=True)
        for inner, outer in zip(chin, chin[1:]):
            mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[WIDEST], outer, inner)], [pink] * 3,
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
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks, with a
    narrow rim of skin round them. Returns a flat square that stands for the right one from afar."""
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

# Olive above, golden green on the flank, white below. Painted bright: a flank that faces east or west shows
# little more than half of it.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.54, 0.66, 0.80, 1.00]
BACK_TO_BELLY = (GIRTH, [(66, 70, 62), (70, 74, 58), (86, 88, 62), (112, 112, 74), (150, 148, 98), (198, 192, 138), (238, 232, 192), (254, 249, 230), (255, 254, 246), (255, 255, 250)])
# The dark edges between the scales, hardly there on the pale belly.
NET = (GIRTH, [(36, 38, 33), (38, 39, 30), (44, 44, 30), (56, 54, 35), (78, 74, 46), (116, 106, 70), (172, 158, 118), (224, 212, 182), (250, 246, 234), (255, 255, 250)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.7, 3.1, 3.5, 3.9, 4.6, 7.0],
                  [(62, 65, 54), (64, 66, 51), (70, 71, 51), (92, 89, 60), (142, 134, 92), (210, 198, 152), (246, 239, 212), (255, 253, 245), (255, 255, 250)])
MIDDLE_ROW = ([21.0, 40.0, 60.0, 87.0], [0.4, 0.2, 0.2, 0.2])
FIRST_SCALE, SCALE = 20.6, 5                    # where the scales begin, and their length in texels: about 48 along the flank
ROW = ([22.0, 45.0, 60.0, 70.0, 84.0], [1.45, 1.42, 1.22, 1.02, 0.92])   # distance of the rows of scales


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


def flecks(i, j, d, t):
    """Irregular dark flecks, whole scales at a time: rough crossbars, plain in the young, a hint of them left in the adult."""
    place = i * SCALE / DENSITY
    bar = 0.5 + 0.5 * np.cos(2 * np.pi * (place - 6.0 + 1.6 * np.sin(j * 0.9)) / 9.5)
    patch = noise(i / 2.6, j / 2.2, 17)
    return step(0.50, 0.80, 0.55 * bar + 0.62 * patch - 0.10) * step(0.70, 0.46, t)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, j, i = scales(xs, row)
    _, _, before_j, before_i = scales(xs - 1, row)
    base = (before_j != j) | (before_i != i)    # the texel behind the edge of the scale before
    chance = paintkit.cell_random(i, j + 40, 5)

    colour = ramp(t + 0.03 * (noise(d / 7, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    # a blue-grey gloss along the back, gold and silver by patches on the flank, a breath of pink low down
    colour = mix(colour, (112, 124, 136), 0.42 * step(0.22, 0.10, t) * step(0.30, 0.70, noise(d / 10, t * 5, 9)))
    colour = mix(colour, (236, 214, 132), 0.32 * step(0.26, 0.40, t) * step(0.68, 0.52, t) * noise(d / 9 + 3, t * 5, 3))
    colour = mix(colour, (236, 242, 236), 0.34 * step(0.34, 0.48, t) * step(0.80, 0.62, t) * noise(d / 11 + 7, t * 4, 6))
    colour = mix(colour, (248, 220, 206), 0.40 * step(0.56, 0.68, t) * step(0.90, 0.76, t) * step(24, 32, d) * step(66, 52, d))
    colour *= (1 + 0.09 * (chance - 0.5) * step(0.9, 0.6, t))[..., None]
    # The middle of each scale is lighter, its edge dark.
    colour = mix(colour, (222, 218, 158), 0.26 * step(0.25, 0.7, u) * step(0.03, 0.16, t) * step(0.60, 0.44, t))
    colour = mix(colour, ramp(t, *NET), 0.50 * base * step(0.90, 0.62, t))
    colour = mix(colour, ramp(t, *NET), 0.42 * flecks(i, j, d, t) * step(84, 76, d))
    # lateral line: a fine pale dash on each scale, high on the flank
    line = np.abs(y - np.interp(d, [24, 32, 46, 62, 84], [5.0, 4.7, 3.7, 2.0, 0.6])) < 0.15
    colour = mix(colour, (214, 210, 160), 0.36 * line * (u > 0.35) * (d > 23))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.16, 0.30, 0.62, 0.80, 1.0], [0.90, 0.97, 1.0, 1.0, 1.0, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.020) * ((d > SPINE_BASES[0]) & (d < SPINE_BASES[-1]) | (d > SOFT_BASES[0]) & (d < SOFT_BASES[-1])) - 0.08 * (t > 0.985) * (d > ANAL_BASES[0]) * (d < ANAL_BASES[-1]))[..., None]
    # the last scales are dusky, as is the root of the tail fin
    colour = mix(colour, (128, 118, 82), 0.50 * step(FIRST_CAUDAL - 0.35, FIRST_CAUDAL + 0.7, ring) * step(0.98, 0.70, t))
    colour = mix(colour, (186, 178, 146), 0.80 * (ring > FIRST_CAUDAL) * step(3.95, 4.05, k))     # it stands steeper than the belly side before it
    # the shadow behind the gill cover, and the dusky root of the pectoral fin in bare pale skin
    colour *= (1 - 0.32 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.0) * (k < 6.4))[..., None]
    root = np.hypot((d - 25.2) / 1.9, (y + 0.7) / 3.4)
    colour = mix(colour, (232, 212, 178), 0.50 * step(1.30, 0.70, root) * (k > 2))
    colour = mix(colour, (112, 98, 70), 0.45 * step(1.0, 0.60, np.hypot((d - 25.5) / 1.1, (y + 0.2) / 2.0)) * (k > 2))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(11.0, 17.5, d) * step(3.05, 2.85, k)      # the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """A dark olive crown that runs down behind the eye in ragged fingers, between them a golden bar, a golden and
    silver cheek, white below, and pink lips under the snout."""
    fleck = noise(d / 1.5, t * 15, 2)
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    grain = paintkit.cell_random(xs // 2, ys // 2, 4)       # small scales of two texels, on crown and cheek alike
    # The cheek below the crown: gold above, silver and then white towards the throat, with darker specks.
    cheek = ramp(y, [-5.0, -3.4, -1.0, 1.5, 4.0], [(255, 254, 248), (252, 246, 226), (238, 222, 166), (226, 198, 112), (206, 172, 82)])
    cheek = mix(cheek, (250, 240, 206), 0.60 * (grain > 0.66) * step(-4.0, -2.0, y))
    cheek = mix(cheek, (150, 132, 76), 0.46 * (grain < 0.20) * step(-3.8, -1.2, y))
    head = mix(ramp(k, *HEAD_TO_THROAT), cheek, sides * step(2.9, 3.1, k) * step(6.0, 8.6, d) * step(-5.0, -3.6, y))
    # The dark of the crown: how far down it reaches. It leaves a golden bar behind the eye and another over the gill cover's middle.
    places = [3.0, 5.0, 6.5, 9.0, 10.2, 11.1, 11.7, 13.0, 13.7, 14.6, 16.0, 16.7, 17.8, 19.4, 21.0, 22.4, 23.4]
    depths = [0.9, 1.0, 0.7, 0.3, -0.2, 0.8, 3.7, 3.6, -0.6, -2.2, -2.0, 0.7, -0.2, -1.5, -0.8, 0.9, 1.6]
    above = y - np.interp(d + 0.15 * (y - 2), places, depths) + 1.5 * (grain - 0.5) + 1.2 * (fleck - 0.5)
    crown = ramp(k, [0, 2, 3, 4], [(62, 65, 54), (72, 73, 53), (94, 90, 60), (112, 104, 68)]) * (0.92 + 0.16 * grain)[..., None]
    head = mix(head, crown, 0.76 * step(-0.45, 0.45, above) * sides * step(4.1, 3.9, k))
    head = np.where((k < 2.9)[..., None], crown, head)
    # the pale bone between mouth and eye
    head = mix(head, (222, 212, 186), 0.55 * step(1.15, 0.7, np.hypot((d - 6.0) / 1.5, (y + 0.9) / 1.2)))

    # Edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.0, -4.8, -2.2, 0.8, 3.4], [10.4, 13.4, 15.2, 15.6, 15.3]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    before = d < np.interp(y, heights, places)
    head *= (1 - 0.10 * before * (d > 6) * (y < 3) * sides * step(1.3, 0.2, crease))[..., None]
    head = mix(head, (126, 110, 78), 0.58 * sides * (crease < 0.17) * step(3.4, 2.6, y))
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (255, 246, 232), 0.60 * (ring > GILL_RING - 0.09) * step(2.9, 3.4, k) * (k < 6.7))
    head = mix(head, (136, 122, 92), 0.45 * (np.abs(ring - GILL_RING + 0.13) < 0.032) * (k > 2.6) * (k < 6.4))

    # The lips are pink; front and upper side of the snout look into the light, so they are painted darker than the sides.
    pink = ramp(k, [2.0, 4.0], [(214, 158, 144), (232, 180, 164)])
    snout = ramp(k, [2.4, 3.8], [(88, 86, 68), (150, 138, 108)])
    front = np.where((ring < 1.30)[..., None], pink, snout)
    head = np.where((ring < 2.0)[..., None], front, mix(snout, head, step(2.0, 3.2, ring)))
    head = mix(head, (92, 70, 58), 0.45 * (np.abs(ring - 1.42) < 0.14) * (k < 4.05))        # the fold under the snout
    # one nostril on each side, as in all its kin
    return mix(head, (34, 33, 27), 0.75 * (np.hypot((d - 4.9) / 0.38, (k - 2.55) / 0.17) < 1))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.8, 2.2, 3.0, 4.0], [(250, 172, 156), (250, 182, 166), (252, 232, 218), (255, 252, 244), (255, 255, 250)])
    # the front of the chin looks into the light, which the rest does not
    colour = mix(colour, (206, 146, 132), 0.85 * step(0.8, 0.4, ring))
    colour = mix(colour, (186, 150, 134), 0.45 * (np.abs(k - 2.05) < 0.12) * (ring > 0.8))      # fold under the lower lip
    # the lips end where the cheek begins
    return mix(colour, (250, 240, 218), step(4.2, 5.0, d) * step(1.0, 1.3, k))


def paint_eye(attrs):
    """A dark eye: brownish olive with a narrow golden ring round the pupil, silver at its lower edge."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.4, 0.95], [(196, 186, 146), (142, 128, 88), (98, 88, 60), (62, 58, 42)])
    colour = np.where((radius < 0.66)[..., None], ramp(b, [-0.6, 0.6], [(250, 230, 170), (212, 184, 116)]), colour)
    colour = np.where((radius < 0.50)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.92)[..., None], (52, 48, 36), colour)
    skin = ramp(b, [-1.2, -0.4, 0.4, 1.2], [(206, 192, 150), (170, 158, 116), (124, 118, 84), (92, 90, 66)])
    colour = np.where((radius > 1.03)[..., None], skin, colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.21)) < 0.10)[..., None], (250, 250, 244), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.13   # half the thickness of a drawn ray


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_spines(m):
    """Eight thin, soft spines; the membrane is dusky and cut out between their tips."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(176, 170, 134), (164, 158, 128), (126, 118, 96)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 5, 21) - 0.5) - 0.16 * step(0.13, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.20, 0.14])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(120, 110, 82), (108, 96, 72), (92, 80, 60)]), colour)
    return colour, (m.inside & (m.along <= 1 - 0.16 * np.sin(np.pi * m.across))) | spines


def paint_long(m, stops, ray, tip, spots):
    """The long fins: a thin membrane, cut out between the ends of its rays like a saw, as it shows on every spread fin."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], stops)
    number = m.position * (m.count - 1)
    colour *= (1 + 0.10 * (noise(number * 0.8, m.along * 4, 81) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    # rows of small dusky spots between the first rays
    rows_of_spots = step(0.35, 0.8, np.sin(2 * np.pi * (m.along * 4.2 + 0.13 * number)))
    colour = mix(colour, (84, 76, 54), spots * rows_of_spots * step(12, 5, number) * (m.along > 0.12))
    rays = (m.ray < 0.17) & (m.along <= 1.0)
    colour = mix(colour, ray, 0.66 * rays)
    colour = mix(colour, tip, 0.60 * rays * step(0.80, 0.95, m.along))
    return colour, (m.inside & (m.along <= 1 - np.interp(number, [0, 1.5, 3], [0.02, 0.08, 0.15]) * np.sin(np.pi * m.across))) | rays & m.inside


def paint_dorsal(m):
    return paint_long(m, [(172, 166, 126), (194, 186, 150), (188, 178, 148), (164, 148, 122)], (118, 100, 74), (176, 128, 98), 0.28)


def paint_anal(m):
    return paint_long(m, [(255, 252, 240), (244, 238, 222), (230, 224, 206), (212, 204, 184)], (184, 170, 142), (246, 240, 226), 0.0)


def paint_pelvic(m):
    """Cream with an orange-yellow middle; the front ray is thick and pale."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(230, 212, 170), (226, 196, 132), (222, 184, 112), (216, 194, 148)])
    colour = rays_of(m, colour, (168, 132, 76), THIN, 0.42, branch=0.5, first=1)
    # The sheet faces upwards and gets full light, unlike the flank beside it.
    return 0.80 * mix(colour, (250, 236, 204), 0.75 * (m.cell + m.across < 0.8)), cut(m, 0.03)


def paint_caudal(m):
    """Olive yellow, darker at its root and along the hind edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.88, 1.0], [(140, 130, 92), (188, 176, 122), (202, 190, 134), (176, 162, 114), (134, 122, 88)])
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 100, 62), THIN, 0.42, branch=0.5)
    colour *= (1 - 0.18 * step(0.90, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Yellowish grey, brown along its upper edge, with many fine rays."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(132, 118, 84), (168, 150, 108), (174, 156, 116), (150, 134, 102)])
    colour = mix(colour, (206, 192, 152), 0.55 * step(0.45, 0.95, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (108, 92, 62), THIN, 0.42, branch=0.62, first=1)
    return np.where(((m.ray < 0.24) & (m.cell + m.across < 0.5))[..., None], (92, 80, 56), colour), cut(m, 0.03)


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
    for name, plain in (("mouth", (168, 104, 94)), ("gills", (106, 88, 66))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    ends = skin & (skin_attrs[..., 4] > FIRST_CAUDAL + 0.62 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2)
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    alpha &= ~ends
    painters = {"dorsal_1": paint_spines, "dorsal_2": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, spines, soft, anal):
    """Lowers the fins of the midline to a share of their height. Their foot follows the slope of the body, so each part
    is also turned a little, which keeps the foot on the body and the parts together."""
    for parts, bases, outline, share in (([("dorsal_fin_1", "body", 0)], SPINE_BASES, top, spines), (DORSAL_PARTS, SOFT_BASES, top, soft), (ANAL_PARTS, ANAL_BASES, bot, anal)):
        ends = [*(first for _, _, first in parts[1:]), len(bases) - 1]
        for (name, _, first), last in zip(parts, ends):
            slope = float((outline(bases[last]) - outline(bases[first])) / (bases[last] - bases[first]))
            clip.hold(name, "scale", (1, share, 1))
            clip.hold(name, "rotation", (np.degrees(np.arctan(slope) - np.arctan(slope * share)), 0, 0))


def animations():
    clips = {}

    # Hovering: the broad pectoral fins stand out and scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 4.4, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 13 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    fold(idle, 0.85, 0.95, 0.95)
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 1.1 lengths a second at two tail beats: a long, supple trunk. The spines lie low, the pectorals trail.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.6, 50), ("tail", 9.6, 105), ("caudal_fin", 12.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold(swim, 0.50, 0.85, 0.90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 8))
    fold(dart, 0.18, 0.45, 0.60)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 26)
    ground = (OUTLINE.columns["w"].max() - (HEART - LOWEST)) * UNIT - 0.2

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
    fold(flop, 0.35, 0.55, 0.65)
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
