"""Old wife (Enoplosus armatus): model, texture and animations.

    python tools/species/old_wife.py            writes the three asset files
    python tools/species/old_wife.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the
tips of the tail. Everything below is in percent of that length: `d` behind the tip of the snout, `h`
above it. Outlines and bars were measured on photographs of living fish from the side. The one that shows
the bars best turned its head a little towards the camera, which made it longer; `at` takes this back.

Bars run on over body and fins, so one function of (d, h) paints them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "old_wife"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.0       # texels per percent of the length: a texel is 0.7 mm of fish
EYE_DENSITY = 4.2
UNIT = 0.032        # units of the game per percent
SNOUT = 41.2        # height of the snout above the ground: the tips of the pelvic fins just clear it


def z(d):
    return np.asarray(d, float) - 50.0


def true(d):
    """From a place along the photographed fish to the same place on one seen exactly from the side."""
    return np.interp(d, [0, 13, 26, 38, 50, 120], [0, 12, 24.7, 37.3, 50, 120])


def at(*places):
    p = np.asarray(places, float)
    return np.stack([true(p[:, 0]), p[:, 1]], axis=1)


# The flesh: height of back and belly, half width. The fins on back and belly carry on its outline.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -0.9, 1.25),
    (1.5, 2.0, -2.3, 1.85),
    (3.6, 2.9, -4.3, 2.50),
    (7.5, 3.8, -7.6, 3.75),
    (11.5, 5.5, -10.4, 4.80),
    (15.0, 9.2, -12.6, 5.45),
    (19.0, 13.0, -15.0, 6.00),
    (24.0, 17.3, -17.1, 6.50),
    (30.0, 21.6, -18.0, 6.70),
    (36.0, 24.3, -18.2, 6.60),
    (43.0, 23.6, -18.2, 6.20),
    (50.0, 22.0, -17.9, 5.45),
    (55.0, 20.4, -17.0, 4.70),
    (58.5, 18.2, -14.8, 4.05),
    (62.0, 13.6, -10.6, 3.35),
    (66.0, 8.6, -5.6, 2.55),
    (70.0, 6.2, -4.2, 2.05),
    (74.0, 5.1, -4.3, 1.75),
    (80.2, 5.4, -5.6, 1.40),
    (83.0, 5.8, -6.2, 0.00),
])
MOUTH_CORNER = 3.6
JOINTS = (52.0, 70.0, 80.2)       # body | rear | tail | caudal fin
AXIS = -0.3                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The trunk is a lens that thins out towards
# the fins on its back, the belly between the pelvic fins is blunter, the stalk of the tail an oval.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (5.0, 0.52, 0.05, 0.92, 0.25, 1.00, 0.50, 0.84, 0.78, 0.46, 0.95),
    (12.0, 0.46, 0.05, 0.86, 0.22, 1.00, 0.48, 0.88, 0.76, 0.48, 0.95),
    (26.0, 0.29, 0.035, 0.70, 0.17, 1.00, 0.46, 0.94, 0.73, 0.56, 0.95),
    (52.0, 0.27, 0.045, 0.68, 0.19, 1.00, 0.47, 0.90, 0.73, 0.46, 0.93),
    (70.0, 0.46, 0.07, 0.87, 0.24, 1.00, 0.50, 0.87, 0.76, 0.46, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
COVER = 24.2    # the hind edge of the gill cover, a step in the skin between two rings
STATIONS = (0.0, 1.5, MOUTH_CORNER, 6.4, 9.4, 13.0, 17.8, COVER, COVER + 1.5, 30.0, 35.5, 43.0, JOINTS[0], 58.0, 63.5, JOINTS[1], JOINTS[2], 83.0)
CORNER_RING, COVER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 7, 12, 15, 16
COVER_LINE = (-1.5, -1.0, 0.2, 1.6, 0.4, -3.6, -5.4)       # how far behind COVER the edge lies at each point of the ring
EYE = dict(d=12.0, h=-0.5, radius=3.7)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.2 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal2": (254, 2), "dorsal1": (404, 2), "caudal": (254, 120), "anal": (324, 120), "pelvic": (411, 100), "pectoral": (418, 160),
          "eye": (476, 2), "jaw": (478, 42), "mouth": (478, 68)}
PATCH = 6       # side of the plain patch for the inside of the mouth


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Outlines of the fins on the midline. Below the flesh they run on, so that no gap opens at the base.
# First dorsal fin: a tiny and a short spine, then the third, the longest; behind it the spines soon
# get shorter, and the skin between them is deeply notched.
D1_FRONT = [(33.4, 23.4), (36.2, 28.4), (40.0, 35.0), (44.6, 42.2), (49.0, 48.0), (51.6, 50.6)]
D1_HIND = [(52.6, 50.2), (52.4, 47.0), (50.6, 42.0), (48.4, 37.6), (46.2, 33.8)]
DORSAL_1 = np.concatenate([[(33.0, 19.0), (31.6, 22.0), (32.9, 26.2), (34.2, 26.0), (36.0, 32.6), (37.2, 30.8)], smooth(D1_FRONT)[6:], smooth(D1_HIND),
                           [(44.8, 30.8), (49.0, 34.4), (46.2, 28.6), (45.4, 26.8), (48.9, 28.4), (47.0, 24.8), (49.0, 24.4), (47.4, 21.0), (47.0, 19.0)]])
SPINES_1 = [((34.6, 21), (36.0, 32.6)), ((36.6, 21), (52.0, 50.4)), ((40.2, 21), (49.0, 34.4)), ((42.6, 21), (48.9, 28.4)), ((44.8, 21), (49.0, 24.4))]
# Second dorsal fin: its foremost rays make a sickle that reaches back over the tail.
D2_FRONT = [(49.0, 21.2), (54.0, 23.4), (60.0, 26.8), (66.0, 30.4), (73.0, 34.2), (80.0, 37.2), (87.0, 39.4), (93.0, 40.5), (97.0, 40.4)]
D2_HIND = [(97.0, 40.0), (91.0, 38.0), (85.0, 35.2), (79.5, 31.6), (75.2, 27.4), (72.6, 23.0), (71.6, 18.0), (72.0, 13.0), (71.4, 9.0), (69.0, 6.4)]
DORSAL_2 = np.concatenate([smooth(D2_FRONT), smooth(D2_HIND), [(67.0, 4.0), (52.0, 14.0)]])
ANAL_FRONT = [(47.0, -17.4), (52.0, -20.6), (57.0, -23.8), (62.0, -27.0), (67.0, -30.4), (71.0, -33.0), (73.2, -34.0)]
ANAL_REAR = [(73.2, -33.6), (70.6, -29.6), (68.8, -25.4), (68.4, -20.8), (69.8, -15.6), (71.8, -10.4), (72.4, -6.4), (70.0, -4.0)]
ANAL = np.concatenate([smooth(ANAL_FRONT), smooth(ANAL_REAR), [(68.0, -2.0), (50.0, -12.0)]])
LOBE = [(78.0, 5.2), (82.0, 6.0), (88.0, 8.6), (94.0, 11.6), (99.4, 14.2), (100.0, 14.0)]
HOLLOW = [(100.0, 14.0), (98.0, 10.6), (96.0, 6.8), (94.6, 3.2), (94.0, 0.0)]
CAUDAL = np.concatenate([smooth(LOBE)[:-1], smooth(HOLLOW), smooth(HOLLOW)[::-1] * (1, -1), smooth(LOBE)[-2::-1] * (1, -1)]) + (0, AXIS)

# Faces of the fins on the midline, each a little larger than what the outline leaves of it.
D1_FACES = [[(30.8, 20.0), (39.8, 20.0), (42.4, 28.0), (32.8, 31.6)], [(39.8, 20.0), (49.6, 20.0), (49.6, 34.8), (42.4, 28.0)],
            [(32.8, 31.6), (42.4, 28.0), (52.6, 42.0), (42.0, 41.0)], [(42.0, 41.0), (52.6, 42.0), (53.2, 51.0), (50.2, 51.0)]]
D2_FACES = [[(48.6, 21.4), (54.0, 15.0), (62.0, 19.4), (61.0, 28.4)],
            [(54.0, 15.0), (68.0, 4.0), (72.8, 7.6), (62.0, 19.4)],
            [(62.0, 19.4), (72.8, 7.6), (72.4, 21.0)],
            [(61.0, 28.4), (62.0, 19.4), (72.4, 21.0), (73.0, 35.2)],
            [(73.0, 35.2), (72.4, 21.0), (80.6, 31.6), (84.0, 39.4)],
            [(84.0, 39.4), (80.6, 31.6), (97.6, 39.4), (97.6, 41.2)]]
ANAL_FACES = [[(46.6, -17.2), (54.0, -12.0), (62.0, -17.6), (60.0, -26.6)],
              [(54.0, -12.0), (68.0, -2.0), (73.0, -5.0), (62.0, -17.6)],
              [(62.0, -17.6), (73.0, -5.0), (72.6, -11.0), (68.9, -21.0)],
              [(60.0, -26.6), (62.0, -17.6), (68.9, -21.0), (68.6, -32.2)],
              [(68.6, -32.2), (68.9, -21.0), (70.6, -28.6), (74.2, -35.0)]]
HALF_TAIL = [[(79.4, 0.0), (79.4, 6.0), (89.0, 9.6), (94.4, 0.0)], [(89.0, 9.6), (100.4, 15.0), (98.2, 9.8), (94.4, 0.0)]]
CAUDAL_FACES = [[(d, AXIS + s * h) for d, h in face] for s in (1, -1) for face in HALF_TAIL]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth that slants steeply down from the tip of the snout."""
    return 0.1 - np.asarray(d) * 2.3 / MOUTH_CORNER


def rounded(ring, d, sweep=0.9):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def section(d):
    """Half ring of the closed body. Heights are counted from the snout; `to_size` lifts them."""
    shape = [(0.0, 0.0), *((SHAPES(f"x{i}", d), SHAPES(f"y{i}", d)) for i in range(5)), (0.0, 1.0)]
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in shape])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.45 * (m - b), z(d)), (0.46 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), (0.55 * w, t - 0.10 * (t - m), z(d)), (0.92 * w, t - 0.45 * (t - m), z(d)), (w, m, z(d)),
                    (0.66 * w, m, z(d)), (0.33 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    body = [snout(d) if i < CORNER_RING else section(d) for i, d in enumerate(STATIONS)]
    body[CORNER_RING][:WIDEST] = snout(MOUTH_CORNER)[:WIDEST]
    body[CORNER_RING][WIDEST:] = chin_points(MOUTH_CORNER)
    # The gill cover: its edge follows a curve and stands off the shoulder behind it.
    for ring, spread in ((body[COVER_RING], 1.035), (body[COVER_RING + 1], 0.925)):
        for k, shift in enumerate(COVER_LINE):
            place = ring[k, 2] + 50 + shift
            ring[k] = section(place)[k]
            if 2 <= k <= 5:
                ring[k, 0] *= spread
    # the ring before it leans the same way, so that no facet of the cheek is a sliver
    for k, shift in enumerate((-0.6, -0.4, 0.0, 0.4, 0.0, -1.2, -1.8)):
        body[COVER_RING - 1][k] = section(STATIONS[COVER_RING - 1] + shift)[k]
    body[-1][:, 2] += (-1.0, -0.3, 0.0, 0.1, 0.0, -0.3, -1.0)      # the flesh of the tail ends in a round edge on the fin
    return body


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right paired fins: origin, direction of the fin, direction across it, outline and faces in that plane.
def plane(origin, along, across):
    along = unit(along)
    return np.array(origin, float), along, unit(np.cross(np.cross(along, across), along))


PECTORAL = plane((5.9, -7.8, z(29.4)), [0.48, 0.20, 0.86], [0.12, 1, 0])
PECTORAL_OUTLINE = [(-1.6, 1.5), (3.0, 2.8), (8.0, 4.3), (12.6, 5.2), (14.4, 4.6), (14.6, 2.6), (13.0, 0.2), (9.6, -2.0), (5.0, -2.8), (-1.6, -1.7)]
PECTORAL_FACES = [[(-1.7, -2.4), (-1.7, 2.0), (7.4, 4.7), (7.4, -3.0)], [(7.4, -3.0), (7.4, 4.7), (13.2, 6.0), (15.2, 1.2)]]
# The pelvic fins are large and broad: a strong spine in front, the last ray bound to the belly.
PELVIC = plane((2.5, -16.6, z(28.6)), [0.20, -0.80, 0.57], [0.10, 0.57, 0.80])
PELVIC_FRONT = [(-1.6, -2.4), (6.0, -2.9), (14.0, -3.0), (21.0, -2.5), (26.6, -1.4), (29.6, 0.2)]
PELVIC_HIND = [(29.6, 0.2), (29.8, 2.6), (27.2, 6.8), (22.4, 10.2), (16.6, 12.0), (10.6, 11.2), (4.6, 7.4), (-1.6, 3.6)]
PELVIC_OUTLINE = np.concatenate([smooth(PELVIC_FRONT), smooth(PELVIC_HIND)])
PELVIC_FACES = [[(-1.8, -2.9), (-1.8, 6.6), (8.0, 12.4), (9.0, -3.3)], [(9.0, -3.3), (8.0, 12.4), (18.6, 12.4), (20.0, -3.2)], [(20.0, -3.2), (18.6, 12.4), (30.2, 5.4), (30.2, -0.8)]]


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture. A whole number of texels, so that all parts
    of the midline and the skin share one grid and a bar keeps its edge from one to the next."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(38)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, 22.0, z(34.5)))
    model.bone("dorsal_fin_2", "rear", (0, 21.0, z(52.0)))
    model.bone("anal_fin", "rear", (0, -17.0, z(52.0)))
    for name, (origin, _, _) in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low = loft.bounds()[0]
    corner = np.array(LAYOUT["skin"]) - (np.floor(low[0]), low[1])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip, one face for each side and one between them.
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [loft.flat[0][j] + corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[3], tip[3] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, narrow, long, chosen, way in ((FIRST_REAR, rear, 0.92, 2.2, range(POINTS), -5), (FIRST_TAIL, tail, 0.72, 1.7, (0, 2, 3, 4, 6), -5),
                                                   (FIRST_CAUDAL, caudal, 0.54, 1.4, (0, 3, 6), 2)):
        chosen = list(chosen)
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, long)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it, at the last joint the dark bar behind
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] + (way, 0), flat[k], flat[k + 1], flat[k + 1] + (way, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little beyond the upper lip.
    def jaw_ring(d, scale=1.0, forward=0.0):
        return rounded([p - np.array((0, 0.05, forward)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0, 0.95, 0.25), jaw_ring(MOUTH_CORNER, 1.01, -0.3)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.6, z(2.2)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    jaw.add([front[0], front[0] * flip, front[2] * flip, front[2]], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 2, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body)

    # Fins on the midline.
    for mesh, name, faces in ((model.mesh("dorsal_fin_1"), "dorsal1", D1_FACES), (model.mesh("dorsal_fin_2"), "dorsal2", D2_FACES),
                              (model.mesh("anal_fin"), "anal", ANAL_FACES), (caudal, "caudal", CAUDAL_FACES)):
        start = corner_of(name, faces)
        for face in faces:
            mesh.add([(0, h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)

    # Paired fins.
    for name, (origin, along, across), faces in (("pectoral", PECTORAL, PECTORAL_FACES), ("pelvic", PELVIC, PELVIC_FACES)):
        start = corner_of(name, faces)
        for side in ("right", "left"):
            turn = np.array((-1 if side == "left" else 1, 1, 1))
            for face in faces:
                model.mesh(f"{name}_{side}").add([(origin + p * along + q * across) * turn for p, q in face], [start + (p * DENSITY, -q * DENSITY) for p, q in face],
                                                 outward=(turn[0], 0.2, 0), island=name, attrs=face, mirrored=side == "left")
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.024)
    return to_size(model)


def to_size(model):
    """From percent of the length, counted from the snout, to the units of the game."""
    place = lambda p: (p[0] * UNIT, (p[1] + SNOUT) * UNIT, p[2] * UNIT)
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model


def on_skin(mesh, d, h):
    """Point and normal of the right flank at a place seen from the side."""
    for face in mesh.faces:
        p = np.array(face.points)
        if face.island != "skin" or p[:, 0].min() < 0 or p[:, 0].max() <= 0:
            continue
        for a, b, c in ((p[0], p[j], p[j + 1]) for j in range(1, len(p) - 1)):
            m = np.array([[a[2], b[2], c[2]], [a[1], b[1], c[1]], [1, 1, 1]])
            if abs(np.linalg.det(m)) > 1e-9:
                share = np.linalg.solve(m, [z(d), h, 1])
                if share.min() >= -1e-9:
                    normal = unit(newell([a, b, c]))
                    return share @ np.array([a, b, c]), normal if normal[0] > 0 else -normal
    raise ValueError("no skin there")


def add_eyes(body):
    """Eyes: a low eight-sided dome on the side of the head. Returns the corners of the plain eye that is
    seen from afar."""
    # The head bends under the eye, so it looks where the skin around it looks on average.
    around = [on_skin(body, EYE["d"] + 2.4 * np.cos(a), EYE["h"] + 2.4 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
    spot, normal = np.mean([p for p, _ in around], axis=0), unit(np.mean([n for _, n in around], axis=0))
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        points = []
        for angle in np.radians(angles):
            a, b = EYE["radius"] * share * np.cos(angle), EYE["radius"] * share * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(1.10, -0.45), circle(0.76, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.6, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so the silver is as bright as
# it can be, and the shade on it is warm and light.

DARK = (43, 29, 28)             # the bars: a brown that is nearly black
DEEP = (30, 20, 22)
SILVER = (240, 239, 236)
BRIGHT = (254, 254, 252)
BRONZE = (232, 212, 184)
SHADE = (222, 224, 228)
ROSE = (240, 198, 190)
RED = (214, 126, 112)
CLEAR = (198, 200, 212)         # the skin of the hind fins, clear in life
RAY = (246, 240, 240)


def curved(rows):
    """The rows of a bar at every half percent of height, with the kinks between them taken away."""
    rows = np.array([(h, true(d), true(e), s) for h, d, e, s in rows])[::-1]
    h = np.arange(rows[0, 0], rows[-1, 0] + 0.25, 0.5)
    table = [h]
    for column in rows[:, 1:].T:
        line = np.interp(h, rows[:, 0], column)
        for _ in range(12):
            line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
        table.append(line)
    return np.stack(table, axis=1)


# The dark bars from head to tail: how far back their front and hind edge lie at each height, and how dark
# they are there. Heights run downwards.
BARS = {name: curved(rows) for name, rows in {
    # along the nape to the eye, and on below it: the stripe through the eye
    "nape": [(21.0, 26.6, 29.4, 1), (16.0, 23.6, 26.6, 1), (13.0, 21.4, 24.6, 1), (10.0, 19.2, 23.0, 1), (7.0, 17.6, 21.4, 1), (4.0, 16.2, 19.8, 1), (1.5, 16.0, 18.6, 0.9), (0.4, 16.6, 17.8, 0)],
    "cheek": [(-1.0, 11.6, 15.6, 1), (-4.0, 12.0, 15.6, 1), (-7.0, 12.8, 15.6, 1), (-9.4, 13.8, 15.8, 0.9), (-10.6, 14.4, 15.8, 0)],
    "shoulder": [(26.0, 33.2, 36.4, 1), (23.0, 31.0, 35.0, 1), (20.0, 29.6, 33.8, 1), (15.0, 27.8, 32.2, 1), (10.0, 26.4, 31.0, 1), (5.0, 24.7, 29.4, 1), (0.0, 23.2, 27.6, 1), (-5.0, 21.3, 25.6, 1),
                 (-9.0, 20.0, 23.8, 1), (-12.0, 20.4, 23.6, 1), (-15.0, 21.6, 24.8, 1), (-18.5, 23.2, 26.4, 1)],
    "middle": [(27.0, 38.0, 42.0, 1), (24.0, 38.0, 42.6, 1), (20.0, 38.0, 43.6, 1), (15.0, 38.0, 44.4, 1), (10.0, 37.8, 44.5, 1), (5.0, 37.2, 43.8, 1), (0.0, 36.2, 43.0, 1), (-5.0, 35.4, 42.4, 1),
               (-10.0, 34.8, 41.9, 1), (-19.0, 34.6, 41.4, 1)],
    "belly": [(-6.5, 30.8, 31.8, 0), (-9.0, 30.4, 32.2, 0.75), (-13.0, 30.2, 32.2, 0.8), (-17.0, 30.4, 32.0, 0.7)],
    "thin": [(24.0, 46.8, 51.6, 1), (20.0, 47.6, 51.0, 1), (15.0, 48.0, 50.8, 0.95), (10.0, 48.3, 50.5, 0.90), (0.0, 48.4, 50.3, 0.75), (-10.0, 47.8, 49.8, 0.65), (-18.5, 47.2, 49.2, 0.55)],
    "hind": [(24.0, 57.6, 64.6, 1), (20.0, 56.0, 62.6, 1), (17.0, 55.2, 61.4, 1), (10.0, 55.0, 61.0, 1), (5.0, 55.0, 61.0, 1), (0.0, 54.7, 60.7, 1), (-5.0, 54.5, 60.3, 1), (-10.0, 54.7, 60.6, 1), (-15.0, 55.2, 61.6, 1), (-18.0, 56.2, 63.0, 1)],
    "narrow": [(18.0, 61.8, 62.8, 0), (16.0, 61.9, 64.2, 1), (13.0, 62.8, 65.4, 1), (10.0, 64.0, 66.6, 1), (5.0, 65.4, 68.2, 1), (0.0, 65.8, 68.0, 1), (-5.0, 65.2, 67.6, 1), (-8.0, 63.8, 66.2, 1), (-11.0, 62.0, 64.4, 0.9), (-12.5, 61.6, 62.8, 0)],
    "stalk": [(8.0, 72.2, 77.0, 1), (3.0, 71.8, 76.6, 1), (0.0, 71.9, 75.8, 1), (-4.0, 72.8, 76.4, 1), (-8.0, 73.4, 77.0, 1)],
    "tail": [(8.0, 80.0, 84.6, 1), (3.0, 79.4, 83.0, 1), (0.0, 79.1, 82.2, 1), (-3.0, 79.1, 82.4, 1), (-9.0, 80.0, 84.8, 1)],
}.items()}


def bar(name, d, h, soft=0.17, wider=0.0):
    """How much of a bar covers a place, 0..1; its edges are blended over half a texel to either side."""
    table = BARS[name]
    front, rear, strength = (np.interp(h, table[:, 0], table[:, i]) for i in (1, 2, 3))
    within = np.minimum(d - front, rear - d) + wider
    return strength * step(-soft, soft, within) * (h >= table[0, 0]) * (h <= table[-1, 0])


def bars(d, h, names=tuple(BARS), **more):
    return np.max([bar(name, d, h, **more) for name in names], axis=0)


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def stroke(colour, tone, d, h, line, half, strength=1.0):
    """A line whose edges are blended over half a texel to either side."""
    distance, _ = polyline_distance(d, h, line)
    return mix(colour, tone, strength * step(half + 0.17, half - 0.17, distance))


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    # Silver, bronze on the upper back; form painted softly and the same on both sides.
    colour = ramp(t, [0.0, 0.10, 0.34, 0.55, 0.80, 1.0], [(214, 190, 160), BRONZE, (242, 232, 216), SILVER, (240, 241, 242), SHADE])
    # small scales, seen only as a faint net
    weave = 0.5 + 0.5 * np.cos(np.pi * (d + h) / 1.34) * np.cos(np.pi * (d - h) / 1.34)
    colour = colour * (0.945 + 0.055 * weave + 0.03 * noise(d * 0.3, h * 0.3, 4))[..., None]
    trunk = step(20, 27, d)
    names = [name for name in BARS if name not in ("nape", "cheek")]
    # each bar has a bright silvery rim
    rim = np.maximum(bars(d, h, names, soft=0.35, wider=0.75), 0) * (0.35 + 0.65 * trunk)
    colour = mix(colour, BRIGHT, 0.80 * rim)
    ink = np.maximum(bars(d, h, names), d > 81.0)      # the last bar runs out on the root of the tail fin
    tone = mix(np.broadcast_to(np.array(DARK, float), colour.shape), DEEP, step(0.35, 0.0, t)) + (9 * (weave - 0.4) + 8 * np.exp(-((t - 0.42) / 0.2) ** 2))[..., None]
    colour = mix(colour, tone, ink)
    # the lateral line arches high, along the back
    line = smooth(at((29, 5.5), (33, 10.0), (38, 12.8), (44, 11.0), (50, 7.0), (56, 3.6), (63, 1.4), (70, 0.6), (79, 0.2)))
    colour = mix(colour, (255, 255, 255), 0.40 * step(0.42, 0.15, polyline_distance(d, h, line)[0]) * (1 - 0.8 * ink))
    # Gill cover: a lit edge, then the shadow of the step behind it.
    inner = step(1.6, 2.2, k) * step(5.4, 4.8, k)
    colour = mix(colour, BRIGHT, 0.45 * inner * step(COVER_RING - 0.16, COVER_RING - 0.02, ring) * (ring <= COVER_RING) * (1 - 0.8 * ink))
    crease = inner * (ring > COVER_RING) * step(COVER_RING + 1.05, COVER_RING + 0.35, ring)
    colour = mix(colour, colour * 0.62, crease)
    return np.where((d < 30)[..., None], paint_head(colour, x, h, d, k, t), colour)


def paint_head(colour, x, h, d, k, t):
    # the preopercle: a soft ridge behind the cheek, with its hollow
    ridge = smooth(at((17.6, 2.0), (18.8, -2.0), (18.6, -6.0), (16.6, -9.6), (12.5, -10.2)))
    distance, _ = polyline_distance(d, h, ridge)
    colour = mix(colour, (186, 184, 184), 0.55 * step(0.75, 0.2, distance))
    colour = mix(colour, (212, 205, 200), 0.40 * step(12, 6, d) * step(1.5, -1.0, h))
    # forehead and snout: brown-grey above, a pale line from the nostrils up along the nape
    crown = step(0.30, 0.16, t) * step(17, 13, d)
    colour = mix(colour, (150, 122, 104), 0.80 * crown)
    stripe = smooth([(1.2, 1.4), (4.0, 1.9), (7.0, 2.5), (9.4, 3.2)])
    colour = mix(colour, DARK, 0.85 * step(0.95, 0.45, polyline_distance(d, h, stripe)[0]))
    ink = bars(d, h, ("nape", "cheek"))
    colour = mix(colour, np.array(DARK, float) + 5, ink)
    # two small dark blots at the upper end, before the nape stripe
    for place, radius in (((13.6, 6.1), 0.8), ((15.4, 8.3), 0.8)):
        colour = mix(colour, DARK, 0.8 * step(radius + 0.2, radius - 0.2, np.hypot(d - place[0], h - place[1])))
    # nostril
    colour = mix(colour, (70, 52, 50), 0.75 * step(0.62, 0.30, np.hypot(d - 6.6, h - 0.9)))
    # The upper lip and the end of the jaw bone that slants down from it, rosy white.
    lip = smooth([(0.0, 0.7), (1.6, -0.3), (3.4, -1.7), (5.4, -3.6), (6.0, -4.7)])
    distance, along = polyline_distance(d, h, lip)
    colour = mix(colour, (196, 160, 154), 0.6 * step(1.5, 1.05, distance) * step(1.0, -0.5, h + 0.75 * d - 0.6))
    return mix(colour, (246, 220, 214), step(1.0, 0.62, distance))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [0.0, 0.7, 1.3, 3.0], [(238, 206, 200), (226, 188, 182), (196, 180, 176), (206, 200, 198)])
    return mix(colour, (176, 130, 126), 0.5 * step(0.35, 0.05, np.abs(k - 0.95)))


def paint_eye(attrs):
    """A large dark pupil in a silvery iris, golden orange above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.2, 0.25, 0.9], [(150, 140, 134), (176, 160, 142), (232, 158, 40), (246, 176, 34)])
    colour = np.where((radius < 0.60)[..., None], ramp(b / EYE["radius"], [-0.5, 0.5], [(226, 214, 186), (238, 206, 120)]), colour)
    colour = np.where((radius <= 0.50)[..., None], (14, 14, 22), colour)
    colour = np.where((radius > 0.93)[..., None], ramp(b / EYE["radius"], [-0.9, 0.9], [(92, 78, 74), (96, 62, 40)]), colour)
    glint = np.hypot(a + 0.75, b - 0.75) < 0.42
    return np.where(glint[..., None], (238, 242, 248), colour)


def fan(d, h, rays, sharp=0.32):
    """Rays of a fin, given as (foot, tip) lines: 0..1 where one runs."""
    best = np.full(np.shape(d), np.inf)
    for foot, tip in rays:
        best = np.minimum(best, polyline_distance(d, h, [foot, tip])[0])
    return step(sharp + 0.22, sharp - 0.10, best)


def spread(foot_a, foot_b, tip_line, count):
    """Feet evenly between two points, tips evenly along a line."""
    line = np.asarray(tip_line, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    shares = np.linspace(0, 1, count)
    tips = np.stack([np.interp(shares * way[-1], way, line[:, i]) for i in (0, 1)], axis=1)
    feet = np.array(foot_a) + shares[:, None] * np.subtract(foot_b, foot_a)
    return list(zip(feet, tips))


def paint_dorsal1(d, h):
    """Dark along the front, rosy white behind it."""
    front = smooth(np.concatenate([[(31.0, 20.0)], D1_FRONT]))
    depth = polyline_distance(d, h, front)[0]
    colour = ramp(h, [22, 34, 50], [(236, 214, 208), (244, 224, 218), (252, 246, 242)])
    # the skin sinks between the spines
    colour = mix(colour, (206, 178, 178), 0.55 * step(1.0, 3.0, depth) * step(44, 34, h))
    colour = mix(colour, (252, 242, 236), 0.85 * fan(d, h, SPINES_1[2:], 0.36))
    dark = np.interp(h, [22, 26, 34, 42, 48, 50], [6.0, 5.0, 3.6, 2.4, 1.0, 0.0])
    behind = d > np.interp(h, [20, 31, 35, 42, 50], [34.6, 36.6, 39.0, 43.6, 49.8])
    colour = mix(colour, np.array(DARK, float) + 6, step(dark + 0.25, dark - 0.25, depth) * behind)
    colour = mix(colour, (112, 72, 62), 0.8 * step(0.55, 0.25, depth) * behind * step(49, 46, h))      # the longest spine itself
    colour = mix(colour, (226, 190, 176), 0.9 * ((h < 33.5) & ~behind))                    # the two small spines before it
    colour = mix(colour, DARK, bars(d, h, ("middle",)) * step(27.0, 25.0, h))
    return colour, inside(d, h, DORSAL_1)


def sickle(d, h, front_line, hind_line, feet, count, black):
    """Second dorsal or anal fin: clear skin with pale rays, a black blade, a rosy front."""
    colour = np.broadcast_to(np.array(CLEAR, float), (*np.shape(d), 3))
    hind = polyline_distance(d, h, smooth(hind_line))[0]
    colour = mix(colour, ROSE, 0.35 * step(1.6, 0.2, hind))
    colour = mix(colour, RAY, 0.90 * fan(d, h, spread(*feet, hind_line[2:], count)))
    blade = inside(d, h, black)
    distance = polyline_distance(d, h, np.concatenate([black, black[:1]]))[0]
    share = np.clip(0.5 + np.where(blade, 1, -1) * distance / 0.6, 0, 1)
    front = polyline_distance(d, h, smooth(front_line))[0]
    streak = 0.5 + 0.5 * np.cos(2 * np.pi * front / 1.5)
    dark = np.array(DARK, float) + (15 * streak)[..., None] * (1.0, 0.75, 0.7)
    colour = mix(colour, dark, share)
    return colour, share, front


def paint_dorsal2(d, h):
    black = np.concatenate([[(55.6, 19.0), (57.4, 22.8), (61.0, 25.6), (67.0, 29.8), (74.0, 33.9), (81.0, 37.1)], [(98.0, 41.5), (98.0, 39.5)],
                            [(90.5, 37.0), (84.5, 34.0), (79.0, 30.2), (74.4, 26.8), (69.0, 23.4), (64.6, 20.4), (61.8, 17.4), (56.0, 14.0)]])
    colour, share, front = sickle(d, h, D2_FRONT, D2_HIND, ((60.0, 18.0), (68.0, 5.0)), 11, black)
    lead = (d < 82) * (1 - share) * step(np.interp(d, [50, 58, 66, 82], [6, 4.2, 2.2, 0.8]) + 0.2, np.interp(d, [50, 58, 66, 82], [6, 4.2, 2.2, 0.8]) - 0.2, front)
    pale = ramp(d, [50, 62, 80], [(248, 232, 224), (236, 196, 184), (150, 92, 80)])
    pale = mix(pale, (206, 158, 146), 0.5 * (np.cos(2 * np.pi * front / 1.3) < -0.2))
    colour = mix(colour, pale, lead)
    colour = mix(colour, (104, 62, 54), 0.7 * step(0.55, 0.2, front) * step(68, 80, d))
    colour = mix(colour, DARK, bars(d, h, ("hind", "narrow", "thin")) * (h < 21.5) * (d < 67))
    return colour, inside(d, h, DORSAL_2)


def paint_anal(d, h):
    black = np.array([(55.0, -14.0), (56.0, -18.6), (59.6, -22.8), (64.0, -27.0), (68.0, -30.6), (74.5, -35.5), (74.5, -33.0), (70.2, -28.6), (68.2, -24.6), (66.8, -21.0), (64.0, -17.6), (61.0, -14.0)])
    colour, share, front = sickle(d, h, ANAL_FRONT, ANAL_REAR, ((60.5, -13.0), (68.0, -3.0)), 10, black)
    wide = np.interp(d, [47, 56, 64, 70], [6.0, 4.0, 1.4, 0.4])
    lead = (1 - share) * step(wide + 0.2, wide - 0.2, front) * (d < 70)
    pale = ramp(d, [48, 60, 70], [(250, 234, 228), (240, 200, 190), (214, 150, 138)])
    pale = mix(pale, (216, 164, 154), 0.5 * (np.cos(2 * np.pi * front / 1.3) < -0.2))
    colour = mix(colour, pale, lead)
    colour = mix(colour, DARK, bars(d, h, ("hind", "narrow")) * (h > -16) * (d < 67.4))
    return colour, inside(d, h, ANAL)


def paint_caudal(d, h):
    y = np.abs(h - AXIS)
    side = np.sign(h - AXIS)
    colour = ramp(d, [82, 90, 100], [(214, 198, 202), (204, 198, 208), (216, 208, 214)])
    rays = spread((76.0, 3.2), (76.0, 0.0), smooth(HOLLOW), 9)
    colour = mix(colour, (178, 176, 194), 0.75 * (1 - fan(d, y, rays, 0.42)))
    colour = mix(colour, (252, 246, 246), 0.7 * fan(d, y, rays, 0.25))
    colour = mix(colour, ROSE, 0.30 * step(94, 86, d) * step(6, 2, y))
    edge = polyline_distance(d, y, smooth(LOBE))[0]
    wide = np.interp(d, [80, 88, 100], [3.4, 2.3, 1.1])
    colour = mix(colour, np.array(DARK, float) + 5, step(wide + 0.3, wide - 0.3, edge))
    colour = mix(colour, (122, 74, 64), 0.7 * step(0.55, 0.25, edge) * step(84, 90, d))
    stem = bars(d, h, ("tail",))
    base = d < np.interp(y, [0, 3, 6], [80, 80.2, 81])
    colour = mix(colour, DARK, np.maximum(stem, base))
    return colour, inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life, with rosy rays and a red foot; here a pale rose."""
    rays = [((-3.0, 0.0), (15.5 * np.cos(a), 15.5 * np.sin(a))) for a in np.linspace(-0.42, 0.40, 9)]
    colour = ramp(p, [0, 4, 9, 15], [(214, 138, 116), (222, 172, 160), (220, 194, 190), (216, 206, 208)])
    colour = mix(colour, (250, 236, 230), 0.8 * fan(p, q, rays, 0.26) * step(1, 4, p))
    colour = mix(colour, (186, 146, 142), 0.5 * (1 - fan(p, q, rays, 0.45)) * step(1, 5, p))
    edge = polyline_distance(p, q, PECTORAL_OUTLINE[:4])[0]
    return mix(colour, (222, 140, 124), 0.7 * step(0.7, 0.35, edge)), inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Nearly black, behind a strong rosy white spine."""
    front, hind = smooth(PELVIC_FRONT), smooth(PELVIC_HIND)
    rays = spread((-3.0, -1.0), (-3.0, 3.6), hind[1:-4], 12)
    colour = np.broadcast_to(np.array(DARK, float), (*np.shape(p), 3))
    colour = mix(colour, (92, 60, 52), 0.75 * fan(p, q, rays, 0.22))
    colour = mix(colour, (128, 78, 66), 0.35 * step(8, 0, p))
    edge = polyline_distance(p, q, front)[0]
    wide = np.interp(p, [0, 10, 20, 28], [2.6, 2.0, 1.1, 0.0])
    pale = ramp(p, [0, 12, 26], [(250, 226, 218), (240, 196, 186), (198, 128, 114)])
    colour = mix(colour, pale, step(wide + 0.25, wide - 0.25, edge))
    colour = mix(colour, (190, 112, 100), 0.75 * step(0.3, 0.1, np.abs(edge - wide * 0.55)) * step(22, 16, p))      # the groove behind the spine
    margin = polyline_distance(p, q, hind)[0]
    return mix(colour, (226, 196, 186), 0.8 * step(0.50, 0.25, margin) * step(2, 8, p)), inside(p, q, PELVIC_OUTLINE)


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 96, 96), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("dorsal1", paint_dorsal1), ("dorsal2", paint_dorsal2), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering among the weeds: the pectoral fins scull, the disc hangs still and only nods a little.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.0, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 20 * animkit.sine(phase, 4, l)), s * 10 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * (2 + 2 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * animkit.sine(phase, 1, 60), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 150), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 170), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.4 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second: 1.8 beats a second. The disc stays stiff; the stalk and the fin of
    # the tail do the work, and the pectoral fins row along once with every beat.
    swim = animkit.Clip(1.1111, 32)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.4, 40), ("tail", 8.0, 95), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 14 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 1))
    swim.hold("dorsal_fin_1", "rotation", (-7, 0, 0))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 90), 0))
    swim.rotate("anal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 90), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from the rear body on. The first dorsal fin is laid down, the sickle of
    # the second cannot fold and only leans back.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 45), ("tail", 15.0, 100), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (26, 0, sign * -8))
    dart.hold("dorsal_fin_1", "rotation", (-32, 0, 0))
    dart.rotate("dorsal_fin_2", lambda phase: (-5, -4.0 * animkit.sine(phase, 1, 45), 0))
    dart.rotate("anal_fin", lambda phase: (4, -3.0 * animkit.sine(phase, 1, 45), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered so
    # that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -SNOUT * UNIT + 0.24 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (16, 0, sign * 9))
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
