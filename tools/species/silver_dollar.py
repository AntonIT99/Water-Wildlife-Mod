"""Silver dollar (Metynnis hypsauchen): model, texture and animations.

    python tools/species/silver_dollar.py            writes the three asset files
    python tools/species/silver_dollar.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the
hind edge of the tail fin. Everything below is in percent of that length: `d` behind the tip of the snout,
`h` above the mouth. Outline and fins were measured on a photograph of a living fish exactly from the side:
without its tail fin it is 1.3 times as long as high. The back falls along the base of the dorsal fin, runs level
for a stretch and falls again under the long, low adipose fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "silver_dollar"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.4       # texels per percent of the length: 23 to the centimetre of fish
EYE_DENSITY = 4.6
UNIT = 0.024        # units of the game per percent
SNOUT = 34.5        # height of the mouth above the ground: the belly lies at 0.2 units, the anal fin just clears the ground


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.6, -2.0, 1.30),
    (1.2, 5.0, -3.6, 2.00),
    (2.8, 7.4, -5.4, 2.60),
    (6.6, 12.6, -9.0, 3.65),
    (10.0, 16.8, -11.9, 4.35),
    (15.6, 23.3, -16.8, 5.15),
    (22.9, 29.5, -21.8, 5.90),
    (30.0, 33.7, -24.9, 6.20),
    (36.2, 35.5, -26.0, 6.20),
    (45.0, 31.4, -25.8, 5.75),
    (54.0, 27.0, -24.4, 4.95),
    (58.5, 26.8, -23.3, 4.45),
    (62.4, 26.0, -17.6, 3.95),
    (67.2, 21.9, -10.0, 3.25),
    (73.0, 17.2, -0.2, 2.40),
    (77.4, 16.3, 6.0, 1.85),
    (81.4, 16.6, 6.2, 1.45),
    (84.6, 16.4, 6.6, 0.00),
])
MOUTH_CORNER = 2.8
JOINTS = (57.0, 77.4, 81.4)       # body | rear | tail | caudal fin
AXIS = 11.4                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. A coin with rounded faces: the flank thins steadily
# towards back and belly, so that its parts look in clearly different directions; the belly is a keel.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (2.8, 0.52, 0.07, 0.90, 0.32, 1.00, 0.68, 0.86, 0.84, 0.50, 0.96),
    (8.0, 0.44, 0.055, 0.84, 0.25, 1.00, 0.58, 0.88, 0.80, 0.50, 0.95),
    (20.0, 0.36, 0.045, 0.69, 0.18, 1.00, 0.57, 0.84, 0.77, 0.42, 0.945),
    (57.0, 0.36, 0.045, 0.69, 0.18, 1.00, 0.55, 0.82, 0.76, 0.38, 0.945),
    (77.4, 0.50, 0.080, 0.88, 0.26, 1.00, 0.50, 0.86, 0.75, 0.48, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
# Each ring by the lengths of its seven points. The two rings on the head sweep along the edges of
# preopercle and gill cover; behind the latter the skin steps in.
GILL_EDGE = (14.6, 15.4, 17.6, 19.2, 18.4, 16.0, 13.8)
STATIONS = (0.3, 1.2, MOUTH_CORNER, 6.6, (9.0, 9.6, 11.4, 12.9, 12.6, 11.4, 10.2), GILL_EDGE, GILL_EDGE,
            (23.0, 23.6, 25.4, 26.8, 26.0, 24.0, 22.4), 32.0, 37.0, 45.5, 52.0, JOINTS[0], 62.4, 67.2, 73.0, JOINTS[1], JOINTS[2], 84.6)
CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 12, 16, 17
BULGE = np.array([0, 0, 0.30, 0.42, 0.40, 0, 0])   # how far the gill cover swells out
SINK = np.array([0, 0, 0.25, 0.32, 0.30, 0, 0])    # and the shoulder behind it lies in
EYE = dict(d=6.0, h=1.7, radius=3.05)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.2 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (296, 2), "dorsal": (374, 2), "anal": (372, 92),
          "eye": (466, 2), "jaw": (466, 40), "mouth": (490, 40), "gills": (500, 40), "pelvic": (466, 70), "pectoral": (2, 234), "adipose": (450, 202)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Outlines of the fins on the midline. Below the flesh they run on, so that no gap opens at the base.
# The dorsal fin has a short base and a high front that bends back; its hind edge is hollow.
DORSAL_FRONT = [(36.2, 35.4), (40.4, 39.5), (44.8, 42.8), (49.0, 45.2), (53.0, 46.8), (57.0, 47.6), (60.6, 47.6)]
DORSAL_REAR = [(60.6, 47.6), (58.6, 45.0), (57.4, 42.0), (57.6, 38.6), (58.8, 35.0), (59.8, 31.0), (60.0, 27.9)]
DORSAL = np.concatenate([[(36.4, 32.5)], smooth(DORSAL_FRONT), smooth(DORSAL_REAR)[1:], [(57.4, 26.6), (54.0, 25.0), (44.0, 28.0)]])
DORSAL_RAYS = [((36.6, 34.8), (41.0, 40.2)), ((37.4, 34.6), (50.0, 46.0)), ((39.0, 33.8), (60.8, 48.0)), ((43.0, 31.6), (58.2, 44.4)),
               ((47.0, 29.7), (57.2, 40.0)), ((50.5, 28.0), (58.8, 35.0)), ((53.8, 26.6), (60.4, 28.0))]
DORSAL_FACES = [[(35.0, 33.0), (43.0, 29.5), (46.0, 45.2), (35.4, 36.8)], [(43.0, 29.5), (49.0, 26.5), (55.5, 49.0), (46.0, 45.2)],
                [(49.0, 26.5), (56.0, 25.0), (61.4, 48.6), (55.5, 49.0)], [(56.0, 25.0), (61.0, 27.0), (61.4, 48.6)]]
# The anal fin: a pointed front lobe, then a low edge that climbs steeply to the stalk of the tail.
ANAL_FRONT = [(58.6, -23.0), (61.4, -27.0), (64.8, -30.4), (68.6, -32.8), (72.4, -33.6)]
ANAL_EDGE = [(72.4, -33.6), (72.9, -29.0), (73.6, -24.0), (75.0, -17.6), (76.9, -10.4), (78.8, -3.4), (79.9, 2.4), (79.6, 5.4)]
ANAL = np.concatenate([[(59.6, -19.5)], smooth(ANAL_FRONT), smooth(ANAL_EDGE)[1:], [(77.6, 7.2), (72.5, 2.0), (66.0, -9.0)]])
ANAL_RAYS = [((58.8, -22.6), (62.4, -28.4)), ((59.4, -21.8), (68.0, -33.0)), ((60.4, -20.4), (72.8, -34.0)), ((62.6, -16.8), (73.4, -26.6)),
             ((66.0, -11.6), (74.8, -18.6)), ((69.4, -6.0), (76.9, -10.6)), ((72.8, -0.2), (78.8, -3.4)), ((75.4, 3.6), (80.0, 1.6)), ((77.4, 6.4), (79.9, 5.4))]
ANAL_FACES = [[(57.8, -21.0), (62.5, -14.0), (73.8, -35.4), (61.4, -30.0)], [(62.5, -14.0), (67.5, -6.0), (77.0, -17.5), (73.8, -35.4)],
              [(67.5, -6.0), (72.5, 2.4), (79.6, -4.6), (77.0, -17.5)], [(72.5, 2.4), (78.0, 8.0), (81.0, 6.2), (79.6, -4.6)]]
# The adipose fin: a long, low fold of skin over the falling end of the back, free at its hind end.
ADIPOSE = np.concatenate([[(60.4, 25.0)], smooth([(60.4, 26.6), (62.4, 27.6), (66.5, 27.4), (70.4, 25.3), (73.8, 22.2), (76.0, 18.9), (75.8, 17.4)]), [(74.0, 16.0), (66.0, 21.0)]])
ADIPOSE_FACES = [[(60.0, 25.0), (66.0, 21.0), (68.6, 28.9), (60.0, 28.7)], [(66.0, 21.0), (74.0, 15.8), (76.8, 17.6), (68.6, 28.9)]]
# The tail fin: broad pointed lobes, forked no deeper than a third.
CAUDAL_UPPER = [(80.0, 16.6), (83.0, 18.8), (88.2, 25.6), (93.0, 32.8), (96.2, 37.2), (99.0, 39.6)]
CAUDAL_LOWER = [(80.0, 6.2), (82.6, 2.4), (85.4, -4.0), (89.4, -12.0), (93.4, -17.4), (97.0, -20.4)]
CAUDAL_EDGE = [(99.0, 39.6), (100.2, 36.0), (100.0, 30.0), (98.2, 22.0), (95.6, 15.4), (94.2, 11.0), (95.4, 6.0), (97.4, -2.0), (98.6, -11.0), (98.4, -17.0), (97.0, -20.4)]
CAUDAL = np.concatenate([smooth(CAUDAL_UPPER), smooth(CAUDAL_EDGE)[1:], smooth(CAUDAL_LOWER)[-2::-1]])
CAUDAL_RAYS = [((82.0, 17.4), (99.0, 40.4)), ((82.2, 15.6), (100.8, 34.0)), ((82.4, 13.6), (98.8, 23.0)), ((82.4, AXIS), (94.4, 11.2)),
               ((82.4, 9.2), (97.4, -1.0)), ((82.2, 7.2), (99.2, -12.0)), ((82.0, 5.4), (97.0, -21.2))]
CAUDAL_FACES = [[(79.0, AXIS), (79.0, 17.0), (99.2, 42.4), (101.0, 34.0)], [(79.0, AXIS), (101.0, 34.0), (99.6, -17.0)], [(79.0, AXIS), (99.6, -17.0), (97.8, -23.4), (79.0, 5.6)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down a little."""
    return -0.1 - np.asarray(d) * 1.5 / MOUTH_CORNER


def rounded(ring, d, sweep=0.9):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.6], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def section(ds):
    """Half ring of the closed body. Each point may sit at its own length, which lets a ring sweep.
    Heights are counted from the mouth; `to_size` lifts them."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    ring = []
    for i, d in enumerate(ds):
        fx, fy = (0.0, 0.0) if i == 0 else (0.0, 1.0) if i == POINTS - 1 else (SHAPES(f"x{i - 1}", d), SHAPES(f"y{i - 1}", d))
        ring.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(ring, float)


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.45 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), (0.55 * w, t - 0.10 * (t - m), z(d)), (0.92 * w, t - 0.45 * (t - m), z(d)), (w, m, z(d)),
                    (0.66 * w, m, z(d)), (0.33 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    body = [snout(d) if i < CORNER_RING else section(d) for i, d in enumerate(STATIONS)]
    body[CORNER_RING][:WIDEST] = snout(MOUTH_CORNER)[:WIDEST]
    body[CORNER_RING][WIDEST:] = chin_points(MOUTH_CORNER)
    body[GILL_RING][:, 0] += BULGE
    body[GILL_RING + 1][:, 0] -= SINK
    body[GILL_RING + 1][:, 2] += 0.15 * (SINK > 0)
    body[-1][:, 2] += (-1.0, -0.3, 0.1, 0.3, 0.1, -0.3, -1.0)      # the flesh of the tail ends in a round edge on the fin
    return body


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The paired fins of the right side: origin, direction of the fin, direction across it, outline, rays and faces in that plane.
def plane(origin, along, across):
    along = unit(along)
    return np.array(origin, float), along, unit(np.cross(np.cross(along, across), along))


PECTORAL = plane((3.9, -10.4, z(16.6)), [0.42, -0.10, 0.90], [0.25, 1, 0])
PECTORAL_OUTLINE = [(-1.2, 1.4), (4.0, 2.2), (10.0, 2.7), (14.4, 2.6), (16.0, 1.5), (14.4, -0.6), (10.0, -2.3), (4.0, -2.2), (-1.2, -1.4)]
PECTORAL_RAYS = [((-0.5, 1.3), (13.6, 2.9)), ((-0.5, 0.5), (16.2, 1.9)), ((-0.5, -0.4), (14.2, -0.9)), ((-0.5, -1.3), (8.0, -2.7))]
PECTORAL_FACES = [[(-1.4, -1.8), (-1.4, 1.8), (8.0, 3.1), (8.0, -2.7)], [(8.0, -2.7), (8.0, 3.1), (15.6, 3.1), (16.4, 0.6)]]
PELVIC = plane((1.2, -23.8, z(38.6)), [0.26, -0.52, 0.80], [0.60, 0.70, 0.3])
PELVIC_OUTLINE = [(-1.6, 1.0), (4.0, 2.2), (8.4, 2.4), (10.2, 1.2), (10.4, -0.8), (7.0, -1.7), (-1.6, -1.2)]
PELVIC_RAYS = [((-0.5, 0.9), (8.2, 2.8)), ((-0.5, 0.0), (10.8, 0.6)), ((-0.5, -0.9), (9.8, -1.5))]
PELVIC_FACES = [[(-1.8, -1.6), (-1.8, 1.4), (7.0, 3.0), (11.0, 1.4)], [(-1.8, -1.6), (11.0, 1.4), (10.8, -1.9)]]


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture, a whole number of texels."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 4, 0))
    body = model.bone("body", "root", (0, 4, z(38)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, 33.5, z(38)))
    model.bone("anal_fin", "rear", (0, -20.0, z(60.5)))
    for name, (origin, _, _) in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name="mouth"):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the edge of the gill cover looks backwards
            mesh.add(points, patch("gills"), outward=(0.2 * side, 0, 1), island="gills")
            continue
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip, one face for each side and one between them.
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [loft.flat[0][j] + corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[3], tip[3] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    low_in = hinge[5] * (0.6, 1, 1) + (0, 0.7, 0)
    body.add([hinge[3], hinge[3] * flip, low_in * flip, low_in], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.95, range(POINTS)), (FIRST_TAIL, tail, 0.72, (0, 2, 3, 4, 6)), (FIRST_CAUDAL, caudal, 0.70, (0, 3, 6))):
        chosen = list(chosen)
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, 2.0)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4, 0), flat[k], flat[k + 1], flat[k + 1] - (4, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can move. It reaches a little beyond the upper lip.
    def jaw_ring(d, scale=1.0, forward=0.0):
        return rounded([p - np.array((0, 0.05, forward)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0, 0.98), jaw_ring(MOUTH_CORNER, 1.01, -0.3)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.4, z(2)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    jaw.add([front[0], front[0] * flip, front[2] * flip, front[2]], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 2, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body)

    # Fins on the midline.
    for mesh, name, faces in ((model.mesh("dorsal_fin_1"), "dorsal", DORSAL_FACES), (model.mesh("anal_fin"), "anal", ANAL_FACES), (rear, "adipose", ADIPOSE_FACES), (caudal, "caudal", CAUDAL_FACES)):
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.017)
    return to_size(model)


def to_size(model):
    """From percent of the length, counted from the mouth, to the units of the game."""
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
    around = [on_skin(body, EYE["d"] + 2.2 * np.cos(a), EYE["h"] + 2.2 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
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

    foot, dome = circle(1.12, -0.30), circle(0.74, 0.66)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.6, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so the silver is painted almost
# white, with a breath of blue and green; what makes it look like metal is the darker back beside it, and
# broad soft patches of slightly different tint.

BACK = ([0.00, 0.035, 0.08, 0.14, 0.22, 0.34, 0.52, 0.74, 0.90, 1.00],
        [(70, 86, 92), (88, 110, 114), (118, 146, 150), (166, 198, 200), (204, 232, 231), (216, 240, 242), (220, 242, 248), (228, 247, 254), (234, 250, 255), (232, 246, 250)])
WHITE = (244, 254, 255)
CHEEK = smooth([(11.4, 9.0), (12.6, 4.4), (12.8, -1.0), (12.3, -5.6), (10.9, -9.0), (8.4, -9.8)])
LATERAL = smooth([(19.2, 6.6), (24.0, 5.4), (32.0, 5.2), (42.0, 7.0), (54.0, 9.6), (66.0, 11.0), (82.0, 11.5)])


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = ramp(t + 0.018 * (noise(d * 0.35, t * 9, 1) - 0.5), *BACK)
    # behind the corner of the belly the flank turns upwards at once
    colour *= (1 - 0.09 * step(56.9, 57.1, d) * step(66, 57, d) * step(0.56, 0.72, t))[..., None]
    # Mother-of-pearl in broad patches: sea green above, blue across the middle, a trace of rose below.
    colour = mix(colour, (186, 234, 224), 0.42 * step(0.10, 0.20, t) * step(0.50, 0.32, t) * step(0.35, 0.70, noise(d * 0.075, h * 0.10, 8)))
    colour = mix(colour, (192, 226, 252), 0.44 * step(0.24, 0.40, t) * step(0.90, 0.70, t) * step(0.40, 0.72, noise(d * 0.070 + 4, h * 0.085, 19)))
    colour = mix(colour, (238, 236, 250), 0.40 * step(0.50, 0.66, t) * step(0.48, 0.74, noise(d * 0.085 + 9, h * 0.10, 23)))
    # Very small scales in rows that run a little upwards to the tail: only a shimmer.
    row = (h - 0.06 * d) * DENSITY / 3.0
    column = d * DENSITY / 4.0 + 0.5 * (np.floor(row) % 2)
    chance = cell_random(np.floor(column), np.floor(row), 7)
    body = step(18.5, 21, d) * step(1.0, 0.93, t)
    fine = body * step(83, 79, d)
    colour *= (1 + fine * (0.055 * (chance - 0.5) - 0.040 * (column % 1.0 > 0.74) * step(0.95, 0.75, t)))[..., None]
    # wide soft gleams, as on a sheet of polished metal, and single scales that flash
    gleam = step(0.38, 0.80, noise(d * 0.050 + 3, h * 0.15 - d * 0.02, 29)) * step(0.14, 0.26, t) * step(19, 27, d)
    colour = mix(colour, WHITE, 0.85 * gleam)
    # eases the steps in the light between the facets
    colour *= np.interp(k, [0.0, 0.9, 1.0, 1.4, 1.95, 2.05, 2.5, 2.96, 3.04, 3.5, 3.96, 4.04, 6.0], [1, 0.97, 1, 1, 0.92, 1, 1, 0.93, 1, 1, 0.94, 1, 1])[..., None]
    colour = mix(colour, WHITE, 0.80 * fine * (chance > 0.88 - 0.10 * gleam) * step(0.10, 0.2, t))
    # faint small dots on the upper flank, and a soft dusky blotch behind the gill cover
    dots = np.zeros(np.shape(d))
    for at, up in DOTS:
        dots = np.maximum(dots, step(0.95, 0.45, np.hypot(d - at, h - up)))
    colour = mix(colour, (142, 164, 166), 0.40 * dots)
    colour = mix(colour, (126, 146, 150), 0.42 * step(1.25, 0.45, np.hypot((d - 23.0) / 2.0, (h - 9.6) / 2.9)))
    # the lateral line dips behind the gill cover and rises to the stalk of the tail
    line = polyline_distance(d, h, LATERAL)[0]
    colour = mix(colour, (150, 172, 174), 0.46 * step(0.42, 0.18, line) * (d > 19.5) * (d < 82))
    colour = mix(colour, WHITE, 0.45 * step(0.30, 0.15, np.abs(line - 0.55)) * (d > 19.5) * (d < 80))
    # where fins stand: a golden seam under the dorsal, dusky under the anal fin
    colour = mix(colour, (172, 168, 138), 0.50 * step(0.022, 0.010, t) * (d > 36) * (d < 56))
    colour = mix(colour, (188, 196, 190), 0.55 * step(0.965, 0.99, t) * (d > 58) * (d < 78))
    # the stalk of the tail turns towards the light behind, and runs over into the fin
    colour = mix(colour, (206, 212, 200), 0.65 * step(79.5, 84.0, d))
    colour *= (1 - 0.14 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]
    # shadow behind the gill cover
    colour = np.where((ring <= GILL_RING + 0.001)[..., None], paint_head(colour, h, d, k, ring, t), colour)
    behind = (ring - GILL_RING - 1) * 7.5      # about how far behind the edge
    return mix(colour, (122, 140, 142), 0.60 * (ring > GILL_RING + 0.9) * step(1.7, 0.2, behind) * step(0.10, 0.2, t) * step(0.95, 0.86, t))


DOTS = [(28.0, 20.6), (31.6, 16.2), (33.8, 23.6), (37.0, 19.0), (39.8, 14.0), (41.4, 23.0), (44.6, 18.0), (48.2, 21.4), (49.4, 14.8), (53.4, 18.4), (57.0, 21.6), (58.0, 15.8), (35.6, 11.6), (62.4, 18.2)]


def paint_head(colour, h, d, k, ring, t):
    """Smooth and without scales: a dusky crown, cheek and gill cover of polished silver with some gold."""
    colour = mix(colour, (170, 184, 176), 0.55 * step(17.5, 11.0, d) * step(-1.0, 1.4, h - np.interp(d, [0, 4, 8, 14, 20], [3.6, 6.4, 9.0, 13.0, 20.0])))
    colour = mix(colour, (104, 120, 118), 0.50 * step(0.12, 0.03, t) * step(15.0, 8.0, d))
    # each plate bright before its edge, a crease behind it
    cheek_edge, gill_edge = polyline_distance(d, h, CHEEK)[0], (GILL_RING - ring) * 6.0
    cheek = inside(d, h, np.concatenate([CHEEK, [(4, -4), (4, 8)]]))
    colour = mix(colour, (232, 236, 214), 0.42 * cheek * step(8.5, 4.5, h))
    colour = mix(colour, WHITE, 0.70 * cheek * step(8.5, 6.0, h) * step(2.2, 0.8, cheek_edge))
    colour = mix(colour, (112, 128, 126), 0.66 * ~cheek * step(0.75, 0.25, cheek_edge) * step(10.5, 8.0, h))
    plate = ~cheek * step(8.6, 10.6, d) * step(12.0, 9.0, h)
    colour = mix(colour, (206, 232, 232), 0.50 * plate * step(0.35, 0.7, noise(d * 0.32, h * 0.22, 31)))
    colour = mix(colour, WHITE, 0.65 * plate * step(1.9, 0.9, gill_edge) * step(0.3, 0.6, gill_edge))
    colour = mix(colour, (146, 162, 160), 0.50 * plate * step(0.62, 0.35, gill_edge))
    # the lower corner of the gill cover and the throat shine golden
    colour = mix(colour, (240, 200, 104), 0.75 * step(1.15, 0.55, np.hypot((d - 13.2) / 2.0, (h + 9.4) / 1.4)))
    colour = mix(colour, (236, 224, 166), 0.45 * step(0.84, 0.94, t) * step(3.0, 5.0, d))
    # the socket, dusky above and below the eye, as the dark stroke through it runs on
    away = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    colour = mix(colour, (134, 148, 142), 0.62 * step(1.42, 1.14, away))
    colour = mix(colour, (112, 126, 122), 0.40 * step(1.5, 0.6, np.abs(d - EYE["d"] - 0.1)) * step(2.05, 1.3, away))
    # nostril, snout and lips
    colour = mix(colour, (150, 158, 146), 0.60 * step(4.2, 1.2, d) * step(2.2, 3.4, h))
    colour = mix(colour, (52, 62, 62), 0.85 * (np.hypot((d - 2.9) / 0.62, (h - 5.1) / 0.5) < 1))
    lip = h - mouth(d)
    colour = mix(colour, (214, 202, 184), 0.70 * (d < 2.5) * step(1.9, 1.2, lip))
    return mix(colour, (84, 84, 80), 0.80 * (d < MOUTH_CORNER + 0.5) * (np.abs(lip) < 0.42))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [0, 1.0, 3.0], [(190, 180, 162), (212, 212, 196), (236, 236, 216)])
    return mix(colour, (84, 84, 80), 0.75 * (np.abs(h - mouth(d)) < 0.34))


def paint_eye(attrs):
    """A large eye: a yellow to orange ring in a silver iris, a dusky upright stroke through both, a round pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.2, 0.9], [(250, 252, 240), (238, 240, 216), (186, 192, 168)])
    colour = np.where((radius < 0.82)[..., None], ramp(radius, [0.48, 0.62, 0.82], [(255, 226, 92), (250, 190, 50), (232, 164, 56)]), colour)
    colour = mix(colour, (62, 60, 48), 0.72 * step(0.30, 0.18, np.abs(a)) * (radius < 1.0))
    colour = np.where((radius < 0.47)[..., None], (11, 13, 17), colour)
    colour = np.where((radius > 0.98)[..., None], (112, 124, 118), colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.20)) < 0.10)[..., None], (250, 252, 252), colour)


def fan(rays, count):
    """All rays of a fin, from the few that are given."""
    rays = np.asarray(rays, float)
    at = np.linspace(0, len(rays) - 1, count)
    return np.stack([[np.interp(at, range(len(rays)), rays[:, i, j]) for j in range(2)] for i in range(2)]).transpose(2, 0, 1)


def ray_lines(m, half=0.17):
    """1 on a ray, 0 between two."""
    return step(half + 0.14, half, m.ray)


def notched(m, d, h, edge, deep=0.42):
    """Where the membrane between two rays draws back a little from the free edge."""
    return (polyline_distance(d, h, edge)[0] < deep) & (m.ray > 0.30) & (m.gap > 0.75)


# Clear fins cannot be drawn see-through; an upright sheet gets little light, so they are painted pale.
def paint_dorsal(d, h):
    """Clear grey with a dusky front edge and tip; small dark dashes stand in rows between the rays."""
    m = FinMap(d, h, fan(DORSAL_RAYS, 19))
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(236, 234, 208), (238, 246, 242), (226, 240, 242), (176, 192, 198)])
    colour = mix(colour, (160, 176, 180), 0.55 * ray_lines(m))
    dash = ((m.along * 5.5 + 0.10 * m.cell) % 1.0 < 0.34) & (m.along > 0.16) & (m.along < 0.84) & (m.cell > 5)
    colour = mix(colour, (122, 138, 148), 0.62 * dash * (m.ray > 0.16))
    front = polyline_distance(d, h, smooth(DORSAL_FRONT))[0]
    colour = mix(colour, (108, 118, 120), 0.75 * step(0.95, 0.45, front))
    return colour, inside(d, h, DORSAL) & ~notched(m, d, h, smooth(DORSAL_REAR))


def paint_anal(d, h):
    """Red on the front lobe, orange further back along the edge, clear bluish grey at the root and behind."""
    m = FinMap(d, h, fan(ANAL_RAYS, 37))
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(232, 244, 242), (236, 248, 250), (222, 236, 240)])
    red = step(0.02, 0.62, m.along + 0.10 * (noise(d * 0.5, h * 0.5, 41) - 0.5)) * np.interp(m.position, [0.0, 0.10, 0.34, 0.52, 0.72], [1.0, 1.0, 0.92, 0.55, 0.0])
    warm = ramp(m.position, [0.0, 0.22, 0.45, 0.75], [(226, 62, 36), (232, 60, 34), (244, 112, 54), (250, 168, 104)])
    colour = mix(colour, warm, np.clip(1.15 * red, 0, 1))
    front = polyline_distance(d, h, smooth(ANAL_FRONT))[0]
    colour = mix(colour, (246, 112, 60), 0.70 * step(1.0, 0.4, front))
    colour = mix(colour, colour * 0.74, 0.60 * ray_lines(m))
    colour = mix(colour, (150, 164, 168), 0.55 * step(1.0, 0.4, polyline_distance(d, h, smooth(ANAL_EDGE))[0]) * step(0.45, 0.7, m.position))
    return colour, inside(d, h, ANAL) & ~notched(m, d, h, smooth(ANAL_EDGE))


def paint_adipose(d, h):
    """A fold of skin: silver grey like the back, with a pale golden edge."""
    edge = polyline_distance(d, h, ADIPOSE[1:-2])[0]
    colour = ramp(edge, [0.0, 0.6, 1.1, 3.5], [(250, 244, 206), (236, 236, 208), (204, 220, 218), (176, 196, 196)])
    return colour * (1 + 0.06 * (noise(d * 0.9, h * 0.9, 51) - 0.5))[..., None], inside(d, h, ADIPOSE)


def paint_caudal(d, h):
    """Clear, with fine rays and a faint dark hem."""
    m = FinMap(d, h, fan(CAUDAL_RAYS, 21))
    colour = ramp(d, [81, 85, 92, 100], [(236, 242, 228), (236, 246, 242), (232, 246, 250), (218, 234, 242)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.16) & (m.along > 0.55) & (m.gap > 1.3)
    colour = mix(colour, (164, 180, 186), 0.60 * np.maximum(ray_lines(m), twig))
    hem = polyline_distance(d, h, smooth(CAUDAL_EDGE))[0]
    colour = mix(colour, (122, 138, 148), 0.66 * step(1.5, 0.5, hem))
    outer = np.minimum(polyline_distance(d, h, smooth(CAUDAL_UPPER))[0], polyline_distance(d, h, smooth(CAUDAL_LOWER))[0])
    colour = mix(colour, (150, 166, 172), 0.60 * step(0.9, 0.4, outer))
    return colour, inside(d, h, CAUDAL) & ~(notched(m, d, h, smooth(CAUDAL_EDGE), 0.5) & (outer > 1.2))


def paint_pectoral(p, q):
    """Clear, faintly yellow at the root, with a pale front ray."""
    m = FinMap(p, q, fan(PECTORAL_RAYS, 9))
    colour = ramp(p, [0, 4, 16], [(252, 246, 212), (246, 254, 248), (244, 254, 255)])
    colour = mix(colour, (186, 200, 198), 0.60 * ray_lines(m))
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True)) & ~((m.ray > 0.40) & (m.along > 0.90))


def paint_pelvic(p, q):
    m = FinMap(p, q, fan(PELVIC_RAYS, 6))
    colour = ramp(p, [0, 3, 10], [(250, 254, 246), (244, 254, 252), (232, 246, 250)])
    return mix(colour, (176, 192, 194), 0.60 * ray_lines(m)), inside(p, q, PELVIC_OUTLINE) & ~((m.ray > 0.40) & (m.along > 0.92))


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (150, 112, 100)), ("gills", (128, 146, 148))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("dorsal", paint_dorsal), ("anal", paint_anal), ("adipose", paint_adipose), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering in the shoal: the pectoral fins scull in turn, the tail sways, it breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 50), ("tail", 2.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 18 * animkit.sine(phase, 4, l)), s * 10 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 40), 0, s * (2 + 4 * animkit.sine(phase, 1, l + 100))))
    idle.rotate("anal_fin", lambda phase: (0, 1.6 * animkit.sine(phase, 1, 130), 0))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising with the shoal, two beats a second: the stiff disc yaws a little against the tail, which does the work.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.0, 45), ("tail", 9.0, 100), ("caudal_fin", 13.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (10 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (2 + 2 * animkit.sine(phase, 1, 60))))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 90), 0))
    clips["swim"] = swim

    # Fleeing, six beats a second: the dorsal fin laid back, the paired fins pressed to the body.
    dart = animkit.Clip(0.1667, 12)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 7.5, 45), ("tail", 15.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (-16, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-13, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.86, 1))
    clips["dart"] = dart

    # Out of the water, flat on its left side like a coin: two bursts in which head and tail slap, then a pause, gasping.
    flop = animkit.Clip(1.4, 42)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    # the root turns about the middle of the disc: it sinks until the flank lies on the ground
    flop.track("root", "position", lambda phase: (0, -(4 + SNOUT) * UNIT + 0.17 + 0.22 * max(0.0, -curl(phase)) + 0.10 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -13), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 8 * max(0.0, curl(phase))), 0))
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
