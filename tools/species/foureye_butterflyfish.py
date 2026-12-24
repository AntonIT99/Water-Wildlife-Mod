"""Foureye butterflyfish (Chaetodon capistratus): model, texture and animations.

    python tools/species/foureye_butterflyfish.py            writes the three asset files
    python tools/species/foureye_butterflyfish.py --layout   writes a texture that shows the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the
end of the tail. Everything below is in percent of that length: `d` behind the tip of the snout, `h`
above it. Outlines, lines, eye bar and eyespot were measured on photographs of three living fish exactly
from the side, turned until the tail stood upright. With the fins they are about 70 % of their length deep; the
tail stalk lies 10 % higher than the mouth.

The markings run on over body and fins, so one function of (d, h) paints them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "foureye_butterflyfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.2       # texels per percent of the length: a line on the flank is 2 to 5 texels wide
EYE_DENSITY = 4.4
UNIT = 0.016        # units of the game per percent
SNOUT = 29.0        # height of the snout above the ground: the pelvic fins just clear it


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width. Up to the shoulder it is the outline of the fish. Further
# back it thins out into the scaled fins, whose sheets carry its outline on.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.6, -0.9, 0.90),
    (1.1, 2.5, -1.7, 1.50),
    (3.2, 3.9, -2.8, 2.10),
    (7.0, 6.9, -4.6, 3.35),
    (11.0, 12.7, -6.4, 4.55),
    (15.0, 19.8, -8.8, 5.45),
    (17.5, 24.4, -10.4, 5.95),
    (20.0, 28.8, -12.0, 6.40),
    (22.0, 31.7, -13.3, 6.75),
    (27.0, 36.0, -16.0, 7.35),
    (33.0, 39.3, -18.2, 7.75),
    (40.0, 41.5, -19.4, 7.80),
    (50.0, 42.0, -19.9, 7.15),
    (57.0, 40.8, -19.4, 6.30),
    (62.5, 37.6, -17.6, 5.50),
    (72.0, 27.0, -9.0, 3.90),
    (80.0, 16.9, 2.9, 2.15),
    (82.5, 14.8, 4.9, 1.75),
    (84.5, 14.8, 5.0, 1.40),
    (87.0, 14.3, 5.6, 0.00),
])
MOUTH_CORNER = 3.2
JOINTS = (62.5, 80.0, 84.5)       # body | rear | tail | caudal fin; the first lies between two texels
AXIS = 10.0                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. The head is a blunt wedge, the trunk a lens; behind it
# back and belly run out hollow, so that they pass into the sheets of the fins without a step in the light.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (3.2, 0.60, 0.08, 0.94, 0.28, 1.00, 0.56, 0.86, 0.80, 0.48, 0.96),
    (11.5, 0.46, 0.05, 0.84, 0.22, 1.00, 0.55, 0.90, 0.79, 0.50, 0.95),
    (18.5, 0.33, 0.045, 0.75, 0.19, 1.00, 0.55, 0.92, 0.78, 0.52, 0.945),
    (33.0, 0.17, 0.045, 0.69, 0.18, 1.00, 0.50, 0.92, 0.755, 0.52, 0.94),
    (43.0, 0.13, 0.048, 0.62, 0.19, 1.00, 0.49, 0.89, 0.745, 0.45, 0.93),
    (53.0, 0.13, 0.050, 0.55, 0.20, 1.00, 0.48, 0.81, 0.75, 0.32, 0.93),
    (62.5, 0.12, 0.060, 0.52, 0.21, 1.00, 0.48, 0.72, 0.76, 0.20, 0.93),
    (72.0, 0.14, 0.070, 0.56, 0.23, 1.00, 0.50, 0.70, 0.76, 0.20, 0.92),
    (80.0, 0.42, 0.070, 0.86, 0.250, 1.00, 0.50, 0.88, 0.75, 0.44, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 6, 10, 12, 13
EYE = dict(d=13.3, h=6.1, radius=4.10)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.17 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (285, 2), "anal": (384, 2), "caudal": (286, 118), "dorsal_1": (348, 116), "far": (350, 194), "eye": (428, 192), "jaw": (474, 194),
          "mouth": (490, 194), "gills": (500, 194), "pectoral": (4, 214), "pelvic": (68, 214)}
FAR_SHARE = 4   # the skin seen from afar is a picture of its own, this many times smaller,
FAR_WIDE, FAR_HIGH = 72, 56     # and so large
PATCH = 6       # side of the plain patches for the inside of the mouth and the edge of the gill cover


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Edges of the fins on the midline, and their whole outlines, which run on below the flesh.
# The first spines stand free at their tips, which gives the fin a saw-toothed edge.
SPINES = [(24.2, 36.6, 2.2), (27.6, 40.0, 2.4), (31.0, 42.7, 2.4), (34.6, 44.8, 2.2), (38.4, 46.1, 1.9), (42.3, 46.9, 1.6), (46.2, 47.3, 1.3), (50.0, 47.4, 1.0), (53.6, 47.3, 0.7), (57.0, 47.0, 0.4)]
TEETH = [point for (d, h, deep), (after, higher, _) in zip(SPINES, SPINES[1:]) for point in ((d, h), (d + 0.9, h - deep + 0.35 * (higher - h)))]
SOFT_EDGE = smooth([(57.0, 47.0), (62.0, 46.1), (66, 45.0), (70, 43.5), (75, 40.9), (80, 37.0), (85, 31.8), (88.5, 27.2), (90.8, 23.6), (90.5, 21.4), (88, 18.6), (85, 16.2), (81.5, 14.0)], rounds=1)
DORSAL_EDGE = np.concatenate([[(20.6, 29.6), (22.4, 33.4)], TEETH, SOFT_EDGE])
DORSAL = np.concatenate([DORSAL_EDGE, [(78.0, 14.0), (62.0, 30.0), (40.0, 34.0), (20.0, 26.0)]])
ANAL_EDGE = np.concatenate([[(53.0, -19.6), (57.4, -21.6), (58.0, -20.9), (61.8, -22.7), (62.6, -21.6)],
                            smooth([(66.4, -22.4), (69, -21.6), (73, -20.2), (77, -18.4), (81, -15.8), (85, -12.3), (88.5, -8.1), (90.8, -4.6), (90.5, -2.4), (88.5, 0.6), (86, 3.2), (83.5, 5.0), (81, 5.8)], rounds=1)])
ANAL = np.concatenate([ANAL_EDGE, [(78.0, 5.0), (66.0, -8.0), (53.0, -15.0)]])
CAUDAL_EDGE = smooth([(96.4, 25.2), (97.6, 22.5), (99.2, 16.5), (100.0, 10.0), (99.3, 3.5), (97.8, -2.5), (96.6, -5.2)], rounds=1)
CAUDAL = np.concatenate([[(82.0, 14.2), (87.0, 17.0), (91.0, 20.4), (94.8, 24.4)], CAUDAL_EDGE, [(95.2, -4.6), (91.6, -0.8), (87.4, 2.9), (82.0, 5.6)]])

# Faces of these fins, each a little larger than what the outline leaves of it. Both parts of the dorsal
# fin meet on the upright line through the joint, about which they turn. The front one runs on for two more
# texels, which both show alike, so that no slit opens between them.
SEAM = JOINTS[0]
SHARED = SEAM + 0.625
DORSAL_1 = [[(20.4, 26.0), (35.0, 38.0), (35.0, 46.0), (20.4, 32.2)],
            [(35.0, 38.0), (48.0, 40.0), (48.0, 48.2), (35.0, 46.0)],
            [(48.0, 40.0), (SHARED, 35.0), (SHARED, 46.9), (48.0, 48.2)]]
DORSAL_2 = [[(SEAM, 35.0), (72.0, 25.0), (72.5, 44.0), (SEAM, 46.9)],
            [(72.0, 25.0), (79.5, 15.0), (84.3, 34.0), (72.5, 44.0)],
            [(79.5, 15.0), (84.3, 34.0), (91.8, 24.6), (90.9, 20.2)],
            [(79.5, 15.0), (90.9, 20.2), (81.5, 12.8)]]
ANAL_FACES = [[(52.5, -16.5), (66.5, -12.0), (66.5, -23.2), (52.5, -21.6)],
              [(66.5, -12.0), (80.0, 3.5), (80.0, -18.0), (66.5, -23.2)],
              [(80.0, 3.5), (91.7, -4.0), (87.3, -10.8), (80.0, -18.0)],
              [(80.0, 3.5), (82.0, 7.2), (91.5, -1.6), (91.7, -4.0)]]
CAUDAL_FACES = [[(83.0, 10.0), (83.0, 15.8), (97.0, 27.6), (100.8, 10.0)], [(83.0, 10.0), (83.0, 4.2), (97.2, -7.6), (100.8, 10.0)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the tip of the snout."""
    return 0.10 + np.asarray(d) * 0.45 / MOUTH_CORNER


def rounded(ring, d, sweep=0.8):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.6], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def section(ds):
    """Half ring of the closed body. Each point may sit at its own length `d`, which lets a ring sweep, as
    the edge of the gill cover does. Heights are counted from the snout; `to_size` lifts them."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shape = [(0.0, 0.0), *((float(SHAPES(f"x{i}", ds[i + 1])), float(SHAPES(f"y{i}", ds[i + 1]))) for i in range(5)), (0.0, 1.0)]
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, shape)])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.45 * (m - b), z(d)), (0.50 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), (0.55 * w, t - 0.08 * (t - m), z(d)), (0.92 * w, t - 0.42 * (t - m), z(d)), (w, m, z(d)),
                    (0.66 * w, m, z(d)), (0.33 * w, m, z(d)), (0, m, z(d))], d)


# Hind edge of the gill cover: half width, height and length of its ring.
GILL = [(0.0, 31.0, 21.5), (2.1, 28.8, 21.8), (5.1, 20.6, 23.2), (7.10, 8.8, 25.6), (7.25, 1.8, 26.6), (5.7, -5.4, 22.6), (0.0, -11.7, 19.5)]
STEP = np.array([0.0, 0.0, 0.0, 0.0, 0.95, 0.0, 0.0])      # how far it stands out from the shoulder


def rings():
    corner = section(MOUTH_CORNER)
    corner[:WIDEST] = snout(MOUTH_CORNER)[:WIDEST]
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill = np.array([(x, h, z(d)) for x, h, d in GILL])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    fork = section(87.0)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (-0.8, -0.3, 0.2, 0.4, 0.2, -0.3, -0.8)      # the flesh of the tail ends in a round edge on the fin
    return [
        snout(0.0),
        snout(1.1),
        corner,
        section([7.0, 7.0, 7.1, 7.2, 7.0, 6.7, 6.5]),
        section([12.2, 12.1, 12.0, 11.8, 11.5, 11.0, 10.6]),
        section([17.0, 17.1, 17.5, 17.6, 17.2, 16.2, 15.0]),
        gill,
        shoulder,
        section([35.0, 35.2, 36.0, 37.0, 37.0, 34.0, 30.0]),
        section([49.0, 49.0, 49.0, 49.0, 49.0, 48.5, 47.0]),
        section(JOINTS[0]),
        section(72.0),
        section(JOINTS[1]),
        section(JOINTS[2]),
        fork,
    ]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right paired fins: origin, direction of the fin, direction across it, outline and faces in that plane.
def plane(origin, along, across):
    along = unit(along)
    return np.array(origin, float), along, unit(np.cross(np.cross(along, across), along))


PECTORAL = plane((6.6, -1.6, z(28.6)), [0.50, 0.10, 0.86], [-0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.5, 1.4), (2.5, 2.7), (6.5, 4.9), (10.0, 6.6), (12.6, 6.7), (14.7, 5.3), (15.8, 3.0), (15.6, 0.4), (14.0, -1.7), (11.0, -2.8), (6.0, -2.7), (2.0, -2.0), (-1.5, -1.5)]
PECTORAL_FACES = [[(-1.6, -1.9), (-1.6, 1.9), (7.5, 6.2), (7.5, -3.1)], [(7.5, -3.1), (7.5, 6.2), (16.0, 7.2), (16.0, -3.1)]]
PELVIC = plane((2.4, -16.0, z(31.0)), [0.12, -0.36, 0.93], [0.45, 0.82, 0.32])
PELVIC_OUTLINE = [(-1.6, 0.6), (4.0, 2.4), (10.0, 2.4), (15.0, 1.0), (21.0, -2.4), (20.6, -2.9), (13.0, -2.9), (6.0, -2.4), (-1.6, -1.4)]
PELVIC_FACES = [[(-1.7, -1.9), (-1.7, 2.6), (10.0, 3.4), (21.8, -3.3)]]


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture. A whole number of texels, so that all parts
    of the midline and the skin share one grid and a line keeps its edge from one to the next."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 8, z(38)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    # Both dorsal bones turn about the same point on the joint, so they can never part.
    model.bone("dorsal_fin_1", "body", (0, float(top(SEAM)), z(SEAM)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(SEAM)), z(SEAM)))
    model.bone("anal_fin", "rear", (0, float(bot(SEAM)), z(SEAM)))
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
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            if STEP[k] + STEP[k + 1] > 0:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            continue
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
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.95, (0, 2, 3, 4, 6)), (FIRST_TAIL, tail, 0.80, (0, 2, 4, 6)), (FIRST_CAUDAL, caudal, 0.80, (0, 3, 6))):
        chosen = list(chosen)
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, 2.0)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0, back=0.0):
        return rounded([p + np.array((0, -0.04, back)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.15, 0.95), jaw_ring(MOUTH_CORNER, 1.02, 0.3)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.6, z(2)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    jaw.add([front[0], front[0] * flip, front[2] * flip, front[2]], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 2, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body)

    # Fins on the midline.
    def flat_part(bone, name, faces):
        start = corner_of(name, faces)
        for face in faces:
            model.mesh(bone).add([(0, h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)
    flat_part("dorsal_fin_1", "dorsal_1", DORSAL_1)
    flat_part("dorsal_fin_2", "dorsal_2", DORSAL_2)
    flat_part("anal_fin", "anal", ANAL_FACES)
    flat_part("caudal_fin", "caudal", CAUDAL_FACES)

    # Paired fins.
    for name, (origin, along, across), faces in (("pectoral", PECTORAL, PECTORAL_FACES), ("pelvic", PELVIC, PELVIC_FACES)):
        start = corner_of(name, faces)
        for side in ("right", "left"):
            turn = np.array((-1 if side == "left" else 1, 1, 1))
            for face in faces:
                model.mesh(f"{name}_{side}").add([(origin + p * along + q * across) * turn for p, q in face], [start + (p * DENSITY, -q * DENSITY) for p, q in face],
                                                 outward=(turn[0], 0.2, 0), island=name, attrs=face, mirrored=side == "left")

    # From afar the lines are finer than the pixels of the screen and would form swirls, so that skin shows a
    # smaller picture in which they have run together (`shrink` makes it from the large one).
    small = Loft(loft.rings, DENSITY, anchor=WIDEST)
    small.flat = [(flat + corner - LAYOUT["skin"]) / FAR_SHARE for flat in loft.flat]
    model.add_far(small, np.array(LAYOUT["far"]), {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.029)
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

    foot, dome = circle(1.11, -0.15), circle(0.74, 1.05)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.55, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so the silver is painted almost
# white, with a breath of lilac above and of yellow below, never grey.

SILVER = (250, 250, 253)
LILAC = (222, 222, 236)         # the back and the fins above it
CREAM = (250, 246, 200)         # the belly
YELLOW = (250, 234, 118)
SMOKE = (178, 196, 212)         # the soft fins towards their hind edges
SPOT = (14, 13, 22)
WHITE = (255, 255, 255)
BAR = (54, 47, 46)
INK = (56, 60, 82)              # the dark band inside the edge of dorsal, anal and tail fin
PEARL = (240, 246, 252)

# The lines of the flank, which follow the rows of scales, and half their greatest width. The upper ones rise
# towards the rear, the lower ones run level; where they meet they form angles that point at the head.
UPPER = [((21.8, 25.5), (27.5, 35.4), 0.22), ((22.7, 21.6), (31.3, 37.2), 0.30), ((24.2, 18.6), (35.3, 38.4), 0.38), ((26.0, 15.8), (39.4, 39.0), 0.46),
         ((27.8, 13.0), (43.6, 39.2), 0.52), ((29.4, 10.2), (47.8, 39.0), 0.56), ((32.2, 8.6), (52.0, 38.4), 0.58), ((36.4, 9.6), (56.0, 37.0), 0.58),
         ((40.6, 10.9), (59.6, 35.2), 0.56), ((44.8, 12.1), (62.6, 33.2), 0.54), ((49.0, 13.3), (65.2, 31.0), 0.50), ((53.2, 14.2), (67.0, 28.6), 0.46),
         ((57.2, 14.4), (66.8, 25.0), 0.42), ((61.0, 14.0), (65.4, 19.4), 0.36)]
LOWER = [([(61.2, 13.8), (66.0, 11.8)], 0.36),
         ([(53.4, 14.0), (60.0, 11.6), (66.6, 9.8)], 0.44),
         ([(45.0, 12.0), (52.0, 10.1), (58.0, 8.6), (66.0, 7.2), (74.0, 6.9), (79.0, 7.9)], 0.50),
         ([(40.8, 10.8), (48.0, 7.9), (56.0, 5.9), (64.0, 4.8), (72.0, 4.6), (78.0, 5.8)], 0.55),
         ([(34.6, 9.4), (42.0, 6.7), (50.0, 4.1), (60.0, 2.5), (69.0, 2.3), (76.0, 3.4)], 0.58),
         ([(31.4, 6.4), (39.0, 3.6), (50.0, 0.7), (60.0, -0.2), (72.0, 0.4)], 0.58),
         ([(31.6, 3.0), (40.0, 0.1), (50.0, -2.5), (60.0, -3.0), (71.0, -1.8)], 0.55),
         ([(33.0, -0.6), (41.0, -3.5), (51.0, -5.8), (60.0, -5.9), (69.0, -4.6)], 0.50),
         ([(34.6, -4.2), (42.0, -6.9), (52.0, -9.0), (62.0, -8.6)], 0.42),
         ([(36.4, -7.8), (43.0, -10.1), (52.0, -12.0), (59.0, -11.6)], 0.32)]
LINES = [(smooth([low, (0.55 * low[0] + 0.45 * high[0] - 0.9, 0.55 * low[1] + 0.45 * high[1] + 0.8), high]), half) for low, high, half in UPPER] + [(smooth(line), half) for line, half in LOWER]

# The spot that looks like an eye: middle, half length and half height.
EYESPOT = (73.4, 16.6, 5.2, 6.1)
# The bar through the eye, from the nape to the throat, and half its width along the way.
EYE_BAR = [(19.6, 28.4), (17.4, 21.6), (15.2, 14.6), (13.5, 6.0), (15.0, -0.6), (17.4, -8.4)]
EYE_BAR_HALF = [0.95, 1.40, 1.50, 1.20, 1.00, 0.85]
PREOPERCLE = smooth([(20.6, 8.2), (21.2, 3.6), (20.8, -1.2), (18.8, -5.4)])
SOFT = 0.17     # half a texel: how far an edge is blended to either side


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
    return mix(colour, tone, strength * step(half + SOFT, half - SOFT, distance))


def stroke(colour, tone, d, h, line, half, strength=1.0):
    """A line whose edges are blended over half a texel to either side."""
    distance, _ = polyline_distance(d, h, line)
    return mix(colour, tone, strength * step(half + SOFT, half - SOFT, distance))


def ground(d, h):
    """The silver of the body: lilac on the back, yellow from the throat along the belly."""
    colour = ramp(h + 0.10 * (50 - d), [-22, -13, -6, 6, 26, 44], [YELLOW, CREAM, (248, 247, 226), SILVER, (236, 236, 246), LILAC])
    throat = np.exp(-((d - 24) / 9.0) ** 2) * step(-6, -14, h)
    colour = mix(colour, YELLOW, 0.60 * throat)
    colour = mix(colour, SMOKE, 0.75 * step(66, 88, d + 0.3 * np.abs(h - 10)) * step(2, 10, np.abs(h - 10)))
    colour = mix(colour, (222, 226, 232), 0.60 * step(80, 86, d) * step(8, 5, np.abs(h - 10)))
    return colour * (0.985 + 0.03 * noise(d * 0.6, h * 0.6, 4))[..., None]


def pattern(d, h, lines=True):
    """The colours of the trunk, with or without its lines."""
    colour = ground(d, h)
    if lines:
        # Rows of scales, faint, and seen best on the breast where no line covers them.
        scales = np.cos(2 * np.pi * (d * 0.36 + h * 0.30)) * np.cos(2 * np.pi * (d * 0.36 - h * 0.30))
        colour = colour * (1 - 0.020 * step(-0.1, -0.9, scales) * step(24, 28, d) * step(74, 64, d))[..., None]
        # A line breaks up into a dot on every scale towards the shoulder.
        for line, half in LINES:
            distance, along = polyline_distance(d, h, line)
            length = np.hypot(*np.diff(line, axis=0).T).sum()
            beads = 0.5 + 0.5 * np.cos(2 * np.pi * along * np.round(length / 2.3))
            loose = step(50, 38, d) * step(28, 20, h) * step(-6, 2, h)
            wide = half * (0.74 + 0.20 * (beads - 0.5)) * (1 + loose * (1.35 * beads - 0.70))
            fade = step(-0.02, 0.01, along) * step(1.02, 0.84, along)
            tone = ramp(h, [-10, 2, 12, 24, 38], [(74, 112, 158), (44, 74, 130), (40, 48, 92), (56, 54, 84), (92, 88, 114)])
            weight = np.interp(half, [0.2, 0.46], [0.60, 0.95]) * fade
            colour = mix(colour, (170, 176, 204), 0.40 * weight * step(0.18, 0.34, wide) * step(wide + 0.60, wide, distance))
            colour = mix(colour, tone, weight * step(wide + SOFT, wide - SOFT, distance))
    return eyespot(colour, d, h)


def eyespot(colour, d, h):
    middle, height, long, high = EYESPOT
    a, b = d - middle, h - height
    away = np.hypot(a / long, b / high) + 0.018 * np.sin(5 * np.arctan2(b, a) + 0.8)
    colour = mix(colour, WHITE, step(1.42, 1.30, away))
    return mix(colour, SPOT, step(1.02, 0.97, away))


def paint_skin(attrs, lines=True):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = pattern(d, h, lines)
    # Form, painted softly and the same on both sides, because the game lights each facet flat. It fades out
    # behind the shoulder, where the flesh passes into the fins.
    front = step(66, 34, d)
    form = np.interp(t, [0.0, 0.15, 0.40, 0.70, 0.90, 1.0], [0.96, 1.0, 1.0, 0.99, 0.95, 0.92])
    colour = colour * (1 - (1 - form) * front)[..., None]
    # shadow behind the gill cover and at the root of the pectoral fin
    shadow = step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring >= GILL_RING + 1) * step(2.4, 3.4, k) * step(5.9, 5.0, k)
    colour = mix(colour, (176, 176, 178), 0.60 * shadow)
    colour = mix(colour, (246, 226, 110), 0.55 * step(3.4, 1.2, np.hypot((d - 29.0) * 0.8, h + 2.0)) * (ring >= GILL_RING + 1))
    return np.where((d < 28.5)[..., None], paint_head(colour, x, h, d, ring), colour)


def paint_head(colour, x, h, d, ring):
    on_head = ring < GILL_RING + 0.5
    # the snout is yellow above and paler below, the cheek bright silver
    colour = mix(colour, (236, 236, 236), 0.55 * on_head * step(3, 8, d) * step(-4, 2, h) * step(22, 14, h))
    colour = mix(colour, (240, 220, 92), 0.85 * step(9.5, 3.5, d + 0.10 * h))
    colour = mix(colour, (238, 226, 176), 0.55 * step(9.0, 3.0, d) * step(0.6, -1.4, h))
    colour = mix(colour, WHITE, 0.70 * on_head * np.exp(-((d - 23.0) / 1.9) ** 2 - ((h - 4.0) / 5.0) ** 2))         # bulge of the cover
    colour = stroke(colour, (180, 178, 178), d, h, PREOPERCLE, 0.30, 0.60)
    colour = mix(colour, (196, 192, 176), 0.70 * on_head * step(GILL_RING - 0.13, GILL_RING - 0.02, ring) * step(24, 18, h))
    colour = np.where((np.hypot(d - 7.8, h - 5.2) < 0.34)[..., None], (150, 128, 70), colour)      # nostril

    # the bar through the eye between its yellow edges, browner below the eye
    distance, along = polyline_distance(d, h, EYE_BAR)
    half = np.interp(along * (len(EYE_BAR) - 1), range(len(EYE_BAR)), EYE_BAR_HALF)
    ends = step(1.0, 0.95, along)
    colour = mix(colour, (250, 226, 92), 0.90 * ends * step(half + 0.75, half + 0.40, distance))
    tone = mix(np.broadcast_to(np.array(BAR, float), (*np.shape(d), 3)), (112, 98, 80), step(3, -3, h))
    colour = mix(colour, tone, ends * step(half + SOFT, half - SOFT, distance))

    # pale lips around a small dark cleft
    cleft = mouth(d)
    lip = step(2.6, 1.2, d) * step(3.0, 1.8, h)
    colour = mix(colour, (252, 234, 150), 0.65 * lip)
    return mix(colour, (120, 88, 52), 0.80 * (d < MOUTH_CORNER) * (h < cleft + 0.32) * (h > cleft - 0.30))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = mix(np.broadcast_to(np.array((238, 226, 168), float), (*np.shape(d), 3)), (226, 212, 148), step(1.0, 3.0, k))
    return mix(colour, (252, 234, 150), 0.8 * step(2.2, 1.2, d) * step(1.8, 1.0, k))


def paint_eye(attrs):
    """A black pupil in a pale golden iris, which the bar darkens above and below."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(232, 214, 134), (252, 240, 180)])
    lean = np.where(b > 0, 0.20 * b, -0.18 * b)     # the bar bends in the eye
    colour = mix(colour, (96, 82, 58), 0.80 * step(1.45, 1.10, np.abs(a - lean)) * (np.abs(b) > 1.0))
    colour = np.where(((radius > 0.55) & (radius <= 0.63))[..., None], (255, 246, 196), colour)
    colour = np.where((radius <= 0.55)[..., None], SPOT, colour)
    colour = np.where((radius > 1.0)[..., None], colour * 0.93, colour)
    return np.where((np.maximum(np.abs(a + 0.70), np.abs(b - 0.75)) < 0.36)[..., None], (226, 234, 248), colour)


def rays(d, h, around, width):
    """-1..1 across each of the rays that fan out from a point."""
    return np.cos(2 * np.pi * np.arctan2(h - around[1], d - around[0]) / width)


def margin(colour, edge, wide, where):
    """The hind edge of a fin: a dark band, a pearly line behind it and a smoky seam."""
    colour = mix(colour, (172, 186, 200), where * step(wide + SOFT, wide - SOFT, edge))
    colour = mix(colour, PEARL, where * step(0.36 + SOFT, 0.36 - SOFT, np.abs(edge - wide)))
    return mix(colour, INK, where * step(0.52 + SOFT, 0.52 - SOFT, np.abs(edge - wide - 0.88)))


def paint_dorsal(d, h):
    """The silver of the back runs on; the spines have yellow tips, the soft part a dark band along its edge."""
    edge, _ = polyline_distance(d, h, DORSAL_EDGE)
    soft = step(56, 66, d)
    colour = pattern(d, h)
    colour = colour * (1 - 0.035 * soft * step(8, 5, edge) * (1 - rays(d, h, (52, 0), 0.050)))[..., None]
    colour = mix(colour, (246, 236, 150), 0.80 * (1 - soft) * step(2.4, 0.4, edge))
    colour = margin(colour, edge, np.interp(h, [14, 20, 28], [0.45, 0.9, 1.35]), step(60, 68, d) * step(17, 20, h))
    return colour, inside(d, h, DORSAL)


def paint_anal(d, h):
    """As the dorsal fin, but yellow in front, where its spines are."""
    edge, _ = polyline_distance(d, h, ANAL_EDGE)
    soft = step(60, 70, d)
    colour = pattern(d, h)
    colour = colour * (1 - 0.035 * soft * step(8, 5, edge) * (1 - rays(d, h, (56, 18), 0.050)))[..., None]
    colour = mix(colour, (250, 238, 140), 0.45 * step(82, 62, d) * step(-10, -17, h))
    colour = margin(colour, edge, np.interp(h, [-20, -8, 0, 4], [0.9, 1.35, 0.8, 0.45]), step(68, 76, d) * step(2, -1, h))
    return colour, inside(d, h, ANAL)


def paint_caudal(d, h):
    """Pale with fine rays, then a dark band, a pearly line and a smoky, clear edge."""
    edge, _ = polyline_distance(d, h, CAUDAL_EDGE)
    colour = mix(ground(d, h), ramp(d, [87, 95], [(226, 232, 238), (198, 210, 223)]), step(83, 89, d))
    colour = colour * (1 - 0.045 * step(85, 89, d) * (1 - rays(d, h, (76, AXIS), 0.082)))[..., None]
    wide = np.interp(np.abs(h - AXIS), [0, 9, 15.5], [3.3, 3.0, 2.2])
    return margin(colour, edge, wide, 1.0), inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life: a whole, pale fan with fine rays, yellowish at its root."""
    ray = np.cos(2 * np.pi * np.arctan2(q + 0.2, p + 4.5) / 0.088)
    colour = ramp(p, [-1, 4, 15], [(246, 226, 120), (238, 238, 222), (226, 232, 242)])
    colour = mix(colour, (196, 202, 214), 0.45 * step(-0.2, 0.9, ray) * step(1, 5, p))
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Bright yellow and pointed, the spine in front paler."""
    colour = ramp(p, [0, 8, 20], [(255, 222, 24), (255, 226, 30), (255, 236, 96)])
    colour = colour * (1 - 0.03 * (1 - rays(p, q, (-9.0, 0.6), 0.11)))[..., None]
    colour = mix(colour, (255, 246, 176), 0.7 * step(-1.7, -2.3, q + 0.02 * p))
    return colour, inside(p, q, np.concatenate([PELVIC_OUTLINE[:1], smooth(PELVIC_OUTLINE[1:5]), PELVIC_OUTLINE[5:]]))


def shrink(lined, plain, mask):
    """The skin for afar. What the lines add to the plain silver is spread evenly over their surroundings,
    which keeps the mean tone, while eyespot, eye bar and shading stay sharp. Then every texel is the mean of those it
    stands for. Returns colours and mask of a picture that starts at the corner of the skin."""
    x, y = LAYOUT["skin"]
    wide, high = FAR_WIDE, FAR_HIGH
    cut = lambda a: a[y:y + high * FAR_SHARE, x:x + wide * FAR_SHARE]
    lined, plain, mask = cut(lined), cut(plain), cut(mask).astype(float)[..., None]
    reach = np.arange(-18, 19)
    bell = np.exp(-0.5 * (reach / 6.0) ** 2)

    def spread(a):
        for axis in (0, 1):
            padded = np.pad(a, [(18, 18) if i == axis else (0, 0) for i in range(3)])
            a = sum(w * np.take(padded, np.arange(a.shape[axis]) + 18 + r, axis=axis) for w, r in zip(bell / bell.sum(), reach))
        return a
    blended = plain + spread((lined - plain) * mask) / np.maximum(spread(mask), 1e-6)
    block = lambda a: a.reshape(high, FAR_SHARE, wide, FAR_SHARE, -1).sum(axis=(1, 3))
    weight = block(mask)
    return block(blended * mask) / np.maximum(weight, 1e-9), weight[..., 0] > 0


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs[mask]), True
    for name, plain in (("mouth", (206, 142, 124)), ("gills", (150, 150, 152))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    plain = np.zeros_like(colour)
    plain[mask] = paint_skin(attrs[mask], lines=False)
    small, small_mask = shrink(colour, plain, mask)
    x, y = LAYOUT["far"]
    colour[y:y + FAR_HIGH, x:x + FAR_WIDE][small_mask] = small[small_mask]
    alpha[y:y + FAR_HIGH, x:x + FAR_WIDE] |= small_mask
    # The coarse faces seen from afar reach past the outline of the skin, so its colour runs on for a few texels.
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    for name, painter in (("dorsal_1", paint_dorsal), ("dorsal_2", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(*attrs[mask].T[:2])
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering, almost without moving: the pectoral fins row, the hind edges of dorsal and anal fin ripple.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.8, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 20 * animkit.sine(phase, 5, l)), s * 10 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * (-2 + 2 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 150), 0))
    idle.rotate("anal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 200), 0))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Gliding: two beats a second. The disc stays stiff, the stalk and the fin of the tail do the work and
    # the hind edges of the great fins help; the pectoral fins row all the time.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 1.8, 40), ("tail", 8.0, 95), ("caudal_fin", 13.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 18 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, 0, sign * 2))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2.6 * animkit.sine(phase, 2, 75), 0))
    swim.rotate("anal_fin", lambda phase: (0, 2.6 * animkit.sine(phase, 2, 75), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from the rear body on. The scaled fins cannot fold, they only settle.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 45), ("tail", 15.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 3, sign * 3))
    dart.hold("dorsal_fin_1", "position", (0, -0.016, 0)).hold("dorsal_fin_2", "position", (0, -0.016, 0)).hold("anal_fin", "position", (0, 0.012, 0))
    for fin in ("dorsal_fin_2", "anal_fin"):
        dart.rotate(fin, lambda phase: (0, 4.0 * animkit.sine(phase, 1, 75), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered so
    # that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_LIFT + 0.08 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


FLOP_LIFT = 8.0 * UNIT      # the root turns about the ground, so half the width of the fish lifts its flank onto it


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
    skin = paintkit.coverage([face for face in model.faces() if face.island == "skin"], WIDTH, HEIGHT) > 0
    assert not skin[:, LAYOUT["skin"][0] + FAR_WIDE * FAR_SHARE:].any() and not skin[LAYOUT["skin"][1] + FAR_HIGH * FAR_SHARE:].any(), "the skin is larger than its small picture"
    x, y = LAYOUT["far"]
    count[y - 2:y + FAR_HIGH + 2, x - 2:x + FAR_WIDE + 2] += 1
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
