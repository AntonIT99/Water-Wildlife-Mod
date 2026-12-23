"""Bluecheek butterflyfish (Chaetodon semilarvatus): model, texture and animations.

    python tools/species/bluecheek_butterflyfish.py            writes the three asset files
    python tools/species/bluecheek_butterflyfish.py --layout   writes a texture that shows the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the snout to the
end of the tail. Everything below is in percent of that length: `d` behind the tip of the snout, `h`
above it. Outlines, lines and the cheek patch were measured on photographs of two living fish exactly
from the side, turned until the edge of the tail stood upright. Both are 68 % of their length deep with
the fins; the tail stalk lies 10 % higher than the mouth.

The markings run on over body and fins, so one function of (d, h) paints them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "bluecheek_butterflyfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.2       # texels per percent of the length: a line on the flank is 2 to 5 texels wide
EYE_DENSITY = 4.4
UNIT = 0.0256       # units of the game per percent
SNOUT = 26.4        # height of the snout above the ground: the anal fin just clears it


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width. Up to the shoulder it is the outline of the fish. Further
# back it thins out into the scaled fins, whose sheets carry its outline on.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -1.7, 1.00),
    (1.1, 2.5, -2.3, 1.65),
    (3.2, 3.6, -3.1, 2.30),
    (6.8, 6.3, -4.8, 3.20),
    (9.0, 10.8, -6.1, 3.85),
    (11.5, 15.6, -7.7, 4.60),
    (14.0, 21.5, -9.4, 5.25),
    (16.0, 25.5, -10.8, 5.75),
    (18.5, 30.5, -12.5, 6.30),
    (20.5, 32.9, -13.7, 6.65),
    (23.0, 35.2, -15.0, 7.05),
    (26.0, 37.2, -16.4, 7.45),
    (31.0, 40.0, -18.1, 7.85),
    (36.0, 42.0, -19.4, 8.00),
    (43.0, 43.8, -20.5, 7.85),
    (53.0, 44.2, -21.5, 7.10),
    (62.5, 40.8, -21.0, 5.80),
    (71.0, 31.4, -14.2, 4.10),
    (80.0, 17.0, 1.6, 2.15),
    (82.5, 14.5, 4.5, 1.75),
    (84.5, 14.6, 4.4, 1.40),
    (87.0, 14.0, 5.0, 0.00),
])
MOUTH_CORNER = 3.2
JOINTS = (62.5, 80.0, 84.5)       # body | rear | tail | caudal fin; the first lies between two texels
AXIS = 9.5                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. The head is a blunt wedge, the trunk a lens; behind it
# back and belly run out hollow, so that they pass into the sheets of the fins without a step in the light.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (3.2, 0.60, 0.08, 0.94, 0.28, 1.00, 0.56, 0.86, 0.80, 0.48, 0.96),
    (11.5, 0.46, 0.05, 0.84, 0.22, 1.00, 0.55, 0.90, 0.79, 0.50, 0.95),
    (18.5, 0.33, 0.045, 0.75, 0.19, 1.00, 0.55, 0.92, 0.78, 0.52, 0.945),
    (33.0, 0.25, 0.042, 0.69, 0.18, 1.00, 0.50, 0.92, 0.755, 0.52, 0.94),
    (43.0, 0.17, 0.045, 0.62, 0.19, 1.00, 0.49, 0.89, 0.745, 0.45, 0.93),
    (53.0, 0.13, 0.050, 0.55, 0.20, 1.00, 0.48, 0.81, 0.75, 0.32, 0.93),
    (62.5, 0.12, 0.060, 0.52, 0.21, 1.00, 0.48, 0.72, 0.76, 0.20, 0.93),
    (71.0, 0.14, 0.070, 0.56, 0.23, 1.00, 0.50, 0.70, 0.76, 0.20, 0.92),
    (80.0, 0.42, 0.070, 0.86, 0.250, 1.00, 0.50, 0.88, 0.75, 0.44, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 7, 12, 14, 15
EYE = dict(d=13.2, h=4.6, radius=3.15)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.17 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (283, 2), "caudal": (386, 2), "dorsal_1": (283, 212), "anal": (388, 116), "pectoral": (283, 114), "pelvic": (420, 214), "far": (304, 151),
          "eye": (446, 2), "jaw": (446, 40), "mouth": (446, 80), "gills": (456, 80)}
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
DORSAL_EDGE = smooth([(20.0, 32.5), (22, 34.5), (26, 37.4), (30, 39.9), (34, 41.8), (38, 43.1), (42, 44.2), (48, 45.2), (56, 45.8), (62, 46.0), (68, 45.8), (72, 45.1), (76, 44.1),
                      (80, 42.6), (84, 40.4), (87, 38.0), (89.6, 34.9), (91.4, 31.6), (92.3, 28.2), (92.0, 24.8), (90.6, 21.8), (88.2, 19.0), (85.3, 16.5), (81.5, 13.8)], rounds=1)
DORSAL = np.concatenate([DORSAL_EDGE, [(78.0, 14.0), (62.0, 30.0), (40.0, 34.0), (20.0, 26.0)]])
ANAL_EDGE = smooth([(55.0, -21.4), (58.0, -21.8), (62, -22.1), (66, -21.8), (72, -20.9), (76, -20.0), (80, -18.7), (84, -16.8), (87, -14.8), (89.6, -12.2), (91.5, -9.0), (92.0, -5.9),
                    (91.3, -3.0), (89.6, -0.2), (87.4, 2.1), (84.8, 4.0), (81.5, 5.4)], rounds=1)
ANAL = np.concatenate([ANAL_EDGE, [(78.0, 5.0), (66.0, -8.0), (55.0, -15.0)]])
CAUDAL_EDGE = smooth([(97.6, 26.0), (98.3, 23.5), (99.2, 18.5), (99.8, 13.5), (100.0, 9.5), (99.8, 5.0), (99.0, 0.0), (97.8, -4.0), (97.0, -5.4)], rounds=1)
CAUDAL = np.concatenate([[(82.0, 14.0), (87.0, 16.6), (91.2, 20.0), (95.4, 24.3), (97.0, 26.1)], CAUDAL_EDGE, [(96.4, -5.3), (93.4, -2.2), (89.4, 1.4), (86.4, 3.6), (82.0, 5.0)]])

# Faces of these fins, each a little larger than what the outline leaves of it. Both parts of the dorsal
# fin meet on the upright line through the joint, about which they turn. The front one runs on for two more
# texels, which both show alike, so that no slit opens between them.
SEAM = JOINTS[0]
SHARED = SEAM + 0.625
DORSAL_1 = [[(24.0, 34.2), (34.0, 39.4), (34.0, 42.8), (24.0, 36.8)],
            [(34.0, 39.4), (47.0, 42.2), (47.0, 46.2), (34.0, 42.8)],
            [(47.0, 42.2), (SHARED, 38.5), (SHARED, 46.8), (47.0, 46.2)]]
DORSAL_2 = [[(SEAM, 39.0), (71.0, 28.5), (71.5, 46.7), (SEAM, 46.8)],
            [(71.0, 28.5), (79.5, 15.0), (84.5, 41.6), (71.5, 46.7)],
            [(79.5, 15.0), (84.5, 41.6), (91.7, 33.8), (93.1, 27.2)],
            [(79.5, 15.0), (93.1, 27.2), (91.0, 20.6), (82.2, 13.0)]]
ANAL_FACES = [[(55.5, -18.5), (67.0, -14.0), (67.0, -22.7), (55.5, -22.3)],
              [(67.0, -14.0), (80.0, 4.0), (80.0, -19.8), (67.0, -22.7)],
              [(80.0, 4.0), (92.7, -7.3), (88.8, -14.6), (80.0, -19.8)],
              [(80.0, 4.0), (82.2, 6.0), (91.8, -0.9), (92.7, -7.3)]]
CAUDAL_FACES = [[(83.0, 9.5), (83.0, 15.3), (97.9, 27.8), (100.4, 9.5)], [(83.0, 9.5), (83.0, 3.6), (97.6, -7.1), (100.4, 9.5)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the tip of the snout."""
    return -0.45 - np.asarray(d) * 0.75 / MOUTH_CORNER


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


# Hind edge of the gill cover, which is also that of the blue patch: half width, height and length of its ring.
GILL = [(0.0, 34.9, 22.6), (2.2, 32.7, 23.0), (5.4, 24.0, 24.6), (7.45, 9.6, 25.0), (7.55, 1.2, 27.0), (5.9, -5.8, 21.4), (0.0, -11.1, 16.4)]
STEP = np.array([0.0, 0.0, 0.0, 0.0, 0.95, 0.65, 0.0])      # how far it stands out from the shoulder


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
        section([6.8, 6.8, 6.9, 7.0, 6.8, 6.5, 6.3]),
        section([10.4, 10.3, 10.2, 10.0, 9.8, 9.4, 9.0]),
        section([14.0, 14.0, 13.9, 13.6, 13.2, 12.4, 11.6]),
        section([17.6, 17.7, 18.0, 17.8, 17.2, 15.6, 13.8]),
        gill,
        shoulder,
        section([32.0, 32.2, 33.0, 34.0, 34.0, 30.5, 26.5]),
        section([43.0, 43.0, 43.0, 43.0, 43.0, 42.0, 40.0]),
        section(53.0),
        section(JOINTS[0]),
        section(71.0),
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


PECTORAL = plane((6.9, -0.4, z(28.4)), [0.50, 0.12, 0.86], [-0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.5, 1.4), (2.5, 2.7), (6.5, 4.9), (10.0, 6.6), (12.6, 6.7), (14.7, 5.3), (15.8, 3.0), (15.6, 0.4), (14.0, -1.7), (11.0, -2.8), (6.0, -2.7), (2.0, -2.0), (-1.5, -1.5)]
PECTORAL_FACES = [[(-1.6, -1.9), (-1.6, 1.9), (7.5, 6.2), (7.5, -3.1)], [(7.5, -3.1), (7.5, 6.2), (16.0, 7.2), (16.0, -3.1)]]
PELVIC = plane((2.3, -15.9, z(29.5)), [0.10, -0.26, 0.96], [0.45, 0.85, 0.27])
PELVIC_OUTLINE = [(-1.6, 1.9), (3.0, 2.0), (8.0, 1.5), (14.0, 0.4), (19.6, -1.6), (19.4, -2.0), (13.0, -2.5), (6.0, -2.4), (-1.6, -1.6)]
PELVIC_FACES = [[(-1.7, -2.0), (-1.7, 2.3), (8.5, 2.1), (8.5, -2.9)], [(8.5, -2.9), (8.5, 2.1), (20.0, -1.2), (19.8, -2.6)]]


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
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.95, (0, 1, 2, 3, 4, 5, 6)), (FIRST_TAIL, tail, 0.80, (0, 1, 2, 3, 4, 5, 6)), (FIRST_CAUDAL, caudal, 0.80, (0, 1, 3, 5, 6))):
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.031)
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
# Texture. The game halves the light on a flank that faces east or west, so the yellow is as bright as it
# can be, and its shades are golden and orange, never grey.

YELLOW = (255, 217, 8)
GOLD = (255, 197, 6)
ORANGE = (255, 174, 12)
LINE = (222, 122, 14)            # the lines at mid-flank, and where they run out above and below
LINE_END = (234, 142, 16)
PATCH_BLUE = (92, 95, 135)
RIM = (246, 238, 96)            # the pale edge of dorsal and anal fin
INK = (58, 48, 34)
PEARL = (232, 242, 250)

# The lines on the flank, from the front to the rear, as (d, h) from top to bottom, and half their greatest width.
LINES = [(smooth(line), half) for line, half in [
    ([(28.9, 34.5), (28.8, 29), (29.3, 22), (30.0, 17.5)], 0.20),
    ([(31.6, 36.5), (31.2, 31), (31.8, 24), (32.3, 18), (32.0, 11), (30.8, 5)], 0.26),
    ([(35.1, 37.8), (34.4, 32), (34.8, 24), (35.2, 17), (34.7, 11), (33.7, 5), (32.4, -1)], 0.32),
    ([(38.6, 38.8), (37.9, 33), (38.3, 25), (38.5, 18), (37.9, 10), (36.4, 3), (34.8, -5), (34.4, -9)], 0.42),
    ([(42.4, 39.8), (41.3, 34), (41.8, 26), (42.1, 19), (41.6, 11), (40.2, 3), (38.4, -5), (36.9, -11)], 0.48),
    ([(44.3, 39.8), (44.8, 34), (45.3, 27), (45.9, 20), (45.6, 12), (44.4, 4), (42.9, -4), (41.0, -11), (40.2, -15)], 0.54),
    ([(47.8, 38.8), (48.5, 33), (49.2, 27), (49.6, 20), (49.4, 11), (48.4, 2), (46.8, -6), (44.6, -13), (42.5, -17)], 0.58),
    ([(51.0, 37.8), (51.9, 32), (52.9, 26), (53.3, 18), (53.2, 10), (52.5, 2), (50.9, -7), (48.2, -14), (45.5, -18)], 0.60),
    ([(53.7, 36.5), (55.3, 31), (56.6, 25), (57.1, 18), (57.0, 10), (56.2, 1), (54.4, -8), (51.4, -15), (48.4, -19)], 0.60),
    ([(56.7, 34.6), (58.9, 30), (60.3, 24), (60.6, 17), (60.1, 9), (59.8, 1), (58.0, -8), (54.7, -15), (51.2, -19)], 0.56),
    ([(60.4, 29.2), (62.6, 25), (63.8, 19), (63.5, 12), (63.3, 4), (62.6, -4), (60.3, -11), (56.5, -17)], 0.50),
    ([(64.6, 27.5), (66.1, 23), (67.3, 18.5), (66.9, 12), (66.4, 5), (66.2, -2), (64.6, -9), (61.8, -14)], 0.44),
    ([(68.8, 20.5), (69.5, 15), (69.1, 8), (69.4, 1), (68.6, -6)], 0.34),
]]

# The blue patch behind and below the eye. Its hind edge is that of the gill cover.
PATCH_OUTLINE = smooth([(11.0, 6.2), (13.0, 8.4), (15.2, 10.0), (17.0, 11.3), (20.0, 11.8), (23.2, 12.0), (24.9, 10.6), (25.2, 7.0), (25.7, 3.8), (27.0, 1.4), (25.6, -1.0), (21.5, -5.7),
                        (18.6, -9.2), (16.4, -10.2), (14.4, -9.4), (12.6, -5.6), (11.6, -2.0), (10.8, 2.0)], closed=True, rounds=1)
PREOPERCLE = smooth([(18.0, 4.5), (18.9, 1.5), (19.0, -2.0), (19.6, -4.4), (21.0, -6.2)])
PALE_SEAM = smooth([(10.2, 1.4), (10.9, -2.2), (12.0, -6.0), (14.0, -9.6), (15.0, -10.6)])
LATERAL = smooth([(29.0, 18.5), (33.0, 21.2), (38.5, 24.4), (44.5, 27.0), (52.0, 29.6), (58.0, 30.4), (62.0, 28.0), (68.0, 21.0), (76.0, 13.0)])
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


def ground(d, h):
    """The yellow of body and fins, which deepens to orange towards the hind edges of dorsal and anal fin."""
    upper = np.clip(0.6 * (d - 62) / 20 + 0.6 * (h - 27) / 16, 0, 1) * step(44, 64, d)
    lower = np.clip(0.6 * (d - 62) / 18 + 0.6 * (-h - 4) / 12, 0, 1) * step(40, 60, d)
    colour = np.broadcast_to(np.array(YELLOW, float), (*np.shape(d), 3))
    colour = mix(colour, GOLD, 0.55 * step(2, -16, h) + 0.45 * step(30, 14, d))
    colour = mix(colour, ORANGE, 0.85 * np.maximum(upper, lower))
    return colour * (0.985 + 0.03 * noise(d * 0.6, h * 0.6, 4))[..., None]


def pattern(d, h, lines=True):
    """The colours of the trunk, with or without its lines."""
    colour = ground(d, h)
    if not lines:
        return colour
    colour = mix(colour, (255, 236, 110), 0.40 * step(0.36, 0.10, polyline_distance(d, h, LATERAL)[0]))
    # A line is firm in the middle of the flank, thin above, broad and orange below, and fades at both ends.
    wave = 0.13 * np.sin(h * 0.62 + d * 0.5)
    for line, half in LINES:
        distance, along = polyline_distance(d + wave, h, line)
        wide = half * np.interp(h, [-20, -10, 0, 12, 26, 38], [1.45, 1.45, 1.15, 1.0, 0.85, 0.55])
        fade = step(0.0, 0.10, along) * step(1.0, 0.90, along)
        tone = ramp(h, [-18, -6, 6, 24, 36], [LINE_END, (226, 126, 14), LINE, LINE, LINE_END])
        weight = np.interp(half, [0.2, 0.42], [0.62, 0.95])
        # a warm fringe softens the line: from afar, where a screen pixel skips texels, it breaks up less
        colour = mix(colour, (250, 176, 16), 0.60 * weight * fade * step(wide + 0.85, wide, distance))
        colour = mix(colour, tone, weight * fade * step(wide + SOFT, wide - SOFT, distance))
    return colour


def paint_skin(attrs, lines=True):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = pattern(d, h, lines)
    # Form, painted softly and the same on both sides, because the game lights each facet flat. It fades out
    # behind the shoulder, where the flesh passes into the fins.
    front = step(66, 34, d)
    form = np.interp(t, [0.0, 0.15, 0.40, 0.70, 0.90, 1.0], [0.97, 1.0, 1.0, 0.98, 0.93, 0.90])
    colour = colour * (1 - (1 - form) * front)[..., None]
    # shadow behind the gill cover and at the root of the pectoral fin
    shadow = step(GILL_RING + 1.26, GILL_RING + 1.0, ring) * (ring >= GILL_RING + 1) * step(2.4, 3.4, k) * step(5.9, 5.0, k)
    colour = mix(colour, (214, 140, 10), 0.55 * shadow)
    return np.where((d < 28.5)[..., None], paint_head(colour, x, h, d, ring), colour)


def paint_head(colour, x, h, d, ring):
    # a warmer snout and forehead, and soft folds: over the jaw, before the eye
    colour = mix(colour, (255, 188, 14), 0.55 * step(9.5, 3.0, d))
    for line, half in (([(4.6, 2.6), (5.2, 0.4), (4.6, -1.6), (5.6, -3.4)], 0.45), ([(7.4, 2.4), (8.6, -1.4), (10.6, -5.6)], 0.40)):
        colour = stroke(colour, (232, 150, 12), d, h, smooth(line), half, 0.28)
    colour = np.where((np.hypot(d - 7.6, h - 4.1) < 0.30)[..., None], (150, 92, 18), colour)      # nostril
    colour = stroke(colour, (255, 240, 128), d, h, PALE_SEAM, 0.42, 0.85)

    # the patch: small scales in rows, darker towards its edges
    patch = inside(d, h, PATCH_OUTLINE) & (ring < GILL_RING + 0.5)
    edge, _ = polyline_distance(d, h, np.concatenate([PATCH_OUTLINE, PATCH_OUTLINE[:1]]))
    column, row = d * 0.86 + h * 0.25, h * 0.95 - d * 0.22
    scale = paintkit.cell_random(np.floor(column + 0.5 * (np.floor(row) % 2)), np.floor(row), 7)
    blue = np.array(PATCH_BLUE, float) * (0.93 + 0.14 * scale)[..., None]
    blue = blue + (12 * np.exp(-((d - 21.5) / 3.0) ** 2 - ((h - 3.0) / 6.0) ** 2))[..., None]         # bulge of the cover
    blue = mix(blue, (66, 66, 100), 0.55 * step(1.5, 0.3, edge))
    blue = stroke(blue, (58, 58, 90), d, h, PREOPERCLE, 0.24, 0.65)
    colour = np.where(patch[..., None], blue, colour)
    colour = mix(colour, (170, 140, 66), 0.45 * ~patch * step(0.34, 0.10, edge) * (d > 14))

    # pale lips around a small dark cleft
    cleft = mouth(d)
    lip = step(3.0, 1.4, d - 0.25 * h) * step(3.2, 2.0, h)
    colour = mix(colour, (255, 228, 146), 0.75 * lip)
    return mix(colour, (140, 84, 44), 0.80 * (d < MOUTH_CORNER) * (h < cleft + 0.32) * (h > cleft - 0.30))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = mix(np.broadcast_to(np.array((250, 184, 16), float), (*np.shape(d), 3)), (238, 172, 14), step(1.0, 3.0, k))
    return mix(colour, (255, 222, 146), 0.8 * step(2.2, 1.2, d) * step(1.8, 1.0, k))


def paint_eye(attrs):
    """A large black pupil in a thin wine-red iris; the rim is dark towards the patch and yellow in front."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(112, 58, 50), (62, 36, 42)])
    colour = np.where(((radius > 0.66) & (radius < 0.75))[..., None], (134, 80, 62), colour)
    colour = np.where((radius <= 0.66)[..., None], (12, 11, 22), colour)
    colour = np.where((radius > 0.93)[..., None], (40, 34, 46), colour)
    rim = np.where((a + 0.35 * b < -0.2 * EYE["radius"])[..., None], (226, 176, 24), (66, 66, 98))
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.80), np.abs(b - 0.80)) < 0.36)[..., None], (222, 230, 246), colour)


def rays(d, h, around, width):
    """-1..1 across each of the rays that fan out from a point."""
    return np.cos(2 * np.pi * np.arctan2(h - around[1], d - around[0]) / width)


def paint_dorsal(d, h):
    """The yellow of the back runs on; behind the spines a black line follows the edge inside a pale rim."""
    edge, _ = polyline_distance(d, h, DORSAL_EDGE)
    soft = step(50, 70, d)
    colour = ground(d, h)
    colour = colour * (1 - 0.012 * soft * (1 - rays(d, h, (58, 8), 0.055)))[..., None]
    colour = mix(colour, (236, 164, 14), 0.40 * (1 - soft) * step(0.55, 0.25, edge))        # the spiny part has only a darker seam
    hind = step(63, 70, d)
    rim = np.interp(h, [14, 20, 28], [0.75, 1.25, 1.45])
    colour = mix(colour, RIM, 0.75 * hind * step(rim + 2.3, rim + 0.9, edge))
    colour = mix(colour, (244, 226, 70), hind * step(rim + SOFT, rim - SOFT, edge))
    colour = mix(colour, INK, step(66, 72, d) * step(0.34 + SOFT, 0.34 - SOFT, np.abs(edge - rim - 0.33)))
    return colour, inside(d, h, DORSAL)


def paint_anal(d, h):
    """As the dorsal fin, but between the orange and the rim runs a white line with a dark hairline."""
    edge, _ = polyline_distance(d, h, ANAL_EDGE)
    soft = step(56, 66, d)
    colour = ground(d, h)
    colour = colour * (1 - 0.012 * soft * (1 - rays(d, h, (60, 14), 0.055)))[..., None]
    hind = step(63, 72, d)
    rim = np.interp(h, [-18, -8, 0, 4], [0.95, 1.15, 0.85, 0.5])
    colour = mix(colour, (240, 224, 74), hind * step(rim + SOFT, rim - SOFT, edge))
    colour = mix(colour, PEARL, hind * step(0.48 + SOFT, 0.48 - SOFT, np.abs(edge - rim - 0.48)))
    colour = mix(colour, INK, 0.85 * step(67, 74, d) * step(0.25 + SOFT, 0.25 - SOFT, np.abs(edge - rim - 1.21)))
    return colour, inside(d, h, ANAL)


def paint_caudal(d, h):
    """Yellow with fine rays, then a blackish band and a clear, bluish edge."""
    edge, _ = polyline_distance(d, h, CAUDAL_EDGE)
    colour = ramp(d, [84, 89, 96], [(255, 206, 14), (255, 214, 22), (240, 220, 52)])
    colour = colour * (1 - 0.035 * step(85, 89, d) * (1 - rays(d, h, (76, AXIS), 0.082)))[..., None]
    wide = np.interp(np.abs(h - AXIS), [0, 9, 15.5], [2.9, 2.7, 1.7])
    colour = mix(colour, (52, 52, 46), step(wide + SOFT, wide - SOFT, edge))
    colour = mix(colour, (186, 204, 210), step(0.80 + SOFT, 0.80 - SOFT, edge))
    return colour, inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life: a whole, pale yellow fan with fine rays, golden at its root."""
    ray = np.cos(2 * np.pi * np.arctan2(q + 0.2, p + 4.5) / 0.088)
    colour = ramp(p, [-1, 4, 15], [(250, 192, 14), (255, 222, 70), (255, 236, 128)])
    colour = mix(colour, (240, 194, 58), 0.45 * step(-0.2, 0.9, ray) * step(1, 5, p))
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Plain yellow and pointed, the first ray a little paler."""
    colour = ramp(p, [0, 8, 19], [(255, 200, 10), (255, 212, 16), (255, 226, 70)])
    colour = colour * (1 - 0.05 * (1 - np.cos(2 * np.pi * (q + 0.05 * p) / 1.3)))[..., None]
    return colour, inside(p, q, np.concatenate([PELVIC_OUTLINE[:1], smooth(PELVIC_OUTLINE[1:5]), PELVIC_OUTLINE[5:]]))


def shrink(lined, plain, mask):
    """The skin for afar. What the lines add to the plain yellow is spread evenly over their surroundings,
    which keeps the mean tone, while patch and shading stay sharp. Then every texel is the mean of those it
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
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (196, 112, 84)), ("gills", (206, 136, 14))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    small, small_mask = shrink(colour, np.where(mask[..., None], paint_skin(attrs, lines=False), 0), mask)
    x, y = LAYOUT["far"]
    colour[y:y + FAR_HIGH, x:x + FAR_WIDE][small_mask] = small[small_mask]
    alpha[y:y + FAR_HIGH, x:x + FAR_WIDE] |= small_mask
    # The coarse faces seen from afar reach past the outline of the skin, so its colour runs on for a few texels.
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    for name, painter in (("dorsal_1", paint_dorsal), ("dorsal_2", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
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
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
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
    dart.hold("dorsal_fin_1", "position", (0, -0.025, 0)).hold("dorsal_fin_2", "position", (0, -0.025, 0)).hold("anal_fin", "position", (0, 0.02, 0))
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
    flop.track("root", "position", lambda phase: (0, FLOP_LIFT + 0.13 * max(0.0, -curl(phase)), 0))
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
