"""Copperband butterflyfish (Chelmon rostratus): model, texture and animations.

    python tools/species/copperband_butterflyfish.py            writes the three asset files
    python tools/species/copperband_butterflyfish.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the
end of the tail. Everything below is in percent of that length: `d` behind the tip of the snout, `h`
above it. Outlines and bands were measured on a photograph of a living fish exactly from the side; the
smaller eyespot and the squarer corners of the fins are those of wild adults.

The bands run on over body and fins, so one function of (d, h) paints them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "copperband_butterflyfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.2       # texels per percent of the length: the dark edge of a band is 2 to 3 texels wide
EYE_DENSITY = 4.4
UNIT = 0.024        # units of the game per percent
SNOUT = 31.0        # height of the snout above the ground: the spines of the anal fin just clear it


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width. Up to the shoulder it is the outline of the fish. Further
# back it thins out into the scaled fins, whose sheets carry its outline on.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.35, -1.75, 1.00),
    (4.0, 1.8, -2.3, 1.45),
    (9.5, 2.8, -3.9, 2.20),
    (13.5, 4.3, -5.4, 3.05),
    (18.0, 9.9, -8.6, 4.30),
    (22.0, 15.7, -10.9, 5.10),
    (25.5, 20.5, -12.1, 5.70),
    (30.0, 25.2, -14.8, 6.25),
    (35.0, 28.8, -16.7, 6.55),
    (40.0, 32.4, -17.1, 6.70),
    (48.0, 35.8, -17.5, 6.45),
    (55.0, 34.4, -17.8, 5.60),
    (62.0, 27.0, -16.0, 4.45),
    (70.0, 18.5, -10.5, 3.00),
    (77.0, 7.6, -3.6, 1.75),
    (79.0, 6.2, -2.4, 1.50),
    (82.0, 6.3, -2.4, 1.20),
    (84.6, 6.2, -2.0, 0.00),
])
MOUTH_CORNER = 4.0
JOINTS = (62.0, 77.0, 82.0)       # body | rear | tail | caudal fin; the first lies on pale skin between two bands
AXIS = 3.0                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. The snout is a tube, the forehead a wedge, the trunk a lens;
# behind it back and belly run out hollow, so that they pass into the sheets of the fins without a step in the light.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (4.0, 0.58, 0.08, 0.95, 0.30, 1.00, 0.56, 0.86, 0.80, 0.48, 0.96),
    (13.5, 0.52, 0.06, 0.88, 0.26, 1.00, 0.54, 0.88, 0.80, 0.50, 0.95),
    (18.0, 0.40, 0.05, 0.80, 0.22, 1.00, 0.55, 0.90, 0.79, 0.50, 0.95),
    (25.5, 0.31, 0.045, 0.74, 0.19, 1.00, 0.53, 0.92, 0.77, 0.52, 0.945),
    (40.0, 0.23, 0.042, 0.68, 0.18, 1.00, 0.50, 0.92, 0.755, 0.52, 0.94),
    (48.0, 0.17, 0.045, 0.61, 0.19, 1.00, 0.49, 0.89, 0.75, 0.45, 0.93),
    (55.0, 0.14, 0.050, 0.55, 0.20, 1.00, 0.48, 0.82, 0.75, 0.33, 0.93),
    (62.0, 0.14, 0.060, 0.53, 0.21, 1.00, 0.48, 0.74, 0.76, 0.22, 0.93),
    (70.0, 0.17, 0.070, 0.58, 0.23, 1.00, 0.50, 0.74, 0.76, 0.24, 0.92),
    (77.0, 0.42, 0.070, 0.86, 0.250, 1.00, 0.50, 0.88, 0.75, 0.44, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 6, 11, 13, 14
EYE = dict(d=22.0, h=5.3, radius=3.2)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.17 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (284, 2), "caudal": (368, 2), "dorsal_1": (284, 134), "anal": (382, 90), "pectoral": (284, 204), "pelvic": (382, 204),
          "eye": (438, 2), "jaw": (492, 100), "mouth": (480, 2), "gills": (490, 2)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the edge of the gill cover


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Outlines of the fins on the midline, which run on below the flesh. Nine spines stand free at their tips.
DORSAL_SPINES = [(34.4, 28.5), (35.9, 34.3), (36.9, 34.5), (37.5, 32.6), (39.2, 36.8), (40.5, 40.0), (41.4, 40.0), (41.6, 36.0), (44.2, 40.2), (47.0, 43.7), (48.4, 43.5), (46.8, 39.0),
                 (50.0, 42.2), (53.4, 45.0), (55.3, 44.8), (52.6, 40.6), (55.8, 43.0), (58.4, 44.7), (60.1, 44.4), (57.6, 41.8), (60.5, 43.6), (62.8, 44.4), (64.3, 43.9), (62.4, 42.4),
                 (65.4, 43.8), (67.4, 43.6), (66.6, 42.7)]
DORSAL_EDGE = smooth([(66.6, 42.7), (69.0, 43.6), (72.0, 43.7), (75.0, 43.0), (78.0, 41.4), (80.8, 38.6), (82.8, 34.6), (84.1, 30.0), (84.9, 25.0), (85.0, 19.0), (84.4, 14.0), (83.0, 10.0),
                      (81.0, 7.2), (79.0, 5.8)], rounds=1)
DORSAL = np.concatenate([DORSAL_SPINES[:-1], DORSAL_EDGE, [(76.0, 4.0), (60.0, 21.0), (45.0, 30.0), (34.4, 26.0)]])
DORSAL_LINE = smooth([(67.5, 42.6), (71.0, 41.9), (74.5, 40.6), (77.4, 38.2), (79.6, 34.4), (80.9, 30.0), (81.6, 25.0), (81.6, 19.0), (81.0, 13.0), (79.9, 8.6), (78.4, 5.6)], rounds=1)
ANAL_SPINES = [(53.0, -17.2), (56.0, -20.5), (58.8, -24.6), (60.0, -24.4), (59.4, -21.8), (63.0, -25.0), (67.4, -28.5), (69.2, -28.4), (67.8, -26.0)]
ANAL_EDGE = smooth([(67.8, -26.0), (70.5, -27.2), (73.5, -28.0), (76.8, -27.8), (79.8, -26.2), (81.8, -22.6), (82.8, -17.5), (83.0, -12.0), (82.4, -7.0), (81.0, -3.6), (79.0, -1.9)], rounds=1)
ANAL = np.concatenate([ANAL_SPINES[:-1], ANAL_EDGE, [(76.0, -1.0), (64.0, -8.0), (53.0, -13.0)]])
ANAL_LINE = smooth([(70.5, -26.2), (73.5, -26.4), (76.4, -25.2), (78.4, -22.0), (79.5, -17.0), (79.9, -11.5), (79.4, -6.0), (78.0, -2.0)], rounds=1)
CAUDAL_EDGE = smooth([(94.4, 14.9), (96.0, 13.2), (97.7, 10.0), (99.2, 6.3), (100.0, 3.0), (99.4, -0.6), (98.0, -4.4), (96.2, -7.7), (94.8, -8.4)], rounds=1)
CAUDAL = np.concatenate([[(80.0, 5.6), (82.6, 6.6), (84.5, 8.0), (89.0, 11.0)], CAUDAL_EDGE, [(89.0, -5.6), (84.5, -3.4), (82.6, -2.6), (80.0, -2.0)]])

# Faces of these fins, each a little larger than what the outline leaves of it. Both parts of the dorsal
# fin meet on the upright line through the joint, about which they turn. The front one runs on for two more
# texels, which both show alike, so that no slit opens between them.
SEAM = JOINTS[0]
SHARED = SEAM + 0.625
DORSAL_1 = [[(33.8, 27.0), (42.0, 31.8), (42.0, 42.4), (34.4, 34.2)],
            [(42.0, 31.8), (53.0, 33.6), (53.5, 45.9), (42.0, 42.4)],
            [(53.0, 33.6), (SHARED, 25.0), (SHARED, 45.3), (53.5, 45.9)]]
DORSAL_2 = [[(SEAM, 24.0), (70.0, 13.5), (73.0, 44.7), (SEAM, 45.3)],
            [(70.0, 13.5), (77.0, 5.8), (83.2, 38.2), (73.0, 44.7)],
            [(77.0, 5.8), (83.2, 38.2), (85.6, 27.0), (85.6, 17.0)],
            [(77.0, 5.8), (85.6, 17.0), (84.0, 9.8), (79.2, 5.0)]]
ANAL_FACES = [[(53.0, -14.5), (66.0, -12.0), (67.0, -29.3), (54.0, -21.9)],
              [(66.0, -12.0), (76.0, -3.0), (81.2, -27.0), (67.0, -29.3)],
              [(76.0, -3.0), (81.2, -27.0), (83.7, -19.0), (83.7, -9.0)],
              [(76.0, -3.0), (83.7, -9.0), (81.8, -2.4), (78.4, -1.0)]]
CAUDAL_FACES = [[(80.6, 2.0), (80.6, 6.8), (95.8, 16.6), (100.4, 3.0)], [(80.6, 2.0), (80.6, -3.0), (96.4, -10.0), (100.4, 3.0)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the tip of the tube."""
    return -0.15 - np.asarray(d) * 0.30 / MOUTH_CORNER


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


# Hind edge of the gill cover, just before the second band: half width, height and length of its ring.
GILL = [(0.0, 26.6, 31.6), (1.7, 24.9, 31.8), (4.4, 18.8, 32.4), (6.50, 6.4, 33.8), (6.75, -1.4, 35.2), (5.2, -7.8, 30.4), (0.0, -12.3, 25.9)]
STEP = np.array([0.0, 0.0, 0.0, 0.0, 0.85, 0.60, 0.0])      # how far it stands out from the shoulder


def rings():
    corner = section(MOUTH_CORNER)
    corner[:WIDEST] = snout(MOUTH_CORNER)[:WIDEST]
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill = np.array([(x, h, z(d)) for x, h, d in GILL])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    fork = section(84.6)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (-0.8, -0.3, 0.2, 0.4, 0.2, -0.3, -0.8)      # the flesh of the tail ends in a round edge on the fin
    return [
        snout(0.0),
        corner,
        section(9.5),
        section([13.5, 13.5, 13.5, 13.5, 13.5, 13.2, 13.0]),
        section([18.0, 18.0, 18.0, 18.0, 18.0, 17.2, 16.4]),
        section([25.5, 25.5, 25.7, 26.2, 26.4, 23.6, 21.0]),
        gill,
        shoulder,
        section([40.0, 40.0, 40.3, 41.0, 41.4, 38.4, 34.5]),
        section([48.0, 48.0, 48.0, 48.0, 48.0, 47.0, 45.0]),
        section(55.0),
        section(JOINTS[0]),
        section(70.0),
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


PECTORAL = plane((5.9, -1.0, z(36.6)), [0.50, 0.20, 0.84], [-0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.2, 1.3), (2.5, 2.6), (6.5, 4.6), (10.0, 6.0), (12.4, 6.0), (14.2, 4.6), (15.0, 2.4), (14.8, 0.0), (13.2, -2.0), (10.4, -3.0), (6.0, -2.7), (2.0, -1.9), (-1.2, -1.3)]
PECTORAL_FACES = [[(-1.6, -1.8), (-1.6, 1.8), (7.5, 5.8), (7.5, -3.2)], [(7.5, -3.2), (7.5, 5.8), (15.2, 6.5), (15.2, -3.2)]]
PELVIC = plane((2.0, -15.6, z(36.6)), [0.13, -0.50, 0.86], [0.25, 0.85, 0.50])
PELVIC_OUTLINE = [(-1.6, 1.9), (4.0, 3.3), (9.0, 4.2), (13.4, 4.3), (16.4, 2.6), (18.4, 0.4), (22.0, -1.7), (21.8, -2.2), (15.0, -2.5), (6.0, -2.4), (-1.6, -1.6)]
PELVIC_FACES = [[(-1.7, -2.0), (-1.7, 2.3), (8.5, 4.9), (8.5, -2.9)], [(8.5, -2.9), (8.5, 4.9), (14.5, 4.9), (22.2, -2.6)]]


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
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.92, (0, 2, 3, 4, 6)), (FIRST_TAIL, tail, 0.80, (0, 2, 3, 4, 6)), (FIRST_CAUDAL, caudal, 0.80, (0, 3, 6))):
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.0, z(2)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    jaw.add([front[0], front[0] * flip, front[2] * flip, front[2]], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 2, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body)

    # Fins on the midline.
    def flat_part(bone, name, faces):
        start = corner_of(name, faces)
        for face in faces:
            model.mesh(bone).add([(0, h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(1, 0, 0), island=name, attrs=face)      # lit from above when the fish lies on its left side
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.027)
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

    foot, dome = circle(1.11, -0.15), circle(0.74, 1.05)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.55, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so the silver is nearly white and
# its shades are bluish, never grey.

SILVER = (238, 243, 248)
PEARL = (252, 253, 255)
ROW = (196, 208, 230)           # the fine rows of scales on the flank
COPPER = (232, 122, 16)
AMBER = (244, 162, 14)          # the copper of the fins, towards their edges
YELLOW = (255, 214, 20)
INK = (34, 26, 40)
ICE = (206, 230, 252)           # the pale blue line in dorsal and anal fin and the ring of the eyespot
MARGIN = (186, 98, 24)          # what lies outside that line
SPOT = dict(d=73.0, h=26.6, radius=3.9, ring=5.0)
SOFT = 0.17     # half a texel: how far an edge is blended to either side

# The bands: height, front edge and hind edge, both with their dark hem; then the width of the hem in front and behind.
BANDS = [
    ([(-10.6, 22.9, 23.4), (-8, 21.7, 23.2), (-5, 20.2, 22.9), (0, 19.4, 23.6), (5, 20.2, 24.5), (10, 21.4, 25.6), (15, 24.0, 27.2), (20, 26.4, 29.2), (26, 29.0, 31.4)], 0.80, 0.65),
    ([(-24, 40.0, 43.4), (-16, 35.0, 38.8), (-10, 31.8, 36.9), (-5, 30.5, 35.7), (0, 30.4, 35.8), (10, 31.5, 36.5), (20, 33.1, 37.4), (28, 34.6, 39.2), (33, 35.4, 40.6), (42, 39.0, 44.0)], 0.95, 0.65),
    ([(-20, 50.0, 55.0), (-16, 48.4, 53.6), (-10, 47.5, 53.0), (0, 47.2, 53.0), (10, 47.2, 53.3), (20, 47.0, 53.1), (28, 47.3, 53.4), (33, 48.6, 55.4), (38, 52.0, 59.8), (45, 58.6, 67.6)], 0.65, 0.60),
    ([(-27, 63.0, 77.0), (-22, 64.0, 74.2), (-16, 65.6, 73.2), (-10, 66.1, 72.2), (0, 66.3, 72.4), (10, 66.0, 72.6), (16, 65.6, 73.2), (20, 64.9, 76.0), (26, 64.2, 79.0), (32, 65.0, 80.0), (38, 68.4, 80.0), (44, 73.0, 80.0)], 0.55, 0.45),
]
OPERCLE = smooth([(33.8, 6.4), (35.2, -1.4), (30.4, -7.8), (25.9, -12.3)])
PREOPERCLE = smooth([(26.6, 4.0), (27.6, 0.0), (27.2, -4.0), (26.0, -6.6), (24.2, -8.0)])
LATERAL = smooth([(36.6, 12.0), (41.0, 18.0), (48.0, 23.5), (55.0, 25.0), (61.0, 22.0), (68.0, 14.0), (76.0, 4.0)])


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


def flank(d, h):
    """Silvery white with fine wavy rows of scales between the second and the last band."""
    colour = np.broadcast_to(np.array(SILVER, float), (*np.shape(d), 3))
    rows = np.cos(2 * np.pi * (h + 0.35 * np.sin(d * 0.55) - 0.10 * (d - 50)) / 1.90)
    where = step(37, 40, d) * step(66, 62, d) * step(27, 18, h) * step(-15, -8, h)
    colour = mix(colour, ROW, 0.62 * where * step(0.0, 0.8, rows))
    scale = paintkit.cell_random(np.floor(d * 0.95 + 0.5 * (np.floor(h * 1.05) % 2)), np.floor(h * 1.05), 5)
    colour = mix(colour, ROW, 0.22 * scale * (1 - where))
    colour = mix(colour, (246, 236, 176), 0.55 * step(30, 41, h) * step(40, 46, d))                 # the bases of the spines are yellowish
    return mix(colour, (250, 226, 90), 0.75 * step(-15, -23, h + 0.10 * (60 - d)) * step(50, 56, d))  # and so is the foot of the anal fin


def pattern(d, h):
    """The colours of trunk and fins."""
    colour = flank(d, h)
    colour = mix(colour, PEARL, 0.7 * step(0.40, 0.12, polyline_distance(d, h, LATERAL)[0]))
    # Behind the last band a white wedge, then the amber of the hind fins.
    split = np.interp(h, [-26, -18, -10, 0, 8, 14, 19], [70.0, 74.6, 76.0, 77.6, 77.0, 76.4, 73.4])
    rear = step(split - 0.9, split + 0.9, d) * step(64, 67, d)
    tone = mix(np.broadcast_to(np.array(AMBER, float), colour.shape), YELLOW, 0.75 * step(4, -20, h) + 0.45 * step(28, 42, h))
    colour = mix(colour, tone, rear)
    for i, (table, before, behind) in enumerate(BANDS):
        table = np.array(table, float)
        front, back = (np.interp(h, table[:, 0], table[:, j]) for j in (1, 2))
        slope = np.interp(h, table[:, 0], np.gradient((table[:, 1] + np.minimum(table[:, 2], 80)) / 2, table[:, 0]))
        lean = 1 / np.sqrt(1 + slope ** 2)
        a, b = (d - front) * lean, (back - d) * lean        # how far inside the band, from either edge
        fade = np.ones(np.shape(d))
        if i == 0:
            fade = step(-11.2, -9.6, h)
        elif i == 3:
            fade = step(43.5, 36, h)
        weight = step(-SOFT, SOFT, np.minimum(a, b)) * fade
        open_edge = step(10, 15, h) * (i == 3)              # around the eyespot the last band passes into the amber
        weight = mix(weight, step(-SOFT, SOFT, a) * step(-2.0, 2.5, b) * fade, open_edge) if i == 3 else weight
        hem = np.clip(np.interp(h, [-22, -12, 24, 36], [0.0, 1.0, 1.0, 0.25]), 0, 1)       # the dark hems run out on the fins
        if i == 0:
            hem = np.interp(h, [-9, -6], [0.0, 1.0])
        # a white seam sets each band off from the silver
        beside = np.maximum(step(-1.15, -0.95, a) * step(0, -SOFT, a) * (b > 0), step(-1.15, -0.95, b) * step(0, -SOFT, b) * (a > 0) * (1 - open_edge))
        colour = mix(colour, PEARL, 0.9 * beside * fade)
        copper = mix(np.broadcast_to(np.array(COPPER, float), colour.shape), AMBER, step(-6, -18, h) + 0.8 * step(26, 38, h) * (i > 0))
        copper = copper * (0.97 + 0.06 * noise(d * 0.9, h * 0.6, 4 + i))[..., None]
        colour = mix(colour, copper, weight)
        dark = np.maximum(step(before + SOFT, before - SOFT, a), 0.9 * step(behind + SOFT, behind - SOFT, b) * (i < 3))
        if i == 3:
            dark = dark * 0.55
            dark = np.maximum(dark, 0.55 * step(behind + SOFT, behind - SOFT, b) * step(13, 9, h))
        colour = mix(colour, INK, weight * hem * dark)
    # the eyespot
    away = np.hypot(d - SPOT["d"], (h - SPOT["h"]) * 0.94)
    colour = mix(colour, (188, 92, 16), 0.55 * step(SPOT["ring"] + 0.9, SPOT["ring"], away))
    colour = mix(colour, ICE, step(SPOT["ring"] + SOFT, SPOT["ring"] - SOFT, away))
    colour = mix(colour, (18, 16, 24), step(SPOT["radius"] + SOFT, SPOT["radius"] - SOFT, away))
    return colour


def paint_stalk(colour, d, h):
    """The black bar on the stalk of the tail between two white ones."""
    here = (d > 76.6) & (d < 84.6) & (h < 7.4) & (h > -3.4)
    colour = mix(colour, PEARL, here * step(77.4, 77.7, d) * step(84.6, 83.6, d))
    colour = mix(colour, INK, here * step(78.55 - SOFT, 78.55 + SOFT, d) * step(81.35 + SOFT, 81.35 - SOFT, d))
    return mix(colour, (250, 196, 60), 0.8 * here * step(83.0, 83.3, d) * step(84.3, 84.0, d))


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = paint_stalk(pattern(d, h), d, h)
    # Form, painted softly and the same on both sides, because the game lights each facet flat. It fades out
    # behind the shoulder, where the flesh passes into the fins.
    front = step(66, 34, d)
    form = np.interp(t, [0.0, 0.12, 0.35, 0.72, 0.90, 1.0], [0.88, 0.95, 1.0, 1.0, 0.97, 0.94])
    colour = colour * (1 - (1 - form) * front)[..., None]
    shadow = step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring >= GILL_RING + 1) * step(3.2, 3.8, k) * step(5.9, 5.0, k)
    colour = mix(colour, (122, 58, 20), 0.40 * shadow)
    return np.where((ring < GILL_RING + 0.5)[..., None], paint_head(colour, h, d, t), colour)


def paint_head(colour, h, d, t):
    # the edge of the gill cover, the fold before it, and the dusky golden ridge from the snout to the eye band
    colour = mix(colour, (120, 92, 96), 0.42 * step(0.42, 0.16, polyline_distance(d, h, OPERCLE)[0]))
    colour = stroke(colour, (184, 194, 214), d, h, PREOPERCLE, 0.24, 0.70)
    ridge = step(0.26, 0.10, t) * step(17, 11, d)
    colour = mix(colour, (216, 176, 104), 0.55 * ridge)
    colour = mix(colour, (252, 232, 176), 0.35 * step(17, 8, d) * step(0.75, 0.4, t))
    colour = np.where((np.maximum(np.abs(d - 16.6), np.abs(h - 4.7)) < 0.32)[..., None], (112, 92, 88), colour)      # nostril
    socket = np.hypot(d - EYE["d"], h - EYE["h"])
    colour = mix(colour, (150, 142, 150), 0.40 * step(4.3, 3.3, socket))
    # pale lips around a small dark cleft
    colour = mix(colour, (255, 244, 226), 0.8 * step(2.4, 1.2, d))
    cleft = mouth(d)
    return mix(colour, (120, 84, 80), 0.85 * (d < MOUTH_CORNER + 0.2) * (h < cleft + 0.30) * (h > cleft - 0.30))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    return mix(np.broadcast_to(np.array((252, 248, 240), float), (*np.shape(d), 3)), (232, 234, 238), step(1.0, 3.0, k))


def paint_eye(attrs):
    """A black pupil in a silver iris; the first band runs on across it above and below."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = np.broadcast_to(np.array((240, 236, 222), float), (*np.shape(a), 3))
    band = np.abs(a - 0.10 * b)
    colour = mix(colour, INK, step(1.75 + 0.12, 1.75 - 0.12, band))
    colour = mix(colour, (226, 116, 20), step(1.15 + 0.12, 1.15 - 0.12, band))
    colour = np.where((radius > 0.94)[..., None], colour * 0.66, colour)
    colour = np.where((radius < 0.66)[..., None], (250, 196, 84), colour)
    colour = np.where((radius < 0.55)[..., None], (12, 12, 24), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.34)[..., None], (226, 234, 248), colour)


def rays(d, h, around, width):
    """-1..1 across each of the rays that fan out from a point."""
    return np.cos(2 * np.pi * np.arctan2(h - around[1], d - around[0]) / width)


def hind_margin(colour, d, h, line, edge, inner):
    """The pale blue line behind the soft rays, and the copper brown margin outside it, darkest at its edge."""
    outside = ~inside(d, h, np.concatenate([line, inner]))
    distance, _ = polyline_distance(d, h, line)
    rim, _ = polyline_distance(d, h, edge)
    margin = mix(np.broadcast_to(np.array(MARGIN, float), colour.shape), (112, 62, 34), step(1.5, 0.3, rim))
    colour = np.where(outside[..., None], margin, colour)
    return mix(colour, ICE, step(0.46 + SOFT, 0.46 - SOFT, distance))


def paint_dorsal(d, h):
    colour = pattern(d, h)
    soft = step(56, 68, d)
    colour = colour * (1 - 0.018 * soft * (1 - rays(d, h, (52, 6), 0.052)))[..., None]
    # the spines: golden, each with a paler membrane behind it
    along = d - 0.72 * (h - 40)
    spine = step(34.5, 41, h + 0.30 * (44 - np.minimum(d, 44))) * (d < 69) * step(-1.0, 2.5, h - np.interp(d, [34, 40, 48, 56, 66], [30, 34.6, 38.2, 40.6, 42.0]))
    colour = mix(colour, AMBER, 0.88 * spine)
    crease = polyline_distance(d, h, np.array(DORSAL_SPINES))[0]
    colour = mix(colour, (196, 104, 16), 0.50 * spine * step(0.45, 0.2, crease) * (along > 0))
    colour = np.where((d > 67.5)[..., None], hind_margin(colour, d, h, DORSAL_LINE, DORSAL_EDGE, [(67.5, 10.0)]), colour)
    return colour, inside(d, h, DORSAL)


def paint_anal(d, h):
    colour = pattern(d, h)
    colour = colour * (1 - 0.018 * (1 - rays(d, h, (58, 8), 0.052)))[..., None]
    spine = (d < 70.5) * step(-0.5, 1.5, np.interp(d, [53, 60, 70], [-18.6, -22.0, -26.0]) - h)
    colour = mix(colour, (252, 200, 24), 0.85 * spine)
    return np.where((d > 70.5)[..., None], hind_margin(colour, d, h, ANAL_LINE, ANAL_EDGE, [(70.5, 0.0)]), colour), inside(d, h, ANAL)


def paint_caudal(d, h):
    """Clear in life: a pale bluish white fan with fine rays, the stalk's bar and a golden line at its root."""
    colour = ramp(d, [83, 88, 100], [PEARL, (226, 236, 246), (196, 214, 232)])
    colour = mix(colour, (150, 172, 200), 0.42 * step(84.5, 88, d) * step(0.2, 0.9, rays(d, h, (74, 2.2), 0.075)))
    return paint_stalk(colour, d, h), inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life: a whole, whitish fan with fine rays, copper at its root."""
    ray = np.cos(2 * np.pi * np.arctan2(q + 0.2, p + 4.5) / 0.088)
    colour = ramp(p, [-1, 0.8, 2.6, 15], [(236, 140, 24), (246, 190, 96), (240, 242, 244), (226, 236, 246)])
    colour = mix(colour, (178, 194, 214), 0.45 * step(-0.2, 0.9, ray) * step(2, 5, p))
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Yellow; the copper of the second band runs down its front edge, and the first ray ends in a white thread."""
    colour = ramp(p, [0, 6, 19], [(248, 170, 16), (255, 210, 18), (255, 226, 40)])
    colour = mix(colour, (232, 176, 12), 0.45 * step(0.1, 0.9, rays(p, q, (-7, -1.6), 0.062)) * step(2, 5, p))
    colour = mix(colour, (238, 132, 16), 0.9 * step(-1.0, -1.6, q) * step(15, 10, p))
    colour = mix(colour, (250, 250, 244), step(18.0, 19.4, p))
    return colour, inside(p, q, np.concatenate([PELVIC_OUTLINE[:1], smooth(PELVIC_OUTLINE[1:6]), PELVIC_OUTLINE[6:]]))


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (196, 128, 116)), ("gills", (150, 84, 40))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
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


FLOP_LIFT = 6.8 * UNIT      # the root turns about the ground, so half the width of the fish lifts its flank onto it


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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
