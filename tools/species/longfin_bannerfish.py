"""Longfin bannerfish (Heniochus acuminatus): model, texture and animations.

    python tools/species/longfin_bannerfish.py            writes the three asset files
    python tools/species/longfin_bannerfish.py --layout   writes a texture that shows the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the snout to the end
of the tail; the banner trails beyond it and does not count. Everything below is in percent of that length:
`d` behind the tip of the snout, `h` above it. Outlines and bands were measured on photographs of two living
fish from the side, turned until the edge of the tail stood upright. One is 68 % of its length deep without
the banner and the pelvic fins, the other, seen a little shortened, 86 %; the model lies between them.

The bands run on over body and fins, so one function of (d, h) paints them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "longfin_bannerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 2.8       # texels per percent of the length
EYE_DENSITY = 4.4
UNIT = 0.0256       # units of the game per percent
SNOUT = 36.0        # height of the snout above the ground: the tips of the pelvic fins just clear it


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width. Up to the shoulder it is the outline of the fish. Further
# back it thins out into the scaled fins, whose sheets carry its outline on.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -1.5, 1.00),
    (1.2, 2.1, -2.1, 1.60),
    (3.4, 3.6, -2.9, 2.25),
    (6.5, 8.2, -4.8, 3.30),
    (9.0, 14.4, -6.7, 4.15),
    (10.9, 20.6, -8.1, 4.75),
    (12.7, 28.0, -9.6, 5.25),
    (15.8, 36.5, -12.0, 6.05),
    (20.0, 43.0, -15.0, 6.80),
    (25.0, 47.8, -17.7, 7.35),
    (30.0, 51.0, -19.8, 7.65),
    (36.0, 53.2, -21.3, 7.70),
    (41.0, 53.3, -21.6, 7.50),
    (47.0, 49.3, -20.5, 6.95),
    (53.0, 44.3, -19.0, 6.30),
    (62.5, 36.0, -15.0, 5.05),
    (71.0, 26.0, -8.0, 3.70),
    (80.0, 13.8, 2.6, 2.10),
    (82.5, 12.7, 3.2, 1.75),
    (84.5, 12.8, 3.0, 1.40),
    (87.0, 12.3, 3.6, 0.00),
])
MOUTH_CORNER = 3.4
JOINTS = (62.5, 80.0, 84.5)       # body | rear | tail | caudal fin
AXIS = 7.9                        # height of the middle of the tail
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
EYE = dict(d=11.4, h=6.1, radius=3.75)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.17 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (258, 2), "caudal": (334, 2), "back": (394, 2), "anal": (258, 108), "pectoral": (394, 74), "pelvic": (394, 114),
          "banner": (394, 150), "eye": (464, 2), "jaw": (464, 50), "mouth": (464, 92), "gills": (476, 92), "streamer": (258, 196)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the edge of the gill cover


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Edges of the fins on the midline, and their whole outlines, which run on below the flesh. The tips of the
# spines stand out of the front part of the dorsal fin.
SPINES = [(43.0, 54.2), (45.2, 52.0), (46.2, 53.0), (48.4, 50.4), (49.4, 51.2), (51.6, 48.6), (52.6, 49.4), (54.8, 46.9), (55.8, 47.6), (58.0, 45.6)]
DORSAL_EDGE = np.concatenate([SPINES, smooth([(60.0, 45.2), (62.5, 44.5), (68, 43.2), (74, 40.6), (79.0, 36.8), (83.0, 31.4), (85.3, 26.0), (85.3, 21.0), (83.4, 16.6), (80.3, 13.6)], rounds=1)])
DORSAL = np.concatenate([DORSAL_EDGE, [(77.0, 13.0), (60.0, 30.0), (40.0, 44.0)]])
ANAL_EDGE = smooth([(49.0, -19.4), (56.0, -19.8), (62, -20.2), (70, -21.2), (80, -22.2), (87.0, -22.3), (90.3, -21.0), (90.2, -17.8), (88.4, -12.0), (86.5, -6.6), (84.2, -0.6), (81.8, 3.6)], rounds=1)
ANAL_LOWER = ANAL_EDGE[ANAL_EDGE[:, 0].argmin():][:12]
ANAL = np.concatenate([ANAL_EDGE, [(78.0, 5.0), (62.0, -8.0), (49.0, -14.0)]])
CAUDAL_EDGE = smooth([(99.4, 23.4), (99.8, 21.6), (99.0, 17.0), (98.4, 12.5), (98.2, 8.0), (98.4, 3.0), (99.0, -2.6), (99.5, -7.4), (99.0, -9.2)], rounds=1)
CAUDAL = np.concatenate([[(81.0, 12.8), (85.0, 13.6), (90.0, 16.8), (95.5, 21.0), (98.4, 23.2)], CAUDAL_EDGE, [(98.0, -9.0), (94.0, -4.9), (89.0, -0.8), (85.0, 2.3), (81.0, 3.0)]])

# Faces of these fins, each a little larger than what the outline leaves of it. The dorsal fin parts on the
# upright line through the joint, about which its hind part turns. The front part runs on for two more texels,
# which both show alike, so that no slit opens between them.
SEAM = JOINTS[0]
SHARED = SEAM + 0.7
BACK = [[(41.0, 48.0), (52.0, 40.0), (52.0, 51.4), (41.0, 57.0)],
        [(52.0, 40.0), (SHARED, 32.0), (SHARED, 45.8), (52.0, 51.4)]]
DORSAL_2 = [[(SEAM, 32.0), (71.0, 23.0), (74.6, 42.1), (SEAM, 46.0)],
            [(71.0, 23.0), (79.0, 12.2), (84.4, 33.2), (74.6, 42.1)],
            [(79.0, 12.2), (84.4, 33.2), (86.9, 26.0), (84.6, 14.6)]]
ANAL_FACES = [[(49.0, -16.0), (64.0, -11.0), (64.0, -21.4), (49.0, -20.5)],
              [(64.0, -11.0), (79.5, 5.0), (79.5, -23.2), (64.0, -21.4)],
              [(79.5, 5.0), (82.8, 4.6), (91.7, -17.0), (79.5, -23.2)],
              [(79.5, -23.2), (91.7, -17.0), (91.5, -21.4), (88.0, -23.4)]]
CAUDAL_FACES = [[(82.0, 8.0), (82.0, 13.2), (100.2, 25.0), (100.2, 8.0)], [(82.0, 8.0), (82.0, 2.4), (100.2, -11.0), (100.2, 8.0)]]

# The banner, the fourth spine of the dorsal fin: its upper and lower edge from the root to the tip. Its faces
# are its outline, so its edges cannot flicker. The first two show the pattern of the back, the rest is plain.
BANNER = [((30.5, 50.4), (41.0, 45.5)), ((37.0, 55.6), (45.0, 51.0)), ((44.0, 59.7), (49.5, 55.6)), ((53.0, 63.0), (56.0, 58.8)), ((64.5, 65.4), (65.6, 61.5)),
          ((78.0, 65.6), (77.8, 62.3)), ((92.0, 63.8), (91.5, 61.0)), ((106.0, 60.2), (105.3, 57.8)), ((118.0, 55.8), (117.5, 54.0)), ((127.5, 51.0), (127.2, 50.2))]
ROOT_FACES = 2


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the short snout."""
    return -0.30 - np.asarray(d) * 0.70 / MOUTH_CORNER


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
GILL = [(0.0, 45.9, 23.0), (2.1, 43.0, 23.3), (5.4, 31.0, 23.8), (7.15, 11.0, 23.9), (7.25, 1.0, 25.2), (5.6, -7.0, 22.0), (0.0, -13.35, 17.7)]
STEP = np.array([0.0, 0.0, 0.0, 0.0, 0.85, 0.60, 0.0])      # how far it stands out from the shoulder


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
        snout(1.2),
        corner,
        section([6.5, 6.5, 6.6, 6.7, 6.6, 6.4, 6.2]),
        section([9.4, 9.4, 9.5, 9.6, 9.5, 9.2, 8.8]),
        section([12.7, 12.8, 13.0, 13.2, 13.0, 12.4, 11.6]),
        section([17.2, 17.4, 17.8, 17.8, 17.2, 15.8, 14.0]),
        gill,
        shoulder,
        section([32.0, 32.2, 33.0, 34.0, 34.0, 30.5, 26.5]),
        section([41.0, 41.2, 42.0, 43.0, 43.0, 42.0, 39.0]),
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


PECTORAL = plane((6.6, -2.6, z(26.8)), [0.52, 0.16, 0.85], [-0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.5, 1.5), (2.5, 2.9), (7.0, 5.3), (11.5, 7.2), (15.2, 7.7), (17.2, 6.4), (17.4, 4.0), (16.0, 1.2), (13.6, -1.4), (10.2, -3.0), (6.0, -3.0), (2.0, -2.2), (-1.5, -1.6)]
PECTORAL_FACES = [[(-1.6, -2.0), (-1.6, 2.0), (8.0, 6.6), (8.0, -3.6)], [(8.0, -3.6), (8.0, 6.6), (17.8, 8.6), (17.8, -3.4)]]
PELVIC = plane((2.5, -19.0, z(33.0)), [0.13, -0.47, 0.87], [0.42, 0.85, 0.40])
PELVIC_OUTLINE = [(-1.6, 2.2), (4.0, 3.8), (11.0, 5.2), (18.5, 5.4), (23.6, 3.8), (26.0, 0.6), (24.8, -2.2), (19.0, -3.6), (9.0, -3.3), (-1.6, -2.0)]
PELVIC_FACES = [[(-1.7, -2.6), (-1.7, 3.0), (11.0, 5.8), (11.0, -4.0)], [(11.0, -4.0), (11.0, 5.8), (26.5, 5.6), (26.5, -3.6)]]


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture. A whole number of texels, so that all parts
    of the midline and the skin share one grid and a line keeps its edge from one to the next."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 16, z(38)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, 50.0, z(38.0)))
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

    # Fins on the midline. What stands between the banner and the joint belongs to the body, so that the banner
    # can sway without tearing the fin.
    def flat_part(mesh, name, faces):
        start = corner_of(name, faces)
        for face in faces:
            mesh.add([(0, h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)
    flat_part(body, "back", BACK)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal_2", DORSAL_2)
    flat_part(model.mesh("anal_fin"), "anal", ANAL_FACES)
    flat_part(caudal, "caudal", CAUDAL_FACES)
    banner = model.mesh("dorsal_fin_1")
    ribbon = [[BANNER[i][1], BANNER[i + 1][1], BANNER[i + 1][0], BANNER[i][0]] for i in range(len(BANNER) - 1)]
    flat_part(banner, "banner", ribbon[:ROOT_FACES])
    x, y = LAYOUT["streamer"]
    for (a, b), (c, d_) in zip(BANNER[ROOT_FACES:], BANNER[ROOT_FACES + 1:]):
        face = [b, d_, c, a]
        banner.add([(0, h, z(d)) for d, h in face], [(x + (d - 40) * 1.6, y + (5.5 if low else 1.5)) for (d, _), low in zip(face, (1, 1, 0, 0))], outward=(-1, 0, 0), island="streamer")

    # Paired fins.
    for name, (origin, along, across), faces in (("pectoral", PECTORAL, PECTORAL_FACES), ("pelvic", PELVIC, PELVIC_FACES)):
        start = corner_of(name, faces)
        for side in ("right", "left"):
            turn = np.array((-1 if side == "left" else 1, 1, 1))
            for face in faces:
                model.mesh(f"{name}_{side}").add([(origin + p * along + q * across) * turn for p, q in face], [start + (p * DENSITY, -q * DENSITY) for p, q in face],
                                                 outward=(turn[0], 0.2, 0), island=name, attrs=face, mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal", "back"), without=("jaw",), tolerance=0.026)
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
# Texture. The game halves the light on a flank that faces east or west, so the white is as bright as it can
# be, and its shades are a pale silvery blue, never a dull grey.

WHITE = (253, 253, 252)
SILVER = (220, 229, 240)         # snout, cheek and the shaded belly
BLACK = (34, 27, 32)             # with a breath of brown, as in the living fish
YELLOW = (255, 217, 14)
DEEP = (246, 190, 6)
SOFT = 0.20     # half a texel: how far an edge is blended to either side

# The two bands as outlines; they reach beyond the fish wherever its edge bounds them.
BAND_1_FRONT = smooth([(17.2, 44.0), (16.6, 39.0), (16.6, 31.0), (17.0, 22.5), (18.8, 13.0), (22.0, 3.5), (25.0, -4.5), (28.5, -11.5), (30.6, -17.0), (32.0, -24.0)])
BAND_1_REAR = smooth([(56.0, -24.0), (54.0, -19.4), (51.0, -16.0), (45.5, -8.5), (40.0, 0.5), (35.0, 10.3), (31.0, 21.0), (27.7, 32.0), (26.2, 40.5), (27.8, 47.4), (33.0, 51.6), (38.5, 55.2), (44.0, 58.6)])
BAND_1 = np.concatenate([BAND_1_FRONT, BAND_1_REAR, [(44.0, 62.0), (30.0, 58.0), (17.0, 48.0)]])
BAND_2 = np.concatenate([smooth([(43.4, 52.4), (39.4, 48.0), (38.2, 43.0), (38.7, 37.0), (40.8, 30.0), (44.2, 23.0), (50.5, 13.5), (58.0, 4.5), (66.0, -3.3), (75.0, -10.0), (83.0, -14.6), (90.5, -18.8)]),
                         [(94.0, -18.0), (90.0, 0.0), (83.0, 2.4)],
                         smooth([(80.6, 3.2), (75.5, 9.6), (68.0, 16.6), (60.5, 24.0), (54.0, 33.0), (51.0, 40.5), (49.6, 46.0), (47.4, 50.0)])])
YELLOW_EDGE = smooth([(43.0, 53.0), (47.0, 50.4), (54.0, 44.6), (60.0, 39.6), (66.0, 33.8), (72.0, 27.2), (76.4, 20.0), (79.4, 13.0)])   # where the yellow of the dorsal fin begins
EYE_BAR = smooth([(6.0, 8.0), (7.8, 12.0), (9.4, 16.4), (10.0, 19.4), (11.6, 18.4), (12.8, 14.6), (14.6, 9.8), (15.0, 7.0), (12.0, 5.0)], closed=True, rounds=1)
OPERCLE = [(23.0, 7.0), (24.3, 1.0), (23.2, -3.4), (21.2, -7.2), (17.0, -12.8)]
PREOPERCLE = smooth([(16.6, 3.6), (17.8, 0.0), (17.6, -4.0), (15.4, -7.4), (11.6, -8.4)])


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def within(d, h, polygon, soft=SOFT):
    """0 outside a polygon, 1 inside, blended over the edge."""
    distance, _ = polyline_distance(d, h, np.concatenate([polygon, polygon[:1]]))
    return step(-soft, soft, np.where(inside(d, h, polygon), distance, -distance))


def stroke(colour, tone, d, h, line, half, strength=1.0):
    """A line whose edges are blended over half a texel to either side."""
    distance, _ = polyline_distance(d, h, line)
    return mix(colour, tone, strength * step(half + SOFT, half - SOFT, distance))


def scales(d, h):
    """0..1: the pale middle and the darker rim of scales in oblique rows."""
    row = (h + 0.32 * d) / 1.55
    column = (d - 0.32 * h) / 1.75 + 0.5 * (np.floor(row) % 2)
    return np.clip(1.25 - 1.5 * np.hypot(column % 1 - 0.5, row % 1 - 0.5), 0, 1)


def pattern(d, h, yellow=True):
    """White with two black bands, and yellow above the line where the dorsal fin leaves the scales."""
    scale = scales(d, h)
    colour = np.broadcast_to(np.array(WHITE, float), (*np.shape(d), 3))
    colour = colour * (1 - 0.055 * (1 - scale) * step(12, 24, d))[..., None]
    behind, _ = polyline_distance(d, h, YELLOW_EDGE)
    beyond = np.where(h > np.interp(d, YELLOW_EDGE[:, 0], YELLOW_EDGE[:, 1]), behind, -behind)
    beyond = np.where((d > 43) & (d < 88) & yellow, beyond, -9.0)
    colour = mix(colour, (255, 238, 128), 0.8 * step(-2.4, 0.2, beyond) * step(48, 58, d))
    colour = mix(colour, ramp(d, [50, 72, 86], [YELLOW, YELLOW, DEEP]), step(-0.5, 1.3, beyond))
    # the bands: their edges are ragged by single scales
    ragged = 0.35 * (noise(d * 0.9, h * 0.9, 5) - 0.5)
    black = np.array(BLACK, float) + (13 * scale)[..., None] * (1.0, 0.85, 0.95)
    for band in (BAND_1, BAND_2):
        colour = mix(colour, black, within(d + ragged, h, band))
    return colour


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = pattern(d, h)
    # Form, painted softly and the same on both sides, because the game lights each facet flat. It fades out
    # behind the shoulder, where the flesh passes into the fins.
    front = step(66, 34, d)
    form = np.interp(t, [0.0, 0.15, 0.40, 0.70, 0.90, 1.0], [0.0, 0.0, 0.0, 0.12, 0.45, 0.60])
    dark = step(150, 60, colour.mean(axis=-1))
    colour = mix(colour, SILVER, form * front * (1 - dark))
    colour = np.where((d < 29)[..., None], paint_head(colour, x, h, d, ring), colour)
    # the stalk of the tail: yellow begins with the fin
    return mix(colour, YELLOW, step(82.0, 85.4, d + 0.10 * np.abs(h - AXIS)) * (h > 1.5))


def paint_head(colour, x, h, d, ring):
    white = step(90, 180, colour.mean(axis=-1))
    colour = mix(colour, SILVER, white * (0.75 * step(11, 4, d) * step(9, 4, h) + 0.40 * np.exp(-((d - 14) / 5) ** 2 - ((h + 4) / 4.5) ** 2)))
    # rows of fine scales on the cheek
    cheek = step(6, 9, d) * step(21, 17, d) * step(3.5, 0, h) * white
    colour = colour * (1 - 0.032 * cheek * (np.cos(2 * np.pi * (h - 0.55 * d) / 1.5) > 0.2))[..., None]
    for line, half, strength in ((PREOPERCLE, 0.28, 0.45), (OPERCLE, 0.32, 0.75)):
        distance, _ = polyline_distance(d, h, line)
        colour = mix(colour, (146, 158, 178), strength * white * (ring < GILL_RING + 0.5) * step(half + SOFT, half - SOFT, distance))
    # the bar from the brow through the eye, and the dark top of the snout behind pale lips
    colour = mix(colour, BLACK, within(d, h, EYE_BAR))
    saddle = step(1.0, 1.7, d) * step(6.2, 5.4, d) * step(0.55, 1.15, h - 0.42 * d)
    colour = mix(colour, (52, 44, 56), 0.92 * saddle)
    colour = np.where((np.hypot(d - 6.6, h - 4.6) < 0.32)[..., None], (112, 112, 130), colour)      # nostril
    cleft = mouth(d)
    lip = step(2.6, 1.4, d) * step(1.7, 1.1, h)
    colour = mix(colour, (246, 232, 232), 0.75 * lip)
    return mix(colour, (128, 104, 116), 0.80 * (d < MOUTH_CORNER) * (h < cleft + 0.34) * (h > cleft - 0.30))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = mix(np.broadcast_to(np.array((232, 237, 244), float), (*np.shape(d), 3)), SILVER, step(1.0, 3.0, k))
    return mix(colour, (246, 234, 234), 0.8 * step(2.4, 1.2, d) * step(1.8, 1.0, k))


def paint_eye(attrs):
    """A large black pupil in a thin brown iris; behind and in front of the bar its ring is silvery white."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    bar = np.abs(a + 0.12 * b + 0.05) < np.interp(b, [-1, 0, 1], [0.42, 0.62, 0.80])
    ring = np.where((bar | (b > 0.30))[..., None], (52, 38, 40), (238, 240, 244))
    colour = np.where((radius <= 0.80)[..., None], ramp(b, [-0.8, 0.8], [(136, 92, 66), (84, 54, 46)]), ring)
    colour = np.where((radius <= 0.56)[..., None], (10, 9, 16), colour)
    rim = np.where((b > 0.35)[..., None], BLACK, (176, 186, 202))
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.10)[..., None], (232, 238, 250), colour)


def rays(d, h, around, width):
    """-1..1 across each of the rays that fan out from a point."""
    return np.cos(2 * np.pi * np.arctan2(h - around[1], d - around[0]) / width)


def paint_dorsal(d, h):
    """Yellow above a white base, with fine rays; the outermost edge is a little deeper."""
    edge, _ = polyline_distance(d, h, DORSAL_EDGE)
    colour = pattern(d, h)
    colour = colour * (1 - 0.040 * step(56, 66, d) * (1 - rays(d, h, (46, 2), 0.050)))[..., None]
    return mix(colour, (214, 168, 10), 0.55 * step(50, 60, d) * step(0.75, 0.25, edge)), inside(d, h, DORSAL)


def paint_anal(d, h):
    """The second band runs out on it; its lower edge is black in front, the tip white."""
    edge, _ = polyline_distance(d, h, ANAL_LOWER)
    colour = pattern(d, h)
    colour = colour * (1 - 0.022 * step(66, 84, d) * (1 - rays(d, h, (52, 12), 0.060)))[..., None]
    wide = np.interp(d, [52, 60, 74, 84], [1.3, 1.2, 0.9, 0.0])
    return mix(colour, BLACK, step(wide + SOFT, wide - SOFT, edge) * (d < 84)), inside(d, h, ANAL)


def paint_caudal(d, h):
    """Yellow with fine rays, paler towards its edge."""
    edge, _ = polyline_distance(d, h, CAUDAL_EDGE)
    colour = ramp(d, [82, 85, 92, 99], [(255, 236, 130), YELLOW, YELLOW, (255, 226, 70)])
    colour = colour * (1 - 0.050 * step(85, 89, d) * (1 - rays(d, h, (74, AXIS), 0.082)))[..., None]
    return mix(colour, (255, 240, 150), 0.6 * step(1.0, 0.3, edge)), inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life between yellow rays: a whole yellow fan on a black root."""
    ray = np.cos(2 * np.pi * np.arctan2(q + 0.2, p + 4.5) / 0.088)
    colour = ramp(p, [0, 5, 17], [(232, 184, 8), (255, 216, 24), (255, 232, 98)])
    colour = mix(colour, (206, 158, 14), 0.50 * step(-0.2, 0.9, ray) * step(1, 5, p))
    return mix(colour, BLACK, step(1.8, 0.8, p)), inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Black and broad, with barely lighter rays."""
    colour = np.broadcast_to(np.array(BLACK, float), (*np.shape(p), 3))
    colour = colour + (9 * step(3, 9, p) * (1 + np.cos(2 * np.pi * np.arctan2(q, p + 8) / 0.075)))[..., None]
    return colour, inside(p, q, np.concatenate([PELVIC_OUTLINE[:1], smooth(PELVIC_OUTLINE[1:9]), PELVIC_OUTLINE[9:]]))


def paint_banner(d, h):
    """The root of the banner carries the pattern of the back."""
    return pattern(d, h, yellow=False), np.ones(np.shape(d), bool)


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (196, 132, 128)), ("gills", (72, 62, 70))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["streamer"]
    for row, tone in enumerate([(236, 241, 248), (244, 247, 252), (255, 255, 255), (255, 255, 255), (250, 252, 254), (240, 244, 250), (232, 238, 246)]):
        colour[y + row, x:x + 146], alpha[y + row, x:x + 146] = tone, True
    mask, attrs = paintkit.bake(faces, "banner", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_banner(attrs[..., 0], attrs[..., 1])[0][mask], True
    # The coarse faces seen from afar reach past the outline of the skin, so its colour runs on for a few texels.
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    for name, painter in (("back", paint_dorsal), ("dorsal_2", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The stiff disc hardly bends; the banner trails behind every turn of the body.

def animations():
    clips = {}

    # Hovering: the pectoral fins row, the hind edges of dorsal and anal fin ripple, the banner sways slowly.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 0.9, 50), ("tail", 2.6, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 20 * animkit.sine(phase, 5, l)), s * 10 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * (-1 + 2 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_1", lambda phase: (1.5 * animkit.sine(phase, 1, 40), 3.0 * animkit.sine(phase, 1, 120), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 150), 0))
    idle.rotate("anal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 200), 0))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Gliding: two beats a second, from the stalk and the fin of the tail. The banner lies back in the stream.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 2.0, 40), ("tail", 8.0, 95), ("caudal_fin", 13.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 18 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (-5, 0, sign * 2))
    swim.rotate("dorsal_fin_1", lambda phase: (-3 + 0.8 * animkit.sine(phase, 1), 2.6 * animkit.sine(phase, 2, 110), 0))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2.6 * animkit.sine(phase, 2, 75), 0))
    swim.rotate("anal_fin", lambda phase: (0, 2.6 * animkit.sine(phase, 2, 75), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from the rear body on. The banner is laid back, the paired fins are folded.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 45), ("tail", 15.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, 0))
        dart.hold(f"pelvic_{side}", "rotation", (-16, sign * 3, sign * 3))
    dart.rotate("dorsal_fin_1", lambda phase: (-8, 3.0 * animkit.sine(phase, 1, 110), 0))
    dart.hold("dorsal_fin_2", "position", (0, -0.025, 0)).hold("anal_fin", "position", (0, 0.02, 0))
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


FLOP_LIFT = 7.7 * UNIT      # the root turns about the ground, so half the width of the fish lifts its flank onto it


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
