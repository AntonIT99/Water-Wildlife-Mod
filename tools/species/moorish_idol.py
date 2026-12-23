"""Moorish idol (Zanclus cornutus): model, texture and animations.

    python tools/species/moorish_idol.py            writes the three asset files
    python tools/species/moorish_idol.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the
tips of the tail; the long filament of the dorsal fin trails beyond them. Everything below is in percent
of that length: `d` behind the tip of the snout, `h` above it. Outlines and colour bars were measured on
a photograph of a living fish exactly from the side, which held its head 6 degrees up; `at` takes a
place on that photograph to (d, h).

Bars run on over body and fins, so one function of (d, h) paints them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "moorish_idol"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.0       # texels per percent of the length: a texel is 0.7 mm of fish
EYE_DENSITY = 4.6
UNIT = 0.032        # units of the game per percent
SNOUT = 52.2        # height of the snout above the ground: the tip of the anal fin just clears it


def z(d):
    return np.asarray(d, float) - 50.0


def at(*places):
    """Places on the photograph, in its pixels, as (d, h)."""
    p = np.asarray(places, float) - (888, 355)
    c, s = np.cos(np.radians(6)), np.sin(np.radians(6))
    return np.stack([s * p[:, 1] - c * p[:, 0], -s * p[:, 0] - c * p[:, 1]], axis=1) / 5.4


# The flesh: height of back and belly, half width. The fins on back and belly carry on its outline.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -2.7, 1.45),
    (1.6, 1.6, -3.1, 2.00),
    (3.8, 1.9, -3.7, 2.35),
    (8.5, 2.1, -5.7, 2.95),
    (12.2, 3.2, -7.5, 3.90),
    (14.0, 5.6, -9.0, 4.60),
    (16.0, 11.0, -11.6, 5.40),
    (18.2, 15.0, -17.8, 6.00),
    (20.6, 18.6, -21.7, 6.60),
    (26.0, 25.2, -27.2, 7.80),
    (34.0, 31.0, -32.0, 8.70),
    (40.0, 33.6, -33.8, 8.80),
    (46.0, 33.6, -33.6, 8.50),
    (56.0, 26.6, -32.3, 7.10),
    (67.0, 12.0, -20.4, 4.70),
    (77.5, 0.9, -9.8, 2.20),
    (81.0, 0.4, -9.5, 1.55),
    (82.8, 0.3, -9.5, 0.00),
])
MOUTH_CORNER = 3.8
JOINTS = (56.0, 77.5, 81.0)       # body | rear | tail | caudal fin
AXIS = -4.6                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The snout is a tube, the trunk a lens that
# thins out towards the fins, the stalk of the tail an oval.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (6.0, 0.55, 0.06, 0.93, 0.27, 1.00, 0.54, 0.86, 0.80, 0.48, 0.96),
    (16.0, 0.46, 0.05, 0.84, 0.23, 1.00, 0.50, 0.88, 0.77, 0.48, 0.95),
    (26.0, 0.29, 0.035, 0.69, 0.165, 1.00, 0.44, 0.92, 0.70, 0.52, 0.93),
    (56.0, 0.27, 0.050, 0.68, 0.190, 1.00, 0.46, 0.90, 0.71, 0.46, 0.92),
    (77.5, 0.48, 0.070, 0.88, 0.240, 1.00, 0.50, 0.88, 0.76, 0.48, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STATIONS = (0.0, 1.6, MOUTH_CORNER, 8.5, 13.0, 16.4, 20.6, 26.0, 34.0, 45.0, JOINTS[0], 67.0, JOINTS[1], JOINTS[2], 82.8)
BROW_RINGS = range(3, 7)      # the steep forehead, which has a place of its own on the texture
CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 10, 12, 13
EYE = dict(d=20.7, h=7.6, radius=2.15)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.2 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (259, 2), "anal": (412, 2), "caudal": (446, 137), "pelvic": (262, 208), "pectoral": (340, 206),
          "eye": (392, 204), "jaw": (424, 206), "mouth": (424, 190), "horn": (424, 178), "filament": (262, 200), "brow": (261, 163)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the horns


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Outlines of the fins on the midline. Below the flesh they run on, so that no gap opens at the base.
DORSAL_TOP = at((694, 210), (668, 198), (640, 168), (600, 145), (560, 128), (520, 115), (480, 102), (440, 88), (400, 76), (376, 72.5))
DORSAL_REAR = at((372, 84.5), (410, 95), (440, 110), (470, 131), (495, 153), (515, 172), (530, 195), (535, 215), (533, 240), (525, 270), (505, 310), (480, 365), (470, 393))
DORSAL = np.concatenate([[(34.0, 27.0), (34.0, 30.2)], smooth(DORSAL_TOP)[3:], smooth(DORSAL_REAR), [(77.4, -4.0), (56.0, 14.0)]])
ANAL_FRONT = at((622, 564), (600, 571), (565, 600), (530, 635), (500, 655), (480, 667), (474, 668))
ANAL_REAR = at((471, 660), (478, 620), (490, 570), (497, 540), (494, 510), (485, 480), (474, 450))
ANAL = np.concatenate([smooth(ANAL_FRONT), smooth(ANAL_REAR), [(77.0, -5.0), (52.0, -22.0)]])
LOBE = [(79.0, 5.0), (84.0, 6.8), (90.0, 10.9), (95.5, 15.3), (99.4, 18.7), (100.0, 18.5)]
HOLLOW = [(100.0, 18.5), (97.6, 13.6), (95.5, 8.6), (93.9, 4.0), (93.3, 1.2)]
CAUDAL_EDGE = np.concatenate([smooth(HOLLOW), smooth(HOLLOW)[::-1] * (1, -1)]) + (0, AXIS)
CAUDAL = np.concatenate([smooth(LOBE)[:-1] + (0, AXIS), CAUDAL_EDGE, smooth(LOBE)[-2::-1] * (1, -1) + (0, AXIS)])

# The filament: its middle line and its width, which stays above two texels to the end.
FILAMENT = [(84.6, 59.3, 2.9), (93.0, 61.9, 2.1), (102.0, 62.9, 1.45), (113.0, 61.9, 1.15), (124.0, 58.7, 1.0), (134.0, 53.6, 0.85), (142.5, 46.8, 0.7)]

# Faces of the fins on the midline, each a little larger than what the outline leaves of it. Both parts
# of the dorsal fin meet on the upright line through the joint, about which they turn.
SEAM = JOINTS[0]
DORSAL_1 = [[(34.2, 27.5), (43.0, 30.5), (43.0, 40.8), (34.2, 31.3)],
            [(43.0, 30.5), (SEAM, 20.0), (SEAM, 48.8), (43.0, 40.8)]]
DORSAL_2 = [[(76.6, -3.4), (78.4, -0.6), (70.4, 16.0), (65.0, 8.0)],
            [(65.0, 8.0), (70.4, 16.0), (63.8, 27.4), (SEAM, 20.0)],
            [(SEAM, 20.0), (63.8, 27.4), (63.3, 36.2), (SEAM, 37.0)],
            [(SEAM, 37.0), (63.3, 36.2), (69.0, 44.0), (SEAM, 48.8)],
            [(SEAM, 48.8), (69.0, 44.0), (78.0, 53.2), (70.6, 55.2)],
            [(70.6, 55.2), (78.0, 53.2), (86.6, 58.4), (85.6, 61.4)]]
ANAL_FACES = [[(52.5, -28.0), (66.0, -17.0), (64.2, -39.7), (52.5, -33.9)],
              [(66.0, -17.0), (77.3, -5.0), (78.9, -8.8), (76.2, -21.0)],
              [(66.0, -17.0), (76.2, -21.0), (76.2, -27.4), (64.2, -39.7)],
              [(76.2, -27.4), (81.6, -41.5), (76.0, -48.0), (64.2, -39.7)],
              [(81.6, -41.5), (83.4, -49.0), (82.2, -50.4), (76.0, -48.0)]]
HALF_TAIL = [[(79.2, 0.0), (79.2, 5.4), (89.4, 10.8), (93.9, 0.0)], [(89.4, 10.8), (100.3, 19.3), (97.4, 11.6), (93.9, 0.0)]]
CAUDAL_FACES = [[(d, AXIS + s * h) for d, h in face] for s in (1, -1) for face in HALF_TAIL]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the tip of the snout."""
    return -1.0 - np.asarray(d) * 1.3 / MOUTH_CORNER


def rounded(ring, d, sweep=1.0):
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
    # the throat falls away steeply below the snout, and the white face with it
    body[4][:, 2] += (0.0, 0.0, 0.0, 0.0, 0.2, 0.7, 1.0)
    body[5][:, 2] += (0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.4)
    body[-1][:, 2] += (-0.9, -0.3, 0.0, 0.1, 0.0, -0.3, -0.9)      # the flesh of the tail ends in a round edge on the fin
    return body


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right paired fins: origin, direction of the fin, direction across it, outline and faces in that plane.
def plane(origin, along, across):
    along = unit(along)
    return np.array(origin, float), along, unit(np.cross(np.cross(along, across), along))


PECTORAL = plane((7.35, -6.2, z(25.6)), [0.52, 0.10, 0.85], [0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.5, 1.7), (3.0, 3.6), (7.5, 5.7), (10.8, 6.4), (12.5, 5.3), (12.6, 2.9), (11.0, 0.2), (8.0, -1.9), (4.0, -2.5), (-1.5, -1.9)]
PECTORAL_FACES = [[(-1.6, -2.4), (-1.6, 2.2), (6.4, 5.8), (6.4, -2.7)], [(6.4, -2.7), (6.4, 5.8), (11.6, 7.0), (13.4, 0.6)]]
PELVIC = plane((2.6, -31.4, z(37.6)), [0.13, -0.52, 0.85], [0.42, 0.85, 0.50])
PELVIC_OUTLINE = [(-1.5, 2.4), (4.0, 2.7), (10.0, 2.0), (16.0, 0.7), (22.4, -1.6), (22.2, -2.0), (14.0, -1.7), (6.0, -2.3), (-1.5, -2.6)]
PELVIC_FACES = [[(-1.6, -2.9), (-1.6, 2.8), (9.0, 2.7), (9.0, -2.3)], [(9.0, -2.3), (9.0, 2.7), (22.9, -1.2), (22.5, -2.4)]]


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture. A whole number of texels, so that all parts
    of the midline and the skin share one grid and a bar keeps its edge from one to the next."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def brow_uvs(loft, i, k):
    """Texture of the forehead's upper facets, unrolled along its slope: seen from the side it is so
    steep that the edges of its stripes would come out jagged from in front."""
    ridge = np.array([ring[0, 1:] for ring in loft.rings])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ridge, axis=0), axis=1))])

    def spot(j, m):
        across = np.linalg.norm(np.diff(loft.rings[j][:m + 1, :2], axis=0), axis=1).sum()
        return np.array(LAYOUT["brow"]) + np.array([way[j] - way[BROW_RINGS[0]], across]) * DENSITY
    return [spot(i, k), spot(i + 1, k), spot(i + 1, k + 1), spot(i, k + 1)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.unseen = Mesh()       # faces that are only painted
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(38)))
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
        if i in BROW_RINGS and k < 2:
            mesh.add(points, brow_uvs(loft, i, k), inside=axis(points), island="brow", attrs=attrs, mirrored=side < 0)
            mesh = model.unseen             # from afar the plain skin is shown there
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip, one face for each side and one between them.
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [loft.flat[0][j] + corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[3], tip[3] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.92, range(POINTS)), (FIRST_TAIL, tail, 0.72, (0, 2, 3, 4, 6)), (FIRST_CAUDAL, caudal, 0.70, (0, 3, 6))):
        chosen = list(chosen)
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little beyond the upper lip.
    def jaw_ring(d, scale=1.0, forward=0.0):
        return rounded([p - np.array((0, 0.05, forward)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0, 0.95), jaw_ring(MOUTH_CORNER, 1.01, -0.3)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -2.2, z(2)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    jaw.add([front[0], front[0] * flip, front[2] * flip, front[2]], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 2, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The two small horns in front of the eyes that gave the species its name.
    for side in (1, -1):
        point = np.array((2.7, 13.3, z(13.7)))
        foot = [np.array(p) for p in ((3.1, 9.6, z(16.6)), (0.8, 10.9, z(15.6)), (2.6, 12.8, z(18.4)))]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * (side, 1, 1) for p in (foot[a], foot[b], point)], patch("horn", 3), inside=np.mean([*foot, point], axis=0) * (side, 1, 1), island="horn")

    eye = add_eyes(body)

    # Fins on the midline.
    def flat_part(mesh, name, faces, every=None):
        start = corner_of(name, every or faces)
        for face in faces:
            mesh.add([(0, h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", DORSAL_1, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", DORSAL_2, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("anal_fin"), "anal", ANAL_FACES)
    flat_part(caudal, "caudal", CAUDAL_FACES)

    # The filament is cut out by its faces, not by the alpha of the texture, so its edges cannot flicker.
    line = np.array(FILAMENT)
    slope = np.gradient(line[:, :2], axis=0)
    across = np.stack([-slope[:, 1], slope[:, 0]], axis=1) / np.linalg.norm(slope, axis=1)[:, None] * line[:, 2:] / 2
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))])
    x, y = LAYOUT["filament"]
    for i in range(len(line) - 1):      # an upright and a level ribbon, so that it is seen from everywhere
        for level in (False, True):
            points, uvs = [], []
            for j, s in ((i, 1), (i + 1, 1), (i + 1, -1), (i, -1)):
                d, h = line[j, :2] + (0 if level else s * across[j])
                points.append((s * min(line[j, 2], 1.1 * j) / 2 if level else 0, h, z(d)))
                uvs.append((x + way[j] * 2, y + 3.5 if level else y + 1.5 - s * 1.2))
            model.mesh("dorsal_fin_2").add(points, uvs, outward=(0, 1, 0) if level else (-1, 0, 0), island="filament", attrs=[(way[i], 0)] * 4)

    # Paired fins.
    for name, (origin, along, across), faces in (("pectoral", PECTORAL, PECTORAL_FACES), ("pelvic", PELVIC, PELVIC_FACES)):
        start = corner_of(name, faces)
        for side in ("right", "left"):
            turn = np.array((-1 if side == "left" else 1, 1, 1))
            for face in faces:
                model.mesh(f"{name}_{side}").add([(origin + p * along + q * across) * turn for p, q in face], [start + (p * DENSITY, -q * DENSITY) for p, q in face],
                                                 outward=(turn[0], 0.2, 0), island=name, attrs=face, mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
    return to_size(model)


def to_size(model):
    """From percent of the length, counted from the snout, to the units of the game."""
    place = lambda p: (p[0] * UNIT, (p[1] + SNOUT) * UNIT, p[2] * UNIT)
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values(), model.unseen) for face in mesh.faces}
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
    around = [on_skin(body, EYE["d"] + 1.6 * np.cos(a), EYE["h"] + 1.6 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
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

    foot, dome = circle(1.15, -0.30), circle(0.74, 0.62)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so white and yellow are as
# bright as they can be; their shades are bluish and golden, never grey.

BLACK = (21, 19, 27)
WHITE = (250, 251, 254)
SHADE = (208, 222, 242)         # white turned away from the light
PALE = (186, 220, 252)          # the bluish lines and edges
YELLOW = (255, 226, 30)
GOLD = (246, 192, 14)
ORANGE = (255, 168, 8)

BAR_1 = np.concatenate([at((655, 176), (668, 198), (690, 230), (703, 270), (712, 310), (715, 340), (712, 370), (705, 400), (698, 430), (695, 460), (690, 490), (682, 514),
                           (670, 532), (658, 552), (654, 600)), at((700, 640), (860, 560), (803, 455), (807, 430), (806, 400), (799, 370), (792, 342), (789, 322), (793, 300), (800, 285), (800, 150))])
BAR_2_FRONT = at((497, 151), (530, 160), (560, 172), (585, 189), (597, 208), (601, 238), (597, 280), (588, 320), (578, 360), (572, 400), (569, 440), (568, 480), (571, 520),
                 (574, 550), (565, 580), (545, 610), (520, 635), (497, 652), (470, 668))
BAR_2_REAR = at((497, 151), (520, 163), (540, 185), (552, 215), (550, 248), (540, 280), (524, 320), (510, 360), (503, 395), (500, 430), (495, 460), (492, 480),
                (496, 510), (500, 535), (492, 575), (484, 610), (476, 645), (466, 675))
BAR_2 = np.concatenate([smooth(BAR_2_FRONT), smooth(BAR_2_REAR)[::-1]])
BEHIND = np.concatenate([smooth(BAR_2_REAR), at((300, 700), (300, 300), (380, 86), (440, 111), (478, 138))])         # yellow: the hind edge of the fins and the stalk
LINE_2 = smooth(at((543, 285), (531, 310), (518, 350), (512, 385), (508, 420), (502, 450), (496, 478), (499, 505), (500, 535)))
YELLOW_FIELD = at((560, 205), (610, 200), (640, 212), (665, 245), (682, 290), (696, 330), (693, 375), (681, 410), (675, 445), (662, 475), (642, 500), (600, 512), (540, 512))
GILL_LINE = smooth(at((780, 411), (787, 424), (790, 441), (787, 460), (778, 480), (762, 500)))
CROWN = smooth(at((746, 243), (757, 260), (770, 280), (780, 297), (783, 309)))              # the white V on the forehead
BROW = smooth(at((800, 288), (793, 297), (791, 312), (788, 332)))                            # and the line across, over the eyes
SADDLE = at((812, 338), (832, 345), (850, 347), (849, 359), (843, 376), (836, 391), (830, 381), (826, 364))
SNOUT_TOP = at((812, 320), (840, 341), (852, 343), (890, 342), (886, 354), (876, 354), (862, 357), (852, 368), (846, 374), (849, 359))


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


def pattern(d, h):
    """The colours of the trunk and of the fins on its midline."""
    colour = np.broadcast_to(np.array(WHITE, float), (*np.shape(d), 3))
    distance, _ = polyline_distance(d, h, YELLOW_FIELD)
    field = np.where(inside(d, h, YELLOW_FIELD), 0.5 + distance / 5.0, 0.5 - distance / 5.0)
    colour = mix(colour, YELLOW, np.clip(field, 0, 1))
    behind = inside(d, h, BEHIND)
    colour = np.where(behind[..., None], YELLOW, colour)
    colour = np.where((inside(d, h, BAR_2) | inside(d, h, BAR_1))[..., None], BLACK, colour)
    return stroke(colour, PALE, d, h, LINE_2, 0.36)


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = pattern(d, h)
    bright = colour.sum(axis=-1) > 300
    yellow = bright & (colour[..., 2] < 150)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    low = step(0.60, 0.98, t)
    ridge = step(0.22, 0.02, t)
    shaded = mix(colour, np.where(yellow[..., None], GOLD, SHADE), (0.70 * low + 0.45 * ridge * (d < 36)) * bright)
    shaded = np.where(bright[..., None], shaded * (0.985 + 0.03 * noise(d * 0.5, h * 0.5, 4))[..., None], shaded)
    # The black is a deep brown-blue that shows the bones beneath: the bulge of the cheek, the gill cover.
    glow = 13 * np.exp(-((t - 0.34) / 0.16) ** 2) + 5 * (noise(d * 0.35, h * 0.35, 9) - 0.5)
    shaded = np.where(bright[..., None], shaded, shaded + glow[..., None] * (0.85, 0.88, 1.10))
    edge = smooth(at((775, 345), (757, 365), (745, 392), (748, 420), (762, 455), (775, 478)))
    distance, _ = polyline_distance(d, h, edge)
    cover = step(1.6, 0.4, distance) * (d < 34) * ~bright
    front = d < np.interp(-h, -edge[:, 1], edge[:, 0])
    shaded += (cover * np.where(front, 15, -9))[..., None]
    return np.where((d < 24.5)[..., None], paint_head(shaded, x, h, d, k, t), shaded)


def paint_head(colour, x, h, d, k, t):
    face = colour.sum(axis=-1) > 500        # what is white here lies in front of the first bar
    white = ramp(t, [0.0, 0.35, 0.7, 1.0], [(238, 243, 252), WHITE, (240, 245, 253), (212, 224, 242)])
    colour = np.where(face[..., None], white, colour)
    # cheekbone and the bend from the face into the snout
    colour = mix(colour, SHADE, 0.55 * face * step(2.2, 0.6, polyline_distance(d, h, at((807, 398), (830, 396), (850, 386)))[0]))
    # the black stripe over the middle of the forehead widens to a cap on the snout
    half = np.interp(d, [0, 8, 13, 16.5, 17.5], [0.60, 0.42, 0.30, 0.30, 0.0]) * half_width(d)
    colour = np.where(((x < half) & (t < 0.5) & (d < 17.5))[..., None], BLACK, colour)
    colour = np.where(inside(d, h, SNOUT_TOP)[..., None], BLACK, colour)
    # the orange saddle in its black frame
    saddle = inside(d, h, SADDLE)
    distance, _ = polyline_distance(d, h, np.concatenate([SADDLE, SADDLE[:1]]))
    colour = np.where((~saddle & (distance < 0.62) & (k > 0.35))[..., None], BLACK, colour)
    colour = np.where((saddle & (x > 0.20 * half_width(d)))[..., None], ramp(h, [-6, 2], [(255, 146, 6), (255, 184, 14)]), colour)
    # forehead: an olive field between the horns and the white V above them
    crown = (d > np.interp(-h, -CROWN[::-1][::-1, 1], CROWN[:, 0]) - 6) & (h > 11) & (h < 22) & (d < np.interp(h, CROWN[::-1, 1], CROWN[::-1, 0])) & (d > 16.2)
    colour = np.where(crown[..., None], (50, 45, 32), colour)
    colour = stroke(colour, WHITE, d, h, CROWN, 0.36)
    colour = stroke(colour, WHITE, d, h, BROW, 0.36)
    # dark hollow around the eye, thin pale line behind the throat
    colour = stroke(colour, PALE, d, h, GILL_LINE, 0.30, 0.9)
    # lips
    colour = mix(colour, (96, 84, 100), 0.7 * (d < MOUTH_CORNER + 0.4) * (h < mouth(d) + 0.35) * (h > mouth(d) - 0.35))
    return colour


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = np.broadcast_to(np.array((30, 28, 40), float), (*np.shape(d), 3))
    return mix(colour, (222, 226, 238), step(1.5, 1.0, d) * step(1.3, 0.8, k))     # the pale lower lip


def paint_eye(attrs):
    """A dark eye in a black bar: only a thin bronze ring and a highlight tell it from the skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(44, 38, 46), (34, 30, 39)])
    colour = np.where((radius < 0.74)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(138, 112, 84), (98, 78, 62)]), colour)
    colour = np.where((radius <= 0.58)[..., None], (8, 7, 13), colour)
    colour = np.where((radius > 0.98)[..., None], (27, 25, 33), colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.55)) < 0.24)[..., None], (236, 238, 244), colour)


def streaks(d, h, line, width):
    """Rays that run beside a line: -1..1 across each."""
    distance, _ = polyline_distance(d, h, line)
    return np.cos(2 * np.pi * distance / width)


def paint_dorsal(d, h):
    colour = pattern(d, h)
    white = colour[..., 2] > 200
    yellow = ~white & (colour[..., 0] > 200)
    top_edge, rear_edge = smooth(DORSAL_TOP), smooth(DORSAL_REAR)
    colour = np.where(white[..., None], mix(colour, SHADE, 0.45 + 0.35 * streaks(d, h, top_edge, 1.9)), colour)
    # yellow runs out into the white along the hind edge
    hind, _ = polyline_distance(d, h, rear_edge)
    colour = mix(colour, (252, 236, 120), 0.7 * white * step(1.8, 0.4, hind) * step(80, 72, d) * (d > 62))
    colour = np.where((yellow & (d > 58))[..., None], mix(colour, GOLD, 0.35 + 0.25 * np.cos(2 * np.pi * (h - 0.4 * d) / 1.7)), colour)
    # a dark hairline inside the pale hind margin
    margin = (h < 44) & (h > 0.5)
    colour = mix(colour, (120, 96, 20), 0.55 * margin * step(0.95, 0.55, hind))
    colour = mix(colour, (232, 240, 226), 0.90 * margin * step(0.52, 0.32, hind))
    return colour, inside(d, h, DORSAL)


def paint_anal(d, h):
    colour = pattern(d, h)
    white = colour[..., 2] > 200
    hind, _ = polyline_distance(d, h, smooth(ANAL_REAR))
    colour = np.where((white & (d < 80))[..., None], mix(colour, SHADE, 0.55 + 0.30 * streaks(d, h, smooth(ANAL_FRONT), 1.9)), colour)
    colour = mix(colour, PALE, step(np.interp(h, [-46, -34, -30], [0.75, 0.95, 0.65]) + 0.2, np.interp(h, [-46, -34, -30], [0.75, 0.95, 0.65]) - 0.2, hind))
    return colour, inside(d, h, ANAL)


def paint_caudal(d, h):
    colour = np.broadcast_to(np.array(BLACK, float), (*np.shape(d), 3)) + (7 * np.cos(2 * np.pi * np.arctan2(h - AXIS, d - 70) / 0.075))[..., None]
    root = smooth([(82.2, 2.2), (83.3, -0.8), (83.2, AXIS), (83.5, -8.2), (85.2, -12.4)])
    front = d < np.interp(-h, -root[:, 1], root[:, 0])
    colour = np.where(front[..., None], YELLOW, colour)
    colour = stroke(colour, WHITE, d, h, root, 0.40)
    edge, _ = polyline_distance(d, h, CAUDAL_EDGE)
    wide = np.interp(np.abs(h - AXIS), [0, 12, 18], [2.0, 1.7, 0.9])
    colour = mix(colour, PALE, step(wide + 0.17, wide - 0.17, edge))
    colour = mix(colour, WHITE, 0.6 * step(wide * 0.45, wide * 0.30, edge))
    return colour, inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life. Here a dark veil a little lighter than the bar behind it, with pale rays."""
    angle = np.arctan2(q - 0.0, p + 5.0)
    rays = np.cos(2 * np.pi * angle / 0.085)
    colour = ramp(p, [0, 4, 14], [(48, 48, 60), (78, 83, 100), (112, 120, 140)])
    colour = colour + (12 * rays * step(1, 6, p))[..., None]
    edge, _ = polyline_distance(p, q, PECTORAL_OUTLINE[:4])
    return mix(colour, (150, 160, 180), 0.6 * step(0.7, 0.3, edge)), inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Black, with a white hind edge."""
    colour = np.broadcast_to(np.array(BLACK, float), (*np.shape(p), 3)) + (6 * np.cos(2 * np.pi * (q + 0.05 * p) / 1.5))[..., None]
    edge, _ = polyline_distance(p, q, smooth(PELVIC_OUTLINE[1:5]))
    return mix(colour, PALE, step(0.62, 0.40, edge) * step(2.0, 4.0, p)), inside(p, q, np.concatenate([PELVIC_OUTLINE[:1], smooth(PELVIC_OUTLINE[1:5]), PELVIC_OUTLINE[5:]]))


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("brow", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces + model.unseen.faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (150, 104, 108)), ("horn", (32, 29, 36))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["filament"]
    long = int(2 * sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(FILAMENT, FILAMENT[1:]))) + 2
    colour[y:y + 4, x:x + long], alpha[y:y + 4, x:x + long] = np.array([WHITE, WHITE, (232, 239, 250), (186, 194, 208)])[:, None], True      # the last row is for the level ribbon, which catches the most light
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("dorsal", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering before a crevice: the pectoral fins scull, the disc hangs still and only nods a little.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 0.9, 50), ("tail", 2.6, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 20 * animkit.sine(phase, 5, l)), s * 10 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * (-2 + 2 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.2 * animkit.sine(phase, 1, 150), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.4 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The disc stays stiff, the stalk and the fin of the tail do the
    # work, the pectoral fins row along, and the filament sways once while the tail beats twice.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -0.8, 0), ("rear", 1.8, 40), ("tail", 9.0, 100), ("caudal_fin", 14.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 15 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 3))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 120), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from the rear body on. The dorsal fin cannot fold, it leans back a little.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 45), ("tail", 16.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 4, sign * 4))
    dart.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
    dart.rotate("dorsal_fin_2", lambda phase: (-3, -4.0 * animkit.sine(phase, 1, 45), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered so
    # that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -SNOUT * UNIT + 0.29 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
    count = paintkit.coverage(model.faces() + model.unseen.faces, WIDTH, HEIGHT)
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
