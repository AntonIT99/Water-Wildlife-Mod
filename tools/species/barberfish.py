"""Barberfish, or blacknosed butterflyfish (Johnrandallia nigrirostris): model, texture and animations.

    python tools/species/barberfish.py            writes the three asset files
    python tools/species/barberfish.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the
end of the tail. Everything below is in percent of that length: `d` behind the tip of the snout, `h`
above it. Outline and markings were measured on the photograph of a living fish exactly from the side,
turned until the middle of the tail lay 5 % higher than the snout, and compared with three others.
That fish was a slender one, 54 % of its length deep; `lift` brings it to the 58 % of the others.

The black band runs over the back, the dorsal fin and the tail stalk, so one function of (d, h) paints
them all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "barberfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.2       # texels per percent of the length
EYE_DENSITY = 4.4
UNIT = 0.024        # units of the game per percent
SNOUT = 25.0        # height of the snout above the ground: the pelvic fins just clear it


def z(d):
    return np.asarray(d, float) - 50.0


def lift(points):
    """From the slender fish that was measured to one of usual depth: only back and belly move."""
    p = np.array(points, float)
    h = p[..., 1]
    p[..., 1] = h * (1 + 0.06 * step(8, 30, h) + 0.08 * step(-6, -16, h))
    return p


# The flesh: height of back and belly, half width. Up to the shoulder it is the outline of the fish. Further
# back it thins out into the scaled bases of the fins, whose sheets carry its outline on.
MEASURED = np.array([
    (0.0, 1.2, -1.5, 0.95),
    (1.1, 2.0, -2.1, 1.50),
    (3.2, 3.9, -3.0, 2.20),
    (6.3, 6.2, -3.9, 2.95),
    (8.0, 10.0, -4.9, 3.55),
    (10.0, 13.8, -6.6, 4.15),
    (12.0, 17.2, -7.7, 4.65),
    (14.0, 21.9, -8.6, 5.10),
    (16.0, 25.4, -9.4, 5.50),
    (18.0, 28.1, -10.2, 5.85),
    (20.0, 30.5, -10.7, 6.25),
    (23.0, 33.2, -11.8, 6.70),
    (26.0, 34.9, -12.9, 7.10),
    (31.0, 36.2, -14.6, 7.60),
    (37.0, 36.6, -16.0, 7.75),
    (45.0, 35.9, -16.7, 7.40),
    (53.0, 33.6, -16.4, 6.50),
    (62.5, 28.3, -13.6, 5.10),
    (71.0, 19.6, -7.6, 3.60),
    (79.0, 10.0, 0.2, 2.00),
    (82.0, 9.7, 0.2, 1.60),
    (84.5, 9.8, 0.0, 1.30),
    (86.3, 9.4, 0.4, 0.00),
])
OUTLINE = Profile(("top", "bot", "w"), np.column_stack([MEASURED[:, 0], lift(MEASURED[:, [0, 1]])[:, 1], lift(MEASURED[:, [0, 2]])[:, 1], MEASURED[:, 3]]))
MOUTH_CORNER = 3.2
JOINTS = (62.5, 79.6, 84.5)       # body | rear | tail | caudal fin; the first lies between two texels
AXIS = 5.0                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. The snout is a blunt cone, the forehead a narrow keel,
# the trunk a lens; behind it back and belly run out hollow, so that they pass into the sheets of the fins.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (3.2, 0.60, 0.08, 0.94, 0.28, 1.00, 0.56, 0.86, 0.80, 0.48, 0.96),
    (10.0, 0.46, 0.05, 0.86, 0.24, 1.00, 0.52, 0.90, 0.79, 0.50, 0.95),
    (18.0, 0.33, 0.045, 0.75, 0.20, 1.00, 0.55, 0.92, 0.78, 0.52, 0.945),
    (32.0, 0.27, 0.042, 0.70, 0.18, 1.00, 0.50, 0.92, 0.760, 0.52, 0.94),
    (43.0, 0.20, 0.045, 0.63, 0.19, 1.00, 0.49, 0.89, 0.750, 0.42, 0.93),
    (53.0, 0.14, 0.050, 0.56, 0.20, 1.00, 0.48, 0.80, 0.75, 0.27, 0.93),
    (62.5, 0.12, 0.060, 0.52, 0.21, 1.00, 0.48, 0.68, 0.76, 0.15, 0.93),
    (71.0, 0.14, 0.070, 0.56, 0.23, 1.00, 0.50, 0.66, 0.76, 0.14, 0.92),
    (79.6, 0.42, 0.070, 0.86, 0.250, 1.00, 0.50, 0.88, 0.75, 0.44, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 7, 12, 14, 15
EYE = dict(d=12.7, h=4.3, radius=3.75)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.17 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_1": (284, 2), "caudal": (422, 2), "dorsal_2": (284, 72), "anal": (358, 114), "pectoral": (284, 200), "pelvic": (362, 200),
          "eye": (468, 114), "jaw": (468, 164), "mouth": (488, 164), "gills": (498, 164)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the edge of the gill cover


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# Edges of the fins on the midline, and their whole outlines, which run on below the flesh. The spines of the
# dorsal fin stand half raised: (tip, notch behind it) of each, then the round edge of the soft part.
SPINES = [((26.6, 39.2), (27.5, 37.7)), ((31.0, 42.6), (32.2, 40.3)), ((35.8, 44.6), (37.0, 42.0)), ((40.6, 44.9), (41.7, 42.5)), ((45.2, 44.2), (46.2, 42.2)),
          ((49.6, 43.2), (50.5, 41.5)), ((53.8, 42.0), (54.6, 40.6)), ((57.6, 40.8), (58.3, 39.7)), ((61.0, 39.7), (61.6, 38.9))]
SOFT_DORSAL = smooth([(61.6, 38.9), (64.5, 38.3), (68, 37.0), (72, 34.8), (75, 32.2), (78, 28.6), (80.5, 24.6), (82.4, 19.8), (82.9, 15.8), (82.0, 12.4), (80.6, 10.3), (78.0, 8.8)], rounds=1)
DORSAL_EDGE = np.concatenate([[(22.4, 34.6)], np.reshape(SPINES, (-1, 2))[:-1], SOFT_DORSAL])
DORSAL = np.concatenate([DORSAL_EDGE, [(70.0, 16.0), (62.0, 24.0), (45.0, 33.0), (22.4, 30.0)]])
ANAL_SPINES = [(57.0, -19.4), (60.4, -21.0), (61.2, -19.9), (65.0, -21.9), (65.8, -20.5), (70.0, -21.7), (70.8, -20.3)]
SOFT_ANAL = smooth([(70.8, -20.3), (74, -19.4), (77.5, -18.0), (80.5, -15.6), (83, -12.4), (84.5, -8.8), (84.6, -5.4), (83.4, -2.4), (81.4, -0.4), (79.0, 0.6)], rounds=1)
ANAL_EDGE = np.concatenate([[(53.5, -17.4)], ANAL_SPINES[:-1], SOFT_ANAL])
ANAL = np.concatenate([ANAL_EDGE, [(70.0, -5.0), (53.5, -14.0)]])
CAUDAL_EDGE = smooth([(97.0, 20.6), (98.1, 16.5), (98.95, 12.0), (99.7, 8.0), (100.0, 5.0), (99.5, 0.5), (98.4, -4.5), (97.2, -9.8)], rounds=1)
CAUDAL = np.concatenate([[(82.0, 9.0), (85.0, 10.8), (88.5, 13.6), (92.5, 17.0), (96.2, 20.4)], CAUDAL_EDGE, [(96.2, -9.7), (92.5, -6.4), (88.0, -2.5), (85.0, -0.4), (82.0, 0.8)]])

# Faces of these fins, each a little larger than what the outline leaves of it. Both parts of the dorsal
# fin meet on the upright line through the joint, about which they turn. The front one runs on for five
# more texels, which both show alike, so that no slit opens when the spines are laid back.
SEAM = JOINTS[0]
SHARED = SEAM + 1.5625
DORSAL_1 = [[(22.2, 32.0), (32.0, 35.0), (32.0, 44.2), (25.3, 39.7)],
            [(32.0, 35.0), (42.0, 35.0), (42.0, 45.6), (32.0, 44.2)],
            [(42.0, 35.0), (52.0, 32.0), (52.0, 43.3), (42.0, 45.6)],
            [(52.0, 32.0), (SHARED, 24.5), (SHARED, 39.8), (52.0, 43.3)]]
DORSAL_2 = [[(SEAM, 26.0), (71.0, 17.0), (72.5, 35.7), (SEAM, 39.9)],
            [(71.0, 17.0), (78.5, 7.5), (80.8, 26.0), (72.5, 35.7)],
            [(78.5, 7.5), (80.8, 26.0), (83.7, 18.5), (83.4, 13.0)],
            [(78.5, 7.5), (83.4, 13.0), (81.3, 9.0)]]
ANAL_FACES = [[(53.4, -14.5), (71.0, -5.0), (71.0, -22.5), (58.5, -21.9)],
              [(71.0, -5.0), (79.0, 1.6), (80.5, -16.7), (71.0, -22.5)],
              [(79.0, 1.6), (80.5, -16.7), (85.3, -9.4), (85.3, -4.8)],
              [(79.0, 1.6), (85.3, -4.8), (82.4, 0.4)]]
CAUDAL_FACES = [[(83.0, 5.0), (83.0, 10.2), (97.0, 21.9), (100.5, 5.0)], [(83.0, 5.0), (83.0, -0.4), (96.9, -11.2), (100.5, 5.0)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth low at the tip of the snout."""
    return -0.45 - np.asarray(d) * 1.0 / MOUTH_CORNER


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


# Hind edge of the gill cover, along which the black bar runs: half width, height and length of its ring.
GILL = [(0.0, float(top(23.0)), 23.0), (2.2, 33.2, 23.0), (5.2, 24.8, 22.8), (7.0, 10.8, 23.2), (7.35, 1.2, 28.7), (5.6, -5.4, 25.2), (0.0, float(bot(19.4)), 19.4)]
STEP = np.array([0.0, 0.0, 0.0, 0.0, 0.95, 0.65, 0.0])      # how far it stands out from the shoulder


def rings():
    corner = section(MOUTH_CORNER)
    corner[:WIDEST] = snout(MOUTH_CORNER)[:WIDEST]
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill = np.array([(x, h, z(d)) for x, h, d in GILL])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    fork = section(86.3)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (-1.0, -0.4, 0.2, 0.4, 0.2, -0.4, -1.0)      # the flesh of the tail ends in a round edge on the fin
    return [
        snout(0.0),
        snout(1.1),
        corner,
        section([6.4, 6.4, 6.5, 6.6, 6.5, 6.3, 6.1]),
        section([10.0, 10.0, 9.9, 9.7, 9.5, 9.2, 8.8]),
        section([14.0, 14.0, 13.9, 13.6, 13.2, 12.4, 11.6]),
        section([18.0, 18.1, 18.2, 18.0, 17.6, 16.0, 14.4]),
        gill,
        shoulder,
        section([31.5, 31.6, 32.0, 33.5, 35.0, 31.0, 27.0]),
        section([42.5, 42.5, 42.5, 43.0, 43.0, 42.0, 40.0]),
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


PECTORAL = plane((6.7, -2.2, z(31.6)), [0.50, 0.34, 0.86], [-0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.5, 2.1), (4.0, 3.2), (10.0, 4.2), (16.0, 4.6), (19.4, 4.3), (20.2, 3.0), (18.4, 0.4), (15.0, -2.0), (10.5, -4.0), (5.5, -4.1), (2.0, -3.1), (-1.5, -2.1)]
PECTORAL_FACES = [[(-1.6, -2.5), (-1.6, 2.5), (9.0, 4.9), (9.0, -4.8)], [(9.0, -4.8), (9.0, 4.9), (20.6, 5.1), (20.6, -0.2)]]
PELVIC = plane((2.3, -15.2, z(34.0)), [0.12, -0.28, 0.95], [0.45, 0.85, 0.27])
PELVIC_OUTLINE = [(-1.6, 1.4), (4.0, 2.7), (9.0, 3.2), (14.0, 2.8), (18.0, 1.0), (20.8, -1.7), (20.4, -2.2), (14.0, -2.6), (7.0, -2.1), (-1.6, -0.5)]
PELVIC_FACES = [[(-1.7, -0.9), (-1.7, 2.0), (9.0, 3.5), (9.0, -2.9)], [(9.0, -2.9), (9.0, 3.5), (15.5, 3.0), (21.2, -2.6)]]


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
    deep = hinge[3] * 0.35 + hinge[5] * 0.65       # not down to the chin, where it would show below the jaw
    body.add([hinge[3], hinge[3] * flip, deep * flip, deep], patch("mouth"), outward=(0, 0, -1), island="mouth")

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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.02)
    # The lower jaw seen from afar borrows the skin behind the mouth, which is black here: it gets the white of the jaw.
    white = chin.flat[0][1] * 0.6 + chin.flat[1][1] * 0.4 + chin_corner
    for face in model.far["body"].faces:
        _, h, along = np.mean(face.points, axis=0)
        if max(p[2] for p in face.points) < z(MOUTH_CORNER) + 0.1 and h < mouth(along + 50):
            face.uvs = [tuple(white)] * len(face.uvs)
    # A few faces close the lips in front, so that nobody looks through them.
    lips = {tuple(np.round(p, 5)) for face in model.far["body"].faces for p in face.points if p[0] >= 0 and abs(p[2] - z(0) - 0.8 * p[0] / half_width(0)) < 1e-3}
    lips = [np.array(p) for p in sorted(lips, key=lambda p: -p[1])]
    for upper, lower in zip(lips, lips[1:]):
        model.far["body"].add([upper, lower, lower * flip, upper * flip], [white] * 4, outward=(0, 0, -1), island="skin", mirrored=True)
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
# Texture. The game halves the light on a flank that faces east or west, so the pale colours are as bright as
# they can be, and black is a warm dark brown that still shows the form.

LEMON = (252, 224, 84)
CREAM = (248, 236, 168)
SILVER = (240, 236, 214)
WHITE = (247, 246, 245)
GOLD = (255, 196, 14)
FIN = (252, 226, 40)
INK = (34, 28, 30)
BROWN = (62, 48, 50)            # the patch on the forehead is a little paler than the other marks
SOFT = 0.17     # half a texel: how far an edge is blended to either side

# The black marks, measured from the front to the rear. The muzzle leaves the lips white.
MUZZLE = [(2.0, 1.2), (2.3, 3.6), (4.4, 6.0), (6.6, 7.6), (6.7, 5.0), (7.1, 3.0), (6.5, 1.2), (6.4, 0.0), (7.1, -0.7), (6.4, -1.5), (6.5, -2.8), (5.8, -3.5), (4.6, -3.1), (3.6, -1.7), (2.7, -0.6)]
EYE_PATCH = smooth([(8.0, 7.0), (8.5, 9.6), (9.6, 12.0), (11.4, 12.4), (13.0, 11.2), (14.9, 10.0), (16.2, 8.0), (17.2, 5.6), (17.2, 3.4), (16.0, 1.4), (14.0, 0.4), (12.0, 0.6), (10.0, 1.6), (8.6, 3.2), (8.0, 5.0)], closed=True, rounds=1)
FOREHEAD = lift([(9.5, 16.0), (17.0, 34.0), (23.4, 36.0), (22.6, 33.0), (22.3, 30.0), (21.7, 26.0), (20.7, 21.0), (20.1, 16.5), (19.2, 13.0), (18.6, 10.5), (17.0, 10.3), (15.0, 11.4), (13.0, 13.2), (11.4, 14.6)])
GILL_BAR = [(23.0, 9.6), (23.9, 9.4), (25.2, 8.0), (26.2, 6.0), (27.5, 4.0), (28.9, 2.2), (29.6, 1.0), (28.8, -0.6), (27.4, -1.4), (26.6, -0.2), (26.0, 1.4), (24.9, 3.0), (24.2, 5.2), (24.0, 7.2), (23.0, 8.8)]
GILL_LINE = smooth([(28.2, -0.6), (26.8, -3.0), (25.6, -5.0), (23.8, -7.4), (22.0, -9.4)])
SHOULDER_BAR = [(24.2, 12.4), (25.7, 12.4), (26.3, 10.0), (27.2, 7.2), (27.4, 5.2), (26.5, 6.8), (25.4, 9.0), (25.3, 11.2)]
AXIL_BAR = [(28.4, -1.2), (31.0, -1.3), (31.2, -3.2), (33.6, -4.6), (35.9, -6.8), (35.0, -7.2), (31.8, -5.2), (29.6, -4.6), (28.8, -2.8)]
BAND = lift([(35.0, 37.3), (40, 35.2), (45, 32.6), (50, 29.7), (55, 27.0), (60, 23.7), (64, 20.3), (67, 17.3), (69, 14.5), (72, 10.7), (75, 7.5), (77, 5.0), (78.8, 1.4), (79.6, -0.8), (84.6, -0.8), (86.3, 1.5), (87.0, 5.0),
             (86.3, 8.4), (84.8, 11.0), (79.9, 10.6), (79.9, 13.0), (79.3, 16.0), (78.0, 18.4), (76.2, 20.6), (74.5, 23.1), (72, 26.1), (68.5, 29.2), (65, 31.4), (60, 33.4), (55, 34.9), (50, 35.8), (45, 36.7), (40, 37.3)])
LATERAL = smooth(lift([(24.6, 13.6), (27.0, 16.8), (30.0, 20.0), (34.0, 22.8), (40.0, 24.2), (48.0, 24.1), (54.0, 22.7), (60.0, 19.4), (66.0, 14.6), (71.0, 9.0), (75.0, 4.6)]))
PREOPERCLE = smooth([(19.4, 7.0), (19.9, 2.0), (20.2, -2.0), (21.0, -5.6), (21.4, -7.6), (20.0, -8.8), (17.0, -8.7)])


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def depth_in(d, h, polygon):
    """How deep a place lies within a polygon; negative outside."""
    polygon = np.asarray(polygon, float)
    distance, _ = polyline_distance(d, h, np.concatenate([polygon, polygon[:1]]))
    return np.where(inside(d, h, polygon), distance, -distance)


def mark(colour, tone, d, h, polygon, strength=1.0):
    """Fills a polygon, its edge blended over half a texel to either side."""
    return mix(colour, tone, strength * step(-SOFT, SOFT, depth_in(d, h, polygon)))


def stroke(colour, tone, d, h, line, half, strength=1.0):
    """A line whose edges are blended over half a texel to either side."""
    distance, _ = polyline_distance(d, h, line)
    return mix(colour, tone, strength * step(half + SOFT, half - SOFT, distance))


def scales(d, h, long=1.9, high=1.9):
    """0..1: bright in the middle of each scale; the rows run obliquely, as on the fish."""
    a, b = (d + 0.45 * h) / long, (h - 0.25 * d) / high
    return 0.5 + 0.25 * (np.cos(2 * np.pi * a) + np.cos(2 * np.pi * b))


def trunk(d, h):
    """Lemon above, cream on the flank, silvery towards the breast; the bases of the fins are yellower."""
    colour = ramp(h, [-20, -8, 6, 22, 38], [(251, 228, 112), (250, 234, 146), (251, 231, 124), (253, 226, 88), (254, 220, 66)])
    colour = mix(colour, LEMON, 0.75 * step(52, 76, d) * step(14, -4, h))
    colour = mix(colour, SILVER, 0.85 * step(38, 28, d) * step(-1, -8, h))
    colour = mix(colour, FIN, step(83, 85, d))
    dots = scales(d, h) * step(80, 66, d)
    colour = mix(colour, (255, 249, 208), 0.42 * dots)
    colour = colour * (1 - 0.075 * (1 - scales(d, h)) * step(82, 70, d))[..., None]
    return colour * (0.985 + 0.03 * noise(d * 0.5, h * 0.5, 4))[..., None]


def pattern(d, h):
    """The colours of the trunk and of the bases of the fins."""
    colour = trunk(d, h)
    # the lateral line is a golden arch, brownish where it starts at the shoulder
    distance, along = polyline_distance(d, h, LATERAL)
    colour = mix(colour, (250, 200, 30), 0.85 * step(0.75, 0.30, distance) * step(1.0, 0.72, along))
    colour = mix(colour, (176, 116, 20), 0.75 * step(0.95, 0.45, distance) * step(0.10, 0.03, along))
    band = depth_in(d, h, BAND)
    colour = mix(colour, (253, 249, 226), 0.80 * step(-1.9, -0.7, band) * (h > np.interp(d, [40, 60, 80], [20, 8, -2])) * (d < 80))      # a pale seam below the band
    tone = mix(np.broadcast_to(np.array(INK, float), (*np.shape(d), 3)), (52, 42, 40), 0.7 * scales(d, h))
    return mix(colour, tone, step(-SOFT, SOFT, band))


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = pattern(d, h)
    colour = np.where((d < 40)[..., None], paint_head(colour, h, d, ring), colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat. It fades out
    # behind the shoulder, where the flesh passes into the fins.
    form = np.interp(t, [0.0, 0.15, 0.40, 0.70, 0.90, 1.0], [0.97, 1.0, 1.0, 0.98, 0.92, 0.88])
    return colour * (1 - (1 - form) * step(66, 34, d))[..., None]


def paint_head(colour, h, d, ring):
    # the white of the head, and of a stripe that runs up behind the forehead to the dorsal fin
    edge = np.interp(h, [-14, -9, -4, 2, 12, 24, 36], [21.0, 22.5, 26.0, 28.5, 24.2, 23.6, 24.4])
    colour = mix(colour, WHITE, step(edge + 1.6, edge - 0.6, d))
    colour = mix(colour, WHITE, 0.75 * step(3.4, 1.0, np.hypot(d - 30.4, (h - 2.4) * 0.8)))       # pale skin above the root of the pectoral fin
    head = step(25, 22, d) * step(12, 8, h)
    net = scales(d * 1.1, h * 1.1)
    colour = mix(colour, (206, 200, 212), 0.40 * head * (1 - net) * step(-0.5, -2.5, h))         # small scales of the cheek
    colour = mix(colour, (222, 214, 226), 0.45 * head * step(3.0, 0.6, np.abs(d - 18.8)))        # a lilac sheen before the edge of the preopercle
    colour = stroke(colour, (186, 176, 192), d, h, PREOPERCLE + (0.55, -0.1), 0.24, 0.65)
    colour = stroke(colour, (255, 255, 255), d, h, PREOPERCLE, 0.28, 0.80)

    forehead = mix(np.broadcast_to(np.array(BROWN, float), (*np.shape(d), 3)), (92, 76, 82), 0.55 * scales(d * 1.2, h * 1.2))
    colour = mark(colour, forehead, d, h, FOREHEAD)
    colour = mark(colour, INK, d, h, EYE_PATCH)
    colour = mark(colour, INK, d, h, MUZZLE)
    colour = mark(colour, INK, d, h, GILL_BAR)
    _, along = polyline_distance(d, h, GILL_LINE)
    colour = stroke(colour, (52, 44, 48), d, h, GILL_LINE, 0.42 - 0.22 * along, 0.95 - 0.35 * along)
    behind = ring > GILL_RING + 0.5
    colour = np.where(behind[..., None], mark(mark(colour, INK, d, h, SHOULDER_BAR), INK, d, h, AXIL_BAR), colour)
    cleft = mouth(d)
    return mix(colour, (120, 96, 100), 0.80 * (d < MOUTH_CORNER - 0.5) * (h < cleft + 0.32) * (h > cleft - 0.30))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    return mix(np.broadcast_to(np.array(WHITE, float), (*np.shape(d), 3)), (222, 214, 218), step(1.0, 3.0, k))


def paint_eye(attrs):
    """Dark in its black patch: a brown iris between two rust-red rings, and a large pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(76, 47, 38), (50, 33, 32)])
    colour = np.where(((radius > 0.76) & (radius < 0.88))[..., None], (124, 58, 34), colour)
    colour = np.where(((radius > 0.50) & (radius <= 0.58))[..., None], (112, 62, 42), colour)
    colour = np.where((radius <= 0.50)[..., None], (10, 11, 20), colour)
    colour = np.where((radius >= 0.88)[..., None], INK, colour)
    return np.where((np.maximum(np.abs(a + 0.70), np.abs(b - 0.75)) < 0.36)[..., None], (226, 232, 244), colour)


def rays(d, h, around, width):
    """-1..1 across each of the rays that fan out from a point."""
    return np.cos(2 * np.pi * np.arctan2(h - around[1], d - around[0]) / width)


def paint_dorsal(d, h):
    """Orange yellow at the spines, lemon with fine rays behind, over the black band of its base."""
    colour = ramp(d, [24, 40, 60, 74], [(255, 184, 18), (255, 206, 22), FIN, (244, 230, 62)])
    edge, _ = polyline_distance(d, h, DORSAL_EDGE)
    soft = step(60, 66, d)
    colour = colour * (1 - 0.05 * soft * (1 - rays(d, h, (54, 6), 0.055)))[..., None]
    colour = mix(colour, (250, 240, 120), 0.6 * soft * step(1.6, 0.4, edge))
    for (tip, _), root in zip(SPINES, [(21.5, 32.0), (25.0, 35.0), (29.6, 37.0), (34.6, 37.0), (39.4, 37.0), (44.0, 36.6), (48.4, 36.0), (52.6, 35.0), (56.4, 34.0)]):
        side = np.array([root, tip], float)
        colour = stroke(colour, (255, 232, 110), d, h, side, 0.36, 0.75)                 # the spine
        colour = stroke(colour, (226, 146, 12), d, h, side + (0.85, -0.25), 0.26, 0.42)  # and its shadow on the skin behind
    under = pattern(d, h)
    band = depth_in(d, h, BAND)
    flesh = step(0.6, -0.4, h - top(d)) * (d < 45)      # in front the scaled back reaches a little up the fin
    colour = mix(colour, under, np.maximum(step(-SOFT, SOFT, band), flesh))
    return colour, inside(d, h, DORSAL)


def paint_anal(d, h):
    """Yellow, golden along the spines, with fine rays towards the hind edge."""
    edge, _ = polyline_distance(d, h, ANAL_EDGE)
    soft = step(68, 74, d)
    colour = mix(trunk(d, h), FIN, step(6.5, 2.5, edge))
    colour = mix(colour, GOLD, 0.85 * step(76, 68, d) * step(3.4, 1.4, edge))
    colour = colour * (1 - 0.05 * soft * (1 - rays(d, h, (60, 12), 0.055)))[..., None]
    colour = mix(colour, (248, 238, 112), 0.7 * soft * step(1.4, 0.4, edge))
    for tip, root in (((60.4, -21.0), (56.0, -17.5)), ((65.0, -21.9), (59.0, -17.6)), ((70.0, -21.7), (62.5, -16.6))):
        colour = stroke(colour, (255, 226, 96), d, h, [root, tip], 0.34, 0.75)
    return colour, inside(d, h, ANAL)


def paint_caudal(d, h):
    """Yellow with fine rays, paler and clearer towards its edge; the black of the stalk ends in a round edge."""
    edge, _ = polyline_distance(d, h, CAUDAL_EDGE)
    colour = ramp(d, [85, 91, 97], [(250, 220, 40), (246, 226, 60), (240, 234, 120)])
    ray = rays(d, h, (72, AXIS), 0.082)
    colour = colour * (1 - 0.06 * step(85, 88, d) * (1 - ray))[..., None]
    colour = mix(colour, (150, 128, 40), 0.40 * step(-0.2, -0.9, ray) * step(86, 88, d) * step(94, 91, d) * step(8.5, 5.5, np.abs(h - AXIS)))     # dusky between the middle rays
    colour = mix(colour, (232, 236, 190), 0.75 * step(1.3, 0.3, edge))
    return mark(colour, INK, d, h, BAND), inside(d, h, CAUDAL)


def paint_pectoral(p, q):
    """Clear in life: a whole, pale yellow fan with fine rays, golden at its root."""
    ray = np.cos(2 * np.pi * np.arctan2(q + 0.2, p + 5.5) / 0.088)
    colour = ramp(p, [-1, 4, 19], [(252, 200, 24), (253, 220, 62), (253, 236, 134)])
    colour = mix(colour, (238, 194, 50), 0.45 * step(-0.2, 0.9, ray) * step(1, 5, p))
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True))


def paint_pelvic(p, q):
    """Plain strong yellow, the spine at its lower edge golden."""
    colour = ramp(p, [0, 8, 20], [(253, 206, 16), (254, 218, 26), (254, 230, 70)])
    colour = colour * (1 - 0.05 * (1 - np.cos(2 * np.pi * np.arctan2(q, p + 9) / 0.075)))[..., None]
    colour = mix(colour, (250, 190, 14), 0.7 * step(-1.2, -1.8, q))
    return colour, inside(p, q, np.concatenate([PELVIC_OUTLINE[:1], smooth(PELVIC_OUTLINE[1:6]), PELVIC_OUTLINE[6:]]))


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (196, 120, 112)), ("gills", INK)):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    # The coarse faces seen from afar reach past the outline of the skin, so its colour runs on for a few texels,
    # and for more of them before the hollow forehead, which those faces span.
    wide, wide_alpha = paintkit.bleed(colour, alpha, 9)
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    front = np.s_[:110, :60]
    colour[front], alpha[front] = wide[front], wide_alpha[front]
    for name, painter in (("dorsal_1", paint_dorsal), ("dorsal_2", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

FLOP_LIFT = 7.8 * UNIT      # the root turns about the ground, so half the width of the fish lifts its flank onto it


def animations():
    clips = {}

    # Hovering with busy pectoral fins; the spines sink a little and rise again, the soft fins ripple.
    idle = animkit.Clip(2.5, 60)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.9, 50), ("tail", 2.8, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 22 * animkit.sine(phase, 5, l)), s * 12 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * animkit.sine(phase, 1, l), 0, s * (-2 + 2 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_1", lambda phase: (0.9 - 0.9 * animkit.sine(phase, 1, 40), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.2 * animkit.sine(phase, 2, 150), 0))
    idle.rotate("anal_fin", lambda phase: (0, 2.2 * animkit.sine(phase, 2, 200), 0))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two beats of the stalk and the tail, while the disc stays stiff and
    # the pectoral fins row on, three strokes a second. The spines are half laid back.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 1.9, 40), ("tail", 7.5, 95), ("caudal_fin", 12.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-3 + 22 * animkit.sine(phase, 3, l)), s * 12 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 2))
    swim.hold("dorsal_fin_1", "rotation", (3.0, 0, 0))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2.6 * animkit.sine(phase, 2, 75), 0))
    swim.rotate("anal_fin", lambda phase: (0, 2.6 * animkit.sine(phase, 2, 75), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from the rear body on, spines laid down, paired fins pressed to the body.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 45), ("tail", 15.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 3, sign * 3))
    dart.hold("dorsal_fin_1", "rotation", (6.5, 0, 0))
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
    flop.track("root", "position", lambda phase: (0, FLOP_LIFT + 0.12 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
