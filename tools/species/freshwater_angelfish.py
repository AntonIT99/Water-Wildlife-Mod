"""Freshwater angelfish (Pterophyllum scalare), the wild form: model, texture and animations.

    python tools/species/freshwater_angelfish.py            writes the three asset files
    python tools/species/freshwater_angelfish.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to the
hind edge of the tail fin; its two threads trail beyond it. Everything below is in percent of that length:
`d` behind the tip of the snout, `h` above it. Outlines and bars were measured on a photograph exactly from
the side with all fins spread. That fish held its head 14 degrees higher than this one, whose tail points
straight back.

The bars run on over body and fins, so the same outlines in (d, h) paint them on both.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "freshwater_angelfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 2.5       # texels per percent of the length: a texel is half a millimetre of fish
EYE_DENSITY = 3.4
UNIT = 0.0192       # units of the game per percent
SNOUT = 68.6        # height of the snout above the ground: the tip of the anal fin just clears it


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width. The fins on back and belly carry on its outline.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.4, -0.9, 1.30),
    (1.3, 2.1, -2.2, 1.75),
    (3.2, 3.0, -4.4, 2.35),
    (7.5, 5.1, -9.2, 3.60),
    (12.5, 8.8, -13.7, 4.90),
    (17.0, 13.4, -18.6, 5.80),
    (23.0, 17.9, -25.0, 6.50),
    (30.0, 21.4, -27.1, 6.70),
    (38.0, 23.6, -31.0, 6.30),
    (46.0, 25.0, -36.4, 5.40),
    (52.0, 25.6, -40.0, 4.50),
    (56.5, 23.6, -27.4, 3.75),
    (60.0, 15.6, -18.0, 3.10),
    (64.5, 5.8, -10.6, 2.35),
    (70.5, 3.0, -9.7, 1.55),
    (72.8, 2.9, -9.7, 0.00),
])
MOUTH_CORNER = 3.2
JOINTS = (52.0, 64.5, 70.5)       # body | rear | tail | caudal fin
AXIS = -3.4                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The disc is a lens, full in the middle and
# rounded towards its edges; the stalk of the tail is an oval.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (3.2, 0.52, 0.06, 0.92, 0.27, 1.00, 0.52, 0.88, 0.80, 0.50, 0.96),
    (12.5, 0.42, 0.045, 0.82, 0.19, 1.00, 0.45, 0.90, 0.72, 0.50, 0.94),
    (23.0, 0.34, 0.035, 0.76, 0.17, 1.00, 0.43, 0.92, 0.70, 0.50, 0.93),
    (52.0, 0.32, 0.040, 0.74, 0.17, 1.00, 0.43, 0.88, 0.70, 0.44, 0.92),
    (64.5, 0.46, 0.070, 0.88, 0.24, 1.00, 0.50, 0.88, 0.76, 0.46, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STATIONS = (0.5, 1.5, MOUTH_CORNER, 7.5, 12.5, 17.0, 23.0, 30.0, 38.0, 46.0, JOINTS[0], 56.5, 60.0, JOINTS[1], JOINTS[2], 72.8)
CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 10, 13, 14
EYE = dict(d=11.9, h=0.6, radius=3.35)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.2 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (188, 2), "anal": (350, 2), "caudal": (350, 157), "feeler": (2, 246),
          "pectoral": (2, 204), "eye": (60, 206), "jaw": (100, 206), "mouth": (120, 206)}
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
DORSAL_SPINES = [(26.4, 19.5), (30.5, 24.2), (33.5, 26.3), (37, 28.8), (41, 32), (44.5, 35), (48, 39.6)]
DORSAL_TOP = [(48, 39.6), (51, 43.8), (55, 47.5), (59, 52), (64, 57.2), (69, 61.8), (76, 66.6), (81, 69.6), (85.5, 71.4), (87.5, 71.2)]
DORSAL_REAR = [(87.5, 71.2), (83, 62), (79, 55), (75, 48.5), (71.5, 42), (69.8, 36), (70.2, 30), (71.8, 24), (71.6, 17.5), (69.6, 11), (67, 6.6), (65.2, 4.6)]
DORSAL = np.concatenate([[(31.5, 15.5), (26.2, 19.5)], DORSAL_SPINES, smooth(DORSAL_TOP), smooth(DORSAL_REAR), [(63, 2), (52, 15)]])
ANAL_SPINES = [(35.6, -29.4), (38.5, -32.4), (42, -35.4), (46, -39), (51, -44), (57, -49)]
ANAL_FRONT = [(57, -49), (63, -53), (70, -57.2), (77, -61.6), (84, -65.2), (90, -67.2), (95.8, -68.2)]
ANAL_REAR = [(95.8, -68.2), (90, -64), (86, -60), (81, -55), (77, -49), (75, -43), (73.6, -36), (72, -29), (70.4, -22), (68.4, -15), (66.2, -11), (64.5, -9.6)]
ANAL = np.concatenate([[(41, -25), (35.2, -29.2)], ANAL_SPINES, smooth(ANAL_FRONT), smooth(ANAL_REAR), [(63, -7.5), (52, -27)]])
CAUDAL_UPPER = [(69, 2.6), (72, 3.1), (76, 4.4), (82, 7.0), (90, 9.8), (96, 11.3), (99.6, 12.0)]
CAUDAL_LOWER = [(69, -9.6), (72, -10.4), (78, -14), (85, -17.6), (92, -20.4), (98.3, -21.8)]
CAUDAL_EDGE = [(99.6, 12.0), (100, 6), (99.8, 0), (99.4, -6), (98.6, -13), (98.0, -19), (98.3, -21.8)]
CAUDAL = np.concatenate([smooth(CAUDAL_UPPER), smooth(CAUDAL_EDGE)[1:], smooth(CAUDAL_LOWER)[-2::-1]])
THREADS = ([(96, 11.0), (100, 11.7), (107, 11.4)], [(95, -20.8), (99, -22.0), (105, -24.0)])

# Rays of the fins as (base, tip), a few of them; the ones between follow evenly.
DORSAL_RAYS = [((26.5, 18), (27.4, 21.4)), ((33, 21), (36.4, 28.6)), ((40, 22.5), (47.8, 39.6)), ((46, 24), (64, 57.4)), ((50, 25), (81, 70)),
               ((53.5, 25.5), (87.6, 71.3)), ((56, 24), (76, 50)), ((57.8, 20.4), (69.9, 36)), ((60, 15.6), (71.9, 24.5)), ((62.4, 10.3), (71.4, 16)), ((65, 4.6), (67, 6.4))]
ANAL_RAYS = [((36, -29), (38.4, -32.6)), ((42, -33), (51, -44.2)), ((46, -35), (63, -53.2)), ((49, -36), (84, -65.4)), ((52, -35.5), (96, -68.4)),
             ((54.3, -31), (86, -60)), ((56, -27), (77, -49)), ((58, -22.5), (74.2, -39)), ((60.4, -17.2), (72, -29)), ((62.8, -13), (69.6, -18.6)), ((65, -10), (66.4, -11.2))]
CAUDAL_RAYS = [((69.5, 2.8), (99.7, 12.2)), ((69.5, -0.4), (100.2, 4.6)), ((69.5, -3.4), (99.7, -3.4)), ((69.5, -6.4), (98.8, -12)), ((69.5, -9.7), (98.4, -22))]

# Faces of the fins on the midline, each a little larger than what the outline leaves of it. Both parts of
# the dorsal and of the anal fin meet on the upright line through the joint, about which they turn.
SEAM = JOINTS[0]
DORSAL_1 = [[(25.2, 15.0), (40, 17.5), (40, 33.6), (25.2, 21.4)], [(40, 17.5), (SEAM, 19), (SEAM, 46.5), (40, 33.6)]]
DORSAL_2 = [[(63.5, 2.4), (66.7, 3.8), (73.2, 17), (59, 10.5)],
            [(59, 10.5), (73.2, 17), (73.2, 27), (SEAM, 19)],
            [(SEAM, 19), (73.2, 27), (71.2, 38.5), (SEAM, 33)],
            [(SEAM, 33), (71.2, 38.5), (78.2, 51), (SEAM, 46.5)],
            [(SEAM, 46.5), (78.2, 51), (84.5, 62), (70, 64)],
            [(70, 64), (84.5, 62), (89.4, 71), (87, 74.4)]]
ANAL_1 = [[(34.0, -25), (SEAM, -31), (SEAM, -46.6), (34.0, -30.6)]]
ANAL_2 = [[(SEAM, -31), (63.5, -7.4), (67, -9), (72.4, -22)],
          [(SEAM, -31), (72.4, -22), (75.4, -35), (SEAM, -46.6)],
          [(SEAM, -46.6), (75.4, -35), (78.4, -48.2), (70, -59)],
          [(70, -59), (78.4, -48.2), (87.8, -59.5), (90, -69)],
          [(90, -69), (87.8, -59.5), (97, -66.6), (97, -69.2)]]
CAUDAL_FACES = [[(69.2, AXIS), (69.2, 3.0), (84, 9.4), (84, -4)], [(84, -4), (84, 9.4), (100.4, 13.2), (100.4, -4.6)],
                [(69.2, AXIS), (84, -4), (84, -18.6), (69.2, -10.0)], [(84, -4), (100.4, -4.6), (100.4, -23.4), (84, -18.6)],
                [(100.4, 13.0), (107, 12.4), (107, 10.6), (100.4, 10.6)], [(100.4, -21.4), (105, -23.1), (105, -24.8), (100.4, -23.4)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down."""
    return 0.4 - np.asarray(d) * 1.7 / MOUTH_CORNER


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
    body[-1][:, 2] += (-0.9, -0.3, 0.0, 0.1, 0.0, -0.3, -0.9)      # the flesh of the tail ends in a round edge on the fin
    return body


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral fin: origin, direction of the fin, direction across it, outline, rays and faces in that plane.
def plane(origin, along, across):
    along = unit(along)
    return np.array(origin, float), along, unit(np.cross(np.cross(along, across), along))


PECTORAL = plane((6.05, -9.6, z(24.0)), [0.50, -0.02, 0.87], [0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.2, 1.5), (3.0, 3.0), (8.0, 4.8), (12.0, 5.3), (14.4, 4.4), (15.0, 2.2), (14.0, -0.4), (11.0, -2.6), (6.0, -3.2), (2.0, -2.5), (-1.2, -1.5)]
PECTORAL_RAYS = [((-0.5, 1.4), (12.2, 5.6)), ((-0.5, 0.5), (15.2, 3.4)), ((-0.5, -0.4), (14.6, -0.2)), ((-0.5, -1.4), (6.5, -3.5))]
PECTORAL_FACES = [[(-1.4, -1.9), (-1.4, 1.8), (7.0, 4.9), (7.0, -3.6)], [(7.0, -3.6), (7.0, 4.9), (13.2, 5.9), (15.6, -0.6)]]

# The pelvic fins are two long feelers: middle line and width, which stays above two texels to the end.
FEELER = [(23.6, -23.6, 2.3, 1.5), (27.4, -32.6, 2.5, 2.8), (33.6, -42.2, 2.0, 3.8), (43.0, -51.0, 1.5, 4.7), (58.0, -59.4, 1.2, 5.0), (81.0, -66.6, 0.95, 4.4)]      # d, h, width, x
FEELER_TURN = 5.0       # degrees by which the left one hangs differently, so that both are seen from the side


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture. A whole number of texels, so that all parts
    of the midline and the skin share one grid and a bar keeps its edge from one to the next."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    # Both parts of a tall fin turn about the same point on the joint, so they can never part.
    for part, parent in (("dorsal_fin_1", "body"), ("dorsal_fin_2", "rear"), ("anal_fin_2", "body"), ("anal_fin", "rear")):
        model.bone(part, parent, (0, float((bot if "anal" in part else top)(SEAM)), z(SEAM)))
    root = np.array((FEELER[0][3], FEELER[0][1], z(FEELER[0][0])))
    for name, origin in (("pectoral", PECTORAL[0]), ("pelvic", root)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low = loft.bounds()[0]
    corner = np.array(LAYOUT["skin"]) - np.floor(low)

    def patch(count=4):
        x, y = LAYOUT["mouth"]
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
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    low_in = hinge[5] * (0.6, 1, 1) + (0, 0.7, 0)
    body.add([hinge[3], hinge[3] * flip, low_in * flip, low_in], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.90, range(POINTS)), (FIRST_TAIL, tail, 0.72, (0, 2, 3, 4, 6)), (FIRST_CAUDAL, caudal, 0.70, (0, 3, 6))):
        chosen = list(chosen)
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, 2.0)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4, 0), flat[k], flat[k + 1], flat[k + 1] - (4, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little beyond the upper lip.
    def jaw_ring(d, scale=1.0, forward=0.0):
        return rounded([p - np.array((0, 0.05, forward)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0, 0.95), jaw_ring(MOUTH_CORNER, 1.01, -0.3)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.4, z(2)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    jaw.add([front[0], front[0] * flip, front[2] * flip, front[2]], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 2, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body)

    # Fins on the midline.
    def flat_part(mesh, name, faces, every=None):
        start = corner_of(name, every or faces)
        for face in faces:
            mesh.add([(0, h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", DORSAL_1, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", DORSAL_2, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("anal_fin_2"), "anal", ANAL_1, ANAL_1 + ANAL_2)
    flat_part(model.mesh("anal_fin"), "anal", ANAL_2, ANAL_1 + ANAL_2)
    flat_part(caudal, "caudal", CAUDAL_FACES)

    # Pectoral fins.
    origin, along, across = PECTORAL
    start = corner_of("pectoral", PECTORAL_FACES)
    for side in ("right", "left"):
        turn = np.array((-1 if side == "left" else 1, 1, 1))
        for face in PECTORAL_FACES:
            model.mesh(f"pectoral_{side}").add([(origin + p * along + q * across) * turn for p, q in face], [start + (p * DENSITY, -q * DENSITY) for p, q in face],
                                               outward=(turn[0], 0.2, 0), island="pectoral", attrs=face, mirrored=side == "left")
        add_feeler(model.mesh(f"pelvic_{side}"), side)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
    return to_size(model)


def add_feeler(mesh, side):
    """A feeler is cut out by its faces, not by the alpha of the texture, so it cannot flicker away. Two
    ribbons cross in it, so that it is seen from everywhere; both lean over and catch the light from above."""
    line = np.array(FEELER)
    if side == "left":
        turn = np.radians(FEELER_TURN)
        way = line[:, :2] - line[0, :2]
        line[:, :2] = line[0, :2] + way @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        line[:, 3] *= (-1, -1, -1.1, -1.2, -1.3, -1.3)
    slope = np.gradient(line[:, :2], axis=0)
    across = np.stack([-slope[:, 1], slope[:, 0]], axis=1) / np.linalg.norm(slope, axis=1)[:, None] * line[:, 2:3] / 2
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))])
    x, y = LAYOUT["feeler"]
    for i in range(len(line) - 1):
        for lean in (1, -1):
            points, uvs = [], []
            for j, s in ((i, 1), (i + 1, 1), (i + 1, -1), (i, -1)):
                d, h = line[j, :2] + s * 0.8 * across[j]
                points.append((line[j, 3] - lean * s * line[j, 2] * 0.36, h, z(d)))
                uvs.append((x + 0.5 + way[j] * 2, y + 2 - s * 1.4))
            mesh.add(points, uvs, outward=(lean, 1, 0), island="feeler", attrs=[(0, 0)] * 4, mirrored=side == "left" or lean < 0)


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

    foot, dome = circle(1.12, -0.35), circle(0.74, 0.72)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.6, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so the silver is as bright as
# it can be; what is turned away from the light is tinted, never grey.

OLIVE = (124, 111, 72)          # back and forehead
OLIVE_DARK = (88, 79, 54)
GOLD = (232, 228, 196)          # where the olive runs out into the silver
SILVER = (244, 250, 250)
COOL = (214, 241, 251)          # the lower flank
SHEEN = (186, 232, 228)         # turquoise shimmer of cheek and breast
BAR = (38, 37, 42)
GLASS = (150, 172, 174)         # the clear parts of the fins, which cannot be drawn as such
BAND = (204, 226, 234)          # and the bluish-white bands across them
FEELER_BLUE = (200, 224, 232)

BAR_1 = smooth([(22.0, 18.0), (18.5, 12.6), (14.6, 5.6), (12.0, 0.6), (11.2, -5.0), (11.6, -10.0), (13.6, -14.0), (17.0, -19.0)])
BAR_2 = np.array([(33.4, 30), (32.2, 22), (31.4, 10), (31.0, 0), (30.8, -10), (31.2, -20), (32.8, -27), (33.6, -32), (36.4, -32), (35.2, -26), (34.0, -20), (33.7, -10),
                  (34.4, 0), (35.6, 10), (36.4, 22), (38.4, 30)], float)
BAR_3_FRONT = [(83.0, 70.0), (76, 63.6), (70, 57.2), (62, 48.2), (56, 40), (52.4, 32), (50.8, 25), (50.2, 10), (49.9, 0), (49.6, -10), (49.2, -20), (49.2, -28), (50.4, -35), (53.4, -41), (60, -48), (68, -54), (77, -59.8), (90, -66.4)]
BAR_3_REAR = [(90, -65.0), (80, -57.4), (70, -50.4), (62, -44), (57, -38), (55.0, -33), (55.3, -28), (57.4, -20), (58.8, -10), (59.4, 0), (59.6, 9), (59.2, 15), (57.4, 21), (56.4, 26), (58.6, 33),
              (64, 41.4), (72, 50.2), (79, 58), (86.8, 69.0)]
BAR_3 = np.concatenate([smooth(BAR_3_FRONT), smooth(BAR_3_REAR)])
BASE_LINE = [(56.0, 22), (58.8, 15.6), (61.4, 9.8), (64.2, 5.6)]         # the third bar runs on along the root of the dorsal fin
BAR_4 = smooth([(73.0, 4.4), (72.3, 1.0), (71.6, AXIS), (71.8, -7.0), (72.8, -11.4)])
GILL = smooth([(20.0, 6.6), (22.6, 2.6), (24.0, -3.0), (23.4, -8.6), (20.4, -12.8), (15.6, -15.6)])
CHEEK = smooth([(17.4, 3.4), (17.6, -2.6), (16.6, -8.0), (13.8, -11.6)])


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def bars(d, h):
    """How dark the bars are, 0..1, on body and fins alike."""
    dark = np.where(inside(d, h, BAR_3), 1.0, 0.0)
    dark = np.maximum(dark, (polyline_distance(d, h, BASE_LINE)[0] < np.interp(h, [4, 16], [0.35, 2.0])) * 0.95)
    dark = np.maximum(dark, inside(d, h, BAR_2) * np.interp(h, [22, 27, 30], [0.88, 0.45, 0.0]))
    dark = np.maximum(dark, (polyline_distance(d, h, BAR_1)[0] < np.interp(h, [-18, -8, 4, 14], [1.1, 1.5, 1.8, 2.4])) * 0.84)
    dark = np.maximum(dark, (polyline_distance(d, h, BAR_4)[0] < 1.65) * 0.96)
    # the short faint one between the second and the third
    faint = step(3.0, 1.2, np.abs(d - 43.4)) * np.interp(h, [-6, 4, 14, 22, 27], [0.0, 0.18, 0.42, 0.50, 0.0])
    return np.maximum(dark, faint)


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = ramp(t, [0.0, 0.09, 0.19, 0.29, 0.44, 0.86, 1.0], [OLIVE_DARK, OLIVE, (196, 190, 150), GOLD, SILVER, COOL, (198, 220, 236)])
    silver = step(0.10, 0.30, t)
    # breast and gill cover shimmer in turquoise
    colour = mix(colour, SHEEN, 0.60 * step(31, 21, d) * step(5, -3, h) * step(5, 11, d))
    # Scales in calm level rows that wave a little: a glittering dash on most scales, a soft seam below each row.
    row = (h + 0.05 * d + 0.45 * np.sin(d * 0.30) + 0.30 * np.sin(d * 0.83 + h * 0.12)) / 1.65
    across, scale = row % 1.0, d / 2.6 + 0.5 * (np.floor(row) % 2)
    chance = cell_random(np.floor(scale), np.floor(row), 7)
    strength = silver * step(19, 27, d) * step(1.0, 0.88, t) * (0.6 + 0.5 * noise(d * 0.13, h * 0.10, 3))
    seam = np.clip(1 - np.abs(across - 0.14) / 0.22, 0, 1)
    glint = (across > 0.36) & (across < 0.82) & (np.abs(scale % 1.0 - 0.5) < 0.18 + 0.30 * chance)
    colour = colour + (strength * (np.where(glint, 13 + 10 * chance, -4) - (16 + 16 * chance) * seam))[..., None] * (1.0, 0.94, 0.88)
    colour = colour * (0.985 + 0.03 * noise(d * 0.35, h * 0.35, 4))[..., None]
    colour = np.where((d < 27)[..., None], paint_head(colour, x, h, d, k, t), colour)
    # the stalk of the tail is warmer
    colour = mix(colour, (206, 200, 172), 0.45 * step(60, 66, d))
    # Bars. The scales shine through them a little, and more so where the flank is roundest.
    glow = np.exp(-((t - 0.40) / 0.20) ** 2)
    tone = np.array(BAR) + (13 * glow - 6 * strength * seam)[..., None] * (1.0, 1.0, 1.1)
    return mix(colour, tone, bars(d, h))


def paint_head(colour, x, h, d, k, t):
    # olive from the lips over the forehead to the nape, running out above the eye
    brow = np.interp(d, [0, 4, 8, 12, 16, 22, 27], [-1.4, -1.0, 1.0, 4.4, 7.0, 10.5, 13.5])
    colour = mix(colour, OLIVE, 0.92 * step(brow - 1.8, brow + 1.4, h))
    colour = mix(colour, OLIVE_DARK, 0.8 * step(0.13, 0.02, t))
    # the snout is a duller silver than the cheek, the throat a little darker
    colour = mix(colour, (190, 188, 150), 0.65 * step(9.0, 4.0, d) * step(brow + 1, brow - 1, h))
    colour = mix(colour, (150, 172, 178), 0.55 * step(0.84, 1.0, t))
    # cheek and gill cover: each plate bright before its edge, a crease behind it
    for line, dark, light, wide in ((GILL, 0.62, 0.70, 1.0), (CHEEK, 0.34, 0.45, 0.8)):
        distance, _ = polyline_distance(d, h, line)
        front = d < np.interp(-h, -line[:, 1], line[:, 0])
        reach = (h > line[-1, 1] - 0.6) & (h < line[0, 1] + 0.6)
        colour = mix(colour, (248, 254, 252), light * front * reach * step(3.4, 1.0, distance))
        colour = mix(colour, (104, 116, 106), dark * ~front * reach * step(wide + 0.5, wide * 0.4, distance))
    # a glint of blue under the eye, a dark socket around it
    colour = mix(colour, (214, 246, 250), 0.75 * step(1.5, 0.6, polyline_distance(d, h, [(6.6, -3.0), (8.6, -4.8)])[0]))
    away = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    colour = mix(colour, (84, 76, 58), 0.75 * step(1.42, 1.12, away))
    # nostril and lips
    colour = mix(colour, (70, 60, 42), 0.75 * (np.hypot(d - 5.9, h - 2.2) < 0.55))
    return mix(colour, (116, 92, 66), 0.65 * (d < MOUTH_CORNER + 0.3) * (np.abs(h - mouth(d)) < 0.5))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [0, 1.2, 3.0], [(172, 158, 112), (186, 186, 158), (158, 170, 166)])
    return mix(colour, (112, 90, 62), 0.85 * step(1.7, 0.8, d))


def paint_eye(attrs):
    """A large eye: red-orange iris with a golden ring around the pupil. The first bar runs through it as a shadow."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(238, 112, 38), (226, 84, 26), (158, 50, 20)])
    colour = np.where((radius < 0.60)[..., None], (250, 176, 70), colour)
    colour = np.where((radius <= 0.49)[..., None], (10, 9, 14), colour)
    colour = np.where((radius > 0.88)[..., None], (74, 48, 32), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (244, 250, 252), colour)


def fan(rays, count):
    """All rays of a fin, from the few that are given."""
    rays = np.asarray(rays, float)
    at = np.linspace(0, len(rays) - 1, count)
    return np.stack([[np.interp(at, range(len(rays)), rays[:, i, j]) for j in range(2)] for i in range(2)]).transpose(2, 0, 1)


def ray_lines(m, half=0.42):
    """1 on a ray, 0 between two."""
    return step(half + 0.22, half - 0.22, m.ray)


def dashes(m, reach):
    """The bluish-white bands across the clear part of a tall fin: broad and faint,
    stepping a little from ray to ray, so that they do not look drawn with compasses."""
    return step(-0.2, 0.5, np.cos(2 * np.pi * (reach + 0.7 * np.sin(m.cell * 1.1)) / 7.0))


def saw(d, h, line, count, deep):
    """Cuts notches between the spines along an edge: how far the edge draws back at each place."""
    _, where = polyline_distance(d, h, line)
    return deep * ((where * count) % 1.0)


def paint_dorsal(d, h):
    m = FinMap(d, h, fan(DORSAL_RAYS, 31))
    on_ray = ray_lines(m)
    place = m.position * 10       # counts the rays of the list above
    # in front olive like the back, spines paler; behind the dark band glassy with bluish-white bands
    olive = mix(np.broadcast_to(np.array((126, 114, 78), float), (*d.shape, 3)), (182, 168, 122), 0.60 * on_ray)
    glass = np.broadcast_to(np.array(GLASS, float), (*d.shape, 3))
    reach = np.hypot(d - 52, h - 14)
    band = dashes(m, reach - 1.5)
    glass = mix(glass, BAND, 0.42 * band)
    glass = mix(glass, (226, 240, 244), 0.62 * on_ray)
    colour = np.where((place > 5.4)[..., None], glass, olive)
    dark = bars(d, h)
    colour = mix(colour, np.array(BAR) + (15 * on_ray)[..., None], dark)
    alpha = inside(d, h, DORSAL)
    # the free tips of the spines
    edge, _ = polyline_distance(d, h, DORSAL_SPINES)
    alpha &= ~((d < 48) & (h > top(d) + 0.4) & (edge < saw(d, h, DORSAL_SPINES, 9, 2.0)))
    # between the rays of the glassy part the fin is open towards its edge
    gap = (m.ray > 0.52) & (m.along > 0.80) & (place > 5.8) & (dark < 0.5)
    return colour, alpha & ~gap


def paint_anal(d, h):
    m = FinMap(d, h, fan(ANAL_RAYS, 31))
    on_ray = ray_lines(m)
    place = m.position * 10
    # the scales of the body run out on the front of the fin, which turns bluish towards the tip
    front = mix(ramp(d, [36, 50, 62, 90], [(196, 212, 218), (186, 206, 218), (150, 182, 206), (128, 168, 204)]), (226, 240, 248), 0.55 * on_ray)
    reach = np.hypot(d - 52, h + 18)
    band = dashes(m, reach - 1.0)
    glass = mix(np.broadcast_to(np.array(GLASS, float), (*d.shape, 3)), BAND, 0.42 * band)
    glass = mix(glass, (226, 240, 244), 0.62 * on_ray)
    colour = np.where((place > 4.4)[..., None], glass, front)
    dark = bars(d, h)
    colour = mix(colour, np.array(BAR) + (15 * on_ray)[..., None], dark)
    alpha = inside(d, h, ANAL)
    edge, _ = polyline_distance(d, h, ANAL_SPINES)
    alpha &= ~((d < 57) & (h < bot(np.minimum(d, 50)) - 0.4) & (edge < saw(d, h, ANAL_SPINES, 7, 2.0)))
    gap = (m.ray > 0.52) & (m.along > 0.80) & (place > 5.2) & (dark < 0.5)
    return colour, alpha & ~gap


def paint_caudal(d, h):
    m = FinMap(d, h, fan(CAUDAL_RAYS, 15))
    on_ray = ray_lines(m, 0.45)
    colour = np.broadcast_to(np.array(GLASS, float), (*d.shape, 3))
    band = step(0.1, 0.4, np.cos(2 * np.pi * (d - 79.5) / 6.6))
    colour = mix(colour, BAND, 0.45 * band)
    colour = mix(colour, (234, 242, 242), 0.45 * on_ray)
    # the outermost rays are strong and bluish white, and end in the threads
    rim = np.minimum(polyline_distance(d, h, smooth(CAUDAL_UPPER))[0], polyline_distance(d, h, smooth(CAUDAL_LOWER))[0])
    colour = mix(colour, FEELER_BLUE, 0.85 * step(1.2, 0.7, rim))
    dark = bars(d, h)
    colour = mix(colour, BAR, dark)
    thread = np.min([polyline_distance(d, h, line)[0] for line in THREADS], axis=0) < np.interp(d, [100, 107], [0.62, 0.42])
    colour = np.where((thread & (d > 97))[..., None], FEELER_BLUE, colour)
    gap = (m.ray > 0.55) & (m.along > 0.84) & (rim > 1.3)
    return colour, (inside(d, h, CAUDAL) & ~gap) | thread


def paint_pectoral(p, q):
    """Clear in life: pale rays over a veil in the colour of the flank, open between the rays."""
    m = FinMap(p, q, fan(PECTORAL_RAYS, 7))
    on_ray = ray_lines(m, 0.40)
    colour = mix(ramp(p, [0, 5, 15], [(206, 208, 184), (196, 214, 210), (204, 224, 228)]), (236, 244, 242), 0.75 * on_ray)
    gap = (m.ray > 0.46) & (m.along > 0.45)
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True)) & ~gap


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (156, 108, 104), True
    # Feelers: bluish white, at the root with the darker rays of a fin.
    x, y = LAYOUT["feeler"]
    long = int(2 * sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(FEELER, FEELER[1:]))) + 3
    way = np.arange(long)[None, :]
    root = step(52, 20, way)
    strip = np.broadcast_to(np.array([(206, 216, 218), (184, 199, 204), (156, 175, 184), (134, 156, 168)], float)[:, None], (4, long, 3))
    colour[y:y + 4, x:x + long] = mix(strip, (118, 138, 150), root * np.array([0.0, 0.5, 0.15, 0.3])[:, None])
    alpha[y:y + 4, x:x + long] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("dorsal", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering among the plants: the pectoral fins fan, the disc hangs still, the feelers drift.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 0.9, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 22 * animkit.sine(phase, 4, l)), s * 10 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag * 0.6: (3.0 * animkit.sine(phase, 1, l + 40), 2.0 * animkit.sine(phase, 1, l), s * (2 + 2.5 * animkit.sine(phase, 1, l + 100))))
    for fin, lag in (("dorsal_fin_2", 150), ("anal_fin", 190)):
        idle.rotate(fin, lambda phase, l=lag: (0, 1.8 * animkit.sine(phase, 1, l), 0))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.3 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, stately: 1.2 beats a second. The disc stays stiff, only its hind end and the tail beat; the
    # tall fins follow a little behind, the feelers trail and sway once while the tail beats twice.
    swim = animkit.Clip(1.6667, 40)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.6, 40), ("tail", 5.5, 95), ("caudal_fin", 9.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 20 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag * 0.4: (7 + 1.6 * animkit.sine(phase, 1, l), 2.2 * animkit.sine(phase, 1, l + 60), s * 2))
    for fin, lag in (("dorsal_fin_2", 110), ("anal_fin", 130)):
        swim.rotate(fin, lambda phase, l=lag: (0, 2.4 * animkit.sine(phase, 2, l), 0))
    clips["swim"] = swim

    # Fleeing: five beats a second, the tall fins laid back somewhat, all paired fins pressed on.
    dart = animkit.Clip(0.2, 10)
    animkit.yaw_wave(dart, [("body", -2.0, 0), ("rear", 5.5, 45), ("tail", 14.0, 100), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (15, 0, sign * -2))
    for part, sign in (("dorsal_fin", 1), ("anal_fin", -1)):
        front, behind = ("dorsal_fin_1", "dorsal_fin_2") if sign > 0 else ("anal_fin_2", "anal_fin")
        dart.hold(front, "rotation", (-FOLD * sign, 0, 0))
        dart.rotate(behind, lambda phase, s=sign: (-FOLD * s, -3.0 * animkit.sine(phase, 1, 45), 0))
        dart.hold(front, "scale", (1, 0.88, 1)).hold(behind, "scale", (1, 0.88, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered so
    # that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -SNOUT * UNIT + 0.135 + 0.12 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -12), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


FOLD = 5.0      # degrees by which the tall fins are laid back in flight; their roots reach deep enough into the body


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
