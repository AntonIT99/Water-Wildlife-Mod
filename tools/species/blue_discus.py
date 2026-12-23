"""Blue discus (Symphysodon aequifasciatus), the wild form: model, texture and animations.

    python tools/species/blue_discus.py            writes the three asset files
    python tools/species/blue_discus.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to the
hind edge of the tail fin. Everything below is in percent of that length: `d` behind the tip of the snout,
`h` above it. Outline, bars and blue lines were measured on a photograph of a wild-coloured fish exactly
from the side, and the spread of the fins on fish that hold them open.

Dorsal and anal fin follow the disc as one rim. Their pattern is laid out around the middle of the disc:
how far a place lies outside the flesh, and in which direction.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "blue_discus"
WIDTH, HEIGHT = 512, 256
DENSITY = 2.8       # texels per percent of the length: 23 to the centimetre of fish
EYE_DENSITY = 3.6
UNIT = 0.0192       # units of the game per percent
SNOUT = 40.2        # height of the snout above the ground: the anal fin just clears it


def z(d):
    return np.asarray(d, float) - 50.0


# The flesh: height of back and belly, half width. The fins on back and belly carry on its outline.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -2.7, 1.70),
    (1.4, 3.0, -4.3, 2.35),
    (3.6, 8.0, -5.8, 2.85),
    (6.5, 13.2, -8.0, 3.75),
    (10.5, 19.2, -12.0, 4.75),
    (15.5, 25.2, -16.8, 5.70),
    (21.5, 30.0, -21.0, 6.45),
    (28.5, 33.4, -24.7, 6.70),
    (36.5, 35.6, -27.6, 6.80),
    (46.0, 36.2, -29.0, 6.40),
    (56.0, 34.0, -27.6, 5.45),
    (62.0, 31.0, -24.8, 4.70),
    (67.5, 26.6, -20.2, 3.90),
    (72.5, 20.6, -14.6, 3.10),
    (77.0, 13.4, -8.6, 2.40),
    (82.0, 8.2, -4.6, 1.75),
    (85.6, 7.8, -4.2, 0.00),
])
MOUTH_CORNER = 3.6
JOINTS = (56.0, 77.0, 82.0)       # body | rear | tail | caudal fin
AXIS = 1.8                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The disc is a lens that thins steadily towards
# its rim, which is what gives its flank a curve that the light can show; the stalk of the tail is an oval.
SHAPES = Profile([f"{axis}{i}" for i in range(5) for axis in "xy"], [
    (3.6, 0.52, 0.07, 0.90, 0.30, 1.00, 0.62, 0.88, 0.82, 0.50, 0.96),
    (12.5, 0.40, 0.055, 0.78, 0.22, 1.00, 0.52, 0.86, 0.76, 0.46, 0.94),
    (26.0, 0.33, 0.045, 0.70, 0.19, 1.00, 0.49, 0.80, 0.75, 0.42, 0.94),
    (56.0, 0.31, 0.045, 0.68, 0.19, 1.00, 0.49, 0.78, 0.75, 0.40, 0.94),
    (77.0, 0.46, 0.070, 0.86, 0.24, 1.00, 0.50, 0.86, 0.76, 0.46, 0.93),
])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STATIONS = (0.4, 1.4, MOUTH_CORNER, 6.5, 10.5, 15.5, 21.5, 28.5, 36.5, 46.0, JOINTS[0], 62.0, 67.5, 72.5, JOINTS[1], JOINTS[2], 85.6)
CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 10, 14, 15
EYE = dict(d=14.6, h=4.0, radius=3.45)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.2 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (243, 2), "anal": (243, 128), "caudal": (455, 2),
          "pectoral": (2, 214), "eye": (70, 214), "jaw": (110, 214), "mouth": (130, 214), "pelvic": (150, 214)}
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
DORSAL_SPINES = [(22.6, 30.4), (26, 34.4), (30.5, 38.0), (36, 41.2), (42, 43.8), (48, 45.6), (54, 46.9), (60, 47.5)]
DORSAL_TOP = [(60, 47.5), (66, 47.1), (73, 45.0), (80, 41.6), (87, 36.8), (92, 32.2), (95.2, 28.0), (95.4, 24.4)]
DORSAL_REAR = [(95.4, 24.4), (93.8, 20.8), (91, 17.4), (88, 14.2), (85.4, 11.4), (83, 8.6)]
DORSAL = np.concatenate([[(30, 26), (22.6, 30.0)], DORSAL_SPINES[1:], smooth(DORSAL_TOP), smooth(DORSAL_REAR), [(80, 4), (60, 20)]])
ANAL_SPINES = [(31.4, -25.2), (35, -29.2), (40, -33.0), (46, -36.2), (52, -38.4), (58, -39.4)]
ANAL_EDGE = [(58, -39.4), (64, -38.9), (71, -36.4), (78, -32.2), (84, -27), (88, -22.4), (89.2, -18.6)]
ANAL_REAR = [(89.2, -18.6), (87.8, -15.4), (85.8, -12.2), (83.8, -9.2), (82, -5.0)]
ANAL = np.concatenate([[(38, -22), (31.4, -25.2)], ANAL_SPINES[1:], smooth(ANAL_EDGE), smooth(ANAL_REAR), [(79, -1), (60, -16)]])
CAUDAL_UPPER = [(80, 7.4), (83, 8.0), (87, 9.6), (92, 12.0), (96, 14.0), (98.6, 15.2)]
CAUDAL_LOWER = [(80, -3.8), (83, -4.4), (87, -6.2), (91, -8.6), (94.6, -10.8), (96.6, -11.8)]
CAUDAL_EDGE = [(98.6, 15.2), (99.6, 13), (100, 8), (100, 2), (99.4, -4), (98, -9), (96.6, -11.8)]
CAUDAL = np.concatenate([smooth(CAUDAL_UPPER), smooth(CAUDAL_EDGE)[1:], smooth(CAUDAL_LOWER)[-2::-1]])

# Rays of the fins as (base, tip), a few of them; the ones between follow evenly.
DORSAL_RAYS = [((24.0, 28), (22.6, 30.6)), ((34, 32), (36, 41.4)), ((44, 34), (48, 45.8)), ((53, 33), (60, 47.7)), ((61, 29.5), (72, 45.4)),
               ((67, 25), (82, 40.6)), ((72, 19.5), (91, 33.4)), ((76, 13.5), (95.6, 26)), ((79, 9.8), (91.6, 17.8)), ((81.5, 7.4), (84, 9.4))]
ANAL_RAYS = [((33, -24), (32, -26.2)), ((42, -27), (46, -36.4)), ((51, -27), (58, -39.6)), ((59, -24.8), (70, -37)), ((66, -20), (80, -31)),
             ((72, -14), (88, -22.6)), ((76, -8.6), (88.2, -16)), ((79, -5.4), (85, -11)), ((81.5, -3.8), (82.6, -6.6))]
CAUDAL_RAYS = [((82, 7.6), (98.8, 15.4)), ((82, 4.8), (100.2, 8.4)), ((82, AXIS), (100.2, 2)), ((82, -1.2), (99.4, -4.6)), ((82, -4.0), (96.6, -12))]

# Faces of the fins on the midline, each a little larger than what the outline leaves of it. Both parts of
# the dorsal and of the anal fin meet on the upright line through the joint, about which they turn.
SEAM = JOINTS[0]
DORSAL_1 = [[(21.8, 26), (33, 28), (33, 40.4), (21.8, 31.0)], [(33, 28), (45, 28), (45, 45.8), (33, 40.4)], [(45, 28), (SEAM, 27), (SEAM, 48.4), (45, 45.8)]]
DORSAL_2 = [[(SEAM, 27), (66, 21), (67, 48.4), (SEAM, 48.4)], [(66, 21), (72.5, 12.5), (81, 42.6), (67, 48.4)],
            [(72.5, 12.5), (78, 6.5), (96.4, 30.4), (81, 42.6)], [(78, 6.5), (83.6, 6.6), (96.6, 23.0), (96.4, 30.4)]]
ANAL_1 = [[(30.6, -21), (43, -22), (43, -35.8), (30.6, -26.2)], [(43, -22), (SEAM, -20.5), (SEAM, -40.0), (43, -35.8)]]
ANAL_2 = [[(SEAM, -20.5), (66, -15), (66.5, -39.2), (SEAM, -40.0)], [(66, -15), (73.5, -7.5), (82.5, -29.8), (66.5, -39.2)],
          [(73.5, -7.5), (78, -2.6), (90.2, -20.4), (82.5, -29.8)], [(78, -2.6), (83, -3.4), (90.2, -16.6), (90.2, -20.4)]]
CAUDAL_FACES = [[(80, AXIS), (80, 7.6), (100, 17.0), (100, AXIS)], [(80, AXIS), (100, AXIS), (100, -14.6), (80, -4.4)]]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the snout, slanting down a little."""
    return -1.0 - np.asarray(d) * 1.5 / MOUTH_CORNER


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


# The paired fins of the right side: origin, direction of the fin, direction across it, outline, rays and faces in that plane.
def plane(origin, along, across):
    along = unit(along)
    return np.array(origin, float), along, unit(np.cross(np.cross(along, across), along))


PECTORAL = plane((5.6, -5.8, z(26.6)), [0.50, -0.06, 0.86], [0.10, 1, 0])
PECTORAL_OUTLINE = [(-1.2, 1.7), (3.0, 3.2), (8.0, 5.2), (13.0, 6.2), (16.4, 5.6), (18.0, 3.4), (17.4, 0.4), (14.0, -2.6), (8.0, -3.8), (3.0, -3.0), (-1.2, -1.7)]
PECTORAL_RAYS = [((-0.5, 1.6), (13.0, 6.5)), ((-0.5, 0.6), (17.9, 5.0)), ((-0.5, -0.4), (17.8, 0.6)), ((-0.5, -1.6), (8.0, -4.1))]
PECTORAL_FACES = [[(-1.4, -2.0), (-1.4, 1.9), (8.0, 5.6), (8.0, -4.2)], [(8.0, -4.2), (8.0, 5.6), (15.2, 6.9), (18.6, 0.0)]]
# The pelvic fins are narrow and pointed: a strong front edge that runs out into a thread.
PELVIC = plane((1.9, -20.0, z(21.6)), [0.20, -0.60, 0.78], [0.45, 0.80, 0.5])
PELVIC_OUTLINE = [(-2.0, -1.5), (4, -2.1), (10, -2.0), (17, -1.55), (26, -1.0), (26, 0.0), (19, 0.1), (14, 1.0), (9, 2.5), (5, 3.1), (-1.0, 2.4)]
PELVIC_FACES = [[(-2.2, -2.3), (10, -2.3), (10, 2.9), (-2.2, 3.4)], [(10, -2.3), (26.2, -1.2), (26.2, 0.2), (10, 2.9)]]


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture. A whole number of texels, so that all parts
    of the midline and the skin share one grid and a bar keeps its edge from one to the next."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    # Both parts of a tall fin turn about the same point on the joint, so they can never part.
    for part, parent in (("dorsal_fin_1", "body"), ("dorsal_fin_2", "rear"), ("anal_fin_2", "body"), ("anal_fin", "rear")):
        model.bone(part, parent, (0, float((bot if "anal" in part else top)(SEAM)), z(SEAM)))
    for name, (origin, _, _) in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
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
# Texture. The game halves the light on a flank that faces east or west, so the ochre is painted brighter
# than it is in life. The blue lines are few and as wide as three texels: finer ones would only flicker.

BACK = (78, 47, 32)
FLANK = (222, 144, 66)
LOWER = (216, 136, 58)
BREAST = (240, 168, 68)
BAR = (84, 48, 32)
BLUE = (142, 222, 238)
BLUE_DEEP = (96, 184, 214)
RUST = (166, 60, 38)            # between the blue stripes of the fins
RIM = (72, 40, 34)              # the dark band where the fins begin
EDGE = (222, 96, 58)
CLEAR = (138, 112, 84)          # the clear hind end of the fins, which cannot be drawn as such
TAIL = (128, 118, 100)

# Seven of the nine bars: place at the height of the snout and above, strength, half width. Below, they lean
# forward. The first of the nine runs through the eye, the last over the root of the tail fin.
BARS = ((26.5, 0.30, 1.5), (34.5, 0.42, 1.6), (43.0, 0.62, 1.7), (52.0, 0.80, 1.8), (61.5, 0.80, 1.8), (70.8, 0.74, 1.7), (78.0, 0.58, 1.3))
EYE_BAR = smooth([(19.5, 25.5), (17.6, 18.0), (15.4, 9.0), (14.4, 3.0), (13.4, -4.0), (12.4, -12.0)])
TAIL_BAR = smooth([(82.6, 8.6), (83.6, 5.0), (84.0, AXIS), (83.8, -1.6), (83.0, -5.0)])
GILL = smooth([(22.4, 9.4), (25.6, 5.4), (27.0, 0.6), (26.0, -4.0), (22.6, -8.8), (17.6, -12.6), (12.0, -12.8)])
CHEEK = smooth([(20.0, 4.0), (19.2, -1.4), (16.8, -6.0), (13.6, -9.0)])
# The blue lines of the head, each with half its width.
HEAD_LINES = [(smooth(line), wide) for line, wide in (
    ([(21.4, 24.0), (20.6, 20.0), (19.8, 16.0), (20.2, 12.4), (22.0, 9.8)], 0.62),              # behind the bar of the eye, down to the gill cover
    ([(8.4, 11.4), (11.0, 10.4), (14.0, 9.6), (16.6, 9.4)], 0.55), ([(11.0, 15.4), (14.0, 14.5), (17.6, 14.8)], 0.50), ([(14.2, 19.6), (16.6, 18.9), (18.6, 19.4)], 0.45),
    ([(25.2, 7.4), (27.0, 4.2), (28.6, 0.2)], 0.60),                                           # on the edge of the gill cover
    ([(25.4, -2.4), (23.6, -6.0), (20.2, -9.4), (16.2, -11.6), (12.0, -11.4), (9.4, -9.0)], 0.62),
    ([(8.6, -2.0), (12.0, -2.6), (15.6, -2.0), (18.8, 1.4)], 0.55), ([(7.4, -5.2), (10.4, -6.8), (13.0, -7.4)], 0.50), ([(21.0, -1.6), (18.8, -5.4), (16.4, -8.4)], 0.50))]
LATERAL = (smooth([(28.5, 9.0), (33, 13.0), (40, 15.6), (48, 16.4), (56, 15.6), (61, 13.6)]), np.array([(60, 4.0), (70, 2.8), (81, 1.9)]))
MIDDLE = np.array([50.0, 3.0])


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def reach_of(line):
    """Distance of an outline from the middle of the disc, by direction in degrees: 0 the tail, 90 the back."""
    at = np.linspace(0, len(line) - 1, 600)
    way = np.stack([np.interp(at, range(len(line)), np.asarray(line)[:, i]) for i in range(2)], axis=1) - MIDDLE
    angle, far = np.degrees(np.arctan2(way[:, 1], way[:, 0])), np.hypot(*way.T)
    order = np.argsort(angle)
    return angle[order], far[order]


FLESH = {side: reach_of(smooth(np.stack([OUTLINE.at, OUTLINE.columns[name]], axis=1)[2:-1])) for side, name in ((1, "top"), (-1, "bot"))}
FIN = {1: reach_of(np.concatenate([DORSAL_SPINES, smooth(DORSAL_TOP), smooth(DORSAL_REAR)])), -1: reach_of(np.concatenate([ANAL_SPINES, smooth(ANAL_EDGE), smooth(ANAL_REAR)]))}


def around(d, h):
    """Direction from the middle of the disc (0 the tail, 180 the head, on either side), how far a place lies
    outside the flesh, and the width of the fin there."""
    angle, far = np.degrees(np.arctan2(h - MIDDLE[1], d - MIDDLE[0])), np.hypot(d - MIDDLE[0], h - MIDDLE[1])
    pick = lambda table: np.where(angle > 0, np.interp(angle, *table[1]), np.interp(angle, *table[-1]))
    flesh = pick(FLESH)
    return np.abs(angle), far - flesh, np.maximum(pick(FIN) - flesh, 0.5)


def dark_rim(d, h):
    """The dark band at the root of both fins, half on the flesh, half on the fin; broader and darker behind."""
    angle, out, _ = around(d, h)
    hind = step(125, 40, angle)
    return (0.62 + 0.18 * hind) * step(-3.6, -0.4, out) * step(2.4 + 1.4 * hind, 0.8 + 1.0 * hind, out) * step(158, 138, angle) * step(9, 15, angle)


def bars(d, h):
    """How dark the bars are, 0..1."""
    lean = np.interp(h, [-30, -10, 10, 36], [-6.8, -3.9, 0.0, 1.0])
    dark = np.zeros(np.shape(d))
    for place, strength, wide in BARS:
        centre = place + lean * np.interp(place, [60, 80], [1.0, 0.35]) + 0.45 * np.sin(h * 0.16 + place)
        dark = np.maximum(dark, strength * step(wide + 1.0, wide - 1.0, np.abs(d - centre)))
    distance, _ = polyline_distance(d, h, EYE_BAR)
    wide = np.interp(h, [-12, -2, 6, 14, 26], [0.9, 1.4, 2.4, 2.6, 2.0])
    dark = np.maximum(dark, np.interp(h, [-12, -3, 6, 12], [0.0, 0.34, 0.60, 0.72]) * step(wide + 0.8, wide - 0.6, distance))
    return np.maximum(dark, 0.88 * step(2.0, 1.1, polyline_distance(d, h, TAIL_BAR)[0]))


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    angle, out, _ = around(d, h)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = ramp(t, [0.0, 0.10, 0.24, 0.44, 0.66, 0.88, 1.0], [BACK, (112, 68, 38), (184, 114, 52), FLANK, LOWER, (190, 114, 50), (150, 88, 42)])
    colour = mix(colour, BREAST, 0.80 * step(36, 22, d) * step(-2, -10, h))
    colour = mix(colour, (178, 104, 48), 0.40 * step(62, 80, d))
    # Scales in level rows: a soft seam below each row, and some scales a little lighter or redder.
    row = (h + 0.04 * d + 0.35 * np.sin(d * 0.27)) / 1.60
    scale = d / 2.3 + 0.5 * (np.floor(row) % 2)
    chance = cell_random(np.floor(scale), np.floor(row), 7)
    body = step(20, 28, d) * step(1.0, 0.9, t)
    colour = colour + (body * (12 * (chance - 0.5) - 13 * np.clip(1 - np.abs(row % 1.0 - 0.15) / 0.24, 0, 1)))[..., None] * (1.0, 0.95, 0.75)
    colour = mix(colour, (176, 92, 44), 0.42 * body * step(0.45, 0.80, noise(d * 0.42, h * 0.62, 4)))
    colour = mix(colour, (206, 172, 118), 0.34 * body * step(0.55, 0.85, noise(d * 0.50 + 9, h * 0.75, 5)))
    colour = np.where((d < 30)[..., None], paint_head(colour, h, d, t), colour)
    # bars, through which the scales shine a little
    colour = mix(colour, np.array(BAR) + (10 * (chance - 0.5) * body)[..., None], bars(d, h))
    colour = mix(colour, RIM, 0.9 * dark_rim(d, h))
    # Blue: wavy lines that follow the back, and broken ones above the anal fin; the middle of the flank has none.
    wave = lambda depth: out + depth + 0.55 * np.sin(np.radians(angle) * 14 + 1.4 * depth) + 0.25 * np.sin(np.radians(angle) * 31 + depth)
    for depth, start, end, strength in ((4.6, 152, 50, 0.66), (7.6, 150, 74, 0.56), (10.6, 146, 92, 0.42), (13.8, 142, 108, 0.30)):
        dash = step(-0.92, -0.65, np.sin(np.radians(angle) * 9 + depth * 2.1))
        colour = mix(colour, BLUE, (h > 0) * strength * dash * step(0.85, 0.35, np.abs(wave(depth))) * step(start, start - 8, angle) * step(end, end + 18, angle))
    for depth, start, end, strength in ((3.6, 134, 20, 0.72), (6.6, 128, 26, 0.56), (9.8, 118, 40, 0.36)):
        dash = step(-0.80, -0.45, np.sin(np.radians(angle) * 13 + depth * 1.7))
        colour = mix(colour, BLUE, (h < 0) * strength * dash * step(0.85, 0.35, np.abs(wave(depth))) * step(start, start - 12, angle) * step(end, end + 14, angle))
    for line, wide in HEAD_LINES:
        colour = mix(colour, BLUE, 0.92 * step(wide + 0.12, wide - 0.28, polyline_distance(d, h, line)[0]))
    # the lateral line in its two pieces, as in all cichlids
    for line in LATERAL:
        colour = mix(colour, (232, 190, 128), 0.42 * (np.floor(d / 1.15) % 2 == 0) * step(0.55, 0.25, polyline_distance(d, h, line)[0]))
    return colour


def paint_head(colour, h, d, t):
    # olive brown from the lips over the forehead, golden cheeks
    brow = np.interp(d, [0, 4, 8, 12, 18, 30], [0.4, 3.0, 7.0, 10.5, 16.0, 26.0])
    colour = mix(colour, (236, 156, 66), 0.75 * step(28, 23, d) * step(brow, brow - 5, h))
    colour = mix(colour, (150, 98, 54), 0.80 * step(brow - 3, brow + 2.5, h) * step(29, 22, d))
    colour = mix(colour, (176, 134, 82), 0.70 * step(9.0, 3.0, d))
    colour = mix(colour, (190, 122, 50), 0.45 * step(0.86, 1.0, t))
    # cheek and gill cover: each plate bright before its edge, a crease behind it
    for line, dark, light, wide in ((GILL, 0.70, 0.40, 1.0), (CHEEK, 0.40, 0.30, 0.7)):
        distance, _ = polyline_distance(d, h, line)
        front = inside(d, h, np.concatenate([line, [(6, -6), (8, 6)]]))
        colour = mix(colour, (246, 190, 88), light * front * step(3.6, 1.2, distance))
        colour = mix(colour, (104, 58, 28), dark * ~front * step(wide + 0.6, wide * 0.4, distance))
    away = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    colour = mix(colour, (78, 48, 32), 0.75 * step(1.40, 1.12, away))
    # nostril and lips
    colour = mix(colour, (72, 44, 28), 0.8 * (np.hypot(d - 6.3, h - 4.6) < 0.60))
    colour = mix(colour, (228, 166, 124), 0.80 * step(3.6, 2.6, d) * step(2.3, 1.5, h - mouth(d)))
    return mix(colour, (96, 54, 38), 0.80 * (d < MOUTH_CORNER + 0.5) * (np.abs(h - mouth(d)) < 0.5))


def paint_jaw(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [0, 1.2, 3.0], [(236, 172, 130), (226, 160, 112), (200, 132, 72)])
    colour = mix(colour, (96, 54, 38), 0.6 * (np.abs(h - mouth(d)) < 0.35))
    return mix(colour, (150, 98, 58), 0.5 * step(2.4, 3.2, d) * step(0.6, 1.4, k))


def paint_eye(attrs):
    """A large eye: the iris red, amber around the pupil, a dark rim. The first bar darkens it above."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(226, 66, 40), (208, 42, 32), (146, 26, 28)])
    colour = np.where((radius < 0.60)[..., None], (244, 146, 62), colour)
    colour = np.where((radius <= 0.49)[..., None], (12, 10, 16), colour)
    colour = np.where((radius > 0.88)[..., None], (58, 32, 26), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (240, 246, 250), colour)


def fan(rays, count):
    """All rays of a fin, from the few that are given."""
    rays = np.asarray(rays, float)
    at = np.linspace(0, len(rays) - 1, count)
    return np.stack([[np.interp(at, range(len(rays)), rays[:, i, j]) for j in range(2)] for i in range(2)]).transpose(2, 0, 1)


def ray_lines(m, half=0.42):
    """1 on a ray, 0 between two."""
    return step(half + 0.22, half - 0.22, m.ray)


def saw(d, h, line, count, deep):
    """Cuts notches between the spines along an edge: how far the edge draws back at each place."""
    _, where = polyline_distance(d, h, line)
    return deep * ((where * count) % 1.0)


def paint_rim(d, h, rays, count, outline, spines, notches):
    """Dorsal and anal fin, which mirror each other: a dark band at the root, stripes of blue and rust that run
    backwards and out, a thin red edge, and a clear hind end with a few blue dots."""
    m = FinMap(d, h, fan(rays, count))
    on_ray = ray_lines(m)
    angle, out, wide = around(d, h)
    share = np.clip(out / wide, 0, 1)
    clear = step(44, 30, angle) * step(0.38, 0.66, share)       # how much it belongs to the clear hind end
    turn = angle + 2.1 * out + 1.3 * np.sin(out * 0.50 + angle * 0.13)
    stripe = np.sin(2 * np.pi * turn / 11.0) - 1.1 * step(0.74, 0.88, noise(turn / 5.5, out / 2.8, 11))
    colour = mix(np.broadcast_to(np.array(RUST, float), (*d.shape, 3)), BLUE_DEEP, step(-0.45, -0.05, stripe))
    colour = mix(colour, BLUE, step(0.05, 0.55, stripe))
    glass = mix(np.broadcast_to(np.array(CLEAR, float), (*d.shape, 3)), (176, 146, 106), 0.55 * on_ray)
    dots = (stripe > 0.25) & (np.sin(2 * np.pi * out / 4.4) > 0.10) & (share < 0.86)
    glass = mix(glass, BLUE_DEEP, 0.60 * dots)
    colour = mix(colour, glass, clear)
    colour = mix(colour, (120, 60, 44), 0.16 * on_ray * (1 - clear))
    colour = mix(colour, RIM, np.minimum(1, 1.1 * dark_rim(d, h)))
    edge = wide - out
    colour = mix(colour, EDGE, 0.88 * step(1.9, 1.0, edge) * (1 - 0.75 * clear))
    # what lies hidden in the flesh looks like it, should it show where a joint bends
    colour = mix(colour, (122, 70, 40), step(-0.3, -1.6, out))
    alpha = inside(d, h, outline)
    # the tips of the spines and rays stand out a little
    near, _ = polyline_distance(d, h, spines)
    alpha &= ~((out > 0.6) & (near < saw(d, h, spines, notches, 1.25)))
    alpha &= ~((out > 0.6) & (m.ray > 0.62) & (edge < 0.7) & (d > spines[-1][0]))
    return colour, alpha


def paint_dorsal(d, h):
    return paint_rim(d, h, DORSAL_RAYS, 37, DORSAL, DORSAL_SPINES, 10)


def paint_anal(d, h):
    return paint_rim(d, h, ANAL_RAYS, 33, ANAL, ANAL_SPINES, 8)


def paint_caudal(d, h):
    """Clear in life, with pale rays: a smoky veil, frayed between the rays at its edge."""
    m = FinMap(d, h, fan(CAUDAL_RAYS, 13))
    on_ray = ray_lines(m, 0.45)
    colour = mix(ramp(d, [83, 90, 100], [(120, 92, 66), TAIL, (150, 146, 130)]), (196, 184, 152), 0.55 * on_ray)
    colour = mix(colour, BAR, bars(d, h))
    outer = np.minimum(polyline_distance(d, h, smooth(CAUDAL_UPPER))[0], polyline_distance(d, h, smooth(CAUDAL_LOWER))[0])
    gap = (m.ray > 0.55) & (m.along > 0.91) & (outer > 1.0)
    return colour, inside(d, h, CAUDAL) & ~gap


def paint_pectoral(p, q):
    """Clear in life: ochre rays over a veil, open between the rays."""
    m = FinMap(p, q, fan(PECTORAL_RAYS, 8))
    on_ray = ray_lines(m, 0.40)
    colour = mix(ramp(p, [0, 4, 18], [(170, 100, 46), (196, 142, 82), (206, 178, 132)]), (238, 206, 150), 0.65 * on_ray)
    gap = (m.ray > 0.46) & (m.along > 0.42)
    return colour, inside(p, q, smooth(PECTORAL_OUTLINE, closed=True)) & ~gap


def paint_pelvic(p, q):
    """Red, with a light blue front edge at the root."""
    lines = 0.5 + 0.5 * np.sin((q - 0.05 * p) * 5.2)
    colour = mix(ramp(p, [0, 6, 18, 26], [(168, 72, 40), (196, 58, 36), (214, 66, 38), (232, 122, 62)]), (112, 34, 28), 0.40 * lines * step(14, 8, p))
    front = np.interp(p, [x for x, _ in PELVIC_OUTLINE[:5]], [y for _, y in PELVIC_OUTLINE[:5]])
    colour = mix(colour, BLUE, 0.80 * step(0.95, 0.60, q - front) * step(16, 11, p) * step(0, 2, p))
    return colour, inside(p, q, PELVIC_OUTLINE)


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (142, 82, 72), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("dorsal", paint_dorsal), ("anal", paint_anal), ("caudal", paint_caudal), ("pectoral", paint_pectoral), ("pelvic", paint_pelvic)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

FOLDED = 0.90   # height of the fins of the rim in flight; lower, their hind ends would rise off the stalk of the tail


def animations():
    clips = {}

    # Hovering among the roots: the pectoral fins fan in turn, the disc hangs still, the fins of the rim ripple.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.7, 50), ("tail", 1.6, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 22 * animkit.sine(phase, 4, l)), s * 10 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag * 0.6: (2.5 * animkit.sine(phase, 1, l + 40), 0, s * (2 + 3.0 * animkit.sine(phase, 1, l + 100))))
    for fin, lag in (("dorsal_fin_2", 150), ("anal_fin", 190)):
        idle.rotate(fin, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 2, l), 0))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, slow and stately: the pectoral fins row, 1.8 strokes a second; the disc stays stiff and
    # only the tail follows with a lazy beat of 1.2 a second.
    swim = animkit.Clip(1.6667, 40)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.2, 40), ("tail", 3.2, 90), ("caudal_fin", 8.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 24 * animkit.sine(phase, 3, l)), s * 12 * animkit.sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag * 0.4: (6 + 1.4 * animkit.sine(phase, 1, l), 0, s * 1.5))
    for fin, lag in (("dorsal_fin_2", 110), ("anal_fin", 130)):
        swim.rotate(fin, lambda phase, l=lag: (0, 1.6 * animkit.sine(phase, 2, l), 0))
    clips["swim"] = swim

    # Fleeing: five beats a second, the fins of the rim lowered a little, all paired fins pressed on.
    dart = animkit.Clip(0.2, 10)
    animkit.yaw_wave(dart, [("body", -2.0, 0), ("rear", 5.0, 45), ("tail", 8.0, 95), ("caudal_fin", 18.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, 0, sign * -2))
    for fin in ("dorsal_fin_1", "dorsal_fin_2", "anal_fin_2", "anal_fin"):
        dart.hold(fin, "scale", (1, FOLDED, 1))
    for fin in ("dorsal_fin_2", "anal_fin"):
        dart.rotate(fin, lambda phase: (0, 1.5 * animkit.sine(phase, 1, 95), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered so
    # that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -SNOUT * UNIT + 0.135 + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -11), ("tail", -10), ("caudal_fin", -18)):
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
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish = build()
    far, near = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {far} faces replace {near}")
    assert far * 2 < near, "the version seen from afar must have fewer than half of the faces it replaces"
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
