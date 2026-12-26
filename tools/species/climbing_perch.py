"""Climbing perch (Anabas testudineus): model, texture and animations.

    python tools/species/climbing_perch.py            writes the three asset files
    python tools/species/climbing_perch.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the snout to the edge of
the tail fin. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the snout, `h` the height above it, `y` the height above the entity's origin, where the
snout lies at SNOUT. Outlines are averaged from photographs of live and fresh fish exactly from the side.

A labyrinth fish that crosses land on its gill covers: thick and rounded in front, compressed at the tail, armoured
with large regular scales, the edge of the gill cover set with spines.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "climbing_perch"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.24
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent
EYE_DENSITY = 5.0
SNOUT = 21.6            # height of the snout; the deepest point of the belly lies at 0.2 units


def z(d):
    return np.asarray(d, float) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width. The depth hardly changes from the
# gill cover to the soft fins, then falls quickly to a deep, short tail stalk. The head is nearly as wide as the trunk.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -1.6, 2.70),
    (2.0, 3.5, -3.4, 4.00),
    (5.0, 5.7, -5.2, 5.30),
    (8.5, 8.0, -6.6, 6.25),
    (14.5, 11.3, -8.6, 7.50),
    (19.5, 13.8, -10.4, 8.15),
    (25.0, 16.0, -11.8, 8.40),
    (34.0, 17.3, -12.6, 8.05),
    (46.0, 17.2, -12.6, 7.05),
    (57.0, 15.8, -12.0, 5.75),
    (66.0, 12.9, -10.4, 4.35),
    (73.0, 8.7, -7.5, 3.05),
    (79.0, 6.0, -5.4, 2.05),
    (85.0, 5.7, -5.0, 0.0),
])
MOUTH_CORNER = 5.0
SEAM = 46.0
JOINTS = (SEAM, 73.0, 79.0)     # body | rear | tail | caudal fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Six facets a side, each looking a clearly different way.
HEAD_SHAPE = [(0.56, 0.035), (0.91, 0.18), (1.00, 0.52), (0.84, 0.77), (0.48, 0.945)]
BODY_SHAPE = [(0.48, 0.045), (0.84, 0.17), (1.00, 0.44), (0.88, 0.73), (0.52, 0.935)]
REAR_SHAPE = [(0.46, 0.050), (0.83, 0.18), (1.00, 0.45), (0.88, 0.72), (0.52, 0.920)]
TAIL_SHAPE = [(0.52, 0.060), (0.88, 0.20), (1.00, 0.47), (0.90, 0.74), (0.56, 0.930)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.70, 1.00, 0.85, 0.40, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very tip, and dropping towards the front of the eye."""
    return SNOUT + 0.1 - np.asarray(d) * 2.6 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of the
    gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.46 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.5):
    """Sweeps the sides of the foremost rings back, so that the blunt snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)),
                    (0.7 * w, m, z(d)), (0.35 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 14.5
EYE = dict(d=7.9, y=SNOUT + 1.5, radius=2.95)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.60, 0.03), (0.94, 0.15), (1.0, 0.0), (0.8, 0.0), (0.4, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section(CHEEK_AT, HEAD_SHAPE)
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of the head
    # stays flat, so that the eye can sit on it.
    eye = section(8.5, HEAD_SHAPE)
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (8.5 - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([23.2, 24.4, 25.5, 25.8, 24.6, 21.6, 18.6], HEAD_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.25)], axis=1)
    end = section(85.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-3.4, -2.0, -0.6, 0.0, -0.8, -2.2, -3.4)
    tip = snout(0.0, [(0.52, 0.10), (0.90, 0.40)])
    tip[:3, 2] += (0.7, 0.5, 0.2)       # the lips are the foremost part of the fish
    return [tip, snout(2.0, [(0.55, 0.06), (0.91, 0.28)]), corner, eye, cheek, section([19.6, 19.8, 20.2, 20.4, 19.6, 18.0, 16.4], HEAD_SHAPE), gill, shoulder,
            section([34, 34, 34, 34, 34, 33, 32], BODY_SHAPE), section(SEAM, BODY_SHAPE), section(57, REAR_SHAPE), section(66, REAR_SHAPE),
            section(JOINTS[1], TAIL_SHAPE), section(JOINTS[2], TAIL_SHAPE), end]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 9, 12, 13

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (350, 2), "eye": (350, 120), "jaw": (390, 120), "mouth": (456, 4), "gills": (468, 4), "spines": (480, 4),
          "pectoral": (413, 112), "dorsal": (2, 160), "anal": (256, 166), "pelvic": (424, 160)}
PATCH = 6  # side of the plain patches


def smooth(points, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        cut = np.stack([p[:-1] * 0.75 + p[1:] * 0.25, p[:-1] * 0.25 + p[1:] * 0.75], axis=1).reshape(-1, 2)
        p = np.concatenate([p[:1], cut, p[-1:]])
    return p


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def spiny(line, start, end, lengths, angles):
    """Spines that stand on the outline of the body and lean back by the given angles from upright."""
    down = -1 if line == "bot" else 1
    rays = []
    for d, length, angle in zip(np.linspace(start, end, len(lengths)), lengths, np.radians(np.linspace(*angles, len(lengths)))):
        base = float(OUTLINE(line, d))
        rays.append(((d, base), (d + length * np.sin(angle), base + down * length * np.cos(angle))))
    return rays


def soft(line, start, end, edge, count):
    """Soft rays from evenly spaced places on the body to evenly spaced places on the rounded edge of the fin."""
    return [((d, float(OUTLINE(line, d))), tuple(tip)) for d, tip in zip(np.linspace(start, end, count), spread(smooth(edge), count))]


# The unpaired fins in (d, h): a long row of spines and a short, rounded soft part in one fin. The dorsal fin has
# 17 spines and 9 soft rays, the anal fin 10 and 10.
DORSAL_SPINES, ANAL_SPINES = 17, 10
RAYS = {"dorsal": spiny("top", 25.5, 66.5, [3.6, 6.0, 7.7, 8.5, 8.7, 8.6, 8.3, 8.0, 7.6, 7.2, 6.8, 6.4, 6.0, 5.7, 5.5, 5.4, 5.6], (12, 46))
        + soft("top", 68.2, 75.6, [(73.4, 16.4), (76.6, 17.6), (80.0, 17.2), (83.0, 15.2), (84.4, 12.2), (83.6, 9.6), (80.6, 8.0)], 9),
        "anal": spiny("bot", 46.5, 65.0, [3.2, 4.8, 5.5, 5.6, 5.4, 5.1, 4.9, 4.8, 4.8, 5.0], (28, 50))
        + soft("bot", 66.2, 75.4, [(71.0, -14.6), (74.4, -15.8), (78.0, -15.6), (81.2, -13.6), (82.4, -10.8), (81.6, -8.6), (79.4, -7.4)], 10)}
# Faces of these fins, each a little larger than what the outline leaves of it. The dorsal fin's two parts meet on the
# upright line through the joint, about which they turn.
DORSAL_1 = [[(24.2, 12.6), (SEAM, 13.6), (SEAM, 26.6), (27.4, 26.6)]]
DORSAL_2 = [[(SEAM, 13.6), (66, 8.0), (71, 19.6), (SEAM, 26.6)], [(66, 8.0), (77, 4.0), (81, 18.2), (71, 19.6)], [(77, 4.0), (84.0, 7.4), (85.6, 13.0), (81, 18.2)]]
ANAL = [[(45.6, -9.6), (66, -6.6), (70, -15.2), (47.6, -17.6)], [(66, -6.6), (76, -3.6), (80, -16.6), (70, -15.2)], [(76, -3.6), (82.4, -7.0), (83.6, -11.4), (80, -16.6)]]


def fins():
    # Tail fin: a rounded paddle.
    tips = spread(smooth([(87.6, 11.0), (91.6, 13.8), (95.8, 13.6), (98.6, 10.4), (99.8, 5.6), (100.0, 0.4), (99.6, -4.6), (98.0, -9.2), (95.0, -12.2), (91.0, -12.4), (87.2, -9.8)]), 17)
    tips[:, 0] += 100.0 - tips[:, 0].max()
    caudal = [((80.6, SNOUT + y), (a, SNOUT + b)) for y, (a, b) in zip(np.linspace(5.4, -4.8, 17), tips)]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tip) for q, tip in zip(np.linspace(1.9, -1.9, 9), spread(smooth([(13.6, 4.6), (16.4, 4.0), (17.8, 2.0), (17.9, -0.4), (16.6, -2.8), (14.0, -4.5), (10.6, -5.2), (7.6, -4.8)]), 9))]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), [(11.6, 2.6), (13.0, 1.4), (13.2, -0.4), (12.0, -2.2), (9.8, -3.4), (7.0, -3.8)])]
    return {"caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=0.3, embed=2.4), "pectoral": Fin(pectoral, [0, 4, 8], pad=0.3, embed=1.6),
            "pelvic": Fin(pelvic, [0, 2, 5], pad=0.3, embed=1.6)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.7, SNOUT - 2.8, z(27.6)])
PECTORAL_ALONG = unit([0.46, -0.10, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.22, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, SNOUT - 11.9, z(30.5)])
PELVIC_ALONG = unit([0.34, -0.42, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, 0.90, 0]), PELVIC_ALONG))


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture: a whole number of texels."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def patch(name, count=4):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, SNOUT, 0))
    body = model.bone("body", "root", (0, SNOUT, z(34)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    # Both parts of the dorsal fin turn about the same point on the joint, so they can never part.
    for part, parent, line in (("dorsal_fin_1", "body", top), ("dorsal_fin_2", "rear", top), ("anal_fin", "rear", bot)):
        model.bone(part, parent, (0, float(line(SEAM)), z(SEAM)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING and k:            # the step behind the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    # Spines on the edge of the gill cover, in two groups above and below its notch. They stand off a little.
    edge = loft.rings[GILL_RING]
    at = lambda h: np.array([np.interp(-h, -(edge[1:6, 1] - SNOUT), edge[1:6, axis_]) if axis_ != 1 else SNOUT + h for axis_ in range(3)])
    for h, length in ((5.6, 1.7), (3.9, 2.1), (-1.0, 2.1), (-2.7, 1.7)):
        for side in (1, -1):
            points = [at(h + 0.65), at(h) + (0.35, 0.1 if h > 0 else -0.2, length), at(h - 0.65)]
            body.add([p * (side, 1, 1) for p in points], patch("spines", 3), outward=(side, 0.3, 0), island="spines")

    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index == FIRST_REAR else [0, 2, 3, 4, 6] if index == FIRST_TAIL else [0, 2, 4, 6]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), 0])
        inner = (ring - centre) * (0.76, 0.90, 1) + centre - (0, 0, 2.8)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (6, 0), flat[k], flat[k + 1], flat[k + 1] - (6, 0)], inside=(0, centre[1], ring[k, 2]), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, z(3.6)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        centre = np.array((0, front[0][1], front[3][2]))
        for points, js in (([centre, *front[:3]], (0, 0, 1, 2)), ([centre, front[2], front[3]], (0, 2, 3))):
            jaw.add([p * (side, 1, 1) for p in points], [chin.flat[0][j] + chin_corner + (1, 0) for j in js], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins on the midline.
    def flat_part(mesh, name, faces, every):
        start = corner_of(name, every)
        for face in faces:
            mesh.add([(0, SNOUT + h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", DORSAL_1, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", DORSAL_2, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("anal_fin"), "anal", ANAL, ANAL)
    parts = fins()
    parts["caudal"].add_to(caudal, (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    add_far(model, loft, corner, eye)
    return to_size(model), parts


def add_far(model, loft, corner, eye):
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.0205)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [lip_uv, lip_uv, throat_uv, throat_uv])):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(angles):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(EYE_RIM, -0.5), circle(0.74, 0.55)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.06, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The game halves
# the light on a flank that faces east or west, so the colours are painted lighter than in the photographs.

BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.36, 0.52, 0.68, 0.84, 1.00],
                 [(92, 88, 54), (106, 102, 62), (142, 138, 84), (188, 184, 114), (222, 214, 142), (244, 232, 170), (252, 240, 198), (252, 242, 210)])
HEAD_TO_THROAT = ([0.00, 0.12, 0.28, 0.46, 0.62, 0.78, 1.00],
                  [(88, 84, 52), (104, 100, 60), (144, 138, 82), (190, 180, 108), (216, 204, 134), (238, 226, 172), (246, 234, 200)])
DARK = (44, 42, 30)
PITCH, ROW = 8, 7       # texels from scale to scale along a row, and from row to row: about 28 in the row on the middle of the flank
# Faint crossbars, clearest on the rear half: where they stand, half width, strength.
BARS = [(31.0, 1.5, 0.16), (37.0, 1.6, 0.22), (43.0, 1.6, 0.30), (49.0, 1.6, 0.40), (55.0, 1.6, 0.48), (60.8, 1.5, 0.54), (66.4, 1.4, 0.56), (71.8, 1.3, 0.52)]
PREOPERCLE = [(15.0, 7.0), (15.2, 1.0), (14.6, -3.4), (12.8, -5.9), (10.0, -6.6)]


def scales(xs, ys):
    """Large regular scales in staggered rows. Each is an oval that covers the front of those behind it, so that only its round
    hind edge shows. Returns how far each texel is from that edge, in texels, how far it lies in front of it as a
    share of the visible part, and a random number of its scale."""
    long, high = PITCH * 1.0, ROW * 1.12
    first, near, own = np.full(np.shape(xs), np.inf), np.zeros(np.shape(xs)), np.zeros(np.shape(xs))
    for down in (-1, 0, 1):
        row = np.floor((ys + 0.5) / ROW) + down
        reach = long * np.sqrt(np.clip(1 - ((ys + 0.5 - (row + 0.5) * ROW) / high) ** 2, 0, None))
        shift = PITCH / 2 * np.mod(row, 2)
        # the foremost scale of this row that still reaches here
        column = np.ceil((xs - reach - shift) / PITCH)
        middle = column * PITCH + shift
        on_top = (reach > 0) & (np.abs(xs - middle) <= reach) & (middle < first)
        first = np.where(on_top, middle, first)
        near = np.where(on_top, middle + reach - xs, near)
        own = np.where(on_top, cell_random(column, row, 5), own)
    return near, np.clip(near / PITCH, 0, 1), own


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    near, ahead, own = scales(xs, ys)

    # Trunk: olive back, brassy flank, pale yellowish belly.
    colour = ramp(t, *BACK_TO_BELLY)
    colour = mix(colour, (172, 206, 164), 0.34 * step(0.18, 0.34, t) * step(0.74, 0.52, t) * (0.55 + 0.45 * noise(d / 6, t * 5, 9)))
    colour *= np.interp(t, [0.0, 0.08, 0.20, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.94, 1.0, 1.07, 1.02, 0.97, 0.90, 0.98, 1.0])[..., None]
    colour *= (1 + 0.09 * (noise(d / 5, t * 7, 1) - 0.5))[..., None]
    bars = np.zeros(np.shape(d))
    wobble = 1.6 * (noise(d / 4, t * 9, 3) - 0.5)
    for at, half, strength in BARS:
        blot = 0.45 + 0.55 * step(0.30, 0.62, noise(d / 2.6 + at, t * 13, 21))      # broken up along the scales
        bars = np.maximum(bars, strength * blot * step(half + 0.6, half - 0.5, np.abs(d + wobble - at + 2.0 * (t - 0.4))))
    colour = mix(colour, (66, 64, 44), 0.78 * bars * step(0.06, 0.16, t) * step(0.86, 0.66, t))
    scaled = step(1.02, 0.80, t) * step(84.0, 80.0, d)
    colour *= (1 + scaled * (0.05 * (own - 0.5) + 0.11 * step(0.75, 0.30, ahead) * step(0.10, 0.24, ahead)))[..., None]
    colour = mix(colour, colour * 0.62 + np.array((6, 6, 2)), scaled * step(1.9, 0.7, near) * (1 - 0.40 * step(0.55, 0.85, t)))
    # lateral line: broken, the front piece high on the flank, the rear one a few scales lower
    line = np.where(d < 58, np.interp(d, [25, 40, 58], [0.29, 0.27, 0.29]), 0.45)
    colour = mix(colour, (70, 70, 46), 0.45 * (np.abs(t - line) < 0.012) * (np.mod(xs, 8) < 4) * (d > 27) * (d < 79))
    colour *= (1 - 0.24 * step(0.035, 0.0, t) * (d > 25) * (d < 77) - 0.14 * step(0.97, 1.0, t) * (d > 46) * (d < 77))[..., None]
    # dark spot at the root of the tail fin, and the fin's own colour beyond it
    colour = mix(colour, (134, 128, 84), 0.85 * step(80.5, 84.5, d + 0.10 * np.abs(h) ** 1.4))
    spot = np.hypot((d - 79.2) / 2.3, (h - 0.6) / 2.6)
    colour = mix(colour, (168, 168, 108), 0.35 * step(1.9, 1.3, spot) * step(1.0, 1.25, spot))
    colour = mix(colour, (44, 42, 32), 0.74 * step(1.15, 0.55, spot))
    # shadow under the edge of the gill cover; pale skin where the pectoral fin grows
    colour *= (1 - 0.34 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 0.6) * (k < 5.4))[..., None]
    colour = mix(colour, (222, 190, 126), 0.55 * step(1.1, 0.7, np.hypot((d - 27.8) / 1.5, (h + 2.8) / 2.6)))

    head = paint_head(d, h, k, ring, t, xs, ys, near, ahead, own)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(d, h, k, ring, t, xs, ys, near, ahead, own):
    head = ramp(t, *HEAD_TO_THROAT)
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.84, 0.94, 1.0], [0.86, 0.95, 1.05, 1.0, 0.97, 0.90, 0.98, 1.0])[..., None]
    head = mix(head, (98, 94, 62), 0.55 * step(6.5, 1.0, d) * step(0.70, 0.35, t))
    head *= (1 + 0.14 * (noise(d / 2.4, t * 12, 2) - 0.5) + 0.05 * (cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    socket = np.hypot(d - EYE["d"], h - (EYE["y"] - SNOUT)) / EYE["radius"]

    # the cheek, then the gill cover behind the groove at the edge of the preopercle
    groove, along = polyline_distance(d, h, PREOPERCLE)
    behind = (d > np.interp(h, [-6.6, -5.9, -3.4, 1.0, 7.0], [10.0, 12.8, 14.6, 15.2, 15.0])) & (h < 9)
    cheek = ~behind & (d > 6) & (h < 6) & (t < 0.86) & (t > 0.22)
    cover = behind * step(0.18, 0.34, t) * step(0.90, 0.80, t)
    head = mix(head, (206, 196, 104), 0.38 * cheek * step(6.0, 3.0, h))
    head = mix(head, (164, 190, 124), 0.34 * cover * (0.4 + 0.6 * noise(d / 3, h / 3, 4)))
    # nape, cheek and gill cover wear scales too, less marked than those of the trunk
    scaled = np.maximum(0.95 * step(15.5, 18.5, d), 0.50 * cheek * step(9.5, 11.5, d)) * (socket > 1.3) * step(0.98, 0.84, t)
    head *= (1 + scaled * 0.09 * step(0.75, 0.30, ahead) * step(0.10, 0.24, ahead))[..., None]
    head = mix(head, head * 0.70, scaled * step(1.9, 0.7, near))
    # dark stripe from the corner of the mouth under the eye to the gill cover, between two light ones
    below = h - np.interp(d, [4.0, 9.0, 14.5, 18.0], [-2.7, -4.0, -5.2, -5.8])
    reach = step(3.6, 4.6, d) * step(16.0, 13.5, d)
    head = mix(head, (234, 226, 150), 0.55 * reach * step(1.9, 1.3, np.abs(below)))
    head = mix(head, (62, 60, 40), 0.74 * reach * step(0.78, 0.48, np.abs(below + 0.3 * (noise(d, h, 6) - 0.5))))
    # relief of the groove: dark line, light rim in front, shade behind
    head *= (1 - 0.15 * behind * step(1.7, 0.4, groove))[..., None]
    head = mix(head, (240, 230, 160), 0.30 * ~behind * step(1.1, 0.8, groove) * step(0.3, 0.5, groove))
    head = mix(head, (60, 56, 38), 0.74 * step(0.40, 0.18, groove))

    # edge of the gill cover: dark membrane, teeth like a saw below, the black spot in its notch
    from_edge = GILL_RING - ring
    head = mix(head, (232, 222, 166), 0.50 * step(0.24, 0.17, from_edge) * (k > 1.9) * (k < 5.3))
    teeth = np.mod(ys, 4) < 2
    head = mix(head, (66, 58, 40), 0.72 * (from_edge < np.where(teeth, 0.17, 0.07)) * (k > 1.7) * (k < 5.6))
    spot = np.hypot((d - 24.6) / 1.8, (h - 1.4) / 1.9)
    head = mix(head, (28, 28, 26), 0.92 * step(1.12, 0.85, spot))
    head = mix(head, head * 0.86, step(0.82, 0.86, t) * step(9, 11, d) * step(0.985, 0.95, t) * (np.mod(t * 30, 1) < 0.35))

    # the eye sits in a dark ring; nostrils; the lips
    head = mix(head, (70, 64, 42), 0.62 * step(1.30, 1.20, socket))
    head *= (1 - 0.12 * step(1.75, 1.2, socket))[..., None]
    rise = h - (mouth(d) - SNOUT)       # above the line of the mouth
    lip = (d < 5.8) & (rise > 0) & (t > 0.2)
    head = mix(head, (188, 176, 116), 0.70 * lip * (rise < 1.05))
    head = mix(head, (78, 72, 48), 0.55 * lip * (rise >= 1.05) * (rise < 1.4))
    head = mix(head, (58, 44, 34), 0.85 * (d < 5.8) * (rise < np.where(d > MOUTH_CORNER, 0.12, 0.28)) * (rise > np.where(d > MOUTH_CORNER, -0.2, -2)) * (t > 0.2))
    return mix(head, (40, 38, 28), 0.85 * step(0.50, 0.30, np.hypot(d - 3.4, h - 2.5)))


def paint_jaw(attrs):
    y, d, k, t = (attrs[..., i] for i in (1, 2, 3, 5))
    d = d + 50
    colour = ramp(t, [0.0, 0.2, 0.5, 1.0], [(170, 158, 104), (200, 188, 128), (226, 214, 160), (242, 230, 194)])
    colour = mix(colour, (112, 104, 70), 0.75 * step(3.0, 0.8, d) * step(1.0, 0.4, t))
    colour *= (1 + 0.08 * (noise(d / 1.6, t * 6, 6) - 0.5))[..., None]
    return mix(colour, (96, 82, 56), 0.65 * (t < 0.06))


def paint_eye(attrs):
    """Golden-red iris with a bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(190, 88, 40), (214, 116, 46), (226, 146, 66)])
    colour = mix(colour, (128, 60, 34), 0.60 * step(0.74, 0.92, radius))
    colour = mix(colour, (246, 206, 110), 0.88 * step(0.70, 0.62, radius))
    colour = np.where((radius < 0.54)[..., None], (16, 15, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (58, 50, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.26)) < 0.105)[..., None], (250, 248, 238), colour)


def paint_midline(name, d, h):
    """Dorsal and anal fin: pale spines before a smoky, notched membrane, then the dusky soft part with light rays."""
    m = FinMap(d, h, RAYS[name])
    count = DORSAL_SPINES if name == "dorsal" else ANAL_SPINES
    line = "top" if name == "dorsal" else "bot"
    spines = m.cell < count - 1
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(132, 128, 88), (160, 156, 116), (146, 140, 104)])
    colour *= (1 + 0.10 * (noise(d / 2, h / 2, 7) - 0.5) - 0.16 * (m.across > 0.5) * spines)[..., None]
    dusky = ramp(m.along, [0.0, 0.45, 0.85, 1.0], [(142, 136, 90), (128, 120, 80), (116, 108, 74), (164, 148, 96)])
    share = step(count - 2.5, count, m.cell + m.across)
    colour = mix(colour, dusky, share)
    light = ramp(m.along, [0.0, 0.7, 1.0], [(214, 204, 152), (222, 214, 166), (196, 186, 138)])
    rays = m.ray < np.where(spines, 0.26, 0.17)
    colour = mix(colour, np.where(spines[..., None], light, (170, 160, 108)), np.where(spines, 0.95, 0.62) * rays)
    # the skin is tied to each spine below its tip and falls towards the next one
    limit = np.where(spines, 0.96 - 0.40 * m.across ** 0.75, 1 - 0.05 * np.sin(np.pi * m.across))
    inside = m.inside & (m.along <= limit) & (m.along > -0.1) | (rays & (m.along <= 1.02))
    # below the skin of the body the sheet runs on, so that no gap opens at its root
    root = (h < OUTLINE("top", d) + 0.5 if line == "top" else h > OUTLINE("bot", d) - 0.5) & (d > RAYS[name][0][0][0] - 0.3) & (d < RAYS[name][-1][0][0] + 0.8)
    inside &= (h < np.interp(d, [61, 66, 71, 72], [40, 18.4, 18.4, 17.7])) if line == "top" else True     # no loose bits before the soft part
    return colour, inside | root


def fan(m, limit):
    return m.inside & (m.along <= limit) | ((m.ray < 0.17) & (m.along <= 1) & m.inside)


def paint_caudal(m):
    """Dusky olive with light rays, which fork towards the pale edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.86, 1.0], [(132, 126, 82), (142, 134, 86), (132, 124, 82), (120, 112, 76), (172, 156, 102)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.13) & (m.along > 0.55)
    colour = mix(colour, (178, 170, 114), 0.62 * ((m.ray < 0.16) | twig))
    return colour, fan(m, 1 - 0.035 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Yellowish olive with darker rays."""
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(158, 134, 80), (186, 166, 92), (202, 186, 108), (218, 204, 138)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.13) & (m.along > 0.6)
    colour = mix(colour, (142, 126, 72), 0.55 * ((m.ray < 0.16) | twig) * step(0.05, 0.25, m.along))
    return colour, fan(m, 1 - 0.06 * np.sin(np.pi * m.across))


def paint_pelvic(m):
    """Yellowish, orange towards the root, with a stout pale spine in front."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(204, 186, 132), (206, 180, 120), (204, 180, 124), (216, 202, 156)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.14) & (m.along > 0.45)
    colour = mix(colour, (166, 128, 74), 0.55 * ((m.ray < 0.17) | twig))
    colour = np.where(((m.position < 0.07) & m.inside)[..., None], (228, 214, 172), colour)
    return colour, fan(m, 1 - 0.10 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (150, 96, 88)), ("gills", (66, 54, 38)), ("spines", (226, 214, 160))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name in ("dorsal", "anal", *painters):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painters[name](FinMap(p, q, parts[name].rays)) if name in painters else paint_midline(name, p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 17 * sine(phase, 4, l)), s * 9 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 5 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.2 * sine(phase, 1, 120), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.4 * sine(phase, 1, 160), 0))
    idle.track("root", "position", lambda phase: (0, 0.022 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: two beats a second, small, for a slow fish; the wave grows towards the tail.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.4, 50), ("tail", 7.5, 105), ("caudal_fin", 11.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 9 * sine(phase, 2, l)), s * 5 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 3))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.0, 50), ("tail", 14.0, 105), ("caudal_fin", 18.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 10, 0))
    # The roots of these fins slope: made lower they would leave the body behind, so they are also tilted into it.
    for fin, share, tilt in (("dorsal_fin_1", 0.42, 0.0), ("dorsal_fin_2", 0.42, -10.0), ("anal_fin", 0.55, 5.0)):
        dart.hold(fin, "scale", (1, share, 1))
        dart.hold(fin, "rotation", (tilt, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Bursts in which head and tail curl up off the ground and slap back,
    # then a short pause with a twitch.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 9.6 + 6.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 8 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others while it takes a breath of air.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (20, 0, 0))
    clips["gape"] = gape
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
    fish, fin_parts = build()
    # A unit test wants the simple bones to have fewer than half the faces of those they replace.
    replaced, simple = sum(len(fish.mesh(name).faces) for name in fish.far), sum(len(mesh.faces) for mesh in fish.far.values())
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {simple} replace {replaced}")
    assert 2 * simple < replaced, "the version seen from afar has too many faces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
