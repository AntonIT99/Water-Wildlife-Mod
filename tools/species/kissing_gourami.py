"""Kissing gourami (Helostoma temminckii): model, texture and animations.

    python tools/species/kissing_gourami.py            writes the three asset files
    python tools/species/kissing_gourami.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to the edge of
the tail fin. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the snout, `h` the height above it, `y` the height above the entity's origin, where the
snout lies at SNOUT. Outlines are averaged from photographs of live and fresh wild fish exactly from the side.

A deep, compressed oval between two long fins that mirror each other, with a small pointed head that ends in thick
lips turned outward. This is the green form of the wild, not the pink one bred for aquaria.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "kissing_gourami"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.52
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.75          # texels per percent
EYE_DENSITY = 5.0
SNOUT = 26.7            # height of the snout; the deepest point of the belly lies at 0.2 units


def z(d):
    return np.asarray(d, float) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width. Hollow above the eye, then a high arched
# back; the belly runs straight down from the chin. Both fall steeply along the soft fins to a very short tail stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.7, -2.0, 2.30),
    (1.8, 3.0, -3.1, 3.15),
    (4.4, 3.9, -4.9, 2.85),
    (10.5, 7.5, -10.0, 4.85),
    (15.0, 10.9, -13.2, 5.75),
    (20.0, 14.3, -16.0, 6.35),
    (26.5, 17.5, -18.7, 6.90),
    (34.0, 19.6, -20.5, 7.10),
    (40.5, 20.3, -21.0, 6.85),
    (47.0, 20.1, -20.8, 6.25),
    (57.0, 19.0, -19.7, 5.00),
    (66.0, 16.6, -17.0, 3.70),
    (70.5, 13.9, -13.8, 3.00),
    (74.0, 9.5, -9.6, 2.45),
    (78.0, 5.7, -6.1, 1.80),
    (83.0, 5.6, -5.9, 0.0),
])
MOUTH_CORNER = 4.4
SEAM = 47.0
JOINTS = (SEAM, 74.0, 78.0)     # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Seven facets a side, each looking a clearly different way.
HEAD_SHAPE = [(0.52, 0.035), (0.90, 0.17), (1.00, 0.50), (0.93, 0.69), (0.72, 0.86), (0.36, 0.965)]
BODY_SHAPE = [(0.42, 0.035), (0.78, 0.13), (1.00, 0.39), (0.97, 0.61), (0.76, 0.82), (0.38, 0.955)]
REAR_SHAPE = [(0.40, 0.040), (0.76, 0.15), (1.00, 0.41), (0.96, 0.61), (0.74, 0.82), (0.38, 0.950)]
TAIL_SHAPE = [(0.50, 0.060), (0.86, 0.19), (1.00, 0.45), (0.97, 0.62), (0.80, 0.80), (0.46, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.40, 0.62, 0.66, 0.52, 0.20, 0.0)    # how far the gill cover stands out from the shoulder
CREASE = (0.0, 0.0, 0.25, 0.50, 0.55, 0.45, 0.0, 0.0)   # and the cheek from the gill cover


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very tip, and dropping towards its corner below the eye's middle."""
    return SNOUT + 0.1 - np.asarray(d) * 1.9 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of the
    gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(fx * w, b + fy * (m - b), z(d)) for fx, fy in ((1.0, 1.0), (0.94, 0.56), (0.72, 0.24), (0.36, 0.05), (0.0, 0.0))]


def rounded(ring, d, sweep=1.5):
    """Sweeps the sides of the foremost rings back, so that the broad lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides),
                    *((fx * w, m, z(d)) for fx in (1.0, 0.75, 0.5, 0.25, 0.0))], d)


EYE_AT, CHEEK_AT = 10.5, 15.0
EYE = dict(d=11.0, y=SNOUT + 0.3, radius=3.3)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.60, 0.05), (0.95, 0.24), *[(1.0, 0.0)] * 4])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section(CHEEK_AT, HEAD_SHAPE)
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of the head
    # stays flat, so that the eye can sit on it.
    eye = section(EYE_AT, HEAD_SHAPE)
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)

    def behind(edge, depth):
        return edge - np.stack([depth, np.zeros(POINTS), -0.25 * (np.array(depth) > 0)], axis=1)
    preopercle = section([20.2, 20.2, 20.4, 20.4, 20.0, 19.0, 17.4, 16.2], HEAD_SHAPE)
    gill = section([24.6, 25.6, 26.6, 27.0, 26.6, 25.0, 22.2, 19.6], HEAD_SHAPE)
    end = section(83.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.6, -1.6, -0.5, 0.0, 0.0, -0.6, -1.6, -2.6)
    tip = snout(0.0, [(0.55, 0.10), (0.92, 0.42)])
    tip[:3, 2] += (0.8, 0.6, 0.2)       # the edge of the upper lip is the foremost part of the fish
    return [tip, snout(1.8, [(0.56, 0.07), (0.92, 0.30)]), corner, eye, cheek, preopercle, behind(preopercle, CREASE), gill, behind(gill, STEP),
            section([34, 34, 34, 34, 34, 34, 33, 32], BODY_SHAPE), section(40.5, BODY_SHAPE), section(SEAM, BODY_SHAPE), section(57, REAR_SHAPE), section(66, REAR_SHAPE),
            section(70.5, REAR_SHAPE), section(JOINTS[1], TAIL_SHAPE), section(JOINTS[2], TAIL_SHAPE), end]


CORNER_RING, CHEEK_RING, PREOPERCLE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 7, 11, 15, 16

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "eye": (318, 2), "jaw": (358, 2), "mouth": (380, 4), "gills": (392, 4),
          "pectoral": (330, 110), "dorsal": (100, 176), "anal": (332, 176), "pelvic": (330, 148)}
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
# The unpaired fins in (d, h): a long, very low row of spines that runs on into a high, rounded soft lobe. Dorsal XVII, 15; anal XIV, 18.
DORSAL_SPINES, ANAL_SPINES = 17, 14
RAYS = {"dorsal": spiny("top", 28.5, 66.4, [1.6, 2.6, 3.3, 3.7, 3.9, 4.0, 4.1, 4.1, 4.1, 4.1, 4.2, 4.3, 4.5, 4.7, 5.0, 5.4, 5.8], (30, 48))
        + soft("top", 68.0, 77.4, [(72.6, 20.2), (77.6, 21.6), (83.0, 21.6), (85.0, 19.4), (84.4, 15.0), (82.8, 11.0), (80.6, 7.6)], 15),
        "anal": spiny("bot", 40.5, 63.8, [1.5, 2.4, 3.0, 3.4, 3.6, 3.7, 3.8, 3.9, 4.0, 4.2, 4.5, 4.8, 5.2, 5.7], (34, 48))
        + soft("bot", 65.2, 77.4, [(69.4, -21.6), (74.6, -23.2), (80.6, -23.8), (84.8, -22.4), (85.4, -17.6), (83.8, -12.4), (81.0, -8.2)], 18)}
# Faces of these fins, each a little larger than what the outline leaves of it. The dorsal fin's two parts meet on the
# upright line through the joint, about which they turn.
DORSAL_1 = [[(27.4, 14.6), (SEAM, 17.6), (SEAM, 24.6), (29.0, 21.4)]]
DORSAL_2 = [[(SEAM, 17.6), (64.0, 14.6), (68.6, 22.8), (SEAM, 24.6)], [(64.0, 14.6), (76.0, 3.6), (83.0, 23.0), (68.6, 22.8)], [(76.0, 3.6), (82.0, 6.4), (86.2, 17.0), (83.0, 23.0)]]
ANAL = [[(39.2, -18.0), (60.0, -16.4), (64.6, -24.4), (41.0, -24.4)], [(60.0, -16.4), (75.6, -4.2), (83.4, -25.2), (64.6, -24.4)], [(75.6, -4.2), (82.4, -6.8), (87.0, -18.0), (83.4, -25.2)]]


def fins():
    # Tail fin: cut almost straight, a little hollow, with rounded corners.
    tips = spread(smooth([(93.0, 11.8), (97.4, 12.8), (99.8, 11.4), (100.0, 7.0), (99.0, 0.0), (100.0, -7.4), (99.7, -11.8), (97.0, -13.2), (92.6, -12.2)]), 17)
    tips[:, 0] += 100.0 - tips[:, 0].max()
    caudal = [((78.6, SNOUT + y), (a, SNOUT + b)) for y, (a, b) in zip(np.linspace(5.4, -5.7, 17), tips)]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tip) for q, tip in zip(np.linspace(1.9, -1.9, 9), spread(smooth([(15.0, 3.4), (18.0, 2.8), (19.2, 1.0), (18.6, -1.2), (16.4, -3.2), (13.2, -4.4), (9.8, -4.7), (7.2, -4.2)]), 9))]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), [(14.6, 1.8), (13.2, 0.6), (11.6, -0.9), (9.8, -2.1), (7.9, -2.9), (5.8, -3.2)])]
    return {"caudal": Fin(caudal, [0, 2, 10, 13, 16], pad=0.3, embed=2.4), "pectoral": Fin(pectoral, [0, 4, 8], pad=0.3, embed=1.6),
            "pelvic": Fin(pelvic, [0, 2, 5], pad=0.3, embed=1.8)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.0, SNOUT - 8.4, z(28.6)])
PECTORAL_ALONG = unit([0.42, 0.04, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.24, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, SNOUT - 18.9, z(30.5)])
PELVIC_ALONG = unit([0.30, -0.36, 0.88])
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
            continue                        # the open mouth, closed inside by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i in (PREOPERCLE_RING, GILL_RING) and k:     # the steps behind the cheek and the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 7)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate, from the curved lip inwards, and the dark back of the mouth.
    body.add([tip[3], tip[3] * flip, tip[7]], patch("mouth", 3), outward=(0, -1, 0), island="mouth")
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[5] * flip, hinge[5]], patch("gills"), outward=(0, 0, -1), island="gills")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index == FIRST_REAR else [0, 2, 3, 4, 5, 7] if index == FIRST_TAIL else [0, 2, 4, 7]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), 0])
        inner = (ring - centre) * (0.76, 0.92, 1) + centre - (0, 0, 2.6)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (6, 0), flat[k], flat[k + 1], flat[k + 1] - (6, 0)], inside=(0, centre[1], ring[k, 2]), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(1.8), jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, z(3.6)), island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    jaw.add([front[0], front[0] * flip, (0, front[0][1], front[4][2])], patch("mouth", 3), outward=(0, 1, 0), island="mouth")
    for a, b in zip(chin.rings, chin.rings[1:]):
        jaw.add([a[0], a[0] * flip, b[0] * flip, b[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        centre = np.array((0, front[0][1], front[4][2]))
        for points, js in (([centre, *front[:3]], (0, 0, 1, 2)), ([centre, *front[2:]], (0, 2, 3, 4))):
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.0153)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv = loft.flat[0][WIDEST] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [lip_uv] * 4)):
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

BACK_TO_BELLY = ([0.00, 0.08, 0.18, 0.30, 0.45, 0.62, 0.80, 1.00],
                 [(86, 82, 54), (100, 98, 64), (132, 134, 88), (180, 182, 128), (214, 214, 164), (232, 230, 190), (244, 238, 208), (248, 240, 214)])
HEAD_TO_THROAT = ([0.00, 0.14, 0.30, 0.42, 0.52, 0.70, 1.00],
                  [(80, 76, 50), (94, 90, 58), (126, 124, 80), (186, 188, 132), (220, 222, 172), (236, 236, 198), (246, 242, 216)])
ROWS_AT = 88            # row of texels on the middle of the flank
PITCH, ROW = 5, 6       # texels from scale to scale along a row, and from row to row: about 40 scales along the flank
PREOPERCLE = [(20.2, 8.0), (20.4, 1.0), (20.0, -5.0), (18.8, -9.6), (16.4, -12.0)]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    # The rows draw together a little towards head and tail, and none is quite straight.
    level = np.round((ys - ROWS_AT) * (1 + 0.20 * ((d - 46) / 32) ** 2) + 2.6 * (noise(d / 9, ys / 30, 23) - 0.5))
    row, within = np.floor(level / ROW), np.mod(level, ROW)         # within: 0..5 across the row of scales
    along = np.mod(xs + PITCH // 2 * np.mod(row, 2) + (within == 4), PITCH)     # 0..4 along the scale, whose hind edge is round
    own = cell_random((xs + PITCH // 2 * np.mod(row, 2)) // PITCH, row, 5)

    # Trunk: brown back, silvery green flank, pale belly.
    colour = ramp(t, *BACK_TO_BELLY)
    colour = mix(colour, (184, 214, 176), 0.24 * step(0.20, 0.34, t) * step(0.80, 0.55, t) * (0.4 + 0.6 * noise(d / 7, t * 5, 9)))
    colour *= np.interp(t, [0.0, 0.08, 0.20, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.95, 1.0, 1.05, 1.03, 0.99, 0.92, 0.97, 1.0])[..., None]
    colour *= (1 + 0.09 * (noise(d / 5, t * 7, 1) - 0.5))[..., None]
    scaled = step(1.0, 0.86, t) * step(80.0, 77.0, d)
    colour *= (1 + scaled * 0.06 * (own - 0.5))[..., None]
    # The dark lines between the rows of scales: strongest in the middle of the flank and behind the gill cover's end.
    strong = np.interp(t, [0.06, 0.18, 0.32, 0.60, 0.76, 0.92], [0.12, 0.34, 0.70, 0.68, 0.28, 0.0]) * np.interp(d, [26, 36, 70, 78], [0.55, 1.0, 1.0, 0.6])
    strong *= 0.85 + 0.60 * (noise(d / 5, row * 1.7, 14) - 0.5)
    colour = mix(colour, (78, 74, 46), scaled * strong * np.select([within < 2, within == 2], [1.0, 0.38], 0.0))
    colour = mix(colour, (250, 242, 176), scaled * strong * 0.60 * (within >= 3))
    # hind edge of each scale, only a hint
    colour = mix(colour, colour * 0.72, scaled * 0.40 * (along == 0) * (within > 2))
    # lateral line: high in front, a second piece lower down on the rear
    line = np.where(d < 60, np.interp(d, [27, 40, 60], [0.27, 0.255, 0.28]), 0.44)
    colour = mix(colour, (66, 64, 42), 0.40 * (np.abs(t - line) < 0.011) * (np.mod(xs, 5) < 3) * (d > 27.5) * (d < 77))
    # brown edge along the roots of the long fins
    colour = mix(colour, (92, 84, 52), 0.55 * step(0.05, 0.0, t) * (d > 26))
    colour = mix(colour, (128, 116, 78), 0.55 * step(0.965, 1.0, t) * (d > 39))
    # dark bar at the root of the tail fin, and the fin's own colour beyond it
    colour = mix(colour, (132, 128, 90), step(79.4, 80.6, d))
    colour = mix(colour, (92, 86, 60), 0.45 * step(80.0, 81.5, d) * (np.mod(ys, 4) < 1))
    wobble = 0.5 * (noise(h / 1.6, d * 0, 8) - 0.5)
    colour = mix(colour, (56, 52, 34), 0.70 * step(1.75, 1.0, np.abs(d + wobble - 78.4)))
    # shadow under the edge of the gill cover, with the second short bar; dark root of the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 0.6) * (k < 6.4))[..., None]
    colour = mix(colour, (66, 60, 40), 0.55 * step(1.9, 0.6, d - np.interp(h, [-14, -8, 0, 8], [24.8, 26.2, 27.2, 26.4])) * step(-8.0, -5.5, h) * step(9.0, 6.5, h))
    spot = np.hypot((d - 28.4) / 1.5, (h + 8.4) / 2.7)
    colour = mix(colour, (104, 66, 56), 0.72 * step(1.10, 0.75, spot))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, h, k, ring, t, xs, ys), colour)


def paint_head(d, h, k, ring, t, xs, ys):
    head = ramp(t, *HEAD_TO_THROAT)
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.84, 0.94, 1.0], [0.90, 0.96, 1.03, 1.0, 1.0, 0.93, 0.98, 1.0])[..., None]
    # The dark of the back comes down to a line from the mouth through the eye; below it the cheek shines.
    crown = h - np.interp(d, [0, 4.4, 8.0, 14.0, 20.0, 27.0], [-2.6, -1.8, -0.6, 2.6, 6.4, 8.6])
    head = mix(head, (92, 88, 58), 0.80 * step(-0.5, 1.4, crown))
    head = mix(head, (226, 230, 176), 0.55 * step(0.0, -1.6, crown) * (t < 0.9))
    head *= (1 + 0.12 * (noise(d / 2.4, t * 12, 2) - 0.5) + 0.05 * (cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    socket = np.hypot(d - EYE["d"], h - (EYE["y"] - SNOUT)) / EYE["radius"]

    groove, _ = polyline_distance(d, h, PREOPERCLE)
    behind = ring > PREOPERCLE_RING
    cheek = ~behind * (d > 7) * step(0.0, -2.0, crown)
    cover = behind * step(8.0, 5.0, h) * step(0.93, 0.84, t)
    head = mix(head, (198, 220, 166), 0.34 * cheek * noise(d / 2.6, h / 2.6, 4))
    head = mix(head, (222, 206, 164), 0.50 * cover * step(21.5, 23.5, d))
    # scales on cheek, nape and gill cover, only hinted at
    scaled = np.maximum(0.8 * cheek, 0.6 * step(14, 17, d)) * (socket > 1.3) * step(0.98, 0.88, t)
    row = np.floor(ys / 5)
    head = mix(head, head * 0.86, scaled * (np.mod(xs + 2 * np.mod(row, 2), 5) == 0) * (np.mod(ys, 5) > 0))
    head = mix(head, head * 0.93, scaled * (np.mod(ys, 5) == 0))
    # edge of the cheek: light rim, then the first short dark bar on the gill cover
    head = mix(head, (244, 242, 200), 0.45 * ~behind * step(1.5, 0.9, groove) * (h < 6) * (h > -11))
    head = mix(head, (68, 62, 42), 0.66 * behind * step(2.0, 0.7, groove) * step(8.5, 6.0, h) * step(-12.5, -9.5, h))
    # edge of the gill cover: light bone, dark skin
    from_edge = GILL_RING - ring
    head = mix(head, (240, 232, 190), 0.45 * step(0.34, 0.24, from_edge) * (k > 1.9) * (k < 6.2))
    head = mix(head, (72, 62, 44), 0.72 * (from_edge < 0.09) * (k > 1.7) * (k < 6.3))
    head = mix(head, head * 0.88, step(0.86, 0.90, t) * step(10, 12, d) * step(0.99, 0.96, t) * (np.mod(t * 30, 1) < 0.35))

    # the eye sits in a dark ring; nostrils; the thick lips with a fold behind them
    head = mix(head, (74, 66, 42), 0.60 * step(1.28, 1.18, socket))
    head *= (1 - 0.10 * step(1.65, 1.2, socket))[..., None]
    rise = h - (mouth(d) - SNOUT)       # above the line of the mouth
    lip = (d < 3.7) * (rise > 0)
    head = mix(head, (112, 100, 72), 0.85 * lip)
    head = mix(head, (166, 142, 108), 0.70 * lip * (rise < 1.2))
    head = mix(head, (56, 50, 34), 0.62 * step(0.75, 0.35, np.abs(d - 4.0 + 0.10 * rise)) * (rise > 0.3))
    head = mix(head, (58, 42, 34), 0.85 * (d < 4.9) * (rise < np.where(d > MOUTH_CORNER, 0.10, 0.28)) * (rise > np.where(d > MOUTH_CORNER, -0.25, -2)) * (t > 0.2))
    return mix(head, (38, 36, 26), 0.85 * step(0.50, 0.30, np.hypot(d - 6.4, h - 2.5)))


def paint_jaw(attrs):
    """The lower lip, as thick as the upper one, and the pale chin."""
    y, d, k, t = (attrs[..., i] for i in (1, 2, 3, 5))
    d = d + 50
    colour = ramp(t, [0.0, 0.3, 0.6, 1.0], [(214, 210, 158), (228, 226, 180), (238, 236, 200), (246, 242, 214)])
    lip = step(3.6, 3.0, d)
    colour = mix(colour, (166, 146, 108), 0.75 * lip * step(1.05, 0.75, t))
    colour = mix(colour, (112, 98, 68), 0.60 * step(0.7, 0.3, np.abs(d - 3.6)) * step(0.9, 0.6, t))
    colour *= (1 + 0.08 * (noise(d / 1.6, t * 6, 6) - 0.5))[..., None]
    return mix(colour, (92, 72, 52), 0.65 * (t < 0.06))


def paint_eye(attrs):
    """Amber iris, darker towards its edge, with a bright thin ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(208, 118, 52), (204, 108, 44), (168, 88, 40)])
    colour = mix(colour, (104, 58, 32), 0.65 * step(0.72, 0.92, radius))
    colour = mix(colour, (244, 196, 104), 0.85 * step(0.66, 0.58, radius))
    colour = np.where((radius < 0.50)[..., None], (16, 15, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (60, 52, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.10)[..., None], (250, 248, 238), colour)


def paint_midline(name, d, h):
    """Dorsal and anal fin: a low hem of brown spines, then the greyish green lobe with darker rays."""
    m = FinMap(d, h, RAYS[name])
    count = DORSAL_SPINES if name == "dorsal" else ANAL_SPINES
    line = "top" if name == "dorsal" else "bot"
    spines = m.cell < count - 1
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(112, 104, 68), (136, 128, 88), (124, 116, 80)])
    lobe = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(126, 122, 84), (170, 168, 130), (178, 176, 140), (146, 140, 110)])
    colour = mix(colour, lobe, step(count - 3.5, count + 1, m.cell + m.across))
    colour *= (1 + 0.10 * (noise(d / 2, h / 2, 7) - 0.5))[..., None]
    rays = m.ray < np.where(spines, 0.24, 0.16)
    colour = mix(colour, np.where(spines[..., None], (170, 158, 112), (92, 86, 60)), np.where(spines, 0.60, 0.58) * rays)
    # the skin is tied to each spine below its tip and falls towards the next one
    limit = np.where(spines, 0.98 - 0.22 * m.across ** 0.75, 1 - 0.04 * np.sin(np.pi * m.across))
    inside = m.inside & (m.along <= limit) & (m.along > -0.1) | (rays & (m.along <= 1.02) & m.inside)
    # below the skin of the body the sheet runs on, so that no gap opens at its root
    root = (h < OUTLINE("top", d) + 0.5 if line == "top" else h > OUTLINE("bot", d) - 0.5) & (d > RAYS[name][0][0][0] - 0.3) & (d < RAYS[name][-1][0][0] + 0.8)
    return colour, inside | root


def fan(m, limit):
    return m.inside & (m.along <= limit) | ((m.ray < 0.17) & (m.along <= 1) & m.inside)


def paint_caudal(m):
    """Greyish green with darker rays, which fork towards the edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.9, 1.0], [(132, 128, 90), (168, 166, 126), (178, 176, 138), (162, 158, 124), (134, 128, 98)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.13) & (m.along > 0.5)
    colour = mix(colour, (92, 86, 58), np.where(twig, 0.40, 0.56) * ((m.ray < 0.17) | twig))
    return colour, fan(m, 1 - 0.03 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Yellowish, clearer than the other fins, with brown rays."""
    colour = ramp(m.along, [0.0, 0.12, 0.6, 1.0], [(140, 96, 66), (206, 184, 112), (212, 200, 134), (222, 214, 162)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.13) & (m.along > 0.6)
    colour = mix(colour, (150, 130, 74), 0.55 * ((m.ray < 0.16) | twig) * step(0.05, 0.25, m.along))
    return colour, fan(m, 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pelvic(m):
    """Pale greyish green, the first ray the longest, with a stout spine in front."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(210, 200, 156), (194, 186, 138), (182, 174, 128), (170, 160, 118)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.14) & (m.along > 0.45)
    colour = mix(colour, (126, 114, 76), 0.55 * ((m.ray < 0.17) | twig))
    colour = np.where(((m.position < 0.07) & m.inside)[..., None], (220, 210, 170), colour)
    return colour, fan(m, 1 - 0.10 * np.sin(np.pi * m.across))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (158, 102, 92)), ("gills", (70, 60, 42))):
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

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the lips open and close as it breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 50), ("tail", 3.0, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 17 * sine(phase, 4, l)), s * 9 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 5 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (8.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.2 * sine(phase, 1, 120), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.4 * sine(phase, 1, 160), 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second: two small beats a second; a deep, stiff body leaves the work to its rear.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 50), ("tail", 8.0, 105), ("caudal_fin", 12.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 9 * sine(phase, 2, l)), s * 5 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 3))
    clips["swim"] = swim

    # Fleeing: six beats a second, the long fins laid down, the paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 14.0, 105), ("caudal_fin", 18.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 10, 0))
    # The roots of these fins slope: made lower they would leave the body behind, so they are also tilted into it.
    for fin, share, tilt in (("dorsal_fin_1", 0.50, 0.0), ("dorsal_fin_2", 0.62, -7.0), ("anal_fin", 0.62, 7.0)):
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
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 8.4 + 6.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 8 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Gulping air at the surface, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
