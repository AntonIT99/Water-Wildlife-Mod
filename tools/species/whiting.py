"""Whiting (Merlangius merlangus): model, texture and animations.

    python tools/species/whiting.py            writes the three asset files
    python tools/species/whiting.py --layout   writes a texture that shows the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the snout to the
tip of the tail. The script works in millimetres of the fish and turns them into units at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin. Proportions are
measured from photographs of freshly caught fish with their fins spread, checked against one of a live fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "whiting"
WIDTH, HEIGHT = 512, 256
UNIT = 0.016        # units in a millimetre
DENSITY = 1.76      # texels per millimetre
EYE_DENSITY = 2.7
LENGTH = 280.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. A long pointed head, a belly that is
# deepest just behind it, since the anal fin begins so far in front, and a long even taper.
OUTLINE = Profile(("top", "bot", "w"), [
    (0, 35.7, 32.1, 1.5),
    (4, 38.1, 28.5, 3.9),
    (14, 42.6, 23.4, 8.1),
    (27, 47.8, 18.8, 12.2),
    (42, 52.9, 15.2, 15.3),
    (57, 57.4, 13.4, 17.0),
    (70, 60.4, 12.5, 17.8),
    (85, 63.4, 12.5, 18.3),
    (103, 65.4, 12.8, 18.0),
    (119, 65.6, 14.2, 17.0),
    (137, 64.9, 16.9, 15.4),
    (151, 63.7, 19.0, 13.6),
    (167, 61.9, 21.4, 11.4),
    (180, 59.8, 23.4, 9.6),
    (197, 56.6, 26.0, 7.5),
    (211, 53.4, 28.4, 5.9),
    (224, 50.2, 31.0, 4.5),
    (239, 48.2, 32.6, 3.3),
    (254, 47.6, 33.4, 2.4),
])
MOUTH_CORNER = 27.0               # under the front half of the eye
JAW_TIP = 4.6                     # the upper jaw overhangs the lower one by this much
JOINTS = (119.0, 180.0, 239.0)    # body | rear | tail | caudal fin: the first two lie in the gaps between the dorsal fins
STALK = 40.4                      # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side.
BODY_SHAPE = [(0.42, 0.040), (0.76, 0.145), (0.95, 0.30), (1.00, 0.55), (0.87, 0.77), (0.51, 0.94)]
MID_SHAPE = [(0.44, 0.045), (0.77, 0.160), (0.95, 0.31), (1.00, 0.55), (0.88, 0.77), (0.53, 0.93)]
TAIL_SHAPE = [(0.48, 0.05), (0.80, 0.17), (0.95, 0.32), (1.00, 0.54), (0.93, 0.73), (0.62, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.5, 1.5, 1.8, 1.7, 1.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet."""
    return np.interp(d, [0.0, 4.0, 14.0, MOUTH_CORNER], [32.6, 31.0, 28.5, 25.0])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    ring = []
    for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)]):
        ring.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(ring)


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.82 * w, b + 0.40 * (m - b), z(d)), (0.46 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are its underside."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (0.94 * w, m, z(d)),
                     (0.62 * w, m - 0.15, z(d)), (0.31 * w, m - 0.25, z(d)), (0, m - 0.25, z(d))])


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.020), (0.80, 0.075), (0.97, 0.175), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section([61, 62.5, 66, 69.5, 70.5, 67, 57, 50], [(0.42, 0.036), (0.76, 0.135), (0.96, 0.285), (1.0, 0.54), (0.89, 0.76), (0.54, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.25, 0.0)], axis=1)
    # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = STALK + (fork[:, 1] - STALK) * 0.8
    fork[:, 2] += (4.5, 7, 10, 12.5, 12.5, 10, 7, 4.5)
    return [
        snout(0, (0.6, 35.6), (1.2, 35.1), 34.1),
        snout(4, (1.8, 37.8), (3.2, 36.8), 34.4),
        snout(14, (3.8, 42.1), (6.7, 40.4), 35.6),
        corner,
        section([43, 43, 43, 43, 42.5, 40.5, 37, 33], [(0.43, 0.025), (0.78, 0.090), (0.96, 0.195), (1.0, 0.50), (0.88, 0.74), (0.52, 0.94)]),
        section([54, 54.5, 55.5, 56.5, 56, 53, 47, 42], [(0.42, 0.030), (0.76, 0.115), (0.96, 0.25), (1.0, 0.52), (0.90, 0.75), (0.54, 0.94)]),
        gill,
        shoulder,
        section([87, 87, 88, 88.5, 88.5, 87, 82, 74], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(151, MID_SHAPE),
        section(JOINTS[1], MID_SHAPE),
        section(211, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 13
EYE = dict(d=30.0, y=38.6, radius=7.5)
EYE_RIM = 1.15  # the six-sided dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "anal_1": (2, 131), "dorsal_1": (166, 131), "dorsal_2": (246, 131), "dorsal_3": (250, 177), "caudal": (415, 162),
          "anal_2": (2, 210), "pectoral": (166, 187), "pelvic": (346, 131), "eye": (456, 4), "jaw": (456, 64), "mouth": (456, 112), "gills": (468, 112)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# First and last ray of the fins on the midline.
DORSAL_1, DORSAL_2, DORSAL_3, ANAL_1, ANAL_2 = (82, 116), (124, 168), (187, 225), (96, 175), (185, 228)


def triangular(ends, apex, front, count, below=False, round_=0.0, hollow=0.0, free=2.2, bulge=0.05):
    """Rays of a cod's triangular fin. The first ones end along the front edge, which bulges a little, the
    others along the rear edge from the `apex` (length, height above the back) down to the free tip of the
    last ray; `hollow` curves that edge inwards. `front` is the share of the rays in the front edge."""
    first, last = ends
    edge, sign = (bot, -1) if below else (top, 1)
    s = np.linspace(0, 1, count)
    bases = first + (last - first) * s
    high = np.array([apex[0], edge(apex[0]) + sign * apex[1]])
    start, end = np.array([first, edge(first)]), np.array([last + free * 1.6, edge(last + free * 1.6) + sign * free])
    rays = []
    for base, share in zip(bases, s):
        if share < front:
            t = 0.55 + 0.45 * share / front
            way = high - start
            tip = start + t * way + bulge * 4 * t * (1 - t) * np.array([-abs(way[1]), sign * way[0]])
        else:
            t = (share - front) / (1 - front)
            tip = high + t * (end - high) + np.array([-hollow, 0]) * np.sin(np.pi * t)
            tip[1] += sign * round_ * np.sin(np.pi * t)
        rays.append(((base, edge(base)), tuple(tip)))
    return rays


def long_anal(count):
    """The first anal fin, a third of the fish long: it rises quickly to an even height and ends rounded."""
    outline = np.array([(101, 4.5), (106, 8.8), (113, 13.0), (120, 15.2), (128, 15.8), (140, 15.4), (155, 14.6), (167, 13.6), (174, 11.4), (178.5, 7.5), (180, 3.5)])
    outline[:, 1] = bot(outline[:, 0]) - outline[:, 1]
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(outline, axis=0).T))])
    s = np.linspace(0, 1, count)
    tips = np.stack([np.interp(s * way[-1], way, outline[:, i]) for i in (0, 1)], axis=1)
    bases = ANAL_1[0] + (ANAL_1[1] - ANAL_1[0]) * s
    return [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal_1 = triangular(DORSAL_1, (106.5, 19.0), 0.26, 14, hollow=1.5, free=2.0)
    dorsal_2 = triangular(DORSAL_2, (146.5, 15.0), 0.24, 19, round_=1.2, hollow=0.5)
    dorsal_3 = triangular(DORSAL_3, (210, 13.0), 0.26, 17, round_=1.0)
    anal_2 = triangular(ANAL_2, (206, 13.5), 0.26, 18, below=True, round_=1.5, bulge=0.07)

    # Tail fin: a fan from the end of the stalk, cut almost straight behind, its corners a little rounded.
    spread = np.linspace(-1, 1, 21)
    tip_d = np.interp(np.abs(spread), [0, 0.4, 0.75, 0.93, 1.0], [276.0, 276.8, 279.0, LENGTH, 276.0])
    caudal = [((238 + 1.5 * (1 - t * t), STALK + 6.6 * t), (d, STALK + 22.0 * t)) for t, d in zip(spread, tip_d)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.5, 0.1, 0.6, 1], [13, 21, 30, 35, 32.5])
        angle = np.radians(-1 + 13 * t)
        base = np.array([0.8 * t, 4.0 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # slim, the second ray drawn out into a thread
    pelvic_tips = [(12.5, 3.6), (19.5, 2.4), (13, 0.4), (10, -1.6), (7, -3.0)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(2.0, -2.0, 5), pelvic_tips)]
    fin = lambda rays, columns, embed: Fin(rays, columns, pad=1.1, embed=embed)
    return {
        "dorsal_1": fin(dorsal_1, [0, 4, 13], 3.0),
        "dorsal_2": fin(dorsal_2, [0, 5, 18], 3.0),
        "dorsal_3": fin(dorsal_3, [0, 4, 16], 3.0),
        "anal_1": fin(long_anal(29), [0, 5, 9, 23, 28], 3.0),
        "anal_2": fin(anal_2, [0, 5, 17], 3.0),
        "caudal": fin(caudal, [0, 10, 20], 5.0),
        "pectoral": fin(pectoral, [0, 4, 12], 3.0),
        "pelvic": fin(pelvic, [0, 1, 4], 3.0),
    }


def halves(quad, cut):
    """The parts of a quad of a fin, points (p, q), in front of and behind the line p = `cut`, as faces of 3 or 4 corners."""
    def clip(sign):
        kept = []
        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            da, db = sign * (cut - a[0]), sign * (cut - b[0])
            if da >= 0:
                kept.append(a)
            if da * db < 0:
                kept.append(a + (b - a) * da / (da - db))
        return kept

    def pieces(corners):
        if len(corners) < 3:
            return []
        return [corners] if len(corners) <= 4 else [corners[:4], [corners[0], *corners[3:]]]
    return pieces(clip(1)), pieces(clip(-1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([16.6, 36.0, z(75.5)])
PECTORAL_ALONG = unit([0.42, -0.16, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([6.6, 13.8, z(66)])  # on the throat, a little in front of the pectorals
PELVIC_ALONG = unit([0.24, -0.42, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))
MIDLINE_FINS = {"dorsal_1": ("dorsal_fin_1", "body", top, DORSAL_1[0]), "dorsal_2": ("dorsal_fin_2", "rear", top, DORSAL_2[0]), "dorsal_3": ("dorsal_fin_3", "tail", top, DORSAL_3[0]),
                "anal_1": ("anal_fin", "rear", bot, JOINTS[0]), "anal_2": ("anal_fin_2", "tail", bot, ANAL_2[0])}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 39, 0))
    body = model.bone("body", "root", (0, 39, z(88)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 21.5, z(28)))
    for bone, parent, edge, d in MIDLINE_FINS.values():
        model.bone(bone, parent, (0, float(edge(d)), z(d)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn its faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i in (1, 2) and k >= 4:      # palate and back of the mouth; in front of them the overhanging snout is skin
            mesh.add(points, patch("mouth", 4), inside=(0, 44, z(13)), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It narrows only a little, or its shading would show as a stripe. At the thin stalk every second point is enough.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.81, 0.93, 1) + centre - (0, 0, 6)
        back_, front = loft.flat[index] + corner, loft.flat[index] + corner - (6 * DENSITY, 0)
        points = (0, 2, 4, 5, 7) if index == FIRST_CAUDAL else range(POINTS)
        for a, b in zip(points, points[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [front[a], back_[a], back_[b], front[b]],
                         inside=centre, island="skin", mirrored=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open; shorter than the snout.
    def jaw_ring(d, scale=1.0, tongue=1.6):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.12, z(d)), *below]
    # a hair larger than the head at its rear end: covers the back of the mouth
    chin = Loft([jaw_ring(JAW_TIP, 0.72, tongue=0.12), jaw_ring(14, 0.95), jaw_ring(MOUTH_CORNER + 0.6, 1.015) - np.array([(0, 0, 0)] * 2 + [(0, 0.2, 0)] * 3)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 27, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (0.5, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # Eyes: a low dome on the flat of the cheek, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((MOUTH_RING, 3), (MOUTH_RING + 1, 3), (MOUTH_RING + 1, 4), (MOUTH_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.7) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 1.8) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in [(name, entry[0]) for name, entry in MIDLINE_FINS.items() if name != "anal_1"] + [("caudal", "caudal_fin")]:
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The long anal fin starts far in front of the joint. It is cut there along the axis about which the joint
    # turns, so its two parts stay together however far the fish bends.
    fin = parts["anal_1"]
    for quad in fin.quads():
        for mesh, pieces in zip((body, model.mesh("anal_fin")), halves(np.asarray(quad), JOINTS[0])):
            for piece in pieces:
                mesh.add([(0, q, z(p)) for p, q in piece], [fin.pixel(pq, DENSITY, LAYOUT["anal_1"]) for pq in piece], outward=(-1, 0, 0),
                         island="anal_1", attrs=[tuple(pq) for pq in piece])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.9)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal", "anal_1"), without=("jaw",), tolerance=0.009)
    in_units(model)
    return model, parts


def in_units(model):
    """From millimetres to the units of the game. What the painters know of each corner stays in millimetres."""
    for bone in model.bones.values():
        bone.pivot = tuple(float(c) * UNIT for c in bone.pivot)
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():  # near and far share some faces
        face.points = [tuple(c * UNIT for c in point) for point in face.points]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Height of the lateral line as a share of the depth, from the back; an arch that sinks to the middle of the stalk.
LINE = ([66, 78, 100, 119, 137, 152, 167, 185, 205, 225, 250], [0.265, 0.250, 0.255, 0.270, 0.31, 0.37, 0.44, 0.51, 0.55, 0.55, 0.50])
BLOTCH = dict(d=75.5, y=42.0, across=3.1, high=4.1)
# From the lateral line up to the ridge of the back, and down to the middle of the belly.
ABOVE = ([0.0, 0.17, 0.38, 0.65, 1.0], [(202, 199, 176), (172, 167, 134), (120, 115, 82), (86, 82, 57), (64, 61, 46)])
BELOW = ([0.0, 0.14, 0.40, 0.62, 0.74, 0.84, 1.0], [(216, 212, 186), (232, 230, 216), (230, 232, 233), (218, 223, 231), (238, 240, 243), (249, 249, 249), (252, 252, 251)])
HEAD_TO_THROAT = ([0.00, 0.14, 0.26, 0.37, 0.48, 0.62, 0.76, 0.88, 1.00],
                  [(66, 63, 47), (84, 79, 56), (122, 114, 83), (184, 176, 146), (218, 214, 196), (230, 229, 222), (240, 240, 238), (249, 249, 248), (252, 252, 251)])
SCALE = (4.0, 3.0)  # texels
GOLD = (204, 168, 84)
# Golden lines: share of the way from the lateral line to the belly (above it: to the back), phase of the wave.
WAVES = ((-0.42, 0.7), (0.14, 0.0), (0.30, 2.1), (0.46, 4.0), (0.60, 5.3))


def line_height(d):
    return top(d) - np.interp(d, *LINE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    line = line_height(d)
    above, below = (y - line) / (top(d) - line), (line - y) / (line - bot(d))

    # The edge between back and flank is soft and a little uneven.
    uneven = 0.10 * (paintkit.noise(d / 9, y / 6, 31) - 0.5)
    colour = np.where((y > line)[..., None], paintkit.ramp(above + uneven * (above > 0.08), *ABOVE), paintkit.ramp(below, *BELOW))
    # a shimmer of green and blue between back and silver
    shimmer = paintkit.noise(d / 14, y / 7, 9)
    colour = paintkit.mix(colour, (128, 152, 146), 0.42 * (y > line) * paintkit.step(0.12, 0.35, above) * paintkit.step(0.85, 0.55, above) * paintkit.step(0.42, 0.75, shimmer))
    silver = (y < line) * paintkit.step(0.78, 0.60, below)
    colour = paintkit.mix(colour, (198, 214, 236), 0.36 * silver * paintkit.step(0.50, 0.20, shimmer))
    colour = paintkit.mix(colour, (244, 226, 206), 0.30 * silver * paintkit.step(0.55, 0.82, shimmer))
    # small scales
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    rim = paintkit.step(0.40, 0.78, np.hypot(cx - 0.26, (cy - 0.5) * 0.95))
    chance = paintkit.cell_random(column, row, 5)
    scaled = np.where(y > line, 0.8, paintkit.step(0.84, 0.64, below))
    colour *= (1 + scaled * (0.030 - 0.075 * rim + 0.045 * (chance - 0.5) + 0.05 * (chance > 0.88) * silver))[..., None]
    # Form, the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.28, 0.45, 0.66, 0.78, 0.88, 1.0], [0.88, 0.94, 1.03, 1.03, 1.02, 0.99, 0.95, 0.99, 1.0])[..., None]

    # Wavy lines of pale gold along the flank, broken into dashes of uneven length, thickness and strength.
    for number, (share, phase) in enumerate(WAVES):
        height = line - share * (line - bot(d)) if share > 0 else line - share * (top(d) - line)
        drift = paintkit.noise(d / 5.5, np.full(d.shape, 7.0 * number), 43) - 0.5
        height = height + 1.9 * drift + 0.40 * np.sin(2 * np.pi * d / 8.3 + phase)
        strength = paintkit.step(0.26, 0.66, paintkit.noise(d / 3.4, np.full(d.shape, 5.0 * number), 41))
        thick = 0.8 + 0.7 * paintkit.noise(d / 3.7, np.full(d.shape, 3.0 * number), 47)
        ends = paintkit.step(72, 80, d) * paintkit.step(225, 185, d) * (1 if share < 0.5 else paintkit.step(150, 125, d))
        colour = paintkit.mix(colour, GOLD, (0.50 if share > 0 else 0.30) * strength * ends * paintkit.step(thick, 0.35 * thick, np.abs(y - height)))

    # a dark line where each fin stands on the body
    on_back, on_belly = np.zeros(d.shape, bool), np.zeros(d.shape, bool)
    for first, last in (DORSAL_1, DORSAL_2, DORSAL_3):
        on_back |= (d > first) & (d < last)
    for first, last in (ANAL_1, ANAL_2):
        on_belly |= (d > first) & (d < last)
    colour *= (1 - 0.20 * (t < 0.022) * on_back - 0.10 * (t > 0.975) * on_belly)[..., None]

    # The lateral line, thin and brown with a pale border.
    off = np.abs(y - line)
    here = paintkit.step(67, 72, d) * paintkit.step(252, 246, d)
    colour = paintkit.mix(colour, (232, 224, 190), 0.40 * here * (off < 1.7))
    colour = paintkit.mix(colour, (104, 88, 48), 0.80 * here * (off < 0.58))

    # The mark of the species: a small black blotch at the upper root of the pectoral fin.
    spot = np.hypot((d - BLOTCH["d"]) / BLOTCH["across"], (y - BLOTCH["y"]) / BLOTCH["high"]) + 0.5 * (paintkit.noise(d / 2.4, y / 2.4, 21) - 0.5)
    colour = paintkit.mix(colour, (30, 28, 32), 0.94 * paintkit.step(1.15, 0.80, spot))

    # shadow under the edge of the gill cover
    colour *= (1 - 0.30 * paintkit.step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * paintkit.step(1.2, 2.6, k) * (k < 6.4))[..., None]
    # the stalk of the tail darkens into the base of the fin
    colour = paintkit.mix(colour, (112, 104, 74), 0.85 * paintkit.step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.8, ring))

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth skin: olive brown above, silver with a golden sheen on cheek and gill cover, white below. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = paintkit.noise(bd / 4.8, block(t) * 12, 2)
    # by height rather than girth in front, where the rings end at the mouth
    front = np.interp((top(d) - y) / (top(d) - mouth(d)), [0, 0.35, 0.70, 1.0, 1.7], [0.02, 0.20, 0.37, 0.52, 0.95])
    share = front + (t - front) * paintkit.step(2.7, 4.2, ring)
    head = paintkit.ramp(share, *HEAD_TO_THROAT)
    underside = (ring < 1.2) & (k > 4.0)
    head = np.where(underside[..., None], (168, 150, 122), head)
    # dusky tip of the snout and band from there to the eye
    head = paintkit.mix(head, (110, 98, 70), 0.50 * paintkit.step(26, 3, d) * (y > mouth(d) + 2.2) * ~underside)
    head *= (1 + 0.09 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    head *= np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.68, 0.82, 0.93, 1.0], [0.90, 0.96, 1.03, 1.02, 0.99, 0.96, 0.99, 1.0])[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    cheek_line, _ = paintkit.polyline_distance(d, y, [(51, 44), (52.5, 35), (50.5, 26), (45, 20.5), (36, 18.5)])
    behind = (d > np.interp(y, [18.5, 20.5, 26, 35, 44], [36, 45, 50.5, 52.5, 51])) & (y < 45)
    cheek = ~behind & (d > 26) & (y < EYE["y"]) & (y > 19) & (t < 0.82)
    # gold and blue sheen of the silver
    sheen = paintkit.noise(bd / 8, by / 6, 4)
    silver = paintkit.step(0.30, 0.42, t) * paintkit.step(0.84, 0.72, t) * paintkit.step(27, 36, d) * (socket > 1.2)
    head = paintkit.mix(head, (238, 214, 152), 0.46 * silver * paintkit.step(0.50, 0.78, sheen))
    head = paintkit.mix(head, (194, 210, 230), 0.40 * silver * paintkit.step(0.48, 0.22, sheen))
    # relief: the cheek bulges below the eye and falls away towards the edge of the preopercle, the gill
    # cover towards its rear edge
    head *= (1 + cheek * (0.05 * np.clip(1 - np.hypot(d - 41, (y - 28) * 1.2) / 10, 0, 1) - 0.10 * paintkit.step(3.3, 0.5, cheek_line)))[..., None]
    head *= (1 - 0.09 * behind * paintkit.step(3.7, 0.5, cheek_line))[..., None]
    head = paintkit.mix(head, (134, 120, 88), 0.34 * (cheek_line < 0.46))
    # membrane under the gill cover: a few soft folds
    membrane = paintkit.step(0.82, 0.86, t) * paintkit.step(31, 37, d) * paintkit.step(0.99, 0.95, t)
    head *= (1 - 0.07 * membrane * ((t * 24) % 1 < 0.35))[..., None]
    # dusky shade along the gill cover, then its pale fleshy edge
    edge = GILL_RING - ring
    head *= (1 - 0.15 * paintkit.step(0.34, 0.20, edge) * (edge > 0.13) * (k > 2.2) * (k < 6.6))[..., None]
    head = paintkit.mix(head, (240, 236, 224), 0.45 * (edge < 0.13) * (k > 2.4) * (k < 6.6))
    # the eye sits in a dark ring
    head = paintkit.mix(head, (88, 81, 58), 0.50 * (socket < 1.16))
    head *= (1 - 0.10 * (socket >= 1.16) * paintkit.step(1.5, 1.16, socket))[..., None]

    # Pale upper lip, the cleft of the mouth, nostrils.
    cleft = mouth(d)
    lip = (d < 28) & (d > 2.5) & (y > cleft) & (y < cleft + 2.6) & (k < 4.05)
    head = paintkit.mix(head, (222, 204, 184), 0.60 * lip)
    head = paintkit.mix(head, (128, 110, 82), 0.50 * (d < 28) * (d > 4) * (np.abs(y - cleft - 2.9) < 0.36))
    head = paintkit.mix(head, (86, 60, 52), 0.85 * (d < 29.5) * (d > 3.5) * (y > cleft - np.where(d > MOUTH_CORNER, 0.35, 1.3)) * (y < cleft + 0.55) * (k < 4.3))
    for at in ((16.2, 38.6), (19.0, 40.0)):
        head = paintkit.mix(head, (52, 46, 34), 0.80 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.62))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paintkit.ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(226, 214, 202), (238, 232, 224), (243, 241, 237), (250, 249, 248), (252, 252, 251)])
    colour = paintkit.mix(colour, (158, 138, 110), 0.70 * paintkit.step(8, JAW_TIP, d) * paintkit.step(4.4, 2.4, k))
    colour *= (1 + 0.04 * (paintkit.noise(d / 4.5, k * 5, 6) - 0.5))[..., None]
    return paintkit.mix(colour, (140, 112, 98), 0.6 * (k < 1.12))


def paint_eye(attrs):
    """Silver iris, dusky above, with a thin golden ring round the large dark pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, -0.2, 0.35, 0.8], [(238, 236, 228), (230, 228, 218), (198, 190, 162), (138, 126, 90)])
    colour = paintkit.mix(colour, (140, 128, 100), 0.40 * paintkit.step(0.74, 0.90, radius))
    pupil = np.hypot(a / (1.0 + 0.10 * (a < 0)), b) / EYE["radius"]
    colour = paintkit.mix(colour, (236, 204, 128), 0.85 * (pupil < 0.58))
    colour = np.where((pupil < 0.50)[..., None], (14, 16, 24), colour)
    colour = np.where((radius > 0.90)[..., None], (66, 58, 42), colour)
    colour = np.where((np.maximum(np.abs(a + 1.75), np.abs(b - 1.75)) < 0.75)[..., None], (248, 250, 252), colour)
    return colour, radius <= 1.0


RAY = 0.30  # half the thickness of a ray


def fin_shape(m):
    return m.inside & (m.along <= 1) & (m.along >= -0.15)


def paint_dorsal(m, seed):
    """Olive grey with darker rays, flecks of yellow and a thin pale edge behind the tip."""
    colour = paintkit.ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(122, 113, 78), (150, 143, 108), (142, 136, 106), (126, 119, 90)])
    fleck = paintkit.noise(m.position * 13, m.along * 4, seed)
    colour = paintkit.mix(colour, (178, 160, 88), 0.50 * paintkit.step(0.55, 0.78, fleck))
    colour *= (1 - 0.20 * paintkit.step(0.14, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, (98, 90, 60), 0.42 * (m.ray < RAY))
    colour = paintkit.mix(colour, (84, 77, 54), 0.50 * paintkit.step(0.10, 0.02, m.position))
    return paintkit.mix(colour, (206, 202, 180), 0.55 * (m.along > 0.93) * (m.position > 0.24)), fin_shape(m)


def paint_anal(m, seed):
    """Whitish at the base, clear grey with fine rays, a white edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(232, 231, 224), (206, 206, 196), (182, 183, 174), (188, 190, 182)])
    colour *= (1 - 0.08 * paintkit.step(0.10, 0.0, m.along) + 0.06 * (paintkit.noise(m.position * 22, m.along * 4, seed) - 0.5))[..., None]
    colour = paintkit.mix(colour, (154, 153, 138), 0.45 * (m.ray < RAY))
    return paintkit.mix(colour, (248, 249, 248), 0.85 * ((m.along > 0.89) | (m.position < 0.02))), fin_shape(m)


def paint_caudal(m):
    """Dusky olive, darkest towards the rear edge, which has a hair of white."""
    colour = paintkit.ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(126, 117, 82), (122, 114, 82), (100, 94, 70), (76, 72, 58), (80, 76, 62)])
    colour *= (1 + 0.10 * (paintkit.noise(m.position * 24, m.along * 4, 12) - 0.5))[..., None]
    colour = paintkit.mix(colour, (72, 67, 48), 0.42 * (m.ray < RAY))
    edge = np.minimum(m.position, 1 - m.position)
    colour = paintkit.mix(colour, (80, 74, 52), 0.5 * paintkit.step(0.06, 0.02, edge))
    return paintkit.mix(colour, (190, 188, 172), 0.45 * (m.along > 0.965)), fin_shape(m)


def paint_pectoral(m):
    """Yellowish and dusky, darker at the root and along the upper edge."""
    colour = paintkit.ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(134, 119, 76), (188, 171, 110), (204, 190, 132), (190, 178, 130)])
    colour *= (1 + 0.06 * (paintkit.noise(m.position * 16, m.along * 4, 13) - 0.5))[..., None]
    colour = paintkit.mix(colour, (134, 116, 64), 0.42 * (m.ray < RAY))
    return paintkit.mix(colour, (116, 102, 62), 0.45 * paintkit.step(0.08, 0.02, m.position)), fin_shape(m)


def paint_pelvic(m):
    colour = paintkit.ramp(m.along, [0.0, 0.5, 1.0], [(224, 222, 214), (208, 207, 198), (232, 233, 230)])
    return paintkit.mix(colour, (186, 184, 172), 0.40 * (m.ray < RAY) * (m.along < 0.8)), fin_shape(m)


FIN_PAINTERS = {"dorsal_1": lambda m: paint_dorsal(m, 7), "dorsal_2": lambda m: paint_dorsal(m, 8), "dorsal_3": lambda m: paint_dorsal(m, 9),
                "anal_1": lambda m: paint_anal(m, 10), "anal_2": lambda m: paint_anal(m, 11), "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (150, 104, 98)), ("gills", (112, 78, 72))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Positions are in units of the game.

def animations():
    clips = {}

    def lean(clip, amount, cycles, lag):
        """The median fins give way to the water. The first anal fin only turns with the joint it is cut at, or it would come apart."""
        for bone, a, l in (("dorsal_fin_1", amount * 0.6, lag), ("dorsal_fin_2", amount, lag + 50), ("dorsal_fin_3", amount, lag + 110), ("anal_fin_2", -amount, lag + 110)):
            clip.rotate(bone, lambda phase, a=a, l=l: (0, 0, a * animkit.sine(phase, cycles, l)))
        clip.rotate("anal_fin", lambda phase: (0, 0.3 * amount * animkit.sine(phase, cycles, lag + 70), 0))

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.9, 50), ("tail", 3.4, 105), ("caudal_fin", 4.8, 155)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    lean(idle, 2.5, 1, 60)
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The wave runs through the rear two thirds.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 50), ("tail", 10.0, 110), ("caudal_fin", 12.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2.5 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 3))
    lean(swim, 3.5, 1, 90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, first dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.5, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 8, sign * 6))
    dart.hold("dorsal_fin_1", "scale", (1, 0.28, 1))
    for bone in ("dorsal_fin_2", "dorsal_fin_3", "anal_fin_2"):
        dart.hold(bone, "scale", (1, 0.8, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.33 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 10 * max(0.0, curl(phase))), 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.5, 1))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    names = sorted({face.island for face in faces})
    for index, name in enumerate(names):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
