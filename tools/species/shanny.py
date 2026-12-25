"""Shanny or common blenny (Lipophrys pholis): model, both textures and animations.

    python tools/species/shanny.py            writes the four asset files
    python tools/species/shanny.py --layout   writes a texture that shows the layout instead

A fish of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent of the
total length, as measured from photographs of living fish and two old plates that show it from the side.

A thick-set blenny without scales and, unlike its relatives, without any tentacle on the head: a short steep
forehead with the eyes right under its edge, a wide low mouth whose thick upper lip hangs over the corner, and
an even, deep trunk that tapers only behind the vent. It rests on the rock, propped on the finger-like rays of
its pelvic fins and the strong lower rays of the pectorals, whose tips reach the ground at y = 0.

The dorsal fin, XII spines and 18 soft rays with a clear dip between them, and the anal fin run along three
bones, each fin as one sheet divided at the joints, so that they follow the winding body.

The colour changes with the ground. Painted is the common one: olive, with two rows of dark blotches, pale
patches between them, fine speckles, and a black spot at the front of the dorsal fin. The breeding male, the
second texture, is black with white lips and a pale blue margin along the dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "shanny"
WIDTH, HEIGHT = 256, 192
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
DENSITY = 2.3 / U           # texels per unit
EYE_DENSITY = 3.1 / U
SNOUT = 13.6 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 3.00, -3.40, 3.90),
    (2.4, 7.00, -4.60, 5.60),
    (5.0, 9.30, -5.50, 6.40),
    (8.4, 10.50, -6.60, 7.20),
    (11.0, 10.90, -7.40, 7.60),
    (16.5, 11.10, -9.10, 8.50),
    (22.5, 11.30, -10.30, 8.70),
    (30.0, 11.30, -11.00, 8.30),
    (38.0, 10.90, -11.00, 7.60),
    (48.0, 9.60, -10.10, 6.30),
    (58.0, 7.60, -8.80, 4.90),
    (69.0, 5.00, -7.20, 3.50),
    (84.0, 1.90, -4.90, 1.90),
    (89.0, 1.70, -4.70, 1.40),
])
MOUTH_CORNER = 8.4
JOINTS = (48.0, 69.0, 84.0)       # body | rear | tail | caudal fin
AXIS = -1.5                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.50, 0.040), (0.87, 0.20), (1.00, 0.48), (0.92, 0.78), (0.58, 0.96)]
TAIL_SHAPE = [(0.75, 0.13), (0.75, 0.13), (1.00, 0.50), (0.75, 0.87), (0.75, 0.87)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.35, 0.9, 1.0, 0.45, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return -1.30 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.88 * w, y(b + 0.40 * (m - b)), z(d)), (0.50 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.6 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0012, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.030), (0.80, 0.25), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is narrow between the eyes, and the cheeks bulge below them.
    eye = section([11.6, 11.6, 11.6, 11.6, 11.4, 11.0, 10.8], [(0.46, 0.028), (0.80, 0.22), (1.0, 0.58), (0.93, 0.82), (0.55, 0.97)])
    cheek = section([16.6, 16.6, 16.6, 16.6, 15.9, 14.6, 14.0], [(0.48, 0.035), (0.87, 0.20), (1.03, 0.55), (0.95, 0.81), (0.57, 0.97)])
    gill = section([21.0, 21.0, 21.4, 23.4, 22.8, 20.0, 18.3], [(0.50, 0.040), (0.88, 0.20), (1.04, 0.51), (0.96, 0.80), (0.57, 0.97)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.0, 3.4, 3.4, 4.0, 3.4, 3.4, 3.0]) * U
    return [
        snout(0.0, [(0.52, 0.10), (0.92, 0.48)]),
        snout(2.4, [(0.47, 0.06), (0.84, 0.38)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34.0, 34.0, 34.0, 34.5, 34.0, 33.0, 32.5], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11
EYE = dict(d=9.3, h=6.35, x=5.55, radius=2.95 * U)
EYE_LOOK = (0.88, 0.26, -0.36)   # sideways, somewhat forwards and a little up
SOCKET = 1.28                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (208, 2), "eye": (208, 50), "mouth": (240, 50), "gills": (240, 60),
          "dorsal": (2, 90), "pectoral": (172, 90), "anal": (2, 146), "jaw": (100, 154), "pelvic": (136, 154)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


SPINES, SOFT = np.linspace(18.6, 48.4, 12), np.linspace(50.6, 82.0, 18)
DORSAL_BASES = np.concatenate([SPINES, SOFT])
ANAL_BASES = np.linspace(49.0, 81.6, 20)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    heights = np.interp(DORSAL_BASES, [18.6, 21.3, 25, 34, 43, 48.4, 50.6, 54.4, 60, 72, 78, 82], [5.4, 7.3, 7.9, 7.4, 5.6, 3.3, 4.6, 7.2, 8.3, 7.9, 6.8, 5.0])
    leans = np.interp(DORSAL_BASES, [18.6, 25, 36, 48.4, 50.6, 62, 82], [2.6, 3.8, 3.8, 3.0, 3.2, 5.4, 6.6])
    dorsal = rise(DORSAL_BASES, heights, leans)
    reach = np.interp(ANAL_BASES, [49, 52.5, 60, 74, 81.6], [1.9, 3.0, 4.0, 4.8, 4.0])
    anal = rise(ANAL_BASES, reach, np.interp(ANAL_BASES, [49, 60, 81.6], [1.8, 3.0, 4.2]), down=True)

    # Tail fin: a small round fan.
    spread = np.linspace(-1, 1, 12)
    far = np.interp(np.abs(spread), [0, 0.4, 0.75, 1], [99.6, 99.1, 97.2, 94.0])
    wide = np.interp(np.abs(spread), [0, 0.4, 0.75, 1], [0, 3.5, 6.5, 7.8])
    caudal = [((85.6 * U, y(AXIS + 2.8 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a broad round fan; the lower rays are thick and free at their tips
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [10.4, 13.4, 17.2, 20.4, 19.8, 17.4, 14.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-52, -5, 42]))
        base = np.array([0.6 * abs(t), 4.4 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, 0.6 * U), (10.4 * U, 1.9 * U)), ((0.0, -0.6 * U), (9.6 * U, -1.6 * U))]
    more = dict(pad=0.6 * U, embed=2.4 * U)
    return {
        "dorsal": Fin(dorsal, [0, 1, 4, 8, 11, 12, 14, 18, 25, 29], **more),
        "anal": Fin(anal, [0, 3, 11, 19], **more),
        "caudal": Fin(caudal, [0, 2, 5, 6, 9, 11], pad=0.6 * U, embed=2.5 * U),
        "pectoral": Fin(pectoral, [0, 2, 5, 7, 10, 12], pad=0.6 * U, embed=2.4 * U),
        "pelvic": Fin(pelvic, [0, 1], pad=0.7 * U, embed=2.0 * U),
    }


def clipped(outline, at, sign):
    """The part of a polygon of (p, q) points on one side of the line p = at: behind it for sign 1, before it for -1."""
    kept = []
    for (p0, q0), (p1, q1) in zip(outline, [*outline[1:], *outline[:1]]):
        if sign * (p0 - at) >= 0:
            kept.append((p0, q0))
        if (p0 - at) * (p1 - at) < 0:
            kept.append((at, q0 + (q1 - q0) * (at - p0) / (p1 - p0)))
    return kept


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are spread
# to both sides, their lower rays on the rock; the pelvic rays stand on it like legs, under the throat.
PECTORAL_ORIGIN = np.array([7.4 * U, y(-3.4), z(24.6)])
PECTORAL_ALONG = unit([0.60, -0.03, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 0.80, 0.30]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.8 * U, y(-8.3), z(16.4)])
PELVIC_ALONG = unit([0.46, -0.36, 0.52])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.35, 0.05, -1.0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    above = lambda d: (0.0, float(y(top(d))), float(z(d)))
    below = lambda d: (0.0, float(y(bot(d))), float(z(d)))
    model.bone("root", None, (0, float(y(-0.7)), 0))
    body = model.bone("body", "root", (0, float(y(-0.7)), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", above(JOINTS[0]))
    model.bone("dorsal_fin_2", "rear", above(JOINTS[0]))
    model.bone("dorsal_fin_3", "tail", above(JOINTS[1]))
    model.bone("anal_fin", "rear", below(JOINTS[0]))
    model.bone("anal_fin_2", "tail", below(JOINTS[1]))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0] + (1.2, 0)     # room for the front of the snout

    def patch(name):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth, a little inside the lips
            mesh.add([p * (0.985 if a else 1, 1, 1) + (0, 0.002, 0) for p, a in zip(points, (i, 1, 1, i))], patch("mouth"), inside=(0, y(9), z(3)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (0.6, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 1.0 * U + 0.26 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = {FIRST_REAR: range(POINTS), FIRST_TAIL: range(POINTS), FIRST_CAUDAL: [0, 1, 3, 4, 6]}[index]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *under = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.003, z(d)), (lip[0], lip[1] - 0.0012, z(d)), *under], d)
    chin = Loft([jaw_ring(0.3, 0.97), jaw_ring(2.6, 0.99), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0] + (1, 0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-3.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (0.6, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)

    # Fins. Those along the body are cut upright right above and below the joints, about which their pieces turn:
    # so they neither gape nor overlap when the body winds.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    first, second = JOINTS[0] * U, JOINTS[1] * U
    for name, pieces in (("dorsal", (("dorsal_fin_1", -np.inf, first), ("dorsal_fin_2", first, second), ("dorsal_fin_3", second, np.inf))),
                         ("anal", (("anal_fin", -np.inf, second), ("anal_fin_2", second, np.inf)))):
        fin = parts[name]
        for bone, start, end in pieces:
            for quad in fin.quads():
                outline = clipped(clipped(quad, start, 1), end, -1)
                for corners in ([outline] if len(outline) <= 4 else [outline[:4], [outline[0], *outline[3:]]]):
                    if len(corners) > 2:
                        model.mesh(bone).add([(0, q, p + z(0)) for p, q in corners], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in corners],
                                             outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in corners])
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar the snout is a single step from the lips to the corner of the mouth. Its first ring is made blunter
    # for that, or the steep forehead would be lost, and closed in front.
    blunt = Loft(loft.rings, DENSITY, anchor=WIDEST)
    blunt.flat = loft.flat
    blunt.rings[0] = blunt.rings[0].copy()
    blunt.rings[0][:3, 1:] = [(y(6.0), z(1.3)), (y(5.3), z(1.5)), (y(2.6), z(1.5))]
    model.add_far(blunt, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
    lips = blunt.rings[0]
    under = [(0.8 * lips[3, 0], y(mouth(0) - 1.6), z(1.5)), (0, y(mouth(0) - 1.6), z(1.0))]
    for side in (1, -1):
        for points, texels in ((lips[[0, 1, 2, 3]], [0, 1, 2, 3]), ([lips[3], *under, (0, lips[3, 1], z(0))], [3, 3, 3, 3]), ([lips[0], lips[3], (0, lips[3, 1], z(0))], [0, 3, 3])):
            model.far["body"].add([np.array(p) * (side, 1, 1) for p in points], [loft.flat[0][j] + corner + (0.6, -0.6 * (j == 3)) for j in texels],
                                  outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket and stands out from the head.
    Returns a flat square that stands for the right eye from afar."""
    normal = unit(EYE_LOOK)
    spot = np.array([EYE["x"] * U, y(EYE["h"]), z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * U * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -1.7), circle(0.88, 1.35)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.9)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
GROUND = [(104, 98, 56), (112, 106, 60), (152, 142, 80), (200, 182, 98), (218, 200, 110), (232, 214, 130), (246, 230, 160), (250, 236, 184), (232, 220, 182)]
DARK = [(48, 46, 30), (50, 48, 31), (66, 62, 38), (82, 76, 46), (90, 83, 52), (100, 92, 60), (122, 112, 78), (156, 144, 110), (180, 168, 134)]
PALE = [(170, 164, 112), (178, 172, 118), (218, 210, 154), (246, 238, 188), (252, 244, 200), (255, 248, 210), (255, 250, 220), (252, 246, 224), (240, 232, 208)]
# The breeding male: brown-black, softly lighter on the upper back and the flanks.
MALE_GROUND = [(50, 45, 41), (52, 47, 43), (76, 69, 62), (98, 88, 79), (106, 95, 85), (100, 90, 80), (88, 79, 71), (72, 65, 59), (58, 53, 49)]
MALE_DARK = [(30, 27, 26), (31, 28, 27), (38, 34, 32), (54, 48, 44), (58, 51, 47), (56, 50, 45), (42, 37, 35), (40, 36, 34), (38, 34, 33)]
MALE_LIP = (255, 252, 244)
# Dark blotches, as (length, share of the girth, half length, half height): saddles under the dorsal fin, and a
# second row along the middle of the flank that stands between them.
SADDLES = [(25.9, 0.13, 2.6, 0.17), (34.4, 0.12, 3.4, 0.19), (44.4, 0.13, 2.7, 0.17), (53.8, 0.14, 3.0, 0.21), (63.2, 0.15, 2.6, 0.22), (72.0, 0.15, 2.4, 0.24), (80.0, 0.16, 2.1, 0.26)]
FLANK = [(30.4, 0.45, 2.9, 0.085), (39.8, 0.47, 3.1, 0.090), (49.4, 0.49, 2.9, 0.095), (58.8, 0.52, 2.6, 0.105), (67.8, 0.54, 2.4, 0.115), (76.2, 0.56, 2.2, 0.13)]
PATCHES = [(35.4, 0.43, 2.0, 0.045), (44.4, 0.49, 1.5, 0.065), (54.6, 0.49, 2.1, 0.055), (63.1, 0.55, 1.2, 0.07), (72.4, 0.54, 1.7, 0.07), (80.6, 0.58, 1.0, 0.08),
           (36.0, 0.57, 1.1, 0.035), (47.0, 0.62, 1.3, 0.035), (57.4, 0.65, 1.2, 0.04), (29.9, 0.25, 0.8, 0.035), (49.3, 0.24, 1.2, 0.030), (58.5, 0.29, 0.7, 0.04), (76.0, 0.30, 0.8, 0.04)]


def dots(a, b, size, seed, share, radius):
    """Scattered round dots, one in a `share` of the cells of a grid of `size`, about `radius` wide. 0..1"""
    best = np.zeros(np.shape(a))
    i0, j0 = np.floor(a / size), np.floor(b / size)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = i0 + di, j0 + dj
            ca, cb = (i + 0.15 + 0.7 * cell_random(i, j, seed)) * size, (j + 0.15 + 0.7 * cell_random(i, j, seed + 1)) * size
            wide = radius * (0.7 + 0.6 * cell_random(i, j, seed + 3))
            best = np.maximum(best, step(wide + 0.22, wide - 0.22, np.hypot(a - ca, b - cb)) * (cell_random(i, j, seed + 2) < share))
    return best


def blots(d, t, places, frayed, seed):
    """How strongly a place belongs to one of the blotches: rounded squares with frayed edges."""
    fray = frayed * (noise(d * 0.62, t * 24, seed) - 0.5) + 0.5 * frayed * (noise(d * 1.3, t * 48, seed + 1) - 0.5)
    inside = np.zeros(np.shape(d))
    for at, girth, long, high in places:
        inside = np.maximum(inside, step(1.14, 0.88, (np.abs((d - at) / long) ** 3 + np.abs((t - girth) / high) ** 3) ** (1 / 3) + fray))
    return inside


def half_girth(ring):
    lengths = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U for points in rings()]
    lengths[0] = lengths[1] = lengths[2]
    return np.interp(ring, np.arange(len(lengths)), lengths)


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    around = t * half_girth(ring)
    colour = (paint_male_trunk if male else paint_trunk)(d, t, around)
    # a dark line where the fins stand on the body, and the shadow behind the gill cover
    colour *= (1 - 0.18 * (t < 0.022) * (d > 18) * (d < 83) - 0.14 * (t > 0.975) * (d > 49) * (d < 82))[..., None]
    colour *= (1 - 0.30 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, around, male), colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.94, 0.98, 1.0, 1.02, 1.0, 0.97, 0.94, 0.95])[..., None]
    return colour * (1 + 0.08 * (noise(d * 0.25, t * 6, 1) - 0.5))[..., None]


def paint_trunk(d, t, around):
    """Olive, clouded and speckled, with two rows of dark blotches and pale patches between them."""
    ground, dark, pale = ramp(t, GIRTH, GROUND), ramp(t, GIRTH, DARK), ramp(t, GIRTH, PALE)
    colour = mix(ground, dark, 0.34 * step(0.52, 0.78, noise(d * 0.42, t * 13, 7)) * step(0.80, 0.62, t))
    colour = mix(colour, (178, 142, 72), 0.26 * step(0.50, 0.80, noise(d * 0.30 + 9, t * 9, 8)) * step(0.9, 0.7, t))      # rusty clouds
    colour = mix(colour, pale, 0.45 * dots(d, around, 2.3, 31, 0.55, 0.42) * step(0.86, 0.70, t))
    colour = mix(colour, dark, 0.55 * dots(d, around, 1.9, 41, 0.62, 0.40) * step(0.84, 0.66, t))
    dark_here = np.maximum(blots(d, t, SADDLES, 1.05, 17), blots(d, t, FLANK, 1.0, 27))
    dark = mix(dark, pale, 0.22 * dots(d, around, 2.0, 51, 0.6, 0.45))
    colour = mix(colour, dark, 0.88 * dark_here)
    return mix(colour, pale, 0.72 * blots(d, t, PATCHES, 1.15, 37))


def paint_male_trunk(d, t, around):
    """Black all over; the blotches are only just to be made out."""
    ground, dark = ramp(t, GIRTH, MALE_GROUND), ramp(t, GIRTH, MALE_DARK)
    colour = mix(ground, dark, 0.40 * step(0.45, 0.80, noise(d * 0.42, t * 13, 7)))
    colour = mix(colour, dark, 0.60 * np.maximum(blots(d, t, SADDLES, 0.75, 17), blots(d, t, FLANK, 0.80, 27)))
    return mix(colour, (142, 130, 117), 0.30 * dots(d, around, 2.3, 31, 0.40, 0.42) * step(0.15, 0.3, t) * step(0.86, 0.70, t))


def paint_head(h, d, k, ring, t, around, male):
    """Dark olive on the crown, pale on cheek and throat, all of it with fine dark dots, and pale thick lips.
    The breeding male is black up to its white lips."""
    sides = step(5.6, 4.6, k)
    if male:
        dark = ramp(k, np.arange(7), [MALE_DARK[i] for i in (0, 1, 3, 4, 5, 6, 8)])
        colour = ramp(k, np.arange(7), [MALE_GROUND[i] for i in (0, 1, 3, 4, 5, 6, 8)])
        pale, fold_colour, cleft, nostril = (98, 90, 82), (28, 25, 24), (50, 38, 36), (18, 16, 16)
        lip_front, lip_back = (236, 232, 222), MALE_LIP
        colour = mix(colour, pale, 0.28 * step(0.55, 0.8, noise(d * 0.42 + 5, around * 0.42, 3)))
    else:
        dark, pale = ramp(k, np.arange(7), [(48, 46, 30), (52, 49, 32), (70, 64, 42), (92, 80, 54), (112, 98, 68), (140, 124, 92), (170, 156, 124)]), (252, 240, 200)
        colour = ramp(k, np.arange(7), [(108, 100, 58), (114, 106, 62), (156, 144, 86), (212, 196, 130), (232, 218, 166), (238, 226, 184), (228, 216, 184)])
        fold_colour, cleft, nostril = (112, 98, 66), (78, 60, 46), (52, 44, 32)
        lip_front, lip_back = (222, 208, 162), (255, 246, 222)
        colour = mix(colour, dark, 0.42 * step(0.50, 0.75, noise(d * 0.42 + 5, around * 0.42, 3)) * step(3.6, 2.4, k))
        # a paler snout, and the pale mark between the eyes
        colour = mix(colour, (196, 184, 128), 0.45 * step(7.5, 3.0, d) * step(3.2, 2.4, k))
        colour = mix(colour, (206, 198, 154), 0.42 * step(1.2, 0.6, np.hypot((d - 7.0) / 2.0, around / 2.1) + 0.9 * (noise(d * 0.9, around * 0.9, 77) - 0.5)))
        colour = mix(colour, pale, 0.50 * step(1.15, 0.75, np.hypot((d - 14.4) / 1.9, (h + 0.2) / 1.5)))
    colour = mix(colour, dark, 0.72 * dots(d, around, 1.75, 61, 0.80, 0.38) * step(6.2, 5.0, k) * (d > 2.5))
    # the dark patch behind the eye and the band from the eye down to the jaw
    behind = step(1.15, 0.85, np.hypot((d - 14.9) / 2.3, (h - 4.7) / 2.5) + 0.7 * (noise(d * 0.8, h * 0.8, 71) - 0.5))
    colour = mix(colour, dark, 0.72 * behind)
    away, _ = paintkit.polyline_distance(d, h, [(10.4, 2.6), (11.6, -0.6), (11.9, -3.6)])
    colour = mix(colour, dark, 0.46 * step(1.15, 0.45, away + 0.8 * (noise(d * 0.9, h * 0.9, 73) - 0.5)) * sides)
    # the edge of the gill cover
    colour = mix(colour, pale, 0.45 * (ring > GILL_RING - 0.13) * (k > 2) * (k < 5.2))
    colour = mix(colour, dark, 0.50 * (np.abs(ring - GILL_RING + 0.21) < 0.075) * (k > 2) * (k < 5.2))
    # lips: a thick pale roll, widest where it hangs over the corner of the mouth
    gap, thick = mouth(d), np.interp(d, [0, 5, MOUTH_CORNER], [1.25, 1.35, 1.9])
    reach = step(MOUTH_CORNER + 1.2, MOUTH_CORNER + 0.7, d)
    colour = mix(colour, ramp(d, [2.0, 6.0], [lip_front, lip_back]), 0.90 * (h > gap - 0.8) * (h < gap + thick) * reach)
    colour = mix(colour, fold_colour, 0.55 * (h >= gap + thick) * (h < gap + thick + 0.45) * reach)
    colour = mix(colour, cleft, 0.72 * (h > gap - 0.8) * (h < gap + 0.36) * (d < MOUTH_CORNER))
    return mix(colour, nostril, 0.70 * (np.hypot((d - 4.9) / 0.5, (h - 3.7) / 0.5) < 1))


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    if male:
        colour = ramp(k, [1.0, 1.85, 2.1, 3.0, 4.0], [MALE_LIP, (240, 236, 226), (66, 60, 55), (58, 53, 48), (48, 44, 41)])
        return mix(colour, (50, 38, 36), 0.45 * (k < 1.12))
    colour = ramp(k, [1.0, 1.7, 2.1, 3.0, 4.0], [(244, 232, 200), (238, 224, 184), (226, 212, 164), (232, 220, 178), (224, 212, 180)])
    colour = mix(colour, (150, 132, 90), 0.60 * dots(d, k * 3.0, 1.8, 65, 0.75, 0.38) * step(2.0, 2.3, k) * step(3.8, 3.2, k))
    colour = mix(colour, (150, 132, 94), 0.45 * (np.abs(k - 2.0) < 0.16))
    return mix(colour, (78, 60, 46), 0.45 * (k < 1.12))


def paint_eye(attrs, male):
    """A large black pupil in a thin pale ring, the iris red to orange, the skin around it as on the head."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    rim = [(82, 74, 67), (74, 67, 61), (60, 54, 50), (50, 45, 41)] if male else [(228, 212, 154), (188, 172, 106), (128, 118, 68), (106, 98, 58)]
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], [(238, 128, 62), (228, 100, 54), (196, 68, 44), (150, 52, 38)])
    colour = mix(colour, (132, 66, 72), 0.55 * step(0.76, 0.92, radius))
    colour = mix(colour, (255, 206, 132), 0.80 * (radius < 0.60))
    colour = np.where((np.hypot(a * 1.06, b) < 0.49)[..., None], (14, 14, 17), colour)
    colour = np.where((radius > 1.0)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], rim), colour)
    colour = mix(colour, (24, 21, 20) if male else (46, 38, 28), 0.70 * (radius > 0.92) * (radius <= 1.04))
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.21)) < 0.11)[..., None], (250, 250, 246), colour)


THIN = 0.26 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04, thick=THIN):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < thick) & (m.along <= 1.02) & (m.along > -0.5)


def rays_of(m, colour, ray_colour, strength):
    return mix(colour, ray_colour, strength * (m.ray < THIN) * step(1.0 / DENSITY, 2.4 / DENSITY, m.gap))


def dashes(m, count, offset=0.0):
    """Short marks on the rays, those of neighbouring rays a little out of line."""
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    return (np.abs((m.along * count + offset + 0.22 * (ray % 2)) % 1 - 0.5) < 0.25) & (m.ray < 1.3 * THIN)


def dark_fin(m, ray_colour=(38, 34, 32)):
    """The plain fins of the breeding male."""
    return rays_of(m, ramp(m.along, [0, 0.5, 1], [(90, 81, 73), (80, 72, 65), (70, 63, 58)]), ray_colour, 0.50)


def paint_dorsal(m, attrs, male):
    """Olive and half clear, with oblique rows of dark spots, pale dashes on the rays, and the black spot in front.
    That of the breeding male is black with a pale blue margin."""
    d, above = attrs[..., 0] / U, (attrs[..., 1] - y(0)) / U - top(attrs[..., 0] / U)
    base = m.position * (len(DORSAL_BASES) - 1)
    along = np.clip(m.along, 0, 1)
    if male:
        # as wide everywhere, about one percent of the length, however high the fin is
        height = np.interp(base, np.arange(len(DORSAL_BASES)), np.hypot(*(np.diff(fins()["dorsal"].rays, axis=1)[:, 0].T / U)))
        return mix(dark_fin(m), (186, 232, 255), 1.0 * ((1 - m.along) * height < 1.55)), cut(m, 0.06)
    colour = ramp(along, [0, 0.35, 0.8, 1], [(176, 164, 94), (194, 180, 108), (204, 186, 114), (214, 188, 116)])
    # the saddles of the back run on into the fin, breaking up into spots
    saddle = np.max([step(1.25, 0.75, np.abs(d - 0.42 * above - at) / (long + 0.3)) for at, _, long, _ in SADDLES], axis=0)
    colour = mix(colour, (78, 72, 42), 0.80 * saddle * step(0.62, 0.35, m.along + 0.5 * (noise(d * 0.6, above * 0.6, 81) - 0.5)))
    colour = rays_of(m, colour, (112, 100, 56), 0.42)
    colour = mix(colour, (72, 64, 38), 0.62 * dashes(m, 3.6) * (m.along > 0.18))
    colour = mix(colour, (246, 234, 150), 0.55 * dashes(m, 3.6, 0.5) * (m.along > 0.10) * (m.along < 0.95))
    # the black spot between the first three spines, frayed and cut by the paler second spine
    black = (base < 2.35) * step(0.16, 0.24, m.along) * step(0.94, 0.86, m.along - 0.10 * base + 0.25 * (noise(d * 0.9, above * 0.9, 83) - 0.5))
    colour = mix(colour, (28, 28, 24), (0.94 - 0.30 * (m.ray < THIN)) * black)
    return mix(colour, (226, 210, 150), 0.60 * step(0.88, 0.95, m.along)), cut(m, 0.13)


def paint_anal(m, attrs, male):
    """Low, darker towards the edge, with the pale tips of the rays free."""
    if male:
        return mix(dark_fin(m), (130, 120, 110), 0.60 * step(0.76, 0.88, m.along) * (m.ray < 1.4 * THIN)), cut(m, 0.30)
    colour = rays_of(m, ramp(m.along, [0, 0.4, 1], [(212, 196, 134), (184, 164, 96), (132, 116, 66)]), (110, 96, 54), 0.40)
    colour = mix(colour, (84, 74, 44), 0.50 * step(0.45, 0.60, noise(m.position * 8, 0.5, 15)) * (m.along < 0.8))
    return mix(colour, (250, 238, 196), 0.80 * step(0.72, 0.86, m.along) * (m.ray < 1.4 * THIN)), cut(m, 0.30)


def paint_pectoral(m, attrs, male):
    """A large round fan with rows of yellowish and dark dashes. The lower rays are thick, and the membrane
    between their tips is cut in."""
    lower = step(0.50, 0.72, m.position)
    keep = m.inside & (m.along <= 1 - (0.08 + 0.22 * lower) * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7)
    keep |= (m.ray < np.where(lower > 0.4, 0.40, 0.26) * U) & (m.along <= 1.02) & (m.along > -0.5)
    if male:
        return dark_fin(m, (100, 91, 82)), keep
    colour = ramp(m.along, [0, 0.25, 0.6, 1], [(194, 182, 118), (150, 140, 82), (116, 108, 62), (126, 116, 72)])
    colour = mix(colour, (72, 66, 42), 0.60 * dots(attrs[..., 0] / U, attrs[..., 1] / U, 2.0, 91, 0.7, 0.55) * step(0.42, 0.22, m.along))
    colour = rays_of(m, colour, (170, 158, 96), 0.45)
    colour = mix(colour, (64, 58, 36), 0.50 * dashes(m, 4.6) * (m.along > 0.22))
    colour = mix(colour, (230, 214, 132), 0.52 * dashes(m, 4.6, 0.5) * (m.along > 0.18) * (m.along < 0.92))
    return mix(colour, (240, 228, 186), 0.75 * step(0.80, 0.92, m.along) * lower), keep


def paint_pelvic(m, attrs, male):
    """Two rays like fingers, joined by skin only at their root."""
    keep = (m.ray < np.interp(m.along, [0, 0.5, 1], [0.85, 0.72, 0.50]) * U) & (m.along < 1.03) | m.inside & (m.along < 0.35)
    if male:
        return ramp(m.along, [0, 0.4, 1], [(58, 53, 48), (74, 67, 61), (104, 96, 88)]), keep
    colour = ramp(m.along, [0, 0.4, 1], [(176, 164, 116), (194, 182, 138), (214, 204, 168)])
    return mix(colour, (142, 126, 84), 0.32 * (np.abs((m.along * 3.2) % 1 - 0.5) < 0.22) * (m.along > 0.15) * (m.along < 0.8)), keep


def paint_caudal(m, attrs, male):
    """Yellowish olive with four or five wavy dark cross bands, made of marks on the rays."""
    if male:
        return dark_fin(m, (110, 100, 90)), cut(m, 0.07)
    colour = ramp(m.along, [0, 0.2, 0.7, 1], [(188, 174, 104), (180, 162, 92), (178, 154, 84), (190, 166, 98)])
    colour = rays_of(m, colour, (222, 204, 128), 0.45)
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    band = step(0.34, 0.20, np.abs((m.along * 3.6 + 0.55 * cell_random(ray, 7, 19) + 0.10 * np.abs(m.position * 11 - 5.5)) % 1 - 0.5))
    band = band * (0.35 + 0.65 * (m.ray < 1.7 * THIN))
    return mix(colour, (74, 66, 40), 0.70 * band * (m.along > 0.08) * (m.along < 0.94)), cut(m, 0.07)


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (150, 112, 102) if male else (150, 104, 88)), ("gills", (24, 21, 20) if male else (62, 54, 36))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), attrs, male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

DORSALS, ANALS = ("dorsal_fin_1", "dorsal_fin_2", "dorsal_fin_3"), ("anal_fin", "anal_fin_2")


def lay_fins(clip, back, belly=0.0):
    """Lets the long fins sink into the body, all their pieces alike, so that each stays whole."""
    for bone in DORSALS:
        clip.hold(bone, "position", (0, -back * U, 0))
    for bone in ANALS:
        clip.hold(bone, "position", (0, belly * U, 0))


def animations():
    clips = {}

    # Resting on the rock, propped on the pectoral and pelvic fins. It breathes, bends its hind part a little and looks
    # aside with a jerk, to one side and then the other. Nothing here lifts or tips the body, which keeps its hold.
    idle = animkit.Clip(3.0, 60)

    def look(phase):
        return step(0.20, 0.25, phase) - 1.7 * step(0.58, 0.64, phase) + 0.7 * step(0.86, 0.93, phase)
    idle.rotate("body", lambda phase: (0, 4.5 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -6.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 2.0 * look(phase) + 1.0 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 2.5 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    for bone in DORSALS:
        idle.track(bone, "position", lambda phase: (0, -0.6 * U * (1 - animkit.sine(phase, 1, 60)), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * animkit.sine(phase, 3, 60), 0))
    clips["idle"] = idle

    # A short low burst: the whole body winds, and the pectoral fins row.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -5.0, 0), ("rear", 11.0, 45), ("tail", 14.0, 105), ("caudal_fin", 16.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 17 * animkit.sine(phase, 2)), s * (6 + 9 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (28, sign * 16, 0))
    swim.track("root", "position", lambda phase: (0, 0.05 + 0.015 * animkit.sine(phase, 1), 0))
    lay_fins(swim, 1.4, 0.4)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -7.0, 0), ("rear", 15.0, 45), ("tail", 17.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, -sign * 20))
        dart.hold(f"pectoral_{side}", "scale", (1, 0.55, 1))      # the fan closes
        dart.hold(f"pelvic_{side}", "rotation", (34, sign * 30, 0))
    lay_fins(dart, 4.0, 1.8)
    clips["dart"] = dart

    # Out of the water, as a shanny left by the tide knows it: lying on its left side. Two bursts in which head and tail curl
    # up off the ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -3.9 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -16), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (30 - 5 * max(0.0, curl(phase))), -s * 20))
        flop.hold(f"pectoral_{side}", "scale", (1, 0.6, 1))
        flop.hold(f"pelvic_{side}", "rotation", (28, sign * 28, 0))
    lay_fins(flop, 2.6, 0.8)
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, breeding in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, breeding)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
