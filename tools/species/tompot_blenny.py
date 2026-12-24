"""Tompot blenny (Parablennius gattorugine): model, both textures and animations.

    python tools/species/tompot_blenny.py            writes the four asset files
    python tools/species/tompot_blenny.py --layout   writes a texture that shows the layout instead

A fish of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent of the
total length, as measured from photographs of living fish from the side.

A stout blenny without scales, heaviest right behind the head: the forehead is almost vertical, the eyes stand
high, the mouth lies low, and from the nape on the body tapers evenly. It lies on the rock, propped on the
finger-like rays of its pelvic fins, whose tips reach the ground at y = 0. Over each eye stands a branched
tentacle: two crossed sheets, so that it shows from the side and from the front.

The single dorsal fin, XIV spines and 19 soft rays with a shallow notch between them, and the anal fin run along
three bones, each fin as one sheet divided at the joints, so that they follow the winding body.

Females, young and males out of season are pale with seven dark bars that run on into the dorsal fin; the
breeding male is chocolate brown, with orange tips to its fin rays. That is the second texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "tompot_blenny"
WIDTH, HEIGHT = 256, 192
LENGTH = 2.88
U = LENGTH / 100            # one percent of the length
DENSITY = 2.3 / U           # texels per unit
EYE_DENSITY = 3.1 / U
SNOUT = 14.7 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.60, -3.50, 3.50),
    (2.6, 6.70, -4.90, 5.10),
    (5.0, 8.40, -6.10, 5.90),
    (7.5, 9.10, -7.20, 6.50),
    (11.0, 9.55, -8.90, 7.30),
    (16.5, 10.50, -10.90, 8.30),
    (22.5, 11.00, -12.10, 8.60),
    (28.0, 11.20, -12.50, 8.30),
    (34.0, 10.90, -12.50, 7.70),
    (46.0, 9.10, -11.90, 6.20),
    (57.0, 6.60, -11.00, 4.80),
    (68.0, 3.60, -10.00, 3.40),
    (84.0, -0.50, -8.40, 1.75),
    (89.0, -0.60, -8.30, 1.30),
])
MOUTH_CORNER = 7.5
JOINTS = (46.0, 68.0, 84.0)       # body | rear | tail | caudal fin
AXIS = -4.45                      # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.46, 0.045), (0.85, 0.21), (1.00, 0.50), (0.90, 0.80), (0.54, 0.97)]
TAIL_SHAPE = [(0.75, 0.13), (0.75, 0.13), (1.00, 0.50), (0.75, 0.87), (0.75, 0.87)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.35, 1.0, 1.0, 0.45, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return -1.35 - np.asarray(d) * 2.0 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.38, 0.035), (0.72, 0.27), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is narrow between the eyes, and the cheeks bulge below them.
    eye = section([11.2, 11.2, 11.2, 11.2, 11.0, 10.4, 10.0], [(0.40, 0.030), (0.74, 0.23), (1.0, 0.58), (0.92, 0.82), (0.52, 0.97)])
    cheek = section([17.0, 17.0, 17.0, 17.0, 16.2, 14.6, 14.0], [(0.45, 0.040), (0.84, 0.20), (1.02, 0.56), (0.93, 0.82), (0.54, 0.97)])
    gill = section([21.5, 21.5, 22.0, 24.6, 23.8, 20.4, 18.5], [(0.47, 0.045), (0.87, 0.21), (1.03, 0.53), (0.94, 0.81), (0.54, 0.97)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.2, 3.6, 3.6, 4.2, 3.6, 3.6, 3.2]) * U
    return [
        snout(0.0, [(0.52, 0.10), (0.92, 0.48)]),
        snout(2.6, [(0.44, 0.06), (0.80, 0.38)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([33.0, 33.0, 33.0, 33.5, 33.0, 32.0, 31.5], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11
EYE = dict(d=11.0, h=5.60, x=5.00, radius=3.15 * U)
EYE_LOOK = (0.90, 0.17, -0.34)   # sideways, somewhat forwards and a little up
SOCKET = 1.26                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2
TENTACLE = (6.4, 7.6)            # width and height of the sheet with the tentacle, in percent
TENTACLE_SIZE = (26, 30)         # the same on the texture

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (212, 2), "eye": (212, 44), "tentacle": (212, 76), "mouth": (242, 76), "gills": (242, 86),
          "dorsal": (2, 92), "pectoral": (178, 110), "anal": (2, 146), "jaw": (100, 146), "pelvic": (128, 146)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


SPINES, SOFT = np.linspace(20.4, 50.8, 14), np.linspace(52.6, 82.6, 19)
DORSAL_BASES = np.concatenate([SPINES, SOFT])
ANAL_BASES = np.linspace(47.0, 81.6, 23)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    heights = np.interp(DORSAL_BASES, [20.4, 23, 26, 36, 46, 50.8, 52.6, 57, 64, 74, 79, 82.6], [5.6, 7.6, 7.9, 7.6, 6.6, 5.2, 5.7, 8.2, 9.6, 9.6, 8.6, 6.4])
    leans = np.interp(DORSAL_BASES, [20.4, 24, 36, 50.8, 52.6, 64, 82.6], [3.2, 3.6, 3.4, 2.8, 3.6, 5.6, 7.6])
    dorsal = rise(DORSAL_BASES, heights, leans)
    reach = np.interp(ANAL_BASES, [47, 50, 58, 74, 81.6], [1.5, 2.3, 3.3, 4.6, 4.2])
    anal = rise(ANAL_BASES, reach, np.interp(ANAL_BASES, [47, 58, 81.6], [1.8, 3.0, 4.6]), down=True)

    # Tail fin: a small round fan.
    spread = np.linspace(-1, 1, 12)
    far = np.interp(np.abs(spread), [0, 0.4, 0.75, 1], [99.6, 99.1, 97.0, 93.4])
    wide = np.interp(np.abs(spread), [0, 0.4, 0.75, 1], [0, 3.2, 5.9, 6.9])
    caudal = [((85.6 * U, y(AXIS + 3.0 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # a broad fan; the lower rays are thick and free at their tips
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [11.0, 13.8, 17.0, 19.4, 19.2, 16.8, 13.2]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -6, 34]))
        base = np.array([0.6 * abs(t), 4.2 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, 0.6 * U), (10.6 * U, 1.9 * U)), ((0.0, -0.6 * U), (10.0 * U, -1.5 * U))]
    more = dict(pad=0.6 * U, embed=2.4 * U)
    return {
        "dorsal": Fin(dorsal, [0, 2, 7, 13, 16, 21, 28, 32], **more),
        "anal": Fin(anal, [0, 4, 13, 22], **more),
        "caudal": Fin(caudal, [0, 2, 5, 6, 9, 11], pad=0.6 * U, embed=2.5 * U),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], pad=0.6 * U, embed=2.4 * U),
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
PECTORAL_ORIGIN = np.array([7.3 * U, y(-4.4), z(25.6)])
PECTORAL_ALONG = unit([0.56, -0.10, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 0.80, 0.30]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.6 * U, y(-10.3), z(16.0)])
PELVIC_ALONG = unit([0.44, -0.285, 0.60])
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "tentacle"), without=("jaw",), tolerance=0.018)
    lips = blunt.rings[0]
    under = [(0.8 * lips[3, 0], y(mouth(0) - 1.6), z(1.5)), (0, y(mouth(0) - 1.6), z(1.0))]
    for side in (1, -1):
        for points, texels in ((lips[[0, 1, 2, 3]], [0, 1, 2, 3]), ([lips[3], *under, (0, lips[3, 1], z(0))], [3, 3, 3, 3]), ([lips[0], lips[3], (0, lips[3, 1], z(0))], [0, 3, 3])):
            model.far["body"].add([np.array(p) * (side, 1, 1) for p in points], [loft.flat[0][j] + corner + (0.6, -0.6 * (j == 3)) for j in texels],
                                  outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket and stands out from the head. Over it
    stands the tentacle, two crossed sheets. Returns a flat square that stands for the right eye from afar."""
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
    x, v = LAYOUT["tentacle"]
    wide, high = TENTACLE
    root = np.array([5.0 * U, y(EYE["h"] + 3.1), z(EYE["d"] + 0.4)])
    rising = unit([-0.32, 1.0, 0.04])     # leaning inwards, so that light falls on it from above
    flap = [(-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1)]      # attributes of the tentacle: across it and up it
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
        for number, (along, outward) in enumerate((((0.25, 0, 0.97), (1, 0, 0)), ((0.97, 0, -0.25), (0, 0, -1)))):
            body.add([(root + (a * wide * np.array(along) + b * high * rising) * U) * (side, 1, 1) for a, b in flap],
                     [(x + (a + 0.5) * TENTACLE_SIZE[0], v + (1 - b) * TENTACLE_SIZE[1]) for a, b in flap], outward=np.array(outward) * (side, 1, 1),
                     island="tentacle", attrs=flap, mirrored=side < 0 or number > 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.9)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
GROUND = [(146, 114, 82), (154, 120, 88), (196, 154, 112), (242, 188, 134), (252, 198, 142), (255, 204, 148), (255, 212, 160), (250, 214, 170), (240, 208, 170)]
DARK = [(76, 44, 32), (80, 46, 34), (100, 56, 42), (122, 66, 50), (134, 72, 56), (140, 78, 60), (150, 90, 70), (170, 116, 92), (190, 142, 116)]
NET = [(196, 172, 144), (206, 182, 152), (236, 214, 186), (255, 232, 196), (255, 234, 200), (255, 236, 204), (255, 238, 210), (252, 236, 210), (246, 230, 208)]
MALE_GROUND = [(66, 38, 27), (70, 40, 28), (90, 50, 35), (114, 62, 43), (122, 67, 46), (126, 70, 48), (128, 74, 52), (124, 76, 56), (118, 76, 58)]
MALE_NET = [(100, 62, 44), (104, 66, 46), (130, 80, 56), (158, 96, 66), (170, 106, 74), (176, 114, 82), (176, 118, 88), (166, 114, 88), (156, 110, 86)]
# The dark bars: place on the back and half width. They run on into the dorsal fin.
BARS = [(23.6, 1.9), (31.8, 3.0), (42.6, 3.1), (53.4, 2.9), (63.0, 2.6), (71.8, 2.3), (80.0, 1.9)]


def cells(a, b, size, seed):
    """An irregular honeycomb. For every place: how far it is from the wall to the next cell, in the same unit,
    the middle of its cell, and a random number of that cell. The rows lie askew to those of the texels, or they
    would look like bricks."""
    cos, sin = np.cos(0.45), np.sin(0.45)
    a, b = a * cos + b * sin, b * cos - a * sin
    first, second = np.full(np.shape(a), np.inf), np.full(np.shape(a), np.inf)
    middle = [np.zeros(np.shape(a)) for _ in range(3)]
    height = 0.87 * size
    row = np.round(b / height)
    for dj in (-1, 0, 1):
        j = row + dj
        shift = 0.5 * (j % 2)
        column = np.round(a / size - shift)
        for di in (-1, 0, 1):
            i = column + di
            ca = (i + shift + 0.62 * (cell_random(i, j, seed) - 0.5)) * size
            cb = (j + 0.62 * (cell_random(i, j, seed + 1) - 0.5)) * height
            away = np.hypot(a - ca, b - cb)
            nearer = away < first
            second = np.where(nearer, first, np.minimum(second, away))
            first = np.where(nearer, away, first)
            for store, value in zip(middle, (ca, cb, cell_random(i, j, seed + 2))):
                store[nearer] = value[nearer]
    ca, cb, chance = middle
    return (second - first) / 2, ca * cos - cb * sin, cb * cos + ca * sin, chance


def wall(edge):
    """The pale line between two cells, about one texel wide."""
    return step(0.42, 0.10, edge)


def bars_at(d, t, chance):
    """How strongly a place belongs to one of the dark bars. Whole cells belong to them, which frays their edges."""
    breadth = np.interp(t, [0, 0.10, 0.20, 0.34, 0.42, 0.55, 0.80, 1.0], [1.0, 0.90, 1.20, 1.05, 0.62, 1.10, 1.0, 0.5])
    dark = np.zeros(np.shape(d))
    for number, (at, half) in enumerate(BARS):
        at = at + (cell_random(number, 3, 41) - 0.5) * 2.2 * step(0.36, 0.46, t)       # the lower blotches stand a little out of line
        dark = np.maximum(dark, step(half + 0.35, half - 0.35, np.abs(d - at) / breadth + 2.4 * (chance - 0.5)))
    return dark


def half_girth(ring):
    lengths = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U for points in rings()]
    lengths[0] = lengths[1] = lengths[2]
    return np.interp(ring, np.arange(len(lengths)), lengths)


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    around = t * half_girth(ring)
    edge, cd, cb, chance = cells(d, around, 2.15, 5)
    ct = cb / np.maximum(half_girth(ring), 1)
    ct = np.where(ring < 0.1, t, ct)
    colour = (paint_male_trunk if male else paint_female_trunk)(d, h, t, edge, cd, ct, chance)

    # a dark line where the fins stand on the body, and the shadow behind the gill cover
    colour *= (1 - 0.20 * (t < 0.022) * (d > 20) * (d < 84) - 0.14 * (t > 0.975) * (d > 47) * (d < 83))[..., None]
    colour *= (1 - 0.32 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4))[..., None]
    fine, fd, fb, fchance = cells(d, around, 1.95, 15)
    head = paint_head(h, d, k, ring, t, fine, fchance, male)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.97, 0.93, 0.94])[..., None]
    return colour * (1 + 0.07 * (noise(d * 0.25, t * 6, 1) - 0.5))[..., None]


def paint_female_trunk(d, h, t, edge, cd, ct, chance):
    """Pale beige with seven broad red-brown bars, each a square blotch on the upper flank and a longer one below
    it, and all over it a pale honeycomb."""
    ground, dark, net = ramp(t, GIRTH, GROUND), ramp(t, GIRTH, DARK), ramp(t, GIRTH, NET)
    ground = mix(ground, (206, 148, 104), 0.50 * step(0.55, 1.0, chance) * step(0.95, 0.75, t))
    ground = mix(ground, dark, 0.45 * (chance > 0.86) * step(0.9, 0.7, t))
    ground = mix(ground, (255, 240, 214), 0.70 * (chance < 0.34) * step(0.20, 0.10, np.abs(ct - 0.64)))      # pale spots low on the flank
    # a row of warm cream patches between the bars, right under the fin
    ground = mix(ground, ramp(t, [0, 0.12, 0.25], [(214, 178, 132), (236, 200, 152), (255, 226, 178)]), 0.62 * step(0.06, 0.04, np.abs(ct - 0.17)))
    bars = bars_at(cd, ct, chance)
    dark = mix(dark, (184, 106, 76), 0.34 * chance)
    colour = mix(ground, dark, 0.94 * bars)
    colour = mix(colour, net, wall(edge) * (0.50 - 0.18 * bars))
    # pale skin at the root of the tail fin, then the red-brown of the fin
    return mix(colour, (178, 100, 70), 0.55 * step(84.5, 87.5, d))


def paint_male_trunk(d, h, t, edge, cd, ct, chance):
    """Chocolate brown; the bars show only as a shade, and pale specks run along the middle of the flank."""
    colour = ramp(t, GIRTH, MALE_GROUND)
    bars = bars_at(cd, ct, chance)
    colour = mix(colour, (62, 32, 24), 0.40 * bars)
    colour = mix(colour, ramp(t, GIRTH, MALE_NET), wall(edge) * (0.46 - 0.16 * bars))
    # specks: whole cells between the bars, most of them on the middle line and under the fin
    line = np.maximum(step(0.10, 0.03, np.abs(ct - 0.45)), 0.85 * step(0.06, 0.02, np.abs(ct - 0.17)))
    speck = step(0.30, 0.50, chance * line) * (1 - bars) * (cd > 27) * (cd < 84)
    colour = mix(colour, (232, 184, 138), 0.66 * speck * step(-0.2, 0.3, edge))
    below = (chance > 0.72) * step(0.55, 0.65, ct) * step(0.97, 0.90, ct) * (1 - bars) * (d > 30)
    colour = mix(colour, (204, 146, 106), 0.42 * below)
    return mix(colour, (170, 72, 44), 0.45 * step(84.5, 87.5, d))


def paint_head(h, d, k, ring, t, edge, chance, male):
    """Brown under a fine pale net, a dark patch behind the eye, a pale or orange blotch below it, and thick lips."""
    sides = step(5.6, 4.6, k)
    if male:
        colour = ramp(k, np.arange(7), [(64, 36, 26), (70, 40, 28), (96, 54, 38), (118, 66, 46), (124, 72, 50), (120, 72, 52), (112, 70, 52)])
        net, strength = ramp(k, np.arange(7), [(110, 78, 62), (116, 82, 64), (146, 104, 82), (176, 126, 98), (182, 134, 106), (170, 124, 98), (156, 112, 90)]), 0.36
        patch, blotch, cream = (58, 30, 24), (190, 104, 62), (150, 92, 68)
        lip_colour, lip_corner, fold_colour, cleft = (214, 128, 92), (240, 134, 64), (70, 38, 28), (52, 24, 20)
    else:
        colour = ramp(k, np.arange(7), [(128, 88, 62), (138, 94, 66), (180, 122, 86), (216, 146, 98), (230, 164, 114), (236, 182, 134), (234, 192, 152)])
        net, strength = ramp(k, np.arange(7), [(194, 168, 138), (204, 176, 144), (238, 208, 172), (255, 230, 190), (255, 232, 196), (255, 234, 200), (250, 230, 200)]), 0.62
        patch, blotch, cream = (112, 66, 44), (255, 198, 136), (255, 232, 204)
        lip_colour, lip_corner, fold_colour, cleft = (246, 208, 184), (252, 182, 116), (150, 92, 66), (104, 56, 42)
    # pale snout and forehead
    colour = mix(colour, cream, 0.55 * step(9.5, 3.0, d + 0.35 * np.abs(h - 2)))
    colour = mix(colour, patch, 0.30 * step(0.55, 0.75, noise(d * 0.45 + 5, h * 0.45, 3)) * sides * (d > 6))
    colour = mix(colour, net, strength * wall(edge))
    # the dark patch behind the eye, nearly without a net, and the band from the eye over the nape
    behind = step(1.12, 0.84, np.hypot((d - 17.6) / 2.9, (h - 2.6) / 3.3) + 0.25 * (chance - 0.5))
    colour = mix(colour, patch, 0.80 * behind)
    colour = mix(colour, cream, 0.62 * step(0.4, 0.15, np.abs(np.hypot((d - 17.4) / 3.7, (h - 2.4) / 4.3) - 1) * 3) * (d > 17) * (h < 4) * sides)
    # the blotch on the cheek below and behind the eye
    cheek = step(1.12, 0.84, np.hypot((d - 13.6) / 1.75, (h + 1.7) / 1.95) + 0.2 * (chance - 0.5))
    colour = mix(colour, blotch, 0.88 * cheek)
    # dark spokes from the eye down to the mouth and backwards below the blotch
    for ends, width, dark in (([(9.4, 0.6), (7.6, -1.9)], 0.75, 0.55), ([(11.6, 0.0), (10.9, -5.6)], 0.9, 0.62), ([(16.6, -2.4), (15.4, -8.0)], 1.0, 0.55)):
        away, _ = paintkit.polyline_distance(d, h, ends)
        colour = mix(colour, patch, dark * step(width + 0.4, width - 0.3, away) * sides)
    # the edge of the gill cover
    colour = mix(colour, cream, 0.60 * (ring > GILL_RING - 0.13) * (k > 2) * (k < 5.2))
    colour = mix(colour, patch, 0.55 * (np.abs(ring - GILL_RING + 0.21) < 0.075) * (k > 2) * (k < 5.2))
    # lips: a thick roll, orange towards the corner of the mouth
    gap, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [1.75, 1.35])
    reach = step(MOUTH_CORNER + 0.9, MOUTH_CORNER + 0.3, d)
    colour = mix(colour, ramp(d, [2.5, 6.0], [lip_colour, lip_corner]), 0.88 * (h > gap - 0.8) * (h < gap + thick) * reach)
    colour = mix(colour, fold_colour, 0.50 * (h >= gap + thick) * (h < gap + thick + 0.45) * reach)
    colour = mix(colour, cleft, 0.72 * (h > gap - 0.8) * (h < gap + 0.36) * (d < MOUTH_CORNER))
    return mix(colour, cleft, 0.70 * (np.hypot((d - 5.6) / 0.5, (h - 3.4) / 0.5) < 1))      # nostril


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    if male:
        colour = ramp(k, [1.0, 1.7, 2.1, 3.0, 4.0], [(222, 132, 90), (206, 112, 70), (128, 72, 50), (120, 72, 52), (112, 70, 52)])
        return mix(colour, (52, 24, 20), 0.60 * (k < 1.12))
    colour = ramp(k, [1.0, 1.7, 2.1, 3.0, 4.0], [(250, 222, 202), (244, 204, 172), (232, 184, 142), (234, 196, 158), (232, 204, 174)])
    colour = mix(colour, (255, 184, 104), 0.60 * step(3.5, 6.5, d) * step(2.2, 1.7, k))
    colour = mix(colour, (164, 104, 74), 0.40 * (np.abs(k - 2.0) < 0.16))
    return mix(colour, (104, 56, 42), 0.45 * (k < 1.12))


def paint_eye(attrs, male):
    """A red-brown iris that turns dull violet towards its edge, a thin pale ring around the pupil, and a bluish rim."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if male:
        iris, outer, pale, rim = [(150, 58, 48), (158, 56, 44), (132, 44, 36), (92, 34, 30)], (112, 72, 88), (232, 150, 104), [(140, 92, 74), (112, 66, 52), (86, 46, 34), (70, 38, 28)]
    else:
        iris, outer, pale, rim = [(206, 104, 86), (214, 92, 70), (184, 70, 54), (138, 56, 46)], (158, 116, 140), (255, 214, 172), [(244, 214, 188), (206, 150, 116), (156, 100, 72), (130, 84, 60)]
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], iris)
    colour = mix(colour, outer, 0.75 * step(0.70, 0.88, radius))
    colour = mix(colour, pale, 0.72 * (radius < 0.54))
    colour = np.where((np.hypot(a, b * 1.08) < 0.45)[..., None], (14, 13, 18), colour)
    colour = np.where((radius > 1.0)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], rim), colour)
    colour = mix(colour, (58, 34, 34), 0.70 * (radius > 0.90) * (radius <= 1.02))
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.10)[..., None], (250, 250, 246), colour)


def paint_tentacle(attrs, male):
    """A small red-orange tree: a stem with twigs to both sides and two lesser stems at its foot."""
    wide, high = TENTACLE
    x, v = attrs[..., 0] * wide, attrs[..., 1] * high
    stem = [(0.0, -0.5), (0.1, 2.0), (0.0, 4.4), (0.35, 7.1)]
    away, up = paintkit.polyline_distance(x, v, stem)
    keep = away < np.interp(up, [0, 0.5, 1], [0.66, 0.42, 0.24])
    tip = 0.55 * up
    for root, end in (((0.1, 1.0), (-2.7, 2.9)), ((0.1, 1.2), (2.8, 2.7)), ((0.1, 2.2), (-2.5, 4.6)), ((0.0, 2.7), (2.6, 4.5)), ((0.0, 3.7), (-1.9, 6.2)),
                      ((0.0, 4.2), (2.3, 6.2)), ((0.1, 5.3), (-0.9, 7.3)), ((-1.3, 1.9), (-2.9, 1.7)), ((1.4, 1.95), (2.9, 1.3))):
        far, along = paintkit.segment_distance(x, v, root, end)
        twig = far < 0.20
        tip = np.where(twig & ~keep, np.maximum(tip, 0.25 + 0.75 * along), tip)
        keep |= twig
    colours = [(190, 76, 46), (250, 108, 58), (255, 164, 98)] if male else [(214, 96, 60), (255, 132, 80), (255, 212, 168)]
    return ramp(tip, [0, 0.4, 1], colours), keep


THIN = 0.26 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04, thick=THIN):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < thick) & (m.along <= 1.02) & (m.along > -0.5)


def rays_of(m, colour, ray_colour, strength):
    return mix(colour, ray_colour, strength * (m.ray < THIN) * step(1.0 / DENSITY, 2.4 / DENSITY, m.gap))


def paint_dorsal(m, attrs, male):
    """The bars of the back run on into the fin, upright in its spiny half and swept back with the rays in the
    soft one. So does the honeycomb, which fades towards the edge."""
    base = np.interp(m.position * (len(DORSAL_BASES) - 1), np.arange(len(DORSAL_BASES)), DORSAL_BASES)
    d, above = attrs[..., 0] / U, (attrs[..., 1] - y(0)) / U - top(attrs[..., 0] / U)
    soft = step(50, 58, base)
    edge, cd, cb, chance = cells(d, -above, 2.15, 5)
    along = np.clip(m.along, 0, 1)
    place = base + (0.75 - 0.45 * soft) * (d - base)
    place = np.where(m.along > 0, place + 0.6 * (cd - d), cd)
    bars = bars_at(place, np.zeros(d.shape), chance)
    bars *= step(25.5, 27.5, place)      # the fin starts with a pale patch
    if male:
        colour = ramp(along, [0, 0.4, 0.85, 1], [(84, 44, 32), (96, 50, 36), (110, 56, 38), (150, 72, 44)])
        colour = mix(colour, (178, 122, 84), 0.55 * step(0.50, 0.75, noise(d * 0.32, above * 0.35, 13)) * (1 - bars) * (1 - soft) * (along < 0.9))
        colour = mix(colour, (58, 30, 24), 0.45 * bars)
        colour = rays_of(m, colour, (54, 28, 22), 0.50)
        return mix(colour, (226, 118, 62), 0.80 * step(0.88, 0.96, m.along) * (m.ray < 1.5 * THIN)), cut(m, 0.07)
    ground = ramp(along, [0, 0.4, 0.85, 1], [(246, 200, 152), (250, 208, 166), (244, 206, 172), (246, 216, 190)])
    ground = mix(ground, (196, 124, 92), 0.55 * soft * step(0.15, 0.9, along))      # the soft half is redder, most at its edge
    dark = ramp(along, [0, 0.5, 1], [(118, 64, 48), (112, 60, 46), (134, 66, 46)])
    colour = mix(ground, dark, 0.90 * bars)
    colour = mix(colour, (255, 238, 216), wall(edge) * step(0.95, 0.35, along) * (0.44 - 0.17 * bars) * (1 - 0.35 * soft))
    colour = rays_of(m, colour, (126, 66, 48), 0.14 + 0.12 * soft)
    tips = step(0.88, 0.96, m.along) * (m.ray < 1.5 * THIN)
    return mix(colour, (250, 222, 200), 0.60 * tips * (1 - 0.6 * soft)), cut(m, 0.07)


def paint_anal(m, attrs, male):
    """Low, with the tips of the rays free."""
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.6, 1], [(104, 56, 40), (110, 56, 38), (124, 60, 40)]), (66, 34, 26), 0.45)
        colour = mix(colour, (246, 138, 76), 0.85 * step(0.62, 0.80, m.along) * (m.ray < 1.4 * THIN))
    else:
        colour = rays_of(m, ramp(m.along, [0, 0.4, 1], [(222, 172, 138), (196, 128, 98), (182, 100, 74)]), (140, 72, 52), 0.40)
        colour = mix(colour, (122, 60, 46), 0.45 * step(0.45, 0.60, noise(m.position * 8, 0.5, 15)) * (m.along < 0.8))
        colour = mix(colour, (255, 214, 184), 0.75 * step(0.72, 0.86, m.along) * (m.ray < 1.4 * THIN))
    return colour, cut(m, 0.32)


def speckled(m, count):
    """Rows of dark dashes on the rays."""
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    return (np.abs((m.along * count + 0.18 * (ray % 2)) % 1 - 0.5) < 0.24) & (m.ray < 1.3 * THIN)


def paint_pectoral(m, attrs, male):
    """A large fan. The lower rays are thick, and the membrane between their tips is cut in."""
    lower = step(0.50, 0.72, m.position)
    keep = m.inside & (m.along <= 1 - (0.07 + 0.26 * lower) * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7)
    keep |= (m.ray < np.where(lower > 0.4, 0.40, 0.26) * U) & (m.along <= 1.02) & (m.along > -0.5)
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.4, 0.8, 1], [(112, 62, 44), (92, 48, 36), (98, 50, 36), (130, 62, 42)]), (134, 74, 52), 0.45)
        colour = mix(colour, (188, 132, 96), 0.45 * step(0.55, 0.75, noise(attrs[..., 0] / U * 0.5, attrs[..., 1] / U * 0.5, 9)) * step(0.45, 0.2, m.along))
        return mix(colour, (250, 124, 72), 0.88 * step(0.74 - 0.10 * lower, 0.88, m.along) * (m.ray < np.where(lower > 0.4, 2.2, 1.5) * THIN)), keep
    colour = ramp(m.along, [0, 0.25, 0.6, 1], [(208, 172, 134), (190, 144, 108), (148, 92, 68), (142, 80, 56)])
    # the honeycomb of the flank runs out over the root of the fin
    edge, _, _, chance = cells(attrs[..., 0] / U, attrs[..., 1] / U, 2.0, 25)
    colour = mix(colour, (150, 88, 64), 0.55 * (chance > 0.55) * step(0.36, 0.16, m.along))
    colour = mix(colour, (255, 242, 222), 0.45 * wall(edge) * step(0.40, 0.18, m.along))
    colour = rays_of(m, colour, (186, 124, 90), 0.40)
    colour = mix(colour, (236, 206, 174), 0.55 * speckled(m, 4.6) * (m.along > 0.22) * (m.along < 0.90))
    return mix(colour, (226, 130, 76), 0.75 * step(0.78, 0.92, m.along) * lower), keep


def paint_pelvic(m, attrs, male):
    """Two rays like fingers, joined by skin only at their root."""
    keep = (m.ray < np.interp(m.along, [0, 0.5, 1], [0.85, 0.72, 0.50]) * U) & (m.along < 1.03) | m.inside & (m.along < 0.35)
    if male:
        return ramp(m.along, [0, 0.4, 0.75, 1], [(110, 66, 48), (126, 72, 50), (190, 100, 62), (244, 146, 88)]), keep
    colour = ramp(m.along, [0, 0.4, 1], [(228, 188, 150), (238, 206, 172), (250, 216, 184)])
    return mix(colour, (176, 104, 76), 0.40 * (np.abs((m.along * 3.2) % 1 - 0.5) < 0.22) * (m.along > 0.15)), keep


def paint_caudal(m, attrs, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.4, 0.8, 1], [(140, 72, 50), (128, 58, 40), (158, 68, 44), (214, 98, 58)]), (184, 86, 54), 0.50)
        pale = np.hypot((m.along - 0.02) / 0.16, (m.position - 0.75) / 0.2) < 1
        return mix(colour, (236, 190, 142), 0.6 * pale), cut(m, 0.05)
    colour = ramp(m.along, [0, 0.2, 0.7, 1], [(214, 158, 122), (198, 128, 96), (184, 98, 70), (204, 112, 78)])
    colour = mix(colour, (126, 62, 46), 0.62 * step(0.30, 0.16, np.abs((m.along * 3.0 + 0.5 * noise(m.position * 6, 0.5, 19)) % 1 - 0.5)) * (m.along > 0.10))
    return rays_of(m, colour, (236, 170, 128), 0.34), cut(m, 0.05)


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (196, 104, 92) if male else (226, 160, 142)), ("gills", (44, 22, 18) if male else (104, 56, 44))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "tentacle", WIDTH, HEIGHT)
    tree, keep = paint_tentacle(attrs, male)
    colour[mask], alpha[mask] = tree[mask], keep[mask]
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


def pulse(phase, start, end):
    """Rises from 0 to 1 and falls back between two phases."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


def animations():
    clips = {}

    # Sitting on the rock, propped on the pelvic fins. It only breathes, now and then looks aside and raises its
    # dorsal fin a little. Nothing here lifts or tips the body, so that it keeps its hold on the ground.
    idle = animkit.Clip(4.0, 80)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.42, 0.48, phase) - step(0.80, 0.90, phase)
    idle.rotate("body", lambda phase: (0, 5.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -6.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 1.0 * look(phase) + 0.8 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 4)) ** 1.5, 0, 0))
    for bone in DORSALS:
        idle.track(bone, "position", lambda phase: (0, -1.1 * U * (1 - pulse(phase, 0.12, 0.40)), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * animkit.sine(phase, 4, 60), 0))
    clips["idle"] = idle

    # A short low burst: the whole body winds, more like an eel than a perch, and the pectoral fins row.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -5.5, 0), ("rear", 12.0, 45), ("tail", 15.0, 105), ("caudal_fin", 15.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 18 * animkit.sine(phase, 2)), s * (6 + 9 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (24, sign * 14, 0))
    swim.track("root", "position", lambda phase: (0, 0.06 + 0.02 * animkit.sine(phase, 1), 0))
    lay_fins(swim, 1.8, 0.4)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -7.0, 0), ("rear", 15.0, 45), ("tail", 17.0, 105), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, -sign * 20))
        dart.hold(f"pectoral_{side}", "scale", (1, 0.55, 1))      # the fan closes
        dart.hold(f"pelvic_{side}", "rotation", (28, sign * 28, 0))
    lay_fins(dart, 4.2, 1.8)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -5.0 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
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
