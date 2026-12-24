"""Banggai cardinalfish (Pterapogon kauderni): model, texture and animations.

    python tools/species/banggai_cardinalfish.py            writes the three asset files
    python tools/species/banggai_cardinalfish.py --layout   writes a texture that shows the layout instead

A fish of 7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the tips
of the tail. Everything is measured from a living fish exactly from the side, in percent of the total
length: `u` behind the tip of the snout, `v` above the snout. The tips of the long pelvic fins are at 0,
the belly hangs far above them.

Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "banggai_cardinalfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.12
UNIT = LENGTH / 100
DENSITY = 290               # texels per unit
TEXEL = 1 / (DENSITY * UNIT)     # in percent
EYE_DENSITY = 330
PELVIC_BASE, PELVIC_SPLAY = -9.6, np.radians(20)
AXIS = (-PELVIC_BASE + (41.6 + PELVIC_BASE) * np.cos(PELVIC_SPLAY)) * UNIT


def z(d):
    return d - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


# Outline of head and trunk in percent: back, belly, half width.
STATIONS = np.array([
    (0.0, 1.0, -1.9, 1.7),
    (2.0, 3.4, -4.0, 2.7),
    (5.0, 6.7, -7.0, 3.7),
    (9.3, 9.8, -9.5, 4.7),
    (13.7, 11.8, -10.9, 5.5),
    (17.5, 12.7, -11.6, 6.0),
    (21.5, 13.1, -11.8, 6.3),
    (26.0, 13.3, -11.6, 6.3),
    (31.0, 13.2, -11.4, 5.9),
    (34.5, 12.3, -11.3, 5.4),
    (38.0, 10.4, -11.0, 4.8),
    (43.0, 7.7, -9.8, 3.9),
    (48.7, 6.3, -7.2, 2.9),
    (55.0, 5.0, -4.9, 2.0),
    (62.0, 4.3, -4.2, 1.2),
])
OUTLINE = Profile(("top", "bot", "w"), [(u * UNIT, height(t), height(b), w * UNIT) for u, t, b, w in STATIONS])
MOUTH = (height(-0.5), 5.4 * UNIT, height(-5.0))      # height of the cleft at the tip, then length and height of its corner
JOINTS = (34.5 * UNIT, 53 * UNIT, 60.5 * UNIT)        # body | rear | tail | caudal fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.035), (0.80, 0.165), (1.00, 0.46), (0.88, 0.75), (0.48, 0.950)]
TAIL_SHAPE = [(0.46, 0.050), (0.84, 0.200), (1.00, 0.48), (0.86, 0.78), (0.46, 0.945)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.004, 0.008, 0.009, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it slopes down steeply."""
    return MOUTH[0] - d * (MOUTH[0] - MOUTH[2]) / MOUTH[1]


def section(us, shape):
    """Half ring. Each point may sit at its own length, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(us, float) * UNIT, (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.48 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides, back):
    """Half ring of the upper jaw. It ends at the mouth: its last three points are one, in the middle
    of the palate. `back` is how far the sides sweep back, which rounds the lips seen from above."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[(0, m - 0.0007, z(d))] * 3])
    ring[:, 2] += back * ring[:, 0] / w
    return ring


def rings():
    corner = section([4.4, 4.4, 4.6, 5.4, 5.4, 5.4, 5.4], [(0.44, 0.02), (0.88, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH[1])
    # Forehead and throat run straight past the eye, so one long flat facet carries it.
    cheek = section([14.4, 14.4, 14.4, 14.4, 13.4, 11.4, 10.4], [(0.42, 0.030), (0.84, 0.160), (1.0, 0.70), (0.86, 0.86), (0.48, 0.965)])
    gill = section([18.0, 18.2, 19.4, 21.0, 20.0, 16.0, 14.0], [(0.40, 0.03), (0.81, 0.155), (1.0, 0.47), (0.90, 0.75), (0.50, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0015, 0)], axis=1)
    # the flesh of the tail stalk runs out into a thin edge on the fin
    end = section([61.2, 61.5, 62.0, 62.4, 62.0, 61.5, 61.2], TAIL_SHAPE) * (0, 1, 1)
    return [
        snout(0.25 * UNIT, [(0.55, 0.12), (0.92, 0.45)], 0.010),
        snout(2.0 * UNIT, [(0.48, 0.05), (0.90, 0.26)], 0.006),
        corner,
        cheek,
        gill,
        shoulder,
        section(28, BODY_SHAPE),
        section(34.5, BODY_SHAPE),
        section(43, BODY_SHAPE),
        section(53, TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL = 2, 4, 7, 9
EYE = dict(u=9.2, v=-0.9, radius=4.75 * UNIT)
EYE_FOOT, EYE_TOP = 1.08, 0.88      # the dome stands on a slope between these shares of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_FOOT * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (222, 2), "dorsal_2": (366, 2), "anal": (2, 124), "pelvic": (78, 124), "dorsal_1": (192, 124),
          "pectoral": (236, 124), "eye": (300, 124), "jaw": (344, 130), "mouth": (380, 130), "gills": (392, 130)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


class Sheet:
    """A flat fin: `outline` is the line the texture is cut out along, `faces` are a little larger. Both in percent, seen
    from the side."""

    def __init__(self, outline, faces, corner, island):
        self.outline = np.asarray(outline, float)
        self.faces = [np.asarray(face, float) for face in faces]
        every = np.concatenate(self.faces)
        self.start = np.array(corner) - np.floor([every[:, 0].min() / TEXEL, -every[:, 1].max() / TEXEL])
        self.island = island

    def add_to(self, mesh, origin, at, p_axis, q_axis, side=1, mirrored=False):
        """The point `at` of the sheet comes to lie at `origin`."""
        origin, p_axis, q_axis = (np.asarray(v, float) for v in (origin, p_axis, q_axis))
        outward = np.cross(p_axis, q_axis)
        outward = outward * np.sign(outward[0]) * (side, 1, 1)
        for face in self.faces:
            points = [(origin + ((u - at[0]) * p_axis + (v - at[1]) * q_axis) * UNIT) * (side, 1, 1) for u, v in face]
            mesh.add(points, [self.start + (u / TEXEL, -v / TEXEL) for u, v in face], outward=outward,
                     island=self.island, attrs=[tuple(p) for p in face], mirrored=mirrored)

    def inside(self, u, v):
        hit = np.zeros(np.shape(u), bool)
        for (au, av), (bu, bv) in zip(self.outline, np.roll(self.outline, -1, axis=0)):
            if av != bv:
                hit ^= ((av > v) != (bv > v)) & (u < (bu - au) * (v - av) / (bv - av) + au)
        return hit


def strip(front, hind):
    """Quads between two edges of equally many points."""
    return [[front[i], front[i + 1], hind[i + 1], hind[i]] for i in range(len(front) - 1)]


# First dorsal fin: a tall narrow pennant, carried upright.
D1_FRONT = [(17.0, 9.5), (17.3, 13.5), (17.2, 18.0), (18.4, 24.0), (19.8, 30.0), (21.4, 33.8), (23.0, 35.6)]
D1_HIND = [(23.8, 34.4), (23.4, 31.5), (23.6, 27.0), (24.5, 21.0), (25.8, 15.5), (26.2, 9.5)]
# Second one: a sickle drawn out into two threads, with a thin sail behind its root.
D2_FRONT = [(30.2, 8.5), (30.9, 13.2), (35.0, 19.2), (40.6, 25.8), (47.0, 31.9), (53.0, 36.4), (58.0, 39.3), (64.0, 42.0), (70.0, 43.6)]
D2_HIND = [(64.0, 41.0), (60.0, 38.6), (66.0, 39.6), (73.0, 39.2), (66.0, 38.3), (60.0, 35.6), (56.5, 32.4), (53.0, 28.0), (50.6, 22.5), (49.4, 17.0), (49.0, 12.0), (49.6, 4.0)]
ANAL_FRONT = [(37.4, -7.0), (38.4, -11.4), (41.8, -16.6), (45.4, -21.8), (48.6, -26.8), (52.0, -31.4), (55.4, -34.4), (57.8, -35.6)]
ANAL_HIND = [(58.6, -34.0), (58.2, -29.8), (56.6, -25.0), (55.0, -21.4), (54.4, -17.6), (54.6, -12.6), (54.6, -8.0), (54.0, -3.0)]
# The pelvic fins: large paddles.
PELVIC = [(20.4, -8.0), (20.8, -12.0), (22.0, -18.5), (24.4, -25.6), (27.8, -31.0), (32.0, -35.8), (38.6, -40.0), (44.5, -41.6), (49.0, -41.2),
          (52.4, -38.6), (52.8, -35.0), (49.0, -29.0), (43.0, -23.8), (37.6, -17.8), (33.6, -12.4), (30.6, -8.0)]
# The tail: two long lobes with a thin web in the fork.
TAIL_UPPER = [(58, 4.0), (62, 4.4), (68, 4.8), (75, 5.8), (82, 7.2), (89, 8.8), (95, 9.8), (100, 10.0)]
TAIL_UPPER_IN = [(99.8, 8.2), (95, 6.6), (89, 5.2), (82, 3.5), (76, 2.0), (72.5, 0.0)]
TAIL_LOWER_IN = [(76, -2.9), (82, -5.6), (89, -8.9), (94, -11.0), (97.9, -13.4)]
TAIL_LOWER = [(97.6, -15.0), (93, -14.6), (87, -12.6), (80, -9.4), (74, -6.9), (68, -5.2), (62, -4.2), (58, -3.9)]
# The pectoral fin, from its root at (0, 0).
PECTORAL_RAYS = [(np.radians(a), r) for a, r in zip(np.linspace(-38, 20, 9), (9.0, 11.5, 13.6, 15.0, 15.8, 16.0, 15.4, 14.0, 11.6))]
PECTORAL = [(-1.2, -1.7), *[(r * np.cos(a), 1.9 * np.sin(a) + r * np.sin(a)) for a, r in PECTORAL_RAYS], (-1.2, 1.7)]


def sheets():
    return {name: Sheet(outline, faces, LAYOUT[name], name) for name, outline, faces in (
        ("dorsal_1", D1_FRONT + D1_HIND, strip([(16.6, 9.5), (16.7, 20.0), (21.4, 36.4)], [(26.5, 9.5), (25.4, 19.0), (24.4, 35.6)])),
        ("dorsal_2", D2_FRONT + D2_HIND, strip([(29.6, 8.5), (30.0, 14.0), (45.8, 32.6), (58.0, 40.0), (70.5, 44.4)], [(50.0, 3.5), (49.8, 13.0), (55.0, 29.3), (61.0, 35.2), (73.8, 38.6)])),
        ("anal", ANAL_FRONT + ANAL_HIND, strip([(37.0, -7.0), (37.9, -11.7), (48.0, -27.2), (57.4, -36.4)], [(54.4, -2.5), (55.1, -12.8), (57.4, -25.0), (59.3, -34.6)])),
        ("pelvic", PELVIC, strip([(20.0, -8.0), (20.2, -17.0), (27.0, -33.4), (44.5, -43.6)], [(31.0, -8.0), (36.0, -14.8), (47.4, -26.4), (56.0, -38.2)])),
        ("caudal", TAIL_UPPER + TAIL_UPPER_IN + TAIL_LOWER_IN + TAIL_LOWER,
         [[(58, 4.5), (76, 6.6), (76, -0.4), (58, -0.4)], [(76, 6.6), (90, 9.9), (90, 5.0), (76, 1.2)], [(90, 9.9), (100, 10.7), (100, 8.0), (90, 5.0)],
          [(58, -4.5), (76, -8.4), (76, -0.4), (58, -0.4)], [(76, -8.4), (88, -13.8), (88, -7.8), (76, -2.2)], [(88, -13.8), (98.1, -15.7), (98.1, -13.0), (88, -7.8)]]),
        ("pectoral", PECTORAL, [[(-1.4, -2.0), (8.6, -8.8), (16.2, -4.0), (-1.4, 0.2)], [(-1.4, 0.2), (16.2, -4.0), (16.4, 3.4), (-1.4, 2.0)], [(-1.4, 2.0), (16.4, 3.4), (11.4, 6.2)]]),
    )}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


PECTORAL_ORIGIN = np.array([5.7 * UNIT, height(-3.0), z(23.2 * UNIT)])
PECTORAL_ALONG = unit([0.46, -0.10, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_AT = (25.0, PELVIC_BASE)
PELVIC_ORIGIN = np.array([2.0 * UNIT, height(PELVIC_BASE), z(PELVIC_AT[0] * UNIT)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(26 * UNIT)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(MOUTH[1]), z(MOUTH[1])))
    for name, parent, u, v in (("dorsal_fin_1", "body", 17.6, 11.8), ("dorsal_fin_2", "rear", 32.5, 11.6), ("anal_fin", "rear", 39.5, -9.6)):
        model.bone(name, parent, (0, height(v), z(u * UNIT)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH[1])) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), inside=(0, height(20), z(5 * UNIT)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, sectors in ((FIRST_REAR, rear, ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5))), (FIRST_TAIL, tail, ((0, 2), (2, 3), (3, 5)))):
        ring, flat = loft.rings[index], loft.flat[index]
        centre, reach = np.array([0, (ring[0, 1] + ring[-1, 1]) / 2, ring[0, 2]]), 0.42 * ring[:, 0].max()
        inner = (ring - centre) * (0.95, 0.98, 1) + centre - (0, 0, reach)
        for a, b in sectors:
            for side in (1, -1):
                mesh.add([inner[a] * (side, 1, 1), ring[a] * (side, 1, 1), ring[b] * (side, 1, 1), inner[b] * (side, 1, 1)],
                         [flat[j] - (0.3 * reach * DENSITY * i, 0) + corner for j, i in ((a, 1), (a, 0), (b, 0), (b, 1))], inside=centre, island="skin", mirrored=True)

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        flat = [loft.flat[0][j] + (1, 0) for j in (0, 1, 2, 3)]
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                 attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in (0, 1, 2, 3)], mirrored=side < 0)
    body.add([tip[j] * (side, 1, 1) for j, side in ((0, 1), (3, 1), (3, -1))], [loft.flat[0][j] + (1, 0) + corner for j in (0, 3, 3)],
             outward=(0, 0, -1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. It reaches a little beyond the upper one.
    def jaw_ring(d, scale=1.0, back=0.0):
        ring = np.array(chin_points(d, scale))
        ring[0, 1] -= 0.0007
        ring[:, 2] += back * ring[:, 0] / ring[0, 0]
        return ring
    chin = Loft([jaw_ring(-0.3 * UNIT, 0.98, 0.010), jaw_ring(2.0 * UNIT, 1.0, 0.006), jaw_ring(5.7 * UNIT, 1.012) - (0, 0.0007, 0)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH[1])) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(3 * UNIT), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in ((0, 1), (1, 2)):
        jaw.add([chin.rings[i][0] * (side, 1, 1) - (0, 0.002, 0) for i, side in ((a, 1), (b, 1), (b, -1), (a, -1))], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 3)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in (0, 1, 2, 3)], mirrored=side < 0)
    jaw.add([chin.rings[0][j] * (side, 1, 1) for j, side in ((0, 1), (3, 1), (0, -1))], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 3, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    parts = sheets()
    for part, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[part].add_to(model.mesh(bone), (0, AXIS, z(0)), (0, 0), (0, 0, 1), (0, 1, 0))
    for side in (1, -1):
        name = "right" if side > 0 else "left"
        parts["pectoral"].add_to(model.mesh(f"pectoral_{name}"), PECTORAL_ORIGIN, (0, 0), PECTORAL_ALONG, PECTORAL_ACROSS, side, side < 0)
        # hanging down, the pelvic fins spread to the sides, a little more so behind
        parts["pelvic"].add_to(model.mesh(f"pelvic_{name}"), PELVIC_ORIGIN, PELVIC_AT, (0.17, 0, 0.985), (-np.sin(PELVIC_SPLAY), np.cos(PELVIC_SPLAY), 0), side, side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, without=("jaw",), tolerance=0.022)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns
    a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 1, 2), (CORNER_RING + 1, 3), (CORNER_RING, 3))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["u"] * UNIT)])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, out):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + out * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(EYE_FOOT, -0.005), circle(EYE_TOP, 0.012)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    reach = 0.94 * EYE["radius"]
    return [(spot + a * back + b * up + 0.010 * normal, eye_corner + EYE_DENSITY * np.array([a, -b]))
            for a, b in ((reach, reach), (-reach, reach), (-reach, -reach), (reach, -reach))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so silver is painted nearly white.

GIRTH = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.88, 1.00]
SILVER = [(196, 188, 158), (210, 202, 172), (230, 223, 200), (243, 237, 222), (249, 245, 236), (253, 251, 246), (255, 254, 250), (246, 244, 238)]
BLACK, BLUISH = (24, 22, 30), (44, 46, 62)
PEARL, GLINT = (232, 246, 255), (184, 224, 255)
BROWN, AMBER, SAIL_RAY = (92, 58, 46), (200, 160, 118), (166, 122, 84)

# The three bars: height, front edge, hind edge, in percent.
BARS = [np.array([(11.5, 9.0, 14.4), (7.0, 7.6, 12.8), (4.0, 6.7, 11.7), (-1.0, 6.4, 11.4), (-6.0, 6.3, 11.4), (-10.0, 8.0, 12.0), (-12.0, 8.6, 12.2)]),
        np.array([(13.0, 16.0, 22.2), (6.0, 15.6, 22.2), (-2.0, 16.4, 22.4), (-12.0, 17.6, 23.6)]),
        np.array([(13.4, 30.6, 37.2), (10.0, 31.6, 38.4), (6.0, 33.6, 39.8), (1.0, 36.0, 41.6), (-4.0, 37.6, 42.8), (-8.0, 38.2, 44.0), (-12.0, 38.6, 45.0)])]
# Small pearls between the bars and behind them.
SPOTS = [(24.6, 8.4), (27.2, 9.6), (29.6, 9.0), (25.0, 4.8), (27.4, 6.4), (30.2, 5.6), (24.4, 1.2), (27.2, 2.2), (30.4, 1.4), (33.4, 2.8), (26.6, -1.4), (30.6, -2.2), (34.0, -1.2),
         (28.2, -5.4), (31.6, -6.0), (34.8, -5.4), (43.4, 1.2), (45.6, 0.6), (47.8, 0.3), (50.0, 0.1), (52.2, 0.0), (54.4, -0.1), (56.6, -0.2), (58.8, -0.3), (45.2, -2.8), (48.4, -3.0), (47.2, -5.6), (51.8, -2.8)]


def line(colour, tone, u, v, points, half, strength=1.0):
    """A line whose edges are blended over a texel."""
    distance, _ = paintkit.polyline_distance(u, v, points)
    return mix(colour, tone, strength * step(half + TEXEL / 2, half - TEXEL / 2, distance))


def dots(colour, tone, u, v, places, size):
    """Round spots; `size` is one radius or one for each."""
    for (a, b), radius in zip(places, np.broadcast_to(size, len(places))):
        colour = mix(colour, tone, step(radius + TEXEL / 2, radius - TEXEL / 2, np.hypot(u - a, v - b)))
    return colour


def blotch(u, v, at, size):
    """1 in the middle of a soft spot, 0 outside."""
    return step(1.0, 0.3, np.hypot((u - at[0]) / size[0], (v - at[1]) / size[1]))


def edges(bar, v):
    order = bar[::-1]
    return np.interp(v, order[:, 0], order[:, 1]), np.interp(v, order[:, 0], order[:, 2])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    u, v = (d + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    colour = ramp(t, GIRTH, SILVER)
    # the silver is alive: a breath of rose and gold, and the fine net of the scales
    colour = mix(colour, (255, 214, 196), 0.28 * blotch(u, v, (30, 4), (9, 6)))
    colour = mix(colour, (244, 226, 160), 0.34 * blotch(u, v, (25, 10), (9, 5)))
    colour = mix(colour, (232, 212, 192), 0.45 * step(22, 24, u) * step(0.02, 0.12, t) * step(0.80, 0.55, t))
    row, column = v / 1.35, u / 1.35
    net = (np.abs((row + column) % 1 - 0.5) > 0.38) | (np.abs((row - column) % 1 - 0.5) > 0.38)
    colour *= (1 - 0.045 * net * (u > 22))[..., None]
    colour *= (1 + 0.05 * (noise(u * 0.5, t * 8, 1) - 0.5))[..., None]
    # behind the last bar it turns rosy brown, and a dark band runs along the upper edge into the tail
    colour = mix(colour, (226, 184, 160), step(42, 50, u) * np.interp(t, [0, 0.3, 0.75, 1], [0.9, 0.85, 0.6, 0.35]))
    band = np.interp(u, [42, 50, 62], [5.2, 2.9, 2.0])
    colour = mix(colour, BROWN, 0.88 * step(-0.5, 0.7, v - band) * step(41, 46, u) * step(0.02, 0.10, t))
    colour = mix(colour, (240, 200, 150), 0.60 * step(0.07, 0.03, t) * step(42, 45, u) * step(59, 54, u))
    colour = mix(colour, BROWN, 0.85 * step(-1.9, -3.0, v) * step(55.5, 59.5, u))
    colour = paint_head(colour, u, v, t, k, ring)
    # bars, each with a shining line along both edges
    for index, bar in enumerate(BARS):
        front, hind = edges(bar, v)
        within = np.minimum(u - front, hind - u)
        glint = step(-0.85, -0.55, within) * step(0.15, 0.0, within) * np.interp(t, [0, 0.06, 0.8, 1.0], [0.6, 1, 0.9, 0.3])
        colour = mix(colour, GLINT if index else (206, 226, 226), 0.95 * glint)
        ink = mix(np.broadcast_to(BLACK, colour.shape).astype(float), BLUISH, 0.55 * blotch(u, v, (front + 3, 3), (6, 11)))
        colour = mix(colour, ink, step(-TEXEL / 2, TEXEL / 2, within))
    # the hind edge of the gill cover shows as a faint sheen in the black
    colour = mix(colour, (74, 78, 102), 0.40 * (ring > GILL_RING - 0.16) * (ring <= GILL_RING) * (k > 1.7) * (k < 4.3))
    colour = mix(colour, (0, 0, 0), 0.40 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 5))
    # pearls would vanish in pure silver, so each lies in a soft bluish shade
    for a, b in SPOTS:
        colour = mix(colour, (166, 166, 190), 0.50 * step(1.5, 0.6, np.hypot(u - a, v - b)))
    colour = dots(colour, PEARL, u, v, SPOTS, [0.60 if a < 40 else 0.50 for a, _ in SPOTS])
    # form, painted softly and the same on both sides, because the game lights each facet flat
    return colour * np.interp(t, [0.0, 0.05, 0.18, 0.32, 0.50, 0.72, 0.88, 1.0], [0.90, 0.95, 1.00, 1.02, 1.02, 0.99, 0.95, 0.93])[..., None]


def paint_head(colour, u, v, t, k, ring):
    head = u < 17
    sides = step(0.94, 0.86, t)
    # olive gold on the nape, silver on the gill cover
    colour = mix(colour, (212, 204, 128), 0.55 * head * blotch(u, v, (13.6, 7.6), (4, 5)))
    # crease of the front gill cover
    crease = [(13.6, 3.0), (14.2, -1.0), (14.0, -5.4), (12.6, -8.2)]
    colour = line(colour, (168, 164, 158), u, v, crease, 0.25, 0.55 * sides)
    # snout: dusky above, silver at the side
    colour = mix(colour, (40, 38, 48), 0.92 * step(9.5, 5.5, u) * step(0.36, 0.16, t) * (u < 10))
    colour = mix(colour, (128, 124, 126), 0.75 * step(7.0, 3.0, u) * step(0.10, 0.36, t))
    colour = line(colour, (214, 224, 176), u, v, [(1.2, 1.1), (3.4, 3.4), (5.6, 5.3), (7.0, 6.2)], 0.26, 0.85)
    around = np.hypot(u - EYE["u"], v - EYE["v"]) * UNIT / EYE["radius"]
    colour = colour * (1 - 0.22 * head * step(1.30, 1.06, around))[..., None]
    # the mouth: a dark cleft below a pale lip, and the bone of the upper jaw
    cleft = (mouth(u * UNIT) - AXIS) / UNIT
    front = u < MOUTH[1] / UNIT + 0.3
    colour = mix(colour, (208, 222, 232), 0.85 * (front & (v < cleft + 1.35)))
    colour = mix(colour, (88, 84, 96), 0.60 * (front & (v >= cleft + 1.35) & (v < cleft + 1.75)))
    colour = mix(colour, (40, 34, 42), 0.85 * (front & (v < cleft + 0.40)))
    colour = line(colour, (120, 116, 124), u, v, [(5.2, -4.4), (6.6, -6.2), (7.2, -7.4)], 0.22, 0.75)
    return mix(colour, (36, 32, 40), 0.75 * (np.hypot(u - 3.3, v - 1.2) < 0.40))      # nostril


def paint_jaw(attrs):
    k, ring = attrs[..., 3], attrs[..., 4]
    u = (attrs[..., 2] + LENGTH / 2) / UNIT
    colour = ramp(k, [0.0, 0.35, 0.7, 1.0, 2.0, 3.0], [(220, 230, 238), (196, 210, 222), (74, 72, 86), (76, 74, 86), (92, 90, 100), (104, 102, 110)])
    colour = mix(colour, (44, 42, 54), 0.6 * step(3.0, 0.4, u) * (k > 0.6))
    return mix(colour, (58, 52, 62), 0.55 * (k < 0.10) * (ring > 0.25))


def paint_eye(attrs):
    """The bar runs straight through the eye, as wide as the pupil; before and behind it the iris is pale gold."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(228, 226, 214), (222, 216, 180), (224, 208, 120)])
    colour = mix(colour, (138, 134, 126), 0.55 * step(0.60, 0.50, radius))
    colour = np.where((radius > 0.86)[..., None], ramp(b, [-1.0, 0.0, 1.0], [(196, 206, 212), (184, 190, 186), (236, 214, 112)]), colour)
    colour = np.where((radius > 1.0)[..., None], (112, 108, 112), colour)
    bar = np.abs(a - 0.03 * b) < 0.50
    colour = np.where(bar[..., None], np.where((radius > 0.86)[..., None], (40, 40, 54), (30, 28, 38)), colour)
    colour = np.where(((np.abs(radius - 0.53) < 0.045) & bar & (np.abs(b) > 0.2))[..., None], (96, 98, 84), colour)     # thin ring round the pupil
    colour = np.where((radius < 0.485)[..., None], (8, 8, 16), colour)
    return np.where((np.hypot(a + 0.16, b - 0.20) < 0.11)[..., None], (120, 136, 168), colour)


def depth_from(u, v, curve):
    """Distance from an edge of a fin, and how far along that edge, both in percent."""
    distance, where = paintkit.polyline_distance(u, v, curve)
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.asarray(curve, float), axis=0).T))])
    return distance, np.interp(where, np.linspace(0, 1, len(curve)), lengths)


def beads(along, distance, pitch, at, long, wide, phase=0.0):
    """A row of spots that follows an edge at the distance `at`."""
    from_middle = np.abs((along / pitch + phase) % 1 - 0.5) * pitch
    return step(1.0 + 0.5 * TEXEL / wide, 1.0 - 0.5 * TEXEL / wide, np.hypot(from_middle / long, (distance - at) / wide))


def comb(alpha, across, pitch, from_edge, reach):
    """Lets a clear membrane end in its rays: between them it is open near the edge."""
    ray = np.abs((across / pitch) % 1 - 0.5) < 0.27
    reach = reach * (0.7 + 0.7 * paintkit.cell_random(np.floor(across / pitch), 3, 11))
    return alpha & (ray | (from_edge > reach)), ray


def paint_dorsal_1(sheet, u, v):
    front, along = depth_from(u, v, D1_FRONT)
    colour = np.broadcast_to(BLACK, (*u.shape, 3)).astype(float)
    dark = np.interp(v, [9, 13, 18, 24, 30, 34], [5.2, 4.8, 3.9, 2.7, 2.0, 1.3])
    hind = ramp(v, [12, 20, 28, 34], [(232, 226, 196), (240, 204, 120), (236, 176, 84), (246, 238, 220)])
    rays = np.abs(((front - dark) / 1.15) % 1 - 0.5) < 0.2
    colour = mix(colour, hind * (1 - 0.14 * rays)[..., None], step(-TEXEL / 2, TEXEL / 2, front - dark))
    colour = mix(colour, (240, 246, 250), step(0.45 + TEXEL / 2, 0.45, np.abs(front - dark - 0.35)))
    colour = mix(colour, BLACK, 0.9 * step(34.4, 35.0, v))
    return colour, sheet.inside(u, v)


def paint_dorsal_2(sheet, u, v):
    front, along = depth_from(u, v, D2_FRONT)
    hind, _ = depth_from(u, v, D2_HIND[5:])
    black = np.interp(along, [0, 5, 20, 30, 40], [7.4, 6.4, 5.4, 5.0, 6.0])
    alpha, ray = comb(sheet.inside(u, v), front, 1.35, hind, np.where(front > black + 0.6, 3.4, 0.0))
    colour = mix(np.broadcast_to(AMBER, (*u.shape, 3)).astype(float), SAIL_RAY, 0.55 * ray)
    colour = mix(colour, (112, 74, 46), 0.55 * step(4.5, 0.0, front - black))
    colour = np.where(((front > black + 0.6))[..., None], mix(colour, (252, 240, 214), 0.85 * beads(along, front, 2.1, black + 2.3, 0.5, 0.42, 0.5)), colour)
    colour = mix(colour, BLACK, step(TEXEL / 2, -TEXEL / 2, front - black))
    colour = mix(colour, PEARL, beads(along, front, 2.4, black, 0.62, 0.55) * (along > 9) * (along < 38))
    # leading edge: a white line low down, further up rusty with white bars
    colour = mix(colour, (150, 66, 44), 0.85 * step(1.35, 1.0, front) * step(6, 10, along) * step(43, 37, along))
    colour = mix(colour, (250, 248, 244), step(0.95, 0.65, front) * step(11, 8, along))
    colour = mix(colour, (255, 250, 244), beads(along, front, 2.9, 0.3, 0.85, 1.15) * (along > 10) * (along < 42))
    return colour, alpha


def paint_anal(sheet, u, v):
    front, along = depth_from(u, v, ANAL_FRONT)
    hind, _ = depth_from(u, v, ANAL_HIND[3:])
    black = np.interp(along, [0, 6, 14, 24, 34], [7.0, 6.2, 5.2, 7.5, 9.0])
    alpha, ray = comb(sheet.inside(u, v), front, 1.35, hind, np.where(front > black + 0.6, 2.8, 0.0))
    colour = mix(np.broadcast_to(AMBER, (*u.shape, 3)).astype(float), SAIL_RAY, 0.55 * ray)
    colour = mix(colour, (104, 70, 46), 0.6 * step(4.0, 0.0, front - black))
    colour = mix(colour, BLACK, step(TEXEL / 2, -TEXEL / 2, front - black))
    colour = mix(colour, GLINT, step(0.62, 0.35, front) * step(14, 11, along))
    for at, first, phase, size in ((4.5, 8, 0.0, 0.62), (6.6, 6, 0.5, 0.62), (2.5, 17, 0.5, 0.46)):
        colour = mix(colour, (206, 240, 255), beads(along, front, 2.6, at, size, size, phase) * (along > first) * (along < 33))
    return colour, alpha


def paint_pelvic(sheet, u, v):
    """Black paddles, sown with bluish white pearls that grow towards the tip; the front edge stays dark."""
    colour = np.broadcast_to(BLACK, (*u.shape, 3)).astype(float)
    base, way = np.array([25.0, -9.6]), unit([25.0, -29.0])
    over = np.array([-way[1], way[0]])      # towards the hind edge
    places, sizes = [], []
    for i in range(1, 17):
        for j in range(-5, 7):
            p, q = i * 2.35, (j + 0.5 * (i % 2)) * 2.55
            jitter = 1.1 * (paintkit.cell_random(np.array([i, i + 50]), np.array([j, j]), 7) - 0.5)
            at = base + way * (p + jitter[0]) + over * (q + jitter[1])
            rim = depth_from(at[:1], at[1:], PELVIC + PELVIC[:1])[0][0]
            before = depth_from(at[:1], at[1:], PELVIC[:8])[0][0]
            if sheet.inside(at[:1], at[1:])[0] and rim > 0.95 and before > 1.5 and at[1] < -11:
                places.append(at)
                sizes.append(np.interp(p, [0, 12, 34], [0.55, 0.66, 0.88]) * np.interp(before, [1.5, 4.5], [0.66, 1.0]))
    before, along = depth_from(u, v, PELVIC[:8])
    colour = mix(colour, (70, 112, 136), 0.16 * step(2, 8, before))
    colour = dots(colour, (196, 238, 255), u, v, places, sizes)
    colour = mix(colour, GLINT, 0.85 * step(0.60, 0.35, before) * step(5, 9, along) * step(30, 25, along))
    return colour, sheet.inside(u, v)


def paint_caudal(sheet, u, v):
    """Each lobe is a dark band with white bars on both edges; the web in the fork is clear and ends in its rays."""
    colour = np.broadcast_to(AMBER, (*u.shape, 3)).astype(float)
    centre = np.interp(u, [58, 72.5], [0.0, -0.2])
    fan = (v - centre) / np.maximum(1, (u - 40) / 20)
    alpha, ray = comb(sheet.inside(u, v), fan, 0.95, 76 - u, 10.0)
    colour = mix(colour, SAIL_RAY, 0.55 * ray)
    colour = mix(colour, (222, 176, 148), 0.8 * step(66, 60, u))
    lobes = np.zeros(u.shape, bool)
    for edge, wide in ((TAIL_UPPER, [2.2, 2.7, 3.3, 3.3, 9]), (TAIL_LOWER[::-1], [1.4, 2.4, 3.2, 3.4, 9])):
        outer, along = depth_from(u, v, edge)
        band = np.interp(along, [0, 8, 18, 30, 33], wide)
        lobe = outer < band
        lobes |= lobe
        tone = ramp(along, [0, 8, 18, 40], [BROWN, (74, 46, 40), (32, 26, 32), BLACK])
        colour = np.where(lobe[..., None], tone, colour)
        grown = np.interp(along, [4, 30], [0.62, 1.0])
        white = beads(along, outer, 3.1, 0.2, 0.80 * grown, 1.10 * grown) * (along > 5) * (along < 40.5)
        inner = np.interp(along, [0, 8, 18, 27, 34, 42], [2.2, 2.7, 3.2, 3.6, 2.9, 1.6])
        white = np.maximum(white, beads(along, outer, 3.1, inner, 0.60 * grown, 0.70 * grown, 0.5) * (along > 4) * (along < 37))
        colour = mix(colour, (252, 250, 248), white)
    return colour, sheet.inside(u, v) & (alpha | lobes)


def paint_pectoral(sheet, u, v):
    """Clear in life: only its rays are drawn."""
    angle = np.degrees(np.arctan2(v, u + 1.9))
    colour = np.broadcast_to((236, 234, 224), (*u.shape, 3)).astype(float)
    ray = np.abs(((angle + 38) / 6.4) % 1 - 0.5) < np.interp(np.hypot(u, v), [2.5, 4, 9, 16], [0.51, 0.34, 0.24, 0.17])
    colour = mix(colour, (190, 188, 186), 0.5 * step(2.5, 0.5, np.hypot(u, v)))
    return colour, sheet.inside(u, v) & ray


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (150, 104, 104)), ("gills", (30, 26, 34))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    # what the square eye of the far version shows beside the round one
    x, y = LAYOUT["eye"]
    box = np.zeros_like(alpha)
    box[y:y + EYE_SIZE, x:x + EYE_SIZE] = True
    across = np.abs(np.arange(WIDTH) - x - EYE_SIZE / 2)[None, :] < 0.5 * EYE["radius"] * EYE_DENSITY
    colour[box & ~alpha] = np.where(across[..., None], (24, 22, 30), (226, 222, 206)).repeat(HEIGHT, 0)[box & ~alpha]
    alpha |= box
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(parts[name], attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, front, hind):
        """Lays the fins of the midline back by these angles."""
        clip.hold("dorsal_fin_1", "rotation", (-front, 0, 0)).hold("dorsal_fin_2", "rotation", (-hind, 0, 0)).hold("anal_fin", "rotation", (hind, 0, 0))

    # It hangs almost still among the spines of an urchin, all fins spread: the clear pectorals do the
    # work, the long fins trail a little behind every sway.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.4, 50), ("tail", 2.6, 105), ("caudal_fin", 5.0, 165)], cycles=1)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 19 * sine(phase, 6, l)), s * 11 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l + 40), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1, 200), 2.0 * sine(phase, 1, 90), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-1.5 + 1.5 * sine(phase, 1, 240), 3.0 * sine(phase, 1, 130), 0))
    idle.rotate("anal_fin", lambda phase: (1.5 - 1.5 * sine(phase, 1, 280), 3.0 * sine(phase, 1, 150), 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # An unhurried cruise, two beats a second, with the fins half laid back.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 3.8, 50), ("tail", 8.5, 105), ("caudal_fin", 13.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 10 * sine(phase, 2, l)), s * 6 * sine(phase, 2, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (14 + 1.5 * sine(phase, 2, 90), 0, s * (-4 + 2 * sine(phase, 2, 60))))
    fold(swim, 10, 8)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid down.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.0, 50), ("tail", 13.5, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pelvic_{side}", "rotation", (34, sign * 17, sign * -10))
    fold(dart, 36, 25)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.074 - AXIS + 0.06 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (18 + 5 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (16, sign * -10, sign * 18))      # limp, both close to the middle
    fold(flop, 18, 10)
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


def check_layout(model, parts):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"
    # the faces of a fin must hold its whole outline
    missed = []
    for name, sheet in parts.items():
        mask = paintkit.grow(paintkit.bake(model.faces(), name, WIDTH, HEIGHT)[0], 1)
        for a, b in zip(sheet.outline, np.roll(sheet.outline, -1, axis=0)):
            for u, v in (a, (a + b) / 2):
                x, y = (sheet.start + (u / TEXEL, -v / TEXEL)).astype(int)
                if not mask[y, x]:
                    missed.append((name, float(u), float(v)))
    assert not missed, f"faces cut off the outlines of their fins at {missed}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    every = np.concatenate([face.points for face in fish.faces()])
    print("space", every.min(axis=0).round(3), every.max(axis=0).round(3))
    check_layout(fish, fin_parts)
