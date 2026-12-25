"""Saithe or coalfish (Pollachius virens): model, texture and animations.

    python tools/species/saithe.py            writes the three asset files
    python tools/species/saithe.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the lips to the
tips of the tail. Places on the fish are given in per cent of that length: `d` behind the tip of the lower
jaw, `h` above the line from that tip to the middle of the tail, which runs at y = AXIS. They are the mean
of two photographs taken exactly from the side: head 24 %, greatest depth 23 %, tail stalk 5.5 %, eye 4 %.
The trunk is nearly round, so the width is 13.6 %.

What tells it from the pollack beside it: jaws of equal length and a shorter mouth, a dark bluish green back
over plain silver, a pale and nearly straight lateral line, dusky fins without gold and a forked tail.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "saithe"
WIDTH, HEIGHT = 512, 256
DENSITY = 47        # texels per unit: a texel is about 1.3 mm of fish
EYE_DENSITY = 72
LENGTH = 11.2
P = LENGTH / 100    # units per per cent of the length
AXIS = 1.435        # brings the belly to y = 0.2


def z(d):
    return (d - 50) * P


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (18.0, 8.95, -7.55, 6.00),
    (22.0, 10.15, -8.60, 6.35),
    (26.0, 11.10, -9.45, 6.62),
    (30.0, 11.70, -10.20, 6.78),
    (37.0, 12.05, -10.95, 6.78),
    (46.0, 11.75, -10.80, 6.35),
    (54.0, 10.85, -9.20, 5.55),
    (61.0, 9.65, -7.35, 4.55),
    (68.0, 8.15, -5.65, 3.45),
    (77.0, 5.55, -3.90, 2.20),
    (83.0, 3.40, -2.65, 1.50),
    (86.0, 2.85, -2.55, 1.20),
    (90.0, 3.00, -2.75, 1.05),
])
JOINTS = (46.0, 68.0, 86.0)     # body | rear | tail | caudal fin: each lies in a gap between two dorsal fins
TAIL_MIDDLE = 0.10
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Close to a circle.
BODY_SHAPE = [(0.36, 0.030), (0.67, 0.120), (0.895, 0.275), (1.00, 0.47), (0.950, 0.67), (0.74, 0.850), (0.40, 0.965)]
TAIL_SHAPE = [(0.38, 0.040), (0.70, 0.150), (0.91, 0.300), (1.00, 0.485), (0.955, 0.67), (0.75, 0.848), (0.41, 0.963)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Rings 0 to 2 are the upper jaw,
# which ends level with the lower one. Between the points 3 and 4 of the rings 3 and 4 lies the flat
# that carries the eye.
HEAD = [
    # tip of the snout
    [(0.15, 0.00, 1.45), (0.20, 0.62, 1.42), (0.42, 1.12, 1.28), (0.78, 1.46, 1.02), (1.00, 1.60, 0.72), (1.00, 1.56, 0.34),
     (0.80, 1.05, 0.34), (0.50, 0.50, 0.34), (0.30, 0.00, 0.34)],
    [(2.60, 0.00, 2.95), (2.60, 0.88, 2.90), (2.65, 1.64, 2.66), (2.75, 2.12, 2.05), (2.80, 2.40, 1.00), (2.80, 2.44, -0.30),
     (2.80, 1.65, -0.20), (2.80, 0.82, -0.14), (2.80, 0.00, -0.14)],
    [(5.00, 0.00, 4.20), (5.00, 1.08, 4.14), (5.00, 2.00, 3.84), (5.00, 2.60, 3.10), (5.00, 3.14, 1.20), (5.00, 3.24, -1.15),
     (5.00, 2.20, -0.90), (5.00, 1.05, -0.75), (5.00, 0.00, -0.75)],
    # front edge of the eye and corner of the mouth: the last points are the lower jaw
    [(7.20, 0.00, 5.20), (7.20, 1.28, 5.14), (7.20, 2.42, 4.84), (7.20, 3.10, 4.36), (7.20, 3.90, 0.10), (7.20, 4.04, -2.00),
     (7.20, 3.68, -3.10), (7.20, 2.38, -3.92), (7.20, 0.00, -4.20)],
    # rear edge of the eye
    [(12.00, 0.00, 7.05), (12.00, 1.62, 6.97), (12.00, 3.05, 6.55), (12.00, 3.96, 5.56), (12.00, 5.00, 0.00), (12.00, 5.10, -2.55),
     (12.00, 4.34, -4.35), (12.00, 2.65, -5.50), (12.00, 0.00, -5.85)],
    # edge of the preopercle, sweeping forward to the throat
    [(16.00, 0.00, 8.38), (16.05, 1.85, 8.27), (16.40, 3.58, 7.65), (17.00, 4.86, 5.95), (17.30, 5.82, 0.70), (16.90, 5.82, -2.80),
     (15.80, 4.84, -5.20), (14.60, 2.84, -6.32), (14.00, 0.00, -6.58)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(17.10, 0.00, 8.72), (17.15, 1.88, 8.60), (17.50, 3.62, 7.95), (18.10, 4.92, 6.12), (18.40, 5.80, 0.70), (18.00, 5.78, -2.90),
     (16.80, 4.80, -5.45), (15.50, 2.80, -6.60), (14.90, 0.00, -6.86)],
    [(21.00, 0.00, 9.90), (21.10, 2.06, 9.74), (21.50, 4.02, 8.92), (22.60, 5.66, 6.70), (24.00, 6.64, 1.10), (23.30, 6.58, -2.85),
     (21.20, 5.40, -6.20), (19.20, 3.05, -7.70), (18.20, 0.00, -7.85)],
]
STEP = (0.0, 0.007, 0.028, 0.054, 0.070, 0.070, 0.052, 0.018, 0.0)  # how far, in units, the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [1.0, 2.8, 5.0, 7.2, 8.2], [0.34, -0.30, -1.15, -2.00, -2.30])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d) * P, AXIS + (top(d) - fy * (top(d) - bot(d))) * P, z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x * P, AXIS + h * P, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.007)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + TAIL_MIDDLE * P + (end[:, 1] - AXIS - TAIL_MIDDLE * P) * 0.90
    end[:, 2] += np.array([0.8, 1.7, 3.0, 4.2, 4.8, 4.2, 3.0, 1.7, 0.8]) * P
    return [
        *head,
        shoulder,
        section([29.0, 29.0, 29.2, 29.8, 30.5, 30.0, 28.6, 27.2, 26.5], BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(54.0, BODY_SHAPE),
        section(61.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(77.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 7, 11, 14, 16
EYE = dict(d=9.55, h=2.50, radius=2.00)     # in per cent, as everything else
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_RADIUS = EYE["radius"] * P
EYE_SIZE = int(np.ceil(EYE_RADIUS * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 143), "anal": (2, 158), "dorsal_1": (141, 158), "dorsal_2": (217, 158), "dorsal_3": (323, 158), "anal_2": (225, 210),
          "pectoral": (141, 211), "pelvic": (2, 222), "palate": (42, 222), "floor": (86, 222), "jaw": (316, 202), "eye": (392, 202), "gills": (504, 2)}
PATCH = 6  # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class Sheet(Fin):
    """A fin whose sheet follows its outline closely. The front rays of a triangular fin lie almost along
    its edge; an edge pushed out along them, as `Fin` does it, would run into long empty spikes."""

    def __init__(self, rays, columns, pad=0.025, embed=0.05):
        super().__init__(rays, columns, pad, embed)
        tip = self.rays[:, 1]
        way = np.gradient(tip, axis=0)
        normal = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True)
        middle = len(tip) // 2
        if np.dot(normal[middle], tip[middle] - self.rays[middle, 0]) < 0:
            normal = -normal
        outer = tip + pad * normal
        outer[0] -= pad * self._unit(tip[1] - tip[0])
        outer[-1] += pad * self._unit(tip[-1] - tip[-2])
        for _ in range(20):
            for a, b in zip(self.columns, self.columns[1:]):
                away = np.array([-(outer[b] - outer[a])[1], (outer[b] - outer[a])[0]])
                away *= np.sign(np.dot(away, normal[a] + normal[b])) / np.linalg.norm(away)
                over = max(0.0, max(np.dot(tip[i] - outer[a], away) for i in range(a, b + 1)) + 0.8 * pad)
                outer[a] += over * normal[a]
                outer[b] += over * normal[b]
        self.outer = outer
        every = np.concatenate([self.inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def midline_fin(first, last, edge, contour, columns, count):
    """A fin on the back or belly, from the last ray to the first: where the short front rays overlap
    the next ones, the longer ray counts."""
    rays = [((b * P, float(edge(b)) * P), tuple(t * P)) for b, t in zip(np.linspace(first, last, count), along_contour(contour, count))]
    return Sheet(rays[::-1], columns, embed=0.10)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h), in units."""
    # Tail fin: forked, with pointed lobes and slightly hollow edges.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.20, 0.45, 0.70, 0.86, 0.95, 1.0], [95.1, 95.5, 96.7, 98.3, 99.5, 100.0, 99.3])
    height = np.interp(share, [0, 0.20, 0.45, 0.70, 0.86, 0.95, 1.0], [0.0, 1.55, 4.05, 6.95, 9.00, 9.95, 10.05])
    caudal = [((87.0 * P, (TAIL_MIDDLE + 2.65 * s) * P), (r * P, (TAIL_MIDDLE + np.sign(s) * h) * P)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The upper rays of the pectoral are the longest, which gives it an obliquely cut, pointed end.
    pectoral_tips = P * along_contour([(7.6, 2.10), (10.2, 2.25), (12.0, 1.95), (12.5, 1.35), (11.9, 0.35), (10.4, -0.95), (8.4, -1.95), (6.0, -2.35), (4.2, -2.05)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.15, -1.15, 13) * P, pectoral_tips)]
    pelvic_tips = P * along_contour([(3.6, 0.75), (5.9, 0.60), (5.0, -0.15), (3.7, -0.75), (2.3, -1.00)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.5, -0.5, 7) * P, pelvic_tips)]
    return {
        "dorsal_1": midline_fin(32.2, 43.8, top, [(33.6, 13.2), (36.2, 15.6), (38.6, 17.7), (40.6, 19.1), (42.0, 19.5), (42.8, 18.6), (43.3, 16.6), (44.0, 14.4), (44.8, 12.4)], [0, 4, 6, 12], 13),
        "dorsal_2": midline_fin(47.6, 64.6, top, [(49.2, 12.6), (51.6, 14.6), (53.9, 16.2), (55.6, 16.9), (57.0, 16.3), (59.2, 14.1), (62.2, 11.5), (65.8, 9.2)], [0, 9, 11, 18], 19),
        "dorsal_3": midline_fin(70.0, 82.0, top, [(71.2, 8.4), (73.0, 9.8), (74.8, 10.5), (76.3, 10.0), (78.6, 7.7), (81.0, 5.3), (83.2, 3.9)], [0, 8, 11, 15], 16),
        "anal": midline_fin(43.4, 66.8, bot, [(45.0, -12.4), (47.4, -14.3), (49.8, -15.9), (51.6, -16.5), (53.4, -16.0), (56.4, -13.5), (60.0, -10.8), (64.0, -8.2), (68.0, -6.3)], [0, 10, 16, 20, 24, 28], 29),
        "anal_2": midline_fin(69.6, 83.4, bot, [(71.0, -6.4), (73.2, -7.8), (75.0, -8.5), (76.5, -8.2), (79.0, -6.1), (82.0, -4.0), (84.6, -3.0)], [0, 8, 11, 15], 16),
        "caudal": Sheet(caudal, [0, 1, 6, 10, 14, 19, 20], embed=0.17),
        "pectoral": Sheet(pectoral, [0, 2, 5, 9, 12], embed=0.11),
        "pelvic": Sheet(pelvic, [0, 2, 3, 6], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.08 * P, AXIS + 0.35 * P, z(25.2)])
PECTORAL_ALONG = unit([0.46, -0.10, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.05 * P, AXIS - 8.55 * P, z(23.6)])
PELVIC_ALONG = unit([0.30, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.0, 0.88, 0.42, -0.40), (0.75, 1.68, 0.46, -1.20), (2.8, 2.38, -0.12, -2.48), (5.0, 3.24, -1.00, -3.45), (7.6, 4.10, -2.08, -4.42)]


def halves(polygon, at):
    """A polygon of (p, q) points, cut along p = at: the part before it and the part behind it, as triangles and quads."""
    parts = []
    for sign in (1, -1):
        kept = []
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            if sign * (a[0] - at) <= 0:
                kept.append(a)
            if (a[0] - at) * (b[0] - at) < 0:
                kept.append(a + (b - a) * (at - a[0]) / (b[0] - a[0]))
        parts.append([kept] if len(kept) in (3, 4) else [kept[:4], [kept[0], *kept[3:]]] if len(kept) > 4 else [])
    return parts


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2) * P, z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(27.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 2.0 * P, z(7.7)))
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(32.2) * P, z(32.2)))
    # these two are set as low as the hind end of their base, so that the fin sinks into the back when it is folded
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(63.5) * P, z(47.6)))
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(81.0) * P, z(70.0)))
    model.bone("anal_fin", "rear", (0, AXIS + bot(JOINTS[0]) * P, z(JOINTS[0])))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(69.6) * P, z(69.6)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills(count=4):
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def inside_mouth(mesh, name, points, side, outward):
        """Palate and floor of the mouth, painted as seen from below or above; both halves show the same texels."""
        x, y = LAYOUT[name]
        mesh.add(points, [(x + 1 + (p[2] - z(0)) * DENSITY, y + 1 + abs(p[0]) * DENSITY) for p in points], outward=outward, island=name,
                 attrs=[(abs(p[0]), p[1] - AXIS, p[2] - z(0)) for p in points], mirrored=side < 0)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:     # palate and back of the mouth
            inside_mouth(mesh, "palate", points, side, (0, -1, -0.3))
        elif i == GILL_RING:                # the edge of the gill cover
            mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5), (2, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        sweep = 0.75 if d < 0.5 else 0.35 if d < 1.0 else 0.0
        w, depth, lip, chin = w * P, (lip - chin) * P, AXIS + lip * P, AXIS + chin * P
        return [(0, lip - 0.012, z(d)), (w, lip, z(d + sweep)), (0.97 * w, chin + 0.52 * depth, z(d + sweep)), (0.68 * w, chin + 0.14 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            inside_mouth(jaw, "floor", points, side, (0, 1, 0))
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS + P * float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][1] * (0, 1) + (chin.flat[0][0][0] + 4, max(0, chin.rings[0][1][1] - chin.rings[0][j][1]) * DENSITY + 0.5) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, AXIS + EYE["h"] * P, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE_RADIUS * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE_RADIUS * 0.68, a, 0.040) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("dorsal_3", "dorsal_fin_3"), ("anal_2", "anal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The long anal fin starts in front of the joint. It is cut there along the axis about which the joint
    # turns, so its two parts stay together however far the fish bends.
    fin = parts["anal"]
    for quad in fin.quads():
        for mesh, pieces in zip((body, model.mesh("anal_fin")), halves(np.asarray(quad), JOINTS[0] * P)):
            for piece in pieces:
                mesh.add([(0, AXIS + q, z(0) + p) for p, q in piece], [fin.pixel(pq, DENSITY, LAYOUT["anal"]) for pq in piece], outward=(-1, 0, 0),
                         island="anal", attrs=[tuple(pq) for pq in piece])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE_RADIUS * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "anal"), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line sinks from the shoulder to the middle of the tail without a kink.
LATERAL_LINE = [(24.0, 5.70), (28.0, 6.15), (33.0, 6.25), (38.0, 5.95), (43.0, 5.40), (48.0, 4.65), (54.0, 3.65), (60.0, 2.75), (66.0, 1.95), (73.0, 1.20), (80.0, 0.60), (86.0, 0.25), (91.0, 0.10)]
# From the belly (-1) over the lateral line (0) to the middle of the back (1).
SIDE = ([-1.00, -0.66, -0.40, -0.20, -0.07, 0.07, 0.20, 0.34, 0.48, 0.72, 1.00],
        [(252, 254, 254), (246, 250, 251), (233, 239, 240), (212, 220, 219), (186, 196, 191), (146, 160, 152), (112, 128, 118), (58, 79, 73), (33, 55, 54), (27, 48, 49), (24, 42, 44)])
WHITE, INK = (252, 254, 254), (18, 25, 28)


def place(attrs):
    """`d` and `h` in per cent from the place of a texel in units."""
    return attrs[..., 2] / P + 50, (attrs[..., 1] - AXIS) / P


def line_height(d):
    return np.interp(d, *np.array(LATERAL_LINE).T)


def paint_skin(mask, attrs):
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))
    d, h = place(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    middle = line_height(d)
    height = np.where(h > middle, (h - middle) / np.maximum(top(d) - middle, 0.5), (h - middle) / np.maximum(middle - bot(d), 0.5))
    height = height + 0.060 * (noise(d * 0.42, h * 0.40, 1) - 0.5) + 0.030 * (noise(d * 1.3, h * 1.0, 2) - 0.5)
    colour = ramp(height, *SIDE)
    dark = step(0.10, 0.40, height)
    # a green and a blue sheen in long soft patches on the back, a breath of rose and brass on the silver
    sheen = noise(d * 0.16, h * 0.55, 3)
    colour = mix(colour, (34, 68, 59), 0.40 * dark * step(0.50, 0.80, sheen))
    colour = mix(colour, (28, 52, 62), 0.36 * dark * step(0.45, 0.20, sheen))
    silver = step(0.02, -0.12, height) * step(-0.80, -0.50, height)
    colour = mix(colour, (236, 220, 214), 0.34 * silver * step(0.45, 0.80, noise(d * 0.13 + 4, h * 0.32, 4)))
    colour = mix(colour, (226, 222, 190), 0.30 * silver * step(0.45, 0.80, noise(d * 0.15 + 9, h * 0.36, 5)))
    # fine scales: every other texel a little lighter, staggered
    colour *= (1 + np.where(height > 0.1, 0.050, 0.020) * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1) * step(-0.75, -0.45, height))[..., None]
    colour *= (1 + 0.10 * dark * (noise(d * 0.6, t * 14, 6) - 0.5))[..., None]

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.88, 0.95, 0.97, 1.03, 0.98, 1.07, 1.03, 1.06, 1.05, 1.08, 1.05, 1.0, 1.0])[..., None]

    # The lateral line: pale, on a darker seam that lifts it off the silver.
    away = paintkit.polyline_distance(d, h, LATERAL_LINE)[0]
    ends = step(92.0, 89.0, d)
    colour = mix(colour, (92, 110, 106), 0.42 * step(0.62, 0.26, away) * ends)
    colour = mix(colour, (244, 248, 244), 0.94 * step(0.26, 0.13, away) * ends)

    # Where fins stand on the body.
    for first, last in ((32.0, 44.0), (47.4, 64.8), (69.8, 82.2)):
        colour *= (1 - 0.13 * (t < 0.03) * (d > first) * (d < last))[..., None]
    for first, last in ((43.4, 66.8), (69.6, 83.4)):
        colour = mix(colour, (190, 200, 200), 0.40 * step(0.05, 0.01, 1 - t) * step(first, first + 3, d) * step(last, last - 3, d))
    # the black spot at the root of the pectoral fin
    colour = mix(colour, INK, 0.90 * step(1.0, 0.68, np.hypot((d - 25.7) / 1.25, (h - 0.15) / 1.60)))
    # The scales end on the tail in a dusky, rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.92 * step(85.5, 90.0, d + 1.2 * (noise(d * 1.0, h * 1.0, 8) - 0.5) + 0.25 * np.abs(h)) * step(0.10, 0.45, away))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (236, 240, 238), 0.40 * step(0.36, 0.20, behind) * (height < -0.1) * (k < 6.8))
    colour *= (1 - 0.50 * step(0.17, 0.02, behind) * step(1.4, 2.4, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, d, h, k, ring, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(16.8, 4.6), (17.6, 2.9), (17.85, 0.7), (17.45, -2.4), (16.3, -4.7), (15.0, -6.0)]


def paint_head(mask, d, h, k, ring, xs, ys):
    """Blackish crown and snout down to the eye, plain silver cheek with a hint of brass, white throat, dusky lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # Height down to which the dark reaches: just over the mouth on the snout, through the eye, over the gill cover.
    edge = np.interp(d, [0.0, 3.0, 5.5, 7.5, 9.5, 12.0, 15.0, 18.5, 22.0, 24.0], [0.5, 0.55, 1.3, 2.2, 3.0, 3.7, 4.5, 5.2, 5.3, 5.4])
    edge = edge + 0.9 * (noise(bd * 0.55, bh * 0.50, 11) - 0.5)
    head = ramp(h - edge, [-7.0, -4.0, -2.0, -1.0, -0.2, 0.6, 1.5, 3.0],
                [(250, 252, 252), (240, 244, 243), (228, 232, 226), (206, 210, 200), (142, 152, 142), (72, 90, 84), (36, 60, 58), (27, 48, 49)])
    head *= (1 + 0.10 * (noise(bd * 0.8, bh * 1.0, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # brassy and pearly clouds on cheek and gill cover
    side = step(-0.6, -1.4, h - edge) * step(-5.6, -4.0, h) * step(10.0, 12.0, d)
    cloud = 0.7 * noise(d * 0.40 + h * 0.30 + 2, h * 0.45 - d * 0.26, 15) + 0.3 * noise(bd * 1.2, bh * 1.2, 16)
    head = mix(head, (214, 206, 164), 0.42 * side * step(0.50, 0.70, cloud))
    head = mix(head, (250, 252, 250), 0.50 * side * step(0.44, 0.28, cloud))

    # relief: the cheek falls to the preopercle, which has a pale rim and a soft crease behind it
    away, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    points = np.array(PREOPERCLE_EDGE)[::-1]
    cover, low = d > np.interp(h, points[:, 1], points[:, 0]), (h < 4.4) * (k > 2.8) * step(7.8, 7.0, k)
    head = mix(head, WHITE, 0.16 * low * ~cover * step(0.50, 0.20, away))
    head *= (1 - 0.10 * low * cover * step(0.70, 0.12, away))[..., None]
    # rear edge of the gill cover: a dark crease, then the pale membrane
    head = mix(head, (58, 70, 68), 0.55 * step(1.0, 0.4, np.hypot((d - 21.8) / 1.8, (h - 4.4) / 1.7)))
    head *= (1 - 0.34 * step(0.09, 0.03, np.abs(ring - (GILL_RING - 0.24))) * step(2.4, 3.0, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (226, 232, 230), 0.55 * step(GILL_RING - 0.15, GILL_RING - 0.08, ring) * step(2.8, 3.4, k) * step(7.6, 6.8, k))

    # The upper jaw: a black lip, whose hind end is a paler, widening plate over the corner of the mouth.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [1.0, 3.0, 5.8, 7.4, 8.2], [0.55, 0.70, 0.95, 1.10, 0.40])
    lip = (h < lip_top) & (h > cleft - 0.2) & (d < 8.2)
    head = mix(head, ramp(d, [3.5, 5.5, 7.5], [(56, 62, 62), (108, 114, 110), (168, 174, 168)]), 0.88 * lip)
    head *= (1 - 0.38 * (np.abs(h - lip_top - 0.12) < 0.11) * (d < 8.2) * (d > 2.0) * (k > 2.5))[..., None]
    head = mix(head, INK, 0.75 * (h < cleft + 0.16) * (h > cleft - 0.16) * (d < 8.0) * (k > 4))
    head = mix(head, WHITE, 0.60 * step(10.0, 7.8, d) * step(-0.2, -0.5, h - cleft))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (40, 52, 54), 0.72 * step(1.40, 1.16, socket) * (k > 2.4))
    for at_d, at_h in ((6.35, 3.15), (5.75, 2.95)):
        head = mix(head, (8, 12, 14), 0.90 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.13) * (k > 1.8))
    return head


def paint_jaw(attrs):
    """Dusky lip and tip, white below."""
    d, k = attrs[..., 2] / P + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.7, 2.1, 3.0, 4.0], [(70, 78, 78), (112, 120, 118), (184, 191, 188), (228, 233, 231), (246, 249, 248), (252, 254, 254)])
    colour = mix(colour, (64, 74, 74), 0.62 * step(2.8, 0.2, d) * step(3.6, 1.8, k))
    colour = mix(colour, (70, 80, 80), 0.85 * step(2.8, 1.5, d) * step(4.2, 3.2, k))
    colour = mix(colour, WHITE, 0.60 * step(5.0, 7.4, d) * step(1.05, 1.6, k))  # as on the head behind it
    colour *= (1 + 0.07 * (noise(d * 1.2, k * 4, 7) - 0.5))[..., None]
    return mix(colour, INK, 0.60 * (k < 1.10))


def paint_palate(attrs):
    """Pale flesh behind a row of small teeth, growing dark towards the gullet."""
    x, d = attrs[..., 0] / P, attrs[..., 2] / P
    colour = ramp(d, [1.5, 4.0, 5.5, 6.6, 7.3], [(222, 200, 192), (206, 172, 164), (158, 112, 106), (92, 58, 56), (52, 32, 34)])
    rim = np.interp(d, [0.8, 1.0, 2.8, 5.0, 7.2], [1.0, 1.56, 2.44, 3.24, 4.04]) - x
    return mix(colour, (242, 242, 232), 0.50 * (rim < 0.36) * (np.floor(attrs[..., 2] * DENSITY) % 2 == 0) * (d < 5.8))


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim."""
    x, d = attrs[..., 0] / P, attrs[..., 2] / P
    colour = ramp(d, [0.0, 3.0, 5.8, 7.8], [(190, 158, 148), (178, 134, 124), (130, 86, 80), (70, 42, 42)])
    colour = mix(colour, (230, 204, 194), 0.80 * step(1.05, 0.85, np.hypot((d - 4.9) / 2.5, x / 1.3)))
    rim = np.interp(d, [0.0, 0.75, 1.1, 2.8, 5.0, 7.6], [0.0, 0.88, 1.68, 2.40, 3.26, 4.12]) - x
    colour = mix(colour, (242, 242, 232), 0.50 * (rim < 0.62) * (np.floor(attrs[..., 2] * DENSITY) % 2 == 1) * (d < 6.0) * (d > 1.6))
    colour = mix(colour, (84, 92, 92), step(1.7, 1.1, d))
    return mix(colour, (84, 92, 92), 0.85 * (rim < 0.36))  # the lip


def paint_eye(attrs):
    """Silver iris, darker above, a bright ring round the large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE_RADIUS, attrs[..., 1] / EYE_RADIUS
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(228, 232, 226), (190, 198, 192), (112, 126, 124)])
    colour = mix(colour, (78, 92, 92), 0.60 * step(0.74, 0.88, radius))
    colour = np.where((radius < 0.66)[..., None], (244, 242, 214), colour)
    colour = np.where((radius < 0.58)[..., None], (10, 13, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (30, 38, 40), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 250, 250), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.009):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.gap > 0.075)
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


TAIL_ROOT = (74, 86, 84)


def paint_dorsal(m, seed):
    """Dusky grey with an olive breath, darker towards the edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.86, 1.0], [(48, 62, 61), (76, 86, 80), (92, 98, 88), (68, 76, 71), (42, 50, 50)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (42, 51, 50), 0.45)
    return mix(colour, (36, 45, 46), 0.55 * step(0.955, 0.985, m.position)), rounded(m)  # the leading edge


def paint_anal(m, seed):
    """White at the root, then slate grey, darkest along the edge."""
    colour = ramp(m.along, [0.0, 0.10, 0.28, 0.60, 0.86, 1.0], [(236, 240, 240), (204, 211, 210), (134, 143, 141), (102, 111, 109), (76, 85, 85), (52, 61, 62)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    return rays_of(m, colour, (66, 75, 76), 0.40), rounded(m)


def paint_caudal(m):
    """Nearly black, a little lighter in the fork."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.18, 0.42, 0.70, 0.92, 1.0], [TAIL_ROOT, (62, 73, 72), (54, 64, 64), (44, 53, 54), (34, 42, 44)])
    colour = mix(colour, (34, 43, 46), 0.60 * step(0.42, 0.06, middle))
    colour = mix(colour, (90, 98, 92), 0.40 * step(0.5, 1.0, middle) * step(0.95, 0.5, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    return rays_of(m, colour, (28, 36, 39), 0.42, branch=0.45), rounded(m, 0.014)


def paint_pectoral(m):
    """Dusky, black at the root, greyer towards the end."""
    colour = ramp(m.along, [0.0, 0.12, 0.30, 0.60, 0.88, 1.0], [INK, (36, 45, 47), (82, 91, 87), (114, 120, 110), (104, 111, 103), (76, 84, 80)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (48, 57, 57), 0.42, branch=2)
    return mix(colour, (32, 41, 43), 0.60 * step(0.09, 0.04, m.position)), rounded(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 250, 250), (240, 242, 240), (232, 235, 233)])
    return rays_of(m, colour, (194, 202, 202), 0.40), rounded(m)


FIN_PAINTERS = {"dorsal_1": lambda m: paint_dorsal(m, 41), "dorsal_2": lambda m: paint_dorsal(m, 42), "dorsal_3": lambda m: paint_dorsal(m, 43),
                "anal": lambda m: paint_anal(m, 51), "anal_2": lambda m: paint_anal(m, 52), "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("palate", paint_palate), ("floor", paint_floor)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (46, 42, 44), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(attrs[..., 0], attrs[..., 1], parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 110), ("caudal_fin", 3.6, 170)])
    for bone, lag in (("dorsal_fin_1", 0), ("dorsal_fin_2", 60), ("dorsal_fin_3", 120)):
        idle.rotate(bone, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 2, l), 2.6 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("anal_fin", lambda phase: (0, 0.8 * animkit.sine(phase, 2, 60), 0))
    idle.rotate("anal_fin_2", lambda phase: (0, 1.4 * animkit.sine(phase, 2, 120), -2.6 * animkit.sine(phase, 2, 180)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-14 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second with 1.8 beats. The front third stays stiff, the wave grows behind it.
    swim = animkit.Clip(0.5556, 20)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.4, 40), ("tail", 8.4, 100), ("caudal_fin", 11.5, 165)])
    for bone, lag in (("dorsal_fin_2", 110), ("dorsal_fin_3", 160)):
        swim.rotate(bone, lambda phase, l=lag: (0, 1.5 * animkit.sine(phase, 1, l), 3.0 * animkit.sine(phase, 1, l + 60)))
    swim.rotate("anal_fin", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 110), 0))
    swim.rotate("anal_fin_2", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 160), -3.0 * animkit.sine(phase, 1, 220)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (14 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: six beats a second, the whole tail whips, fins folded.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.0, 40), ("tail", 16.0, 100), ("caudal_fin", 18.0, 165)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    dart.hold("dorsal_fin_3", "scale", (1, 0.70, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 17, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 14, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.80 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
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
