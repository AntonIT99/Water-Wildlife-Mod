"""Horned golden-line barbel (Sinocyclocheilus rhinocerous): model, texture and animations.

    python tools/species/horned_golden_line_barbel.py            writes the three asset files
    python tools/species/horned_golden_line_barbel.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the
tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent
of the total length. They were measured on a side view and a view from above of preserved fish and on a
3D scan, turned until the snout and the middle of the tail stalk are level; the belly is at y = 0.2.
The flesh ends at 81 %, the body is 24 % deep and 12.6 % wide.

What makes the fish: a low head drawn out like a duck's bill, a hollow forehead, and at the nape a wall
up to the hump, from whose top a blunt horn of 4.5 % points forward over the head. The wall and the free
edge of the gill cover are one step in the skin: the same pair of rings makes both. There are no eyes but a
dark dot under the skin, which is painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "horned_golden_line_barbel"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.44
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
SNOUT = 0.2 + 12.6 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width. The step at the nape lies at 16 %.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.35, -1.30, 1.95),
    (1.5, 2.55, -2.15, 3.05),
    (3.8, 2.75, -2.75, 3.45),
    (9.0, 2.75, -4.30, 4.15),
    (12.5, 3.45, -5.60, 4.85),
    (16.0, 6.00, -6.90, 5.40),
    (17.0, 8.90, -7.30, 5.55),
    (24.0, 10.30, -10.10, 6.20),
    (30.0, 11.00, -12.00, 6.30),
    (35.0, 11.30, -12.60, 6.20),
    (42.0, 11.35, -12.35, 5.65),
    (48.0, 8.90, -11.30, 4.95),
    (54.5, 6.10, -9.50, 4.05),
    (62.0, 5.35, -7.20, 3.05),
    (70.0, 4.55, -4.90, 2.15),
    (77.0, 4.20, -4.05, 1.60),
    (81.0, 4.25, -4.05, 1.30),
    (86.0, 4.40, -4.20, 1.00),
])
MOUTH_CORNER = 3.8
JOINTS = (54.5, 70.0, 81.0)       # body | rear | tail | caudal fin
AXIS = 0.10                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The back is a blunt ridge.
BODY_SHAPE = [(0.40, 0.045), (0.76, 0.225), (1.00, 0.52), (0.86, 0.79), (0.47, 0.965)]
REAR_SHAPE = [(0.40, 0.045), (0.78, 0.215), (1.00, 0.49), (0.84, 0.77), (0.45, 0.960)]
TAIL_SHAPE = [(0.46, 0.045), (0.82, 0.215), (1.00, 0.50), (0.88, 0.76), (0.48, 0.960)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there, and the mouth ends there


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return -0.95 - d * 0.75 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def placed(points):
    """Half ring from points given as length, half width and height, all in percent."""
    return np.array([(x * U, y(h), z(d)) for d, x, h in points], float)


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.40 * (m - b)), z(d)), (0.48 * w, y(b + 0.06 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the bill is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.011, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.95, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.55, 0.04), (0.95, 0.30), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    head = section([9.0, 9.0, 9.0, 9.0, 8.8, 8.2, 7.6], [(0.52, 0.035), (0.90, 0.250), (1.0, 0.56), (0.86, 0.82), (0.46, 0.970)])
    cheek = section([12.6, 12.8, 13.6, 14.6, 14.6, 13.4, 12.4], [(0.46, 0.030), (0.86, 0.235), (1.0, 0.56), (0.86, 0.82), (0.46, 0.970)])
    # The foot of the wall at the nape runs down and back into the free edge of the gill cover...
    gill = placed([(15.9, 0.0, 5.9), (16.3, 1.9, 5.5), (19.2, 4.85, 4.7), (23.4, 6.35, -0.8), (24.4, 5.75, -5.2), (22.0, 3.10, -9.0), (18.6, 0.0, -7.95)])
    # ...and its top into the shoulder, which begins a little inside that edge.
    shoulder = placed([(17.0, 0.0, 8.9), (17.5, 1.35, 8.3), (19.6, 3.95, 5.6), (23.3, 5.55, -0.8), (24.3, 5.05, -5.2), (22.0, 2.85, -8.8), (18.6, 0.0, -7.9)])
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.96
    fork[:, 2] += np.array([2.2, 2.4, 2.9, 3.3, 2.9, 2.4, 2.2]) * U
    tip = snout(0.0, [(0.62, 0.10), (1.00, 0.52)])
    tip[0, 2] += 0.6 * U        # blunt from the side as well
    return [
        tip,
        snout(1.5, [(0.55, 0.05), (1.00, 0.40)]),
        corner,
        head,
        cheek,
        gill,
        shoulder,
        section([30.0, 30.0, 30.0, 30.5, 31.0, 30.0, 29.0], BODY_SHAPE),
        section(42.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, HEAD_RING, CHEEK_RING, GILL_RING, SHOULDER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 5, 6, 9, 10, 11
EYE = (10.4, 0.35)

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (358, 2), "jaw": (460, 2), "mouth": (460, 46), "barbel": (460, 56), "horn": (460, 80),
          "dorsal": (2, 160), "anal": (86, 160), "pectoral": (156, 160), "pelvic": (256, 160)}
PATCH = 6  # side of the plain patch for the inside of the mouth

DORSAL_START, DORSAL_END = 42.0, 53.2
ANAL_START, ANAL_END = 59.0, 66.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # A triangle: the front edge leans back, the rear edge falls almost straight from its tip.
    bases = np.concatenate([[DORSAL_START, 42.9], np.linspace(43.9, DORSAL_END, 7)])
    dorsal = between(bases, [(46.6, 14.6), (50.8, 16.8), (54.2, 18.0), (55.1, 16.6), (55.7, 14.8), (56.1, 13.0), (56.4, 10.9), (56.8, 9.0), (57.3, 7.4)])
    bases = np.concatenate([[ANAL_START, 59.8], np.linspace(60.7, ANAL_END, 6)])
    anal = between(bases, [(62.4, -10.6), (65.8, -11.9), (69.0, -12.3), (70.3, -11.2), (71.0, -9.8), (71.3, -8.6), (71.5, -7.3), (71.8, -6.2)], down=True)

    # Tail fin: deeply forked, pointed lobes.
    spread = np.linspace(-1, 1, 17)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [89.4, 90.0, 91.8, 94.4, 97.0, 99.0, 100.0, 99.4])
    wide = np.interp(np.abs(spread), share, [0, 1.0, 2.7, 4.8, 6.8, 8.5, 9.6, 9.9])
    caudal = [(((81.6 + 0.8 * (1 - abs(t))) * U, y(AXIS + 3.8 * t)), (d * U, y(AXIS + np.sign(t) * w * (1.05 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 11):  # long and pointed
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 0.85, 1], [5.0, 7.4, 10.4, 13.4, 16.2, 16.0, 13.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 3]))
        base = np.array([0.3 * t, 1.25 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(8.6, 1.9), (11.4, 1.5), (11.6, 0.3), (10.4, -1.0), (8.6, -2.1), (6.4, -2.7)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.1, -1.1, 6), pelvic_tips)]
    more = dict(pad=0.010, embed=0.022)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], **more),
        "anal": Fin(anal, [0, 2, 7], **more),
        "caudal": Fin(caudal, [0, 3, 8, 13, 16], pad=0.010, embed=0.040),
        "pectoral": Fin(pectoral, [0, 3, 10], pad=0.010, embed=0.045),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.75 * U, y(-6.9), z(25.6)])
PECTORAL_ALONG = unit([0.58, -0.30, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.74, -0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5 * U, y(-11.8), z(41.5)])
PELVIC_ALONG = unit([0.34, -0.12, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.68, -0.20]), PELVIC_ALONG))

# The two right barbels, from the side of the snout and from the corner of the mouth: length, distance from
# the middle, height, and the width there.
BARBELS = [[(1.5, 2.5, -0.6, 0.80), (2.4, 4.6, -3.0, 0.62), (4.6, 5.6, -5.6, 0.36)],
           [(3.7, 3.2, -1.7, 0.85), (6.2, 5.2, -4.8, 0.66), (9.6, 5.9, -7.6, 0.36)]]


def add_barbels(mesh, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """Strips that lie aslant, so that they show from the side as well as from above and in front."""
    across = unit([0.55, 0.62, 0.56])
    for number, barbel in enumerate(BARBELS):
        points = np.array([(x * U, y(h), z(d)) for d, x, h, _ in barbel])
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        left, middle, rows = LAYOUT["barbel"][0] + 2, LAYOUT["barbel"][1] + 4 + 9 * number, []
        for i in stations:
            half = barbel[i][3] / 2 * U * wide
            rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, middle + 2.5 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
        for (a, b), (c, d) in zip(rows, rows[1:]):
            quad = [a, c, d, b]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


# The horn: length, half width, and the heights of its upper edge, its sides and its lower edge. Its root lies in the hump.
HORN = [(11.4, 0.74, 9.32, 8.58, 7.78), (12.9, 1.15, 9.80, 8.60, 7.25), (19.6, 1.62, 9.44, 8.55, 6.30)]


def add_horn(mesh, stations=(0, 1, 2), mirrored=False):
    """A blunt, fleshy finger of four sides that stand on edge, and a small flat tip."""
    horn = Loft([placed([(d, 0, up), (d, w, middle), (d, 0, low)]) for d, w, up, middle, low in HORN], DENSITY, anchor=1)
    corner = np.array(LAYOUT["horn"]) + (3, 0) - horn.bounds()[0]
    if len(stations) == 2:      # from afar a plain bar, as thick at its tip as the full one is soon behind it
        horn.rings[0][:, :2] = horn.rings[1][:, :2]
    for a, b in zip(stations, stations[1:]):
        for k in (0, 1):
            for side in (1, -1):
                corners = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                points = [horn.rings[i][j] * (side, 1, 1) for i, j in corners]
                mesh.add(points, [horn.flat[i][j] + corner for i, j in corners], inside=(0, y(8.4), np.mean([p[2] for p in points])), island="horn",
                         attrs=[(HORN[i][0], horn.girth[i][j]) for i, j in corners], mirrored=mirrored or side < 0)
    tip = horn.rings[stations[0]]
    flat = horn.flat[stations[0]] + corner
    mesh.add([tip[0], tip[1], tip[2], tip[1] * (-1, 1, 1)], [flat[0] + (1, 1), flat[1] + (2, 0), flat[2] + (1, -1), flat[1] + (0.5, 0)],
             outward=(0, 0, -1), island="horn", attrs=[(HORN[0][0], v) for v in (0, 0.5, 1, 0.5)], mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-1.8)), float(z(4.1))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), float(z(ANAL_START))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count=4):
        x, v = LAYOUT["mouth"]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth, a little inside the lips
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.001 if j == WIDEST else 0.002, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))], patch(), inside=(0, y(6), z(2)), island="mouth")
        elif i == GILL_RING:                    # the wall of the nape looks forward, the step behind the gill cover back
            if k < 2:
                mesh.add(points, [uv + corner for uv in flat], outward=(0, 0.3, -1), island="skin", attrs=attrs, mirrored=side < 0)
            else:
                mesh.add(points, [uv + corner for uv in flat], outward=(side * 0.3, 0, 1), island="skin", attrs=attrs, mirrored=side < 0)
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: three strips across, which keep it blunt.
    tip = loft.rings[0]
    for a, b in ((0, 1), (1, 2), (2, 3)):
        corners = [(a, 1), (b, 1), (b, -1), (a, -1)]
        body.add([tip[j] * (side, 1, 1) for j, side in corners], [loft.flat[0][j] + corner + (1 + 0.5 * (side < 0), 0) for j, side in corners], outward=(0, 0, -1),
                 island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j, _ in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.018 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 2, 3, 4, 6] if index == FIRST_CAUDAL else range(POINTS)
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a small wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.006, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(1.1, 0.76, tongue=0.001, deep=0.60) + np.array([(0, 0, 0), (0, 0, 0), (0, 0, 0.2 * U), (0, 0, 0.4 * U), (0, 0, 0.5 * U)]), jaw_ring(4.0, 1.012) - (0, 0.0012, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch(), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.3), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [1, 2, 3, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)
    jaw.add([chin.rings[0][1], chin.rings[0][4], chin.rings[0][1] * (-1, 1, 1)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (1, 4, 1)], outward=(0, 0, -1),
            island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in (1, 4, 1)], mirrored=True)

    add_horn(body)
    for side in (1, -1):
        add_barbels(body, side, mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[], keep=("caudal",), without=("jaw",), tolerance=0.027)
    add_horn(model.far["body"], stations=(0, 2), mirrored=True)
    for side in (1, -1):    # from afar one face is enough for a barbel, a little wider
        add_barbels(model.far["body"], side, mirrored=True, stations=(0, 2), wide=1.5)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the flank
# is painted lighter than it shall look.

# From the back to the belly, by the share of the girth.
SKIN = ([0.00, 0.10, 0.22, 0.36, 0.50, 0.64, 0.78, 0.90, 1.00],
        [(238, 180, 92), (242, 187, 100), (250, 194, 104), (255, 199, 110), (255, 199, 114), (255, 204, 126), (255, 216, 152), (255, 229, 178), (255, 235, 190)])
LATERAL_LINE = ([23.0, 30.0, 40.0, 54.0, 66.0, 81.0, 86.0], [1.9, 1.2, 0.1, -0.5, -0.05, 0.3, 0.3])
ROSE = (255, 150, 104)
BLOOD = (222, 84, 66)


def bands(d, away):
    """Edges of the muscle segments, 0..1: they bend forward at the lateral line, as a W lying on its side does."""
    bend = np.interp(np.abs(away), [0, 2.0, 5.0, 9.0], [0.0, 1.5, 0.2, 2.2])
    place = (d + 40 - bend) / np.interp(d, [20, 50, 80], [2.0, 1.75, 1.35])
    return np.abs(place % 1 - 0.5) * 2


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    away = h - np.interp(d, *LATERAL_LINE)
    colour = ramp(t + 0.05 * (noise(d * 0.25, t * 5, 4) - 0.5), *SKIN)
    # Cloudy, translucent flesh: rosier here, yellower there.
    colour = mix(colour, (255, 190, 128), 0.40 * step(0.45, 0.85, noise(d * 0.22, h * 0.30, 11)) * step(0.85, 0.6, t))
    colour = mix(colour, (255, 222, 120), 0.35 * step(0.5, 0.9, noise(d * 0.20 + 7, h * 0.28, 12)) * step(0.85, 0.6, t))
    # The silvery skin of the belly cavity shines through, slightly cool.
    cavity = step(1.0, 0.45, np.hypot((d - 35) / 13, (h + 6.4) / 4.6))
    colour = mix(colour, (255, 226, 172), 0.40 * cavity)

    # Muscle segments, faint on the trunk and clearer to the tail.
    edge = bands(d, away)
    clear = np.interp(d, [24, 32, 50, 74, 82], [0.0, 0.16, 0.26, 0.30, 0.10]) * step(0.90, 0.70, t)
    colour = mix(colour, (240, 150, 88), clear * step(0.55, 0.95, edge))
    # The rosy line of vessels along the middle of the side, with a short tick at each segment.
    strength = np.interp(d, [25, 36, 52, 70, 79, 84], [0.0, 0.40, 0.72, 0.90, 0.80, 0.0])
    colour = mix(colour, ROSE, 0.62 * strength * step(2.6, 0.5, np.abs(away)))
    tick = step(1.7, 1.1, np.abs(away)) * step(0.35, 0.80, edge)
    colour = mix(colour, (244, 124, 88), 0.55 * strength * tick)
    colour = mix(colour, (232, 100, 72), 0.60 * strength * step(0.55, 0.15, np.abs(away + 0.1)))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.95, 0.98, 1.0, 1.01, 1.0, 0.985, 0.96, 0.98, 1.0])[..., None]
    colour *= (1 - 0.10 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END) - 0.05 * (t > 0.980) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # Behind the gill cover: a red slit, fading into the shoulder; the root of the pectoral fin is flushed.
    behind = step(SHOULDER_RING + 0.16, SHOULDER_RING, ring) * step(2.0, 2.8, k) * step(5.6, 4.8, k)
    colour = mix(colour, (222, 104, 74), 0.70 * behind)
    colour = mix(colour, (255, 178, 124), 0.55 * step(1.2, 0.6, np.hypot((d - 26.0) / 2.2, (h + 6.6) / 2.0)))
    # The hump is clearest yellow at its front, above the shaded wall.
    colour = mix(colour, (246, 200, 100), 0.40 * step(24, 17, d) * step(0.35, 0.15, t))
    # The flesh runs out on the root of the tail fin.
    colour = mix(colour, (255, 206, 122), 0.75 * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL + 0.75, ring))
    wall = mix(ramp(k, [0, 1, 2], [(238, 180, 98), (240, 182, 100), (250, 196, 116)]), BLOOD, 0.55 * step(2.0, 2.7, k) * step(5.7, 5.0, k))
    colour = np.where(((ring > GILL_RING) & (ring < SHOULDER_RING))[..., None], wall, colour)
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """A smooth pale yellow bill; behind it cheek and gill cover, through which the gills shine red."""
    head = ramp(t, [0.0, 0.18, 0.34, 0.50, 0.66, 0.84, 1.0],
                [(242, 190, 100), (246, 198, 112), (254, 201, 112), (255, 203, 120), (255, 208, 134), (255, 226, 172), (255, 234, 190)])
    head = mix(head, (255, 230, 158), 0.45 * step(9, 3, d) * step(0.8, 0.5, t))                  # the bill is palest
    head = mix(head, (255, 196, 134), 0.35 * step(0.45, 0.8, noise(d * 0.35, h * 0.45, 5)) * step(5, 10, d))
    head = mix(head, (226, 164, 82), 0.42 * step(12.5, 15.8, d) * step(0.30, 0.12, t))        # hollow before the wall
    sides = step(0.93, 0.84, t)

    def cloud(at, height, long, tall, seed, slope=0.0):
        away = np.hypot((d - at) / long, (h - height - slope * (d - at)) / tall) + 0.35 * (noise(d * 0.8, h * 0.8, seed) - 0.5)
        return step(1.15, 0.45, away)
    # Gills: a wide rosy glow, in it the arches, darkest low before the free edge.
    head = mix(head, (255, 160, 122), 0.80 * sides * cloud(19.2, -2.4, 4.6, 4.6, 41))
    head = mix(head, (244, 116, 94), 0.72 * sides * cloud(20.6, -3.6, 2.8, 3.1, 42))
    head = mix(head, (208, 60, 56), 0.78 * sides * cloud(21.2, -4.5, 1.6, 1.8, 43))
    arches = step(0.45, 0.9, np.abs(((d - 0.28 * (h + 3) ** 2 * 0.22) / 1.25) % 1 - 0.5) * 2)
    head = mix(head, (255, 176, 134), 0.38 * sides * arches * cloud(20.2, -3.0, 3.4, 3.6, 44))
    head = mix(head, (255, 186, 140), 0.50 * sides * cloud(13.4, -1.6, 2.0, 1.5, 45))

    # Edge of the preopercle: a soft shade before it and a light one behind.
    heights, lengths = [-7.0, -5.6, -4.0, -1.5, 1.2, 3.2], [13.4, 15.2, 16.1, 16.5, 16.3, 15.6]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    after = d > np.interp(h, heights, lengths)
    reach = sides * step(3.6, 2.6, h)
    head = mix(head, (240, 172, 112), 0.55 * reach * step(0.55, 0.05, crease))
    head = mix(head, (255, 232, 168), 0.42 * reach * after * step(0.2, 0.4, crease) * step(1.3, 0.6, crease))
    # Free edge of the gill cover: a pale translucent seam and a fine line before it.
    along = (k > 2.1) & (k < 5.3)
    head = mix(head, (255, 218, 152), 0.45 * (ring > GILL_RING - 0.10) * along)
    head = mix(head, (238, 132, 98), 0.50 * step(0.07, 0.01, np.abs(ring - GILL_RING + 0.135)) * along)
    # Sutures of the bill, hardly visible: the low ridge from the nostril to the cheek.
    ridge, _ = paintkit.polyline_distance(d, h, [(4.2, 0.4), (7.5, -0.6), (11.0, -2.4), (14.6, -3.2)])
    head = mix(head, (246, 188, 124), 0.36 * step(0.42, 0.15, ridge) * sides)

    # Upper lip, rosy, and the cleft of the mouth.
    cleft = mouth(np.minimum(d, MOUTH_CORNER))
    head = mix(head, (255, 186, 140), 0.70 * (d < 4.6) * (h < cleft + 0.85) * (h > cleft - 0.5))
    head = mix(head, (196, 108, 78), 0.65 * (d < 4.1) * (h > cleft - 0.5) * (h < cleft + 0.24))
    # Nostril, with the pale flap of skin behind it.
    head = mix(head, (255, 232, 182), 0.60 * (np.hypot((d - 4.25) / 0.55, (h - 1.0) / 0.50) < 1))
    head = mix(head, (176, 108, 62), 0.70 * (np.hypot((d - 3.50) / 0.42, (h - 0.95) / 0.36) < 1))
    # What is left of the eye: a faint dimple with one or two dark pixels.
    dimple = np.hypot(d - EYE[0], h - EYE[1])
    head = mix(head, (238, 178, 104), 0.55 * step(1.3, 0.5, dimple))
    return mix(head, (58, 38, 34), 0.88 * (np.abs(d - EYE[0]) < 0.25) * (np.abs(h - EYE[1]) < 0.17))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(255, 192, 146), (255, 208, 156), (254, 224, 174), (252, 234, 196), (252, 238, 206)])
    colour = mix(colour, (244, 180, 134), 0.45 * step(1.9, 1.3, d))
    return mix(colour, (206, 124, 90), 0.45 * (k < 1.14))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(255, 186, 128), (255, 142, 108), (255, 168, 134)])


def paint_horn(attrs):
    d, t = attrs[..., 0], attrs[..., 1]
    colour = ramp(t, [0.0, 0.3, 0.55, 1.0], [(242, 187, 100), (248, 200, 108), (255, 216, 142), (255, 224, 164)])
    colour = mix(colour, (255, 184, 128), 0.55 * step(13.6, 11.6, d))       # the soft, rosy tip
    return mix(colour, (240, 176, 102), 0.40 * step(14.5, 16.4, d) * step(0.5, 0.9, t))


THIN = 0.0020   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# Clear fins cannot be drawn see-through, so they go from yellow at the root to a pale, slightly cool cream.
CLEAR = ([0.0, 0.25, 0.60, 1.0], [(255, 214, 126), (255, 228, 158), (255, 240, 200), (250, 244, 222)])
LEVEL = ([0.0, 0.25, 0.60, 1.0], [(232, 176, 94), (222, 180, 110), (208, 184, 134), (196, 186, 154)])   # for fins that face the light
RAY = (246, 198, 122)


def paint_upright(m, first=1):
    colour = rays_of(m, ramp(m.along, *CLEAR), RAY, 0.60, branch=0.70, first=first)
    edge = (m.ray < 0.0042) & ((m.position < 0.10) if first > 1 else (np.abs(m.position * 2 - 1) > 0.95))
    return mix(colour, (240, 184, 98), 0.55 * edge), cut(m)


def paint_level(m):
    colour = rays_of(m, ramp(m.along, *LEVEL), (202, 152, 86), 0.40, branch=0.70, first=1)
    return mix(colour, (214, 158, 86), 0.50 * ((m.ray < 0.0038) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("horn", paint_horn), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, v = LAYOUT["mouth"]
    colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = (222, 122, 100), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal": lambda m: paint_upright(m, 2), "anal": lambda m: paint_upright(m, 2), "caudal": paint_upright, "pectoral": paint_level, "pelvic": paint_level}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering in still water: slow strokes of the long pectoral fins in turn, the tail hardly sways.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.5, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 9 * animkit.sine(phase, 2, l)), s * (2 + 9 * animkit.sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: one beat a second, every other one weaker, for the fish gives a few strokes and then glides.
    swim = animkit.Clip(2.0, 40)

    def stroke(phase, amplitude, lag):
        return amplitude * (0.72 + 0.28 * animkit.sine(phase, 1, lag / 2)) * animkit.sine(phase, 2, lag)
    for bone, amplitude, lag in (("body", -1.4, 0), ("rear", 5.0, 50), ("tail", 8.0, 105), ("caudal_fin", 11.0, 160)):
        swim.rotate(bone, lambda phase, a=amplitude, l=lag: (0, stroke(phase, a, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 5 * animkit.sine(phase, 1, l)), s * (2 + 4 * animkit.sine(phase, 1, l + 80))))
        swim.hold(f"pelvic_{side}", "rotation", (3, sign * 6, 0))
    swim.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (8, sign * 34, sign * 24))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 16, sign * 14))
    fold_dorsal(dart, 24, 0.010)
    dart.hold("anal_fin", "position", (0, 0.015, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DEPTH + 0.07 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (8, s * (34 - 5 * max(0.0, curl(phase))), s * 24))
        flop.hold(f"pelvic_{side}", "rotation", (4, sign * 16, sign * 14))
    clips["flop"] = flop
    return clips


# The root turns about the height of the snout; lowered by this much, the flank rests on the ground.
FLOP_DEPTH = round(float(6.3 * U - SNOUT), 3)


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
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
