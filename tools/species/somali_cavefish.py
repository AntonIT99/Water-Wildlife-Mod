"""Somali cavefish (Garra andruzzii, long known as Phreatichthys andruzzii): model, texture and animations.

    python tools/species/somali_cavefish.py            writes the three asset files
    python tools/species/somali_cavefish.py --layout   writes a texture that shows the layout instead

An adult of 5 cm total length at real size: 16 units to the block, so 0.8 units from the snout to the tips of the
tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent of the total length.
Outline and fins are measured on a photograph of a living fish from the side, the width on two seen from above.

A small barb that has been under the desert for millions of years: no eyes, no scales, no pigment. Skin and fat are
a yellowish cream, and the muscles shine through them in pink, fading out on the root of the tail fin. The head
is a broad, blunt dome, the mouth small and on its underside, with two pairs of short reddish barbels.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "somali_cavefish"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.8
U = LENGTH / 100            # one percent of the length
DENSITY = 2.25 / U          # texels per unit, so a texel is 0.22 mm of fish
SNOUT = 13.0 * U            # height of the snout, which puts the tips of the lower fins at the origin


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width. Nearly a cylinder in front, a deep and thin tail.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.30, -3.20, 3.00),
    (1.8, 2.95, -4.90, 5.30),
    (5.0, 4.25, -7.10, 6.75),
    (7.5, 4.70, -8.20, 7.35),
    (11.0, 4.80, -9.20, 7.70),
    (18.0, 5.10, -10.10, 7.60),
    (27.0, 5.70, -9.60, 7.30),
    (36.0, 5.90, -9.15, 7.00),
    (42.0, 5.80, -9.00, 6.65),
    (52.0, 5.25, -8.10, 5.65),
    (61.0, 4.75, -6.95, 4.50),
    (71.0, 4.50, -5.70, 3.35),
    (81.5, 4.55, -6.10, 2.25),
    (88.0, 5.20, -7.00, 1.30),
])
MOUTH_CORNER = 5.0
JOINTS = (42.0, 61.0, 81.5)       # body | rear | tail | caudal fin; dorsal and anal fin each begin just behind a joint
AXIS = -0.8                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.42, 0.040), (0.77, 0.165), (1.00, 0.48), (0.86, 0.79), (0.47, 0.950)]
REAR_SHAPE = [(0.42, 0.045), (0.76, 0.170), (1.00, 0.48), (0.81, 0.78), (0.44, 0.945)]
TAIL_SHAPE = [(0.46, 0.050), (0.78, 0.175), (1.00, 0.49), (0.82, 0.77), (0.48, 0.940)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0040, 0.0062, 0.0052, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it begins under the overhanging snout and slants down to its corner."""
    return -2.7 - d * 2.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(0.93 * w, y(m), z(d)), (0.76 * w, y(b + 0.34 * (m - b)), z(d)), (0.44 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is a broad arc when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.8, MOUTH_CORNER], [1.0 * U, 2.0 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0004, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.84, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.50, 0.060), (0.93, 0.330), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([11.0, 11.0, 11.2, 11.5, 11.0, 10.4, 10.0], [(0.46, 0.038), (0.81, 0.170), (1.0, 0.52), (0.85, 0.81), (0.47, 0.960)])
    gill = section([16.6, 16.6, 17.4, 18.8, 18.4, 17.0, 16.4], [(0.44, 0.038), (0.79, 0.165), (1.0, 0.52), (0.87, 0.81), (0.48, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0012, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.03
    fork[:, 2] += np.array([1.6, 2.2, 3.0, 3.4, 3.0, 2.2, 1.6]) * U
    return [
        snout(0.0, [(0.56, 0.14), (0.98, 0.54)]),
        snout(1.8, [(0.54, 0.11), (0.95, 0.48)]),
        corner,
        cheek,
        gill,
        shoulder,
        section([27.0, 27.0, 27.0, 27.3, 27.0, 26.4, 26.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(52.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(71.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (199, 2), "jaw": (203, 58), "mouth": (226, 58), "gills": (236, 58), "snout": (246, 58), "barbel": (226, 70),
          "dorsal": (2, 80), "anal": (58, 80), "pectoral": (102, 80), "pelvic": (144, 80)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 44.3, 57.6
ANAL_START, ANAL_END = 62.4, 68.8


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # All fins are short and rounded, with soft rays that fan out widely.
    dorsal = between(np.linspace(DORSAL_START, DORSAL_END, 9),
                     [(50.3, 10.6), (53.4, 12.9), (55.9, 13.4), (57.8, 12.3), (59.4, 10.9), (60.8, 9.5), (62.0, 8.1), (63.0, 6.9), (63.7, 5.8)])
    anal = between(np.linspace(ANAL_START, ANAL_END, 8),
                   [(68.2, -11.3), (71.0, -12.6), (73.1, -12.7), (74.6, -11.7), (75.6, -10.2), (76.0, -8.7), (76.0, -7.4), (75.6, -6.4)], down=True)

    # Tail fin: moderately forked, both lobes broad and rounded.
    spread = np.linspace(-1, 1, 15)
    share = [0, 0.14, 0.30, 0.50, 0.68, 0.84, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [95.2, 95.8, 97.3, 99.1, 100.0, 99.6, 97.8, 94.8])
    high = np.interp(np.abs(spread), share, [0, 1.2, 2.9, 5.0, 6.9, 8.6, 9.5, 9.7])
    low = np.interp(np.abs(spread), share, [0, 1.3, 3.2, 5.5, 7.6, 9.4, 10.4, 10.7])
    caudal = [(((82.0 + 1.0 * (1 - abs(t))) * U, y(AXIS + 5.0 * t)), (d * U, y(AXIS + (-b if t < 0 else a)))) for t, d, a, b in zip(spread, far, high, low)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = [(8.4, 4.9), (10.2, 4.3), (11.0, 2.7), (11.0, 0.8), (10.3, -1.1), (9.0, -2.8), (7.2, -4.0), (5.2, -4.5)]
    pectoral = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.4, -1.4, 8), pectoral_tips)]
    pelvic_tips = [(8.0, 4.0), (9.6, 3.4), (10.2, 1.9), (10.0, 0.1), (9.0, -1.7), (7.3, -3.1), (5.4, -3.7)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.2, -1.2, 7), pelvic_tips)]
    more = dict(pad=0.0045, embed=0.012)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], **more),
        "anal": Fin(anal, [0, 2, 5, 7], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], pad=0.0045, embed=0.024),
        "pectoral": Fin(pectoral, [0, 3, 7], pad=0.0045, embed=0.018),
        "pelvic": Fin(pelvic, [0, 3, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both pairs are held out to the
# sides, spread, with the leading edge low.
PECTORAL_ORIGIN = np.array([5.7 * U, y(-7.2), z(20.6)])
PECTORAL_ALONG = unit([0.62, -0.16, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, -0.55, -0.65]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0 * U, y(-7.9), z(49.4)])
PELVIC_ALONG = unit([0.44, -0.24, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.70, -0.55]), PELVIC_ALONG))

# The right barbels: length, distance from the middle, height and width at each end, and the direction across the strip.
# The front pair springs from the side of the snout and feels ahead, the hind pair hangs from the corner of the mouth.
FRONT_BARBEL = [(2.9, 4.9, -1.6, 0.90), (-1.4, 8.3, -2.2, 0.45)], (0.25, 0.85, 0.40)
HIND_BARBEL = [(5.2, 5.4, -5.6, 0.90), (3.2, 7.6, -9.4, 0.45)], (0.35, 0.10, 0.90)


def add_barbel(mesh, barbel, side, mirrored, wide=1.0):
    """One flat strip that lies aslant, so that it shows from the side as well as from above and in front."""
    stations, across = barbel
    points = np.array([(x * U, y(h), z(d)) for d, x, h, _ in stations])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    left, middle, rows = LAYOUT["barbel"][0] + 2, LAYOUT["barbel"][1] + 3, []
    for i, station in enumerate(stations):
        half = station[3] / 2 * U * wide
        rows.append([((points[i] + s * half * unit(across)) * (side, 1, 1), (left + arc[i] * DENSITY, middle + 1.5 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, d) in zip(rows, rows[1:]):
        quad = [a, c, d, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(-1.5)), 0))
    body = model.bone("body", "root", (0, float(y(-1.5)), float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    # The long body bends well before its middle, so dorsal, pelvic and anal fins hang on the part they stand on.
    model.bone("dorsal_fin_1", "rear", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("anal_fin", "tail", (0, float(y(bot(ANAL_START))), float(z(ANAL_START))))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "rear", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)]

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # The snout overhangs the mouth, so its foremost underside is skin. All of it lies
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.0004 if j == WIDEST else 0.0012, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))],
                     patch("mouth" if i else "snout"), inside=(0, y(4), z(2)), island="mouth" if i else "snout")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.85, 0.94, 1) + centre - (0, 0, 0.009 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = (0, 2, 4, 6)
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                mesh.add([(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] + corner for i, j in corners], inside=centre, island="skin",
                         attrs=[(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], mirrored=True)

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.003, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    chin = Loft([jaw_ring(1.5, 0.84, tongue=0.0004, deep=0.72), jaw_ring(5.2, 1.012) - (0, 0.0006, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-3.4), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    for side in (1, -1):
        add_barbel(body, FRONT_BARBEL, side, mirrored=side < 0)
        add_barbel(body, HIND_BARBEL, side, mirrored=True)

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

    # There is no eye to draw from afar.
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[], keep=("caudal",), without=("jaw",), tolerance=0.0125)
    for side in (1, -1):
        add_barbel(model.far["body"], FRONT_BARBEL, side, mirrored=True, wide=1.3)
        add_barbel(model.far["body"], HIND_BARBEL, side, mirrored=True, wide=1.3)
        # The snout is so blunt that its front has to be closed from afar too, down to the jaw that `add_far` gives it.
        lip, corner_ring = tip[WIDEST], loft.rings[CORNER_RING]
        chin_height = lip[1] + 0.4 * (corner_ring[-1, 1] - corner_ring[WIDEST, 1])
        model.far["body"].add([p * (side, 1, 1) for p in (tip[0], tip[2], lip, np.array([0, chin_height, lip[2]]))],
                              [loft.flat[0][j] + corner + (1, 0) for j in (0, 2, WIDEST, WIDEST)], outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# Skin and fat, from the back to the belly by the share of the girth, and the muscles that shine through them.
SKIN = ([0.00, 0.10, 0.22, 0.32, 0.55, 0.75, 0.90, 1.00],
        [(228, 190, 160), (230, 191, 160), (244, 206, 176), (255, 220, 196), (255, 216, 194), (255, 219, 197), (255, 230, 211), (255, 238, 222)])
MUSCLE = ([0.00, 0.10, 0.22, 0.32, 0.55, 0.80, 1.00],
          [(214, 152, 142), (214, 148, 140), (228, 156, 150), (255, 178, 174), (255, 184, 178), (255, 198, 186), (255, 208, 194)])


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    skin, muscle = ramp(t, *SKIN), ramp(t, *MUSCLE)
    cloud = noise(d * 0.22, t * 6, 8)

    # The great muscle of the flank. In front it is a band along the back above the pale wall of the body cavity; behind that
    # it fills the whole side but for a rim of clear fat above and below, and fades out on the root of the tail fin.
    upper = np.interp(d, [17, 30, 45, 60, 81], [0.10, 0.09, 0.10, 0.13, 0.20])
    lower = np.interp(d, [17, 28, 40, 47, 54, 62, 72, 81], [0.36, 0.40, 0.44, 0.56, 0.74, 0.80, 0.78, 0.76])
    soft_edge = np.interp(d, [17, 45, 81], [0.10, 0.12, 0.07])
    flesh = step(upper - 0.05, upper + 0.06, t) * step(lower + soft_edge, lower - soft_edge, t)
    flesh *= step(16.5, 20.0, d) * step(88.0, 81.5, d)
    depth = np.interp(d, [18, 30, 46, 58, 70, 80], [0.80, 0.92, 0.74, 0.70, 0.82, 1.0]) * (0.84 + 0.22 * cloud)
    colour = mix(skin, muscle, np.clip(flesh * depth, 0, 1))
    # Two deeper strands, one under the back in front, one along the middle behind, where the flesh is thickest.
    strand = np.exp(-((t - 0.235) / 0.075) ** 2) * step(17, 24, d) * step(50, 36, d)
    colour = mix(colour, (222, 130, 138), 0.34 * strand)
    core = np.exp(-((t - 0.49) / 0.12) ** 2) * step(56, 78, d) * step(88.0, 81.5, d)
    colour = mix(colour, (236, 126, 132), 0.55 * core)

    # The body cavity: thin yellowish wall, through which ribs and segments show as fine upright bars, a little warm below them.
    cavity = step(lower - 0.04, lower + 0.14, t) * step(0.97, 0.82, t) * step(18, 23, d) * step(54, 44, d)
    colour = mix(colour, (255, 217, 184), 0.55 * cavity)
    lean = d + 5.0 * (t - 0.55) ** 2 * 6
    bars = step(0.35, 0.95, 0.5 + 0.5 * np.sin(2 * np.pi * lean / 2.22))
    ribs = step(0.40, 0.50, t) * step(0.80, 0.68, t) * step(24, 30, d) * step(58, 48, d)
    colour = mix(colour, (232, 166, 138), 0.46 * bars * ribs * (0.65 + 0.5 * noise(d * 0.45, t * 4, 5)))
    colour = mix(colour, (255, 184, 168), 0.35 * step(1.0, 0.2, np.hypot((d - 33) / 9, (t - 0.70) / 0.12)))  # a hint of the organs

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.60, 0.80, 0.92, 1.0], [0.97, 1.0, 1.0, 1.0, 0.98, 0.965, 0.985])[..., None]
    colour *= (1 + 0.035 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # The muscles at the root of the dorsal and the anal fin.
    colour = mix(colour, (244, 190, 160), 0.60 * step(0.07, 0.0, t) * step(DORSAL_START - 1, DORSAL_START + 1, d) * step(DORSAL_END + 1, DORSAL_END - 1, d))
    colour = mix(colour, (255, 206, 176), 0.55 * step(0.92, 1.0, t) * step(ANAL_START - 1, ANAL_START + 1, d) * step(ANAL_END + 1, ANAL_END - 1, d))
    # The bare girdle behind the gill cover, orange with blood, deepest over the pectoral fin.
    girdle = step(22.8, 19.4, d) * step(0.40, 0.55, t) * step(0.88, 0.78, t)
    colour = mix(colour, (252, 186, 144), 0.60 * girdle)
    colour = mix(colour, (238, 138, 108), 0.60 * step(2.2, 0.4, np.hypot((d - 21.4) / 1.2, h + 6.2)))
    # The skin takes on the clear cream of the fin only at its very end, so that no edge shows where the flesh stops.
    colour = mix(colour, (255, 230, 204), 0.45 * step(82.5, 86.0, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """A smooth dome without a trace of eyes: cream at the snout, ochre on the crown where the brain lies under thin
    bone, and the gills as a soft red blush under the cheek."""
    head = ramp(k, [0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0],
                [(232, 196, 148), (234, 198, 150), (246, 212, 166), (255, 228, 186), (255, 230, 192), (255, 234, 202), (255, 238, 215), (255, 240, 222)])
    crown = step(4.5, 9.0, d) * step(18.5, 14.5, d) * step(2.7, 1.5, k)
    head = mix(head, (222, 166, 106), 0.52 * crown * (0.80 + 0.30 * noise(d * 0.4, t * 9, 2)))
    head = mix(head, (255, 236, 204), 0.55 * step(4.6, 0.5, d))
    head = mix(head, (246, 190, 142), 0.42 * step(6.0, 2.0, np.hypot((d - 10.5) * 0.9, (h - 1.6) * 1.5)))    # temple
    # One pale fold runs across the nape, where the head ends and the muscles begin.
    head = mix(head, (246, 204, 166), 0.50 * step(1.2, 0.2, np.abs(d - 15.9)) * step(2.2, 1.2, k))
    head *= (1 + 0.035 * (noise(d * 0.6, t * 13, 3) - 0.5))[..., None]

    sides = step(0.93, 0.80, t)     # on the level throat a height says nothing about the place
    # The gills: strongest at the front of the cover, breaking up softly towards its edges.
    away = np.hypot((d - 11.6) / 4.6, (h + 3.2) / 4.2) + 0.25 * (noise(d * 0.6, h * 0.6, 27) - 0.5)
    head = mix(head, (255, 178, 162), 0.66 * step(1.45, 0.35, away) * sides)
    head = mix(head, (250, 150, 144), 0.58 * step(0.85, 0.10, away) * sides)
    # The rear half of the cover is thin and ochre, with a pale free edge.
    head = mix(head, (250, 194, 150), 0.42 * step(1.1, 0.3, np.hypot((d - 16.0) / 2.6, (h + 2.8) / 4.6)) * sides)
    edge = (ring > GILL_RING - 0.17) * (k > 1.7) * step(5.1, 4.2, k)
    head = mix(head, (255, 242, 216), 0.60 * edge * step(1.7, 2.6, k))

    # The nostril: a small pale flap with a soft shadow behind it. Anything darker or rounder would be taken for an eye.
    head = mix(head, (255, 244, 222), 0.40 * (np.abs(d - 3.5) < 0.62) * (np.abs(h - 0.6) < 0.55))
    head = mix(head, (236, 192, 142), 0.40 * (np.abs(d - 4.5) < 0.42) * (np.abs(h - 0.3) < 0.80))
    # The fold of the snout over the mouth.
    cleft = mouth(np.minimum(d, MOUTH_CORNER))
    front = d < MOUTH_CORNER + 0.6
    head = mix(head, (244, 184, 146), 0.42 * front * (h > cleft + 0.45) * (h < cleft + 1.0))
    return mix(head, (214, 132, 108), 0.55 * front * (h < cleft + 0.42) * (h > cleft - 0.7))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(255, 222, 182), (255, 226, 190), (255, 232, 202), (255, 236, 210), (255, 238, 216)])
    colour = mix(colour, (246, 200, 164), 0.50 * step(2.6, 1.9, d))      # the front of the lip looks into the light
    return mix(colour, (222, 146, 120), 0.45 * (k < 1.15))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.35, 0.70, 1.0], [(248, 142, 132), (250, 156, 146), (250, 190, 174), (255, 222, 206)])


THIN = 0.0019   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    twig &= m.gap > 5.0 / DENSITY
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.03, front=0):
    """Outline of a fin with soft rays: slightly scalloped between them, but not along the front edge."""
    dip = np.where((m.cell < front) | (m.cell >= m.count - 1 - front) & (front == 1), 0, dip)
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


# Clear fins cannot be drawn see-through. They take the cream of the body at the root, then a cool glassy white.
def soft(m, strength=1.0, branch=0.55, first=0):
    colour = ramp(m.along, [0.0, 0.16, 0.42, 1.0], [(255, 230, 198), (255, 234, 212), (238, 236, 236), (220, 228, 238)]) * strength
    colour = mix(colour, np.asarray((198, 206, 222)) * strength, 0.34 * np.sin(np.pi * np.clip(m.across, 0, 1)) * step(0.15, 0.50, m.along))
    return rays_of(m, colour, np.asarray((255, 252, 250)) * strength, 0.80, branch=branch, first=first)


def paint_dorsal(m):
    return soft(m, branch=0.60, first=1), cut(m, front=1)


def paint_anal(m):
    return soft(m, branch=0.60, first=1), cut(m, front=1)


def paint_pectoral(m):
    """It faces upwards and gets more light than the flank."""
    return soft(m, 0.72), cut(m, 0.04)


def paint_pelvic(m):
    return soft(m, 0.72), cut(m, 0.04)


def paint_caudal(m):
    outer = np.abs(m.position * 2 - 1)
    colour = soft(m, branch=0.45)
    # the cream of the root reaches far into the fin
    colour = mix(colour, (255, 236, 204), 0.80 * step(0.58, 0.12, m.along))
    return mix(colour, (250, 240, 226), 0.55 * step(0.86, 0.97, outer)), cut(m, 0.025, front=1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (222, 138, 122)), ("gills", (250, 182, 152)), ("snout", (250, 214, 176))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # It never rests: even where it lingers, a slow wave runs through the long body and the paired fins feel their way.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 1.4, 0), ("rear", 3.6, 50), ("tail", 5.4, 105), ("caudal_fin", 6.5, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-3 + 9 * animkit.sine(phase, 3, l)), s * (2 + 9 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 5 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.007 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: nearly two beats a second, an even wave that begins at the shoulders.
    swim = animkit.Clip(0.56, 18)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 7.0, 45), ("tail", 11.0, 105), ("caudal_fin", 13.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 6, 0))
    swim.hold("dorsal_fin_1", "rotation", (-4, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.5, 45), ("tail", 17.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-6, sign * 32, sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (-12, sign * 18, 0))
    dart.hold("dorsal_fin_1", "rotation", (-22, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.006, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = -float(y(-1.5)) + 7.7 * U + 0.003     # brings the widest point of the flank down to the ground
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.045 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (-6, s * (30 - 5 * max(0.0, curl(phase))), s * 8))
        flop.hold(f"pelvic_{side}", "rotation", (-8, sign * 16, 0))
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
