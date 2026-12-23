"""Congo blind barb (Caecobarbus geertsii): model, texture and animations.

    python tools/species/congo_blind_barb.py            writes the three asset files
    python tools/species/congo_blind_barb.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent
of the total length. Outline, fins and scales are measured on an exact side drawing, the colours are those
of eight real fish photographed from the side; the belly is at y = 0.2.

A small barb without eyes and without pigment. What colours it is blood: the gills shine purplish red
through their cover, and a thin red vessel runs along the lateral line. Everything else is a pale pink that
only lives by soft shifts of hue, so nothing here is painted in plain white or in grey.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "congo_blind_barb"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.28
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent, so a texel is 0.2 mm of fish
SNOUT = 0.2 + 6.9 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.45, -1.20, 1.85),
    (2.2, 2.95, -2.90, 3.45),
    (6.5, 4.35, -4.15, 4.60),
    (10.0, 5.90, -4.70, 5.15),
    (14.0, 8.30, -5.10, 5.65),
    (18.0, 10.70, -5.55, 6.00),
    (22.0, 12.50, -6.05, 6.25),
    (28.0, 14.25, -6.75, 6.40),
    (35.5, 15.30, -6.90, 6.20),
    (43.0, 13.80, -6.60, 5.55),
    (50.0, 11.50, -6.10, 4.65),
    (58.0, 10.00, -4.50, 3.60),
    (67.0, 8.80, -2.35, 2.55),
    (74.0, 8.35, -1.90, 1.85),
    (80.0, 8.80, -2.60, 1.45),
    (84.0, 9.40, -3.30, 1.20),
])
MOUTH_CORNER = 6.5
JOINTS = (50.0, 67.0, 80.0)       # body | rear | tail | caudal fin; the dorsal fin ends just before the first
AXIS = 3.1                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.44, 0.050), (0.82, 0.215), (1.00, 0.53), (0.84, 0.80), (0.45, 0.960)]
REAR_SHAPE = [(0.46, 0.055), (0.81, 0.220), (1.00, 0.52), (0.82, 0.78), (0.44, 0.950)]
TAIL_SHAPE = [(0.50, 0.060), (0.82, 0.230), (1.00, 0.51), (0.82, 0.77), (0.46, 0.940)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.008, 0.012, 0.009, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return -0.45 - d * 2.35 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.38 * (m - b)), z(d)), (0.50 * w, y(b + 0.06 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.2 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** np.interp(d, [0.0, 1.5], [1.0, 2.0])   # the very front stays upright
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0007, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.94, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.50, 0.050), (0.93, 0.300), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([14.0, 14.0, 14.2, 14.6, 13.8, 12.4, 11.4], [(0.46, 0.045), (0.83, 0.215), (1.0, 0.58), (0.86, 0.84), (0.46, 0.970)])
    gill = section([18.6, 18.6, 19.6, 21.9, 20.6, 17.0, 14.6], [(0.45, 0.050), (0.83, 0.225), (1.0, 0.58), (0.87, 0.84), (0.46, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.02
    fork[:, 2] += np.array([2.8, 3.8, 4.8, 5.4, 4.8, 3.8, 2.8]) * U
    return [
        snout(0.0, [(0.55, 0.13), (0.98, 0.50)]),
        snout(2.2, [(0.52, 0.09), (0.96, 0.46)]),
        corner,
        cheek,
        gill,
        shoulder,
        section([28.0, 28.0, 28.0, 28.5, 28.0, 26.5, 25.5], BODY_SHAPE),
        section(35.5, BODY_SHAPE),
        section(43.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 9, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (358, 2), "jaw": (456, 2), "mouth": (490, 2), "gills": (500, 2), "barbel": (456, 60),
          "dorsal": (2, 150), "anal": (96, 150), "pectoral": (176, 150), "pelvic": (290, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 35.3, 48.6
ANAL_START, ANAL_END = 54.6, 63.8


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # High and triangular: the short first rays lean on the longest, from whose tip the edge falls in a hollow curve.
    bases = np.concatenate([[DORSAL_START, 36.3], np.linspace(37.3, DORSAL_END, 8)])
    dorsal = between(bases, [(41.0, 21.6), (47.0, 25.5), (52.7, 27.6), (51.7, 25.0), (51.1, 22.3), (50.9, 19.8), (51.3, 17.5), (52.1, 15.5), (53.2, 13.7), (54.6, 12.2)])
    bases = np.concatenate([[ANAL_START, 55.4], np.linspace(56.2, ANAL_END, 7)])
    anal = between(bases, [(59.0, -9.8), (63.6, -12.9), (67.4, -14.1), (67.0, -11.8), (66.9, -9.6), (67.1, -7.6), (67.6, -5.8), (68.3, -4.2), (69.2, -2.9)], down=True)

    # Tail fin: deeply forked, both lobes pointed, the upper one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.12, 0.30, 0.50, 0.68, 0.84, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [90.6, 90.9, 92.0, 93.9, 96.1, 98.0, 99.8, 99.4])
    high = np.interp(np.abs(spread), share, [0, 1.5, 3.8, 6.4, 8.9, 11.2, 13.1, 13.5])
    low = np.interp(np.abs(spread), share, [0, 1.8, 4.4, 7.5, 10.4, 13.0, 14.9, 15.3])
    caudal = [(((80.6 + 1.2 * (1 - abs(t))) * U, y(AXIS + 5.5 * t)), (d * U, y(AXIS + (-b if t < 0 else a)))) for t, d, a, b in zip(spread, far, high, low)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = [(15.6, 5.4), (18.6, 5.2), (18.2, 3.6), (17.0, 2.0), (15.2, 0.4), (13.0, -1.0), (10.6, -2.1), (8.0, -2.7), (5.4, -2.8)]
    pectoral = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.5, -1.5, 9), pectoral_tips)]
    pelvic_tips = [(13.0, 3.8), (15.4, 3.2), (15.0, 1.5), (13.7, -0.3), (11.5, -1.9), (9.0, -3.1), (6.4, -3.5)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.3, -1.3, 7), pelvic_tips)]
    more = dict(pad=0.008, embed=0.020)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 9], **more),
        "anal": Fin(anal, [0, 2, 8], **more),
        "caudal": Fin(caudal, [0, 3, 9, 15, 18], pad=0.008, embed=0.034),
        "pectoral": Fin(pectoral, [0, 3, 8], pad=0.008, embed=0.030),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.0 * U, y(-3.4), z(21.6)])
PECTORAL_ALONG = unit([0.42, 0.02, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 0.74, -0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5 * U, y(-6.1), z(36.6)])
PELVIC_ALONG = unit([0.28, -0.50, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.50, -0.55]), PELVIC_ALONG))

# The right barbels: length, distance from the middle, height, and width at each station. The front pair springs
# from the upper lip, the longer hind pair from the corner of the mouth and hangs below the throat.
FRONT_BARBEL = [(4.4, 4.0, -1.5, 0.95), (10.4, 5.9, -2.6, 0.50)]
HIND_BARBEL = [(5.9, 4.3, -2.8, 1.35), (9.4, 5.2, -5.6, 1.15), (14.2, 5.6, -6.9, 0.60)]


def add_barbel(mesh, stations, side, mirrored, wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as from above and in front."""
    points = np.array([(x * U, y(h), z(d)) for d, x, h, _ in stations])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.62, 0.70, 0.35])
    left, middle, rows = LAYOUT["barbel"][0] + 2, LAYOUT["barbel"][1] + 4, []
    for i, station in enumerate(stations):
        half = station[3] / 2 * U * wide
        rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, middle + 2.5 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, d) in zip(rows, rows[1:]):
        quad = [a, c, d, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(3.5)), 0))
    body = model.bone("body", "root", (0, float(y(3.5)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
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

    def patch(name):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)]

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.0007 if j == WIDEST else 0.002, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))],
                     patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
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
    for index, mesh, chosen in ((FIRST_REAR, rear, (0, 2, 3, 4, 6)), (FIRST_TAIL, tail, (0, 2, 3, 4, 6)), (FIRST_CAUDAL, caudal, (0, 2, 3, 4, 6))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.014 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                mesh.add([(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] + corner for i, j in corners], inside=centre, island="skin",
                         attrs=[(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], mirrored=True)

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.005, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0007, z(d)), *below], d)
    chin = Loft([jaw_ring(1.9, 0.90, tongue=0.0007, deep=0.62), jaw_ring(6.8, 1.012) - (0, 0.001, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.5), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    for side in (1, -1):
        add_barbel(body, HIND_BARBEL, side, mirrored=side < 0)
        add_barbel(body, FRONT_BARBEL, side, mirrored=True)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=[], keep=("caudal",), without=("jaw",), tolerance=0.0145)
    for side in (1, -1):    # from afar one face is enough for the long barbel, a little wider
        add_barbel(model.far["body"], HIND_BARBEL[::2], side, mirrored=True, wide=1.3)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the share of the girth: the scales themselves, and the net of their edges.
PLATE = ([0.00, 0.10, 0.22, 0.30, 0.40, 0.58, 0.72, 0.86, 1.00],
         [(206, 152, 152), (212, 158, 158), (228, 176, 177), (246, 198, 198), (255, 213, 212), (255, 215, 213), (255, 222, 218), (255, 232, 225), (255, 238, 230)])
NET = ([0.00, 0.10, 0.22, 0.30, 0.40, 0.58, 0.72, 0.86, 1.00],
       [(182, 126, 130), (186, 130, 134), (200, 142, 148), (218, 158, 164), (232, 172, 180), (236, 178, 184), (242, 194, 196), (248, 216, 211), (252, 230, 223)])
LATERAL_LINE = ([18.0, 22.0, 27.0, 35.0, 50.0, 66.0, 86.0],
                [6.4, 5.4, 4.6, 4.0, 3.6, 3.4, 3.1])
FIRST_SCALE = 18.0                              # where the columns of scales are counted from
COLUMNS = ((16, 10), (12, 8))                   # scales along it and their length in texels, shorter towards the tail
ROW = ([18, 36, 50, 67, 80], [2.5, 2.75, 2.35, 1.75, 1.7])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * U * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.where(place < COLUMNS[0][0], COLUMNS[0][1], COLUMNS[1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    above = -row * np.interp(d, *ROW)           # height over the lateral line, measured round the body

    plate, net = ramp(t, *PLATE), ramp(t, *NET)
    # Thin flesh lets the light through: warm and yellowish towards the tail, bluish over the body cavity.
    warm = step(58, 84, d) * step(0.10, 0.40, t)
    plate, net = mix(plate, (255, 222, 208), 0.45 * warm), mix(net, (240, 190, 172), 0.45 * warm)
    cavity = step(1.0, 0.25, np.hypot((d - 35) / 15, (t - 0.74) / 0.17))
    plate, net = mix(plate, (236, 218, 238), 0.50 * cavity), mix(net, (216, 178, 206), 0.50 * cavity)
    # Blood under the skin: a rosier flank in soft clouds round the lateral line and behind the gills.
    rose = step(6.5, 0.5, np.abs(above)) * (0.45 + 0.55 * noise(d * 0.16, t * 5, 8)) * step(86, 60, d)
    rose = np.maximum(rose, 0.95 * step(9.5, 1.0, np.hypot(d - 22.0, (h - 0.5) * 0.75)))
    plate = mix(plate, (250, 176, 184), 0.46 * rose)
    # Every scale has a slightly different sheen and a small light before its rear edge.
    plate *= (1 + 0.045 * (chance - 0.5))[..., None]
    plate = mix(plate, (255, 244, 242), 0.30 * step(0.20, 0.60, u) * step(0.60, 0.20, v) * step(0.10, 0.28, t))

    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.50 * step(0.24, 0.04, u))
    strength = np.interp(t, [0.0, 0.30, 0.60, 0.80, 0.94], [0.62, 0.70, 0.62, 0.42, 0.15])
    colour = mix(plate, net, strength * edge)

    # The silvery band over the lateral line. Behind the dorsal fin the segments of the muscle show in it as short bright bars.
    start = step(21, 30, d)
    band = np.exp(-((above - 1.5) / 0.95) ** 2) * start
    bars = 0.5 + 0.5 * np.sin(2 * np.pi * (d + 0.55 * np.abs(above)) / 1.9)
    colour = mix(colour, (255, 243, 247), band * (0.72 + 0.20 * bars * step(44, 56, d)))
    under = np.exp(-((above + 1.5) / 0.8) ** 2) * step(46, 60, d)
    colour = mix(colour, (255, 246, 244), under * (0.20 + 0.40 * bars))
    # The line itself: a thin vessel, purplish red, a little stronger in front and at every pore.
    line = step(0.40, 0.14, np.abs(above)) * step(19.5, 23, d) * step(85, 78, d)
    colour = mix(colour, (212, 98, 126), line * np.interp(d, [22, 40, 80], [0.74, 0.66, 0.52]) * (0.66 + 0.34 * (rim < 5)))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.34, 0.60, 0.78, 0.90, 1.0], [0.95, 0.98, 1.0, 1.0, 1.0, 0.975, 0.96, 0.99])[..., None]
    colour *= (1 + 0.035 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # rosy skin where the fins stand on the body
    colour = mix(colour, (232, 140, 146), 0.55 * step(0.055, 0.0, t) * step(DORSAL_START - 1, DORSAL_START + 1, d) * step(DORSAL_END + 1, DORSAL_END - 1, d))
    colour = mix(colour, (246, 168, 168), 0.55 * step(0.94, 1.0, t) * step(ANAL_START - 1, ANAL_START + 1, d) * step(ANAL_END + 1, ANAL_END - 1, d))
    colour = mix(colour, (242, 146, 154), 0.60 * step(2.6, 0.8, np.hypot(d - 22.6, h + 3.4)))
    # shadow behind the gill cover
    colour = mix(colour, (190, 92, 112), 0.55 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.3) * (k < 5.2))
    # The scales run out on the root of the tail fin, whose colour they take on.
    ends = FIRST_CAUDAL + 0.35 + 0.35 * paintkit.cell_random(j, 7, 19)
    colour = mix(colour, (255, 216, 212), 0.80 * step(ends, ends + 0.25, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales or eyes: a whitish snout, a crown through which the brain and the blood shine
    warm, and the gills as a deep purplish red under their thin cover."""
    head = ramp(k, [0.0, 1.0, 2.0, 2.6, 3.0, 4.0, 5.0, 6.0],
                [(214, 164, 158), (222, 173, 167), (243, 197, 193), (255, 214, 210), (255, 220, 215), (255, 236, 230), (255, 240, 234), (255, 242, 236)])
    head = mix(head, (255, 236, 230), 0.45 * step(8.0, 1.0, d) * step(0.5, 2.0, k))
    crown = step(8.5, 14.0, d) * step(2.7, 1.2, k)
    head = mix(head, (208, 138, 128), 0.42 * crown * (0.65 + 0.35 * noise(d * 0.5, t * 14, 2)))
    head *= (1 + 0.04 * (noise(d * 0.6, t * 13, 3) - 0.5))[..., None]

    sides = step(0.90, 0.80, t)     # on the level throat a height says nothing about the place
    # Where other barbs have their eye the skin only sinks in a little.
    dimple = step(1.0, 0.1, np.hypot((d - 8.0) / 2.0, (h - 1.5) / 1.6))
    head = mix(head, (238, 172, 176), 0.42 * dimple)
    head = mix(head, (255, 242, 238), 0.55 * step(0.8, 0.0, np.abs(np.hypot((d - 8.0) / 2.0, (h - 1.5) / 1.6) - 1.25)) * (h < 1.0))

    # The preopercle, its crease and the gill cover behind it.
    heights = [-5.0, -4.0, -2.0, 0.5, 3.5, 6.5]
    lengths = [11.2, 13.0, 14.3, 14.7, 14.2, 13.0]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = d > np.interp(h, heights, lengths)
    # The gills shine through: deepest in the middle of the cover, breaking up softly towards its edges.
    away = np.hypot((d - 17.9) / 3.7, (h - 1.4) / 5.2) + 0.22 * (noise(d * 0.7, h * 0.7, 27) - 0.5)
    glow = step(1.15, 0.25, away) * sides
    head = mix(head, (240, 128, 146), 0.62 * step(1.95, 0.6, away) * sides * step(1.0, 2.2, k))
    head = mix(head, (206, 76, 114), 0.74 * glow * np.where(behind, 1.0, 0.45))
    # the filaments as faint darker streaks along the arches
    arch = 0.5 + 0.5 * np.sin(2 * np.pi * (d - 0.035 * (h - 1.0) ** 2) / 1.25)
    head = mix(head, (172, 48, 88), 0.32 * glow * arch * behind)
    head = mix(head, (255, 214, 212), 0.42 * behind * sides * step(0.15, 0.45, crease) * step(1.3, 0.6, crease) * step(7.0, 5.0, h))
    head = mix(head, (222, 126, 140), 0.55 * sides * (crease < 0.20) * step(7.0, 5.0, h))
    # a soft light on the bulge of the cover
    head = mix(head, (255, 206, 210), 0.38 * step(1.0, 0.2, np.hypot((d - 18.6) / 1.2, (h - 3.4) / 1.8)))
    # thin skin along the free edge of the cover
    head = mix(head, (255, 224, 222), 0.72 * (ring > GILL_RING - 0.13) * (k > 1.7) * (k < 5.0))
    head = mix(head, (184, 80, 104), 0.45 * (np.abs(ring - GILL_RING + 0.17) < 0.032) * (k > 1.7) * (k < 5.0))

    # The upper lip above the mouth with a fold over it, the nostril.
    cleft = mouth(d)
    lip = (h > cleft - 0.6) & (d < 7.0) & (h < cleft + 0.95)
    head = mix(head, (255, 204, 200), 0.65 * lip)
    fold = (d < 7.2) & ~lip & (h > cleft) & (h < cleft + 1.22)
    head = mix(head, (226, 150, 152), 0.55 * fold)
    head = mix(head, (196, 104, 114), 0.62 * (d < 6.6) * (h > cleft - 0.8) * (h < cleft + 0.26))
    # Two small slits, kept faint: anything rounder or darker here would be taken for an eye.
    return mix(head, (222, 158, 156), 0.60 * (np.abs(d - 3.9) < 0.17) * (np.abs(h - 2.0) < 0.62))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(255, 208, 204), (255, 220, 216), (255, 230, 226), (255, 238, 232), (255, 240, 234)])
    colour = mix(colour, (232, 164, 164), 0.40 * (np.abs(k - 1.9) < 0.12) * (d > 2.6))
    colour = mix(colour, (226, 156, 156), 0.55 * step(2.8, 2.1, d))      # the front of the lip looks into the light
    return mix(colour, (196, 108, 118), 0.45 * (k < 1.12))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(250, 186, 184), (255, 212, 208), (255, 234, 228)])


THIN = 0.0017   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022, front=0):
    """Outline of a fin with soft rays: slightly scalloped between them, but not along the front edge."""
    dip = np.where((m.cell < front) | (m.cell >= m.count - 1 - front) & (front == 1), 0, dip)
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


# Clear fins cannot be drawn see-through. They get the rose of the body at the root, then a pale, cool glassy tone.
def clear(m, strength=1.0):
    colour = ramp(m.along, [0.0, 0.18, 0.45, 1.0], [(255, 172, 174), (255, 202, 203), (252, 224, 227), (240, 232, 240)])
    return colour * strength


RAY = (255, 248, 246)
SHADE = (228, 188, 198)


def soft(m, strength=1.0, branch=0.55, first=1):
    """Clear membrane, a little darker between the rays than on them."""
    colour = clear(m, strength)
    colour = mix(colour, np.asarray(SHADE) * strength, 0.30 * np.sin(np.pi * np.clip(m.across, 0, 1)) * step(0.10, 0.40, m.along))
    colour = rays_of(m, colour, np.asarray(RAY) * strength, 0.75, branch=branch, first=first)
    front = (m.ray < 0.0032) & (m.cell + m.across < first + 0.3)       # the strong front edge
    return mix(colour, np.asarray((250, 214, 210)) * strength, 0.70 * front)


def paint_dorsal(m):
    return soft(m, branch=0.62, first=2), cut(m, front=2)


def paint_anal(m):
    return soft(m, branch=0.60, first=2), cut(m, front=2)


def paint_pectoral(m):
    """It faces upwards and gets more light than the flank."""
    return soft(m, 0.70), cut(m, 0.03)


def paint_pelvic(m):
    return soft(m, 0.68), cut(m, 0.03)


def paint_caudal(m):
    outer = np.abs(m.position * 2 - 1)
    colour = soft(m, branch=0.50, first=0)
    colour = mix(colour, (255, 236, 234), 0.60 * step(0.86, 0.97, outer))
    # blood in the root, fading out along the middle rays
    return mix(colour, (242, 150, 156), 0.45 * step(0.42, 0.10, m.along) * step(0.75, 0.10, outer)), cut(m, 0.02, front=1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (222, 134, 140)), ("gills", (244, 148, 166))):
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

    # Hovering in the dark: calm strokes of the pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 9 * animkit.sine(phase, 3, l)), s * (2 + 9 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: 1.25 beats a second, a calm wave with the front nearly still.
    swim = animkit.Clip(0.8, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 5 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 5, 0))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 20, sign * 22))
        dart.hold(f"pelvic_{side}", "rotation", (-16, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.012, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = -float(y(3.5)) + 6.4 * U + 0.005     # brings the widest point of the flank down to the ground
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.065 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (20 - 5 * max(0.0, curl(phase))), s * 22))
        flop.hold(f"pelvic_{side}", "rotation", (-10, sign * 8, 0))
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
