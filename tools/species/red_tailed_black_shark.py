"""Red-tailed black shark (Epalzeorhynchos bicolor): model, texture and animations.

    python tools/species/red_tailed_black_shark.py            writes the three asset files
    python tools/species/red_tailed_black_shark.py --layout   writes a texture that shows the layout instead

A carp fish, no shark: an adult of 12 cm total length at real size, 16 units to the block, so 1.92 units from
the snout to the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in
percent of the total length, as measured from a photograph of a living fish exactly from the side and from the
drawing of Hugh M. Smith, who described the species; the belly is at y = 0.2. The back rises in one arch to the dorsal fin,
where the body is 22 % deep and 13 % wide; the belly is much flatter. The black ends at 77 %, cut off as with a knife. The
dorsal fin begins at 35 %, well before the pelvic fins, and its tip stands 24 % above the snout, as high as the body is deep.
Two pairs of barbels: one at the tip of the snout, one at the corners of the mouth, which lies below.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_tailed_black_shark"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent, so a texel is 0.3 mm of fish
EYE_DENSITY = 330
SNOUT = 0.2 + 10.5 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.90, -2.45, 1.80),
    (1.6, 2.65, -3.45, 3.05),
    (4.2, 4.40, -4.45, 4.05),
    (8.0, 6.10, -5.45, 4.95),
    (12.4, 7.75, -6.55, 5.60),
    (16.5, 9.15, -7.70, 6.00),
    (22.6, 10.90, -9.30, 6.45),
    (28.0, 11.75, -10.20, 6.65),
    (35.0, 11.95, -10.50, 6.55),
    (43.0, 10.95, -10.00, 6.10),
    (50.0, 9.05, -9.15, 5.40),
    (57.5, 6.95, -7.90, 4.50),
    (64.0, 5.70, -6.40, 3.55),
    (69.0, 5.10, -5.45, 2.85),
    (76.0, 5.00, -5.25, 1.95),
    (80.0, 5.20, -5.45, 1.40),
])
MOUTH_CORNER = 4.2
JOINTS = (57.5, 69.0, 76.0)       # body | rear | tail | caudal fin; the base of the dorsal fin ends at the first
AXIS = -0.12                      # height of the middle of the tail
RED_FROM = 77.0                   # here the black ends
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. An upright oval, a little more than half as wide as deep:
# seven facets a side, each looking a clearly different way, the last one nearly level.
BODY_SHAPE = [(0.35, 0.030), (0.69, 0.125), (0.92, 0.290), (1.00, 0.52), (0.90, 0.76), (0.58, 0.945)]
REAR_SHAPE = [(0.36, 0.036), (0.69, 0.140), (0.91, 0.305), (1.00, 0.52), (0.89, 0.74), (0.55, 0.925)]
TAIL_SHAPE = [(0.60, 0.070), (0.60, 0.070), (0.96, 0.300), (1.00, 0.52), (0.72, 0.89), (0.72, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.003, 0.010, 0.012, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return -1.60 - d * 1.70 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.88 * w, y(b + 0.42 * (m - b)), z(d)), (0.56 * w, y(b + 0.08 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.024, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.94, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.030), (0.77, 0.100), (0.96, 0.230), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek_at = 12.4
    cheek = section([cheek_at, cheek_at, cheek_at, cheek_at, cheek_at, 12.0, 10.8, 9.6], [(0.37, 0.028), (0.71, 0.095), (0.93, 0.205), (1.0, 0.66), (0.89, 0.84), (0.57, 0.960)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 8.0
    eye = section([at, at, at, at, at, 7.8, 7.2, 6.6], [(0.39, 0.028), (0.73, 0.095), (0.95, 0.21), (1.0, 0.7), (0.90, 0.85), (0.57, 0.965)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek_at - MOUTH_CORNER)
    gill = section([14.8, 14.8, 15.0, 15.8, 17.4, 16.9, 14.8, 12.8], [(0.36, 0.030), (0.70, 0.120), (0.91, 0.270), (1.0, 0.57), (0.92, 0.79), (0.59, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.99
    fork[:, 2] += np.array([3.0, 3.3, 3.3, 3.6, 3.6, 3.3, 3.3, 3.0]) * U
    return [
        snout(0.0, [(0.45, 0.06), (0.82, 0.26), (1.00, 0.62)]),
        snout(1.6, [(0.44, 0.05), (0.80, 0.20), (1.00, 0.52)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([23.0, 23.0, 23.0, 23.4, 24.2, 23.8, 22.0, 20.4], BODY_SHAPE),
        section(29.0, BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(47.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 12, 13
EYE = dict(d=7.7, h=1.95, radius=2.05 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.24    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (330, 2), "eye": (446, 2), "jaw": (484, 2), "mouth": (486, 46), "gills": (496, 46), "barbel": (446, 60),
          "dorsal": (2, 160), "anal": (141, 160), "pectoral": (218, 160), "pelvic": (304, 160)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 35.0, 57.2
ANAL_START, ANAL_END = 58.2, 66.6


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # High like a shark's: the front edge bends back into the pointed tip, the rear edge is hollow, and the last rays reach far
    # beyond the base and lie down on the back.
    bases = np.concatenate([[DORSAL_START, 35.9, 36.9], np.linspace(38.8, DORSAL_END, 8)])
    dorsal = between(bases, [(40.0, 17.9), (45.8, 22.4), (51.6, 24.8), (52.5, 22.6), (53.4, 19.6), (54.8, 16.6), (56.6, 13.9), (58.7, 11.5), (61.0, 9.5), (63.4, 7.9), (66.0, 6.6)])
    bases = np.concatenate([[ANAL_START, 58.9, 59.6], np.linspace(60.7, ANAL_END, 6)])
    anal = between(bases, [(63.0, -12.3), (67.4, -15.4), (71.0, -16.8), (71.4, -14.9), (71.4, -12.8), (71.3, -10.8), (71.4, -9.0), (71.7, -7.5), (72.4, -6.3)], down=True)

    # Tail fin: deeply forked into two pointed lobes.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.12, 0.33, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [86.2, 87.0, 90.2, 94.0, 97.0, 99.2, 100.0, 98.4])
    wide = np.interp(np.abs(spread), share, [0, 1.1, 3.5, 6.4, 9.2, 11.8, 13.4, 13.7])
    caudal = [(((77.4 + 1.0 * (1 - abs(t))) * U, y(AXIS + 4.7 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):  # long, with a rounded tip
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [6.4, 8.8, 11.8, 14.2, 15.8, 16.0, 14.2]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -9, 6]))
        base = np.array([0.3 * t, 1.3 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(12.6, 2.9), (15.4, 2.9), (15.6, 1.4), (14.8, -0.8), (13.0, -2.8), (10.6, -4.2), (7.8, -4.6)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.4, -1.4, 7), pelvic_tips)]
    more = dict(pad=0.012, embed=0.028)
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7, 10], **more),
        "anal": Fin(anal, [0, 2, 4, 8], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.012, embed=0.018),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], pad=0.012, embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.30 * U, y(-5.9), z(17.2)])
PECTORAL_ALONG = unit([0.58, -0.40, 0.71])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 0.75, -0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0 * U, y(-9.3), z(38.2)])
PELVIC_ALONG = unit([0.38, -0.50, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.45, -0.60]), PELVIC_ALONG))

# The right barbels, one hanging from the tip of the snout and one from the corner of the mouth: length, distance from
# the middle, height, and the width there.
BARBELS = {
    "snout": [(0.9, 2.2, -0.5, 0.85), (-0.1, 3.1, -2.2, 0.75), (0.5, 3.4, -4.6, 0.36)],
    "corner": [(3.7, 3.7, -2.9, 0.85), (4.3, 4.7, -4.8, 0.75), (5.8, 5.2, -7.0, 0.36)],
}


def add_barbel(mesh, name, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as from above and in front."""
    points = np.array([(x * U, y(h), z(d)) for d, x, h, _ in BARBELS[name]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.66, 0.25, 0.70])
    left, middle, rows = LAYOUT["barbel"][0] + 2, LAYOUT["barbel"][1] + 4 + 9 * (name == "corner"), []
    for i in stations:
        half = BARBELS[name][i][3] / 2 * U * wide
        rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, middle + 2.5 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, d) in zip(rows, rows[1:]):
        quad = [a, c, d, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0.7)), 0))
    body = model.bone("body", "root", (0, float(y(0.7)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-3.3)), float(z(4.5))))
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

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.001 if j == WIDEST else 0.003, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.022 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 3, 4, 5, 7]     # the corners that stand out: a sleeve that cuts them off would show the red inside of the tail
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.008, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(1.3, 0.80, tongue=0.001, deep=0.60), jaw_ring(4.5, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-2.6), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)
    for side in (1, -1):
        for name in BARBELS:
            add_barbel(body, name, side, mirrored=side < 0)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    for side in (1, -1):    # from afar one face is enough for a barbel, a little wider
        for name in BARBELS:
            add_barbel(model.far["body"], name, side, mirrored=True, stations=(0, 2), wide=1.4)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.004), circle(0.80, 0.015)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.010)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the flank is
# painted far lighter than the back, and both look black. No part is really black: form needs room below it.

# From the back to the belly, by the share of the girth: a slate-blue sheen on the shoulders, brown-black below.
GIRTH = [0.00, 0.07, 0.15, 0.24, 0.34, 0.46, 0.60, 0.76, 0.90, 1.00]
PLATE = (GIRTH, [(35, 38, 45), (38, 42, 50), (42, 47, 55), (52, 58, 67), (66, 72, 81), (69, 73, 80), (67, 67, 73), (65, 62, 65), (64, 60, 61), (64, 59, 59)])
NET = (GIRTH, [(23, 24, 29), (25, 27, 32), (28, 31, 37), (34, 37, 44), (41, 45, 52), (43, 45, 51), (42, 41, 46), (42, 40, 42), (45, 42, 43), (52, 48, 48)])
RED, ORANGE = (255, 78, 34), (255, 134, 52)
LATERAL_LINE = ([17.0, 21.0, 28.0, 37.0, 46.0, 57.0, 68.0, 76.0, 80.0],
                [2.2, 1.4, 0.7, 0.3, 0.1, 0.0, -0.1, -0.12, -0.12])
FIRST_SCALE = 17.0                              # where the columns of scales are counted from
COLUMNS = ((18, 8), (17, 7))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([17, 35, 57, 69, 76], [2.45, 2.75, 2.35, 1.80, 1.65])   # distance of the rows of scales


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

    plate, net = ramp(t, *PLATE), ramp(t, *NET)
    # Velvet: broad soft patches turn from slate blue to brown, single scales gleam or stay dull.
    plate = mix(plate, plate * (1.12, 0.99, 0.88), 0.70 * step(0.42, 0.75, noise(d / 9, t * 4, 8)))
    plate = mix(plate, plate * (0.90, 1.04, 1.16), 0.70 * step(0.45, 0.75, noise(d / 8 + 7, t * 4, 9)) * step(0.7, 0.4, t))
    plate *= (1 + 0.10 * (chance - 0.5))[..., None]
    gleam = step(0.20, 0.55, u) * step(0.62, 0.30, v) * step(0.04, 0.12, t) * step(0.92, 0.70, t)
    plate *= (1 + 0.12 * gleam * (0.5 + chance))[..., None]
    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.45 * step(0.30, 0.05, u))
    colour = mix(plate, net, np.interp(t, [0.0, 0.10, 0.60, 0.85, 1.0], [0.22, 0.40, 0.40, 0.25, 0.08]) * edge)
    # lateral line: one fine pale dash to a scale
    pore = (np.abs(row * np.interp(d, *ROW) * 4) < 0.6) & (j == 0) & (rim > 2) & (rim < 5) & (d > 19) & (d < 75.5)
    colour = mix(colour, (112, 116, 122), 0.40 * pore)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.94, 0.98, 1.03, 1.05, 1.0, 0.96, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    colour *= np.interp(d, [17, 30, 58, 77], [1.03, 1.05, 0.98, 0.86])[..., None]     # darkest where the red begins
    # now and then a darker spot stands behind the gill cover, above the pectoral fin
    colour = mix(colour, (24, 24, 29), 0.55 * step(1.15, 0.65, np.hypot((d - 20.6) / 1.9, (h - 0.6) / 2.2)))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.12 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.15 * (t > 0.980) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.42 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    # The tail: black and red meet in one sharp upright line, that only follows the last scales a little.
    border = RED_FROM + 0.30 * (np.floor(row) % 2)
    root = ramp(t, [0.0, 0.2, 0.5, 0.8, 1.0], [(160, 38, 17), (180, 46, 20), (210, 62, 27), (204, 58, 26), (188, 50, 22)])
    colour = np.where((d > border)[..., None], root * (0.90 + 0.10 * step(0.0, 1.4, d - border))[..., None], colour)
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: slate black, a little paler and browner on cheek and throat."""
    head = ramp(k + 0.30 * (noise(d * 0.6, t * 13, 2) - 0.5), [0.0, 1.0, 2.0, 2.7, 3.2, 3.7, 4.0, 5.0, 7.0],
                [(35, 38, 45), (39, 43, 50), (49, 54, 62), (61, 67, 76), (69, 75, 83), (69, 73, 79), (68, 69, 74), (67, 64, 67), (66, 61, 61)])
    head *= (1 + 0.12 * (noise(d * 1.1, t * 26, 3) - 0.5))[..., None]
    # The blunt front looks straight ahead and gets more light than the sides of the snout.
    head *= np.interp(d, [0.0, 1.0, 3.0], [0.74, 0.90, 1.0])[..., None]

    sides = step(0.80, 0.72, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [-5.6, -4.8, -3.4, -1.2, 1.2, 4.4]
    lengths = [9.4, 10.9, 12.0, 12.6, 12.7, 12.3]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.2)
    cheek = ~behind & (d > 5.0) & (h < 1)
    fade = step(5.4, 3.8, h)
    head *= (1 - cheek * sides * 0.20 * step(1.1, 0.1, crease))[..., None]
    head = mix(head, (106, 114, 122), 0.55 * fade * behind * sides * step(0.15, 0.5, crease) * step(2.0, 0.8, crease))
    head = mix(head, (36, 37, 42), 0.72 * sides * (crease < 0.17) * step(4.9, 3.8, h))
    head = mix(head, (100, 104, 112), 0.35 * sides * step(1.9, 0.6, np.hypot((d - 9.3) / 1.4, h + 2.6)))   # the full cheek below the eye
    # seam between gill cover and the bone below it, the paler skin along the free edge
    seam, _ = paintkit.polyline_distance(d, h, [(12.0, -4.0), (14.0, -5.1), (16.2, -5.0)])
    head = mix(head, (42, 41, 45), 0.55 * (seam < 0.15) * sides)
    head = mix(head, (112, 118, 126), 0.60 * (ring > GILL_RING - 0.14) * (k > 2.8) * (k < 5.6))
    head = mix(head, (36, 37, 42), 0.60 * (np.abs(ring - GILL_RING + 0.19) < 0.034) * (k > 2.8) * (k < 5.6))

    # The upper lip hangs over the mouth and is fringed: short pale threads with dark gaps between them, below a fold.
    cleft = mouth(d)
    height = np.interp(d, [0, 4.4], [1.05, 0.85])
    lip = (h > cleft - 0.6) & (d < 4.8) & (h < cleft + height)
    thread = np.mgrid[0:HEIGHT, 0:WIDTH][1] % 2 == 0
    head = np.where(lip[..., None], np.where((thread | (h > cleft + 0.62 * height))[..., None], (94, 90, 92), (80, 76, 79)), head)
    fold = (d < 5.2) & ~lip & (h > cleft) & (h < cleft + height + 0.28)
    head = mix(head, (40, 41, 46), 0.50 * fold)
    # the nostril: a dark hole with a raised pale flap of skin behind it
    head = mix(head, (98, 106, 113), 0.60 * (np.hypot((d - 4.75) / 0.50, (h - 3.0) / 0.62) < 1))
    return mix(head, (22, 22, 27), 0.85 * (np.hypot((d - 4.05) / 0.45, (h - 2.85) / 0.45) < 1))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(80, 76, 78), (77, 73, 75), (71, 68, 71), (86, 80, 79), (90, 83, 80)])
    colour = mix(colour, (46, 43, 46), 0.45 * (np.abs(k - 2.0) < 0.12) * (d > 1.8))
    colour = mix(colour, (58, 54, 56), 0.85 * step(2.1, 1.5, d))      # the front of the lip looks into the light
    return mix(colour, (40, 36, 40), 0.60 * (k < 1.12))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(52, 55, 61), (36, 38, 44), (62, 65, 70)])


def paint_eye(attrs):
    """A black pupil in a hair-thin ring of pale gold, a wide slate-dark iris around it and one small highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.95], [(74, 79, 86), (56, 60, 67), (42, 45, 52), (34, 37, 43)])
    colour = np.where((radius < 0.65)[..., None], ramp(b, [-0.6, 0.0, 0.6], [(238, 214, 150), (226, 206, 156), (196, 184, 148)]), colour)
    colour = np.where((radius < 0.54)[..., None], (9, 9, 13), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(104, 110, 117), (98, 104, 112), (82, 89, 97), (56, 62, 70), (45, 50, 57)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (26, 27, 32), 0.65 * (radius > 0.92) * (radius <= 1.04))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (232, 238, 240), colour)


THIN = 0.0026   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# The upright fins stand in the poorest light and are painted as light as the flank; the paired ones get far more of it.
DARK = [(54, 58, 66), (62, 67, 75), (60, 64, 71), (54, 57, 63)]
RAY = (30, 31, 36)
WHITE = (226, 232, 238)


def tipped(m, colour, ray, reach):
    """The thin white tip of a fin, spreading a little way down its rear edge from the ray that ends in it."""
    place = m.cell + m.across
    return mix(colour, WHITE, 0.85 * (m.along > 1 - reach * step(1.6, 0.2, np.abs(place - ray))) * (np.abs(place - ray) < 1.4))


def paint_dorsal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], DARK)
    colour *= (1 + 0.12 * (noise(m.position * 16, m.along * 5, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, 0.72, branch=0.58, first=2)
    colour = mix(colour, (34, 36, 42), 0.75 * ((m.ray < 0.0050) & (m.cell + m.across < 2.4)))       # the strong front edge
    colour = mix(colour, (92, 99, 108), 0.45 * (m.along > 0.955) * (m.cell > 2))                    # a fine paler hem behind
    return tipped(m, colour, 2.0, 0.085), cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], DARK)
    colour = rays_of(m, colour, RAY, 0.68, branch=0.60, first=2)
    colour = mix(colour, (34, 36, 42), 0.70 * ((m.ray < 0.0050) & (m.cell + m.across < 2.4)))
    return tipped(m, colour, 2.0, 0.060), cut(m)


def paint_pectoral(m):
    """Dusky and a little clear on the fish: paler outwards, with fine dark rays, black along the front edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(40, 43, 49), (54, 58, 64), (70, 74, 80), (80, 84, 89)])
    colour = rays_of(m, colour, (38, 40, 46), 0.55, branch=0.60, first=1)
    return mix(colour, (32, 34, 40), 0.75 * ((m.ray < 0.0050) & (m.cell + m.across < 0.5))), cut(m, 0.014)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(38, 41, 47), (47, 50, 57), (46, 49, 55), (40, 42, 48)])
    colour = rays_of(m, colour, (24, 25, 30), 0.62, branch=0.60, first=1)
    return colour, cut(m, 0.018)


def paint_caudal(m):
    """Bright red at the root, orange-red outwards, with fine darker rays."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(250, 62, 28), RED, (255, 104, 42), ORANGE])
    colour = mix(colour, (255, 146, 60), 0.35 * step(0.45, 0.05, outer) * step(0.3, 0.8, m.along))
    colour = mix(colour, (236, 52, 26), 0.45 * step(0.86, 0.97, outer))
    return rays_of(m, colour, (210, 44, 22), 0.45, branch=0.50), cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (50, 38, 41)), ("gills", (24, 23, 27))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # what bled beyond the flesh of the tail would stand around it as a rim
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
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


def pressed(along, across, to_along, to_across):
    """The rotation of a right fin's bone that turns its plane from (along, across) to the other directions."""
    def frame(a, b):
        a = unit(a)
        b = unit(np.asarray(b, float) - a * np.dot(a, b))
        return np.stack([a, b, np.cross(a, b)], axis=1)
    m = frame(to_along, to_across) @ frame(along, across).T
    # GeckoLib turns about Z, Y and X in this order and takes X and Y the other way round
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def press(clip, share=1.0, only=("pectoral", "pelvic")):
    """Lays the paired fins back against the body, by a share of the way."""
    folded = {"pectoral": pressed(PECTORAL_ALONG, PECTORAL_ACROSS, (0.10, 0.12, 0.98), (-0.05, 1.0, 0.1)),
              "pelvic": pressed(PELVIC_ALONG, PELVIC_ACROSS, (0.02, 0.06, 1.0), (0.90, 0.44, 0.0))}
    for name in only:
        x, y_, z_ = (share * angle for angle in folded[name])
        clip.hold(f"{name}_right", "rotation", (x, y_, z_)).hold(f"{name}_left", "rotation", (x, -y_, -z_))


def animations():
    clips = {}

    # Hovering: strokes of the pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 9 * animkit.sine(phase, 3, l)), s * (2 + 8 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The front stays stiff, the tail stalk swings.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.7, 0), ("rear", 6.0, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
    press(swim, 0.35, only=("pelvic",))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    press(dart)
    fold_dorsal(dart, 24, 0.012)
    dart.hold("anal_fin", "position", (0, 0.025, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -(0.2 + 11.2 * U - 6.65 * U) + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    press(flop, 0.75)
    fold_dorsal(flop, 10, 0.0)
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
