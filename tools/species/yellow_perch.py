"""Yellow perch (Perca flavescens): model, texture and animations.

    python tools/species/yellow_perch.py            writes the three asset files
    python tools/species/yellow_perch.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to
the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` over the middle of the
snout are given in percent of the total length, as measured from photographs of living fish exactly from
the side; the belly is at y = 0.2. The body is 24.5 % deep and 14.5 % wide, the scales end at 84 %.

It is slimmer than its European sister, with a longer and more pointed head, a thinner tail stalk and a
nape that rises steeply behind a flat forehead. Its flanks are golden, the bars reach further down and end
in points, the lower fins are yellow to orange instead of red, and the first dorsal fin lacks the black blotch.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellow_perch"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
TEXELS = 4.5                # to the percent: one is 0.45 mm of fish
DENSITY = TEXELS / U
EYE_DENSITY = 6.5 / U
AXIS_Y = 0.2 + 11.0 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return AXIS_Y + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.95, -2.05, 1.60),
    (2.4, 2.75, -3.35, 2.95),
    (6.2, 4.60, -4.75, 4.35),
    (10.0, 6.30, -6.00, 5.25),
    (13.5, 7.60, -7.10, 5.90),
    (17.0, 8.80, -8.30, 6.40),
    (20.0, 10.10, -9.20, 6.80),
    (23.5, 12.00, -10.00, 7.10),
    (27.5, 13.20, -10.60, 7.25),
    (31.0, 13.60, -10.90, 7.25),
    (38.0, 13.40, -11.00, 7.10),
    (48.0, 12.20, -10.80, 6.40),
    (57.0, 10.10, -10.10, 5.35),
    (66.0, 7.00, -8.20, 4.00),
    (71.0, 5.10, -6.50, 3.10),
    (75.0, 3.95, -5.40, 2.45),
    (79.0, 3.40, -4.65, 1.95),
    (82.5, 3.50, -4.60, 1.60),
    (87.0, 4.20, -5.10, 1.20),
])
MOUTH_CORNER = 6.2
JOINTS = (57.0, 75.0, 82.5)       # body | rear | tail | caudal fin
AXIS = -0.6                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.38, 0.035), (0.72, 0.140), (0.94, 0.300), (1.00, 0.49), (0.88, 0.72), (0.51, 0.935)]
REAR_SHAPE = [(0.42, 0.045), (0.76, 0.160), (0.96, 0.320), (1.00, 0.50), (0.89, 0.71), (0.54, 0.920)]
TAIL_SHAPE = [(0.50, 0.060), (0.80, 0.180), (0.97, 0.335), (1.00, 0.51), (0.90, 0.71), (0.58, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.016, 0.026, 0.026, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return -0.60 - np.asarray(d) * 2.00 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.84 * w, y(b + 0.40 * (m - b)), z(d)), (0.48 * w, y(b + 0.07 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.030, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.97, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.020), (0.75, 0.075), (0.95, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    at = 13.5
    cheek = section([at, at, at, at, at, 13.1, 11.6, 10.4], [(0.40, 0.025), (0.74, 0.085), (0.95, 0.190), (1.0, 0.640), (0.86, 0.835), (0.50, 0.960)])
    at = 20.2
    cover = section([at, at, at, at, at, 19.6, 17.2, 14.8], [(0.39, 0.030), (0.73, 0.110), (0.95, 0.250), (1.0, 0.560), (0.88, 0.790), (0.51, 0.945)])
    gill = section([26.6, 26.6, 26.8, 27.4, 28.0, 26.4, 22.6, 18.8], [(0.38, 0.035), (0.72, 0.140), (0.94, 0.300), (1.0, 0.52), (0.88, 0.755), (0.51, 0.940)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.98
    fork[:, 2] += np.array([2.2, 2.7, 3.3, 3.8, 3.8, 3.3, 2.7, 2.2]) * U
    return [
        snout(0.0, [(0.45, 0.06), (0.82, 0.28), (1.00, 0.64)]),
        snout(2.4, [(0.42, 0.04), (0.78, 0.17), (0.98, 0.48)]),
        corner,
        cheek,
        cover,
        gill,
        shoulder,
        section([37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 36.5, 35.0], BODY_SHAPE),
        section(47.5, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(66.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 11, 12
EYE = dict(d=9.0, h=1.70, long=2.35 * U, tall=2.25 * U)
SOCKET = 1.18    # the raised rim of the socket ends here, the eye itself at 1

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 2), "dorsal_1": (2, 158), "dorsal_2": (156, 158), "anal": (252, 158), "pectoral": (322, 158),
          "pelvic": (324, 210), "eye": (460, 132), "jaw": (462, 176), "mouth": (462, 210), "gills": (472, 210)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit

# Bases and tips of the rays of the fins on the midline.
SPINE_BASES = np.concatenate([[27.3, 28.6], np.linspace(30.6, 55.2, 12)])
SPINE_TIPS = [(28.8, 18.2), (31.8, 22.2), (35.4, 24.0), (38.8, 24.4), (41.8, 23.8), (44.6, 22.8), (47.2, 21.6), (49.5, 20.2), (51.6, 18.8), (53.4, 17.3), (55.0, 15.8), (56.3, 14.4), (57.3, 13.0), (58.0, 11.7)]
SOFT_BASES = np.concatenate([[58.8, 59.6], np.linspace(60.8, 74.8, 13)])
SOFT_TIPS = [(61.4, 14.2), (64.0, 17.6), (65.8, 18.2), (67.3, 17.7), (68.6, 16.8), (69.9, 15.7), (71.1, 14.5), (72.2, 13.2), (73.2, 11.9), (74.1, 10.6), (75.0, 9.3), (75.8, 8.1), (76.5, 6.9), (77.1, 5.8), (77.6, 4.8)]
ANAL_BASES = np.concatenate([[62.0, 62.8], np.linspace(63.8, 71.2, 8)])
ANAL_TIPS = [(65.2, -13.4), (68.4, -16.2), (70.8, -17.4), (72.2, -17.0), (73.0, -15.8), (73.5, -14.4), (73.9, -13.0), (74.2, -11.5), (74.5, -10.0), (74.8, -8.5)]


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # Tail fin: clearly forked, both lobes a little rounded.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0]
    far = np.interp(np.abs(spread), share, [94.8, 95.4, 96.9, 98.6, 99.8, 100.0, 98.2])
    wide = np.interp(np.abs(spread), share, [0, 2.3, 5.0, 7.8, 10.5, 11.8, 12.3])
    caudal = [(((82.8 + 0.8 * (1 - abs(t))) * U, y(AXIS + 3.5 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [7.2, 9.6, 11.8, 13.0, 13.2, 12.4, 10.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -6, 14]))
        base = np.array([0.0, 1.5 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.6, 4.0), (12.4, 4.1), (13.4, 2.7), (13.2, 0.6), (12.1, -1.6), (10.2, -3.4), (7.6, -4.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.2, -1.2, 7), pelvic_tips)]
    more = dict(pad=0.016, embed=0.050)
    return {
        "dorsal_1": Fin(between(SPINE_BASES, SPINE_TIPS), [0, 2, 5, 9, 13], **more),
        "dorsal_2": Fin(between(SOFT_BASES, SOFT_TIPS), [0, 2, 7, 14], **more),
        "anal": Fin(between(ANAL_BASES, ANAL_TIPS, down=True), [0, 2, 4, 9], **more),
        "caudal": Fin(caudal, [0, 3, 9, 15, 18], pad=0.016, embed=0.070),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.016, embed=0.060),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.35 * U, y(-4.4), z(29.2)])
PECTORAL_ALONG = unit([0.52, -0.20, 0.82])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 0.92, -0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7 * U, y(-10.1), z(31.4)])
PELVIC_ALONG = unit([0.32, -0.50, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.50, -0.60]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER + 0.3))))
    parts = fins()
    # The dorsal fins fold towards their lowest corner, so that no part of the base ever leaves the back.
    model.bone("dorsal_fin_1", "body", (0, float(parts["dorsal_1"].low[1]), float(z(SPINE_BASES[0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(parts["dorsal_2"].low[1]), float(z(SOFT_BASES[0]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_BASES[0]))), float(z(ANAL_BASES[0]))))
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
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.001 if j == WIDEST else 0.003, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))], patch("mouth"), inside=(0, y(9), z(2)), island="mouth")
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
        inner = (ring - centre) * (0.72, 0.92, 1) + centre - (0, 0, 0.030 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 3, 4, 5, 7]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own.
    def jaw_ring(d, scale=1.0, tongue=0.012, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.1, 0.96, tongue=0.001, deep=0.90), jaw_ring(MOUTH_CORNER + 0.3, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.5), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0.6) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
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
    eye_corner = np.array(LAYOUT["eye"]) + np.ceil(np.array([EYE["long"], EYE["tall"]]) * SOCKET * EYE_DENSITY)

    def circle(share, height):
        points = []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = share * np.cos(angle), share * np.sin(angle)
            long, tall = a * EYE["long"], b * EYE["tall"]
            points.append((spot + long * back + tall * up + height * normal, eye_corner + EYE_DENSITY * np.array([long, -tall]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.010), circle(0.72, 0.022)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.10, 0.016)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the share of the girth.
SKIN = ([0.00, 0.09, 0.18, 0.28, 0.40, 0.54, 0.66, 0.77, 0.87, 1.00],
        [(70, 70, 26), (84, 82, 30), (106, 100, 34), (178, 158, 46), (236, 206, 58), (248, 216, 64), (252, 222, 80), (255, 226, 100), (255, 235, 154), (251, 244, 214)])
INK = ([0.0, 0.2, 0.4, 0.6, 0.8], [(28, 30, 13), (38, 40, 16), (58, 58, 20), (84, 80, 26), (120, 110, 40)])
# Dark bars: where they cross the back, half their width there, how far down the girth they reach, how
# far they lean towards the tail on the way down, strength.
BARS = [(28.6, 2.0, 0.60, 2.0, 0.86), (38.6, 2.5, 0.74, 0.8, 0.96), (48.8, 2.4, 0.76, 0.6, 0.96), (59.0, 2.4, 0.75, 1.0, 0.95),
        (67.6, 2.0, 0.73, 1.0, 0.92), (75.0, 1.7, 0.72, 0.6, 0.90), (81.6, 1.6, 0.74, 0.4, 0.82)]
SADDLES = [(33.6, 1.1, 0.20), (43.8, 1.2, 0.22), (54.0, 1.3, 0.26), (63.4, 1.0, 0.22), (71.4, 0.9, 0.20)]     # short dark patches between them
LATERAL_LINE = ([20.0, 27.0, 35.0, 45.0, 55.0, 65.0, 75.0, 86.0], [6.0, 6.2, 6.6, 6.0, 4.6, 2.5, 0.2, -0.6])
FIRST_SCALE = 18.0                              # where the columns of scales are counted from
COLUMNS = ((36, 5), (34, 4))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([20, 40, 60, 73, 84], [1.22, 1.22, 1.12, 1.00, 0.95])   # distance of the rows of scales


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
    numbers of row and column. Their columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * TEXELS)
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


def bars(d, t, chance):
    """Strength 0..1 of the dark bars: broad on the back, ending in a point low on the flank. Their
    edges are ragged, as single scales take one colour or the other."""
    d = d + 1.5 * (noise(d * 0.30, t * 9, 3) - 0.5) + 1.1 * (chance - 0.5)
    found = np.zeros(np.shape(d))
    for at, half, reach, slant, strength in BARS:
        width = half * np.clip(1 - np.clip(t / reach, 0, None) ** 2.4, 0, 1)
        found = np.maximum(found, strength * step(-0.25, 0.30, width - np.abs(d - at - slant * t)) * step(reach, reach - 0.06, t))
    for at, half, reach in SADDLES:
        width = half * np.clip(1 - np.clip(t / reach, 0, None) ** 2, 0, 1)
        found = np.maximum(found, 0.62 * step(-0.3, 0.3, width - np.abs(d - at)) * step(reach, reach - 0.05, t))
    return found


def specks(d, h, seed, cell=0.85):
    """Fine dark dots of one or two texels, one to a cell at most."""
    i, j = np.floor(d / cell), np.floor(h / cell)
    x, v = (0.15 + 0.7 * paintkit.cell_random(i, j, seed + n) for n in (0, 1))
    return (np.hypot(d / cell - i - x, h / cell - j - v) < 0.22 / cell) & (paintkit.cell_random(i, j, seed + 2) > 0.45)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - AXIS_Y) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    dark = bars(d, t, chance)
    colour = ramp(t, *SKIN)
    colour = mix(colour, (176, 186, 58), 0.30 * step(0.45, 0.75, noise(d * 0.13, t * 4, 9)) * step(0.62, 0.40, t))      # a greenish shimmer above
    colour *= (1 + 0.11 * (chance - 0.5) * step(0.95, 0.7, t) + 0.08 * (noise(d * 0.16, t * 5, 1) - 0.5))[..., None]
    colour = mix(colour, ramp(t, *INK), 0.30 * (chance > 0.66) * step(0.42, 0.20, t))        # single dark scales on the back
    colour = mix(colour, ramp(t, *INK), np.interp(t, [0.0, 0.12, 0.45, 0.62, 0.76], [0.72, 0.86, 0.84, 0.72, 0.40]) * dark)
    # Scales: a golden glint before the rear edge of each, and a fine olive line at that edge.
    glint = step(0.15, 0.45, u) * step(0.50, 0.24, v) * step(0.90, 0.6, t)
    colour = mix(colour, mix(colour, (255, 244, 140), 0.5), (0.42 - 0.24 * dark) * glint)
    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.5 * step(0.30, 0.05, u))
    colour = mix(colour, colour * (0.66, 0.66, 0.50), np.interp(t, [0.0, 0.3, 0.6, 0.8, 0.92], [0.62, 0.62, 0.44, 0.24, 0.0]) * edge)
    # lateral line: one pale dash to each of its scales, with a darker one below
    pore = (j == 0) & (d > 28) & (d < 84)
    colour = mix(colour, (255, 240, 160), 0.34 * pore * (v < 0.18) * (rim > 1.2) * (rim < 4.2) * (1 - 0.5 * dark))
    colour = mix(colour, (96, 88, 34), 0.26 * pore * (v >= 0.18) * (v < 0.38) * (1 - dark))
    # soft form, the same on both sides
    colour *= np.interp(t, [0.0, 0.08, 0.26, 0.48, 0.70, 0.84, 1.0], [0.90, 1.0, 1.03, 1.0, 0.97, 0.94, 0.98])[..., None]
    # dark roots of the dorsal fins, shadow behind the gill cover, amber skin at the root of the pectoral fin
    on_back = ((d > 27) & (d < 55.5)) | ((d > 58.5) & (d < 75.2))
    colour *= (1 - 0.24 * (t < 0.028) * on_back - 0.12 * (t > 0.975) * (d > 61.8) * (d < 71.6))[..., None]
    colour *= (1 - 0.34 * step(GILL_RING + 1.12, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 6.4))[..., None]
    colour = mix(colour, (240, 180, 70), 0.60 * step(1.1, 0.7, np.hypot((d - 29.8) / 1.5, (h + 4.4) / 2.0)))
    # The scales run out on the root of the tail fin with a ragged edge, whose colour they take on.
    ends = FIRST_CAUDAL + 0.05 + 0.35 * paintkit.cell_random(j, 7, 19)
    colour = mix(colour, (160, 146, 52), 0.80 * step(ends, ends + 0.35, ring))
    # The nape has no gill cover to end at: there the scales set in one by one.
    nape = step(2.8, 2.4, k) * step(19.0, 22.5, d + 2.5 * (chance - 0.5))
    return np.where((ring <= GILL_RING)[..., None], mix(paint_head(h, d, k, ring, t), colour, nape), colour)


def paint_head(h, d, k, ring, t):
    """An olive crown, a cheek and a gill cover of glittering gold and green, a rosy white throat."""
    head = ramp(k, [0.0, 1.0, 2.0, 3.0, 3.6, 4.2, 5.0, 6.0, 7.0],
                [(66, 64, 28), (74, 72, 30), (90, 86, 34), (150, 136, 52), (222, 200, 78), (238, 212, 112), (246, 216, 160), (250, 232, 206), (250, 240, 222)])
    head *= (1 + 0.16 * (noise(d * 0.6, t * 16, 2) - 0.5))[..., None]
    head = mix(head, (104, 92, 46), 0.62 * step(8.5, 2.0, d) * (h > mouth(d)))              # dusky snout
    head = mix(head, (34, 36, 16), 0.34 * (noise(d * 1.5, t * 28, 8) > 0.60) * step(0.30, 0.16, t))
    # dark saddle across the nape, the first and faintest of the bars
    head = mix(head, (34, 36, 16), 0.45 * step(1.8, 0.8, np.abs(d - 20.0 - 3 * t)) * step(0.30, 0.14, t))
    sides = (k > 2.2) & (k < 6.2)

    # The edge of the preopercle, from behind the eye down and forwards under the cheek.
    heights = [-7.0, -6.0, -4.6, -2.6, 0.0, 2.6, 5.4]
    lengths = [11.0, 13.6, 15.8, 17.2, 17.8, 17.6, 17.0]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & sides
    fade = step(6.4, 4.6, h)
    grain = paintkit.cell_random(np.floor(d * TEXELS / 2), np.floor(h * TEXELS / 2), 12)
    patch = lambda at, height, long, tall: step(1.12, 0.72, np.hypot((d - at) / long, (h - height) / tall) + 0.5 * (noise(d * 0.8, h * 0.8, 15) - 0.5))
    # Cheek: the brightest gold of the fish, small scales on it.
    cheek = np.where(behind, 0.0, patch(14.0, -0.6, 3.6, 4.6)) * sides
    head = mix(head, (255, 226, 84), cheek * (0.56 + 0.30 * grain))
    small = np.floor(h * 1.15)
    net = np.hypot((d * 1.1 + 0.5 * (small % 2)) % 1 - 0.35, (h * 1.15) % 1 - 0.5)
    head *= (1 - 0.16 * cheek * step(0.42, 0.62, net))[..., None]
    head *= (1 - 0.14 * ~behind * sides * fade * step(1.3, 0.2, crease) * (d > 11))[..., None]
    # Gill cover: gold below, glittering green above, its bony ridge and pale rear edge.
    head = mix(head, (250, 218, 74), 0.74 * behind * step(5.6, 3.2, h) * step(-8.2, -5.4, h) * (0.72 + 0.28 * grain))
    head = mix(head, (208, 230, 78), behind * patch(22.6, -0.6, 4.2, 3.6) * (0.40 + 0.40 * grain))
    head = mix(head, (160, 206, 96), behind * patch(22.0, 3.2, 3.6, 1.3) * (0.24 + 0.34 * grain))
    head = mix(head, (240, 170, 130), 0.24 * behind * step(-5.6, -7.2, h))
    ridge, _ = paintkit.segment_distance(d, h, (18.6, 1.2), (26.8, 1.7))
    head = mix(head, (255, 240, 150), 0.50 * behind * (ridge < 0.22))
    head *= (1 - 0.18 * behind * (ridge > 0.22) * (ridge < 0.70) * (h < 1.4))[..., None]
    seam, _ = paintkit.segment_distance(d, h, (18.4, -2.6), (24.6, -5.0))                    # between the plates of the cover
    head *= (1 - 0.11 * behind * (seam < 0.20))[..., None]
    head = mix(head, (248, 216, 150), 0.42 * behind * fade * (crease > 0.16) * (crease < 0.85))     # smooth, rosy border
    head = mix(head, (120, 100, 42), 0.58 * (crease < 0.17) * sides * fade)
    # rays of the gill membrane on the throat
    head *= (1 - 0.09 * (k > 5.6) * (k < 6.8) * (d > 11) * (((h - 0.55 * d) * 0.9) % 1 < 0.3))[..., None]
    head = mix(head, (120, 96, 52), 0.30 * specks(d, h, 71) * (k >= 3.6) * (k < 6.0) * (d > 4) * (d < 17))
    # free edge of the gill cover: a dark line, then pale skin, a dusky spot at its spine
    head = mix(head, (255, 230, 130), 0.50 * (ring > GILL_RING - 0.12) * (k > 2.6) * (k < 6.2))
    head = mix(head, (120, 102, 42), 0.42 * (np.abs(ring - GILL_RING + 0.16) < 0.034) * (k > 2.6) * (k < 6.2))
    head = mix(head, (48, 50, 26), 0.66 * step(1.15, 0.75, np.hypot((d - 26.7) / 1.0, (h - 1.7) / 0.62)))
    # shade round the socket of the eye
    socket = np.hypot((d - EYE["d"]) / (EYE["long"] / U), (h - EYE["h"]) / (EYE["tall"] / U))
    head *= (1 - 0.20 * step(1.75, 1.15, socket))[..., None]

    # upper lip and the broad end of the upper jaw below the eye, two nostrils before the eye
    cleft = mouth(np.minimum(d, 7.6))
    upper = cleft + np.interp(d, [0.0, 2.0, 5.0, 6.6, 7.9], [0.7, 0.9, 1.75, 1.8, 0.7])
    lower = cleft - np.interp(d, [6.0, 6.8, 7.9], [0.3, 0.55, 0.1])
    maxilla = (d < 7.9) & (h > lower) & (h < upper) & (k > 1.5)
    head = mix(head, (212, 188, 108), 0.80 * maxilla)
    head = mix(head, (92, 78, 38), 0.62 * (d > 0.6) * (d < 8.1) * (k > 1.5) * ((np.abs(h - upper) < 0.15) | (np.abs(h - lower) < 0.15) * (d > 6.0)))
    head = mix(head, (70, 48, 32), 0.82 * (d < 6.3) * (h > cleft - 0.8) * (h < cleft + 0.24))
    for at, above in ((5.4, 3.05), (3.7, 2.45)):
        hole = np.hypot((d - at) / 0.42, (h - above) / 0.42)
        head = mix(head, (130, 118, 58), 0.40 * (hole >= 0.8) * (hole < 1.6))
        head = mix(head, (38, 34, 18), 0.72 * (hole < 0.8))
    return head


def paint_jaw(attrs):
    d, h, k = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - AXIS_Y) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(206, 184, 118), (232, 206, 146), (244, 218, 176), (248, 232, 208), (248, 238, 222)])
    colour = mix(colour, (130, 108, 58), 0.80 * step(3.0, 0.8, d) * step(6.0, 3.0, k))
    colour = mix(colour, (126, 100, 60), 0.32 * specks(d, h, 81) * (k < 3.2))
    return mix(colour, (96, 68, 44), 0.60 * (k < 1.10))


def paint_eye(attrs):
    """A dark olive bronze iris that turns yellow-green below, a fine golden ring round the pupil, one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.55, 0.0, 0.5, 0.95], [(206, 186, 66), (168, 146, 52), (112, 94, 38), (68, 58, 28), (44, 40, 22)])
    colour = mix(colour, (170, 178, 66), 0.40 * step(0.55, 0.85, np.abs(a)) * step(0.5, 0.1, np.abs(b)))
    colour = mix(colour, (48, 42, 22), 0.70 * (radius > 0.88))
    pupil = np.hypot((a + 0.04) / (0.47 + 0.05 * (a < 0)), b / 0.45)
    colour = np.where((pupil < 1.22)[..., None], (252, 216, 92), colour)
    colour = np.where((pupil < 1.0)[..., None], (12, 13, 16), colour)
    light = np.maximum(np.abs(a + 0.19), np.abs(b - 0.19)) < 0.085
    colour = np.where(light[..., None], (244, 246, 240), colour)
    rim = ramp(b, [-1.2, -0.4, 0.3, 0.8, 1.2], [(190, 166, 72), (150, 130, 56), (104, 92, 40), (76, 70, 30), (66, 64, 28)])
    return np.where((radius > 1.0)[..., None], rim, colour)


THIN = 0.60 / DENSITY   # half the thickness of a drawn ray


def paint_dorsal_1(m):
    """A smoky, almost clear membrane with a notched dark hem between strong yellowish spines; at most dusky at its rear end."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(150, 136, 64), (176, 166, 104), (170, 164, 118), (138, 132, 92)])
    colour *= (1 + 0.12 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.24 * step(0.14, 0.0, m.along))[..., None]
    dusk = step(0.72, 0.86, m.position) * step(0.70, 0.35, m.along)
    colour = mix(colour, (92, 86, 50), 0.42 * dusk + 0.42 * (m.cell == 0))
    fall = 1 - np.interp(m.position, [0.0, 0.2, 1.0], [0.34, 0.15, 0.12]) * np.clip(m.across, 0, 1) ** 0.8 * step(1.0, 0.86, m.across)
    colour = mix(colour, (72, 66, 38), 0.62 * (m.along > fall - 0.075))
    spine = m.ray < 1.15 * THIN
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(222, 194, 92), (206, 178, 88), (128, 112, 62)]), colour)
    return colour, m.inside & (m.along <= fall) | spine & (m.along <= 1.02)


def soft_fin(m, stops, ray, strength, branch=0.55, dip=0.03):
    """Rays over a membrane, split in two beyond `branch` of their length, and a slightly scalloped edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], stops)
    colour *= (1 + 0.09 * (noise(m.position * 34, m.along * 5, 8) - 0.5) - 0.18 * step(0.12, 0.0, m.along))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    colour = mix(colour, ray, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))
    return colour, m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal_2(m):
    colour, alpha = soft_fin(m, [(160, 146, 58), (196, 180, 76), (190, 176, 90), (142, 132, 74)], (106, 94, 40), 0.60)
    return mix(colour, (226, 200, 98), 0.80 * (m.ray < 1.1 * THIN) * (m.cell + m.across < 1.4)), alpha


def paint_anal(m):
    colour, alpha = soft_fin(m, [(250, 214, 104), (252, 190, 62), (246, 164, 48), (244, 194, 100)], (214, 124, 34), 0.52)
    return mix(colour, (255, 240, 196), 0.85 * (m.ray < 1.2 * THIN) * (m.cell + m.across < 1.4)), alpha


def paint_pelvic(m):
    """Orange, the strongest colour of the fish; it faces upwards and gets more light than the flank."""
    colour, alpha = soft_fin(m, [(204, 154, 72), (208, 126, 34), (204, 104, 22), (204, 130, 50)], (170, 78, 18), 0.50)
    return mix(colour, (214, 186, 128), 0.80 * (m.ray < 1.2 * THIN) * (m.cell + m.across < 0.4)), alpha


def paint_pectoral(m):
    """Amber, stronger at the root."""
    colour, alpha = soft_fin(m, [(214, 142, 44), (222, 164, 58), (224, 182, 82), (220, 190, 112)], (160, 112, 40), 0.55)
    return colour, alpha


def paint_caudal(m):
    """Olive yellow with dusky rays and a dusky hem."""
    colour, alpha = soft_fin(m, [(196, 178, 60), (218, 196, 66), (202, 180, 68), (146, 130, 60)], (102, 90, 38), 0.58, branch=0.45)
    colour = mix(colour, (214, 150, 48), 0.30 * step(0.35, 0.05, m.position) * step(0.2, 0.6, m.along))
    return mix(colour, (92, 84, 44), 0.40 * step(0.86, 1.0, m.along)), alpha


PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (140, 84, 70)), ("gills", (112, 70, 44))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 14 * animkit.sine(phase, 4, l)), s * 9 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * 5 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.028 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.1 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. The wave grows and lags towards the tail; the head yaws
    # against it only a little.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -2.1, 0), ("rear", 7.0, 55), ("tail", 10.5, 110), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (21 + 2 * animkit.sine(phase, 1, l)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 6, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.86, 1))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, spiny dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (27, sign * 15, sign * 6))
    dart.hold("dorsal_fin_1", "scale", (1, 0.42, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.82, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -(AXIS_Y - 7.25 * U) + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (30 - 6 * max(0.0, curl(phase))), s * 4))
        flop.hold(f"pelvic_{side}", "rotation", (27, sign * 15, sign * 6))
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
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        for part in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, corners.min(axis=0), corners.max(axis=0))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
