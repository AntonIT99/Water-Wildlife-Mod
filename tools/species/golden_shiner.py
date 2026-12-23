"""Golden shiner (Notemigonus crysoleucas): model, texture and animations.

    python tools/species/golden_shiner.py            writes the three asset files
    python tools/species/golden_shiner.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to
the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in
percent of the total length, as measured from a photograph of a living fish exactly from the side and
checked against a scientific plate; the belly is at y = 0.2. The body is 25 % deep but only 11 %
wide, the dorsal fin begins behind the pelvic fins, at 46 %, and the belly between pelvic and anal fin
is a sharp keel.

It swims in large shoals, so it gets few faces. They are spent on the round back and flank and on the
keel; scales, gill cover and lateral line are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "golden_shiner"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent, so a texel is 0.3 mm of fish
EYE_DENSITY = 270
SNOUT = 0.382


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.25, -1.15, 1.60),
    (3.3, 3.2, -3.5, 2.70),
    (6.0, 4.8, -5.2, 3.35),
    (11.0, 7.5, -7.1, 4.15),
    (14.5, 9.6, -8.0, 4.60),
    (18.0, 11.4, -8.6, 4.95),
    (22.0, 13.0, -9.1, 5.30),
    (27.0, 14.4, -9.4, 5.45),
    (32.0, 15.2, -9.5, 5.50),
    (37.0, 15.6, -9.5, 5.42),
    (42.0, 15.6, -9.3, 5.22),
    (45.5, 15.4, -9.0, 4.90),
    (51.0, 14.0, -8.3, 4.45),
    (57.0, 12.0, -7.3, 3.80),
    (65.0, 9.4, -5.3, 2.90),
    (72.0, 7.3, -3.5, 2.15),
    (76.0, 6.5, -2.9, 1.70),
    (80.5, 6.2, -2.8, 1.25),
    (84.0, 6.4, -3.0, 1.00),
])
MOUTH_CORNER = 3.3
JOINTS = (45.5, 72.5, 80.5)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = 1.7                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side keep so thin a fish
# from looking like a board under the game's one normal per face. The widest point lies low: what hangs
# below it gets no light from above, and there the fish is brightest.
BODY_SHAPE = [(0.32, 0.030), (0.62, 0.115), (0.84, 0.270), (1.00, 0.61), (0.955, 0.80), (0.61, 0.945)]
JOINT_SHAPE = [(0.32, 0.030), (0.62, 0.115), (0.84, 0.270), (1.00, 0.59), (0.88, 0.78), (0.47, 0.930)]
# behind the pelvic fins the flanks meet below in an edge
KEEL_SHAPE = [(0.34, 0.035), (0.64, 0.125), (0.85, 0.280), (1.00, 0.56), (0.80, 0.74), (0.38, 0.900)]
TAIL_SHAPE = [(0.60, 0.080), (0.60, 0.080), (0.96, 0.300), (1.00, 0.50), (0.76, 0.84), (0.76, 0.840)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.003, 0.010, 0.013, 0.009, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: tiny, at the very front and slanting upwards."""
    return 0.55 - d * 2.45 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.42 * (m - b)), z(d)), (0.50 * w, y(b + 0.10 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost ring back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.017, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.77, 0.075), (0.96, 0.190), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([11.0, 11.0, 11.0, 11.0, 11.0, 10.6, 9.0, 7.6], [(0.36, 0.022), (0.70, 0.085), (0.93, 0.195), (1.0, 0.70), (0.86, 0.85), (0.48, 0.96)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 6.2
    eye = section([at, at, at, at, at, 6.1, 5.6, 5.0], [(0.40, 0.02), (0.75, 0.08), (0.96, 0.2), (1.0, 0.7), (0.88, 0.84), (0.48, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (11.0 - MOUTH_CORNER)
    gill = section([16.6, 16.6, 16.8, 17.6, 18.8, 18.2, 15.4, 12.0], [(0.33, 0.028), (0.64, 0.110), (0.86, 0.255), (1.0, 0.59), (0.94, 0.79), (0.58, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.6, 3.0, 3.0, 3.5, 3.5, 3.0, 3.0, 2.6]) * U
    return [
        snout(0.0, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([27.0, 27.0, 27.0, 27.0, 27.0, 27.0, 26.0, 24.0], BODY_SHAPE),
        section(36.5, BODY_SHAPE),
        section(JOINTS[0], JOINT_SHAPE),
        section(57.0, KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 10, 11
EYE = dict(d=5.95, h=0.05, radius=2.55 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.26    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (346, 2), "eye": (434, 2), "jaw": (474, 2), "mouth": (474, 40), "gills": (484, 40),
          "dorsal": (2, 142), "anal": (86, 142), "pectoral": (176, 142), "pelvic": (244, 142)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 46.0, 58.0
ANAL_START, ANAL_END = 57.0, 72.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # High and triangular: two short rays lean on the longest, and the rear edge falls almost upright from its tip.
    bases = np.concatenate([[DORSAL_START, 46.9], np.linspace(48.0, DORSAL_END, 9)])
    dorsal = between(bases, [(50.4, 20.6), (54.6, 24.4), (57.9, 26.9), (59.4, 26.4), (60.1, 23.8), (60.2, 20.8), (60.3, 18.7), (60.5, 16.8), (60.8, 15.0), (61.2, 13.5), (61.7, 12.3)])
    # Long, with a hollow, sickle-shaped edge.
    bases = np.concatenate([[ANAL_START, 57.8], np.linspace(58.8, ANAL_END, 11)])
    anal = between(bases, [(59.6, -10.9), (62.2, -13.6), (65.0, -15.6), (66.6, -14.6), (67.4, -12.8), (68.2, -11.2), (69.1, -9.9), (70.1, -8.8), (71.1, -7.6), (72.1, -6.6), (73.0, -5.7), (73.9, -4.9), (74.8, -4.2)], down=True)

    # Tail fin: deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [90.6, 91.4, 93.4, 95.7, 97.7, 99.3, 100.2, 99.8])
    wide = np.interp(np.abs(spread), share, [0, 1.0, 2.8, 5.2, 7.5, 9.5, 10.8, 11.3])
    caudal = [(((81.0 + 0.8 * (1 - abs(t))) * U, y(AXIS + 3.9 * t)), (d * U, y(AXIS + np.sign(t) * w * (1.12 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.6, 6.4, 8.6, 10.6, 12.2, 12.8, 11.8]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -9, 3]))
        base = np.array([0.3 * t, 1.15 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(7.8, 2.5), (10.6, 2.5), (10.8, 1.2), (10.2, -0.2), (9.0, -1.5), (7.4, -2.5), (5.6, -3.0)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.25, -1.25, 7), pelvic_tips)]
    more = dict(pad=0.012, embed=0.028)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], **more),
        "anal": Fin(anal, [0, 2, 5, 12], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.012, embed=0.05),
        "pectoral": Fin(pectoral, [0, 4, 10], **more),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.35 * U, y(-5.4), z(19.6)])
PECTORAL_ALONG = unit([0.36, -0.13, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.75 * U, y(-8.9), z(40.0)])
PELVIC_ALONG = unit([0.28, -0.46, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(2.5)), 0))
    body = model.bone("body", "root", (0, float(y(2.5)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-2.3)), float(z(3.6))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), float(z(ANAL_START))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90, 1, 1) + (0, 0.002 if j == WIDEST else 0.004, 0) for p, j in zip(points, (k, k, k + 1, k + 1))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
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
        chosen = [0, 1, 3, 4, 5, 7] if index == FIRST_REAR else [0, 1, 4, 5, 7]     # fewer facets are enough where hardly anybody looks
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.010):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.97, tongue=0.001), jaw_ring(3.6, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.2), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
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
# The game halves the light on a flank that faces east or west, and half of a deep gold is a mustard
# brown. So the gold is painted light, close to what a highlight on it looks like, and the olive between
# the scales stays warm and never grey.

# The fish is dark above and bright below, against the light of the game, which falls from above. So the
# upper flank is painted much darker than it shall look and the lower one as light as a full gold can be.
# From the back to the belly, for each half: the scales themselves, and the net of their edges.
UPPER_PLATE = ([0.00, 0.06, 0.13, 0.22, 0.34], [(46, 46, 24), (54, 52, 26), (92, 80, 34), (170, 138, 46), (212, 170, 52)])
UPPER_NET = ([0.00, 0.06, 0.13, 0.22, 0.34], [(30, 32, 19), (31, 33, 19), (38, 37, 19), (48, 44, 20), (66, 55, 21)])
LOWER_PLATE = ([0.40, 0.60, 0.80, 1.00], [(255, 208, 48), (255, 211, 48), (255, 214, 54), (255, 218, 66)])
LOWER_NET = ([0.40, 0.60, 0.80, 1.00], [(220, 156, 32), (234, 172, 34), (244, 188, 40), (252, 204, 54)])
HALVES = ([17, 30, 45, 58, 70, 82], [2.6, 3.0, 2.6, 2.3, 1.3, 0.5])     # height at which the dark half ends
LATERAL_LINE = ([17.0, 20.0, 24.0, 29.0, 35.0, 41.0, 48.0, 56.0, 64.0, 72.0, 82.0],
                [3.4, 1.4, -0.7, -2.4, -3.3, -3.6, -3.2, -2.2, -0.7, 0.7, 1.5])
FIRST_SCALE = 15.0                              # where the columns of scales are counted from
COLUMNS = ((30, 6), (18, 5))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([18, 40, 57, 72, 82], [1.75, 1.85, 1.65, 1.25, 1.15])   # distance of the rows of scales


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

    border = np.interp(d, *HALVES)
    below = step(1.9, -1.3, h - border + 1.3 * (chance - 0.5))      # ends scale by scale, not in a line
    plate, net = mix(ramp(t, *UPPER_PLATE), ramp(t, *LOWER_PLATE), below), mix(ramp(t, *UPPER_NET), ramp(t, *LOWER_NET), below)
    plate *= (1 + 0.12 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    # Every scale carries a pale glint towards its rear edge; whole patches of the flank flash up.
    flash = np.interp(noise(d * 0.16, t * 4, 8) + 0.35 * (chance - 0.5), [0.30, 0.68], [0.25, 1.0])
    glint = flash * step(0.15, 0.45, u) * step(0.50, 0.26, v) * step(0.12, 0.30, t)
    plate = mix(plate, mix(np.zeros_like(plate) + (236, 200, 88), (255, 240, 122), below), (0.60 + 0.25 * below) * glint)
    # A dusky stripe just above the bright band, faint in front, joined and black on the stalk of the tail.
    stripe = np.exp(-(np.maximum(np.abs(h - border - 1.7) - 0.7, 0) / 0.8) ** 2) * np.interp(d, [18, 40, 54, 64, 71, 84], [0.0, 0.12, 0.40, 0.80, 0.96, 0.96])
    stripe *= np.interp(noise(d * 0.45, h * 0.6, 12) + 0.5 * (chance - 0.5), [0.15, 0.7], [0.6, 1.0]) ** np.interp(d, [58, 70], [1, 0.25])
    net = mix(net, (34, 32, 16), stripe)
    plate = mix(plate, (50, 45, 20), 0.95 * stripe)

    # In the dark half the edges are so broad that only a small golden centre stays free, below they are thin and weak.
    wide = np.maximum(np.where(rim <= 1.0, 1.0, 0.50 * (rim <= 2.0)), np.maximum(0.8 * step(0.30, 0.08, u), 0.8 * step(0.38, 0.52, v)))
    fine = np.maximum(0.55 * (rim <= 1.0), 0.20 * step(0.34, 0.05, u))
    colour = mix(plate, net, mix(0.88 * wide[..., None], fine[..., None], below))
    # lateral line: a slightly darker dash on each scale of its row
    on_line = (np.abs(row * np.interp(d, *ROW)) < 0.26) & (j == 0) & (d > 17) & (d < 82)
    colour = mix(colour, (186, 130, 28), 0.46 * on_line * (rim > 1.0) * (rim < 4.5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.88, 0.95, 1.0, 1.0, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * (t > 0.980) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the orange skin at the root of the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.18, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (255, 190, 70), 0.60 * step(1.1, 0.75, np.hypot((d - 19.8) / 1.5, (h + 5.4) / 1.9)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: a dark olive crown, a golden cheek and gill cover."""
    head = ramp(k + 0.30 * (noise(d * 0.6, t * 13, 2) - 0.5), [0.0, 1.0, 1.9, 2.55, 3.05, 3.5, 4.0, 5.2, 7.0],
                [(50, 50, 27), (56, 54, 28), (72, 66, 31), (128, 108, 38), (236, 190, 54), (255, 214, 66), (255, 222, 80), (255, 228, 104), (255, 234, 134)])
    head *= (1 + 0.08 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [-7.0, -6.1, -4.6, -2.4, 0.4, 3.8]
    lengths = [7.4, 9.0, 10.1, 10.7, 10.9, 10.7]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.6)
    cheek = ~behind & (d > 4.0) & (h < 2)
    head *= (1 + cheek * sides * (0.05 * step(2.6, 0.5, np.hypot(d - 8.3, h + 3.0)) - 0.14 * step(0.9, 0.1, crease)))[..., None]
    fade = step(5.0, 3.2, h)
    head = mix(head, (255, 248, 190), 0.66 * fade * behind * sides * step(0.15, 0.5, crease) * step(2.2, 0.8, crease))
    sheen = np.round(step(0.35, 0.75, noise(d * 0.55, h * 0.55, 4)) * 3) / 3
    head = mix(head, (250, 180, 36), 0.42 * fade * behind * (1 - sheen) * sides)
    # the dusky patch on the upper corner of the gill cover, and a shade behind the eye
    head = mix(head, (110, 96, 36), 0.62 * step(1.15, 0.55, np.hypot((d - 13.6) / 2.3, (h - 3.5) / 1.35)) * (0.6 + 0.4 * sheen))
    head = mix(head, (142, 116, 38), 0.70 * sides * (crease < 0.17) * step(4.6, 3.4, h))
    # seam between gill cover and the bone below it, pale skin along the free edge
    seam, _ = paintkit.polyline_distance(d, h, [(10.4, -4.7), (13.4, -6.3), (17.0, -6.2)])
    head = mix(head, (178, 142, 50), 0.50 * (seam < 0.15) * sides)
    head = mix(head, (255, 222, 126), 0.60 * (ring > GILL_RING - 0.11) * (k > 3.0) * (k < 6.7))
    head = mix(head, (150, 120, 44), 0.55 * (np.abs(ring - GILL_RING + 0.14) < 0.028) * (k > 3.0) * (k < 6.4))

    # Lips around the tiny slanting mouth, a nostril in front of the eye.
    cleft = mouth(d)
    lip = (h > cleft - 0.6) & (d < 3.6) & (h < cleft + np.interp(d, [0, 3.6], [1.0, 0.45]))
    head = mix(head, (186, 150, 56), 0.60 * lip)
    head = mix(head, (70, 62, 30), 0.88 * step(4.0, 0.8, d))     # the dark tip of the snout
    head = mix(head, (62, 48, 26), 0.80 * (d < 3.2) * (h > cleft - 0.8) * (h < cleft + 0.27))
    return mix(head, (40, 38, 20), 0.80 * (np.abs(d - 2.75) < 0.27) * (np.abs(h - 1.9) < 0.27))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(170, 134, 50), (214, 170, 58), (246, 202, 74), (255, 220, 98), (255, 230, 124)])
    colour = mix(colour, (84, 70, 32), 0.85 * step(3.0, 0.5, d))      # the dusky chin
    return mix(colour, (84, 62, 30), 0.55 * (k < 1.14))


def paint_eye(attrs):
    """A golden iris, paler below, dusky above, with a bright ring around the round pupil and one highlight;
    around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.2, 0.9], [(255, 230, 100), (255, 222, 76), (255, 206, 52), (226, 168, 42)])
    colour = np.where((radius < 0.60)[..., None], (255, 238, 136), colour)
    colour = np.where((radius < 0.49)[..., None], (14, 13, 16), colour)
    # Below, the iris passes into the cheek with hardly an edge; above, the brow throws a soft olive shadow on it.
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(255, 220, 74), (248, 206, 66), (214, 172, 56), (140, 118, 44), (116, 100, 40)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (206, 154, 40), 0.45 * (radius > 0.90) * (radius <= 1.03))
    colour = mix(colour, (74, 64, 28), 0.88 * step(0.78, 0.98, radius) * step(1.32, 1.08, radius) * step(0.05, 0.55, b))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (250, 250, 240), colour)


THIN = 0.0026   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# Clear fins cannot be drawn see-through, so they get a light olive yellow between that of the flank and the water.
CLEAR = [(196, 164, 50), (232, 198, 66), (226, 196, 76), (190, 168, 74)]
RAY = (136, 110, 34)


def paint_dorsal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, 0.52, branch=0.60, first=2)
    colour = mix(colour, (112, 98, 42), 0.75 * ((m.ray < 0.0050) & (m.cell + m.across < 2.4)))       # the strong front edge
    return colour, cut(m)


def paint_anal(m):
    """Orange-yellow in front, like the other fins behind."""
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR)
    colour = mix(colour, ramp(m.along, [0.0, 0.4, 1.0], [(246, 196, 72), (255, 176, 48), (255, 158, 40)]), 0.95 * step(0.52, 0.14, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, ramp(m.position, [0.1, 0.5], [(206, 118, 28), RAY]), 0.52, branch=0.60, first=2)
    colour = mix(colour, (255, 206, 104), 0.75 * ((m.ray < 0.0050) & (m.cell + m.across < 2.4)))
    return colour, cut(m)


def paint_paired(m, seed):
    """Pectoral and pelvic fins, the most orange of all. They face upwards and get more light than the flank."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(212, 168, 46), (210, 156, 34), (202, 144, 30), (184, 140, 46)])
    colour = mix(colour, (186, 158, 56), 0.55 * step(0.45, 1.0, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (118, 98, 30), 0.50, branch=0.60, first=1)
    colour = mix(colour, (230, 190, 84), 0.75 * ((m.ray < 0.0050) & (m.cell + m.across < 0.5)))
    return colour, cut(m, 0.03)


def paint_caudal(m):
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR)
    colour = mix(colour, (128, 112, 46), 0.55 * step(0.86, 0.98, outer) + 0.25 * step(0.80, 1.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    return rays_of(m, colour, RAY, 0.48, branch=0.50), cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (176, 112, 84)), ("gills", (112, 82, 36))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.45 + 0.50 * tongues))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": lambda m: paint_paired(m, 14), "pelvic": lambda m: paint_paired(m, 12)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering, never quite still: short, quick strokes of the pectoral fins in turn, small twitches of the tail.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 13 * animkit.sine(phase, 6, l)), s * 7 * animkit.sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three quick, small beats a second with the rear half.
    swim = animkit.Clip(0.3333, 12)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 50), ("tail", 8.0, 105), ("caudal_fin", 11.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 5))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 12, sign * 10))
    fold_dorsal(dart, 26, 0.012)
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
    flop.track("root", "position", lambda phase: (0, -0.321 + 0.11 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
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
