"""King George whiting (Sillaginodes punctatus): model, texture and animations.

    python tools/species/king_george_whiting.py            writes the three asset files
    python tools/species/king_george_whiting.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to
the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in
percent of the total length, as measured from two fresh fish photographed from the side, a living young one and
an old scientific plate (Wikimedia Commons); the belly is at y = 0.2. The body is 15 % deep and nearly as wide, the head
a long cone with a small mouth at its tip, the eye set high. The first dorsal fin stands from 27 to 46 %, the second
from 47.5 to 82 %, the anal fin mirrors it from 53 to 81 %; both long fins are cut upright where the tail bends.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "king_george_whiting"
WIDTH, HEIGHT = 512, 256
LENGTH = 6.4
U = LENGTH / 100            # one percent of the length
DENSITY = 5 / U             # texels per unit: five to the percent, so a texel is 0.8 mm of fish
EYE_DENSITY = 112
SNOUT = 0.2 + 7.8 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.45, -0.95, 1.75),
    (1.7, 1.30, -1.85, 2.65),
    (4.0, 2.25, -2.75, 3.30),
    (8.0, 3.75, -4.00, 4.10),
    (11.5, 4.95, -4.90, 4.65),
    (16.5, 6.00, -5.90, 5.25),
    (21.5, 6.70, -6.75, 5.75),
    (28.0, 7.20, -7.45, 6.00),
    (35.0, 7.25, -7.80, 5.95),
    (41.0, 7.05, -7.75, 5.60),
    (47.3, 6.65, -7.45, 5.05),
    (57.5, 5.80, -6.25, 4.00),
    (68.0, 4.70, -4.65, 2.90),
    (77.0, 3.65, -3.40, 2.00),
    (82.0, 3.20, -2.95, 1.65),
    (86.5, 3.00, -2.80, 1.35),
    (91.0, 3.10, -2.90, 1.10),
])
MOUTH_CORNER = 4.0
JOINTS = (47.3, 68.0, 86.5)       # body | rear | tail | caudal fin; the second dorsal fin begins on the first
AXIS = 0.1                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side keep the body round
# under the game's one normal per face.
BODY_SHAPE = [(0.36, 0.030), (0.68, 0.130), (0.88, 0.290), (1.00, 0.63), (0.87, 0.84), (0.54, 0.960)]
REAR_SHAPE = [(0.36, 0.035), (0.68, 0.140), (0.87, 0.300), (1.00, 0.62), (0.86, 0.82), (0.53, 0.945)]
TAIL_SHAPE = [(0.62, 0.080), (0.62, 0.080), (0.92, 0.310), (1.00, 0.58), (0.72, 0.89), (0.72, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.014, 0.034, 0.036, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: at the tip of the snout, slanting down to its corner."""
    return -0.30 - d * 0.95 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.085, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.003, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.94, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.010), (0.80, 0.030), (0.94, 0.100), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek_at = 16.5
    cheek = section([cheek_at, cheek_at, cheek_at, cheek_at, cheek_at, 16.0, 14.4, 13.0], [(0.40, 0.018), (0.75, 0.065), (0.89, 0.150), (1.0, 0.64), (0.86, 0.84), (0.50, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 11.0
    eye = section([at, at, at, at, at, 10.8, 9.8, 8.8], [(0.42, 0.012), (0.78, 0.045), (0.91, 0.12), (1.0, 0.65), (0.84, 0.84), (0.49, 0.965)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek_at - MOUTH_CORNER)
    gill = section([20.8, 20.8, 21.0, 21.8, 23.4, 22.8, 20.0, 17.0], [(0.37, 0.026), (0.71, 0.105), (0.89, 0.245), (1.0, 0.61), (0.89, 0.79), (0.54, 0.955)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.010, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.99
    fork[:, 2] += np.array([3.0, 3.4, 3.4, 4.0, 4.0, 3.4, 3.4, 3.0]) * U
    return [
        snout(0.0, [(0.48, 0.06), (0.85, 0.26), (1.00, 0.62)]),
        snout(1.7, [(0.46, 0.03), (0.83, 0.13), (1.00, 0.40)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.5, 28.5, 28.5, 28.5, 28.5, 28.5, 28.0, 27.0], BODY_SHAPE),
        section(35.0, BODY_SHAPE),
        section(41.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.5, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(77.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 10, 12, 14
EYE = dict(d=11.6, h=2.35, radius=1.95 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.22    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "jaw": (464, 2), "mouth": (494, 2), "gills": (494, 14), "eye": (464, 40),
          "dorsal_1": (2, 126), "dorsal_2": (132, 126), "caudal": (424, 126), "anal": (2, 186), "pectoral": (180, 186), "pelvic": (262, 186)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def hem(bases, heights, slant, down=False):
    """A long low fin: each ray leans back by `slant` of its height."""
    edge, way = (bot, -1) if down else (top, 1)
    return between(bases, [(d + slant * tall, edge(d) + way * tall) for d, tall in zip(bases, heights)], down)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # Twelve to thirteen thin spines: the second to fourth are the longest, behind them the edge falls to the back.
    bases = np.concatenate([[26.8, 27.9], np.linspace(29.3, 45.4, 11)])
    first = between(bases, [(29.8, 11.0), (32.0, 13.1), (34.0, 13.5), (35.8, 13.0), (37.3, 12.4), (38.7, 11.7), (40.1, 11.0), (41.5, 10.3), (42.9, 9.6), (44.2, 8.9), (45.4, 8.2), (46.3, 7.5), (47.0, 6.95)])
    # The second dorsal fin has one spine and 26 rays, the anal fin two spines and about 22.
    bases = np.concatenate([[47.6], np.linspace(48.6, 81.6, 26)])
    second = hem(bases, np.interp(bases, [47.6, 48.6, 50.0, 56.0, 66.0, 76.0, 81.6], [3.3, 4.5, 4.7, 4.2, 3.3, 2.5, 1.7]), 0.85)
    bases = np.concatenate([[53.0], np.linspace(54.0, 80.8, 22)])
    anal = hem(bases, np.interp(bases, [53.0, 54.0, 55.5, 62.0, 70.0, 77.0, 80.8], [2.5, 3.5, 3.9, 3.5, 2.9, 2.3, 1.6]), 0.85, down=True)

    # Tail fin: broad, with a shallow fork and hardly rounded tips.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [95.7, 95.9, 96.8, 98.0, 99.1, 99.8, 100.0, 99.2])
    wide = np.interp(np.abs(spread), share, [0, 1.1, 2.7, 4.4, 5.8, 6.9, 7.6, 8.0])
    caudal = [(((87.2 + 1.0 * (1 - abs(t))) * U, y(AXIS + 2.7 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # obliquely pointed, the upper rays longest
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.55, 0.8, 1], [4.6, 6.6, 8.6, 10.4, 11.5, 11.5, 10.2]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -10, 7]))
        base = np.array([0.3 * t, 1.25 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(6.4, 2.0), (7.9, 1.8), (7.7, 0.7), (6.9, -0.5), (5.8, -1.5), (4.5, -2.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.9, -0.9, 6), pelvic_tips)]
    long = dict(pad=0.030, embed=0.07)
    return {
        "dorsal_1": Fin(first, [0, 2, 6, 12], pad=0.030, embed=0.09),
        "dorsal_2": Fin(second, [0, 2, 10, 18, 26], **long),
        "anal": Fin(anal, [0, 2, 9, 15, 22], **long),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.030, embed=0.14),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.030, embed=0.12),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.030, embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.50 * U, y(-1.6), z(24.0)])
PECTORAL_ALONG = unit([0.50, -0.16, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 0.90, -0.30]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3 * U, y(-6.75), z(25.0)])
PELVIC_ALONG = unit([0.34, -0.36, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.55, -0.35]), PELVIC_ALONG))


def halves(quad, at):
    """The parts of a quad before and behind the upright line p = at, each in pieces of three or four corners."""
    parts = []
    for way in (1, -1):
        piece = []
        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            inside_a, inside_b = way * (at - a[0]) >= 0, way * (at - b[0]) >= 0
            if inside_a:
                piece.append(a)
            if inside_a != inside_b:
                piece.append(a + (b - a) * (at - a[0]) / (b[0] - a[0]))
        parts.append([piece] if len(piece) < 5 else [piece[:4], [piece[0], *piece[3:]]])
        if len(piece) < 3:
            parts[-1] = []
    return parts


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0.0)), 0))
    body = model.bone("body", "root", (0, float(y(0.0)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-1.4)), float(z(4.4))))
    # The long fins begin on the rear part; what stands behind the next joint belongs to the bone `tail`.
    model.bone("dorsal_fin_1", "body", (0, float(y(top(26.8))), float(z(26.8))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(47.6))), float(z(47.6))))
    model.bone("anal_fin", "rear", (0, float(y(bot(53.0))), float(z(53.0))))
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
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.003 if j == WIDEST else 0.010, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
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
        inner = (ring - centre) * (0.86 if index == FIRST_REAR else 0.76, 0.93, 1) + centre - (0, 0, 0.050 + 0.40 * ring[:, 0].max())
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

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.026, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.003, z(d)), *below], d)
    chin = Loft([jaw_ring(0.35, 0.90, tongue=0.003, deep=0.85), jaw_ring(4.3, 1.012) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.3), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The two long fins are cut along the axis about which the tail turns, so their parts stay together.
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin")):
        fin = parts[name]
        for quad in fin.quads():
            for mesh, pieces in zip((model.mesh(bone), tail), halves(np.asarray(quad), JOINTS[1] * U)):
                for piece in pieces:
                    mesh.add([(0, q, z(0) + p) for p, q in piece], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in piece], outward=(-1, 0, 0),
                             island=name, attrs=[tuple(pq) for pq in piece])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_2", "anal"), without=("jaw",), tolerance=0.0062)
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

    foot, dome = circle(SOCKET, -0.012), circle(0.80, 0.036)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the share of the girth.
SKIN = ([0.00, 0.08, 0.17, 0.26, 0.35, 0.44, 0.54, 0.66, 0.80, 1.00],
        [(116, 101, 74), (130, 114, 84), (158, 142, 110), (192, 178, 148), (222, 212, 192), (242, 238, 234), (242, 246, 255), (238, 245, 255), (250, 251, 252), (255, 253, 246)])
LATERAL_LINE = ([21.5, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 92.0],
                [4.2, 4.3, 4.0, 2.9, 1.7, 0.9, 0.45, 0.15, 0.1])
SPOT = (96, 54, 30)         # dark reddish brown


def height_over_line(d, ring, t):
    """Height of a place over the lateral line in percent of the length, measured round the body."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (np.interp(ring, index, at_line) - t) * np.interp(ring, index, girth)


def spots(d, above, t):
    """Small spots in irregular rows that slant back and down over back and upper flank, and one loose row of short dashes below."""
    found = np.zeros(d.shape)
    along, tall = 2.35, 1.45
    slanted = d + 0.75 * above
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = np.floor(slanted / along) + di, np.floor(above / tall) + dj
            chance = [paintkit.cell_random(i + 50, j + 50, seed) for seed in (3, 4, 5, 6)]
            centre_s = (i + 0.5 + 0.55 * (chance[0] - 0.5)) * along
            centre_h = (j + 0.5 + 0.50 * (chance[1] - 0.5)) * tall
            size = 0.25 + 0.17 * chance[2]
            away = np.hypot((slanted - centre_s - 0.75 * (above - centre_h)) / (size * 1.25), (above - centre_h) / size)
            there = (chance[3] < 0.80) & (centre_h > -1.4)
            found = np.maximum(found, there * step(1.30, 0.75, away) * (0.72 + 0.28 * chance[2]))
    for i in (0, 1):
        cell = np.floor(d / 2.3) + i - 0.5
        cell = np.floor(cell)
        a, b, c = (paintkit.cell_random(cell, 9, seed) for seed in (11, 12, 13))
        away = np.hypot((d - (cell + 0.5 + 0.4 * (a - 0.5)) * 2.3) / (0.40 + 0.55 * c), (above + 2.9 + 0.7 * (b - 0.5) - np.interp(d, [24, 50, 80], [-0.9, 0.0, 1.4])) / 0.27)
        found = np.maximum(found, 0.62 * (c < 0.85) * step(1.25, 0.80, away))
    return found * step(22.5, 25.5, d) * step(0.03, 0.07, t)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    above = height_over_line(d, ring, t)

    colour = ramp(t + 0.05 * (noise(d * 0.22, t * 5, 2) - 0.5), *SKIN)
    # Silver: a cool lilac-blue sheen on the flank, warm gold above it, both in long soft streaks.
    streak = noise(d * 0.16, t * 14, 8)
    colour = mix(colour, (218, 226, 255), 0.70 * step(0.38, 0.46, t) * step(0.70, 0.56, t) * (0.30 + 0.70 * streak))
    colour = mix(colour, (248, 228, 176), 0.42 * step(0.20, 0.28, t) * step(0.44, 0.36, t) * (0.25 + 0.75 * noise(d * 0.18, t * 16, 9)))
    # The scales are tiny: a faint net of slanting rows, no two texels far apart.
    net = ((xs + ys) % 4 == 0) | ((xs - ys) % 4 == 0)
    colour *= (1 - 0.055 * net * step(0.78, 0.60, t))[..., None]
    # The blocks of muscle show through the lower flank.
    fold = np.sin(2 * np.pi * (d + 0.65 * above) / 2.4)
    colour *= (1 + 0.018 * fold * step(0.40, 0.55, t) * step(0.90, 0.72, t) * step(24, 30, d))[..., None]
    # lateral line: fine and pale brown
    colour = mix(colour, (166, 140, 108), 0.45 * step(0.26, 0.10, np.abs(above)) * step(22, 24, d) * step(90, 86, d))
    colour = mix(colour, SPOT, 0.76 * spots(d, above, t))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.92, 0.97, 1.0, 1.02, 1.02, 1.0, 0.97, 0.98, 1.0])[..., None]
    # a dark line where the fins stand on the body
    fin_line = (t < 0.022) * (d > 26.8) * (d < 81.6)
    colour *= (1 - 0.24 * fin_line - 0.06 * (t > 0.980) * (d > 53) * (d < 81))[..., None]
    # shadow behind the gill cover, and the pale fleshy root of the pectoral fin
    colour *= (1 - 0.26 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (252, 232, 206), 0.70 * step(1.1, 0.7, np.hypot((d - 24.6) / 1.5, (h + 1.7) / 1.7)))
    # The scales run out on the root of the tail fin, whose colour they take on.
    ends = FIRST_CAUDAL - 0.10 + 0.36 * paintkit.cell_random(ys // 3, 7, 19)
    root = ramp(t, [0.0, 0.25, 0.5, 1.0], [(150, 132, 88), (218, 200, 144), (250, 234, 176), (250, 236, 184)])
    colour = mix(colour, root, 0.90 * step(ends, ends + 0.30, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth: a brown crown and snout, golden silver on cheek and gill cover, a white throat."""
    head = ramp(k + 0.25 * (noise(d * 0.5, t * 11, 2) - 0.5), [0.0, 1.0, 2.0, 2.8, 3.15, 3.45, 3.8, 4.3, 5.0, 7.0],
                [(114, 98, 71), (123, 106, 77), (145, 126, 93), (172, 151, 114), (206, 182, 138), (240, 222, 184), (246, 236, 214), (251, 247, 240), (254, 252, 247), (255, 254, 250)])
    # the brown of the snout reaches down its side, above the lips
    snout_side = step(9.5, 5.5, d) * step(3.95, 3.3, k) * (k > 2.6)
    head = mix(head, (186, 152, 106), 0.62 * snout_side)
    freckle = step(0.66, 0.76, noise(d * 1.1 + 9, t * 30, 33))
    head = mix(head, (92, 64, 40), 0.38 * freckle * step(3.0, 2.4, k) * step(5.0, 8.0, d))

    sides = step(0.86, 0.78, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [-5.6, -4.6, -3.0, -1.0, 1.6, 4.6]
    lengths = [12.6, 15.0, 16.7, 17.4, 17.4, 16.8]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.4)
    fade = step(5.4, 4.0, h) * step(2.85, 3.25, k)
    sheen = noise(d * 0.45 + 3, h * 0.55, 14)
    head = mix(head, (255, 226, 150), 0.60 * sides * fade * (h > -3.6) * (d > 8) * step(0.48, 0.72, sheen))
    head = mix(head, (212, 220, 246), 0.52 * sides * fade * (d > 8) * step(0.50, 0.26, sheen))
    head *= (1 - ~behind * (d > 12) * sides * fade * 0.13 * step(1.1, 0.1, crease))[..., None]
    head = mix(head, (255, 246, 220), 0.60 * fade * behind * sides * step(0.15, 0.5, crease) * step(1.6, 0.8, crease))
    head = mix(head, (158, 124, 82), 0.62 * sides * (crease < 0.17) * step(4.8, 3.8, h) * step(2.7, 3.1, k))

    def smudge(at, height, long, tall, slope=0.0):
        away = np.hypot((d - at) / long, (h - height + slope * (d - at)) / tall) + 0.45 * (noise(d * 0.9, h * 0.9, 27) - 0.5)
        return step(1.10, 0.72, away)
    # a dusky brown patch high on the gill cover, a paler one behind the eye
    dark = np.maximum(0.60 * smudge(20.2, 2.3, 1.9, 1.7, slope=0.4), 0.40 * smudge(15.4, 3.6, 1.4, 1.1))
    head = mix(head, (120, 88, 52), dark * sides)
    # pale rim along the free edge of the gill cover, with a line inside it
    head = mix(head, (255, 244, 216), 0.65 * (ring > GILL_RING - 0.16) * step(3.0, 3.4, k) * (k < 5.6))
    head = mix(head, (166, 134, 94), 0.50 * (np.abs(ring - GILL_RING + 0.20) < 0.026) * (k > 2.8) * (k < 5.6))
    seam, _ = paintkit.polyline_distance(d, h, [(14.0, -4.6), (17.5, -5.0), (21.0, -4.4)])
    head = mix(head, (206, 184, 156), 0.45 * (seam < 0.15) * sides)

    # The pale pink upper lip above the mouth with a fold over it, two nostrils before the eye.
    cleft = mouth(d)
    thick = np.interp(d, [0, 3.4, 4.5], [0.62, 0.72, 0.10])
    lip = (h > cleft - 0.6) & (d < 4.5) & (h < cleft + thick)
    head = mix(head, (244, 206, 184), 0.80 * lip)
    fold = (d < 4.9) & ~lip & (h > cleft) & (h < cleft + thick + 0.24)
    head = mix(head, (136, 100, 72), 0.50 * fold)
    head = mix(head, (134, 84, 70), 0.70 * (d < 4.0) * (h > cleft - 0.8) * (h < cleft + 0.20))
    for at, height in ((7.9, 2.65), (8.8, 3.0)):
        head = mix(head, (70, 50, 34), 0.55 * (np.hypot((d - at) / 0.32, (h - height) / 0.28) < 1))
    return head


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(246, 212, 194), (250, 228, 212), (253, 244, 234), (254, 250, 244), (255, 253, 248)])
    colour = mix(colour, (206, 160, 140), 0.40 * (np.abs(k - 1.95) < 0.10) * (d > 0.9))
    colour = mix(colour, (190, 140, 124), 0.70 * step(1.3, 0.8, d))      # the front of the lip looks into the light
    return mix(colour, (150, 100, 84), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A silver iris, golden above, with a thin bright ring around the large round pupil, and one highlight; around
    it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.2, 0.6, 0.95], [(252, 250, 236), (244, 238, 214), (232, 214, 164), (198, 168, 108), (164, 134, 86)])
    colour = np.where((radius < 0.64)[..., None], (255, 240, 190), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 14, 20), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(252, 242, 218), (242, 224, 184), (206, 178, 128), (146, 118, 78), (124, 100, 66)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (84, 64, 44), 0.70 * (radius > 0.93) * (radius <= 1.05))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (250, 250, 244), colour)


THIN = 0.0075   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# Clear fins cannot be drawn see-through, so they get a pale yellow between that of the flank and the water.
CLEAR = [(232, 216, 168), (248, 236, 188), (252, 244, 204), (244, 234, 192)]
RAY = (188, 164, 112)


def paint_dorsal_1(m):
    """Thin spines, a scalloped edge between them and a few pale brown flecks."""
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR)
    colour = mix(colour, (196, 164, 114), 0.40 * step(0.58, 0.70, noise(m.position * 16, m.along * 4, 5)))
    return rays_of(m, colour, (166, 138, 92), 0.75, branch=9), cut(m, 0.07)


def paint_dorsal_2(m):
    """A small brown fleck at the foot of most rays."""
    colour = rays_of(m, ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR), RAY, 0.55, branch=9)
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    fleck = (m.ray < 0.018) & (np.abs(m.along - 0.42) < 0.10) & (ray % 2 == 0)
    return mix(colour, (134, 92, 58), 0.34 * fleck), cut(m, 0.04)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(244, 238, 222), (244, 236, 206), (244, 236, 200), (236, 226, 190)])
    return rays_of(m, colour, (196, 176, 130), 0.55, branch=9), cut(m, 0.04)


def paint_pectoral(m):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(236, 212, 162), (232, 214, 168), (226, 212, 172), (216, 204, 170)])
    colour = rays_of(m, colour, (178, 150, 100), 0.55, branch=9)
    return mix(colour, (172, 144, 94), 0.50 * ((m.ray < 0.015) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(222, 212, 190), (214, 204, 178), (208, 198, 170), (200, 190, 160)])
    return rays_of(m, colour, (176, 160, 124), 0.50, branch=9), cut(m, 0.03)


def paint_caudal(m):
    """Olive yellow, a little dusky towards its edge and along the outer rays."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.70, 0.90, 1.0], [(250, 234, 176), (252, 236, 168), (246, 228, 156), (226, 206, 138), (198, 178, 120)])
    colour = mix(colour, (204, 182, 124), 0.50 * step(0.86, 0.97, outer))
    colour = rays_of(m, colour, (198, 174, 112), 0.55, branch=0.55)
    return colour, cut(m, 0.015)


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
    for name, plain in (("mouth", (222, 164, 146)), ("gills", (126, 92, 70))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_1"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["jaw"][0] - 1] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.45 + 0.50 * tongues))
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The second dorsal and the anal fin cross the joint of the tail, so they only bend with the body.

def animations():
    clips = {}

    # Hovering over the sand: calm strokes of the pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.6, 50), ("tail", 2.8, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 11 * animkit.sine(phase, 3, l)), s * (2 + 8 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 3 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The head stays quiet, the wave grows through the long tail.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.2, 50), ("tail", 9.0, 105), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 8, 0))
    swim.hold("dorsal_fin_1", "rotation", (-9, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, first dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 25, 0))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 15, 0))
    dart.hold("dorsal_fin_1", "rotation", (-22, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.30 + 0.33 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 - 4 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (14, sign * 14, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
