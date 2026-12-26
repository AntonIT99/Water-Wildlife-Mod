"""Iridescent shark or striped catfish (Pangasianodon hypophthalmus): model, textures and animations.

    python tools/species/iridescent_shark.py            writes the asset files
    python tools/species/iridescent_shark.py --layout   writes a texture that shows the layout instead

A grown fish of 70 cm total length at real size: 16 units to the block, so 11.2 units from the snout to the
tips of the tail. Everything below is stated in hundredths of that length, as measured on two photographs from the
side: `d` behind the snout, `h` above the line from the snout to the tail, `x` to the side. `SCALE` turns them
into units. The width comes from photographs from above. The tip of the anal fin hangs lowest, just above 0.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "iridescent_shark"
WIDTH, HEIGHT = 512, 256
DENSITY = 35        # texels per unit: a texel is not quite 2 mm of fish
EYE_DENSITY = 52
SCALE = 0.112
GROUND = 1.83       # height of h = 0


def z(d):
    return (np.asarray(d, float) - 50) * SCALE


def y(h):
    return GROUND + np.asarray(h, float) * SCALE


def place(x, h, d):
    return np.array([x * SCALE, y(h), z(d)], float)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back climbs in a straight
# line to the dorsal fin; the belly hangs deeper and is fullest at the pelvic fins.
OUTLINE = Profile(("top", "bot", "w"), [
    (17.0, 6.7, -8.9, 7.00),
    (20.0, 7.7, -10.0, 7.35),
    (23.0, 8.6, -11.1, 7.55),
    (30.0, 9.9, -12.8, 7.60),
    (37.0, 10.0, -13.3, 7.15),
    (45.0, 9.4, -12.4, 6.10),
    (53.0, 8.6, -10.4, 4.95),
    (61.0, 7.6, -7.7, 3.80),
    (67.0, 6.6, -5.3, 3.00),
    (72.5, 5.6, -3.5, 2.35),
    (77.0, 4.8, -2.8, 1.70),
    (82.0, 5.0, -3.0, 0.95),
])
JOINTS = (45.0, 72.5, 82.0)
CHAIN = ("body", "rear", "tail", "caudal_fin")
AXIS = 1.0                          # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = np.array([(0.25, 0.012), (0.54, 0.060), (0.82, 0.180), (0.970, 0.370), (1.000, 0.610), (0.80, 0.835), (0.42, 0.965)])
TAIL_SHAPE = np.array([(0.30, 0.022), (0.62, 0.090), (0.87, 0.225), (0.99, 0.400), (0.98, 0.640), (0.72, 0.850), (0.38, 0.960)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lip on the ring of the upper jaw; the points after it are the palate

# The head, ring by ring: d, x and h of every point. Low and broad in front. Between points 4 and 5 lies the side that carries
# the eye, at the height of the corner of the mouth. Rings 0 and 1 are the upper jaw, ring 2 the corner of the mouth.
HEAD = [
    [(0.62, 0.00, 1.62), (0.64, 1.25, 1.55), (0.80, 2.35, 1.28), (1.08, 3.05, 0.78), (1.38, 3.35, 0.20), (1.50, 3.40, -0.92),
     (1.05, 2.25, -0.90), (0.72, 1.10, -0.88), (0.60, 0.00, -0.88)],
    [(2.15, 0.00, 2.35), (2.15, 1.40, 2.27), (2.15, 2.75, 1.92), (2.20, 3.75, 1.22), (2.25, 4.18, 0.36), (2.30, 4.25, -1.32),
     (2.30, 2.80, -1.32), (2.30, 1.40, -1.32), (2.30, 0.00, -1.32)],
    [(3.10, 0.00, 2.68), (3.10, 1.50, 2.59), (3.10, 2.98, 2.20), (3.10, 4.15, 1.42), (3.10, 4.72, 0.46), (3.10, 4.80, -1.80),
     (3.10, 4.25, -3.35), (3.10, 2.55, -4.20), (3.10, 0.00, -4.45)],
    [(6.40, 0.00, 3.55), (6.40, 1.70, 3.44), (6.40, 3.45, 2.85), (6.40, 4.90, 1.85), (6.40, 5.68, 0.55), (6.40, 5.72, -2.75),
     (6.40, 4.95, -4.65), (6.40, 2.90, -5.55), (6.40, 0.00, -5.80)],
    [(11.0, 0.00, 4.65), (11.0, 1.85, 4.52), (11.0, 3.90, 3.90), (11.1, 5.60, 2.55), (11.1, 6.45, 0.60), (10.8, 6.50, -2.85),
     (10.2, 5.55, -5.25), (9.60, 3.20, -6.45), (9.20, 0.00, -6.75)],
    # the rear edge of the gill cover, which sweeps forward to the throat
    [(17.0, 0.00, 6.60), (17.0, 2.00, 6.42), (17.3, 4.30, 5.55), (18.0, 6.15, 3.75), (18.0, 7.15, 1.10), (16.6, 7.25, -2.90),
     (14.6, 6.30, -5.95), (12.7, 3.65, -7.55), (11.6, 0.00, -7.90)],
]
STEP = (0.0, 0.0, 0.0, 0.24, 0.46, 0.55, 0.46, 0.14, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.6, 1.5, 2.3, 3.1], [-0.88, -0.92, -1.32, -1.80])


def section(ds, share=0.0):
    """Half ring of the trunk; `share` is how much of the tail's shape it has. Each point may sit at its
    own length `d`, which lets a ring sweep."""
    shape = BODY_SHAPE * (1 - share) + TAIL_SHAPE * share
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([place(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([place(x, h, d) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.05, 0)], axis=1) * SCALE
    # the flesh of the tail thins out to nothing between the rays, reaching further along the two lobes
    end = section(JOINTS[2], 1) * (0, 1, 1)
    end[:, 1] = y(AXIS) + (end[:, 1] - y(AXIS)) * 1.50
    end[:, 2] += np.array([5.6, 5.4, 5.0, 4.5, 4.2, 4.2, 4.6, 5.2, 5.6]) * SCALE
    return [
        *head,
        shoulder,
        section([23.0, 23.0, 23.1, 23.3, 23.2, 22.4, 21.4, 20.5, 20.0]),
        section([30.0, 30.0, 30.0, 30.0, 30.0, 29.8, 29.4, 29.0, 28.8]),
        section(37.0),
        section(JOINTS[0], 0.15),
        section(53.0, 0.40),
        section(61.0, 0.65),
        section(67.0, 0.85),
        section(JOINTS[1], 1),
        section(77.0, 1),
        section(JOINTS[2], 1),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 10, 14, 16
EYE = dict(d=4.80, h=-1.05, radius=1.32)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SCALE * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "caudal": (376, 3), "anal": (4, 158), "dorsal": (122, 158), "pectoral": (184, 158), "pelvic": (264, 158),
          "adipose": (4, 226), "jaw": (324, 158), "eye": (364, 158), "barbel": (364, 184), "mouth": (364, 198), "gills": (374, 198), "throat": (384, 198)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (d, h)."""
    def fan(bases, contour):
        return np.array([(base, tuple(tip)) for base, tip in zip(bases, along_contour(contour, len(bases)))]) * SCALE

    # Dorsal: a stout spine and six or seven soft rays on a short base, tall and pointed like the fin of a shark.
    dorsal = fan([(b, float(top(b))) for b in np.linspace(31.6, 37.6, 8)],
                 [(41.4, 20.6), (42.7, 20.9), (43.7, 20.1), (43.6, 18.2), (42.4, 15.6), (41.2, 13.2), (40.6, 11.0)])
    # Anal: more than thirty rays, the front ones by far the longest, the edge hollow behind them.
    anal = fan([(b, float(bot(b))) for b in np.linspace(46.0, 72.0, 24)],
               [(49.8, -15.2), (52.4, -16.1), (54.0, -16.1), (55.2, -15.0), (57.0, -13.2), (60.2, -11.2), (64.5, -8.8), (69.0, -6.6), (73.8, -4.6)])
    lowest = int(np.argmin(anal[:, 1, 1]))
    # Adipose fin: a small lobe without rays, its rear free over the back.
    adipose = fan([(b, float(top(b))) for b in np.linspace(66.8, 69.4, 5)], [(68.4, 7.7), (70.2, 8.5), (71.8, 8.6), (72.2, 7.7), (71.2, 6.7)])

    # Tail fin: deeply forked, the lobes tapering to blunt points.
    spread = np.linspace(-1, 1, 25)
    share = np.abs(spread)
    knots = [0.0, 0.12, 0.28, 0.44, 0.60, 0.74, 0.85, 0.93, 1.0]
    reach = np.interp(share, knots, [88.9, 89.9, 91.8, 93.8, 95.9, 97.8, 99.2, 100.0, 99.2])
    height = np.interp(share, knots, [0.0, 1.4, 3.7, 6.0, 8.3, 10.3, 11.8, 12.8, 13.1])
    caudal = np.array([((82.9 - 0.9 * abs(s) ** 3, AXIS + 4.0 * s), (r, AXIS + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]) * SCALE

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = fan([(0.0, q) for q in np.linspace(1.5, -1.5, 10)],
                   [(14.2, 3.3), (16.0, 3.1), (15.8, 1.9), (13.2, -0.4), (10.3, -2.1), (7.6, -3.3), (5.2, -3.7), (3.4, -3.2)])
    pelvic = fan([(0.0, q) for q in np.linspace(1.3, -1.3, 8)], [(8.2, 2.7), (9.9, 2.4), (10.1, 1.2), (9.2, -0.9), (7.6, -2.6), (5.6, -3.4), (3.4, -3.0)])
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7], embed=0.16, pad=0.030),
        "anal": Fin(anal, [0, lowest - 2, lowest + 1, 11, 17, 23], embed=0.16, pad=0.030),
        "adipose": Fin(adipose, [0, 2, 4], embed=0.13, pad=0.022),
        "caudal": Fin(caudal, [0, 3, 8, 12, 16, 21, 24], embed=0.20, pad=0.025),
        "pectoral": Fin(pectoral, [0, 2, 5, 9], embed=0.17, pad=0.030),
        "pelvic": Fin(pelvic, [0, 2, 4, 7], embed=0.20, pad=0.030),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place(6.35, -4.9, 17.6)
PECTORAL_ALONG = unit([0.62, -0.20, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 0.72, -0.62]), PECTORAL_ALONG))
PELVIC_ORIGIN = place(2.50, -12.4, 37.6)
PELVIC_ALONG = unit([0.52, -0.17, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 0.42, -0.55]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.50, 2.85, -0.95, -2.75), (1.90, 4.05, -1.16, -3.75), (3.40, 4.80, -1.92, -4.46)]

# Barbels as points (d, x, h): one at each side of the upper jaw, which reaches past the eye, and a shorter one under the chin.
BARBELS = {"body": [(1.70, 3.40, -0.45), (4.60, 5.70, -2.75), (8.60, 7.10, -4.10)], "jaw": [(2.00, 2.70, -3.05), (4.40, 3.60, -5.20), (6.60, 4.00, -6.60)]}
BARBEL_HALF = 0.20


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: place(0, float(top(d) + bot(d)) / 2, d)
    model.bone("root", None, (0, float(y(-1)), 0))
    body = model.bone("body", "root", place(0, -1, BODY_PIVOT))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", place(0, -1.95, 3.3))
    model.bone("dorsal_fin_1", "body", place(0, float(top(31.6)), 31.6))
    model.bone("dorsal_fin_2", "rear", place(0, float(top(66.8)), 66.8))
    model.bone("anal_fin", "rear", place(0, float(bot(46.0)), 46.0))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies higher than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # the palate
            mesh.add(points, patch("mouth" if i == 0 else "throat"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 2 <= k <= 7:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, h) in (("n0", 0, (0.00, 0.00, 0.35)), ("n1", 1, (0.08, 1.24, 0.34)), ("n2", 2, (0.36, 2.38, 0.24)), ("n3", 3, (0.88, 3.12, 0.05))):
        tip[name] = place(x, h, d), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, "n3", "n2"), (3, 4, 5, "n3"), ("n0", "n1", 7, 8), ("n1", "n2", 6, 7), ("n2", "n3", 5, 6)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.2, 0) for j in corners], outward=(0.2 * side, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, slope in ((FIRST_REAR, rear, 0.06), (FIRST_TAIL, tail, 0.03), (FIRST_CAUDAL, caudal, 0.08)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.04 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 1.0 if d < 1 else 0.0
        return [place(0, lip + 0.12, d), place(0.55 * w, lip + 0.06, d + 0.25 * sweep), place(w, lip - 0.02, d + sweep), place(0.92 * w, chin + 0.46 * depth, d + sweep),
                place(0.56 * w, chin + 0.09 * depth, d + 0.4 * sweep), place(0, chin, d + 0.2 * sweep)]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=2)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k < 2:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 4, 5], [1, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 2)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (4, 0) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # The barbels: strips that lean outwards, so that they show from the side and from above.
    for row, (bone, way) in enumerate(BARBELS.items()):
        u, v = LAYOUT["barbel"]
        v += 5 * row
        for side in (1, -1):
            for i in range(2):
                corners = [(i, 1), (i + 1, 1), (i + 1, -1), (i, -1)]
                points = [place(x + 0.7 * e * BARBEL_HALF, h + e * BARBEL_HALF, d) for (d, x, h), e in ((way[j], e) for j, e in corners)]
                model.mesh(bone).add([p * (side, 1, 1) for p in points], [(u + 12 * j, v + 1 - e) for j, e in corners], outward=(side, 0, 0), island="barbel",
                                     attrs=[(j / 2, row) for j, _ in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 4), (3, 4), (3, 5), (2, 5))])
    if normal[0] < 0:
        normal = -normal
    spot = place(0, EYE["h"], EYE["d"])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2
    radius = EYE["radius"] * SCALE

    def eye_point(share, angle, height):
        a, b = share * np.cos(angle), share * np.sin(angle)
        return spot + radius * (a * back + b * up) + height * radius * normal, eye_corner + EYE_DENSITY * radius * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE_RIM, a, -0.05) for a in angles]
    inner = [eye_point(0.64, a, 0.30) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=place(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE_RIM, a, 0.2)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0092)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, in hundredths of the length.
# A young fish is another picture on the same model.

# Naked skin of a grown fish: slate on the back, silver with a breath of blue on the flank, white below.
GROWN = ([0.00, 0.10, 0.19, 0.27, 0.35, 0.44, 0.54, 0.66, 0.80, 1.00],
         [(76, 78, 87), (83, 86, 96), (97, 101, 112), (125, 130, 143), (162, 169, 182), (192, 199, 211), (212, 217, 225), (229, 231, 234), (240, 239, 237), (245, 242, 238)])
LATERAL = ([18.5, 25.0, 35.0, 45.0, 60.0, 72.5, 84.0], [2.6, 1.8, 1.0, 0.8, 0.9, 1.0, 1.0])

# The stripes of a young fish: dark bands and the pale ones between them, as (d, middle, half width) of the two pale ones.
UPPER_PALE = [(17.0, 2.6, 0.45), (24.0, 2.4, 0.62), (35.0, 1.8, 0.75), (50.0, 1.4, 0.72), (65.0, 1.4, 0.60), (80.0, 1.3, 0.48), (90.0, 1.2, 0.36)]
LOWER_PALE = [(17.0, -3.4, 0.55), (24.0, -4.2, 0.80), (35.0, -4.8, 0.95), (50.0, -4.0, 0.80), (62.0, -2.5, 0.60), (74.0, -1.0, 0.40), (84.0, -0.6, 0.25)]
LAST_DARK = [(17.0, -5.2), (24.0, -6.9), (35.0, -7.9), (50.0, -6.6), (62.0, -4.5), (74.0, -2.5), (84.0, -2.4)]  # lower edge of the lowest dark band


def curve(table, d, column=1):
    table = np.asarray(table, float)
    return np.interp(d, table[:, 0], table[:, column])


def tail_root(d, h, young):
    """Colour of the skin where it runs out over the tail fin. The painters of both use it, so no edge shows."""
    if young:
        colour = ramp((h - AXIS) / 4.2, [-1.0, -0.72, -0.52, -0.25, 0.0, 0.12, 0.25, 0.5, 1.0],
                      [(196, 204, 214), (150, 160, 178), (62, 70, 92), (56, 64, 86), (92, 104, 128), (156, 170, 190), (92, 104, 128), (50, 56, 76), (44, 49, 67)])
    else:
        colour = ramp((h - AXIS) / 4.2, [-1.0, -0.4, 0.2, 0.7, 1.0], [(214, 212, 214), (212, 214, 220), (190, 195, 206), (134, 138, 150), (98, 101, 112)])
    return colour * (1 + mottling(d, h))[..., None]


def mottling(d, h):
    """Soft clouds in the naked skin, hardly darker than their surroundings."""
    return 0.050 * (noise(d * 0.36, h * 0.48, 4) - 0.5) + 0.036 * (noise(d * 1.0, h * 1.2, 9) - 0.5)


def grown_skin(d, h, t):
    wave = 0.040 * (noise(d * 0.14, t * 3, 1) - 0.5) + 0.018 * (noise(d * 0.5, t * 6, 2) - 0.5)
    ground = t * np.interp(d, [20, 45, 65, 82], [0.98, 1.04, 1.08, 1.10]) + wave * step(0.10, 0.35, t)
    colour = ramp(np.clip(ground, 0, 1), *GROWN)
    cloud = noise(d * 0.13 + t * 2, t * 3.4, 3)
    # what is left of the stripes of its youth: two bands a shade darker than the silver between them
    for table, offset in ((UPPER_PALE, -3.0), (LOWER_PALE, -2.2)):
        middle = curve(table, d) + offset * step(84, 60, d)
        colour = mix(colour, (138, 146, 164), 0.13 * step(1.8, 0.4, np.abs(h - middle)) * step(18, 25, d) * step(82, 70, d))
    # sheen: blue high on the flank, warm on the belly
    colour = mix(colour, (176, 192, 224), 0.26 * step(0.15, 0.02, np.abs(t - 0.42)) * (0.45 + 0.55 * noise(d * 0.10, 3, 6)))
    colour = mix(colour, (242, 224, 220), 0.38 * step(0.68, 0.85, t) * step(0.35, 0.8, noise(d * 0.16, t * 4, 11)))
    return colour * (1 + 0.05 * (cloud - 0.5) + mottling(d, h))[..., None]


def young_skin(d, h, t):
    wave = 0.28 * (noise(d * 0.20, 2, 31) - 0.5)
    colour = ramp(t, [0.0, 0.12, 0.30, 0.6], [(42, 47, 64), (48, 54, 74), (54, 62, 86), (58, 66, 90)])
    # the pale stripes shine: bluish at their edges, nearly white in the middle
    for table in (UPPER_PALE, LOWER_PALE):
        off = np.abs(h - curve(table, d) - wave) / curve(table, d, 2)
        colour = mix(colour, (104, 126, 158), 0.70 * step(2.5, 1.1, off))
        colour = mix(colour, (172, 194, 214), (0.72 + 0.25 * noise(d * 0.22, 1, 33)) * step(1.35, 0.40, off))
    below = curve(LAST_DARK, d) + wave - h
    colour = mix(colour, (172, 184, 200), step(-0.5, 0.35, below))
    colour = mix(colour, (228, 232, 236), step(0.3, 1.8, below))
    colour = mix(colour, (244, 243, 240), step(1.6, 4.0, below))
    return colour * (1 + mottling(d, h))[..., None]


def paint_skin(attrs, young):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, h, d = x / SCALE, (h - GROUND) / SCALE, d / SCALE + 50
    colour = young_skin(d, h, t) if young else grown_skin(d, h, t)
    colour *= np.interp(k, [0.0, 0.6, 2.0, 4.0, 6.0, 8.0], [0.90, 0.97, 1.0, 1.0, 1.01, 0.99])[..., None]

    # The lateral line is a fine thread, with faint short branches where the segments of the muscle shine through.
    line = np.interp(d, *LATERAL)
    on_line = (d > 19) & (d < 83) & (not young)
    colour = mix(colour, (108, 114, 130), 0.36 * step(0.30, 0.08, np.abs(h - line)) * on_line)
    lean = d - 0.45 * np.abs(h - line)
    segment = np.abs((lean / 1.7) % 1 - 0.5) < 0.14
    colour = mix(colour, (124, 130, 146), 0.11 * segment * step(3.6, 0.4, np.abs(h - line)) * on_line * step(20, 24, d) * step(80, 72, d))

    # Where fins stand on the body.
    colour *= (1 - 0.12 * step(0.05, 0.0, t) * step(30.0, 32.0, d) * step(39.6, 37.6, d))[..., None]
    colour = mix(colour, (206, 208, 214), 0.45 * step(0.08, 0.01, 1 - t) * step(45, 48, d) * step(74, 71, d))
    if not young:
        colour = mix(colour, (232, 206, 198), 0.55 * step(1.0, 0.3, np.hypot((d - 18.0) / 2.6, (h + 5.0) / 1.9)))
    # the stalk of the tail turns into the root of the fin
    colour = mix(colour, tail_root(d, h, young), step(75.5, 82.0, d + 1.2 * (noise(d * 0.6, t * 9, 8) - 0.5)))
    # shadow behind the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.24 * step(0.34, 0.02, behind) * step(2.2, 3.2, k) * step(7.6, 6.6, k))[..., None]

    # The gill cover takes on the colours of the shoulder behind it.
    head = mix(paint_head(x, h, d, k, t, young), colour, 0.45 * step(GILL_RING - 0.6, GILL_RING - 0.1, ring) * (not young))
    rim = GILL_RING - ring
    side = step(2.4, 3.4, k) * step(8.0, 7.0, k)
    head = mix(head, (150, 164, 182) if young else (226, 226, 230), (0.45 if young else 0.55) * side * step(0.13, 0.05, rim))
    head = mix(head, (30, 34, 48) if young else (92, 96, 110), 0.40 * side * step(0.08, 0.02, np.abs(rim - 0.20)) * step(7.0, 5.8, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, h, d, k, t, young):
    """Dark above, white cheeks and throat; the soft edge between them runs from the mouth through the eye to the gill cover."""
    crown = np.interp(d, [0.0, 0.8, 3.0, 6.4, 11.0, 17.0, 18.0], [1.0, 1.25, 2.35, 3.4, 4.65, 6.6, 6.8])
    pale = np.interp(d, [0.0, 3.0, 6.0, 11.0, 18.0], [-1.1, -1.9, -2.5, -2.9, -3.0]) + 0.8 * (noise(d * 0.28, h * 0.28, 21) - 0.5)
    share = (h - pale) / (crown - pale)   # 0 where the white begins, 1 on the crown
    if young:
        colours = [(243, 242, 240), (220, 226, 232), (142, 154, 174), (74, 84, 108), (56, 64, 87), (48, 54, 73), (43, 48, 65)]
    else:
        colours = [(244, 241, 238), (231, 230, 231), (196, 199, 207), (146, 150, 162), (109, 113, 125), (88, 91, 102), (77, 79, 89)]
    head = ramp(share, [-0.30, 0.0, 0.16, 0.34, 0.54, 0.76, 1.0], colours)
    cloud = noise(d * 0.24, t * 5, 22)
    head *= (1 + 0.06 * (cloud - 0.5) + 0.04 * (noise(d * 0.8, t * 14, 23) - 0.5))[..., None]
    # the lip is paler and fleshy
    lip = step(0.75, 0.25, np.abs(h - mouth(d) - 0.38)) * (d < 3.3) * (k > 3.5)
    head = mix(head, (124, 122, 134) if young else (186, 172, 174), 0.60 * lip)
    head = mix(head, (62, 58, 68), 0.55 * step(0.34, 0.08, np.abs(h - mouth(d))) * (d < 3.05) * (k > 3.5))

    # Relief: the muscle of the cheek and a shallow groove behind it.
    cheek = step(1.0, 0.1, np.hypot((d - 10.6) / 4.2, (h + 1.6) / 3.0))
    head = mix(head, (120, 134, 160) if young else (214, 218, 226), 0.22 * cheek)
    groove, _ = paintkit.polyline_distance(d, h, [(15.4, 2.6), (14.8, -1.4), (13.0, -4.4), (10.8, -6.0)])
    head *= (1 - 0.09 * step(1.1, 0.15, groove))[..., None]

    # The eye sits in a ring of thin skin. Two nostrils on each side, close behind the lip.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (132, 146, 166) if young else (222, 222, 226), 0.45 * step(1.75, 1.25, socket))
    head = mix(head, (44, 46, 58), 0.45 * step(1.26, 1.08, socket))
    for at_d, at_x in ((1.95, 2.00), (3.70, 2.55)):
        head = mix(head, (30, 31, 40), 0.80 * (np.hypot(d - at_d, x - at_x) < 0.30) * (h > 0.8))
    return head


def paint_jaw(attrs, young):
    """White like the throat, with a fleshy lip."""
    d, k = attrs[..., 2] / SCALE + 50, attrs[..., 3]
    lip = [(140, 142, 154), (190, 194, 202)] if young else [(196, 180, 180), (220, 212, 212)]
    colour = ramp(k, [2.0, 2.35, 3.0, 4.0, 5.0], [*lip, (236, 234, 232), (243, 240, 237), (244, 241, 238)])
    return colour * (1 + 0.04 * (noise(d * 0.6, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs, young):
    """A round black pupil in a pale silvery ring, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(206, 204, 192), (188, 186, 174), (138, 138, 138)])
    colour = np.where((radius < 0.60)[..., None], (13, 14, 20), colour)
    colour = np.where((radius > 0.92)[..., None], (58, 60, 70), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.13)[..., None], (244, 248, 250), colour)
    return colour, radius <= 1.04


def paint_barbel(attrs, young):
    colour = ramp(attrs[..., 0], [0.0, 1.0], [(92, 96, 112), (128, 134, 150)] if young else [(150, 150, 158), (118, 120, 130)])
    return mix(colour, (212, 208, 208), 0.45 * (attrs[..., 1] > 0.5))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def membrane(m, colours, seed, rays, strength=0.40):
    """Skin that darkens towards the outer edge, with darker rays that split in two."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.84, 1.0], colours)
    colour *= (1 + 0.08 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.016) & (m.along > 0.5) & (m.gap > 0.11)
    return mix(colour, rays, strength * ((m.ray < 0.016) | twig) * step(0.0, 0.12, m.along))


def spine(p, q, fin, colour, alpha, tint, half):
    """The stout bony ray in front."""
    off, along = paintkit.segment_distance(p * SCALE, q * SCALE, *fin.rays[0])
    hit = (off < half * SCALE * (1 - 0.45 * along)) & (along < 0.985)
    return mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.90 * hit), alpha | hit


def paint_dorsal(m, p, q, fin, young):
    if young:
        colour = membrane(m, [(66, 74, 96), (74, 84, 108), (58, 65, 86), (46, 51, 69), (40, 44, 59)], 41, (36, 40, 54), 0.45)
        return spine(p, q, fin, colour, rounded(m, 0.010), [(96, 106, 128), (74, 82, 104), (46, 51, 68)], 0.42)
    colour = membrane(m, [(136, 138, 148), (150, 151, 160), (132, 134, 143), (108, 110, 120), (86, 88, 99)], 41, (86, 88, 99), 0.45)
    return spine(p, q, fin, colour, rounded(m, 0.010), [(152, 152, 160), (126, 127, 137), (86, 88, 98)], 0.42)


def paint_anal(m, p, q, fin, young):
    if not young:
        return membrane(m, [(226, 224, 226), (208, 207, 211), (178, 177, 183), (148, 148, 157), (118, 119, 130)], 51, (118, 119, 130), 0.40), rounded(m, 0.02)
    # pale, with a dark patch that fills the long front rays and runs on along the middle of the fin
    colour = membrane(m, [(226, 230, 234), (206, 213, 221), (190, 199, 210), (196, 204, 214), (206, 212, 220)], 51, (140, 150, 168), 0.35)
    blotch = step(0.34, 0.16, np.abs(m.along - 0.56)) * step(0.02, 0.10, m.position) * step(0.95, 0.45, m.position)
    return mix(colour, (50, 57, 78), 0.90 * blotch), rounded(m, 0.02)


def paint_adipose(m, p, q, fin, young):
    """Flesh without rays, dark like the back."""
    colours = [(48, 54, 73), (58, 66, 88), (50, 56, 75), (42, 47, 62)] if young else [(94, 97, 108), (106, 109, 121), (96, 99, 110), (78, 80, 91)]
    return ramp(m.along, [0.0, 0.25, 0.7, 1.0], colours) * (1 + 0.08 * (noise(p * 0.6, q * 0.6, 61) - 0.5))[..., None], m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin, young):
    if young:
        # a dark stripe along the middle of each lobe, the rest pale
        colour = membrane(m, [(168, 178, 194), (188, 197, 209), (198, 205, 215), (202, 208, 217), (196, 202, 211)], 71, (142, 151, 168), 0.32)
        lobe = np.abs(np.abs(m.position - 0.5) * 2 - np.interp(m.along, [0.0, 0.5, 1.0], [0.50, 0.60, 0.70]))
        colour = mix(colour, (48, 55, 75), 0.92 * step(0.27, 0.15, lobe))
    else:
        colour = membrane(m, [(182, 184, 194), (162, 164, 174), (142, 144, 154), (122, 124, 134), (90, 92, 103)], 71, (98, 100, 111), 0.36)
    # the flesh of the stalk runs out over the first part of the fin, further along the lobes
    reach = 86.6 + 1.8 * np.minimum(1.0, np.abs(q - AXIS) / 5) + 1.2 * (noise(q * 0.7, 3, 72) - 0.5)
    colour = mix(colour, tail_root(p, q, young), step(1.6, -0.9, p - reach))
    edge = np.minimum(m.position, 1 - m.position)
    return mix(colour, (150, 160, 176) if young else (92, 94, 106), 0.50 * step(0.045, 0.015, edge) * step(83, 87, p)), rounded(m, 0.015)


def paint_pectoral(m, p, q, fin, young):
    if young:
        colour = membrane(m, [(150, 158, 174), (112, 122, 144), (74, 83, 106), (54, 61, 81), (44, 49, 66)], 81, (42, 47, 63), 0.42)
        return spine(p, q, fin, colour, rounded(m, 0.03), [(160, 168, 182), (104, 113, 134), (52, 58, 76)], 0.45)
    colour = membrane(m, [(178, 170, 170), (146, 144, 150), (118, 118, 128), (96, 97, 108), (76, 78, 89)], 81, (74, 76, 87), 0.42)
    return spine(p, q, fin, colour, rounded(m, 0.03), [(184, 178, 180), (148, 147, 154), (92, 94, 104)], 0.45)


def paint_pelvic(m, p, q, fin, young):
    if young:
        colour = membrane(m, [(232, 232, 232), (214, 218, 224), (186, 194, 205), (146, 155, 172), (112, 121, 141)], 91, (112, 121, 141), 0.36)
    else:
        colour = membrane(m, [(224, 214, 208), (206, 198, 196), (178, 174, 178), (148, 147, 154), (116, 117, 127)], 91, (114, 114, 124), 0.38)
    return colour, rounded(m, 0.03) | (p < 0.15)  # the short rays at the rear would end before the skin


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, young)[mask]
        alpha |= mask
    for name, plain in (("mouth", (176, 122, 122)), ("throat", (206, 188, 186)), ("gills", (82, 84, 98) if young else (136, 134, 144))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, young)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p / SCALE, q / SCALE, parts[name], young)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Places and swings along the body are in hundredths of the length, too.

BODY_PIVOT = 28.0


def travelling_wave(clip, reach, waves):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places d, `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps the stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def swing(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / 100 - phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 6.0, JOINTS[0]
        slope = (swing(last, phase) - swing(ahead, phase)) / (last - ahead)
        shift = swing(ahead, phase) + slope * (BODY_PIVOT - ahead)
        at, where, directions = swing(last, phase), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 97.0):
            turn = np.arcsin(np.clip((swing(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift * SCALE, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Hovering: the pectoral fins scull, each in its own time, and it breathes.
    idle = animkit.Clip(2.6, 32)
    travelling_wave(idle, [(0, 0.1), (45, 0.25), (72, 0.9), (100, 2.4)], 0.8)
    idle.bones.pop("root")
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    for side, sign in sides:
        lag = 0 if sign > 0 else 150
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (3 + 8 * sine(phase, 2, l)), s * (2 + 9 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1 + 3 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * sine(phase, 1, 160)))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second: a steady swimmer with 1.5 beats a second; the head hardly sways, the tail carries the wave.
    swim = animkit.Clip(0.66, 20)
    travelling_wave(swim, [(0, 1.5), (22, 0.8), (45, 1.8), (72.5, 5.0), (82, 6.6), (100, 9.4)], 0.78)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 2.5 * sine(phase, 1, 90 * s)), s * (3 + 3 * sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 8, s * (2 + 2 * sine(phase, 1, 60))))
    swim.rotate("anal_fin", lambda phase: (0, 0, 2.5 * sine(phase, 1, 150)))
    clips["swim"] = swim

    # Fleeing: five hard beats a second, the dorsal fin laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.2, 14)
    travelling_wave(dart, [(0, 2.4), (22, 1.3), (45, 3.0), (72.5, 7.2), (82, 9.2), (100, 12.0)], 0.74)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 24, sign * 2))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: it curls and slaps down, two hard beats, then two weaker ones.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * np.interp(phase, [0, 0.5, 0.75, 1], [1, 1, 0.5, 1])
        return beat * (1.0 if beat > 0 else 0.5)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.86 + 0.42 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -16), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (34 - 8 * max(0.0, curl(phase)) if s > 0 else 44), 0))  # the lower one is pressed flat
        flop.hold(f"pelvic_{side}", "rotation", (0, sign * 22, 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others while it takes a breath of air.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (22, 0, 0))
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
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        low, high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", high - low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for look in ("", "_young"):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{look}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, look == "_young")))
