"""Mekong giant catfish (Pangasianodon gigas): model, texture and animations.

    python tools/species/mekong_giant_catfish.py            writes the three asset files
    python tools/species/mekong_giant_catfish.py --layout   writes a texture that shows the layout instead

An adult of 200 cm total length at real size: 16 units to the block, so 32 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's
origin. The tip of the anal fin hangs lowest, just above 0, the belly lies higher. Outline, fins and eye are
measured on a photograph taken from the side, the width on photographs from above and from the front.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "mekong_giant_catfish"
WIDTH, HEIGHT = 512, 512
DENSITY = 17        # texels per unit: a texel is not quite 4 mm of fish
EYE_DENSITY = 34
LENGTH = 32.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Massive as far as the
# pelvic fins, then the belly rises steeply along the anal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (8.00, 8.650, 2.500, 2.700),
    (10.60, 8.900, 1.640, 2.740),
    (12.20, 8.880, 1.350, 2.690),
    (14.20, 8.660, 1.330, 2.460),
    (15.90, 8.440, 1.620, 2.160),
    (17.70, 8.240, 2.080, 1.800),
    (20.30, 8.000, 3.200, 1.330),
    (23.00, 7.640, 4.460, 0.890),
    (24.80, 7.440, 4.800, 0.640),
    (26.40, 7.500, 4.700, 0.370),
])
JOINTS = (14.20, 17.70, 23.00, 26.40)
CHAIN = ("body", "middle", "rear", "tail", "caudal_fin")
AXIS = 6.10                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = np.array([(0.27, 0.010), (0.56, 0.055), (0.82, 0.165), (0.960, 0.360), (1.000, 0.640), (0.82, 0.845), (0.45, 0.965)])
TAIL_SHAPE = np.array([(0.32, 0.022), (0.64, 0.090), (0.87, 0.220), (0.98, 0.400), (1.00, 0.640), (0.76, 0.840), (0.42, 0.955)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Broad and blunt, vaulted above and
# flattened below. Between points 4 and 5 lies the side that carries the eye; it looks a little downwards.
# Rings 0 and 1 are the upper jaw, ring 2 the corner of the mouth.
HEAD = [
    [(0.300, 0.00, 6.80), (0.310, 0.42, 6.78), (0.360, 0.80, 6.72), (0.470, 1.06, 6.60), (0.600, 1.20, 6.42), (0.640, 1.22, 6.10),
     (0.420, 0.82, 6.10), (0.270, 0.42, 6.12), (0.220, 0.00, 6.12)],
    [(0.850, 0.00, 7.06), (0.860, 0.46, 7.03), (0.900, 0.92, 6.92), (0.970, 1.28, 6.72), (1.020, 1.47, 6.42), (1.050, 1.50, 5.93),
     (1.050, 1.00, 5.92), (1.050, 0.50, 5.92), (1.050, 0.00, 5.92)],
    [(1.600, 0.00, 7.26), (1.600, 0.51, 7.22), (1.600, 1.03, 7.10), (1.600, 1.47, 6.82), (1.600, 1.73, 6.38), (1.600, 1.77, 5.66),
     (1.600, 1.60, 4.95), (1.600, 0.96, 4.42), (1.600, 0.00, 4.26)],
    # front and rear edge of the eye
    [(2.350, 0.00, 7.46), (2.350, 0.56, 7.42), (2.350, 1.14, 7.27), (2.350, 1.66, 6.90), (2.350, 1.98, 6.15), (2.350, 1.90, 4.62),
     (2.350, 1.66, 4.08), (2.350, 1.00, 3.78), (2.350, 0.00, 3.70)],
    [(3.900, 0.00, 7.82), (3.900, 0.61, 7.78), (3.900, 1.27, 7.60), (3.900, 1.88, 7.12), (3.900, 2.28, 6.10), (3.900, 2.17, 4.56),
     (3.900, 1.86, 3.90), (3.900, 1.10, 3.46), (3.900, 0.00, 3.38)],
    # the cheek, then the rear edge of the gill cover, which sweeps far forward to the throat
    [(6.300, 0.00, 8.34), (6.300, 0.66, 8.29), (6.300, 1.39, 8.05), (6.350, 2.07, 7.44), (6.400, 2.52, 6.20), (6.200, 2.55, 4.76),
     (5.800, 2.18, 3.76), (5.300, 1.25, 3.24), (4.900, 0.00, 3.20)],
    [(9.200, 0.00, 8.84), (9.250, 0.69, 8.78), (9.450, 1.47, 8.48), (9.750, 2.20, 7.72), (9.650, 2.65, 6.36), (8.800, 2.76, 4.88),
     (7.600, 2.42, 3.74), (6.500, 1.38, 3.06), (5.900, 0.00, 2.98)],
]
STEP = (0.0, 0.0, 0.0, 0.09, 0.17, 0.20, 0.16, 0.05, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.2, 0.64, 1.05, 1.60], [6.12, 6.10, 5.93, 5.66])


def section(ds, share=0.0):
    """Half ring of the trunk; `share` is how much of the tail's shape it has. Each point may sit at its
    own length `d`, which lets a ring sweep."""
    shape = BODY_SHAPE * (1 - share) + TAIL_SHAPE * share
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.02, 0)], axis=1)
    # the flesh of the tail thins out to nothing between the rays, reaching further along the two lobes
    end = section(JOINTS[3], 1) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.12
    end[:, 2] += (1.95, 1.90, 1.78, 1.62, 1.50, 1.50, 1.65, 1.82, 1.95)
    return [
        *head,
        shoulder,
        section([10.90, 10.90, 10.95, 11.05, 11.00, 10.60, 10.00, 9.50, 9.20]),
        section([12.50, 12.50, 12.50, 12.50, 12.50, 12.40, 12.20, 12.00, 11.90]),
        section(JOINTS[0]),
        section(15.90, 0.15),
        section(JOINTS[1], 0.35),
        section(19.50, 0.65),
        section(21.30, 0.85),
        section(JOINTS[2], 1),
        section(24.80, 1),
        section(JOINTS[3], 1),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 6, 10, 12, 15, 17
EYE = dict(d=3.02, y=5.24, radius=0.44)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "caudal": (4, 220), "anal": (116, 220), "dorsal": (234, 220), "pectoral": (303, 220), "pelvic": (398, 220),
          "adipose": (234, 296), "jaw": (303, 296), "eye": (398, 296), "barbel": (440, 296), "mouth": (440, 310), "gills": (450, 310), "lip": (460, 310)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: a strong spine and seven or eight soft rays, short at the base, tall and falling off steeply.
    bases = np.linspace(11.75, 14.05, 8)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(14.30, 11.30), (14.62, 11.42), (14.80, 11.05), (14.72, 10.40), (14.60, 9.80), (14.62, 9.30), (14.80, 8.90)], 8))]
    # Anal: about 35 rays, the front ones by far the longest.
    bases = np.linspace(17.55, 22.95, 24)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(18.10, 1.42), (18.90, 0.72), (19.65, 0.18), (20.15, 0.06), (20.50, 0.42), (20.85, 1.15), (21.40, 2.10), (22.10, 3.05), (22.90, 3.90), (23.65, 4.50)], 24))]
    lowest = int(np.argmin([tip[1] for _, tip in anal]))
    # Adipose fin: a small lobe without rays, its rear free over the back.
    bases = np.linspace(20.60, 21.75, 7)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(21.00, 8.16), (21.55, 8.52), (22.10, 8.72), (22.48, 8.62), (22.50, 8.30), (22.20, 7.98)], 7))]

    # Tail fin: deeply forked, both lobes broad.
    spread = np.linspace(-1, 1, 25)
    share = np.abs(spread)
    knots = [0.0, 0.12, 0.28, 0.44, 0.60, 0.74, 0.85, 0.93, 1.0]
    reach = np.interp(share, knots, [28.55, 28.95, 29.65, 30.35, 30.98, 31.48, 31.82, 32.00, 31.72])
    height = np.interp(share, knots, [0.0, 0.50, 1.20, 1.92, 2.65, 3.34, 3.95, 4.42, 4.62])
    caudal = [((26.65 - 0.30 * abs(s) ** 3, AXIS + 1.42 * s), (r, AXIS + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(3.60, 1.05), (4.15, 0.90), (4.25, 0.45), (3.95, -0.30), (3.40, -0.95), (2.65, -1.45), (1.85, -1.55), (1.20, -1.30)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.50, -0.50, 11), pectoral_tips)]
    pelvic_tips = along_contour([(2.80, 0.95), (3.40, 0.85), (3.55, 0.35), (3.35, -0.40), (2.85, -1.00), (2.10, -1.30), (1.30, -1.15)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.45, -0.45, 9), pelvic_tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7], embed=0.45, pad=0.08),
        "anal": Fin(anal, [0, 4, lowest - 1, lowest + 1, 15, 19, 23], embed=0.45, pad=0.08),
        "adipose": Fin(adipose, [0, 2, 4, 6], embed=0.35, pad=0.06),
        "caudal": Fin(caudal, [0, 3, 8, 12, 16, 21, 24], embed=0.60, pad=0.06),
        "pectoral": Fin(pectoral, [0, 2, 6, 10], embed=0.45, pad=0.08),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], embed=0.60, pad=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([2.360, 4.150, z(9.350)])
PECTORAL_ALONG = unit([0.66, -0.26, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 0.72, -0.62]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.900, 1.960, z(14.900)])
PELVIC_ALONG = unit([0.52, -0.17, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 0.42, -0.55]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It reaches as far forward as the upper one.
JAW = [(0.160, 0.98, 6.09, 5.48), (0.950, 1.46, 5.93, 4.70), (1.760, 1.83, 5.61, 4.12)]

# The only barbels of a grown fish: a tiny one at each side of the upper jaw, as points (d, x, y).
BARBEL = [(0.980, 1.42, 6.12), (1.900, 1.93, 5.62)]


def travelling_curve(reach, waves, cycles=1.0):
    places, widths = np.array(reach, float).T
    return lambda d, phase: np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / LENGTH - cycles * phase))


BODY_PIVOT = 9.0


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 5.2, 0))
    body = model.bone("body", "root", (0, 5.2, z(BODY_PIVOT)))
    trunk = model.bone("middle", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "middle", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", (0, 5.55, z(1.75)))
    model.bone("dorsal_fin_1", "body", (0, top(11.75), z(11.75)))
    model.bone("anal_fin", "rear", (0, bot(17.70), z(17.70)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "middle", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies higher than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MIDDLE else trunk if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # underside of the snout in front of the lower jaw, then the palate
            mesh.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 2 <= k <= 7:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.00, 0.00, 6.34)), ("n1", 1, (0.03, 0.44, 6.33)), ("n2", 2, (0.14, 0.86, 6.30)), ("n3", 3, (0.36, 1.12, 6.25))):
        tip[name] = np.array([x, y, z(d)]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, "n3", "n2"), (3, 4, 5, "n3"), ("n0", "n1", 7, 8), ("n1", "n2", 6, 7), ("n2", "n3", 5, 6)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.2, 0) for j in corners], outward=(0.2 * side, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # The body itself widens forwards, so little narrowing is enough: a steeper sleeve would catch other light than the flank and show as a stripe.
    for index, mesh, slope in ((FIRST_MIDDLE, trunk, 0.11), (FIRST_REAR, rear, 0.05), (FIRST_TAIL, tail, 0.02), (FIRST_CAUDAL, caudal, 0.08)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.10 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.42 if d < 0.5 else 0.0
        return [(0, lip + 0.05, z(d)), (0.55 * w, lip + 0.02, z(d + 0.25 * sweep)), (w, lip - 0.01, z(d + sweep)), (0.92 * w, chin + 0.46 * depth, z(d + sweep)),
                (0.56 * w, chin + 0.09 * depth, z(d + 0.4 * sweep)), (0, chin, z(d + 0.2 * sweep))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=2)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k < 2:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 4, 5], [1, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 2)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (9, 0) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # The tiny barbels: one strip each.
    bx, by = LAYOUT["barbel"]
    for side in (1, -1):
        (d0, x0, y0), (d1, x1, y1) = BARBEL
        points = [(x0, y0 + 0.05, z(d0)), (x1, y1 + 0.03, z(d1)), (x1, y1 - 0.03, z(d1)), (x0, y0 - 0.05, z(d0))]
        body.add([np.array(p) * (side, 1, 1) for p in points], [(bx, by), (bx + 18, by), (bx + 18, by + 3), (bx, by + 3)], outward=(side, 0, 0), island="barbel",
                 attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 4), (4, 4), (4, 5), (3, 5))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.02) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.12) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "adipose"), without=("jaw",), tolerance=0.0135)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Naked skin: slate with a breath of violet on the back, silvery on the flank, white below.
BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.29, 0.38, 0.47, 0.56, 0.68, 0.82, 1.00],
                 [(84, 87, 99), (92, 95, 108), (107, 111, 125), (133, 138, 152), (168, 173, 185), (199, 203, 211), (220, 222, 226), (236, 236, 236), (245, 244, 240), (249, 247, 242)])
LATERAL = ([9.6, 11.5, 14.2, 17.7, 21.0, 24.0, 27.2], [6.75, 6.45, 6.20, 6.10, 6.12, 6.12, 6.10])


def mottling(d, y):
    """Soft clouds in the naked skin, hardly darker than their surroundings."""
    return 0.060 * (noise(d * 1.1, y * 1.5, 4) - 0.5) + 0.040 * (noise(d * 3.1, y * 3.6, 9) - 0.5)


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin: pale. The painters of both use it, so no edge shows."""
    colour = ramp((y - AXIS) / 1.6, [-1.0, -0.4, 0.2, 0.7, 1.0], [(226, 224, 222), (228, 227, 226), (212, 213, 217), (166, 169, 179), (118, 121, 133)])
    return colour * (1 + mottling(d, y))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2

    # Ground: nothing but wide soft gradients. The edge to the white belly runs in slow waves.
    wave = 0.045 * (noise(d * 0.45, t * 3, 1) - 0.5) + 0.020 * (noise(d * 1.6, t * 6, 2) - 0.5)
    place = t * np.interp(d, [9, 14, 20, 25], [1.10, 1.12, 1.12, 1.16]) + wave * step(0.12, 0.4, t)
    colour = ramp(np.clip(place, 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 0.40 + t * 2, t * 3.4, 3)
    colour = mix(colour, (104, 98, 108), 0.35 * step(0.30, 0.12, t) * step(0.25, 0.8, cloud))
    # a hint of rose on the white of belly and shoulder
    colour = mix(colour, (243, 226, 222), 0.45 * step(0.60, 0.80, t) * step(0.35, 0.8, noise(d * 0.5, t * 4, 11)))
    colour *= (1 + 0.05 * (cloud - 0.5) + mottling(d, y))[..., None]

    # The sheen of wet skin: a broad pale band high on the flank, and a darker ridge on the back.
    colour = mix(colour, (226, 229, 236), 0.28 * step(0.13, 0.0, np.abs(t - 0.40 - 0.02 * (noise(d * 0.4, 5, 5) - 0.5))) * (0.6 + 0.4 * noise(d * 0.3, 3, 6)))
    colour = mix(colour, (134, 139, 154), 0.26 * step(0.06, 0.0, np.abs(t - 0.13)) * (0.4 + 0.6 * noise(d * 0.35, 7, 6)))
    colour *= np.interp(k, [0.0, 0.6, 2.0, 4.0, 6.0, 8.0], [0.88, 0.96, 1.0, 1.0, 1.01, 0.99])[..., None]

    # The lateral line is a fine thread, with faint short branches where the segments of the muscle shine through.
    line = np.interp(d, *LATERAL)
    on_line = (d > 9.7) & (d < 27.0)
    colour = mix(colour, (120, 124, 138), 0.38 * step(0.085, 0.02, np.abs(y - line)) * on_line)
    lean = d - 0.45 * np.abs(y - line)
    segment = np.abs((lean / 0.62) % 1 - 0.5) < 0.12
    colour = mix(colour, (128, 132, 146), 0.13 * segment * step(1.1, 0.1, np.abs(y - line)) * on_line * step(9.9, 11.0, d) * step(25, 22, d))

    # Where fins stand on the body.
    colour *= (1 - 0.10 * step(0.05, 0.0, t) * step(11.2, 12.0, d) * step(14.6, 13.8, d))[..., None]
    colour = mix(colour, (214, 212, 214), 0.6 * step(0.10, 0.01, 1 - t) * step(17.0, 18.2, d) * step(23.6, 22.6, d))
    colour = mix(colour, (232, 206, 200), 0.60 * step(1.0, 0.3, np.hypot((d - 9.2) / 0.85, (y - 4.1) / 0.60)))
    # the stalk of the tail turns into the pale root of the fin
    colour = mix(colour, tail_root(d, y), step(23.6, 26.2, d + 0.5 * (noise(d * 1.8, t * 9, 8) - 0.5)))
    # shadow behind the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.26 * step(0.32, 0.02, behind) * step(2.2, 3.2, k) * step(7.6, 6.6, k))[..., None]

    # The gill cover takes on the colours of the shoulder behind it.
    head = mix(paint_head(x, y, d, k, ring, t), colour, 0.55 * step(GILL_RING - 0.9, GILL_RING - 0.2, ring))
    return np.where((ring <= GILL_RING)[..., None], gill_edge(head, k, ring), colour)


def gill_edge(head, k, ring):
    """The pale membrane along the rear edge of the gill cover, the crease in front of it, and its folds on the throat."""
    rim = GILL_RING - ring
    side = step(2.4, 3.4, k) * step(8.0, 7.0, k)
    head = mix(head, (232, 230, 230), 0.60 * side * step(0.14, 0.06, rim))
    head = mix(head, (112, 114, 128), 0.34 * side * step(0.07, 0.02, np.abs(rim - 0.19)) * step(6.8, 5.6, k))
    for at in (0.42, 0.68):
        head *= (1 - 0.07 * step(0.08, 0.02, np.abs(rim - at)) * step(5.8, 6.4, k))[..., None]
    return head


def paint_head(x, y, d, k, ring, t):
    """Slate above, white cheeks and throat; the soft edge between them runs from the mouth just above the eye to the gill cover."""
    crown = np.interp(d, [0.0, 0.85, 1.6, 2.35, 3.9, 6.3, 9.2, 10.0], [6.75, 7.06, 7.26, 7.46, 7.82, 8.34, 8.84, 8.9])
    pale = np.interp(d, [0.0, 1.0, 2.0, 3.0, 4.5, 6.5, 9.5], [6.00, 5.80, 5.45, 5.25, 4.95, 5.00, 5.05]) + 0.28 * (noise(d * 0.9, y * 0.9, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the white begins, 1 on the crown
    head = ramp(share, [-0.30, 0.0, 0.16, 0.34, 0.54, 0.76, 1.0],
                [(249, 247, 243), (238, 236, 235), (213, 213, 219), (172, 175, 188), (130, 133, 148), (101, 104, 117), (86, 88, 100)])
    cloud = noise(d * 0.75, t * 5, 22)
    head = mix(head, (150, 136, 150), 0.22 * step(0.10, 0.35, share) * step(0.95, 0.55, share) * step(0.3, 0.8, cloud))
    head *= (1 + 0.07 * (cloud - 0.5) + 0.04 * (noise(d * 2.4, t * 14, 23) - 0.5))[..., None]
    # the snout is darker, its lip paler and fleshy
    head = mix(head, (92, 94, 106), 0.55 * step(1.7, 0.5, d) * step(0.10, 0.5, share))
    lip = step(0.20, 0.06, np.abs(y - mouth(d) - 0.10)) * (d < 1.75) * (k > 3.5)
    head = mix(head, (196, 176, 176), 0.65 * lip)
    head = mix(head, (92, 80, 86), 0.60 * step(0.10, 0.02, np.abs(y - mouth(d))) * (d < 1.62) * (k > 3.5))
    # fold at the corner of the mouth
    fold, _ = paintkit.polyline_distance(d, y, [(1.60, 5.66), (1.90, 5.40), (2.00, 5.10)])
    head = mix(head, (150, 142, 148), 0.45 * step(0.14, 0.03, fold))

    # Relief: the muscle of the cheek and a shallow groove behind it.
    cheek = step(1.0, 0.1, np.hypot((d - 5.6) / 1.9, (y - 5.5) / 1.5))
    head = mix(head, (232, 232, 236), 0.26 * cheek)
    groove, _ = paintkit.polyline_distance(d, y, [(8.05, 6.70), (7.60, 5.30), (6.70, 4.35), (5.50, 3.75)])
    head *= (1 - 0.065 * step(0.45, 0.05, groove) + 0.04 * step(0.55, 0.32, groove) * step(0.18, 0.32, groove))[..., None]

    # The eye sits in a ring of pale skin. Two nostrils on each side, close behind the lip.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (240, 239, 238), 0.70 * step(1.90, 1.25, socket))
    head = mix(head, (120, 118, 128), 0.45 * step(1.24, 1.08, socket))
    for at_d, at_x in ((0.70, 0.72), (1.34, 0.86)):
        head = mix(head, (40, 40, 50), 0.85 * (np.hypot(d - at_d, x - at_x) < 0.105) * (y > 6.5))
    return head


def paint_jaw(attrs):
    """White like the throat, with a fleshy lip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [2.0, 2.35, 3.0, 4.0, 5.0], [(204, 184, 182), (226, 218, 216), (240, 238, 235), (246, 244, 240), (248, 246, 242)])
    colour = mix(colour, (196, 186, 188), 0.40 * step(1.0, 0.3, d) * step(4.6, 2.6, k))
    return colour * (1 + 0.04 * (noise(d * 1.8, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """A small eye: thin pale golden iris round a large black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(206, 190, 160), (184, 164, 132), (128, 116, 106)])
    colour = np.where((radius < 0.66)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.90)[..., None], (66, 62, 68), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (244, 248, 250), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    s, w = attrs[..., 0], attrs[..., 1]
    return ramp(s, [0.0, 1.0], [(196, 188, 192), (156, 152, 162)]) * (1.04 - 0.14 * w)[..., None]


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


def membrane(m, colours, seed, rays=(92, 94, 106), strength=0.40, thickness=0.036, branch=0.5):
    """Grey skin, darker towards the outer edge, with darker rays that split in two."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.84, 1.0], colours)
    colour *= (1 + 0.08 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.24)
    return mix(colour, rays, strength * ((m.ray < thickness) | twig) * step(0.0, 0.12, m.along))


def spine(p, q, fin, colour, alpha, tint, half=0.10):
    """The stout bony ray in front."""
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < half * (1 - 0.35 * along)
    return mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.90 * hit), alpha | hit


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, [(128, 131, 144), (158, 160, 172), (168, 165, 174), (146, 143, 153), (112, 112, 124)], 41, strength=0.45)
    return spine(p, q, fin, colour, rounded(m, 0.022), [(168, 170, 181), (158, 157, 168), (122, 122, 133)])


def paint_anal(m, p, q, fin):
    return membrane(m, [(244, 241, 239), (236, 232, 232), (218, 214, 217), (190, 187, 194), (150, 149, 160)], 51, rays=(156, 154, 165), strength=0.36), rounded(m, 0.012)


def paint_adipose(m, p, q, fin):
    """Flesh without rays, dark like the back."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(116, 119, 133), (132, 135, 150), (122, 124, 138), (102, 104, 117)])
    return colour * (1 + 0.08 * (noise(p * 2, q * 2, 61) - 0.5))[..., None], m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, [(216, 215, 220), (204, 203, 210), (186, 185, 194), (164, 163, 174), (126, 127, 140)], 71, rays=(122, 122, 135), strength=0.34)
    # the pale flesh of the stalk runs out over the first part of the fin, further along the lobes
    reach = 27.95 + 0.60 * np.minimum(1.0, np.abs(q - AXIS) / 1.7) + 0.35 * (noise(q * 2.2, 3, 72) - 0.5)
    colour = mix(colour, tail_root(p, q), step(0.45, -0.25, p - reach))
    edge = np.minimum(m.position, 1 - m.position)
    return mix(colour, (134, 135, 149), 0.55 * step(0.045, 0.015, edge) * step(26.8, 28.2, p)), rounded(m, 0.012)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(188, 180, 178), (160, 156, 160), (134, 132, 141), (112, 111, 122), (90, 90, 102)], 81, strength=0.42)
    return spine(p, q, fin, colour, rounded(m, 0.022), [(194, 188, 188), (166, 163, 169), (114, 113, 124)], 0.12)


def paint_pelvic(m, p, q, fin):
    colour = membrane(m, [(214, 205, 198), (198, 189, 184), (176, 170, 170), (150, 146, 152), (122, 121, 131)], 91, rays=(122, 119, 128), strength=0.36)
    return colour, rounded(m, 0.022) | (p < 0.05)  # the short rays at the rear would end before the skin


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (186, 128, 126)), ("gills", (150, 146, 154)), ("lip", (190, 166, 166))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def travelling_wave(clip, reach, waves):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the
    middle of the body swings to the side at places (d, units), `waves` how many waves the body holds.
    Every joint is put on the curve, which keeps the stiff pieces looking like one smooth body."""
    curve = travelling_curve(reach, waves)

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 2.0, JOINTS[0]
        slope = (curve(last, phase) - curve(ahead, phase)) / (last - ahead)
        shift = curve(ahead, phase) + slope * (BODY_PIVOT - ahead)
        at, where, directions = curve(last, phase), last, [np.arctan(slope)]
        for d in (*JOINTS[1:], 31.0):
            turn = np.arcsin(np.clip((curve(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(turn)
            at, where = at + (d - where) * np.sin(turn), d
        return shift, np.degrees(directions)

    clip.track("root", "position", lambda phase: (-pose(phase)[0], 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Hovering: the pectoral fins scull slowly, each in its own time, and it breathes.
    idle = animkit.Clip(3.0, 36)
    travelling_wave(idle, [(0, 0.03), (12.0, 0.05), (20.0, 0.22), (32.0, 0.70)], 0.8)
    del idle.bones["root"]
    idle.track("root", "position", lambda phase: (0, 0.06 * sine(phase, 1, 30), 0))
    for side, sign in sides:
        lag = 0 if sign > 0 else 150
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * sine(phase, 2, l + 80), s * (3 + 7 * sine(phase, 2, l)), s * (2 + 8 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1 + 3 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * sine(phase, 1, 160)))
    clips["idle"] = idle

    # Cruising: 0.9 beats a second. The heavy front half hardly sways, the tail carries the wave.
    swim = animkit.Clip(1.1, 22)
    travelling_wave(swim, [(0, 0.42), (7.0, 0.24), (14.2, 0.55), (17.7, 0.95), (23.0, 1.65), (26.4, 2.10), (32.0, 2.80)], 0.74)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 2.5 * sine(phase, 1, 90 * s)), s * (3 + 3 * sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 8, s * (2 + 2 * sine(phase, 1, 60))))
    swim.rotate("anal_fin", lambda phase: (0, 0, 2.5 * sine(phase, 1, 150)))
    clips["swim"] = swim

    # Fleeing: two and a half hard beats a second, the dorsal fin laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.4, 14)
    travelling_wave(dart, [(0, 0.70), (7.0, 0.40), (14.2, 0.90), (17.7, 1.40), (23.0, 2.35), (26.4, 2.85), (32.0, 3.60)], 0.70)
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 24, sign * 2))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: the heavy body curls and slaps down three times, then it lies and gasps.
    flop = animkit.Clip(2.0, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -2.45 + 0.70 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("middle", -9), ("rear", -12), ("tail", -14), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in sides:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (36 - 8 * max(0.0, curl(phase)) if s > 0 else 47), 0))  # the lower one is pressed flat
        flop.hold(f"pelvic_{side}", "rotation", (0, sign * 22, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(4, 2, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
