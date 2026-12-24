"""Black crappie (Pomoxis nigromaculatus): model, texture and animations.

    python tools/species/black_crappie.py            writes the asset files
    python tools/species/black_crappie.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the lower
jaw to the tips of the tail. All measures below are in PERCENT OF THE TOTAL LENGTH, as read off two
photographs taken exactly from the side: `d` behind the tip of the closed lower jaw, `h` above it.
What sets it apart from the sunfishes: the small head with its dip over the large eye, the big, steeply
upturned mouth, and dorsal and anal fins of nearly the same size and shape, the anal even the longer one.
Both sexes look alike; only for some weeks of spawning do males turn darker.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_crappie"
WIDTH, HEIGHT = 512, 256
DENSITY = 108       # texels per unit
EYE_DENSITY = 150
LENGTH = 4.0
PC = LENGTH / 100   # one percent of the length in units
SNOUT = 24.9 * PC   # height of the tip of the jaw: the tips of the long anal fin are at 0


def z(d):
    return d * PC - LENGTH / 2


def y(h):
    return SNOUT + h * PC


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.0, -0.3, 1.5),
    (1.0, 2.6, -2.3, 2.0),
    (2.6, 3.6, -4.4, 2.6),
    (4.5, 3.9, -6.0, 3.1),
    (6.8, 4.2, -7.6, 3.6),
    (10.0, 5.3, -9.5, 4.2),
    (12.5, 7.0, -11.1, 4.6),
    (15.0, 9.0, -12.2, 4.9),
    (20.0, 12.7, -13.6, 5.3),
    (25.0, 15.3, -14.6, 5.6),
    (30.0, 17.0, -15.3, 5.8),
    (35.0, 18.1, -15.7, 5.9),
    (40.0, 18.7, -15.6, 5.9),
    (45.0, 18.4, -15.3, 5.7),
    (50.0, 17.3, -14.8, 5.3),
    (55.0, 15.6, -13.7, 4.8),
    (60.0, 13.2, -11.7, 4.2),
    (65.0, 10.6, -8.9, 3.5),
    (70.0, 8.4, -6.1, 2.8),
    (75.0, 6.9, -4.3, 2.2),
    (80.0, 6.3, -3.8, 1.7),
    (84.0, 6.6, -4.3, 1.3),
    (90.0, 7.4, -5.2, 0.9),
])
MOUTH_CORNER = 6.8
JOINTS = (53.0, 71.0, 84.0)       # body | rear | tail | caudal fin
AXIS = 1.2                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A plate, sharp above and below, but with
# seven facets a side that each look a clearly different way.
BODY_SHAPE = [(0.30, 0.030), (0.63, 0.130), (0.89, 0.290), (1.00, 0.50), (0.87, 0.73), (0.42, 0.965)]
REAR_SHAPE = [(0.34, 0.040), (0.68, 0.150), (0.92, 0.310), (1.00, 0.50), (0.85, 0.73), (0.42, 0.955)]
TAIL_SHAPE = [(0.62, 0.090), (0.62, 0.090), (0.96, 0.310), (1.00, 0.52), (0.60, 0.93), (0.60, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.010, 0.026, 0.028, 0.018, 0.0)  # how far the gill cover stands out from the shoulder, in units


def top(d):
    return y(OUTLINE("top", d))


def bot(d):
    return y(OUTLINE("bot", d))


def half_width(d):
    return OUTLINE("w", d) * PC


def mouth_line(d):
    """Height of the line where the closed jaws meet, in percent: it climbs steeply to the tip."""
    return 1.5 - np.asarray(d) * 6.1 / MOUTH_CORNER


def mouth(d):
    return y(mouth_line(d))


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m + 0.010, z(d))
    return rounded(np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), middle, middle, middle]), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.0], [0.042, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.76, 0.060), (0.93, 0.140), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([18.0, 18.0, 18.0, 17.8, 18.0, 17.0, 14.8, 12.4], [(0.32, 0.028), (0.66, 0.10), (0.90, 0.235), (1.0, 0.61), (0.87, 0.80), (0.42, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it. It is also where the forehead has its dip.
    middle = 11.0
    eye = section([middle, middle, middle, middle, middle, 10.9, 10.0, 9.2], [(0.40, 0.02), (0.72, 0.07), (0.92, 0.2), (1.0, 0.7), (0.90, 0.80), (0.44, 0.970)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (middle - MOUTH_CORNER) / (18.0 - MOUTH_CORNER)
    gill = section([26.0, 26.0, 26.0, 27.6, 28.6, 25.2, 19.6, 15.2], [(0.31, 0.03), (0.64, 0.125), (0.90, 0.290), (1.0, 0.50), (0.90, 0.73), (0.45, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += (0.080, 0.110, 0.110, 0.130, 0.130, 0.110, 0.110, 0.080)
    return [
        snout(1.0, [(0.50, 0.08), (0.84, 0.28), (0.99, 0.62)]),
        snout(3.0, [(0.45, 0.05), (0.80, 0.16), (0.96, 0.42)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([33.0, 33.0, 33.0, 34.0, 34.4, 32.4, 29.4, 27.5], BODY_SHAPE),
        section([39.6, 39.6, 39.6, 40.0, 40.0, 39.6, 39.0, 38.6], BODY_SHAPE),
        section([46.6, 46.6, 46.6, 46.6, 46.6, 46.4, 46.2, 46.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(77.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 10, 12, 14
EYE = dict(d=10.3, h=1.35, radius=0.110)
SOCKET = 1.24    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (396, 2), "mouth": (490, 4), "gills": (490, 14), "stalk": (490, 24), "lip": (490, 34), "pectoral": (396, 123), "anal_1": (390, 174), "maxilla": (472, 176),
          "pelvic": (443, 218), "dorsal_1": (2, 196), "dorsal_2": (88, 172), "jaw": (193, 192), "eye": (228, 212), "anal_2": (268, 162)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES, SOFT = 7, 15            # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them
ANAL_SPINES, ANAL_SOFT = 6, 17
ANAL_SHARED = 4                 # the anal fin begins far in front of the joint: its front spines stand on the body


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return [(np.interp(a, arc, contour[:, 0]), np.interp(a, arc, contour[:, 1])) for a in at]


def upright(bases, tips, edge):
    """Rays of a fin on the midline, from the outline of the body to their tips, in units."""
    return [((d * PC, float(edge(d))), (tip[0] * PC, y(tip[1]))) for d, tip in zip(bases, tips)]


def dorsal_rays():
    """Spines that grow evenly and run without a notch into the high, round soft part."""
    bases = np.concatenate([np.linspace(40.4, 52.4, SPINES), np.linspace(54.0, 68.6, SOFT)])
    spines = [(41.2, 21.6), (43.2, 23.0), (45.6, 24.2), (48.2, 25.1), (50.8, 25.8), (53.4, 26.3), (56.0, 26.7)]
    soft = [(58.2, 27.1), (61.5, 27.2), (65.0, 26.0), (68.3, 23.5), (71.3, 20.0), (73.3, 16.4), (73.8, 13.4), (72.8, 11.1), (71.2, 9.4)]
    return upright(bases, spines + along_contour(soft, SOFT), top)


def anal_rays():
    """The dorsal fin once more, upside down: six spines and an even longer soft part."""
    bases = np.concatenate([np.linspace(44.4, 54.0, ANAL_SPINES), np.linspace(55.4, 71.2, ANAL_SOFT)])
    spines = [(46.0, -18.2), (48.5, -19.8), (51.2, -21.0), (54.0, -22.0), (57.0, -22.9), (60.0, -23.6)]
    soft = [(62.3, -24.2), (66.0, -24.6), (69.6, -24.0), (73.0, -22.0), (75.8, -18.7), (77.2, -15.0), (77.0, -11.5), (75.8, -8.5), (74.0, -6.3)]
    return upright(bases, spines + along_contour(soft, ANAL_SOFT), bot)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, height), in units."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [96.4, 96.7, 98.0, 99.5, 100.2, 98.8, 95.4])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 1.9, 5.2, 8.1, 10.4, 11.4, 11.0])
    caudal = [(((84.3 + 0.8 * (1 - abs(t))) * PC, y(AXIS + 5.2 * t)), (d * PC, y(AXIS + 0.2 + h))) for t, d, h in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [6.5, 9.0, 12.2, 14.6, 15.8, 15.4, 13.4]) * PC
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-30, -8, 6, 10]))
        base = np.array([0.4 * t, 2.1 * t]) * PC
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = np.array([(13.0, 3.3), (13.6, 1.4), (12.2, -0.7), (10.4, -2.4), (8.4, -3.5), (6.4, -4.2)]) * PC
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.2, -1.2, 6) * PC, pelvic_tips)]
    more = dict(pad=0.018, embed=0.045)
    return {
        "dorsal_1": Fin(dorsal[:SPINES + 1], [0, 2, 4, SPINES], **more),
        "dorsal_2": Fin(dorsal[SHARED:], [0, 4, 7, 10, 13, 15], **more),
        "anal_1": Fin(anal[:ANAL_SPINES], [0, 2, 5], **more),
        "anal_2": Fin(anal[ANAL_SHARED:], [0, 5, 9, 12, 15, 18], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 18], pad=0.018, embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.196, y(-5.6), z(29.4)])
PECTORAL_ALONG = unit([0.27, 0.02, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.072, y(-14.6), z(31.5)])
PELVIC_ALONG = unit([0.22, -0.50, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.95, 0]), PELVIC_ALONG))

JAW_PIVOT = np.array([0.0, y(-6.0), z(7.8)])
GAPE = 31  # degrees: the steep jaw drops until it points nearly straight ahead

# The maxilla, the broad thin plate that slides over the corner of the mouth and ends below the eye: points
# along its middle, half its breadth there, and how far it stands out from the skin, in units.
MAXILLA = [((2.0, 0.80), 0.70, 0.006), ((4.8, -1.68), 1.25, 0.012), ((7.9, -4.40), 1.80, 0.014)]


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of a fin overlap they then show the same texels."""
    u, v = LAYOUT[name]
    return np.array([u + (fin.low[0] * DENSITY) % 1, v + 1 - (fin.high[1] * DENSITY) % 1])


def wall(loft, d, h):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 4), range(0, 6), sides=(1,)):
        for corners in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[j] for j in corners])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y(h), 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, y(1.5), 0))
    body = model.bone("body", "root", (0, y(1.5), z(38.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(40.4)), z(40.4)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(JOINTS[0])), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / PC
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.04)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, y(3.0), z(6.0)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.92, 1) + centre - (0, 0, 0.085)
        flats = [Loft.unroll(loft, inner), loft.flat[index]]
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 4, 5, 7]     # the slender tail has five facets
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring = loft.rings[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], patch("stalk", 4), outward=(0, 0, 1), island="stalk")

    add_jaw(jaw, patch)
    add_maxilla(body, loft)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal_1", "body"), ("anal_2", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "anal_1"), without=("jaw",), tolerance=0.0105)
    return model, parts


def add_jaw(jaw, patch):
    """The lower jaw: a deep wedge of its own, so that the mouth can open. It juts out beyond the upper one."""
    def ring(d, scale=1.0, tongue=0.022):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([ring(0.0, 0.95, tongue=0.002), ring(2.6), ring(7.4, 1.012) - (0, 0.012, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            name = "lip" if i == 0 else "mouth"      # in front it shows from above, where the jaw juts out
            jaw.add(points, patch(name, 4), outward=(0, 1, -0.5), island=name)
        else:
            centre = np.mean([p[2] for p in points])
            jaw.add(points, [uv + corner for uv in flat], inside=(0, float(np.mean([p[1] for p in points])) + 0.04, centre + 0.04), island="jaw", attrs=attrs, mirrored=side < 0)
    front, flat = chin.rings[0], chin.flat[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([front[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    lip = np.array([0.86 * half_width(4.2), float(mouth(4.2)) - 0.012, z(4.2)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([lip[0] - 0.012, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.93 * half_width(7.2), y(-5.2), z(7.2)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")


def add_maxilla(body, loft):
    """The plates beside the mouth lie on the cheek and hang a little over the lower jaw."""
    start, end = np.array(MAXILLA[0][0]), np.array(MAXILLA[-1][0])
    along = unit(end - start)
    across = np.array([-along[1], along[0]])    # up and back
    most = max(half for _, half, _ in MAXILLA)

    def skin_at(place):
        """Below the lip there is no skin to lie on: there the plate hangs straight down from its edge."""
        return next((x for x in (wall(loft, *(place + 0.12 * i)) for i in range(30)) if x > 0), 0.0)
    rows = []
    for place, half, out in MAXILLA:
        row = []
        for side in (1, -1):
            d, h = np.array(place) + side * half * across
            p = float((np.array(place) - start) @ along)
            row.append((np.array([skin_at(np.array([d, h])) + out * (1.0 if side < 0 else 0.6), y(h), z(d)]),
                        np.array(LAYOUT["maxilla"]) + 1 + np.array([p, most - side * half]) * PC * DENSITY, (p, side * half, half)))
        rows.append(row)
    # The skin bulges between the corners of the plate: lift those until it lies clear, but only a little,
    # or the plate stands off the lip like a flap.
    for a, b in zip(rows, rows[1:]):
        lack = 0.0
        for s in np.linspace(0.1, 1, 7):
            for t in (0.0, 0.5, 1.0):
                spot = (1 - s) * ((1 - t) * a[0][0] + t * a[1][0]) + s * ((1 - t) * b[0][0] + t * b[1][0])
                place = np.array([(spot[2] + LENGTH / 2) / PC, (spot[1] - SNOUT) / PC])
                lack = max(lack, min(skin_at(place) + 0.003 - spot[0], 0.024))
        for corner, _, _ in (*a, *b):
            corner[0] += lack
    # The upper edge grows out of the cheek, or daylight shows behind it from above.
    for place, row in zip(MAXILLA, rows):
        row[0][0][0] = skin_at(np.array(place[0]) + place[1] * across) + 0.001
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rows, rows[1:]):
            corners = [a[0], b[0], b[1], a[1]]
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=flip * (1, 0, 0), island="maxilla", attrs=[c for _, _, c in corners], mirrored=side < 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (4, 3), (4, 4), (2, 4))])
    normal = normal if normal[0] > 0 else -normal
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

    foot, dome = circle(SOCKET, -0.008), circle(0.80, 0.036)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.014)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as rich as they should.

GIRTH = [0.00, 0.08, 0.18, 0.30, 0.44, 0.58, 0.72, 0.86, 1.00]
SKIN = [(56, 64, 42), (76, 88, 58), (118, 136, 98), (166, 186, 150), (204, 218, 186), (226, 236, 208), (238, 246, 224), (243, 251, 238), (246, 253, 244)]
INK = (34, 40, 38)              # the blotches
SKY = (150, 208, 222)           # the cold shine of the upper flank
BRASS = (222, 226, 142)         # and the warm one below it
SILVER = (252, 253, 242)
HEAD = [(58, 64, 46), (74, 82, 58), (106, 120, 92), (164, 184, 164), (212, 224, 208), (232, 242, 230), (242, 249, 240), (247, 252, 245)]
FIN_DARK, FIN_PALE, FIN_RAY = (60, 66, 64), (196, 204, 180), (90, 98, 90)
PECTORAL = (206, 206, 124)

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another. About forty scales lie along the lateral line.
ROW_ZERO = ([25, 40, 55, 70, 84], [1.8, 2.0, 2.0, 1.6, 1.2])
ROW_WIDTH = ([25, 40, 52, 60, 70, 78, 86], [1.75, 1.75, 1.65, 1.50, 1.30, 1.15, 1.10])
SCALE_LENGTH = ([0, 25, 52, 68, 86], [1.65, 1.65, 1.55, 1.40, 1.25])
_AT = np.linspace(0, 92, 1101)
_COLUMNS = np.concatenate([[0], np.cumsum((_AT[1] - _AT[0]) / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([28, 34, 42, 50, 58, 66, 74, 85], [8.0, 9.4, 9.8, 8.7, 6.4, 3.9, 2.0, 1.2])


def scales(d, h):
    """The scale a place lies on, by row and column, how the place lies on it, along and across from its
    middle, and how near the edge to the next scale is, 0 on the edge. Every other row is shifted by half
    a scale, so that the edges meet as they do in chain mail and not as in a wall of bricks."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    found = []
    for near_row in (-1, 0, 1):
        r = np.round(row) + near_row
        shift = 0.5 * (r % 2)
        for near_column in (-1, 0, 1):
            c = np.floor(along + shift) + near_column
            u, v = along - (c + 0.5 - shift), row - r
            found.append((np.hypot(u, v * 1.05), r, c, u, v))
    away = np.stack([f[0] for f in found])
    best = away.argmin(axis=0)
    r, c, u, v = (np.take_along_axis(np.stack([f[i] for f in found]), best[None], axis=0)[0] for i in (1, 2, 3, 4))
    two = np.partition(away, 1, axis=0)
    return r, c, u, v, two[1] - two[0]


def blotches(d, h, t, r, c, u, v):
    """Strength of the black marks: irregular groups of dark scales without any order, joined to crooked
    chains above the middle of the flank and scattered singly below it."""
    centre_d = d - u * np.interp(d, *SCALE_LENGTH)
    centre_h = h + v * np.interp(d, *ROW_WIDTH)
    cloud = lambda a, b: 0.52 * noise(a * 0.70 + 0.24 * b, b * 0.54, 61) + 0.48 * noise(a * 1.25, b * 1.05, 62)
    luck = paintkit.cell_random(c, r + 40, 63)
    # half of it follows the scales, half the place, which frays the edges without specks
    field = 0.40 * cloud(centre_d, centre_h) + 0.60 * cloud(d, h) + 0.16 * (luck - 0.5)
    limit = np.interp(t, [0.05, 0.16, 0.30, 0.44, 0.58, 0.72, 0.84, 0.92], [0.56, 0.545, 0.525, 0.54, 0.585, 0.625, 0.675, 0.90])
    limit = limit - 0.025 * step(60, 74, d) * step(0.75, 0.5, t) + 0.05 * step(34, 28, d)
    return step(limit - 0.01, limit + 0.035, field) * np.interp(t, [0.0, 0.10, 0.26, 0.40, 0.6, 0.9], [0.55, 0.70, 0.80, 0.95, 0.92, 0.70])


def flank(d, h, t):
    """Skin with its scales behind the head: `d` and unrolled height `h` in percent, `t` the way round the girth."""
    colour = ramp(np.clip(t + 0.04 * (noise(d * 0.12, h * 0.2, 1) - 0.5), 0, 1), GIRTH, SKIN)
    sky = np.interp(t, [0.10, 0.22, 0.40, 0.58], [0, 1, 0.8, 0]) * (0.40 + 0.60 * noise(d * 0.13, h * 0.22, 21))
    colour = mix(colour, SKIN[0], 0.75 * step(46, 26, d) * step(0.20, 0.06, t))     # the nape is the darkest part
    colour = mix(colour, SKY, 0.52 * sky)
    brass = np.interp(t, [0.26, 0.45, 0.66, 0.85], [0.2, 1, 0.9, 0]) * step(0.35, 0.75, noise(d * 0.12 + 7, h * 0.18, 22))
    colour = mix(colour, BRASS, 0.42 * brass)

    shown = np.interp(t, [0.01, 0.05, 0.80, 0.95], [0, 1, 1, 0.25])
    r, c, u, v, edge = scales(d, h)
    chance = paintkit.cell_random(c, r + 40, 5)
    patch = (np.hypot((u + 0.08) / 0.34, v / 0.40) < 1) * np.interp(t, [0.05, 0.22, 0.60, 0.85], [0.25, 0.75, 1.0, 0.6])
    colour = mix(colour, SILVER, 0.50 * shown * patch * (0.25 + 0.75 * chance))
    rim = (edge < 0.20) & (u > -0.10)
    colour = mix(colour, (92, 108, 88), 0.26 * shown * rim * np.interp(t, [0.1, 0.5, 0.9], [1.0, 0.60, 0.25]))
    # on nape and back a golden green glint on each scale
    colour = mix(colour, (168, 178, 104), 0.40 * shown * patch * step(0.24, 0.10, t))
    return mix(colour, INK, 0.90 * shown * blotches(d, h, t, r, c, u, v))


def paint_skin(attrs):
    x, height, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, height, h = (d + LENGTH / 2) / PC, (height - SNOUT) / PC, (h - SNOUT) / PC

    colour = flank(d, h, t)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.02, 1.05, 1.03, 1.0, 0.97, 0.98, 0.99])[..., None]
    line = np.abs(height - np.interp(d, *LATERAL_LINE)) < 0.24
    colour = mix(colour, (74, 86, 70), 0.50 * line * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.6) * (d > 29.5) * (d < 84) * (t < 0.7))
    # the last scales take on the tone of the fin they end on
    colour = mix(colour, FIN_DARK, 0.62 * step(79.5, 85.0, d))
    colour *= np.interp(ring, [FIRST_CAUDAL - 0.02, FIRST_CAUDAL], [1.0, 0.74])[..., None]     # there the skin turns towards the light behind
    colour *= (1 - 0.22 * (t < 0.025) * (d > 40) * (d < 70) - 0.07 * (t > 0.975) * (d > 44) * (d < 72))[..., None]     # a dark line where the fins stand on the body
    # the dark, fleshy root of the pectoral fin, and the shadow behind the gill cover
    colour = mix(colour, (96, 92, 64), 0.72 * step(1.1, 0.7, np.hypot((d - 29.2) / 1.5, (height + 5.6) / 2.7)))
    colour *= (1 - 0.34 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 6.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(height, d, k, ring, t, h), colour)


PREOPERCLE = [(16.2, 6.2), (17.0, 2.5), (17.2, -2.0), (16.4, -6.0), (14.0, -8.4), (11.0, -8.6)]


def paint_head(height, d, k, ring, t, h):
    """Dark olive crown and snout, silvery cheek and gill cover with a breath of green and blue, white throat."""
    # by height rather than girth, because the head tapers: 0 on its upper edge, 1 on the throat
    low = np.interp(d, [0, 6.8, 12, 20, 28], [-2.0, -7.0, -10.5, -13.4, -15.0])
    fall = np.clip((OUTLINE("top", d) - height) / (OUTLINE("top", d) - low), 0, 1)
    fall = np.where(k < 1, np.minimum(fall, t), fall) + 0.06 * (noise(d * 0.5, height * 0.5, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), [0.00, 0.10, 0.22, 0.36, 0.50, 0.66, 0.84, 1.00], HEAD)
    head = mix(head, HEAD[1], 0.62 * step(8.0, 3.0, d) * step(0.62, 0.30, fall))     # the dusky snout
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    cold = np.exp(-((d - 21.5) / 4.5) ** 2 - ((height - 3.2) / 4.5) ** 2) + 0.35 * np.exp(-((d - 13) / 3.0) ** 2 - ((height + 4.5) / 2.6) ** 2)
    head = mix(head, SKY, 0.62 * np.clip(cold, 0, 1) * (0.45 + 0.55 * noise(d * 0.5, height * 0.5, 27)) * sides)
    head = mix(head, BRASS, 0.30 * np.exp(-((d - 22.5) / 4.0) ** 2 - ((height + 4.0) / 3.0) ** 2) * sides)
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.03, 1.03, 1.0, 0.98, 0.99])[..., None]
    head *= (1 + 0.09 * (noise(d * 0.6, height * 0.55, 2) - 0.5))[..., None]

    # Scales of the nape run on from the back.
    nape = step(13.0, 18.0, d + 2.5 * (noise(d * 0.5, h * 0.5, 23) - 0.5)) * step(5.2, 9.0, height + 0.10 * (20 - d) + 2.0 * (noise(d * 0.7, h * 0.7, 24) - 0.5)) * step(0.015, 0.04, t)
    head = mix(head, flank(d, h, t), nape)
    socket = np.hypot(d - EYE["d"], height - EYE["h"]) / (EYE["radius"] / PC)

    # Loose dusky flecks: many on the upper gill cover, few on the cheek.
    fleck = step(0.55, 0.62, noise(d * 0.95 + 3, height * 1.05, 9) * 0.70 + noise(d * 2.1, height * 2.1, 14) * 0.30)
    where = np.clip(np.exp(-((d - 21.5) / 5.0) ** 2 - ((height - 4.0) / 3.6) ** 2) + 0.35 * step(12, 15, d) * step(-9.5, -5.5, height), 0, 1)
    head = mix(head, (84, 98, 86), 0.62 * fleck * where * sides * (socket > 1.3))

    # Relief from soft light and shade: the edge of the preopercle and the gill cover behind it.
    line, _ = paintkit.polyline_distance(d, height, PREOPERCLE)
    behind = (d > np.interp(height, [-8.6, -8.4, -6.0, -2.0, 2.5, 6.2], [11.0, 14.0, 16.4, 17.2, 17.0, 16.2])) & (height < 7)
    head *= (1 - 0.15 * sides * (~behind) * (d > 9) * (height < 6) * step(1.3, 0.2, line))[..., None]
    head = mix(head, SILVER, 0.36 * behind * sides * step(0.25, 0.7, line) * step(2.4, 0.9, line) * step(6.5, 2.5, height))
    head = mix(head, (112, 122, 108), 0.52 * sides * (line < 0.22) * step(6.5, 4.5, height))
    # the seam below the gill cover, and its hind edge: a pale membrane with a dark smudge at its point
    seam, _ = paintkit.polyline_distance(d, height, [(18.0, -9.2), (22.0, -7.4), (25.2, -3.6)])
    head *= (1 - 0.13 * sides * (seam < 0.26))[..., None]
    head = mix(head, (250, 240, 228), 0.50 * (ring > GILL_RING - 0.07) * (k > 3.9) * (k < 6.7))
    head = mix(head, (66, 74, 70), 0.72 * step(1.1, 0.6, np.hypot((d - 26.6) / 1.7, (height - 1.6) / 1.9) + 0.5 * (noise(d, height, 33) - 0.5)))

    head *= (1 - 0.30 * step(1.50, 1.18, socket) * sides)[..., None]     # the socket
    # The upper lip and a fold behind it; two nostrils in front of the eye.
    above = (height - mouth_line(d)) * 0.74        # distance from the cleft
    front = (d < 7.2) & (height > mouth_line(d) - 0.3)
    head = mix(head, (150, 156, 136), 0.80 * front * (above < 1.0) * step(5.0, 3.5, d))
    head = mix(head, (66, 72, 56), 0.50 * front * (above >= 1.0) * (above < 1.35) * step(4.0, 3.0, d))
    head = mix(head, (70, 58, 52), 0.80 * front * (above < 0.22) * (d < 6.9))
    for place in ((5.0, 2.7), (6.4, 3.1)):
        head = mix(head, (38, 42, 34), 0.85 * (np.hypot(d - place[0], height - place[1]) < 0.33))
    return head


def paint_jaw(attrs):
    """Dusky tip and lip, silvery white chin."""
    d, k, ring = (attrs[..., 2] + LENGTH / 2) / PC, attrs[..., 3], attrs[..., 4]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(168, 172, 148), (206, 210, 188), (230, 232, 216), (242, 248, 238), (246, 252, 244)])
    colour = mix(colour, (104, 112, 88), 0.75 * step(3.4, 0.6, d + 1.2 * (noise(d * 0.9, k * 3, 6) - 0.5)) * step(3.8, 2.0, k))
    colour *= (1 + 0.07 * (noise(d * 0.7, k * 5, 7) - 0.5))[..., None]
    colour = mix(colour, (112, 118, 100), 0.45 * (np.abs(k - 1.62) < 0.12) * step(0.8, 1.8, d))      # fold under the lower lip
    return mix(colour, (70, 58, 52), 0.60 * (k < 1.10))


def paint_maxilla(attrs):
    """A thin pale plate, brightest along its middle, rounded behind, with a dusky upper edge."""
    p, q, half = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    v = q / np.maximum(half, 1e-6)
    colour = ramp(v, [-1.0, -0.72, -0.2, 0.45, 0.80, 1.0], [(148, 154, 136), (218, 222, 208), (244, 245, 234), (232, 236, 222), (184, 192, 174), (128, 136, 116)])
    colour = mix(colour, (132, 138, 116), 0.55 * step(3.2, 0.4, p))
    length = float(np.hypot(*np.subtract(MAXILLA[-1][0], MAXILLA[0][0])))
    colour = mix(colour, (140, 146, 128), 0.45 * (np.hypot(np.clip(p - (length - 1.7), 0, None) / 1.7, v * 0.92) > 0.84))
    colour *= (1 + 0.06 * (noise(p * 0.9, q * 0.9, 51) - 0.5))[..., None]
    return colour, np.hypot(np.clip(p - (length - 1.7), 0, None) / 1.7, v * 0.92) < 1.03


def paint_eye(attrs):
    """Large black pupil with a thin golden ring, an iris of brass and brown, darker above; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(196, 162, 78), (148, 118, 62), (78, 70, 50)])
    colour = np.where((radius > 0.86)[..., None], ramp(b, [-0.9, 0.9], [(112, 98, 62), (52, 50, 40)]), colour)
    colour = np.where((radius < 0.64)[..., None], ramp(b, [-0.6, 0.6], [(246, 214, 118), (196, 162, 88)]), colour)
    colour = np.where((radius < 0.55)[..., None], (13, 15, 18), colour)
    rim = ramp(b, [-1.3, -0.3, 0.5, 1.3], [(206, 214, 200), (178, 190, 172), (126, 138, 112), (84, 92, 68)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.97) & (radius <= 1.06))[..., None], (62, 66, 52), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 248, 246), colour)


THIN = 0.0052   # half a ray, a little more than half a texel


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


def lengths_of(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def netting(m, rays, spacing, size, start=1.2):
    """The pale spots in the black netting: one row of them on every membrane, set off against the next
    row by half a step. Returns how strongly a place shows them."""
    way = m.along * np.interp(m.cell + m.across, np.arange(len(rays)), lengths_of(rays)) / PC   # from the base, in percent
    at = way / spacing + 0.5 * (m.cell % 2)
    number = np.floor(at)
    big = size * (0.80 + 0.40 * paintkit.cell_random(m.cell, number, 71))
    away = np.hypot((at - number - 0.5) * spacing * 0.86, (m.across - 0.5) * m.gap / PC)
    return step(big + 0.12, big - 0.14, away) * (way > start) * m.inside


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays = dorsal_rays()
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.3, 0.85, 1.0], [(84, 92, 74), FIN_DARK, (66, 72, 68), (52, 58, 56)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, FIN_RAY, THIN, 0.55, branch=2.0), colour)
    colour = mix(colour, FIN_PALE, netting(m, rays, 2.0, 0.50) * np.interp(place, [0, 4, 8, 20], [0.45, 0.65, 0.88, 0.85]))
    colour = np.where(((m.ray < 0.0070) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(118, 126, 104), (140, 148, 124), (190, 196, 172)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 3, SPINES - 1], [0.42, 0.30, 0.12])
    limit = np.where(soft & (m.cell >= SPINES), 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1) ** 0.6))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0070)) & (m.along <= 1.02))


def paint_anal(m, first, last):
    """As the dorsal fin, but towards the edge in front the spots run together to pale streaks between the rays."""
    rays = anal_rays()
    place = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.3, 0.85, 1.0], [(96, 104, 86), FIN_DARK, (64, 70, 66), (52, 58, 56)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 17) - 0.5))[..., None]
    soft = m.cell >= ANAL_SPINES - 1
    streak = step(0.36, 0.22, np.abs(m.across - 0.5)) * step(0.30, 0.52, m.along) * step(15.5, 11.5, place) * np.interp(m.along, [0.5, 0.9, 1.0], [1, 1, 0.4])
    colour = mix(colour, (176, 188, 164), 0.62 * streak)
    colour = np.where(soft[..., None], rays_of(m, colour, FIN_RAY, THIN, 0.45, branch=2.0), colour)
    colour = mix(colour, FIN_PALE, netting(m, rays, 2.0, 0.50) * np.clip(0.88 - 0.75 * streak, 0, 1) * np.interp(place, [0, 5, 9], [0.45, 0.7, 1.0]))
    colour = np.where(((m.ray < 0.0070) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(134, 142, 118), (160, 168, 144), (204, 208, 186)]), colour)
    notch = np.interp(m.cell, [0, 3, ANAL_SPINES - 1], [0.42, 0.28, 0.10])
    limit = np.where(m.cell >= ANAL_SPINES, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1) ** 0.6))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0070)) & (m.along <= 1.02))


def paint_caudal(m, rays):
    """The same netting; the spots stand in arcs that follow the hind edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.85, 1.0], [(74, 82, 72), (60, 66, 62), (62, 68, 66), (50, 56, 54)])
    colour *= (1 + 0.10 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, FIN_RAY, THIN, 0.50, branch=2.0)
    colour = mix(colour, FIN_PALE, 0.86 * netting(m, rays, 1.95, 0.46, start=2.6))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pelvic(m):
    """Whitish, dusky towards the tips, with a paler spine in front."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(232, 236, 220), (208, 214, 192), (152, 160, 140)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (134, 140, 116), THIN, 0.45, first=1)
    colour = mix(colour, (226, 230, 214), 0.70 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pectoral(m, attrs):
    """Clear in life: the flank behind it shows softly through a yellowish veil with rays, and a few black flecks sit on it."""
    p, q = attrs[..., 0], attrs[..., 1]
    spot = PECTORAL_ORIGIN + p[..., None] * PECTORAL_ALONG + q[..., None] * PECTORAL_ACROSS
    d, h = (spot[..., 2] + LENGTH / 2) / PC, (spot[..., 1] - SNOUT) / PC
    t = np.interp(h, [-15.0, -8.0, 1.0, 5.0], [0.90, 0.72, 0.50, 0.41])
    colour = mix(flank(d, h, t), PECTORAL, np.interp(m.along, [0.0, 0.3, 1.0], [0.95, 0.80, 0.66]))
    colour = rays_of(m, colour, (112, 112, 62), THIN, 0.50, branch=2.0)
    fleck = step(0.66, 0.72, noise(p / PC * 0.75, q / PC * 1.0, 15)) * step(0.15, 0.3, m.along)
    colour = mix(colour, (72, 76, 52), 0.62 * fleck)
    colour = mix(colour, (104, 100, 62), 0.55 * (m.position < 0.05) + 0.45 * step(0.14, 0.0, m.along) * (m.position >= 0.05))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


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
    for name, plain in (("mouth", (226, 206, 196)), ("gills", (112, 92, 80)), ("stalk", (74, 82, 72)), ("lip", (138, 142, 122))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_2"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    dorsal, anal = dorsal_rays(), anal_rays()
    painters = {"dorsal_1": (dorsal, lambda m: paint_dorsal(m, 0, SHARED)), "dorsal_2": (dorsal, lambda m: paint_dorsal(m, SHARED, len(dorsal))),
                "anal_1": (anal, lambda m: paint_anal(m, 0, ANAL_SHARED)), "anal_2": (anal, lambda m: paint_anal(m, ANAL_SHARED, len(anal))),
                "pelvic": (parts["pelvic"].rays, paint_pelvic), "caudal": (parts["caudal"].rays, lambda m: paint_caudal(m, parts["caudal"].rays)),
                "pectoral": (parts["pectoral"].rays, lambda m: paint_pectoral(m, attrs))}
    for name, (rays, painter) in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "maxilla", WIDTH, HEIGHT)
    plate, shown = paint_maxilla(attrs)
    colour[mask], alpha[mask] = plate[mask], shown[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = (JOINTS[0] - 40.4) * PC
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering in loose company beside sunken wood: the pectoral fins scull in turn while the two great
    # fins above and below ripple against each other to hold the fish in place.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.4, 50), ("tail", 2.8, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-20 + 22 * animkit.sine(phase, 2, l)), s * 14 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.2 * animkit.sine(phase, 2, 40), 2.2 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.2 * animkit.sine(phase, 2, 70), 2.2 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second, carried by the rear body.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.5, 50), ("tail", 9.5, 100), ("caudal_fin", 15.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-3 + 9 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (12, 0, sign * 5))
    fold_dorsal(swim, 0.050, 0.025)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 7, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 12, sign * 8))
    fold_dorsal(dart, 0.140, 0.120)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(y(1.5)) - half_width(40.0) - 0.02
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -rest + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (6 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
