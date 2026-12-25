"""Rock bass (Ambloplites rupestris): model, texture and animations.

    python tools/species/rock_bass.py            writes the asset files
    python tools/species/rock_bass.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the tip of the lower
jaw to the tips of the tail. All measures below are in PERCENT OF THE TOTAL LENGTH, as read off
photographs taken exactly from the side: `d` behind the tip of the closed lower jaw, `h` above it.
What sets it apart from the other sunfishes: the big red eye, the large mouth that reaches below its middle, a
thick oval body whose back runs nearly level under the eleven low spines, six spines in the anal fin, and rows
of dark dots along the flank, one on the base of every scale. Both sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "rock_bass"
WIDTH, HEIGHT = 512, 256
DENSITY = 150       # texels per unit
EYE_DENSITY = 175
LENGTH = 2.88
PC = LENGTH / 100   # one percent of the length in units
SNOUT = 20.3 * PC   # height of the tip of the jaw: the tips of pelvic and anal fins are just above 0


def z(d):
    return d * PC - LENGTH / 2


def y(h):
    return SNOUT + h * PC


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.7, -0.5, 1.7),
    (1.0, 2.8, -1.7, 2.5),
    (3.0, 5.0, -3.0, 3.4),
    (5.0, 6.7, -4.1, 4.1),
    (7.4, 8.5, -5.4, 4.8),
    (10.0, 10.3, -6.5, 5.4),
    (12.5, 11.9, -7.4, 5.9),
    (15.0, 13.6, -8.3, 6.3),
    (17.5, 15.3, -9.1, 6.7),
    (20.0, 16.8, -9.8, 7.0),
    (25.0, 19.1, -10.9, 7.5),
    (30.0, 20.6, -11.7, 7.7),
    (33.5, 21.1, -12.0, 7.7),
    (40.0, 20.9, -12.3, 7.5),
    (45.0, 20.5, -12.4, 7.1),
    (50.0, 19.9, -12.1, 6.6),
    (55.0, 19.0, -11.2, 5.9),
    (60.0, 17.1, -9.5, 5.1),
    (65.0, 14.0, -7.1, 4.2),
    (70.0, 10.4, -5.0, 3.4),
    (75.0, 8.2, -4.2, 2.7),
    (79.0, 7.6, -4.3, 2.2),
    (84.0, 8.1, -4.9, 1.7),
    (90.0, 8.9, -5.7, 1.1),
])
MOUTH_CORNER = 7.4
JOINTS = (53.0, 72.6, 84.0)       # body | rear | tail | caudal fin
AXIS = 1.6                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Thicker than most sunfishes, with
# seven facets a side that each look a clearly different way.
BODY_SHAPE = [(0.31, 0.026), (0.65, 0.115), (0.90, 0.270), (1.00, 0.50), (0.89, 0.74), (0.48, 0.955)]
REAR_SHAPE = [(0.34, 0.040), (0.68, 0.150), (0.92, 0.310), (1.00, 0.50), (0.85, 0.73), (0.42, 0.955)]
TAIL_SHAPE = [(0.62, 0.090), (0.62, 0.090), (0.96, 0.310), (1.00, 0.52), (0.60, 0.93), (0.60, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.25, 0.65, 0.70, 0.45, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return y(OUTLINE("top", d))


def bot(d):
    return y(OUTLINE("bot", d))


def half_width(d):
    return OUTLINE("w", d) * PC


def mouth_line(d):
    """Height of the line where the closed jaws meet, in percent: it climbs to the tip."""
    return 0.9 - np.asarray(d) * 4.8 / MOUTH_CORNER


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
    middle = (0, m + 0.25 * PC, z(d))
    return rounded(np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), middle, middle, middle]), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.0], [1.05 * PC, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.010), (0.75, 0.030), (0.93, 0.070), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([19.4, 19.4, 19.4, 19.2, 19.4, 18.0, 15.4, 13.0], [(0.32, 0.022), (0.66, 0.075), (0.91, 0.165), (1.0, 0.60), (0.87, 0.80), (0.42, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    middle = 11.8
    eye = section([middle, middle, middle, middle, middle, 11.6, 10.6, 9.7], [(0.40, 0.02), (0.72, 0.07), (0.92, 0.2), (1.0, 0.7), (0.90, 0.80), (0.44, 0.970)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (middle - MOUTH_CORNER) / (19.4 - MOUTH_CORNER)
    gill = section([27.4, 27.4, 27.4, 29.2, 30.2, 26.6, 20.6, 16.0], [(0.31, 0.03), (0.64, 0.125), (0.90, 0.290), (1.0, 0.50), (0.90, 0.73), (0.45, 0.965)])
    shoulder = gill - PC * np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.1, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.0, 2.75, 2.75, 3.25, 3.25, 2.75, 2.75, 2.0]) * PC
    return [
        snout(1.0, [(0.50, 0.08), (0.84, 0.28), (0.99, 0.62)]),
        snout(3.0, [(0.45, 0.05), (0.80, 0.16), (0.96, 0.42)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34.0, 34.0, 34.0, 35.0, 35.6, 33.6, 30.4, 28.4], BODY_SHAPE),
        section([43.6, 43.6, 43.6, 43.8, 43.8, 43.4, 42.8, 42.4], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.6, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=11.3, h=5.2, radius=3.55 * PC)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (386, 2), "mouth": (480, 4), "gills": (488, 4), "stalk": (496, 4), "lip": (504, 4), "jaw": (470, 42), "pectoral": (381, 126), "eye": (466, 120), "maxilla": (466, 166),
          "dorsal_1": (2, 181), "dorsal_2": (253, 168), "anal_2": (134, 181), "anal_1": (379, 181), "pelvic": (436, 187)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

DORSAL_START = 33.6
SPINES, SOFT = 11, 12           # rays of the dorsal fin
SHARED = 7                      # the spine at the joint: both parts show the membrane behind it, so no slit opens between them
ANAL_SPINES, ANAL_SOFT = 6, 10
ANAL_SHARED = 2                 # the anal fin begins in front of the joint: its front spines stand on the body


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
    """Eleven low spines of nearly one height, joined to a higher, round soft part."""
    bases = np.concatenate([np.linspace(DORSAL_START, 60.6, SPINES), np.linspace(62.2, 70.6, SOFT)])
    spines = [(34.4, 24.6), (36.9, 26.7), (40.3, 28.2), (43.9, 28.8), (47.6, 28.8), (51.2, 28.4), (54.7, 27.8), (57.9, 27.0), (60.9, 26.2), (63.7, 25.7), (66.4, 25.8)]
    soft = [(69.0, 26.5), (71.8, 26.6), (75.0, 25.3), (77.4, 22.4), (78.3, 18.4), (77.6, 14.4), (75.8, 11.2), (73.6, 9.4)]
    return upright(bases, spines + along_contour(soft, SOFT), top)


def anal_rays():
    """Six spines that grow slowly, then a rounded soft part nearly as large as that of the dorsal fin."""
    bases = np.concatenate([np.linspace(47.6, 59.4, ANAL_SPINES), np.linspace(60.8, 69.6, ANAL_SOFT)])
    spines = [(48.7, -14.6), (51.8, -16.0), (55.2, -16.7), (58.6, -17.0), (62.0, -17.4), (65.2, -18.0)]
    soft = [(68.0, -18.7), (71.2, -18.9), (74.2, -17.4), (76.4, -14.2), (76.9, -10.6), (75.4, -7.2), (72.4, -4.9)]
    return upright(bases, spines + along_contour(soft, ANAL_SOFT), bot)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, height), in units."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [97.0, 97.2, 98.4, 99.7, 100.0, 98.2, 94.6])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 2.0, 5.6, 9.0, 11.7, 12.9, 12.7])
    caudal = [(((84.3 + 0.8 * (1 - abs(t))) * PC, y(AXIS + 6.2 * t)), (d * PC, y(AXIS + 0.2 + h))) for t, d, h in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [6.8, 9.2, 12.0, 14.0, 14.8, 14.2, 12.0]) * PC
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-30, -8, 6, 10]))
        base = np.array([0.4 * t, 2.3 * t]) * PC
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = np.array([(12.0, 3.4), (13.8, 1.7), (13.0, -0.8), (11.2, -2.9), (8.8, -4.3), (6.4, -5.0)]) * PC
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.2, -1.2, 6) * PC, pelvic_tips)]
    more = dict(pad=0.45 * PC, embed=1.1 * PC)
    return {
        "dorsal_1": Fin(dorsal[:SHARED + 2], [0, 2, 5, SHARED + 1], **more),
        "dorsal_2": Fin(dorsal[SHARED:], [0, 4, 8, 11, 13, 15], **more),
        "anal_1": Fin(anal[:ANAL_SHARED + 2], [0, 1, 3], **more),
        "anal_2": Fin(anal[ANAL_SHARED:], [0, 4, 7, 9, 11, 13], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 18], pad=0.45 * PC, embed=2.0 * PC),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.75 * PC, y(-3.0), z(31.4)])
PECTORAL_ALONG = unit([0.27, 0.02, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9 * PC, y(-11.0), z(30.4)])
PELVIC_ALONG = unit([0.22, -0.46, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.95, 0]), PELVIC_ALONG))

JAW_PIVOT = np.array([0.0, y(-4.9), z(8.9)])
GAPE = 32  # degrees

# The maxilla, the broad thin plate that slides over the corner of the mouth and ends below the eye: points
# along its middle, half its breadth there, and how far it stands out from the skin.
MAXILLA = [((1.8, 0.55), 0.50, 0.25), ((4.4, -0.95), 0.85, 0.35), ((7.2, -2.55), 1.30, 0.45), ((10.3, -4.15), 1.75, 0.45)]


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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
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
        return 0.0, float(top(d) + min(bot(d), top(d) - PC)) / 2, z(d)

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
        inner = (ring - centre) * (0.70, 0.92, 1) + centre - (0, 0, 2.1 * PC)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "anal_1"), without=("jaw",), tolerance=0.018)
    return model, parts


def add_jaw(jaw, patch):
    """The lower jaw: a deep wedge of its own, so that the mouth can open. It juts out beyond the upper one."""
    def ring(d, scale=1.0, tongue=0.55 * PC):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] + 0.1 * PC, z(d)), *below], d)
    chin = Loft([ring(0.0, 0.95, tongue=0.05 * PC), ring(2.6), ring(7.9, 1.012) - (0, 0.3 * PC, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            name = "lip" if i == 0 else "mouth"      # in front it shows from above, where the jaw juts out
            jaw.add(points, patch(name, 4), outward=(0, 1, -0.5), island=name)
        else:
            centre = np.mean([p[2] for p in points])
            jaw.add(points, [uv + corner for uv in flat], inside=(0, float(np.mean([p[1] for p in points])) + PC, centre + PC), island="jaw", attrs=attrs, mirrored=side < 0)
    front, flat = chin.rings[0], chin.flat[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([front[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    lip = np.array([0.86 * half_width(4.2), float(mouth(4.2)) - 0.3 * PC, z(4.2)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([lip[0] - 0.3 * PC, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.93 * half_width(7.7), y(-4.0), z(7.7)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")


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
            row.append((np.array([skin_at(np.array([d, h])) + out * PC * (1.0 if side < 0 else 0.6), y(h), z(d)]),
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
                lack = max(lack, min(skin_at(place) + 0.12 * PC - spot[0], PC))
        for corner, _, _ in (*a, *b):
            corner[0] += lack
    # The upper edge grows out of the cheek, or daylight shows behind it from above.
    for place, row in zip(MAXILLA, rows):
        row[0][0][0] = skin_at(np.array(place[0]) + place[1] * across) + 0.17 * PC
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

    foot, dome = circle(SOCKET, -0.2 * PC), circle(0.80, 0.9 * PC)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.8 * PC)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as rich as they should.

GIRTH = [0.00, 0.08, 0.18, 0.30, 0.44, 0.58, 0.72, 0.86, 1.00]
SKIN = [(66, 60, 30), (88, 78, 38), (134, 116, 52), (188, 162, 74), (226, 200, 98), (242, 220, 126), (250, 234, 168), (252, 242, 208), (252, 245, 226)]
INK = (52, 38, 18)              # the saddles
MARK = (74, 58, 26)             # the marks on the scales
GOLD = (255, 222, 88)           # the glint of single scales
PEARL = (255, 246, 206)
HEAD = [(64, 58, 32), (80, 72, 38), (120, 104, 50), (182, 156, 72), (232, 204, 98), (248, 228, 150), (250, 238, 200), (250, 242, 222)]
FIN_DARK, FIN_RAY = (104, 78, 36), (142, 112, 50)
PECTORAL = (222, 196, 74)

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another. About forty scales lie along the lateral line.
ROW_ZERO = ([25, 40, 55, 70, 84], [4.4, 4.4, 4.0, 2.8, 1.6])
ROW_WIDTH = ([25, 40, 52, 60, 70, 78, 86], [2.35, 2.40, 2.25, 1.95, 1.60, 1.40, 1.40])
SCALE_LENGTH = ([0, 25, 52, 68, 86], [1.90, 1.90, 1.80, 1.65, 1.50])
_AT = np.linspace(0, 92, 1101)
_COLUMNS = np.concatenate([[0], np.cumsum((_AT[1] - _AT[0]) / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([29, 35, 43, 51, 59, 67, 75, 85], [10.4, 12.4, 13.0, 12.4, 10.2, 6.4, 3.4, 1.6])

# Broad dusky saddles across the back and a few blotches lower down: middle (d and share of the girth), half
# length, half height as a share of the girth, strength.
SADDLES = [
    (25.0, 0.10, 2.6, 0.13, 0.7), (36.0, 0.12, 3.4, 0.17, 0.9), (47.6, 0.12, 3.6, 0.18, 1.0), (59.0, 0.14, 3.2, 0.20, 1.0), (69.4, 0.18, 2.4, 0.22, 0.9), (78.6, 0.24, 2.0, 0.24, 0.8),
    (41.4, 0.44, 2.4, 0.09, 0.55), (53.6, 0.42, 2.6, 0.10, 0.60), (64.6, 0.50, 2.2, 0.11, 0.55), (73.8, 0.56, 1.7, 0.10, 0.50)]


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


def saddles(d, h, t):
    """Strength of the dusky saddles, with soft, irregular edges."""
    at_d = d + 3.2 * (noise(d * 0.30 + 3, h * 0.36, 62) - 0.5)
    at_t = t + 0.10 * (noise(d * 0.34, h * 0.30, 61) - 0.5)
    strength = np.zeros(np.shape(d))
    for at, high, long, tall, dark in SADDLES:
        strength = np.maximum(strength, dark * step(1.25, 0.70, np.hypot((at_d - at) / long, (at_t - high) / tall)))
    return strength


def dots(d, h, t, r, c, u, v):
    """Strength of the dark marks, one on the base of every scale: wider than high, uneven in size and strength, here and
    there run together to pieces of a row. Strongest around the lateral line, gone on the belly."""
    luck, other = paintkit.cell_random(c, r + 40, 63), paintkit.cell_random(c, r + 40, 64)
    group = noise(d * 0.26 + 5 * r, r * 0.8, 65)      # neighbours in a row share it
    long = 0.27 + 0.18 * luck + 0.26 * step(0.52, 0.72, group)
    tall = (0.17 + 0.12 * other) * np.interp(t, [0.2, 0.45, 0.8], [1.0, 1.1, 0.8])
    ragged = 0.5 * (noise(d * 1.5, h * 1.5, 66) - 0.5)
    away = np.hypot((u + 0.08) / long, (v + 0.20 * (other - 0.5)) / tall) + ragged
    fade = np.interp(t, [0.10, 0.20, 0.30, 0.48, 0.62, 0.74, 0.84], [0.45, 0.85, 1.0, 0.95, 0.55, 0.22, 0.0])
    return step(1.20, 0.80, away) * fade * (0.45 + 0.55 * step(0.1, 0.75, 0.5 * luck + 0.5 * group))


def flank(d, h, t):
    """Skin with its scales behind the head: `d` and unrolled height `h` in percent, `t` the way round the girth."""
    colour = ramp(np.clip(t + 0.05 * (noise(d * 0.12, h * 0.2, 1) - 0.5), 0, 1), GIRTH, SKIN)
    colour = mix(colour, SKIN[0], 0.70 * step(40, 24, d) * step(0.22, 0.06, t))     # the nape is the darkest part
    shown = np.interp(t, [0.01, 0.05, 0.80, 0.95], [0, 1, 1, 0.2])
    r, c, u, v, edge = scales(d, h)
    chance = 0.55 * paintkit.cell_random(c, r + 40, 5) + 0.45 * noise(c * 0.30, r * 0.30, 21)
    colour = mix(colour, INK, 0.66 * saddles(d, h, t) * np.interp(t, [0.0, 0.05, 0.5], [0.6, 1.0, 0.8]))
    # golden flecks on the dark back, a pale hind edge on the scales of the flank
    fleck = (np.hypot((u + 0.02) / 0.36, v / 0.34) < 1) * step(0.42, 0.66, chance)
    colour = mix(colour, GOLD, 0.78 * shown * fleck * np.interp(t, [0.03, 0.09, 0.24, 0.36], [0.2, 0.8, 1.0, 0.0]))
    colour = mix(colour, PEARL, 0.34 * shown * (u > 0.16) * (edge > 0.10) * np.interp(t, [0.22, 0.40, 0.7, 0.9], [0.0, 0.8, 1.0, 0.5]))
    colour = mix(colour, (116, 92, 44), 0.26 * shown * (edge < 0.14) * np.interp(t, [0.1, 0.5, 0.9], [0.9, 0.7, 0.35]))
    return mix(colour, MARK, 0.88 * shown * dots(d, h, t, r, c, u, v))


def paint_skin(attrs):
    x, height, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, height, h = (d + LENGTH / 2) / PC, (height - SNOUT) / PC, (h - SNOUT) / PC

    colour = flank(d, h, t)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.02, 1.05, 1.03, 1.0, 0.97, 0.98, 0.99])[..., None]
    line = np.abs(height - np.interp(d, *LATERAL_LINE)) < 0.24
    colour = mix(colour, (250, 224, 130), 0.34 * line * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.6) * (d > 29.5) * (d < 84) * (t < 0.7))
    # the last scales take on the tone of the fin they end on
    colour = mix(colour, (126, 94, 40), 0.62 * step(79.0, 85.0, d))
    colour *= np.interp(ring, [FIRST_CAUDAL - 0.02, FIRST_CAUDAL], [1.0, 0.84])[..., None]     # there the skin turns towards the light behind
    colour *= (1 - 0.22 * (t < 0.025) * (d > 33) * (d < 71) - 0.07 * (t > 0.975) * (d > 47) * (d < 72))[..., None]     # a dark line where the fins stand on the body
    # the dark, fleshy root of the pectoral fin, and the shadow behind the gill cover
    colour = mix(colour, (128, 100, 40), 0.72 * step(1.1, 0.7, np.hypot((d - 31.4) / 1.5, (height + 3.0) / 2.8)))
    colour *= (1 - 0.34 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 6.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(height, d, k, ring, t, h), colour)


PREOPERCLE = [(19.0, 10.0), (19.7, 5.0), (20.0, 0.0), (19.4, -3.6), (17.2, -6.2), (13.4, -6.7)]


def paint_head(height, d, k, ring, t, h):
    """Dark olive crown and snout, brassy cheek and gill cover, whitish throat, and the black spot on the point
    of the gill cover."""
    # by height rather than girth, because the head tapers: 0 on its upper edge, 1 on the throat
    low = np.interp(d, [0, 7.4, 12, 20, 30], [-1.7, -5.2, -7.0, -9.4, -11.2])
    fall = np.clip((OUTLINE("top", d) - height) / (OUTLINE("top", d) - low), 0, 1)
    fall = np.where(k < 1, np.minimum(fall, t), fall) + 0.06 * (noise(d * 0.5, height * 0.5, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), [0.00, 0.10, 0.22, 0.36, 0.52, 0.70, 0.86, 1.00], HEAD)
    head = mix(head, HEAD[1], 0.62 * step(8.5, 3.0, d) * step(0.66, 0.34, fall))     # the dusky snout
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    spot = lambda a, b, long, tall: np.exp(-((d - a) / long) ** 2 - ((height - b) / tall) ** 2) * sides
    head = mix(head, GOLD, 0.80 * np.clip(spot(24.0, 1.0, 3.4, 4.4) + 0.9 * spot(17.2, 0.4, 2.0, 4.4), 0, 1) * (0.35 + 0.65 * noise(d * 0.7, height * 0.7, 27)))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.86, 0.95, 1.03, 1.03, 1.0, 0.98, 0.99])[..., None]
    head *= (1 + 0.10 * (noise(d * 0.6, height * 0.55, 2) - 0.5))[..., None]

    # Scales of the nape run on from the back.
    nape = step(14.5, 19.5, d + 2.5 * (noise(d * 0.5, h * 0.5, 23) - 0.5)) * step(9.5, 12.0, height + 0.10 * (20 - d) + 2.0 * (noise(d * 0.7, h * 0.7, 24) - 0.5)) * step(0.015, 0.04, t)
    head = mix(head, flank(d, h, t), nape)
    socket = np.hypot(d - EYE["d"], height - EYE["h"]) / (EYE["radius"] / PC)

    # Dusky marks: from the eye back to the gill cover, and down across the cheek.
    rough = 0.55 + 0.45 * step(0.35, 0.65, noise(d * 0.9 + 3, height * 0.9, 9))
    dusky = np.clip(spot(17.2, 8.0, 1.9, 1.2) + 0.9 * spot(22.6, 7.4, 2.0, 1.2) + 0.7 * spot(14.2, -1.2, 1.3, 1.8), 0, 1)
    head = mix(head, (92, 72, 34), 0.66 * dusky * rough * (socket > 1.24))

    # Small scales on cheek and gill cover, each with a soft bright middle, or the big facets look empty.
    row = np.round(height / 1.35)
    column = d / 1.5 + 0.5 * (row % 2)
    fine = np.hypot((column % 1 - 0.5) / 0.42, (height / 1.35 - row) / 0.40) < 1
    glint = 0.35 + 0.65 * paintkit.cell_random(np.floor(column), row + 60, 41)
    head = mix(head, (255, 238, 150), 0.55 * fine * glint * sides * (d > 13.0) * step(10.5, 9.0, height) * step(0.16, 0.30, fall) * (socket > 1.4))

    # Relief from soft light and shade: the edge of the preopercle and the gill cover behind it.
    line, _ = paintkit.polyline_distance(d, height, PREOPERCLE)
    behind = (d > np.interp(height, [-6.7, -6.2, -3.6, 0.0, 5.0, 10.0], [13.4, 17.2, 19.4, 20.0, 19.7, 19.0])) & (height < 10)
    head *= (1 - 0.17 * sides * (~behind) * (d > 10) * (height < 9.5) * step(1.5, 0.2, line))[..., None]
    head = mix(head, PEARL, 0.42 * behind * sides * step(0.25, 0.7, line) * step(2.4, 0.9, line) * step(9.5, 5.0, height))
    head = mix(head, (118, 94, 46), 0.58 * sides * (line < 0.24) * step(10.0, 8.0, height))
    # the seam below the gill cover, and its hind edge: a pale membrane with the black spot on its point
    seam, _ = paintkit.polyline_distance(d, height, [(19.6, -6.8), (23.2, -4.8), (26.8, -0.8)])
    head *= (1 - 0.14 * sides * (seam < 0.28))[..., None]
    head = mix(head, (252, 230, 166), 0.60 * (ring > GILL_RING - 0.08) * (k > 3.4) * (k < 6.7))
    ear = np.hypot((d - 27.2) / 1.9, (height - 5.9) / 1.75) + 0.45 * (noise(d * 0.8, height * 0.8, 35) - 0.5)
    head = mix(head, (26, 24, 20), 0.94 * step(1.10, 0.76, ear))
    head = mix(head, (255, 236, 160), 0.60 * step(1.2, 1.34, ear) * step(1.9, 1.5, ear) * (d > 27.4) * sides)

    head *= (1 - 0.30 * step(1.50, 1.18, socket) * sides)[..., None]     # the socket
    # The upper lip and a fold behind it; two nostrils in front of the eye.
    above = (height - mouth_line(d)) * 0.84        # distance from the cleft
    front = (d < 7.7) & (height > mouth_line(d) - 0.3)
    head = mix(head, (168, 152, 108), 0.80 * front * (above < 1.0) * step(5.0, 3.5, d))
    head = mix(head, (92, 78, 44), 0.35 * front * (above >= 1.0) * (above < 1.35) * step(4.0, 3.0, d))
    head = mix(head, (66, 46, 34), 0.80 * front * (above < 0.22) * (d < 7.4))
    for place in ((4.6, 5.2), (6.2, 6.3)):
        head = mix(head, (36, 30, 18), 0.85 * (np.hypot(d - place[0], height - place[1]) < 0.36))
    return head


def paint_jaw(attrs):
    """Dusky tip and lip, silvery white chin."""
    d, k, ring = (attrs[..., 2] + LENGTH / 2) / PC, attrs[..., 3], attrs[..., 4]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(176, 160, 118), (206, 192, 154), (232, 220, 188), (248, 238, 212), (252, 244, 224)])
    colour = mix(colour, (112, 98, 62), 0.75 * step(3.4, 0.6, d + 1.2 * (noise(d * 0.9, k * 3, 6) - 0.5)) * step(3.8, 2.0, k))
    colour *= (1 + 0.07 * (noise(d * 0.7, k * 5, 7) - 0.5))[..., None]
    colour = mix(colour, (136, 122, 86), 0.45 * (np.abs(k - 1.62) < 0.12) * step(0.8, 1.8, d))      # fold under the lower lip
    return mix(colour, (70, 58, 52), 0.60 * (k < 1.10))


def paint_maxilla(attrs):
    """A thin pale plate, brightest along its middle, rounded behind, with a dusky upper edge."""
    p, q, half = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    v = q / np.maximum(half, 1e-6)
    colour = ramp(v, [-1.0, -0.72, -0.2, 0.45, 0.80, 1.0], [(112, 96, 62), (166, 150, 110), (194, 180, 138), (184, 168, 122), (158, 140, 90), (112, 94, 52)])
    colour = mix(colour, (146, 132, 88), 0.55 * step(3.2, 0.4, p))
    length = float(np.hypot(*np.subtract(MAXILLA[-1][0], MAXILLA[0][0])))
    colour = mix(colour, (116, 98, 60), 0.35 * (np.hypot(np.clip(p - (length - 1.7), 0, None) / 1.7, v * 0.92) > 0.84))
    # its hind part looks downwards, into less light: without this it seems to be another piece
    bend = np.hypot(*np.subtract(MAXILLA[2][0], MAXILLA[0][0]))
    colour = np.where((p > bend)[..., None], colour * 1.30, colour)
    colour *= (1 + 0.06 * (noise(p * 0.9, q * 0.9, 51) - 0.5))[..., None]
    return colour, np.hypot(np.clip(p - (length - 1.7), 0, None) / 1.7, v * 0.92) < 1.03


def paint_eye(attrs):
    """Black pupil with a thin copper ring in a red iris, brightest above and dusky below; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.4, 0.1, 0.8], [(96, 22, 20), (132, 26, 21), (158, 31, 24), (206, 42, 30)])
    colour = np.where((radius > 0.86)[..., None], (72, 26, 24), colour)
    colour = np.where((radius < 0.61)[..., None], (150, 66, 34), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 14, 22), colour)
    rim = ramp(b, [-1.3, -0.3, 0.5, 1.3], [(188, 164, 96), (160, 134, 70), (106, 90, 46), (66, 58, 32)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.97) & (radius <= 1.06))[..., None], (50, 38, 24), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.10)[..., None], (248, 247, 240), colour)


THIN = 0.13 * PC      # half a ray, a little more than half a texel
SPINE = 0.18 * PC


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


def lengths_of(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def netting(m, rays, spacing, size, start=1.2):
    """The rows of dark spots: one on every membrane, set off against the next by half a step. Returns how
    strongly a place shows them."""
    way = m.along * np.interp(m.cell + m.across, np.arange(len(rays)), lengths_of(rays)) / PC   # from the base, in percent
    at = way / spacing + 0.5 * (m.cell % 2)
    number = np.floor(at)
    big = size * (0.75 + 0.50 * paintkit.cell_random(m.cell, number, 71))
    away = np.hypot((at - number - 0.5) * spacing * 0.62, (m.across - 0.5) * m.gap / PC * 1.15)
    return step(big + 0.16, big - 0.16, away) * (way > start) * m.inside


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: clear brown between
    pale spines with dark tips; the soft part ochre with rows of dark dots."""
    rays = dorsal_rays()
    soft = m.cell >= SPINES - 1
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(140, 110, 52), (190, 158, 90), (206, 176, 112), (150, 116, 62)])
    colour = np.where(soft[..., None], ramp(m.along, [0.0, 0.3, 0.7, 0.93, 1.0], [(164, 134, 58), (214, 184, 92), (236, 206, 116), (238, 206, 124), (176, 138, 76)]), colour)
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5))[..., None]
    # the membrane right behind a spine is darker
    colour = mix(colour, (112, 82, 40), 0.55 * ~soft * step(0.45, 0.10, m.across) * step(0.05, 0.25, m.along))
    colour = np.where(soft[..., None], rays_of(m, colour, FIN_RAY, THIN, 0.55, branch=2.0), colour)
    colour = mix(colour, FIN_DARK, netting(m, rays, 2.5, 0.56) * np.where(soft, np.interp(m.along, [0.2, 0.9], [0.68, 0.40]), 0.42) * step(1.0, 0.86, m.along))
    colour = np.where(((m.ray < SPINE) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 0.86, 1.0], [(198, 164, 92), (234, 206, 142), (170, 134, 78), (64, 44, 24)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 1], [0.42, 0.36, 0.16])
    limit = np.where(soft, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1) ** 0.6))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, SPINE)) & (m.along <= np.where(soft, 1.0, 1.02)))


def paint_anal(m, first, last):
    """As the dorsal fin, with weaker dots and a dusky edge along the soft part."""
    rays = anal_rays()
    soft = m.cell >= ANAL_SPINES - 1
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.88, 0.95, 1.0], [(216, 184, 98), (218, 184, 90), (234, 198, 104), (214, 174, 94), (108, 82, 46), (76, 58, 36)])
    colour = np.where(soft[..., None], colour, ramp(m.along, [0.0, 0.5, 1.0], [(222, 194, 128), (208, 178, 116), (166, 134, 86)]))
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 17) - 0.5))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, FIN_RAY, THIN, 0.50, branch=2.0), colour)
    colour = mix(colour, FIN_DARK, 0.42 * netting(m, rays, 2.5, 0.50) * step(0.80, 0.60, m.along))
    colour = np.where(((m.ray < SPINE) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 0.9, 1.0], [(222, 194, 128), (240, 218, 162), (200, 168, 112), (92, 66, 40)]), colour)
    notch = np.interp(m.cell, [0, 3, ANAL_SPINES - 1], [0.42, 0.34, 0.14])
    limit = np.where(soft, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1) ** 0.6))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, SPINE)) & (m.along <= np.where(soft, 1.0, 1.02)))


def paint_caudal(m, rays):
    """Dark olive at the root, ochre further out, rows of dark dots on the inner two thirds and a pale hind fringe."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 0.86, 0.95, 1.0], [(118, 96, 40), (174, 146, 64), (220, 194, 96), (236, 210, 118), (222, 194, 116), (242, 226, 172)])
    colour *= (1 + 0.12 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, FIN_RAY, THIN, 0.60, branch=2.0)
    colour = mix(colour, (88, 60, 28), netting(m, rays, 2.5, 0.54, start=1.8) * np.interp(m.along, [0.1, 0.5, 0.75], [0.75, 0.55, 0.0]))
    colour = mix(colour, (112, 78, 36), 0.45 * step(0.05, 0.0, np.minimum(m.position, 1 - m.position)))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pelvic(m):
    """Whitish yellow, ochre with dusky streaks between the rays towards the tips, and a pale spine in front."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(228, 212, 168), (212, 188, 128), (190, 154, 88)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = mix(colour, (138, 100, 52), 0.42 * step(0.34, 0.15, np.abs(m.across - 0.5)) * step(0.25, 0.5, m.along) * step(1.0, 0.75, m.along) * (m.cell >= 1))
    colour = mix(colour, (250, 236, 200), 0.75 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pectoral(m, attrs):
    """Clear in life: the flank behind it shows softly through an olive yellow veil with rays, brown at the root."""
    p, q = attrs[..., 0], attrs[..., 1]
    spot = PECTORAL_ORIGIN + p[..., None] * PECTORAL_ALONG + q[..., None] * PECTORAL_ACROSS
    d, h = (spot[..., 2] + LENGTH / 2) / PC, (spot[..., 1] - SNOUT) / PC
    t = np.interp(h, [-14.0, -8.0, 1.0, 5.0], [0.90, 0.74, 0.54, 0.46])
    colour = mix(flank(d, h, t), PECTORAL, np.interp(m.along, [0.0, 0.3, 1.0], [0.95, 0.78, 0.64]))
    colour = rays_of(m, colour, (142, 114, 40), THIN, 0.60, branch=2.0)
    colour = mix(colour, (112, 80, 42), 0.50 * (m.position < 0.05) + 0.65 * step(0.16, 0.0, m.along) * (m.position >= 0.05))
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
    for name, plain in (("mouth", (232, 214, 204)), ("gills", (124, 82, 60)), ("stalk", (122, 92, 40)), ("lip", (150, 134, 92))):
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
    reach = (JOINTS[0] - DORSAL_START) * PC
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering beside rocks and roots, nearly still: the pectoral fins scull in turn, the soft lobes of dorsal
    # and anal fin ripple against each other.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.4, 50), ("tail", 2.8, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-20 + 22 * animkit.sine(phase, 2, l)), s * 14 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.2 * animkit.sine(phase, 2, 40), 2.2 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.2 * animkit.sine(phase, 2, 70), 2.2 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.6 * PC * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second with short strokes of the rear half while the pectoral fins row on: two tail beats a second.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.2, 50), ("tail", 9.5, 100), ("caudal_fin", 15.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 14 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (12, 0, sign * 5))
    fold_dorsal(swim, 1.0 * PC, 0.5 * PC)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 7, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 12, sign * 8))
    fold_dorsal(dart, 3.6 * PC, 3.0 * PC)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(y(1.5)) - half_width(33.5) - 0.5 * PC
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -rest + 5.0 * PC * max(0.0, -curl(phase)), 0))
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
