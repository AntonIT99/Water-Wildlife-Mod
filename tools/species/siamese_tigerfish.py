"""Siamese tigerfish (Datnioides pulcher): model, texture and animations.

    python tools/species/siamese_tigerfish.py            writes the asset files
    python tools/species/siamese_tigerfish.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the tip of the
closed jaws to the hind edge of the tail. All measures below are in PERCENT OF THE TOTAL LENGTH, as read
off a photograph of a living fish taken exactly from the side: `d` behind the tip of the jaws, `h` above it.
That fish was a stout one from an aquarium, so all heights are drawn a little lower, by `SLIM`.
What sets it apart: a high, compressed diamond of a body, a pointed head whose forehead rises straight from
the snout, a large mouth that shoots forward as a tube, twelve strong spines, and soft dorsal and anal fins
that stand opposite each other and make, with the tail, an end of three lobes. Both sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "siamese_tigerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 72        # texels per unit
EYE_DENSITY = 104
LENGTH = 5.6
PC = LENGTH / 100   # one percent of the length in units
SLIM = 0.94
HC = PC * SLIM      # the same for heights
SNOUT = 1.18        # height of the tip of the jaws: the belly is at 0.2, the tips of the anal fin at 0


def z(d):
    return d * PC - LENGTH / 2


def y(h):
    return SNOUT + h * HC


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.8, -0.6, 1.6),
    (1.0, 1.4, -1.4, 2.0),
    (2.5, 2.4, -2.6, 2.6),
    (5.2, 4.4, -4.7, 3.4),
    (7.5, 6.6, -6.7, 4.0),
    (10.0, 9.0, -8.5, 4.5),
    (12.5, 11.4, -10.1, 5.0),
    (14.8, 13.9, -11.4, 5.4),
    (17.5, 16.9, -12.4, 5.8),
    (20.0, 19.4, -13.3, 6.2),
    (25.0, 23.0, -14.9, 6.8),
    (30.0, 25.3, -16.3, 7.2),
    (35.0, 26.7, -17.1, 7.4),
    (40.0, 27.3, -17.6, 7.5),
    (45.0, 27.4, -17.8, 7.3),
    (50.0, 27.2, -17.6, 6.9),
    (55.0, 26.6, -16.6, 6.3),
    (60.0, 25.6, -15.4, 5.6),
    (65.0, 24.0, -14.2, 4.8),
    (68.0, 21.8, -12.8, 4.2),
    (70.0, 19.6, -11.2, 3.8),
    (73.0, 15.4, -7.8, 3.2),
    (76.0, 11.8, -4.0, 2.6),
    (79.0, 9.9, -2.0, 2.1),
    (84.0, 9.7, -0.9, 1.6),
    (90.0, 10.5, -1.7, 1.1),
])
MOUTH_CORNER = 10.0
JOINTS = (57.0, 73.0, 84.0)       # body | rear | tail | caudal fin
AXIS = 4.4                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.32, 0.030), (0.64, 0.125), (0.89, 0.285), (1.00, 0.50), (0.88, 0.73), (0.44, 0.955)]
REAR_SHAPE = [(0.34, 0.040), (0.68, 0.150), (0.92, 0.310), (1.00, 0.50), (0.85, 0.73), (0.42, 0.955)]
TAIL_SHAPE = [(0.62, 0.090), (0.62, 0.090), (0.96, 0.310), (1.00, 0.52), (0.60, 0.93), (0.60, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.016, 0.036, 0.038, 0.024, 0.0)  # how far the gill cover stands out from the shoulder, in units


def top(d):
    return y(OUTLINE("top", d))


def bot(d):
    return y(OUTLINE("bot", d))


def half_width(d):
    return OUTLINE("w", d) * PC


def mouth_line(d):
    """Height of the line where the closed jaws meet, in percent."""
    return -0.1 - np.asarray(d) * 5.0 / MOUTH_CORNER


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
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.52 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m + 0.014, z(d))
    return rounded(np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), middle, middle, middle]), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [0.060, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    front = snout(5.2, [(0.42, 0.03), (0.78, 0.09), (0.93, 0.20)])
    # The ring behind the eye bends forehead and throat only; between the points 3 and 4 the head stays flat
    # from the snout to here, so that the eye can sit on it.
    behind = section([14.8, 14.8, 14.8, 14.8, 14.8, 14.0, 12.8, 11.6], [(0.40, 0.02), (0.72, 0.05), (0.90, 0.13), (1.0, 0.68), (0.88, 0.82), (0.44, 0.970)])
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.76, 0.060), (0.93, 0.140), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    share = (MOUTH_CORNER - 5.2) / (14.8 - 5.2)
    corner[3] = front[3] + (behind[3] - front[3]) * share
    cheek = section([20.4, 20.4, 20.4, 20.4, 20.6, 19.0, 16.4, 13.6], [(0.33, 0.025), (0.66, 0.09), (0.89, 0.225), (1.0, 0.57), (0.88, 0.79), (0.43, 0.965)])
    gill = section([26.2, 26.2, 26.6, 28.2, 28.8, 25.4, 20.8, 16.0], [(0.32, 0.03), (0.64, 0.125), (0.90, 0.330), (1.0, 0.50), (0.90, 0.73), (0.45, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += (0.110, 0.140, 0.140, 0.160, 0.160, 0.140, 0.140, 0.110)
    return [
        snout(1.0, [(0.50, 0.08), (0.84, 0.28), (0.99, 0.62)]),
        front,
        corner,
        behind,
        cheek,
        gill,
        shoulder,
        section([34.0, 34.0, 34.0, 35.0, 35.4, 33.4, 30.0, 27.6], BODY_SHAPE),
        section([42.0, 42.0, 42.0, 42.4, 42.4, 42.0, 41.0, 40.4], BODY_SHAPE),
        section(49.6, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.6, REAR_SHAPE),
        section(68.6, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.4, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 10, 13, 15
EYE = dict(d=10.3, h=5.1, radius=0.146)
SOCKET = 1.15    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (356, 2), "pectoral": (430, 2), "pelvic": (434, 52), "dorsal_2": (384, 107), "dorsal_1": (2, 196),
          "anal": (262, 177), "jaw": (380, 200), "eye": (438, 202), "maxilla": (438, 242), "mouth": (470, 200), "gills": (480, 200), "stalk": (490, 200), "lip": (500, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES, SOFT = 12, 15           # rays of the dorsal fin
SHARED = 8                      # both parts show the membrane behind this spine, so no slit opens between them
ANAL_SPINES, ANAL_SOFT = 3, 9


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
    """Twelve strong spines, highest in front, and behind them the rounded soft part."""
    front = np.linspace(32.0, 63.6, SPINES)
    tall = np.array([3.6, 6.8, 9.0, 9.4, 9.0, 8.3, 7.5, 6.8, 6.1, 5.6, 5.3, 5.5])
    spines = [(d + 0.62 * t, OUTLINE("top", d) + t) for d, t in zip(front, tall)]
    soft = [(68.0, 29.4), (72.5, 30.0), (77.2, 28.6), (81.0, 25.2), (83.0, 20.8), (82.8, 16.4), (81.2, 13.2), (79.0, 11.0)]
    rays = upright(np.concatenate([front, np.linspace(65.0, 76.4, SOFT)]), spines + along_contour(soft, SOFT), top)
    (d, h), tip = rays[0]
    return [((d, h - 0.06), tip), *rays[1:]]     # rooted deeper, because from afar the back is a little flatter there


def anal_rays():
    """Three spines, the second the strongest, and a soft part like that of the dorsal fin, upside down."""
    bases = np.concatenate([np.linspace(62.0, 65.4, ANAL_SPINES), np.linspace(66.8, 76.2, ANAL_SOFT)])
    spines = [(64.2, -18.4), (67.6, -20.8), (70.8, -21.8)]
    soft = [(73.6, -22.2), (77.8, -21.2), (81.0, -18.2), (82.6, -14.0), (82.2, -9.6), (80.6, -6.2), (78.6, -3.6)]
    return upright(bases, spines + along_contour(soft, ANAL_SOFT), bot)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, height), in units."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [100.0, 99.9, 99.6, 98.9, 97.6, 95.8, 92.8])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 1.7, 5.0, 8.3, 11.3, 12.6, 12.4])
    caudal = [(((84.2 + 1.0 * (1 - abs(t))) * PC, y(AXIS + 5.1 * t)), (d * PC, y(AXIS + 0.4 + h))) for t, d, h in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [6.8, 9.4, 12.8, 15.4, 16.4, 15.6, 13.4]) * PC
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-32, -8, 8, 12]))
        base = np.array([0.4 * t, 2.1 * t]) * PC
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # the first soft ray of the pelvic fin runs out into a short thread
    pelvic_tips = np.array([(11.0, 3.0), (17.0, 2.2), (12.8, -0.3), (11.0, -2.0), (8.8, -3.2), (6.4, -4.0)]) * PC
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 6) * PC, pelvic_tips)]
    more = dict(pad=0.026, embed=0.06)
    return {
        "dorsal_1": Fin(dorsal[:SHARED + 2], [0, 1, 3, 6, 9], **more),
        "dorsal_2": Fin(dorsal[SHARED:], [0, 3, 6, 9, 12, 15, 18], **more),
        "anal": Fin(anal, [0, 1, 3, 5, 7, 9, 11], **more),
        "caudal": Fin(caudal, [0, 2, 5, 9, 13, 16, 18], pad=0.026, embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], **more),
        "pelvic": Fin(pelvic, [0, 1, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


LOFT = Loft(rings(), DENSITY, anchor=WIDEST)


def wall(d, h, segments=range(0, 4)):
    """How far the skin lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in LOFT.quads(segments, sides=(1,)):
        for corners in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[j] for j in corners])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y(h), 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([wall(29.6, -2.6, range(6, 8)) - 0.004, y(-2.6), z(29.6)])
PECTORAL_ALONG = unit([0.30, 0.02, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.11, y(-16.0), z(33.0)])
PELVIC_ALONG = unit([0.20, -0.22, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.85, 0]), PELVIC_ALONG))

JAW_PIVOT = np.array([0.0, y(-6.0), z(11.0)])
GAPE = 27               # degrees the jaw drops
SHOOT = 0.20            # how far the mouth shoots forward, in units

# The upper lip and the broad thin plate behind it that slides over the corner of the mouth, one band from
# the tip to below the eye: points along its middle, half its breadth there, and how far it stands out from
# the skin, in units. When the mouth opens the band shoots forward, which makes the tube.
MAXILLA = [((0.9, 0.20), 0.66, 0.012), ((4.8, -1.55), 0.98, 0.022), ((8.4, -3.45), 1.45, 0.026), ((11.4, -5.15), 1.30, 0.018)]


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of a fin overlap they then show the same texels."""
    u, v = LAYOUT[name]
    return np.array([u + (fin.low[0] * DENSITY) % 1, v + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, y(4.0), 0))
    body = model.bone("body", "root", (0, y(4.0), z(38.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    lip = model.bone("upper_lip", "body", (0, float(mouth(5)), z(5)))
    model.bone("dorsal_fin_1", "body", (0, float(top(32.0)), z(32.0)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(62.0)), z(62.0)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = LOFT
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
            mesh.add(points, patch("mouth", 4), inside=(0, y(3.0), z(9.0)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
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
        inner = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, 0.12)
        flats = [loft.flat[index] - (1.0, 0), loft.flat[index]]     # the colours right at the joint, or a crease shows as a line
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
    add_maxilla(lip, patch)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw", "upper_lip"), tolerance=0.0112)
    return model, parts


def add_jaw(jaw, patch):
    """The lower jaw: a deep wedge of its own, so that the mouth can open."""
    def ring(d, scale=1.0, tongue=0.030):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([ring(0.0, 0.95, tongue=0.002), ring(4.6), ring(10.6, 1.012) - (0, 0.016, 0), ring(13.0, 0.78) + (0, 0.05, 0)], DENSITY, anchor=1)
    # The third ring is a hair wider than the head there and covers the back of the mouth; the last is hidden in
    # the throat and comes out when the jaw moves forward.
    corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            name = "lip" if i == 0 else "mouth"
            jaw.add(points, patch(name, 4), outward=(0, 1, -0.5), island=name)
        else:
            centre = np.mean([p[2] for p in points])
            jaw.add(points, [uv + corner for uv in flat], inside=(0, float(np.mean([p[1] for p in points])) + 0.05, centre + 0.05), island="jaw", attrs=attrs, mirrored=side < 0)
    front, flat = chin.rings[0], chin.flat[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([front[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 3)
    lip = np.array([0.86 * half_width(6.0), float(mouth(6.0)) - 0.016, z(6.0)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([lip[0] - 0.016, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.93 * half_width(10.3), y(-5.5), z(10.3)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")


def add_maxilla(mesh, patch):
    """The band of the upper lip lies on snout and cheek and hangs a little over the lower jaw."""
    start, end = np.array(MAXILLA[0][0]), np.array(MAXILLA[-1][0])
    along = unit(end - start)
    across = np.array([-along[1], along[0]])    # up and back
    most = max(half for _, half, _ in MAXILLA)

    def skin_at(place):
        """Below the lip there is no skin to lie on: there the band hangs straight down from its edge."""
        return next((x for x in (wall(*(place + 0.12 * i)) for i in range(30)) if x > 0), 0.0)
    rows = []
    for place, half, out in MAXILLA:
        row = []
        for side in (1, -1):
            d, h = np.array(place) + side * half * across
            p = float((np.array(place) - start) @ along)
            row.append((np.array([skin_at(np.array([d, h])) + out * (1.0 if side < 0 else 0.6), y(h), z(d)]),
                        np.array(LAYOUT["maxilla"]) + 1 + np.array([p + 2.0, most - side * half]) * PC * DENSITY, (p, side * half, half)))
        rows.append(row)
    # The skin bulges between the corners of the band: lift those until it lies clear.
    for a, b in zip(rows, rows[1:]):
        lack = 0.0
        for s in np.linspace(0.1, 1, 7):
            for t in (0.0, 0.5, 1.0):
                spot = (1 - s) * ((1 - t) * a[0][0] + t * a[1][0]) + s * ((1 - t) * b[0][0] + t * b[1][0])
                place = np.array([(spot[2] + LENGTH / 2) / PC, (spot[1] - SNOUT) / HC])
                lack = max(lack, min(skin_at(place) + 0.004 - spot[0], 0.026))
        for corner, _, _ in (*a, *b):
            corner[0] += lack
    # The upper edge grows out of the skin, or daylight shows behind it from above.
    for place, row in zip(MAXILLA, rows):
        row[0][0][0] = skin_at(np.array(place[0]) + place[1] * across) + 0.003
    # Round the front of the snout both halves meet in the middle.
    front = []
    for (point, uv, (p, q, half)), rise in zip(rows[0], (0.012, 0.0)):
        front.append((np.array([0.0, point[1] + rise, z(-0.1)]), uv - (2.0 * PC * DENSITY, 0), (p - 2.0, q, half)))
    rows.insert(0, front)
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rows, rows[1:]):
            corners = [a[0], b[0], b[1], a[1]]
            mesh.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=flip * (1, 0, -0.3), island="maxilla", attrs=[c for _, _, c in corners], mirrored=side < 0)
        # the roof of the tube, hidden in the snout until the mouth shoots forward
        near, back = np.array([0.0, y(0.7), z(5.4)]), np.array([0.10, y(0.3), z(8.6)]) * flip
        edge = [row[0][0] * (0.95, 1, 1) * flip - (0, 0.012, 0) for row in rows]
        mesh.add([edge[0], edge[1], edge[2], near], patch("lip", 4), outward=(0, 1, 0), island="lip")
        mesh.add([near, edge[2], edge[3], back], patch("lip", 4), outward=(0, 1, 0), island="lip")


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 3), (3, 3), (3, 4), (1, 4))])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
    spot[0] = wall(EYE["d"], EYE["h"])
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

    foot, dome = circle(SOCKET, -0.012), circle(0.80, 0.044)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.020)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as rich as they should.

GIRTH = [0.00, 0.07, 0.16, 0.28, 0.44, 0.60, 0.74, 0.87, 1.00]
SKIN = [(150, 100, 44), (184, 128, 56), (224, 158, 64), (244, 178, 70), (255, 188, 74), (255, 195, 84), (255, 204, 95), (255, 213, 112), (255, 224, 132)]
INK, INK_SOFT = (42, 32, 28), (70, 54, 44)      # the bars, and the glint of the scales in them
GLINT = (255, 238, 168)
RIM = (168, 112, 48)
CREAM = (255, 240, 196)
SMOKE, SMOKE_PALE, RAY = (120, 104, 82), (206, 186, 140), (84, 70, 56)

ROW_ZERO = ([25, 45, 60, 72, 84], [4.8, 4.8, 4.8, 4.6, 4.4])
ROW_WIDTH = ([25, 45, 60, 72, 86], [1.42, 1.42, 1.34, 1.15, 1.00])
SCALE_LENGTH = ([0, 25, 52, 68, 86], [1.45, 1.45, 1.40, 1.30, 1.15])
_AT = np.linspace(0, 92, 1101)
_COLUMNS = np.concatenate([[0], np.cumsum((_AT[1] - _AT[0]) / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([28, 34, 42, 50, 58, 66, 74, 85], [10.5, 13.0, 14.6, 14.2, 12.2, 9.2, 6.0, 4.4])

# The black bars, each as its front and hind edge at falling heights. They lean forward above and backward
# below; the third to fifth are the broad ones.
BARS = [
    [(19.5, 19.0, 20.8), (18, 17.8, 20.2), (15, 15.4, 17.9), (12, 13.4, 15.9), (9, 11.7, 14.1), (6, 10.0, 12.9), (3, 10.2, 12.8), (0, 11.8, 14.8), (-3, 14.4, 17.8), (-5.4, 16.8, 20.4), (-6.8, 18.4, 20.2)],
    [(26, 24.0, 28.8), (22, 22.6, 27.0), (18, 21.4, 25.9), (14, 21.0, 25.4), (10, 21.2, 25.4), (5, 22.0, 26.2), (0, 22.8, 26.7), (-5, 23.8, 28.0), (-10, 24.6, 29.4), (-13, 25.2, 28.6), (-15.6, 26.0, 27.4)],
    [(29, 32.6, 42.6), (24, 32.4, 43.6), (20, 32.8, 45.0), (15, 34.6, 47.4), (10, 36.4, 48.6), (5, 38.2, 49.8), (0, 40.8, 51.8), (-5, 43.4, 54.2), (-10, 46.8, 56.6), (-14, 50.2, 57.8), (-16.0, 53.0, 57.0)],
    [(29, 50.6, 65.4), (24, 52.0, 66.0), (20, 54.4, 66.6), (15, 58.0, 68.6), (10, 60.8, 70.8), (5, 63.6, 72.6), (0, 66.6, 73.8), (-5, 67.8, 73.8), (-10, 67.6, 73.4), (-15, 67.0, 73.0)],
    [(26, 66.6, 68.8), (24, 67.4, 69.6), (20, 69.6, 72.4), (15, 72.2, 75.6), (12, 74.2, 78.6), (9.5, 75.8, 84.2), (5, 78.4, 84.8), (0, 80.6, 84.8), (-2, 81.4, 84.4)],
    [(12, 85.6, 87.4), (9, 86.6, 88.6), (4.5, 87.2, 89.4), (0, 86.8, 89.0), (-3, 85.8, 87.8)],
]


def bars(d, h, soft=0.25):
    """How black a place is, 0 or 1 but for a narrow edge."""
    black = np.zeros(np.shape(d))
    for table in BARS:
        heights, first, last = np.array(table)[::-1].T
        inside = np.minimum(d - np.interp(h, heights, first), np.interp(h, heights, last) - d)
        inside = np.minimum(inside, np.minimum(h - heights[0], heights[-1] - h) * 1.0)
        black = np.maximum(black, step(-soft, soft, inside))
    return black


def scales(d, h):
    """The scale a place lies on, by row and column, how the place lies on it, along and across from its
    middle, and how near the edge to the next scale is, 0 on the edge."""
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


def flank(d, h, t, height):
    """Skin with its scales behind the head: `d` and unrolled height `h` in percent, `t` the way round the
    girth, `height` the true height, by which the bars run."""
    colour = ramp(np.clip(t + 0.05 * (noise(d * 0.12, h * 0.2, 1) - 0.5), 0, 1), GIRTH, SKIN)
    colour = mix(colour, (240, 160, 62), 0.34 * noise(d * 0.10 + 4, h * 0.12, 21) * np.interp(t, [0.05, 0.2, 0.5, 0.75], [0.4, 1, 0.7, 0]))   # copper
    shown = np.interp(t, [0.01, 0.05, 0.84, 0.96], [0, 1, 1, 0.2])
    r, c, u, v, edge = scales(d, h)
    chance = paintkit.cell_random(c, r + 40, 5)
    patch = np.hypot((u + 0.10) / 0.36, v / 0.40) < 1
    rim = (edge < 0.22) & (u > -0.05)
    colour = mix(colour, GLINT, 0.42 * shown * patch * (0.25 + 0.75 * chance))
    colour = mix(colour, RIM, 0.28 * shown * rim * np.interp(t, [0.1, 0.5, 0.9], [1.0, 0.75, 0.35]))
    # The edge of a bar follows the scales about half way, which leaves it clean but not ruled.
    centre_d, centre_h = d - 0.6 * u * np.interp(d, *SCALE_LENGTH), height + 0.6 * v * np.interp(d, *ROW_WIDTH)
    ragged = 0.9 * (noise(centre_d * 0.8, centre_h * 0.8, 41) - 0.5)
    black = bars(centre_d + ragged, centre_h)
    ink = mix(np.broadcast_to(np.array(INK, float), colour.shape), INK_SOFT, 0.50 * shown * patch * (0.3 + 0.7 * chance))
    return mix(colour, ink, black * 0.97)


def paint_skin(attrs):
    x, height, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, height, h = (d + LENGTH / 2) / PC, (height - SNOUT) / HC, (h - SNOUT) / HC

    colour = flank(d, h, t, height)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.88, 0.95, 1.02, 1.04, 1.02, 1.0, 0.97, 0.97, 0.98])[..., None]
    line = np.abs(height - np.interp(d, *LATERAL_LINE)) < 0.30
    colour = mix(colour, (150, 100, 46), 0.42 * line * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.6) * (d > 30) * (d < 84) * (t < 0.7) * (1 - 0.6 * bars(d, height)))
    colour *= np.interp(ring, [FIRST_CAUDAL - 0.02, FIRST_CAUDAL], [1.0, 0.84])[..., None]     # there the skin turns towards the light behind
    colour *= (1 - 0.22 * (t < 0.022) * (d > 32) * (d < 77) - 0.10 * (t > 0.978) * (d > 62) * (d < 77))[..., None]     # a dark line where the fins stand on the body
    # the fleshy root of the pectoral fin, and the shadow behind the gill cover
    colour = mix(colour, (226, 176, 92), 0.62 * step(1.1, 0.7, np.hypot((d - 29.6) / 1.4, (height + 2.6) / 2.6)))
    colour *= (1 - 0.34 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 6.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(height, d, k, ring, t, h), colour)


PREOPERCLE = [(18.6, 8.0), (20.0, 4.0), (20.8, -1.0), (20.4, -5.6), (18.0, -9.0), (14.0, -9.6)]
HEAD = [(128, 82, 42), (156, 104, 52), (210, 148, 66), (244, 182, 78), (255, 191, 84), (255, 200, 94), (255, 216, 116), (255, 224, 134)]


def paint_head(height, d, k, ring, t, h):
    """Coppery crown and snout, golden cheek and gill cover, pale throat, and the first two bars."""
    # by height rather than girth, because the head tapers: 0 on its upper edge, 1 on the throat
    low = np.interp(d, [0, 5, 10, 15, 20, 28], [-2.0, -5.5, -9.0, -11.6, -13.4, -15.8])
    fall = np.clip((OUTLINE("top", d) - height) / (OUTLINE("top", d) - low), 0, 1)
    fall = np.where(k < 1, np.minimum(fall, t), fall) + 0.06 * (noise(d * 0.4, height * 0.4, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), [0.00, 0.08, 0.20, 0.36, 0.52, 0.68, 0.84, 1.00], HEAD)
    head = mix(head, (190, 126, 66), 0.62 * step(11.0, 5.0, d) * step(0.80, 0.45, fall))     # the snout is copper brown
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.03, 1.03, 1.0, 0.98, 0.99])[..., None]
    head *= (1 + 0.09 * (noise(d * 0.5, height * 0.5, 2) - 0.5))[..., None]

    # Scales of the nape run on from the back; cheek and gill cover have small ones, only hinted at.
    small = paintkit.cell_random(np.floor(d * 1.1 + 0.5 * (np.floor(height * 1.25) % 2)), np.floor(height * 1.25), 8)
    head = mix(head, GLINT, 0.26 * (small > 0.55) * step(11.5, 14, d) * step(-11, -8, height) * sides)
    nape = step(16.0, 20.0, d + 2.5 * (noise(d * 0.5, h * 0.5, 23) - 0.5)) * step(6.0, 10.0, height + 2.0 * (noise(d * 0.7, h * 0.7, 24) - 0.5)) * step(0.015, 0.04, t)
    head = mix(head, flank(d, h, t, height), nape)
    socket = np.hypot((d - EYE["d"]) * PC, (height - EYE["h"]) * HC) / EYE["radius"]

    # Relief from soft light and shade: the edge of the preopercle and the gill cover behind it.
    line, _ = paintkit.polyline_distance(d, height, PREOPERCLE)
    behind = (d > np.interp(height, [-9.6, -9.0, -5.6, -1.0, 4.0, 8.0], [14.0, 18.0, 20.4, 20.8, 20.0, 18.6])) & (height < 9)
    head *= (1 - 0.15 * sides * (~behind) * (d > 12) * (height < 8) * step(1.6, 0.2, line))[..., None]
    head = mix(head, CREAM, 0.34 * behind * sides * step(0.25, 0.7, line) * step(2.6, 1.0, line) * step(8.5, 3.5, height))
    head = mix(head, (158, 108, 54), 0.55 * sides * (line < 0.24) * step(8.5, 6.5, height))
    seam, _ = paintkit.polyline_distance(d, height, [(18.6, -10.6), (22.4, -8.4), (25.2, -4.0)])
    head *= (1 - 0.13 * sides * (seam < 0.28))[..., None]

    # The bars, the first through the eye.
    ragged = 0.8 * (noise(d * 0.8, height * 0.8, 41) - 0.5)
    black = bars(d + ragged, height) * step(0.93, 0.88, t)
    ink = mix(np.broadcast_to(np.array(INK, float), head.shape), INK_SOFT, 0.35 * (small > 0.6))
    head = mix(head, ink, 0.96 * black)
    # the pale skin along the edge of the gill cover, even where a bar crosses it
    head = mix(head, CREAM, 0.72 * (ring > GILL_RING - 0.085) * (k > 2.9) * (k < 6.5) * (1 - 0.35 * black))

    head *= (1 - 0.26 * step(1.45, 1.15, socket) * sides * step(0.10, 0.18, t))[..., None]     # the socket
    # Under the band of the upper lip the skin has its colour too: from afar the band is left out.
    above = (height - mouth_line(d)) * 0.86        # distance from the cleft
    front = (d < 10.4) * step(1.2, 2.0, d) * (height > mouth_line(d) - 0.3)
    breadth = np.interp(d, [0, 5, 9, 10.4], [1.1, 1.6, 2.2, 1.9])
    head = mix(head, CREAM, 0.86 * front * (above < breadth))
    head = mix(head, (150, 100, 54), 0.42 * front * (above >= breadth) * (above < breadth + 0.34))
    head = mix(head, (112, 66, 44), 0.70 * front * (above < 0.26))
    for place in ((5.4, 3.0), (6.9, 3.9)):      # nostrils
        head = mix(head, (62, 40, 26), 0.85 * (np.hypot(d - place[0], height - place[1]) < 0.36))
    return head


def paint_jaw(attrs):
    """Cream lip, golden chin."""
    d, k, ring = (attrs[..., 2] + LENGTH / 2) / PC, attrs[..., 3], attrs[..., 4]
    colour = ramp(k, [1.0, 1.55, 1.75, 2.2, 3.0, 4.0], [(255, 242, 202), (255, 238, 192), (240, 194, 108), (252, 206, 106), (255, 216, 118), (255, 224, 134)])
    colour *= (1 + 0.07 * (noise(d * 0.6, k * 5, 7) - 0.5))[..., None]
    colour = mix(colour, (180, 128, 70), 0.40 * (np.abs(k - 1.62) < 0.10) * step(0.8, 1.8, d))      # fold under the lower lip
    return mix(colour, (140, 88, 56), 0.35 * (k < 1.08))


def paint_maxilla(attrs):
    """A thick cream lip, brightest along its middle, with a brown line above; it ends rounded."""
    p, q, half = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    v = q / np.maximum(half, 1e-6)
    colour = ramp(v, [-1.0, -0.72, -0.2, 0.40, 0.70, 1.0], [(214, 170, 112), (244, 218, 162), (255, 244, 206), (255, 236, 186), (244, 214, 154), (214, 168, 104)])
    length = float(np.hypot(*np.subtract(MAXILLA[-1][0], MAXILLA[0][0])))
    over = np.hypot(np.clip(p - (length - 1.4), 0, None) / 1.4, v * 0.92)
    colour = mix(colour, (196, 144, 86), 0.45 * (over > 0.84) * (p > 3))
    colour *= (1 + 0.06 * (noise(p * 0.9, q * 0.9, 51) - 0.5))[..., None]
    return colour, over < 1.03


def paint_eye(attrs):
    """Large black pupil in a thin golden ring, a dark brown iris; one highlight. The bar runs through it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(176, 116, 54), (132, 86, 46), (84, 58, 36)])
    colour = np.where((radius > 0.86)[..., None], ramp(b, [-0.9, 0.9], [(92, 64, 38), (46, 34, 26)]), colour)
    colour = np.where((radius < 0.70)[..., None], ramp(b, [-0.6, 0.6], [(248, 200, 104), (206, 148, 68)]), colour)
    colour = np.where((radius < 0.60)[..., None], (13, 13, 16), colour)
    rim = ramp(b, [-1.3, -0.3, 0.5, 1.3], [(236, 186, 96), (206, 152, 78), (178, 124, 62), (152, 102, 52)])
    rim = mix(rim, INK, 0.9 * (((np.abs(a - 0.62 * b - 0.05) < 0.50) & (b > 0.3)) | ((np.abs(a + 0.45 * b - 0.10) < 0.50) & (b < -0.3))))
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.97) & (radius <= 1.06))[..., None], (60, 42, 30), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (250, 248, 240), colour)


THIN = 0.0078   # half a ray, a little more than half a texel


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


def place_of(attrs):
    """Where a texel of a fin on the midline lies, in percent."""
    return attrs[..., 0] / PC, (attrs[..., 1] - SNOUT) / HC


def paint_dorsal(m, attrs, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: between the spines the
    bars run on into it, the soft part is smoky and clear, black at its base."""
    d, h = place_of(attrs)
    soft = m.cell >= SPINES - 1
    # along the spines, which lean back, the colour is that of the back below
    root = np.interp(m.cell + m.across, np.arange(SPINES), np.linspace(32.0, 63.6, SPINES))
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(214, 158, 78), (176, 132, 76), (128, 98, 64)])
    colour = mix(colour, INK, 0.90 * bars(root + 0.4, np.full(d.shape, 25.0), 0.5))
    colour = mix(colour, INK, 0.45 * step(0.70, 1.0, m.along))
    clear = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(150, 118, 74), (190, 164, 118), (172, 156, 126), (118, 106, 90)])
    clear = rays_of(m, clear, RAY, THIN, 0.55, branch=0.6)
    clear = mix(clear, INK, 0.94 * step(0.20, 0.14, m.along + 0.06 * (noise(m.position * 60, m.along * 8, 7) - 0.5)))
    colour = np.where(soft[..., None], clear, colour)
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 9) - 0.5))[..., None]
    thick = np.interp(m.along, [0, 0.8, 1.0], [0.0145, 0.011, 0.0075])
    colour = np.where(((m.ray < thick) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(120, 90, 62), (156, 122, 86), (206, 176, 132)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 3, SPINES - 1], [0.46, 0.44, 0.30])
    limit = np.where(soft, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1) ** 0.6))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, thick)) & (m.along <= 1.02))


def paint_anal(m, attrs):
    """Golden and black at its base, where the fourth bar runs into it, then smoky as the soft dorsal fin."""
    d, h = place_of(attrs)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(236, 184, 96), (196, 162, 106), (164, 142, 108), (112, 98, 82)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 5, 17) - 0.5))[..., None]
    soft = m.cell >= ANAL_SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, RAY, THIN, 0.55, branch=0.55), colour)
    reach = np.interp(m.position, [0.0, 0.25, 0.5, 0.75, 1.0], [0.55, 0.70, 0.62, 0.30, 0.0])
    colour = mix(colour, INK, 0.92 * step(reach + 0.10, reach - 0.06, m.along + 0.22 * (noise(m.position * 26, m.along * 6, 18) - 0.5)) * step(65.2, 66.2, d))
    thick = np.interp(m.cell, [0, 1, 2], [0.016, 0.022, 0.016])
    colour = np.where(((m.ray < thick) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(244, 206, 136), (250, 220, 160), (255, 236, 190)]), colour)
    limit = np.where(soft, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - 0.22 * np.sin(np.pi * np.clip(m.across, 0, 1) ** 0.6))
    return colour, m.inside & ((m.along <= limit) | (m.ray < np.where(soft, THIN, thick)) & (m.along <= 1.02))


def paint_caudal(m, attrs):
    """Golden at the root with the last narrow bar across it, then clear and smoky with darker rays."""
    d, h = place_of(attrs)
    colour = ramp(d, [84, 88, 92, 97, 100], [(250, 204, 110), (236, 192, 108), (196, 166, 112), (160, 140, 108), (108, 94, 78)])
    colour *= (1 + 0.14 * (noise(d * 0.8, h * 0.45, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, THIN, 0.32, branch=2.0)
    colour = mix(colour, INK, 0.95 * bars(d, h) * (d > 84.9))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pelvic(m):
    """Black, with a cream spine in front and the thread of the first soft ray."""
    colour = np.broadcast_to(np.array(INK, float), (*m.along.shape, 3)).copy()
    colour *= (1 + 0.16 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 72, 56), THIN, 0.60, first=1)
    front = m.inside & ((m.cell == 0) & (m.across < 0.55) | (m.cell <= 1) & (m.along > 0.72) & ((m.cell == 0) | (m.across < 0.2)))
    colour = mix(colour, (255, 238, 196), 0.92 * front)
    # the membrane in front ends with the spine, that behind with the second ray: beyond them only the thread
    limit = np.select([m.cell == 0, m.cell == 1], [0.98 - 0.12 * m.across, 0.76 + 0.22 * m.across], 1 - 0.05 * np.sin(np.pi * m.across))
    thread = (m.cell == 0) & (m.across > 0.55) | (m.cell == 1) & (m.across < 0.18)
    return colour, m.inside & ((m.along <= limit) | thread & (m.along <= 1))


def paint_pectoral(m, attrs):
    """Clear in life: the flank behind it shows softly through a pale veil with rays."""
    p, q = attrs[..., 0], attrs[..., 1]
    spot = PECTORAL_ORIGIN + p[..., None] * PECTORAL_ALONG + q[..., None] * PECTORAL_ACROSS
    d, h = (spot[..., 2] + LENGTH / 2) / PC, (spot[..., 1] - SNOUT) / HC
    t = np.interp(h, [-15.0, -8.0, 4.0, 10.0], [0.90, 0.72, 0.48, 0.36])
    colour = mix(flank(d, h, t, h), (236, 208, 150), np.interp(m.along, [0.0, 0.3, 1.0], [0.92, 0.80, 0.72]))
    colour = rays_of(m, colour, (150, 118, 72), THIN, 0.34, branch=2.0)
    colour = mix(colour, (176, 138, 80), 0.50 * (m.position < 0.05) + 0.35 * step(0.14, 0.0, m.along) * (m.position >= 0.05))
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
    for name, plain in (("mouth", (236, 190, 160)), ("gills", (150, 96, 70)), ("stalk", INK), ("lip", (250, 226, 176))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    ys, xs = np.nonzero(skin & (ring > FIRST_CAUDAL))
    beyond = np.zeros_like(skin)
    beyond[ys.min() - 3:ys.max() + 4, xs.max() - 6:xs.max() + 4] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    dorsal = dorsal_rays()
    painters = {"dorsal_1": (dorsal, lambda m, a: paint_dorsal(m, a, 0, SHARED)), "dorsal_2": (dorsal, lambda m, a: paint_dorsal(m, a, SHARED, len(dorsal))),
                "anal": (parts["anal"].rays, paint_anal), "pelvic": (parts["pelvic"].rays, lambda m, a: paint_pelvic(m)),
                "caudal": (parts["caudal"].rays, paint_caudal), "pectoral": (parts["pectoral"].rays, paint_pectoral)}
    for name, (rays, painter) in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays), attrs)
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
    reach = (JOINTS[0] - 32.0) * PC
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hanging still among sunken wood, head a little down: only the pectoral fins scull in turn, and the
    # three lobes at the end wave against each other.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.1, 50), ("tail", 2.2, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-18 + 20 * animkit.sine(phase, 2, l)), s * 13 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.8 * animkit.sine(phase, 2, 40), 1.6 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -3.0 * animkit.sine(phase, 2, 70), 3.0 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (6.0 + 1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second, carried by the rear body.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.2, 50), ("tail", 9.0, 100), ("caudal_fin", 14.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-3 + 9 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold_dorsal(swim, 0.200, 0.090)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 15.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 8, sign * 6))
    fold_dorsal(dart, 0.360, 0.220)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(y(4.0)) - half_width(40.0) - 0.03
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -rest + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (6 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open, shot forward as a tube; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0)).hold("jaw", "position", (0, 0, -0.6 * SHOOT))
    gape.hold("upper_lip", "position", (0, -0.03, -SHOOT))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.07)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
