"""Chinese sucker (Myxocyprinus asiaticus): model, three textures and animations.

    python tools/species/chinese_sucker.py            writes the five asset files
    python tools/species/chinese_sucker.py --layout   writes textures that show the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to the tips
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the belly are given in percent
of the total length, as measured from photographs from the side. A small head with a blunt snout and a low, fleshy mouth;
from it the back rises in one arch to the start of the dorsal fin at a third of the length. That fin runs on to above the
end of the anal fin.

One model carries three textures: the adult female, dark purple-brown with a broad reddish band along the flank; the adult
male, red to coppery all over; and the young, pale with three slanting dark bars. The dorsal fin of the young is a sail as high as
the body, that of the adults a low hem behind a pointed front. The sheets are cut for the sail, and the textures of the adults
leave their upper part clear; the pelvic fins, larger in the young, work the same way.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "chinese_sucker"
TEXTURES = {"female": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
LENGTH = 9.6
U = LENGTH / 100            # one percent of the length
DENSITY = 4.4 / U           # texels per unit: a texel is 1.4 mm of fish
EYE_DENSITY = 104
GROUND = 2.1                # the belly floats this high, so that the tip of the anal fin just clears the ground


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return (np.asarray(h) + GROUND) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 8.1, 3.9, 2.3),
    (1.2, 10.4, 2.9, 3.4),
    (3.2, 12.3, 1.9, 4.3),
    (5.0, 13.4, 1.4, 4.75),
    (10.5, 15.7, 0.8, 5.65),
    (16.0, 18.1, 0.4, 6.2),
    (21.0, 20.4, 0.15, 6.6),
    (27.0, 22.3, 0.0, 6.9),
    (33.0, 23.0, 0.0, 7.0),
    (41.0, 21.9, 0.0, 6.7),
    (50.0, 20.0, 0.35, 5.95),
    (58.0, 18.2, 1.3, 5.0),
    (66.0, 16.4, 3.0, 4.0),
    (74.0, 14.9, 5.8, 2.85),
    (79.0, 14.4, 7.3, 2.2),
    (84.0, 14.4, 7.6, 1.65),
    (88.0, 14.6, 7.5, 1.3),
])
MOUTH_CORNER = 5.0
JOINTS = (50.0, 74.0, 84.0)       # body | rear | tail | caudal fin
AXIS = 11.0                       # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back in front of the dorsal fin is narrow, the belly broad.
BODY_SHAPE = np.array([(0.30, 0.030), (0.60, 0.125), (0.84, 0.275), (0.98, 0.45), (1.00, 0.63), (0.90, 0.81), (0.57, 0.955)])
TAIL_SHAPE = np.array([(0.46, 0.050), (0.76, 0.160), (0.93, 0.310), (1.00, 0.46), (0.99, 0.60), (0.86, 0.78), (0.52, 0.935)])
TAILWARDS = ([54.0, 78.0], [0.0, 1.0])
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.022, 0.048, 0.060, 0.058, 0.036, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the lips meet: from below the tip of the snout down to its corner."""
    return 4.9 - d * 1.9 / MOUTH_CORNER


def shape_at(d, k):
    """The point `k` of the cross-section of the trunk at `d`."""
    if k in (0, POINTS - 1):
        return 0.0, float(k > 0)
    return tuple(BODY_SHAPE[k - 1] + np.interp(d, *TAILWARDS) * (TAIL_SHAPE[k - 1] - BODY_SHAPE[k - 1]))


def section(ds, shape=None):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shares = [shape_at(d, k) for k, d in enumerate(ds)] if shape is None else [(0.0, 0.0), *shape, (0.0, 1.0)]
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, shares)])


def chin_points(d):
    """Lower edge of the head below the corner of the mouth."""
    w, m, b = half_width(d), mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.90 * w, y(b + 0.42 * (m - b)), z(d)), (0.58 * w, y(b + 0.06 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.2, MOUTH_CORNER], [1.5, 0.8, 0.0]) * U * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw. It ends in the upper lip, which stands out over the skin above it, and
    behind that all points meet in the middle of the palate. `sides` gives four points as shares of the
    half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m + 0.25), z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.030), (0.76, 0.095), (0.94, 0.210), (0.99, 0.63), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek_at = 16.0     # on top the nape, on the sides the hind edge of the cheek
    cheek = section([16.0, 16.0, 16.0, 16.0, 15.8, 15.4, 14.6, 13.0, 11.4], [(0.36, 0.030), (0.68, 0.105), (0.91, 0.240), (1.0, 0.55), (1.0, 0.72), (0.90, 0.87), (0.58, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 5 the cheek
    # stays flat, so that the eye can sit on it.
    at = 10.5
    eye = section([at, at, at, at, at, at, 9.8, 8.8, 8.0], [(0.40, 0.030), (0.735, 0.100), (0.95, 0.22), (1.0, 0.5), (1.0, 0.7), (0.92, 0.85), (0.58, 0.970)])
    for k in (3, 4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek_at - MOUTH_CORNER)
    gill = section([18.0, 18.0, 18.4, 19.8, 21.6, 22.3, 21.6, 19.2, 16.4])
    gill[3:8, 1] = y(np.array([14.4, 10.9, 7.0, 3.4, 0.8]))      # the free edge of the gill cover bows out evenly
    gill[3:8, 0] = np.array([5.35, 6.30, 6.60, 6.00, 3.90]) * U
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([1.4, 2.0, 2.5, 2.8, 3.0, 2.9, 2.5, 2.0, 1.4]) * U
    return [
        snout(0.0, [(0.46, 0.08), (0.80, 0.28), (0.95, 0.54), (0.97, 0.80)]),
        snout(1.2, [(0.45, 0.05), (0.78, 0.17), (0.93, 0.38), (0.97, 0.72)]),
        snout(3.2, [(0.44, 0.035), (0.77, 0.115), (0.93, 0.27), (0.98, 0.68)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([22.4, 22.4, 22.8, 23.8, 25.0, 25.6, 25.2, 23.6, 21.4]),
        section([27.5, 27.5, 27.6, 28.0, 28.8, 29.4, 29.4, 28.6, 27.4]),
        section([33.5, 33.5, 33.6, 33.9, 34.3, 34.6, 34.6, 34.3, 33.8]),
        section(41.0),
        section(JOINTS[0]),
        section(58.0),
        section(66.0),
        section(JOINTS[1]),
        section(79.0),
        section(JOINTS[2]),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 12, 15, 17
EYE = dict(d=10.3, h=9.3, radius=1.38 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.30    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (398, 2), "eye": (470, 134), "jaw": (430, 134), "mouth": (470, 176), "gills": (480, 176),
          "dorsal": (2, 134), "anal": (250, 134), "pectoral": (250, 194), "pelvic": (346, 194)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 33.0, 78.0
ANAL_START, ANAL_END = 67.0, 74.0
# The plane of the dorsal fin is turned to lie along its base, which saves room on the texture.
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)
DORSAL_P = np.array([np.cos(DORSAL_SLOPE), -np.sin(DORSAL_SLOPE)])      # as (d, h)
DORSAL_Q = np.array([np.sin(DORSAL_SLOPE), np.cos(DORSAL_SLOPE)])
DORSAL_ORIGIN = np.array([DORSAL_START, float(top(DORSAL_START))])
# The tips of the rays, by the number of the ray, as (d, h).
DORSAL_BASES = np.concatenate([[DORSAL_START, 33.6, 34.3], np.linspace(35.3, DORSAL_END, 29)])
SAIL = ([0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22, 26, 29, 31],
        [(36.2, 29.5), (39.6, 36.5), (43.2, 41.4), (46.3, 43.3), (49.0, 43.4), (52.2, 41.6), (54.8, 38.0), (56.9, 34.0), (59.2, 30.6), (63.0, 27.6), (67.5, 25.4),
         (73.0, 23.2), (78.0, 21.2), (81.5, 19.0), (82.6, 16.9)])
LOW_FIN = ([0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 22, 28, 31],
           [(35.4, 25.7), (38.8, 28.9), (42.2, 31.3), (45.6, 32.6), (46.2, 31.0), (46.8, 29.2), (47.8, 27.4), (50.3, 25.2), (53.2, 23.7), (60.4, 21.4), (70.4, 18.9), (79.0, 17.1), (82.0, 15.9)])


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


class Sheet(Fin):
    """A fin whose sheet is not cut along its rays but along lines of its own, given as (base, edge) pairs."""

    def __init__(self, rays, cuts):
        self.rays, cuts = np.asarray(rays, float), np.asarray(cuts, float)
        self.columns = list(range(len(cuts)))
        self.inner, self.outer = cuts[:, 0], cuts[:, 1]
        every = cuts.reshape(-1, 2)
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def part(self, first, last):
        """The same fin with only the strips between two cuts; it lies at the same place on the texture."""
        piece = Sheet(self.rays, np.stack([self.inner, self.outer], axis=1))
        piece.columns = self.columns[first:last + 1]
        return piece


def on_back(pairs):
    """From (d, h) to the plane of the dorsal fin, in units."""
    return (np.asarray(pairs, float) - DORSAL_ORIGIN) @ np.stack([DORSAL_P, DORSAL_Q], axis=1) * U


def dorsal_rays(shape):
    numbers, tips = shape[0], np.array(shape[1])
    index = np.arange(len(DORSAL_BASES))
    return on_back([((d, top(d)), (np.interp(i, numbers, tips[:, 0]), np.interp(i, numbers, tips[:, 1]))) for i, d in zip(index, DORSAL_BASES)])


def pelvic_rays(size):
    tips = np.array([(10.6, 4.0), (14.0, 4.1), (15.6, 2.7), (15.9, 0.8), (15.0, -1.4), (13.0, -3.3), (10.4, -4.4), (7.8, -4.5)]) * size
    return [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.6, -1.6, 8), tips)]


def fins():
    """The fins in their own planes. For the anal and the tail fin that plane is (length behind the snout, y), in units."""
    # The sheet is cut upright where body and rear meet, right above the joint: so its halves stay one
    # fin however far the joint bends.
    cuts = [((31.6, 20.8), (43.0, 44.5)), ((JOINTS[0], 17.9), (JOINTS[0], 44.5)), ((58.0, 15.9), (60.0, 34.0)), ((67.0, 13.2), (69.5, 27.0)), ((79.6, 12.0), (84.8, 19.4))]

    # Short base, long rays: a deep, pointed fin that reaches the root of the tail fin.
    bases = np.concatenate([[ANAL_START, 67.7], np.linspace(68.5, ANAL_END, 7)])
    anal = between(bases, [(71.6, 0.6), (77.0, -1.0), (81.4, -1.7), (83.6, -1.2), (84.2, 0.2), (83.6, 2.0), (82.2, 3.6), (80.6, 4.8), (79.0, 5.7)], down=True)

    # Tail fin: forked, broad lobes with bluntly pointed tips.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [92.6, 93.3, 95.0, 97.0, 98.8, 99.9, 99.6, 97.4])
    wide = np.interp(np.abs(spread), share, [0, 1.4, 3.7, 6.2, 8.3, 9.9, 10.5, 10.2])
    caudal = [(((84.4 + 0.9 * (1 - abs(t))) * U, y(AXIS + 3.1 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a large fan, longest near its front edge
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [6.8, 9.4, 12.4, 15.0, 17.0, 17.2, 15.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-28, -8, 5]))
        base = np.array([0.4 * t, 1.5 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.036, embed=0.12)
    return {
        "dorsal": Sheet(dorsal_rays(SAIL), on_back(cuts)),
        "anal": Fin(anal, [0, 2, 4, 8], **more),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.036, embed=0.20),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.036, embed=0.16),
        "pelvic": Fin(pelvic_rays(1.0), [0, 2, 4, 7], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The fish cruises just above
# the bottom with them spread low and wide.
PECTORAL_ORIGIN = np.array([6.0 * U, y(2.9), z(22.6)])
PECTORAL_ALONG = unit([0.56, -0.22, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 0.66, -0.56]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.5 * U, y(0.9), z(43.5)])
PELVIC_ALONG = unit([0.42, -0.13, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, 0.70, -0.34]), PELVIC_ALONG))


def lower_lip():
    """Rings of the lower lip, which is the jaw: a pad that hangs under the head. Its last four points are the
    edge, the side, the bottom of a lobe and the groove between the lobes, which lies higher."""
    lips = np.array([ring[WIDEST] for ring in rings()[:CORNER_RING + 1]])    # the edge of the upper lip, on which it closes

    def ring(d, wide, side, lobe, groove, edge=None, tongue=-0.15):
        w = half_width(d) * wide
        if edge is None:
            at = rounded([(w, 0, z(d))], d)[0, 2]
            edge = np.interp(at, lips[:, 2], lips[:, 1]) / U - GROUND - 0.06
        return rounded([(0, y(edge + tongue), z(d)), (w, y(edge), z(d)), (1.03 * w, y(side), z(d)), (0.60 * w, y(lobe), z(d + 0.35)), (0, y(groove), z(d - 0.4))], d)
    return [
        ring(0.9, 0.84, 3.8, 3.05, 3.2, tongue=0.30),
        ring(2.8, 0.97, 2.7, 1.55, 1.9),
        ring(4.7, 1.02, 1.9, 0.75, 1.1),
        ring(6.3, 0.93, 2.0, 1.25, 1.35, edge=2.5),      # sunk into the throat, so that the lobes end round
    ]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(ROLL)), 0))
    body = model.bone("body", "root", (0, float(y(ROLL)), float(z(35))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(2.3)), float(z(6.2))))
    # Both halves of the dorsal fin turn about one point, so that they fold as one.
    dorsal_pivot = (0, float(y(DORSAL_ORIGIN[1])), float(z(DORSAL_ORIGIN[0])))
    model.bone("dorsal_fin_1", "body", dorsal_pivot)
    model.bone("dorsal_fin_2", "rear", dorsal_pivot)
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
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.74, 0.92, 1) + centre - (0, 0, 0.07 + 0.42 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        for a, b in zip(range(POINTS - 1), range(1, POINTS)):   # every point: a chord would leave a crack in a bent joint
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

    # The lower lip.
    chin = Loft(lower_lip(), DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([ring[1:, 1].mean() for ring in chin.rings[i:i + 2]])) + 0.02, np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)
    # Fins.
    parts = fins()
    dorsal_plane = dict(origin=dorsal_pivot, p_axis=(0, DORSAL_P[1], DORSAL_P[0]), q_axis=(0, DORSAL_Q[1], DORSAL_Q[0]), density=DENSITY, outward=(-1, 0, 0))
    for bone, first, last in (("dorsal_fin_1", 0, 1), ("dorsal_fin_2", 1, 4)):
        parts["dorsal"].part(first, last).add_to(model.mesh(bone), corner=LAYOUT["dorsal"], island="dorsal", **dorsal_plane)
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # Without the front of the upper lip, the middle of the snout would stand out as a beak from afar.
    blunt = copy.copy(loft)
    blunt.rings = [ring.copy() for ring in loft.rings]
    blunt.rings[0][:3, 2] = blunt.rings[0][3:6, 2].min()
    model.add_far(blunt, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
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

    foot, dome = circle(SOCKET, -0.012), circle(0.80, 0.042)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; `form` is
# "female", "male" or "young". The game halves the light on a flank that faces east or west and gives the back all of
# it, so the back is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the height as a share of the depth: the scales, the net of their edges and
# the pale middle of each.
STOPS = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.70, 0.82, 0.92, 1.00]
PLATE = {"female": [(62, 46, 54), (70, 51, 59), (94, 66, 76), (126, 86, 98), (146, 98, 112), (150, 102, 116), (152, 106, 118), (160, 118, 126), (176, 138, 140), (184, 150, 148)],
         "male": [(104, 52, 38), (118, 58, 42), (154, 78, 54), (200, 106, 72), (232, 128, 88), (244, 140, 98), (248, 150, 106), (250, 164, 122), (248, 178, 140), (240, 180, 146)],
         "young": [(176, 148, 122), (190, 160, 132), (218, 186, 154), (240, 208, 178), (250, 220, 196), (252, 226, 206), (254, 232, 214), (254, 238, 224), (254, 242, 230), (250, 238, 226)]}
NET = {"female": [(28, 20, 26), (31, 22, 28), (40, 27, 34), (54, 35, 44), (66, 42, 52), (72, 46, 56), (78, 52, 60), (92, 66, 72), (120, 90, 92), (142, 112, 112)],
       "male": [(44, 22, 18), (50, 24, 19), (66, 30, 22), (92, 42, 30), (118, 54, 38), (132, 62, 44), (144, 72, 52), (164, 90, 66), (190, 118, 90), (204, 140, 110)],
       "young": [(122, 98, 80), (132, 106, 86), (160, 130, 106), (188, 156, 130), (208, 174, 148), (218, 184, 160), (226, 196, 172), (236, 212, 192), (244, 226, 210), (244, 228, 214)]}
GLINT = {"female": (206, 164, 164), "male": (255, 206, 160), "young": (255, 246, 232)}
BAND = np.array((206, 88, 78), float)       # the reddish band of the female, and the edges of its scales
BAND_NET = np.array((112, 40, 42), float)
INK = np.array((60, 48, 42), float)         # the bars of the young, and the edges of their scales
INK_NET = np.array((36, 28, 26), float)
LATERAL_LINE = ([22.0, 30.0, 40.0, 50.0, 60.0, 70.0, 88.0],
                [10.8, 10.3, 9.9, 9.9, 10.2, 10.6, 11.0])
FIRST_SCALE = 16.0                                # where the columns of scales are counted from
COLUMNS = ((3, 6), (26, 7), (24, 6))              # scales along it and their length in texels
ROW = ([18, 34, 50, 66, 84], [1.75, 1.85, 1.75, 1.50, 1.30])   # distance of the rows of scales


def depth_share(h, d):
    return np.clip((top(d) - h) / (top(d) - bot(d)), 0, 1)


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
    lengths = np.concatenate([[size] * count for count, size in COLUMNS])
    edges = np.concatenate([[0], np.cumsum(lengths)])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * U * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / lengths[0], np.where(x > edges[-1], len(lengths) + (x - edges[-1]) / lengths[-1], place))
    size = lengths[np.clip(place.astype(int), 0, len(lengths) - 1)]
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


def around(x, h, d, k):
    """The height, but running on over the level crown and the belly, where the height itself hardly changes: patterns
    that go by it do not end in stripes there."""
    out = half_width(d) / U - np.abs(x) / U
    return h + np.where(k < WIDEST, out, -out)


def ragged(d, h):
    """Unevenness of the pattern of the young, about -1..1: broad lobes, and speckles along every edge."""
    return 1.0 * (noise(d * 0.30, h * 0.22, 41) - 0.5) + 1.1 * (noise(d * 0.75, h * 0.62, 42) - 0.5) + 0.9 * (noise(d * 1.7, h * 1.5, 43) - 0.5)


def bars(d, h, g, f):
    """How dark the pattern of the young is, 0 or 1 with a hard, ragged edge: a bar behind the head, one under the front of
    the dorsal fin, and one from its end over the tail stalk. They slant: the lower down, the further back."""
    along = d - 5.5 * (np.clip(f, 0, 1) - 0.5) + 2.6 * ragged(d, g)
    reach = [np.minimum(along - a, b - along) for a, b in ((17.5, 28.0), (35.0, 55.0), (62.5, 82.5))]
    dark = np.maximum.reduce(reach)
    # the pale gap before the last bar closes towards the back; the belly stays pale
    dark = np.maximum(dark, 3.6 - 16 * f + 2.0 * ragged(d + 40, g) - 30 * (d < 50))
    dark = dark - 7.0 * step(0.86, 1.0, f + 0.10 * ragged(d + 9, g))
    speckle = noise(d * 1.4 + 7, g * 1.3, 44)
    return step(-0.12, 0.12, dark + 1.6 * step(0.70, 0.90, speckle) - 1.8 * step(0.26, 0.10, speckle))


def paint_skin(attrs, form):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (d + LENGTH / 2) / U, h / U - GROUND
    f, g = depth_share(h, d), around(x, h, d, k)
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    rim, u, v, j, i = scales(xs, rows(d, ring, t))
    chance = paintkit.cell_random(i, j + 40, 5)

    wander = 0.07 * (noise(d * 0.16, g * 0.10, 12) - 0.5)
    tone = np.clip(f + wander, 0, 1)
    plate, net = ramp(tone, STOPS, PLATE[form]), ramp(tone, STOPS, NET[form])
    glint = np.zeros_like(plate) + GLINT[form]
    if form == "female":    # the broad reddish band, whose soft edges follow whole scales
        soft = tone + 0.13 * (chance - 0.5) + 0.08 * (noise(d * 0.12 + 3, g * 0.2, 8) - 0.5)
        band = step(0.20, 0.44, soft) * step(0.86, 0.60, soft) * step(17, 30, d)
        plate, net = mix(plate, BAND, 0.92 * band), mix(net, BAND_NET, 0.92 * band)
        glint = mix(glint, (240, 156, 134), band)
    elif form == "male":    # deeper red in large soft patches, and along the lateral line
        patch = noise(d * 0.09 + 5, g * 0.13, 8)
        plate = mix(plate, (216, 74, 48), (0.16 + 0.34 * patch) * step(0.10, 0.3, f))
        plate = mix(plate, (206, 66, 46), 0.30 * step(0.16, 0.04, np.abs(tone - 0.56)))
    else:
        plate = mix(plate, (246, 186, 160), 0.45 * noise(d * 0.12 + 2, g * 0.16, 8) * step(0.2, 0.45, f) * step(0.95, 0.7, f))
    plate *= (1 + (0.05 if form == "young" else 0.14) * (chance - 0.5) * step(1.0, 0.85, f))[..., None]
    plate = mix(plate, glint, (0.20 if form == "young" else 0.34) * step(0.45, 0.85, u) * step(0.50, 0.20, v) * step(0.04, 0.20, f))

    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.50 * step(0.30, 0.05, u))
    strength = np.interp(f, [0.0, 0.45, 0.80, 0.94, 1.0], [0.78, 0.76, 0.66, 0.46, 0.30]) * (0.62 if form == "young" else 1.0)
    colour = mix(plate, net, strength * edge)
    if form == "young":
        dark = bars(d, h, g, f)
        ink = mix(INK * np.interp(f, [0.0, 0.2, 0.5, 1.0], [0.80, 1.0, 1.35, 1.4])[..., None], INK_NET, 0.60 * edge)
        ink *= (1 + 0.20 * (noise(d * 0.5, g * 0.5, 45) - 0.5))[..., None]
        colour = mix(colour, ink, dark)
    pore = (j == 0) & (d > 23) & (d < 85) & (rim > 1.0) & (v < 0.24)
    colour = mix(colour, {"female": (74, 26, 28), "male": (96, 32, 24), "young": (206, 180, 160)}[form], 0.24 * pore)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(f, [0.0, 0.10, 0.30, 0.55, 0.75, 0.90, 1.0], [0.95, 0.98, 1.0, 1.02, 1.0, 0.95, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.25, g * 0.3, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.024) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.975) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the skin at the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.36, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 7.6))[..., None]
    colour = mix(colour, FIN_ROOT[form], 0.70 * step(1.1, 0.75, np.hypot((d - 23.4) / 1.5, (h - 3.0) / 1.8)))
    # The scales run out on the root of the tail fin, whose colour they take on.
    ends = FIRST_CAUDAL - 0.05 + 0.32 * paintkit.cell_random(j, 7, 19)
    colour = mix(colour, CAUDAL_ROOT[form], 0.80 * step(ends, ends + 0.25, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, g, d, k, ring, f, form), colour)


FIN_ROOT = {"female": (170, 92, 88), "male": (226, 110, 78), "young": (236, 206, 180)}
CAUDAL_ROOT = {"female": (112, 62, 70), "male": (196, 92, 62), "young": (214, 184, 160)}

# From the throat over cheek and eye up to the crown, by the height as a share of the depth, counted from below.
HEAD_STOPS = [0.0, 0.08, 0.20, 0.38, 0.55, 0.70, 0.84, 1.0]
HEAD = {"female": [(178, 142, 140), (168, 122, 124), (160, 100, 104), (150, 88, 94), (124, 76, 86), (90, 58, 68), (68, 48, 57), (58, 43, 51)],
        "male": [(236, 156, 118), (240, 146, 100), (236, 126, 74), (212, 98, 58), (168, 68, 48), (122, 48, 40), (94, 42, 36), (84, 40, 34)],
        "young": [(252, 238, 222), (254, 236, 212), (254, 226, 186), (250, 212, 164), (232, 192, 146), (198, 164, 126), (170, 142, 112), (158, 132, 106)]}
# What the relief of the head is drawn with: light, shade, line, lips, light and dark on the lips, line of the mouth.
RELIEF = {"female": ((222, 146, 130), (84, 50, 60), (48, 28, 36), (164, 106, 104), (190, 132, 126), (88, 50, 56), (74, 34, 40)),
          "male": ((255, 174, 104), (140, 52, 38), (72, 26, 22), (208, 110, 76), (236, 144, 102), (116, 46, 36), (92, 34, 30)),
          "young": ((255, 240, 204), (196, 156, 116), (128, 96, 72), (246, 210, 180), (253, 226, 200), (176, 134, 108), (150, 98, 84))}


def paint_head(h, g, d, k, ring, f, form):
    """Smooth and without scales: a dark crown over a warmer cheek and gill cover."""
    light, shade, line, lips, lips_light, lips_dark, mouth_line = RELIEF[form]
    up = 1 - f
    head = ramp(np.clip(up + 0.12 * (noise(d * 0.45, g * 0.45, 2) - 0.5) + 0.06 * (noise(d * 1.3, g * 1.3, 4) - 0.5), 0, 1), HEAD_STOPS, HEAD[form])
    head = mix(head, line, 0.26 * step(0.56, 0.70, noise(d * 0.55 + 5, g * 0.6, 3)) * step(0.35, 0.6, up))
    head *= (1 + 0.08 * (noise(d * 1.1 + 3, g * 1.1, 6) - 0.5))[..., None]

    sides = step(0.95, 0.86, f)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [0.9, 2.4, 5.0, 8.6, 12.4]
    lengths = [12.0, 13.9, 15.1, 15.3, 14.8]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 14.6)
    middle = step(5.0, 1.0, np.hypot(d - 18.6, (h - 8.0) * 0.72))
    head = mix(head, light, (0.62 if form == "male" else 0.40) * middle * behind * sides)     # the gill cover shines in its middle
    head = mix(head, shade, 0.34 * ~behind * (d > 9) * (h < 12.8) * sides * step(1.7, 0.2, crease))
    head = mix(head, light, 0.40 * behind * sides * step(0.15, 0.6, crease) * step(2.6, 0.9, crease) * step(14.4, 12.0, h))
    head = mix(head, line, 0.62 * sides * (crease < 0.17) * step(12.6, 11.4, h))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, h, [(14.6, 3.6), (17.6, 2.7), (20.6, 3.4)])
    head = mix(head, shade, 0.60 * (seam < 0.17) * sides)
    # the free edge of the gill cover: a paler hem behind a dark line
    head = mix(head, shade if form == "young" else light, 0.40 * (ring > GILL_RING - 0.13) * (k > 2.9) * (k < 7.3))
    head = mix(head, line, 0.55 * (np.abs(ring - GILL_RING + 0.17) < 0.030) * (k > 2.8) * (k < 7.0))
    if form == "young":     # a dark smudge from the crown through the eye, and dark flecks on the nape
        across = np.abs(d - 10.8 - 0.10 * (h - 9)) + 1.7 * ragged(d + 20, g)
        head = mix(head, INK * 1.25, 0.55 * step(2.1, 1.3, across) * step(5.0, 6.4, h + ragged(d, g + 30)))
        flecks = step(0.56, 0.62, noise(d * 0.95 + 3, g * 0.95, 46)) * step(0.50, 0.62, up) * step(3.5, 6.5, d)
        head = mix(head, INK, 0.62 * flecks)
        head = mix(head, INK, bars(d, h, g, f) * step(0.53, 0.57, up + 0.10 * ragged(d, g)) * (d > 14))

    # The fleshy upper lip with a fold over it.
    cleft = mouth(d)
    height = np.interp(d, [0, 2.6, 5.0], [1.45, 1.6, 1.0])
    front = (d < 5.7) & (h > cleft - 0.8)
    lip = front & (h < cleft + height)
    head = mix(head, lips, 0.90 * lip)
    head = mix(head, lips_light, 0.55 * lip * step(0.50, 0.85, (h - cleft) / height))
    head = mix(head, lips_dark, 0.62 * front * ~lip * (h < cleft + height + 0.34))
    head = mix(head, mouth_line, 0.75 * front * (d < 5.3) * (h < cleft + 0.27))
    # The nostril: a large dark hole close before the eye, with a paler flap of skin on it.
    head = mix(head, light, 0.35 * (np.hypot((d - 6.75) / 0.90, (h - 10.85) / 0.80) < 1))
    return mix(head, line, 0.88 * (np.hypot((d - 7.0) / 0.62, (h - 10.8) / 0.50) < 1))


def paint_jaw(attrs, form):
    """The lower lip: thick flesh with rows of small bumps, and a dark groove between its two lobes."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    _, _, _, lips, lips_light, lips_dark, mouth_line = RELIEF[form]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [lips, lips_light, lips_light, lips, lips])
    bump = (paintkit.cell_random(xs // 2, ys // 2, 9) - 0.5) * 0.06 + 0.04 * (((xs // 2 + ys // 2) % 2) - 0.5)
    colour *= (1 + bump * step(1.3, 1.8, k))[..., None]
    colour = mix(colour, lips_dark, 0.70 * (k > 3.82))
    colour = mix(colour, HEAD[form][1], step(5.2, 6.0, d) * 0.9)     # behind, it runs out into the throat
    colour = mix(colour, lips_dark, 0.45 * (np.abs(d - 5.4) < 0.22) * (k > 1.4))
    colour *= (1 - 0.30 * step(2.6, 1.6, d))[..., None]      # the front looks forwards, into the light
    return mix(colour, mouth_line, 0.55 * (k < 1.14))


IRIS = {"female": [(176, 120, 96), (150, 98, 84), (118, 76, 70), (84, 56, 56)],
        "male": [(200, 118, 74), (168, 90, 60), (124, 64, 48), (84, 44, 38)],
        "young": [(255, 190, 96), (242, 150, 62), (206, 118, 50), (150, 88, 44)]}
SOCKETS = {"female": [(158, 98, 102), (128, 78, 88), (96, 60, 70), (74, 50, 59)],
           "male": [(232, 122, 70), (182, 78, 52), (130, 52, 42), (100, 43, 36)],
           "young": [(150, 122, 98), (126, 102, 84), (112, 90, 74), (104, 84, 70)]}


def paint_eye(attrs, form):
    """A dusky iris with a thin golden ring around the pupil, and one highlight; around it the rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.35, 0.95], IRIS[form])
    colour = np.where((radius < 0.62)[..., None], (255, 206, 112) if form == "young" else (228, 170, 104), colour)
    colour = np.where((radius < 0.50)[..., None], (12, 11, 14), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.3], SOCKETS[form])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (26, 18, 18), 0.75 * (radius > 0.90) * (radius <= 1.05))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 246, 240), colour)


THIN = 0.0120   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# Fins from the base to the edge, and their rays.
FIN = {"female": ([(142, 88, 96), (140, 78, 84), (122, 66, 75), (88, 52, 63)], (64, 37, 48)),
       "male": ([(214, 108, 74), (206, 92, 60), (182, 74, 50), (132, 54, 42)], (98, 40, 32))}


def mottled(m, seed, dark=0.52, long=7.0):
    """A fin of the young: blackish, with pale marks drawn out along the rays, fewer towards the base."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(72, 58, 50), (70, 60, 54), (62, 55, 52)])
    marks = 0.55 * noise(m.position * m.count * 0.95, m.along * long, seed) + 0.45 * noise(m.position * m.count * 1.9, m.along * long * 2.1, seed + 1)
    colour = mix(colour, (224, 206, 184), 0.85 * step(dark, dark + 0.05, marks - 0.07 * step(0.35, 0.0, m.along)))
    return mix(colour, (44, 36, 34), 0.42 * (m.ray < THIN))


def plain(m, form, seed, first=0, branch=0.55):
    colours, ray = FIN[form]
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], colours)
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 3, seed) - 0.5))[..., None]
    return rays_of(m, colour, ray, 0.58, branch=branch, first=first)


def without_specks(alpha):
    """Takes away texels that hang on to nothing: where the first rays nearly touch, some lie outside the fin."""
    for _ in range(3):
        beside = sum(np.roll(alpha, shift, (0, 1)).astype(int) for shift in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        alpha = alpha & (beside > 1)
    return alpha


def paint_dorsal(m, form):
    """The first rays lie close together and make a stout front edge: pale in the young."""
    stray = (m.position < 3.1 / (m.count - 1)) & ~(m.inside & (m.along <= 1))     # ends of rays beyond the smooth front edge
    front = m.inside & (m.position < 1.8 / (m.count - 1))
    if form == "young":
        return mix(mottled(m, 51, 0.53, 10.0), (230, 206, 176), 0.70 * front), without_specks(cut(m, 0.012) & ~stray)
    return mix(plain(m, form, 7, first=3, branch=0.62), FIN[form][1], 0.55 * front), without_specks(cut(m, 0.04 * (m.position > 3 / (m.count - 1))) & ~stray)


def paint_anal(m, form):
    if form == "young":
        colour = mix(mottled(m, 53, 0.56), (232, 206, 182), 0.8 * step(0.24, 0.12, m.along + 0.25 * (noise(m.position * 9, m.along * 8, 57) - 0.5)))
        return colour, cut(m, 0.02)
    return plain(m, form, 11, first=1), cut(m)


def paint_pectoral(m, form):
    """It faces upwards and gets more light than the flank."""
    colour = mottled(m, 55, 0.54) if form == "young" else plain(m, form, 13, first=1)
    colour = mix(colour, {"female": (150, 96, 96), "male": (232, 134, 94), "young": (220, 198, 172)}[form], 0.55 * ((m.ray < 0.026) & (m.cell + m.across < 0.5)))
    return 0.80 * colour, cut(m, 0.03)


def paint_pelvic(m, form):
    colour = mottled(m, 59, 0.52) if form == "young" else plain(m, form, 15, first=1)
    colour = mix(colour, {"female": (150, 96, 96), "male": (232, 134, 94), "young": (220, 198, 172)}[form], 0.55 * ((m.ray < 0.026) & (m.cell + m.across < 0.5)))
    return 0.80 * colour, cut(m, 0.03)


def paint_caudal(m, form):
    if form == "young":     # pale at its root, dusky towards the tips
        colour = mottled(m, 61, 0.60, 6.0)
        colour = mix(colour, (206, 178, 154), 0.85 * step(0.26, 0.10, m.along + 0.22 * (noise(m.position * 9, m.along * 8, 63) - 0.5)))
    else:
        colour = plain(m, form, 17, branch=0.45)
    return mix(colour, {"female": (62, 38, 48), "male": (124, 50, 38), "young": (66, 56, 54)}[form], 0.45 * step(0.88, 0.98, np.abs(m.position * 2 - 1))), cut(m, 0.02)


def rays_in(parts, name, form):
    """The rays that are drawn on a sheet: those of the adults are shorter than the sheet on back and belly."""
    if form != "young" and name == "dorsal":
        return dorsal_rays(LOW_FIN)
    if form != "young" and name == "pelvic":
        return pelvic_rays(0.76)
    return parts[name].rays


def paint(model, parts, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs, form)[skin]
    alpha |= skin
    k, ring = attrs[..., 3], attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, form)[mask], True
    for name, single in (("mouth", RELIEF[form][5]), ("gills", {"female": (56, 28, 34), "male": (92, 32, 28), "young": (140, 84, 72)}[form])):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = single, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath, but not on
    # its upper and lower edge, where one would look between them into the empty body.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0] - 1] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (k > 1.4) & (k < 6.6) & (ring > FIRST_CAUDAL + 0.55 + 0.42 * tongues))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays_in(parts, name, form)), form)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

ROLL = 10.0     # height of the axis about which the fish pitches and rolls


def fold_dorsal(clip, height):
    """Lowers the dorsal fin to a share of its height. The slope of its base flattens with it, so the fin is
    turned back by the difference and its base stays on the back. Both halves do the same about the same point."""
    turn = np.degrees(DORSAL_SLOPE - np.arctan(height * np.tan(DORSAL_SLOPE)))
    for bone in ("dorsal_fin_1", "dorsal_fin_2"):
        clip.hold(bone, "scale", (1, height, 1)).hold(bone, "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering close over the bottom: calm strokes of the wide pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 9 * animkit.sine(phase, 3, l)), s * (2 + 8 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * (2 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))     # it breathes, and the lips feel for food
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.9 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: a calm wave of the rear half, five beats in three seconds. The deep front stays stiff.
    swim = animkit.Clip(0.6, 14)
    animkit.yaw_wave(swim, [("body", -1.7, 0), ("rear", 5.5, 50), ("tail", 9.0, 105), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (3, sign * 8, 0))
    fold_dorsal(swim, 0.90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-12, sign * 33, sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (-6, sign * 24, sign * 8))
    fold_dorsal(dart, 0.45)
    dart.hold("anal_fin", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, float(-y(ROLL)) + 7.0 * U + 0.48 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (-12, s * (33 - 5 * max(0.0, curl(phase))), s * 8))
        flop.hold(f"pelvic_{side}", "rotation", (-6, sign * 24, sign * 8))
    fold_dorsal(flop, 0.60)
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
