"""Humboldt squid (Dosidicus gigas): model, texture and animations.

    python tools/species/humboldt_squid.py            writes the three asset files
    python tools/species/humboldt_squid.py --layout   writes a texture that shows the layout instead

A grown one with a mantle of 70 cm at real size, 16 units to the block, so 11.2 units of mantle and 7.9 of head and arms ahead of it. It lies
along Z with the middle of the whole animal at z = 0, and has the bones and clips of european_squid.py, whose general helpers it uses.

What makes it a jumbo squid and no large Loligo: a thick heavy cylinder of a mantle, fins that together are a broad rhomb on its hind half only
and sit high on the back, a head as broad as the opening of the mantle, and strong arms of which each runs out into a thread of its own. The left
half shows the texels of the right one, which leaves twice as many for each.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from european_squid import SIDES, UP, about, angles, oval, pulse, table, unit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "humboldt_squid"
WIDTH, HEIGHT = 512, 256
DENSITY = 30             # texels per unit: a texel is about 2 mm of squid
EYE_DENSITY = 46
TENTACLE_DENSITY = 11    # when it is shot out
CORNER = {"mantle": (3, 3), "head": (362, 3), "fin": (344, 142), "arm_1": (3, 144), "arm_2": (171, 144), "arm_3": (1, 189), "arm_4": (180, 190),
          "tentacle": (362, 114), "rim": (495, 3), "lid": (456, 3), "eye": (318, 101), "funnel": (458, 49), "mouth": (296, 3)}
HOLE = (346, 240)         # a dark patch for the opening of the funnel


def add_tube(mesh, rings, along, middle, island, attrs, far=False, sides=(1, -1), flat=False):
    """A skin over rings of points, unrolled around the point `middle` of each ring. `along` says where on the texture a ring lies, in units;
    points before or behind their ring's middle lie there as well, unless it is `flat`. `attrs(ring, point, arc)`, the arc counted from the
    first point. The second of the `sides` shows the texels of the first."""
    flats, arcs = [], []
    for ring, u in zip(rings, along):
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])
        arcs.append(arc)
        ahead = np.zeros(len(ring)) if flat else ring[:, 2] - ring[int(middle), 2]
        flats.append(np.stack([(u + ahead) * DENSITY, (arc - np.interp(middle, np.arange(len(arc)), arc)) * DENSITY], axis=1))
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0)
        if len(sides) == 2 and abs(rings[i][0, 0]) < 1e-9:  # half a ring, whose other half is its mirror picture
            inside[0] = 0
        for k in range(len(rings[0]) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in sides:
                flip = (side, 1, 1)
                mesh.add([rings[a][b] * flip for a, b in corners], [flats[a][b] for a, b in corners], inside=inside * flip, island=island,
                         attrs=[attrs(a, b, arcs[a][b]) for a, b in corners], mirrored=far or side == -1)


def half(z, w, top, bottom, widest, turns, power=1.0):
    """The right half of a ring, from the back to the belly."""
    return oval(z, w, top, bottom, widest, turns, power)[len(turns) - 1:]


# ---------------------------------------------------------------------------------------------
# Mantle. Half width, top, bottom and the height of its greatest width. It keeps its girth over more than half its length and then tapers with a
# hollow curve between the fins.

EDGE, END = -1.65, 9.55
MANTLE_ROWS = np.array([
    (-1.65, 1.24, 2.70, 0.24, 1.46),
    (-1.10, 1.32, 2.78, 0.15, 1.46),
    (0.55, 1.46, 2.90, 0.05, 1.46),
    (2.50, 1.50, 2.92, 0.03, 1.46),
    (4.10, 1.39, 2.82, 0.13, 1.46),
    (5.50, 1.13, 2.60, 0.38, 1.47),
    (6.80, 0.77, 2.30, 0.76, 1.52),
    (7.95, 0.43, 2.02, 1.15, 1.58),
    (8.95, 0.17, 1.80, 1.46, 1.63),
    (9.55, 0.0, 1.66, 1.66, 1.66),
])
MANTLE_AT = MANTLE_ROWS[:, 0]
MANTLE = table(MANTLE_ROWS)
MANTLE_TURNS = (0, 24, 47, 69, 91, 113, 135, 157, 180)


def edge_shift(z_share, upper):
    """The front edge has a low lobe over the neck; below it is cut out for the funnel, with a corner on either side. `z_share`: 0 in the middle."""
    return np.where(upper, -0.26 * (1 - z_share) ** 1.6, 0.34 * np.clip(1 - 1.35 * z_share, 0, 1) - 0.10 * np.clip(1 - np.abs(z_share - 0.8) / 0.25, 0, 1))


def mantle_ring(z, turns=MANTLE_TURNS):
    ring = half(z, *MANTLE(z), turns)
    if z == EDGE:
        ring[:, 2] += edge_shift(np.abs(np.sin(np.radians(turns))), ring[:, 1] > MANTLE(z)[3])
    return ring


@functools.cache
def mantle_along():
    """Where the rings lie on the texture: spaced by the way over the skin, or the pointed end would be smeared."""
    rings = [half(z, *MANTLE(z), MANTLE_TURNS) for z in MANTLE_AT]
    way = [np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rings, rings[1:])]
    return np.concatenate([[0.0], np.cumsum(way)])


def add_mantle(mesh, far=False):
    stations = MANTLE_AT if not far else MANTLE_AT[[0, 3, 5, 7, 9]]
    turns = MANTLE_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [mantle_ring(z, turns) for z in stations]
    middle = (len(turns) - 1) // 2
    # the edge is not even, so that rings are placed by their sides
    along = [np.interp(z, MANTLE_AT, mantle_along()) + ring[middle, 2] - z for z, ring in zip(stations, rings)]
    down = np.array(turns) / 180
    add_tube(mesh, rings, along, middle, "mantle", lambda i, k, arc: (rings[i][k][2], arc, down[k]), far)
    if not far:  # the thick wall turns in to the neck
        outer, inner = rings[0], half(-1.20, *HEAD(-1.20), turns) * (0.98, 1, 1)
        for k in range(len(outer) - 1):
            uvs = [(0, k * 5), (0, k * 5 + 5), (14, k * 5 + 5), (14, k * 5)]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (outer[k], outer[k + 1], inner[k + 1], inner[k])], uvs, outward=(0, 0, -1), island="rim",
                         attrs=[(outer[k + (n in (1, 2))][1], u / 14) for n, (u, _) in enumerate(uvs)], mirrored=side == -1)


# ---------------------------------------------------------------------------------------------
# Fins: together a rhomb nearly half as long as the mantle and wider than long, with rounded corners at the sides. The sheet is a little larger
# than the fin, whose outline the texture cuts out.

SPAN = table([(4.12, 0.95), (4.20, 1.40), (4.42, 1.88), (4.75, 2.38), (5.12, 2.84), (5.48, 3.20), (5.80, 3.45), (6.08, 3.58), (6.33, 3.60), (6.60, 3.48), (6.95, 3.20),
              (7.45, 2.70), (8.00, 2.08), (8.55, 1.42), (9.05, 0.80), (9.40, 0.36), (9.62, 0.05)])   # from the middle of the back to the edge
SHEET = table([(4.08, 2.02), (4.55, 2.62), (5.05, 3.18), (5.60, 3.64), (6.55, 3.64), (7.15, 3.12), (7.90, 2.30), (9.66, 0.12)])
PIECES = ((4.08, 4.55), (4.55, 5.05), (5.05, 5.60), (5.60, 6.07), (6.07, 6.55), (6.55, 7.15), (7.15, 7.90), (7.90, 9.66))
OVERLAP = 0.12
FRONT, BACK = PIECES[0][0], PIECES[-1][-1]
SPAN_ENDS = 4.12, 9.62


def hinge_point(z):
    """High on the side of the back, so that from above the fins cover the taper of the mantle."""
    w, top, _, widest = MANTLE(z)
    return np.array([w * 0.83, widest + (top - widest) * 0.555, z])


def fin_point(z, share):
    """From just inside the mantle (0) to the edge of the sheet (1)."""
    root = hinge_point(z)
    inner = root[0] * 0.86 - 0.07 * np.clip(z - 8.3, 0, 1)  # at the hind end the two overlap, or a gap opens there when they beat
    x = inner + share * (max(SHEET(z)[0], inner + 0.03) - inner)
    q = max(x - root[0], 0)
    lift = 0.10 * q - 0.062 * q * q + 0.16 * min(q / 1.7, 1) * np.sin(2 * np.pi * (z - 4.3) / 5.0)
    return np.array([x, root[1] + lift - 0.25 * max(root[0] - x, 0), z])


def add_fin(mesh, piece, side, far=False):
    a, *between, c = PIECES[piece]
    columns = [max(a - OVERLAP, FRONT), *between, min(c + OVERLAP, BACK)]
    shares = (0.0, 0.33, 0.67, 1.0) if not far else (0.0, 1.0)
    if far:
        columns = [columns[0], columns[-1]]
    for s, t in zip(columns, columns[1:]):
        for low, high in zip(shares, shares[1:]):
            points = [fin_point(s, low), fin_point(t, low), fin_point(t, high), fin_point(s, high)]
            mesh.add([p * (side, 1, 1) for p in points], [(p[2] * DENSITY, -p[0] * DENSITY) for p in points], outward=(0, 1, 0), island="fin",
                     attrs=[(p[2], p[0]) for p in points], mirrored=far or side == -1)


HINGE = np.array([(1.17, 2.22, 4.08), (0.0, 1.66, 9.62)])  # all pieces turn about this one line, or folding the fin would tear it


def fin_frame(piece):
    """Pivot in the hinge, its direction and the length of the piece, for the right side."""
    a, c = PIECES[piece][0], PIECES[piece][-1]
    start, end = HINGE
    return start + (end - start) * ((a + c) / 2 - start[2]) / (end[2] - start[2]), unit(end - start), c - a


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel.

HEAD_AT = (-1.20, -1.95, -2.55, -3.20, -3.65, -4.00)
HEAD = table([
    (-4.00, 0.90, 2.28, 0.62, 1.44),
    (-3.65, 1.00, 2.38, 0.53, 1.44),
    (-3.20, 1.10, 2.47, 0.46, 1.44),
    (-2.55, 1.16, 2.52, 0.42, 1.45),
    (-1.95, 1.08, 2.50, 0.46, 1.46),
    (-1.20, 0.98, 2.40, 0.54, 1.46),
])
HEAD_TURNS = (0, 30, 60, 90, 120, 150, 180)
EYE, EYE_AXIS = np.array([1.045, 1.42, -2.72]), unit((1, -0.02, -0.12))
DOME = ((0.0, 0.56, 0.52), (0.20, 0.41, 0.385), (0.29, 0.24, 0.225))  # out along the axis, radius along the head and upright
BULGE = 0.325                                                       # how far out the middle of the eye lies
LID_REACH = (0.60, 0.41)                                            # on the texture the slope of the lid lies flat around the eye


def add_head(mesh, far=False):
    stations = HEAD_AT if not far else (-1.30, -2.60, -3.90)
    turns = HEAD_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [half(z, *HEAD(z), turns, 0.9) for z in stations]
    down = np.array(turns) / 180
    add_tube(mesh, rings, stations, (len(turns) - 1) // 2, "head", lambda i, k, arc: (stations[i], arc, down[k]), far)
    if not far:
        ring = np.concatenate([rings[-1], rings[-1][-2:0:-1] * (-1, 1, 1)])
        centre = np.array([0, 1.44, HEAD_AT[-1] - 0.10])
        for k in range(0, 12, 2):
            points = [centre, ring[k], ring[k + 1], ring[(k + 2) % 12]]
            mesh.add(points, [(p[0] * DENSITY * 0.75, -p[1] * DENSITY * 0.75) for p in points], outward=(0, 0, -1), island="mouth", attrs=[(p[0], p[1] - 1.44) for p in points])


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1.0]) + EYE_AXIS * EYE_AXIS[2])
    up = np.cross(ahead, EYE_AXIS)
    up *= np.sign(up[1])
    turns = np.radians(np.arange(8) * 45 + 22.5)
    back = 0.10 * far  # from afar nothing hides the edge of the eye, so it sits deeper
    rings = [[EYE + (out - back) * EYE_AXIS + a * np.cos(t) * ahead + b * np.sin(t) * up for t in turns] for out, a, b in DOME]
    spot = lambda r, k: (LID_REACH[r] * np.cos(turns[k]), LID_REACH[r] * np.sin(turns[k]))
    flip = np.array([side, 1, 1])
    middle = (EYE - 0.3 * EYE_AXIS) * flip
    _, a, b = DOME[1]
    place = lambda c, s: (-c * a * EYE_DENSITY, -s * b * EYE_DENSITY)
    around = lambda r, k: (DOME[r][1] / a * np.cos(turns[k]), DOME[r][1] / a * np.sin(turns[k]))
    if not far:
        for k in range(8):
            m = (k + 1) % 8
            corners = [(0, k), (0, m), (1, m), (1, k)]
            mesh.add([rings[i][j] * flip for i, j in corners], [(-spot(i, j)[0] * DENSITY, -spot(i, j)[1] * DENSITY) for i, j in corners],
                     inside=middle, island="lid", attrs=[(*spot(i, j), rings[i][j][2], rings[i][j][1]) for i, j in corners], mirrored=side == -1)
            corners = [(1, k), (1, m), (2, m), (2, k)]
            mesh.add([rings[i][j] * flip for i, j in corners], [place(*around(i, j)) for i, j in corners], inside=middle, island="eye",
                     attrs=[around(i, j) for i, j in corners], mirrored=side == -1)
    last = 1 if far else 2
    centre = EYE + (BULGE - back) * EYE_AXIS
    for k in range(0, 8, 2):
        points = [centre] + [rings[last][(k + j) % 8] for j in range(3)]
        spots = [(0, 0)] + [around(last, (k + j) % 8) for j in range(3)]
        mesh.add([p * flip for p in points], [place(*s) for s in spots], outward=EYE_AXIS * flip, island="eye", attrs=spots, mirrored=far or side == -1)


FUNNEL = ((-1.15, 0.62, 0.56, 0.40), (-2.05, 0.46, 0.46, 0.31), (-2.85, 0.42, 0.25, 0.19))  # z, height, half width, half height


def add_funnel(mesh, far=False):
    turns = np.radians(np.linspace(-90, 270, 4 if far else 9))
    rings = [np.stack([a * np.cos(turns), y + b * np.sin(turns), np.full(len(turns), z)], axis=1) for z, y, a, b in (FUNNEL if not far else FUNNEL[::2])]
    add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(turns) - 1) / 2, "funnel", lambda i, k, arc: (rings[i][k][2], k / (len(turns) - 1)), far, sides=(1,), flat=True)
    if not far:
        ring = rings[-1] * (0.98, 1, 1) + (0, 0, 0.05)
        for four in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
            mesh.add([ring[k] for k in four], [(4 * (n in (1, 2)), 4 * (n > 1)) for n in range(4)], outward=(0, 0, -1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Arms: at their roots sectors of one bundle, whose middle, half width and heights above and below the middle change to the front. Further out each
# is a limb of its own and runs out into a thread.

BUNDLE = table([
    (-9.60, 1.40, 0.36, 0.30, 0.34),
    (-8.30, 1.40, 0.40, 0.34, 0.38),
    (-7.20, 1.41, 0.54, 0.47, 0.50),
    (-6.10, 1.42, 0.78, 0.68, 0.71),
    (-5.20, 1.43, 0.95, 0.85, 0.86),
    (-4.45, 1.44, 0.99, 0.90, 0.88),
    (-3.62, 1.44, 0.90, 0.80, 0.78),
])
SLIM = table([(-9.6, 0.20), (-8.7, 0.27), (-8.0, 0.44), (-7.1, 0.78), (-6.2, 0.95), (-5.4, 1.0)])  # thickness of an arm, as a share of its sector
BASE_AT, TIP_AT = (-3.62, -4.45, -5.30, -6.10), (-6.10, -7.05, -7.95)
SETBACK = 0.22      # the tip reaches back into the arm by this much, which closes the joint when it bends
ARMS = {            # from the middle of the top round to the middle of the belly: points of the outside (degrees, share of the bundle), tip
    1: (((0, 0.90), (20, 1.07), (40, 0.90)), -8.75),
    2: (((40, 0.90), (59, 1.08), (79, 0.90)), -9.30),
    3: (((79, 0.90), (101, 1.10), (125, 0.90)), -9.55),
    4: (((125, 0.90), (150, 1.08), (180, 0.90)), -9.05),
}
KEEL = table([(-7.3, 0.0), (-6.3, 0.15), (-5.2, 0.15), (-4.0, 0.0)])  # the third arm is broadened by a keel on its outside
THREAD = {1: (0.13, -0.05), 2: (0.05, 0.14), 3: (0.12, 0.10), 4: (-0.02, -0.15)}   # how far the end strays outwards and to the side
HOLLOW = 0.34


def sector(z, degrees, share):
    y, w, above, below = BUNDLE(z)
    t = np.radians(degrees)
    return np.array([w * share * np.sin(t), y + share * np.cos(t) * (above if np.cos(t) > 0 else below), z])


def arm_middle(arm):
    outside, _ = ARMS[arm]
    return (outside[0][0] + outside[-1][0]) / 2


def stray(arm, z):
    """The way a thread has left the bundle at z."""
    t = np.radians(arm_middle(arm))
    out, aside = THREAD[arm]
    way = np.clip((-6.9 - z) / 2.2, 0, 1.2)
    return out * way ** 1.5 * np.array([np.sin(t), np.cos(t), 0]) + aside * np.sin(way * 2.6) * np.array([np.cos(t), -np.sin(t), 0])


def arm_ring(arm, z, slim=1.0):
    outside, _ = ARMS[arm]
    middle = arm_middle(arm)
    ridge = KEEL(z)[0] if arm == 3 else 0
    inner = sector(z, middle, HOLLOW)
    ring = np.array([inner] + [sector(z, t, r + ridge * (0 < n < 2)) for n, (t, r) in enumerate(outside)] + [inner])
    slim = slim * SLIM(z)[0]
    return ring.mean(axis=0) + (ring - ring.mean(axis=0)) * (slim, slim, 1) + stray(arm, z)


def add_arm(base, tip, arm, side, far=False):
    outside, end = ARMS[arm]
    point = np.array([sector(end, arm_middle(arm), 0.65) + stray(arm, end)] * 5)
    first = [arm_ring(arm, z) for z in ((-3.90, TIP_AT[0]) if far else BASE_AT)]
    if far:
        second = [arm_ring(arm, TIP_AT[0] + SETBACK, 0.97), point]
    else:
        second = [arm_ring(arm, TIP_AT[0] + SETBACK, 0.95), *(arm_ring(arm, z) for z in TIP_AT[1:]), arm_ring(arm, (TIP_AT[-1] + 2 * end) / 3), point]
    pick = [0, 1, 3, 4] if far else list(range(5))
    down = np.array([arm_middle(arm)] + [t for t, _ in outside] + [arm_middle(arm)])[pick] / 180
    for mesh, rings in ((base, first), (tip, second)):
        rings = [ring[pick] for ring in rings]

        def attrs(i, k, arc, rings=rings):
            wide = np.linalg.norm(np.diff(rings[i], axis=0)[:, :2], axis=1)
            return rings[i][k][2], arc - wide.sum() / 2, max(wide[1:-1].sum() / 2, 0.012), down[k]
        # the ends of the unrolled skin are the edge inside the bundle, its middle is the middle of the outside
        add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(pick) - 1) / 2, f"arm_{arm}", attrs, far, sides=(side,), flat=True)


# Tentacles, as they are when shot out: distance from the root, half width, half height. In the model they are shrunk. Short and thick for a squid.
TENTACLE = ((0.0, 0.15, 0.15), (3.3, 0.12, 0.12), (6.3, 0.11, 0.11), (7.1, 0.25, 0.14), (8.5, 0.03, 0.03))
STRETCH = np.array([2.8, 2.8, 3.8])
TENTACLE_ROOT = np.array([0.10, 1.42, -3.95])


def add_tentacle(mesh, side, far=False):
    turns = np.radians((45, 135, 225, 315, 405)) if not far else np.radians((90, 210, 330, 450))
    parts = TENTACLE if not far else (TENTACLE[0], TENTACLE[3], TENTACLE[4])
    for (d, a, b), (e, c, f) in zip(parts, parts[1:]):
        for k in range(len(turns) - 1):
            corners = [(d, a, b, k), (e, c, f, k), (e, c, f, k + 1), (d, a, b, k + 1)]
            points = [(TENTACLE_ROOT + np.array([w * 1.41 * np.cos(turns[j]), h * 1.41 * np.sin(turns[j]), -along]) / STRETCH) * (side, 1, 1) for along, w, h, j in corners]
            mesh.add(points, [(along * TENTACLE_DENSITY, 5 * j) for along, _, _, j in corners], inside=(TENTACLE_ROOT - (0, 0, (d + e) / 2 / STRETCH[2])) * (side, 1, 1),
                     island="tentacle", attrs=[(along, j / (len(turns) - 1)) for along, _, _, j in corners], mirrored=far or side == -1)


BODY = (0, 1.46, 2.4)
HEAD_PIVOT = (0, 1.45, -1.60)
FUNNEL_PIVOT = (0, 0.60, -1.40)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    far = model.far

    def both(name, parent, pivot, add, *args):
        """A bone with what is seen from near and from afar."""
        far[name] = Mesh()
        mesh = model.bone(name, parent, pivot)
        add(mesh, *args)
        add(far[name], *args, far=True)
        return mesh

    both("body", "root", BODY, add_mantle)
    for side, word in SIDES:
        for piece in range(len(PIECES)):
            both(f"fin_{word}_{piece + 1}", "body", fin_frame(piece)[0] * (side, 1, 1), add_fin, piece, side)
    both("funnel", "body", FUNNEL_PIVOT, add_funnel)
    head = both("head", "body", HEAD_PIVOT, add_head)
    for side, _ in SIDES:
        add_eye(head, side)
        add_eye(far["head"], side, True)
    for side, word in SIDES:
        for arm in ARMS:
            name = f"arm_{word}_{arm}"
            flip = (side, 1, 1)
            base = model.bone(name, "head", sector(-3.90, arm_middle(arm), 0.70) * flip)
            tip = model.bone(f"{name}_tip", name, sector(TIP_AT[0] + 0.06, arm_middle(arm), 0.70) * flip)
            add_arm(base, tip, arm, side)
            far[name], far[f"{name}_tip"] = Mesh(), Mesh()
            add_arm(far[name], far[f"{name}_tip"], arm, side, True)
    for side, word in SIDES:
        both(f"tentacle_{word}", "head", TENTACLE_ROOT * (side, 1, 1), add_tentacle, side)
    place(model)
    return model


def place(model):
    """Moves every part to its corner of the texture; until now each has texture coordinates of its own."""
    low = {}
    every = model.faces() + [face for mesh in model.far.values() for face in mesh.faces]
    for face in every:
        if face.island in ("arm_3", "arm_4"):  # turned round, so that their thin ends lie beside the broad ones of the other two
            face.uvs = [(-u, v) for u, v in face.uvs]
    for face in model.faces():
        low[face.island] = np.minimum(low.get(face.island, np.inf), np.min(face.uvs, axis=0))
    for face in every:
        shift = np.subtract(CORNER.get(face.island, HOLE), low[face.island])
        face.uvs = [tuple(np.array(uv) + shift) for uv in face.uvs]


# ---------------------------------------------------------------------------------------------
# Painting. Places on the skin are given along the body (z), around it from the middle of the back (arc) and by the share of the way from the
# back to the belly (down). It is painted red, as it is when it hunts, with the pale ground coming through on the sides and below.

DARK = np.array((74, 20, 25.0))
MAROON = np.array((112, 30, 31.0))
COPPER = np.array((190, 92, 52.0))
GROUND = np.array((238, 206, 196.0))


def grain(z, arc, seed):
    """The colour cells are smaller than a texel; what is left of them is a fine unrest, -1..1."""
    turned = (0.8 * z + 0.6 * arc, 0.8 * arc - 0.6 * z)  # or the grid it is made on would show
    fine = noise(turned[0] * 19, turned[1] * 19, seed) - 0.5
    return 1.2 * fine + 0.8 * (noise(turned[0] * 8, turned[1] * 8, seed + 1) - 0.5)


def skin(z, arc, down, seed):
    """Deep maroon along the back, copper red on the sides, paler from the lower side on."""
    down = down + 0.07 * (noise(z * 0.9, arc * 1.5, seed + 1) - 0.5)
    colour = ramp(down, [0.0, 0.14, 0.32, 0.50, 0.64, 0.80, 1.0],
                  [(98, 27, 29), (120, 33, 33), (146, 46, 39), (168, 66, 53), (196, 110, 94), (224, 170, 156), (238, 204, 194)])
    sheen = step(0.50, 0.82, noise(z * 0.55 + 4, arc * 1.1, seed + 2)) * step(0.05, 0.18, down) * step(0.62, 0.40, down)
    colour = mix(colour, COPPER, 0.42 * sheen)
    # where the colour cells are closed the pale ground shows, in cloudy patches low on the sides
    cloud = 0.7 * noise(z * 0.8 + 9, arc * 1.6, seed + 3) + 0.3 * noise(z * 2.4, arc * 3.6, seed + 4)
    colour = mix(colour, GROUND, 0.50 * step(0.52, 0.72, cloud) * step(0.36, 0.60, down))
    colour = mix(colour, (150, 52, 46), 0.40 * step(0.46, 0.30, cloud) * step(0.45, 0.60, down) * step(1.0, 0.72, down))
    unrest = grain(z, arc, seed) * np.interp(down, (0.5, 0.85), (1, 0.45))  # on the pale belly it would look like spots
    colour = mix(colour, DARK, 0.34 * np.clip(unrest, 0, 1))
    return mix(colour, (226, 140, 104), 0.26 * np.clip(-unrest, 0, 1))


def paint_mantle(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 21)
    # a broad dark band along the middle of the back, narrower towards the end
    band = np.interp(z, (-1.6, 3.0, 9.0), (0.62, 0.60, 0.10)) * (0.85 + 0.3 * noise(z * 1.2, arc * 0, 8))
    colour = mix(colour, DARK, 0.40 * step(band * 1.9, band * 0.15, arc))
    # shade under the root of the fins, and the hind end red all round
    colour = mix(colour, MAROON, 0.45 * step(0.075, 0.0, np.abs(down - 0.36)) * step(4.1, 4.7, z) * step(9.5, 9.0, z))
    colour = mix(colour, (168, 70, 56), 0.40 * step(7.0, 9.3, z) * step(0.4, 0.6, down))
    # the thick front edge: a dark line, and the pale cut of the wall
    edge = EDGE + edge_shift(np.sin(np.pi * down), down < 0.5)
    colour = mix(colour, DARK, 0.40 * step(0.34, 0.10, z - edge) * step(1.0, 0.5, down))
    return mix(colour, (216, 146, 124), 0.70 * step(0.085, 0.045, z - edge))


def paint_head(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down * 0.92, 121)
    colour = mix(colour, DARK, 0.40 * step(0.32, 0.04, down) * step(-3.9, -3.1, z))
    # pale round the eye, and a fold of the neck behind it
    colour = mix(colour, (222, 162, 146), 0.45 * step(0.95, 0.55, np.hypot(z + 2.72, (down - 0.53) * 3.6)))
    fold = np.abs(z + 1.98 + 0.10 * np.sin(down * 9))
    colour = mix(colour, (92, 28, 32), 0.45 * step(0.10, 0.03, fold) * step(0.12, 0.25, down) * step(0.85, 0.7, down))
    # the neck is white where the mantle usually covers it
    colour = mix(colour, (232, 206, 196), 0.60 * step(-2.00, -1.75, z) * step(0.10, 0.30, down))
    return mix(colour, (76, 26, 30), 0.60 * step(-1.70, -1.40, z))


def paint_lid(attrs):
    a, b, z, y = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = skin(z, 2.0 - 1.1 * b, 0.50 - 0.34 * b, 131)
    colour = mix(colour, (222, 162, 146), 0.40)
    colour = mix(colour, (206, 158, 150), 0.55 * step(0.56, 0.47, radius))
    return mix(colour, (70, 26, 32), 0.75 * step(0.455, 0.425, radius))


def paint_eye(attrs):
    """A large round pupil in a silvery white iris that is bluish towards the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, -0.2, 0.5, 1.0], [(230, 220, 214), (212, 214, 216), (180, 190, 198), (140, 144, 156)])
    pupil = np.hypot(a, b - 0.02)
    colour = mix(colour, (112, 138, 160), 0.75 * step(0.84, 0.70, pupil))
    colour = mix(colour, (14, 14, 24), step(0.71, 0.64, pupil))
    colour = mix(colour, (52, 72, 98), 0.55 * step(0.46, 0.18, np.hypot(a - 0.10, b + 0.16)))
    colour = mix(colour, (196, 212, 222), 0.75 * step(0.15, 0.08, np.hypot(a - 0.22, b - 0.26)))
    return mix(colour, (78, 34, 40), 0.85 * step(0.88, 0.95, radius))


def paint_arm(attrs, arm):
    z, v, wide, down = (attrs[..., i] for i in range(4))
    share = v / wide
    s = -z
    colour = skin(z, v + 2 * arm, 0.05 + 0.80 * down, 200 + 10 * arm)
    colour = mix(colour, (112, 36, 38), 0.45 * step(0.42, 0.05, np.abs(share)) * step(4.0, 4.8, s) * step(1.0, 0.6, down))   # darker along the ridge
    colour = mix(colour, (222, 160, 142), 0.35 * step(0.70, 0.92, np.abs(share)))                                             # their edges are pale
    colour = mix(colour, (134, 58, 54), 0.60 * step(7.0, 8.3, s))                                                             # the threads
    if arm == 3:  # the thin edge of the keel
        colour = mix(colour, (206, 118, 92), 0.55 * step(0.12, 0.04, np.abs(share)) * step(4.6, 5.2, s) * step(7.0, 6.4, s))
    # The inside with its two rows of suckers, one on each face. They get smaller and more crowded towards the tip.
    inner = np.broadcast_to(np.array((212, 158, 146.0)), colour.shape)
    depth = np.maximum(np.abs(v) - wide, 0)
    size = np.interp(s, (3.8, 5.0, 6.5, 8.0), (0.20, 0.24, 0.20, 0.10))
    count = np.interp(s, *sucker_count())
    middle = np.minimum(np.interp(s, (3.8, 6.0, 7.5), (0.22, 0.20, 0.10)), wide)
    sucker = np.hypot(depth - middle, ((count + 0.5 * (v > 0)) % 1 - 0.5) * size / 0.8) / size
    inner = mix(inner, (150, 66, 62), 0.45 * step(0.60, 0.48, sucker))
    inner = mix(inner, (238, 212, 196), 0.95 * step(0.46, 0.38, sucker) * np.interp(s, (6.0, 7.2), (1, 0.35)))
    inner = mix(inner, (152, 84, 74), 0.65 * step(0.22, 0.14, sucker))
    inner = mix(inner, (176, 92, 78), 0.8 * step(0.080, 0.035, depth))  # or white would flash between the closed arms
    inner = mix(inner, (150, 76, 68), 0.70 * step(7.2, 8.2, s))
    return np.where((np.abs(share) < 1.02)[..., None], colour, inner)


@functools.cache
def sucker_count():
    """How many suckers lie between the root and a place along the arm."""
    s = np.linspace(3.6, 9.7, 200)
    size = np.interp(s, (3.8, 5.0, 6.5, 8.0), (0.20, 0.24, 0.20, 0.10))
    return s, np.concatenate([[0.0], np.cumsum(np.diff(s) * 0.8 / size[1:])])


def paint_fin(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    root = np.interp(z, MANTLE_AT, MANTLE_ROWS[:, 1]) * 0.83
    span = SPAN(z)[0]
    share = np.clip((x - root) / np.maximum(span - root, 0.1), 0, 1)
    colour = ramp(share, [0.0, 0.25, 0.60, 1.0], [(120, 36, 34), (112, 33, 34), (138, 48, 42), (164, 72, 56)])
    colour = mix(colour, COPPER, 0.35 * step(0.50, 0.80, noise(z * 0.8, x * 1.1, 71)))
    colour = mix(colour, DARK, 0.30 * step(0.50, 0.80, noise(z * 0.9 + 7, x * 1.0, 72)))
    # the muscle fibres run out from the root
    fibre = noise((z - 0.25 * x) * 9, x * 1.2, 77) - 0.5
    colour = mix(colour, (196, 104, 78), 0.35 * np.clip(fibre, 0, 1))
    colour = mix(colour, DARK, 0.35 * np.clip(-fibre, 0, 1))
    unrest = grain(z, x, 75)
    colour = mix(mix(colour, DARK, 0.28 * np.clip(unrest, 0, 1)), (220, 130, 98), 0.22 * np.clip(-unrest, 0, 1))
    return mix(colour, (206, 128, 104), 0.45 * step(0.11, 0.05, edge_distance(z, x)))


def edge_distance(z, x):
    """How far a point lies inside the outline of the fin."""
    places = np.linspace(*SPAN_ENDS, 206)
    outline = np.stack([places, SPAN(places)[0]], axis=1)[places > 4.17]
    near = np.full(z.shape, np.inf)
    for a, b in zip(outline, outline[1:]):
        near = np.minimum(near, paintkit.segment_distance(z, x, a, b)[0])
    return near


def fin_alpha(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    return (x <= SPAN(z)[0]) & (z > SPAN_ENDS[0]) & (z < SPAN_ENDS[1])


def paint_funnel(attrs):
    z, turn = attrs[..., 0], attrs[..., 1]
    below = np.abs(turn - 0.5) * 2  # 1 in the middle of the underside
    colour = skin(z, turn * 2.4, 0.62 + 0.30 * below, 75)
    return mix(colour, (176, 88, 74), 0.55 * step(-2.62, -2.74, z))


def paint_mouth(attrs):
    return ramp(np.hypot(attrs[..., 0], attrs[..., 1]), [0.10, 0.14, 0.20, 0.34, 0.75], [(34, 20, 22), (72, 40, 38), (232, 200, 190), (206, 146, 134), (136, 62, 56)])


def paint_tentacle(attrs):
    along, turn = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((226, 176, 160.0)), (*along.shape, 3)), (168, 78, 66), 0.75 * noise(along * 2.2, turn * 8, 3))
    club = (along > 6.5) * (along < 8.4)
    sucker = np.hypot((along / 0.40) % 1 - 0.5, (turn * 4) % 1 - 0.5)
    colour = mix(colour, (176, 90, 80), 0.55 * club)
    return mix(colour, (238, 212, 196), 0.85 * club * step(0.46, 0.30, sucker))


def paint_rim(attrs):
    y, inward = attrs[..., 0], attrs[..., 1]
    return mix(ramp(y, [0.4, 2.2], [(226, 180, 164), (200, 126, 108)]), (58, 20, 24), step(0.22, 0.62, inward))


PAINTERS = {"mantle": paint_mantle, "head": paint_head, "lid": paint_lid, "eye": paint_eye, "fin": paint_fin, "funnel": paint_funnel, "mouth": paint_mouth,
            "tentacle": paint_tentacle, "rim": paint_rim, **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in ARMS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = HOLE
    colour[y - 1:y + 6, x - 1:x + 6], alpha[y - 1:y + 6, x - 1:x + 6] = (44, 16, 20), True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 1)
        if island == "fin":  # its outline is cut out of the sheet
            wide = np.zeros_like(mask)
            wide[mask] = fin_alpha(attrs[mask])
        fresh = (mask & wide) | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(PAINTERS):
        mask = paintkit.coverage([face for face in model.faces() if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = [face for face in model.faces() if face.island != "hole"]
    for name in PAINTERS:
        uvs = np.concatenate([face.uvs for face in faces if face.island == name])
        assert uvs.min() >= 0 and (uvs.max(axis=0) <= (WIDTH, HEIGHT)).all(), f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"
    at = np.linspace(*SPAN_ENDS, 300)
    assert (SHEET(at)[0] >= SPAN(at)[0]).all(), f"the fin is wider than its sheet at {at[SHEET(at)[0] < SPAN(at)[0]]}"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.

def move_fins(clip, lift, narrow=1.0):
    """`lift(phase, s, side)` is how far the fin is raised at the place s along it, 0 in front and 1 behind, in degrees. Each piece is also
    tilted along the hinge, so that it meets the next one half way out. `narrow` draws the fin in."""
    place_of = lambda z: (z - FRONT) / (BACK - FRONT)
    for side, word in SIDES:
        for piece in range(len(PIECES)):
            pivot, hinge, length = fin_frame(piece)
            a, c = (place_of(PIECES[piece][i]) for i in (0, -1))
            hinge = hinge * (side, 1, 1)
            width = (SPAN(pivot[2])[0] - pivot[0]) * narrow

            def turn(phase, a=a, c=c, hinge=hinge, width=width, length=length, side=side):
                start, between, end = (lift(phase, s, side) for s in (a, (a + c) / 2, c))
                tilt = 0.55 * width * (end - start) / length
                return angles(about(np.cross(hinge, UP), tilt) @ about(side * hinge, between))
            clip.rotate(f"fin_{word}_{piece + 1}", turn)
            clip.hold(f"fin_{word}_{piece + 1}", "scale", (narrow, 1, 1))


def move_arms(clip, pose):
    """`pose(phase, arm, side)` gives how far an arm is spread away from the bundle, raised and turned to its own side, in degrees,
    and the same for its tip."""
    for side, word in SIDES:
        for arm in ARMS:
            middle = np.radians(arm_middle(arm))
            away = np.cross((0, 0, -1), (side * np.sin(middle), np.cos(middle), 0))

            def turn(phase, part, arm=arm, side=side, away=away):
                spread, raised, aside = pose(phase, arm, side)[part]
                return angles(about(UP, -side * aside) @ about((1, 0, 0), raised) @ about(away, spread))
            clip.rotate(f"arm_{word}_{arm}", lambda phase, turn=turn: turn(phase, 0))
            clip.rotate(f"arm_{word}_{arm}_tip", lambda phase, turn=turn: turn(phase, 1))


def animations():
    sine = animkit.sine
    calm = lambda s: np.interp(s, (0.0, 0.3, 0.6, 1.0), (0.75, 1.0, 1.0, 0.25))  # the waves die away towards the hind end, where both fins meet
    late = lambda arm, side: 85 * arm + (0 if side == 1 else 130)  # no two arms are in step
    clips = {}

    def common(clip, root=(0, 0, 0)):
        clip.hold("root", "rotation", root)
        for _, word in SIDES:
            clip.hold(f"tentacle_{word}", "rotation", (0, 0, 0))
            clip.hold(f"tentacle_{word}", "scale", (0.4, 0.4, 0.4))  # even with the arms spread they are not seen

    idle = animkit.Clip(4.8, 24)
    common(idle)
    pulse(idle, lambda p: (1 + 0.018 * sine(p, 2), 1 + 0.018 * sine(p, 2), 1))
    idle.track("body", "position", lambda p: (0, 0.09 * sine(p, 1), 0))
    idle.rotate("body", lambda p: (1.2 * sine(p, 1, 70), 0, 0))
    idle.rotate("head", lambda p: (-1.4 * sine(p, 1, 60), 0, 0))
    idle.rotate("funnel", lambda p: (4 * sine(p, 2, 40), 0, 0))
    move_fins(idle, lambda p, s, side: 2 + 8 * calm(s) * sine(p, 2, 130 * s + 8 * side))
    move_arms(idle, lambda p, arm, side: ((0.8 + 0.6 * sine(p, 1, late(arm, side)), 0, 0), (1.2 + 2.2 * sine(p, 1, late(arm, side) + 50), 1.6 * sine(p, 1, late(arm, side)), 0)))
    clips["idle"] = idle

    # Cruising: long waves run along the fins, and with each of them goes a soft jet.
    swim = animkit.Clip(2.4, 24)
    common(swim)
    pulse(swim, lambda p: (1 + 0.022 * sine(p, 1), 1 + 0.022 * sine(p, 1), 1))
    swim.track("body", "position", lambda p: (0, 0.05 * sine(p, 1), 0))
    swim.rotate("body", lambda p: (0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("head", lambda p: (-0.9 * sine(p, 1, 60), 0, 0))
    swim.rotate("funnel", lambda p: (5 * sine(p, 1, 40), 0, 0))
    move_fins(swim, lambda p, s, side: 1 + 14 * calm(s) * sine(p, 2, 130 * s))
    move_arms(swim, lambda p, arm, side: ((-0.3, 0, 0), (-0.4 + 1.0 * sine(p, 1, late(arm, side)), 1.0 * sine(p, 1, 60), 0)))
    clips["swim"] = swim

    # Hunting: the fins only steer, the arms point at the prey.
    dart = animkit.Clip(0.8, 12)
    common(dart)
    pulse(dart, lambda p: (0.97 + 0.015 * sine(p, 1), 0.97 + 0.015 * sine(p, 1), 1.01))
    dart.hold("body", "position", (0, 0, 0))
    dart.rotate("body", lambda p: (0.5 * sine(p, 1), 0, 0))
    dart.hold("head", "rotation", (0, 0, 0))
    dart.hold("funnel", "rotation", (0, 0, 0))
    move_fins(dart, lambda p, s, side: -42 + 5 * sine(p, 1, 180 * s), 0.85)
    move_arms(dart, lambda p, arm, side: ((-0.4, 0.4, 0), (-0.4 + 0.6 * sine(p, 1, late(arm, side)), 0.4, 0)))
    clips["dart"] = dart

    # Fleeing: hind end first. The mantle is pressed together at once and fills more slowly.
    jet = animkit.Clip(1.4, 28)
    common(jet, (0, 180, 0))
    beat = lambda p: np.interp(p * 2 % 1, (0, 0.30, 1), (0, 1, 0))
    squeeze = lambda p: beat(p) ** 2 * (3 - 2 * beat(p))
    pulse(jet, lambda p: (1.02 - 0.12 * squeeze(p), 1.02 - 0.12 * squeeze(p), 1 + 0.015 * squeeze(p)))
    jet.track("body", "position", lambda p: (0, 0, -0.18 * squeeze(p)))
    jet.hold("body", "rotation", (0, 0, 0))
    jet.hold("head", "rotation", (0, 0, 0))
    jet.rotate("funnel", lambda p: (4 * squeeze(p), 0, 0))
    move_fins(jet, lambda p, s, side: -58 + 6 * s - 5 * squeeze(p), 0.62)
    move_arms(jet, lambda p, arm, side: ((-0.4 - 0.3 * squeeze(p), 0, 0), (-0.3 + 1.0 * sine(p, 2, 60 + 12 * arm), 1.4 * sine(p, 1, 40 * arm), 0)))
    clips["jet"] = jet

    # Played on top of the others while it strikes. The arms open like a flower, the tentacles shoot out between them.
    gape = animkit.Clip(1.0, 4)
    move_arms(gape, lambda p, arm, side: ((23, 0, 0), (9, 0, 0)))
    for side, word in SIDES:
        gape.hold(f"tentacle_{word}", "scale", STRETCH)
        gape.hold(f"tentacle_{word}", "rotation", angles(about(UP, side * -0.8)))
    clips["gape"] = gape

    # Out of water nothing holds it up: it flattens, the fins and the arms sink to the ground, and only these still curl.
    settled = {1: (0, -4, 4), 2: (0, -5, 10), 3: (0, -1, 14), 4: (0, 1, 7)}
    drooped = {1: (0, -5, 3), 2: (0, -3, 8), 3: (0, 1, 12), 4: (0, 4, 8)}
    flop = animkit.Clip(3.2, 24)
    common(flop)
    pulse(flop, lambda p: (1.09 + 0.02 * sine(p, 2), 0.86 + 0.035 * sine(p, 2), 1))
    flop.track("body", "position", lambda p: (0, -0.21 + 0.05 * sine(p, 2), 0))
    flop.rotate("body", lambda p: (0, 1.5 * sine(p, 1), 0))
    flop.rotate("head", lambda p: (0, 3 * sine(p, 1, 60), 0))
    flop.rotate("funnel", lambda p: (-4 + 2 * sine(p, 2, 40), 0, 0))
    move_fins(flop, lambda p, s, side: -24 + 6 * s + 3 * sine(p, 1, 180 * s + 40 * side))
    move_arms(flop, lambda p, arm, side: ((settled[arm][0], settled[arm][1], settled[arm][2] + 4 * sine(p, 1, late(arm, side))),
                                         (0, drooped[arm][1] + 3 * sine(p, 1, late(arm, side)), drooped[arm][2] + 12 * sine(p, 1, late(arm, side) + 70))))
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    squid = build()
    print(f"{len(squid.faces())} faces, {squid.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", squid.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(squid) if args.layout else paint(squid)))
    check_layout(squid)
