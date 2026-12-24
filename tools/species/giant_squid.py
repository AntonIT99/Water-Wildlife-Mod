"""Giant squid (Architeuthis dux): model, texture and animations.

    python tools/species/giant_squid.py            writes the three asset files
    python tools/species/giant_squid.py --layout   writes a texture that shows the layout instead

An adult with a mantle of 170 cm at real size, 16 units to the block, so 27.2 units of mantle and 34 of head and arms ahead of it. It lies
along Z as european_squid.py does, with the middle of the whole animal at z = 0, and has the same bones and clips; only its long arms have
one joint more.

What makes it an Architeuthis and no large Loligo: small oval fins at the very end of a slender mantle that runs out into a short tail, eyes
that take up most of the head, and arms as long as the mantle. So each arm is a tube of its own with a flat inner side, on whose edges the
suckers stand out as beads. The two feeding tentacles lie in the hollow between the arms, a fraction as long as they are when they shoot out.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from european_squid import about, angles, oval, table, unit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "giant_squid"
WIDTH, HEIGHT = 512, 512
DENSITY = 11             # texels per unit: a texel is about 6 mm of squid
EYE_DENSITY = 14
TENTACLE_DENSITY = 9     # when it is shot out
CORNER = {"mantle": (3, 3), "arm_1": (3, 216), "arm_2": (3, 259), "arm_3": (3, 302), "arm_4": (3, 345), "oral": (3, 389), "beads": (3, 407),
          "tentacle": (3, 420), "fin": (3, 460), "head": (334, 3), "eye": (440, 3), "lid": (440, 56), "mouth": (440, 122), "funnel": (440, 182),
          "rim": (334, 190)}
HOLE = (480, 260)        # a dark patch for the opening of the funnel
AXIS = 2.95              # height of the middle of the animal
SIDES = ((1, "right"), (-1, "left"))


def add_tube(mesh, rings, along, middle, island, attrs, far=False, sides=(1,), flat=False):
    """A skin over rings of points, unrolled around the point `middle` of each ring. `along` says where on the texture a ring lies, in units;
    points before or behind their ring's middle lie there as well, unless it is `flat`. `attrs(ring, point, arc)`."""
    flats, arcs = [], []
    for ring, u in zip(rings, along):
        steps = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
        arc = np.concatenate([[0.0], np.cumsum(steps)])
        arcs.append(arc - np.interp(middle, np.arange(len(arc)), arc))
        ahead = np.zeros(len(ring)) if flat else ring[:, 2] - ring[int(middle), 2]
        flats.append(np.stack([(u + ahead) * DENSITY, arcs[-1] * DENSITY], axis=1))
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0)
        for k in range(len(rings[0]) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in sides:
                flip = (side, 1, 1)
                mesh.add([rings[a][b] * flip for a, b in corners], [flats[a][b] for a, b in corners], inside=inside * flip, island=island,
                         attrs=[attrs(a, b, arcs[a][b]) for a, b in corners], mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# Mantle. Half width, top, bottom and the height of its greatest width: a long cone that is round all along and ends in a thin tail.

MANTLE_ROWS = np.array([
    (4.2, 2.60, 5.50, 0.40, AXIS),
    (6.8, 2.92, 5.86, 0.08, AXIS),
    (11.0, 3.04, 5.97, 0.00, AXIS),
    (15.5, 2.94, 5.86, 0.08, AXIS),
    (19.2, 2.62, 5.52, 0.42, 2.96),
    (22.4, 2.12, 5.03, 0.94, 2.98),
    (25.2, 1.48, 4.42, 1.62, 3.01),
    (27.4, 0.84, 3.84, 2.26, 3.04),
    (29.0, 0.40, 3.45, 2.70, 3.07),
    (30.6, 0.0, 3.10, 3.10, 3.10),
])
MANTLE_AT = MANTLE_ROWS[:, 0]
MANTLE = table(MANTLE_ROWS)
MANTLE_TURNS = (0, 26, 52, 78, 103, 129, 154, 180)


def mantle_edge(x, below):
    """How far the front edge lies behind its ring, `x` being 0 in the middle and 1 at the side: a lobe over the neck, a cut for the funnel."""
    return np.where(below, 0.55 * (1 - x), -0.80 * (1 - x) ** 1.4)


def mantle_ring(z, turns=MANTLE_TURNS):
    ring = oval(z, *MANTLE(z), turns)
    if z == MANTLE_AT[0]:
        ring[:, 2] += mantle_edge(np.abs(ring[:, 0]) / ring[:, 0].max(), ring[:, 1] < AXIS)
    return ring


@functools.cache
def mantle_along():
    """Where the rings lie on the texture: spaced by the way over the skin, or the pointed end would be smeared."""
    rings = [oval(z, *MANTLE(z), MANTLE_TURNS) for z in MANTLE_AT]
    way = [np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rings, rings[1:])]
    return np.concatenate([[0.0], np.cumsum(way)])


def add_mantle(mesh, far=False):
    stations = MANTLE_AT if not far else MANTLE_AT[[0, 2, 4, 6, 9]]
    turns = MANTLE_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [mantle_ring(z, turns) for z in stations]
    middle = len(turns) - 1
    along = [np.interp(z, MANTLE_AT, mantle_along()) + ring[middle, 2] - z for z, ring in zip(stations, rings)]
    down = np.abs(np.concatenate([turns[:0:-1], turns])) / 180
    add_tube(mesh, rings, along, middle, "mantle", lambda i, k, arc: (rings[i][k][2], arc, down[k]), far)
    if not far:  # the edge turns in to the neck
        outer, inner = rings[0], oval(5.6, *HEAD(5.0), turns) * (0.97, 1, 1)
        for k in range(len(outer) - 1):
            uvs = [(k * 6, 0), (k * 6 + 6, 0), (k * 6 + 6, 14), (k * 6, 14)]
            mesh.add([outer[k], outer[k + 1], inner[k + 1], inner[k]], uvs, outward=(0, 0, -1), island="rim", attrs=[(outer[k][1], v / 14) for _, v in uvs])


# ---------------------------------------------------------------------------------------------
# Fins: small and oval, together like the head of an arrow. The sheet is a little larger than the fin, whose outline the texture cuts out.

SPAN_ROWS = [(19.70, 2.40), (19.85, 2.95), (20.2, 3.40), (20.8, 3.82), (21.6, 4.14), (22.5, 4.32), (23.4, 4.32), (24.3, 4.12), (25.3, 3.70), (26.4, 3.06),
             (27.5, 2.30), (28.6, 1.50), (29.5, 0.86), (30.2, 0.38), (30.62, 0.10)]   # from the middle of the back to the edge
SPAN = table(SPAN_ROWS)
SHEET = table([(19.6, 3.30), (20.9, 4.18), (22.2, 4.50), (23.6, 4.50), (24.9, 4.12), (26.2, 3.40), (27.5, 2.50), (29.0, 1.42), (30.65, 0.22)])
PIECES = ((19.6, 20.9, 22.2), (22.2, 23.6, 24.9), (24.9, 26.2, 27.5), (27.5, 29.0, 30.65))
OVERLAP = 0.18
FRONT, BACK = PIECES[0][0], PIECES[-1][-1]


def hinge_point(z):
    w, top, _, widest = MANTLE(z)
    return np.array([w * 0.94, widest + (top - widest) * 0.34, z])


def fin_point(z, share):
    """From just inside the mantle (0) to the edge of the sheet (1)."""
    root = hinge_point(z)
    inner = root[0] * 0.84
    x = inner + share * (max(SHEET(z)[0], inner + 0.05) - inner)
    q = max(x - root[0], 0)
    lift = 0.14 * q - 0.06 * q * q + 0.22 * min(q / 1.5, 1) * np.sin(2 * np.pi * (z - 20) / 8.5)
    return np.array([x, root[1] + lift - 0.25 * max(root[0] - x, 0), z])


def add_fin(mesh, piece, side, far=False):
    a, *between, c = PIECES[piece]
    columns = [max(a - OVERLAP, FRONT), *between, min(c + OVERLAP, BACK)]
    shares = (0.0, 0.55, 1.0) if not far else (0.0, 1.0)
    if far:
        columns = [columns[0], columns[-1]]
    for s, t in zip(columns, columns[1:]):
        for low, high in zip(shares, shares[1:]):
            points = [fin_point(s, low), fin_point(t, low), fin_point(t, high), fin_point(s, high)]
            mesh.add([p * (side, 1, 1) for p in points], [(p[2] * DENSITY, p[0] * DENSITY) for p in points], outward=(0, 1, 0), island="fin",
                     attrs=[(p[2], p[0]) for p in points], mirrored=far or side == -1)


def fin_frame(piece):
    """Pivot in the hinge, its direction and the direction of the fin, for the right side; and the length of the piece."""
    a, c = PIECES[piece][0], PIECES[piece][-1]
    start, end = hinge_point(a), hinge_point(min(c, 30.6))
    hinge = unit((end - start) * (1, 0, 1))
    return hinge_point((a + c) / 2), hinge, np.array([hinge[2], 0, -hinge[0]]), c - a


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel. Half width, top, bottom and the height of the greatest width.

HEAD_ROWS = np.array([
    (-3.4, 1.72, 4.66, 1.24, AXIS),
    (-1.8, 2.24, 5.18, 0.72, AXIS),
    (0.6, 2.36, 5.34, 0.62, AXIS),
    (2.8, 2.24, 5.24, 0.80, AXIS),
    (4.0, 2.10, 5.06, 1.00, AXIS),
    (5.0, 2.06, 5.00, 1.06, AXIS),
])
HEAD = table(HEAD_ROWS)
HEAD_TURNS = (0, 30, 60, 90, 120, 150, 180)
MOUTH_AT = -3.2
EYE_AT = (0.55, 3.02)                # along the head and upright
EYE_CORNERS = 12
EYE = 1.62                           # radius of what is seen of it
EYE_DOME = ((1.05, 2.64), (0.0, 2.84))  # radius and how far out: a cap of a ball that nearly fills its half of the head
LID = 2.02                           # radius of the edge of the lids on the skin
LID_FLAT = 2.45                      # and on the texture, for they slope


def head_side(z, y):
    """Half width of the head at a height."""
    w, top, bottom, widest = HEAD(z)
    share = (y - widest) / (top - widest if y > widest else widest - bottom)
    return w * np.sqrt(max(1 - share * share, 0))


def add_head(mesh, far=False):
    stations = HEAD_ROWS[:, 0] if not far else (-3.4, -1.8, 4.4)
    turns = HEAD_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [oval(z, *HEAD(z), turns) for z in stations]
    down = np.abs(np.concatenate([turns[:0:-1], turns])) / 180
    add_tube(mesh, rings, stations, len(turns) - 1, "head", lambda i, k, arc: (stations[i], arc, down[k]), far)
    if not far:
        ring = rings[0]
        centre = np.array([0, AXIS, MOUTH_AT - 0.75])
        for k in range(0, 12, 2):
            points = [centre, ring[k], ring[k + 1], ring[k + 2]]
            mesh.add(points, [(p[0] * DENSITY, -p[1] * DENSITY) for p in points], outward=(0, 0, -1), island="mouth", attrs=[(p[0], p[1] - AXIS) for p in points])


def add_eye(mesh, side, far=False):
    count = EYE_CORNERS if not far else 6
    turns = 2 * np.pi * (np.arange(count) + 0.5) / count
    flip = np.array([side, 1, 1])
    at = lambda radius, out, t: np.array([out, EYE_AT[1] + radius * np.sin(t), EYE_AT[0] - radius * np.cos(t)])
    spot = lambda radius, t, density: (-radius * np.cos(t) * density, -radius * np.sin(t) * density)
    # the edge of the eye follows the round of the head, or this would cover its front and back
    rim = [at(EYE, 0.5 * (head_side(EYE_AT[0] - EYE * np.cos(t), EYE_AT[1] + EYE * np.sin(t)) + 0.10) + 0.5 * 2.42, t) for t in turns]
    if far:
        for four in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add([np.array([2.50 - 0.30 * abs(np.sin(turns[k])) ** 3, *rim[k][1:]]) * flip for k in four], [spot(EYE, turns[k], EYE_DENSITY) for k in four], outward=(side, 0, 0), island="eye", mirrored=True)
        return
    lids = []
    for t in turns:
        z, y = EYE_AT[0] - LID * np.cos(t), EYE_AT[1] + LID * 0.96 * np.sin(t)
        lids.append(np.array([head_side(z, y) + 0.04 - 0.16 * abs(np.sin(t)), y, z]))  # in the skin above and below, on it at the sides
    (inner, out), (_, top) = EYE_DOME
    pupil = lambda radius, t: (radius * np.cos(t) / EYE, radius * np.sin(t) / EYE)
    for k in range(count):
        m = (k + 1) % count
        corners = [(lids[k], 1, k), (lids[m], 1, m), (rim[m] + (0.09, 0, 0), 0, m), (rim[k] + (0.09, 0, 0), 0, k)]
        mesh.add([p * flip for p, _, _ in corners], [spot(EYE + share * (LID_FLAT - EYE), turns[j], DENSITY) for _, share, j in corners],
                 inside=np.array([0.9, EYE_AT[1], EYE_AT[0]]) * flip, island="lid", attrs=[(share, turns[j] if j or k == 0 else 2 * np.pi + turns[0], p[2], p[1]) for p, share, j in corners],
                 mirrored=side == -1)
        corners = [(rim[k], EYE, k), (rim[m], EYE, m), (at(inner, out, turns[m]), inner, m), (at(inner, out, turns[k]), inner, k)]
        mesh.add([p * flip for p, _, _ in corners], [spot(radius, turns[j], EYE_DENSITY) for _, radius, j in corners], outward=(side, 0, 0), island="eye",
                 attrs=[pupil(radius, turns[j]) for _, radius, j in corners], mirrored=side == -1)
    for k in range(0, count, 2):
        corners = [(0.0, top, 0.0)] + [(inner, out, turns[(k + j) % count]) for j in range(3)]
        mesh.add([at(*c) * flip for c in corners], [spot(radius, t, EYE_DENSITY) for radius, _, t in corners], outward=(side, 0, 0), island="eye",
                 attrs=[pupil(radius, t) for radius, _, t in corners], mirrored=side == -1)


FUNNEL = ((5.2, 1.10, 1.15, 0.80), (2.6, 0.86, 1.00, 0.72), (0.5, 0.62, 0.62, 0.46))  # z, height, half width, half height


def add_funnel(mesh, far=False):
    turns = np.radians(np.linspace(-90, 270, 4 if far else 7))
    rings = [np.stack([a * np.cos(turns), y + b * np.sin(turns), np.full(len(turns), z)], axis=1) for z, y, a, b in (FUNNEL if not far else FUNNEL[::2])]
    add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(turns) - 1) / 2, "funnel", lambda i, k, arc: (rings[i][k][2], arc), far, flat=True)
    if not far:
        ring = rings[-1] * (0.98, 1, 1) + (0, 0, 0.12)
        for four in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add([ring[k] for k in four], [(4 * (n in (1, 2)), 4 * (n > 1)) for n in range(4)], outward=(0, 0, -1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Arms. Each runs from the crown to its tip; `t` is 0 at the crown and 1 at the tip.

CROWN = -2.7
ROOT = 0.055                         # they begin this much before the crown, inside the head
ARM = table([  # t, half its thickness, distance of its middle from that of the bundle
    (-0.06, 0.52, 1.40), (0.0, 0.72, 1.62), (0.13, 0.77, 1.74), (0.30, 0.69, 1.74), (0.46, 0.60, 1.64), (0.63, 0.48, 1.46), (0.81, 0.31, 1.22), (0.92, 0.17, 1.02), (1.0, 0.03, 0.90)])
JOINTS = (0.30, 0.63)
ARMS = {  # degrees from the back round to the belly, where it ends, and how it is bent of itself: sideways and outwards, with their phases
    1: (22, -27.9, 0.55, 0.50, 0.3, 0.9),
    2: (66, -29.7, 0.60, 0.35, 1.9, 2.6),
    3: (112, -29.0, 0.60, 0.45, 3.4, 0.2),
    4: (158, -30.6, 0.50, 0.40, 5.0, 4.0),
}
# across the arm and outwards, as shares of its half thickness: from one edge of the inner side round the outside to the other
SECTION = np.array([(-0.74, -0.84), (-1.0, 0.02), (-0.54, 0.86), (0.54, 0.86), (1.0, 0.02), (0.74, -0.84)])
SETBACK = 0.62                       # a piece reaches back into the one before it by this much, which closes the joint when it bends


def arm_z(arm, t):
    return CROWN + t * (ARMS[arm][1] - CROWN)


def arm_axes(arm):
    """Outwards from the bundle, and across the arm towards the belly, for the right side."""
    turn = np.radians(ARMS[arm][0])
    return np.array([np.sin(turn), np.cos(turn), 0]), np.array([np.cos(turn), -np.sin(turn), 0])


def arm_centre(arm, t):
    _, _, aside, outside, first, second = ARMS[arm]
    out, across = arm_axes(arm)
    bent = max(t, 0) ** 1.3
    middle = (0, AXIS, arm_z(arm, t)) + out * ARM(t)[1]
    return middle + across * aside * bent * (np.sin(5.2 * t + first) - np.sin(first)) + out * outside * bent * (np.sin(5.6 * t + second) - np.sin(second))


def arm_ring(arm, t, slim=1.0):
    out, across = arm_axes(arm)
    half = ARM(t)[0] * slim
    return np.array([arm_centre(arm, t) + half * (a * across + b * out) for a, b in SECTION])


def arm_pieces(arm, far):
    """The places of the rings of each of its three pieces, with how much slimmer they are."""
    first, second = JOINTS
    back = SETBACK / (CROWN - ARMS[arm][1])
    if far:
        return ((-ROOT, 1), (first, 1)), ((first - back, 0.95), (second, 1)), ((second - back, 0.95), (1.0, 1))
    return ((-ROOT, 1), (0.13, 1), (first, 1)), ((first - back, 0.90), (first, 1), (0.46, 1), (second, 1)), ((second - back, 0.90), (second, 1), (0.81, 1), (1.0, 1))


def add_arm(mesh, arm, piece, side, far=False):
    places = arm_pieces(arm, far)[piece]
    rings = [arm_ring(arm, t, slim) for t, slim in places]
    turn, along = ARMS[arm][0], [arm_z(1, t) for t, _ in places]  # all arms are as long on the texture
    pick = (0, 2, 3, 5) if far else range(6)

    def attrs(i, k, arc):
        k = list(pick)[k]
        half = ARM(places[i][0])[0]
        offset = np.degrees(np.arctan2(SECTION[k][0] * 0.42, 1 + 0.42 * SECTION[k][1]))
        return places[i][0], (2.5 - k) * -1 / 2.5, half, np.clip(turn + offset, 0, 180) / 180, arc
    add_tube(mesh, [ring[list(pick)] for ring in rings], along, (len(pick) - 1) / 2, f"arm_{arm}", attrs, far, sides=(side,), flat=True)
    flip = (side, 1, 1)
    for i in range(len(rings) - 1):
        # the inner side with its suckers, the same picture on all arms
        corners = [(i, 0, -1), (i + 1, 0, -1), (i + 1, 5, 1), (i, 5, 1)]
        inside = np.mean([rings[i].mean(axis=0), rings[i + 1].mean(axis=0)], axis=0) * flip
        half = lambda j: ARM(places[j][0])[0] * 0.74
        mirrored = far or side == -1 or arm > 1
        mesh.add([rings[j][k] * flip for j, k, _ in corners], [(along[j] * DENSITY, s * half(j) * DENSITY) for j, _, s in corners], inside=inside, island="oral",
                 attrs=[(places[j][0], s * half(j), half(j)) for j, _, s in corners], mirrored=mirrored)
        if far or places[i][1] < 1:
            continue
        # and the outer row once more on edge, so that the suckers stand out like beads
        for k, s in ((0, -1), (5, 1)):
            def bead(j, share):
                out, across = arm_axes(arm)
                reach = share * bead_reach(places[j][0])
                return rings[j][k] + across * s * reach * 0.80 - out * reach * 0.55
            corners = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
            mesh.add([bead(j, share) * flip for j, share in corners], [(along[j] * DENSITY, share * BEAD * DENSITY) for j, share in corners], inside=inside, island="beads",
                     attrs=[(places[j][0], share) for j, share in corners], mirrored=mirrored or s == -1)


BEAD = 0.36


def bead_reach(t):
    return BEAD * np.interp(t, [0.0, 0.12, 0.5, 1.0], [0.55, 1.0, 0.85, 0.12])


# Tentacles, as they are when shot out: distance from the root, half width, half height and how far aside they are bent. In the model they are shrunk.
TENTACLE = ((0.0, 0.40, 0.40, 0.0), (13.0, 0.31, 0.31, 0.10), (27.0, 0.27, 0.27, -0.05), (38.5, 0.30, 0.28, 0.20), (41.5, 0.60, 0.36, 0.55), (45.0, 0.46, 0.30, 1.0), (49.0, 0.05, 0.05, 1.1))
STRETCH = np.array([2.0, 2.0, 3.5])
TENTACLE_ROOT = np.array([0.36, AXIS - 0.25, CROWN + 0.2])


def add_tentacle(mesh, side, far=False):
    turns = np.radians((45, 135, 225, 315, 405)) if not far else np.radians((90, 210, 330, 450))
    parts = TENTACLE if not far else (TENTACLE[0], TENTACLE[4], TENTACLE[6])
    place = lambda d, a, b, aside, turn: (TENTACLE_ROOT + np.array([aside + a * 1.41 * np.cos(turn), 0.5 * aside + b * 1.41 * np.sin(turn), -d]) / STRETCH) * (side, 1, 1)
    for one, two in zip(parts, parts[1:]):
        inside = (place(one[0], 0, 0, one[3], 0) + place(two[0], 0, 0, two[3], 0)) / 2
        for k in range(len(turns) - 1):
            corners = [(one, k), (two, k), (two, k + 1), (one, k + 1)]
            mesh.add([place(*row, turns[j]) for row, j in corners], [(row[0] * TENTACLE_DENSITY, 8 * j) for row, j in corners], inside=inside, island="tentacle",
                     attrs=[(row[0], j) for row, j in corners], mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------

BODY = (0, AXIS, 2.0)
HEAD_PIVOT = (0, AXIS, 4.2)
FUNNEL_PIVOT = (0, 1.1, 4.6)
SEGMENTS = ("", "_mid", "_tip")


def arm_pivot(arm, piece):
    return arm_centre(arm, (0.0, *JOINTS)[piece])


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
            parent = "head"
            for piece, ending in enumerate(SEGMENTS):
                name = f"arm_{word}_{arm}{ending}"
                both(name, parent, arm_pivot(arm, piece) * (side, 1, 1), add_arm, arm, piece, side)
                parent = name
    for side, word in SIDES:
        both(f"tentacle_{word}", "head", TENTACLE_ROOT * (side, 1, 1), add_tentacle, side)
    place(model)
    return model


def place(model):
    """Moves every part to its corner of the texture; until now each has texture coordinates of its own."""
    low = {}
    for face in model.faces():
        low[face.island] = np.minimum(low.get(face.island, np.inf), np.min(face.uvs, axis=0))
    for face in model.faces() + [face for mesh in model.far.values() for face in mesh.faces]:
        shift = np.subtract(CORNER.get(face.island, HOLE), low[face.island])
        face.uvs = [tuple(np.array(uv) + shift) for uv in face.uvs]


# ---------------------------------------------------------------------------------------------
# Painting. Places on the skin are given along the body (z), around it (arc) and by the share of the way from the back to the belly (down).
# The white of stranded animals is the muscle under a skin that comes off at a touch; alive they are dark red all over.

COPPER = np.array((196, 118, 80.0))
SCAR = np.array((206, 142, 124.0))


def grain(x, y, seed):
    """Fine grain of single texels, -1..1, a little drawn together."""
    x, y = np.floor(x * DENSITY), np.floor(y * DENSITY)
    return 0.6 * cell_random(x, y, seed) + 0.4 * cell_random(np.floor(x / 2), np.floor(y / 2), seed + 1) - 0.5


def skin(z, arc, down, seed):
    """Deep brick red, darkest on the back and hardly paler below, with a coppery sheen that lies in long soft patches on the flanks."""
    closed = step(0.80, 0.95, down)  # the skin is cut open along the belly; there both sides show the same
    soft = lambda a, b, k: noise(z * a, arc * b, seed + k) * (1 - closed) + noise(z * a, np.abs(arc) * b + 40, seed + k) * closed
    down = np.clip(down + 0.10 * (soft(0.30, 0.55, 1) - 0.5), 0, 1)
    colour = ramp(down, [0.0, 0.18, 0.42, 0.68, 1.0], [(92, 27, 30), (114, 35, 34), (136, 48, 41), (147, 60, 49), (154, 74, 61)])
    colour = mix(colour, (88, 22, 28), 0.38 * step(0.45, 0.90, soft(0.40, 0.7, 2)) * (1 - 0.6 * closed))
    colour = mix(colour, COPPER, 0.42 * step(0.46, 0.82, soft(0.26, 0.95, 3)) * step(0.06, 0.22, down) * step(0.85, 0.55, down))
    colour = mix(colour, (216, 160, 118), 0.15 * step(0.50, 0.90, soft(0.8, 2.2, 4)) * step(0.08, 0.2, down) * step(0.60, 0.42, down))
    return colour * (1 + 0.13 * grain(z, arc, seed + 5))[..., None]


def scars(colour, z, arc, lines, rings):
    """Healed scratches, and round marks that the suckers of others of its kind have left."""
    for start, end, strength in lines:
        near, t = paintkit.segment_distance(z, arc, start, end)
        colour = mix(colour, SCAR, strength * step(0.085, 0.030, near) * step(0.0, 0.2, t) * step(1.0, 0.8, t))
    for a, b, radius, strength in rings:  # hardly one of them is whole
        near, turn = np.hypot(z - a, arc - b), np.arctan2(arc - b, z - a)
        colour = mix(colour, SCAR, strength * step(0.09, 0.03, np.abs(near - radius)) * np.clip(0.62 + 0.55 * np.sin(turn + 9 * a), 0, 1))
    return colour


MANTLE_LINES = (((7.0, 2.6), (10.6, 3.9), 0.62), ((7.6, 2.4), (10.4, 3.3), 0.45), ((13.5, -1.6), (17.2, -2.7), 0.60), ((16.0, 5.4), (18.4, 4.4), 0.5), ((9.5, -6.2), (12.3, -5.6), 0.5),
                ((20.5, 1.0), (22.6, 0.5), 0.45), ((5.6, -4.0), (6.9, -5.1), 0.5))
MANTLE_RINGS = ((12.4, 4.6, 0.30, 0.55), (13.2, 4.2, 0.28, 0.5), (13.9, 3.7, 0.25, 0.4), (8.6, -3.4, 0.32, 0.55), (9.4, -3.0, 0.28, 0.45), (18.6, -4.4, 0.28, 0.4))


def paint_mantle(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 21)
    colour = mix(colour, (78, 20, 26), 0.35 * step(0.42, 0.10, np.abs(arc)) * step(4.5, 7.0, z))  # over the pen
    colour = scars(colour, z, arc, MANTLE_LINES, MANTLE_RINGS)
    colour = mix(colour, (84, 24, 28), 0.40 * step(0.060, 0.0, np.abs(down - 0.42)) * step(19.6, 20.6, z))  # shade at the root of the fins
    edge = MANTLE_AT[0] + mantle_edge(np.sin(np.pi * down), down > 0.5)
    colour = mix(colour, (84, 24, 30), 0.45 * step(0.75, 0.30, z - edge))
    return mix(colour, (196, 112, 92), 0.70 * step(0.22, 0.08, z - edge))


def paint_head(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 121)
    colour = scars(colour, z, arc, (((-1.6, 0.9), (0.9, 1.7), 0.5), ((2.0, -1.2), (2.9, -0.2), 0.45)), ())
    colour = mix(colour, (76, 22, 28), 0.45 * step(3.0, 4.2, z))                      # in the shade of the mantle
    # folds of the neck, a few along the head
    colour = mix(colour, (84, 24, 30), 0.35 * step(2.3, 2.9, z) * step(0.16, 0.05, np.abs((arc / 1.3) % 1 - 0.5)))
    # between the roots of the arms the skin is drawn in
    turn = down * 180
    crease = np.min([np.abs(turn - at) for at in (0, 44, 89, 135, 180)], axis=0)
    return mix(colour, (76, 20, 26), 0.45 * step(-1.2, -2.7, z) * step(13, 2, crease))


def paint_lid(attrs):
    """The skin drawn tight around the eye; its edge is free, for in this squid no skin covers the eye."""
    share, turn, z, y = (attrs[..., i] for i in range(4))
    colour = skin(z, y + 5, 0.42 - 0.20 * np.sin(turn), 131)
    colour = mix(colour, (88, 26, 30), 0.45 * step(0.75, 0.35, share))
    colour = mix(colour, (190, 116, 92), 0.50 * step(0.42, 0.30, share))
    return mix(colour, (36, 14, 20), 0.90 * step(0.20, 0.08, share))


def paint_eye(attrs):
    """Dark, a ring of dull silver and bronze around a pupil that is wide open for the dark of the deep."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-1.0, -0.4, 0.3, 1.0], [(156, 156, 152), (138, 136, 134), (112, 102, 96), (86, 66, 60)])
    colour = mix(colour, (178, 126, 80), 0.46 * step(0.84, 0.66, radius) + 0.20 * step(0.45, 0.8, noise(turn * 3 + 9, radius * 3, 5)))
    colour = colour * (1 + 0.07 * (cell_random(np.floor(turn * 7), np.floor(radius * 4), 3) - 0.5))[..., None]
    colour = mix(colour, (56, 48, 56), 0.75 * step(0.76, 0.95, radius))
    colour = mix(colour, (70, 56, 56), 0.75 * step(0.68, 0.62, radius))
    colour = mix(colour, (12, 10, 16), step(0.625, 0.585, radius))
    colour = mix(colour, (52, 66, 86), 0.55 * step(0.42, 0.10, np.hypot(a - 0.02, b + 0.12)))        # the large lens
    return mix(colour, (196, 210, 220), 0.80 * step(0.13, 0.08, np.hypot(a - 0.20, b - 0.24)))


def rows(t):
    """A running number of the sucker at the place t: they stand closer and closer towards the tip."""
    return 26 * (np.maximum(t, 0) + 0.75 * np.maximum(t, 0) ** 2)


def paint_arm(attrs, arm):
    t, share, half, down, arc = (attrs[..., i] for i in range(5))
    z = arm_z(arm, t)
    colour = skin(z, arc + 10 * arm, 0.10 + 0.72 * down, 200 + 10 * arm)
    edge = np.abs(share)
    colour = mix(colour, (92, 24, 28), 0.38 * step(0.45, 0.10, edge))                                 # darkest along the outside
    colour = mix(colour, COPPER, 0.24 * step(0.30, 0.48, edge) * step(0.72, 0.55, edge) * step(0.02, 0.10, t))
    ragged = 0.10 * (noise(z * 0.9, np.sign(share) * 5, 210 + arm) - 0.5)
    colour = mix(colour, (72, 20, 26), 0.60 * step(0.45, 0.95, edge) * step(0.16, 0.0, t))              # in the clefts of the crown
    colour = mix(colour, (212, 138, 118), 0.50 * step(0.80, 0.95, edge + ragged) * step(0.06, 0.20, t))  # paler where the skin meets the suckers
    colour = mix(colour, (176, 84, 66), 0.35 * step(0.6, 1.0, t))
    seed = np.random.default_rng(40 + arm)
    marks = [(arm_z(arm, seed.uniform(0.1, 0.7)), seed.uniform(-0.9, 0.9)) for _ in range(4)]
    return scars(colour, z, arc, [((a, b), (a - 1.6, b + 0.5), 0.36) for a, b in marks[:2]], [(a, b, 0.24, 0.40) for a, b in marks[2:2 + arm % 2]])


def paint_oral(attrs):
    """Pale, with two rows of large suckers that stand in turn. Each is a white ring around a darker cup."""
    t, v, half = (attrs[..., i] for i in range(3))
    colour = mix(np.broadcast_to(np.array((206, 148, 132.0)), (*t.shape, 3)), (222, 172, 154), 0.8 * noise(t * 40, v * 3, 7))
    colour = mix(colour, (164, 88, 78), 0.55 * step(0.72, 0.98, np.abs(v) / half))
    number = rows(t) + 0.5 * (v > 0)
    size = np.maximum(half * 0.46, 0.02)
    pace = 27.0 / np.maximum(26 * (1 + 1.5 * np.maximum(t, 0)), 1)                                    # units from one sucker to the next
    near = np.hypot((number % 1 - 0.5) * pace, np.abs(v) - half * 0.50) / size
    shown = step(-0.01, 0.03, t)
    colour = mix(colour, (150, 80, 72), 0.55 * step(1.22, 1.0, near) * shown)
    colour = mix(colour, (242, 228, 214), 0.95 * step(1.0, 0.82, near) * shown)
    return mix(colour, (176, 116, 100), 0.80 * step(0.46, 0.28, near) * shown * step(0.75, 0.55, t))


def bead_shape(attrs):
    t, share = attrs[..., 0], attrs[..., 1]
    pace = 27.0 / np.maximum(26 * (1 + 1.5 * np.maximum(t, 0)), 1)
    return (rows(t) % 1 - 0.5) * pace / np.maximum(pace * 0.36, 0.13), share


def paint_beads(attrs):
    along, share = bead_shape(attrs)
    return ramp(share + 0.12 * np.abs(along), [0.0, 0.35, 0.7, 1.0], [(168, 92, 80), (206, 150, 134), (232, 206, 190), (216, 180, 164)])


def beads_alpha(attrs):
    along, share = bead_shape(attrs)
    return (np.hypot(along, np.maximum(share - 0.40, 0) / 0.62) < 1.0) | (share < 0.34)


def paint_fin(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    root = np.interp(z, MANTLE_AT, MANTLE_ROWS[:, 1]) * 0.94
    share = np.clip((x - root) / np.maximum(SPAN(z)[0] - root, 0.2), 0, 1)
    colour = ramp(share, [0.0, 0.25, 0.65, 1.0], [(106, 32, 33), (126, 43, 39), (144, 58, 47), (160, 76, 60)])
    colour = mix(colour, COPPER, 0.40 * step(0.45, 0.8, noise(z * 0.8, x * 0.9, 71)) * step(0.1, 0.4, share))
    # fine lines from the root to the edge, along the muscles
    colour = mix(colour, (104, 30, 32), 0.13 * step(0.35, 0.1, np.abs(((z + 0.35 * (x - root)) * 1.9) % 1 - 0.5)) * step(0.05, 0.3, share))
    colour = colour * (1 + 0.12 * grain(z, x, 73))[..., None]
    colour = scars(colour, z, x, (((21.6, 3.9), (23.0, 3.2), 0.5),), ())
    return mix(colour, (194, 116, 90), 0.55 * step(0.24, 0.10, edge_distance(z, x)))


def edge_distance(z, x):
    """How far a point lies inside the outline of the fin."""
    near = np.full(z.shape, np.inf)
    for start, end in zip(SPAN_ROWS, SPAN_ROWS[1:]):
        near = np.minimum(near, paintkit.segment_distance(z, x, start, end)[0])
    return near


def fin_alpha(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    return (x <= SPAN(z)[0]) & (z > 19.7) & (z < 30.62)


def paint_funnel(attrs):
    z, arc = attrs[..., 0], attrs[..., 1]
    colour = skin(z, arc, np.full(z.shape, 0.9), 75)
    return mix(colour, (206, 132, 112), 0.60 * step(0.95, 0.65, z))


def paint_mouth(attrs):
    """The dark beak in its ring of lips, and the skin that spans from there to the arms."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.36, 0.44, 0.62, 0.95, 1.4, 1.8], [(26, 16, 18), (70, 34, 32), (232, 196, 182), (206, 140, 124), (140, 58, 50), (80, 24, 28)])
    folds = np.abs((np.arctan2(b, a) / (2 * np.pi) * 14) % 1 - 0.5)
    return mix(colour, (120, 48, 46), 0.35 * step(0.25, 0.05, folds) * step(0.55, 0.8, radius))


def paint_tentacle(attrs):
    """The stalk has the thin red skin only on its outside; the club bears four rows of suckers on two of its sides, those towards the prey."""
    along, turn = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((196, 112, 96.0)), (*along.shape, 3)), (160, 66, 56), 0.75 * noise(along * 0.7, turn * 1.5, 3))
    pale = step(1.9, 2.2, turn)
    colour = mix(colour, (224, 176, 158), 0.75 * pale)
    club = step(38.0, 39.5, along)
    size = np.interp(along, [38, 41.5, 45, 49], [0.5, 1.0, 0.8, 0.3])
    number = along * 1.25 + 0.5 * (np.floor(turn * 2) % 2)
    sucker = np.hypot((number % 1 - 0.5) / 0.44, ((turn * 2) % 1 - 0.5) / 0.44) / np.maximum(size, 0.45)
    colour = mix(colour, (150, 74, 66), 0.5 * club * pale * step(1.25, 1.0, sucker))
    return mix(mix(colour, (246, 234, 222), 0.95 * club * pale * step(1.0, 0.8, sucker)), (188, 124, 108), 0.7 * club * pale * step(0.42, 0.2, sucker))


def paint_rim(attrs):
    y, inward = attrs[..., 0], attrs[..., 1]
    return mix(np.broadcast_to(np.array((150, 74, 64.0)), (*y.shape, 3)), (48, 16, 22), step(0.05, 0.55, inward))


PAINTERS = {"mantle": paint_mantle, "head": paint_head, "lid": paint_lid, "eye": paint_eye, "fin": paint_fin, "funnel": paint_funnel, "mouth": paint_mouth,
            "tentacle": paint_tentacle, "rim": paint_rim, "oral": paint_oral, "beads": paint_beads,
            **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in ARMS}}
CUT_OUT = {"fin": fin_alpha, "beads": beads_alpha}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = HOLE
    colour[y - 1:y + 6, x - 1:x + 6], alpha[y - 1:y + 6, x - 1:x + 6] = (34, 12, 18), True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 1)
        if island in CUT_OUT:
            wide = np.zeros_like(mask)
            wide[mask] = CUT_OUT[island](attrs[mask])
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
        assert uvs.min() >= 0 and uvs.max() <= WIDTH, f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"
    at = np.linspace(19.7, 30.62, 300)
    assert (SHEET(at)[0] >= SPAN(at)[0]).all(), f"the fin is wider than its sheet at {at[SHEET(at)[0] < SPAN(at)[0]]}"
    x, y = HOLE
    assert not any(((np.array(face.uvs) > (x - 2, y - 2)) & (np.array(face.uvs) < (x + 7, y + 7))).all(axis=1).any() for face in faces), "the dark patch is covered"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.

UP = np.array([0.0, 1.0, 0.0])


def move_fins(clip, lift, narrow=1.0):
    """`lift(phase, s, side)` is how far the fin is raised at the place s along it, 0 in front and 1 behind, in degrees. Each piece is also
    tilted along the hinge, so that its outer edge meets the next one's. `narrow` draws the fin in."""
    place_of = lambda z: (z - FRONT) / (BACK - FRONT)
    for side, word in SIDES:
        for piece in range(len(PIECES)):
            _, hinge, out, length = fin_frame(piece)
            a, c = (place_of(PIECES[piece][i]) for i in (0, -1))
            hinge, out = hinge * (side, 1, 1), out * (side, 1, 1)
            middle = (PIECES[piece][0] + PIECES[piece][-1]) / 2
            width = (SPAN(middle)[0] - hinge_point(middle)[0]) * narrow

            def turn(phase, a=a, c=c, hinge=hinge, out=out, width=width, length=length, side=side):
                start, between, end = (lift(phase, s, side) for s in (a, (a + c) / 2, c))
                tilt = 0.70 * width * (end - start) / length
                return angles(about(np.cross(hinge, UP), tilt) @ about(np.cross(out, UP), between))
            clip.rotate(f"fin_{word}_{piece + 1}", turn)
            clip.hold(f"fin_{word}_{piece + 1}", "scale", (narrow, 1, 1))


def move_arms(clip, pose):
    """`pose(phase, arm, side, piece)` gives how far a piece of an arm is bent away from the bundle and sideways, towards the belly, in degrees."""
    for side, word in SIDES:
        for arm in ARMS:
            out, across = (axis * (side, 1, 1) for axis in arm_axes(arm))
            away, aside = np.cross((0, 0, -1), out), np.cross((0, 0, -1), across)
            for piece, ending in enumerate(SEGMENTS):
                def turn(phase, piece=piece, arm=arm, side=side, away=away, aside=aside):
                    spread, sway = pose(phase, arm, side, piece)
                    return angles(about(aside, sway) @ about(away, spread))
                clip.rotate(f"arm_{word}_{arm}{ending}", turn)


def lay_arms(clip, turned, wave, sunk, ground):
    """Lays the arms on the ground. `turned[side][arm]` is where each piece points, in degrees from straight ahead to its own side, `wave(phase, arm,
    side)` how far they stray from that. Every piece then falls as steeply as it must for its end to touch the ground, which lies at
    `ground` below the animal while the head has sunk by `sunk`."""
    for side, word in SIDES:
        for arm in ARMS:
            def turns(phase, arm=arm, side=side):
                before, place, result = np.eye(3), arm_pivot(arm, 0) * (side, 1, 1) - (0, sunk, 0), []
                for piece in range(3):
                    start, end_t = arm_pivot(arm, piece), (*JOINTS, 1.0)[piece]
                    way = (arm_centre(arm, end_t) - start) * (side, 1, 1)
                    height = ground + ARM(end_t)[0] * 0.80 + LAYER[arm]
                    aside = turned[side][arm][piece] + (0, 0.5, 1)[piece] * wave(phase, arm, side)
                    fall = np.degrees(np.arcsin(np.clip((height - place[1]) / np.linalg.norm(way), -0.9, 0.9)))
                    rest = np.degrees(np.arcsin(way[1] / np.linalg.norm(way)))
                    now = about(UP, -side * aside) @ about((1, 0, 0), fall - rest)
                    result.append(angles(before.T @ now))
                    place, before = place + now @ way, now
                return result
            for piece, ending in enumerate(SEGMENTS):
                clip.rotate(f"arm_{word}_{arm}{ending}", lambda phase, turns=turns, piece=piece: turns(phase)[piece])


LYING = {  # which way each piece lies, in degrees from straight ahead to its own side; left and right fall differently
    1: {1: (4, 14, 34), 2: (13, 30, 14), 3: (22, 44, 62), 4: (5, 2, -8)},
    -1: {1: (6, 20, 8), 2: (16, 26, 48), 3: (20, 40, 24), 4: (4, 9, 20)},
}
LAYER = {1: 0.25, 2: 0.25, 3: 0.0, 4: 0.05}  # the upper arms come to lie on the lower ones


def pulse(clip, size):
    """`size(phase)` scales the mantle across; the head hangs on it and is scaled back."""
    clip.track("body", "scale", size)
    clip.track("head", "scale", lambda phase: [1 / v for v in size(phase)])


def animations():
    sine = animkit.sine
    late = lambda arm, side: 97 * arm + (0 if side == 1 else 140)  # no two arms are in step
    clips = {}

    def common(clip, root=(0, 0, 0), tentacles=0):
        clip.hold("root", "rotation", root)
        for _, word in SIDES:
            clip.hold(f"tentacle_{word}", "rotation", angles(about((1, 0, 0), tentacles)))
            clip.hold(f"tentacle_{word}", "scale", (1, 1, 1))

    # It hangs in the water at a slant, head down, and the arms move like weeds in a slow swell.
    idle = animkit.Clip(5.0, 30)
    common(idle)
    pulse(idle, lambda p: (1 + 0.016 * sine(p, 2), 1 + 0.016 * sine(p, 2), 1))
    idle.track("body", "position", lambda p: (0, 0.35 * sine(p, 1), 0))
    idle.rotate("body", lambda p: (10 + 1.0 * sine(p, 1, 70), 0, 0))
    idle.rotate("head", lambda p: (2 - 1.2 * sine(p, 1, 100), 0, 0))
    idle.rotate("funnel", lambda p: (3 * sine(p, 2, 40), 0, 0))
    move_fins(idle, lambda p, s, side: 2 + 15 * sine(p, 2, 170 * s + 8 * side))
    spread, swell, sway = (3.5, 4.0, -3.0), (2.0, 6.0, 10.0), (1.5, 4.5, 8.5)
    move_arms(idle, lambda p, arm, side, i: (spread[i] + swell[i] * sine(p, 1, late(arm, side) + 65 * i), sway[i] * sine(p, 1, late(arm, side) + 65 * i + 80)))
    clips["idle"] = idle

    swim = animkit.Clip(3.0, 30)
    common(swim)
    pulse(swim, lambda p: (1 + 0.022 * sine(p, 1), 1 + 0.022 * sine(p, 1), 1))
    swim.track("body", "position", lambda p: (0, 0.18 * sine(p, 1), 0))
    swim.rotate("body", lambda p: (0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("head", lambda p: (-0.8 * sine(p, 1, 100), 0, 0))
    swim.rotate("funnel", lambda p: (4 * sine(p, 1, 40), 0, 0))
    move_fins(swim, lambda p, s, side: 1 + 21 * sine(p, 2, 170 * s))
    move_arms(swim, lambda p, arm, side, i: ((0.2, 0.3, -0.5)[i] + (0.5, 1.5, 3.0)[i] * sine(p, 1, late(arm, side) + 60 * i), (0.3, 1.0, 2.5)[i] * sine(p, 1, late(arm, side) + 60 * i + 80)))
    clips["swim"] = swim

    # Hunting: the fins only steer, the arms close to a spear that points at the prey.
    dart = animkit.Clip(1.2, 12)
    common(dart)
    pulse(dart, lambda p: (0.97 + 0.02 * sine(p, 1), 0.97 + 0.02 * sine(p, 1), 1.01))
    dart.hold("body", "position", (0, 0, 0))
    dart.rotate("body", lambda p: (0.5 * sine(p, 1), 0, 0))
    dart.hold("head", "rotation", (0, 0, 0))
    dart.hold("funnel", "rotation", (0, 0, 0))
    move_fins(dart, lambda p, s, side: -44 + 5 * sine(p, 1, 170 * s), 0.85)
    move_arms(dart, lambda p, arm, side, i: ((-0.4, -0.6, -1.2)[i] + (0, 0.4, 1.2)[i] * sine(p, 1, late(arm, side)), (0, 0.3, 0.9)[i] * sine(p, 1, late(arm, side) + 80)))
    clips["dart"] = dart

    # Fleeing: hind end first. The mantle is pressed together at once and fills slowly; the arms trail and are drawn in with every stroke.
    jet = animkit.Clip(3.2, 40)
    common(jet, (0, 180, 0))
    beat = lambda p: np.interp(p * 2 % 1, (0, 0.30, 1), (0, 1, 0))
    squeeze = lambda p: beat(p) ** 2 * (3 - 2 * beat(p))
    pulse(jet, lambda p: (1.03 - 0.13 * squeeze(p), 1.03 - 0.13 * squeeze(p), 1 + 0.02 * squeeze(p)))
    jet.track("body", "position", lambda p: (0, 0, -0.7 * squeeze(p)))
    jet.hold("body", "rotation", (0, 0, 0))
    jet.hold("head", "rotation", (0, 0, 0))
    jet.rotate("funnel", lambda p: (4 * squeeze(p), 0, 0))
    move_fins(jet, lambda p, s, side: -56 + 8 * s + 5 * squeeze(p), 0.75)
    move_arms(jet, lambda p, arm, side, i: ((0.6, 0.5, 0.0)[i] - (1.0, 0.9, 1.0)[i] * squeeze(p - 0.05 * i) + (0, 0.8, 2.2)[i] * sine(p, 2, 14 * arm + 80 * i),
                                            (0, 0.8, 2.0)[i] * sine(p, 1, late(arm, side) + 60 * i)))
    clips["jet"] = jet

    # Played on top of the others while it strikes. The arms open like a flower, the tentacles shoot out between them.
    gape = animkit.Clip(1.0, 4)
    move_arms(gape, lambda p, arm, side, i: ((22, 8, -7)[i], 0))
    for side, word in SIDES:
        gape.hold(f"tentacle_{word}", "scale", STRETCH)
        gape.hold(f"tentacle_{word}", "rotation", (0, 0, 0))
    clips["gape"] = gape

    # Out of water nothing holds it up: it flattens, fins and arms sink to the ground, and only the ends of these still curl.
    flop = animkit.Clip(4.0, 32)
    common(flop, tentacles=-6.5)
    flat, sunk = 0.80, 0.58
    pulse(flop, lambda p: (1.13 + 0.02 * sine(p, 2), flat + 0.025 * sine(p, 2), 1))
    flop.track("body", "position", lambda p: (0, -sunk + 0.075 * sine(p, 2), 0))
    flop.rotate("body", lambda p: (0, 0.6 * sine(p, 1), 0))
    flop.rotate("head", lambda p: (0, 1.2 * sine(p, 1, 60), 0))
    flop.rotate("funnel", lambda p: (-3 + 3 * sine(p, 2, 40), 0, 0))
    move_fins(flop, lambda p, s, side: -34 + 14 * s + 4 * sine(p, 1, 170 * s + 40 * side))
    lay_arms(flop, LYING, lambda p, arm, side: 9 * sine(p, 1, late(arm, side)), sunk, 0.25)
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    squid = build()
    print(f"{len(squid.faces())} faces, {squid.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", squid.json(bounds=(7, 3, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(squid) if args.layout else paint(squid)))
    check_layout(squid)
