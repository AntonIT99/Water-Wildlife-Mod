"""Colossal squid (Mesonychoteuthis hamiltoni): model, texture and animations.

    python tools/species/colossal_squid.py            writes the three asset files
    python tools/species/colossal_squid.py --layout   writes a texture that shows the layout instead

A mantle of 2 m at real size, 16 units to the block, so 32 units of mantle and 20.5 of head and arms ahead of it. It lies along Z as
european_squid.py does, with the middle of the whole animal at z = 0, and has the same bones and clips.

Shares follow the female of 495 kg in Te Papa (mantle 2.5 m, 4.2 m in all, arms 0.85 to 1.15 m, tentacles 2.1 m) and the drawing of the
species from above and from the side: a barrel that hangs down like a belly and narrows below the fins, which are half as long as the mantle and wider
than it. Other than in european_squid.py the arms do not form a closed bundle: each is a tube of its own with a flat inner side, on
which the hooks are painted. The fins are muscle and have an upper and a lower skin. The light organ below each eye glows.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from european_squid import SIDES, UP, about, angles, oval, table, unit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "colossal_squid"
WIDTH, HEIGHT = 512, 512
DENSITY = 9              # texels per unit: a texel is about 7 mm of squid
EYE_DENSITY = 14
CORNER = {"mantle": (3, 3), "fin_top": (322, 3), "fin_low": (322, 86), "head": (322, 170), "eye": (390, 170), "lid": (448, 170), "funnel": (390, 228),
          "mouth": (448, 232), "crescent": (390, 312), "rim": (390, 324), "arm_1": (3, 366), "arm_2": (145, 366), "arm_3": (290, 366), "arm_4": (3, 416),
          "oral": (145, 416), "tentacle": (3, 466)}
HOLE = (490, 330)        # a dark patch for the opening of the funnel

LENGTH = 32.0
FRONT = -5.75            # where the mantle begins


def at(d):
    """Z of a place on the mantle, given as share of its length from the front edge."""
    return FRONT + LENGTH * d


def add_tube(mesh, rings, along, middle, island, attrs, far=False, side=1):
    """A skin over rings of points, unrolled around the point `middle` of each ring. `along` says where on the texture a ring lies, in units,
    for all of its points or for each. `attrs(ring, point, arc)`."""
    flats, arcs = [], []
    for ring, u in zip(rings, along):
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
        arcs.append(arc - np.interp(middle, np.arange(len(arc)), arc))
        flats.append(np.stack([np.broadcast_to(u, len(ring)) * DENSITY, arcs[-1] * DENSITY], axis=1))
    flip = (side, 1, 1)
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0)
        for k in range(len(rings[0]) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([rings[a][b] * flip for a, b in corners], [flats[a][b] for a, b in corners], inside=inside * flip, island=island,
                     attrs=[attrs(a, b, arcs[a][b]) for a, b in corners], mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# Mantle: half width, top, bottom and the height of its greatest width.

MANTLE_ROWS = np.array([(at(d), *rest) for d, *rest in (
    (0.00, 5.15, 10.45, 2.35, 6.5),
    (0.07, 6.30, 10.85, 1.25, 6.2),
    (0.17, 7.00, 11.05, 0.35, 5.9),
    (0.28, 6.90, 11.00, 0.00, 5.8),
    (0.38, 5.95, 10.70, 0.45, 5.8),
    (0.48, 4.55, 10.20, 1.55, 6.0),
    (0.58, 3.45, 9.65, 2.90, 6.2),
    (0.69, 2.55, 9.00, 4.10, 6.4),
    (0.81, 1.75, 8.25, 5.05, 6.6),
    (0.92, 0.95, 7.50, 5.85, 6.7),
    (1.00, 0.00, 6.75, 6.75, 6.75),
)])
MANTLE_AT = MANTLE_ROWS[:, 0]
MANTLE = table(MANTLE_ROWS)
MANTLE_TURNS = (0, 20, 42, 65, 90, 115, 138, 160, 180)


def mantle_lead(x, upper):
    """How far the front edge is drawn out over the neck and cut out below for the funnel; `x` is 0 in the middle and 1 at the side."""
    return np.where(upper, -0.55 * (1 - x) ** 1.5, 0.85 * (1 - x))


def mantle_ring(z, turns=MANTLE_TURNS):
    ring = oval(z, *MANTLE(z), turns)
    if z == MANTLE_AT[0]:
        ring[:, 2] += mantle_lead(np.abs(ring[:, 0]) / ring[:, 0].max(), ring[:, 1] > MANTLE(z)[3])
    return ring


@functools.cache
def mantle_along():
    """Where the rings lie on the texture: spaced by the way over the skin."""
    rings = [oval(z, *MANTLE(z), MANTLE_TURNS) for z in MANTLE_AT]
    way = [np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rings, rings[1:])]
    return np.concatenate([[0.0], np.cumsum(way)])


def around(turns):
    """Share of the way from the back to the belly, for each point of a ring."""
    return np.abs(np.concatenate([turns[:0:-1], turns])) / 180


def add_mantle(mesh, far=False):
    stations = MANTLE_AT if not far else MANTLE_AT[[0, 2, 4, 6, 8, 10]]
    turns = MANTLE_TURNS if not far else (0, 42, 90, 138, 180)
    rings = [mantle_ring(z, turns) for z in stations]
    along = [np.interp(z, MANTLE_AT, mantle_along()) + ring[:, 2] - z for z, ring in zip(stations, rings)]
    down = around(turns)
    add_tube(mesh, rings, along, len(turns) - 1, "mantle", lambda i, k, arc: (rings[i][k][2], arc, down[k]), far)
    # the edge turns in to the neck; without it one could look into the empty mantle
    outer, inner = rings[0], oval(-4.7, *HEAD(-4.7), turns) * (0.96, 1, 1)
    for k in range(len(outer) - 1):
        u = k * 4 if not far else k * 8
        wide = 4 if not far else 8
        uvs = [(u, 0), (u + wide, 0), (u + wide, 14), (u, 14)]
        mesh.add([outer[k], outer[k + 1], inner[k + 1], inner[k]], uvs, outward=(0, 0, -1), island="rim", attrs=[(outer[k][1], v / 14) for _, v in uvs], mirrored=far)


# ---------------------------------------------------------------------------------------------
# Fins: together a broad heart that ends in a point. The sheets are a little larger than the fin, whose outline the texture cuts out.

OUTLINE = np.array([(at(d), x) for d, x in (
    (0.440, 0.0), (0.437, 2.9), (0.424, 3.7), (0.408, 4.7), (0.400, 5.8), (0.408, 6.75), (0.435, 7.35), (0.475, 7.85), (0.525, 8.15), (0.580, 8.25), (0.635, 8.05), (0.690, 7.55),
    (0.745, 6.75), (0.800, 5.65), (0.850, 4.45), (0.900, 3.05), (0.945, 1.75), (0.985, 0.70), (1.004, 0.10), (1.004, 0.0))])   # z and the way from the middle
SHEET = table([(at(d), x) for d, x in ((0.392, 6.9), (0.45, 7.95), (0.515, 8.45), (0.58, 8.55), (0.65, 8.35), (0.72, 7.55), (0.79, 6.25), (0.86, 4.70), (0.93, 2.70), (1.006, 0.35))])
PIECES = tuple(tuple(at(d) for d in piece) for piece in ((0.392, 0.45, 0.515), (0.515, 0.58, 0.65), (0.65, 0.72), (0.72, 0.79), (0.79, 0.86), (0.86, 0.93, 1.006)))
OVERLAP = 0.35
FIN_FRONT, FIN_BACK = PIECES[0][0], PIECES[-1][-1]


def hinge_point(z):
    w, top, _, widest = MANTLE(z)
    return np.array([w * 0.62, widest + (top - widest) * 0.76, z])


def fin_point(z, share, skin=0):
    """From inside the mantle (0) to the edge of the sheet (1); on its upper (1) or lower skin (-1) or between them (0)."""
    root = hinge_point(z)
    inner = root[0] * 0.80
    x = inner + share * (max(SHEET(z)[0], inner + 0.05) - inner)
    q = max(x - root[0], 0)
    lift = 0.16 * q - 0.040 * q * q + 0.42 * min(q / 4, 1) * np.sin(2 * np.pi * (z - 8.0) / 13)
    thick = np.interp(share, (0, 0.45, 0.8, 1), (1.0, 0.72, 0.34, 0.10)) * np.interp(z, (at(0.40), at(0.46), at(0.7), at(1.0)), (0.35, 1.0, 1.0, 0.15))
    y = root[1] + lift + skin * thick / 2
    if share == 0:  # under the skin of the mantle, or one could look in between them
        w, top, _, widest = MANTLE(z)
        y = min(y, widest + (top - widest) * np.sqrt(max(1 - (x / max(w, x + 1e-6)) ** 2, 0)) - 0.22 * thick)
    return np.array([x, y, z])


def add_fin(mesh, piece, side, far=False):
    a, *between, c = PIECES[piece]
    columns = [max(a - OVERLAP, FIN_FRONT), *between, min(c + OVERLAP, FIN_BACK)]
    shares = (0.0, 0.42, 0.74, 1.0) if not far else (0.0, 1.0)
    if far:
        columns = [columns[0], columns[-1]]
    for skin, island in ((1, "fin_top"), (-1, "fin_low")) if not far else ((0, "fin_top"),):
        for s, t in zip(columns, columns[1:]):
            for low, high in zip(shares, shares[1:]):
                points = [fin_point(z, share, skin) for z, share in ((s, low), (t, low), (t, high), (s, high))]
                mesh.add([p * (side, 1, 1) for p in points], [(p[2] * DENSITY, p[0] * DENSITY) for p in points], outward=(0, skin or 1, 0), island=island,
                         attrs=[(p[2], p[0]) for p in points], mirrored=far or side == -1)


def fin_frame(piece):
    """Pivot in the hinge, its direction and the direction of the fin, for the right side; and the length of the piece."""
    a, c = PIECES[piece][0], PIECES[piece][-1]
    start, end = hinge_point(a), hinge_point(min(c, at(1)))
    hinge = unit((end - start) * (1, 0, 1))
    return hinge_point((a + c) / 2), hinge, np.array([hinge[2], 0, -hinge[0]]), c - a


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel.

HEAD_AT = (-4.7, -6.6, -8.4, -10.0, -11.3)
HEAD = table([
    (-11.3, 2.75, 9.25, 3.75, 6.5),
    (-10.0, 2.95, 9.55, 3.55, 6.55),
    (-8.4, 3.15, 9.85, 3.40, 6.6),
    (-6.6, 3.25, 10.00, 3.55, 6.7),
    (-4.7, 3.60, 10.35, 3.90, 6.8),
])
HEAD_TURNS = (0, 30, 60, 90, 120, 150, 180)
EYE, EYE_AXIS = np.array([2.45, 6.65, -8.15]), unit((1, 0.03, -0.30))
EYE_SIDES = 10
DOME = ((0.15, 2.45), (0.86, 1.90), (1.28, 1.22))    # out along the axis, radius: foot of the lid, edge of the eye, on the eye
BULGE = 1.46                                         # how far out the middle of the eye lies
CRESCENT = (205, 238, 270, 302, 335)                 # its places around the eye, in degrees; 270 is below


def add_head(mesh, far=False):
    stations = HEAD_AT if not far else (-4.7, -8.4, -11.3)
    turns = HEAD_TURNS if not far else (0, 60, 120, 180)
    rings = [oval(z, *HEAD(z), turns, 0.9) for z in stations]
    down = around(turns)
    add_tube(mesh, rings, stations, len(turns) - 1, "head", lambda i, k, arc: (stations[i], arc, down[k]), far)
    ring = rings[-1]
    centre = np.array([0, 6.5, HEAD_AT[-1] + 0.5])
    for k in range(0, len(ring) - 1, 2):
        points = [centre, ring[k], ring[k + 1], ring[k + 2]]
        mesh.add(points, [(p[0] * DENSITY, -p[1] * DENSITY) for p in points], outward=(0, 0, -1), island="mouth", attrs=[(p[0], p[1] - 6.5) for p in points], mirrored=far)


def eye_frame():
    ahead = unit(np.array([0, 0, -1.0]) + EYE_AXIS * EYE_AXIS[2])
    up = np.cross(ahead, EYE_AXIS)
    return ahead, up * np.sign(up[1])


def eye_point(degrees, out, radius):
    ahead, up = eye_frame()
    return EYE + out * EYE_AXIS + radius * (np.cos(np.radians(degrees)) * ahead + np.sin(np.radians(degrees)) * up)


def add_eye(mesh, side, far=False):
    count = EYE_SIDES if not far else 6
    turns = (np.arange(count) + 0.5) * 360 / count
    flip = np.array([side, 1, 1])
    reach = (3.05, 1.90)  # on the texture the slope of the lid lies flat around the eye
    spot = lambda r, t: (r * np.cos(np.radians(t)), r * np.sin(np.radians(t)))
    for t, s in zip(turns, np.roll(turns, -1)):
        corners = [(0, t), (0, s), (1, s), (1, t)]
        points = [eye_point(b, *DOME[a]) for a, b in corners]
        mesh.add([p * flip for p in points], [tuple(-DENSITY * np.array(spot(reach[a], b))) for a, b in corners], inside=(EYE - 1.5 * EYE_AXIS) * flip, island="lid",
                 attrs=[(*spot(reach[a], b), p[2], p[1]) for (a, b), p in zip(corners, points)], mirrored=far or side == -1)
    rim = DOME[1][1]
    rings = DOME[1:] if not far else DOME[1:2]

    def add(corners):  # places on the eye, as degrees, height and radius
        spots = [spot(radius / rim, t) for t, _, radius in corners]
        mesh.add([eye_point(*c) * flip for c in corners], [(-a * rim * EYE_DENSITY, -b * rim * EYE_DENSITY) for a, b in spots], outward=EYE_AXIS * flip, island="eye",
                 attrs=spots, mirrored=far or side == -1)
    if not far:
        for t, s in zip(turns, np.roll(turns, -1)):
            add([(t, *rings[0]), (s, *rings[0]), (s, *rings[1]), (t, *rings[1])])
    for k in range(0, count, 2):
        add([(0, BULGE if not far else 1.2, 0)] + [(turns[(k + j) % count], *rings[-1]) for j in range(3)])


def add_crescent(mesh, side, far=False):
    """The light organ below the eye, a hair above the lid. Its faces are wound inwards and up, where the light comes from: one that looks
    down is drawn at less than half its brightness even if it glows."""
    places = CRESCENT if not far else CRESCENT[::2]
    flip = np.array([side, 1, 1])

    def edge(t, radius):
        foot, rim = DOME[0], DOME[1]
        share = (radius - rim[1]) / (foot[1] - rim[1])
        return eye_point(t, rim[0] + share * (foot[0] - rim[0]) + 0.09, radius + 0.06)
    for index, (t, s) in enumerate(zip(places, places[1:])):
        wide = [0.27 * np.sin(np.pi * np.clip((v - 192) / 156, 0, 1)) for v in (t, s)]
        points = [edge(t, 1.93), edge(s, 1.93), edge(s, 1.93 + wide[1]), edge(t, 1.93 + wide[0])]
        count = 4 * (4 // (len(places) - 1))
        uvs = [(index * count, 0), ((index + 1) * count, 0), ((index + 1) * count, 3), (index * count, 3)]
        mesh.add([p * flip for p in points], uvs, outward=(-EYE_AXIS + (0, 1.2, 0)) * flip, island="crescent",
                 attrs=[(u / 16, v / 3) for u, v in uvs], mirrored=far or side == -1)


FUNNEL = ((-3.6, 3.25, 2.10, 1.20), (-6.2, 2.95, 1.70, 1.05), (-8.6, 2.75, 1.10, 0.80))  # z, height, half width, half height


def add_funnel(mesh, far=False):
    turns = np.radians(np.linspace(-90, 270, 5 if far else 9))
    rings = [np.stack([a * np.cos(turns), y + b * np.sin(turns), np.full(len(turns), z)], axis=1) for z, y, a, b in (FUNNEL if not far else FUNNEL[::2])]
    add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(turns) - 1) / 2, "funnel", lambda i, k, arc: (rings[i][k][2], arc), far)
    if not far:
        ring = rings[-1] + (0, 0, 0.25)
        for four in ((0, 1, 2, 3), (3, 4, 5, 6), (6, 7, 0, 3)):
            mesh.add([ring[k] for k in four], [(4 * (n in (1, 2)), 4 * (n > 1)) for n in range(4)], outward=(0, 0, -1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Arms. Each is a tube around a bent line, round outside and flat inside. They stand in a circle around the mouth.

ARM_ROOT = -10.6
MOUTH = np.array([0, 6.5, 0])
CURVE_AT = (0, 0.25, 0.5, 0.75, 1)
ARMS = {            # place around the mouth (0 is above), length, then at each CURVE_AT the way from the mouth and how far it is turned around it
    1: (22, 12.6, (1.6, 2.35, 3.0, 3.2, 2.5), (0, 0, -2, -5, -10)),
    2: (66, 14.0, (1.6, 2.50, 3.7, 5.1, 6.3), (0, 2, 6, 6, 0)),
    3: (111, 15.4, (1.6, 2.50, 3.6, 4.5, 4.2), (0, -2, -4, 2, 13)),
    4: (157, 13.8, (1.6, 2.35, 2.8, 3.5, 4.9), (0, 2, 6, 8, 3)),
}
THICKNESS = table([(0, 0.92), (0.10, 1.00), (0.35, 0.84), (0.55, 0.66), (0.72, 0.49), (0.87, 0.31), (0.95, 0.18), (1.0, 0.04)])
SECTION = np.array([(-0.74, -0.60), (-1.0, 0.10), (-0.55, 0.88), (0.55, 0.88), (1.0, 0.10), (0.74, -0.60)])  # around the mouth and away from it
SECTION_FAR = np.array([(-0.92, -0.45), (0, 1.0), (0.92, -0.45)])
BASE_AT, TIP_AT = (0.0, 0.18, 0.39), (0.345, 0.50, 0.65, 0.80, 0.92, 1.0)
JOINT = 0.365
ORAL_WIDTH = 2 * 0.74


def arm_middle(arm):
    return ARMS[arm][0]


def arm_frame(arm, share):
    """The point on the middle line, the direction away from the mouth and the one around it."""
    turn, length, apart, sweep = ARMS[arm]
    bend = lambda values: np.polyval(np.polyfit(CURVE_AT, values, 4), share)  # a smooth line through the five places
    t = np.radians(turn + bend(sweep))
    away = np.array([np.sin(t), np.cos(t), 0])
    radius = bend(apart)
    return MOUTH + radius * away + (0, 0, ARM_ROOT - share * length), away, np.array([np.cos(t), -np.sin(t), 0])


def arm_ring(arm, share, slim=1.0, far=False):
    centre, away, aside = arm_frame(arm, share)
    size = THICKNESS(share)[0] * slim
    return np.array([centre + size * (a * aside + r * away) for a, r in (SECTION if not far else SECTION_FAR)])


def add_arm(base, tip, arm, side, far=False):
    length = ARMS[arm][1]
    flip = np.array([side, 1, 1])
    lateral = (-1.0, -0.72, -0.3, 0.3, 0.72, 1.0) if not far else (-0.9, 0, 0.9)
    for mesh, shares in ((base, BASE_AT if not far else BASE_AT[::2]), (tip, TIP_AT if not far else (TIP_AT[0], TIP_AT[2], TIP_AT[5]))):
        rings = [arm_ring(arm, s, 0.97 if s == TIP_AT[0] else 1.0, far) for s in shares]
        add_tube(mesh, rings, [-s * length for s in shares], (len(lateral) - 1) / 2, f"arm_{arm}", lambda i, k, arc: (shares[i], arc, lateral[k], THICKNESS(shares[i])[0]), far, side)
        for i in range(len(rings) - 1):  # the inner side; all arms show the same picture
            corners = [(i, 0), (i + 1, 0), (i + 1, -1), (i, -1)]
            half = lambda a: ORAL_WIDTH / 2 * THICKNESS(shares[a])[0]
            spots = [(shares[a], half(a) * (1 if b else -1)) for a, b in corners]
            inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0)
            mesh.add([rings[a][b] * flip for a, b in corners], [(-s * 14 * DENSITY, v * DENSITY) for s, v in spots], inside=inside * flip, island="oral",
                     attrs=[(s, v, THICKNESS(s)[0]) for s, v in spots], mirrored=far or side == -1 or arm != 3)


# Tentacles, as they are when shot out: distance from the root, half width, half height. In the model they are drawn in.
TENTACLE = ((0.0, 0.42, 0.42), (12.0, 0.36, 0.36), (21.0, 0.34, 0.34), (22.6, 0.80, 0.55), (24.6, 0.72, 0.50), (27.0, 0.08, 0.08))
CLUB = 21.0
STRETCH = np.array([1.5, 1.5, 2.7])
TENTACLE_ROOT = np.array([0.62, 6.45, -10.6])


def add_tentacle(mesh, side, far=False):
    turns = np.radians((45, 135, 225, 315, 405)) if not far else np.radians((90, 210, 330, 450))
    parts = TENTACLE if not far else (TENTACLE[0], (22.6, 0.50, 0.45), TENTACLE[5])
    for (d, a, b), (e, c, f) in zip(parts, parts[1:]):
        for k in range(len(turns) - 1):
            corners = [(d, a, b, k), (e, c, f, k), (e, c, f, k + 1), (d, a, b, k + 1)]
            points = [(TENTACLE_ROOT + np.array([w * 1.41 * np.cos(turns[j]), h * 1.41 * np.sin(turns[j]), -along]) / STRETCH) * (side, 1, 1) for along, w, h, j in corners]
            mesh.add(points, [(along * DENSITY, 9 * j) for along, _, _, j in corners], inside=(TENTACLE_ROOT - (0, 0, (d + e) / 2 / STRETCH[2])) * (side, 1, 1),
                     island="tentacle", attrs=[(along, j) for along, _, _, j in corners], mirrored=far or side == -1)


BODY = (0, 6.0, 6.0)
HEAD_PIVOT = (0, 6.6, -5.6)
FUNNEL_PIVOT = (0, 3.2, -4.6)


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
    for side, word in SIDES:
        add_eye(head, side)
        add_eye(far["head"], side, True)
        both(f"eye_{word}_glow", "head", EYE * (side, 1, 1), add_crescent, side)
    for side, word in SIDES:
        for arm in ARMS:
            name = f"arm_{word}_{arm}"
            flip = (side, 1, 1)
            base = model.bone(name, "head", (arm_frame(arm, 0)[0] - (0, 0, 0.5)) * flip)
            tip = model.bone(f"{name}_tip", name, arm_frame(arm, JOINT)[0] * flip)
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
    for face in model.faces():
        low[face.island] = np.minimum(low.get(face.island, np.inf), np.min(face.uvs, axis=0))
    for face in model.faces() + [face for mesh in model.far.values() for face in mesh.faces]:
        shift = np.subtract(CORNER.get(face.island, HOLE), low[face.island])
        face.uvs = [tuple(np.array(uv) + shift) for uv in face.uvs]


# ---------------------------------------------------------------------------------------------
# Painting. Places on the skin are given along the body (z), around it (arc) and by the share of the way from the back to the belly (down).

ROSE = np.array((204, 124, 120.0))
MAROON = np.array((96, 24, 34.0))


def grain(x, y, seed):
    """Fine mottling, -1..1: the colour cells are far smaller than a texel, so that only their uneven density shows."""
    return noise(x * 4.4, y * 4.4, seed) + 0.8 * noise(x * 2.1 + 9, y * 2.1, seed + 1) - 0.9


def skin(z, arc, down, seed):
    """Deep pinkish red on the back, paler down the sides and rose below, in soft clouds as if the flesh shone through."""
    down = down + 0.10 * (noise(z * 0.30, arc * 0.42, seed + 1) - 0.5)
    colour = ramp(down, [0.0, 0.18, 0.38, 0.56, 0.75, 1.0], [(112, 34, 42), (130, 42, 48), (152, 58, 60), (172, 82, 80), (190, 110, 104), (202, 130, 122)])
    colour = mix(colour, ROSE, 0.30 * step(0.52, 0.86, noise(z * 0.36 + 4, arc * 0.50, seed + 2)))
    colour = mix(colour, MAROON, 0.34 * step(0.54, 0.86, noise(z * 0.42 + 11, arc * 0.62, seed + 3)) * step(0.95, 0.55, down))
    return colour * (1 + 0.095 * grain(z, arc, seed + 4))[..., None]


def paint_mantle(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    d = (z - FRONT) / LENGTH
    colour = skin(z, arc, down, 21)
    side = np.abs(arc)
    # the bulging flanks are stretched and paler; muscle shows in them as faint rings
    colour = mix(colour, (190, 92, 90), 0.34 * step(0.30, 0.0, np.abs(down - 0.40)) * step(0.24, 0.0, np.abs(d - 0.22)))
    colour = colour * (1 + 0.018 * np.sin(z * 2 * np.pi / 1.15 + 1.2 * noise(z * 0.5, arc * 0.5, 40)) * step(0.45, 0.30, d) * step(0.05, 0.2, d))[..., None]
    # the pen under the skin of the back: a dark line with a paler ridge on either side, broader between the fins
    colour = mix(colour, (172, 74, 74), 0.40 * step(0.50, 0.15, np.abs(side - 0.85)) * step(0.10, 0.45, d) * step(1.0, 0.8, d))
    colour = mix(colour, MAROON, (0.22 + 0.34 * noise(z * 0.45, 0 * z, 33)) * step(0.60, 0.10, side) * step(0.02, 0.15, d))
    # shade along the root of the fins, and where the belly draws in below them
    colour = mix(colour, (92, 26, 34), 0.42 * step(0.10, 0.0, np.abs(down - 0.22)) * step(0.41, 0.46, d) * step(1.0, 0.9, d))
    # the free edge: a dark band and then a pale lip
    x = np.sin(np.pi * down)
    edge = z - (MANTLE_AT[0] + mantle_lead(x, down < 0.5))
    colour = mix(colour, (104, 28, 38), 0.45 * step(1.7, 0.5, edge) * step(0.9, 0.5, down))
    return mix(colour, (214, 138, 132), 0.75 * step(0.34, 0.20, edge))


def paint_head(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 121)
    colour = mix(colour, MAROON, 0.38 * step(0.34, 0.10, down) * step(0.0, 1.0, noise(z * 0.6, arc * 0.6, 7) + 0.4))
    colour = mix(colour, (92, 26, 36), 0.50 * step(-6.4, -5.6, z) * np.interp(down, (0.1, 0.35), (0.35, 1)))                    # in the shade of the mantle
    return mix(colour, (110, 34, 42), 0.35 * step(-10.3, -11.2, z) * step(0.8, 0.5, down))


def paint_lid(attrs):
    a, b, z, y = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = skin(z, y + a * 0.4, 0.42 - 0.10 * b, 131)
    colour = mix(colour, (196, 104, 100), 0.45 * step(2.75, 2.45, radius) * step(2.05, 2.3, radius))
    return mix(colour, (70, 18, 30), 0.75 * step(2.22, 1.98, radius))


def paint_eye(attrs):
    """A huge black pupil with a wide lens in a narrow iris of dull silver, which reddens to its edge."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    turn = np.arctan2(b, a)
    colour = ramp(radius, [0.60, 0.74, 0.90, 1.0], [(184, 170, 148), (162, 138, 122), (126, 74, 70), (78, 30, 38)])
    colour = colour * (1 + 0.10 * (noise(turn * 5, radius * 3, 5) - 0.5))[..., None]
    colour = mix(colour, (112, 82, 80), 0.30 * step(0.2, 0.9, b))
    colour = mix(colour, (70, 52, 56), 0.8 * step(0.70, 0.65, radius))
    colour = mix(colour, (14, 11, 18), step(0.65, 0.60, radius))
    colour = mix(colour, (34, 40, 58), 0.8 * step(0.36, 0.30, radius))                 # the lens, faintly blue
    return mix(colour, (138, 158, 176), 0.75 * step(0.12, 0.07, np.hypot(a - 0.18, b - 0.20)))


def paint_crescent(attrs):
    along, across = attrs[..., 0], attrs[..., 1]
    colour = ramp(np.abs(along - 0.5) * 2, [0.0, 0.6, 1.0], [(98, 156, 146), (84, 130, 128), (76, 80, 86)])
    return mix(colour, (86, 104, 108), 0.5 * step(0.55, 0.9, across))


def hooks(colour, along, across, pitch, row, size, first, last):
    """Two rows of hooks, out of step, each a dark claw in a pale fleshy sheath."""
    for side in (-1, 1):
        place = along / pitch + 0.25 * side
        u, v = ((place % 1) - 0.5) * pitch, across - side * row
        there = (along > first) * (along < last)
        sheath = np.hypot(u / 1.15, v)
        colour = mix(colour, (112, 52, 50), 0.65 * step(size, size * 0.85, sheath) * there)
        colour = mix(colour, (222, 170, 150), 0.95 * step(size * 0.82, size * 0.62, sheath) * there)
        claw = np.hypot((u - 0.05) / 1.6, v + 0.06 * side)
        colour = mix(colour, (72, 30, 14), step(size * 0.44, size * 0.30, claw) * there)
        colour = mix(colour, (166, 88, 30), 0.75 * step(size * 0.24, size * 0.12, np.hypot(u - 0.24, v)) * there)
    return colour


def suckers(colour, along, across, pitch, row, size, first, last):
    for side in (-1, 1):
        u, v = (((along / pitch + 0.25 * side) % 1) - 0.5) * pitch, across - side * row
        there = (along > first) * (along <= last)
        ring = np.hypot(u, v)
        colour = mix(colour, (236, 196, 182), 0.85 * step(size, size * 0.75, ring) * there)
        colour = mix(colour, (138, 66, 62), 0.70 * step(size * 0.50, size * 0.30, ring) * there)
    return colour


def paint_oral(attrs):
    s, v, thick = (attrs[..., i] for i in range(3))
    along = s * 14
    half = ORAL_WIDTH / 2 * thick
    colour = np.broadcast_to(np.array((214, 150, 140.0)), (*s.shape, 3)) * (1 + 0.07 * grain(along, v, 301))[..., None]
    colour = mix(colour, (176, 96, 92), 0.55 * step(0.12, 0.0, np.abs(v)))
    row = 0.52 * half
    colour = suckers(colour, along, v, 0.80, row, 0.30, 0.6, 3.9)
    colour = hooks(colour, along, v, 1.10, row, 0.42, 3.9, 9.5)
    colour = suckers(colour, along, v, 0.62, row, 0.20, 9.5, 12.0)
    return mix(colour, (150, 62, 64), 0.75 * step(0.20, 0.06, half - np.abs(v)))


def paint_arm(attrs, arm):
    s, v, lateral, thick = (attrs[..., i] for i in range(4))
    down = 0.04 + 0.62 * (arm - 1) / 3 + 0.26 * np.abs(lateral) ** 1.5
    colour = skin(-s * 14, v + 3 * arm, down, 200 + 10 * arm)
    colour = mix(colour, MAROON, 0.40 * step(0.40, 0.10, np.abs(lateral)) * step(0.0, 0.2, s) * (1 - 0.25 * (arm - 1)))
    colour = mix(colour, (206, 124, 118), 0.42 * step(0.70, 0.98, np.abs(lateral)))
    return mix(colour, (190, 100, 98), 0.35 * step(0.6, 1.0, s))


def outline_distance(z, x):
    """How far a point lies from the outline of the fin."""
    near = np.full(z.shape, np.inf)
    for a, b in zip(OUTLINE[1:-1], OUTLINE[2:]):
        near = np.minimum(near, paintkit.segment_distance(z, x, a, b)[0])
    return near


def within_outline(z, x):
    inside = np.zeros(z.shape, bool)
    for (za, xa), (zb, xb) in zip(OUTLINE, np.roll(OUTLINE, -1, axis=0)):
        if xa != xb:
            inside ^= ((xa > x) != (xb > x)) & (z < za + (x - xa) * (zb - za) / (xb - xa))
    return inside


def fin_alpha(attrs):
    """Inside the outline, whose edge is a little uneven."""
    z, x = attrs[..., 0], attrs[..., 1]
    ragged = 0.20 * step(0.50, 0.80, noise(z * 1.1, x * 1.1, 91)) * step(5, 7, x)
    root = x < np.interp(z, MANTLE_ROWS[:, 0], MANTLE_ROWS[:, 1]) * 0.64
    return (within_outline(z, x) & (outline_distance(z, x) >= ragged)) | (root & (z > at(0.43)) & (z < at(1.0)))


def paint_fin(attrs, upper):
    z, x = attrs[..., 0], attrs[..., 1]
    root = np.interp(z, MANTLE_ROWS[:, 0], MANTLE_ROWS[:, 1]) * 0.62
    share = np.clip((x - root) / 5.0, 0, 1)
    edge = outline_distance(z, x)
    if upper:
        colour = ramp(share, [0.0, 0.25, 0.65, 1.0], [(120, 34, 42), (140, 44, 50), (156, 56, 60), (150, 50, 56)])
    else:
        colour = ramp(share, [0.0, 0.25, 0.65, 1.0], [(174, 84, 82), (190, 104, 100), (184, 92, 90), (160, 62, 66)])
    colour = mix(colour, ROSE, 0.28 * step(0.50, 0.85, noise(z * 0.40 + 3, x * 0.40, 71 + upper)))
    colour = mix(colour, MAROON, (0.36 if upper else 0.18) * step(0.52, 0.85, noise(z * 0.45 + 20, x * 0.38, 74 + upper)))
    # bundles of muscle run from the root to the edge, a little fanned out
    fan = z + 0.32 * (z - at(0.60)) * share
    bundle = np.sin(fan * 2 * np.pi / 1.35 + 2.2 * noise(z * 0.5, x * 0.25, 77))
    colour = colour * (1 + 0.055 * bundle * step(0.0, 0.25, share) * step(0.1, 0.9, edge))[..., None]
    colour = colour * (1 + 0.070 * grain(z, x, 79))[..., None]
    colour = mix(colour, (192, 96, 94), 0.50 * step(0.42, 0.15, edge) * step(at(1.0), at(0.95), z))
    return mix(colour, (92, 24, 34), 0.30 * step(0.10, 0.0, share)) if upper else colour


def paint_funnel(attrs):
    z, arc = attrs[..., 0], attrs[..., 1]
    colour = skin(z, arc, np.full(z.shape, 0.88), 75)
    colour = mix(colour, (112, 40, 46), 0.45 * step(-6.0, -4.8, z))
    return mix(colour, (222, 154, 146), 0.6 * step(-8.20, -8.40, z))


def paint_mouth(attrs):
    """Between the arms: pale folds of skin around the black beak."""
    x, y = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(x, y)
    colour = ramp(radius, [0.40, 0.60, 0.80, 1.3, 2.6], [(26, 14, 14), (62, 26, 22), (222, 164, 152), (188, 112, 106), (130, 52, 56)])
    return colour * (1 + 0.10 * np.sin(np.arctan2(y, x) * 9) * step(0.7, 1.0, radius))[..., None]


def paint_tentacle(attrs):
    along, turn = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array((196, 116, 110.0)), (*along.shape, 3)) * (1 + 0.10 * grain(along, turn, 3))[..., None]
    club = along > CLUB
    colour = mix(colour, (170, 80, 80), 0.45 * step(CLUB, CLUB + 1, along))
    # the inner side of the club looks to the other tentacle
    inner = np.abs(turn - 1.5) < 0.5
    pale = mix(colour, (216, 154, 142), 0.8)
    pale = hooks(pale, along, (turn - 1.5) * 0.98, 0.95, 0.24, 0.36, CLUB + 0.4, 26.0)
    return np.where((club & inner)[..., None], pale, colour)


def paint_rim(attrs):
    y, inward = attrs[..., 0], attrs[..., 1]
    return mix(ramp(y, [2.5, 10], [(190, 112, 106), (150, 64, 68)]), (54, 14, 24), step(0.02, 0.55, inward) * np.interp(y, (9.0, 10.4), (1.0, 0.45)))


PAINTERS = {"mantle": paint_mantle, "head": paint_head, "lid": paint_lid, "eye": paint_eye, "crescent": paint_crescent, "funnel": paint_funnel,
            "fin_top": functools.partial(paint_fin, upper=True), "fin_low": functools.partial(paint_fin, upper=False), "mouth": paint_mouth,
            "tentacle": paint_tentacle, "rim": paint_rim, "oral": paint_oral, **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in ARMS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = HOLE
    colour[y - 1:y + 6, x - 1:x + 6], alpha[y - 1:y + 6, x - 1:x + 6] = (44, 14, 22), True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 1)
        if island.startswith("fin"):  # its outline is cut out of the sheet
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
        assert uvs.min() >= 0 and uvs.max() <= WIDTH, f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"
    wide = OUTLINE[2:-1]
    assert (SHEET(wide[:, 0])[0] >= wide[:, 1]).all(), "the fin is wider than its sheet"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.


def move_fins(clip, lift, narrow=1.0):
    """`lift(phase, s, side)` is how far the fin is raised at the place s along it, 0 in front and 1 behind, in degrees. Each piece is also
    tilted along the hinge, so that its outer edge meets the next one's. `narrow` draws the fin in."""
    place_of = lambda z: (z - FIN_FRONT) / (FIN_BACK - FIN_FRONT)
    for side, word in SIDES:
        for piece in range(len(PIECES)):
            _, hinge, out, length = fin_frame(piece)
            a, c = (place_of(PIECES[piece][i]) for i in (0, -1))
            hinge, out = hinge * (side, 1, 1), out * (side, 1, 1)
            middle = (PIECES[piece][0] + PIECES[piece][-1]) / 2
            width = (SHEET(middle)[0] - hinge_point(middle)[0]) * narrow

            def turn(phase, a=a, c=c, hinge=hinge, out=out, width=width, length=length, side=side):
                start, between, end = (lift(phase, s, side) for s in (a, (a + c) / 2, c))
                tilt = 0.70 * width * (end - start) / length
                return angles(about(np.cross(hinge, UP), tilt) @ about(np.cross(out, UP), between))
            clip.rotate(f"fin_{word}_{piece + 1}", turn)
            clip.hold(f"fin_{word}_{piece + 1}", "scale", (narrow, 1, 1))


def move_arms(clip, pose):
    """`pose(phase, arm, side)` gives how far an arm is spread away from the mouth, raised and turned to its own side, in degrees,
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


def pulse(clip, size, head=(1, 1, 1)):
    """`size(phase)` scales the mantle across; the head hangs on it and is scaled back to its own size."""
    clip.track("body", "scale", size)
    clip.track("head", "scale", lambda phase: [own / v for own, v in zip(head, size(phase))])
    clip.hold("head", "position", (0, 0, 0))


def animations():
    sine = animkit.sine
    late = lambda arm, side: 85 * arm + (0 if side == 1 else 130)  # no two arms are in step
    clips = {}

    def common(clip, root=(0, 0, 0)):
        clip.hold("root", "rotation", root)
        for _, word in SIDES:
            clip.hold(f"tentacle_{word}", "rotation", (0, 0, 0))
            clip.hold(f"tentacle_{word}", "scale", (1, 1, 1))

    # Lying in wait: it hangs in the water, the big fins roll slowly and the arms hang open.
    idle = animkit.Clip(5.0, 30)
    common(idle)
    pulse(idle, lambda p: (1 + 0.016 * sine(p, 1), 1 + 0.016 * sine(p, 1), 1))
    idle.track("body", "position", lambda p: (0, 0.22 * sine(p, 1, 40), 0))
    idle.rotate("body", lambda p: (0.7 * sine(p, 1, 110), 0, 0))
    idle.rotate("head", lambda p: (-0.8 * sine(p, 1, 130), 0, 0))
    idle.rotate("funnel", lambda p: (3 * sine(p, 1, 60), 0, 0))
    move_fins(idle, lambda p, s, side: -1 + 9.5 * sine(p, 1, 160 * s + 8 * side))
    move_arms(idle, lambda p, arm, side: ((0.5 + 1.2 * sine(p, 1, late(arm, side)), 0, 0.8 * sine(p, 1, late(arm, side) + 90)),
                                         (1.0 + 3.2 * sine(p, 1, late(arm, side) + 60), 2.0 * sine(p, 1, late(arm, side) + 20), 0)))
    clips["idle"] = idle

    swim = animkit.Clip(3.0, 24)
    common(swim)
    pulse(swim, lambda p: (1 + 0.022 * sine(p, 1), 1 + 0.022 * sine(p, 1), 1))
    swim.track("body", "position", lambda p: (0, 0.20 * sine(p, 1, 20), 0))
    swim.rotate("body", lambda p: (0.9 * sine(p, 1, 80), 0, 0))
    swim.rotate("head", lambda p: (-0.9 * sine(p, 1, 100), 0, 0))
    swim.rotate("funnel", lambda p: (5 * sine(p, 1, 40), 0, 0))
    move_fins(swim, lambda p, s, side: -1 + 14.5 * sine(p, 1, 145 * s))
    move_arms(swim, lambda p, arm, side: ((-3.5 + 0.6 * sine(p, 1, late(arm, side)), 0, 0), (-5.0 + 1.8 * sine(p, 1, late(arm, side) + 40), 1.2 * sine(p, 1, 60), 0)))
    clips["swim"] = swim

    # Hunting: the fins only steer, the arms point at the prey.
    dart = animkit.Clip(1.2, 12)
    common(dart)
    pulse(dart, lambda p: (0.96 + 0.018 * sine(p, 1), 0.96 + 0.018 * sine(p, 1), 1.01))
    dart.hold("body", "position", (0, 0, 0))
    dart.rotate("body", lambda p: (0.5 * sine(p, 1), 0, 0))
    dart.hold("head", "rotation", (0, 0, 0))
    dart.hold("funnel", "rotation", (0, 0, 0))
    move_fins(dart, lambda p, s, side: -21 + 6 * sine(p, 1, 180 * s), 0.95)
    move_arms(dart, lambda p, arm, side: ((-6.0, 0, 0), (-8.0 + 0.9 * sine(p, 1, late(arm, side)), 0, 0)))
    clips["dart"] = dart

    # Fleeing: hind end first. The mantle is pressed together at once and fills more slowly.
    jet = animkit.Clip(2.4, 36)
    common(jet, (0, 180, 0))
    beat = lambda p: np.interp(p * 2 % 1, (0, 0.35, 1), (0, 1, 0))
    squeeze = lambda p: beat(p) ** 2 * (3 - 2 * beat(p))
    pulse(jet, lambda p: (1.02 - 0.13 * squeeze(p), 1.02 - 0.13 * squeeze(p), 1 + 0.018 * squeeze(p)))
    jet.track("body", "position", lambda p: (0, 0, -0.5 * squeeze(p)))
    jet.hold("body", "rotation", (0, 0, 0))
    jet.hold("head", "rotation", (0, 0, 0))
    jet.rotate("funnel", lambda p: (5 * squeeze(p), 0, 0))
    move_fins(jet, lambda p, s, side: -31 + 8 * s + 4 * squeeze(p), 0.84)
    move_arms(jet, lambda p, arm, side: ((-6.0 - 1.0 * squeeze(p), 0, 0), (-9.0 + 1.6 * sine(p, 2, 60 + 12 * arm), 1.2 * sine(p, 1, 40 * arm), 0)))
    clips["jet"] = jet

    # Played on top of the others while it strikes. The arms open like a flower, the tentacles shoot out between them.
    gape = animkit.Clip(1.0, 4)
    move_arms(gape, lambda p, arm, side: ((19, 0, 0), (8, 0, 0)))
    for side, word in SIDES:
        gape.hold(f"tentacle_{word}", "scale", STRETCH)
        gape.hold(f"tentacle_{word}", "rotation", angles(about(UP, side * -1.2)))
    clips["gape"] = gape

    # Out of water nothing holds it up: it flattens, the fins and the arms sink to the ground, and only these still curl.
    settled = {1: (0, -19, 6), 2: (0, -17, 9), 3: (0, -8, 14), 4: (0, -2, 6)}
    drooped = {1: (0, 0, 4), 2: (0, 4, 6), 3: (0, 9, 10), 4: (0, 8, 8)}
    flop = animkit.Clip(4.0, 24)
    common(flop)
    pulse(flop, lambda p: (1.16 + 0.018 * sine(p, 1), 0.70 + 0.03 * sine(p, 1), 1), (1.06, 0.80, 1))
    flop.hold("head", "position", (0, -0.55, 0))
    flop.track("body", "position", lambda p: (0, -1.80 + 0.18 * sine(p, 1), 0))
    flop.rotate("body", lambda p: (0, 0.8 * sine(p, 1, 50), 0))
    flop.rotate("head", lambda p: (4 + 0.8 * sine(p, 1), 1.6 * sine(p, 1, 60), 0))
    flop.rotate("funnel", lambda p: (4 * sine(p, 1, 40), 0, 0))
    move_fins(flop, lambda p, s, side: -25 + 8 * s + 3 * sine(p, 1, 200 * s + 40 * side))
    move_arms(flop, lambda p, arm, side: ((settled[arm][0], settled[arm][1], settled[arm][2] + 3 * sine(p, 1, late(arm, side))),
                                         (0, drooped[arm][1] + 1.5 * sine(p, 1, late(arm, side)), drooped[arm][2] + 9 * sine(p, 1, late(arm, side) + 70))))
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    squid = build()
    print(f"{len(squid.faces())} faces, {squid.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", squid.json(bounds=(5, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(squid) if args.layout else paint(squid)))
    check_layout(squid)
