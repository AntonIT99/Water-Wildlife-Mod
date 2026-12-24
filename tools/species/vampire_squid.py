"""Vampire squid (Vampyroteuthis infernalis): model, texture and animations.

    python tools/species/vampire_squid.py            writes the three asset files
    python tools/species/vampire_squid.py --layout   writes a texture that shows the layout instead

A grown one of 25 cm at real size, 16 units to the block, so 4.0 units from the end of the mantle to the tips of the arms. It rows along with
its fins and the end of the mantle goes ahead, so this one lies the other way round than the squids: mantle towards -Z, arms and web behind it.
The longer filament that trails behind does not count.

Everything is worked out around the axis of the body, y = 0, and lifted at the end until the lowest point touches the ground.

The web is one sheet over eight arms, but a mesh moves rigidly with its bone. So every arm carries the half of the web on either side of it, and
these halves reach further than the middle between two arms. They slope inwards there: what is too much crosses into the bell and lies there as a
pleat, and when the arms spread it comes out again. A black lining of its own lies just inside, with the suckers and the soft spines.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "vampire_squid"
WIDTH, HEIGHT = 256, 256
DENSITY = 56             # texels per unit: a texel is about 1 mm of the animal
EYE_DENSITY = 80
CORNER = {"mantle": (3, 3), "lining": (3, 114), "head": (3, 168), "fin": (48, 168), "funnel": (107, 168), "lid": (48, 209), "eye": (84, 209),
          "filament": (48, 246), "light": (118, 214), "beam": (118, 226), "cirri": (118, 238),
          "arm_1": (136, 3), "arm_2": (136, 53), "arm_3": (136, 103), "arm_4": (136, 153)}
DARK = (240, 240)        # a patch for all that lies in the shade: the opening of the mantle, the funnel, the bottom of the bell
SIDES = ((1, "right"), (-1, "left"))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def table(rows):
    """Linear between rows, the first column being the place: gives a function that returns the other columns."""
    rows = np.asarray(rows, float)
    return lambda at: np.array([np.interp(at, rows[:, 0], rows[:, i]) for i in range(1, rows.shape[1])])


def add_tube(mesh, rings, along, island, far=False):
    """A skin over half rings, from the middle of the back round the right side to the belly; the left side mirrors it. `along` says where on
    the texture a ring lies, in units. The painter gets the place along the body, the way from the middle of the back, and its share of the whole."""
    arcs = [np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring[:, :2], axis=0), axis=1))]) for ring in rings]
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0) * (0, 1, 1)
        for k in range(len(rings[0]) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            uvs = [(along[a] * DENSITY, arcs[a][b] * DENSITY) for a, b in corners]
            attrs = [(rings[a][b][2], arcs[a][b], b / (len(rings[0]) - 1) if arcs[a][-1] < 1e-6 else arcs[a][b] / arcs[a][-1]) for a, b in corners]
            for side in (1, -1):
                mesh.add([rings[a][b] * (side, 1, 1) for a, b in corners], uvs, inside=inside, island=island, attrs=attrs, mirrored=far or side == -1)


def oval(z, w, top, bottom, turns):
    """Half a ring from the middle of the back to that of the belly."""
    t = np.radians(turns)
    c = np.cos(t)
    ring = np.stack([w * np.sin(t), np.where(c > 0, top, bottom) * c, np.full(len(t), float(z))], axis=1)
    ring[[0, -1], 0] = 0.0
    return ring


def add_dark(mesh, points, outward):
    x, y = DARK
    mesh.add(points, [(x + 1, y + 1), (x + 5, y + 1), (x + 5, y + 5), (x + 1, y + 5)][:len(points)], outward=outward, island="dark", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Mantle: half width, height above and below the axis.

MANTLE_ROWS = np.array([
    (-2.00, 0.0, 0.0, 0.0),
    (-1.950, 0.245, 0.215, 0.230),
    (-1.80, 0.430, 0.380, 0.408),
    (-1.50, 0.560, 0.505, 0.540),
    (-1.12, 0.610, 0.560, 0.600),
    (-0.74, 0.575, 0.545, 0.575),
    (-0.40, 0.482, 0.468, 0.510),
])
MANTLE = table(MANTLE_ROWS)
TURNS = (0, 26, 52, 78, 106, 142, 180)   # the widest place lies in a face and not on an edge, or a hard line of light would run along the side

FAR_TURNS = (0, 45, 90, 135, 180)


@functools.cache
def mantle_way():
    """The way over the skin from the end of the mantle to each ring, or its round end would be smeared on the texture."""
    steps = [np.hypot(b[0] - a[0], b[1:].mean() - a[1:].mean()) for a, b in zip(MANTLE_ROWS, MANTLE_ROWS[1:])]
    return np.concatenate([[0.0], np.cumsum(steps)])


def mantle_ring(z, turns=TURNS):
    ring = oval(z, *MANTLE(z), turns)
    if z == MANTLE_ROWS[-1, 0]:
        # On the back it is grown together with the head, below its edge is cut out for the funnel.
        ring[:, 2] += 0.10 * np.cos(np.radians(turns))
    return ring


def add_mantle(mesh, far=False):
    turns = TURNS if not far else FAR_TURNS
    rows = [1, 2, 3, 4, 5, 6] if not far else [1, 3, 4, 6]
    rings = [mantle_ring(MANTLE_ROWS[i, 0], turns) for i in rows]
    way = mantle_way()
    add_tube(mesh, rings, [way[i] for i in rows], "mantle", far)
    # the round end
    ring, tip = rings[0], np.array([0, -0.005, MANTLE_ROWS[0, 0]])
    arcs = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring[:, :2], axis=0), axis=1))])
    for k in range(0, len(turns) - 1, 2):
        points = [tip] + [ring[k + j] for j in range(3)]
        uvs = [(0.75 * far * way[rows[0]] * DENSITY, arcs[k + 1] * DENSITY)] + [(way[rows[0]] * DENSITY, arcs[k + j] * DENSITY) for j in range(3)]
        attrs = [(-2.0, 0.0, 0.5)] + [(ring[k + j][2], arcs[k + j], arcs[k + j] / arcs[-1]) for j in range(3)]
        for side in (1, -1):
            mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="mantle", attrs=attrs, mirrored=far or side == -1)
    if not far:  # below, the edge turns in to the neck
        outer, inner = rings[-1], oval(-0.50, *(HEAD(-0.50) * 0.93), turns)
        for k in (3, 4, 5):
            for side in (1, -1):
                add_dark(mesh, [p * (side, 1, 1) for p in (outer[k], outer[k + 1], inner[k + 1], inner[k])], (0, 0, 1))


# The light organ behind the base of each fin lies on one face of the mantle.
LIGHT_FACE, LIGHT_SHARE, LIGHT_SIZE = (4, 1), (0.20, 0.55), 0.068


def light_frame():
    ring, sector = LIGHT_FACE
    a, b = (mantle_ring(MANTLE_ROWS[i, 0]) for i in (ring, ring + 1))
    along, across = LIGHT_SHARE
    centre = (a[sector] * (1 - across) + a[sector + 1] * across) * (1 - along) + (b[sector] * (1 - across) + b[sector + 1] * across) * along
    u = unit((b[sector] + b[sector + 1]) - (a[sector] + a[sector + 1]))
    v = a[sector + 1] - a[sector]
    v = unit(v - u * (v @ u))
    out = np.cross(u, v)
    return centre, u, v, out * np.sign(out[0])


def add_light(mesh, side, far=False):
    centre, u, v, out = light_frame()
    points = [centre + 0.012 * out + LIGHT_SIZE * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh.add([p * (side, 1, 1) for p in points], [((a + 1) * 4.5, (b + 1) * 4.5) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], outward=out * (side, 1, 1), island="light",
             attrs=[(-1, -1), (1, -1), (1, 1), (-1, 1)], mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# Fins: paddles on the sides of the mantle, swept back towards the head. The outline is cut out of the sheet by the texture.
# p runs from the root to the tip, q across, ahead being negative.

FIN_ROOT, FIN_TURN = -1.50, 62
FIN_OUT = unit((0.78, 0.50, 0.40))
FIN_ACROSS = unit(np.array([0, 0, 1.0]) - FIN_OUT * FIN_OUT[2])
FIN_LENGTH, FIN_JOINT = 0.86, 0.34
FIN_EDGE = table([(-0.2, -0.125, 0.115), (0.0, -0.130, 0.115), (0.10, -0.165, 0.130), (0.25, -0.215, 0.165), (0.42, -0.240, 0.195), (0.56, -0.225, 0.195), (0.68, -0.180, 0.165),
                  (0.78, -0.110, 0.110), (0.835, -0.050, 0.055), (0.86, 0.0, 0.005)])
FIN_SHEET = table([(-0.10, -0.15, 0.14), (0.30, -0.26, 0.205), (0.34, -0.26, 0.205), (0.62, -0.255, 0.215), (0.88, -0.085, 0.09)])


def fin_root():
    w, top, _ = MANTLE(FIN_ROOT)
    return np.array([w * np.sin(np.radians(FIN_TURN)), top * np.cos(np.radians(FIN_TURN)), FIN_ROOT])


def fin_point(p, q):
    """Bent like a shallow spoon, its tip hanging down a little."""
    up = np.cross(FIN_ACROSS, FIN_OUT)
    q_middle = 0.055 * (1 - min(abs(q) / 0.24, 1.0)) * min(max(p, 0) / 0.3, 1)
    return fin_root() + p * FIN_OUT + q * FIN_ACROSS + up * (q_middle + 0.10 * max(p, 0) - 0.24 * max(p, 0) ** 2)


def add_fin(mesh, side, outer, far=False):
    rows = ((-0.10, FIN_JOINT) if not outer else (FIN_JOINT - 0.03, 0.62, 0.88) if not far else (FIN_JOINT - 0.03, 0.88))
    for a, b in zip(rows, rows[1:]):
        columns = lambda p: (FIN_SHEET(p)[0], 0.0, FIN_SHEET(p)[1]) if not far else (FIN_SHEET(p)[0] * 1.25, FIN_SHEET(p)[1] * 1.25) if p > 0.8 else tuple(FIN_SHEET(p))
        for k in range(len(columns(a)) - 1):
            spots = [(a, columns(a)[k]), (b, columns(b)[k]), (b, columns(b)[k + 1]), (a, columns(a)[k + 1])]
            mesh.add([fin_point(*spot) * (side, 1, 1) for spot in spots], [(p * DENSITY, q * DENSITY) for p, q in spots], outward=(0, 1, 0), island="fin", attrs=spots,
                     mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel.

HEAD_AT = (-0.50, -0.26, -0.02, 0.12)
HEAD = table([
    (-0.50, 0.470, 0.455, 0.400),
    (-0.26, 0.480, 0.462, 0.425),
    (-0.02, 0.465, 0.445, 0.430),
    (0.12, 0.415, 0.410, 0.410),
])
EYE, EYE_AXIS = np.array([0.445, 0.045, -0.085]), unit((1, 0.10, -0.02))
FOOT, RIM = (-0.03, 0.330, 0.315), (0.095, 0.186, 0.182)  # out along the axis, radius along the head and upright
BULGE = 0.135                                           # how far out the middle of the eye lies


def add_head(mesh, far=False):
    turns = TURNS if not far else FAR_TURNS
    stations = HEAD_AT if not far else (-0.44, 0.12)
    rings = [oval(z, *HEAD(z), turns) for z in stations]
    if far:  # nothing hides under the mantle's edge there
        rings[0] = mantle_ring(MANTLE_ROWS[-1, 0], turns) * (0.985, 0.985, 1)
    add_tube(mesh, rings, stations, "head", far)
    # Between the arms the head ends in a dark cone, the bottom of the bell.
    ring = np.concatenate([rings[-1], rings[-1][-2:0:-1] * (-1, 1, 1)])
    ring = ring[::2]
    if far:
        for k in range(0, len(ring)):
            add_dark(mesh, [ring[k], ring[(k + 1) % len(ring)], np.array([0, 0, 0.36])], (0, 0, 1))
        return
    inner = ring * (0.50, 0.50, 1) + (0, 0, 0.25)
    for k in range(len(ring)):
        m = (k + 1) % len(ring)
        add_dark(mesh, [ring[k], ring[m], inner[m], inner[k]], (0, 0, 1))
    add_dark(mesh, inner[:4], (0, 0, 1))
    add_dark(mesh, [inner[3], inner[4], inner[5], inner[0]], (0, 0, 1))


def eye_axes():
    ahead = unit(np.array([0, 0, -1.0]) + EYE_AXIS * EYE_AXIS[2])
    up = np.cross(ahead, EYE_AXIS)
    return ahead, up * np.sign(up[1])


def add_eye(mesh, side, far=False):
    ahead, up = eye_axes()
    turns = np.radians(np.arange(8) * 45 + 22.5)
    flip = np.array([side, 1, 1])
    rings = [[EYE + out * EYE_AXIS + a * np.cos(t) * ahead + b * np.sin(t) * up for t in turns] for out, a, b in (FOOT, RIM)]
    reach = (FOOT[1], RIM[1])
    spot = lambda r, k: (reach[r] * np.cos(turns[k]), reach[r] * np.sin(turns[k]))
    if not far:
        for k in range(8):
            corners = [(0, k), (0, (k + 1) % 8), (1, (k + 1) % 8), (1, k)]
            mesh.add([rings[i][j] * flip for i, j in corners], [(-spot(i, j)[0] * DENSITY, -spot(i, j)[1] * DENSITY) for i, j in corners], inside=(EYE - 0.1 * EYE_AXIS) * flip,
                     island="lid", attrs=[(*spot(i, j), rings[i][j][2], rings[i][j][1]) for i, j in corners], mirrored=side == -1)
        parts = [[EYE + BULGE * EYE_AXIS] + [rings[1][(k + j) % 8] for j in range(3)] for k in range(0, 8, 2)]
        spots = [[(0, 0)] + [(np.cos(turns[(k + j) % 8]), np.sin(turns[(k + j) % 8])) for j in range(3)] for k in range(0, 8, 2)]
    else:  # a square, whose corners the texture cuts off
        t = np.radians((45, 135, 225, 315))
        spots = [[(1.41 * np.cos(v), 1.41 * np.sin(v)) for v in t]]
        parts = [[EYE + 0.09 * EYE_AXIS + RIM[1] * a * ahead + RIM[2] * b * up for a, b in spots[0]]]
    for points, places in zip(parts, spots):
        mesh.add([p * flip for p in points], [(-a * RIM[1] * EYE_DENSITY, -b * RIM[2] * EYE_DENSITY) for a, b in places], outward=EYE_AXIS * flip, island="eye", attrs=places,
                 mirrored=far or side == -1)


FUNNEL = ((np.array([0, -0.395, -0.44]), 0.125, 0.085), (np.array([0, -0.455, -0.20]), 0.105, 0.080), (np.array([0, -0.505, 0.00]), 0.070, 0.062))  # middle, half width and height


def add_funnel(mesh):
    turns = np.radians(np.arange(7) * 60 - 90)
    rings = [np.stack([a * np.cos(turns), m[1] + b * np.sin(turns), m[2] - 0.25 * b * np.sin(turns)], axis=1) for m, a, b in FUNNEL]
    for i in range(2):
        for k in range(6):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([rings[a][b] for a, b in corners], [(rings[a][0][2] * DENSITY, b * 6.3) for a, b in corners], inside=(FUNNEL[i][0] + FUNNEL[i + 1][0]) / 2, island="funnel",
                     attrs=[(rings[a][0][2], b / 6) for a, b in corners])
    ring = rings[-1] * (0.9, 1, 1) + (0, 0, -0.02)
    for four in ((0, 1, 2, 3), (3, 4, 5, 0)):
        add_dark(mesh, [ring[k] for k in four], (0, 0, 1))


# ---------------------------------------------------------------------------------------------
# Arms and web. s is the place along an arm: z as far as the web goes, and from there on the way along the free tip.

AZIMUTH = {1: 22.5, 2: 67.5, 3: 112.5, 4: 157.5}    # from the middle of the back
REACH = table([(-0.06, 0.412), (0.10, 0.462), (0.28, 0.514), (0.50, 0.582), (0.95, 0.745), (1.28, 0.838), (1.55, 0.895)])  # from the axis to the arm: a bell, which begins inside the head
THICK = table([(-0.06, 0.030), (0.28, 0.078), (0.50, 0.080), (0.95, 0.070), (1.28, 0.060), (1.55, 0.050), (1.72, 0.040), (1.89, 0.029), (2.07, 0.0)])  # half the width of an arm
JOINT, LAP = 0.95, 0.05
WEB_END = 1.55
SAG = table([(-0.06, 1.0), (0.28, 0.98), (0.5, 0.94), (1.5, 0.90)])  # how far the web between two arms is from the axis, as a share of the arms
CUT = 0.27            # how much shorter the web is in the middle between two arms
LINING = 0.030        # how far inside the lining lies
FREE = 0.17           # length of the pieces of the free tip; the last one gives light
CURL = {1: ((14, -8, -42), (0, 6, 14)), 2: ((24, 42, 66), (4, 10, 16)), 3: ((8, -22, -58), (0, -8, -16)), 4: ((16, 2, -20), (-4, -14, -26))}  # direction of each: outwards, and aside


def spread_of(s):
    """How much further than the middle between two arms the web of each goes."""
    return np.interp(s, (0.04, 0.5, 0.95, 1.3), (1.04, 1.12, 1.24, 1.32))


def basis(arm, side=1):
    """The directions away from the axis and along the web to the next arm below, for the right side."""
    t = np.radians(AZIMUTH[arm])
    return np.array([np.sin(t), np.cos(t), 0]), np.array([np.cos(t), -np.sin(t), 0])


def section(s, slim=0.0):
    """Points of the outside, as (across, out): foot of the arm, its ridge, and the edge of the web on one side."""
    reach, a = REACH(s)[0] - slim, THICK(s)[0]
    middle = SAG(s)[0] * reach * np.array([np.sin(np.radians(22.5)), np.cos(np.radians(22.5))])
    foot = np.array([a, reach])
    return foot, np.array([0, reach + 0.85 * a]), foot + spread_of(s) * (middle - foot)


def free_path(arm):
    """Middle of the underside of the free tip as (across, out, z), and there the direction and the way out."""
    out, aside = CURL[arm]
    points, ways = [np.array([0, REACH(WEB_END)[0], WEB_END])], []
    for o, t in zip(np.radians(out), np.radians(aside)):
        ways.append(np.array([np.sin(t) * np.cos(o), np.sin(o), np.cos(t) * np.cos(o)]))
        points.append(points[-1] + FREE * ways[-1])
    here = [unit(a + b) for a, b in zip([np.array([0, 0.30, 0.95])] + ways[:-1], ways)] + [ways[-1]]
    return points, here


def add_arm(base, tip, beam, arm, side, far=False):
    away, on = basis(arm)
    flip = np.array([side, 1, 1])
    place = lambda across, out, z: (across * on + out * away + np.array([0, 0, z])) * flip
    outside = f"arm_{arm}"

    def sheet(mesh, stations, slim, inner):
        """The web and the arm on both sides of its ridge between stations, given as (s at the arm, s at the edge of the web)."""
        rows = []
        for s, e in stations:
            tucked = slim + 0.005 * (mesh is tip and s < JOINT)     # the overlap at the joint lies below the piece before
            foot, ridge, _ = section(s, tucked)
            _, _, edge = section(e, tucked)
            slope, wide = np.linalg.norm(foot - ridge), np.linalg.norm(edge - section(e, tucked)[0])
            if inner:   # flat below the arm
                rows.append([((0, foot[1]), s, 0.0, 0.0), (tuple(edge), e, foot[0] + wide, spread_of(e))])
            elif far:
                rows.append([(tuple(ridge), s, 0.0, -1.0), (tuple(edge), e, slope + wide, spread_of(e))])
            else:
                rows.append([(tuple(ridge), s, 0.0, -1.0), (tuple(foot), s, slope, 0.0), (tuple(edge), e, slope + wide, spread_of(e))])
        for first, second in zip(rows, rows[1:]):
            for k in range(len(first) - 1):
                four = (first[k], second[k], second[k + 1], first[k + 1])
                for hand in (1, -1):
                    middle = np.array([0, 0, (four[0][1] + four[1][1]) / 2])
                    mesh.add([place(hand * across, out, s) for (across, out), s, _, _ in four], [(s * DENSITY, hand * v * DENSITY) for _, s, v, _ in four],
                             **({"outward": middle - np.mean([place(hand * across, out, s) for (across, out), s, _, _ in four], axis=0)} if inner else {"inside": middle}),
                             island="lining" if inner else outside, attrs=[(s, hand * v, q) for _, s, v, q in four],
                             mirrored=far or side == -1 or (inner and arm > 1))

    if not far:
        sheet(base, [(-0.06, -0.06), (0.42, 0.42), (JOINT, JOINT)], 0, False)
        sheet(base, [(0.10, 0.10), (JOINT, JOINT)], LINING, True)
        sheet(tip, [(JOINT - LAP, JOINT - LAP), (1.28, 1.16), (WEB_END, 1.35)], 0, False)
        sheet(tip, [(JOINT - LAP, JOINT - LAP), (WEB_END, 1.35)], LINING, True)
    else:
        sheet(base, [(-0.06, -0.06), (JOINT, JOINT)], 0, False)
        sheet(tip, [(JOINT - LAP, JOINT - LAP), (WEB_END, 1.35)], 0, False)
        sheet(tip, [(JOINT - LAP, JOINT - LAP), (WEB_END, 1.35)], LINING, True)

    # The free tip: three sides, the lowest with the suckers.
    points, ways = free_path(arm)
    rings = []      # what gives light is drawn as if it looked up, for a face that looks down is dim even if it glows
    for i, (point, way) in enumerate(zip(points, ways)):
        s = WEB_END + FREE * i
        a = THICK(s)[0]
        across = unit(np.array([1.0, 0, 0]) - way * way[0])
        up = np.cross(way, across)
        up *= np.sign(up[1]) if abs(up[1]) > 0.2 else np.sign(up[1] or 1)
        rings.append((s, a, [point - a * across, point + 0.85 * a * up, point + a * across], point, up))
    for i, ((s, a, r, m, _), (t, b, q, n, _)) in enumerate(zip(rings, rings[1:])):
        light = i == len(rings) - 2
        mesh, middle = (beam if light else tip), place(*((m + n) / 2))
        if far:
            if i == 1:
                continue
            if i == 0:  # one sheet for both pieces, which begins in the ridge of the arm
                r = [p + (0, 0.5 * a, -0.04) for p in r]
                t, b, q = rings[2][0], rings[2][1], rings[2][2]
            uvs = [(s, -a), (t, -b), (t, b), (s, a)]
            wide = 1.4 if light else 1.1
            corners = [place(*(p + (wide - 1) * (p - c))) for p, c in ((r[0], (r[0] + r[2]) / 2), (q[0], (q[0] + q[2]) / 2), (q[2], (q[0] + q[2]) / 2), (r[2], (r[0] + r[2]) / 2))]
            mesh.add(corners, [((u - s) * DENSITY, (v / max(a, 1e-6) + 1) * 3) if light else (u * DENSITY, v * DENSITY) for u, v in uvs], outward=(0, 1, 0.01) if light else away * flip, island="beam" if light else outside,
                     mirrored=True)
            continue
        slope_a, slope_b = 1.31 * a, 1.31 * b
        for hand, j in ((-1, 0), (1, 2)):
            four, flat = [r[1], q[1], q[j], r[j]], [(s, 0.0), (t, 0.0), (t, hand * slope_b), (s, hand * slope_a)]
            if light:
                mesh.add([place(*p) for p in four], [((u - s) * DENSITY, 3 + 3 * np.sign(v) * (u == s)) for u, v in flat], outward=(0, 1, 0.01), island="beam",
                         attrs=[((u - s) / FREE,) for u, _ in flat], mirrored=side == -1 or arm > 1)
            else:
                mesh.add([place(*p) for p in four], [(u * DENSITY, v * DENSITY) for u, v in flat], inside=middle, island=outside,
                         attrs=[(u, v, -1.0 if v == 0 else 0.0) for u, v in flat], mirrored=side == -1)
        four, flat = [r[0], q[0], q[2], r[2]], [(s, -a), (t, -b), (t, b), (s, a)]
        if light:
            mesh.add([place(*p) for p in four], [((u - s) * DENSITY, 3 + 3 * np.sign(v) * (u == s)) for u, v in flat], outward=(0, 1, 0.01), island="beam", mirrored=True)
        else:
            mesh.add([place(*p) for p in four], [(u * DENSITY, v * DENSITY) for u, v in flat], inside=middle, island="lining", attrs=[(u, v, 0.0) for u, v in flat],
                     mirrored=side == -1 or arm > 1)
    if not far:  # soft spines along the first piece
        (s, _, r, m, up), (t, _, q, n, down) = rings[0], rings[1]
        deep = 0.075
        mesh = tip
        mesh.add([place(*p) for p in (m, n, n - 0.8 * deep * down, m - deep * up)], [(0, 0), (FREE * DENSITY, 0), (FREE * DENSITY, deep * DENSITY), (0, deep * DENSITY)], outward=on * flip,
                 island="cirri", attrs=[(0, 0), (FREE, 0), (FREE, 1), (0, 1)], mirrored=side == -1 or arm > 1)


# The filament comes out of its pocket between the first and the second arm. Both can be drawn in; here one of them is.
FILAMENT = [np.array(p) for p in ((0.25, 0.27, 0.06), (0.47, 0.60, 0.20), (0.72, 0.84, 0.52), (0.90, 0.92, 0.98), (0.98, 0.87, 1.42), (1.10, 0.90, 1.84), (1.20, 1.03, 2.20), (1.17, 1.20, 2.52))]
FILAMENT_PIECES = ((0, 1, 2, 3), (3, 4, 5), (5, 6, 7))


def add_filament(mesh, piece, far=False):
    picks = FILAMENT_PIECES[piece] if not far else FILAMENT_PIECES[piece][::len(FILAMENT_PIECES[piece]) - 1]
    way = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(FILAMENT, FILAMENT[1:])])])
    thick = lambda i: np.interp(i, (0, 1, 6, 7), (0.026, 0.021, 0.015, 0.004))
    for i, j in zip(picks, picks[1:]):
        along = unit(FILAMENT[j] - FILAMENT[i])
        a = unit(np.cross(along, (0, 1, 0)))
        b = np.cross(a, along)
        turns = np.radians((90, 210, 330))
        rings = [[FILAMENT[k] + thick(k) * (np.cos(t) * a + np.sin(t) * b) for t in turns] for k in (i, j)]
        for k in range(3 if not far else 1):
            m = (k + 1) % 3
            u = way[i] * 24, way[j] * 24
            mesh.add([rings[0][k], rings[1][k], rings[1][m], rings[0][m]], [(u[0], 0), (u[1], 0), (u[1], 3), (u[0], 3)], inside=(FILAMENT[i] + FILAMENT[j]) / 2, island="filament",
                     attrs=[(way[i],), (way[j],), (way[j],), (way[i],)], mirrored=far or k > 0)


# ---------------------------------------------------------------------------------------------

BODY = np.array([0, 0, -0.70])
HEAD_PIVOT = np.array([0, 0, -0.38])
FUNNEL_PIVOT = FUNNEL[0][0]


def arm_pivots(arm):
    away, _ = basis(arm)
    return [away * REACH(s)[0] + (0, 0, s) for s in (0.08, JOINT)], away * free_path(arm)[0][2][1] + (0, 0, free_path(arm)[0][2][2])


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
        both(f"fin_{word}", "body", fin_root() * (side, 1, 1), add_fin, side, False)
        both(f"fin_{word}_outer", f"fin_{word}", fin_point(FIN_JOINT, 0) * (side, 1, 1), add_fin, side, True)
        both(f"fin_{word}_light_glow", "body", light_frame()[0] * (side, 1, 1), add_light, side)
    head = both("head", "body", HEAD_PIVOT, add_head)
    for side, _ in SIDES:
        add_eye(head, side)
        add_eye(far["head"], side, True)
    add_funnel(model.bone("funnel", "head", FUNNEL_PIVOT))
    far["funnel"] = Mesh()
    for side, word in SIDES:
        for arm in AZIMUTH:
            name = f"arm_{word}_{arm}"
            flip = (side, 1, 1)
            (hinge, joint), light = arm_pivots(arm)
            meshes = [model.bone(name, "head", hinge * flip), model.bone(f"{name}_tip", name, joint * flip), model.bone(f"{name}_tip_glow", f"{name}_tip", light * flip)]
            add_arm(*meshes, arm, side)
            for part in ("", "_tip", "_tip_glow"):
                far[name + part] = Mesh()
            add_arm(far[name], far[f"{name}_tip"], far[f"{name}_tip_glow"], arm, side, True)
    for piece, start in enumerate(FILAMENT_PIECES):
        both("filament" if piece == 0 else f"filament_{piece + 1}", ("head", "filament", "filament_2")[piece], FILAMENT[start[0]], add_filament, piece)
    lift(model)
    place(model)
    return model


def lift(model):
    """Stands the animal on y = 0."""
    faces = model.faces() + [face for mesh in model.far.values() for face in mesh.faces]
    low = min(p[1] for face in model.faces() for p in face.points)
    for face in faces:
        face.points = [(x, y - low, z) for x, y, z in face.points]
    for bone in model.bones.values():
        if bone.name != "root":
            bone.pivot = (bone.pivot[0], bone.pivot[1] - low, bone.pivot[2])


def place(model):
    """Moves every part to its corner of the texture; until now each has texture coordinates of its own."""
    low = {}
    for face in model.faces():
        low[face.island] = np.minimum(low.get(face.island, np.inf), np.min(face.uvs, axis=0))
    for face in model.faces() + [face for mesh in model.far.values() for face in mesh.faces]:
        if face.island != "dark":
            shift = np.subtract(CORNER[face.island], low[face.island])
            face.uvs = [tuple(np.array(uv) + shift) for uv in face.uvs]


# ---------------------------------------------------------------------------------------------
# Painting. A black animal, but as the lamps of a diving robot show it: chestnut and maroon on top, wine-red and nearly black in all folds.

SHADE = np.array((20, 7, 13.0))
WINE = np.array((78, 17, 31.0))
RIDGE = np.array((120, 64, 56.0))


def velvet(z, arc, down, seed):
    """Skin of mantle and head: chestnut on the back, darker down the sides, with soft clouds and a fine marbling."""
    calm = 0.25 + 0.75 * step(0.02, 0.28, arc)       # or the two sides together would make a blot like Rorschach's on the back
    down = down + 0.10 * calm * (noise(z * 2.6, arc * 3.2, seed) - 0.5)
    colour = ramp(down, [0.0, 0.22, 0.45, 0.68, 1.0], [(113, 60, 57), (101, 50, 50), (83, 39, 44), (65, 29, 38), (53, 23, 33)])
    colour = mix(colour, (128, 58, 54), 0.34 * calm * step(0.50, 0.85, noise(z * 3.4 + 9, arc * 3.6, seed + 1)))
    colour = mix(colour, (48, 20, 34), 0.40 * calm * step(0.50, 0.86, noise(z * 4.2 + 3, arc * 4.4 + 5, seed + 2)))
    # a fine marbling, on a grid that is turned and bent, or it would show
    a, b = 0.8 * z + 0.6 * arc + 0.10 * noise(z * 5, arc * 5, seed + 5), 0.8 * arc - 0.6 * z + 0.10 * noise(z * 5 + 7, arc * 5, seed + 6)
    colour = mix(colour, (134, 74, 64), 0.20 * step(0.55, 0.80, noise(a * 13, b * 13, seed + 3)))
    colour = mix(colour, (50, 21, 32), 0.22 * step(0.45, 0.20, noise(a * 13, b * 13, seed + 3)))
    grain = cell_random(np.floor(z * DENSITY / 1.0), np.floor(arc * DENSITY / 1.0), seed + 4)
    return colour * (0.965 + 0.07 * grain)[..., None]


def paint_mantle(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = velvet(z, arc, down, 11)
    colour = mix(colour, (158, 74, 66), 0.30 * step(-1.78, -1.97, z))                                    # the end lets some light through
    # a dark hollow where the fin is rooted, and a dark lid around the light organ
    root = np.hypot((z - FIN_ROOT) / 0.21, (down - 0.335) / 0.075)
    colour = mix(colour, (46, 14, 24), 0.70 * step(1.35, 0.75, root))
    (x, y, at), _, _, _ = light_frame()
    ring = np.hypot(z - at, (down - 0.26) * 1.80)
    colour = mix(colour, (44, 13, 23), 0.75 * step(0.145, 0.105, ring))
    # below, its edge stands off from the head
    edge = -0.40 + 0.10 * np.cos(np.pi * down)
    colour = mix(colour, (132, 58, 54), 0.40 * step(0.075, 0.030, edge - z) * step(0.45, 0.62, down))
    return colour


def paint_head(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = velvet(z, arc, down, 11)
    colour = mix(colour, SHADE, 0.55 * step(0.50, 0.62, down) * step(-0.24, -0.38, z))                    # under the edge of the mantle
    # the hollow around the eye
    eye = np.hypot((z + 0.085) / 0.36, (down - 0.47) / 0.27)
    colour = mix(colour, (52, 17, 27), 0.45 * step(1.05, 0.70, eye))
    return mix(colour, SHADE, step(0.090, 0.105, z))                                                      # that much lies inside the bell


def paint_lid(attrs):
    a, b, z, y = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = velvet(z, 0.70 - y + 0.2 * a, 0.42 - 0.75 * b, 17)
    colour = mix(colour, (128, 66, 58), 0.45 * step(0.17, 0.07, np.abs(radius - 0.215) * 4) * step(-0.14, 0.05, b))  # a fold above the eye
    return mix(colour, (162, 74, 56), 0.75 * step(0.206, 0.192, radius))                                 # its edge glows orange in the lamps


def paint_eye(attrs):
    """Nearly all pupil: deep blue, with a paler blue where the light comes back out of it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b + 0.25 * a, [-0.9, -0.2, 0.4, 0.95], [(44, 98, 188), (32, 70, 166), (30, 44, 122), (30, 26, 78)])
    colour = mix(colour, (96, 178, 232), 0.80 * step(0.50, 0.12, np.hypot((a + 0.12) / 1.15, (b + 0.34) / 0.75)))
    colour = mix(colour, (198, 232, 250), 0.85 * step(0.20, 0.10, np.hypot(a - 0.30, b - 0.38)))
    colour = mix(colour, (112, 44, 92), 0.70 * step(0.74, 0.86, radius))
    return mix(colour, (196, 82, 52), 0.90 * step(0.86, 0.93, radius))


def web_edge(q):
    """Where the web ends between the arms: scalloped."""
    return WEB_END - 0.02 - CUT * (1 - (1 - np.clip(q, 0, 2)) ** 2) - 0.25 * np.maximum(q - 1, 0)  # a pleat must not look out behind the other's edge


def paint_arm(attrs, arm):
    s, v, q = (attrs[..., i] for i in range(3))
    # the ridge of the arm is lightest, the web falls off to a dark valley
    back = np.interp(AZIMUTH[arm], (0, 180), (1.10, 0.80))
    colour = ramp(q, [-1.0, -0.30, 0.0, 0.25, 0.70, 1.0, 1.3], [RIDGE, (104, 50, 48), (78, 29, 38), (100, 36, 44), (88, 28, 39), (58, 16, 28), (56, 15, 27)])
    colour = np.where((q > 1.0)[..., None], colour, colour * back)
    # fine folds along the web, which open like a fan
    fold = noise(q * 7.5 + 13 * arm, s * 1.6, 40 + arm) * step(0.05, 0.2, q)
    colour = mix(colour, (122, 50, 55), 0.36 * step(0.55, 0.85, fold) * step(1.0, 0.8, q))
    colour = mix(colour, (56, 12, 25), 0.30 * step(0.50, 0.15, fold) * step(0.05, 0.2, q))
    colour = mix(colour, (52, 16, 27), 0.30 * step(0.55, 0.85, noise(s * 3.3, v * 5 + 7 * arm, 50 + arm)))
    # in front it passes into the skin of the head
    down = AZIMUTH[arm] / 180 + np.clip(v, -0.2, 0.2) / 1.3
    colour = mix(velvet(s, down * 1.3, down, 11), colour, step(0.02, 0.42, s))
    # a pale hem, and towards the end the arms are paler and thinner of skin
    colour = mix(colour, (164, 74, 66), 0.70 * step(0.050, 0.020, web_edge(q) - s) * step(0.02, 0.10, q) * step(1.10, 1.0, q))
    return mix(colour, (176, 104, 96), 0.55 * step(1.55, 1.88, s))


def paint_lining(attrs):
    """Black inside, on it the arms with soft spines in two rows and small suckers between them near the ends."""
    s, v, q = (attrs[..., i] for i in range(3))
    colour = ramp(q, [0.0, 0.3, 1.0], [(40, 15, 21), (27, 9, 15), (20, 7, 12)])
    colour = mix(colour, (48, 14, 24), 0.35 * step(0.5, 0.9, noise(q * 6, s * 2.0, 91)))
    side, thick = np.abs(v), THICK(s)[0]
    colour = mix(colour, (76, 34, 36), 0.85 * step(thick + 0.014, thick - 0.012, side) * step(0.12, 0.5, s))
    # cirri: short pale strokes that stand off to both sides
    beat = (s / 0.125) % 1
    spine = step(0.24, 0.12, np.abs(beat - 0.5)) * step(thick - 0.018, thick, side) * step(thick + 0.052, thick + 0.040, side) * step(0.30, 0.45, s) * step(1.66, 1.56, s)
    colour = mix(colour, (140, 88, 82), 0.55 * spine)
    sucker = np.hypot(((s / 0.125 + 0.5) % 1 - 0.5) * 0.125, v)
    colour = mix(colour, (150, 98, 92), 0.62 * step(0.026, 0.015, sucker) * step(0.85, 0.95, s))
    colour = mix(colour, (112, 58, 54), 0.45 * step(1.52, 1.75, s))
    return mix(colour, (92, 36, 40), 0.6 * step(0.040, 0.015, web_edge(q) - s) * step(0.02, 0.10, q) * step(1.10, 1.0, q))


def web_alpha(attrs):
    s, q = attrs[..., 0], attrs[..., 2]
    return (q <= 0.001) | (s <= web_edge(q))


def lining_alpha(attrs):
    """A little shorter than the outside, whose pale hem would otherwise get a black one."""
    s, q = attrs[..., 0], attrs[..., 2]
    return (q <= 0.10) | (s <= web_edge(q) - 0.03)


def paint_fin(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    front, back = FIN_EDGE(p)
    rim = np.minimum(np.minimum(q - front, back - q), FIN_LENGTH - p)
    colour = ramp(p, [0.0, 0.18, 0.5, 0.86], [(56, 24, 32), (88, 43, 45), (108, 56, 53), (122, 66, 60)])
    ray = noise((q - 0.02) / (0.3 + 0.7 * np.interp(p, (0, 0.4), (0.4, 1))) * 22, p * 2.5, 61)
    colour = mix(colour, (84, 32, 37), 0.32 * step(0.55, 0.85, ray))
    colour = mix(colour, (134, 72, 62), 0.22 * step(0.5, 0.85, noise(p * 6, q * 7 + 3, 62)))
    return mix(colour, (168, 100, 88), 0.60 * step(0.040, 0.014, rim) * step(0.04, 0.15, p))


def fin_alpha(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    front, back = FIN_EDGE(p)
    return (q >= front) & (q <= back) & (p <= FIN_LENGTH)


def paint_funnel(attrs):
    z, turn = attrs[..., 0], attrs[..., 1]
    colour = velvet(z, turn * 0.6, 0.78 - 0.30 * np.abs(2 * turn - 1), 71)
    colour = mix(colour, SHADE, 0.55 * step(-0.30, -0.44, z))
    return mix(colour, (142, 68, 62), 0.55 * step(-0.07, -0.02, z))


def paint_light(attrs):
    return ramp(np.hypot(attrs[..., 0], attrs[..., 1]), [0.0, 0.40, 0.75, 1.0], [(214, 246, 255), (150, 218, 255), (70, 146, 232), (44, 92, 188)])


def light_alpha(attrs):
    return np.hypot(attrs[..., 0], attrs[..., 1]) < 1.0


def paint_beam(attrs):
    return ramp(attrs[..., 0], [0.0, 0.25, 0.7, 1.0], [(60, 128, 214), (112, 196, 250), (186, 236, 255), (214, 246, 255)])


def paint_cirri(attrs):
    return ramp(attrs[..., 1], [0.0, 1.0], [(112, 62, 58), (186, 134, 122)])


def cirri_alpha(attrs):
    return (attrs[..., 1] < 0.25) | (np.floor(attrs[..., 0] * DENSITY) % 3 == 1)


def paint_filament(attrs):
    return mix(ramp(attrs[..., 0], [0.0, 0.5, 3.0], [(124, 58, 52), (186, 122, 106), (226, 184, 168)]), (170, 100, 90), 0.4 * step(0.4, 0.7, noise(attrs[..., 0] * 9, 0 * attrs[..., 0], 5)))


PAINTERS = {"mantle": paint_mantle, "head": paint_head, "lid": paint_lid, "eye": paint_eye, "fin": paint_fin, "funnel": paint_funnel, "light": paint_light, "beam": paint_beam,
            "cirri": paint_cirri, "filament": paint_filament, "lining": paint_lining, **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in AZIMUTH}}
CUTTERS = {"fin": fin_alpha, "light": light_alpha, "cirri": cirri_alpha, "lining": lining_alpha, **{f"arm_{arm}": web_alpha for arm in AZIMUTH}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = DARK
    colour[y:y + 7, x:x + 7], alpha[y:y + 7, x:x + 7] = SHADE, True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        cut = np.zeros_like(mask)
        if island in CUTTERS:
            cut[mask] = ~CUTTERS[island](attrs[mask])
        kept = mask & ~cut
        part, wide = paintkit.bleed(part, mask, 1 if island != "mantle" else 6)  # its round end lies there in points, which the few faces from afar bridge
        wide &= kept | (~mask & paintkit.grow(kept, 1))
        if island in ("fin", "light", "cirri"):  # what is cut out all around needs no margin
            wide &= mask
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
    for name in PAINTERS:
        uvs = np.concatenate([face.uvs for face in model.faces() if face.island == name])
        assert uvs.min() >= 0 and uvs.max() <= WIDTH, f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.

UP = np.array([0.0, 1.0, 0.0])


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def move_fins(clip, stroke):
    """`stroke(phase, side)` gives how far a fin is raised, how far its front edge is turned down, and how far the outer part is raised against the inner."""
    for side, word in SIDES:
        flip = np.array([side, 1, 1])
        out, across = FIN_OUT * flip, FIN_ACROSS * flip
        raising = np.cross(out, UP)

        def turn(phase, part, side=side, out=out, raising=raising):
            lift, twist, bend = stroke(phase, side)
            return angles(about(raising, lift) @ about(out, side * twist)) if part == 0 else angles(about(raising, bend) @ about(out, side * 0.5 * twist))
        clip.rotate(f"fin_{word}", lambda phase, turn=turn: turn(phase, 0))
        clip.rotate(f"fin_{word}_outer", lambda phase, turn=turn: turn(phase, 1))


def move_arms(clip, pose):
    """`pose(phase, arm, side)` gives how far an arm is spread away from the axis, raised and turned to its own side, in degrees, and the same for its tip."""
    for side, word in SIDES:
        for arm in AZIMUTH:
            away = basis(arm)[0] * (side, 1, 1)
            opening = np.cross((0, 0, 1), away)

            def turn(phase, part, arm=arm, side=side, opening=opening):
                spread, raised, aside = pose(phase, arm, side)[part]
                return angles(about(UP, side * aside) @ about((-1, 0, 0), raised) @ about(opening, spread))
            clip.rotate(f"arm_{word}_{arm}", lambda phase, turn=turn: turn(phase, 0))
            clip.rotate(f"arm_{word}_{arm}_tip", lambda phase, turn=turn: turn(phase, 1))


def animations():
    sine = animkit.sine
    late = lambda arm, side: 70 * arm + (0 if side == 1 else 110)  # no two arms are quite in step
    clips = {}

    def filament(clip, size, cycles=1, droop=0.0, aside=0.0):
        """A slow wave that grows towards its end."""
        for name, share, lag in (("filament", 0.5, 0), ("filament_2", 1.0, 70), ("filament_3", 1.5, 140)):
            clip.rotate(name, lambda p, share=share, lag=lag: (droop + size * share * sine(p, cycles, lag), aside + 0.8 * size * share * sine(p, cycles, lag + 80), 0))

    def common(clip):
        clip.hold("root", "rotation", (0, 0, 0))

    def pulse(clip, size):
        """`size(phase)` scales the mantle across; the head hangs on it and is scaled back."""
        clip.track("body", "scale", size)
        clip.track("head", "scale", lambda phase: [1 / v for v in size(phase)])

    idle = animkit.Clip(5.0, 60)
    common(idle)
    pulse(idle, lambda p: (1 + 0.014 * sine(p, 2), 1 + 0.014 * sine(p, 2), 1))
    idle.track("body", "position", lambda p: (0, 0.045 * sine(p, 1), 0))
    idle.rotate("body", lambda p: (1.6 * sine(p, 1, 80), 0, 1.0 * sine(p, 1, 200)))
    idle.rotate("head", lambda p: (-1.2 * sine(p, 1, 110), 1.0 * sine(p, 1, 30), 0))
    idle.rotate("funnel", lambda p: (4 * sine(p, 2, 40), 0, 0))
    move_fins(idle, lambda p, side: (-6 + 15 * sine(p, 2, 14 * side), 10 * sine(p, 2, 90 + 14 * side), 11 * sine(p, 2, 65 + 14 * side)))
    breathe = lambda p, arm, side: sine(p, 1, 0.25 * late(arm, side))
    move_arms(idle, lambda p, arm, side: ((0.5 + 2.6 * breathe(p, arm, side), 0, 0), (2.0 + 3.6 * sine(p, 1, 60 + 0.25 * late(arm, side)), 0, 1.6 * sine(p, 1, late(arm, side)))))
    filament(idle, 8)
    clips["idle"] = idle

    # Rowing: the web trails, nearly closed, and gives a little with every stroke.
    swim = animkit.Clip(2.5, 50)
    common(swim)
    pulse(swim, lambda p: (1 + 0.012 * sine(p, 2), 1 + 0.012 * sine(p, 2), 1))
    swim.track("body", "position", lambda p: (0, -0.035 * sine(p, 2, 20), 0))
    swim.rotate("body", lambda p: (1.8 * sine(p, 2, 100), 0, 0))
    swim.rotate("head", lambda p: (-1.8 * sine(p, 2, 130), 0, 0))
    swim.rotate("funnel", lambda p: (3 * sine(p, 2, 40), 0, 0))
    move_fins(swim, lambda p, side: (-10 + 33 * sine(p, 2, 4 * side), 16 * sine(p, 2, 90), 24 * sine(p, 2, 70)))
    move_arms(swim, lambda p, arm, side: ((-11.0 + 1.6 * sine(p, 2, 60 + 0.12 * late(arm, side)), 0, 0),
                                          (-11.0 + 2.6 * sine(p, 2, 130 + 0.12 * late(arm, side)), 1.0 * sine(p, 1, 40), 1.4 * sine(p, 1, late(arm, side)))))
    filament(swim, 6, 1, 4)
    clips["swim"] = swim

    # Fleeing: quick strokes, and the web pumps. It closes at once and opens more slowly.
    dart = animkit.Clip(1.2, 36)
    common(dart)
    beat = lambda p: np.interp(p * 2 % 1, (0, 0.38, 1), (0, 1, 0))
    shut = lambda p: beat(p) ** 2 * (3 - 2 * beat(p))
    pulse(dart, lambda p: (1.01 - 0.045 * shut(p), 1.01 - 0.045 * shut(p), 1))
    dart.track("body", "position", lambda p: (0, 0.02 * sine(p, 2), -0.06 * shut(p)))
    dart.rotate("body", lambda p: (1.2 * sine(p, 2, 90), 0, 0))
    dart.rotate("head", lambda p: (-1.2 * sine(p, 2, 120), 0, 0))
    dart.rotate("funnel", lambda p: (6 * shut(p), 0, 0))
    move_fins(dart, lambda p, side: (-12 + 38 * sine(p, 3, 4 * side), 18 * sine(p, 3, 90), 26 * sine(p, 3, 70)))
    move_arms(dart, lambda p, arm, side: ((1.0 - 12.0 * shut(p - 0.01 * arm), 0, 0), (2.0 - 13.0 * shut(p - 0.05 - 0.01 * arm), 0, 0.8 * sine(p, 1, late(arm, side)))))
    filament(dart, 5, 1, 7)
    clips["dart"] = dart

    # Out of water nothing holds it up: it lies flat, the web spread around it, and hardly moves.
    settled = {1: (0, -37, 2), 2: (0, -24, 7), 3: (0, 0, 9), 4: (0, 8, 3)}
    flop = animkit.Clip(4.0, 40)
    common(flop)
    flop.track("body", "scale", lambda p: (1.16 + 0.010 * sine(p, 1), 0.60 + 0.018 * sine(p, 1), 1))
    flop.hold("head", "scale", (1.0, 0.95, 1.0))
    flop.track("body", "position", lambda p: (0, FLOP_DROP + 0.011 * sine(p, 1), 0))
    flop.rotate("body", lambda p: (0, 0.8 * sine(p, 1, 50), 0))
    flop.rotate("head", lambda p: (0, 0, 0))
    flop.rotate("funnel", lambda p: (-8, 0, 0))
    move_fins(flop, lambda p, side: (-34 + 2.0 * sine(p, 1, 60 * side), 0, -6 + 3 * sine(p, 1, 90 + 60 * side)))
    move_arms(flop, lambda p, arm, side: ((settled[arm][0], settled[arm][1] + 0.5 * sine(p, 1), settled[arm][2]),
                                          (0, (-4, -4, -3, 4)[arm - 1], settled[arm][2] * 0.4 + 2.2 * sine(p, 1, late(arm, side)))))
    for name, turn in (("filament", angles(about((0, 0, 1), -78))), ("filament_2", (0, 6, 0)), ("filament_3", (0, -16, 0))):
        flop.rotate(name, lambda p, turn=turn: (turn[0], turn[1] + 1.5 * sine(p, 1, 30), turn[2]))
    clips["flop"] = flop
    return clips


FLOP_DROP = -0.50


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal = build()
    every = np.array([p for face in animal.faces() for p in face.points])
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar; from {every.min(axis=0).round(3)} to {every.max(axis=0).round(3)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(1, 0.8, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
