"""European squid (Loligo vulgaris): model, texture and animations.

    python tools/species/european_squid.py            writes the three asset files
    python tools/species/european_squid.py --layout   writes a texture that shows the layout instead

An adult with a mantle of 20 cm at real size, 16 units to the block, so 3.2 units of mantle and 1.9 of head and arms ahead of it. It lies
along Z as common_cuttlefish.py does, with the middle of the whole animal at z = 0, and has the same bones and clips.

Mantle, head and arms are tubes over rings of points. The eight arms are sectors of one bundle that narrows to a point; in the hollow between
them lie the two feeding tentacles, a fraction as long as they are when they shoot out. The fins sit high on the sides, reach along two thirds
of the mantle and meet at its end. Each is cut into six pieces across, so that waves can run along it.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "european_squid"
WIDTH, HEIGHT = 256, 256
DENSITY = 56             # texels per unit: a texel is about 1 mm of squid
EYE_DENSITY = 96
TENTACLE_DENSITY = 40    # when it is shot out
CORNER = {"mantle": (3, 3), "head": (213, 3), "fin": (3, 125), "arm_1": (128, 125), "arm_2": (128, 157), "arm_3": (128, 189), "arm_4": (3, 187),
          "tentacle": (3, 226), "rim": (128, 225), "lid": (216, 125), "eye": (216, 157), "funnel": (216, 188), "mouth": (216, 229)}
HOLE = (246, 200)        # a dark patch for the opening of the funnel


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def table(rows):
    """Linear between rows, the first column being the place: gives a function that returns the other columns."""
    rows = np.asarray(rows, float)
    return lambda at: np.array([np.interp(at, rows[:, 0], rows[:, i]) for i in range(1, rows.shape[1])])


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


def oval(z, w, top, bottom, widest, turns, power=1.0):
    """Points of a ring from the belly up the left side, over the back and down the right side; `turns` run from the back (0) to the belly."""
    t = np.radians(turns)
    c = np.cos(t)
    half = np.stack([w * np.sin(t) ** power, widest + np.where(c > 0, top - widest, widest - bottom) * c, np.full(len(t), float(z))], axis=1)
    half[0, 0] = half[-1, 0] = 0.0
    return np.concatenate([half[:0:-1] * (-1, 1, 1), half])


# ---------------------------------------------------------------------------------------------
# Mantle. Half width, top, bottom and the height of its greatest width.

MANTLE_ROWS = np.array([
    (-0.64, 0.292, 0.685, 0.115, 0.40),
    (-0.13, 0.322, 0.715, 0.085, 0.40),
    (0.64, 0.335, 0.730, 0.070, 0.40),
    (1.22, 0.312, 0.712, 0.092, 0.40),
    (1.70, 0.250, 0.655, 0.150, 0.40),
    (2.08, 0.168, 0.580, 0.232, 0.405),
    (2.37, 0.080, 0.500, 0.328, 0.413),
    (2.56, 0.0, 0.42, 0.42, 0.42),
])
MANTLE_AT = MANTLE_ROWS[:, 0]
MANTLE = table(MANTLE_ROWS)
MANTLE_TURNS = (0, 27, 52, 77, 103, 129, 154, 180)


def mantle_ring(z, turns=MANTLE_TURNS):
    ring = oval(z, *MANTLE(z), turns)
    if z == MANTLE_AT[0]:
        # The front edge is drawn out to a lobe over the neck; that of the belly is cut out for the funnel.
        x = np.abs(ring[:, 0]) / ring[:, 0].max()
        ring[:, 2] += np.where(ring[:, 1] > MANTLE(z)[3], -0.17 * (1 - x) ** 1.5, 0.10 * (1 - x))
    return ring


@functools.cache
def mantle_along():
    """Where the rings lie on the texture: spaced by the way over the skin, or the pointed end would be smeared."""
    rings = [oval(z, *MANTLE(z), MANTLE_TURNS) for z in MANTLE_AT]
    way = [np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rings, rings[1:])]
    return np.concatenate([[0.0], np.cumsum(way)])


def add_mantle(mesh, far=False):
    stations = MANTLE_AT if not far else MANTLE_AT[[0, 3, 5, 7]]
    turns = MANTLE_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [mantle_ring(z, turns) for z in stations]
    middle = len(turns) - 1
    # the lobe lies ahead of its ring, so that rings are placed by their sides
    along = [np.interp(z, MANTLE_AT, mantle_along()) + ring[middle, 2] - z for z, ring in zip(stations, rings)]
    down = np.abs(np.concatenate([turns[:0:-1], turns])) / 180
    add_tube(mesh, rings, along, middle, "mantle", lambda i, k, arc: (rings[i][k][2], arc, down[k]), far)
    if not far:  # the edge turns in to the neck
        outer, inner = rings[0], oval(-0.50, *HEAD(-0.50), turns) * (0.97, 1, 1)
        for k in range(len(outer) - 1):
            uvs = [(k * 4, 0), (k * 4 + 4, 0), (k * 4 + 4, 8), (k * 4, 8)]
            mesh.add([outer[k], outer[k + 1], inner[k + 1], inner[k]], uvs, outward=(0, 0, -1), island="rim", attrs=[(outer[k][1], v / 8) for _, v in uvs])


# ---------------------------------------------------------------------------------------------
# Fins: together a rhombus with rounded corners. The sheet is a little larger than the fin, whose outline the texture cuts out.

SPAN = table([(0.52, 0.31), (0.535, 0.43), (0.57, 0.53), (0.66, 0.655), (0.80, 0.780), (0.95, 0.885), (1.08, 0.955), (1.19, 0.985), (1.30, 0.980), (1.41, 0.935),
              (1.56, 0.835), (1.75, 0.690), (1.95, 0.535), (2.15, 0.380), (2.35, 0.225), (2.50, 0.105), (2.57, 0.035)])   # from the middle of the back to the edge
SHEET = table([(0.49, 0.58), (0.70, 0.76), (0.92, 0.91), (1.12, 1.03), (1.38, 1.03), (1.62, 0.84), (1.88, 0.62), (2.20, 0.365), (2.59, 0.045)])
PIECES = ((0.49, 0.70, 0.92), (0.92, 1.12), (1.12, 1.38), (1.38, 1.62), (1.62, 1.88), (1.88, 2.20, 2.59))
OVERLAP = 0.03
FRONT, BACK = PIECES[0][0], PIECES[-1][-1]


def hinge_point(z):
    w, top, _, widest = MANTLE(z)
    return np.array([w * 0.95, widest + (top - widest) * 0.30, z])


def fin_point(z, share):
    """From just inside the mantle (0) to the edge of the sheet (1)."""
    root = hinge_point(z)
    inner = root[0] * 0.86
    x = inner + share * (max(SHEET(z)[0], inner + 0.01) - inner)
    q = max(x - root[0], 0)
    lift = 0.10 * q - 0.30 * q * q + 0.10 * min(q / 0.5, 1) * np.sin(2 * np.pi * (z - 0.55) / 1.7)
    return np.array([x, root[1] + lift - 0.25 * max(root[0] - x, 0), z])


def add_fin(mesh, piece, side, far=False):
    a, *between, c = PIECES[piece]
    columns = [max(a - OVERLAP, FRONT), *between, min(c + OVERLAP, BACK)]
    shares = (0.0, 0.5, 1.0) if not far else (0.0, 1.0)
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
    start, end = hinge_point(a), hinge_point(min(c, 2.56))
    hinge = unit((end - start) * (1, 0, 1))
    return hinge_point((a + c) / 2), hinge, np.array([hinge[2], 0, -hinge[0]]), c - a


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel.

HEAD_AT = (-0.50, -0.68, -0.90, -1.08, -1.20)
HEAD = table([
    (-1.20, 0.205, 0.565, 0.185, 0.39),
    (-1.08, 0.255, 0.625, 0.140, 0.39),
    (-0.90, 0.292, 0.662, 0.118, 0.385),
    (-0.68, 0.262, 0.655, 0.135, 0.39),
    (-0.50, 0.240, 0.620, 0.170, 0.40),
])
HEAD_TURNS = (0, 36, 72, 108, 144, 180)
EYE, EYE_AXIS = np.array([0.245, 0.340, -0.885]), unit((1, -0.04, -0.10))
DOME = ((0.0, 0.190, 0.165), (0.085, 0.142, 0.124))  # out along the axis, radius along the head and upright
BULGE = 0.115                                        # how far out the middle of the eye lies


def add_head(mesh, far=False):
    stations = HEAD_AT if not far else (-0.55, -0.90, -1.15)
    turns = HEAD_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [oval(z, *HEAD(z), turns, 0.9) for z in stations]
    down = np.abs(np.concatenate([turns[:0:-1], turns])) / 180
    add_tube(mesh, rings, stations, len(turns) - 1, "head", lambda i, k, arc: (stations[i], arc, down[k]), far)
    if not far:
        ring = rings[-1]
        centre = np.array([0, 0.385, HEAD_AT[-1] - 0.03])
        for k in range(0, 10, 2):
            points = [centre, ring[k], ring[k + 1], ring[k + 2]]
            mesh.add(points, [(p[0] * DENSITY, -p[1] * DENSITY) for p in points], outward=(0, 0, -1), island="mouth", attrs=[(p[0], p[1] - 0.385) for p in points])


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1.0]) + EYE_AXIS * EYE_AXIS[2])
    up = np.cross(ahead, EYE_AXIS)
    up *= np.sign(up[1])
    turns = np.radians(np.arange(8) * 45 + 22.5)
    rings = [[EYE + (out - 0.04 * far) * EYE_AXIS + a * np.cos(t) * ahead + b * np.sin(t) * up for t in turns] for out, a, b in DOME]
    reach = (0.235, 0.135)  # on the texture the slope lies flat around the eye
    flip = np.array([side, 1, 1])
    spot = lambda r, k: (reach[r] * np.cos(turns[k]), reach[r] * np.sin(turns[k]))
    if not far:
        for k in range(8):
            m = (k + 1) % 8
            corners = [(0, k), (0, m), (1, m), (1, k)]
            mesh.add([rings[i][j] * flip for i, j in corners], [(-spot(i, j)[0] * DENSITY, -spot(i, j)[1] * DENSITY) for i, j in corners],
                     inside=(EYE - 0.1 * EYE_AXIS) * flip, island="lid", attrs=[(*spot(i, j), rings[i][j][2], rings[i][j][1]) for i, j in corners], mirrored=side == -1)
    _, a, b = DOME[1]
    place = lambda c, s: (-c * a * EYE_DENSITY, -s * b * EYE_DENSITY)
    centre = EYE + (BULGE - 0.04 * far) * EYE_AXIS
    for k in range(0, 8, 2):
        points = [centre] + [rings[1][(k + j) % 8] for j in range(3)]
        spots = [(0, 0)] + [(np.cos(turns[(k + j) % 8]), np.sin(turns[(k + j) % 8])) for j in range(3)]
        mesh.add([p * flip for p in points], [place(*s) for s in spots], outward=EYE_AXIS * flip, island="eye", attrs=spots, mirrored=far or side == -1)


FUNNEL = ((-0.46, 0.165, 0.125, 0.085), (-0.86, 0.128, 0.062, 0.050))  # z, height, half width, half height


def add_funnel(mesh, far=False):
    turns = np.radians(np.linspace(-90, 270, 4 if far else 7))
    rings = [np.stack([a * np.cos(turns), y + b * np.sin(turns), np.full(len(turns), z)], axis=1) for z, y, a, b in FUNNEL]
    add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(turns) - 1) / 2, "funnel", lambda i, k, arc: (rings[i][k][2], arc), far, flat=True)
    if not far:
        ring = rings[-1] * (0.98, 1, 1) + (0, 0, 0.02)
        for four in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add([ring[k] for k in four], [(4 * (n in (1, 2)), 4 * (n > 1)) for n in range(4)], outward=(0, 0, -1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Arms: sectors of a bundle, whose middle, half width and heights above and below the middle change to the front.

BUNDLE = table([
    (-2.56, 0.355, 0.030, 0.026, 0.030),
    (-2.28, 0.365, 0.098, 0.084, 0.102),
    (-1.95, 0.378, 0.178, 0.150, 0.186),
    (-1.52, 0.388, 0.238, 0.206, 0.242),
    (-1.06, 0.388, 0.242, 0.216, 0.232),
])
BASE_AT, TIP_AT = (-1.06, -1.52), (-1.52, -2.02)
SETBACK = 0.07      # the tip reaches back into the arm by this much, which closes the joint when it bends
ARMS = {            # from the middle of the top round to the middle of the belly: points of the outside (degrees, share of the bundle), tip
    1: (((0, 0.95), (20, 1.05), (40, 0.94)), -2.36),
    2: (((40, 0.94), (58, 1.05), (76, 0.94)), -2.47),
    3: (((76, 0.94), (97, 1.07), (119, 0.94)), -2.56),
    4: (((119, 0.94), (146, 1.07), (180, 0.95)), -2.46),
}
HOLLOW = 0.36


def sector(z, degrees, share):
    y, w, above, below = BUNDLE(z)
    t = np.radians(degrees)
    return np.array([w * share * np.sin(t), y + share * np.cos(t) * (above if np.cos(t) > 0 else below), z])


def arm_middle(arm):
    outside, _ = ARMS[arm]
    return (outside[0][0] + outside[-1][0]) / 2


def arm_ring(arm, z, slim=1.0):
    outside, _ = ARMS[arm]
    middle = arm_middle(arm)
    inner = sector(z, middle, HOLLOW)
    apart = np.interp(z, (-2.4, -2.0), (0.90, 1.0))  # the arms part a little towards their tips
    ring = np.array([inner] + [sector(z, middle + (t - middle) * apart, r) for t, r in outside] + [inner])
    return ring.mean(axis=0) + (ring - ring.mean(axis=0)) * (slim, slim, 1)


def add_arm(base, tip, arm, side, far=False):
    outside, end = ARMS[arm]
    point = np.array([sector(end, arm_middle(arm), 0.6)] * 5)
    first = [arm_ring(arm, z) for z in BASE_AT]
    second = [arm_ring(arm, TIP_AT[0] + SETBACK, 0.97)] + ([] if far else [arm_ring(arm, TIP_AT[1])]) + [point]
    pick = [0, 1, 3, 4] if far else list(range(5))
    down = np.array([arm_middle(arm)] + [t for t, _ in outside] + [arm_middle(arm)])[pick] / 180
    for mesh, rings in ((base, first), (tip, second)):
        rings = [ring[pick] for ring in rings]

        def attrs(i, k, arc, rings=rings):
            half = np.linalg.norm(np.diff(rings[i][1:-1], axis=0), axis=1).sum() / 2
            return rings[i][k][2], arc, max(half, 0.004), down[k]
        # the ends of the unrolled skin are the edge inside the bundle, its middle is the middle of the outside
        add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(pick) - 1) / 2, f"arm_{arm}", attrs, far, sides=(side,), flat=True)


# Tentacles, as they are when shot out: distance from the root, half width, half height. In the model they are shrunk.
TENTACLE = ((0.0, 0.040, 0.040), (2.30, 0.028, 0.028), (2.55, 0.072, 0.040), (3.00, 0.006, 0.006))
STRETCH = np.array([2.8, 2.8, 3.8])
TENTACLE_ROOT = np.array([0.024, 0.385, -1.15])


def add_tentacle(mesh, side, far=False):
    turns = np.radians((45, 135, 225, 315, 405)) if not far else np.radians((90, 210, 330, 450))
    parts = TENTACLE if not far else (TENTACLE[0], TENTACLE[2], TENTACLE[3])
    for (d, a, b), (e, c, f) in zip(parts, parts[1:]):
        for k in range(len(turns) - 1):
            corners = [(d, a, b, k), (e, c, f, k), (e, c, f, k + 1), (d, a, b, k + 1)]
            points = [(TENTACLE_ROOT + np.array([w * 1.41 * np.cos(turns[j]), h * 1.41 * np.sin(turns[j]), -along]) / STRETCH) * (side, 1, 1) for along, w, h, j in corners]
            mesh.add(points, [(along * TENTACLE_DENSITY, 5 * j) for along, _, _, j in corners], inside=(TENTACLE_ROOT - (0, 0, (d + e) / 2 / STRETCH[2])) * (side, 1, 1),
                     island="tentacle", attrs=[(along, j / (len(turns) - 1)) for along, _, _, j in corners], mirrored=far or side == -1)


BODY = (0, 0.40, 0.70)
HEAD_PIVOT = (0, 0.39, -0.58)
FUNNEL_PIVOT = (0, 0.15, -0.52)
SIDES = ((1, "right"), (-1, "left"))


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
            base = model.bone(name, "head", sector(-1.10, arm_middle(arm), 0.70) * flip)
            tip = model.bone(f"{name}_tip", name, sector(TIP_AT[0] + 0.02, arm_middle(arm), 0.72) * flip)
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

DOT = np.array((126, 40, 42.0))
GOLD = np.array((236, 190, 122.0))
SILVER = np.array((222, 224, 222.0))
AMBER = np.array((212, 142, 102.0))


def specks(x, y, size, share, seed, radius=0.24):
    """Scattered small dots, 0..1."""
    x, y = x / size, y / size
    ix, iy = np.floor(x), np.floor(y)
    near = np.hypot(x - ix - 0.3 - 0.4 * cell_random(ix, iy, seed), y - iy - 0.3 - 0.4 * cell_random(ix, iy, seed + 1))
    radius = radius * (0.65 + 0.75 * cell_random(ix, iy, seed + 3))
    return (cell_random(ix, iy, seed + 2) < share) * step(radius + 0.10, radius - 0.06, near)


def dots(z, arc, seed):
    """The colour cells: many small ones and fewer large ones between them."""
    turned = (0.8 * z + 0.6 * arc, 0.8 * arc - 0.6 * z)  # or the grid they are made on would show
    return np.maximum(0.70 * specks(*turned, 0.058, 0.85, seed, 0.30), 0.9 * specks(*turned, 0.095, 0.55, seed + 5, 0.27))


def skin(z, arc, down, seed):
    """Pinkish red-brown on the back, paler down the sides, whitish below, all over with fine dots."""
    down = down + 0.05 * (noise(z * 3.1, arc * 5, seed + 1) - 0.5)
    colour = ramp(down, [0.0, 0.16, 0.36, 0.56, 0.74, 1.0], [(150, 72, 66), (180, 94, 84), (206, 124, 108), (226, 164, 148), (238, 202, 190), (242, 224, 216)])
    colour = mix(colour, (170, 74, 76), 0.30 * step(0.5, 0.85, noise(z * 2.3 + 4, arc * 4.5, seed + 2)) * step(0.7, 0.4, down))
    colour = mix(colour, GOLD, 0.26 * step(0.52, 0.80, noise(z * 2.0 + 11, arc * 8, seed + 3)) * step(0.08, 0.2, down) * step(0.62, 0.40, down))
    return mix(colour, DOT, dots(z, arc, seed) * np.interp(down, [0.0, 0.4, 0.65, 0.8, 1.0], [0.50, 0.52, 0.42, 0.20, 0.13]))


def paint_mantle(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 21)
    side = np.abs(arc)
    # a darker line along the middle of the back, where the pen shines through
    colour = mix(colour, (120, 46, 48), 0.40 * step(0.075, 0.02, side) * step(-0.75, -0.3, z))
    # golden spots in rows on either side of it
    colour = mix(colour, (244, 204, 130), 0.55 * specks(z, side - 0.03, 0.13, 0.55, 57, 0.17) * step(0.15, 0.19, side) * step(0.38, 0.32, side) * step(1.5, 0.9, z))
    # flames along the lower sides
    lick = noise(z / 0.42 + 0.8 * np.floor(side / 0.075), side / 0.0375, 63)
    colour = mix(colour, (176, 60, 58), 0.52 * step(0.56, 0.76, lick) * step(0.50, 0.57, down) * step(0.82, 0.74, down) * step(-0.55, -0.35, z) * step(2.1, 1.6, z))
    # shade under the root of the fins, a pale tip, and the bluish white edge around the neck
    colour = mix(colour, (134, 58, 56), 0.35 * step(0.05, 0.0, np.abs(down - 0.43)) * step(0.5, 0.7, z) * step(2.5, 2.2, z))
    x = np.sin(np.pi * down)
    edge = MANTLE_AT[0] + np.where(down < 0.5, -0.17 * (1 - x) ** 1.5, 0.10 * (1 - x))
    return mix(colour, (232, 208, 212), 0.75 * step(0.055, 0.015, z - edge))


def paint_head(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 121)
    colour = mix(colour, (146, 60, 60), 0.35 * step(0.30, 0.12, down))
    # greenish gold over the eyes, pale behind and below them
    gleam = step(0.20, 0.08, np.hypot(z + 0.85, (down - 0.27) * 1.1))
    colour = mix(colour, (206, 200, 128), 0.42 * gleam * (0.55 + 0.45 * noise(z * 12, arc * 12, 8)))
    colour = mix(colour, mix(skin(z, arc, down, 121), (176, 88, 80), 0.55 * step(0.75, 0.45, down)), step(-0.94, -1.06, z))  # as the arms it passes into
    colour = mix(colour, (236, 214, 212), 0.55 * step(-0.80, -0.70, z) * step(0.35, 0.60, down))
    return mix(colour, (112, 50, 54), 0.45 * step(-0.68, -0.60, z))


def paint_lid(attrs):
    a, b, z, y = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = skin(z, y + 0.3 * a, 0.50 - 1.3 * b, 131)
    ring = step(0.215, 0.165, radius)
    shine = ramp(b, [-0.15, 0.0, 0.06, 0.15], [(236, 226, 224), (206, 206, 206), (178, 204, 168), (224, 206, 124)])
    colour = mix(colour, shine, 0.80 * ring)
    return mix(colour, (112, 84, 92), 0.55 * step(0.150, 0.135, radius))


def paint_eye(attrs):
    """Silver, with a large round pupil into which the upper edge sinks a little."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, -0.2, 0.5, 1.0], [(248, 248, 246), (238, 242, 242), (214, 224, 226), (188, 198, 192)])
    colour = mix(colour, (176, 196, 160), 0.45 * step(0.55, 0.95, radius) * step(0.1, 0.5, b))
    pupil = np.hypot(a / 1.10, b + 0.02) + 0.12 * step(0.22, 0.0, np.abs(a)) * (b > 0)
    colour = mix(colour, (96, 100, 110), 0.8 * step(0.62, 0.55, pupil))
    colour = mix(colour, (18, 15, 22), step(0.54, 0.48, pupil))
    colour = mix(colour, (120, 138, 150), 0.55 * step(0.16, 0.08, np.hypot(a - 0.18, b - 0.20)))
    return mix(colour, (104, 82, 92), 0.85 * step(0.86, 0.93, radius))


def paint_arm(attrs, arm):
    z, v, half, down = (attrs[..., i] for i in range(4))
    share = v / half
    s = -z
    colour = skin(z, v + arm, 0.06 + 0.86 * down, 200 + 10 * arm)
    colour = mix(colour, (214, 164, 170), 0.35 * step(1.7, 2.35, s))                       # violet white to the tips
    colour = mix(colour, (140, 52, 56), 0.50 * step(0.34, 0.10, np.abs(share + 0.1)) * step(1.05, 1.25, s) * step(0.95, 0.5, down))
    colour = mix(colour, (240, 214, 206), 0.40 * step(0.74, 0.95, np.abs(share)))           # their edges are pale
    # the edge of the suckers shows as a row of dots between the arms
    if arm in (2, 3):
        rim = step(0.026, 0.010, np.abs(share + 0.86) * half) * step(1.25, 1.5, s) * step(2.3, 2.1, s)
        beads = np.floor(s * DENSITY / 2) % 2
        colour = mix(colour, (250, 226, 196), 0.45 * rim * beads)
        colour = mix(colour, (150, 72, 72), 0.40 * rim * (1 - beads))
    inner = np.broadcast_to(np.array((234, 206, 200.0)), colour.shape)
    across = (np.abs(v) - half) / 0.055
    sucker = np.hypot((across % 1) - 0.5, ((s / 0.062 + 0.5 * np.floor(across)) % 1) - 0.5)
    inner = mix(inner, (250, 240, 228), 0.8 * step(0.42, 0.30, sucker))
    inner = mix(inner, (198, 146, 142), 0.45 * step(0.20, 0.10, sucker))
    inner = mix(inner, (206, 128, 118) if arm < 4 else (232, 194, 184), 0.8 * step(0.050, 0.020, np.abs(v) - half))  # or white would flash between the closed arms
    return np.where((np.abs(share) < 1.04)[..., None], colour, inner)


def paint_fin(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    root = np.interp(z, MANTLE_ROWS[:, 0], MANTLE_ROWS[:, 1]) * 0.95
    span = SPAN(z)[0]
    share = np.clip((x - root) / np.maximum(span - root, 0.03), 0, 1)
    colour = ramp(share, [0.0, 0.18, 0.55, 1.0], [(196, 108, 94), (206, 126, 102), AMBER, (220, 154, 110)])
    colour = mix(colour, (178, 90, 68), 0.28 * step(0.45, 0.8, noise(z * 3, x * 5, 71)))
    colour = mix(colour, (232, 168, 116), 0.25 * step(0.5, 0.8, noise(z * 4 + 7, x * 4, 72)))
    colour = mix(colour, DOT, 0.38 * dots(z, x, 75))
    return mix(colour, (240, 188, 136), 0.75 * step(0.035, 0.020, edge_distance(z, x)))


def edge_distance(z, x):
    """How far a point lies inside the outline of the fin."""
    places = np.linspace(0.52, 2.57, 206)
    ys, xs = SPAN(places)[0], places
    near = np.full(z.shape, np.inf)
    for (za, xa), (zb, xb) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        near = np.minimum(near, paintkit.segment_distance(z, x, (za, xa), (zb, xb))[0])
    return near


def fin_alpha(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    return (x <= SPAN(z)[0]) & (z > 0.52) & (z < 2.575)


def paint_funnel(attrs):
    z, arc = attrs[..., 0], attrs[..., 1]
    return mix(skin(z, arc, np.full(z.shape, 0.9), 75), (206, 164, 158), 0.6 * step(-0.80, -0.85, z))


def paint_mouth(attrs):
    return ramp(np.hypot(attrs[..., 0], attrs[..., 1]), [0.025, 0.04, 0.06, 0.10, 0.2], [(40, 24, 24), (78, 44, 40), (236, 206, 198), (212, 160, 152), (168, 96, 92)])


def paint_tentacle(attrs):
    along, turn = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((240, 218, 210.0)), (*along.shape, 3)), (220, 164, 156), 0.8 * noise(along * 6, turn * 8, 3))
    club = (along > 2.42) * (along < 2.95)
    sucker = np.hypot((along / 0.10) % 1 - 0.5, (turn * 8) % 1 - 0.5)
    colour = mix(colour, (196, 122, 116), 0.45 * club)
    return mix(colour, (252, 244, 234), club * step(0.45, 0.30, sucker))


def paint_rim(attrs):
    y, inward = attrs[..., 0], attrs[..., 1]
    return mix(ramp(y, [0.2, 0.5], [(226, 204, 200), (198, 140, 136)]), (96, 46, 50), step(0.05, 0.5, inward))


PAINTERS = {"mantle": paint_mantle, "head": paint_head, "lid": paint_lid, "eye": paint_eye, "fin": paint_fin, "funnel": paint_funnel, "mouth": paint_mouth,
            "tentacle": paint_tentacle, "rim": paint_rim, **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in ARMS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = HOLE
    colour[y - 1:y + 6, x - 1:x + 6], alpha[y - 1:y + 6, x - 1:x + 6] = (64, 34, 38), True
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
        assert uvs.min() >= 0 and uvs.max() <= WIDTH, f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"
    at = np.linspace(0.52, 2.57, 300)
    assert (SHEET(at)[0] >= SPAN(at)[0]).all(), f"the fin is wider than its sheet at {at[SHEET(at)[0] < SPAN(at)[0]]}"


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


def pulse(clip, size):
    """`size(phase)` scales the mantle across; the head hangs on it and is scaled back."""
    clip.track("body", "scale", size)
    clip.track("head", "scale", lambda phase: [1 / v for v in size(phase)])


def animations():
    sine = animkit.sine
    late = lambda arm, side: 85 * arm + (0 if side == 1 else 130)  # no two arms are in step
    clips = {}

    def common(clip, root=(0, 0, 0)):
        clip.hold("root", "rotation", root)
        for _, word in SIDES:
            clip.hold(f"tentacle_{word}", "rotation", (0, 0, 0))
            clip.hold(f"tentacle_{word}", "scale", (0.4, 0.4, 0.4))  # even with the arms spread they are not seen

    idle = animkit.Clip(3.0, 24)
    common(idle)
    pulse(idle, lambda p: (1 + 0.018 * sine(p, 2), 1 + 0.018 * sine(p, 2), 1))
    idle.track("body", "position", lambda p: (0, 0.025 * sine(p, 1), 0))
    idle.rotate("body", lambda p: (1.0 * sine(p, 1, 70), 0, 0))
    idle.rotate("head", lambda p: (-1.0 * sine(p, 1, 70), 0, 0))
    idle.rotate("funnel", lambda p: (4 * sine(p, 2, 40), 0, 0))
    move_fins(idle, lambda p, s, side: 2 + 10 * sine(p, 2, 210 * s + 6 * side))
    move_arms(idle, lambda p, arm, side: ((0.4 + 0.5 * sine(p, 1, late(arm, side)), 0, 0), (1.0 + 1.6 * sine(p, 1, late(arm, side) + 50), 1.2 * sine(p, 1, late(arm, side)), 0)))
    clips["idle"] = idle

    swim = animkit.Clip(1.5, 24)
    common(swim)
    pulse(swim, lambda p: (1 + 0.02 * sine(p, 1), 1 + 0.02 * sine(p, 1), 1))
    swim.track("body", "position", lambda p: (0, 0.015 * sine(p, 1), 0))
    swim.rotate("body", lambda p: (0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("head", lambda p: (-0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("funnel", lambda p: (5 * sine(p, 1, 40), 0, 0))
    move_fins(swim, lambda p, s, side: 1 + 15 * sine(p, 2, 200 * s))
    move_arms(swim, lambda p, arm, side: ((-0.4, 0, 0), (-0.6 + 0.7 * sine(p, 1, late(arm, side)), 0.8 * sine(p, 1, 60), 0)))
    clips["swim"] = swim

    # Hunting: the fins only steer, the arms point at the prey.
    dart = animkit.Clip(0.6, 12)
    common(dart)
    pulse(dart, lambda p: (0.97 + 0.015 * sine(p, 1), 0.97 + 0.015 * sine(p, 1), 1.01))
    dart.hold("body", "position", (0, 0, 0))
    dart.rotate("body", lambda p: (0.5 * sine(p, 1), 0, 0))
    dart.hold("head", "rotation", (0, 0, 0))
    dart.hold("funnel", "rotation", (0, 0, 0))
    move_fins(dart, lambda p, s, side: -52 + 4 * sine(p, 1, 200 * s), 0.8)
    move_arms(dart, lambda p, arm, side: ((-0.5, 0.5, 0), (-0.4 + 0.4 * sine(p, 1, late(arm, side)), 0.5, 0)))
    clips["dart"] = dart

    # Fleeing: hind end first. The mantle is pressed together at once and fills more slowly.
    jet = animkit.Clip(1.0, 36)
    common(jet, (0, 180, 0))
    beat = lambda p: np.interp(p * 3 % 1, (0, 0.35, 1), (0, 1, 0))
    squeeze = lambda p: beat(p) ** 2 * (3 - 2 * beat(p))
    pulse(jet, lambda p: (1.02 - 0.11 * squeeze(p), 1.02 - 0.11 * squeeze(p), 1 + 0.015 * squeeze(p)))
    jet.track("body", "position", lambda p: (0, 0, -0.05 * squeeze(p)))
    jet.hold("body", "rotation", (0, 0, 0))
    jet.hold("head", "rotation", (0, 0, 0))
    jet.rotate("funnel", lambda p: (4 * squeeze(p), 0, 0))
    move_fins(jet, lambda p, s, side: -66 + 4 * s, 0.5)
    for side, word in SIDES:  # just outside the skin, into which they would dip here and there
        for piece, out in enumerate((0.02, 0.02, 0.02, 0.012, 0, 0)):
            jet.hold(f"fin_{word}_{piece + 1}", "position", (-out * side, 0, 0))
    move_arms(jet, lambda p, arm, side: ((-0.5 - 0.3 * squeeze(p), 0, 0), (-0.3 + 0.7 * sine(p, 3, 60 + 12 * arm), 1.2 * sine(p, 1, 40 * arm), 0)))
    clips["jet"] = jet

    # Played on top of the others while it strikes. The arms open like a flower, the tentacles shoot out between them.
    gape = animkit.Clip(1.0, 4)
    move_arms(gape, lambda p, arm, side: ((21, 0, 0), (7, 0, 0)))
    for side, word in SIDES:
        gape.hold(f"tentacle_{word}", "scale", STRETCH)
        gape.hold(f"tentacle_{word}", "rotation", angles(about(UP, side * -0.6)))
    clips["gape"] = gape

    # Out of water nothing holds it up: it flattens, the fins and the arms sink to the ground, and only these still curl.
    settled = {1: (0, -4, 4), 2: (0, -5, 10), 3: (0, -1, 14), 4: (0, 1, 7)}
    drooped = {1: (0, -5, 3), 2: (0, -3, 8), 3: (0, 1, 12), 4: (0, 4, 8)}
    flop = animkit.Clip(2.4, 24)
    common(flop)
    pulse(flop, lambda p: (1.10 + 0.025 * sine(p, 2), 0.84 + 0.04 * sine(p, 2), 1))
    flop.track("body", "position", lambda p: (0, -0.115 + 0.013 * sine(p, 2), 0))
    flop.rotate("body", lambda p: (0, 1.5 * sine(p, 1), 0))
    flop.rotate("head", lambda p: (0, 3 * sine(p, 1, 60), 0))
    flop.rotate("funnel", lambda p: (-6 + 4 * sine(p, 2, 40), 0, 0))
    move_fins(flop, lambda p, s, side: -27 + 10 * s + 3 * sine(p, 1, 200 * s + 40 * side))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", squid.json(bounds=(1, 0.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(squid) if args.layout else paint(squid)))
    check_layout(squid)
