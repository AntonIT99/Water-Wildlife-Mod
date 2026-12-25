"""Bigfin reef squid (Sepioteuthis lessoniana): model, texture and animations.

    python tools/species/bigfin_reef_squid.py            writes the three asset files
    python tools/species/bigfin_reef_squid.py --layout   writes a texture that shows the layout instead

An adult with a mantle of 24 cm at real size, 16 units to the block, so 3.84 units of mantle and 3.0 of head and arms ahead of it. It lies
along Z as european_squid.py does, with the middle of the whole animal at z = 0, and has the same bones and clips.

The mantle is a stout barrel with a blunt end. The large fins run along nearly all of it, widen steadily to two thirds of the way and meet
behind it in a round tail. Each is cut into nine pieces across, so that waves can run along it. The heavy arms are sectors of one
bundle; in the hollow between them lie the two feeding tentacles, a fraction as long as they are when they shoot out.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "bigfin_reef_squid"
WIDTH, HEIGHT = 512, 256
DENSITY = 56             # texels per unit: a texel is about 1 mm of squid
EYE_DENSITY = 80
TENTACLE_DENSITY = 40    # when it is shot out
CORNER = {"mantle": (3, 3), "fin": (239, 3), "head": (438, 84), "arm_1": (239, 84), "arm_2": (239, 124), "arm_3": (239, 164), "arm_4": (3, 206),
          "tentacle": (118, 212), "rim": (118, 236), "lid": (366, 84), "eye": (366, 132), "funnel": (366, 170), "mouth": (450, 3)}
HOLE = (462, 60)        # a dark patch for the opening of the funnel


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
    (-0.42, 0.500, 1.245, 0.285, 0.76),
    (0.15, 0.555, 1.300, 0.225, 0.76),
    (1.00, 0.585, 1.320, 0.200, 0.76),
    (1.80, 0.545, 1.285, 0.235, 0.76),
    (2.42, 0.465, 1.205, 0.315, 0.765),
    (2.92, 0.350, 1.090, 0.435, 0.77),
    (3.24, 0.215, 0.965, 0.580, 0.775),
    (3.42, 0.0, 0.78, 0.78, 0.78),
])
MANTLE_AT = MANTLE_ROWS[:, 0]
MANTLE = table(MANTLE_ROWS)
MANTLE_TURNS = (0, 27, 52, 77, 103, 129, 154, 180)
LOBE = 0.20              # how far the front edge reaches forward over the neck


def mantle_ring(z, turns=MANTLE_TURNS):
    ring = oval(z, *MANTLE(z), turns)
    if z == MANTLE_AT[0]:
        # The front edge is drawn out to a lobe over the neck; that of the belly is cut out for the funnel.
        x = np.abs(ring[:, 0]) / ring[:, 0].max()
        ring[:, 2] += np.where(ring[:, 1] > MANTLE(z)[3], -LOBE * (1 - x) ** 1.5, 0.15 * (1 - x))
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
        outer, inner = rings[0], oval(HEAD_AT[0], *HEAD(HEAD_AT[0]), turns) * (0.97, 1, 1)
        for k in range(len(outer) - 1):
            uvs = [(k * 4, 0), (k * 4 + 4, 0), (k * 4 + 4, 8), (k * 4, 8)]
            mesh.add([outer[k], outer[k + 1], inner[k + 1], inner[k]], uvs, outward=(0, 0, -1), island="rim", attrs=[(outer[k][1], v / 8) for _, v in uvs])


# ---------------------------------------------------------------------------------------------
# Fins: together a broad oval. The sheet is a little larger than the fin, whose outline the texture cuts out.

SPAN = table([(-0.15, 0.50), (-0.10, 0.60), (0.0, 0.675), (0.2, 0.775), (0.5, 0.890), (0.9, 1.035), (1.3, 1.180), (1.7, 1.300), (2.0, 1.355), (2.3, 1.355),
              (2.55, 1.290), (2.8, 1.145), (3.05, 0.925), (3.25, 0.690), (3.40, 0.440), (3.47, 0.240), (3.50, 0.04)])   # from the middle of the back to the edge
SHEET = table([(-0.18, 0.66), (0.30, 0.87), (0.75, 1.01), (1.20, 1.18), (1.62, 1.31), (2.00, 1.40), (2.35, 1.40), (2.70, 1.25), (3.08, 0.935), (3.52, 0.33)])
CUTS = (-0.18, 0.30, 0.75, 1.20, 1.62, 2.00, 2.35, 2.70, 3.08, 3.52)
PIECES = tuple(zip(CUTS, CUTS[1:]))
OVERLAP = 0.03
FRONT, BACK = PIECES[0][0], PIECES[-1][-1]


def hinge_point(z):
    w, top, _, widest = MANTLE(z)
    return np.array([w * 0.95, widest + (top - widest) * 0.32, z])


def fin_point(z, share):
    """From just inside the mantle (0) to the edge of the sheet (1)."""
    root = hinge_point(z)
    inner = root[0] * 0.88 * np.interp(z, (2.8, 3.08), (1, 0))  # behind the mantle the two fins meet
    x = inner + share * (max(SHEET(z)[0], inner + 0.01) - inner)
    q = max(x - root[0], 0)
    lift = 0.10 * q - 0.20 * q * q + 0.12 * min(q / 0.6, 1) * np.sin(2 * np.pi * (z - 0.3) / 2.5)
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
    start, end = hinge_point(a), hinge_point(min(c, 3.42))
    hinge = unit((end - start) * (1, 0, 1))
    return hinge_point((a + c) / 2), hinge, np.array([hinge[2], 0, -hinge[0]]), c - a


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel.

HEAD_AT = (-0.24, -0.58, -0.95, -1.28, -1.52)
HEAD = table([
    (-1.52, 0.325, 0.985, 0.425, 0.72),
    (-1.28, 0.415, 1.115, 0.325, 0.72),
    (-0.95, 0.465, 1.195, 0.280, 0.73),
    (-0.58, 0.450, 1.195, 0.285, 0.74),
    (-0.24, 0.400, 1.100, 0.370, 0.76),
])
HEAD_TURNS = (0, 36, 72, 108, 144, 180)
EYE, EYE_AXIS = np.array([0.415, 0.655, -0.86]), unit((1, -0.02, -0.10))
DOME = ((0.0, 0.345, 0.310), (0.115, 0.245, 0.225))  # out along the axis, radius along the head and upright
BULGE = 0.165                                        # how far out the middle of the eye lies


def add_head(mesh, far=False):
    stations = HEAD_AT if not far else (-0.30, -0.95, -1.50)
    turns = HEAD_TURNS if not far else (0, 45, 90, 135, 180)
    rings = [oval(z, *HEAD(z), turns, 0.9) for z in stations]
    down = np.abs(np.concatenate([turns[:0:-1], turns])) / 180
    add_tube(mesh, rings, stations, len(turns) - 1, "head", lambda i, k, arc: (stations[i], arc, down[k]), far)
    if not far:
        ring = rings[-1]
        centre = np.array([0, 0.72, HEAD_AT[-1] - 0.03])
        for k in range(0, 10, 2):
            points = [centre, ring[k], ring[k + 1], ring[k + 2]]
            mesh.add(points, [(p[0] * DENSITY, -p[1] * DENSITY) for p in points], outward=(0, 0, -1), island="mouth", attrs=[(p[0], p[1] - 0.72) for p in points])


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1.0]) + EYE_AXIS * EYE_AXIS[2])
    up = np.cross(ahead, EYE_AXIS)
    up *= np.sign(up[1])
    turns = np.radians(np.arange(8) * 45 + 22.5)
    rings = [[EYE + (out - 0.055 * far) * EYE_AXIS + a * np.cos(t) * ahead + b * np.sin(t) * up for t in turns] for out, a, b in DOME]
    reach = (0.420, 0.235)  # on the texture the slope lies flat around the eye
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
    centre = EYE + (BULGE - 0.055 * far) * EYE_AXIS
    for k in range(0, 8, 2):
        points = [centre] + [rings[1][(k + j) % 8] for j in range(3)]
        spots = [(0, 0)] + [(np.cos(turns[(k + j) % 8]), np.sin(turns[(k + j) % 8])) for j in range(3)]
        mesh.add([p * flip for p in points], [place(*s) for s in spots], outward=EYE_AXIS * flip, island="eye", attrs=spots, mirrored=far or side == -1)


FUNNEL = ((-0.30, 0.395, 0.200, 0.130), (-1.00, 0.285, 0.115, 0.075))  # z, height, half width, half height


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
    (-3.42, 0.600, 0.075, 0.065, 0.075),
    (-3.05, 0.625, 0.185, 0.150, 0.185),
    (-2.60, 0.655, 0.275, 0.225, 0.275),
    (-2.05, 0.690, 0.350, 0.280, 0.325),
    (-1.36, 0.720, 0.345, 0.300, 0.300),
])
BASE_AT, JOINT = (-1.36, -2.05), -2.05
ON = (0.42, 0.82)   # where on the way from the joint to the end the tip has its rings
SETBACK = 0.10      # the tip reaches back into the arm by this much, which closes the joint when it bends
ARMS = {            # from the middle of the top round to the middle of the belly: points of the outside (degrees, share of the bundle), tip
    1: (((0, 0.95), (19, 1.05), (37, 0.94)), -2.95),
    2: (((37, 0.94), (55, 1.05), (72, 0.94)), -3.14),
    3: (((72, 0.94), (96, 1.08), (120, 0.94)), -3.42),
    4: (((120, 0.94), (147, 1.07), (180, 0.95)), -3.30),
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
    apart = np.interp(z, (-3.2, -2.4), (0.88, 1.0))  # the arms part a little towards their tips
    ring = np.array([inner] + [sector(z, middle + (t - middle) * apart, r) for t, r in outside] + [inner])
    return ring.mean(axis=0) + (ring - ring.mean(axis=0)) * (slim, slim, 1)


def add_arm(base, tip, arm, side, far=False):
    outside, end = ARMS[arm]
    point = np.array([sector(end, arm_middle(arm), 0.6)] * 5)
    first = [arm_ring(arm, z) for z in BASE_AT]
    on = [arm_ring(arm, JOINT + share * (end - JOINT), slim) for share, slim in zip(ON, (0.97, 0.74))]
    second = [arm_ring(arm, JOINT + SETBACK, 0.97)] + (on[1:] if far else on) + [point]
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
TENTACLE = ((0.0, 0.055, 0.055), (3.10, 0.038, 0.038), (3.45, 0.100, 0.055), (4.10, 0.008, 0.008))
STRETCH = np.array([2.8, 2.8, 3.8])
TENTACLE_ROOT = np.array([0.036, 0.71, -1.46])


def add_tentacle(mesh, side, far=False):
    turns = np.radians((45, 135, 225, 315, 405)) if not far else np.radians((90, 210, 330, 450))
    parts = TENTACLE if not far else (TENTACLE[0], TENTACLE[2])
    for (d, a, b), (e, c, f) in zip(parts, parts[1:]):
        for k in range(len(turns) - 1):
            corners = [(d, a, b, k), (e, c, f, k), (e, c, f, k + 1), (d, a, b, k + 1)]
            points = [(TENTACLE_ROOT + np.array([w * 1.41 * np.cos(turns[j]), h * 1.41 * np.sin(turns[j]), -along]) / STRETCH) * (side, 1, 1) for along, w, h, j in corners]
            mesh.add(points, [(along * TENTACLE_DENSITY, 5 * j) for along, _, _, j in corners], inside=(TENTACLE_ROOT - (0, 0, (d + e) / 2 / STRETCH[2])) * (side, 1, 1),
                     island="tentacle", attrs=[(along, j / (len(turns) - 1)) for along, _, _, j in corners], mirrored=far or side == -1)


BODY = (0, 0.76, 1.10)
HEAD_PIVOT = (0, 0.74, -0.36)
FUNNEL_PIVOT = (0, 0.37, -0.40)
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
            base = model.bone(name, "head", sector(-1.42, arm_middle(arm), 0.70) * flip)
            tip = model.bone(f"{name}_tip", name, sector(JOINT + 0.03, arm_middle(arm), 0.72) * flip)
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


DOT = np.array((112, 46, 30.0))
RUST = np.array((142, 62, 36.0))
GOLD = np.array((226, 176, 84.0))
SHEEN = np.array((112, 196, 196.0))
SPOT = np.array((246, 240, 222.0))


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
    """Golden brown on the back, creamy down the sides, nearly white below, all over with fine red-brown dots."""
    down = down + 0.06 * (noise(z * 2.4, arc * 4, seed + 1) - 0.5)
    colour = ramp(down, [0.0, 0.16, 0.34, 0.50, 0.68, 1.0], [(172, 124, 78), (192, 146, 94), (216, 178, 126), (240, 214, 172), (249, 232, 204), (250, 240, 222)])
    colour = mix(colour, GOLD, 0.35 * step(0.48, 0.80, noise(z * 1.7 + 11, arc * 3.5, seed + 3)) * step(0.80, 0.50, down))
    return mix(colour, DOT, dots(z, arc, seed) * np.interp(down, [0.0, 0.4, 0.65, 0.8, 1.0], [0.48, 0.44, 0.32, 0.18, 0.10]))


BARS = ((0.02, 0.17), (0.88, 0.22), (1.72, 0.22), (2.50, 0.19))  # middle and half width of the bars across the mantle


def bars(z, arc, seed):
    """Broad cross bars with a ragged edge, 0..1."""
    wander = 0.16 * (noise(arc * 2.2, z * 1.3, seed) - 0.5) + 0.12 * (noise(arc * 7, z * 7, seed + 1) - 0.5)
    return np.max([step(half + 0.08, half - 0.08, np.abs(z + wander - at)) for at, half in BARS], axis=0)


def white_spots(z, arc):
    """Small spots, a little longer than wide, scattered evenly but in no grid."""
    row = np.floor(z / 0.15)
    across = arc / 0.18 + 0.5 * (row % 2) + 0.3 * cell_random(row, np.zeros_like(row), 9)
    column = np.floor(across)
    dz = (z / 0.15 - row - 0.5 - 0.6 * (cell_random(row, column, 56) - 0.5)) * 0.15
    dv = (across - column - 0.5 - 0.6 * (cell_random(row, column, 57) - 0.5)) * 0.18
    size = 0.75 + 0.5 * cell_random(row, column, 59)
    return (cell_random(row, column, 58) < 0.74) * step(0.034, 0.014, np.hypot(dz * 0.75, dv) / size)


def paint_mantle(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 21)
    side = np.abs(arc)
    # the bars are strong on the back, fade at the root of the fins and come out once more low on the sides
    bar = bars(z, arc, 40) * np.interp(down, [0.0, 0.30, 0.42, 0.55, 0.72, 0.84], [0.46, 0.42, 0.26, 0.44, 0.34, 0.0])
    colour = mix(colour, RUST, bar * (0.72 + 0.28 * noise(z * 9, arc * 9, 44)))
    colour = mix(colour, DOT, 0.40 * bar * dots(z, arc, 33))
    # small white spots all over the back, in loose rows across
    colour = mix(colour, SPOT, 0.75 * white_spots(z, arc) * step(0.40, 0.33, down) * step(-0.38, -0.2, z) * step(3.2, 2.8, z))
    # the shining line along the root of the fins, with shade under it
    along = step(-0.15, 0.10, z) * step(3.35, 3.0, z)
    colour = mix(colour, RUST, 0.22 * step(0.055, 0.0, np.abs(down - 0.475)) * along)
    colour = mix(colour, SHEEN, 0.50 * step(0.020, 0.008, np.abs(down - 0.432)) * along * (0.6 + 0.4 * noise(z * 5, arc, 12)))
    x = np.sin(np.pi * down)
    edge = MANTLE_AT[0] + np.where(down < 0.5, -LOBE * (1 - x) ** 1.5, 0.15 * (1 - x))
    return mix(colour, (242, 230, 214), 0.75 * step(0.075, 0.025, z - edge))


def paint_head(attrs):
    z, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(z, arc, down, 121)
    colour = mix(colour, RUST, 0.25 * step(0.34, 0.12, down))
    # green and gold shine over the eyes
    gleam = step(0.17, 0.05, np.hypot((z + 0.86) * 0.42, (down - 0.27) * 1.3))
    colour = mix(colour, (96, 176, 142), 0.42 * gleam * (0.45 + 0.55 * noise(z * 10, arc * 10, 8)))
    colour = mix(colour, SPOT, 0.45 * specks(z, arc, 0.16, 0.5, 158, 0.17) * step(0.36, 0.28, down))
    passing = skin(z, arc, 0.10 + 0.72 * down, 121)                                        # as the arms it passes into
    colour = mix(colour, mix(passing, RUST, 0.10), step(-1.15, -1.45, z))
    colour = mix(colour, (244, 226, 200), 0.45 * step(-0.72, -0.55, z) * step(0.35, 0.60, down))
    return mix(colour, (120, 66, 44), 0.45 * step(-0.52, -0.40, z))


def paint_lid(attrs):
    a, b, z, y = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = skin(z, y + 0.3 * a, 0.52 - 0.9 * b, 131)
    ring = step(0.375, 0.290, radius)
    shine = ramp(b, [-0.24, -0.06, 0.05, 0.13, 0.24], [(238, 222, 200), (206, 220, 214), (108, 190, 196), (84, 178, 150), (196, 190, 92)])
    colour = mix(colour, shine, 0.85 * ring)
    return mix(colour, (110, 70, 52), 0.60 * step(0.268, 0.245, radius))


def paint_eye(attrs):
    """Silver blue, with a dark pupil into which the upper edge sinks as a lobe."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, -0.2, 0.5, 1.0], [(246, 250, 248), (226, 240, 242), (184, 218, 228), (134, 188, 202)])
    colour = mix(colour, (240, 246, 244), 0.55 * step(0.12, 0.0, np.abs(radius - 0.66)) * (b < 0.2))
    pupil = np.hypot(a / 1.25, (b + 0.04) / 0.90) + 0.75 * np.maximum(b - 0.12, 0) * step(0.42, 0.10, np.abs(a))
    colour = mix(colour, (74, 104, 122), 0.8 * step(0.60, 0.52, pupil))
    colour = mix(colour, (16, 16, 24), step(0.51, 0.45, pupil))
    colour = mix(colour, (124, 156, 170), 0.6 * step(0.16, 0.08, np.hypot(a - 0.20, b - 0.16)))
    return mix(colour, (92, 70, 62), 0.85 * step(0.88, 0.95, radius))


def paint_arm(attrs, arm):
    z, v, half, down = (attrs[..., i] for i in range(4))
    share = v / half
    s = -z
    colour = skin(z, v + arm, 0.10 + 0.72 * down, 200 + 10 * arm)
    # bands go on over the arms, which darken to their tips
    wander = 0.14 * (noise(s * 3, v * 6 + arm, 300) - 0.5)
    band = np.max([step(0.20, 0.08, np.abs(s + wander - at)) for at in (1.98, 2.72)], axis=0)
    colour = mix(colour, RUST, 0.42 * band * np.interp(down, (0.4, 0.95), (1, 0.55)))
    colour = mix(colour, RUST, 0.30 * step(2.7, 3.3, s))
    colour = mix(colour, (134, 70, 44), 0.35 * step(0.34, 0.10, np.abs(share + 0.1)) * step(1.5, 1.8, s) * step(0.95, 0.5, down))
    colour = mix(colour, (244, 218, 180), 0.42 * step(0.74, 0.95, np.abs(share)))           # their edges are pale
    if arm == 3:  # the keel of the third arm shines
        colour = mix(colour, (150, 206, 210), 0.45 * step(0.16, 0.04, np.abs(share - 0.02)) * step(1.6, 1.9, s) * step(2.9, 2.5, s))
    inner = np.broadcast_to(np.array((236, 212, 190.0)), colour.shape)
    across = (np.abs(v) - half) / 0.075
    sucker = np.hypot((across % 1) - 0.5, ((s / 0.085 + 0.5 * np.floor(across)) % 1) - 0.5)
    inner = mix(inner, (250, 242, 228), 0.8 * step(0.42, 0.30, sucker))
    inner = mix(inner, (196, 148, 124), 0.45 * step(0.20, 0.10, sucker))
    inner = mix(inner, (190, 122, 84) if arm < 4 else (228, 190, 154), 0.8 * step(0.065, 0.025, np.abs(v) - half))  # or white would flash between the closed arms
    return np.where((np.abs(share) < 1.04)[..., None], colour, inner)


def paint_fin(attrs):
    """Clear as glass in life: pale, with fine dots, darker along the edge."""
    z, x = attrs[..., 0], attrs[..., 1]
    root = np.interp(z, MANTLE_ROWS[:, 0], MANTLE_ROWS[:, 1]) * 0.95
    span = SPAN(z)[0]
    share = np.clip((x - root) / np.maximum(span - root, 0.03), 0, 1)
    colour = ramp(share, [0.0, 0.20, 0.60, 1.0], [(226, 188, 138), (236, 208, 166), (242, 222, 192), (234, 206, 172)])
    colour = mix(colour, GOLD, 0.22 * step(0.45, 0.8, noise(z * 2, x * 3, 71)))
    colour = mix(colour, RUST, 0.20 * bars(z, x, 40) * step(0.85, 0.2, share))
    colour = mix(colour, DOT, 0.28 * dots(z, x, 75))
    colour = mix(colour, SHEEN, 0.45 * step(0.036, 0.012, np.abs(x - root - 0.035)) * step(0.0, 0.2, z) * step(3.2, 2.9, z))
    return mix(colour, (176, 112, 78), 0.62 * step(0.045, 0.022, edge_distance(z, x)))


def edge_distance(z, x):
    """How far a point lies inside the outline of the fin."""
    places = np.linspace(-0.15, 3.50, 220)
    near = np.full(z.shape, np.inf)
    ys = SPAN(places)[0]
    for a, b in zip(zip(places, ys), zip(places[1:], ys[1:])):
        near = np.minimum(near, paintkit.segment_distance(z, x, a, b)[0])
    return near


def fin_alpha(attrs):
    z, x = attrs[..., 0], attrs[..., 1]
    return (x <= SPAN(z)[0]) & (z > -0.15) & (z < 3.505)


def paint_funnel(attrs):
    z, arc = attrs[..., 0], attrs[..., 1]
    return mix(skin(z, arc, np.full(z.shape, 0.62), 75), (206, 164, 130), 0.6 * step(-0.92, -0.98, z))


def paint_mouth(attrs):
    return ramp(np.hypot(attrs[..., 0], attrs[..., 1]), [0.035, 0.06, 0.09, 0.15, 0.3], [(40, 24, 20), (78, 46, 36), (238, 212, 188), (214, 168, 134), (168, 104, 70)])


def paint_tentacle(attrs):
    along, turn = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((242, 224, 202.0)), (*along.shape, 3)), (222, 178, 142), 0.8 * noise(along * 6, turn * 8, 3))
    club = (along > 3.25) * (along < 4.0)
    sucker = np.hypot((along / 0.12) % 1 - 0.5, (turn * 8) % 1 - 0.5)
    colour = mix(colour, (196, 128, 96), 0.45 * club)
    return mix(colour, (252, 246, 234), club * step(0.45, 0.30, sucker))


def paint_rim(attrs):
    y, inward = attrs[..., 0], attrs[..., 1]
    return mix(ramp(y, [0.4, 1.0], [(232, 214, 194), (196, 146, 106)]), (98, 56, 40), step(0.05, 0.5, inward))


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
    at = np.linspace(-0.15, 3.50, 300)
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

    # Hovering: nearly a whole wave stands on the long fin at any time and runs along it.
    idle = animkit.Clip(3.0, 24)
    common(idle)
    pulse(idle, lambda p: (1 + 0.018 * sine(p, 2), 1 + 0.018 * sine(p, 2), 1))
    idle.track("body", "position", lambda p: (0, 0.035 * sine(p, 1), 0))
    idle.rotate("body", lambda p: (1.0 * sine(p, 1, 70), 0, 0))
    idle.rotate("head", lambda p: (-1.0 * sine(p, 1, 70), 0, 0))
    idle.rotate("funnel", lambda p: (4 * sine(p, 2, 40), 0, 0))
    move_fins(idle, lambda p, s, side: 3 + (6 + 6 * s) * sine(p, 2, 330 * s + 6 * side))
    move_arms(idle, lambda p, arm, side: ((0.8 + 0.7 * sine(p, 1, late(arm, side)), 0, 0),
                                          (2.0 + 2.2 * sine(p, 1, late(arm, side) + 50), -1.5 + 1.6 * sine(p, 1, late(arm, side)), 0)))
    clips["idle"] = idle

    swim = animkit.Clip(1.5, 24)
    common(swim)
    pulse(swim, lambda p: (1 + 0.02 * sine(p, 1), 1 + 0.02 * sine(p, 1), 1))
    swim.track("body", "position", lambda p: (0, 0.02 * sine(p, 1), 0))
    swim.rotate("body", lambda p: (0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("head", lambda p: (-0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("funnel", lambda p: (5 * sine(p, 1, 40), 0, 0))
    move_fins(swim, lambda p, s, side: 1 + (9 + 7 * s) * sine(p, 2, 290 * s))
    move_arms(swim, lambda p, arm, side: ((-0.4, 0, 0), (-0.4 + 0.8 * sine(p, 1, late(arm, side)), 0.8 * sine(p, 1, 60), 0)))
    clips["swim"] = swim

    # Hunting: the fins only steer, the arms point at the prey.
    dart = animkit.Clip(0.6, 12)
    common(dart)
    pulse(dart, lambda p: (0.97 + 0.015 * sine(p, 1), 0.97 + 0.015 * sine(p, 1), 1.01))
    dart.hold("body", "position", (0, 0, 0))
    dart.rotate("body", lambda p: (0.5 * sine(p, 1), 0, 0))
    dart.hold("head", "rotation", (0, 0, 0))
    dart.hold("funnel", "rotation", (0, 0, 0))
    move_fins(dart, lambda p, s, side: -52 + 36 * s + 4 * sine(p, 1, 200 * s), 0.8)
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
    move_fins(jet, lambda p, s, side: -66 + 34 * s, 0.5)
    for side, word in SIDES:  # just outside the skin, into which they would dip here and there
        for piece, out in enumerate((0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.01, 0, 0)):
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
    flop.track("body", "position", lambda p: (0, -0.285 + 0.018 * sine(p, 2), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", squid.json(bounds=(1, 0.8, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(squid) if args.layout else paint(squid)))
    check_layout(squid)
