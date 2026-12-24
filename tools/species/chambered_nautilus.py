"""Chambered nautilus (Nautilus pompilius): model, texture and animations.

    python tools/species/chambered_nautilus.py            writes the three asset files
    python tools/species/chambered_nautilus.py --layout   writes a texture that shows the layout instead

A grown animal with a shell of 18 cm at real size, 16 units to the block, so 2.88 units across the shell, from the edge of the opening
to the back opposite. Head and tentacles reach 1.4 units further ahead, towards -Z. The middle of the whole animal is at z = 0.

The shell is one skin over cross-sections that turn around the navel and grow on the way: `spiral` is its outline, `section` its girth. On
the texture it lies unrolled around the navel, where every point keeps its direction and its way over the skin, so that nothing smears on the
flank nor on the back. Hood, eyes and the ridged sheaths of the tentacles hang on the head, which can draw back into the shell a little.
The thin tentacles that come out of the sheaths move in four groups.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "chambered_nautilus"
WIDTH, HEIGHT = 256, 256
DENSITY = 52             # texels per unit: a texel is about 1.2 mm
EYE_DENSITY = 66
NAVEL = np.array([0.0, 1.712, 0.695])  # the middle of the coil in the model; everything below is measured from it
SIDES = ((1, "right"), (-1, "left"))
# Where the parts lie on the texture: their top left corners.
CORNER = {"shell": (2, 2), "hood": (2, 178), "sheaths": (150, 2), "tips": (150, 104), "eye": (218, 110), "stalk": (218, 139), "funnel": (150, 204),
          "mouth": (180, 162), "lip": (249, 2), "brim": (238, 2), "cirri": (208, 166)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def table(rows):
    """Linear between rows, the first column being the place: gives a function that returns the other columns."""
    rows = np.asarray(rows, float)
    return lambda at: np.array([np.interp(at, rows[:, 0], rows[:, i]) for i in range(1, rows.shape[1])])


# ---------------------------------------------------------------------------------------------
# Shell. Directions are degrees around the navel: 0 ahead, 90 up, 180 behind, 270 down, so that the coil grows with them.

# The outline: a logarithmic spiral that grows by a third with each quarter turn, a little less in the first and last eighth, as in grown animals.
SPIRAL_AT = np.array([10, 45, 90, 135, 180, 225, 270, 312])
SPIRAL = np.array([0.810, 0.888, 0.980, 1.082, 1.215, 1.433, 1.712, 1.875])
START = 14
STATIONS = (START, 42, 68, 93, 118, 143, 168, 192, 216, 240, 263)  # then a ring half-way to the edge of the opening, and the edge itself
# Seen from afar it has fewer of them. The girth, from the middle of the back to the navel: share of the outline's radius, share of the half width.
FAR_STATIONS = (START, 62, 98, 133, 168, 203, 238, 272)
GIRTH = ((1.0, 0.0), (0.968, 0.40), (0.855, 0.77), (0.62, 1.0), (0.34, 0.95))
# The edge of the opening: drawn back over the funnel, swinging out on the flank, drawn back again below the eye.
EDGE = (300, 306, 312, 313, 306, 290)
NAVEL_RIM = 0.17


def spiral(turn):
    return float(np.exp(np.interp(turn, SPIRAL_AT, np.log(SPIRAL))))


def half_width(turn):
    return float(np.interp(turn, (10, 90, 180, 270, 312), (0.33, 0.385, 0.475, 0.625, 0.70)))


def ahead_of(turn):
    """The direction in space: 0 looks to -Z, 90 up."""
    t = np.radians(turn)
    return np.array([0.0, np.sin(t), -np.cos(t)])


def shell_point(turn, k):
    """The point k of the girth, on the right side: 0 on the back, 5 on the rim of the navel, 6 in its middle."""
    if k == 6:
        return np.array([0.27, 0.0, 0.0])
    if k == 5:
        return ahead_of(turn) * NAVEL_RIM + (np.interp(turn, (10, 180, 312), (0.29, 0.345, 0.45)), 0, 0)
    out, wide = GIRTH[k]
    return ahead_of(turn) * out * spiral(turn) + (wide * half_width(turn), 0, 0)


def way_out(turn, k):
    """How far the point lies from the middle of the navel, over the skin."""
    points = [shell_point(turn, i) for i in range(6, k - 1, -1)]
    return sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:]))


def shell_corner(ring, k, far=False):
    stations, edge = FAR_STATIONS if far else STATIONS, EDGE[min(k, 5)]
    turn = stations[ring] if ring < len(stations) else edge if far or ring > len(stations) else 0.45 * stations[-1] + 0.55 * edge
    way, t = way_out(turn, k), np.radians(turn)
    whole = way_out(turn, 0)
    # behind is on the right of the texture, up is up
    return shell_point(turn, k), (-np.cos(t) * way * DENSITY, -np.sin(t) * way * DENSITY), (turn, way / whole, edge - turn, way)


def add_shell(mesh, far=False):
    rings = list(range(len(STATIONS) + 2 if not far else len(FAR_STATIONS) + 1))
    girth = (0, 1, 2, 3, 4, 5) if not far else (0, 2, 4, 6)
    for a, b in zip(rings, rings[1:]):
        for k, m in zip(girth, girth[1:]):
            corners = [shell_corner(*c, far) for c in ((a, k), (b, k), (b, m), (a, m))]
            middle = np.mean([c[2][0] for c in corners])
            add_both(mesh, corners, "shell", inside=ahead_of(middle) * 0.5 * spiral(middle), far=far)
    if far:
        return
    # the dimple of the navel, two rings at a time
    for a in range(0, len(rings) - 1, 2):
        corners = [shell_corner(a, 6)] + [shell_corner(ring, 5) for ring in range(a, min(a + 3, len(rings)))]
        middle = corners[1][2]
        corners[0] = (*corners[0][:2], (middle[0], *corners[0][2][1:]))
        add_both(mesh, corners, "shell", outward=(1, 0, 0))
    # the edge has a thickness and turns in
    for k in range(5):
        corners = []
        for j, deep in ((k, 0), (k + 1, 0), (k + 1, 1), (k, 1)):
            point = shell_point(EDGE[j], j)
            if deep:
                point = shell_point(EDGE[j] - 9, j) * (0.90, 0.955, 0.955)
            corners.append((point, (6 * deep, 11 * j), (j, deep)))
        add_both(mesh, corners, "lip", outward=ahead_of(330))


def add_both(mesh, corners, island, inside=None, outward=None, far=False):
    """A face of the right side, given as (point, place on the texture, attributes) for each corner, and its mirror image on the left."""
    for side, _ in SIDES:
        flip = np.array([side, 1, 1])
        mesh.add([NAVEL + c[0] * flip for c in corners], [c[1] for c in corners], island=island, attrs=[c[2] for c in corners], mirrored=far or side == -1,
                 inside=None if inside is None else NAVEL + np.asarray(inside) * flip, outward=None if outward is None else np.asarray(outward) * flip)


# ---------------------------------------------------------------------------------------------
# Hood: a leathery saddle, high and narrow where it leans against the shell, with wings above the eyes, pointed in front.
# Rows from behind to the front, each from the middle to the lower edge.

HOOD = np.array([
    [(0, 0.655, -0.665), (0.23, 0.600, -0.650), (0.415, 0.320, -0.470), (0.500, -0.045, -0.075)],
    [(0, 0.405, -1.000), (0.29, 0.335, -0.960), (0.590, 0.085, -0.790), (0.735, -0.185, -0.560)],
    [(0, 0.120, -1.310), (0.28, 0.055, -1.270), (0.545, -0.125, -1.130), (0.665, -0.280, -0.980)],
    [(0, -0.150, -1.570), (0.20, -0.195, -1.540), (0.380, -0.295, -1.440), (0.455, -0.375, -1.350)],
    [(0, -0.365, -1.750), (0.09, -0.385, -1.735), (0.170, -0.420, -1.690), (0.200, -0.450, -1.640)],
])
SLOPE = unit(HOOD[4, 0] - HOOD[0, 0])
ACROSS = np.cross((1, 0, 0), SLOPE)


def hood_corner(i, k, side):
    """Unrolled from the middle to both sides, for the spots of the two sides differ."""
    row = HOOD[i]
    arc = sum(np.hypot(b[0] - a[0], (b - a) @ ACROSS) for a, b in zip(row[:k], row[1:k + 1]))
    along = (row[k] - HOOD[0, 0]) @ SLOPE
    whole = sum(np.hypot(b[0] - a[0], (b - a) @ ACROSS) for a, b in zip(row, row[1:]))
    return NAVEL + row[k] * (side, 1, 1), (side * arc * DENSITY, along * DENSITY), (along, side * arc, k / 3, i / 4, whole - arc)


def add_hood(mesh, far=False):
    rows, columns = (range(5), range(4)) if not far else ((0, 2, 4), (0, 2, 3))
    rows, columns = list(rows), list(columns)
    for side, _ in SIDES:
        for a, b in zip(rows, rows[1:]):
            for k, m in zip(columns, columns[1:]):
                corners = [hood_corner(*c, side) for c in ((a, k), (b, k), (b, m), (a, m))]
                mesh.add([c[0] for c in corners], [c[1] for c in corners], inside=NAVEL + (0, -0.55, -0.85), island="hood", attrs=[c[2] for c in corners], mirrored=far)
    if far:
        return
    # Its thick edge: behind it turns down to the shell, below it turns in over the eyes and the sheaths.
    ring = [HOOD[0, k] for k in range(4)] + [HOOD[i, 3] for i in range(1, 5)]
    inner = [p * (0.72, 0.90, 0.80) + (0, -0.02, 0.09) for p in ring[:3]] + [ring[3] * (0.62, 1, 1) + (0, -0.04, 0.08)] + [p * (0.80, 1, 1) + (0, -0.075, 0.03) for p in ring[4:]]
    for n in range(len(ring) - 1):
        corners = [(ring[n], (0, 9 * n), (n, 0)), (ring[n + 1], (0, 9 * n + 9), (n + 1, 0)), (inner[n + 1], (6, 9 * n + 9), (n + 1, 1)), (inner[n], (6, 9 * n), (n, 1))]
        add_both(mesh, corners, "brim", outward=(0.1, 0, 1) if n < 3 else (0.2, -1, 0))


# ---------------------------------------------------------------------------------------------
# The sheaths of the tentacles: a bundle with ridges, each of which ends in a tip of its own.

BUNDLE = table([  # place, height of the middle, half width, height above and below the middle
    (-1.98, -0.860, 0.330, 0.260, 0.270),
    (-1.52, -0.800, 0.470, 0.390, 0.390),
    (-1.05, -0.735, 0.580, 0.420, 0.455),
    (-0.42, -0.640, 0.520, 0.480, 0.480),
    (-0.06, -0.480, 0.420, 0.540, 0.450),
])
BUNDLE_AT = (-0.06, -1.00, -1.52)
RIDGES = 5
FIRST_GROOVE = 42                                # degrees from the top; above it lies the hood
TIP_AT = (-1.86, -1.98, -1.90, -1.96, -1.80)     # from the top down
GROOVE, RIDGE = 0.90, 1.07


def bundle_point(z, degrees, share):
    y, w, above, below = BUNDLE(z)
    t = np.radians(degrees)
    return np.array([w * share * np.sin(t), y + share * np.cos(t) * (above if np.cos(t) > 0 else below), z])


def ridge_turns():
    """Groove, ridge, groove ... groove; the first point is the top."""
    return [0.0] + list(np.linspace(FIRST_GROOVE, 180, 2 * RIDGES + 1))


def bundle_ring(z):
    return [bundle_point(z, t, RIDGE if k > 0 and k % 2 == 0 else GROOVE) for k, t in enumerate(ridge_turns())]


def tip_point(ridge):
    return bundle_point(TIP_AT[ridge], ridge_turns()[2 * ridge + 2], 0.98)


def add_sheaths(mesh, far=False):
    stations = BUNDLE_AT if not far else (BUNDLE_AT[0], BUNDLE_AT[2])
    kept = range(2 * RIDGES + 2) if not far else (0, 4, 7, 11)
    kept = list(kept)
    rings = [bundle_ring(z) for z in stations]
    flats = []
    for ring in [bundle_ring(z) for z in stations]:
        arc = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(ring, ring[1:])])])
        flats.append(arc - arc[5])  # the middle of the flank stays at one height on the texture
    for i in range(len(rings) - 1):
        for k, m in zip(kept, kept[1:]):
            corners = [(rings[a][b], (stations[a] * DENSITY, flats[a][b] * DENSITY), (stations[a], b)) for a, b in ((i, k), (i + 1, k), (i + 1, m), (i, m))]
            add_both(mesh, corners, "sheaths", inside=(0, -0.72, np.mean(stations[i:i + 2])), far=far)
    front = rings[-1]
    if far:
        for k, m in zip(kept, kept[1:]):
            corners = [(front[k], (0, 0), (0, 0, 0)), (front[m], (0, 9), (0, 1, 0)), (np.array([0, -0.86, -1.88]), (14, 4.5), (1, 0.5, 0))]
            add_both(mesh, corners, "tips", outward=(0.4, 0, -1), far=True)
        return
    for ridge in range(RIDGES):
        k, tip = 2 * ridge + 1, tip_point(ridge)
        # Its two sides lie one above the other on the texture, all five tips below each other. It is open towards the mouth, where nobody
        # sees more of it than the inside of these two.
        length = np.linalg.norm(tip - front[k + 1]) * DENSITY
        top = 17 * ridge
        place = lambda p, v: (p * length, top + v)
        middle = (np.asarray(front[k]) + front[k + 2]) / 2
        for a, b, low, high in ((k, k + 1, 0, 8), (k + 1, k + 2, 8, 16)):
            corners = [(front[a], place(0, low), (0, low / 16, ridge)), (front[b], place(0, high), (0, high / 16, ridge)), (tip, place(1, 8), (1, 0.5, ridge))]
            add_both(mesh, corners, "tips", inside=middle * (0.8, 1, 1) + (0, 0.1 * (-0.8 - middle[1]), 0))
    # between the tips the inner tentacles hide the mouth
    centre, grooves = np.array([0, -0.82, -1.70]), [front[0]] + [front[2 * n + 1] for n in range(RIDGES + 1)]
    for n in range(0, RIDGES + 1, 2):
        points = [centre] + grooves[n:n + 3]
        corners = [(p, (p[0] * DENSITY, -p[1] * DENSITY), (p[0], p[1] + 0.82)) for p in points]
        add_both(mesh, corners, "mouth", outward=(0, 0, -1))


# ---------------------------------------------------------------------------------------------
# Eyes: a slanting oval disc on a short stalk, without a lens, only with a pinhole. Below them the funnel.

EYE = np.array([0.655, -0.475, -0.735])
EYE_AXIS = unit((1, -0.10, -0.24))
EYE_SIZE = (0.250, 0.215)
EYE_TURNS = np.radians(np.arange(8) * 45 + 22.5)


def eye_frame():
    ahead = unit(np.array([0, 0.10, -1.0]) - EYE_AXIS * (np.array([0, 0.10, -1.0]) @ EYE_AXIS))
    up = np.cross(ahead, EYE_AXIS)
    return ahead, up * np.sign(up[1])


def add_eye(mesh, far=False):
    ahead, up = eye_frame()
    spots = [(np.cos(t), np.sin(t)) for t in EYE_TURNS]
    ring = lambda out, size: [EYE + out * EYE_AXIS + size * (EYE_SIZE[0] * c * ahead + EYE_SIZE[1] * s * up) for c, s in spots]
    disc, stalk = ring(0.035, 1.0), ring(-0.20, 0.72)
    place = lambda c, s: (-c * EYE_SIZE[0] * EYE_DENSITY, -s * EYE_SIZE[1] * EYE_DENSITY)
    centre = EYE + 0.062 * EYE_AXIS
    if far:
        for four in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
            add_both(mesh, [(disc[n], place(*spots[n]), spots[n]) for n in four], "eye", outward=EYE_AXIS, far=True)
        return
    for n in range(0, 8, 2):
        four = [n, (n + 1) % 8, (n + 2) % 8]
        add_both(mesh, [(centre, place(0, 0), (0, 0))] + [(disc[m], place(*spots[m]), spots[m]) for m in four], "eye", outward=EYE_AXIS)
    for n in range(8):
        m = (n + 1) % 8
        corners = [(disc[n], (9 * n, 0), (n, 0)), (disc[m], (9 * n + 9, 0), (n + 1, 0)), (stalk[m], (9 * n + 8, 10), (n + 1, 1)), (stalk[n], (9 * n + 1, 10), (n, 1))]
        if n >= 4:  # in two rows
            corners = [(p, (u - 36, v + 12), a) for p, (u, v), a in corners]
        add_both(mesh, corners, "stalk", inside=EYE - 0.1 * EYE_AXIS)


FUNNEL = ((-0.86, -1.215, 0.420, 0.225), (-1.53, -1.235, 0.108, 0.098))  # place, height, half width, half height
FUNNEL_ROOT = NAVEL + (0, -1.20, -0.85)


def add_funnel(mesh, far=False):
    """Broad where it comes out of the shell; its upper side is hidden in the bundle."""
    turns = np.radians((0, 45, 92, 140) if not far else (0, 70, 140))
    rings = [[np.array([w * np.sin(t), y - h * np.cos(t), z]) for t in turns] for z, y, w, h in FUNNEL]
    for k in range(len(turns) - 1):
        corners = [(rings[a][b], (-FUNNEL[a][0] * DENSITY, turns[b] * 0.20 * DENSITY), (FUNNEL[a][0], turns[b])) for a, b in ((0, k), (1, k), (1, k + 1), (0, k + 1))]
        add_both(mesh, corners, "funnel", inside=(0, -1.27, -1.2), far=far)
    if not far:
        ring = [p * (0.98, 1, 1) + (0, 0, 0.03) for p in rings[-1]]
        add_both(mesh, [(p, (p[0] * DENSITY + 62, (p[1] + 1.36) * DENSITY + 30), (9, 0)) for p in ring], "funnel", outward=(0, 0, -1))


# ---------------------------------------------------------------------------------------------
# Tentacles. Each comes out of a sheath and is a pair of crossed bands, bent once: side, ridge (between two of them for those from the
# inside of the bundle), length, how far it leans outwards and upwards, the same for its outer half.

TENTACLES = {
    "upper_right": ((1, 0.0, 0.62, 0.35, 0.10, 0.55, 0.35), (1, 0.6, 0.50, 0.15, 0.25, 0.30, 0.75), (1, 1.0, 0.66, 0.50, -0.05, 0.85, -0.10), (1, 1.5, 0.54, 0.22, 0.0, 0.10, -0.40)),
    "upper_left": ((-1, 0.0, 0.52, 0.22, 0.22, 0.60, 0.70), (-1, 0.5, 0.64, 0.38, 0.02, 0.40, -0.25), (-1, 1.0, 0.56, 0.55, 0.10, 1.00, 0.20), (-1, 1.6, 0.62, 0.12, -0.10, 0.30, -0.15)),
    "lower_right": ((1, 2.0, 0.66, 0.45, -0.25, 0.60, -0.85), (1, 2.7, 0.56, 0.15, -0.20, 0.05, -0.75), (1, 3.0, 0.66, 0.40, -0.40, 0.25, -1.20), (1, 4.0, 0.60, 0.15, -0.45, 0.35, -1.10)),
    "lower_left": ((-1, 2.0, 0.60, 0.55, -0.15, 0.80, -0.65), (-1, 2.5, 0.66, 0.18, -0.30, 0.25, -0.90), (-1, 3.0, 0.62, 0.45, -0.45, 0.65, -1.00), (-1, 4.0, 0.66, 0.12, -0.50, -0.05, -1.30)),
}
THICK = ((0.0, 0.076), (0.5, 0.062), (1.0, 0.030))  # along the tentacle, from the root to the tip
BAND, BAND_LENGTH = 5, 46  # texels across a band on the texture, and along it
ROOTED = 0.22            # so much of it is hidden in the sheath
FINE = 0.62              # those longer than this are bent twice


def tentacle_line(side, ridge, length, *lean, far=False):
    low = int(ridge)
    base = tip_point(low) if low == ridge else (tip_point(low) + tip_point(low + 1)) / 2 * (0.62, 1, 1) + (0, 0.05, 0.02)
    first, second = (unit((lean[i], lean[i + 1], -1.0)) for i in (0, 2))
    rooted = ROOTED if not far else 2 * ROOTED  # the simpler bundle ends further back
    base = base + (0, 0, rooted)
    if length > FINE and not far:
        parts = ((first, ROOTED + length * 0.32), (unit(first + second), length * 0.34), (second, length * 0.34))
    else:
        parts = ((first, rooted + length * 0.48), (second, length * 0.52))
    points = [base]
    for direction, way in parts:
        points.append(points[-1] + direction * way)
    return [p * (side, 1, 1) for p in points]


def tentacle_root(group):
    return NAVEL + np.mean([tentacle_line(*row)[0] for row in TENTACLES[group]], axis=0)


def add_tentacles(mesh, group, far=False):
    for n, row in enumerate(TENTACLES[group]):
        if far and n % 2:
            continue
        line = tentacle_line(*row, far=far)
        way = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(line, line[1:])])])
        thick = np.interp(way / way[-1], *np.transpose(THICK))
        middle = (BAND + 1) * (n % 4) + BAND / 2
        ahead = np.minimum(way * DENSITY, BAND_LENGTH - 0.5)
        for turn in (0.35, 0.35 + np.pi / 2) if not far else (0.8,):
            edges = []
            for i, point in enumerate(line):
                along = unit(line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)])
                one = unit(np.cross(along, (0, 1, 0)))
                across = (np.cos(turn) * one + np.sin(turn) * np.cross(along, one)) * thick[i] / 2 * (1.5 if far else 1)
                half = BAND / 2 * thick[i] / THICK[0][1]
                edges.append(((NAVEL + point - across, (ahead[i], middle - half)), (NAVEL + point + across, (ahead[i], middle + half))))
            for (a, b), (d, c) in zip(edges, edges[1:]):
                mesh.add([p for p, _ in (a, d, c, b)], [uv for _, uv in (a, d, c, b)], outward=(0.2, 1, 0.1), island="cirri", mirrored=True)


# ---------------------------------------------------------------------------------------------

BODY = NAVEL + (0, 0.25, 0.0)     # it hangs below its gas-filled chambers and swings around them
HEAD = NAVEL + (0, -0.55, -0.45)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    add_shell(model.bone("body", "root", BODY))
    head = model.bone("head", "body", HEAD)
    add_hood(head)
    add_sheaths(head)
    add_eye(head)
    add_funnel(model.bone("funnel", "head", FUNNEL_ROOT))
    for group in TENTACLES:
        add_tentacles(model.bone(f"tentacles_{group}", "head", tentacle_root(group)), group)

    for name in ("body", "head", "funnel", *(f"tentacles_{group}" for group in TENTACLES)):
        model.far[name] = Mesh()
    add_shell(model.far["body"], True)
    add_hood(model.far["head"], True)
    add_sheaths(model.far["head"], True)
    add_eye(model.far["head"], True)
    add_funnel(model.far["funnel"], True)
    for group in TENTACLES:
        add_tentacles(model.far[f"tentacles_{group}"], group, True)

    # Every part was laid out around a point of its own and now goes to its place on the texture.
    for island, corner in CORNER.items():
        near = [face for face in model.faces() if face.island == island]
        low = np.floor(np.min([np.min(face.uvs, axis=0) for face in near], axis=0))
        for face in near + [face for mesh in model.far.values() for face in mesh.faces if face.island == island]:
            face.uvs = [tuple(np.asarray(uv) - low + corner) for uv in face.uvs]
    return model


# ---------------------------------------------------------------------------------------------
# Painting

IVORY, WHITE = np.array((255, 239, 206.0)), np.array((255, 244, 217.0))
RUST, SOOT = np.array((160, 68, 46.0)), np.array((38, 28, 27.0))


def stripes(turn, out, way):
    """How much of the shell's rust-brown flames covers a point. They cross the back, follow the lines of growth, which run ahead on the
    flank, and taper almost to the navel; every other one ends sooner, some fork towards the back, some lean on their neighbour."""
    inward = 1 - out
    lead = np.interp(turn, (60, 110, 180, 300), (6, 12, 34, 36))
    bent = turn - lead * ((1 - np.cos(np.clip(inward / 0.55, 0, 1) * np.pi)) / 2 + 0.35 * step(0.55, 0.95, inward))
    bent = bent + 6.0 * (noise(out * 5, turn / 28, 12) - 0.5) + 2.6 * (noise(out * 12, turn / 11, 11) - 0.5)
    texel = np.degrees(1 / (np.maximum(way, 0.08) * DENSITY))  # in degrees: more the nearer to the navel
    cover, place, n = np.zeros(turn.shape), 8.0, 0
    while place < 243:
        luck = [cell_random(n, i, 21) for i in range(6)]
        gap = 11.0 + 6.0 * luck[0]
        depth = 0.80 + 0.12 * luck[1] - (0.10 + 0.22 * luck[4]) * (n % 2)
        depth *= np.interp(place, (0, 190, 215, 243), (1, 1, 0.62, 0.25))
        thick = gap * (0.20 + 0.11 * luck[2]) * np.interp(place, (0, 205, 243), (1, 1, 0.6))
        taper = np.clip(1 - inward / depth, 0, 1)
        half = thick * np.minimum(1, 2.0 * taper ** 0.9) * (0.72 + 0.56 * noise(out * 8 + 3.7 * n, turn / 40, 13))
        half = np.maximum(half, 0.55 * texel)
        middle = place + 0.45 * gap * (luck[3] > 0.84) * np.clip(inward / 0.6, 0, 1) ** 1.5
        fork, arms = 0.30 + 0.25 * luck[5], (0.0,)
        if 0.25 < luck[3] < 0.60:
            arms = (-0.30 * gap, 0.34 * gap)
            half = np.where(inward < fork, np.maximum(0.62 * half, 0.55 * texel), half)
        for arm in arms:
            off = np.abs(bent - middle - arm * np.clip(1 - inward / fork, 0, 1))
            cover = np.maximum(cover, step(half + 0.5 * texel, half - 0.5 * texel, off) * (taper > 0))
        place, n = place + gap, n + 1
    return cover


def paint_shell(attrs):
    turn, out, before, way = (attrs[..., i] for i in range(4))
    chamber = step(225, 265, turn)  # where the animal lives the shell is white
    colour = mix(np.broadcast_to(IVORY, (*turn.shape, 3)), WHITE, 0.35 + 0.5 * chamber)
    colour = mix(colour, (238, 214, 178), 0.20 * noise(turn / 9, out * 5, 1) + 0.10 * step(0.55, 0.8, noise(turn / 2.2, out * 2.2, 2)))
    colour = mix(colour, (240, 204, 168), 0.30 * step(0.80, 1.0, out) * (1 - 0.6 * chamber))
    flames = stripes(turn, out, way)
    rust = mix(np.broadcast_to(RUST, colour.shape), (134, 50, 38), 0.6 * noise(turn / 6, out * 9, 4))
    rust = mix(rust, (186, 100, 70), 0.45 * step(0.70, 0.25, out))
    colour = mix(colour, rust, 0.93 * flames)
    # a blush with rays around the navel
    rays = step(0.42, 0.10, out) * (0.45 + 0.55 * noise(turn / 5, out * 1.5, 5))
    colour = mix(colour, (204, 126, 92), 0.50 * rays)
    # Soot: spreads from the navel along the edge of the opening and runs out in streaks.
    streak = noise(turn / 3.4 + 0.9 * noise(out * 5, turn / 14, 9), out * 2.0, 7)
    reach = np.interp(turn, (232, 252, 272, 312), (0.20, 0.46, 0.68, 0.70))
    soot = step(0.0, 0.16, reach * (0.62 + 0.75 * streak) - out) * step(236, 250, turn + 16 * (streak - 0.5))
    soot = soot * (0.55 + 0.45 * step(0.30, 0.52, noise(turn / 2.4, out * 4, 8) + 0.34 * step(0.55, 0.25, out)))
    colour = mix(colour, (124, 84, 66), 0.55 * step(0.0, 0.30, reach * (0.7 + 0.8 * streak) - out) * step(230, 262, turn))
    colour = mix(colour, SOOT + 14 * noise(turn / 4, out * 6, 10)[..., None], 0.94 * soot)
    # the edge itself is thin and brown, behind it a clean band
    colour = mix(colour, (236, 220, 192), 0.55 * step(7.5, 5.5, before) * step(0.30, 0.45, out))
    colour = mix(colour, (116, 78, 54), 0.80 * step(2.2, 1.0, before))
    # the middle of the navel is a hollow
    colour = mix(colour, (112, 66, 50), 0.70 * step(0.15, 0.0, way) + 0.22 * step(0.30, 0.15, way))
    return mix(colour, (96, 58, 42), step(312, 322, turn))


def specks(p, q, size, seed, share):
    """Fine round specks, one in `share` of the cells of a grid, each with its own place and size: how much of one covers a point."""
    cover, ip, iq = np.zeros(p.shape), np.floor(p / size), np.floor(q / size)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = ip + di, iq + dj
            x, y = ((c + 0.12 + 0.76 * cell_random(i, j, seed + n)) * size for n, c in enumerate((i, j)))
            radius = (0.45 + 0.95 * cell_random(i, j, seed + 2) ** 1.6) / DENSITY
            shown = cell_random(i, j, seed + 3) < share
            cover = np.maximum(cover, shown * step(radius + 0.35 / DENSITY, radius - 0.35 / DENSITY, np.hypot(p - x, q - y)))
    return cover


def paint_hood(attrs):
    along, across, down, row, rim = (attrs[..., i] for i in range(5))
    front = step(0.15, 1.30, along)
    colour = mix(ramp(down, [0.0, 0.35, 0.70, 1.0], [(182, 128, 72), (172, 114, 62), (146, 90, 50), (112, 66, 40)]), (112, 60, 36), 0.62 * front)
    # blotches of leather, golden and reddish
    colour = mix(colour, (102, 56, 36), 0.55 * step(0.42, 0.80, noise(along * 9, across * 9, 31)))
    colour = mix(colour, (198, 148, 88), 0.45 * step(0.50, 0.85, noise(along * 6 + 9, across * 6, 32)) * (1 - 0.6 * front))
    colour = mix(colour, (134, 66, 42), 0.35 * noise(along * 3.5, across * 3.5 + 4, 36))
    # pale specks, dense and fine, a few of them larger and running into each other
    dense = 0.55 + 0.35 * noise(along * 4, across * 4, 37)
    pale = np.maximum(specks(along, across, 0.066, 33, dense), 0.9 * specks(along + 3, across + 3, 0.105, 43, 0.45))
    colour = mix(colour, mix(np.broadcast_to(np.array((242, 224, 190.0)), colour.shape), (206, 170, 124), 0.55 * front), (0.90 - 0.15 * down) * pale)
    # a seam along the middle, and one on each side where the first tentacles have grown into the hood
    colour = mix(colour, (112, 54, 28), 0.55 * step(0.020, 0.010, np.abs(across)) * step(0.10, 0.2, along))
    seam = np.abs(np.abs(across) - np.interp(along, (0.62, 1.46), (0.90, 0.13)))
    colour = mix(colour, (92, 42, 24), 0.65 * step(0.022, 0.012, seam) * step(0.70, 0.78, along))
    # white where it leans against the shell, frayed, and along the lower edge
    behind = along - 0.09 * down
    colour = mix(colour, (222, 196, 154), 0.55 * step(0.48, 0.10, behind + 0.14 * (noise(across * 10, along * 4, 38) - 0.5)))
    colour = mix(colour, (246, 236, 214), step(0.18, 0.04, behind + 0.16 * (noise(across * 12, along * 3, 35) - 0.5) - 0.10 * down * (1 - row)))
    return mix(colour, (242, 233, 214), step(0.066, 0.034, rim))


def paint_sheaths(attrs):
    """Cream fingers with a rust-brown stripe on their upper side and dark grooves between them."""
    z, k = attrs[..., 0], attrs[..., 1]
    phase = np.clip((k - 1) % 2, 0, 2)  # 0 and 2 in the grooves, 1 on the ridge
    finger = np.floor((k - 1) / 2)
    colour = mix(np.broadcast_to(np.array((238, 227, 206.0)), (*z.shape, 3)), (222, 204, 176), 0.5 * noise(z * 6, k * 2, 41))
    groove = np.minimum(phase, 2 - phase)
    colour = mix(colour, (150, 116, 90), 0.75 * step(0.34, 0.0, groove))
    streak = step(0.36, 0.50, noise(z * 3.2 + 5 * finger, finger * 3.1, 43)) * step(0.30, 0.16, np.abs(phase - 0.62 - 0.18 * (noise(z * 8, finger, 44) - 0.5)))
    colour = mix(colour, (158, 82, 44), 0.85 * streak * step(-0.70, -0.88, z))
    colour = mix(colour, (120, 84, 64), 0.55 * step(1.0, 0.2, k))
    return mix(colour, (120, 88, 70), 0.75 * step(-0.72, -0.48, z))  # in the shade of the shell


def paint_tips(attrs):
    along, across, ridge = (attrs[..., i] for i in range(3))
    colour = ramp(along, [0.0, 0.6, 1.0], [(238, 227, 206), (232, 214, 184), (206, 170, 128)])
    colour = mix(colour, (222, 200, 168), 0.4 * noise(along * 5, across * 5 + ridge * 7, 47))
    colour = mix(colour, (158, 82, 44), 0.80 * step(0.13, 0.05, np.abs(across - 0.32)) * step(0.36, 0.5, noise(along * 2.5 + 3 * ridge, ridge * 2.3, 48)) * step(0.95, 0.75, along))
    return mix(colour, (160, 126, 98), 0.5 * step(0.32, 0.5, np.abs(across - 0.5)))


def paint_eye(attrs):
    ahead, up = attrs[..., 0], attrs[..., 1]
    far = np.hypot(ahead, up)
    colour = ramp(far, [0.0, 0.35, 0.75, 1.0], [(228, 222, 200), (240, 236, 220), (246, 242, 230), (212, 200, 176)])
    colour = mix(colour, (166, 92, 52), 0.85 * step(0.62, 0.80, up + 0.10 * (noise(ahead * 4, up * 4, 51) - 0.5)))
    colour = mix(colour, (150, 92, 58), 0.85 * step(0.10, 0.05, np.abs(ahead - 0.10 * up)) * (up < 0))     # the groove that runs down from the pinhole
    hole = np.hypot(ahead / 1.0, up / 1.15)
    colour = mix(colour, (168, 146, 116), 0.6 * step(0.36, 0.26, hole))
    colour = mix(colour, (30, 21, 20), step(0.23, 0.17, hole))
    return mix(colour, (52, 32, 26), 0.85 * step(0.11, 0.06, np.abs(ahead - 0.10 * up)) * (up < 0) * (up > -0.42))


def paint_stalk(attrs):
    n, deep = attrs[..., 0], attrs[..., 1]
    top = step(0.4, 0.9, np.sin(np.radians(n * 45 + 22.5)))
    colour = mix(ramp(deep, [0, 0.4, 1], [(238, 230, 212), (222, 206, 180), (156, 126, 102)]), (166, 92, 52), 0.8 * top)
    return mix(colour, (206, 186, 156), 0.35 * noise(n * 2, deep * 3, 53))


def paint_mouth(attrs):
    """The inner tentacles, close together around the hidden mouth."""
    out, turn = np.hypot(attrs[..., 0], attrs[..., 1]), np.degrees(np.arctan2(attrs[..., 0], attrs[..., 1]))
    turn = turn + 16 * (noise(out * 9, turn / 40, 57) - 0.5)
    finger = np.abs((turn / 25.7) % 1 - 0.5) * 2  # 0 in the middle of each, 1 between two
    colour = ramp(out, [0.06, 0.20, 0.36, 0.5], [(190, 150, 112), (232, 214, 184), (214, 192, 162), (140, 106, 84)])
    colour = mix(colour, (112, 74, 54), 0.80 * step(0.62, 0.92, finger))
    colour = mix(colour, (166, 96, 56), 0.55 * step(0.30, 0.10, np.abs(finger - 0.30)) * step(0.45, 0.6, noise(turn / 26, out * 5, 58)))
    return mix(colour, (52, 32, 28), step(0.085, 0.045, out))


def paint_funnel(attrs):
    z, turn = attrs[..., 0], attrs[..., 1]
    colour = mix(ramp(z, [-1.5, -1.42, -1.1], [(226, 208, 182), (240, 230, 212), (216, 198, 172)]), (222, 204, 178), 0.4 * noise(z * 9, turn * 3, 55))
    return mix(colour, (66, 46, 42), z > 1)


def paint_lip(attrs):
    k, deep = attrs[..., 0], attrs[..., 1]
    return mix(ramp(deep, [0, 0.2, 0.6, 1.0], [(116, 78, 54), (206, 184, 156), (196, 178, 158), (120, 98, 86)]), (60, 44, 40), 0.6 * step(3.2, 4.4, k))


def paint_brim(attrs):
    n, deep = attrs[..., 0], attrs[..., 1]
    return mix(ramp(deep, [0, 0.45, 1.0], [(242, 233, 214), (220, 200, 172), (120, 78, 54)]), (126, 66, 38), 0.8 * step(0.35, 0.7, deep) * (n < 3))


PAINTERS = {"shell": paint_shell, "hood": paint_hood, "sheaths": paint_sheaths, "tips": paint_tips, "eye": paint_eye, "stalk": paint_stalk, "mouth": paint_mouth,
            "funnel": paint_funnel, "lip": paint_lip, "brim": paint_brim}


def paint_tentacles():
    """Four bands of different colour, cream at the root, fawn towards the tip, with faint rings."""
    ys, xs = np.mgrid[0:4 * (BAND + 1), 0:BAND_LENGTH]
    band, across = ys // (BAND + 1), np.abs(ys % (BAND + 1) - BAND / 2 + 0.5) / BAND
    colour = ramp(xs / BAND_LENGTH, [0, 0.35, 0.8], [(242, 232, 212), (238, 222, 194), (216, 184, 142)])
    colour = mix(colour, (190, 140, 92), 0.32 * cell_random(band, 0, 61))
    colour = mix(colour, (176, 134, 98), 0.12 * (xs % 3 == 0))
    return mix(colour, (188, 156, 122), 0.45 * step(0.25, 0.45, across))


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 1)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    x, y = CORNER["cirri"]
    bands = paint_tentacles()
    colour[y:y + bands.shape[0], x:x + bands.shape[1]], alpha[y:y + bands.shape[0], x:x + bands.shape[1]] = bands, True
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(CORNER):
        mask = paintkit.coverage([face for face in model.faces() if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for name in CORNER:
        uvs = np.concatenate([face.uvs for face in model.faces() if face.island == name])
        print(f"  {name}: {uvs.min(axis=0).round(1)} to {uvs.max(axis=0).round(1)}")
    for name in CORNER:
        uvs = np.concatenate([face.uvs for face in model.faces() if face.island == name])
        assert uvs.min() >= 0 and uvs.max() <= WIDTH, f"{name} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


OUT = {"upper_right": (0.75, 0.65, 0), "upper_left": (-0.75, 0.65, 0), "lower_right": (0.65, -0.75, 0), "lower_left": (-0.65, -0.75, 0)}
LATE = {"upper_right": 0, "upper_left": 95, "lower_right": 210, "lower_left": 300}  # no two groups are in step


def move_tentacles(clip, spread, long, aside=lambda phase, group: (0, 0)):
    """`spread(phase, group)` leans a group away from the others, in degrees; `long` is how much of it is out of the sheaths; `aside` turns
    it to the right and up."""
    for group, out in OUT.items():
        away = np.cross((0, 0, -1), out)

        def turn(phase, group=group, away=away):
            right, up = aside(phase, group)
            return angles(about((0, 1, 0), -right) @ about((1, 0, 0), up) @ about(away, spread(phase, group)))
        clip.rotate(f"tentacles_{group}", turn)
        clip.track(f"tentacles_{group}", "scale", lambda phase, group=group: (1, 1, long(phase, group)))


def animations():
    sine = animkit.sine
    clips = {}

    def make(length, steps, root=(0, 0, 0), at=(0, 0, 0)):
        clip = animkit.Clip(length, steps)
        clip.hold("root", "rotation", root)
        clip.hold("root", "position", at)
        return clip

    def stroke(phase, beats, lag=0.0):
        """0 at rest, 1 when the head is drawn in and the water is driven out: quickly in, slowly out again."""
        p = (phase * beats - lag) % 1
        value = np.interp(p, (0, 0.32, 1), (0, 1, 0))
        return value * value * (3 - 2 * value)

    # Drifting: it swings gently below its chambers and breathes, its tentacles spread and feel about.
    idle = make(4.0, 32)
    idle.track("body", "position", lambda p: (0, 0.035 * sine(p, 1), 0.025 * sine(p, 1, 90)))
    idle.rotate("body", lambda p: (2.6 * sine(p, 1, 50) + 0.8 * sine(p, 2, 20), 0, 0.7 * sine(p, 1, 130)))
    idle.track("head", "position", lambda p: (0, 0, 0.022 * stroke(p, 2)))
    idle.rotate("head", lambda p: (-1.0 * sine(p, 1, 90), 0, 0))
    idle.rotate("funnel", lambda p: (5 * stroke(p, 2, 0.1), 0, 0))
    move_tentacles(idle, lambda p, g: 7 + 4 * sine(p, 1, LATE[g]), lambda p, g: 1.0 + 0.03 * sine(p, 1, LATE[g] + 60),
                   lambda p, g: (2.5 * sine(p, 1, LATE[g] + 40), 2.5 * sine(p, 1, LATE[g] + 140)))
    clips["idle"] = idle

    # Slowly ahead: a stroke every 1.2 seconds, and with each it rocks.
    swim = make(2.4, 32)
    swim.track("body", "position", lambda p: (0, 0.02 * sine(p, 1), -0.05 * stroke(p, 2, 0.05)))
    swim.rotate("body", lambda p: (4.0 * sine(p, 2, 60) + 1.0 * sine(p, 1, 20), 0, 0.6 * sine(p, 1, 130)))
    swim.track("head", "position", lambda p: (0, 0, 0.045 * stroke(p, 2)))
    swim.rotate("head", lambda p: (-1.4 * sine(p, 2, 100), 0, 0))
    swim.rotate("funnel", lambda p: (9 * stroke(p, 2, 0.05), 0, 0))
    move_tentacles(swim, lambda p, g: -3 - 5 * stroke(p, 2, 0.08) + 1.5 * sine(p, 1, LATE[g]), lambda p, g: 0.95 + 0.03 * sine(p, 1, LATE[g]),
                   lambda p, g: (1.2 * sine(p, 1, LATE[g] + 40), 2.5 * sine(p, 2, 130)))
    clips["swim"] = swim

    # In a hurry: head and hood partly drawn in, quick strokes, more swinging.
    dart = make(1.2, 32)
    dart.track("body", "position", lambda p: (0, 0.02 * sine(p, 2, 40), -0.09 * stroke(p, 2, 0.05)))
    dart.rotate("body", lambda p: (7.5 * sine(p, 2, 60), 0, 0.8 * sine(p, 1, 130)))
    dart.track("head", "position", lambda p: (0, 0, 0.09 + 0.05 * stroke(p, 2)))
    dart.rotate("head", lambda p: (-2.2 * sine(p, 2, 100), 0, 0))
    dart.rotate("funnel", lambda p: (12 * stroke(p, 2, 0.05), 0, 0))
    move_tentacles(dart, lambda p, g: -15 - 4 * stroke(p, 2, 0.08) + 1.0 * sine(p, 1, LATE[g]), lambda p, g: 0.82 - 0.05 * stroke(p, 2),
                   lambda p, g: (0.8 * sine(p, 1, LATE[g]), 3.0 * sine(p, 2, 130)))
    clips["dart"] = dart

    # Fleeing: shell first, which is ahead after half a turn of the root. The tentacles trail in a cone.
    jet = make(1.6, 40, (0, 180, 0))
    jet.track("body", "position", lambda p: (0, 0.02 * sine(p, 2, 40), 0.11 * stroke(p, 2, 0.05) - 0.05))
    jet.rotate("body", lambda p: (-7.0 * sine(p, 2, 60), 0, 0.8 * sine(p, 1, 130)))
    jet.track("head", "position", lambda p: (0, 0, 0.055 + 0.075 * stroke(p, 2)))
    jet.rotate("head", lambda p: (1.8 * sine(p, 2, 100), 0, 0))
    jet.rotate("funnel", lambda p: (-4 + 6 * stroke(p, 2, 0.05), 0, 0))
    move_tentacles(jet, lambda p, g: -19 - 5 * stroke(p, 2, 0.12) + 1.2 * sine(p, 1, LATE[g]), lambda p, g: 0.92 + 0.06 * stroke(p, 2, 0.12),
                   lambda p, g: (1.0 * sine(p, 1, LATE[g]), 5.0 * sine(p, 2, 150)))
    clips["jet"] = jet

    # Out of water it lies on the flank of its shell, helpless; only the tentacles stir, and they sag to the ground.
    flop = make(3.2, 32, (0, 0, 90), FLOP_AT)
    flop.track("body", "position", lambda p: (0, 0, 0))
    flop.rotate("body", lambda p: (1.2 * sine(p, 1), 0, 0))
    flop.track("head", "position", lambda p: (0, 0, 0.06 + 0.03 * stroke(p, 1)))
    flop.rotate("head", lambda p: (0, 0, 0))
    flop.rotate("funnel", lambda p: (3 * stroke(p, 1, 0.1), 0, 0))
    move_tentacles(flop, lambda p, g: -3 + 1.5 * sine(p, 1, LATE[g]), lambda p, g: 0.90 + 0.02 * sine(p, 1, LATE[g]),
                   lambda p, g: ((-19 if "right" in g else 0) + 2.5 * sine(p, 1, LATE[g] + 60), -5 + 2 * sine(p, 1, LATE[g])))
    clips["flop"] = flop
    return clips


FLOP_AT = (-1.32, 0.76, 0)  # to the middle, with the wing of the hood on the ground


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    nautilus = build()
    print(f"{len(nautilus.faces())} faces, {nautilus.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", nautilus.json(bounds=(1, 0.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(nautilus) if args.layout else paint(nautilus)))
    check_layout(nautilus)
