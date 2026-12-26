"""Chilean abalone or loco (Concholepas concholepas), alive and creeping: model, texture and animations. It is no abalone but a rock snail.

    python tools/species/chilean_abalone.py            writes the three asset files
    python tools/species/chilean_abalone.py --layout   writes a texture that shows the layout instead

A large one at real size, 16 units to the block. Its length is that of the shell, 11 cm or 1.76 units. It stands on the ground, y = 0,
with its head towards -Z.

The shell is wound to the right like that of any other snail, but it widens ninefold with every whorl: the last one is nearly all of it, a
bowl whose opening is the whole underside. It is computed that way: the edge of the opening, shrunk towards the tip and turned about the
axis, gives every earlier edge. The end of the canal draws the ridge on the left side; between this and the inner lip lies a hollow shelf.
Every part lies on a patch of the texture of its own; `pack` finds the places.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "chilean_abalone"
WIDTH, HEIGHT = 256, 256
SHELL_DENSITY, SHELF_DENSITY, INNER_DENSITY, SOFT_DENSITY = 54, 50, 34, 50     # texels to the unit


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


class Patch:
    """Faces that lie together on the texture. Their places are given in texels from anywhere; `pack` moves the patch."""
    every = []

    def __init__(self, island):
        self.island, self.faces = island, []
        Patch.every.append(self)

    def add(self, mesh, points, flat, **more):
        face = mesh.add(points, flat, island=self.island, **more)
        if face:
            self.faces.append(face)

    def bounds(self):
        uvs = np.concatenate([face.uvs for face in self.faces])
        return uvs.min(axis=0), uvs.max(axis=0)


def pack(patches, gap=3):
    """Rows of patches, the highest first; what is lower than its row has others below it."""
    rows, bottom = [], 1
    for patch in sorted(patches, key=lambda p: -(p.bounds()[1] - p.bounds()[0])[1]):
        low, high = patch.bounds()
        w, h = np.ceil(high - low).astype(int)
        place = None
        for top, deep, columns in rows:
            for column in columns:      # each with its left edge, its width and how far it is filled
                if w <= column[1] and column[2] + h <= deep:
                    place = column[0], top + column[2]
                    column[2] += h + gap
                    break
            left = columns[-1][0] + columns[-1][1] + gap
            if place is None and left + w + 1 <= WIDTH:
                place = left, top
                columns.append([left, w, h + gap])
            if place:
                break
        if place is None:
            place = 1, bottom
            rows.append((bottom, h, [[1, w, h + gap]]))
            bottom += h + gap
        for face in patch.faces:
            face.uvs = [tuple(np.array(uv) - low + place) for uv in face.uvs]
    assert bottom - gap < HEIGHT, f"the texture needs {bottom - gap} rows"
    return bottom - gap


# ---------------------------------------------------------------------------------------------
# The shell.

LIP = 0.165                         # how high its edge is carried above the ground
WIDER = 9.0                         # from one whorl to the next
APEX = np.array([-0.370, LIP + 0.215, 0.610])
# The edge of the opening from the canal along the outer lip and round the rear to the suture: x, height above the lip, z
EDGE = np.array([(-0.370, 0.025, -0.755), (-0.180, 0.060, -0.875), (0.070, 0.045, -0.890), (0.330, 0.0, -0.760), (0.530, -0.010, -0.480), (0.628, 0.0, -0.160), (0.638, 0.010, 0.180),
                 (0.555, 0.005, 0.500), (0.370, 0.0, 0.745), (0.110, 0.0, 0.870), (-0.150, 0.010, 0.868), (-0.330, 0.045, 0.750)]) + (0, LIP, 0)
CANAL_AXIS = np.array([-0.300, LIP + 0.180, -0.900])        # where the axis leaves the shell in front
TIP = unit(APEX - CANAL_AXIS)
ARC = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(EDGE, axis=0), axis=1))])
ARC /= ARC[-1]
RIDGE = 0.010                       # every second line of the skin stands out a little


def shell_point(turn, j, lift=0.0):
    """`turn` counts whorls from the edge back towards the tip, `j` the points of the edge."""
    away = EDGE[j] - APEX
    out = away - TIP * (away @ TIP)
    away = away + unit(out) * (lift + RIDGE * (1 if j % 2 else -1) * (0 < j < len(EDGE) - 1))
    return APEX + WIDER ** -turn * about(TIP, 360 * turn) @ away


def add_whorls(mesh, turns, points, density, island):
    """One strip of the texture along the edge for each piece, so that no texel is stretched."""
    for a, b in zip(turns, turns[1:]):
        patch = Patch(island)
        rows = np.array([[shell_point(t, j) for j in points] for t in (a, b)])
        wide = np.linalg.norm(rows[0] - rows[1], axis=1) * density / 2
        deep = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rows.mean(axis=0), axis=0), axis=1))]) * density
        half = (a + b) / 2
        inside = APEX + WIDER ** -half * about(TIP, 360 * half) @ (np.mean(EDGE, axis=0) - APEX)
        for m in range(len(points) - 1):
            corners = [(0, m), (0, m + 1), (1, m + 1), (1, m)]
            patch.add(mesh, [rows[i, k] for i, k in corners], [(wide[k] if i == 0 else -wide[k], deep[k]) for i, k in corners], inside=inside,
                      attrs=[((a, b)[i], ARC[points[k]], *rows[i, k]) for i, k in corners])


def add_tip(mesh, turns, density, island):
    """The first whorls are too small to tell apart: a low worn cone inside the line of the suture."""
    ring, top, patch = [shell_point(t, len(EDGE) - 1, 0.025) for t in turns], APEX + 0.045 * TIP, Patch(island)
    turned = 0.0
    for a, b, t, u in zip(ring, ring[1:], turns, turns[1:]):
        wide = np.arccos(np.clip(np.dot(unit(a - top), unit(b - top)), -1, 1))
        flat = [np.linalg.norm(p - top) * density * np.array((np.sin(w), np.cos(w))) for p, w in ((a, turned), (b, turned + wide))]
        turned += wide
        patch.add(mesh, [a, b, top], [*flat, (0, 0)], outward=TIP, attrs=[(1.0 + t, 0.95, *a), (1.0 + u, 0.95, *b), (1.9, 0.80, *top)])


# The left side, from the canal to the suture: the inner lip, and the way from its rounded edge up into the hollow beside the ridge
INNER = [np.array(p) + (0, LIP, 0) for p in ((-0.370, 0.025, -0.755), (-0.500, 0.0, -0.520), (-0.600, 0.005, -0.200), (-0.640, 0.010, 0.140),
                                             (-0.625, 0.005, 0.440), (-0.510, 0.010, 0.660), (-0.330, 0.045, 0.750))]


def shelf_lines(points):
    lines = []
    for i in points:
        edge, end = INNER[i], i in (0, len(INNER) - 1)
        share = np.clip((APEX[2] - edge[2]) / (APEX[2] - EDGE[0][2]), 0.30, 1)
        ridge = shell_point(-np.log(share) / np.log(WIDER), 0)
        way = unit((ridge - edge) * (1, 0, 1)) if not end else np.zeros(3)
        lines.append((edge, edge + 0.055 * way + (0, 0.085 * (not end), 0), ridge + 0.05 * way + (0, 0.03 + 0.12 * step(-0.1, 0.2, edge[2]), 0) if not end else edge + (0, 0.02, 0)))
    return lines


def add_shelf(mesh, points, density, island, rows=(0, 1, 2)):
    patch, lines = Patch(island), shelf_lines(points)
    along = np.concatenate([[0], np.cumsum([np.linalg.norm((a[0] + a[2] - b[0] - b[2]) / 2) for a, b in zip(lines, lines[1:])])])
    deep = [np.concatenate([[0], np.cumsum([np.linalg.norm(a - b) for a, b in zip(line, line[1:])])]) for line in lines]
    for n in range(len(lines) - 1):
        for k, m in zip(rows, rows[1:]):
            corners = [(n, k), (n + 1, k), (n + 1, m), (n, m)]
            patch.add(mesh, [lines[i][j] for i, j in corners], [(along[i] * density, -deep[i][j] * density) for i, j in corners], outward=(-1, 0.8, 0),
                      attrs=[(deep[i][j], *lines[i][j]) for i, j in corners])


ROOF = 0.17                         # how high above the edge the white inside closes; the foot reaches up to it


def add_inside(mesh, right, left, density, island, far=False):
    """Seen from below round the foot: the brown rim and the porcelain above it."""
    ring = [shell_point(0, j) for j in right] + [INNER[i] for i in reversed(left[1:-1])]
    middle = np.array([0.0, LIP, 0.0])
    top = [middle + (p - middle) * (0.80, 0, 0.80) + (0, ROOF * np.interp(p[2], (-0.85, -0.3), (0.3, 1)) * (1 if p[0] > -0.3 else 0.2), 0) for p in ring]
    n = len(ring)
    around = np.concatenate([[0], np.cumsum([np.linalg.norm(ring[(i + 1) % n] - ring[i]) for i in range(n)])])
    half = n // 2
    if not far:
        for first in (0, half):
            patch = Patch(island)
            for i in range(first, half if first == 0 else n):
                j = (i + 1) % n
                deep = np.linalg.norm(top[i] - ring[i]), np.linalg.norm(top[j] - ring[j])
                patch.add(mesh, [ring[i], ring[j], top[j], top[i]], [(around[i] * density, 0), (around[i + 1] * density, 0), (around[i + 1] * density, deep[1] * density), (around[i] * density, deep[0] * density)],
                          outward=(middle - ring[i]) * (1, 0, 1) - (0, 0.3, 0), attrs=[(0, *ring[i]), (0, *ring[j]), (1, *top[j]), (1, *top[i])])
        return
    patch = Patch(island)
    for i in range(1, n // 2):
        quad = [i - 1, i, n - 1 - i, (n - i) % n]
        patch.add(mesh, [middle + (ring[q] - middle) * (0.90, 0.5, 0.90) + (0, 0.02, 0) for q in quad], [(ring[q][0] * density, ring[q][2] * density) for q in quad], outward=(0, -1, 0), attrs=[(0.6, *ring[q]) for q in quad])


BARNACLES = [(0.075, 6.4, 0.105, 0.105), (0.150, 8.2, 0.080, 0.085), (0.045, 4.3, 0.070, 0.070)]      # turn, place on the edge, radius of the foot, height


def add_barnacles(mesh, density, sides=5):
    for turn, at, radius, height in BARNACLES:
        j = int(at)
        corners = np.array([shell_point(t, k) for t in (0, 2 * turn) for k in (j, j + 1)])
        share = at - j
        foot = (corners[0] + corners[2]) / 2 * (1 - share) + (corners[1] + corners[3]) / 2 * share
        up = unit(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
        up = up if up @ (foot - (0, 0.2, 0)) > 0 else -up
        side = unit(np.cross(up, (0.2, 0.3, 1)))
        ahead = np.cross(up, side)
        angles = 2 * np.pi * (np.arange(sides) + turn * 20) / sides
        low, high = ([foot + up * h + r * (np.cos(a) * side + np.sin(a) * ahead) for a in angles] for r, h in ((radius, -0.03), (radius * 0.50, height)))
        patch = Patch("barnacle")
        each, long = 2 * radius * np.sin(np.pi / sides) * density, (height + 0.03) * density * 1.15
        for i in range(sides):
            k = (i + 1) % sides
            patch.add(mesh, [low[i], low[k], high[k], high[i]], [(i * each, 0), ((i + 1) * each, 0), ((i + 0.75) * each, -long), ((i + 0.25) * each, -long)], inside=foot,
                      attrs=[(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)])
        top = Patch("barnacle_top")
        for tri in ((0, 1, 2, 3), (3, 4, 0)):
            top.add(mesh, [high[i] for i in tri], [(np.cos(angles[i]) * radius * 0.5 * density, np.sin(angles[i]) * radius * 0.5 * density) for i in tri], outward=up,
                    attrs=[(np.cos(angles[i]), np.sin(angles[i])) for i in tri])


ALL, LEFT = list(range(len(EDGE))), list(range(len(INNER)))


def add_shell(mesh):
    add_whorls(mesh, (0, 0.055, 0.125, 0.205, 0.290, 0.385, 0.50), ALL, SHELL_DENSITY, "shell")
    add_whorls(mesh, (0.50, 0.68, 0.88), ALL[6:], SHELL_DENSITY, "shell")
    add_tip(mesh, (0, 0.125, 0.290, 0.50, 0.68, 0.88), SHELL_DENSITY, "shell")
    add_shelf(mesh, LEFT, SHELF_DENSITY, "shelf")
    add_inside(mesh, ALL, LEFT, INNER_DENSITY, "inside")
    add_barnacles(mesh, 62)


def add_far_shell(mesh):
    add_whorls(mesh, (0, 0.07, 0.15, 0.26, 0.42), [0, 2, 4, 6, 8, 9, 11], 26, "shell_far")
    add_whorls(mesh, (0.42, 0.75), [4, 6, 8, 9, 11], 26, "shell_far")
    add_tip(mesh, (0, 0.15, 0.42, 0.75), 26, "shell_far")
    add_shelf(mesh, [0, 1, 2, 3, 4, 5, 6], 26, "shelf_far", (0, 2))
    add_inside(mesh, [0, 2, 4, 6, 8, 9, 11], [0, 1, 2, 3, 4, 5, 6], 16, "inside_far", far=True)


# ---------------------------------------------------------------------------------------------
# The soft body.

FOOT_X, FOOT_WIDE, FOOT_LONG, SPLIT = 0.010, 0.655, 0.930, 0.10
COLUMNS = 14
#        height, share of the outline: the thin margin lies on the ground, the flank bulges and goes up into the shell
FLANK = [(0.0, 1.0), (0.035, 1.0), (0.120, 0.975), (0.215, 0.760)]


def foot_point(column, columns, height, share):
    a = 2 * np.pi * column / columns
    wide = FOOT_WIDE * (1 + 0.05 * np.cos(2 * a))
    return np.array([FOOT_X + share * wide * np.sin(a), height, SPLIT - share * np.cos(a) * (FOOT_LONG + (SPLIT if np.cos(a) > 0 else -SPLIT))])


def add_foot(mesh, front, columns, flank, density, islands):
    """Half of the foot. The picture runs along the outline; the sole is seen from below."""
    quarter = columns / 4
    span = np.arange(-quarter, quarter + 0.01) if front else np.arange(quarter, 3 * quarter + 0.01)
    rings = [[foot_point(c, columns, h, s) for h, s in flank] for c in span]
    around = np.concatenate([[0], np.cumsum([np.linalg.norm(b[0] - a[0]) for a, b in zip(rings, rings[1:])])])
    side, sole = Patch(islands[0]), Patch(islands[1])
    deep = np.concatenate([[0], np.cumsum([np.hypot(h - g, 0.75 * (s - t)) for (g, s), (h, t) in zip(flank, flank[1:])])])
    for i in range(len(rings) - 1):
        for k in range(len(flank) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            points = [rings[a][b] for a, b in corners]
            side.add(mesh, points, [(around[a] * density, -deep[b] * density) for a, b in corners], outward=(points[0] + points[1]) * (1, 0, 1) / 2 - (0, 0, SPLIT) + (0, 0.05, 0),
                     attrs=[(around[a] + (0 if front else 7), p[1], p[0], p[2]) for (a, _), p in zip(corners, points)])
    last = len(rings) - 1
    for i in range((last + 1) // 2):
        quad = [rings[k][0] for k in (i, i + 1, last - 1 - i, last - i)]
        sole.add(mesh, quad, [(p[0] * density * 0.6, p[2] * density * 0.6) for p in quad], outward=(0, -1, 0), attrs=[(p[0], p[2]) for p in quad])


#        z      half width, top, bottom
HEAD = [(-0.60, 0.150, 0.225, 0.10), (-0.860, 0.140, 0.205, 0.075), (-0.965, 0.085, 0.140, 0.060)]
HEAD_PIVOT = (0.02, 0.17, -0.70)


def add_head(mesh, density, far=False):
    """A low broad snout, all but hidden under the front of the shell."""
    x = HEAD_PIVOT[0]
    rings = [[np.array(p) for p in ((x - w, low, z), (x - 0.62 * w, top, z), (x + 0.62 * w, top, z), (x + w, low, z))] for z, w, top, low in (HEAD if not far else HEAD[1:])]
    skin = Patch("head_far" if far else "head")
    spread = []
    for ring in rings:
        half, side = (ring[2][0] - ring[1][0]) / 2, np.linalg.norm(ring[1] - ring[0])
        spread.append([-half - side, -half, half, half + side])
    for a in range(len(rings) - 1):
        for k in range(3):
            corners = [(a, k), (a, k + 1), (a + 1, k + 1), (a + 1, k)]
            skin.add(mesh, [rings[i][m] for i, m in corners], [(spread[i][m] * density, rings[i][m][2] * density) for i, m in corners], outward=(k - 1, k == 1, 0),
                     attrs=[(spread[i][m], rings[i][m][2]) for i, m in corners])
    if not far:
        Patch("face").add(mesh, rings[-1], [(p[0] * density, -p[1] * density) for p in rings[-1]], outward=(0, 0, -1), attrs=[(p[0] - x, p[1]) for p in rings[-1]])


TENTACLE = [np.array(p) for p in ((0.085, 0.165, -0.850), (0.165, 0.180, -0.985), (0.270, 0.215, -1.120))]
SIPHON_ROOT = np.array([-0.180, LIP + 0.005, -0.810])
SIPHON = [np.array(p) for p in ((0.0, 0.0, 0.0), (-0.030, 0.015, -0.170), (-0.075, 0.075, -0.300))]     # from its root


def tube_ring(centre, along, radius, sides, turned=0.0):
    along = unit(along)
    up = unit(np.array([0, 1.0, 0]) - along * along[1])
    side = np.cross(along, up)
    return [centre + radius * (np.cos(a) * up + np.sin(a) * side) for a in 2 * np.pi * (np.arange(sides) + turned) / sides]


def add_tube(mesh, patch, rings, spots, breadth, density, first, middles):
    """Skin over rings. `spots` says how far along each ring lies; the picture runs once round it."""
    for i in range(len(rings) - 1):
        n = len(rings[i])
        for k in range(n):
            m = (k + 1) % n
            corners = [(i, k, k), (i, m, k + 1), (i + 1, m, k + 1), (i + 1, k, k)]
            patch.add(mesh, [rings[a][b] for a, b, _ in corners], [(spots[a] * density, c / n * breadth * density) for a, _, c in corners],
                      inside=(middles[i] + middles[i + 1]) / 2, attrs=[(spots[a], c / n) for a, _, c in corners], mirrored=not first)


def add_tentacle(mesh, side, patches, far=False):
    """The eye sits half way up, on the outer side, where the thick part ends."""
    line = [np.array((HEAD_PIVOT[0], 0, 0)) + p * (side, 1, 1) for p in TENTACLE]
    line = line[::2] if far else line
    first = "tentacle" not in patches
    if first:
        patches["tentacle"] = Patch("tentacle")
    way = unit(line[-1] - line[0])
    rings = [tube_ring(p, way, r, 3) for p, r in zip(line, (0.040, 0.030) if not far else (0.040,))]
    if side < 0:                                    # so that the same texel lies on the outer side of both
        rings = [[ring[0], ring[2], ring[1]] for ring in rings]
    rings.append([line[-1]] * 3)
    spots = np.concatenate([[0], np.cumsum([np.linalg.norm(q - p) for p, q in zip(line, line[1:])])])
    add_tube(mesh, patches["tentacle"], rings, spots, 0.20, 84, first, line)


def add_siphon(low, high, patches, far=False):
    """A short dark tube that looks out of the notch at the front end of the shell; its end is open."""
    line = [SIPHON_ROOT + p for p in SIPHON]
    line = line[::2] if far else line
    if not far:
        patches["siphon"], patches["siphon_end"] = Patch("siphon"), Patch("siphon_end")
    ways = [SIPHON[1], SIPHON[2], SIPHON[2] - SIPHON[1]]
    chosen, sides = ((0, 1, 2), 5) if not far else ((0, 2), 3)
    rings = [tube_ring(p, ways[c], (0.066, 0.060, 0.044)[c], sides, 0.5) for p, c in zip(line, chosen)]
    spots = [0, 0.175, 0.330] if not far else [0, 0.330]
    for i, mesh in enumerate((low, high) if not far else (low,)):
        add_tube(mesh, patches["siphon"], rings[i:i + 2], spots[i:i + 2], 0.30, 84, not far, line[i:i + 2])
    if not far:
        around = [(np.sin(t), np.cos(t)) for t in 2 * np.pi * (np.arange(5) + 0.5) / 5]
        for some in ((0, 1, 2, 3), (3, 4, 0)):
            patches["siphon_end"].add(high, [rings[2][i] for i in some], [(4.4 * around[i][0], 4.4 * around[i][1]) for i in some], outward=ways[2], attrs=[around[i] for i in some])


OPERCULUM = np.array([0.10, 0.262, 0.420])          # on the back of the foot behind, under the shell
OPERCULUM_SIZE = (0.130, 0.230)                     # half its width and length


def add_operculum(mesh):
    patch, (w, l) = Patch("operculum"), OPERCULUM_SIZE
    ring = [(np.sin(a), np.cos(a)) for a in np.radians([0, 60, 120, 180, 240, 300])]
    for quad in ((0, 1, 2, 3), (3, 4, 5, 0)):
        patch.add(mesh, [OPERCULUM + (w * 1.1 * ring[i][0], 0, l * ring[i][1]) for i in quad], [(ring[i][0] * w * 60, ring[i][1] * l * 60) for i in quad], outward=(0, 1, 0), attrs=[ring[i] for i in quad])


SIDES = (("right", 1), ("left", -1))


def build():
    Patch.every.clear()
    model, patches = Model(NAME, WIDTH, HEIGHT), {}
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0, 0))
    add_shell(model.bone("shell", "body", (0, LIP, 0)))
    add_foot(model.bone("foot", "body", (0, 0, 0)), True, COLUMNS, FLANK, SOFT_DENSITY, ("foot", "sole"))
    add_foot(model.bone("foot_rear", "foot", (0, 0, SPLIT)), False, COLUMNS, FLANK, SOFT_DENSITY, ("foot", "sole"))
    add_head(model.bone("head", "body", HEAD_PIVOT), 60)
    for name, side in SIDES:
        add_tentacle(model.bone(f"tentacle_{name}", "head", np.array((HEAD_PIVOT[0], 0, 0)) + TENTACLE[0] * (side, 1, 1)), side, patches)
    add_siphon(model.bone("siphon", "body", SIPHON_ROOT), model.bone("siphon_tip", "siphon", SIPHON_ROOT + SIPHON[1]), patches)
    add_operculum(model.bone("operculum", "body", OPERCULUM))

    far = model.far = {name: Mesh() for name in model.bones if name not in ("root", "body")}
    add_far_shell(far["shell"])
    for name, front in (("foot", True), ("foot_rear", False)):
        add_foot(far[name], front, 8, [(0.0, 1.0), (0.215, 0.80)], 24, ("foot_far", "sole_far"))
    add_head(far["head"], 30, far=True)
    for name, side in SIDES:
        add_tentacle(far[f"tentacle_{name}"], side, patches, far=True)
    add_siphon(far["siphon"], None, patches, far=True)
    return model, pack([p for p in Patch.every if any(not f.mirrored for f in p.faces)])


# ---------------------------------------------------------------------------------------------
# Painting.

SHELL = [(43, 37, 36), (76, 67, 63), (112, 101, 93), (150, 138, 126), (202, 192, 178)]
RIBS = 15                           # from the canal to the suture


def paint_shell(attrs, fine=True):
    """Broad flattened ribs, crossed by lamellae that rise to scales on them; pink crust and little barnacles on the older part."""
    turn, arc = attrs[..., 0], attrs[..., 1]
    x, y, z = attrs[..., 2], attrs[..., 3], attrs[..., 4]
    cloud = 0.6 * noise(3.0 * x + 20, 3.0 * z + 2.0 * y + 9, 3) + 0.4 * noise(8 * x + 3 * y + 40, 8 * z + 40, 4)
    tone = 0.42 + 0.34 * (cloud - 0.5)
    rib = arc * RIBS + 0.12 * np.sin(turn * 40)
    share = rib - np.floor(rib)
    crest = step(0.10, 0.28, share) * step(1.0, 0.82, share)                    # broad and flat, with narrow furrows between
    tone = tone + 0.24 * crest - 0.20
    size = WIDER ** -turn
    if fine:
        # lamellae: steps in the growth of the edge, equally far apart whatever the size of the whorl then, and bent back on the ribs
        grown = (1 - size) * 1.10 + 0.007 * np.cos(2 * np.pi * rib) + 0.030 * noise(arc * 9, turn * 9, 5)
        line = grown * 14
        at = line - np.floor(line)
        strong = (0.45 + 0.55 * noise(np.floor(line) * 3.7, arc * 13, 6)) * step(0.10, 0.2, size)
        tone = tone + (0.15 * step(0.55, 0.92, at) - 0.08 * step(0.25, 0.0, at)) * strong * (0.4 + 0.6 * crest)
    tone = tone + 0.08 * step(0.30, 0.90, y) - 0.10 * step(0.34, 0.17, y)
    colour = ramp(tone, [0.10, 0.30, 0.50, 0.68, 0.95], SHELL)
    colour = mix(colour, colour * (0.98, 0.90, 1.02), step(0.35, 0.65, noise(2.2 * x + 5, 2.2 * z + 60, 8)))     # a breath of violet
    colour = mix(colour, colour * (1.03, 1.0, 0.86), 0.9 * step(0.55, 0.80, noise(2.6 * x + 35, 2.6 * z + 20, 9)))
    # crusts of pink coralline algae
    crust = 0.7 * noise(4.6 * x + 11, 4.6 * z + 3 * y + 31, 14) + 0.3 * noise(15 * x + 70, 15 * z + 9 * y + 70, 15)
    colour = mix(colour, colour * 0.35 + np.array((168, 110, 122)) * 0.58, 0.60 * step(0.68, 0.76, crust))
    colour = mix(colour, (196, 184, 170), 0.55 * step(0.45, 0.15, size) * step(0.35, 0.75, cloud))               # the worn tip
    if fine:                                                                    # young barnacles, two or three texels wide
        u, v = arc * 19, turn * 28
        ix, iy = np.floor(u), np.floor(v)
        away = np.hypot(u - ix - 0.3 - 0.4 * cell_random(ix, iy, 21), v - iy - 0.3 - 0.4 * cell_random(ix, iy, 22))
        there = (cell_random(ix, iy, 23) > 0.86) & (turn > 0.02) & (size > 0.4) & (arc < 0.93)
        colour = mix(colour, (202, 192, 176), 0.85 * there * step(0.24, 0.16, away))
    colour = mix(colour, (72, 50, 56), 0.70 * step(0.012, 0.004, turn))         # the dark fresh edge
    texel = cell_random(np.floor((x + 2 * y) * 60), np.floor((z - y) * 60), 13)
    return colour * (1 + 0.05 * (texel - 0.5))[..., None]


def paint_shelf(attrs):
    """Fine even lamellae beside the ridge, smoother and paler than the rest, dark in the hollow."""
    deep, x, y, z = (attrs[..., i] for i in range(4))
    tone = 0.46 + 0.25 * (noise(3 * x + 5, 4 * z + 9, 24) - 0.5) + 0.07 * np.sin(z * 58 + 9 * deep)
    tone = tone - 0.42 * step(0.14, 0.42, deep) + 0.07 * step(0.13, 0.08, deep)
    colour = ramp(tone, [0.05, 0.30, 0.50, 0.68, 0.95], [np.array(c) * (1.0, 0.98, 0.97) for c in SHELL])
    return mix(colour, (72, 50, 56), 0.70 * step(0.030, 0.010, deep))


def paint_inside(attrs):
    """0 at the edge, 1 at the roof."""
    t, x, z = attrs[..., 0], attrs[..., 1], attrs[..., 3]
    t = t + 0.14 * (noise(9 * x + 9, 9 * z + 9, 26) - 0.5)
    return ramp(t, [0.08, 0.26, 0.42, 0.75, 1.0], [(74, 46, 46), (132, 96, 88), (214, 200, 188), (226, 216, 204), (168, 152, 142)])


def paint_barnacle(attrs):
    around, up = attrs[..., 0], attrs[..., 1]
    plate = np.abs(around - np.round(around))
    colour = ramp(up, [0, 0.45, 1], [(138, 124, 112), (186, 174, 158), (222, 214, 198)])
    return mix(colour, colour * 0.72, step(0.16, 0.06, plate))


def paint_barnacle_top(attrs):
    out = np.hypot(attrs[..., 0], attrs[..., 1])
    return ramp(out, [0.50, 0.68], [(40, 32, 32), (212, 204, 188)])


CREAM, PALE, DARK, OLIVE = (176, 170, 140), (204, 199, 172), (44, 44, 40), (92, 90, 72)


def marbled(u, v, seed, dark=0.5, size=1.0):
    """Cream blotches and veins on black, as the living animal has them."""
    u, v = u / size, v / size
    warp = 0.5 * noise(u * 5 + 3, v * 5 + 7, seed + 3)
    field = 0.66 * noise(u * 9 + 40 + warp, v * 9 + 40 - warp, seed) + 0.34 * noise(u * 21 + 50, v * 21 + 50, seed + 1)
    light = step(dark - 0.05, dark + 0.12, field)
    colour = ramp(noise(u * 4 + 9, v * 4 + 9, seed + 2), [0.25, 0.75], [CREAM, PALE])
    base = ramp(noise(u * 12 + 90, v * 12 + 90, seed + 4), [0.3, 0.8], [DARK, (76, 74, 60)])
    return mix(base, colour, light)


def paint_foot(attrs):
    y, x, z = attrs[..., 1], attrs[..., 2] - FOOT_X, attrs[..., 3]
    along = z + np.where(z < SPLIT, np.abs(x), 2 * FOOT_WIDE * 0.95 - np.abs(x))    # grows from the front to the rear, without a seam
    colour = marbled(along + 5, y * 1.3 + 0.30 * x + 2, 33, 0.47)
    colour = mix(colour, OLIVE, 0.35 * step(0.06, 0.02, y))
    colour = mix(colour, CREAM, 0.75 * step(0.018, 0.006, y))                   # the thin pale margin
    return mix(colour, colour * 0.42, step(0.145, 0.205, y))                    # under the shell


def paint_sole(attrs):
    x, z = attrs[..., 0], attrs[..., 1]
    colour = ramp(noise(x * 6 + 9, z * 6 + 9, 36), [0.2, 0.8], [(206, 190, 160), (222, 208, 180)])
    out = np.hypot((x - FOOT_X) / FOOT_WIDE, z / FOOT_LONG)
    return mix(colour, (120, 108, 84), 0.6 * step(0.86, 0.96, out))


def paint_head(attrs):
    return marbled(attrs[..., 0] + 3, attrs[..., 1] + 3, 41, 0.58, 1.1)


def paint_face(attrs):
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = marbled(attrs[..., 0] + 3, y + 3, 43, 0.58, 1.1)
    return mix(colour, (120, 88, 76), 0.8 * (x < 0.028) * (y < 0.098))          # the mouth


def paint_tentacle(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0, 0.17, 0.24, 0.36], [(66, 62, 52), (48, 46, 42), (30, 30, 30), (28, 28, 28)])
    colour = mix(colour, CREAM, 0.8 * (noise(s * 34 + 5, q * 5, 45) > 0.66) * (s < 0.27))
    ring = np.hypot((s - 0.150) / 0.030, (q - 0.36) / 0.17)
    colour = mix(colour, (222, 212, 176), 0.95 * step(1.15, 0.95, ring))        # the eye in its pale spot
    return mix(colour, (12, 12, 14), 1.0 * (ring < 0.60))


def paint_siphon(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    around = np.minimum(q, 1 - q)                                               # no seam where the picture closes
    colour = ramp(s, [0, 0.15, 0.33], [(70, 66, 54), (44, 42, 38), (28, 27, 27)])
    return mix(colour, CREAM, 0.75 * (noise(s * 26 + 4, around * 9 + 4, 47) > 0.70) * (s < 0.27))


def paint_siphon_end(attrs):
    return mix(np.full((*attrs.shape[:-1], 3), (92, 84, 70), float), (18, 16, 16), np.hypot(attrs[..., 0], attrs[..., 1]) < 0.62)


def paint_operculum(attrs):
    """Horn with lines of growth round a point at its edge."""
    x, z = attrs[..., 0], attrs[..., 1]
    rings = np.hypot(x + 0.75, z) / 1.8
    colour = ramp(rings, [0.0, 0.5, 1.0], [(74, 34, 30), (124, 58, 40), (150, 82, 54)])
    return mix(colour, (66, 30, 34), 0.6 * (np.floor(rings * 9) % 2 == 1))


PAINTERS = {"shell": paint_shell, "shell_far": paint_shell, "shelf": paint_shelf, "shelf_far": paint_shelf, "inside": paint_inside, "inside_far": paint_inside,
            "barnacle": paint_barnacle, "barnacle_top": paint_barnacle_top, "foot": paint_foot, "foot_far": paint_foot, "sole": paint_sole, "sole_far": paint_sole,
            "head": paint_head, "head_far": paint_head, "face": paint_face, "tentacle": paint_tentacle, "siphon": paint_siphon, "siphon_end": paint_siphon_end,
            "operculum": paint_operculum}


def every_face(model):
    return [face for mesh in [b.mesh for b in model.bones.values()] + list(model.far.values()) for face in mesh.faces]


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(every_face(model), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    faces = every_face(model)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = every_face(model)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations. A pose says where each bone is; from that follows what it does relative to its parent.

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    """Front up, right side down, turned to the right; degrees."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Rig:
    def __init__(self, model):
        self.pivots = {b.name: np.array(b.pivot, float) for b in model.bones.values()}
        self.parents = {b.name: b.parent for b in model.bones.values()}
        self.shell = np.array([p for f in model.mesh("shell").faces for p in f.points])


class Pose:
    def __init__(self, rig):
        self.rig = rig
        self.local, self.space = {}, {}     # turn, shift and size relative to the parent; turn times size and place in the model

    def there(self, bone):
        """The way from the resting place to the present one: a point p is now at matrix @ p + offset."""
        if bone not in self.space:
            turn, shift, size = self.local.get(bone, (np.eye(3), np.zeros(3), np.ones(3)))
            pivot = self.rig.pivots[bone]
            matrix = turn @ np.diag(size)
            offset = pivot + shift - matrix @ pivot
            if self.rig.parents[bone]:
                above, place = self.there(self.rig.parents[bone])
                matrix, offset = above @ matrix, above @ offset + place
            self.space[bone] = matrix, offset
        return self.space[bone]

    def at(self, bone, point):
        matrix, offset = self.there(bone)
        return matrix @ point + offset

    def move(self, bone, turn=np.eye(3), shift=(0, 0, 0), size=1.0):
        """Relative to the parent."""
        self.local[bone] = turn, np.asarray(shift, float), np.ones(3) * size

    def put(self, bone, turn, pivot, size=1.0):
        """For a bone right under the body: how it is turned, where its pivot is, how large it is."""
        self.move(bone, turn, np.asarray(pivot) - self.rig.pivots[bone], size)


def make_clip(rig, length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    poses = {}

    def at(phase, bone):
        if phase not in poses:
            poses[phase] = pose_at(phase)
        return poses[phase].local.get(bone, (np.eye(3), np.zeros(3), np.ones(3)))
    phases = [i / steps for i in range(steps)]
    for bone in rig.pivots:
        turns, shifts, sizes = zip(*(at(p, bone) for p in phases))
        if max(np.abs(t - np.eye(3)).max() for t in turns) > 1e-4:
            clip.rotate(bone, lambda phase, bone=bone: angles(at(phase, bone)[0]))
        if np.abs(shifts).max() > 5e-4:
            clip.track(bone, "position", lambda phase, bone=bone: at(phase, bone)[1] * (-1, 1, 1))
        if np.abs(np.array(sizes) - 1).max() > 1e-3:
            clip.track(bone, "scale", lambda phase, bone=bone: at(phase, bone)[2])
    return clip


def animations(model):
    sine, rig, clips = animkit.sine, Rig(model), {}

    def idle(phase):
        """Creeps very slowly: muscle waves run along the foot, and the heavy shell follows them a little. The sole stays on the ground."""
        pose = Pose(rig)
        ahead, behind = (np.array([1 + 0.018 * sine(phase, 3, lag), 1.0, 1 + 0.014 * sine(phase, 3, lag + 90)]) for lag in (110, 0))
        pose.move("foot", size=ahead)
        pose.move("foot_rear", size=behind / ahead)
        turn = tilt(0.7 * sine(phase, 2, 80), 1.1 * sine(phase, 1, 30))
        pose.put("shell", turn, rig.pivots["shell"] + (0.003 * sine(phase), 0.006 + 0.006 * sine(phase, 2), 0.008 * sine(phase, 1, 90)))
        pose.put("operculum", np.eye(3), pose.at("foot_rear", OPERCULUM))
        pose.put("head", tilt(1.5 * sine(phase, 2, 40), 0, 4 * sine(phase, 1, 60)), rig.pivots["head"] + (0, 0, 0.018 * sine(phase, 2)))
        for (name, side), lag in zip(SIDES, (0, 140)):
            pose.move(f"tentacle_{name}", tilt(7 * sine(phase, 2, lag), 0, 10 * sine(phase, 1, lag + 60)))
        pose.put("siphon", tilt(3 * sine(phase, 2, 50), 0, 8 * sine(phase)), pose.at("shell", SIPHON_ROOT))
        pose.move("siphon_tip", tilt(5 * sine(phase, 2, 110), 0, 14 * sine(phase, 1, 45)))
        return pose
    clips["idle"] = make_clip(rig, 8.0, 96, idle)

    low = rig.shell[:, 1].min()

    def hide(phase):
        """It clamps the shell to the ground, as no lid could close so wide an opening; all else is small and out of sight below it."""
        pose, breath = Pose(rig), sine(phase)
        pose.put("shell", np.eye(3), rig.pivots["shell"] + (0, 0.004 - low + 0.003 * breath, 0))
        for bone in ("foot", "head", "siphon", "operculum"):
            pose.put(bone, np.eye(3), (0.10, 0.10, 0.10), 0.05)
        return pose
    clips["hide"] = make_clip(rig, 3.6, 24, hide)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal, rows = build()
    every, shell = (np.array([p for f in faces for p in f.points]) for faces in (animal.faces(), animal.mesh("shell").faces))
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar; {rows} rows of the texture used")
    print({name: (len(b.mesh.faces), len(animal.far[name].faces) if name in animal.far else 0) for name, b in animal.bones.items()})
    print("all from", np.round(every.min(axis=0), 3), "to", np.round(every.max(axis=0), 3))
    print("shell from", np.round(shell.min(axis=0), 3), "to", np.round(shell.max(axis=0), 3))
    assert len(animal.faces()) <= 235 and animal.far_faces() <= 100
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.2, 0.1, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
