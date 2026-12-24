"""Common whelk (Buccinum undatum), alive and creeping: model, texture and animations.

    python tools/species/common_whelk.py            writes the three asset files
    python tools/species/common_whelk.py --layout   writes a texture that shows the layout instead

A grown one at real size, 16 units to the block. Its length is that of the shell, 8 cm or 1.28 units from the tip to the end of
the canal. It stands on the ground, y = 0, with its head towards -Z.

The shell is wound to the right and computed as a spiral: every whorl is the next one shrunk by the same share. The edges between
its faces are the crests of the folds that run across the whorls; the texture paints the hollows between them. Every part lies
on a patch of the texture of its own; `pack` finds the places.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "common_whelk"
WIDTH, HEIGHT = 256, 256
LENGTH = 1.28
SHELL_DENSITY, SOFT_DENSITY, FAR_DENSITY = 92, 72, 44     # texels to the unit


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
# The shell. In shares of its height: r from the axis, h from the tip down.

BLUNT = 0.036                       # the very tip is worn off
SHELL = LENGTH / (1 - BLUNT)
SHRINK = 0.66                       # from one whorl to the one above it
FOLDS = 14                          # to the whorl
#           suture          shoulder        widest          base            round the front end of the canal
PROFILE = [(0.160, 0.408), (0.284, 0.498), (0.311, 0.642), (0.284, 0.800), (0.226, 0.930), (0.132, 1.000)]
SPIRE = PROFILE[:3]                 # below its widest part a whorl is under the next one
# The folds, and with them the edge of the opening, are bent: near the suture and at the base they are ahead. In whorls.
LEAN = {0.408: -0.030, 0.498: -0.004, 0.642: 0.004, 0.800: -0.010, 0.930: -0.020, 1.000: -0.030}
# The front end is broad and blunt: its rows climb late in the whorl (the power) instead of evenly, by this share.
LEVEL, STAY = 3.0, {0.800: 0.30, 0.930: 0.75, 1.000: 1.0}
TIP = unit((np.sin(np.radians(9)), np.sin(np.radians(3)), np.cos(np.radians(9))))   # back, a little to its right and up
ROLL = 33                           # how far the outer lip reaches down from level
MOUTH = (0.165, 0.700)              # the middle of the opening
CLEAR = 0.105                       # from the ground to the lowest point of the shell


def shell_axes():
    level = unit(np.cross(TIP, (0, -1, 0)))
    lip = about(TIP, -ROLL) @ level
    lip = lip if lip[1] < 0 else about(TIP, ROLL) @ level
    return np.cross(lip, TIP), lip


LOOKS, LIP = shell_axes()


def coil(turn, r, h, lean=0.0):
    """`turn` counts whorls from the edge of the opening back towards the tip."""
    size, a = SHRINK ** turn, 2 * np.pi * (turn + lean)
    out = np.cos(a) * LIP - np.sin(a) * LOOKS
    late = STAY.get(h, 0) * (turn - turn ** LEVEL)
    return SHELL * (size * r * out - size * SHRINK ** -late * h * TIP)


def place_shell():
    every = np.array([coil(t, r, h, LEAN[h]) for t in np.linspace(0, 1, 29) for r, h in PROFILE] + [-SHELL * BLUNT * TIP])
    low, high = every.min(axis=0), every.max(axis=0)
    return np.array([-(low[0] + high[0]) / 2, CLEAR - low[1], -(low[2] + high[2]) / 2])


APEX = place_shell()                # where all whorls would end


def shell_point(turn, r, h, lean=0.0):
    return APEX + coil(turn, r, h, lean)


def outwards(point):
    way = point - APEX
    return way - TIP * np.dot(way, TIP)


def add_whorls(mesh, start, end, pieces, profile, density, island, flare=0.0):
    """One strip of the texture from suture to base for each piece, so that no texel is stretched."""
    turns = np.linspace(start, end, pieces + 1)
    r, h = np.transpose(profile)
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(h)))])
    for a, b in zip(turns, turns[1:]):
        patch = Patch(island)
        rows = np.array([[shell_point(t, r[j] * (1 + flare * (t == 0 and 0 < j < len(r) - 1)), h[j], LEAN[h[j]]) for j in range(len(r))] for t in (a, b)])
        wide = np.linalg.norm(rows[0] - rows[1], axis=1) * density / 2
        deep = np.cumsum(np.linalg.norm(np.diff(rows, axis=1, prepend=rows[:, :1]), axis=2), axis=1) * density
        for j in range(len(r) - 1):
            corners = [(0, j), (0, j + 1), (1, j + 1), (1, j)]
            points = [rows[i, m] for i, m in corners]
            patch.add(mesh, points, [(wide[m] * (1 if i == 0 else -1), deep[i, m]) for i, m in corners], outward=outwards(np.mean(points, axis=0)),
                      attrs=[((a, b)[i], arc[m], *rows[i, m]) for i, m in corners])


def add_tip(mesh, start, pieces, density, island):
    """The first whorls are too small to tell apart: a blunt cone."""
    ring = [shell_point(t, *SPIRE[-1]) for t in start + np.linspace(0, 1, pieces + 1)[:-1]]
    top = APEX - SHELL * BLUNT * TIP
    patch = Patch(island)
    long = np.linalg.norm(ring[0] - top) * density
    each = np.linalg.norm(ring[0] - ring[1]) / np.linalg.norm(ring[0] - top)
    for i in range(pieces):
        j = (i + 1) % pieces
        flat = [(long * np.sin(a), long * np.cos(a)) for a in ((i - pieces / 2) * each, (i + 1 - pieces / 2) * each)]
        patch.add(mesh, [ring[i], ring[j], top], [*flat, (0, 0)], inside=np.mean(ring, axis=0) - 0.01 * TIP,
                  attrs=[(start + 0.4, 0.2, *ring[i]), (start + 0.4, 0.2, *ring[j]), (start + 0.4, 0.05, *top)])


FLARE = 0.045       # the edge of the outer lip turns out a little
DEEP = 0.15         # how many whorls behind the edge the dark begins


def rim(turn, share=1.0, flare=0.0):
    """Round the opening: along the outer lip to the canal, back up the pillar and the wall, which is the whorl before."""
    centre = np.array(MOUTH)
    points = [(r * (1 + flare * (0 < i < 5)), h, LEAN[h]) for i, (r, h) in enumerate(PROFILE)]
    points += [(SHRINK * r * sunk, SHRINK * h, LEAN[h]) for (r, h), sunk in zip((PROFILE[5], PROFILE[3], PROFILE[2]), (1.0, 0.97, 0.90))]
    points[0] = points[0][0] * 0.90, *points[0][1:]     # the wall itself is that whorl's outside
    return [shell_point(turn, *(centre + share * (np.array((r, h)) - centre)), lean * share) for r, h, lean in points]


def add_opening(mesh, density, island, far=False):
    """White porcelain behind the edge, then darkness."""
    flat = [(p[0] * SHELL * density, p[1] * SHELL * density) for p in [*PROFILE, *(np.array(PROFILE[i]) * SHRINK for i in (5, 3, 2))]]
    if far:
        end, quads = rim(0.01, 0.85), [(0, 1, 3, 8), (3, 4, 5, 8)]     # clear of the few flat pieces of the lip
        end[5] = rim(0.01, 0.99)[5]
    else:
        edge, end = rim(0, flare=FLARE), rim(DEEP, 0.84)
        middle = np.mean(edge + end, axis=0)
        for i in range(len(edge)):
            j = (i + 1) % len(edge)
            points = [edge[i], edge[j], end[j], end[i]]
            wide = [np.linalg.norm(points[0] - points[1]) * density / 2, np.linalg.norm(points[2] - points[3]) * density / 2]
            deep = np.linalg.norm(points[0] + points[1] - points[2] - points[3]) * density / 2
            Patch(island).add(mesh, points, [(-wide[0], 0), (wide[0], 0), (wide[1], deep), (-wide[1], deep)], outward=middle - np.mean(points, axis=0),
                              attrs=[(0, *points[0]), (0, *points[1]), (1, *points[2]), (1, *points[3])])
        quads = [(0, 1, 2, 8), (2, 3, 7, 8), (3, 4, 6, 7), (4, 5, 6)]
    patch = Patch(island)
    for quad in quads:
        patch.add(mesh, [end[i] for i in quad], [flat[i] for i in quad], outward=LOOKS, attrs=[(1.0 if far else 1.6, *end[i]) for i in quad])


def add_pillar(mesh, density, island, pieces=FOLDS):
    """Closes the base between the end of the canal and the line on which the whorl ends round the pillar."""
    line = [shell_point(i / pieces, *PROFILE[-1], LEAN[1.0]) for i in range(pieces + 1)]
    end, patch, turned = line[0], Patch(island), 0.0
    for some in (*((i, i + 1, i + 2) for i in range(1, pieces - 2, 2)), (pieces - 1, pieces)):
        ways, flat = [line[i] - end for i in some], []
        for i, way in enumerate(ways):
            if i:
                turned += np.arccos(np.clip(np.dot(unit(ways[i - 1]), unit(way)), -1, 1))
            flat.append(np.linalg.norm(way) * density * np.array([np.sin(turned), np.cos(turned)]))
        points = [end, *(line[i] for i in some)]
        patch.add(mesh, points, [(0, 0), *flat], outward=outwards(np.mean(points, axis=0)), attrs=[end, *(line[i] for i in some)])


def add_shell(mesh):
    add_whorls(mesh, 0, 1, FOLDS, PROFILE, SHELL_DENSITY, "shell", FLARE)
    add_whorls(mesh, 1, 2, FOLDS, SPIRE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 2, 3, 8, SPIRE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 3, 4, 5, SPIRE, SHELL_DENSITY, "shell")
    add_pillar(mesh, 60, "pillar")
    add_tip(mesh, 4, 5, SHELL_DENSITY, "shell")
    add_opening(mesh, 60, "opening")


def add_far_shell(mesh):
    add_whorls(mesh, 0, 1, 8, [PROFILE[i] for i in (0, 1, 3, 4, 5)], FAR_DENSITY, "shell_far")
    add_whorls(mesh, 1, 2, 7, SPIRE, FAR_DENSITY, "shell_far")
    add_whorls(mesh, 2, 3, 5, SPIRE, FAR_DENSITY, "shell_far")
    add_pillar(mesh, FAR_DENSITY, "pillar_far", 8)
    add_tip(mesh, 3, 4, FAR_DENSITY, "shell_far")
    add_opening(mesh, FAR_DENSITY, "opening_far", far=True)


# ---------------------------------------------------------------------------------------------
# The soft body.

#        z      half width, of the back   its height
FOOT = [(-0.830, 0.120, 0.080, 0.045), (-0.730, 0.262, 0.130, 0.070), (-0.520, 0.318, 0.130, 0.150), (-0.200, 0.276, 0.125, 0.215), (0.120, 0.262, 0.105, 0.165)]
REAR = [(0.08, 0.262, 0.104, 0.167), (0.42, 0.220, 0.112, 0.112), (0.72, 0.060, 0.030, 0.040)]
EDGE = (0.034, 0.034)               # the thin margin: how far in and up its upper edge lies


def add_foot(mesh, stations, front, patches, far=False):
    """The picture of a flank hangs from the margin, so that this runs straight; back and sole are seen from above and below."""
    if not far:
        patches[front] = {1: Patch("foot"), -1: Patch("foot"), 0: Patch("foot"), 2: Patch("sole")}
    parts = patches[front]
    lines = []
    for z, w, t, h in stations:
        flank = np.hypot(w - EDGE[0] - t, h - EDGE[1])
        line = [((t, h, z), np.hypot(*EDGE) + flank), ((w - EDGE[0], EDGE[1], z), np.hypot(*EDGE)), ((w, 0, z), 0.0)]
        lines.append(line[::2] if far else line)

    def put(patch, corners, outward, flat):
        points = [c[0] for c in corners]
        parts[patch].add(mesh, points, flat, outward=outward, attrs=[(p[0], p[2], p[1]) for p in points], mirrored=far)

    def corner(line, k, side):
        (x, y, z), up = line[k]
        return (x * side, y, z), (up * side * SOFT_DENSITY, z * SOFT_DENSITY)

    def across(a, b, k, patch, way):
        corners = [corner(a, k, 1), corner(a, k, -1), corner(b, k, -1), corner(b, k, 1)]
        put(patch, corners, (0, way, 0), [(c[0][0] * SOFT_DENSITY, c[0][2] * SOFT_DENSITY) for c in corners])
    last = len(lines[0]) - 1
    for n, (a, b) in enumerate(zip(lines, lines[1:])):
        for side in (1, -1):
            for k in range(last):
                corners = [corner(a, k, side), corner(a, k + 1, side), corner(b, k + 1, side), corner(b, k, side)]
                put(side, corners, (side, 0.6, 0), [c[1] for c in corners])
        if not front or n < len(lines) - (2 if far else 3):       # the rest of its middle is inside the shell
            across(a, b, 0, 0, 1)
        across(a, b, last, 2, -1)
    # the blunt end goes on from the back
    line, ahead = lines[0 if front else -1], -1 if front else 1
    corners = [corner(line, 0, 1), corner(line, last, 1), corner(line, last, -1), corner(line, 0, -1)]
    put(0, corners, (0, 0, ahead), [(c[0][0] * SOFT_DENSITY, (c[0][2] + ahead * (line[0][0][1] - c[0][1])) * SOFT_DENSITY) for c in corners])


#        z      half width, top, bottom
HEAD = [(-0.34, 0.165, 0.290, 0.070), (-0.590, 0.112, 0.218, 0.062), (-0.735, 0.052, 0.118, 0.055)]
HEAD_PIVOT = (0, 0.15, -0.45)


def add_head(mesh, patches, far=False):
    """A small snout under the front end of the shell."""
    if not far:
        patches["head"] = Patch("head")
    rings = [[(-w, low, z), (-0.62 * w, top, z), (0.62 * w, top, z), (w, low, z)] for z, w, top, low in HEAD]
    d = SOFT_DENSITY
    spread = []
    for ring in rings:
        half, side = 0.62 * abs(ring[0][0]), ring[1][1] - ring[0][1]
        spread.append([-half - side, -half, half, half + side])
    steps = [(0, 1), (1, 2)] if not far else [(0, 2)]
    for a, b, k in [(a, b, k) for a, b in steps for k in range(3)]:
        corners = [(a, k), (a, k + 1), (b, k + 1), (b, k)]
        points = [rings[i][m] for i, m in corners]
        patches["head"].add(mesh, points, [(spread[i][m] * d, rings[i][m][2] * d) for i, m in corners], outward=((k - 1), k == 1, 0),
                            attrs=[(spread[i][m], rings[i][m][2], 0) for i, m in corners], mirrored=far)
    if far:
        return
    face = patches["face"] = Patch("face")
    face.add(mesh, rings[-1], [(p[0] * d, -p[1] * d) for p in rings[-1]], outward=(0, 0, -1), attrs=rings[-1])


TENTACLE = [np.array(p) for p in ((0.060, 0.150, -0.640), (0.122, 0.176, -0.760), (0.215, 0.235, -0.965))]
SIPHON = [np.array(p) for p in ((0.0, 0.0, 0.0), (0.0, 0.055, -0.165), (0.0, 0.180, -0.330))]     # from its root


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
    """The eye sits on a swelling near its foot, on the outer side."""
    line = [p * (side, 1, 1) for p in TENTACLE]
    if far:
        line = line[::2]
    first = "tentacle" not in patches
    if first:
        patches["tentacle"] = Patch("tentacle")
    way = unit(line[-1] - line[0])
    radii = (0.036, 0.029) if not far else (0.036,)
    rings = [tube_ring(p, way, r, 3) for p, r in zip(line, radii)]
    if side < 0:                                    # so that the same texel lies on the outer side of both
        rings = [[ring[0], ring[2], ring[1]] for ring in rings]
    rings.append([line[-1]] * 3)
    spots = np.concatenate([[0], np.cumsum([np.linalg.norm(q - p) for p, q in zip(line, line[1:])])])
    add_tube(mesh, patches["tentacle"], rings, spots, 0.18, 100, first, line)


def siphon_root():
    """In the notch: close behind the first edge of the blunt front end, on the side of the pillar."""
    return shell_point(0.07, *PROFILE[-1], LEAN[1.0]) + (-0.055, 0.015, 0.125)


SIPHON_ROOT = siphon_root()


def add_siphon(low, high, patches, far=False):
    """A tube, slit along its underside; its end is open."""
    line = [SIPHON_ROOT + p for p in SIPHON]
    if far:
        line = line[::2]
    if not far:
        patches["siphon"], patches["siphon_end"] = Patch("siphon"), Patch("siphon_end")
    ways = [line[1] - line[0], line[-1] - line[0], line[-1] - line[-2]]
    radii = (0.068, 0.054, 0.036)
    chosen = (0, 1, 2) if not far else (0, 2)
    rings = [tube_ring(p, ways[c], radii[c], 6 if not far else 4, 0.5) for p, c in zip(line, chosen)]
    spots = [0, 0.175, 0.351] if not far else [0, 0.351]
    for i, mesh in enumerate((low, high) if not far else (low,)):
        add_tube(mesh, patches["siphon"], rings[i:i + 2], spots[i:i + 2], 0.26, 96, not far, line[i:i + 2])
    if not far:
        around = [(np.sin(t), np.cos(t)) for t in np.radians(np.arange(30, 390, 60))]
        for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
            patches["siphon_end"].add(high, [rings[2][i] for i in half], [(4 * around[i][0], 4 * around[i][1]) for i in half], outward=ways[2], attrs=[around[i] for i in half])


OPERCULUM = np.array([0.0, 0.104, 0.520])           # its middle, on the slope of the hind part of the foot
OPERCULUM_UP = unit((0, REAR[2][0] - REAR[1][0], REAR[1][3] - REAR[2][3]))
OPERCULUM_SIZE = (0.090, 0.130)                     # half its width and length


def add_operculum(mesh, patches, far=False):
    if not far:
        patches["operculum"] = Patch("operculum")
    back = np.cross((1, 0, 0), OPERCULUM_UP)
    back = back if back[2] > 0 else -back
    angles = np.radians([0, 60, 120, 180, 240, 300]) if not far else np.radians([0, 90, 180, 270])
    w, l = OPERCULUM_SIZE
    ring = [(np.sin(a), np.cos(a)) for a in angles]
    points = [OPERCULUM + w * 1.1 * x * np.array([1, 0, 0]) + l * z * back for x, z in ring]
    for quad in ((0, 1, 2, 3), (3, 4, 5, 0)) if not far else ((0, 1, 2, 3),):
        patches["operculum"].add(mesh, [points[i] for i in quad], [(ring[i][0] * w * 100, ring[i][1] * l * 100) for i in quad], outward=OPERCULUM_UP,
                                 attrs=[ring[i] for i in quad], mirrored=far)


SIDES = (("right", 1), ("left", -1))


def build():
    Patch.every.clear()
    model, patches = Model(NAME, WIDTH, HEIGHT), {}
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0, 0))
    add_shell(model.bone("shell", "body", APEX - 0.62 * SHELL * TIP))
    add_foot(model.bone("foot", "body", (0, 0, 0)), FOOT, True, patches)
    add_foot(model.bone("foot_rear", "foot", (0, 0, 0.12)), REAR, False, patches)
    add_head(model.bone("head", "body", HEAD_PIVOT), patches)
    for name, side in SIDES:
        add_tentacle(model.bone(f"tentacle_{name}", "head", TENTACLE[0] * (side, 1, 1)), side, patches)
    add_siphon(model.bone("siphon", "body", SIPHON_ROOT), model.bone("siphon_tip", "siphon", SIPHON_ROOT + SIPHON[1]), patches)
    add_operculum(model.bone("operculum", "body", OPERCULUM), patches)

    model.far = {name: Mesh() for name in ("shell", "foot", "foot_rear", "head", "tentacle_right", "tentacle_left", "siphon", "siphon_tip", "operculum")}
    far = model.far
    add_far_shell(far["shell"])
    add_foot(far["foot"], [FOOT[i] for i in (0, 2, 3, 4)], True, patches, far=True)
    add_foot(far["foot_rear"], REAR[::2], False, patches, far=True)
    add_head(far["head"], patches, far=True)
    for name, side in SIDES:
        add_tentacle(far[f"tentacle_{name}"], side, patches, far=True)
    add_siphon(far["siphon"], None, patches, far=True)
    add_operculum(far["operculum"], patches, far=True)
    return model, pack([p for p in Patch.every if any(not f.mirrored for f in p.faces)])


# ---------------------------------------------------------------------------------------------
# Painting.

WHELK = [(94, 72, 48), (144, 114, 76), (186, 155, 107), (216, 190, 142), (236, 219, 180)]


def paint_shell(attrs, fine=True):
    """Buff under a thin horny skin, with folds across the whorls, fine lines along them and brown zones."""
    turn, arc = attrs[..., 0], attrs[..., 1]
    x, y, z = attrs[..., 2], attrs[..., 3], attrs[..., 4]
    cloud = 0.6 * noise(3.1 * x + 3.7 * z + 20, 4.3 * y - 3.0 * x + 9, 3) + 0.4 * noise(9 * x + 5 * z + 40, 11 * y + 6 * z + 40, 4)
    tone = 0.60 + 0.36 * (cloud - 0.5)
    # the crests of the folds lie on the edges between the faces; they fade out on the lower half of the body whorl
    fold = np.cos(2 * np.pi * turn * FOLDS)
    strong = step(0.0, 0.05, arc) * step(0.40, 0.17, arc)
    tone = tone + (0.17 * fold - 0.05) * strong
    tone = tone - 0.09 * step(0.62, 0.80, noise(turn * 44, arc * 2.2, 6))       # lines of growth
    # brown zones along the whorls, broken into blotches that keep to the hollows
    zone = np.zeros(turn.shape)
    for at, wide in ((0.115, 0.030), (0.235, 0.034), (0.385, 0.030)):
        zone = np.maximum(zone, step(wide * 1.35, wide * 0.65, np.abs(arc - at)) * step(0.25, 0.60, noise(turn * 11 + 3, at * 40, 9)))
    if fine:
        period = np.where(turn < 1, 0.0330, 0.0600)     # four texels or so
        tone = tone + 0.060 * np.cos(2 * np.pi * arc / period) * (0.6 + 0.4 * noise(turn * 30, arc * 40, 7)) * (turn < 3)
    # dark in the seam between the whorls, and under the belly of the shell
    tone = tone - 0.42 * step(0.042, 0.004, arc) * (turn < 4.2) - 0.12 * step(0.35, 0.10, y)
    tone = tone + 0.08 * step(2.0, 4.5, turn)
    colour = ramp(tone, [0.08, 0.30, 0.50, 0.70, 0.95], WHELK)
    colour = mix(colour, colour * (0.74, 0.60, 0.50), 0.62 * zone * (1 - 0.35 * np.clip(fold, 0, 1) * strong))
    colour = mix(colour, colour * (0.90, 0.95, 0.84), 0.8 * step(0.50, 0.75, noise(4 * x + 7, 4 * z + 3 * y, 8)))
    colour = mix(colour, (214, 186, 146), 0.45 * step(3.4, 4.6, turn))
    colour = mix(colour, colour * 0.68, step(0.026, 0.012, np.abs(arc - 0.13)) * (turn > 4.3))
    colour = mix(colour, (236, 222, 196), 0.80 * step(0.022, 0.010, turn))      # the fresh edge of the opening
    texel = cell_random(np.floor((x + 2 * y) * 90), np.floor((z - y) * 90), 13)
    return colour * (1 + 0.04 * (texel - 0.5))[..., None]


def paint_opening(attrs):
    """0 at the edge, 1 where the porcelain ends, more inside."""
    return ramp(attrs[..., 0], [0.0, 0.5, 0.85, 1.05, 1.6], [(240, 230, 210), (226, 214, 194), (150, 134, 116), (66, 54, 46), (42, 34, 30)])


def paint_pillar(attrs):
    """White beside the opening, further round as the rest of the base, with curved lines of growth and the dark notch of the siphon."""
    end, wall = (shell_point(turn, *PROFILE[-1], LEAN[1.0]) for turn in (0, 1))
    way = unit(wall - end)
    off = attrs - end
    away = np.linalg.norm(off - (off @ way)[..., None] * way, axis=-1)
    colour = ramp(noise(attrs[..., 2] * 16 + 20, attrs[..., 1] * 16 + 20, 25), [0.2, 0.8], [WHELK[2], WHELK[3]])
    round_end = np.linalg.norm(off, axis=-1)
    colour = mix(colour, WHELK[1], 0.45 * step(0.2, 0.9, np.sin(round_end * 95 + 1.5 * away)) + 0.35 * step(0.16, 0.34, round_end))
    colour = mix(colour, (238, 228, 208), step(0.085, 0.045, away))
    notch = (SIPHON_ROOT - end) * (1, 1, 0)
    along = np.clip((off @ notch) / (notch @ notch), 0.45, 1)
    gap = np.linalg.norm((off - along[..., None] * notch) * (1, 1, 0), axis=-1)
    return mix(colour, (84, 60, 42), 0.85 * step(0.098, 0.066, gap) * step(0.16, 0.10, attrs[..., 2] - end[2]))


CREAM, WHITE, SHADE, BLACK = (232, 224, 202), (244, 239, 224), (204, 192, 164), (42, 40, 40)


def flecks(u, v, amount, seed, size=1.0):
    """Irregular black flecks that crowd here and there."""
    speck = 0.62 * noise(u * 27 / size + 50, v * 21 / size + 50, seed) + 0.38 * noise(u * 55 / size + 50, v * 50 / size + 50, seed + 1)
    crowd = noise(u * 6.5 + 20, v * 6.5 + 20, seed + 2)
    return speck > 0.84 - 0.32 * amount * step(0.32, 0.72, crowd)


def paint_foot(attrs):
    across, z, y = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = ramp(noise(attrs[..., 0] * 9 + 9, z * 9 + 9, 31), [0.2, 0.8], [CREAM, WHITE])
    colour = mix(colour, SHADE, 0.55 * step(0.10, 0.26, y))                     # under the shell
    spots = flecks(attrs[..., 0] - 1.2 * np.sign(attrs[..., 0]) * y, z, 1.0, 33, 0.90) & (y > 0.006) & (z > -0.745)
    colour = mix(colour, BLACK, 0.90 * spots)
    return mix(colour, WHITE, 0.8 * step(0.030, 0.010, y))                      # the clean pale margin


def paint_sole(attrs):
    x, z = np.abs(attrs[..., 0]), attrs[..., 1]
    return ramp(noise(attrs[..., 0] * 7 + 9, z * 7 + 9, 36), [0.2, 0.8], [(222, 212, 186), (236, 228, 206)])


def paint_head(attrs):
    s, z = attrs[..., 0], attrs[..., 1]
    colour = ramp(z, [-0.67, -0.45], [WHITE, SHADE])
    return mix(colour, BLACK, 0.88 * flecks(s, z, 1.3, 41, 0.75))


def paint_face(attrs):
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = ramp(y, [0.055, 0.12], [CREAM, WHITE])
    colour = mix(colour, (150, 122, 104), 0.7 * (x < 0.018) * (y < 0.085))      # the mouth
    return mix(colour, BLACK, 0.85 * flecks(attrs[..., 0], y, 0.9, 43, 0.75) * (y > 0.095))


def paint_tentacle(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0, 0.35], [CREAM, WHITE])
    colour = mix(colour, BLACK, 0.70 * flecks(s, q * 0.18, 0.75, 45, 0.8) * (s > 0.14))
    return mix(colour, (22, 20, 22), 0.95 * (np.abs(s - 0.090) < 0.0155) * (np.abs(q - 0.36) < 0.12))     # the eye


def paint_siphon(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    around = np.minimum(q, 1 - q) * 0.52                                        # no seam where the picture closes
    colour = ramp(s, [0, 0.10, 0.35], [SHADE, CREAM, WHITE])
    spots = np.where(q < 0.5, flecks(s, q * 0.26, 1.25, 47, 0.70), flecks(s + 2, around * 0.5, 1.25, 47, 0.70))
    return mix(colour, BLACK, 0.88 * spots * (s < 0.328))


def paint_siphon_end(attrs):
    return mix(np.full((*attrs.shape[:-1], 3), WHITE, float), (70, 60, 56), np.hypot(attrs[..., 0], attrs[..., 1]) < 0.58)


def paint_operculum(attrs):
    """Horn with rings of growth round a point beside its middle."""
    x, z = attrs[..., 0], attrs[..., 1]
    out = np.hypot(x, z)
    rings = np.hypot(x - 0.22 * (1 - out), z + 0.15 * (1 - out))
    colour = ramp(rings, [0.0, 0.45, 0.95], [(142, 104, 52), (178, 138, 72), (196, 158, 92)])
    colour = mix(colour, (134, 96, 48), 0.55 * (np.floor(rings * 7) % 2 == 1))
    return mix(colour, (104, 72, 38), 0.8 * step(0.82, 0.92, out))


PAINTERS = {"shell": paint_shell, "shell_far": lambda m: paint_shell(m, False), "opening": paint_opening, "opening_far": paint_opening, "pillar": paint_pillar, "pillar_far": paint_pillar, "foot": paint_foot,
            "sole": paint_sole, "head": paint_head, "face": paint_face, "tentacle": paint_tentacle, "siphon": paint_siphon,
            "siphon_end": paint_siphon_end, "operculum": paint_operculum}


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


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


class Rig:
    def __init__(self, model):
        self.pivots = {b.name: np.array(b.pivot, float) for b in model.bones.values()}
        self.parents = {b.name: b.parent for b in model.bones.values()}
        self.shell = np.array([p for f in model.mesh("shell").faces for p in f.points])

    def lying(self):
        """How the empty shell comes to rest on the side of its opening: on the outer lip, the end of the canal and the belly."""
        best, turn, pivot = np.inf, np.eye(3), self.pivots["shell"]
        level = np.cross(TIP, (0, 1, 0))
        lip, canal = (shell_point(0, *PROFILE[i], LEAN[PROFILE[i][1]]) - pivot for i in (2, 4))
        belly = np.array([shell_point(t, *PROFILE[2]) for t in np.arange(0.5, 1.0, 1 / 28)]) - pivot
        for roll in range(-40, 41, 2):
            for pitch in range(-20, 21, 2):
                there = about(level, pitch) @ about(TIP, roll)
                low = ((self.shell - pivot) @ there.T)[:, 1].min()
                above = (there @ lip)[1] + (there @ canal)[1] + (belly @ there.T)[:, 1].min() - 3 * low
                if above < best:
                    best, turn = above, there
        return turn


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
        """Muscle waves run along the foot from behind; the sole stays on the ground, as every size is taken from there."""
        pose = Pose(rig)
        ahead, behind = (np.array([1 + 0.035 * sine(phase, 3, lag), 1.0, 1 + 0.020 * sine(phase, 3, lag + 90)]) for lag in (110, 0))
        pose.move("foot", size=ahead)
        pose.move("foot_rear", size=behind / ahead)
        pose.put("shell", about(TIP, 1.6 * sine(phase, 1, 30)) @ tilt(0.8 * sine(phase, 2, 80)), rig.pivots["shell"] + (0.004 * sine(phase), 0.004 * sine(phase, 2), 0.006 * sine(phase, 1, 90)))
        pose.put("operculum", tilt(0.8 * sine(phase, 3, 40)), pose.at("foot_rear", OPERCULUM))
        pose.put("head", tilt(2.0 * sine(phase, 2, 40), 0, 5 * sine(phase, 1, 60)), rig.pivots["head"] + (0, 0, 0.008 * sine(phase, 2)))
        for (name, side), lag in zip(SIDES, (0, 140)):
            pose.move(f"tentacle_{name}", tilt(9 * sine(phase, 2, lag), 0, 10 * sine(phase, 1, lag + 60)))
        pose.put("siphon", tilt(4 * sine(phase, 2, 50), 0, 15 * sine(phase)), pose.at("shell", SIPHON_ROOT))
        pose.move("siphon_tip", tilt(6 * sine(phase, 2, 110), 0, 15 * sine(phase, 1, 45)))
        return pose
    clips["idle"] = make_clip(rig, 7.0, 84, idle)

    lying = rig.lying()
    looks, lip, tip = lying @ LOOKS, lying @ LIP, lying @ TIP

    def hide(phase):
        """The shell lies on its opening, the operculum closes that; the rest is drawn small and out of sight in the last whorl."""
        pose, breath, pivot = Pose(rig), sine(phase), rig.pivots["shell"]
        low = ((rig.shell - pivot) @ lying.T)[:, 1].min()
        pose.put("shell", lying, (pivot[0], 0.002 - low, pivot[2]))
        inside = pose.at("shell", shell_point(0.40, 0.165, 0.68))
        for bone in ("foot", "head", "siphon"):
            pose.put(bone, np.eye(3), inside, 0.05)
        door = pose.at("shell", shell_point(0.050 + 0.006 * breath, 0.150, 0.700))
        rest = np.stack([(1, 0, 0), OPERCULUM_UP, np.cross((1, 0, 0), OPERCULUM_UP)], axis=1)
        pose.put("operculum", np.stack([lip, looks, np.cross(lip, looks)], axis=1) @ rest.T, door, (1.50, 1.0, 1.85))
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
    print("shell from", np.round(shell.min(axis=0), 3), "to", np.round(shell.max(axis=0), 3), "length", round(np.ptp(shell @ TIP), 4))
    assert len(animal.faces()) <= 220 and 70 <= animal.far_faces() <= 100
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.2, 0.1, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
