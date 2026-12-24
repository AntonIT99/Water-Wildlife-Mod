"""Geographic cone snail (Conus geographus): model, texture and animations.

    python tools/species/geographic_cone_snail.py            writes the three asset files
    python tools/species/geographic_cone_snail.py --layout   writes a texture that shows the layout instead

A grown one at real size, 16 units to the block: the shell is 11 cm or 1.76 units long from the apex to the front end.
It creeps on the ground, y = 0, head towards -Z, spire pointing back.

The shell is wound to the right. It is computed as a spiral: the shoulder of every whorl is that of the next one shrunk by the
same share, while the long side of the last whorl hides all the others. The slot of the aperture looks down, its outer lip is on
the animal's right. `turn` counts whorls from the edge of the outer lip back towards the apex; from there the last whorl runs
over the back of the shell, down the left side and under the belly into the slot.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "geographic_cone_snail"
WIDTH, HEIGHT = 256, 256
SHELL = 1.76
SHELL_DENSITY, SOFT_DENSITY, SOLE_DENSITY, FAR_DENSITY = 72, 60, 20, 30     # texels to the unit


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
# The shell, in shares of its length: r from the axis, h from the apex towards the front.

SHRINK = 0.62                       # from the shoulder of one whorl to that of the one above it
RISE = 0.074                        # how far the shoulder lies in front of the apex: a low spire
STEP = 0.011                        # height of a whorl of the spire above the seam
#        from the shoulder (0) to the front end (1), the outer lip, the same line one whorl further in
SIDE = [(0.00, 0.200, 0.124), (0.06, 0.228, 0.139), (0.22, 0.268, 0.143), (0.42, 0.282, 0.130), (0.62, 0.258, 0.100),
        (0.80, 0.212, 0.062), (0.925, 0.166, 0.034), (1.00, 0.118, 0.018)]
TURNS = [0, 0.07, 0.15, 0.24, 0.33, 0.42, 0.51, 0.60, 0.70, 0.80, 0.90]     # the last whorl; it ends in the slot
ROLL, PITCH = 28, 5                 # the outer lip is turned down, so that the slot lies on the foot; the front hangs a little
CLEARANCE = 0.195                   # the lowest point of the shell above the ground


def side_point(turn, u, swell=1.0, lift=0.0):
    shoulder = RISE * SHRINK ** turn
    at, lip, inner = np.transpose(SIDE)
    r = np.interp(u, at, lip) * (np.interp(u, at, inner) / np.interp(u, at, lip)) ** turn
    end = 0.975 + 0.025 * min(1, turn / 0.45)       # the lip ends a little behind the pillar: the notch for the siphon
    return r * swell, shoulder + (end - shoulder) * u - lift


def shoulder_point(turn, swell=1.0, lift=0.0):
    size = SHRINK ** turn
    return SIDE[0][1] * size * swell, size * (RISE - lift)


def seam_point(turn, deeper=0.0, share=0.99):
    """Where the whorl at `turn` rises out of the one that follows it."""
    size = SHRINK ** turn
    return SIDE[0][1] * size * share, RISE * size + STEP * SHRINK ** (turn - 1) + deeper * size


TILT = about((1, 0, 0), -PITCH)


def raw(turn, rh):
    a = 2 * np.pi * turn - np.radians(ROLL)
    return TILT @ (SHELL * np.array([rh[0] * np.cos(a), rh[0] * np.sin(a), 0.5 - rh[1]]))


def shell_offset():
    every = np.array([raw(t, side_point(t, u)) for t in TURNS for u, _, _ in SIDE] + [raw(0, (0, 0))])
    low, high = every.min(axis=0), every.max(axis=0)
    return np.array([-(low[0] + high[0]) / 2, CLEARANCE - low[1], -(low[2] + high[2]) / 2])


OFFSET = shell_offset()


def place(turn, rh):
    return raw(turn, rh) + OFFSET


def axis_point(h):
    return place(0, (0, h))


KNOB, DIP = (1.055, 0.012), (0.975, -0.004)      # the crown round the shoulder: how far out, how far back


def add_side(mesh, turns, rows, density, island, knobs=True):
    """The last whorl: one strip of the texture from the shoulder to the front end for each piece, so that no texel is stretched."""
    for a, b in zip(turns, turns[1:]):
        patch = Patch(island)
        lines = np.array([[place(t, side_point(t, u, *(DIP if knobs and u == 0 else ()))) for u in rows] for t in (a, b)])
        middle = lines.mean(axis=0)
        deep = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]) * density
        wide = np.linalg.norm(lines[0] - lines[1], axis=1) * density / 2
        for j in range(len(rows) - 1):
            corner = [(0, j), (0, j + 1), (1, j + 1), (1, j)]
            points = [lines[i, m] for i, m in corner]
            flat = [(wide[m] * (1 if i == 0 else -1), deep[m]) for i, m in corner]
            attrs = [((a, b)[i], side_point((a, b)[i], rows[m])[1], *lines[i, m]) for i, m in corner]
            inside = axis_point(np.mean([v[1] for v in attrs]))
            if j or not knobs:
                patch.add(mesh, points, flat, inside=inside, attrs=attrs)
                continue
            t = (a + b) / 2
            top = place(t, shoulder_point(t, *KNOB))
            high = 0.018 * SHELL * density
            knob = (top, (0, -high), (t, side_point(t, 0)[1] - 0.010, *top))
            for some in ((0, 1, 2), (2, 3)):
                chosen = [(points[i], flat[i], attrs[i]) for i in some] + [knob]
                patch.add(mesh, [c[0] for c in chosen], [c[1] for c in chosen], inside=inside, attrs=[c[2] for c in chosen])


def add_ramps(mesh, turns, density, island, knobs=False, side=True):
    """The spire: the flat shoulder of a whorl up to the seam, and the low step in which the whorl rises from the next one."""
    for a, b in zip(turns, turns[1:]):
        patch, mid = Patch(island), (a + b) / 2
        outer = [place(t, shoulder_point(t, *(DIP if knobs else ()))) for t in (a, b)]
        inner = [place(t, seam_point(t + 1, share=0.92)) for t in (a, b)]
        deep = np.linalg.norm(np.mean(outer, axis=0) - np.mean(inner, axis=0)) * density
        w, n = np.linalg.norm(outer[0] - outer[1]) * density / 2, np.linalg.norm(inner[0] - inner[1]) * density / 2
        corner = [(inner[0], (-n, 0), (a, 1)), (outer[0], (-w, deep), (a, 0)), (outer[1], (w, deep), (b, 0)), (inner[1], (n, 0), (b, 1))]

        def add(some, **more):
            patch.add(mesh, [c[0] for c in some], [c[1] for c in some], attrs=[(*c[2], *c[0]) for c in some], **more)
        back = TILT @ (0, 0, 1)
        if knobs:
            top = (place(mid, shoulder_point(mid, *KNOB)), (0, deep + 0.012 * SHELL * density), (mid, -0.1))
            add([corner[0], corner[1], top], outward=back)
            add([corner[0], top, corner[2], corner[3]], outward=back)
        else:
            add(corner, outward=back)
        if side:     # it goes on below the seam, as the corners of the two whorls do not meet
            low = [place(t, seam_point(t, 0.014)) for t in (a, b)]
            high = np.linalg.norm(low[0] - outer[0]) * density
            add([corner[1], (low[0], (-w, deep + high), (a, -1)), (low[1], (w, deep + high), (b, -1)), corner[2]], inside=axis_point(0.05))


def add_apex(mesh, turn, pieces, density, island):
    turns = turn + np.linspace(0, 1, pieces + 1)[:-1]
    ring = [place(t, seam_point(t, 0.014, 1.03)) for t in turns]
    top, patch = place(0, (0, 0)), Patch(island)
    long = np.linalg.norm(ring[0] - top) * density
    for i in range(pieces):
        j = (i + 1) % pieces
        flat = [(long * np.sin(a), long * np.cos(a)) for a in (2 * np.pi * i / pieces, 2 * np.pi * (i + 1) / pieces)]
        patch.add(mesh, [ring[i], ring[j], top], [*flat, (0, 0)], outward=TILT @ (0, 0, 1),
                  attrs=[(4, 0.3, *ring[i]), (4, 0.3, *ring[j]), (4, 1, *top)])


def add_opening(mesh, turns, rows, density, island, far=False):
    """The slot: the porcelain inside of the outer lip, then the dark, which also closes the notch at the front."""
    down = -(TILT @ (0, 1, 0))
    lip = [place(0, side_point(0, u)) for u in rows]
    if not far:
        lip[0] = place(0, side_point(0, 0, *DIP))
    wall = [place(0.10, side_point(0.10, u, 0.84)) for u in rows]
    belly = [place(turns[-1], side_point(turns[-1], u, *(DIP if u == 0 and not far else ()))) for u in rows]
    if far:
        wall = lip
    for one, two, depth in ((lip, wall, (0, 1)), (wall, belly, (1, 1.8))):
        if one is two:
            continue
        patch, z = Patch(island), 0
        for j in range(len(rows) - 1):
            z1 = z + np.linalg.norm(one[j + 1] - one[j]) * density
            w0, w1 = (np.linalg.norm(one[i] - two[i]) * density for i in (j, j + 1))
            points = [one[j], one[j + 1], two[j + 1], two[j]]
            patch.add(mesh, points, [(0, z), (0, z1), (w1, z1), (w0, z)], outward=down + (0 if depth[0] else -0.8, 0, 0),
                      attrs=[(d, r) for d, r in ((depth[0], rows[j]), (depth[0], rows[j + 1]), (depth[1], rows[j + 1]), (depth[1], rows[j]))])
            z = z1
    # behind, between the lip and the shoulder of the whorl before
    points = [lip[0], *([] if far else [wall[0]]), belly[0], place(1, shoulder_point(1))]
    Patch(island).add(mesh, points, [(p[0] * density, p[1] * density) for p in points], outward=(0, -0.3, 1), attrs=[(0, 0)] + [(1, 0)] * (len(points) - 1))
    # in front
    ring = [place(t, side_point(t, 1)) for t in turns] + ([] if far else [wall[-1]])
    patch, n = Patch(island), len(ring)
    for i in range((n - 1) // 2):
        some = list(dict.fromkeys((i, i + 1, n - 2 - i, n - 1 - i)))
        patch.add(mesh, [ring[k] for k in some], [(ring[k][0] * density, -ring[k][1] * density) for k in some], outward=(0, 0, -1), attrs=[(1.3, 1)] * len(some))


ROWS = [row[0] for row in SIDE]


def add_shell(mesh):
    add_side(mesh, TURNS, ROWS, SHELL_DENSITY, "shell")
    add_ramps(mesh, [*TURNS, 1.0], SHELL_DENSITY, "spire", knobs=True, side=False)
    add_ramps(mesh, np.linspace(1, 2, 9), SHELL_DENSITY, "spire")
    add_ramps(mesh, np.linspace(2, 3, 7), SHELL_DENSITY, "spire")
    add_apex(mesh, 3, 5, SHELL_DENSITY, "spire")
    add_opening(mesh, TURNS, ROWS, 30, "opening")


def add_far_shell(mesh):
    turns, rows = [0, 0.12, 0.25, 0.38, 0.52, 0.68, 0.90], [0, 0.10, 0.42, 0.74, 1.0]
    add_side(mesh, turns, rows, FAR_DENSITY, "shell_far", knobs=False)
    add_ramps(mesh, [*turns, 1.0], FAR_DENSITY, "spire_far", side=False)
    add_apex(mesh, 0.75, 5, FAR_DENSITY, "spire_far")
    add_opening(mesh, turns, rows, 16, "opening_far", far=True)


# ---------------------------------------------------------------------------------------------
# The soft parts.

#           z     half width, height of the edge on the right and on the left: it lies in folds
OUTLINE = [(-0.95, 0.000, 0.040, 0.040), (-0.91, 0.240, 0.065, 0.035), (-0.72, 0.400, 0.030, 0.070), (-0.42, 0.475, 0.080, 0.030), (-0.08, 0.530, 0.030, 0.085),
           (0.30, 0.550, 0.085, 0.032), (0.70, 0.500, 0.032, 0.080), (1.02, 0.310, 0.075, 0.040), (1.14, 0.000, 0.042, 0.042)]
COUNT = 2 * (len(OUTLINE) - 1)
FOOT_MIDDLE, HINGE = 0.10, 0.70


def edge(i):
    """The points round the foot: 0 in front, then along the right side to the tail, 8, and back along the left."""
    i %= COUNT
    z, w, right, left = OUTLINE[min(i, COUNT - i)]
    return np.array([w if i <= COUNT // 2 else -w, right if i <= COUNT // 2 else left, z])


def ring(i, share, y, along=None):
    x, _, z = edge(i)
    return np.array([x * share, y, FOOT_MIDDLE + (z - FOOT_MIDDLE) * (along or share)])


#             bone, its parent, the pieces of the edge it moves
EDGES = [("edge_front_right", "foot", (0, 1)), ("edge_right", "foot", (2, 3, 4, 5)), ("edge_rear_right", "foot_rear", (6, 7)),
         ("edge_front_left", "foot", (14, 15)), ("edge_left", "foot", (10, 11, 12, 13)), ("edge_rear_left", "foot_rear", (8, 9))]
BROAD, COLUMN = (0.64, 0.180, 0.74), ((0.68, 0.140, 0.77), (0.44, 0.360, 0.56))


def add_foot(model, far=False):
    """A flat, broad edge in folds round a column that rises into the shell. The edge is of six pieces, along which a wave runs."""
    skip = 2 if far else 1
    if not far:
        Foot.edge, Foot.column, Foot.sole, Foot.rim = Patch("edge"), Patch("column"), Patch("sole"), Patch("rim")

    def mesh(name):
        return model.far.setdefault(name, Mesh()) if far else model.mesh(name)

    def above(p):
        return p[0] * SOFT_DENSITY, p[2] * SOFT_DENSITY
    around = np.concatenate([[0], np.cumsum([np.linalg.norm((edge(i + 1) - edge(i)) * (1, 0, 1)) for i in range(COUNT)])])
    for name, _, pieces in EDGES:
        for i in pieces[::skip]:
            j = i + skip
            flat = (1, 0.1, 1) if far else (1, 1, 1)       # from afar the edge has no rim, so it lies on the ground
            points = [edge(i) * flat, edge(j) * flat, ring(j, *BROAD), ring(i, *BROAD)]
            Foot.edge.add(mesh(name), points, [above(p) for p in points], outward=(0, 1, 0), mirrored=far,
                          attrs=[(p[0], p[2], q, around[k]) for p, q, k in zip(points, (0, 0, 1, 1), (i, j, j, i))])
            if not far:
                points = [edge(i), edge(j), edge(j) * (0.95, 0, 0.95), edge(i) * (0.95, 0, 0.95)]
                Foot.rim.add(mesh(name), points, [(around[k] * 44, v) for k, v in ((i, 0), (j, 0), (j, 6), (i, 6))], inside=(0, 0.03, FOOT_MIDDLE),
                             attrs=[(around[k], v) for k, v in ((i, 0), (j, 0), (j, 1), (i, 1))])
    bottom, top = [[ring(i, *line) for i in range(0, COUNT, skip)] for line in COLUMN]
    n, way = len(bottom), 0
    for i in range(n):
        j = (i + 1) % n
        points = [bottom[i], bottom[j], top[j], top[i]]
        long, short = np.linalg.norm(points[1] - points[0]) * SOFT_DENSITY, np.linalg.norm(points[2] - points[3]) * SOFT_DENSITY
        deep = np.linalg.norm(points[0] + points[1] - points[2] - points[3]) / 2 * SOFT_DENSITY
        patch = Patch("column" if not far else "column_far")
        if far:
            long, short, deep = long / 2, short / 2, deep / 2
        patch.add(mesh("foot"), points, [(0, deep), (long, deep), ((long + short) / 2, 0), ((long - short) / 2, 0)], inside=(0, 0.1, FOOT_MIDDLE),
                  attrs=[(*p, q) for p, q in zip(points, (0, 0, 1, 1))])
    # the sole, in two halves
    line = [edge(i) * (0.95, 0, 0.95) for i in range(COUNT)]
    for i in range(0, COUNT // 2, skip):
        some = list(dict.fromkeys(k % COUNT for k in (i, i + skip, COUNT - i - skip, COUNT - i)))
        points = [line[k] for k in some]
        Foot.sole.add(mesh("foot" if i < 5 else "foot_rear"), points, [(p[0] * SOLE_DENSITY, p[2] * SOLE_DENSITY) for p in points], outward=(0, -1, 0),
                      attrs=[(p[0], p[2]) for p in points], mirrored=far)


class Foot:
    """Patches that the version from afar shows as well."""
    edge = column = sole = rim = head = snout = tentacle = siphon = hole = None


def tube(mesh, centres, ways, radii, sides, patch, breadth, spots, mirrored=False, flat=1.0, only=None):
    """Skin over rings round a line; `flat` is the height of a ring as a share of its width."""
    rings = []
    for centre, way, radius in zip(centres, ways, radii):
        way = unit(way)
        across = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(across, way)
        angles_ = 2 * np.pi * np.arange(sides) / sides + np.pi / sides * (sides % 2 == 0)
        rings.append([np.asarray(centre) + radius * (np.sin(a) * across + flat * np.cos(a) * up) for a in angles_] if radius > 0 else [np.asarray(centre)] * sides)
    for i in range(len(rings) - 1):
        middle = (np.mean(rings[i], axis=0) + np.mean(rings[i + 1], axis=0)) / 2
        for k in range(sides):
            corner = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            patch.add(mesh, [rings[a][b % sides] for a, b in corner], [(b * breadth, spots[a]) for a, b in corner], inside=middle, mirrored=mirrored,
                      attrs=[(spots[a], b / sides, *rings[a][b % sides]) for a, b in corner])
    return rings


HEAD = [((0, 0.265, -0.44), 0.200), ((0, 0.225, -0.78), 0.185), ((0, 0.135, -1.07), 0.105)]


def add_head(mesh, far=False):
    """The blunt snout between foot and shell; out of it the cone snail shoots its harpoon, which is not shown."""
    patch = Patch("head") if not far else Foot.head
    Foot.head = patch
    centres, radii = [np.array(h[0]) for h in HEAD], [h[1] for h in HEAD]
    ways = [(0, -0.05, -1), (0, -0.2, -1), (0, -0.4, -1)]
    if far:
        centres, radii, ways = centres[::2], radii[::2], ways[::2]
    spots = [0, 21, 40][::2 if far else 1]
    rings = tube(mesh, centres, ways, radii, 6, patch, 9, spots, mirrored=far, flat=0.70)
    if not far:
        Foot.snout = Patch("snout")
    last = rings[-1]
    for some in ((0, 1, 2, 3), (3, 4, 5, 0)):
        Foot.snout.add(mesh, [last[i] for i in some], [(last[i][0] * SOFT_DENSITY, -last[i][1] * SOFT_DENSITY) for i in some], outward=(0, -0.4, -1), mirrored=far,
                       attrs=[(last[i][0], last[i][1]) for i in some])


FEELER = [np.array(p) for p in ((0.115, 0.270, -0.80), (0.215, 0.315, -0.965), (0.250, 0.325, -1.045))]


def add_tentacle(mesh, side, far=False):
    """Short and whitish; the eye sits a little below the tip."""
    first = side > 0 and not far
    if first:
        Foot.tentacle = Patch("tentacle")
    points = [p * (side, 1, 1) for p in FEELER]
    way = points[1] - points[0]
    if far:
        tube(mesh, [points[0], points[2]], [way, way], [0.036, 0.0], 3, Foot.tentacle, 4, [0, 16], mirrored=True)
    else:
        tube(mesh, points, [way] * 3, [0.034, 0.026, 0.0], 4, Foot.tentacle, 4, [0, 12, 16], mirrored=not first)


NOTCH = place(0.16, (0.045, 0.99))
SIPHON = [NOTCH + v for v in ((0, -0.03, 0.17), (0, 0.035, -0.10), (0.0, 0.125, -0.32), (0.0, 0.265, -0.52))]
SIPHON_WAYS = [(0, 0.2, -1), (0, 0.3, -1), (0, 0.5, -1), (0, 0.85, -1)]
SIPHON_RADII, SIPHON_SPOTS = [0.080, 0.078, 0.062, 0.066], [0, 18, 33, 48]


def add_siphon(model, far=False):
    if far:
        tube(model.far.setdefault("siphon", Mesh()), SIPHON[::2], SIPHON_WAYS[::2], SIPHON_RADII[::2], 4, Foot.siphon, 8, SIPHON_SPOTS[::2], mirrored=True)
        rings = tube(model.far.setdefault("siphon_tip", Mesh()), SIPHON[2:], SIPHON_WAYS[2:], SIPHON_RADII[2:], 4, Foot.siphon, 8, SIPHON_SPOTS[2:], mirrored=True)
        add_hole(model.far["siphon_tip"], rings[-1], ((0, 1, 2, 3),), mirrored=True)
        return
    Foot.siphon, Foot.hole = Patch("siphon"), Patch("hole")
    tube(model.mesh("siphon"), SIPHON[:3], SIPHON_WAYS[:3], SIPHON_RADII[:3], 6, Foot.siphon, 5.4, SIPHON_SPOTS[:3])
    mesh = model.mesh("siphon_tip")
    last = tube(mesh, SIPHON[2:], SIPHON_WAYS[2:], SIPHON_RADII[2:], 6, Foot.siphon, 5.4, SIPHON_SPOTS[2:])[-1]
    add_hole(mesh, last, ((0, 1, 2, 3), (3, 4, 5, 0)))


def add_hole(mesh, last, pieces, mirrored=False):
    """The end of the siphon, through which it draws in the water."""
    centre = np.mean(last, axis=0)
    for some in pieces:
        points = [last[i] for i in some]
        Foot.hole.add(mesh, points, [((p[0] - centre[0]) * 90, -(p[1] - centre[1]) * 125) for p in points], outward=(0, 0.6, -1), mirrored=mirrored,
                      attrs=[((p[0] - centre[0]) / 0.066, np.linalg.norm((p - centre)[1:]) / 0.066 * np.sign(p[1] - centre[1])) for p in points])


SHELL_PIVOT = axis_point(0.42)
SIDES = (("right", 1), ("left", -1))


def build():
    Patch.every.clear()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0.2, 0))
    add_shell(model.bone("shell", "body", SHELL_PIVOT))
    model.bone("foot", "body", (0, 0, 0))
    model.bone("foot_rear", "foot", (0, 0, HINGE))
    for name, parent, pieces in EDGES:
        middle = np.mean([ring(i, *BROAD) for i in (pieces[0], pieces[-1] + 1)], axis=0)
        model.bone(name, parent, (middle[0], 0, middle[2]))
    add_foot(model)
    add_head(model.bone("head", "body", (0, 0.27, -0.50)))
    for name, side in SIDES:
        add_tentacle(model.bone(f"tentacle_{name}", "head", FEELER[0] * (side, 1, 1)), side)
    model.bone("siphon", "body", SIPHON[0] + (0, 0.01, -0.06))
    model.bone("siphon_tip", "siphon", SIPHON[2])
    add_siphon(model)

    add_far_shell(model.far.setdefault("shell", Mesh()))
    add_foot(model, far=True)
    add_head(model.far.setdefault("head", Mesh()), far=True)
    for name, side in SIDES:
        add_tentacle(model.far.setdefault(f"tentacle_{name}", Mesh()), side, far=True)
    add_siphon(model, far=True)
    used = pack([p for p in Patch.every if p.faces])
    return model, used


# ---------------------------------------------------------------------------------------------
# Painting.

PALE, NET, CHESTNUT, DARK = (240, 217, 201), (200, 140, 104), (150, 76, 46), (98, 46, 32)


def tents(u, v, size, dark, seed):
    """Fine pale flecks like tents, that is triangles with their tips towards the lip, between which a net of brown is left.
    The darker the place, the smaller they are. 1 in a fleck, 0 on the net."""
    best = np.zeros(np.shape(u))
    row0 = np.floor(v / size)
    for dr in (-1, 0, 1):
        row = row0 + dr
        shift = 0.5 * (row % 2)
        col0 = np.floor(u / size - shift)
        for dc in (-1, 0, 1):
            col = col0 + dc
            chance, other = cell_random(col, row, seed), cell_random(col, row, seed + 1)
            cu = (col + shift + 0.5 + 0.30 * (chance - 0.5)) * size
            cv = (row + 0.5 + 0.30 * (other - 0.5)) * size
            big = size * np.clip(1.02 - 0.85 * dark + 0.35 * (other - 0.5), 0, 1.12)
            along = (u - cu) / np.maximum(big, 1e-6) + 0.5          # 0 at the tip
            across = np.abs(v - cv) / np.maximum(big, 1e-6)
            inside = (along > 0) & (along < 1) & (across < 0.16 + 0.42 * along) & (big > 0.25 * size)
            best = np.maximum(best, inside)
    return best


def darkness(u, h):
    """Where the brown clouds lie: in three broken bands round the shell, cut off along the lines of growth."""
    ragged = noise(u * 15, h * 21, 43) - 0.5
    w = h + 0.050 * (noise(u * 4 + 3, h * 6, 41) - 0.5) + 0.050 * ragged
    bands = 0.80 * step(0.105, 0.030, np.abs(w - 0.250)) + 1.10 * step(0.100, 0.045, np.abs(w - 0.520)) + 0.95 * step(0.090, 0.030, np.abs(w - 0.800))
    blocks = noise(u * 3.9 + 1.7, h * 4.0 + 4, 42) + 0.35 * ragged
    cloud = bands * step(0.22, 0.52, blocks) + 0.60 * step(0.60, 0.85, noise(u * 4.5 + 9, h * 7 + 2, 44) + 0.40 * ragged)
    return np.clip(cloud, 0, 1)


def paint_shell(attrs, fine=True):
    turn, h, x, y, z = (attrs[..., i] for i in range(5))
    u = turn * 2.45                                  # units round the shell
    dark = darkness(u, h)
    deep = noise(u * 7 + 5, h * 10 + 5, 45)
    brown = mix(np.full((*u.shape, 3), CHESTNUT, float), DARK, 0.80 * dark * step(0.35, 0.75, deep))
    pale = mix(np.full((*u.shape, 3), PALE, float), (226, 190, 172), step(0.35, 0.8, noise(u * 4 + 2, h * 6, 46)))
    if fine:
        fleck = np.maximum(tents(u, h * SHELL, 0.105, 0.12 + 0.95 * dark, 47), tents(u + 0.4, h * SHELL + 0.2, 0.060, 0.45 + 0.60 * dark, 49))
        lines = mix(np.full((*u.shape, 3), NET, float), brown, step(0.15, 0.6, dark))
        lines = mix(lines, pale, 0.65 * step(0.40, 0.70, noise(u * 5 + 21, h * 9 + 3, 50)) * step(0.35, 0.05, dark))
        colour = mix(lines, mix(pale, lines, 0.45 * dark), fleck)
    else:
        colour = mix(mix(pale, NET, 0.38), brown, 0.97 * dark)
    # threads of darker colour along the whorl, lines of growth across it
    colour = colour * (1 - 0.055 * (np.floor(h * SHELL * SHELL_DENSITY / 2) % 4 == 0) * fine)[..., None]
    colour = colour * (1 - 0.10 * step(0.66, 0.82, noise(u * 26, h * 2.5, 48)))[..., None]
    # knobs are pale, with brown between them
    crown = step(0.045, 0.010, h - RISE * SHRINK ** turn)
    if fine:
        middle = np.interp(turn, TURNS, np.arange(len(TURNS))) % 1
        colour = mix(colour, (244, 226, 208), 0.55 * crown * step(0.30, 0.12, np.abs(middle - 0.5)))
        colour = mix(colour, CHESTNUT, 0.55 * crown * step(0.30, 0.45, np.abs(middle - 0.5)))
    # the front end is worn pale, the lip as well
    colour = mix(colour, (232, 208, 184), 0.50 * step(0.955, 0.995, h))
    colour = mix(colour, (240, 224, 206), 0.60 * step(0.018, 0.008, turn))
    # round: darker towards the belly
    low = step(0.42, 0.18, y)
    return colour * (1.03 - 0.14 * low)[..., None]


def paint_spire(attrs, fine=True):
    turn, share, x, y, z = (attrs[..., i] for i in range(5))
    colour = mix(np.full((*turn.shape, 3), (232, 200, 170), float), (206, 156, 118), step(0.3, 0.8, noise(turn * 9, share * 3, 51)))
    streaks = step(0.52, 0.66, noise(turn * 15 + 0.9 * share, share * 0.8 + 3, 52))
    colour = mix(colour, CHESTNUT, 0.72 * streaks * step(-1.2, 0.0, share))
    if fine:
        middle = np.interp(turn, [*TURNS, 1.0], np.arange(len(TURNS) + 1)) % 1
        colour = mix(colour, (246, 230, 212), 0.65 * (turn < 1) * step(0.30, 0.0, share) * step(0.28, 0.10, np.abs(middle - 0.5)))
        colour = mix(colour, (244, 226, 206), 0.45 * (turn >= 1) * (turn < 3) * step(0.45, 0.15, np.abs(share)) * (np.floor(turn * 20) % 2))
    colour = mix(colour, (96, 48, 34), 0.62 * step(0.80, 0.98, share) * (turn < 3.5) + 0.40 * step(-0.6, -1.0, share))
    return mix(colour, (228, 190, 170), 0.6 * (turn >= 3.5))


def paint_opening(attrs):
    """0 at the edge, 1 where the porcelain ends, more inside."""
    return ramp(attrs[..., 0], [0.0, 0.15, 0.55, 1.0, 1.3, 1.8], [(240, 222, 212), (244, 232, 230), (226, 204, 206), (128, 96, 96), (66, 46, 44), (48, 34, 32)])


OCHRE, CREAM, BLACK = (214, 144, 92), (240, 214, 178), (40, 26, 24)


def paint_edge(attrs):
    """The broad edge: cream to orange, with black blotches that run inwards from the rim in tongues."""
    x, z, share, around = (attrs[..., i] for i in range(4))
    colour = mix(np.full((*x.shape, 3), CREAM, float), OCHRE, step(0.35, 1.0, share + 0.5 * (noise(x * 6 + 9, z * 6 + 9, 61) - 0.5)))
    colour = mix(colour, (120, 66, 42), 0.45 * blotched(around, share, 0.03))
    colour = mix(colour, BLACK, 0.95 * blotched(around, share))
    return mix(colour, BLACK, 0.55 * step(0.12, 0.04, share))


def blotched(around, share, wider=0.0):
    """Tongues, longer than wide, which run from the rim inwards."""
    tongue = 0.66 * noise(around * 9.5, share * 1.3 + 2, 62) + 0.34 * noise(around * 21 + 5, share * 3.6 + 7, 63)
    return tongue > 0.47 + 0.05 * step(0.25, 0.6, share) + 0.22 * step(0.60, 0.98, share) - wider


def paint_rim(attrs):
    """The margin itself is a pale line; below it the blotches of the edge go on."""
    around, deep = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*around.shape, 3), (222, 186, 148), float), BLACK, 0.92 * blotched(around, 0.0 * deep))
    colour = mix(colour, (244, 226, 200), 0.95 * (deep < 0.30))
    return colour * (1 - 0.30 * step(0.5, 1.0, deep))[..., None]


def paint_column(attrs):
    """Rusty and finely flecked with white: neither like the edge below it nor like the shell above."""
    x, y, z, share = (attrs[..., i] for i in range(4))
    colour = mix(np.full((*x.shape, 3), (186, 100, 58), float), (152, 72, 42), step(0.3, 0.75, noise(x * 9 + z * 5 + 30, z * 9 + 30, 71)))
    flecks = noise(x * 21 + 40, z * 21 + 40 + y * 16, 72)
    colour = mix(colour, (238, 214, 186), 0.85 * (flecks > 0.63 - 0.10 * step(0.6, 0.0, share)))
    return colour * (1 - 0.40 * step(0.45, 0.95, share))[..., None]


def paint_sole(attrs):
    x, z = attrs[..., 0], attrs[..., 1]
    return ramp(noise(x * 4 + 9, z * 4 + 9, 75), [0.2, 0.8], [(206, 158, 118), (228, 190, 152)])


def paint_head(attrs):
    """Brown lines that run along the snout, broken by white."""
    spot, around, x, y, z = (attrs[..., i] for i in range(5))
    lines = noise(np.abs(around - 0.5) * 26, spot * 0.09 + 3, 81)
    colour = mix(np.full((*x.shape, 3), (232, 204, 172), float), (158, 82, 48), step(0.36, 0.46, lines))
    colour = mix(colour, (240, 222, 198), 0.85 * (noise(around * 13 + 2, spot * 0.30, 82) > 0.70) * (spot < 36))
    colour = mix(colour, (122, 62, 38), 0.55 * step(33, 37, spot))
    return colour * (1 - 0.30 * step(8, 0, spot))[..., None]


def paint_snout(attrs):
    x, y = attrs[..., 0], attrs[..., 1]
    return ramp(np.hypot(x / 0.105, (y - 0.135) / 0.022), [0.35, 0.8, 1.6, 2.6], [(96, 48, 36), (168, 102, 68), (220, 178, 142), (190, 118, 80)])


def paint_tentacle(attrs):
    spot, around = attrs[..., 0], attrs[..., 1]
    colour = ramp(spot, [0, 4, 9, 16], [(214, 182, 154), (240, 230, 216), (246, 242, 234), (250, 246, 240)])
    return mix(colour, (22, 18, 20), 0.97 * (spot >= 9.9) * (spot < 12.1) * (np.abs(around % 0.5 - 0.125) < 0.125))


def paint_siphon(attrs):
    """Rings of brown, white and black; the very end is white."""
    spot, around = attrs[..., 0], attrs[..., 1]
    s = np.floor(spot + 0.4 * np.sin(around * 2 * np.pi * 2)) % 6
    colour = mix(np.full((*spot.shape, 3), (168, 92, 52), float), (242, 222, 190), 0.95 * (s < 2))
    colour = mix(colour, (62, 34, 28), 0.85 * (s == 3))
    colour = mix(colour, (134, 66, 40), 0.35 * step(26, 12, spot))
    colour = mix(colour, (46, 28, 28), 0.85 * (spot >= 42) * (spot < 44.2))
    return mix(colour, (238, 238, 240), 0.95 * (spot >= 44.2))


def paint_hole(attrs):
    return ramp(np.hypot(attrs[..., 0], attrs[..., 1]), [0.45, 0.62, 0.9], [(58, 38, 36), (150, 120, 112), (236, 234, 234)])


PAINTERS = {"shell": paint_shell, "shell_far": lambda m: paint_shell(m, False), "spire": paint_spire, "spire_far": lambda m: paint_spire(m, False),
            "opening": paint_opening, "opening_far": paint_opening, "edge": paint_edge, "rim": paint_rim, "column": paint_column, "column_far": paint_column,
            "sole": paint_sole, "head": paint_head, "snout": paint_snout, "tentacle": paint_tentacle, "siphon": paint_siphon, "hole": paint_hole}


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
# Animations.

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def lying(points):
    """How the shell lies on its slot: turned as little as needed until its middle can sink no deeper.
    Returns the turn and how high the pivot then is above the ground."""
    best = None
    for pitch in np.arange(-12, 12.1, 1.0):
        for roll in np.arange(-24, 24.1, 1.0):
            turn = about((1, 0, 0), pitch) @ about((0, 0, 1), roll)
            high = -((points - SHELL_PIVOT) @ turn.T)[:, 1].min()
            if best is None or high < best[1] - 1e-9:
                best = turn, high, pitch, roll
    return best


def animations(model):
    sine, clips = animkit.sine, {}
    idle = clips["idle"] = animkit.Clip(7.0, 56)
    idle.rotate("shell", lambda p: (0.9 * sine(p, 1, 60), 0.8 * sine(p, 1, 20), 1.5 * sine(p)))
    idle.track("shell", "position", lambda p: (0, 0.008 + 0.008 * sine(p, 2), 0.012 * sine(p, 1, 90)))
    # a wave from the tail forwards, one after the other side
    for name, lag in (("edge_rear_right", 0), ("edge_right", 60), ("edge_front_right", 120), ("edge_rear_left", 40), ("edge_left", 100), ("edge_front_left", 160)):
        idle.track(name, "scale", lambda p, lag=lag: (1, 1.03 + 0.22 * sine(p, 2, lag), 1))
    idle.rotate("foot_rear", lambda p: (0, 0.6 * sine(p, 1, 30), 0))
    idle.rotate("head", lambda p: (2.0 * sine(p, 2, 40), 5.0 * sine(p, 1, 110), 0))
    idle.rotate("siphon", lambda p: (3.0 * sine(p, 2, 20), 8.0 * sine(p), 0))
    idle.rotate("siphon_tip", lambda p: (6.0 * sine(p, 2, 80), 14.0 * sine(p, 1, 50), 0))
    for name, side in SIDES:
        idle.rotate(f"tentacle_{name}", lambda p, s=side: (9 * sine(p, 2, 90 - 70 * s), 10 * sine(p, 1, 60 + 80 * s) + 5 * sine(p, 3), 0))

    # Drawn back: the soft parts are small and inside the shell, which lies on its slot.
    hide = clips["hide"] = animkit.Clip(3.6, 24)
    points = np.array([p for f in model.mesh("shell").faces for p in f.points])
    turn, high, *_ = lying(points)

    def rocked(phase):
        return about((0, 0, 1), 0.5 * sine(phase)) @ turn
    hide.rotate("shell", lambda p: angles(rocked(p)))

    def sunk(phase):
        low = -((points - SHELL_PIVOT) @ rocked(phase).T)[:, 1].min()
        return 0, low - SHELL_PIVOT[1], 0
    hide.track("shell", "position", sunk)
    inside = np.array([SHELL_PIVOT[0], high, SHELL_PIVOT[2]])
    for bone, size, middle in (("foot", 0.06, (0, 0.15, 0.1)), ("head", 0.10, (0, 0.2, -0.75)), ("siphon", 0.10, SIPHON[2])):
        pivot = np.array(model.bones[bone].pivot)
        shift = inside - pivot - size * (np.array(middle) - pivot)
        hide.hold(bone, "position", shift * (-1, 1, 1))
        hide.hold(bone, "scale", (size,) * 3)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal, rows = build()
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar; {rows} rows of the texture used")
    for title, chosen in (("shell", animal.mesh("shell").faces), ("animal", animal.faces())):
        every = np.array([p for f in chosen for p in f.points])
        print(title, "from", np.round(every.min(axis=0) / SHELL, 3), "to", np.round(every.max(axis=0) / SHELL, 3), "of the length of the shell")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.25, 0.12, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
