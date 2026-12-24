"""Triton's trumpet (Charonia tritonis): model, texture and animations.

    python tools/species/tritons_trumpet.py            writes the three asset files
    python tools/species/tritons_trumpet.py --layout   writes a texture that shows the layout instead

A large one at real size, 16 units to the block: its shell is 35 cm long, 5.6 units, from the tip to the end of the canal. The sole
stands on the ground, y = 0, and the middle of the shell is above x = 0, z = 0.

The shell is wound to the right and computed as a spiral: every whorl is the next one shrunk by the same share. Only the canal keeps its
length round the back, so that it is a gutter that is open below. On the creeping animal the outer lip hangs low on the right, and the
foot comes out below the left side, as photographs show it.

Every part lies on patches of the texture of its own; `pack` finds the places. The animations say where the parts are, and `Pose` finds
what each bone does.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step
from raster import fan, triangle

NAME = "tritons_trumpet"
WIDTH, HEIGHT = 256, 256
LENGTH = 5.56                       # along the axis; with the bent canal the shell is 5.6 long
DENSITY, FAR_DENSITY = 28, 13       # texels to the unit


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


def pack(patches):
    """Finds each patch a place by its true shape, the largest first: the highest place, and there the one furthest to the left. The
    strips of the whorls are narrow at both ends, and much fits between them."""
    taken, used = np.zeros((HEIGHT, WIDTH), bool), 0
    for patch in sorted(patches, key=lambda p: -(p.bounds()[1] - p.bounds()[0])[1]):
        low, high = patch.bounds()
        w, h = np.ceil(high - low).astype(int) + 2
        shape = np.zeros((h, w), bool)
        for face in patch.faces:
            for corners in fan(len(face.uvs)):
                hit = triangle((np.array(face.uvs) - low + 1)[list(corners)], w, h)
                if hit:
                    shape[hit[0], hit[1]] = True
        shape = paintkit.grow(shape, 1)
        clash = np.fft.irfft2(np.fft.rfft2(taken) * np.conj(np.fft.rfft2(shape, (HEIGHT, WIDTH))), (HEIGHT, WIDTH))
        free = np.argwhere(clash[:HEIGHT - h + 1, :WIDTH - w + 1] < 0.5)
        assert len(free), "the texture is full"
        top, left = free[0]
        taken[top:top + h, left:left + w] |= shape
        used = max(used, top + h)
        for face in patch.faces:
            face.uvs = [tuple(np.array(uv) - low + (left + 1, top + 1)) for uv in face.uvs]
    return used


def beyond(p, q, from_p, from_q, side):
    """The point of the plane with these distances from two others, on the given side of the way from the one to the other."""
    way = q - p
    long = np.hypot(*way)
    if long < 1e-6:
        return p + (0, side * from_p)
    x = (from_p ** 2 - from_q ** 2 + long ** 2) / (2 * long)
    y = np.sqrt(max(from_p ** 2 - x ** 2, 0))
    return p + x * way / long + side * y * np.array([-way[1], way[0]]) / long


def add_strip(mesh, a, b, island, attrs_a, attrs_b, outward, density=DENSITY):
    """Quads between two lines of points, unfolded onto one strip of the texture, triangle by triangle as the game draws them, so that no
    texel is stretched or slanted. `outward` says for the middle of a quad where it has to look."""
    a, b, patch = np.array(a, float), np.array(b, float), Patch(island)

    def far(p, q):
        return np.linalg.norm(p - q) * density
    left, right = [np.zeros(2)], [np.array([far(a[0], b[0]), 0])]
    for j in range(len(a) - 1):
        right.append(beyond(left[j], right[j], far(a[j], b[j + 1]), far(b[j], b[j + 1]), 1))
        left.append(beyond(left[j], right[j + 1], far(a[j], a[j + 1]), far(b[j + 1], a[j + 1]), 1))
        points = [a[j], a[j + 1], b[j + 1], b[j]]
        patch.add(mesh, points, [left[j], left[j + 1], right[j + 1], right[j]], outward=outward(np.mean(points, axis=0)), attrs=[attrs_a[j], attrs_a[j + 1], attrs_b[j + 1], attrs_b[j]])
    return patch


# ---------------------------------------------------------------------------------------------
# The shell. In shares of its length: r from the axis, h from the tip down.

SHRINK = 0.67                       # from one whorl to the one above it
#           suture          shoulder        widest                          base            neck            end of the canal
PROFILE = [(0.150, 0.500), (0.212, 0.545), (0.252, 0.630), (0.248, 0.725), (0.208, 0.832), (0.120, 0.922), (0.050, 1.000)]
SPIRE = [(0.152, 0.500), (0.218, 0.550), (0.250, 0.640), (0.242, 0.765)]     # its lower edge dives under the next whorl
SPIRE_THIN = [(0.152, 0.500), (0.246, 0.600), (0.244, 0.765)]
CANAL = len(PROFILE) - 1
SINKS, ROLLED = 5, 38               # how far the spire hangs down, and the outer lip
AXIS = np.array([0.0, 1.40, 0.0])   # the middle of the shell
VARICES = (11 / 16, 1 + 5 / 12, 2.1, 2.875)     # old lips, about two thirds of a whorl apart

TIP = unit((0, -np.sin(np.radians(SINKS)), np.cos(np.radians(SINKS))))
LOOKS = about(TIP, -ROLLED) @ np.cross((1, 0, 0), TIP)     # where the opening looks: down and to the left
LOOKS = LOOKS if LOOKS[1] < 0 else -LOOKS
LIP = np.cross(TIP, LOOKS)
RUN = np.array([np.hypot(*np.subtract(q, p)) for p, q in zip(PROFILE, PROFILE[1:])])
ARC = np.concatenate([[0], np.cumsum(RUN)])


def spiral(turn, r, axial):
    a = 2 * np.pi * turn
    bent = 0.075 * np.clip((axial - 0.84) / 0.16, 0, 1) ** 1.5       # the canal bends away from the ground
    return AXIS + LENGTH * (r * (np.cos(a) * LIP - np.sin(a) * LOOKS) - (axial - 0.5) * TIP - bent * LOOKS)


def flare(turn):
    return np.interp(turn, (0, 0.03, 0.10), (0.20, 0.07, 0))


def whorl_point(turn, j):
    """`turn` counts whorls from the edge of the opening back towards the tip; `j` is a point of PROFILE."""
    late = max(0.0, turn - 0.5) / 0.5
    size = SHRINK ** {CANAL: late, CANAL - 1: 0.5 * (turn + late)}.get(j, turn)
    r, h = PROFILE[j]
    if 0 < j < CANAL:
        r *= (1 + flare(turn)) * (1.055 if any(abs(turn - v) < 1e-6 for v in VARICES) else 1)
    return spiral(turn, size * r, size * h)


def from_axis(middle):
    away = middle - AXIS
    return away - TIP * np.dot(away, TIP)


def rim_distance(turn, r):
    return turn * 2 * np.pi * r * LENGTH


def add_body_whorl(mesh, turns, points, density, island):
    for a, b in zip(turns, turns[1:]):
        lines = [[whorl_point(t, j) for j in points] for t in (a, b)]
        attrs = [[(t, ARC[j], rim_distance(t, PROFILE[j][0]), *p) for j, p in zip(points, line)] for t, line in zip((a, b), lines)]
        add_strip(mesh, *lines, island, *attrs, from_axis, density)


def add_spire(mesh, start, pieces, profile, density, island, under, thick=True):
    """`under` is how many pieces the next whorl has: the fewer, the further in its flat sides lie, and the edge must stay below them."""
    profile = [(0.160 * np.cos(np.pi / under) - 0.006, profile[0][1]), *profile[1:]]
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.transpose(profile))))])
    turns = start + np.arange(pieces + 1) / pieces
    for a, b in zip(turns, turns[1:]):
        lines = []
        for t in (a, b):
            old = 1.06 if thick and any(abs(t - v) < 1e-6 for v in VARICES) else 1
            lines.append([spiral(t, SHRINK ** t * r * (old if 0 < j else 1), SHRINK ** t * h) for j, (r, h) in enumerate(profile)])
        attrs = [[(t, s, 9, *p) for s, p in zip(arc, line)] for t, line in zip((a, b), lines)]
        add_strip(mesh, *lines, island, *attrs, from_axis, density)


def add_tip(mesh, start, pieces, density, island):
    """The first whorls are too small to tell apart: a blunt cone."""
    turns = start + np.arange(pieces) / pieces
    ring, top = [spiral(t, SHRINK ** t * 0.243, SHRINK ** t * 0.76) for t in turns], spiral(0, 0, 0)
    patch, long = Patch(island), np.linalg.norm(ring[0] - top) * density
    wide = np.linalg.norm(ring[0] - ring[1]) * density / long
    for i in range(pieces):
        j = (i + 1) % pieces
        flat = [(long * np.sin(a), long * np.cos(a)) for a in ((i - pieces / 2) * wide, (i + 1 - pieces / 2) * wide)]
        patch.add(mesh, [ring[i], ring[j], top], [*flat, (0, 0)], outward=from_axis(np.mean([ring[i], ring[j]], axis=0)),
                  attrs=[(start + 0.3, 0.2, 9, *ring[i]), (start + 0.3, 0.2, 9, *ring[j]), (start + 1.5, 0.1, 9, *top)])


THROAT = 0.105, 0.690               # r and h of the middle of the opening
# where one stops seeing further in, for every point of the edge: towards the lip, from the tip down, how deep
DEEP = [(0.140, 0.560, 0.050), (0.180, 0.590, 0.055), (0.200, 0.650, 0.060), (0.196, 0.720, 0.060), (0.140, 0.790, 0.060), (0.060, 0.875, 0.040), (0.012, 0.940, 0.018),
        (0.000, 0.935, 0.022), (-0.014, 0.920, 0.018), (0.000, 0.820, 0.020), (0.045, 0.700, 0.045), (0.085, 0.640, 0.055), (0.120, 0.580, 0.055)]


def add_opening(mesh, density, island, far=False):
    """The flared lip from inside, orange behind it, and the end of what one can see. The attributes: how deep, the place along the edge,
    whether it is the outer lip, the distance from the edge."""
    lip = [(0, j) for j in range(CANAL + 1)] if not far else [(0, 0), (0, 2), (0, 4), (0, 6)]
    inner = [(0.25, 6), (0.5, 6), (0.75, 6), (1.0, 6), (1.0, 5), (1.0, 4)] if not far else [(0.5, 6), (1.0, 6), (1.0, 4)]
    rim = np.array([whorl_point(*at) for at in lip + inner])
    middle = spiral(0.0, *THROAT)
    deep = [spiral(0, r, h) - back * LENGTH * LOOKS for r, h, back in DEEP]
    n, along = len(rim), [ARC[j] for _, j in lip] + [ARC[-1] + 0.10 * (i + 1) for i in range(len(inner))]
    outer = [1.0] * len(lip) + [0.0] * len(inner)
    if not far:
        for i in range(n):
            j = (i + 1) % n
            end = 0.0 if j == 0 else along[j]
            a, b = (rim[i], deep[i]), (rim[j], deep[j])
            row = [[(0, s, o, 0), (1, s, o, np.linalg.norm(p[1] - p[0]))] for s, o, p in ((along[i], outer[i], a), (end, outer[j], b))]
            add_strip(mesh, a, b, island, *row, lambda m: middle - m + 0.3 * LOOKS, density)
    else:
        deep = rim
    patch, origin = Patch(island), deep[0]
    flat = [(np.dot(p - origin, LIP) * density, -np.dot(p - origin, TIP) * density) for p in deep]
    quads = [(0, 1, 12), (1, 2, 11, 12), (2, 3, 10, 11), (3, 4, 9, 10), (4, 5, 8, 9), (5, 6, 7, 8)] if not far else [(0, 1, 6), (1, 2, 5, 6), (2, 3, 4, 5)]
    for quad in quads:
        patch.add(mesh, [deep[i] for i in quad], [flat[i] for i in quad], outward=LOOKS, attrs=[(1.1 if not far else 0.7, along[i], 0, 9) for i in quad])


BODY_TURNS = [0, 0.03, 0.10] + [i / 16 for i in range(3, 17) if i != 15]


def add_shell(mesh):
    add_body_whorl(mesh, BODY_TURNS, range(len(PROFILE)), DENSITY, "shell")
    add_spire(mesh, 1, 12, SPIRE, DENSITY, "shell", 10)
    add_spire(mesh, 2, 10, SPIRE_THIN, DENSITY, "shell", 8)
    add_spire(mesh, 3, 8, SPIRE_THIN, DENSITY, "shell", 6)
    add_spire(mesh, 4, 6, SPIRE_THIN, DENSITY, "shell", 5)
    add_tip(mesh, 5, 5, DENSITY, "shell")
    add_opening(mesh, DENSITY, "opening")


def add_far_shell(mesh):
    add_body_whorl(mesh, [0, 0.10, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 1.0], (0, 2, 3, 5, 6), FAR_DENSITY, "shell_far")
    add_spire(mesh, 1, 8, SPIRE_THIN, FAR_DENSITY, "shell_far", 6, thick=False)
    add_spire(mesh, 2, 6, SPIRE_THIN[::2], FAR_DENSITY, "shell_far", 5, thick=False)
    add_tip(mesh, 3, 5, FAR_DENSITY, "shell_far")
    add_opening(mesh, FAR_DENSITY, "opening_far", far=True)


# ---------------------------------------------------------------------------------------------
# The soft body. The foot is a skirt round its sole; its lines run from the sole up to where they vanish in the shell.

SPLIT = 0.10                        # z where the hind part of the foot begins
#         sole              shoulder               top
FRONT_FOOT = [((0.88, SPLIT), (0.74, 0.34, SPLIT), (0.35, 0.60, SPLIT)),
              ((0.92, -0.65), (0.80, 0.42, -0.62), (0.62, 0.95, -0.60)),
              ((0.80, -1.35), (0.70, 0.46, -1.25), (0.66, 0.95, -1.15)),
              ((0.44, -1.86), (0.40, 0.42, -1.70), (0.42, 0.90, -1.45)),
              ((-0.40, -1.88), (-0.32, 0.46, -1.72), (0.02, 1.15, -1.50)),
              ((-0.82, -1.40), (-0.66, 0.56, -1.30), (-0.08, 1.35, -1.20)),
              ((-0.95, -0.65), (-0.78, 0.56, -0.65), (-0.20, 1.25, -0.70)),
              ((-0.90, SPLIT), (-0.74, 0.36, SPLIT), (-0.30, 0.62, SPLIT))]
REAR_FOOT = [((0.88, SPLIT), (0.74, 0.34, SPLIT), (0.35, 0.60, SPLIT)),
             ((0.80, 0.85), (0.62, 0.32, 0.85), (0.22, 0.44, 0.85)),
             ((0.55, 1.45), (0.40, 0.25, 1.38), (0.00, 0.33, 1.25)),
             ((0.00, 1.78), (0.00, 0.19, 1.62), (0.00, 0.33, 1.25)),
             ((-0.57, 1.45), (-0.42, 0.25, 1.38), (0.00, 0.33, 1.25)),
             ((-0.82, 0.85), (-0.64, 0.32, 0.85), (-0.22, 0.44, 0.85)),
             ((-0.90, SPLIT), (-0.74, 0.36, SPLIT), (-0.30, 0.62, SPLIT))]


def foot_lines(table):
    lines = []
    for (x, z), shoulder, top in table:
        sole = np.array([x, 0, z])
        middle = np.array([0, 0, np.clip(z, -1.0, 0.9)])
        edge = sole + 0.05 * unit(sole - middle) + (0, 0.10, 0)
        lines.append(np.array([sole, edge, shoulder, top]))
    return lines


def add_foot(model, name, table, middle, keep):
    mesh, far = model.mesh(name), model.far.setdefault(name, Mesh())
    lines = foot_lines(table)

    def attrs(line):
        return [(*p, h) for p, h in zip(line, (0, 0.1, 0.6, 1.2))]
    for a, b in zip(lines, lines[1:]):
        add_strip(mesh, a, b, "foot", attrs(a), attrs(b), lambda m: m - middle)
    simple = [lines[i][[0, 2, 3]] for i in keep]
    for a, b in zip(simple, simple[1:]):
        rows = [[(*p, h) for p, h in zip(line, (0.05, 0.6, 1.2))] for line in (a, b)]
        add_strip(far, a, b, "foot", *rows, lambda m: m - middle, FAR_DENSITY)
    sole, patch = [line[0] for line in lines], Patch("sole")
    for target, order, mirrored in ((mesh, list(range(len(sole))), False), (far, keep, True)):
        low, high = 0, len(order) - 1
        while high - low > 1:
            quad = [order[i] for i in ((low, low + 1, high - 1, high) if high - low > 2 else (low, low + 1, high))]
            patch.add(target, [sole[i] for i in quad], [(sole[i][0] * 15, sole[i][2] * 15) for i in quad], outward=(0, -1, 0), attrs=[tuple(sole[i]) for i in quad], mirrored=mirrored)
            low, high = low + 1, high - 1


OPERCULUM = np.array([-0.04, 0.43, 1.04])
LID = (0.66, 0.45)                  # half length and half width
LID_TURN = about((0, 1, 0), -8) @ about((0, 0, 1), 6) @ about((1, 0, 0), 12)


def add_operculum(model):
    """An oval lid, thick and horny."""
    mesh, far = model.bone("operculum", "foot_rear", OPERCULUM), model.far.setdefault("operculum", Mesh())
    around = np.radians(np.arange(8) * 45 + 22.5)
    shape = np.stack([LID[1] * np.sin(around), 0 * around, LID[0] * np.cos(around)], axis=1)
    top = OPERCULUM + (shape * (0.94, 1, 0.94) + (0, 0.07, 0)) @ LID_TURN.T
    low = OPERCULUM + (shape * (1.03, 1, 1.03) - (0, 0.07, 0)) @ LID_TURN.T
    up = LID_TURN[:, 1]
    face, edge = Patch("lid"), Patch("lid_edge")

    def place(k, size=1.0):
        return shape[k][0] * size, shape[k][2] * size
    for quad in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
        for target, mirrored in ((mesh, False), (far, True)):
            face.add(target, [top[k] for k in quad], [np.multiply(place(k), DENSITY) for k in quad], outward=up, attrs=[place(k) for k in quad], mirrored=mirrored)
        face.add(mesh, [low[k] for k in quad], [np.multiply(place(k), DENSITY) for k in quad], outward=-up, attrs=[place(k) for k in quad], mirrored=True)
    for k in range(8):
        m, wide = (k + 1) % 8, np.linalg.norm(top[k] - top[(k + 1) % 8]) * DENSITY
        for target in (mesh,) if k % 2 else (mesh, far):
            edge.add(target, [top[k], top[m], low[m], low[k]], [(0, 0), (wide, 0), (wide, 4), (0, 4)], inside=OPERCULUM, mirrored=k not in (1, 2) or target is far, attrs=[(0, 0), (wide, 0), (wide, 4), (0, 4)])


HEAD = np.array([0.10, 0.80, -1.40])
#             z      x middle, half width, top, bottom
HEAD_RINGS = [(-1.35, 0.18, 0.44, 1.12, 0.46), (-1.95, 0.08, 0.41, 0.94, 0.38), (-2.22, 0.06, 0.26, 0.78, 0.42)]


def add_head(model):
    """Broad and flat, with the snout between the tentacles."""
    mesh, far = model.bone("head", "body", HEAD), model.far.setdefault("head", Mesh())
    rings = [np.array([(m - 0.55 * w, top, z), (m + 0.55 * w, top, z), (m + w, (top + low) / 2, z), (m + 0.6 * w, low, z), (m - 0.6 * w, low, z), (m - w, (top + low) / 2, z)])
             for z, m, w, top, low in HEAD_RINGS]
    middle = np.array([0.1, 0.7, -1.8])
    patches = [Patch("head") for _ in range(6)]
    for k in range(6):
        m = (k + 1) % 6
        deep = np.concatenate([[0], np.cumsum([np.linalg.norm((b[k] + b[m] - a[k] - a[m]) / 2) for a, b in zip(rings, rings[1:])])]) * DENSITY
        for i in range(2):
            points = [rings[i][k], rings[i][m], rings[i + 1][m], rings[i + 1][k]]
            wide = [np.linalg.norm(rings[j][k] - rings[j][m]) * DENSITY / 2 for j in (i, i + 1)]
            patches[k].add(mesh, points, [(-wide[0], deep[i]), (wide[0], deep[i]), (wide[1], deep[i + 1]), (-wide[1], deep[i + 1])], outward=np.mean(points, axis=0) - middle,
                           attrs=[(*p, 0) for p in points])
            if k in (0, 1, 5):
                patches[k].add(far, points, [(-wide[0], deep[i]), (wide[0], deep[i]), (wide[1], deep[i + 1]), (-wide[1], deep[i + 1])], outward=np.mean(points, axis=0) - middle, mirrored=True)
    face, end = Patch("head"), rings[-1]
    for quad in ((0, 1, 2, 5), (5, 2, 3, 4)):
        for target in (mesh, far):
            face.add(target, [end[i] for i in quad], [(end[i][0] * DENSITY, -end[i][1] * DENSITY) for i in quad], outward=(0, 0, -1), attrs=[(*end[i], 1) for i in quad], mirrored=target is far)


TENTACLE = [np.array(p) for p in ((0.21, 0.71, -1.93), (0.46, 0.66, -2.36), (0.66, 0.52, -2.76), (0.80, 0.42, -3.18))]
THICK = (0.115, 0.088, 0.060, 0.012)


def add_tentacle(model, name, side, patches):
    """Three-sided and long; the eye sits on a swelling on the outer side of its base."""
    line = [p * (side, 1, 1) + (0.06, 0, 0) for p in TENTACLE]
    mesh = model.bone(f"tentacle_{name}", "head", line[0])
    tip = model.bone(f"tentacle_{name}_tip", f"tentacle_{name}", line[2])
    far = model.far.setdefault(f"tentacle_{name}", Mesh())
    model.far[f"tentacle_{name}_tip"] = Mesh()
    first = not patches
    if first:
        patches["tentacle"], patches["eye"] = Patch("tentacle"), Patch("eye")
    rings, spots = [], [0.0]
    for i, (p, r) in enumerate(zip(line, THICK)):
        along = unit(line[min(i + 1, 3)] - line[max(i - 1, 0)])
        out = unit(np.cross((0, 1, 0), along))
        up = np.cross(along, out)
        rings.append([p + r * (np.cos(a) * up + np.sin(a) * out) for a in np.radians((45, 135, 225, 315))])
        spots += [spots[-1] + np.linalg.norm(line[i + 1] - p)] if i < 3 else []
    for i in range(3):
        for k in range(4):
            m = (k + 1) % 4
            points = [rings[i][k], rings[i][m], rings[i + 1][m], rings[i + 1][k]]
            flat = [(3 * k, spots[i] * DENSITY), (3 * k + 3, spots[i] * DENSITY), (3 * k + 3, spots[i + 1] * DENSITY), (3 * k, spots[i + 1] * DENSITY)]
            patches["tentacle"].add(tip if i == 2 else mesh, points, flat, inside=(line[i] + line[i + 1]) / 2, attrs=[(s / DENSITY, q) for q, s in flat], mirrored=not first)
    for k in range(2):      # from afar two crossed blades
        a, b, c, d = rings[0][k], rings[0][k + 2], rings[2][k + 2], rings[2][k]
        for ends, reach in (((a, b, c, d), (0, 2)), ((d, c, line[3]), (2, 3))):
            flat = [(1, spots[reach[0]] * DENSITY), (3, spots[reach[0]] * DENSITY), (3, spots[reach[1]] * DENSITY), (1, spots[reach[1]] * DENSITY)]
            flat = flat if len(ends) == 4 else [flat[0], flat[1], (2, spots[3] * DENSITY)]
            patches["tentacle"].add(far, list(ends), flat, outward=(0, 1, 0.1), mirrored=True)
    out = np.array([side, 0.25, 0.0])
    foot = line[0] + (0.10 * side, 0.0, -0.10)
    base = [foot + np.array(p) for p in ((0, 0.10, 0), (0, 0, -0.12), (0, -0.09, 0), (0, 0, 0.12))]
    top = foot + 0.13 * unit(out)
    for k in range(4):
        patches["eye"].add(mesh, [base[k], base[(k + 1) % 4], top], [(4 * k, 5), (4 * k + 4, 5), (4 * k + 2, 0)], outward=np.mean([base[k], base[(k + 1) % 4]], axis=0) - foot + 0.4 * out,
                           attrs=[(0, 0), (0, 0), (1, 0)], mirrored=not first)


SIPHON = [spiral(0, 0.050, 0.74) - 0.030 * LENGTH * LOOKS, spiral(0, 0.002, 0.98) - 0.008 * LENGTH * LOOKS, spiral(0, 0, 1.055) + (0, 0.05, 0)]


def add_siphon(model):
    """A short tube that lies in the canal and looks out of its end."""
    mesh = model.bone("siphon", "body", SIPHON[0])
    model.far["siphon"] = Mesh()
    line = SIPHON
    rings, spots = [], np.cumsum([0] + [np.linalg.norm(q - p) for p, q in zip(line, line[1:])])
    for i, (p, r) in enumerate(zip(line, (0.13, 0.150, 0.200))):
        along = unit(line[min(i + 1, 2)] - line[max(i - 1, 0)])
        out = unit(np.cross(along, (0, 1, 0)))
        rings.append([p + r * (np.cos(a) * out + np.sin(a) * np.cross(out, along)) for a in np.radians(np.arange(6) * 60)])
    tip, far_tip = model.bone("siphon_tip", "siphon", SIPHON[1]), model.far.setdefault("siphon_tip", Mesh())
    skin, hole, deep = Patch("siphon"), Patch("hole"), line[1]
    for k in range(6):
        m = (k + 1) % 6
        for i in range(2):
            points = [rings[i][k], rings[i][m], rings[i + 1][m], rings[i + 1][k]]
            flat = [(5 * k, -spots[i] * DENSITY), (5 * k + 5, -spots[i] * DENSITY), (5 * k + 5, -spots[i + 1] * DENSITY), (5 * k, -spots[i + 1] * DENSITY)]
            skin.add(tip if i else mesh, points, flat, inside=(line[i] + line[i + 1]) / 2, attrs=[(-v / DENSITY, u) for u, v in flat])
        if k % 2 == 0:
            quad = [rings[2][k], rings[2][m], rings[2][(m + 1) % 6], deep]
            turned = np.radians([60 * k, 60 * k + 60, 60 * k + 120])
            flat = [(5.5 * np.cos(a), 5.5 * np.sin(a)) for a in turned] + [(0, 0)]
            hole.add(tip, quad, flat, outward=unit(line[2] - line[1]), attrs=[(u, v) for u, v in flat])
            hole.add(far_tip, quad, flat, outward=unit(line[2] - line[1]), mirrored=True)
            points = [rings[1][k], rings[1][(m + 1) % 6], rings[2][(m + 1) % 6], rings[2][k]]
            flat = [(5 * k, -spots[1] * DENSITY), (5 * k + 10, -spots[1] * DENSITY), (5 * k + 10, -spots[2] * DENSITY), (5 * k, -spots[2] * DENSITY)]
            skin.add(far_tip, points, flat, inside=(line[1] + line[2]) / 2, mirrored=True)


SIDES = (("right", 1), ("left", -1))


def build():
    Patch.every.clear()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0, 0))
    add_shell(model.bone("shell", "body", AXIS))
    add_far_shell(model.far.setdefault("shell", Mesh()))
    model.bone("foot", "body", (0, 0, SPLIT))
    model.bone("foot_rear", "foot", (0, 0, SPLIT))
    add_foot(model, "foot", FRONT_FOOT, np.array([0.05, 0.3, -0.6]), [0, 2, 3, 4, 5, 7])
    add_foot(model, "foot_rear", REAR_FOOT, np.array([0, 0.1, 0.7]), [0, 2, 3, 4, 6])
    add_operculum(model)
    add_head(model)
    patches = {}
    for name, side in SIDES:
        add_tentacle(model, name, side, patches)
    add_siphon(model)
    used = pack([p for p in Patch.every if any(not f.mirrored for f in p.faces)])
    return model, used


# ---------------------------------------------------------------------------------------------
# Painting.

ROWS = 0.0700                       # breadth of a spiral rib, in shares of the length at the opening
MARKS = 18                          # crescents to the whorl
BUFF, CREAM, CHESTNUT, DARK = (218, 164, 108), (243, 219, 183), (152, 80, 38), (62, 33, 26)


def scallop(along):
    """0 at the points of the lip, 1 in the bays between them."""
    return np.abs(np.sin(np.pi * along / ROWS)) ** 0.8


def cut_lip(attrs, island):
    """What is missing between the points of the outer lip, outside and inside alike."""
    if island == "shell":
        along, edge, outer = attrs[..., 1], attrs[..., 2], attrs[..., 0] < 0.5
    else:
        along, edge, outer = attrs[..., 1], attrs[..., 3], attrs[..., 2] > 0.99
    return outer & (along > 0.09) & (along < 0.56) & (edge < 0.095 * scallop(along) - 0.01)


def paint_shell(attrs, fine=True):
    """Broad flat ribs along the whorls. On each of them crescents, their bellies towards the opening: chestnut to nearly black, and
    behind each the cream runs out into buff. Where dark ones lie side by side they make the streaks across the whorls."""
    turn, arc, edge = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    x, y, z = attrs[..., 3], attrs[..., 4], attrs[..., 5]
    size = SHRINK ** turn
    row = arc / ROWS - 0.60                         # the first, narrow one is the beaded cord below the suture
    rib = np.floor(row)
    v = row - rib - 0.5
    shift = 0.35 * noise(rib * 0.55 + 4, turn * 3, 3) + 0.55 * cell_random(rib, 0 * rib, 4)
    along = turn * MARKS - 2.6 * v * v + shift
    mark, p = np.floor(along), along - np.floor(along)      # p grows away from the opening
    streak = noise(mark * 0.45 + 3, rib * 0.40 + 8, 5)
    dark = np.clip(0.18 + 1.25 * (0.62 * streak + 0.38 * cell_random(mark, rib, 6) - 0.18), 0, 1)
    thick = (0.24 + 0.34 * dark) * (1 - 2.0 * v * v)
    colour = ramp(p, [0.30, 0.62, 1.0], [BUFF, CREAM, (232, 200, 158)])
    ink = ramp(dark, [0.25, 0.50, 0.72], [(178, 108, 60), CHESTNUT, DARK])
    small = step(3.1, 2.3, turn)
    colour = mix(colour, ink, step(thick + 0.13, thick - 0.13, p) * (0.35 + 0.60 * small))
    if fine:
        colour = mix(colour, (156, 98, 58), 0.42 * step(0.36, 0.48, np.abs(v)) * step(3.4, 2.4, turn))
    # below the suture a cord with beads, with the seam's shadow above it
    cord = step(0.048, 0.034, arc) * (turn < 4.5)
    beads = np.sin(2 * np.pi * turn * 26) > -0.1
    colour = mix(colour, np.where(beads[..., None], (232, 204, 166), (136, 78, 46)), 0.85 * cord)
    colour = mix(colour, (84, 50, 36), 0.60 * step(0.012, 0.0, arc) * (turn > 0.02) * (turn < 5))
    # towards the canal the marks melt into bands of buff and brown
    base = step(0.50, 0.60, arc) * (turn < 0.98)
    bands = ramp(noise(turn * 14, arc * 26, 7), [0.3, 0.7], [(190, 128, 82), (236, 208, 168)])
    colour = mix(colour, bands, 0.72 * base)
    # old lips
    for at in VARICES:
        ridge = step(0.030, 0.014, np.abs(turn - at)) * (arc > 0.02)
        bars = np.where((np.floor(row * 2) % 2 == 0)[..., None], (238, 208, 166), (128, 70, 42))
        colour = mix(colour, bars, 0.70 * ridge * step(4.0, 3.0, turn))
        colour = mix(colour, (96, 58, 40), 0.35 * step(0.022, 0.010, np.abs(turn - at + 0.034)))
    # the spire is older: worn, and with some crust
    cloud = 0.6 * noise(2.3 * x + 3.1 * z + 20, 3.3 * y - 2.0 * x + 9, 8) + 0.4 * noise(7 * x + 4 * z + 40, 8 * y + 5 * z + 40, 9)
    colour = colour * (0.86 + 0.26 * cloud)[..., None]
    worn = step(1.2, 4.0, turn)
    colour = mix(colour, ramp(cloud, [0.3, 0.7], [(160, 112, 92), (222, 190, 160)]), 0.42 * worn)
    colour = mix(colour, (172, 128, 134), 0.45 * worn * step(0.60, 0.72, cloud))
    # the lip: pale, a dark spot on every second rib
    lip = step(0.42, 0.22, edge) * (turn < 0.5) * (arc > 0.03) * (arc < 0.66)
    teeth = step(0.55, 0.30, np.abs((arc / (2 * ROWS)) % 1 - 0.5) * 2)
    colour = mix(colour, (236, 206, 160), 0.80 * lip)
    colour = mix(colour, (118, 64, 38), 0.75 * lip * teeth)
    # the inner lip lies over the last whorl as a layer of porcelain: white, with black folds
    inner = step(0.84, 0.87, turn) * (turn <= 1.0001) * (arc > 0.25)
    folds = np.sin(2 * np.pi * arc / 0.036) > 0.15
    colour = mix(colour, np.where(folds[..., None], (66, 40, 34), (242, 222, 192)), 0.92 * inner)
    # a soft shade below, from which the light does not depend on the side
    down = (from_axis_all(x, y, z) @ LOOKS)
    return colour * (1 - 0.14 * step(0.3, 1.0, down / (1.1 * size)))[..., None]


def from_axis_all(x, y, z):
    away = np.stack([x, y, z], axis=-1) - AXIS
    return away - (away @ TIP)[..., None] * TIP


def paint_opening(attrs):
    """White edge with pairs of dark teeth, orange behind it, darker inside."""
    deep, along, outer, edge = (attrs[..., i] for i in range(4))
    colour = ramp(deep, [0.0, 0.18, 0.40, 0.75, 1.0, 1.1], [(244, 226, 196), (240, 200, 150), (226, 138, 72), (190, 92, 44), (120, 56, 32), (88, 42, 28)])
    pair = (along / (2 * ROWS)) % 1
    teeth = (np.minimum(np.abs(pair - 0.32), np.abs(pair - 0.68)) < 0.12) & (along > 0.05)
    colour = mix(colour, (74, 40, 30), 0.88 * teeth * (outer > 0.99) * step(0.42, 0.26, deep))
    folds = np.sin(2 * np.pi * along / 0.036) > 0.15
    return mix(colour, np.where(folds[..., None], (66, 40, 34), (242, 222, 192)), 0.85 * (outer < 0.5) * step(0.45, 0.30, deep))


def cells(x, y, z, size, seed):
    """Distance to the nearest and to the second nearest of points strewn in space, in shares of `size`."""
    p = np.stack([x, y, z], axis=-1) / size
    base, best = np.floor(p), np.full((2, *x.shape), 9.0)
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                c = base + (i, j, k)
                code = c[..., 1] * 157 + c[..., 2]
                seedling = c + np.stack([cell_random(c[..., 0], code, seed + n) for n in range(3)], axis=-1)
                d = np.linalg.norm(p - seedling, axis=-1)
                best = np.where(d < best[0], np.stack([d, best[0]]), np.where(d < best[1], np.stack([best[0], d]), best))
    return best


SKIN = [(226, 200, 142), (242, 226, 178), (248, 238, 204)]


def paint_skin(x, y, z, seed, size=0.19, share=0.80):
    """Cream to yellow with reddish brown spots, between which the cream is left as a net."""
    near, next_ = cells(x, y, z, size, seed)
    colour = ramp(noise(x * 1.6 + 9, z * 1.6 + y + 9, seed), [0.2, 0.5, 0.8], SKIN)
    here = step(0.10, 0.24, next_ - near) * step(share, share - 0.18, near)
    brown = ramp(noise(x * 5 + 30, z * 5 + 4 * y + 30, seed + 5), [0.3, 0.7], [(140, 70, 42), (178, 104, 62)])
    return mix(colour, brown, 0.90 * here)


def paint_foot(attrs):
    x, y, z, up = (attrs[..., i] for i in range(4))
    colour = paint_skin(x, y, z, 31)
    colour = mix(colour, (246, 232, 186), 0.75 * step(0.10, 0.04, up))
    return colour * (1 - 0.38 * step(0.60, 1.15, up))[..., None]


def paint_sole(attrs):
    x, z = attrs[..., 0], attrs[..., 2]
    return ramp(noise(x * 3 + 5, z * 3 + 5, 41), [0.2, 0.8], [(224, 200, 154), (240, 222, 182)])


def paint_head(attrs):
    x, y, z, face = (attrs[..., i] for i in range(4))
    colour = mix(paint_skin(x, y, z, 51, 0.20, 0.72), (236, 208, 96), 0.35 * step(-1.5, -2.1, z))
    mouth = np.hypot((x - 0.06) / 0.10, (y - 0.54) / 0.055) < 1
    colour = mix(colour, (96, 48, 34), 0.85 * mouth * (face > 0.99))
    return colour * (1 - 0.30 * step(-1.75, -1.45, z))[..., None]


def paint_tentacle(attrs):
    """Yellow, black, yellow, black, and the tip yellow."""
    s = attrs[..., 0]
    colour = ramp(s, [0, 0.15, 0.3, 1.2], [(232, 206, 128), (238, 208, 84), (244, 212, 58), (246, 220, 80)])
    for start, end in ((0.22, 0.56), (0.72, 1.08)):
        colour = np.where(((s > start) & (s < end))[..., None], (34, 26, 26), colour)
    return colour


def paint_eye(attrs):
    return np.where((attrs[..., 0] > 0.42)[..., None], (22, 18, 20), (232, 204, 116))


def paint_lid(attrs):
    """Rings of growth round a point nearer to one side."""
    x, z = attrs[..., 0], attrs[..., 1]
    out = np.hypot(x / LID[1], z / LID[0])
    around = np.arctan2(x, z)
    rings = np.sin(2 * np.pi * (out * 4.6 + 0.16 * np.sin(around + 1) + 0.12 * noise(around * 2 + 9, out * 3, 61)))
    colour = ramp(0.5 + 0.5 * rings, [0.1, 0.5, 0.9], [(66, 46, 36), (86, 62, 47), (108, 81, 61)])
    return mix(colour, (134, 106, 80), 0.5 * step(0.86, 0.96, out))


def paint_lid_edge(attrs):
    return ramp(attrs[..., 1], [0, 2, 4], [(120, 92, 70), (82, 58, 44), (56, 38, 32)])


def paint_siphon(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0.6, 1.3, 1.65, 1.78], [(196, 146, 100), (236, 202, 156), (240, 212, 156), (242, 222, 136)])
    return mix(colour, (176, 112, 74), 0.45 * step(0.60, 0.72, noise(s * 9, q * 0.35, 71)) * (s < 1.62))


def paint_hole(attrs):
    out = np.hypot(attrs[..., 0], attrs[..., 1])
    return ramp(out, [2.4, 3.6, 4.4], [(58, 28, 26), (120, 62, 40), (246, 224, 118)])


PAINTERS = {"shell": paint_shell, "shell_far": lambda a: paint_shell(a, False), "opening": paint_opening, "opening_far": paint_opening, "foot": paint_foot, "sole": paint_sole,
            "head": paint_head, "tentacle": paint_tentacle, "eye": paint_eye, "lid": paint_lid, "lid_edge": paint_lid_edge, "siphon": paint_siphon, "hole": paint_hole}


def every_face(model):
    return [face for mesh in [b.mesh for b in model.bones.values()] + list(model.far.values()) for face in mesh.faces]


def paint(model):
    """Every part keeps the texels at its own edge, before a neighbour's margin may spread over them; the gaps of the lip are cut last."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    gone, every, parts = np.zeros_like(alpha), np.zeros_like(alpha), []
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(every_face(model), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        parts.append((part, mask))
        every |= mask
        if island in ("shell", "opening"):
            gone[mask] |= cut_lip(attrs[mask], island)
    for steps in range(3):
        for part, mask in parts:
            part, wide = paintkit.bleed(part, mask, steps)
            fresh = wide & ~alpha
            colour[fresh] = part[fresh]
            alpha |= fresh
    alpha &= ~(gone | (paintkit.grow(gone, 1) & ~every))
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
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
    count = np.zeros((HEIGHT, WIDTH), int)
    for name in {face.island for face in faces}:
        count += paintkit.bake(faces, name, WIDTH, HEIGHT)[0]
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations. A pose says where each bone is in the space of the model; from that follows what it does relative to its parent.

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    """Front up, right side down, turned to the right; degrees."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Rig:
    def __init__(self, model):
        self.pivots = {b.name: np.array(b.pivot) for b in model.bones.values()}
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
            matrix = turn * size            # the columns, so the bone is stretched along its own axes
            offset = pivot + shift - matrix @ pivot
            if self.rig.parents[bone]:
                above, place = self.there(self.rig.parents[bone])
                matrix, offset = above @ matrix, above @ offset + place
            self.space[bone] = matrix, offset
        return self.space[bone]

    def at(self, bone, point):
        matrix, offset = self.there(bone)
        return matrix @ point + offset

    def move(self, bone, turn=np.eye(3), shift=(0, 0, 0), size=(1, 1, 1)):
        """Relative to the parent."""
        self.local[bone] = turn, np.asarray(shift, float), np.ones(3) * size

    def put(self, bone, turn, pivot, size=1.0):
        """In the space of the model: how it is turned, where its pivot is, how large it is. The parent has one size in all directions."""
        above, place = self.there(self.rig.parents[bone])
        scale = np.linalg.norm(above[:, 0])
        shift = np.linalg.solve(above, np.asarray(pivot) - place) - self.rig.pivots[bone]
        self.local[bone] = (above / scale).T @ turn, shift, np.ones(3) * size / scale

    def rest_shell(self, turn):
        """Turns the shell and lets it down until it touches the ground."""
        pivot = self.rig.pivots["shell"]
        self.put("shell", turn, (pivot[0], -((self.rig.shell - pivot) @ turn.T)[:, 1].min(), pivot[2]))


def make_clip(rig, length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    poses = [pose_at(i / steps) for i in range(steps)]
    nothing = np.eye(3), np.zeros(3), np.ones(3)

    def at(phase, bone):
        return poses[int(round(phase * steps)) % steps].local.get(bone, nothing)
    phases = [i / steps for i in range(steps)]
    for bone in rig.pivots:
        turns = [angles(at(p, bone)[0]) for p in phases]
        for i in range(1, steps):           # keeps an angle from jumping between -180 and 180
            turns[i] = turns[i] - 360 * np.round((turns[i] - turns[i - 1]) / 360)
        if np.abs(turns).max() > 0.05:
            clip.rotate(bone, lambda phase, turns=turns: turns[int(round(phase * steps)) % steps])
        if any(np.abs(at(p, bone)[1]).max() > 5e-4 for p in phases):
            clip.track(bone, "position", lambda phase, bone=bone: at(phase, bone)[1] * (-1, 1, 1))
        if any(np.abs(at(p, bone)[2] - 1).max() > 1e-3 for p in phases):
            clip.track(bone, "scale", lambda phase, bone=bone: at(phase, bone)[2])
    return clip


def animations(model):
    sine, rig, clips = animkit.sine, Rig(model), {}

    def idle(phase):
        """The foot stretches ahead and draws its hind part after it; the shell rocks above it."""
        pose = Pose(rig)
        wave = [sine(phase, 2, lag) for lag in (0, 90, 180)]
        turn = tilt(0.9 * sine(phase, 1, 40), 1.6 * sine(phase, 1), 0.6 * sine(phase, 1, 90))
        pose.move("shell", turn, (0.015 * sine(phase, 1, 20), 0.012 * sine(phase, 2, 60), 0.02 * wave[1]))
        pose.move("foot", size=(1 + 0.018 * wave[0], 1 + 0.02 * wave[2], 1 + 0.014 * wave[1]))
        pose.move("foot_rear", size=(1 + 0.022 * wave[2], 1, 1 + 0.028 * wave[0]))
        pose.move("operculum", tilt(1.5 * wave[1], 1.0 * sine(phase, 1, 120)))
        pose.move("head", tilt(2.0 * sine(phase, 2, 50), 0, 4.0 * sine(phase, 1, 30)), (0, 0, 0.03 * sine(phase, 2, 200)))
        for (name, side), lag in zip(SIDES, (0, 140)):
            pose.move(f"tentacle_{name}", tilt(6 * sine(phase, 2, lag + 40), 0, side * 4 + 9 * sine(phase, 1, lag)))
            pose.move(f"tentacle_{name}_tip", tilt(8 * sine(phase, 2, lag + 110), 0, 11 * sine(phase, 1, lag + 60)))
        pose.put("siphon", turn, pose.at("shell", rig.pivots["siphon"]))
        pose.move("siphon_tip", tilt(5 + 5 * sine(phase, 2, 100), 0, 14 * sine(phase, 1, 200)))
        return pose
    clips["idle"] = make_clip(rig, 7.0, 56, idle)

    def hide(phase):
        """The shell lies on its lip, the last whorl and the spire; the lid stands in the opening, and all else is small behind it."""
        pose = Pose(rig)
        pose.rest_shell(tilt(HIDE_PITCH, HIDE_ROLL))
        matrix, _ = pose.there("shell")
        looks = matrix @ LOOKS
        middle = pose.at("shell", spiral(0.0, 0.118, 0.690)) - (0.20 + 0.03 * sine(phase)) * looks
        small, inside = 0.05, middle - 0.35 * looks
        for bone in ("foot", "head", "siphon"):
            pose.put(bone, np.eye(3), inside, small)
        lid = np.stack([np.cross(looks, matrix @ TIP), looks, matrix @ TIP], axis=1) @ about((0, 1, 0), 14)
        pose.put("operculum", lid @ LID_TURN.T, middle, 1.22)
        return pose
    clips["hide"] = make_clip(rig, 3.6, 24, hide)
    return clips


HIDE_PITCH, HIDE_ROLL = 3, 4.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal, rows = build()
    every = np.array([p for f in animal.faces() for p in f.points])
    shell = np.array([p for f in animal.mesh("shell").faces for p in f.points])
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar; {rows} rows of the texture used")
    print({name: (len(bone.mesh.faces), len(animal.far.get(name, bone.mesh).faces)) for name, bone in animal.bones.items()})
    for what, points in (("animal", every), ("shell", shell)):
        print(what, "from", np.round(points.min(axis=0), 3), "to", np.round(points.max(axis=0), 3))
    print("shell length", np.round(np.linalg.norm(shell - spiral(0, 0, 0), axis=1).max(), 3))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.6, 0.3, 0.09)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
