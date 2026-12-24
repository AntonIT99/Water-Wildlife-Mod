"""Common hermit crab (Pagurus bernhardus) in the shell of a common whelk (Buccinum undatum): model, texture and animations.

    python tools/species/common_hermit_crab.py            writes the three asset files
    python tools/species/common_hermit_crab.py --layout   writes a texture that shows the layout instead

A grown one at real size, 16 units to the block. Its length is that of the carapace, 2.5 cm or 0.4 units, most of which is hidden:
the shell is 8 cm long, and from the claws to the tip of the shell it is about 10.5 cm. It stands on the ground, y = 0.

A whelk is wound to the right. Whoever lives in it looks out from under the outer lip, with the spire pointing back over its own
right side. The shell is computed as such a spiral: every whorl is the next one shrunk by the same share.

Every part lies on a patch of the texture of its own; `pack` finds the places. The animations say where feet, claws and shell are,
and `Pose` finds what each bone does.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "common_hermit_crab"
WIDTH, HEIGHT = 256, 256
CARAPACE = 0.40
SHELL_DENSITY, CRAB_DENSITY, FAR_DENSITY = 96, 140, 44     # texels to the unit


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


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
# The whelk. In shares of its height: r from the axis, h from the tip down.

SHELL = 1.34                        # the very tip is worn off
SHRINK = 0.66                       # from one whorl to the one above it
#           suture          shoulder        widest          base           neck           end of the canal
PROFILE = [(0.183, 0.420), (0.268, 0.482), (0.304, 0.585), (0.262, 0.745), (0.150, 0.905), (0.080, 1.000)]
SPIRE = [(0.183, 0.420), (0.288, 0.530), (0.287, 0.655)]     # its lower edge dives under the next whorl
APEX = unit((0.74, 0.12, 0.66))     # to the crab's right, back and a little up
TIPPED = 50                         # how far the opening looks down from straight ahead
MOUTH = (0.150, 0.690)              # the middle of the opening


def shell_axes():
    ahead = unit(np.cross((0, 1, 0), APEX))
    ahead = ahead if ahead[2] < 0 else -ahead
    down = np.cross(APEX, ahead)
    down = down if down[1] < 0 else -down
    looks = np.cos(np.radians(TIPPED)) * ahead + np.sin(np.radians(TIPPED)) * down
    return APEX, looks, np.cross(APEX, looks)       # tip, the way the opening looks, outer lip


TIP, LOOKS, LIP = shell_axes()
FRONT = np.array([-0.03, 0.300, -0.185])            # the middle of the front edge of the carapace
OPENING = FRONT + (0.110, 0.100, 0.225)               # the middle of the shell's opening


def shell_point(turn, r, h):
    """`turn` counts whorls from the edge of the opening back towards the tip."""
    size = SHRINK ** turn
    a = 2 * np.pi * turn
    out = np.cos(a) * LIP - np.sin(a) * LOOKS
    return OPENING + SHELL * (size * r * out - size * h * TIP - (MOUTH[0] * LIP - MOUTH[1] * TIP))


def swell(turn, j, folds, last):
    """The folds that run across the whorls: every second edge stands out a little."""
    return 1 + (0.030 if j in (1, 2) and j != last else 0) * (1 if round(turn * folds) % 2 else -1) * min(1, turn * 4)


def add_whorls(mesh, start, end, pieces, profile, density, island, bumps=True):
    """One strip of the texture from suture to base for each piece, so that no texel is stretched."""
    turns = np.linspace(start, end, pieces + 1)
    per_turn = pieces / (end - start)
    r, h = np.transpose(profile)
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(h)))])
    for a, b in zip(turns, turns[1:]):
        patch = Patch(island)
        rows = []
        for turn in (a, b):
            rows.append([shell_point(turn, r[j] * (swell(turn, j, per_turn, len(r) - 1) if bumps else 1), h[j]) for j in range(len(r))])
        rows = np.array(rows)
        wide = np.linalg.norm(rows[0] - rows[1], axis=1) * density / 2
        deep = SHELL * density * np.stack([arc * SHRINK ** a, arc * SHRINK ** b])
        for j in range(len(r) - 1):
            corners = [(0, j), (0, j + 1), (1, j + 1), (1, j)]
            points = [rows[i, m] for i, m in corners]
            middle = np.mean(points, axis=0)
            axis = OPENING - SHELL * (MOUTH[0] * LIP - MOUTH[1] * TIP)
            outward = middle - axis - TIP * np.dot(middle - axis, TIP)
            patch.add(mesh, points, [(wide[m] * (1 if i == 0 else -1), deep[i, m]) for i, m in corners], outward=outward,
                      attrs=[((a, b)[i], arc[m], *rows[i, m]) for i, m in corners])


def add_tip(mesh, start, pieces, density, island):
    """The first whorls are too small to tell apart: a blunt cone."""
    turns = start + np.linspace(0, 1, pieces + 1)[:-1]
    r, h = 0.278, 0.60
    size = SHRINK ** (start + 0.25)
    ring = [OPENING + SHELL * (size * (r * (np.cos(2 * np.pi * t) * LIP - np.sin(2 * np.pi * t) * LOOKS) - h * TIP) - (MOUTH[0] * LIP - MOUTH[1] * TIP)) for t in turns]
    top = OPENING + SHELL * (-0.052 * TIP - (MOUTH[0] * LIP - MOUTH[1] * TIP))
    patch = Patch(island)
    long, step_ = np.linalg.norm(ring[0] - top) * density, np.linalg.norm(ring[0] - ring[1]) / np.linalg.norm(ring[0] - top)
    for i in range(pieces):
        j = (i + 1) % pieces
        flat = [(long * np.sin(a), long * np.cos(a)) for a in ((i - pieces / 2) * step_, (i + 1 - pieces / 2) * step_)]
        patch.add(mesh, [ring[i], ring[j], top], [*flat, (0, 0)], inside=np.mean(ring, axis=0) - 0.01 * TIP,
                  attrs=[(start + 0.4, 0.2, *ring[i]), (start + 0.4, 0.2, *ring[j]), (start + 0.4, 0.0, *top)])


INNER = [tuple(SHRINK * v for v in PROFILE[i]) for i in (5, 4, 3)]      # pillar and wall opposite the outer lip: the whorl before


def add_opening(mesh, density, island, far=False):
    """Porcelain behind the edge, then darkness, out of which the crab looks."""
    rim = PROFILE + INNER if not far else [PROFILE[0], PROFILE[2], PROFILE[3], PROFILE[5], INNER[0], INNER[2]]
    centre = np.array(MOUTH)
    rings = [[shell_point(0.02, *(centre + 0.80 * (np.array(p) - centre))) if far else shell_point(0, *p) for p in rim]]
    if not far:
        rings.append([shell_point(0.17, *(centre + 0.80 * (np.array(p) - centre))) for p in rim])
        middle = np.mean(rings[0] + rings[1], axis=0)
        n = len(rim)
        for i in range(n):
            j = (i + 1) % n
            points = [rings[0][i], rings[0][j], rings[1][j], rings[1][i]]
            wide = [np.linalg.norm(points[0] - points[1]) * density / 2, np.linalg.norm(points[2] - points[3]) * density / 2]
            deep = np.linalg.norm(points[0] + points[1] - points[2] - points[3]) * density / 2
            Patch(island).add(mesh, points, [(-wide[0], 0), (wide[0], 0), (wide[1], deep), (-wide[1], deep)], outward=middle - np.mean(points, axis=0),
                              attrs=[(0, *points[0]), (0, *points[1]), (1, *points[2]), (1, *points[3])])
    end, patch = rings[-1], Patch(island)
    flat = [(p[0] * SHELL * density, p[1] * SHELL * density) for p in rim]
    quads = [(0, 1, 8), (1, 2, 7, 8), (2, 3, 6, 7), (3, 4, 5, 6)] if not far else [(0, 1, 4, 5), (1, 2, 3, 4)]
    for quad in quads:
        patch.add(mesh, [end[i] for i in quad], [flat[i] for i in quad], outward=LOOKS, attrs=[(1.0 if far else 1.6, *end[i]) for i in quad])


def add_pillar(mesh, density, island):
    """Closes the base between the end of the canal and the line on which the whorl ends round the pillar."""
    end, patch, turned = shell_point(0, *PROFILE[-1]), Patch(island), 0.0
    line = [shell_point(i / 10, *PROFILE[-1]) for i in range(11)]
    for some in ((1, 2), (2, 3, 4), (4, 5, 6), (6, 7, 8), (8, 9, 10)):
        ways, flat = [line[i] - end for i in some], []
        for i, way in enumerate(ways):
            if i:
                turned += np.arccos(np.clip(np.dot(unit(ways[i - 1]), unit(way)), -1, 1))
            flat.append(np.linalg.norm(way) * density * np.array([np.sin(turned), np.cos(turned)]))
        points = [end, *(line[i] for i in some)]
        axis = np.mean(points, axis=0) - OPENING + SHELL * (MOUTH[0] * LIP - MOUTH[1] * TIP)
        patch.add(mesh, points, [(0, 0), *flat], outward=axis - TIP * np.dot(axis, TIP), attrs=[(0.02, 0.60, *end), *((0.05, 0.60, *line[i]) for i in some)])


def add_shell(mesh):
    add_whorls(mesh, 0, 1, 10, PROFILE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 1, 2, 10, SPIRE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 2, 3, 10, SPIRE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 3, 4, 6, SPIRE, SHELL_DENSITY, "shell", bumps=False)
    add_pillar(mesh, SHELL_DENSITY, "shell")
    add_tip(mesh, 4, 5, SHELL_DENSITY, "shell")
    add_opening(mesh, 70, "opening")


def add_far_shell(mesh):
    add_whorls(mesh, 0, 1, 6, [PROFILE[i] for i in (0, 2, 3, 5)], FAR_DENSITY, "shell_far", bumps=False)
    add_whorls(mesh, 1, 2, 6, SPIRE, FAR_DENSITY, "shell_far", bumps=False)
    add_whorls(mesh, 2, 3, 5, SPIRE[::2], FAR_DENSITY, "shell_far", bumps=False)
    add_tip(mesh, 3, 4, FAR_DENSITY, "shell_far")
    add_opening(mesh, FAR_DENSITY, "opening_far", far=True)


# ---------------------------------------------------------------------------------------------
# The crab. Points are given from `FRONT`, for the right side.

def crab(x, y, z, side=1):
    return FRONT + (x * side, y, z)


#          z     half width   top     side    bottom, half width of the top and of the bottom, how far it leans to the left
SHIELD = [(0.000, 0.080, 0.018, -0.018, -0.060, 0.050, 0.050, 0.0), (0.075, 0.106, 0.046, -0.010, -0.105, 0.064, 0.060, 0.0)]
DEEP = shell_point(0.20, 0.150, 0.660) - FRONT      # where the body turns into the dark
SHIELD.append((DEEP[2], 0.070, DEEP[1] + 0.055, DEEP[1], DEEP[1] - 0.055, 0.045, 0.045, DEEP[0]))


def add_shield(mesh, patches, far=False):
    """The front of the carapace; the rest of it, and the soft tail, follow the turn of the shell and are inside it."""
    rings = [[(lean - t, top, z), (lean + t, top, z), (lean + w, mid, z), (lean + b, low, z), (lean - b, low, z), (lean - w, mid, z)]
             for z, w, top, mid, low, t, b, lean in SHIELD]
    if far:
        rings = rings[::2]
    if not far:
        patches.update((name, Patch(name)) for name in ("shield", "belly", "face"))
    upper, lower, face = (patches[name] for name in ("shield", "belly", "face"))
    for a, b in zip(rings, rings[1:]):
        middle = np.mean(a + b, axis=0)
        for k in range(6):
            m = (k + 1) % 6
            points = [a[k], a[m], b[m], b[k]]
            above = k in (0, 1, 5)
            # seen from above or below; what slopes is spread out
            flat = [((p[0] + np.sign(p[0] - middle[0]) * min(0.05, 0.6 * abs(p[1] - (0.03 if above else -0.08)))) * CRAB_DENSITY, p[2] * CRAB_DENSITY) for p in points]
            (upper if above else lower).add(mesh, [crab(*p) for p in points], flat, outward=np.mean(points, axis=0) - middle, attrs=[(*p, 0) for p in points], mirrored=far)
    # above between the eyes, below the mouth
    front = rings[0]
    for quad in ((0, 1, 2, 5), (5, 2, 3, 4)):
        points = [front[i] for i in quad]
        face.add(mesh, [crab(*p) for p in points], [(p[0] * CRAB_DENSITY, -p[1] * CRAB_DENSITY) for p in points], outward=(0, 0, -1), attrs=[(*p, 0) for p in points], mirrored=far)


EYE_ROOT, EYE_TIP = np.array([0.046, 0.004, 0.004]), np.array([0.074, 0.110, -0.040])


def add_eye(mesh, side, patches, far=False):
    """A stalk that widens upwards to a dark eye, which looks ahead and to the side."""
    foot, tip = EYE_ROOT, EYE_TIP
    along = unit(tip - foot)
    back = unit(np.array([0, 0, 1.0]) - along * along[2])
    out = np.cross(back, along)
    out = out if out[0] > 0 else -out

    def ring(share, radius):
        return [foot + share * (tip - foot) + radius * (np.cos(t) * out - np.sin(t) * back) for t in np.radians([0, 90, 180, 270])]
    rings = [ring(0, 0.016), ring(0.52, 0.019), ring(0.94, 0.026)] if not far else [ring(0, 0.020), ring(0.95, 0.028)]
    first = not patches
    if first:
        patches["eye"] = Patch("eye")
    patch, middle = patches["eye"], (foot + tip) / 2
    flip = (side, 1, 1)
    size = np.linalg.norm(tip - foot) * CRAB_DENSITY
    shares = (0, 0.52, 0.94) if not far else (0, 0.95)
    for k in range(4):
        m = (k + 1) % 4
        for i in range(len(rings) - 1):
            points = [rings[i][k], rings[i][m], rings[i + 1][m], rings[i + 1][k]]
            places = [(k, shares[i]), (k + 1, shares[i]), (k + 1, shares[i + 1]), (k, shares[i + 1])]
            patch.add(mesh, [crab(*(p * flip)) for p in points], [(a * 5, (1.15 - s) * size) for a, s in places], outward=(np.mean(points, axis=0) - middle) * flip,
                      attrs=places, mirrored=not first)
    points = rings[-1]
    patch.add(mesh, [crab(*(p * flip)) for p in points], [(1 + 3 * a, (0.15 - 0.12 * b) * size) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], outward=along * flip,
              mirrored=not first or far, attrs=[(3.5, 1.0)] * 4)


ANTENNA = [np.array(p) for p in ((0.082, -0.012, -0.004), (0.120, 0.006, -0.075), (0.230, 0.060, -0.270), (0.400, 0.030, -0.440))]


def add_sheet(patch, mesh, points, half, across, side, first, start=0.0):
    """A thin strip along a line; `across` says which way it is wide."""
    s = start
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        long = np.linalg.norm(b - a)
        corners = [a + half[i] * across, a - half[i] * across, b - half[i + 1] * across, b + half[i + 1] * across]
        flat = [(s * CRAB_DENSITY, 0), (s * CRAB_DENSITY, 2), ((s + long) * CRAB_DENSITY, 2), ((s + long) * CRAB_DENSITY, 0)]
        patch.add(mesh, [crab(*(p * (side, 1, 1))) for p in corners], flat, outward=(0, 1, -0.4), attrs=[(s, 0), (s, 1), (s + long, 1), (s + long, 0)], mirrored=not first)
        s += long


def add_antenna(base, whip, side, patches):
    first = "antenna" not in patches
    patch = patches.setdefault("antenna", None) or Patch("antenna")
    patches["antenna"] = patch
    along = unit(ANTENNA[3] - ANTENNA[0])
    flat = unit(np.cross(along, (0, 1, 0)))
    for k, across in enumerate((flat, np.cross(flat, along))):
        add_sheet(patch, base, ANTENNA[:2], (0.013, 0.010), across, side, first and k == 0)
        add_sheet(patch, whip, ANTENNA[1:], (0.0075, 0.0065, 0.0050), across, side, first and k == 0, start=np.linalg.norm(ANTENNA[1] - ANTENNA[0]))


def add_mouth_limbs(mesh, side, patches):
    """The outer jaws hang below the face like two small legs; between the eyes stand the feelers with which it smells."""
    first = "jaw" not in patches
    if first:
        patches["jaw"], patches["feeler"] = Patch("jaw"), Patch("feeler")
    line = [np.array(p) for p in ((0.036, -0.045, -0.002), (0.056, -0.110, -0.058), (0.030, -0.172, -0.070))]
    half = (0.014, 0.013, 0.006)
    s = 0
    for i in range(2):
        a, b = line[i], line[i + 1]
        long = np.linalg.norm(b - a)
        for k, way in enumerate((1, -1)):       # two sheets that meet in a ridge in front
            corners = [a + (0, 0, -half[i] * 0.8), a + (way * half[i], 0, half[i] * 0.6), b + (way * half[i + 1], 0, half[i + 1] * 0.6), b + (0, 0, -half[i + 1] * 0.8)]
            flat = [(0, s), (3, s), (3, s + long * CRAB_DENSITY), (0, s + long * CRAB_DENSITY)]
            patches["jaw"].add(mesh, [crab(*(p * (side, 1, 1))) for p in corners], flat, outward=(way * side, 0, -1), mirrored=not first or k > 0,
                               attrs=[(q / CRAB_DENSITY, e) for e, q in flat])
        s += long * CRAB_DENSITY
    a, b, c = (np.array(p) for p in ((0.014, 0.000, -0.004), (0.022, 0.060, -0.062), (0.028, 0.112, -0.052)))
    across = np.array([0.5, 0, -0.85])
    add_sheet(patches["feeler"], mesh, [a, b, c], (0.006, 0.007, 0.012), across, side, first)


def section(point, along, up, high, wide):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * up, point + wide * side, point - high * up, point - wide * side])


def add_tube(mesh, patch, rings, spots, breadth, first, far=False):
    """Skin over rings of four corners. `spots` says how far along the limb each ring lies; across, the picture runs
    from the upper edge to the lower one, the same on both sides. From afar two sheets have to do."""
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in ((0, 1) if far else range(4)):
            m, across = (k + 1) % 4, [(0, 0.5), (0.5, 1), (1, 0.5), (0.5, 0)][k]
            if far:
                k, m, across = (0, 1, (0, 1)) if k == 0 else (0, 3, (0, 1))
            ends = [(i, k, across[0]), (i + 1, k, across[0]), (i + 1, m, across[1]), (i, m, across[1])]
            patch.add(mesh, [rings[r][c] for r, c, _ in ends], [(spots[r] * CRAB_DENSITY, q * breadth) for r, _, q in ends], inside=middle,
                      attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or k > 1 or far))


def bend(hip, foot, thigh, shin, pole):
    """Where the knee is when the limb reaches from hip to foot and bends towards `pole`."""
    way = foot - hip
    far = min(np.linalg.norm(way), 0.995 * (thigh + shin))
    e = unit(way)
    p = unit(pole - e * np.dot(pole, e))
    cos = np.clip((thigh ** 2 + far ** 2 - shin ** 2) / (2 * thigh * far), -1, 1)
    return hip + thigh * (cos * e + np.sqrt(1 - cos ** 2) * p), p


#        hip from the front      where the right and the left foot stand, the left ones ahead of the end of the shell   size
LEGS = {1: ((0.090, -0.070, 0.060), ((0.400, -0.360), (-0.390, -0.405)), 0.98), 2: ((0.096, -0.070, 0.115), ((0.590, -0.060), (-0.570, -0.190)), 1.04)}
THIGH, SHIN = 0.290, 0.460
#         along the shin, bow, half height, half width
SHIN_RINGS = [(-0.02, -0.002, 0.024, 0.0195), (0.22, 0.014, 0.031, 0.023), (0.58, 0.036, 0.027, 0.019), (0.80, 0.030, 0.018, 0.013)]
SHIN_SPOTS, LEG_BREADTH = [0.0] + [0.04 + SHIN * s for s in (0.22, 0.58, 0.80, 1.0)], 9


class Leg:
    def __init__(self, number, side):
        hip, foot, self.size = LEGS[number]
        self.number, self.side = number, side
        foot = foot[side < 0]
        self.hip, self.foot = crab(*hip, side), np.array([FRONT[0] + foot[0], 0.004, FRONT[2] + foot[1]])
        self.thigh, self.shin = THIGH * self.size, SHIN * self.size
        self.pole = np.array([0.25 * side, 1, 0.10])
        self.knee, up = bend(self.hip, self.foot, self.thigh, self.shin, self.pole)
        self.frames = frame(self.knee - self.hip, self.pole), frame(self.foot - self.knee, self.pole)
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def rings(self):
        a, b, up, s = unit(self.knee - self.hip), unit(self.foot - self.knee), self.pole, self.size
        out = self.frames[1][:, 1]
        upper = [section(self.hip - 0.01 * a, a, up, 0.026 * s, 0.020 * s), section(self.knee + 0.006 * a, a, up, 0.029 * s, 0.021 * s)]
        lower = [section(self.knee + self.shin * share * b + s * bow * out, unit(a + b) if i == 0 else unit(b + (0.10, 0.0, -0.25)[i - 1] * out), out, s * h, s * w)
                 for i, (share, bow, h, w) in enumerate(SHIN_RINGS)]
        return upper, lower + [np.repeat([self.foot], 4, axis=0)]


def add_leg(model, leg, patches):
    first = leg.side > 0
    if first:
        patches[leg.number] = Patch(f"upper_{leg.number}"), Patch(f"lower_{leg.number}")
    above, below = patches[leg.number]
    upper, lower = leg.rings()
    thigh, shin = model.bone(leg.name, "crab", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, above, upper, (0, THIGH), LEG_BREADTH, first)
    add_tube(shin, below, lower, SHIN_SPOTS, LEG_BREADTH, first)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring):     # as wide as the leg looks: both sheets hang from the upper edge
        low, middle = ring[2], ring.mean(axis=0)
        return np.array([ring[0], low + 1.2 * (ring[1] - middle), low, low + 1.2 * (ring[3] - middle)])
    add_tube(thigh, above, [roof(r) for r in upper], (0, THIGH), LEG_BREADTH, False, far=True)
    add_tube(shin, below, [roof(lower[0]), roof(lower[2]), lower[4]], [SHIN_SPOTS[i] for i in (0, 2, 4)], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger, on the inner side, the third.
#             shoulder                 elbow                     wrist                     heading of the hand    its back        length  breadth
CLAWS = {1: ((0.070, -0.075, 0.060), (0.165, -0.020, -0.070), (0.150, -0.068, -0.195), (-0.20, -0.46, -0.86), (0.18, 0.86, -0.48), 0.400, 1.0),
         -1: ((0.070, -0.075, 0.060), (0.145, -0.035, -0.050), (0.152, -0.100, -0.150), (-0.24, -0.48, -0.84), (0.30, 0.82, -0.48), 0.285, 0.86)}
# In shares of the length of the hand: along, inner edge, outer edge, half thickness
PALM = [(-0.02, 0.135, -0.125, 0.100), (0.20, 0.245, -0.235, 0.165), (0.50, 0.255, -0.268, 0.155)]
# The fingers have a ridge, which goes on from the edge of the palm's flat back: along, cutting edge, outer edge, ridge, its height, height of the cutting edge
FIXED = [(0.49, 0.016, -0.268, -0.137, 0.155, 0.105), (0.80, -0.012, -0.205, -0.110, 0.095, 0.030)]
FIXED_TIP = (1.0, -0.040)
MOVING = [(0.47, 0.014, 0.256, 0.124, 0.155, 0.105), (0.79, 0.004, 0.212, 0.112, 0.090, 0.030)]
MOVING_TIP = (0.985, 0.012)
FINGER_PIVOT = (0.49, 0.15)


class Claw:
    def __init__(self, side):
        self.side, self.flip = side, np.array([side, 1, 1])
        shoulder, elbow, wrist, along, back, self.size, self.breadth = CLAWS[side]
        self.shoulder, self.elbow, self.wrist = (np.array(p) for p in (shoulder, elbow, wrist))
        self.along, self.back = unit(along), frame(along, np.array(back))[:, 1]
        self.inner = np.cross(self.along, self.back)
        self.inner = self.inner if self.inner[0] < 0 else -self.inner
        self.name = f"claw_{'right' if side > 0 else 'left'}"

    def space(self, point):
        return crab(*(np.asarray(point) * self.flip))

    def at(self, a, b, c):
        """A point of the hand: along it, towards the inner edge, and up from its back."""
        return self.space(self.wrist + self.size * (a * self.along + self.breadth * b * self.inner + c * self.back))

    def hand_frame(self):
        return frame(self.along * self.flip, self.back * self.flip)


def add_claw(model, claw):
    name = "right" if claw.side > 0 else "left"
    arm, hand = model.bone(claw.name, "crab", claw.space(claw.shoulder)), model.bone(f"{claw.name}_hand", claw.name, claw.space(claw.wrist))
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*FINGER_PIVOT, 0))
    s = claw.size / 0.4 if claw.side > 0 else 0.86
    a, b, up = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow), np.array([0.2, 1.0, 0])
    rings = [section(claw.shoulder, a, up, 0.036 * s, 0.030 * s), section(claw.elbow - 0.02 * a, unit(a + 0.5 * b), up, 0.050 * s, 0.038 * s),
             section(claw.wrist - 0.030 * b, b, up, 0.062 * s, 0.058 * s), section(claw.wrist + 0.012 * claw.along, unit(b + claw.along), up, 0.034 * s, 0.036 * s)]
    spots = np.concatenate([[0], np.cumsum([np.linalg.norm(q.mean(axis=0) - p.mean(axis=0)) for p, q in zip(rings, rings[1:])])])
    rings = [np.array([claw.space(p) for p in ring]) for ring in rings]
    skin_ = Patch(f"arm_{name}")
    add_tube(arm, skin_, rings, spots, 15 * s, True)
    sides = {True: Patch(f"back_{name}"), False: Patch(f"palm_{name}")}

    def hexagon(at, top, low, thick):
        mid, half = (top + low) / 2, (top - low) / 2
        return [(at, top, 0), (at, mid + 0.50 * half, thick), (at, mid - 0.50 * half, thick), (at, low, 0), (at, mid - 0.45 * half, -0.75 * thick), (at, mid + 0.45 * half, -0.75 * thick)]

    def diamond(at, cut, edge, ridge, thick, high=0.0):
        return [(at, cut, high), (at, ridge, thick), (at, edge, 0), (at, ridge, -0.75 * thick)]

    def place(mesh, points, moving=0.0, mirrored=False, **more):
        patch = sides[np.mean(points, axis=0)[2] > 0]
        scale = claw.size * CRAB_DENSITY
        patch.add(mesh, [claw.at(*p) for p in points], [(p[0] * scale, -(p[1] * claw.breadth + 0.02 * moving) * scale) for p in points], mirrored=mirrored,
                  attrs=[(*p, moving) for p in points], **more)

    def skin(mesh, rings_, moving=0.0, mirrored=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                place(mesh, [r0[i], r1[i], r1[j], r0[j]], moving, mirrored, inside=middle)
    palm = [hexagon(*p) for p in PALM]
    skin(hand, palm)
    skin(hand, [diamond(*p) for p in FIXED] + [[(*FIXED_TIP, 0)] * 4])
    skin(finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], 1.0)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):   # the end of the palm, seen when the finger opens
        place(hand, [palm[-1][i] for i in half], mirrored=True, outward=claw.along * claw.flip)

    # from afar
    model.far[claw.name], model.far[f"{claw.name}_hand"], model.far[f"{claw.name}_finger"] = Mesh(), Mesh(), Mesh()
    add_tube(model.far[claw.name], skin_, [rings[0], rings[2] + rings[3].mean(axis=0) - rings[2].mean(axis=0)], (0, spots[3]), 15 * s, False, far=True)
    skin(model.far[f"{claw.name}_hand"], [diamond(*p) for p in ((0.0, 0.13, -0.13, 0, 0.10), (0.36, 0.25, -0.26, 0, 0.18), (0.80, 0.19, -0.19, 0, 0.09))[:3 if claw.side > 0 else 2]] + [[(0.99, -0.02, 0)] * 4], mirrored=True)


SIDES = (("right", 1), ("left", -1))
CRAB_PIVOT, SHELL_PIVOT = crab(0, -0.03, 0.12), shell_point(0.5, 0, 0.60 / SHRINK ** 0.5)


def build():
    Patch.every.clear()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0.25, 0))
    add_shell(model.bone("shell", "body", SHELL_PIVOT))
    add_far_shell(model.far.setdefault("shell", Mesh()))
    patches = {}
    add_shield(model.bone("crab", "body", CRAB_PIVOT), patches)
    add_shield(model.far.setdefault("crab", Mesh()), patches, far=True)
    for name, side in SIDES:
        add_mouth_limbs(model.mesh("crab"), side, patches)
    eyes = {}
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "crab", crab(*EYE_ROOT, side)), side, eyes)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, eyes, far=True)
        base = model.bone(f"antenna_{name}", "crab", crab(*ANTENNA[0], side))
        add_antenna(base, model.bone(f"antenna_{name}_tip", f"antenna_{name}", crab(*ANTENNA[1], side)), side, patches)
        model.far[f"antenna_{name}"] = Mesh()
    for _, side in SIDES:
        add_claw(model, Claw(side))
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side), patches)
    used = pack([p for p in Patch.every if any(not f.mirrored for f in p.faces)])
    return model, used


# ---------------------------------------------------------------------------------------------
# Painting.

WHELK = [(112, 95, 68), (150, 129, 92), (184, 162, 118), (209, 190, 146), (226, 212, 174)]


def paint_shell(attrs, fine=True):
    """Yellowish to grey-brown, with wavy folds across the whorls and cords along them; algae above, some pink crust."""
    turn, arc = attrs[..., 0], attrs[..., 1]
    x, y, z = attrs[..., 2], attrs[..., 3], attrs[..., 4]
    size = SHRINK ** turn
    down = arc * size * SHELL                       # units from the suture
    angle = turn * 2 * np.pi
    u, v = np.cos(angle), np.sin(angle)             # so that patterns do not jump from one whorl to the next
    cloud = 0.6 * noise(3.1 * x + 3.7 * z + 20, 4.3 * y - 3.0 * x + 9, 3) + 0.4 * noise(9 * x + 5 * z + 40, 11 * y + 6 * z + 40, 4)
    tone = 0.52 + 0.55 * (cloud - 0.5)
    # folds, strongest on the shoulder; they lean and bend, and fade out towards the base and the opening
    bend_ = 0.30 * np.sin(arc * 9.0) + 0.10 * noise(turn * 12, arc * 8, 5)
    fold = np.cos(2 * np.pi * (turn * 15 + bend_))
    strong = step(0.0, 0.05, arc) * step(0.46, 0.20, arc) * step(0.02, 0.22, turn)
    tone = tone + 0.21 * fold * strong
    # growth lines, cords
    tone = tone - 0.10 * step(0.62, 0.80, noise(turn * 46 + 2 * bend_, arc * 2.2, 6))
    if fine:
        cords = down * SHELL_DENSITY / 3.0
        tone = tone + 0.050 * np.where(np.floor(cords * 3) % 3 > 0, 1, -1.4) * (0.55 + 0.45 * noise(turn * 30, cords, 7)) * step(0.62, 0.30, arc)
    # dark in the seam between the whorls, and under the belly of the shell
    tone = tone - 0.34 * step(0.045, 0.0, arc) * (turn < 4.2) - 0.16 * step(0.20, 0.02, y)
    tone = tone + 0.10 * step(2.2, 4.5, turn)       # worn towards the tip
    colour = ramp(tone, [0.10, 0.32, 0.52, 0.72, 0.95], WHELK)
    colour = mix(colour, colour * (1.02, 0.94, 0.84), 0.7 * step(0.45, 0.75, noise(4 * x + 7, 4 * z + 3 * y, 8)))
    # bands as many whelks have, broken
    for at in (0.150, 0.345):
        colour = mix(colour, (138, 98, 62), 0.42 * step(0.040, 0.018, np.abs(arc - at)) * step(0.35, 0.60, noise(turn * 9 + 3, at * 40, 9)))
    grain = noise(x * 34 + 50, z * 34 + 21 * y + 50, 10)
    green = step(0.56, 0.78, 0.55 * noise(5.5 * x + 30, 5.5 * z + 31, 11) + 0.25 * grain + 0.38 * step(0.30, 0.75, y))
    colour = mix(colour, mix(np.full((*x.shape, 3), (120, 116, 68.0)), (92, 94, 56), grain), 0.60 * green)
    pink = step(0.76, 0.81, 0.72 * noise(9 * x + 5 * y + 60, 9 * z + 61, 12) + 0.28 * grain)
    colour = mix(colour, (190, 144, 138), 0.60 * pink)
    # the edge of the opening is fresh and pale
    colour = mix(colour, (232, 214, 186), 0.75 * step(0.030, 0.012, turn))
    texel = cell_random(np.floor((x + 2 * y) * 90), np.floor((z - y) * 90), 13)
    return colour * (1 + 0.045 * (texel - 0.5))[..., None]


def paint_opening(attrs):
    """0 at the edge, 1 where the porcelain ends, more inside."""
    depth, x, y, z = (attrs[..., i] for i in range(4))
    wobble = 0.12 * (noise(x * 14 + 9, z * 14 + 7 * y, 21) - 0.5)
    colour = ramp(depth + wobble, [0.0, 0.16, 0.45, 0.80, 1.0, 1.5], [(236, 206, 180), (238, 226, 206), (206, 188, 166), (120, 102, 86), (62, 50, 43), (38, 30, 27)])
    return colour


RUST, ORANGE, BROWN, CREAM, BLUISH, BEAD = (152, 74, 44), (186, 116, 70), (128, 88, 58), (216, 200, 170), (188, 192, 180), (228, 200, 156)


def paint_shield(attrs):
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    cloud = noise(x * 45 + 3, z * 45, 31)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(140, 86, 56), (178, 128, 88), (206, 176, 138)])
    colour = mix(colour, (120, 62, 40), 0.6 * step(0.012, 0.004, np.abs(z - 0.085 + 0.25 * x)))
    colour = mix(colour, (220, 196, 158), 0.7 * step(0.014, 0.006, z) * (x < 0.07))
    return mix(colour, (70, 48, 38), 0.75 * step(0.10, 0.20, z))


def paint_belly(attrs):
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = ramp(noise(x * 40 + 3, z * 40, 35), [0.2, 0.8], [(176, 128, 98), (208, 178, 146)])
    return mix(colour, (70, 48, 38), 0.75 * step(0.10, 0.20, z))


def paint_face(attrs):
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = ramp(y, [-0.06, -0.03, 0.0, 0.018], [(96, 58, 44), (150, 108, 82), (184, 160, 134), (206, 178, 142)])
    colour = mix(colour, (206, 198, 180), 0.7 * step(0.016, 0.008, np.abs(x - 0.024)) * (y < -0.012) * (y > -0.05))
    colour = mix(colour, (64, 36, 30), 0.75 * step(0.010, 0.004, x) * (y < -0.02))
    return colour


def paint_eye(attrs):
    """Pale yellow stalk; the eye itself is green-black and reaches down in front."""
    around, share = attrs[..., 0], attrs[..., 1]
    colour = ramp(share, [0, 0.35, 1.0], [(186, 142, 92), (214, 196, 128), (200, 190, 134)])
    colour = mix(colour, (164, 138, 84), 0.5 * (np.abs(around - 1.0) < 0.22) * (share < 0.6))
    # an upright oval that looks ahead, on the edge between two faces so that it shows from either side
    dark = np.hypot((around - 0.90) / 0.68, (share - 0.75) / 0.21) < 1
    colour = mix(colour, (28, 40, 32), 0.95 * dark)
    return mix(colour, (112, 134, 108), 0.8 * (np.abs(around - 0.75) < 0.12) * (np.abs(share - 0.84) < 0.055))


def paint_antenna(attrs):
    s = attrs[..., 0]
    colour = ramp(s, [0.0, 0.08, 0.20, 0.55], [(196, 150, 104), (186, 116, 62), (178, 112, 58), (206, 158, 100)])
    return mix(colour, (142, 82, 46), 0.45 * (np.floor(s * CRAB_DENSITY / 3) % 2 == 0) * (s > 0.08))


def paint_jaw(attrs):
    s = attrs[..., 0]
    colour = ramp(s, [0, 0.05, 0.09, 0.16], [(190, 176, 150), (212, 200, 170), (176, 150, 98), (206, 190, 146)])
    return mix(colour, (142, 76, 48), 0.6 * step(0.012, 0.004, np.abs(s - 0.082)))


def paint_feeler(attrs):
    return ramp(attrs[..., 0], [0, 0.07, 0.085, 0.13], [(150, 142, 128), (190, 172, 142), (226, 142, 62), (232, 166, 86)])


def paint_limb(s, q, seed, rust, pale, spine=1.0):
    """`rust` and `pale` are stretches (from, to, strength) along the limb. q: 0 at the upper edge, 1 at the lower."""
    cloud = noise(s * 34 + 5, q * 3, seed)
    colour = mix(np.full((*s.shape, 3), ORANGE, float), BROWN, 0.75 * step(0.25, 0.8, cloud))
    colour = mix(colour, CREAM, 0.42 * step(0.18, 0.02, np.abs(q - 0.52)))          # a light stripe along the side
    for start, end, strength in rust:
        colour = mix(colour, RUST, strength * step(start - 0.008, start + 0.008, s) * step(end + 0.008, end - 0.008, s))
    for start, end, strength in pale:
        here = strength * step(start - 0.006, start + 0.006, s) * step(end + 0.006, end - 0.006, s)
        colour = mix(colour, mix(np.full((*s.shape, 3), CREAM, float), BLUISH, step(0.3, 0.7, noise(s * 30, q * 4, seed + 1))), here)
    # thorns along the edges, pale with a dark foot
    edge = np.floor(s * CRAB_DENSITY) % 4
    colour = mix(colour, BEAD, 0.50 * spine * (edge == 1) * (q < 0.17))
    colour = mix(colour, (110, 58, 38), 0.25 * spine * (edge == 3) * (q < 0.17))
    colour = mix(colour, colour * 0.80, 0.8 * step(0.70, 1.0, q))
    return colour


def paint_upper(attrs, seed):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = paint_limb(s, q, seed, ((0.200, 0.262, 0.85),), ((0.0, 0.195, 0.80), (0.268, 0.30, 0.9)), 0.4)
    spots = (cell_random(np.floor(s * CRAB_DENSITY / 2), np.floor(q * LEG_BREADTH / 2), seed + 7) > 0.70) & (s > 0.03) & (s < 0.20)
    return mix(colour, (150, 84, 54), 0.50 * spots)


def paint_lower(attrs, seed):
    s, q = attrs[..., 0], attrs[..., 1]
    a, b, c = SHIN_SPOTS[1], SHIN_SPOTS[2], SHIN_SPOTS[4]
    colour = paint_limb(s, q, seed, ((0.035, 0.085, 0.75), (a + 0.035, a + 0.075, 0.55), (b + 0.045, b + 0.10, 0.70)),
                        ((0.0, 0.028, 0.9), (a - 0.012, a + 0.022, 0.9), (b - 0.022, b + 0.030, 0.9)))
    colour = mix(colour, (216, 160, 96), 0.7 * step(c - 0.085, c - 0.045, s))
    return mix(colour, (72, 42, 28), 0.9 * step(c - 0.034, c - 0.018, s))


def paint_arm(attrs, seed, ends):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = paint_limb(s, q, seed, ((ends[0] - 0.05, ends[0] - 0.012, 0.85), (ends[1] - 0.035, ends[1], 0.55)), ((0.0, ends[0] - 0.055, 0.8), (ends[0] - 0.008, ends[0] + 0.016, 0.85), (ends[1] + 0.004, 1, 0.55)), 0.7)
    beads = cell_random(np.floor(s * CRAB_DENSITY / 2), np.floor(q * 15 / 2), seed + 3) > 0.72
    odd = (np.floor(s * CRAB_DENSITY) % 2 == 0) & (np.floor(q * 15) % 2 == 0)
    return mix(colour, BEAD, 0.65 * beads * odd * (s > ends[0]) * (q < 0.6))


def paint_hand(attrs, outer, right):
    """The back is orange to brown and covered in pale granules, in rows along the edges and the middle; the tips are cream."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    scale = (0.400 if right else 0.285) * CRAB_DENSITY
    seed = 81 if right else 91
    cloud = 0.7 * noise(a * 7 + 2, b * 8 + 9, seed) + 0.3 * noise(a * 17, b * 17 + 5, seed + 1)
    if not outer:
        colour = ramp(cloud, [0.25, 0.75], [(206, 148, 104), (232, 200, 162)])
        colour = mix(colour, RUST, 0.5 * step(0.12, 0.02, a))
    else:
        colour = ramp(cloud, [0.22, 0.45, 0.62, 0.82], [(120, 62, 38), (154, 82, 48), (178, 102, 60), (188, 128, 84)])
        colour = mix(colour, (122, 58, 36), 0.55 * step(0.06, 0.02, np.abs(b + 0.05 - 0.15 * a)) * (a < 0.52) * step(0.08, 0.2, a))
        rim = np.interp(a, (0, 0.2, 0.5, 0.76, 1.0), (0.13, 0.24, 0.26, 0.20, 0.0)) - np.abs(b)
        colour = mix(colour, (216, 146, 90), 0.55 * step(0.055, 0.02, rim))
    colour = mix(colour, CREAM, 0.85 * step(0.80, 0.94, a))
    colour = mix(colour, CREAM, 0.7 * step(0.05, 0.0, a))
    # the cut between the fingers, with blunt teeth
    cut = np.interp(a, (0.48, 0.76, 1.0), (0.028, 0.002, -0.030))
    near = np.abs(b - cut)
    colour = mix(colour, (72, 34, 24), 0.85 * step(0.040, 0.018, near) * step(0.45, 0.52, a) * step(0.97, 0.90, a))
    if outer:   # granules on every second texel of every second row, more of them where the shell is raised
        i, j = np.floor(a * scale), np.floor(b * scale + 200)
        on = (j % 3 == 1) & ((i + 2 * (j % 2)) % 4 == 1) & (cell_random(i, j, seed + 5) > 0.22)
        colour = mix(colour, BEAD, (0.35 + 0.35 * cell_random(i, j, seed + 6)) * on * (near > 0.03) * (a > 0.07) * (a < 0.86))
        shade = (j % 3 == 2) & ((i + 2 * ((j - 1) % 2)) % 4 == 1)
        colour = mix(colour, (104, 48, 30), 0.30 * shade * (a > 0.07) * (a < 0.86))
    return colour


def painters():
    result = {"shell": paint_shell, "shell_far": lambda m: paint_shell(m, False), "opening": paint_opening, "opening_far": paint_opening, "shield": paint_shield, "belly": paint_belly, "face": paint_face,
              "eye": paint_eye, "antenna": paint_antenna, "jaw": paint_jaw, "feeler": paint_feeler}
    for number in LEGS:
        result[f"upper_{number}"] = lambda m, n=number: paint_upper(m, 100 + 20 * n)
        result[f"lower_{number}"] = lambda m, n=number: paint_lower(m, 110 + 20 * n)
    for name, side in SIDES:
        ends = (0.135, 0.245) if side > 0 else (0.115, 0.200)
        result[f"arm_{name}"] = lambda m, s=side, e=ends: paint_arm(m, 160 + s, e)
        result[f"back_{name}"] = lambda m, s=side: paint_hand(m, True, s > 0)
        result[f"palm_{name}"] = lambda m, s=side: paint_hand(m, False, s > 0)
    return result


def every_face(model):
    return [face for mesh in [b.mesh for b in model.bones.values()] + list(model.far.values()) for face in mesh.faces]


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in painters().items():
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
        self.legs, self.claws = [Leg(n, side) for _, side in SIDES for n in LEGS], {side: Claw(side) for _, side in SIDES}


class Pose:
    def __init__(self, rig):
        self.rig = rig
        self.local, self.space = {}, {}     # turn, shift and size relative to the parent; turn times size and place in the model

    def there(self, bone):
        """The way from the resting place to the present one: a point p is now at matrix @ p + offset."""
        if bone not in self.space:
            turn, shift, size = self.local.get(bone, (np.eye(3), np.zeros(3), 1.0))
            pivot = self.rig.pivots[bone]
            matrix, offset = turn * size, pivot + shift - turn @ pivot * size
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
        self.local[bone] = turn, np.asarray(shift, float), size

    def put(self, bone, turn, pivot=None, size=None):
        """In the space of the model: how it is turned, where its pivot is, how large it is."""
        above, place = self.there(self.rig.parents[bone])
        scale = np.linalg.norm(above[:, 0])
        shift = np.zeros(3) if pivot is None else np.linalg.solve(above, np.asarray(pivot) - place) - self.rig.pivots[bone]
        self.local[bone] = (above / scale).T @ turn, shift, 1.0 if size is None else size / scale

    def rest_shell(self, turn, at=(0, 0, 0), above=0.0):
        """Turns the shell and lets it down until it touches the ground."""
        pivot = self.rig.pivots["shell"]
        low = ((self.rig.shell - pivot) @ turn.T)[:, 1].min()
        self.put("shell", turn, np.array([pivot[0] + at[0], above - low, pivot[2] + at[2]]))

    def step(self, leg, foot):
        hip = self.at("crab", leg.hip)
        pole = self.there("crab")[0] @ leg.pole
        knee, _ = bend(hip, foot, leg.thigh, leg.shin, pole)
        self.stretch(leg, knee - hip, foot - knee, pole)

    def stretch(self, leg, thigh, shin, pole):
        self.put(leg.name, frame(thigh, pole) @ leg.frames[0].T)
        self.put(f"{leg.name}_lower", frame(shin, pole) @ leg.frames[1].T)

    def nudge(self, side, arm_turn=0, hand_turn=0, gape=0, arm_lift=0, hand_lift=0):
        """Arm and hand turned outwards and raised, the finger opened."""
        claw = self.rig.claws[side]
        across = np.cross(claw.along * claw.flip, (0, 1, 0))
        self.move(claw.name, about((0, -side, 0), arm_turn) @ about(across, arm_lift))
        self.move(f"{claw.name}_hand", about((0, -side, 0), hand_turn) @ about(across, hand_lift))
        self.open(side, gape)

    def open(self, side, gape):
        claw = self.rig.claws[side]
        self.move(f"{claw.name}_finger", about(np.cross(claw.along * claw.flip, claw.inner * claw.flip), gape))


def make_clip(rig, length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    poses = {}

    def at(phase, bone):
        if phase not in poses:
            poses[phase] = pose_at(phase)
        return poses[phase].local.get(bone, (np.eye(3), np.zeros(3), 1.0))
    phases = [i / steps for i in range(steps)]
    for bone in rig.pivots:
        if bone == "root" or not any(bone in (at(p, bone), poses[p])[1].local for p in phases):
            continue
        before = [np.zeros(3)]

        def steady(phase, bone=bone, before=before):
            """Keeps an angle from jumping between -180 and 180 from one keyframe to the next."""
            value = angles(at(phase, bone)[0])
            value = value - 360 * np.round((value - before[0]) / 360)
            before[:] = [value]
            return value
        clip.rotate(bone, steady)
        if any(np.abs(at(p, bone)[1]).max() > 5e-4 for p in phases):
            clip.track(bone, "position", lambda phase, bone=bone: at(phase, bone)[1] * (-1, 1, 1))
        if any(abs(at(p, bone)[2] - 1) > 1e-3 for p in phases):
            clip.track(bone, "scale", lambda phase, bone=bone: [at(phase, bone)[2]] * 3)
    return clip


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


WALK_TIME, ON_GROUND = 0.90, 0.62
STRIDE = CARAPACE * WALK_TIME * ON_GROUND       # at one length of the carapace per second


def animations(model):
    sine, rig, clips = animkit.sine, Rig(model), {}

    def antennae(pose, right, left):
        for (name, side), (out, up, whip) in zip(SIDES, (right, left)):
            pose.move(f"antenna_{name}", about((0, -side, 0), out) @ about((1, 0, 0), up))
            pose.move(f"antenna_{name}_tip", about((0, -side, 0), 0.8 * whip) @ about((1, 0, 0), whip))

    def idle(phase):
        pose = Pose(rig)
        breath = sine(phase, 2)
        pose.rest_shell(about(TIP, 0.7 * sine(phase)) @ tilt(0.5 * sine(phase, 1, 70)), above=0.012)
        pose.put("crab", tilt(1.5 * sine(phase, 1, 40), 1.0 * sine(phase), 1.5 * sine(phase, 1, 90)), rig.pivots["crab"] + (0.004 * sine(phase), 0.005 * breath, 0.006 * sine(phase, 1, 120)))
        pick, feel, tap = bump(phase, 0.10, 0.36), bump(phase, 0.50, 0.80), bump(phase, 0.62, 0.74)
        pose.nudge(1, 2 * feel, 3 * feel, 4 + 9 * feel, 2 * feel, 5 * feel)
        pose.nudge(-1, -3 * pick, -10 * pick, 5 + 16 * bump(phase, 0.12, 0.24) + 14 * bump(phase, 0.24, 0.36), 4 * pick, 12 * pick)
        for leg in rig.legs:
            lift = tap if leg.name == "leg_left_1" else bump(phase, 0.0, 0.12) if leg.name == "leg_right_2" else 0
            pose.step(leg, leg.foot + (0, 0.035 * lift, -0.02 * lift))
        antennae(pose, (10 * sine(phase, 1), 8 * sine(phase, 2, 30), 9 * sine(phase, 2, 80)), (10 * sine(phase, 1, 130), 8 * sine(phase, 2, 200), 9 * sine(phase, 2, 260)))
        pose.move("eye_right", tilt(0, 10 * bump(phase, 0.30, 0.42)))
        pose.move("eye_left", tilt(0, -10 * bump(phase, 0.72, 0.84)))
        return pose
    clips["idle"] = make_clip(rig, 4.0, 60, idle)

    def walk(phase):
        """Head first. A foot on the ground stays there, so under the body it moves back; the pair of one side takes turns with
        that of the other. With every pair of steps the crab heaves the shell after it."""
        pose = Pose(rig)
        heave = sine(phase, 2, 20)
        pose.rest_shell(about(TIP, 3.0 * sine(phase, 1, 60)) @ about(LIP, 1.6 * heave) @ tilt(1.2 * sine(phase, 2, 70), 0), (0, 0, 0.013 * heave), 0.016 + 0.010 * sine(phase, 2, 100))
        pose.put("crab", tilt(1.5 * sine(phase, 2, 60), 1.5 * sine(phase, 1, 90), 2.5 * sine(phase)), rig.pivots["crab"] + (0.006 * sine(phase), 0.008 + 0.007 * sine(phase, 2, 90), -0.012))
        for leg in rig.legs:
            at = (phase + 0.5 * ((leg.number + (leg.side > 0)) % 2)) % 1.0
            if at < ON_GROUND:
                along, lift = 1 - 2 * at / ON_GROUND, 0.0
            else:
                share = (at - ON_GROUND) / (1 - ON_GROUND)
                along, lift = -np.cos(np.pi * share), np.sin(np.pi * share)
            pose.step(leg, leg.foot + (0, 0.075 * lift, -along * STRIDE / 2))
        for side in (1, -1):
            swing = sine(phase, 1, 90 - 90 * side)
            pose.nudge(side, 2 + 2 * swing, 3 * swing, 3, 3 + 3 * swing, 5 + 3 * sine(phase, 1, 180 - 90 * side))
        antennae(pose, (4 + 4 * sine(phase), 5 * sine(phase, 1, 60), 5 * sine(phase, 1, 120)), (4 + 4 * sine(phase, 1, 180), 5 * sine(phase, 1, 240), 5 * sine(phase, 1, 300)))
        return pose
    clips["walk"] = make_clip(rig, WALK_TIME, 36, walk)

    def hide(phase):
        """The shell lies on the ground, rolled so that its opening looks ahead; the large claw closes that like a lid."""
        pose = Pose(rig)
        level = np.cross(TIP, (0, 1, 0))
        pose.rest_shell(about(level, 6) @ about(TIP, 20))
        matrix, _ = pose.there("shell")
        looks, lip, tip = matrix @ LOOKS, matrix @ LIP, matrix @ TIP
        breath = sine(phase)
        middle = pose.at("shell", shell_point(0.0, *MOUTH)) + 0.004 * breath * looks
        # What is out of sight behind the claw is drawn small, so that nothing sticks through the shell.
        small = 0.26
        pose.put("crab", frame(looks, lip) @ frame((0, 0, -1), (0, 1, 0)).T, middle - 0.15 * looks - 0.05 * lip, small)
        for claw in rig.claws.values():     # the large hand across the opening, its back outwards, its tips towards the canal
            pose.move(claw.name)
            along, back, right = unit(-tip - 0.12 * lip + 0.10 * looks), unit(looks + 0.10 * lip), claw.side > 0
            pose.put(f"{claw.name}_hand", frame(along, back) @ claw.hand_frame().T, middle - (0.055 if right else 0.13) * looks + (0.250 if right else 0.05) * tip - 0.012 * lip, 1.2 if right else small)
            pose.open(claw.side, 1 + breath)
        for leg in rig.legs:                # beside it, under the lip, the ends of two legs
            pose.stretch(leg, looks, -lip - looks, tip)
            if leg.side > 0:
                pose.put(f"{leg.name}_lower", frame(unit(-tip - 0.30 * lip + 0.06 * looks), lip) @ leg.frames[1].T,
                         middle + (0.15 + 0.03 * leg.number) * tip + (0.120 - 0.030 * leg.number) * lip - (0.055 + 0.030 * leg.number) * looks, 0.66)
        return pose
    clips["hide"] = make_clip(rig, 3.6, 24, hide)

    def flop(phase):
        """Lifted off the ground: the legs reach for something to hold on to, the claws open and close."""
        pose = Pose(rig)
        pose.rest_shell(about(TIP, 2.0 * sine(phase, 1, 40)) @ tilt(2.0 * sine(phase, 1, 90)), above=0.012)
        pose.put("crab", tilt(5 + 2 * sine(phase, 1, 120), 2 * sine(phase), 4 * sine(phase, 1, 60)), rig.pivots["crab"] + (0, 0.015 + 0.006 * sine(phase, 2), -0.015))
        for leg in rig.legs:
            lag = 95 * leg.number + (0 if leg.side > 0 else 200)
            foot = leg.foot + (leg.side * (0.02 + 0.05 * sine(phase, 2, lag)), 0.20 + 0.10 * sine(phase, 2, lag + 90), -0.02 + 0.07 * sine(phase, 1, lag))
            pose.step(leg, foot)
        for side in (1, -1):
            pose.nudge(side, 8 + 5 * sine(phase, 1, 90 * side), 6 * sine(phase, 1, 60 + 90 * side), 13 + 11 * sine(phase, 2, 90 * side), 9 + 4 * sine(phase, 1, 90 * side), 12 + 8 * sine(phase, 1, 120 * side))
        antennae(pose, (12 * sine(phase), 10 * sine(phase, 2), 10 * sine(phase, 2, 60)), (12 * sine(phase, 1, 180), 10 * sine(phase, 2, 180), 10 * sine(phase, 2, 240)))
        return pose
    clips["flop"] = make_clip(rig, 1.8, 40, flop)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal, rows = build()
    every = np.array([p for f in animal.faces() for p in f.points])
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar; {rows} rows of the texture used")
    print("from", np.round(every.min(axis=0), 3), "to", np.round(every.max(axis=0), 3))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.2, 0.1, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
