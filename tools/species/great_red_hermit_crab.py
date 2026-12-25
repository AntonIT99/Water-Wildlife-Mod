"""Great red hermit crab (Dardanus calidus) in the shell of a triton, with two sea anemones (Calliactis parasitica) on it: model,
texture and animations.

    python tools/species/great_red_hermit_crab.py            writes the three asset files
    python tools/species/great_red_hermit_crab.py --layout   writes a texture that shows the layout instead

A grown one at real size, 16 units to the block. Its length is that of the carapace, 4 cm or 0.64 units, most of which is hidden:
the shell is 12 cm long, and from the claws to the rear end of the shell it is about 15 cm. It stands on the ground, y = 0.
Unlike in the common hermit crab, the left claw is the larger one. Limbs are thick to their ends and set with rows of thorns; the
bristles between them are cutout sheets along the edges.

The shell is computed as a spiral, wound to the right: every whorl is the next one shrunk by the same share. Whoever lives in it
looks out from under the outer lip, with the spire pointing back over its own right side.

Every part lies on a patch of the texture of its own; `pack` finds the places. The animations say where feet, claws and shell are,
and `Pose` finds what each bone does.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "great_red_hermit_crab"
WIDTH, HEIGHT = 256, 256
CARAPACE = 0.64
SHELL_DENSITY, CRAB_DENSITY, EYE_DENSITY, FAR_DENSITY = 56, 88, 130, 28     # texels to the unit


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
# The triton. In shares of its height: r from the axis, h from the tip down.

SHELL = 1.92                        # the very tip is worn off
SHRINK = 0.68                       # from one whorl to the one above it
#           suture          shoulder        widest          base           neck           end of the canal
PROFILE = [(0.168, 0.440), (0.250, 0.500), (0.290, 0.600), (0.258, 0.750), (0.155, 0.895), (0.078, 1.000)]
SPIRE = [(0.168, 0.440), (0.268, 0.535), (0.270, 0.668)]     # its lower edge dives under the next whorl
APEX = unit((0.80, 0.12, 0.58))     # to the crab's right, back and a little up
TIPPED = 50                         # how far the opening looks down from straight ahead
MOUTH = (0.150, 0.700)              # the middle of the opening
KNOBS = 0.055                       # how far they stand out
FLARE = 0.075                       # the thick outer lip


def shell_axes():
    ahead = unit(np.cross((0, 1, 0), APEX))
    ahead = ahead if ahead[2] < 0 else -ahead
    down = np.cross(APEX, ahead)
    down = down if down[1] < 0 else -down
    looks = np.cos(np.radians(TIPPED)) * ahead + np.sin(np.radians(TIPPED)) * down
    return APEX, looks, np.cross(APEX, looks)       # tip, the way the opening looks, outer lip


TIP, LOOKS, LIP = shell_axes()
FRONT = np.array([-0.03, 0.450, -0.300])            # the middle of the front edge of the carapace
OPENING = FRONT + (0.150, 0.110, 0.330)               # the middle of the shell's opening


def shell_point(turn, r, h):
    """`turn` counts whorls from the edge of the opening back towards the tip."""
    size = SHRINK ** turn
    a = 2 * np.pi * turn
    out = np.cos(a) * LIP - np.sin(a) * LOOKS
    return OPENING + SHELL * (size * r * out - size * h * TIP - (MOUTH[0] * LIP - MOUTH[1] * TIP))


def swell(turn, j, folds, last):
    """Knobs on the shoulder and below it: every second edge stands out. The outer lip is flared."""
    knob = (KNOBS if j in (1, 2) and j != last else 0) * (1 if round(turn * folds) % 2 else -0.6) * min(1, turn * 8)
    return 1 + knob + (FLARE if turn < 1e-6 and 0 < j < 5 else 0)


def rim_point(j):
    return shell_point(0, PROFILE[j][0] * swell(0.0, j, 1, 5), PROFILE[j][1])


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
    centre = np.array(MOUTH)

    def inwards(turn, p, share):
        return shell_point(turn, *(centre + share * (np.array(p) - centre)))
    if far:
        rim = [PROFILE[0], PROFILE[2], PROFILE[3], PROFILE[5], INNER[0], INNER[2]]
        end = [inwards(0.02, p, 0.84) for p in rim]
        quads = [(0, 1, 4, 5), (1, 2, 3, 4)]
    else:
        rim = PROFILE + INNER
        front, end = [rim_point(j) for j in range(6)] + [shell_point(0, *p) for p in INNER], [inwards(0.15, p, 0.80) for p in rim]
        quads = [(0, 1, 8), (1, 2, 7, 8), (2, 3, 6, 7), (3, 4, 5, 6)]
        middle, n = np.mean(front + end, axis=0), len(rim)
        for i in range(n):
            j = (i + 1) % n
            points = [front[i], front[j], end[j], end[i]]
            wide = [np.linalg.norm(points[0] - points[1]) * density / 2, np.linalg.norm(points[2] - points[3]) * density / 2]
            deep = np.linalg.norm(points[0] + points[1] - points[2] - points[3]) * density / 2
            Patch(island).add(mesh, points, [(-wide[0], 0), (wide[0], 0), (wide[1], deep), (-wide[1], deep)], outward=middle - np.mean(points, axis=0),
                              attrs=[(0, *points[0]), (0, *points[1]), (1, *points[2]), (1, *points[3])])
    patch, flat = Patch(island), [(p[0] * SHELL * density, p[1] * SHELL * density) for p in rim]
    for quad in quads:
        patch.add(mesh, [end[i] for i in quad], [flat[i] for i in quad], outward=LOOKS, attrs=[((1.2, 1.2, 1.2, 1.0, 0.3, 0.3)[i] if far else 1.6, *end[i]) for i in quad])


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



# Sea anemones: where they sit (whorl, r, h), which way they lean, height, breadth, how far they are turned round their axis
ANEMONES = [((0.29, 0.280, 0.655), (-0.72, 0.55, 0.30), 0.40, 1.0, 0.0), ((1.10, 0.258, 0.590), (0.30, 0.86, 0.46), 0.31, 0.80, 0.4)]
#          share of the height, radius: the foot, spread over the shell; the waist; the collar under the crown
COLUMN = [(-0.30, 0.325), (0.16, 0.285), (0.58, 0.222), (1.0, 0.212)]
SECTORS, TENTACLES = 8, 6
#         inner radius, height above the collar; outer radius, height
CROWNS = [((0.175, -0.010), (0.430, 0.050)), ((0.130, 0.0), (0.310, 0.190))]


class Anemone:
    def __init__(self, spot, lean, height, breadth, turned):
        self.foot = shell_point(*spot)
        axis = self.foot - OPENING + SHELL * (MOUTH[0] * LIP - MOUTH[1] * TIP)
        self.normal, self.lean = unit(axis - TIP * np.dot(axis, TIP)), unit(lean)
        self.height, self.breadth, self.turned = height, breadth, turned

    def at(self, share, radius, angle, more=0.0):
        """The column stands upright on the shell and bends towards where it leans."""
        t = np.clip(share, 0, 1)
        way = unit((1 - t) * self.normal + t * self.lean)
        middle = self.foot + self.height * (share * self.normal + t * t * 0.7 * (self.lean - self.normal)) + more * way
        side = unit(np.cross(way, (0.3, 0.1, 1.0)))
        a = angle + self.turned
        return middle + radius * self.breadth * (np.cos(a) * side + np.sin(a) * np.cross(way, side)), middle


def add_anemone(mesh, which, patches, far=False):
    it, first = Anemone(*ANEMONES[which]), which == 0 and not far
    if first:
        patches["column"], patches["crown"], patches["disc"] = [Patch("column") for _ in range(SECTORS)], [Patch("crown") for _ in range(2)], Patch("disc")
    sectors, column = SECTORS if not far else 5, [COLUMN[i] for i in (range(4) if not far else (0, 1, 3) if which == 0 else (0, 3))]
    d, tall = SHELL_DENSITY, ANEMONES[0][2]
    for i in range(sectors):
        a, b = 2 * np.pi * i / sectors, 2 * np.pi * (i + 1) / sectors
        half = np.pi / SECTORS
        for (s0, r0), (s1, r1) in zip(column, column[1:]):
            points = [it.at(s0, r0, a)[0], it.at(s0, r0, b)[0], it.at(s1, r1, b)[0], it.at(s1, r1, a)[0]]
            flat = [(-r0 * np.sin(half) * d, -s0 * tall * d), (r0 * np.sin(half) * d, -s0 * tall * d), (r1 * np.sin(half) * d, -s1 * tall * d), (-r1 * np.sin(half) * d, -s1 * tall * d)]
            patches["column"][i].add(mesh, points, flat, inside=(it.at(s0, r0, a)[1] + it.at(s1, r1, a)[1]) / 2, attrs=[(a, s0), (b, s0), (b, s1), (a, s1)], mirrored=not first)
        # Two whorls of tentacles; a sheet shows several of them. The places are those on the unrolled cone.
        for k, ((r0, h0), (r1, h1)) in enumerate(CROWNS):
            if far and k:
                continue
            twist = (0.5 if k else 0) * 2 * np.pi / sectors
            points = [it.at(1, r0, a + twist, h0)[0], it.at(1, r0, b + twist, h0)[0], it.at(1, r1, b + twist, h1)[0], it.at(1, r1, a + twist, h1)[0]]
            slope = np.hypot(r1 - r0, h1 - h0) / (r1 - r0)
            wide = np.sin(half)
            places = [(-r0 * wide, r0 * slope), (r0 * wide, r0 * slope), (r1 * wide, r1 * slope), (-r1 * wide, r1 * slope)]
            sheet = i % 4
            shift = sheet * (2 * r1 * wide + 0.03)
            patches["crown"][k].add(mesh, points, [((x + shift) * 72, -y * 72) for x, y in places], outward=it.lean,
                                    attrs=[(x, y, r0 * slope, r1 * slope, sheet + 4 * k) for x, y in places], mirrored=not first or i > 3)
    if far:     # nobody shall look into the column
        ring = [it.at(1, COLUMN[-1][1], 2 * np.pi * i / 5, 0.004)[0] for i in range(5)]
        for some in ((0, 1, 2), (0, 2, 3, 4)):
            places = [0.98 * COLUMN[-1][1] * np.array([np.cos(t), np.sin(t)]) for t in 2 * np.pi * np.array(some) / 5]
            patches["disc"].add(mesh, [ring[i] for i in some], [p * d for p in places], outward=it.lean, attrs=[tuple(p) for p in places], mirrored=True)
    else:
        ring = [it.at(1, COLUMN[-1][1], 2 * np.pi * i / SECTORS, 0.004)[0] for i in range(SECTORS)]
        flat = [COLUMN[-1][1] * np.array([np.cos(t), np.sin(t)]) for t in 2 * np.pi * np.arange(SECTORS) / SECTORS]
        for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            patches["disc"].add(mesh, [ring[i] for i in quad], [flat[i] * d for i in quad], outward=it.lean, attrs=[tuple(flat[i]) for i in quad], mirrored=not first)


def add_shell(mesh, patches):
    add_whorls(mesh, 0, 1, 10, PROFILE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 1, 2, 10, SPIRE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 2, 3, 10, SPIRE, SHELL_DENSITY, "shell")
    add_whorls(mesh, 3, 4, 6, SPIRE, SHELL_DENSITY, "shell", bumps=False)
    add_pillar(mesh, SHELL_DENSITY, "shell")
    add_tip(mesh, 4, 5, SHELL_DENSITY, "shell")
    add_opening(mesh, 36, "opening")
    for which in range(len(ANEMONES)):
        add_anemone(mesh, which, patches)


def add_far_shell(mesh, patches):
    add_whorls(mesh, 0, 1, 6, [PROFILE[i] for i in (0, 2, 3, 5)], FAR_DENSITY, "shell_far", bumps=False)
    add_whorls(mesh, 1, 2, 6, SPIRE, FAR_DENSITY, "shell_far", bumps=False)
    add_whorls(mesh, 2, 3, 4, SPIRE[::2], FAR_DENSITY, "shell_far", bumps=False)
    add_tip(mesh, 3, 3, FAR_DENSITY, "shell_far")
    add_opening(mesh, FAR_DENSITY, "opening_far", far=True)
    for which in range(len(ANEMONES)):
        add_anemone(mesh, which, patches, far=True)


# ---------------------------------------------------------------------------------------------
# The crab. Points are given from `FRONT`, for the right side.

def crab(x, y, z, side=1):
    return FRONT + (x * side, y, z)


#          z     half width   top     side    bottom, half width of the top and of the bottom, how far it leans to the left
SHIELD = [(0.000, 0.125, 0.030, -0.030, -0.100, 0.080, 0.080, 0.0), (0.130, 0.175, 0.075, -0.015, -0.175, 0.105, 0.095, 0.0)]
DEEP = shell_point(0.17, 0.150, 0.670) - FRONT      # where the body turns into the dark
SHIELD.append((DEEP[2], 0.110, DEEP[1] + 0.085, DEEP[1], DEEP[1] - 0.085, 0.070, 0.070, DEEP[0]))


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
            flat = [((p[0] + np.sign(p[0] - middle[0]) * min(0.08, 0.6 * abs(p[1] - (0.05 if above else -0.13)))) * CRAB_DENSITY, p[2] * CRAB_DENSITY) for p in points]
            (upper if above else lower).add(mesh, [crab(*p) for p in points], flat, outward=np.mean(points, axis=0) - middle, attrs=[(*p, 0) for p in points], mirrored=far)
    # above between the eyes, below the mouth
    front = rings[0]
    for quad in ((0, 1, 2, 5), (5, 2, 3, 4)):
        points = [front[i] for i in quad]
        face.add(mesh, [crab(*p) for p in points], [(p[0] * CRAB_DENSITY, -p[1] * CRAB_DENSITY) for p in points], outward=(0, 0, -1), attrs=[(*p, 0) for p in points], mirrored=far)


EYE_ROOT, EYE_TIP = np.array([0.052, 0.010, 0.004]), np.array([0.130, 0.190, -0.085])
EYE_LOOKS = unit((0.42, 0.42, -0.80))       # the cornea is cut off slantwise


def add_eye(mesh, side, patches, far=False):
    """A pillar with a cornea at its end that looks ahead."""
    foot, tip = EYE_ROOT, EYE_TIP
    along, n = unit(tip - foot), 6 if not far else 3
    length = np.linalg.norm(tip - foot)
    ahead = unit(EYE_LOOKS - along * np.dot(EYE_LOOKS, along))
    out = np.cross(ahead, along)

    def ring(share, radius, slant=0.0):
        points = []
        for t in 2 * np.pi * np.arange(n) / n:
            way = np.cos(t) * ahead + np.sin(t) * out
            points.append(foot + share * (tip - foot) + radius * way - slant * radius * np.cos(t) * along)
        return points
    rings = [ring(0, 0.030), ring(0.80, 0.033, 0.35), ring(1.0, 0.042, 0.60)] if not far else [ring(0, 0.040), ring(1.0, 0.054, 0.5)]
    shares = (0, 0.80, 1.0) if not far else (0, 1.0)
    first = "eye" not in patches
    if first:
        patches["eye"], patches["cornea"] = Patch("eye"), Patch("cornea")
    flip, middle = (side, 1, 1), (foot + tip) / 2
    for k in range(n):
        m = (k + 1) % n
        for i in range(len(rings) - 1):
            points = [rings[i][k], rings[i][m], rings[i + 1][m], rings[i + 1][k]]
            places = [(k, shares[i]), (k + 1, shares[i]), (k + 1, shares[i + 1]), (k, shares[i + 1])]
            patches["eye"].add(mesh, [crab(*(p * flip)) for p in points], [(a * 0.034 * EYE_DENSITY, -s * length * EYE_DENSITY) for a, s in places],
                               outward=(np.mean(points, axis=0) - middle - along * np.dot(np.mean(points, axis=0) - middle, along)) * flip, attrs=places, mirrored=not first)
    top, wide = rings[-1], 0.046
    flat = [(np.cos(t), np.sin(t)) for t in 2 * np.pi * np.arange(n) / n]
    for quad in (((0, 1, 2, 3), (3, 4, 5, 0)) if n == 6 else ((0, 1, 2),)):
        patches["cornea"].add(mesh, [crab(*(top[i] * flip)) for i in quad], [np.array(flat[i]) * wide * 1.15 * EYE_DENSITY for i in quad], outward=along * flip,
                              attrs=[flat[i] for i in quad], mirrored=not first)


ANTENNA = [np.array(p) for p in ((0.112, -0.030, -0.010), (0.175, -0.020, -0.130), (0.400, 0.110, -0.400), (0.760, 0.090, -0.690))]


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
    if first:
        patches["antenna"] = Patch("antenna")
    patch = patches["antenna"]
    along = unit(ANTENNA[3] - ANTENNA[0])
    flat = unit(np.cross(along, (0, 1, 0)))
    for k, across in enumerate((flat, np.cross(flat, along))):
        add_sheet(patch, base, ANTENNA[:2], (0.020, 0.016), across, side, first and k == 0)
        add_sheet(patch, whip, ANTENNA[1:], (0.011, 0.0095, 0.0070), across, side, first and k == 0, start=np.linalg.norm(ANTENNA[1] - ANTENNA[0]))


FEELER = [np.array(p) for p in ((0.022, 0.012, -0.006), (0.046, 0.115, -0.105), (0.060, 0.205, -0.150), (0.066, 0.175, -0.215))]


def add_mouth_limbs(mesh, side, patches):
    """The outer jaws hang below the face like two small legs; between the eyes stand the feelers with which it smells."""
    first = "jaw" not in patches
    if first:
        patches["jaw"], patches["feeler"] = Patch("jaw"), Patch("feeler")
    line = [np.array(p) for p in ((0.050, -0.070, -0.004), (0.078, -0.170, -0.085), (0.038, -0.265, -0.100))]
    half = (0.026, 0.024, 0.010)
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
    for k, across in enumerate(((0.75, 0.0, -0.66), (0.66, -0.35, 0.66))):
        add_sheet(patches["feeler"], mesh, FEELER, (0.010, 0.010, 0.015, 0.012), np.array(across), side, first and k == 0)


CORNERS = 5     # of a limb: a ridge above, two edges on each side of it, a flat underside
ACROSS = [(0, 0.42), (0.42, 0.85), (0.85, 1.15), (0.85, 0.42), (0.42, 0)]


def section(point, along, up, high, wide):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * np.cos(t) * up + wide * np.sin(t) * side for t in 2 * np.pi * np.arange(CORNERS) / CORNERS])


def add_tube(mesh, patch, rings, spots, breadth, first, far=False):
    """Skin over rings of five corners. `spots` says how far along the limb each ring lies; across, the picture runs from the
    ridge to the underside, the same on both sides. From afar a roof of two sheets has to do."""
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in ((0, 1) if far else range(CORNERS)):
            m, across = (k + 1) % CORNERS, ACROSS[k]
            if far:
                k, m, across = (0, 2, (0, 1)) if k == 0 else (0, 3, (0, 1))
            ends = [(i, k, across[0]), (i + 1, k, across[0]), (i + 1, m, across[1]), (i, m, across[1])]
            patch.add(mesh, [rings[r][c] for r, c, _ in ends], [(spots[r] * CRAB_DENSITY, q * breadth) for r, _, q in ends], inside=middle,
                      attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or k > 2 or far))


FRINGE = 0.052


def add_fringe(mesh, patches, rings, spots, corners, high=FRINGE):
    """Bristles that stand out along edges of a limb: a cutout sheet between each two rings."""
    for i in range(len(rings) - 1):
        for corner in corners:
            feet = [rings[r][corner] for r in (i, i + 1)]
            ways = [unit(rings[i][corner] - rings[i].mean(axis=0))] * 2
            points = [feet[0] - 0.004 * ways[0], feet[1] - 0.004 * ways[1], feet[1] + high * ways[1], feet[0] + high * ways[0]]
            places = [(spots[i], 0), (spots[i + 1], 0), (spots[i + 1], 1), (spots[i], 1)]
            patches["fringe"].add(mesh, points, [(s * CRAB_DENSITY, -t * 5) for s, t in places], outward=(0, 1, 0), attrs=places, mirrored=True)


def bend(hip, foot, thigh, shin, pole):
    """Where the knee is when the limb reaches from hip to foot and bends towards `pole`."""
    way = foot - hip
    far = min(np.linalg.norm(way), 0.995 * (thigh + shin))
    e = unit(way)
    p = unit(pole - e * np.dot(pole, e))
    cos = np.clip((thigh ** 2 + far ** 2 - shin ** 2) / (2 * thigh * far), -1, 1)
    return hip + thigh * (cos * e + np.sqrt(1 - cos ** 2) * p), p


#        hip from the front      where the right and the left foot stand, the left ones ahead of the end of the shell   size
LEGS = {1: ((0.135, -0.105, 0.080), ((0.540, -0.550), (-0.580, -0.560)), 0.96), 2: ((0.145, -0.105, 0.170), ((0.800, -0.150), (-0.830, -0.215)), 1.04)}
THIGH, SHIN = 0.400, 0.660
#         along the shin, bow, half height, half width: thick, evenly arched, a short dark claw at the end
SHIN_RINGS = [(-0.03, 0.000, 0.058, 0.052), (0.20, 0.030, 0.074, 0.066), (0.50, 0.064, 0.069, 0.060), (0.80, 0.052, 0.049, 0.043)]
SHIN_SPOTS, LEG_BREADTH = [0.0] + [0.04 + SHIN * s for s in (0.20, 0.50, 0.80, 1.0)], 15


class Leg:
    def __init__(self, number, side):
        hip, foot, self.size = LEGS[number]
        self.number, self.side = number, side
        foot = foot[side < 0]
        self.hip, self.foot = crab(*hip, side), np.array([FRONT[0] + foot[0], 0.006, FRONT[2] + foot[1]])
        self.thigh, self.shin = THIGH * self.size, SHIN * self.size
        self.pole = np.array([0.25 * side, 1, 0.10])
        self.knee, up = bend(self.hip, self.foot, self.thigh, self.shin, self.pole)
        self.frames = frame(self.knee - self.hip, self.pole), frame(self.foot - self.knee, self.pole)
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def rings(self):
        a, b, up, s = unit(self.knee - self.hip), unit(self.foot - self.knee), self.pole, self.size
        out = self.frames[1][:, 1]
        upper = [section(self.hip - 0.02 * a, a, up, 0.052 * s, 0.047 * s), section(self.knee + 0.012 * a, a, up, 0.068 * s, 0.061 * s)]
        lower = [section(self.knee + self.shin * share * b + s * bow * out, unit(a + b) if i == 0 else unit(b + (0.12, 0.0, -0.22)[i - 1] * out), out, s * h, s * w)
                 for i, (share, bow, h, w) in enumerate(SHIN_RINGS)]
        return upper, lower + [np.repeat([self.foot], CORNERS, axis=0)]


def add_leg(model, leg, patches):
    first = leg.side > 0
    if first:
        patches[leg.number] = Patch(f"upper_{leg.number}"), Patch(f"lower_{leg.number}")
    above, below = patches[leg.number]
    upper, lower = leg.rings()
    thigh, shin = model.bone(leg.name, "crab", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, above, upper, (0, THIGH), LEG_BREADTH, first)
    add_tube(shin, below, lower, SHIN_SPOTS, LEG_BREADTH, first)
    add_fringe(shin, patches, lower[1:4], SHIN_SPOTS[1:4], (0, 1, 4))
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring):     # as wide as the leg looks: both sheets hang from the ridge
        middle = ring[2:4].mean(axis=0)
        return np.array([ring[0], ring[1], *(middle + 1.75 * (ring[2:4] - middle) + 0.25 * (ring[0] - middle)), ring[4]])
    add_tube(thigh, above, [roof(ring) for ring in upper], (0, THIGH), LEG_BREADTH, False, far=True)
    add_tube(shin, below, [roof(lower[0]), roof(lower[2]), lower[4]], [SHIN_SPOTS[i] for i in (0, 2, 4)], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger, on the inner side, the third.
#             shoulder                 elbow                     wrist                     heading of the hand    its back        length  breadth
CLAWS = {-1: ((0.105, -0.115, 0.070), (0.225, -0.030, -0.120), (0.200, -0.085, -0.270), (-0.14, -0.62, -0.77), (0.18, 0.76, -0.62), 0.530, 0.96),
         1: ((0.105, -0.115, 0.070), (0.215, -0.050, -0.090), (0.215, -0.125, -0.215), (-0.16, -0.64, -0.75), (0.26, 0.74, -0.62), 0.410, 0.84)}
BIG = -1        # the left one
# In shares of the length of the hand: along, inner edge, outer edge, half thickness
PALM = [(-0.02, 0.145, -0.145, 0.120), (0.24, 0.245, -0.250, 0.200), (0.56, 0.235, -0.260, 0.180)]
# The fingers have a ridge, which goes on from the edge of the palm's flat back: along, cutting edge, outer edge, ridge, its height, height of the cutting edge
FIXED = [(0.55, 0.000, -0.260, -0.135, 0.180, 0.110), (0.82, -0.014, -0.190, -0.105, 0.110, 0.030)]
FIXED_TIP = (1.0, -0.045)
MOVING = [(0.53, 0.000, 0.236, 0.112, 0.180, 0.110), (0.81, 0.004, 0.185, 0.095, 0.105, 0.030)]
MOVING_TIP = (0.985, 0.022)
FINGER_PIVOT = (0.55, 0.14)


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


def add_claw(model, claw, patches):
    name = "right" if claw.side > 0 else "left"
    arm, hand = model.bone(claw.name, "crab", claw.space(claw.shoulder)), model.bone(f"{claw.name}_hand", claw.name, claw.space(claw.wrist))
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*FINGER_PIVOT, 0))
    s = 1.08 if claw.side == BIG else 0.86
    a, b, up = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow), np.array([0.2, 1.0, 0])
    rings = [section(claw.shoulder, a, up, 0.066 * s, 0.058 * s), section(claw.elbow - 0.03 * a, unit(a + 0.5 * b), up, 0.092 * s, 0.078 * s),
             section(claw.wrist - 0.045 * b, b, up, 0.108 * s, 0.100 * s), section(claw.wrist + 0.020 * claw.along, unit(b + claw.along), up, 0.064 * s, 0.066 * s)]
    spots = np.concatenate([[0], np.cumsum([np.linalg.norm(q.mean(axis=0) - p.mean(axis=0)) for p, q in zip(rings, rings[1:])])])
    rings = [np.array([claw.space(p) for p in ring]) for ring in rings]
    skin_ = Patch(f"arm_{name}")
    add_tube(arm, skin_, rings, spots, 23 * s, True)
    sides = {True: Patch(f"back_{name}"), False: Patch(f"palm_{name}")}

    def hexagon(at, top, low, thick):
        mid, half = (top + low) / 2, (top - low) / 2
        return [(at, top, 0), (at, mid + 0.50 * half, thick), (at, mid - 0.50 * half, thick), (at, low, 0), (at, mid - 0.45 * half, -0.70 * thick), (at, mid + 0.45 * half, -0.70 * thick)]

    def diamond(at, cut, edge, ridge, thick, high=0.0):
        return [(at, cut, high), (at, ridge, thick), (at, edge, 0), (at, ridge, -0.70 * thick)]

    def place(mesh, points, moving=0.0, mirrored=False, **more):
        patch = sides[np.mean(points, axis=0)[2] > 0]
        scale = claw.size * CRAB_DENSITY
        patch.add(mesh, [claw.at(*p) for p in points], [(p[0] * scale, -(p[1] * claw.breadth * 1.12 + 0.03 * moving) * scale) for p in points], mirrored=mirrored,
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
    # bristles along both edges and the ridges of the back
    solid = [np.array([claw.at(*p) for p in ring]) for ring in palm]
    along = [p[0] * claw.size for p in PALM]
    add_fringe(hand, patches, solid[1:], [along[1], along[2]], (0, 1, 2, 3))
    outer = [np.array([claw.at(*p) for p in diamond(*ring)]) for ring in FIXED]
    add_fringe(hand, patches, outer, [f[0] * claw.size for f in FIXED], (1, 2))
    inner = [np.array([claw.at(*p) for p in diamond(*ring)]) for ring in MOVING]
    add_fringe(finger, patches, inner, [f[0] * claw.size for f in MOVING], (1, 2))

    # from afar
    model.far[claw.name], model.far[f"{claw.name}_hand"], model.far[f"{claw.name}_finger"] = Mesh(), Mesh(), Mesh()
    add_tube(model.far[claw.name], skin_, [rings[0], rings[2] + rings[3].mean(axis=0) - rings[2].mean(axis=0)], (0, spots[3]), 23 * s, False, far=True)
    skin(model.far[f"{claw.name}_hand"], [diamond(*p) for p in ((0.0, 0.14, -0.14, 0, 0.12), (0.40, 0.25, -0.26, 0, 0.21), (0.82, 0.18, -0.19, 0, 0.11))[:3 if claw.side == BIG else 2]] + [[(0.99, -0.02, 0)] * 4], mirrored=True)


SIDES = (("right", 1), ("left", -1))
CRAB_PIVOT, SHELL_PIVOT = crab(0, -0.05, 0.19), shell_point(0.5, 0, 0.60 / SHRINK ** 0.5)


def build():
    Patch.every.clear()
    model, patches = Model(NAME, WIDTH, HEIGHT), {}
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0.40, 0))
    add_shell(model.bone("shell", "body", SHELL_PIVOT), patches)
    add_far_shell(model.far.setdefault("shell", Mesh()), patches)
    add_shield(model.bone("crab", "body", CRAB_PIVOT), patches)
    add_shield(model.far.setdefault("crab", Mesh()), patches, far=True)
    # The limbs borrow their bristles from one strip, which no face owns.
    patches["fringe"] = Patch("fringe")
    for name, side in SIDES:
        add_mouth_limbs(model.mesh("crab"), side, patches)
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "crab", crab(*EYE_ROOT, side)), side, patches)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, patches, far=True)
        base = model.bone(f"antenna_{name}", "crab", crab(*ANTENNA[0], side))
        add_antenna(base, model.bone(f"antenna_{name}_tip", f"antenna_{name}", crab(*ANTENNA[1], side)), side, patches)
        model.far[f"antenna_{name}"] = Mesh()
    for _, side in SIDES:
        add_claw(model, Claw(side), patches)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side), patches)
    for face in patches["fringe"].faces:
        face.mirrored = False
    used = pack([p for p in Patch.every if any(not f.mirrored for f in p.faces)])
    return model, used


# ---------------------------------------------------------------------------------------------
# Painting.

LIME = [(132, 118, 100), (168, 152, 128), (198, 184, 158), (220, 208, 184), (234, 226, 206)]
MAUVE, VIOLET, FELT, MOSS = (196, 126, 146), (150, 96, 134), (134, 136, 108), (98, 106, 80)


def paint_shell(attrs, fine=True):
    """Whitish to beige with cords along the whorls, half hidden under pink and violet crusts and a grey-green felt."""
    turn, arc = attrs[..., 0], attrs[..., 1]
    x, y, z = attrs[..., 2], attrs[..., 3], attrs[..., 4]
    size = SHRINK ** turn
    down = arc * size * SHELL                       # units from the suture
    cloud = 0.6 * noise(2.2 * x + 2.6 * z + 20, 3.0 * y - 2.1 * x + 9, 3) + 0.4 * noise(6.5 * x + 3.5 * z + 40, 8 * y + 4 * z + 40, 4)
    tone = 0.60 + 0.55 * (cloud - 0.5)
    if fine:
        cords = np.floor(down * SHELL_DENSITY)
        tone = tone + 0.075 * np.where(cords % 5 > 1, 0.6, -1.1) * step(0.70, 0.45, arc)
        tone = tone - 0.09 * step(0.62, 0.80, noise(turn * 40 + 3 * arc, arc * 2.2, 6))
    tone = tone - 0.13 * np.cos(2 * np.pi * turn * 5) * step(0.03, 0.09, arc) * step(0.27, 0.17, arc) * step(0.0, 0.1, turn) * step(3.1, 2.9, turn)     # the knobs are worn pale
    # dark in the seam between the whorls, and under the belly of the shell
    seam = step(0.050, 0.0, arc) * (turn < 4.2)
    tone = tone - 0.36 * seam - 0.15 * step(0.32, 0.03, y)
    colour = ramp(tone, [0.10, 0.32, 0.52, 0.72, 0.95], LIME)
    grain = noise(x * 21 + 50, z * 21 + 13 * y + 50, 10)
    edge = 0.10 * (grain - 0.5)
    green = noise(2.6 * x + 1.4 * y + 30, 2.6 * z + 2.0 * y + 31, 11) + edge + 0.10 * step(0.40, 0.95, y)
    felt = mix(np.full((*x.shape, 3), FELT, float), MOSS, step(0.3, 0.8, grain))
    colour = mix(colour, felt, 0.62 * step(0.50, 0.60, green))
    pink = noise(2.9 * x + 1.7 * y + 60, 2.9 * z + 1.1 * y + 64, 12) + edge
    crust = mix(np.full((*x.shape, 3), MAUVE, float), VIOLET, step(0.55, 0.85, noise(5 * x + 11, 5 * z + 3 * y + 5, 14)))
    crust = mix(crust, (222, 170, 178), 0.55 * step(0.62, 0.80, grain))
    colour = mix(colour, crust, 0.74 * step(0.58, 0.62, pink))
    colour = mix(colour, (226, 196, 192), 0.45 * step(0.025, 0.010, np.abs(pink - 0.585)))     # its pale growing edge
    colour = colour * (1 - 0.24 * seam)[..., None]
    red = noise(11 * x + 9 * y + 9, 11 * z - 8 * y + 70, 15)
    colour = mix(colour, (164, 76, 66), 0.35 * step(0.86, 0.90, red))
    # the edge of the opening is thick and pale
    colour = mix(colour, (236, 224, 208), 0.70 * step(0.026, 0.012, turn))
    texel = cell_random(np.floor((x + 2 * y) * 60), np.floor((z - y) * 60), 13)
    return colour * (1 + 0.05 * (texel - 0.5))[..., None]


def paint_opening(attrs):
    """0 at the edge, 1 where the porcelain ends, more inside."""
    depth, x, y, z = (attrs[..., i] for i in range(4))
    wobble = 0.12 * (noise(x * 9 + 9, z * 9 + 5 * y, 21) - 0.5)
    return ramp(depth + wobble, [0.0, 0.16, 0.45, 0.80, 1.0, 1.5], [(238, 220, 206), (232, 218, 208), (204, 184, 176), (122, 96, 92), (62, 44, 42), (38, 26, 26)])


def paint_column(attrs):
    """Brown, finely lined around, with broken pale yellow stripes from the foot up to the collar."""
    a, h = attrs[..., 0], attrs[..., 1]
    u, v = np.cos(a), np.sin(a)
    cloud = noise(2.4 * u + 7, 2.4 * v + 2.2 * h + 5, 41)
    colour = ramp(cloud + 0.16 * h, [0.25, 0.55, 0.95], [(112, 70, 48), (146, 98, 64), (180, 134, 92)])
    lines = np.floor(h * 0.40 * SHELL_DENSITY) % 3 == 0
    colour = mix(colour, (102, 64, 46), 0.22 * lines)
    share = a / (2 * np.pi) * 20
    stripe, across = np.floor(share), np.abs(share % 1 - 0.5)
    strong = 0.45 + 0.55 * (cell_random(stripe, 0 * stripe, 43) > 0.35)
    there = step(0.30, 0.40, noise(h * 4 + 3 * stripe, stripe * 7.3, 42) + 0.10)
    colour = mix(colour, (238, 206, 132), 0.85 * strong * there * (across < 0.20) * step(-0.12, -0.02, h) * step(0.99, 0.93, h))
    colour = mix(colour, (92, 58, 42), 0.55 * step(-0.02, -0.14, h))
    return mix(colour, (206, 170, 130), 0.75 * step(0.92, 0.97, h))


def paint_disc(attrs):
    r = np.hypot(attrs[..., 0], attrs[..., 1])
    colour = ramp(r, [0.0, 0.10, 0.20], [(214, 178, 142), (196, 160, 122), (158, 116, 84)])
    return mix(colour, (120, 70, 58), 0.8 * (np.abs(attrs[..., 0]) < 0.018) * (np.abs(attrs[..., 1]) < 0.055))


def paint_crown(attrs):
    """Whitish to beige, thinner towards their ends; between them the sheet is cut out."""
    x, y, start, end, sheet = (attrs[..., i] for i in range(5))
    out = (y - start) / (end - start)
    foot, tips = [np.array([crown[end][0] for crown in CROWNS])[(sheet > 3.5).astype(int)] * np.sin(np.pi / SECTORS) for end in (0, 1)]
    share = np.clip(x / (2 * (foot + (tips - foot) * out)) + 0.5, 0, 0.9999) * TENTACLES
    which = np.floor(share)
    code = which + TENTACLES * np.round(sheet)
    sway = 0.16 * np.sin(out * 5 + 6.28 * cell_random(code, 0 * code, 51)) * step(0.1, 0.5, out)
    long = 0.70 + 0.30 * cell_random(code, 0 * code + 3, 52)
    solid = np.abs(share - which - 0.5 + sway) < 0.40 - 0.16 * out
    seen = (solid & (out < long)) | (out < 0.10)
    colour = ramp(out, [0, 0.35, 1.0], [(172, 132, 106), (208, 180, 152), (236, 222, 204)])
    colour = mix(colour, (170, 126, 104), 0.35 * (cell_random(code, 0 * code + 5, 53) > 0.6))
    return colour, seen


SCARLET, CRIMSON, HOT, ROSE, THORN = (208, 42, 34), (160, 24, 36), (232, 82, 54), (228, 112, 116), (250, 216, 192)


def paint_shield(attrs):
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    cloud = noise(x * 28 + 3, z * 28, 31)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(176, 40, 44), (214, 78, 72), (232, 136, 118)])
    colour = mix(colour, (150, 28, 36), 0.6 * step(0.018, 0.006, np.abs(z - 0.135 + 0.25 * x)))
    colour = mix(colour, (242, 184, 166), 0.7 * step(0.022, 0.010, z) * (x < 0.11))
    return mix(colour, (70, 30, 32), 0.75 * step(0.16, 0.32, z))


def paint_belly(attrs):
    x, z = np.abs(attrs[..., 0]), attrs[..., 2]
    colour = ramp(noise(x * 25 + 3, z * 25, 35), [0.2, 0.8], [(188, 74, 70), (218, 120, 106)])
    return mix(colour, (70, 30, 32), 0.75 * step(0.16, 0.32, z))


def paint_face(attrs):
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = ramp(y, [-0.10, -0.05, 0.0, 0.030], [(122, 22, 32), (176, 44, 48), (214, 92, 86), (238, 164, 148)])
    colour = mix(colour, (242, 216, 204), 0.75 * step(0.026, 0.014, np.abs(x - 0.034)) * (y < -0.022) * (y > -0.070))    # the pale plates over the mouth
    return mix(colour, (96, 16, 26), 0.75 * step(0.016, 0.006, x) * (y < -0.030))


def paint_eye(attrs):
    """Red-pink and white rings; under the cornea it is white."""
    share = attrs[..., 1]
    white, red = (246, 228, 220), (206, 56, 62)
    colour = np.full((*share.shape, 3), white, float)
    for start, end, shade in ((-0.1, 0.17, 0.95), (0.31, 0.50, 0.9), (0.62, 0.76, 0.8)):
        colour = mix(colour, red, shade * (share > start) * (share < end))
    return mix(colour, (44, 62, 66), 0.9 * (share > 0.93))


def paint_cornea(attrs):
    """Blue-green with a dark pupil. The first axis points forwards and down."""
    u, v = attrs[..., 0], attrs[..., 1]
    r = np.hypot(u, v)
    colour = ramp(r, [0.45, 0.72, 0.90], [(150, 200, 186), (112, 168, 164), (52, 76, 80)])
    colour = mix(colour, (206, 226, 208), 0.6 * (np.hypot(u + 0.42, v - 0.35) < 0.20))
    return mix(colour, (16, 24, 30), np.hypot((u - 0.05) / 0.44, v / 0.36) < 1)


def paint_antenna(attrs):
    s = attrs[..., 0]
    colour = ramp(s, [0.0, 0.12, 0.30, 0.9], [(226, 118, 48), (240, 140, 36), (226, 116, 34), (214, 124, 56)])
    return mix(colour, (178, 78, 26), 0.35 * (np.floor(s * CRAB_DENSITY / 3) % 2 == 0) * (s > 0.14))


def paint_jaw(attrs):
    s = attrs[..., 0]
    colour = ramp(s, [0, 0.08, 0.14, 0.24], [(178, 36, 42), (214, 66, 60), (170, 34, 44), (226, 140, 120)])
    return mix(colour, (246, 222, 204), 0.7 * (attrs[..., 1] > 1.9) * (np.floor(s * CRAB_DENSITY) % 3 > 0))


def paint_feeler(attrs):
    s = attrs[..., 0]
    colour = ramp(s, [0, 0.05, 0.14, 0.24, 0.32], [(222, 116, 72), (242, 146, 36), (240, 134, 24), (250, 150, 30), (246, 160, 60)])
    return mix(colour, (112, 120, 190), 0.5 * step(0.285, 0.310, s))      # the brush at the end shimmers blue


def paint_fringe(attrs):
    """Bristles in tufts, some two texels wide at the foot, most of them single."""
    s, h = attrs[..., 0], attrs[..., 1]
    column = np.floor(s * CRAB_DENSITY)
    chance = cell_random(column, 0 * column, 61)
    tuft = cell_random(np.floor(column / 4), 0 * column, 62)
    tall = np.where(column % 2 == 0, (0.30 + 0.75 * chance) * (0.55 + 0.55 * tuft), np.where(chance > 0.6, 0.45, 0))
    colour = ramp(h, [0, 0.3, 1.0], [(196, 46, 38), (210, 104, 72), (238, 192, 150)])
    return colour, h < np.maximum(tall, 0.12)


def paint_thorns(colour, i, j, seed, strength=1.0, every=4):
    """Rows of white-tipped thorns on a reddish foot, the shade of each row behind them. `i` counts texels along the limb, `j` across."""
    row = np.floor(i / every)
    across = np.floor(j + 2 * (row % 2))
    here = cell_random(row, np.floor(across / 4), seed) > 0.18
    at, side = i % every, across % 4
    colour = mix(colour, (124, 14, 30), 0.34 * strength * (at < 1) * (side < 3))
    colour = mix(colour, (242, 112, 62), 0.55 * strength * here * (at >= every - 2) * (at < every - 1) * (side < 2))
    return mix(colour, THORN, 0.72 * strength * here * (at >= every - 1) * (side < 1))


def paint_limb(s, q, seed, smooth, joints):
    """`smooth` is where the thorns begin; `joints` are where a paler ring lies. q: 0 on the ridge, 1 on the underside."""
    q = np.where(q > 1, 2 - q, q)
    cloud = noise(s * 21 + 5, q * 3, seed)
    colour = ramp(cloud, [0.15, 0.45, 0.80], [CRIMSON, SCARLET, HOT])
    thorny = step(smooth - 0.01, smooth + 0.03, s)
    colour = mix(colour, ROSE, 0.34 * (1 - thorny) * step(0.35, 0.75, noise(s * 14 + 9, q * 2, seed + 2)))
    colour = paint_thorns(colour, np.floor(s * CRAB_DENSITY), np.floor(q * LEG_BREADTH), seed + 5, step(0.95, 0.75, q) * (0.25 + 0.75 * thorny))
    for at in joints:
        colour = mix(colour, (242, 158, 146), 0.70 * step(0.014, 0.006, np.abs(s - at)))
        colour = mix(colour, (112, 14, 28), 0.65 * step(0.010, 0.004, np.abs(s - at - 0.021)))
    return mix(colour, (196, 72, 66), 0.45 * step(0.75, 1.0, q))


def paint_upper(attrs, seed):
    s, q = attrs[..., 0], attrs[..., 1]
    return paint_limb(s, q, seed, 0.30, (0.375,))


def paint_lower(attrs, seed):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = paint_limb(s, q, seed, 0.03, (0.03, 0.345))
    return mix(colour, (52, 26, 28), 0.9 * step(SHIN_SPOTS[4] - 0.050, SHIN_SPOTS[4] - 0.030, s))


def paint_arm(attrs, seed, ends):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = paint_limb(s, q, seed, ends[0], (ends[0] - 0.012, ends[1] - 0.004))
    return mix(colour, (190, 84, 128), 0.40 * step(0.05, 0.02, np.abs(s - ends[0] + 0.075)) * (q < 0.6) * step(0.4, 0.6, noise(s * 20, q * 5, seed + 8)))


def paint_hand(attrs, outer, side):
    """The back is red and set with rows of thorns, the tips of the fingers are dark; the other side is smoother and pinker."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    size, breadth = CLAWS[side][5:]
    scale, seed = size * CRAB_DENSITY, 81 if side == BIG else 91
    cloud = 0.7 * noise(a * 7 + 2, b * 8 + 9, seed) + 0.3 * noise(a * 15, b * 15 + 5, seed + 1)
    if outer:
        colour = ramp(cloud, [0.22, 0.48, 0.78], [CRIMSON, SCARLET, HOT])
        colour = paint_thorns(colour, np.floor(a * scale + 100), np.floor(b * breadth * 1.12 * scale + 200), seed + 5, step(0.02, 0.10, a) * step(0.95, 0.86, a))
    else:
        colour = ramp(cloud, [0.25, 0.75], [(178, 38, 44), (218, 84, 72)])
    colour = mix(colour, (242, 158, 146), 0.6 * step(0.05, 0.0, a))
    # the cut between the fingers, with blunt pale teeth
    cut = np.interp(a, (0.53, 0.80, 1.0), (0.000, -0.005, -0.012))
    near = np.abs(b - cut)
    colour = mix(colour, (92, 10, 24), 0.80 * step(0.036, 0.018, near) * step(0.51, 0.57, a))
    return mix(colour, (58, 30, 32), 0.85 * step(0.93, 0.97, a))


def painters():
    result = {"shell": paint_shell, "shell_far": lambda m: paint_shell(m, False), "opening": paint_opening, "opening_far": paint_opening, "column": paint_column, "disc": paint_disc,
              "crown": paint_crown, "shield": paint_shield, "belly": paint_belly, "face": paint_face, "eye": paint_eye, "cornea": paint_cornea, "antenna": paint_antenna,
              "jaw": paint_jaw, "feeler": paint_feeler, "fringe": paint_fringe}
    for number in LEGS:
        result[f"upper_{number}"] = lambda m, n=number: paint_upper(m, 100 + 20 * n)
        result[f"lower_{number}"] = lambda m, n=number: paint_lower(m, 110 + 20 * n)
    for name, side in SIDES:
        points = [np.array(p) for p in CLAWS[side][:3]]
        first = np.linalg.norm(points[1] - points[0])
        ends = first, first + np.linalg.norm(points[2] - points[1])
        result[f"arm_{name}"] = lambda m, s=side, e=ends: paint_arm(m, 160 + s, e)
        result[f"back_{name}"] = lambda m, s=side: paint_hand(m, True, s)
        result[f"palm_{name}"] = lambda m, s=side: paint_hand(m, False, s)
    return result


def every_face(model):
    return [face for mesh in [b.mesh for b in model.bones.values()] + list(model.far.values()) for face in mesh.faces]


CUT_OUT = ("crown", "fringe")


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in painters().items():
        mask, attrs = paintkit.bake(every_face(model), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        if island in CUT_OUT:
            part[mask], seen = painter(attrs[mask])
            colour[mask], alpha[mask] = part[mask], seen
            continue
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
        self.shell = np.array([p for f in model.mesh("shell").faces if f.island == "shell" for p in f.points])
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
        pose.nudge(BIG, 2 * feel, 3 * feel, 4 + 9 * feel, 2 * feel, 5 * feel)
        pose.nudge(-BIG, -3 * pick, -10 * pick, 5 + 16 * bump(phase, 0.12, 0.24) + 14 * bump(phase, 0.24, 0.36), 4 * pick, 12 * pick)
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
        small = 0.20
        pose.put("crab", frame(looks, lip) @ frame((0, 0, -1), (0, 1, 0)).T, middle - 0.19 * looks - 0.10 * lip, small)
        for claw in rig.claws.values():     # the large hand across the opening, its back outwards, its tips towards the canal
            pose.move(claw.name)
            along, back, large = unit(-tip - 0.12 * lip + 0.10 * looks), unit(looks + 0.10 * lip), claw.side == BIG
            pose.put(f"{claw.name}_hand", frame(along, back) @ claw.hand_frame().T, middle - (0.120 if large else 0.22) * looks + (0.390 if large else 0.08) * tip - 0.045 * lip, 1.30 if large else small)
            pose.open(claw.side, 1 + breath)
        for leg in rig.legs:                # beside it, under the lip, the ends of two legs
            pose.stretch(leg, looks, -lip - looks, tip)
            if leg.side == BIG:
                pose.put(f"{leg.name}_lower", frame(unit(-tip - 0.30 * lip + 0.06 * looks), lip) @ leg.frames[1].T,
                         middle + (0.27 + 0.03 * leg.number) * tip + (0.095 - 0.045 * leg.number) * lip - (0.130 + 0.030 * leg.number) * looks, 0.60)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.3, 0.15, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
