"""Pyrosome (Pyrosoma atlanticum), a free-swimming colony of 25 cm: hundreds of small tunicates, the zooids, side by side in the
wall of a tube of firm, clear jelly. Each of them drinks through the outside of the wall and empties itself into the
hollow, and what leaves by the open end drives the colony along, closed end first. Every zooid has two light organs.

It is built upright: the closed end on top, the open one at y = 0. The wall is unrolled on the texture, with a round
picture for each end; the light organs lie on a second skin a hair above it.

    python tools/species/pyrosome.py
"""
import math

import numpy as np
from PIL import Image

import animkit
import meshkit
from meshkit import Mesh
from paintkit import cell_random, mix, noise, step

NAME, SIZE = "pyrosome", 256
SECTORS, FAR_SECTORS = 10, 8
DENSITY = 48                # texels to the unit
AROUND = 110                # texels round the wall, 11 to a sector
# Height and radius of every ring, from the closed end to the lip of the open one.
RINGS = [(4.0, 0.0), (3.945, 0.145), (3.745, 0.250), (3.20, 0.300), (2.60, 0.328), (1.95, 0.346), (1.30, 0.358), (0.65, 0.366), (0.055, 0.348)]
CAP = 2                     # down to this ring the skin lies on the round picture of the closed end
JOINTS = (4, 6)             # rings at which the tube bends
LIP = [(0.055, 0.348), (0.0, 0.290), (0.035, 0.165)]    # over the rim and in to the hole of the diaphragm
HOLLOW = [(0.035, 0.165), (1.30, 0.215), (2.60, 0.185), (3.55, 0.0)]
LIFT, FAR_LIFT = 0.013, 0.03  # how far the light organs lie above the wall; more from afar, where depth is less exact
SLEEVE, NARROWER = 0.06, 0.97   # how far a part reaches up inside the one above it, so that no slit opens when the tube bends
# Thorns stand in flaps as wide as a sector, on every second one, and those of the next row in the gaps between them. A row: height
# of the roots and which strip of the texture it shows.
THORNS = [(3.44, 2), (3.24, 2), (3.04, 2), (2.84, 2), (2.65, 1), (2.46, 1), (2.27, 1), (2.09, 1), (1.91, 1), (1.73, 1), (1.55, 0), (1.37, 0),
          (1.19, 0), (1.01, 0), (0.83, 0), (0.65, 0), (0.46, 0), (0.24, 0)]
FAR_THORNS = [(2.35, 0), (1.60, 0), (0.90, 0), (0.25, 0)]
THORN_LENGTH = (8, 7, 6)    # texels
THORN_SLANT = math.radians(42)  # of the thorns against the wall, towards the open end

WALL, WALL_GLOW = (3, 2), (119, 2)                       # corners of the unrolled wall
END, END_GLOW, MOUTH = (22, 205), (64, 205), (106, 205)     # middles of the round pictures
STRIPS = [(3, 228), (3, 238), (3, 247)]
INSIDE = (131, 184, 60, 62)                                 # one tile, shown by every part of the hollow

JELLY, BLUSH, PALE = (255, 216, 220), (255, 182, 184), (232, 230, 244)
GUT, ZOOID, LIGHT = (232, 122, 98), (255, 228, 222), (104, 250, 234)


def bend_of(y):
    """The colony is never quite straight; this is how far its axis lies from the middle at a height."""
    s = np.asarray(y) / 2 - 1
    return 0.085 * (s * s - 1 / 3) + 0.02 * np.sin(3.1 * s)


def ring_point(height, radius, azimuth):
    return np.array([radius * math.sin(azimuth), height, bend_of(height) - radius * math.cos(azimuth)])


ARC = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.array(RINGS), axis=0).T))])


def skin_uv(ring, share, corners):
    """Where a corner of the skin lies on the texture; `share` is its way round the tube. `corners` are the places of the wall and
    of the closed end, for the skin itself or for its light organs."""
    wall, end = corners
    if ring <= CAP:
        return end[0] + ARC[ring] * DENSITY * math.sin(math.tau * share), end[1] - ARC[ring] * DENSITY * math.cos(math.tau * share)
    return wall[0] + AROUND * share, wall[1] + (ARC[ring] - ARC[CAP]) * DENSITY


def wall_uv(ring, share, corners):
    """As above, but the ring where the wall begins is wanted on the wall and not on the closed end."""
    wall, _ = corners
    return (wall[0] + AROUND * share, wall[1]) if ring == CAP else skin_uv(ring, share, corners)


def part_of(ring):
    return "upper" if ring < JOINTS[0] else "body" if ring < JOINTS[1] else "lower"


LIGHTS = [np.array(v) / np.linalg.norm(v) for v in ([0.2, 1.0, -0.7], [-0.2, 1.0, 0.7])]


def light_on(normal):
    """How bright the game draws a face, upright and swimming level."""
    x, y, z = normal / np.linalg.norm(normal)
    return np.array([sum(max(0.0, float(np.dot(way, lamp))) for lamp in LIGHTS) for way in ((x, y, z), (x, z, -y))])


def gain(points, wall=None):
    """The light on a face where it gets less of it, upright or level; or, on a `wall` with that normal, how much more than the wall it gets."""
    each = light_on(meshkit.newell(points)) - (0 if wall is None else light_on(wall))
    return each.min() + 0.3 * each.max()


def better_lit(points, uvs, wall=None):
    """The face with the winding that gets more light. Turned about its first corner it keeps its middle, by which the game sorts.
    What shines should not turn dark because it looks down, nor thin clear thorns be darker than the wall they stand on."""
    turned, there = [points[0], *points[:0:-1]], [uvs[0], *uvs[:0:-1]]
    return (points, uvs) if gain(points, wall) >= gain(turned, wall) else (turned, there)


class Tube:
    def __init__(self):
        self.model = meshkit.Model(NAME, SIZE, SIZE)
        middle = lambda y: (0, y, float(bend_of(y)))
        self.model.bone("root", None, (0, 0, 0))
        self.model.bone("body", "root", middle(2.0))
        self.model.bone("upper", "body", middle(RINGS[JOINTS[0]][0]))
        self.model.bone("lower", "body", middle(RINGS[JOINTS[1]][0]))
        for bone in ("body", "upper", "lower"):
            self.model.bone(f"{bone}_glow", bone, self.model.bones[bone].pivot)
        near = {name: bone.mesh for name, bone in self.model.bones.items()}
        far = self.model.far = {name: Mesh() for name in near if name != "root"}
        self.build(near, SECTORS, range(len(RINGS)), THORNS, True)
        self.build(far, FAR_SECTORS, (1, CAP, *JOINTS, len(RINGS) - 1), FAR_THORNS, False)

    @staticmethod
    def vertex(ring, i, sectors):
        """A corner of the wall. No colony is a perfect cylinder, so its radius varies a little."""
        height, radius = RINGS[ring]
        if sectors == SECTORS and 0 < ring < len(RINGS) - 1:
            radius *= 1 + 0.05 * (cell_random(i % sectors, ring, 3) - 0.5)
        return ring_point(height, radius, math.tau * i / sectors)

    def build(self, meshes, sectors, rings, thorns, detailed):
        rings = list(rings)
        for upper, lower in zip(rings, rings[1:]):
            part = part_of(upper)
            uv_of = skin_uv if lower <= CAP else wall_uv
            for i in range(sectors):
                corners = [(upper, i), (upper, i + 1), (lower, i + 1), (lower, i)]
                points = [self.vertex(ring, k, sectors) for ring, k in corners]
                axis = np.array([0, points[0][1] / 2 + points[2][1] / 2, float(bend_of(points[0][1] / 2 + points[2][1] / 2))])
                uvs = [[uv_of(ring, k / sectors, places) for ring, k in corners] for places in ((WALL, END), (WALL_GLOW, END_GLOW))]
                if upper == 0:   # the tip: a triangle that shows its share of the disc
                    points, uvs = points[1:], [uv[1:] for uv in uvs]
                if upper in JOINTS:
                    for k in (0, 1):
                        height = points[k][1] + SLEEVE
                        centre = np.array([0, height, float(bend_of(height))])
                        points[k] = centre + (points[k] + (0, SLEEVE, 0) - centre) * (NARROWER, 1, NARROWER)
                        for uv in uvs:
                            uv[k] = (uv[k][0], uv[k][1] - SLEEVE * DENSITY)
                meshes[part].add(points, uvs[0], inside=axis, island="skin")
                self.light(meshes[f"{part}_glow"], points, uvs[1], axis, LIFT if detailed else FAR_LIFT)
        if not detailed:
            self.flat_end(meshes, sectors)
        for number, row in enumerate(thorns):
            self.thorns(meshes, sectors, rings, number, *row)
        if detailed:
            self.mouth(meshes["lower"], sectors)
            self.hollow(meshes, sectors)

    @staticmethod
    def light(mesh, points, uvs, axis, lift):
        """The light organs of one face of the wall. The game draws translucent faces from the farthest to the nearest, by their middles;
        so this has to be the same face, only further out. Otherwise it would be drawn before the wall and cut holes into it.
        A face that looks down is drawn at less than half its brightness even if it glows, so each looks where the light is."""
        normal = meshkit.newell(points)
        normal /= np.linalg.norm(normal)
        if np.dot(normal, np.mean(points, axis=0) - axis) < 0:
            normal = -normal
        lifted = [p + lift * normal for p in points]
        mesh.add(*better_lit(lifted, uvs), island="glow")

    def flat_end(self, meshes, sectors):
        """From afar both ends are flat, of three faces each; the hollow is only painted."""
        for k in (0, 2, 4):
            corners = (0, k + 1, k + 2, k + 3)
            points = [self.vertex(1, i, sectors) for i in corners]
            uvs = [[skin_uv(1, i / sectors, places) for i in corners] for places in ((WALL, END), (WALL_GLOW, END_GLOW))]
            meshes["upper"].add(points, uvs[0], outward=(0, 1, 0), island="skin")
            self.light(meshes["upper_glow"], points, uvs[1], points[0] - (0, 1, 0), FAR_LIFT)
            low = [self.vertex(len(RINGS) - 1, i, sectors) for i in corners]
            meshes["lower"].add(low, [self.mouth_uv(RINGS[-1][1], math.tau * i / sectors) for i in corners], outward=(0, 1, 0), island="mouth")

    def thorns(self, meshes, sectors, rings, number, row, strip):
        """A row of flaps, out of which the texture cuts soft thorns. Their roots run askew, or the thorns in the outline would be
        seen exactly from the edge, as hairs; each is askew to the side on which it gets more light, unless that matters little."""
        x, y = STRIPS[strip]
        long = THORN_LENGTH[strip] / DENSITY
        for i in range(number % 2, sectors, 2):
            height = row + 0.17 * (cell_random(i, number, 41) - 0.5)
            upper = max(r for r in rings if RINGS[r][0] > height)
            lower = rings[rings.index(upper) + 1]
            piece = (i + 3 * number) % SECTORS
            uvs = [(x + AROUND * (piece + side) / SECTORS, y + out * THORN_LENGTH[strip]) for side, out in ((0, 0), (1, 0), (1, 1), (0, 1))]
            choice = []
            wall = ring_point(0, 1, math.tau * (i + 0.5) / sectors) - (0, 0, float(bend_of(0)))
            for askew in (0.05, -0.05):
                quad = []
                for side, out in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    share = (RINGS[upper][0] - height - (side - 0.5) * 2 * askew) / (RINGS[upper][0] - RINGS[lower][0])
                    root = self.vertex(upper, i + side, sectors) * (1 - share) + self.vertex(lower, i + side, sectors) * share
                    away = root - (0, root[1], float(bend_of(root[1])))
                    away /= np.linalg.norm(away)
                    quad.append(root - 0.012 * away + out * long * (math.sin(THORN_SLANT) * away - (0, math.cos(THORN_SLANT), 0)))
                choice.append(better_lit(quad, uvs, wall))
            each = [gain(one[0], wall) for one in choice]
            choose = int(np.argmax(each)) if abs(each[0] - each[1]) > 0.25 else int(cell_random(i, number, 42) < 0.5)
            meshes[part_of(upper)].add(*choice[choose], island="thorns")

    @staticmethod
    def mouth_uv(radius, angle):
        return MOUTH[0] + DENSITY * radius * math.sin(angle), MOUTH[1] - DENSITY * radius * math.cos(angle)

    def mouth(self, mesh, sectors):
        """The rim and the diaphragm. Light shines through them, so they are drawn as bright as if they looked up."""
        for (high, wide), (low, narrow) in zip(LIP, LIP[1:]):
            for i in range(sectors):
                corners = [(high, wide, i), (high, wide, i + 1), (low, narrow, i + 1), (low, narrow, i)]
                mesh.add([ring_point(h, r, math.tau * k / sectors) for h, r, k in corners],
                         [self.mouth_uv(r, math.tau * k / sectors) for _, r, k in corners], outward=(0, 1, 0), island="mouth")

    @staticmethod
    def hollow(meshes, sectors):
        """The inside of the tube, seen through the hole and faintly through the wall."""
        x, y, width, high = INSIDE
        for (low, wide), (top, narrow), part in zip(HOLLOW, HOLLOW[1:], ("lower", "body", "upper")):
            for i in range(sectors):
                corners = [(low, wide, i), (low, wide, i + 1), (top, narrow, i + 1), (top, narrow, i)]
                points = [ring_point(h, r, math.tau * k / sectors) for h, r, k in corners]
                tall = min(high, (top - low) * DENSITY)
                uvs = [(x + width * k / sectors, y + (high if h == low else high - tall)) for h, _, k in corners]
                centre = (np.mean(points, axis=0)) * (0, 1, 0)
                centre[2] = bend_of(centre[1])
                mesh = meshes[part]
                mesh.add(points, uvs, outward=centre - np.mean(points, axis=0), island="hollow")


# ---- texture

def flesh(height, azimuth):
    """Colour and opacity of the jelly between the zooids at a place of the tube, the same on every picture that shows it."""
    x, z = np.sin(azimuth), np.cos(azimuth)
    cloud = (noise(2.3 * x + 5, 2.6 * height, 1) + noise(2.3 * z + 9, 2.6 * height, 2)) / 2
    colour = mix(np.broadcast_to(np.array(JELLY, float), (*np.shape(cloud), 3)), BLUSH, step(0.3, 0.75, cloud) * 0.75)
    ends = np.maximum(step(0.55, 0.0, height), 0.8 * step(3.55, 4.0, height))
    return mix(colour, PALE, 0.7 * ends), 164 + 24 * step(0.25, 0.75, cloud)


def stamp(picture, at, texel, colour, alpha, around=None):
    """Sets one texel, unless something more opaque lies there. `around` = left edge and width of a picture that closes in a ring."""
    colours, alphas = picture
    x, y = texel
    if around:
        x = around[0] + (x - around[0]) % around[1]
    if at is not None and not at[y, x]:
        return
    if alpha >= alphas[y, x]:
        colours[y, x], alphas[y, x] = colour, alpha


HALO = {(dx, dy): 70 if (dx in (0, 1)) != (dy in (0, 1)) and -2 < dx < 3 and -2 < dy < 3 else 50
        for dx in range(-2, 4) for dy in range(-2, 4) if (dx - 0.5) ** 2 + (dy - 0.5) ** 2 < 7}


def zooid(picture, texel, seed, glow, shines, at=None, around=None):
    """One animal of the colony, two texels wide: its clear body, which lets a pink shimmer through, and the orange gut below. Above
    them, if it `shines`, lie on the second skin its two light organs with a faint halo."""
    x, y = texel
    tone = 0.75 + 0.25 * cell_random(*seed, 11)
    clear, gut = np.array(ZOOID, float), np.array(GUT, float)
    for dx in (0, 1):
        stamp(picture, at, (x + dx, y), clear, 205, around)
        stamp(picture, at, (x + dx, y + 1), mix(clear, gut, 0.12), 214, around)
        stamp(picture, at, (x + dx, y + 2), mix(clear, gut, 0.55 * tone), 226, around)
    stamp(picture, at, (x + int(cell_random(*seed, 12) < 0.5), y + 3), mix(clear, gut, 0.85 * tone), 230, around)
    if shines:
        move = np.array(glow)
        ring = (around[0] + move[0], around[1]) if around else None
        area = None if at is None else np.roll(at, (move[1], move[0]), (0, 1))
        cx, cy = x + move[0], y - 1 + move[1]
        for (dx, dy), faint in HALO.items():
            stamp(picture, area, (cx + dx, cy + dy), (96, 236, 230), faint, ring)
        for dx in (0, 1):
            stamp(picture, area, (cx + dx, cy), mix(np.array(LIGHT, float), (200, 255, 246), 0.5), 228, ring)
            stamp(picture, area, (cx + dx, cy + 1), LIGHT, 215, ring)


def disc(centre, radius):
    rows, columns = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    x, y = columns - centre[0], centre[1] - rows
    reach = np.hypot(x, y)
    return reach <= radius, reach / DENSITY, np.arctan2(x, y)


def paint():
    colour, alpha = np.zeros((SIZE, SIZE, 3)), np.zeros((SIZE, SIZE))
    picture = colour, alpha
    heights = np.array(RINGS)[:, 0]

    # The wall, with its zooids in staggered rows.
    x, y = WALL
    tall = math.ceil((ARC[-1] - ARC[CAP]) * DENSITY)
    down, across = np.mgrid[0:tall, 0:AROUND] + 0.5
    wall = slice(y, y + tall), slice(x, x + AROUND)
    colour[wall], alpha[wall] = flesh(np.interp(down / DENSITY + ARC[CAP], ARC, heights), across / AROUND * math.tau)
    move = np.subtract(WALL_GLOW, WALL)
    for row in range(tall // 6 + 1):
        for i in range(AROUND // 5):
            side = 5 * i + (row % 2) * 2.5 + 1.8 * (cell_random(i, row, 5) - 0.5)
            low = 6 * row + 2 + 2.4 * (cell_random(i, row, 6) - 0.5)
            if not 1 <= round(low) <= tall - 4:
                continue
            # Every second one shines, never two neighbours in a row.
            zooid(picture, (x + round(side), y + round(low)), (i, row), move, (i + row // 2) % 2 == 0, around=(x, AROUND))

    # At the joints two parts overlap. Their texels are clearer there, or the double wall would show as a pale ring.
    for ring in JOINTS:
        seam = y + round((ARC[ring] - ARC[CAP]) * DENSITY)
        alpha[seam - round(SLEEVE * DENSITY):seam, x:x + AROUND] *= 0.86

    # The closed end.
    radius = ARC[CAP] * DENSITY
    at, reach, azimuth = disc(END, radius + 1)
    base, veil = flesh(np.interp(reach, ARC, heights), azimuth)
    colour[at], alpha[at] = base[at], veil[at]
    inner = disc(END, radius)[0]
    for ring, (way, count) in enumerate(((1.6, 2), (6.0, 7), (11.0, 13), (16.0, 19))):
        for i in range(count):
            turn = (i + 0.4 * (cell_random(i, ring, 7) - 0.5)) * math.tau / count + 0.5 * ring
            place = math.floor(END[0] + way * math.sin(turn) - 0.5), math.floor(END[1] - way * math.cos(turn) - 1)
            zooid(picture, place, (i, 60 + ring), np.subtract(END_GLOW, END), (i + ring) % 2 == 0, at=inner)

    # The open end: a smooth pale rim, a ring of zooids where the hollow begins, and the hollow as it looks from afar.
    at, reach, azimuth = disc(MOUTH, 19)
    rim = mix(np.broadcast_to(np.array((206, 180, 190), float), colour.shape), (222, 208, 220), step(0.33, 0.27, reach))
    spots = (reach > 0.200) & (reach < 0.262) & (np.abs((azimuth / math.tau * 18) % 1 - 0.5) < 0.27)
    rim = mix(rim, (246, 166, 124), 0.8 * spots)
    hole = step(0.172, 0.155, reach)
    colour[at] = mix(rim, (168, 126, 150), hole)[at]
    alpha[at] = (188 + 40 * spots * (1 - hole) + 40 * hole)[at]

    # Inside, the zooids show as dots on a bluer ground, darker because little light gets there.
    x, y, width, high = INSIDE
    down, across = np.mgrid[0:high, 0:width]
    cloud = noise(across / width * 6 % 6, down / 9, 14)
    tile = slice(y, y + high), slice(x, x + width)
    colour[tile] = mix(np.broadcast_to(np.array((168, 140, 172), float), (high, width, 3)), (198, 140, 152), cloud)
    alpha[tile] = 205
    for row in range(high // 6 + 1):
        for i in range(width // 5):
            left, top = 5 * i + (row % 2) * 2 + round(1.6 * (cell_random(i, row, 15) - 0.5)), 6 * row + 1 + round(2 * (cell_random(i, row, 16) - 0.5))
            for dx in (0, 1):
                for dy in (0, 1):
                    if 0 <= top + dy < high:
                        stamp(picture, None, (x + left + dx, y + top + dy), (224, 122, 98) if dy else (232, 186, 184), 235, (x, width))

    # Thorns: one stout or two smaller ones to a flap, soft and clear like the jelly they grow out of, and palest at the tip.
    for number, (x, y) in enumerate(STRIPS):
        longest, flap = THORN_LENGTH[number], AROUND // SECTORS
        for i in range(SECTORS):
            stout = cell_random(i, number, 32) < 0.35
            for left, wide in ((2, 6),) if stout else ((1, 4), (6, 4)):
                length = longest if stout else longest - 1 - int(2.5 * cell_random(i, left + 20 * number, 31))
                for v in range(length):
                    share = v / length
                    width = max(1, math.ceil(wide * (1 - share)))
                    start = left + (wide - width) // 2
                    for u in range(start, start + width):
                        stamp(picture, None, (x + flap * i + u, y + v), mix(np.array((236, 172, 176), float), (234, 208, 218), share), 172 + 24 * share)

    # A face may sample a hair past the edge of a picture that closes in a ring.
    for (x, y), tall in ((WALL, tall), (WALL_GLOW, tall), *((corner, THORN_LENGTH[i]) for i, corner in enumerate(STRIPS)), (INSIDE[:2], INSIDE[3])):
        width = INSIDE[2] if (x, y) == INSIDE[:2] else AROUND
        for layer in picture:
            layer[y:y + tall, x - 1] = layer[y:y + tall, x + width - 1]
            layer[y:y + tall, x + width] = layer[y:y + tall, x]
    return colour, alpha


# ---- movement

def animations():
    """A stiff colony with a weak, steady jet: it turns about its axis, there and back, bends a little and breathes slowly. Along its
    second skin a slight swelling runs from the closed end to the open one, as the light does."""
    clips = {}
    #                         seconds, turn, bend, breath, breaths in the clip
    for key, (seconds, turn, bend, breath, cycles) in {"idle": (14.0, 24, 3.2, 0.016, 3), "swim": (10.0, 20, 2.6, 0.022, 3),
                                                       "dart": (5.0, 12, 1.8, 0.034, 3), "book": (12.0, 26, 3.4, 0.022, 3)}.items():
        clip = clips[key] = animkit.Clip(seconds, 72)
        wave = animkit.sine
        clip.hold("root", "rotation", (0, 0, 0)).hold("root", "position", (0, 0, 0))
        clip.rotate("body", lambda p: (0.5 * bend * wave(p, 1, 200), turn * wave(p, 1), 0.5 * bend * wave(p, 1, 290)))
        clip.rotate("upper", lambda p: (bend * wave(p, 1, 30) + 0.3 * bend * wave(p, 2, 80), 0, bend * wave(p, 1, 130)))
        clip.rotate("lower", lambda p: (-bend * wave(p, 1, 75), 0, -bend * wave(p, 1, 165) + 0.3 * bend * wave(p, 2, 20)))
        for bone, share, lag in (("body", 1.0, 0), ("upper", 0.4, 300), ("lower", 0.6, 70)):
            wider = lambda p: share * breath * wave(p, cycles, lag)
            clip.track(bone, "scale", lambda p: (1 + wider(p), 1 - 0.3 * wider(p), 1 + wider(p)))
        for bone, lag in (("upper", 0), ("body", 110), ("lower", 220)):
            swell = lambda p: 1.012 + 0.012 * wave(p, 2, lag)
            clip.track(f"{bone}_glow", "scale", lambda p: (swell(p), 1, swell(p)))
    # On land it lies on its side, straightened by its own weight, and sinks in a little.
    flop = clips["flop"] = animkit.Clip(4.0, 32)
    flop.hold("root", "rotation", (90, 0, 0)).hold("root", "position", (0, 0.34, 2.0))
    flop.hold("body", "rotation", (0, 0, 0)).hold("upper", "rotation", (3.5, 0, 0)).hold("lower", "rotation", (-3.5, 0, 0))
    flop.track("body", "scale", lambda p: (1.10 - 0.006 * animkit.sine(p), 1, 0.80 + 0.008 * animkit.sine(p)))
    for bone in ("upper", "lower"):
        flop.hold(bone, "scale", (1, 1, 1))
    for bone in ("upper", "body", "lower"):
        flop.hold(f"{bone}_glow", "scale", (1.01, 1, 1.01))
    return clips




def write():
    tube = Tube()
    model = tube.model
    meshkit.write_json(meshkit.ASSETS / f"geo/entity/{NAME}.geo.json", model.json(bounds=(3, 3, 0)))
    animkit.write(meshkit.ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    colour, alpha = paint()
    texture = np.dstack([colour, alpha])
    # The game leaves out what is fainter than a tenth. Its colour is kept clean all the same.
    texture[alpha < 26] = 0
    path = meshkit.ASSETS / f"textures/entity/{NAME}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.rint(texture), 0, 255).astype(np.uint8), "RGBA").save(path)
    print(f"{len(model.faces())} faces, {model.far_faces()} from afar, {len(model.bones)} bones")


if __name__ == "__main__":
    write()
