"""Spotted jelly (Mastigias papua), a bell of 12 cm: a firm, glassy half sphere with round white spots, brown towards a margin of
fine lappets without one tentacle. Clear pillars carry eight stout arms, one brown cushion full of cream-coloured buttons, and
from each hangs a long, smooth, three-edged club, blotched dark and pale, with a white seam around its tip. This is the form of the
open coast; that of Palau's Jellyfish Lake has neither spots nor clubs.

    python tools/species/spotted_jelly.py
"""
import math

import numpy as np

import animkit
from jellykit import LOBES, Jelly, contraction
from meshkit import Mesh
from paintkit import cell_random, mix, noise, step

NAME, DIAMETER, PERIOD = "spotted_jelly", 1.92, 1.0  # one pulse per second
PROFILE = [(0.0, 0.565), (0.17, 0.538), (0.32, 0.455), (0.435, 0.315), (0.492, 0.155), (0.50, 0.075), (0.48, 0.0)]
HINGE, LAPPETS = 4, 64

# The arms in shares of the diameter: two rows of frills, each hanging over what is below it, so that no outer face looks down,
# where the game would draw it dark. Radius and height of the upper and the lower rim.
TIERS = [((0.375, -0.135), (0.425, -0.30)), ((0.375, -0.235), (0.395, -0.455))]
PILLARS = [(0.185, 0.06), (0.245, -0.045), (0.375, -0.135)]
ACROSS = (0.0, 0.27, 0.73)  # the corners of an arm: the first lies in the groove between two arms

# A club: depth below its root and radius, for each of its three bones. Its faces stay wide to the end, where the texture cuts each
# into a pointed leaf: so none looks down, and the tip is hollow between three flaring edges, as in life.
CLUB_RADIUS, CLUB_TOP, JOINTS = 0.225, -0.40, (0.0, 0.34, 0.68, 1.0)
CLUB = [[(0.0, 0.058), (0.34, 0.084)], [(0.31, 0.080), (0.68, 0.088)], [(0.65, 0.084), (1.0, 0.106)]]

DISC = (80, 80, 78)
SKIRT, FRILL = (162, 0, 112, 32), [(276, 0, 10, 32), (288, 0, 10, 32)]
CLUBS = [(162, 36, 42, 90), (206, 36, 42, 90)]
GLASS, BELOW, TRUNK, CORE = (250, 36, 56, 26), (250, 64, 48, 48), (250, 114, 56, 14), (162, 130, 88, 28)


class Spotted(Jelly):
    def _bell(self):
        """The bell with its edges where those of the lobes are: the kit turns them half a face away, which leaves slits."""
        super()._bell()
        near, far, each = self.model.mesh("bell"), self.model.far["bell"], math.tau / self.sectors
        near.faces.clear()
        far.faces.clear()
        for ring in range(self.hinge):
            for i in range(self.sectors):
                self._patch(near, ring, ring + 1, i * each, (i + 1) * each)
        for ring, below in ((0, 1), (1, 2), (2, HINGE)):
            for i in range(LOBES):
                self._patch(far, ring, below, (i - 0.5) * math.tau / LOBES, (i + 0.5) * math.tau / LOBES)

    def close_hinges(self, share=0.02, further=0.010):
        """The upper edge of a lobe swings outwards when the lobe swings in, so it lies further inside than the kit puts it: else it
        would come out through the bell as a jagged line."""
        super().close_hinges(share)
        height = self.rings[HINGE, 1] + share * self.diameter
        for k in range(LOBES):
            for mesh in (self.model.mesh(f"lobe_{k}"), self.model.far[f"lobe_{k}"]):
                for face in mesh.faces:
                    face.points = [(x, y, z + further * self.diameter) if abs(y - height) < 1e-6 else (x, y, z) for x, y, z in face.points]

    @staticmethod
    def on_box(box, across, down):
        """A place on a box, a hair inside its edges, so that no face shows what lies beside it."""
        x, y, width, height = box
        return x + 0.2 + (width - 0.4) * across, y + 0.2 + (height - 0.4) * down

    def sleeve(self, mesh, rings, box, sides, repeats, start=0.0):
        """Faces around the axis from one (radius, height) to the next; `repeats` times the box goes around."""
        d, each = self.diameter, sides // repeats
        way = np.concatenate([[0.0], np.cumsum([math.dist(a, b) for a, b in zip(rings, rings[1:])])])
        way /= way[-1]
        for i in range(sides):
            for j, (upper, lower) in enumerate(zip(rings, rings[1:])):
                points, uvs = [], []
                for (r, y), n, down in ((upper, i, way[j]), (upper, i + 1, way[j]), (lower, i + 1, way[j + 1]), (lower, i, way[j + 1])):
                    a = (n + start) * math.tau / sides
                    points.append(np.array([r * math.sin(a), y, -r * math.cos(a)]) * d)
                    uvs.append(self.on_box(box, (n - i // each * each) / each, down))
                mesh.add(points, uvs, inside=(0, (upper[1] + lower[1]) / 2 * d - 0.1 * d, 0), island="sleeve")

    def arm_point(self, rim, corner, simple=False):
        """A corner of the cushion. Each arm bulges between two grooves, and none is quite like the next."""
        arm, place = divmod(corner, len(ACROSS))
        r, y = rim
        azimuth = (arm + ACROSS[place]) * math.tau / LOBES
        arm %= LOBES
        if place == 0:
            r *= 0.95 if simple else 0.85
        else:
            r *= 0.97 + 0.07 * cell_random(arm, place, 5)
            y += 0.035 * (cell_random(arm, 1, 6) - 0.5) * (y < -0.2)
        return np.array([r * math.sin(azimuth), y, -r * math.cos(azimuth)]) * self.diameter

    def cushion(self):
        near, far = self.model.bone("arms", "root", (0, 0, 0)), Mesh()
        self.model.far["arms"], d, count = far, self.diameter, len(ACROSS)
        whole = lambda corner: (corner // count + ACROSS[corner % count])
        for mesh, corners, tiers in ((near, range(count * LOBES + 1), TIERS), (far, range(0, count * LOBES + 1, count), TIERS)):
            simple = mesh is far
            for start, end in zip(corners, corners[1:]):
                first = start // count // 4 * 4  # the strip shows four arms
                for n, (upper, lower) in enumerate(tiers):
                    points = [self.arm_point(rim, c, simple) for rim, c in ((upper, start), (upper, end), (lower, end), (lower, start))]
                    uvs = [self.on_box(SKIRT, (whole(c) - first) / 4, (n + low) / 2) for low, c in ((0, start), (0, end), (1, end), (1, start))]
                    mesh.add(points, uvs, inside=(0, points[2][1], 0), island="skirt")
            # Clear pillars above, the underside with the mouths' folds below. The last ring of the pillars meets the arms.
            for start, end in zip(corners, corners[1:]):
                first = start // count // 2 * 2
                rings = PILLARS[::2] if simple else PILLARS
                for j, (upper, lower) in enumerate(zip(rings, rings[1:])):
                    points, uvs = [], []
                    for low, ring, c in ((j, upper, start), (j, upper, end), (j + 1, lower, end), (j + 1, lower, start)):
                        a = whole(c) * math.tau / LOBES
                        points.append(self.arm_point(ring, c, simple) if low == len(rings) - 1 else np.array([ring[0] * math.sin(a), ring[1], -ring[0] * math.cos(a)]) * d)
                        uvs.append(self.on_box(GLASS, (whole(c) - first) / 2, low / (len(rings) - 1)))
                    mesh.add(points, uvs, outward=(0, 1, 0), island="glass")
            for arm in range(LOBES):
                own = [c for c in corners if arm * count <= c <= (arm + 1) * count]
                rim = (0.375, -0.405)
                ring = [self.arm_point(rim, c, simple) for c in own]
                middle = np.array([0, -0.39 * d, 0])
                flat = lambda p: (BELOW[0] + 24 + p[0] / d * 57, BELOW[1] + 24 + p[2] / d * 57)
                mesh.add([ring[0], ring[-1], middle], [flat(p) for p in (ring[0], ring[-1], middle)], outward=(0, -1, 0), island="below")
                if not simple:
                    mesh.add(ring, [flat(p) for p in ring], outward=(0, -1, 0), island="below")
        # Curtains of buttons that stand off the crests and make the outline ragged.
        for arm in range(LOBES):
            for n, (upper, lower) in enumerate(TIERS):
                corner = arm * count + 1 + (n + arm) % 2
                points, uvs = [], []
                for low, rim, off in ((0, upper, -0.02), (0, upper, 0.045), (1, lower, 0.045), (1, lower, -0.02)):
                    p = self.arm_point(rim, corner)
                    points.append(p * ((1 + off * d / math.hypot(p[0], p[2])), 1, (1 + off * d / math.hypot(p[0], p[2]))))
                    uvs.append(self.on_box(FRILL[arm % 2], float(off > 0), (n + low) / 2))
                near.add(points, uvs, outward=(0, 1, 0), island="frill")

    def club(self, k):
        """Three-sided; one edge looks outwards. No two are equally long, thick or turned alike."""
        long, thick = 0.88 + 0.12 * cell_random(k, 3, 8), 0.94 + 0.10 * cell_random(k, 4, 8)
        bones = self.chain(f"club_{k}", (k + 0.5) * 360 / LOBES, CLUB_RADIUS, CLUB_TOP, [j * long for j in JOINTS], [])
        axis, twist = np.array(self.model.bones[bones[0]].pivot), 0.9 * (cell_random(k, 5, 8) - 0.5)
        box = CLUBS[k % 2]
        for bone, levels in zip(bones, CLUB):
            for mesh, rings in ((self.model.mesh(bone), levels), (self.model.far.setdefault(bone, Mesh()), levels)):
                for upper, lower in zip(rings, rings[1:]):
                    for i in range(3):
                        points, uvs = [], []
                        for (depth, r), n in ((upper, i), (upper, i + 1), (lower, i + 1), (lower, i)):
                            a = n * math.tau / 3 + twist
                            points.append(axis + np.array([r * thick * math.sin(a), -depth * long, -r * thick * math.cos(a)]) * self.diameter)
                            uvs.append((box[0] + 14 * (i + (0.03 if n == i else 0.97)), box[1] + 0.2 + (box[3] - 0.4) * depth))
                        mesh.add(points, uvs, inside=axis - (0, (upper[0] + lower[0]) / 2 * long * self.diameter, 0), island="club")


def build():
    jelly = Spotted(NAME, DIAMETER, PROFILE, (320, 160), DISC, lobes_from=HINGE)
    jelly.close_hinges()
    # The hollow of the bell, brown and with dark rays, shines through the clear jelly.
    core = jelly.model.bone("core", "bell", (0, 0, 0))
    jelly.sleeve(core, [(0.0, 0.415), (0.20, 0.40), (0.36, 0.30), (0.43, 0.17)], CORE, 8, 2, 0.5)
    simple = jelly.model.far["core"] = Mesh()
    jelly.sleeve(simple, [(0.0, 0.40), (0.425, 0.17)], CORE, 8, 2, 0.5)
    jelly.cushion()
    jelly.sleeve(jelly.model.mesh("arms"), [(0.17, 0.30), (0.185, 0.06)], TRUNK, 8, 2)
    for k in range(LOBES):
        jelly.club(k)
    return jelly


def strewn(count, tries, seed):
    """Middles and radii of the spots on the bell, big ones first, so that none touches another. They lie on the real surface:
    way down the bell, azimuth."""
    found = []
    for n in range(tries):
        # The small ones crowd towards the margin.
        big = n < tries // 3
        t = (0.05 + 0.80 * cell_random(n, 0, seed) ** 0.6) if big else 0.60 + 0.34 * cell_random(n, 1, seed) ** 0.8
        a = math.tau * cell_random(n, 2, seed)
        radius = 0.027 + 0.010 * cell_random(n, 3, seed) if big else 0.013 + 0.009 * cell_random(n, 3, seed)
        place = surface(np.array(t), np.array(a))
        if all(np.linalg.norm(place - other) > (radius + r) + (0.045 if big else 0.016) for other, r in found):
            found.append((place, radius))
            if len(found) == count:
                break
    return found


def surface(t, a):
    """The point of the bell at a way down it and an azimuth, in shares of the diameter."""
    rings = np.asarray(PROFILE)
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rings, axis=0).T))])
    r, y = np.interp(t, way / way[-1], rings[:, 0]), np.interp(t, way / way[-1], rings[:, 1])
    return np.stack([r * np.sin(a), y, -r * np.cos(a)], axis=-1)


def paint_bell(jelly, colour, alpha):
    mask, t, a = jelly.disc_map()
    half = math.pi / jelly.sectors
    # The margin runs straight between two corners of the bell: `edge` is 1 all along it.
    edge = t * np.cos((a % (2 * half)) - half) / math.cos(half)
    place = surface(t, a)
    cloud = noise(place[..., 0] * 9 + 30, place[..., 2] * 9 + 30, 2) - 0.5
    body = mix(np.zeros(colour.shape) + (150, 178, 200), (134, 152, 168), step(0.2, 0.55, t))
    brown = step(0.42, 0.74, t + 0.08 * cloud)
    body = mix(body, (156, 128, 96), brown)
    # Fine ribs of the muscle run down to the margin.
    rib = np.abs(((a * LAPPETS / math.tau) % 1) - 0.5) * 2
    body = mix(body, (104, 80, 60), 0.35 * brown * step(0.6, 0.95, rib))
    # Eight darker rays, where the canals run.
    ray = np.abs(((a / math.tau * LOBES + 0.5) % 1) - 0.5) * 2
    body = mix(body, (86, 80, 98), 0.40 * step(0.30, 0.08, ray) * step(0.45, 0.62, t) * step(0.98, 0.85, t))
    veil = 128 + 30 * step(0.3, 0.0, t) + 74 * brown + 18 * cloud
    # Specks between the spots.
    speck = (cell_random((place[..., 0] * 90 + 200).astype(int), (place[..., 2] * 90 + 200).astype(int), 9) > 0.93) * brown * (t < 0.93)
    body, veil = mix(body, (206, 196, 172), 0.6 * speck), veil + 20 * speck
    for middle, radius in strewn(170, 900, 11):
        away = np.linalg.norm(place - middle, axis=-1) / radius
        spot = step(1.12, 0.92, away)
        white = mix(np.zeros(colour.shape) + (232, 238, 240), (255, 255, 250), step(0.45, 0.75, away))
        body, veil = mix(body, white, spot), veil + (246 - veil) * spot
    rows = (1 - edge) * jelly.disc[2]
    body = mix(body, (190, 172, 140), 0.55 * step(4, 2, rows))
    veil = np.where(rows < 2.4 * step(0.5, 1.0, rib), 0, veil)
    colour[mask], alpha[mask] = body[mask], np.clip(veil, 0, 250)[mask]


def buttons(shape, tries, seed):
    """Buttons of cream-coloured tissue strewn over a strip that goes on at its sides: how much of a button each texel is, and its colour."""
    rows, columns = np.mgrid[0:shape[0], 0:shape[1]] + 0.5
    cover, shade, found = np.zeros(shape), np.zeros((*shape, 3)), []
    for n in range(tries):
        x, y = shape[1] * cell_random(n, 0, seed), 1 + (shape[0] - 2) * cell_random(n, 1, seed)
        radius = (2.5 if n < tries // 5 else 1.9 if n < tries // 2 else 1.2) * (0.9 + 0.2 * cell_random(n, 2, seed))
        apart = lambda px, py: np.hypot((px - x + shape[1] / 2) % shape[1] - shape[1] / 2, py - y)
        if any(apart(px, py) < radius + r + 0.5 for px, py, r in found):
            continue
        found.append((x, y, radius))
        own = step(radius + 0.35, radius - 0.25, apart(columns, rows))
        tone = mix(np.array((255, 248, 224.0)), (232, 210, 176), 0.8 * cell_random(n, 3, seed))
        low = step(0.0, 1.0, (rows - y) / radius)
        shade = mix(shade, mix(np.zeros((*shape, 3)) + tone, (206, 180, 142), 0.45 * low), own)
        cover = np.maximum(cover, own)
    return cover, shade


def flesh(shape, seed):
    rows, columns = np.mgrid[0:shape[0], 0:shape[1]]
    grain = 0.6 * noise(columns / 2.2, rows / 2.2, seed) + 0.4 * cell_random(columns, rows, seed)
    return mix(np.zeros((*shape, 3)) + (126, 86, 56), (178, 130, 88), grain)


def paint(jelly):
    colour, alpha = jelly.canvas()
    paint_bell(jelly, colour, alpha)

    at, u, v = jelly.box_map(SKIRT)
    row, column = np.mgrid[0:u.shape[0], 0:u.shape[1]]
    shade, part = flesh(u.shape, 3), 2 * v % 1
    groove = step(0.13, 0.02, np.abs((4 * u + 0.5) % 1 - 0.5))
    shade = mix(shade, (88, 56, 38), np.maximum(0.7 * groove, 0.45 * step(0.3, 0.0, part) * (v > 0.5)))
    cover, white = buttons(u.shape, 420, 20)
    shade = mix(shade, white, cover * (1 - 0.35 * groove))
    # Pale crisp frills along the upper rim, and a ragged hem below each row.
    shade = mix(shade, (236, 232, 222), 0.7 * (row < 2.2 * cell_random(column // 2, 0, 7)))
    hem = 16 - (3.4 * cell_random(column // 3, row // 16, 9)).astype(int)
    colour[at], alpha[at] = shade, np.where(row % 16 < hem, 255, 0)

    for n, box in enumerate(FRILL):
        at, u, v = jelly.box_map(box)
        row, column = np.mgrid[0:u.shape[0], 0:u.shape[1]] + 0.5
        shade, cover = flesh(u.shape, 30 + n), (column < 4.5 + 1.5 * noise(row / 2, 0 * row, n)).astype(float)
        for i in range(8):
            y, x, r = 2 + 4 * i + 1.0 * cell_random(i, n, 31), 4.4 + 1.6 * cell_random(i, n, 32), 1.6 + 0.6 * cell_random(i, n, 33)
            own = np.hypot(column - x, row - y) < r
            shade[own], cover[own] = mix(np.array((255, 248, 224.0)), (226, 202, 168), cell_random(i, n, 34)), 1
        colour[at], alpha[at] = shade, 255 * cover

    # Each arm is carried by a clear pillar that fans out to the rim; beside it one looks upon the brown folds of the mouths.
    at, u, v = jelly.box_map(GLASS)
    off = np.abs((2 * u) % 1 - 0.5) * 2
    pillar = step(0.12, -0.08, off - (0.40 + 0.35 * np.abs(2 * v - 0.7) ** 1.5))
    glass = mix(np.zeros((*u.shape, 3)) + (104, 128, 152), (150, 168, 184), step(0.35, 0.75, off) * (1 - 0.5 * v))
    colour[at] = mix(mix(np.zeros((*u.shape, 3)) + (112, 78, 52), (164, 122, 78), noise(u * 24, v * 10, 4)), glass, pillar)
    alpha[at] = 240 - 74 * pillar

    at, u, v = jelly.box_map(BELOW)
    r, a = np.hypot(2 * u - 1, 2 * v - 1), np.arctan2(2 * u - 1, 1 - 2 * v)
    groove = step(0.07, 0.02, np.abs((a / math.tau * LOBES + 0.5) % 1 - 0.5) * r)
    cover, white = buttons(u.shape, 200, 50)
    colour[at] = mix(mix(flesh(u.shape, 5), white, cover * step(0.45, 0.7, r)), (92, 60, 44), np.maximum(0.7 * groove, 0.6 * step(0.5, 0.1, r)))
    alpha[at] = 255

    at, u, v = jelly.box_map(TRUNK)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (152, 134, 120), (190, 190, 190), np.abs(np.sin(4 * math.pi * u)))
    alpha[at] = 215

    # The hollow of the bell: a warm stomach, around it brown muscle with eight dark rays, four on the strip.
    at, u, v = jelly.box_map(CORE)
    ray = np.abs((4 * u + 0.5) % 1 - 0.5) * 2
    shade = mix(np.zeros((*u.shape, 3)) + (176, 146, 114), (134, 106, 82), step(0.25, 0.6, v))
    shade = mix(shade, (66, 60, 80), 0.8 * step(0.42, 0.18, np.abs(ray)) * step(0.35, 0.55, v))
    colour[at], alpha[at] = shade * (0.94 + 0.12 * noise(u * 30, v * 9, 6))[..., None], 196

    for n, box in enumerate(CLUBS):
        paint_club(jelly, colour, alpha, box, n)
    return colour, alpha


def paint_club(jelly, colour, alpha, box, n):
    """Smooth flesh, blue-black at the root, then large pale blotches, then dark with small pale dots, olive in the tip and
    white all along its edge."""
    at, u, v = jelly.box_map(box)
    row, column = np.mgrid[0:u.shape[0], 0:u.shape[1]] + 0.5
    side, x = (3 * u).astype(int), column % 14
    seam = np.abs(x / 14 - 0.5) * 2  # 1 along the three edges
    dark = mix(np.zeros((*u.shape, 3)) + (64, 70, 88), (82, 84, 72), step(0.08, 0.3, v))
    shade = mix(dark, (118, 120, 88), 0.8 * step(0.70, 0.9, v))
    # Pale clouds run into each other in the upper half and thin out below; below them small dots.
    seed = 60 + 9 * n
    cloud = 0.65 * noise(column / 6.5 + 3, row / 8.5, seed) + 0.35 * noise(column / 3.2, row / 3.6, seed + 1) + 0.10 * (1 - seam)
    pale = step(0.44, 0.60, cloud - 0.55 * step(0.16, 0.06, v) - 0.34 * step(0.36, 0.66, v))
    shade = mix(shade, mix(np.zeros((*u.shape, 3)) + (234, 228, 194), (188, 182, 142), step(0.2, 0.6, v)), 0.92 * pale)
    for i in range(3):
        placed = []
        for j in range(60):
            y, px = 90 * (0.42 + 0.46 * cell_random(i, j, 70 + n)), 2.5 + 9 * cell_random(i, j, 71 + n)
            if all(math.hypot(px - other[0], y - other[1]) > 4.4 for other in placed):
                placed.append((px, y))
                shade = mix(shade, (220, 216, 184), 0.7 * step(1.5, 0.8, np.hypot(x - px, row - y)) * (side == i))
    shade = mix(shade, (138, 144, 122), 0.55 * step(0.72, 0.95, seam))
    # The tip is a leaf with a white seam: `inside` is how far a texel is from its outline.
    outline = 7.0 * np.sqrt(np.clip((90 - row) / 13, 0, 1))
    inside = np.where(row > 74, outline - np.abs(x - 7), 9.0)
    shade = mix(shade, (250, 250, 236), step(2.6, 1.6, inside))
    colour[at], alpha[at] = shade, np.where(inside > 0, 250, 0)


def movement(jelly):
    """It swims with quick, short strokes. The clubs are stiff and trail behind together."""
    clips = jelly.animations(PERIOD, squeeze=0.15, inwards=30, flare=4, sway=2.5, trail=7, shown=1.0)
    for key, power in (("idle", 0.7), ("swim", 1.0), ("dart", 1.1), ("book", 1.0)):
        late = lambda p, power=power: power * contraction((4 * p - 0.12) % 1.0)
        clips[key].track("arms", "scale", lambda p: (1 - 0.04 * late(p), 1 + 0.03 * late(p), 1 - 0.04 * late(p)))
    # On land the bell lies on the flattened arms, and the clubs lie around them.
    flop, d = clips["flop"], DIAMETER
    flop.hold("arms", "scale", (1.05, 0.4, 1.05)).hold("arms", "position", (0, 0.19 * d, 0))
    flop.hold("bell", "position", (0, 0.15 * d, 0))
    for k in range(LOBES):
        flop.hold(f"club_{k}_0", "position", (0, (0.08 - CLUB_TOP) * d, 0))
    return clips


if __name__ == "__main__":
    jelly = build()
    jelly.write(*paint(jelly), movement(jelly))
