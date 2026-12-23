"""Barrel jellyfish (Rhizostoma pulmo), a bell of 40 cm: a firm, high, milky dome whose margin carries some eighty lappets with a deep
violet edge and not one tentacle. Below it hangs a heavy bunch of eight arms: fused and smooth at the root, then swollen with
frilled tissue under a net of white, violet at its upper tips, and each ending in a clear, smooth, three-sided club.

    python tools/species/barrel_jellyfish.py
"""
import math

import numpy as np

from jellykit import LOBES, Jelly, turned
from paintkit import cell_random, mix, noise, step

NAME, DIAMETER = "barrel_jellyfish", 6.4
# The bell is widest well above its margin, which bends in again.
PROFILE = [(0.0, 0.56), (0.17, 0.53), (0.32, 0.45), (0.44, 0.31), (0.50, 0.14), (0.462, 0.0)]
LAPPETS = 80

# On the texture. Two arms next to each other look different.
FLESH = [(188, 2, 64, 80), (254, 2, 64, 80)]
FRILL, CLUB = [(188, 86, 10, 80), (200, 86, 10, 80)], (212, 86, 36, 56)
TRUNK, WREATH = (252, 86, 44, 38), (252, 128, 64, 22)

# An arm in shares of the diameter, measured from the margin down. Its flesh is a pile of four swellings, each of which widens
# downwards and hangs over the one below, as frilled tissue does. So no outer face looks down, where the game would draw it dark grey.
# It is thickest from a third of the way down, and every second arm swells at other
# heights than its neighbours, so that the eight lock into one mass. Each swelling: its upper and its lower rim, given as depth,
# half the width and bulge outwards. The first two belong to the first bone, the others to the second.
ARMS, ARM_RADIUS, ARM_TOP = 8, 0.275, -0.06
JOINTS = (0.0, 0.36, 0.74, 1.02, 1.24)
SWELLINGS = [
    [((0.06, 0.074, 0.040), (0.28, 0.130, 0.128)), ((0.21, 0.092, 0.082), (0.47, 0.146, 0.154)),
     ((0.41, 0.092, 0.080), (0.67, 0.138, 0.150)), ((0.62, 0.072, 0.060), (0.89, 0.108, 0.126))],
    [((0.06, 0.074, 0.040), (0.23, 0.120, 0.112)), ((0.16, 0.088, 0.074), (0.40, 0.144, 0.148)),
     ((0.34, 0.096, 0.084), (0.59, 0.144, 0.154)), ((0.53, 0.078, 0.066), (0.87, 0.114, 0.134))]]
FROM_AFAR = [((0.06, 0.080, 0.045), (0.36, 0.130, 0.130)), ((0.30, 0.092, 0.070), (0.88, 0.126, 0.150))]
INNER = (0.05, 0.12, 0.05)  # how far it reaches towards the middle of the bunch: at its top, at the joint and at its end
FLESH_ENDS = (0.06, 0.88)
# The points around the outside: place on the texture, share of half the width and of the bulge outwards.
AROUND = [(0.16, -1, 0), (0.33, -0.68, 0.72), (0.5, 0, 1), (0.67, 0.68, 0.72), (0.84, 1, 0)]
# The club, three-sided: depth and radius. It begins inside the flesh, and swells once more before its tip.
CLUB_UPPER, CLUB_LOWER = [(0.78, 0.040), (1.09, 0.046)], [(1.08, 0.043), (1.24, 0.056), (1.31, 0.016)]


class Barrel(Jelly):
    def _bell(self):
        """The bell with its edges where the lobes have theirs: with two faces to a lobe those of the kit lie between them.
        The middle of a lobe reaches a little up over the bell, so that no slit opens there when it swings in."""
        super()._bell()
        # From afar it keeps all its rings: with fewer the dome ends in a point.
        for mesh, sectors, start in ((self.model.mesh("bell"), self.sectors, 0.0), (self.model.far["bell"], LOBES, 0.5)):
            mesh.faces.clear()
            step = math.tau / sectors
            for ring in range(self.hinge):
                for i in range(sectors):
                    self._patch(mesh, ring, ring + 1, (i + start) * step, (i + start + 1) * step)
        # A point of the frame between two corners of the lobe lies outside of its hinge, and sinks when the lobe swings in.
        # Raised, it swings outwards in turn, so it begins further inside than the bell there.
        share, hinge = 0.11, self.hinge
        rise = share * (self.rings[hinge - 1] - self.rings[hinge])
        shift = share * (self.way[hinge] - self.way[hinge - 1]) / self.way[hinge]
        middle = np.array(self.disc[:2])
        for k in range(LOBES):
            for face in self.model.mesh(f"lobe_{k}").faces:
                for n, (x, y, z) in enumerate(face.points):
                    if abs(y - self.rings[hinge, 1]) < 1e-6 and abs(x - self.axis(k * math.tau / LOBES)[0]) < 1e-6:
                        face.points[n] = (x, y + rise[1], z - 4.5 * rise[0])
                        face.uvs[n] = tuple(middle + (1 - shift) * (np.array(face.uvs[n]) - middle))

    def around(self, mesh, rings, box, sides, island):
        """A sleeve about the axis of the bell: `rings` lists radius and height. Two of its sides share the box between them."""
        x, y, width, high = box
        way = np.concatenate([[0.0], np.cumsum([math.dist(a, b) for a, b in zip(rings, rings[1:])])])
        way /= way[-1]
        for i in range(sides):
            for j, (upper, lower) in enumerate(zip(rings, rings[1:])):
                corners = [(upper, i, way[j]), (upper, i + 1, way[j]), (lower, i + 1, way[j + 1]), (lower, i, way[j + 1])]
                points = [turned((0, height, -radius), (n - 0.5) * math.tau / sides) * self.diameter for (radius, height), n, _ in corners]
                uvs = [(x + width * (i % 2 + n - i) / 2, y + high * v) for _, n, v in corners]
                middle = (0, (upper[1] + lower[1]) / 2 * self.diameter, 0)
                mesh.add(points, uvs, inside=middle, island=island)

    def arm(self, k):
        name, long = f"arm_{k}", (1.03, 0.97, 1.0, 0.95)[k * 3 % 4]
        bones = self.chain(name, 360 / ARMS * k, ARM_RADIUS, ARM_TOP, [j * long for j in JOINTS], [])
        axis = np.array(self.model.bones[bones[0]].pivot) - (0, ARM_TOP * self.diameter, 0)
        # Each club goes its own way.
        lean = lambda depth: max(0.0, depth - 0.7) * np.array([0.16 * math.sin(2.1 * k), 0.0, -0.10])
        place = lambda side, out, depth: axis + (np.array([side, -depth * long, -out]) + lean(depth)) * self.diameter
        near, far = [self.model.mesh(bone) for bone in bones], self.model.far[bones[0]]
        # No two are equally thick, equally long or equally far out.
        thick, out, stretch = 0.95 + 0.12 * cell_random(k, 0, 5), 0.02 * (k % 2) - 0.01, 0.88 + 0.18 * cell_random(k, 1, 11)
        body = lambda side, bulge, depth: place(side * thick, bulge * thick + out, depth + (stretch - 1) * max(0.0, depth - 0.42))
        flesh, frill, swellings = FLESH[k % 2], FRILL[k % 2], SWELLINGS[k % 2]
        for n, rims in enumerate(swellings):
            self._swelling(near[n // 2], body, rims, flesh, n, AROUND)
            for foot in (2,) if n in (0, 3) else (2, 1 if (n + k) % 2 else 3):
                self._frill(near[n // 2], body, rims, frill, n, AROUND[foot])
        for mesh, first, last, inner in ((near[0], swellings[0], swellings[1], INNER[:2]), (near[1], swellings[2], swellings[3], INNER[1:])):
            self._back(mesh, body, first[0], last[1], inner, flesh)
        for rims, n in zip(FROM_AFAR, (0, 3)):
            self._swelling(far, body, rims, flesh, n, AROUND[::2])
        self._back(far, body, swellings[0][0], swellings[3][1], INNER[::2], flesh)
        self._club(near[2], place, CLUB_UPPER)
        self._club(near[3], place, CLUB_LOWER)
        self._club(far, place, [CLUB_UPPER[0], CLUB_LOWER[-1]])

    @staticmethod
    def _down(depth, box):
        return box[1] + box[3] * (depth - FLESH_ENDS[0]) / (FLESH_ENDS[1] - FLESH_ENDS[0])

    @staticmethod
    def _swelling(mesh, place, rims, box, number, around):
        """The outside of a swelling, which shows a quarter of the box of its own."""
        middle = place(0, 0, (rims[0][0] + rims[1][0]) / 2)
        for left, right in zip(around, around[1:]):
            points, uvs = [], []
            for low, (u, side, outwards) in ((0, left), (0, right), (1, right), (1, left)):
                depth, wide, outer = rims[low]
                points.append(place(side * wide, outwards * outer, depth))
                uvs.append((box[0] + box[2] * u, box[1] + box[3] * (number + low) / len(SWELLINGS[0])))
            mesh.add(points, uvs, inside=middle, island="flesh")

    def _back(self, mesh, place, upper, lower, inner, box):
        """The side towards the middle of the bunch: a wedge."""
        middle = place(0, 0, (upper[0] + lower[0]) / 2)
        for side, edge, rim in ((-1, 0.0, AROUND[0][0]), (1, 1.0, AROUND[-1][0])):
            points = [place(0, -inner[0], upper[0]), place(side * upper[1], 0, upper[0]), place(side * lower[1], 0, lower[0]), place(0, -inner[1], lower[0])]
            uvs = [(box[0] + box[2] * u, self._down(depth, box)) for u, depth in ((edge, upper[0]), (rim, upper[0]), (rim, lower[0]), (edge, lower[0]))]
            mesh.add(points, uvs, inside=middle, island="flesh")

    @staticmethod
    def _frill(mesh, place, rims, box, number, foot):
        """A curtain that stands off one edge and makes the outline ragged."""
        _, side, outwards = foot
        away = np.array([side, outwards]) / math.hypot(side, outwards)
        points, uvs = [], []
        for low, off, u in ((0, -0.02, 0), (0, 0.04, 1), (1, 0.04, 1), (1, -0.02, 0)):
            depth, wide, outer = rims[low]
            points.append(place(*(np.array([side * wide, outwards * outer]) + away * off), depth))
            uvs.append((box[0] + box[2] * u, box[1] + box[3] * (number + low) / len(SWELLINGS[0])))
        mesh.add(points, uvs, outward=(0, 1, 0), island="frill")

    def _club(self, mesh, place, levels):
        x, y, width, high = CLUB
        first, last = CLUB_UPPER[0][0], CLUB_LOWER[-1][0]
        for upper, lower in zip(levels, levels[1:]):
            for i in range(3):
                corners = [(upper, i), (upper, i + 1), (lower, i + 1), (lower, i)]
                mesh.add([place(r * math.sin(n * math.tau / 3), r * math.cos(n * math.tau / 3), depth) for (depth, r), n in corners],
                         [(x + width * n / 3, y + high * (depth - first) / (last - first)) for (depth, _), n in corners],
                         inside=place(0, 0, (upper[0] + lower[0]) / 2), island="club")


def build():
    jelly = Barrel(NAME, DIAMETER, PROFILE, (320, 192), (93, 96, 91), lobes_from=4)
    trunk = jelly.model.bone("trunk", "root", (0, 0, 0))
    jelly.around(trunk, [(0.20, 0.20), (0.20, -0.04), (0.275, -0.20), (0.0, -0.17)], TRUNK, 8, "trunk")
    # The shoulder frills: a wreath about the root of the arms, hidden in the bell
    # from the side: it must not hang below the margin when the bell draws together, or it looks like tentacles.
    jelly.around(trunk, [(0.20, 0.18), (0.28, 0.13), (0.27, 0.045)], WREATH, 8, "wreath")
    far = jelly.model.far["trunk"] = type(trunk)()
    jelly.around(far, [(0.20, 0.10), (0.275, -0.20)], TRUNK, 8, "trunk")
    for k in range(ARMS):
        jelly.arm(k)
    return jelly


def lumps(x, y, size, seed):
    """Round lumps of tissue: how far each point is from the middle of the nearest, in shares of their size, and a random number
    for that lump."""
    ix, iy = np.floor(x / size), np.floor(y / size)
    nearest, lump = np.full(x.shape, 9.0), np.zeros(x.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = ix + dx, iy + dy
            away = np.hypot(cx + 0.1 + 0.8 * cell_random(cx, cy, seed) - x / size, cy + 0.1 + 0.8 * cell_random(cx, cy, seed + 1) - y / size)
            lump = np.where(away < nearest, cell_random(cx, cy, seed + 2), lump)
            nearest = np.minimum(nearest, away)
    return nearest, lump


def tissue(x, y, down, seed):
    """Colour of the frilled tissue: swollen milky lumps, a breath of lilac above and of pink below. The white threads fill what
    the round meshes leave."""
    swelling, lump = lumps(x, y, 10.0, seed)
    mesh, _ = lumps(x + noise(x / 3, y / 3, seed + 7), y + noise(x / 3, y / 3, seed + 8), 4.2, seed + 5)
    base = mix(np.zeros((*x.shape, 3)) + (226, 218, 255), (250, 230, 250), step(0.1, 0.7, down))
    base = base * (1.01 - 0.09 * step(0.35, 0.8, swelling) - 0.04 * lump)[..., None]
    base = mix(base, (206, 192, 244), 0.5 * step(0.52, 0.2, mesh))
    return mix(base, (255, 251, 255), step(0.42, 0.68, mesh) * (0.75 + 0.25 * noise(x / 6, y / 6, seed + 3)))


def scallops(x, pitch, size, seed):
    """The outline of a row of round lumps of unequal size: how far they stand out at each place, 0 to `size`."""
    out = np.zeros(x.shape)
    for n in range(-1, int(x.max() / pitch) + 2):
        middle, radius = pitch * (n + 0.6 * cell_random(n, 0, seed)), size * (0.55 + 0.45 * cell_random(n, 1, seed))
        out = np.maximum(out, np.sqrt(np.maximum(radius ** 2 - (x - middle) ** 2, 0)))
    return out


VIOLET = (66, 46, 158)


def paint(jelly):
    colour, alpha = jelly.canvas()
    paint_bell(jelly, colour, alpha)
    for box, frill, seed in zip(FLESH, FRILL, (3, 40)):
        at, u, v = jelly.box_map(box)
        x, y = u * box[2], v * box[3]
        # Lilac in the clefts, where the arms press against each other, and in the shade of the swelling above.
        part = v * len(SWELLINGS[0]) % 1
        outside = (u > AROUND[0][0]) & (u < AROUND[-1][0])
        shade = mix(tissue(x, y, v, seed), (212, 204, 246), 0.6 * step(0.24, 0.10, np.minimum(u, 1 - u)))
        shade = mix(shade, (204, 194, 246), 0.5 * step(0.65, 0.2, part) * outside)
        # Every swelling ends in a row of round lumps.
        y_part, high = part * box[3] / 4, box[3] / 4
        hem = high - 4 + scallops(x, 5.5, 4.0, (y / high).astype(int) + seed)
        # The tissue begins in points, the highest on the edges.
        valley = np.min([np.abs(u - point[0]) for point in AROUND], axis=0) / 0.085
        peak = 7 * np.minimum(valley, 1) + 4 * cell_random((x / 2).astype(int), 0, seed)
        first = v < 0.25
        shade = mix(shade, VIOLET, step(6, 1, y - peak - 3 * cell_random((x / 2).astype(int), 2, seed)) * 0.9 * first)
        shown = np.where(outside, (y_part < hem) & (~first | (y > peak)), y > peak)
        colour[at], alpha[at] = shade, np.where(shown, 240, 0)

        at, u, v = jelly.box_map(frill)
        x, y = u * frill[2], v * frill[3]
        # Its rim is a row of round lumps of unequal size.
        # On every swelling it is a round lobe with lumps of its own.
        part = v * len(SWELLINGS[0]) % 1
        reach = (3.5 + scallops(y, 5.4, 6.5, seed + 30)) * np.sqrt(np.sin(math.pi * np.clip(1.1 * part - 0.05, 0, 1)))
        shade = tissue(x, y, v, seed + 9)
        colour[at], alpha[at] = mix(shade, VIOLET, step(12, 7, y) * 0.9), np.where(x < reach, 225, 0) 

    # The clubs: clear jelly with pale seams along its three edges and a violet breath towards the tip.
    at, u, v = jelly.box_map(CLUB)
    seam = np.abs(3 * u - np.rint(3 * u)) * 2
    shade = mix(np.zeros((*u.shape, 3)) + (206, 216, 250), (244, 248, 255), step(0.45, 0.1, seam))
    middle = step(0.72, 0.95, seam) * step(0.25, 0.5, v)
    colour[at] = mix(mix(shade, (118, 104, 196), 0.55 * middle), (84, 66, 172), 0.8 * step(0.86, 0.97, v))
    alpha[at] = 138 + 50 * step(0.45, 0.1, seam) + 30 * middle + 50 * step(0.84, 0.95, v)

    # The fused root of the arms, smooth and pale, with furrows between the arms.
    at, u, v = jelly.box_map(TRUNK)
    furrow = np.abs(2 * u - np.rint(2 * u)) * 2
    colour[at] = mix(np.zeros((*u.shape, 3)) + (166, 178, 232), (216, 222, 248), step(0.0, 0.8, furrow))
    alpha[at] = 205
    at, u, v = jelly.box_map(WREATH)
    x, y = u * WREATH[2], v * WREATH[3]
    hem = WREATH[3] - 1 - 6 * np.abs(np.sin(x * math.pi / 8)) ** 2 * (0.5 + 0.5 * cell_random((x / 8).astype(int), 0, 5))
    colour[at], alpha[at] = tissue(x, y, 0 * v, 21), np.where(y < hem, 220, 0)
    return colour, alpha


def paint_bell(jelly, colour, alpha):
    mask, t, a = jelly.disc_map()
    # The margin runs straight between two corners of the bell: `edge` is 1 all along it.
    half = math.pi / jelly.sectors
    edge = t * np.cos((a % (2 * half)) - half) / math.cos(half)
    body = mix(np.zeros(colour.shape) + (236, 239, 248), (222, 228, 246), step(0.15, 0.6, t))
    body = mix(body, (196, 208, 248), step(0.6, 0.92, t))
    # The jelly is not quite even: clouds within, fine grain on the skin, faint furrows down to the margin.
    x, y = t * np.sin(a), t * np.cos(a)
    cloud = noise(x * 5 + 20, y * 5 + 20, 2) - 0.5
    grain = cell_random((x * jelly.disc[2] + 200).astype(int), (y * jelly.disc[2] + 200).astype(int), 6) - 0.5
    furrow = step(0.35, 0.0, np.abs(np.sin(LOBES * 2 * a))) * step(0.66, 0.90, t)
    body = body * (1 + 0.06 * cloud + 0.025 * grain - 0.07 * furrow)[..., None]
    veil = 226 - 34 * step(0.62, 0.92, t) + 24 * cloud

    # Lappets: round at the end, each with a dark edge.
    place = np.abs((a * LAPPETS / math.tau) % 1 - 0.5) * 2
    rows = (1 - edge) * jelly.disc[2]
    end = 2.2 * step(0.45, 1.0, place)
    dark = step(6.0, 5.0, rows + 1.4 * place) * step(1.0, 0.7, place)
    body = mix(body, (222, 230, 250), 0.5 * step(9, 7, rows))
    body = mix(body, mix(np.zeros(colour.shape) + (52, 36, 146), (84, 66, 190), step(2, 5, rows)), dark)
    veil = np.where(rows < end, 0, veil + (246 - veil) * dark)
    colour[mask], alpha[mask] = body[mask], veil[mask]


def clips(jelly):
    """The arms are stiff and heavy: they hang together and hardly bend. On land they fall to one side, as those of stranded ones."""
    clips = jelly.animations(period=2.0, squeeze=0.15, inwards=42, flare=3, sway=1.6, trail=4, shown=1.35)
    flop, d = clips["flop"], jelly.diameter
    flop.hold("trunk", "scale", (0.9, 0.3, 0.9)).hold("trunk", "position", (0, 0.08 * d, 0))
    for k in range(ARMS):
        azimuth, bones, _, _ = jelly.chains[f"arm_{k}"]
        # From left to right each arm keeps its place, and the fan opens towards +Z.
        side = math.sin(math.radians(azimuth))
        front = math.cos(math.radians(azimuth)) > 0
        fan = 180 - 58 * side - (9 if front else -9)
        flop.hold(bones[0], "rotation", (-86, (fan - azimuth + 180) % 360 - 180, 0))
        flop.hold(bones[0], "position", (0, ((0.125 if front else 0.09) - ARM_TOP) * d, 0))
        flop.hold(bones[0], "scale", (1.1, 0.85, 0.6))
        for bone in bones[1:]:
            flop.hold(bone, "rotation", (0, 0, 7 * math.sin(2.4 * k)))
    return clips


if __name__ == "__main__":
    barrel = build()
    barrel.write(*paint(barrel), clips(barrel))
