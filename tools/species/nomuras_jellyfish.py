"""Nomura's jellyfish (Nemopilema nomurai), a bell of 1 m and giants of 2 m: a thick, firm dome with a skin like fine sandpaper, peach
to greyish pink, glowing orange where the stomach lies and streaked with darker muscle towards its clear, lappeted rim, which
carries no tentacles. Below it hangs a huge shaggy bunch of eight arms: stout stems of brownish jelly, each with three
wings of orange-red frills, and between them countless hair-fine filaments that trail far behind.

    python tools/species/nomuras_jellyfish.py
"""
import math

import numpy as np

from jellykit import LOBES, Jelly, turned
from meshkit import Mesh, newell
from paintkit import cell_random, mix, noise, ramp, step

NAME, DIAMETER = "nomuras_jellyfish", 16.0
PROFILE = [(0.0, 0.52), (0.165, 0.485), (0.30, 0.40), (0.40, 0.275), (0.465, 0.13), (0.50, 0.0)]
PICTURE, DISC = (512, 512), (128, 128, 126)
LAPPETS = 80

# On the texture.
CORE = (258, 2, 84)
TRUNK, WREATH = (346, 2, 60, 40), (346, 44, 92, 32)
STEMS = [(410, 2, 48, 40), (460, 2, 48, 40)]
WINGS = [(258 + 42 * i, 90, 40, 128) for i in range(6)]
THREADS = [(2 + 44 * i, 258, 42, 150) for i in range(11)]
SHAG = [(2 + 60 * i, 412, 58, 96) for i in range(4)]

# An arm in shares of the diameter, measured down from the margin.
ARMS, ARM_RADIUS, ARM_TOP = 8, 0.205, 0.0
JOINTS = (0.0, 0.27, 0.60)
# It widens downwards: a face that looks down is drawn almost black in the game.
STEM = [(-0.02, 0.048), (0.27, 0.054), (0.47, 0.060)]
# The three wings: the way they point, 0 being outwards, and how far they reach at every depth. In its middle each is folded to
# one side and then to the other, so that no wing is a flat sheet.
LEVELS = (0.02, 0.15, 0.27, 0.42, 0.62)
REACH = (0.055, 0.150, 0.185, 0.175, 0.110)
DIRECTIONS = (0, 105, -105)


# Frills and filaments are seen from both sides, but lit from one, and what looks down is drawn almost black. So they look up, and
# rather outwards than inwards, as on land the outer side of an arm is the upper one.
LIT = np.array([0.0, 1.0, -0.3])


class Nomura(Jelly):
    def simple_bell(self):
        """From afar the dome keeps its curve, or it would end in a point."""
        far, wide = self.model.far["bell"], math.tau / 16
        far.faces.clear()
        for ring in range(self.hinge):
            for i in range(16):
                self._patch(far, ring, ring + 1, i * wide, (i + 1) * wide)
        for k in range(LOBES):
            azimuth, mesh = k * math.tau / LOBES, self.model.far[f"lobe_{k}"]
            pivot = self.axis(azimuth)
            mesh.faces.clear()
            for start in (azimuth - wide, azimuth):
                self._patch(mesh, self.hinge, self.hinge + 1, start, start + wide, lambda p, a=azimuth, at=pivot: at + turned(p - at, -a))

    def _ribbon(self, strip, joints, i):
        """As in the kit, but `bow` bends the strip sideways and outwards on its way, so that it does not hang like a stick."""
        made = super()._ribbon(strip, joints, i)
        if made is None:
            return None
        side, out, waves = strip["bow"]
        swings = [math.sin(waves * math.pi * -p[1] / joints[-1] / strip["end"]) * self.diameter for p in made[0]]
        return [p + (side * swing, 0, -out * swing) for p, swing in zip(made[0], swings)], made[1]

    def around(self, mesh, rings, box, sides, island):
        """A sleeve about the axis of the bell: `rings` lists radius and height. Two of its sides share the box between them."""
        x, y, width, high = box
        for i in range(sides):
            for j, (upper, lower) in enumerate(zip(rings, rings[1:])):
                last = len(rings) - 1
                corners = [(upper, i, j), (upper, i + 1, j), (lower, i + 1, j + 1), (lower, i, j + 1)]
                points = [turned((0, height, -radius), (n - 0.5) * math.tau / sides) * self.diameter for (radius, height), n, _ in corners]
                uvs = [(x + width * (i % 2 + n - i) / 2, y + high * v / last) for _, n, v in corners]
                mesh.add(points, uvs, inside=(0, (upper[1] + lower[1]) / 2 * self.diameter, 0), island=island)

    def arm(self, k):
        d = self.diameter
        chance = [cell_random(k, seed, 7) - 0.5 for seed in range(6)]
        long, thick = 1 + 0.22 * chance[0], 1 + 0.14 * chance[1]
        bones = self.chain(f"arm_{k}", 360 / ARMS * k, ARM_RADIUS, ARM_TOP, JOINTS, [])
        axis = np.array(self.model.bones[bones[0]].pivot, float)

        def place(side, out, depth):
            # Every arm leans outwards a little on its way down, and the upper joint is the same for all.
            depth = depth if depth <= JOINTS[1] else JOINTS[1] + (depth - JOINTS[1]) * long
            return axis + np.array([side + 0.12 * chance[2] * depth, -depth, -out - 0.10 * depth]) * d
        near, far = [self.model.mesh(bone) for bone in bones], self.model.far[bones[0]]
        for mesh, upper, lower in ((near[0], *STEM[:2]), (near[1], *STEM[1:])):
            self._stem(mesh, place, upper, lower, STEMS[k % 2])
        for number, direction in enumerate(DIRECTIONS):
            angle = math.radians(direction + 16 * chance[3 + number])
            box = WINGS[(k * 3 + number * 2 + k // 2) % 6]
            sign = 1 if (k + number) % 2 else -1
            for level in range(len(LEVELS) - 1):
                self._wing(near[level // 2], place, angle, (level, level + 1), box, sign, thick)
            for levels in ((0, 2), (2, 4)):
                self._wing(far, place, angle, levels, box, sign, thick, simple=True)

    @staticmethod
    def _stem(mesh, place, upper, lower, box):
        """Three-sided, with an edge below each wing."""
        x, y, width, high = box
        total = STEM[-1][0] - STEM[0][0]
        for i in range(3):
            corners = [(upper, i), (upper, i + 1), (lower, i + 1), (lower, i)]
            mesh.add([place(r * math.sin(n * math.tau / 3), r * math.cos(n * math.tau / 3), depth) for (depth, r), n in corners],
                     [(x + width * n / 3, y + high * (depth - STEM[0][0]) / total) for (depth, _), n in corners],
                     inside=place(0, 0, (upper[0] + lower[0]) / 2), island="stem")

    @staticmethod
    def _wing(mesh, place, angle, levels, box, sign, thick, simple=False):
        x, y, width, high = box
        along, across = np.array([math.sin(angle), math.cos(angle)]), np.array([math.cos(angle), -math.sin(angle)])

        def corner(share, level):
            fold = 0.0 if simple else sign * (1 if level % 2 else -1) * (0.045 if share == 0.55 else -0.030 if share == 1 else 0)
            off = along * (0.02 + REACH[level] * thick * share) + across * fold
            return place(*off, LEVELS[level]), (x + width * share, y + high * (LEVELS[level] - LEVELS[0]) / (LEVELS[-1] - LEVELS[0]))
        shares = (0.0, 1.0) if simple else (0.0, 0.55, 1.0)
        for inner, outer in zip(shares, shares[1:]):
            points, uvs = zip(*[corner(inner, levels[0]), corner(outer, levels[0]), corner(outer, levels[1]), corner(inner, levels[1])])
            mesh.add(points, uvs, outward=LIT, island="wing")


def build():
    jelly = Nomura(NAME, DIAMETER, PROFILE, PICTURE, DISC, lobes_from=4, sectors=24)
    jelly.close_hinges(0.006)
    jelly.simple_bell()
    core = dict(height=0.16, radius=0.30, box=CORE, dome=0.20)
    jelly.plate("core", **core)
    jelly.model.far["core"] = Mesh()
    # The arms are one stout pillar at their root, with a wreath of frills about it inside the bell.
    trunk = jelly.model.bone("trunk", "root", (0, 0, 0))
    jelly.around(trunk, [(0.17, 0.20), (0.25, -0.04), (0.19, -0.16), (0.0, -0.13)], TRUNK, 8, "trunk")
    jelly.around(trunk, [(0.20, 0.17), (0.31, 0.02)], WREATH, 8, "wreath")
    far = jelly.model.far["trunk"] = Mesh()
    jelly.around(far, [(0.17, 0.20), (0.25, -0.16)], TRUNK, 8, "trunk")
    for k in range(ARMS):
        jelly.arm(k)
    # Filaments grow between the frills: near the outside, bent round the mass, and in its middle, where the longest ones hang.
    layout = [(0.0, 0.05, 0, 0.62, 0.12), (0.05, -0.02, 55, 0.80, 0.05), (-0.04, -0.08, -50, 1.0, 0.0), (0.02, -0.13, 80, 0.90, -0.02),
              (-0.02, 0.10, 15, 0.50, 0.06)]
    for k in range(ARMS):
        strips = []
        for i, (side, out, turn, end, spread) in enumerate(layout):
            chance = [cell_random(k, i, seed) - 0.5 for seed in range(30, 35)]
            end = min(1.0, end * (1 + 0.3 * chance[0]))
            strips.append(dict(box=THREADS[(i * 3 + k * 5) % len(THREADS)], widths=(0.17, 0.27, 0.32, 0.30), side=side, out=out, turn=turn + 40 * chance[1],
                               spread=spread + 0.10 * chance[2], drift=0.22 * chance[3], end=end,
                               bow=(0.13 * chance[4] * end, 0.05, 1.0 + i % 2)))
        # A coat of hairs hangs over the frills and lies about the bunch.
        for i, side in enumerate((-0.10, 0.09)):
            chance = cell_random(k, i, 35) - 0.5
            strips.append(dict(box=SHAG[(k + 2 * i + k // 4) % 4], widths=(0.24, 0.30, 0.34, 0.34), side=side, out=0.085, turn=-60 * side / 0.2 + 20 * chance,
                               spread=0.06, end=0.44 + 0.08 * chance, bow=(0, 0.0, 1.0)))
        for bone in jelly.chain(f"threads_{k}", 22.5 + 45 * k, 0.21, 0.0, (0, 0.40, 0.90, 1.50), strips, far=2):
            for mesh in (jelly.model.mesh(bone), jelly.model.far[bone]):
                for face in mesh.faces:
                    if newell(face.points) @ LIT < 0:
                        face.points, face.uvs = face.points[::-1], face.uvs[::-1]
    return jelly


def paint(jelly):
    colour, alpha = jelly.canvas()
    paint_bell(jelly, colour, alpha)
    paint_core(jelly, colour, alpha)
    paint_trunk(jelly, colour, alpha)
    for number, box in enumerate(STEMS):
        paint_stem(jelly, colour, alpha, number, box)
    for number, box in enumerate(WINGS):
        paint_wing(jelly, colour, alpha, number, box)
    for number, box in enumerate(THREADS):
        paint_threads(colour, alpha, number, box)
    for number, box in enumerate(SHAG):
        paint_threads(colour, alpha, 20 + number, box, count=26, shortest=0.6, curl=16, pale=0.45)
    return colour, alpha


def paint_bell(jelly, colour, alpha):
    mask, t, a = jelly.disc_map()
    # The margin runs straight between two corners of the bell: `edge` is 1 all along it.
    half = math.pi / jelly.sectors
    edge = t * np.cos((a % (2 * half)) - half) / math.cos(half)
    x, y = t * np.sin(a) * jelly.disc[2] + 200, t * np.cos(a) * jelly.disc[2] + 200
    body = ramp(t, (0.0, 0.16, 0.34, 0.60, 0.80, 0.93, 1.0),
                [(255, 212, 168), (248, 190, 148), (234, 166, 136), (228, 156, 134), (250, 184, 162), (255, 206, 186), (255, 212, 196)])
    # Sixteen dark streaks of muscle, soft and of unequal length, shine through the lower half.
    number = np.floor(a * 16 / math.tau + 0.5)
    place = np.abs((a * 16 / math.tau + 0.5) % 1 - 0.5) * 2
    begins, ends = 0.42 + 0.10 * cell_random(number, 0, 3), 0.84 + 0.06 * cell_random(number, 0, 4)
    streak = step(0.30, 0.08, place + 0.10 * (noise(x / 7, y / 7, 9) - 0.5)) * step(begins, begins + 0.14, t) * step(ends + 0.04, ends - 0.08, t)
    body = mix(body, (176, 100, 98), 0.62 * streak)
    body = mix(body, (242, 190, 166), 0.30 * step(0.6, 1.0, place) * step(0.4, 0.6, t) * step(0.9, 0.75, t))
    # The skin is rough: grains of two texels, some of them raised and pale, over soft clouds.
    cloud = noise(x / 19, y / 19, 2) - 0.5
    grain = cell_random((x / 2).astype(int), (y / 2).astype(int), 6)
    body = body * (1 + 0.10 * cloud + 0.05 * (grain - 0.5))[..., None]
    body = mix(body, (255, 228, 204), 0.22 * (grain > 0.90))
    body = mix(body, (190, 122, 110), 0.22 * (grain < 0.09))
    veil = 240 - 14 * step(0.6, 0.8, t) - 30 * step(0.84, 0.96, t) + 14 * cloud + 16 * streak
    # Small round lappets with a somewhat darker edge.
    lappet = np.abs((a * LAPPETS / math.tau) % 1 - 0.5) * 2
    rows = (1 - edge) * jelly.disc[2]
    end = 3.4 * step(0.35, 1.0, lappet) ** 1.5
    dark = step(end + 3.2, end + 1.2, rows)
    body = mix(body, (182, 116, 104), 0.62 * dark)
    body = mix(body, (188, 124, 112), 0.40 * step(0.62, 1.0, lappet) * step(10, 6, rows))
    colour[mask], alpha[mask] = body[mask], np.where(rows < end, 0, np.maximum(veil, 214 * dark))[mask]


def paint_core(jelly, colour, alpha):
    """The stomach, seen from below."""
    at, u, v = jelly.box_map(CORE)
    x, z = 2 * u - 1, 2 * v - 1
    r, a = np.hypot(x, z), np.arctan2(x, -z)
    shade = ramp(r, (0.0, 0.5, 1.0), [(240, 156, 104), (222, 128, 88), (204, 122, 100)])
    fold = 0.5 + 0.5 * np.sin(16 * a + 3 * noise(r * 6, a * 2 + 20, 4))
    colour[at], alpha[at] = shade * (0.90 + 0.14 * fold)[..., None], np.where(r < 1.03, 235, 0)


def frills(x, y, seed):
    """Frilled tissue: a tangle of short curls that run down, light on their crests and deep red between them. 0 to 1."""
    bend = 5 * noise(x / 9, y / 13, seed) + 2.4 * noise(x / 4, y / 5, seed + 1)
    curl = 0.5 + 0.5 * np.sin((x + bend) * 1.35)
    lump = noise(x / 6, y / 8, seed + 2)
    return np.clip(0.18 + 0.36 * curl + 0.52 * (lump - 0.3) + 0.14 * (cell_random(x.astype(int), (y / 2).astype(int), seed + 3) - 0.5), 0, 1)


TISSUE = ((0.0, 0.25, 0.5, 0.75, 1.0), [(164, 60, 44), (206, 84, 54), (238, 114, 72), (252, 148, 100), (255, 190, 146)])


def paint_wing(jelly, colour, alpha, number, box):
    """Clear brownish jelly along the stem, then frills, and an edge that frays into hairs."""
    at, u, v = jelly.box_map(box)
    x, y, seed = u * box[2], v * box[3], 50 + 10 * number
    light = np.round(np.clip(frills(x, y, seed) - 0.10 * step(0.4, 0.0, u) + 0.12 * step(0.5, 1.0, u), 0, 1) * 9) / 9
    shade = ramp(light, *TISSUE)
    jelly_part = step(0.42, 0.14, u + 0.35 * (noise(x / 8, y / 10, seed + 4) - 0.5))
    shade = mix(shade, (248, 178, 140), 0.65 * jelly_part)
    # The outer edge is torn in lumps, the lower one hangs down in single hairs.
    reach = box[2] * (0.70 + 0.24 * noise(y / 9, 0 * x, seed + 5) + 0.16 * (cell_random((y / 2).astype(int), 0, seed + 6) - 0.5))
    hem = box[3] * (0.74 + 0.16 * noise(x / 6, 0 * y, seed + 7) + 0.14 * (cell_random(x.astype(int), 0, seed + 8) - 0.3))
    keep = (x < reach) & (y < hem)
    colour[at], alpha[at] = shade, np.where(keep, 244 - 30 * jelly_part - 24 * step(0.75, 1.0, v), 0)


def paint_stem(jelly, colour, alpha, number, box):
    at, u, v = jelly.box_map(box)
    x, y = u * box[2], v * box[3]
    seam = np.abs(3 * u - np.rint(3 * u)) * 2
    shade = mix(np.zeros((*u.shape, 3)) + (240, 150, 106), (255, 188, 144), step(0.3, 1.0, seam))
    shade = mix(shade, (212, 104, 70), step(0.62, 0.9, noise(x / 5, y / 6, 90 + number)) + 0.5 * step(0.3, 0.0, seam))
    # It ends in frills of its own.
    hem = box[3] * (0.80 + 0.2 * noise(x / 4, 0 * y, 94) - 0.12 * cell_random(x.astype(int), 0, 93))
    shade = mix(shade, (226, 100, 62), 0.8 * step(0.45, 0.75, v + 0.3 * (noise(x / 4, y / 4, 92) - 0.5)))
    colour[at], alpha[at] = shade, np.where(y < hem, 236, 0)


def paint_trunk(jelly, colour, alpha):
    at, u, v = jelly.box_map(TRUNK)
    furrow = np.abs(2 * u - np.rint(2 * u)) * 2
    colour[at], alpha[at] = mix(np.zeros((*u.shape, 3)) + (178, 98, 78), (222, 156, 126), step(0.0, 0.8, furrow)), 236
    at, u, v = jelly.box_map(WREATH)
    x, y = u * WREATH[2], v * WREATH[3]
    hem = WREATH[3] * (0.62 + 0.3 * noise(x / 6, 0 * y, 95) + 0.12 * cell_random(x.astype(int), 0, 96))
    colour[at], alpha[at] = ramp(np.round(frills(x, y, 97) * 9) / 9, *TISSUE), np.where(y < hem, 240, 0)


def paint_threads(colour, alpha, number, box, count=17, shortest=0.34, curl=9, pale=0.0):
    """Filaments, one texel wide: many short ones, few that reach the end. Red-brown where they leave the arms, paler below."""
    x, y, wide, high = box
    v = (np.arange(high) + 0.5) / high
    rows = np.arange(y, y + high)
    for i in range(count):
        chance = [cell_random(i, number, seed) for seed in range(60, 67)]
        length = 1.0 if i % 8 == number % 8 else shortest + (0.93 - shortest) * chance[0] ** 1.5
        course = (i + chance[5]) / count * wide + curl * step(0.0, 0.3, v) * (noise(v * (3 + 4 * chance[1]) + 5 * chance[3], 0 * v + 7 * i, number) - 0.5)
        tint = mix(np.array((246.0, 146.0, 104.0)), (255, 230, 206), np.maximum(chance[2], pale))
        shade = mix(np.broadcast_to((236.0, 114.0, 74.0), (high, 3)), tint, step(0.15 - pale / 3, 0.6 - pale, v))
        keep = v < length
        columns = x + np.clip(course.astype(int), 0, wide - 1)
        colour[rows[keep], columns[keep]] = shade[keep]
        alpha[rows[keep], columns[keep]] = (232 - 62 * v / length)[keep]


def clips(jelly):
    """A slow, heavy pulse. The arms are stiff and hardly bend, the filaments follow late and softly."""
    how = dict(period=2.5, squeeze=0.14, inwards=22, flare=1, shown=1.3)
    clips = jelly.animations(**how, sway=1.8, trail=4)
    soft = jelly.animations(**how, sway=5, trail=8)
    d = jelly.diameter
    for key, clip in clips.items():
        for bone in clip.bones:
            if bone.startswith("threads"):
                clip.bones[bone] = soft[key].bones[bone]
    flop = clips["flop"]
    flop.hold("trunk", "scale", (0.95, 0.35, 0.95)).hold("trunk", "position", (0, 0.05 * d, 0))
    for number, (name, (_, bones, _, length)) in enumerate(jelly.chains.items()):
        # On land the arms lie flat around the bell like the spokes of a wheel, the filaments between them.
        arm = name.startswith("arm")
        flop.hold(bones[0], "rotation", (-87, 12 * math.sin(2.4 * number), 0))
        flop.hold(bones[0], "position", (0, (0.01 if arm else 0.0) * d, 0))
        flop.hold(bones[0], "scale", (1, 1.0 if arm else 0.62, 0.32 if arm else 0.15))
        for bone in bones[1:]:
            flop.hold(bone, "rotation", (0, 0, 12 * math.sin(1.7 * number)))
    return clips


if __name__ == "__main__":
    nomura = build()
    nomura.write(*paint(nomura), clips(nomura))
