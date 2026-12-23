"""Lion's mane jellyfish (Cyanea capillata), a bell of 50 cm and giants of more than 2 m: a flat saucer, thick in the middle, whose
thin margin is cut into eight lobes, each notched once more. The orange to red-brown stomach and muscles shine through milky
jelly. Below hang four oral arms, folded over and over into one dense dark mass, and eight clusters of hair-fine tentacles that
start well inside the margin and trail far behind.

    python tools/species/lions_mane_jellyfish.py
"""
import math

import numpy as np

from jellykit import LOBES, Jelly
from meshkit import Mesh
from paintkit import cell_random, mix, noise, ramp, step

NAME, DIAMETER = "lions_mane_jellyfish", 8.0
PROFILE = [(0.0, 0.30), (0.15, 0.285), (0.27, 0.235), (0.365, 0.16), (0.45, 0.075), (0.50, 0.0)]
PICTURE, DISC = (340, 512), (102, 102, 100)
CORE = (254, 208, 84)
FLOUNCES = [(206, 2 + 51 * i, 128, 49) for i in range(4)]
THREADS = [(2 + 42 * i, 208, 40, 300) for i in range(6)]

LAP = 0.2  # units by which the pieces of a tentacle overlap at a joint
FOLDS = 8  # faces of one oral arm around the animal
# Tiers of an oral arm: where they begin and end below the bell, and how wide they are there.
TIERS = [(-0.12, 0.19, 0.15, 0.27), (0.06, 0.45, 0.17, 0.37), (0.28, 0.74, 0.20, 0.40), (0.52, 1.02, 0.17, 0.31)]


class Mane(Jelly):
    """A jellyfish with a scalloped bell, folded arms and curved tentacles."""

    def radius(self, ring, azimuth):
        if ring == self.hinge:
            # An octagon: each lobe swings about a straight edge, so that no gap opens there however far it swings.
            from_middle = (azimuth + math.pi / LOBES) % (math.tau / LOBES) - math.pi / LOBES
            return self.rings[ring, 0] * 0.965 / math.cos(from_middle)
        # Each lobe is two pillows side by side, and between them the surface sinks in, more so towards the margin.
        sunk = (0, 0, 0.012, 0.03, 0.045, 0.05)[ring]
        return self.rings[ring, 0] * (1 - sunk * math.cos(LOBES * azimuth) ** 2)

    def axis(self, azimuth):
        return self.point(self.hinge, azimuth)

    def _bell(self):
        each = 4
        last, wide = len(self.rings) - 1, math.tau / LOBES
        near, far = self.model.mesh("bell"), Mesh()
        self.model.far["bell"] = far
        for i in range(each * LOBES):
            for ring in range(self.hinge):
                self._patch(near, ring, ring + 1, i * wide / each, (i + 1) * wide / each)
        for i in range(2 * LOBES):
            for ring, below in ((0, 2), (2, self.hinge)):
                self._patch(far, ring, below, i * wide / 2, (i + 1) * wide / 2)
        for k in range(LOBES):
            azimuth, name = k * wide, f"lobe_{k}"
            pivot = self.axis(azimuth)
            mesh, simple = self.model.bone(name, "bell", pivot), Mesh()
            self.model.far[name], self.rest[name] = simple, math.degrees(azimuth)

            def frame(p, a=azimuth, at=pivot):
                x, y, z = p - at
                return at + (x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a))
            for i in range(each):
                start = azimuth + (i / each - 0.5) * wide
                for ring in range(self.hinge, last):
                    self._patch(mesh, ring, ring + 1, start, start + wide / each, frame)
            for start in (azimuth - wide / 2, azimuth):
                self._patch(simple, self.hinge, last, start, start + wide / 2, frame)

    def curtain(self, name, number):
        """One oral arm: a quarter of the mass, pleated around the axis of the animal. Every tier flares out of the one above and
        ends in a ragged frill, so that the outline is torn from every side."""
        d, bones = self.diameter, [f"{name}_0", f"{name}_1"]
        for i, bone in enumerate(bones):
            mesh = self.model.bone(bone, bones[0] if i else "root", (0, (0.12, -0.36)[i] * d, 0))
            simple = self.model.far[bone] = Mesh()
            for tier in (2 * i, 2 * i + 1):
                x, y, wide, high = FLOUNCES[tier]

                def corner(j, below):
                    top, bottom, narrow, broad = TIERS[tier]
                    chance = cell_random(j, tier, number) - 0.5
                    angle = math.radians(116) * (j / FOLDS - 0.5) + 0.10 * chance
                    r = (broad if below else narrow) * (1.0 if j % 2 else 0.66) * (1 + 0.5 * chance)
                    # No two arms and folds end at the same height, or the mass would look like a skirt in layers.
                    uneven = 0.16 * (cell_random(number, tier, 8) - 0.5) + 0.24 * (cell_random(j, tier, 9 + number) - 0.5)
                    fall = bottom + uneven if below else top
                    share = j / FOLDS if number % 2 else 1 - j / FOLDS
                    return np.array([r * math.sin(angle), -fall, -r * math.cos(angle)]) * d, (x + wide * share, y + high * below)

                def fold(target, a, b):
                    points, uvs = zip(corner(a, 0), corner(b, 0), corner(b, 1), corner(a, 1))
                    target.add(points, uvs, inside=(0, np.mean([p[1] for p in points]), 0), island=name)
                for j in range(FOLDS):
                    fold(mesh, j, j + 1)
                for a, b in ((0, 3), (3, 5), (5, 8)):
                    fold(simple, a, b)
        self.rest[bones[0]] = 45.0 + 90.0 * number
        self.chains[name] = (45.0 + 90.0 * number, bones, "root", TIERS[-1][1] * d)

    def _ribbon(self, strip, joints, i):
        """As in the kit, but `bow` bends the strip sideways and outwards on its way, so that it does not hang like a stick."""
        made = super()._ribbon(strip, joints, i)
        if made is None:
            return None
        points, uvs = made
        side, out, waves = strip["bow"]
        curved = []
        for p in points:
            share = -p[1] / joints[-1] / strip["end"]
            swing = math.sin(waves * math.pi * share) * self.diameter
            curved.append(p + (side * swing, 0, -out * swing))
        if i:
            # A strip beside its joint would come apart from the piece above when it bends, so it begins a little higher.
            lap = LAP / math.dist(curved[0], curved[3])
            for upper, lower in ((0, 3), (1, 2)):
                curved[upper] = curved[upper] + lap * (curved[upper] - curved[lower])
                uvs[upper] = tuple(a + lap * (a - b) for a, b in zip(uvs[upper], uvs[lower]))
        return curved, uvs


def build():
    jelly = Mane(NAME, DIAMETER, PROFILE, PICTURE, DISC, lobes_from=3)
    core = dict(height=0.09, radius=0.285, box=CORE, dome=0.125)
    jelly.plate("core", **core)
    simple = jelly.model.mesh("core")
    jelly.plate("core", **core, sides=16)
    jelly.model.far["core"] = simple
    for k in range(4):
        jelly.curtain(f"arm_{k}", k)
    # The clusters are horseshoes and lie before the clefts between the lobes. They are narrow above, so that the arms show
    # between them, and fan out below.
    horseshoe = [(-0.035, 0.03, 50, 0.30, 0.20), (0.0, 0.0, 0, 1.0, 0.13), (0.035, 0.03, -50, 0.50, 0.18), (-0.02, 0.0, 20, 0.72, 0.17),
                 (0.02, 0.02, -20, 0.21, 0.12), (0.0, 0.03, 80, 0.86, 0.15)]
    for k in range(8):
        strips = []
        for i, (side, out, turn, end, spread) in enumerate(horseshoe):
            chance = [cell_random(k, i, seed) - 0.5 for seed in range(5)]
            end = min(1.0, end * (1 + 0.4 * chance[0]))
            strips.append(dict(box=THREADS[(i + k * 5) % 6], widths=(0.06, 0.10, 0.17, 0.25, 0.30, 0.26), side=side, out=out, turn=turn + 40 * chance[1],
                               spread=spread + 0.5 * end * (chance[2] + 0.5), drift=0.9 * end * chance[3], end=end,
                               bow=(0.36 * chance[4] * (0.5 + end), 0.07, 1.0 + i % 2)))
        jelly.chain(f"mane_{k}", 22.5 + 45 * k, 0.275, 0.11, (0, 0.40, 1.0, 1.85, 3.1, 5.10), strips, far=1)
        # They grow on the underside of the bell and are drawn inwards with it.
        jelly.model.bones[f"mane_{k}_0"].parent = "bell"
    return jelly


def outline(a):
    """How far the bell reaches at an azimuth: eight lobes with deep clefts between them and a shallow notch in each."""
    u = np.abs((a * LOBES / math.tau + 0.5) % 1.0 * 2 - 1)
    return 1 - 0.27 * step(0.30, 1.0, u) ** 2.4 - 0.045 * step(0.26, 0.0, u) ** 1.6


def paint(jelly):
    colour, alpha = jelly.canvas()
    paint_bell(jelly, colour, alpha)
    paint_core(jelly, colour, alpha)
    for tier, box in enumerate(FLOUNCES):
        paint_flounce(jelly, colour, alpha, tier, box)
    for number, box in enumerate(THREADS):
        paint_threads(jelly, colour, alpha, number, box)
    return colour, alpha


def paint_bell(jelly, colour, alpha):
    mask, t, a = jelly.disc_map()
    edge = outline(a)
    to_edge = t / edge
    # Sixteen fields of muscle with pale walls between them end in points; beyond them the margin is clear.
    wall = np.abs(np.sin(8 * a))
    grain = noise(a * 26 + 90, t * 5, 4) - 0.5
    reach = 0.55 + 0.19 * wall + 0.08 * (noise(a * 9 + 40, 0 * t) - 0.5)
    field = step(0.30, 0.38, t) * step(reach + 0.07, reach - 0.07, t) * step(0.06, 0.40, wall * t)
    warm = step(reach + 0.16, reach - 0.12, t)
    body = mix(np.broadcast_to((222.0, 226.0, 232.0), colour.shape), (244, 190, 142), warm)
    # The jelly is thick in the middle and glows with what lies below it.
    body = mix(body, (240, 152, 92), step(0.45, 0.2, t))
    body = mix(body, (184, 80, 42), field * (0.72 + 0.5 * grain))
    ring = step(0.022, 0.008, np.abs(t - 0.335))
    body = mix(body, (176, 84, 52), 0.5 * ring)
    # Fine canals run out into the lobes.
    canal = step(0.75, 0.95, np.abs(np.sin(28 * a + 1.5 * np.sin(11 * t)))) * step(0.60, 0.75, t)
    rim = step(0.945, 0.97, to_edge)
    colour[mask] = mix(body, (250, 248, 246), np.maximum(0.8 * rim, 0.5 * canal))[mask]
    veil = 84 + 40 * step(0.5, 0.0, t) + 84 * field * (1 + grain) + 30 * warm * step(0.2, 0.5, t) + 30 * ring + 26 * canal + 20 * step(0.8, 0.95, to_edge) + 74 * rim
    alpha[mask] = np.where(to_edge <= 1.0, veil, 0)[mask]


def paint_core(jelly, colour, alpha):
    """Stomach and ring muscle as they shine through: a glowing disc, around it dark fields that fade outwards."""
    at, u, v = jelly.box_map(CORE)
    x, z = 2 * u - 1, 2 * v - 1
    r, a = np.hypot(x, z), np.arctan2(x, -z)
    wall = np.abs(np.sin(8 * a))
    grain = noise(x * 11, z * 11, 5) - 0.5
    shade = ramp(r, (0.0, 0.38, 0.46, 0.75, 1.0), [(226, 126, 66), (208, 98, 50), (150, 52, 30), (164, 62, 36), (184, 84, 52)])
    shade = mix(shade, (240, 172, 116), step(0.34, 0.10, wall) * step(0.42, 0.52, r) * 0.75)
    colour[at] = np.clip(shade * (1 + 0.35 * grain[..., None]), 0, 255)
    alpha[at] = np.where(r < 1.02, 226 - 60 * step(0.75, 1.0, r), 0)


def paint_flounce(jelly, colour, alpha, tier, box):
    """One tier of an oral arm: folds that hang down and end in a frill, dark where they come out from under the tier above."""
    at, u, v = jelly.box_map(box)
    crease = np.abs((u * FOLDS + 1) % 2 - 1)  # 1 on the outer folds, 0 on the inner ones
    waver = u * 30 + 2.2 * noise(u * 7, v * 5, tier)
    pleat = 0.5 + 0.5 * np.sin(waver * 2.1)
    curl = noise(u * 34, v * 13 + 3 * pleat, 20 + tier)
    column, row = (u * box[2]).astype(int), (v * box[3]).astype(int)
    hem = 0.58 + 0.36 * noise(u * 11, 0 * v, 30 + tier) + 0.12 * (cell_random(column // 2, 0, 40 + tier) - 0.2)
    light = 0.24 + 0.16 * v + 0.18 * crease + 0.62 * (curl - 0.5) + 0.20 * (pleat - 0.5) + 0.24 * step(0.10, 0.01, hem - v) - 0.16 * step(0.4, 0.1, v)
    light += 0.10 * (cell_random(column, row, 50 + tier) - 0.5) - 0.02 * tier
    # Few steps of colour, so that the folds stay crisp.
    light = np.round(np.clip(light, 0, 1) * 9) / 9
    colour[at] = ramp(light, (0.0, 0.3, 0.55, 0.8, 1.0), [(84, 22, 18), (138, 42, 26), (188, 70, 36), (228, 112, 60), (248, 166, 108)])
    alpha[at] = np.where(v < hem, 250 - 40 * step(0.10, 0.0, hem - v), 0)


def paint_threads(jelly, colour, alpha, number, box):
    """Tentacles, each with its own course, colour and length. They are fine as hair, some lie together as a cord."""
    x, y, wide, high = box
    v = (np.arange(high) + 0.5) / high
    count = 5
    for i in range(count):
        chance = [cell_random(i, number, seed) for seed in range(60, 66)]
        length = 1.0 if i == number % count else 0.35 + 0.6 * chance[0]
        # They leave together, part, and meet others on their way.
        course = (0.5 + (i + chance[5]) / count) / 2 * wide * (1 - step(0.0, 0.3, v)) + (i + chance[5]) / count * wide * step(0.0, 0.3, v)
        course = course + 22 * step(0.0, 0.4, v) * (noise(v * (4 + 5 * chance[1]), 0 * v + 7 * i, number) - 0.5)
        tint = mix(np.array((255.0, 246.0, 230.0)), (232, 140, 116), 0.9 * chance[3] ** 2)
        shade = mix(np.broadcast_to((222.0, 124.0, 92.0), (high, 3)), tint, step(0.0, 0.06 + 0.08 * chance[4], v))
        for extra in range(2):
            keep = v < length * (0.45 + 0.35 * chance[2] if extra else 1.0)
            columns = x + np.clip(course.astype(int) + extra, 0, wide - 1)
            rows = np.arange(y, y + high)
            colour[rows[keep], columns[keep]] = shade[keep] * (1 - 0.12 * extra)
            alpha[rows[keep], columns[keep]] = (236 - 80 * v / length)[keep]


if __name__ == "__main__":
    mane = build()
    clips = mane.animations(period=3.0, squeeze=0.21, inwards=46, flare=10, sway=4.5, trail=6)
    for number, (name, (_, bones, _, length)) in enumerate(mane.chains.items()):
        # On land everything lies flat around the bell, thin and fanned out.
        arm, flop = name.startswith("arm"), clips["flop"]
        flop.hold(bones[0], "rotation", (-88, 25 * math.sin(2.4 * number), 0))
        flop.hold(bones[0], "position", (0, -0.09 * DIAMETER if arm else 0, 0))
        flop.hold(bones[0], "scale", (1, 0.9 * DIAMETER / length, 0.3 if arm else 0.2))
        if not arm:
            # Shortened for the field guide, they have to come closer together as well, or they would stand out sideways.
            clips["book"].hold(bones[0], "scale", (0.8, 1.35 * DIAMETER / length, 0.4))
    mane.write(*paint(mane), clips)
