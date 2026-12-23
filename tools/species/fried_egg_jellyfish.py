"""Fried egg jellyfish (Cotylorhiza tuberculata), a bell of 20 cm: a flat cream-coloured disc with a finely furrowed, drooping
brim and a high orange dome in its middle, the yolk. On a short pale waist below it sits a cushion as wide as the bell: eight
short arms, so much branched that they touch, ochre from their algae and studded with white and violet buttons. Some
buttons hang on long stalks below. There are no tentacles on the brim.

    python tools/species/fried_egg_jellyfish.py
"""
import math

import numpy as np

import animkit
from jellykit import LOBES, Jelly, contraction
from meshkit import Mesh
from paintkit import cell_random, mix, noise, step

NAME, DIAMETER, PERIOD = "fried_egg_jellyfish", 3.2, 1.4
PROFILE = [(0.0, 0.285), (0.085, 0.272), (0.158, 0.230), (0.208, 0.163), (0.236, 0.090), (0.30, 0.084), (0.43, 0.104), (0.475, 0.078), (0.50, 0.0)]
YOLK, HINGE = 4, 6  # the rings where the yolk ends and where the brim begins to beat

# The arms from their upper rim over the outside to the middle below; then the same from the rim inwards, up to the waist.
OUTSIDE = [(0.505, -0.075), (0.545, -0.175), (0.53, -0.30), (0.44, -0.415), (0.25, -0.475), (0.0, -0.41)]
SIDE = 3            # as far as this ring the outside lies on a strip of the texture, from there on a disc
INSIDE = [(0.50, -0.10), (0.36, -0.175), (0.18, -0.09)]
ACROSS = (0.0, 0.27, 0.73)  # where an arm has its corners: the first lies in the groove between two arms

SKIRT, BELOW, TOPS = (150, 0, 224, 50), (150, 52, 104), (256, 52, 92, 40)
CONE, WAIST = (256, 94, 92, 26), (256, 122, 92, 26)
LONG, SHORT = [(376, 0, 18, 44), (376, 46, 18, 44)], [(376, 92, 18, 30), (376, 124, 18, 30)]

VIOLET, LILAC, WHITE = (74, 34, 158), (166, 140, 226), (255, 250, 238)


class FriedEgg(Jelly):
    """A jellyfish whose arms are one closed cushion instead of chains that hang."""

    def arm_point(self, ring, corner, simple=False):
        """A corner of the cushion. Each arm bulges between the grooves that part it from its neighbours, and none is quite like
        the next."""
        arm, place = divmod(corner, len(ACROSS))
        arm %= LOBES
        azimuth = (arm + ACROSS[place]) * math.tau / LOBES
        (r, y), rim = ring, ring[1] > -0.12
        if place == 0:
            r, y = r * (0.93 if simple else 0.86), y - (0.045 if rim else -0.02)
        elif r > 0.3:
            r, y = r * (0.97 + 0.06 * cell_random(arm, place, 5)), y + 0.03 * (cell_random(arm, 1, 6) - 0.5)
        return np.array([r * math.sin(azimuth), y, -r * math.cos(azimuth)]) * self.diameter, (arm + ACROSS[place] + (corner == len(ACROSS) * LOBES) * LOBES)

    def on_box(self, box, across, down):
        """A place on a box, a hair inside its edges, so that no face shows what lies beside it."""
        x, y, width, height = box
        return x + 0.3 + (width - 0.6) * across, y + 0.3 + (height - 0.6) * down

    def cushion(self):
        self.model.bone("arms", "root", (0, 0, 0))
        far = self.model.far["arms"] = Mesh()
        self._cushion(self.model.mesh("arms"), OUTSIDE, INSIDE, range(len(ACROSS) * LOBES + 1))
        self._cushion(far, [OUTSIDE[i] for i in (0, 2, 3, 5)], [INSIDE[0], INSIDE[2]], [c for c in range(len(ACROSS) * LOBES + 1) if c % 3 != 2], True)

    def _cushion(self, mesh, outside, inside, corners, simple=False):
        d, way = self.diameter, self.way_down(OUTSIDE)
        length = {ring: at for ring, at in zip(OUTSIDE, way)}
        inwards = {ring: at for ring, at in zip(INSIDE, self.way_down(INSIDE))}
        edge = length[OUTSIDE[SIDE]]
        for start, end in zip(corners, corners[1:]):
            for rings, down in ((outside, True), (inside, False)):
                for a, b in zip(rings, rings[1:]):
                    points, uvs = [], []
                    for ring, corner in ((a, start), (a, end), (b, end), (b, start)):
                        point, arm = self.arm_point(ring, corner, simple)
                        points.append(point)
                        if not down:
                            uvs.append(self.on_box(TOPS, self.within(arm, start, 2), inwards[ring]))
                        elif length[b] <= edge + 1e-9:
                            uvs.append(self.on_box(SKIRT, self.within(arm, start, 4), length[ring] / edge))
                        else:
                            x, y, width = BELOW
                            r, azimuth = width / 2 * 0.98 * (1 - length[ring]) / (1 - edge), arm * math.tau / LOBES
                            uvs.append((x + width / 2 + r * math.sin(azimuth), y + width / 2 - r * math.cos(azimuth)))
                    middle = (0, -0.25 * d, 0)
                    mesh.add(points, uvs, **(dict(inside=middle) if down else dict(outward=(0, 1, 0))), island="arms")

    @staticmethod
    def within(arm, start, arms):
        """Where a corner lies on a strip that shows `arms` arms and repeats."""
        first = int(start / len(ACROSS) + 1e-9) // arms * arms
        return (arm - first) / arms

    @staticmethod
    def way_down(rings):
        way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(rings), axis=0).T))])
        return way / way[-1]

    def funnel(self, bone, top, bottom, box, sides, far_sides, repeats):
        """A ring of faces from one (radius, height) to the next: the underside of the bell, and the waist. Without `top` it begins
        at the hinge."""
        for mesh, count in ((self.model.mesh(bone), sides), (self.model.far[bone], far_sides)):
            for i in range(count):
                points, uvs = [], []
                for upper, j in ((True, i), (True, i + 1), (False, i + 1), (False, i)):
                    # Begins where a lobe does, so that the corners meet those of the bell.
                    a = j * math.tau / count - math.pi / LOBES
                    if upper and top is None:
                        points.append(self.point(HINGE, a))
                    else:
                        r, y = top if upper else bottom
                        points.append(np.array([r * math.sin(a), y, -r * math.cos(a)]) * self.diameter)
                    each = count // repeats
                    uvs.append(self.on_box(box, (j - i // each * each) / each, 0.0 if upper else 1.0))
                mesh.add(points, uvs, inside=(0, 0.15 * self.diameter, 0), island="funnel")

    def point(self, ring, azimuth):
        """The hinge runs straight across each lobe, so that nothing gapes there when the lobe turns about it. Beyond it the brim is
        never quite even: its margin rises in soft waves."""
        x, y, z = super().point(ring, azimuth)
        if ring == HINGE:
            half = math.pi / LOBES
            straight = math.cos(half) / math.cos((azimuth + half) % (2 * half) - half)
            return np.array([x * straight, y, z * straight])
        beyond = max(0.0, (self.rings[ring, 0] - self.rings[HINGE, 0]) / (self.rings[-1, 0] - self.rings[HINGE, 0]))
        wave = 0.5 + 0.3 * math.sin(2 * azimuth + 0.7) + 0.2 * math.sin(3 * azimuth)
        return np.array([x, y + 0.035 * self.diameter * beyond * wave, z])

    def axis(self, azimuth):
        return self.point(HINGE, azimuth)

    def _bell(self):
        super()._bell()
        # The kit turns the corners of the bell half a face away from those of the lobes, which leaves slits along the hinge.
        near = self.model.mesh("bell")
        near.faces.clear()
        step = math.tau / self.sectors
        for ring in range(self.hinge):
            for i in range(self.sectors):
                self._patch(near, ring, ring + 1, i * step, (i + 1) * step)
        # From afar too the yolk has to stand out from the brim, which needs more rings than the kit gives.
        far = self.model.far["bell"] = Mesh()
        for ring, below in zip((0, 1, 3, YOLK), (1, 3, YOLK, HINGE)):
            for i in range(LOBES):
                self._patch(far, ring, below, (i - 0.5) * math.tau / LOBES, (i + 0.5) * math.tau / LOBES)


def build():
    jelly = FriedEgg(NAME, DIAMETER, PROFILE, (396, 156), (74, 74, 72), lobes_from=HINGE)
    jelly.funnel("bell", None, (0.19, 0.0), CONE, 16, 8, 4)
    jelly.cushion()
    jelly.funnel("arms", (0.17, 0.09), (0.20, -0.10), WAIST, 8, 8, 2)
    for k in range(8):
        # Long stalks from the middle of the cushion, short ones around it. Crossed cards of several buttons each.
        jelly.chain(f"long_{k}", 45 * k + 10, 0.16 + 0.12 * (k % 2), -0.42, (0, 0.17, 0.38 - 0.05 * (k % 3)), [
            dict(box=LONG[n], widths=0.17, spread=0.07, turn=20 + 90 * n) for n in (0, 1)])
        jelly.chain(f"short_{k}", 45 * k + 24, 0.43, -0.345, (0, 0.27 - 0.03 * (k % 2)), [
            dict(box=SHORT[n], widths=0.17, spread=0.07, turn=-15 + 90 * n) for n in (0, 1)])
    return jelly


def studs(shape, sizes, seed, wrap=False):
    """Buttons strewn over a picture so that they never touch: the middle, size and a random number of each. `sizes` lists the
    diameter in texels and how often to try to place one; large ones come first and small ones fill the gaps."""
    taken, found = np.zeros(shape, bool), []
    for turn, (size, tries) in enumerate(sizes):
        for i in range(tries):
            row = int(cell_random(i, turn, seed) * (shape[0] - size))
            column = int(cell_random(i, turn, seed + 1) * (shape[1] if wrap else shape[1] - size))
            rows, columns = np.arange(row, row + size), np.arange(column, column + size) % shape[1]
            if not taken[np.ix_(rows, columns)].any():
                around = np.arange(max(0, row - 1), min(shape[0], row + size + 1)), np.arange(column - 1, column + size + 1) % shape[1]
                taken[np.ix_(*around)] = True
                found.append((rows, columns, size, cell_random(i, turn, seed + 2)))
    return found


def flesh(groove, shape, seed, violets, whites, wrap=False):
    """The surface of the arms: ochre, darker in the grooves, with white buttons and larger violet ones with a pale edge."""
    rows, columns = np.mgrid[0:shape[0], 0:shape[1]]
    ochre = mix(np.zeros((*shape, 3)) + (218, 150, 54), (255, 212, 102), noise(columns / 2.5, rows / 2.5, seed))
    ochre = mix(ochre, (128, 76, 28), 0.7 * groove)
    for rows, columns, size, chance in studs(shape, [(6, violets), (4, 2 * violets), (5, whites), (4, 2 * whites), (3, whites), (2, 3 * whites)], seed + 10, wrap):
        violet = size == 6 or size == 4 and chance < 0.45
        middle = (size - 1) / 2
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                away = abs(i - middle) + abs(j - middle)
                if size > 3 and away == 2 * middle:
                    continue  # round buttons have no corners
                if violet:
                    ochre[row, column] = LILAC if size == 6 and away >= 3 else mix(np.array(VIOLET, float), (112, 58, 196), chance)
                else:
                    ochre[row, column] = mix(np.array(WHITE, float), (240, 218, 196), chance)
    return ochre


def paint(jelly):
    colour, alpha = jelly.canvas()
    paint_bell(jelly, colour, alpha)

    # The outside of the arms. Their upper rim is a dark frill, cut into fine tips.
    at, u, v = jelly.box_map(SKIRT)
    groove = step(0.10, 0.02, np.abs((4 * u + 0.5) % 1 - 0.5))
    colour[at] = flesh(groove, u.shape, 1, 60, 260, wrap=True)
    row, column = np.mgrid[0:u.shape[0], 0:u.shape[1]]
    tips = 5 * cell_random(column // 2, 0, 40)
    frill = row < 4 + 4 * cell_random(column, 1, 41)
    colour[at] = np.where(frill[..., None], mix(np.zeros((*u.shape, 3)) + (64, 34, 104), (120, 72, 128), cell_random(column, row, 42)), colour[at])
    alpha[at] = np.where(row >= tips, 255, 0)

    # From below: the arms meet around a small dark hollow.
    at, u, v = jelly.box_map(BELOW)
    x, z = 2 * u - 1, 2 * v - 1
    r, a = np.hypot(x, z), np.arctan2(x, -z)
    groove = step(0.055, 0.015, np.abs((a / math.tau * LOBES + 0.5) % 1 - 0.5) * r) * step(0.1, 0.25, r)
    colour[at] = mix(flesh(groove, u.shape, 2, 60, 260), (96, 58, 30), 0.8 * step(0.2, 0.08, r))
    alpha[at] = 255

    # From above each arm is a clear pillar that fans out to the rim, with a dark opening on either side of it.
    at, u, v = jelly.box_map(TOPS)
    off = np.abs((2 * u) % 1 - 0.5) * 2
    pillar = step(0.12, -0.06, off - (0.30 + 0.62 * (1 - v) ** 1.6))
    ribs = np.abs(np.sin(2 * u * 7 * np.pi)) * step(0.75, 0.1, v)
    glass = mix(np.zeros((*u.shape, 3)) + (236, 222, 184), (206, 178, 118), 0.55 * ribs)
    colour[at] = mix(mix(np.zeros((*u.shape, 3)) + (112, 72, 32), (176, 124, 48), noise(u * 26, v * 12, 4)), glass, pillar)
    alpha[at] = 215 + 40 * (1 - pillar)

    # The underside of the bell is ribbed with yellow muscle; the waist is thick and milky. Both are solid, for
    # clear layers so close together would hide one another in the wrong order.
    at, u, v = jelly.box_map(CONE)
    fold = 0.5 + 0.5 * np.cos(u * 14 * math.tau)
    colour[at] = mix(mix(np.zeros((*u.shape, 3)) + (240, 220, 160), (222, 166, 62), step(0.1, 0.5, v)), (180, 122, 40), 0.5 * fold * step(0.05, 0.4, v))
    alpha[at] = 255
    at, u, v = jelly.box_map(WAIST)
    shadow = np.abs(np.sin(4 * np.pi * u))
    colour[at] = mix(np.zeros((*u.shape, 3)) + (250, 238, 208), (222, 184, 124), 0.6 * step(0.5, 0.0, shadow) * step(0.4, 0.9, v))
    alpha[at] = 255

    for number, box in enumerate(LONG + SHORT):
        paint_stalks(jelly, colour, alpha, box, number)
    return colour, alpha


def paint_bell(jelly, colour, alpha):
    mask, t, a = jelly.disc_map()
    base, hinge = jelly.way[YOLK], jelly.way[HINGE]
    # The yolk: smooth, deep orange at the top, its foot sharply set off. Faint vessels shine through.
    yolk = mix(np.zeros(colour.shape) + (208, 94, 34), (250, 172, 64), step(0.15 * base, base, t))
    vessel = np.abs(np.sin(4 * a + 1.6 * np.sin(11 * t + 1))) * t / base
    yolk = mix(yolk, (166, 62, 30), 0.35 * step(0.09, 0.03, vessel) * step(0.12, 0.3, t / base))
    # The white: yellow around the yolk, cream further out, with fine furrows across the brim.
    white = mix(np.zeros(colour.shape) + (238, 190, 92), (242, 226, 168), step(base, 0.5 * (base + hinge), t))
    white = mix(white, (250, 246, 224), step(0.5 * (base + hinge), 0.94, t))
    furrow = np.abs(((a / math.tau * 72) % 1) - 0.5) < 0.12
    white = mix(white, (206, 176, 112), 0.6 * furrow * step(hinge - 0.05, hinge + 0.06, t))
    white = mix(white, (176, 104, 40), 0.75 * step(base + 0.035, base + 0.01, t))
    inside = t < base
    colour[mask] = np.where(inside[..., None], yolk, white)[mask]
    veil = 212 + 14 * step(0.90, 0.97, t) + 28 * step(hinge, base, t)
    # Between the furrows the margin ends in small rounded lappets.
    veil = np.where(furrow & (t > 0.975), 0, veil)
    alpha[mask] = np.where(inside, 242, veil)[mask]


def paint_stalks(jelly, colour, alpha, box, number):
    """Stalks side by side, clear as glass, each with a violet cap; they end at different depths."""
    at, u, v = jelly.box_map(box)
    height, width = u.shape
    shade, cover = np.zeros((height, width, 3)) + (222, 220, 236), np.zeros((height, width))
    ends = [(1.0, 0.66), (0.80, 0.93), (0.70, 1.0, 0.82), (0.93, 0.62, 0.76)][number]
    for i, end in enumerate(ends):
        x, bottom = 3 + 12 // (len(ends) - 1) * i, round(end * height)
        sag = np.round(np.sin(np.arange(bottom - 3) / (bottom - 3) * np.pi) * (1 if i % 2 else -1)).astype(int)
        cover[np.arange(bottom - 3), x + sag] = 120
        for up, half in enumerate((1, 2, 2, 1)):  # the cap from its flat lower side upwards
            row = bottom - 1 - up
            shade[row, x - half:x + half + 1], cover[row, x - half:x + half + 1] = VIOLET, 255
        shade[bottom - 3, x - 1:x + 1] = (122, 80, 206)
    colour[at], alpha[at] = shade, cover


def movement(jelly):
    clips = jelly.animations(PERIOD, squeeze=0.07, inwards=26, flare=0, sway=4, trail=7)
    for key, power in (("idle", 0.7), ("swim", 1.0), ("dart", 1.1), ("book", 1.0)):
        # The cushion only gives a little, somewhat later than the bell.
        late = lambda p, power=power: power * contraction((4 * p - 0.15) % 1.0)
        clips[key].track("arms", "scale", lambda p: (1 - 0.03 * late(p), 1 + 0.03 * late(p), 1 - 0.03 * late(p)))
        clips[key].rotate("arms", lambda p: (1.2 * animkit.sine(p, 1, 40), 0, 1.2 * animkit.sine(p, 1, 130)))
    # On the beach the bell lies on its flattened arms.
    flop = clips["flop"]
    flop.hold("arms", "scale", (1.08, 0.4, 1.08))
    flop.hold("arms", "position", (0, 0.2 * DIAMETER, 0))
    flop.hold("bell", "position", (0, 0.15 * DIAMETER, 0))
    return clips


if __name__ == "__main__":
    egg = build()
    egg.write(*paint(egg), movement(egg))
