"""Portuguese man o' war (Physalia physalis), a float of 20 cm: not a jellyfish but a colony under a glassy bladder. The bladder is
pointed in front, pearly above and deep blue at the water line, and rises into a puckered sail with a pink edge. A thick
tuft of violet and blue polyps hangs under its blunt end, and from it beaded tentacles many times as long as the float.

    python tools/species/portuguese_man_o_war.py
"""
import math

import numpy as np

import animkit
from jellykit import Jelly
from meshkit import Mesh
from paintkit import bake, bleed, cell_random, mix, noise, ramp, segment_distance, step

NAME, LENGTH = "portuguese_man_o_war", 3.2
PICTURE = (256, 256)
# Texels per length of the float. The row RIDGE is the line where the sail rises from the bladder: the sail is unrolled above
# it, a flank below. Both sides of the animal show the same picture.
DENSITY, LEFT, RIDGE = 160, 4, 42
# Cross-sections from the tip in front to the blunt end, in shares of the length: place, lowest and highest point, half the
# width, half the width of the open ridge, height of the sail, how far its edge swings sideways, and how far the body does.
SECTIONS = np.array([
    (-0.500, 0.050, 0.050, 0.000, 0.000, 0.000, 0.000, 0.012),
    (-0.465, 0.012, 0.100, 0.040, 0.000, 0.000, 0.000, 0.010),
    (-0.390, 0.000, 0.172, 0.082, 0.004, 0.020, 0.008, 0.004),
    (-0.270, 0.000, 0.245, 0.126, 0.018, 0.115, 0.046, -0.004),
    (-0.130, 0.000, 0.300, 0.160, 0.028, 0.190, 0.044, -0.010),
    (0.020, 0.000, 0.328, 0.176, 0.032, 0.232, 0.006, -0.008),
    (0.170, 0.000, 0.328, 0.176, 0.032, 0.238, -0.036, 0.000),
    (0.300, 0.004, 0.296, 0.156, 0.028, 0.210, -0.048, 0.008),
    (0.405, 0.014, 0.250, 0.128, 0.018, 0.140, -0.028, 0.012),
    (0.472, 0.042, 0.194, 0.082, 0.004, 0.036, -0.004, 0.012),
    (0.500, 0.115, 0.115, 0.000, 0.000, 0.000, 0.000, 0.012)])
FAR_RINGS = (0, 1, 3, 4, 5, 6, 8, 9, 10)
SIDES = 5  # of one flank, from the ridge to the keel
SEPTA = 14
CORE = (2, 134, 122, 22)
VIOLET, BLUE, LONG = (2, 160, 38, 64), (44, 160, 38, 64), (86, 160, 38, 92)
# Two tentacles side by side: wound up, waving, nearly straight, and as a whole from afar.
COIL, WAVE, THREAD, AFAR = (168, 2, 18, 168), (190, 2, 18, 250), (212, 2, 18, 250), (234, 2, 18, 250)


def section(ring):
    """The cross-section at a ring; between two rings the ridge is straight, as the bladder is, but the sail is round."""
    i = min(int(ring), len(SECTIONS) - 2)
    share, around = ring - i, SECTIONS[np.clip(np.arange(i - 1, i + 3), 0, len(SECTIONS) - 1)]
    straight = around[1] + share * (around[2] - around[1])
    if share:
        straight[5:7] += (around[1] + around[2] - around[0] - around[3])[5:7] / 16
    return straight


class Float(Jelly):
    """A colony under a bladder with a sail in place of the bell."""

    def __init__(self):
        super().__init__(NAME, LENGTH, [(0.0, 0.33), (0.5, 0.0)], PICTURE, (0, 0, 1), lobes_from=1)

    # ---- shape

    @staticmethod
    def flank(ring):
        """One flank of a cross-section, from the ridge to the keel: its points, and how far round each one lies. It is widest below
        the middle and draws in towards the ridge."""
        _, low, high, half, ridge = section(ring)[:5]
        angle = np.linspace(0, math.pi, SIDES + 1)
        up, widest = np.cos(angle), low + 0.42 * (high - low)
        x = np.maximum(half * np.sin(angle) * (1 - 0.16 * np.maximum(up, 0)), ridge * np.maximum(up, 0))
        y = widest + np.where(up > 0, high - widest, widest - low) * up
        way = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        return x, y, way

    def _bell(self):
        near, far = self.model.mesh("bell"), Mesh()
        self.model.far["bell"] = far
        rings = range(len(SECTIONS))
        self._bladder(near, rings, range(SIDES + 1))
        self._sail(near, np.arange(1, 10.5, 0.5), 0.018)
        self._core(self.model.bone("stem", "bell", (0, 0.055 * LENGTH, 0)), 8, (0.055, -0.04, -0.12))
        self._bladder(far, FAR_RINGS, (0, 2, 3, 5))
        self._sail(far, FAR_RINGS, 0.0)
        self.model.far["stem"] = Mesh()
        self._core(self.model.far["stem"], 4, (0.055, -0.12))

    def _bladder(self, mesh, rings, around):
        for a, b in zip(rings, rings[1:]):
            sides = {ring: self.flank(ring) for ring in (a, b)}
            middle = np.mean([(s[7], (s[1] + s[2]) / 2, s[0]) for s in (section(a), section(b))], axis=0) * LENGTH
            for i, k in zip(around, around[1:]):
                corners = [(a, i), (a, k), (b, k), (b, i)]
                uvs, attrs = [], []
                for ring, n in corners:
                    place = section(ring)[0]
                    uvs.append((LEFT + (place + 0.5) * DENSITY, RIDGE + sides[ring][2][n] * DENSITY))
                    attrs.append((place, sides[ring][1][n], n / SIDES))
                for side in (-1, 1):
                    points = [np.array([side * sides[ring][0][n] + section(ring)[7], sides[ring][1][n], section(ring)[0]]) * LENGTH for ring, n in corners]
                    mesh.add(points, uvs, inside=middle, island="float", attrs=attrs, mirrored=side > 0)

    def _sail(self, mesh, rings, pucker):
        """Two walls that rise from both sides of the open ridge and meet at the edge, which is puckered."""
        columns = []
        for number, ring in enumerate(rings):
            place, _, foot, _, ridge, height, swing, bend = section(ring)
            fold = pucker * (-1) ** number * min(1, height / 0.1)
            edge = place + 0.5 * height * (place + 0.1)  # the sail hangs over behind
            columns.append((place, foot, ridge, bend, edge, height, bend + swing + fold))
        for a, b in zip(columns, columns[1:]):
            uvs = [(LEFT + (a[0] + 0.5) * DENSITY, RIDGE), (LEFT + (b[0] + 0.5) * DENSITY, RIDGE),
                   (LEFT + (b[4] + 0.5) * DENSITY, RIDGE - b[5] * DENSITY), (LEFT + (a[4] + 0.5) * DENSITY, RIDGE - a[5] * DENSITY)]
            attrs = [(a[0], a[1], 0), (b[0], b[1], 0), (b[4], b[1] + b[5], -1), (a[4], a[1] + a[5], -1)]
            for side in (-1, 1):
                points = [(side * a[2] + a[3], a[1], a[0]), (side * b[2] + b[3], b[1], b[0]), (b[6], b[1] + b[5], b[4]), (a[6], a[1] + a[5], a[4])]
                mesh.add(np.array(points) * LENGTH, uvs, outward=(side, 0, 0), island="float", attrs=attrs, mirrored=side > 0)

    @staticmethod
    def _core(mesh, sides, heights):
        """The stem from which all polyps grow, a mound under the blunt end. It gives the tuft a body behind its fringes."""
        x, y, width, height = CORE
        rows = [(1 - 0.75 * i / (len(heights) - 1), h, i / (len(heights) - 1)) for i, h in enumerate(heights)]
        for (wide, top, v), (narrow, low, w) in zip(rows, rows[1:]):
            for i in range(sides):
                corners = [(wide, i, top, v), (wide, i + 1, top, v), (narrow, i + 1, low, w), (narrow, i, low, w)]
                points = [(0.14 * r * math.sin(n * math.tau / sides), h, 0.17 - 0.27 * r * math.cos(n * math.tau / sides)) for r, n, h, _ in corners]
                mesh.add(np.array(points) * LENGTH, [(x + width * n / sides, y + height * s) for _, n, _, s in corners], inside=(0, 0, 0.17 * LENGTH), island="core")

    def hang(self, name, x, z, top, facing, joints, strips):
        """A chain at a place under the float that looks in a direction of its own, in degrees, not away from the middle."""
        bones = self.chain(name, math.degrees(math.atan2(x, -z)), math.hypot(x, z), top, joints, strips, far=1)
        self.rest[bones[0]] = facing

    def _ribbon(self, strip, joints, i):
        """`flare` swings a strip outwards near its top, after which it hangs down. Long tentacles repeat their picture (`tiles`) at every
        joint, or their beads would be drawn out; from afar one face shows them all. `flip` shows it mirrored."""
        ribbon = super()._ribbon(strip, joints, i)
        if ribbon is None:
            return None
        points, uvs = ribbon
        for n, point in enumerate(points):
            points[n] = point - (0, 0, strip.get("flare", 0.0) * self.diameter * math.sin(math.pi / 2 * min(1, -point[1] / joints[-1])))
        if "tiles" in strip:
            x, y, width, height = AFAR if len(joints) == 2 else strip["tiles"][i]
            shown = height * min(1.0, (strip.get("end", 1.0) * joints[-1] - joints[i]) / (joints[i + 1] - joints[i]))
            left, right = (x + width, x) if strip.get("flip") else (x, x + width)
            uvs = [(left if n in (0, 3) else right, y if n < 2 else y + shown) for n in range(4)]
        return points, uvs


def build():
    colony = Float()
    # The tuft: short fringes spread out all around the stem, longer ones hang within.
    for k in range(6):
        angle = k * math.tau / 6 + 0.35
        x, z = 0.10 * math.sin(angle), 0.17 - 0.21 * math.cos(angle)
        length = 0.23 + 0.08 * cell_random(k, 0, 4)
        colony.hang(f"rim_{k}", x, z, 0.03 + 0.03 * max(0, z - 0.25) / 0.12, math.degrees(math.atan2(1.8 * x, 0.17 - z)), (0, 0.4 * length, length), [
            dict(box=VIOLET if k % 2 else BLUE, widths=(0.20, 0.27, 0.27), flare=0.15, side=0.02),
            dict(box=BLUE if k % 2 else VIOLET, widths=(0.16, 0.24, 0.24), flare=0.08, side=-0.03, turn=35)])
    for k in range(5):
        angle = k * math.tau / 5 + 0.9
        x, z = 0.055 * math.sin(angle), 0.17 - 0.14 * math.cos(angle)
        length = 0.38 + 0.12 * cell_random(k, 1, 4)
        colony.hang(f"tuft_{k}", x, z, 0.0, math.degrees(math.atan2(1.8 * x, 0.17 - z)), (0, 0.45 * length, length), [
            dict(box=LONG if k % 2 else VIOLET, widths=(0.17, 0.22, 0.20), flare=0.05),
            dict(box=BLUE if k % 2 else LONG, widths=(0.17, 0.22, 0.20), flare=0.03, turn=80)])
    for k, (x, z) in enumerate(((0.02, 0.10), (-0.02, 0.25))):
        colony.hang(f"tail_{k}", x, z, 0.0, 40 + 70 * k, (0, 0.28, 0.62), [
            dict(box=LONG, widths=(0.18, 0.22, 0.12)), dict(box=LONG, widths=(0.18, 0.22, 0.12), turn=90)])
    # The tentacles: place, facing and joints.
    for k, (x, z, facing, joints) in enumerate((
            (0.02, 0.16, 20, (0, 0.9, 2.3, 4.0, 6.0, 8.0, 10.0)),
            (-0.05, 0.08, 250, (0, 0.9, 2.2, 3.8, 5.6, 7.6)),
            (0.05, 0.27, 140, (0, 0.8, 2.0, 3.6, 5.3, 7.0)),
            (-0.04, 0.33, 200, (0, 0.9, 2.2, 3.7, 5.2)),
            (0.06, 0.05, 60, (0, 0.8, 1.9, 3.1, 4.4)),
            (-0.07, 0.19, 290, (0, 0.8, 1.8, 3.0)))):
        coiled = [COIL, WAVE, WAVE] + [THREAD] * (len(joints) - 4)
        loose = [WAVE] + [THREAD] * (len(joints) - 2)
        wide = np.linspace(0.12, 0.09, len(joints))
        colony.hang(f"tentacle_{k}", x, z, -0.02, facing, joints, [
            dict(box=COIL, tiles=coiled, widths=wide, out=0.03, flip=k % 2),
            dict(box=COIL, tiles=loose, widths=wide, turn=80, side=0.04, end=0.8, flip=k % 3 == 0)])
    return colony


def paint(colony):
    colour, alpha = colony.canvas()
    paint_float(colony, colour, alpha)
    at, u, v = colony.box_map(CORE)
    lumps = noise(u * 34, v * 7, 5)
    colour[at] = mix(ramp(v, (0, 0.5, 1), ((58, 60, 190), (96, 52, 176), (44, 32, 128))), (190, 112, 214), step(0.55, 0.8, lumps) * 0.8)
    alpha[at] = 225
    fringe(colony, colour, alpha, VIOLET, 30, ((132, 70, 206), (226, 122, 216), (62, 58, 200), (112, 66, 208), (244, 158, 226), (44, 74, 210), (168, 84, 206)), 1)
    fringe(colony, colour, alpha, BLUE, 30, ((34, 48, 190), (54, 88, 232), (92, 60, 206), (44, 134, 226), (30, 40, 168), (182, 92, 212), (60, 70, 220)), 2)
    fringe(colony, colour, alpha, LONG, 24, ((38, 46, 184), (96, 62, 204), (44, 112, 222), (32, 40, 160), (190, 98, 212)), 3)
    for box, winding, bead in ((COIL, ((3.2, 15), (2.0, 6)), 4), (WAVE, ((1.8, 5), (2.8, 9)), 5), (THREAD, ((1.6, 2), (1.0, 3)), 5), (AFAR, ((1.0, 4), (1.0, 3)), 5)):
        tentacles(colony, colour, alpha, box, winding, bead)
    return colour, alpha


def paint_float(colony, colour, alpha):
    mask, where = bake(colony.model.faces(), "float", *PICTURE)
    place, _, around = np.moveaxis(where, 2, 0)
    rows, columns = np.mgrid[0:PICTURE[1], 0:PICTURE[0]] + 0.5
    sail, across = np.maximum(-around, 0), np.maximum(around, 0)
    stops = (0, 0.3, 0.52, 0.72, 0.86, 1)
    # Pearly glass above; the deep blue gathers at the water line and in both ends.
    paint = ramp(across, stops, ((168, 184, 255), (132, 166, 255), (84, 142, 255), (36, 116, 255), (18, 92, 255), (18, 78, 246)))
    cover = np.interp(across, stops, (100, 104, 128, 186, 212, 214))
    front, back = step(-0.33, -0.44, place), step(0.36, 0.47, place)
    paint, cover = mix(paint, (166, 112, 236), front * 0.75 * step(0.9, 0.4, across)), cover + (188 - cover) * front
    paint, cover = mix(paint, (128, 104, 232), back * 0.65), cover + (176 - cover) * back
    tip = step(-0.455, -0.485, place)
    paint, cover = mix(paint, (26, 52, 200), tip), cover + (225 - cover) * tip
    # The gleam of the wet skin, soft and broken: a long one on the shoulder and a short one low in front.
    patches = 0.35 + 0.9 * noise(place * 13 + 4, around * 2, 11)
    gleam = np.exp(-((across - 0.36) / 0.075) ** 2) * step(-0.36, -0.2, place) * step(0.42, 0.25, place) * patches
    gleam = np.floor(np.clip(gleam, 0, 0.99) * 4) / 3.4  # in crisp steps, as on glass
    paint, cover = mix(paint, (238, 244, 255), gleam), cover + (215 - cover) * gleam
    low = np.floor(3.9 * np.exp(-((across - 0.60) / 0.035) ** 2) * step(-0.42, -0.34, place) * step(-0.02, -0.16, place)) / 4
    paint = mix(paint, (150, 208, 255), low)
    # Clear jelly between the folds of the sail.
    paint = mix(paint, (118, 140, 255), step(0, 0.3, sail))
    paint = mix(paint, (238, 104, 246), 0.8 * step(0.4, 1, sail))
    cover = np.where(sail > 0, 90 + 40 * step(0.5, 1, sail), cover)

    rings = np.arange(1, 10.05, 0.1)
    outline = np.array([(lambda s: (s[0] + 0.5 * s[5] * (s[0] + 0.1), s[5]))(section(ring)) for ring in rings])
    foot = SECTIONS[:, 0]
    for k in range(SEPTA):
        share = k / (SEPTA - 1)
        ring = 2.35 + 6.2 * share
        base, tall = np.interp(ring, np.arange(len(foot)), foot), np.interp(ring, rings, outline[:, 1])
        long = k % 2 == 0
        deep = (15 if long else 7) + 5 * cell_random(k, 1, 6)
        top = np.array([LEFT + (base + 0.5 * tall * (base + 0.1) + 0.5) * DENSITY, RIDGE - tall * DENSITY])
        end = np.array([LEFT + (base + 0.5 - 0.10 * (base - 0.05)) * DENSITY, RIDGE + deep * min(1, tall / 0.15)])
        fork = top + 0.36 * (end - top)
        stem, down = segment_distance(columns, rows, fork, end)
        fine = np.minimum(segment_distance(columns, rows, top - (2.6, 0), fork)[0], segment_distance(columns, rows, top + (2.6, 0), fork)[0])
        # Each fold is a pale line that ends in a drop, and a darker one beside it gives it depth.
        shadow = segment_distance(columns, rows, fork + (2, 0), end + (2, -2))[0] < 0.75
        paint, cover = np.where(shadow[..., None], mix(paint, (70, 78, 226), 0.6), paint), np.where(shadow, np.maximum(cover, 128), cover)
        halo = 0.4 * step(3.0, 1.0, stem)
        paint, cover = mix(paint, (214, 220, 255), halo), cover + 60 * halo
        line = (stem < 0.75) | (fine < 0.6)
        paint = np.where(line[..., None], mix(np.zeros_like(paint) + (255, 196, 252), (216, 222, 255), step(0.1, 0.6, down)), paint)
        cover = np.where(line, 245, cover)
        drop = (np.abs(columns - end[0]) < (1.5 if long else 1.0)) & (np.abs(rows - end[1]) < 1.0)
        paint, cover = np.where(drop[..., None], (252, 240, 255), paint), np.where(drop, 226, cover)

    # The edge of the sail is pink, as is the ridge in front of it, and beaded within.
    edge = RIDGE - np.interp(columns, LEFT + (outline[:, 0] + 0.5) * DENSITY, outline[:, 1]) * DENSITY
    below = (rows - edge) * np.interp(place, (-0.4, -0.2, 0.3, 0.45), (0.75, 0.85, 1.0, 0.6)) * np.where(sail > 0, 1, 1.6)
    ridge = (place > -0.47) & (place < 0.49)
    # It is notched between the folds.
    notch = 1.5 * (np.sin(math.pi * columns / 5.5) ** 2 > 0.72) * (sail > 0)
    beads = ridge & (below < 4.6) & (below >= 2.8) & (columns.astype(int) % 3 != 0)
    paint, cover = np.where(beads[..., None], (255, 176, 240), paint), np.where(beads, 205, cover)
    band = ridge & (below < 2.9)
    paint = np.where(band[..., None], np.where((below < 1.5)[..., None], (255, 52, 176), (255, 112, 210)), paint)
    cover = np.where(band, 240, cover)
    cover = np.where(below < notch, 0, cover)

    spread, wider = bleed(np.dstack([paint, cover]), mask, 3)
    colour[wider], alpha[wider] = spread[wider][:, :3], spread[wider][:, 3]


def fringe(colony, colour, alpha, box, count, tints, seed):
    """A row of finger-like polyps, those behind painted first; each has a dark side and a pale rounded tip."""
    at, u, v = colony.box_map(box)
    x, y, (width, height) = u * box[2], v * box[3], box[2:]
    paint, cover = np.zeros((*u.shape, 3)), np.zeros(u.shape)
    for k in range(count):
        draw = lambda n: float(cell_random(k, n, seed))
        length = height * (1 - 0.62 * k / count - 0.10 * draw(0))
        middle = 2.5 + (width - 5) * ((k * 0.618 + 0.3 * draw(1)) % 1.0) + 1.6 * np.sin(y / (5 + 4 * draw(2)) + 6 * draw(3)) * step(0, 12, y)
        half = 1.3 + 0.7 * draw(4)
        off, down = x - middle, y / length
        body = (np.abs(off) < half) & (y < length)
        tint = np.array(tints[k % len(tints)], float) * (0.62 + 0.38 * step(0.0, 0.55, down))[..., None]
        tint = np.where((off > half - 1.0)[..., None], tint * 0.68, tint)
        tint = np.where((down > 1 - 2.2 / length)[..., None], mix(tint, (222, 214, 255), 0.75 if k % 3 == 0 else 0.25), tint)
        paint[body], cover[body] = tint[body], 226
    colour[at], alpha[at] = paint, cover


def tentacles(colony, colour, alpha, box, winding, bead):
    """Two tentacles that wind down the box, each as `winding` says: how far it swings and how often. They leave it where they
    entered, so that the next box goes on there. Buttons of stinging cells sit on them like beads."""
    at, u, v = colony.box_map(box)
    x, y, width = u * box[2], v * box[3], box[2]
    paint, cover = np.zeros((*u.shape, 3)), np.zeros(u.shape)
    for number, (start, thread, button) in enumerate(((0.26, (30, 66, 190), (84, 146, 252)), (0.75, (84, 52, 186), (158, 116, 246)))):
        swing, turns = winding[number]
        middle = start * width + swing * (0.75 * np.sin(math.tau * turns * v) + 0.35 * np.sin(math.tau * (turns // 2 + 1) * v))
        off = np.abs(x - middle)
        knob = (y.astype(int) + 2 * number) % bead < bead - 2
        body = off < np.where(knob, 1.6, 1.0)
        paint[body], cover[body] = np.where(knob[..., None], button, thread)[body], 232
    colour[at], alpha[at] = paint, cover


def movement(colony):
    """It does not pulse: the float rocks on the waves over its tentacles, which hang down and sway."""
    clips = colony.animations(period=2.0, sway=5, trail=5, still=True)
    clips["idle"] = colony.animations(period=2.0 / 1.5, sway=4, trail=5, still=True)["idle"]
    # In the field guide the tentacles are pressed together lengthwise, which makes every bend steeper; so they bend less there.
    book = colony.animations(period=2.0, sway=1.0, trail=1.0, shown=1.6, still=True)["book"]
    book.bones.update({bone: track for bone, track in clips["swim"].bones.items() if not bone.startswith("tentacle")})
    clips["book"] = book
    for key in ("idle", "swim", "book"):
        clips[key].rotate("bell", lambda p: (2 * animkit.sine(p, 2, 50), 0, 4 * animkit.sine(p, 1)))
    # Ashore the bladder stays full of gas and rolls over onto its flank.
    flop, roll = clips["flop"], 35
    points = np.concatenate([face.points for face in colony.model.mesh("bell").faces if face.island == "float"])
    lowest = lambda angle: min(points[:, 0] * math.sin(math.radians(angle)) + points[:, 1] * math.cos(math.radians(angle)))
    tilt = lambda p: roll + 1.5 * animkit.sine(p)
    flop.hold("bell", "scale", (1, 1, 1))
    flop.hold("stem", "scale", (0.9, 0.12, 0.9))
    flop.rotate("bell", lambda p: (0, 0, tilt(p)))
    for name, (_, bones, _, length) in colony.chains.items():
        long = name.startswith("tentacle")
        # All else lies flat around it, the tentacles drawn in and winding over the ground.
        shorter = min(1.0, 2.4 / 10 ** 0.5 * (length / LENGTH) ** 0.5 / (length / LENGTH)) if long else 1.0
        flop.hold(bones[0], "scale", (1, shorter, 0.3 if long else 0.6))
        flop.hold(bones[0], "rotation", (-90, 0, 0))
        flop.hold(bones[0], "position", (0, (0.02 if long else 0.07) * LENGTH - colony.model.bones[bones[0]].pivot[1], 0))
        for i, bone in enumerate(bones[1:]):
            turn = (48 if long else 14) * math.sin(1.9 * int(name[-1]) + 2.4 * i)
            flop.hold(bone, "rotation", (0, 0, math.degrees(math.atan(shorter * math.tan(math.radians(turn))))))
    flop.track("bell", "position", lambda p: (0, -lowest(tilt(p)), 0))
    return clips


if __name__ == "__main__":
    colony = build()
    colony.write(*paint(colony), movement(colony))
