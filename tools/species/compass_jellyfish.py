"""Compass jellyfish (Chrysaora hysoscella), a bell of 20 cm: a milky dome with a brown ring on top and sixteen brown V-marks that
open towards the margin, like the rose of a compass. The margin has 32 dark brown lappets; in the notches between them sit 24 long
thin tentacles in eight groups of three. Four long arms with a brown keel and white frills trail below.

    python tools/species/compass_jellyfish.py
"""
import math

import numpy as np

from jellykit import LOBES, Jelly, turned
from meshkit import Mesh
from paintkit import cell_random, mix, noise, step

NAME, DIAMETER = "compass_jellyfish", 3.2
PROFILE = [(0.0, 0.50), (0.15, 0.485), (0.29, 0.43), (0.40, 0.33), (0.465, 0.215), (0.495, 0.10), (0.503, 0.05), (0.495, 0.0)]
DISC = (90, 90, 88)
STOMACH, KEEL, FRILL, THREADS = (2, 182, 72), (182, 2, 14, 250), (198, 2, 30, 170), [(230 + 8 * i, 2, 7, 250) for i in range(3)]
MARKS, LAPPETS = 16, 32


class Trailing(Jelly):
    """Hanging strips may have a `wave`: how far they wind about their straight line, and the angle at which they begin. All strips of
    an arm with the same wave stay together."""

    def _ribbon(self, strip, joints, i):
        quad = super()._ribbon(strip, joints, i)
        if quad is None or "wave" not in strip:
            return quad
        amount, start = strip["wave"]

        def wound(point):
            down = -point[1] / self.diameter
            turn, reach = start + 3.1 * down, amount * min(1.0, down / 0.8) * self.diameter
            return point + (reach * math.cos(turn), 0, reach * math.sin(turn))
        return [wound(point) for point in quad[0]], quad[1]

    def round_from_afar(self):
        """Gives the far version sixteen sides as well: the row of dark lappets makes every corner of the outline stand out."""
        last, each = len(self.rings) - 1, math.tau / self.sectors
        far = self.model.far["bell"] = Mesh()
        for ring, below in ((0, 2), (2, 3), (3, self.hinge)):
            for i in range(self.sectors):
                self._patch(far, ring, below, (i - 0.5) * each, (i + 0.5) * each)
        for k in range(LOBES):
            middle, far = k * math.tau / LOBES, Mesh()
            pivot = self.axis(middle)
            for start in (middle - each, middle):
                self._patch(far, self.hinge, last, start, start + each, lambda p: pivot + turned(p - pivot, -middle))
            self.model.far[f"lobe_{k}"] = far


def build():
    jelly = Trailing(NAME, DIAMETER, PROFILE, (256, 256), DISC, lobes_from=5)
    jelly.round_from_afar()
    jelly.close_hinges()
    jelly.plate("stomach", 0.10, 0.30, STOMACH, dome=0.16)
    for k in range(4):
        wave, end = (0.08, 1.9 * k), (1.0, 0.86, 0.95, 0.80)[k]
        frills = [dict(box=FRILL, widths=(0.17, 0.33, 0.27, 0.17, 0.10), turn=turn, end=cut * end, wave=wave, spread=0.05) for turn, cut in ((20, 0.72), (80, 0.62), (140, 0.67))]
        jelly.chain(f"arm_{k}", 45 + 90 * k, 0.06, 0.12, (0, 0.4, 0.85, 1.4, 2.1), [
            *frills, dict(box=KEEL, widths=(0.12, 0.12, 0.12, 0.11, 0.08), turn=50, end=end, wave=wave, spread=0.05 / 0.7)], far=1)
    # A lobe carries four lappets. The tentacles sit in its three notches; the notch between two lobes belongs to a sense organ.
    notch, radius = math.tau / LAPPETS, 0.495
    for k in range(8):
        jelly.chain(f"tentacles_{k}", 45 * k, radius, 0.035, (0, 0.5, 1.15, 2.0, 3.0), [
            dict(box=THREADS[(i + k) % 3], widths=0.085, side=radius * math.sin(i * notch), out=radius * (math.cos(i * notch) - 1), turn=62 * i + 15 * (k % 3 - 1),
                 end=0.72 + 0.28 * cell_random(k, i, 5), spread=0.10 * cell_random(k, i, 6), drift=0.07 * i, wave=(0.045, 2.1 * k + 1.3 * i)) for i in (-1, 0, 1)], lobe=k, far=1)
    return jelly


def paint(jelly):
    colour, alpha = jelly.canvas()
    paint_bell(jelly, colour, alpha)
    paint_stomach(jelly, colour, alpha)
    paint_arms(jelly, colour, alpha)
    for number, box in enumerate(THREADS):
        paint_thread(jelly, colour, alpha, box, number)
    return colour, alpha


def paint_bell(jelly, colour, alpha):
    mask, t, a = jelly.disc_map()
    radius = DISC[2]
    grain = cell_random((t * radius * np.sin(a)).round(), (t * radius * np.cos(a)).round(), 2)
    body = mix(np.broadcast_to((243.0, 226.0, 194.0), colour.shape), (236, 232, 220), step(0.55, 0.9, t))
    body = mix(body, (222, 178, 128), 0.55 * step(0.34, 0.12, t))
    veil = 178 - 52 * step(0.60, 0.88, t) + 16 * (noise(t * 8, a * 4) - 0.5)

    # The marks, measured in texels so that their lines stay as sharp near the top as further down.
    number = np.round(a * MARKS / math.tau)
    beside = np.abs(a - number * math.tau / MARKS) * t * radius
    tip, end = 0.27 + 0.03 * cell_random(number % MARKS, 0, 1), 0.76 + 0.04 * cell_random(number % MARKS, 1, 1)
    along = (t - tip) / (end - tip)
    apart = 0.1 + 7.2 * np.clip(along, 0, 1) ** 0.9 + 1.6 * np.clip(3 * along, 0, 1) * (noise(t * 20, number * 3 + np.sign(np.sin(MARKS * a))) - 0.5)
    inside = (along > 0) & (along < 1)
    wedge = inside & (beside < apart)
    fade = step(1.0, 0.45, along)
    body = mix(body, (176, 80, 36), 0.68 * wedge * fade)
    veil = veil + 34 * wedge * fade
    line = inside & (np.abs(beside - apart) < np.minimum(0.6 + 2 * along, 0.95 - 0.25 * along))
    ring = np.abs(t * radius - 8.5) < 1.1
    body = mix(body, (170, 84, 42), 0.6 * (t * radius < 8.5))
    dots = (grain > 0.955) & (t > 0.13) & (t < 0.8)
    body, veil = mix(body, (150, 82, 44), 0.55 * dots), veil + 25 * dots
    dark = line | ring
    body, veil = mix(body, (108, 40, 18), 0.95 * dark), np.where(dark, 244, veil)

    # Every lappet is a half circle with a dark brown spot; between them the margin is notched.
    lappet = np.abs((a * LAPPETS / math.tau) % 1 - 0.5) * math.tau / LAPPETS * t * radius
    out = t * radius - 0.915 * radius
    round_off = np.hypot(lappet / 8.3, np.maximum(out, 0) / 7.3)
    uneven = 0.86 + 0.2 * cell_random(np.floor(a * LAPPETS / math.tau) % LAPPETS, 0, 4)
    shade = np.hypot(lappet / 6.2, (out - 1.4) / 4.8) / uneven
    spot = shade < 1
    body, veil = mix(body, mix(np.zeros(colour.shape) + (62, 26, 18), (118, 56, 28), step(0.72, 0.9, shade)), 0.95 * spot), np.where(spot, 246, veil + 45 * step(0.75, 1.0, round_off))
    veil = np.where((round_off > 1.0) & (out > 0), 0, veil)
    colour[mask], alpha[mask] = body[mask], veil[mask]


def paint_stomach(jelly, colour, alpha):
    at, u, v = jelly.box_map(STOMACH)
    x, z = 2 * u - 1, 2 * v - 1
    r, angle = np.hypot(x, z), np.arctan2(x, -z)
    pouch = np.abs(np.sin(8 * angle))
    colour[at] = mix(np.zeros((*u.shape, 3)) + (246, 222, 170), (226, 178, 118), step(0.35, 0.05, pouch) * step(0.3, 0.6, r))
    # It fades towards its edge, which would else shine through the bell as a hard line.
    alpha[at] = 140 * step(1.0, 0.45, r)


def paint_arms(jelly, colour, alpha):
    # Ruffles lie over each other like petals: bright and dense at their free edge, clearer where they come from below another.
    at, u, v = jelly.box_map(FRILL)
    x, y = (u - 0.5) * FRILL[2], v * FRILL[3]
    left = x < 0
    off = np.abs(x)
    drawn = y + 0.45 * off + np.where(left, 5, 0)
    place = (drawn + 5 * noise(drawn / 14, left * 5, 12)) / 10
    petal, across = np.floor(place), place % 1
    reach = (9 + 8 * cell_random(petal, left.astype(int), 11)) * step(1.12, 0.75, v) * (0.6 + 0.4 * np.sin(np.pi * np.clip(across, 0, 1)) ** 0.6)
    edge = off / reach
    shade = mix(np.zeros((*u.shape, 3)) + (226, 206, 172), (253, 248, 236), step(0.35, 0.95, edge))
    shade = mix(shade, (188, 158, 120), 0.6 * step(0.80, 0.98, across) * step(1.0, 0.5, edge))
    colour[at] = mix(shade, (156, 100, 54), 0.8 * (off < 1.2))
    alpha[at] = np.where(edge < 1, 150 + 75 * step(0.55, 0.95, edge) + 40 * (off < 1.2), 0)

    at, u, v = jelly.box_map(KEEL)
    x, y = np.abs(u - 0.5) * KEEL[2], v * KEEL[3]
    # Further down only shreds of the frill are left, with bare stretches between them.
    side = (u > 0.5) * 9.0
    fringe = 1.5 + 5.5 * step(0.35, 0.65, noise(y / 11, side, 13)) * (0.6 + 0.4 * cell_random((y / 3).astype(int), side, 13))
    colour[at] = mix(mix(np.zeros((*u.shape, 3)) + (164, 100, 50), (140, 80, 38), v), (246, 234, 212), step(1.4, 2.2, x))
    thin = step(1.0, 0.8, v)
    alpha[at] = np.where(x < 0.6 + thin, 225, np.where(x < 0.6 + thin * (fringe - 0.6), 150, 0))


def paint_thread(jelly, colour, alpha, box, number):
    """One tentacle that winds within its strip."""
    at, u, v = jelly.box_map(box)
    column, y = (u * box[2]).astype(int), v * box[3]
    path = np.round(3 + 2.2 * np.sin(y / 15 + 2 * number) * step(0, 0.12, v) + 0.8 * np.sin(y / 6.3 + number)).astype(int)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (214, 150, 118), (250, 240, 226), step(0.0, 0.16, v))
    alpha[at] = np.where(column == path, 225 - 60 * v, 0)


if __name__ == "__main__":
    compass = build()
    compass.write(*paint(compass), compass.animations(period=1.5, squeeze=0.17, inwards=42, flare=10, sway=6, trail=9, shown=1.3))
