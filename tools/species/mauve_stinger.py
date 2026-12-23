"""Mauve stinger (Pelagia noctiluca), a bell of 8 cm: a deep dome of pale mauve jelly, sown with rust-red warts that run in
rows to the lappets of its margin. The pink stomach with its gonads shines through. Below hang four stout arms, warty
outside and frilled along their inner edges, and only eight thin tentacles, each between two lappets.

    python tools/species/mauve_stinger.py
"""
import math

import numpy as np

from jellykit import Jelly
from paintkit import cell_random, mix, noise, step

NAME, DIAMETER = "mauve_stinger", 1.28
PROFILE = [(0.0, 0.60), (0.18, 0.565), (0.34, 0.465), (0.445, 0.32), (0.497, 0.15), (0.478, 0.0)]
GONADS, RIB, FRILLS, TENTACLE = (2, 130, 60), (130, 2, 16, 164), ((150, 2, 14, 164), (168, 2, 14, 164)), (186, 2, 3, 164)
JELLY, FLUSH, WART = (234, 182, 220), (232, 132, 184), (140, 34, 58)

# An arm at its joints: how far down, how far out, half the width of its rib, and how far the frills reach sideways and inwards.
ARM_AT, ARM_OUT = (0.0, 0.50, 1.05, 1.65, 2.25), (0.0, 0.02, 0.10, 0.20, 0.34)
RIB_HALF, FRILL_SIDE, FRILL_IN = (0.095, 0.082, 0.074, 0.058, 0.014), (0.095, 0.13, 0.19, 0.17, 0.05), (0.02, 0.10, 0.15, 0.13, 0.04)
ARM_RADIUS = 0.095
# How far a wall of an arm reaches past its joint, below the start of the next one, so that no slit opens where the arm bends.
OVERLAP = 0.017


class Stinger(Jelly):
    """Its arms are gutters. A strip of the kit has a middle and a width; a wall of a gutter needs both its edges, so that it
    meets the next wall at every joint. Such a strip states them as `edges`: (sideways, outwards) at every joint."""

    def _ribbon(self, strip, joints, i):
        if "edges" not in strip:
            return super()._ribbon(strip, joints, i)
        x, y, wide, high = strip["box"]
        edges = np.asarray(strip["edges"], float)
        if len(joints) == 2:
            # One face for the whole arm. It ends as wide as the arm is at its last joint but one, or it would end in a point.
            edges = np.stack([edges[:, 0], edges[:, -2] + 0.5 * (edges[:, -1] - edges[:, -2]).mean(axis=0)], axis=1)
        past = OVERLAP * self.diameter if i + 2 < len(joints) else 0.0
        points, uvs = [], []
        for down, sides in ((joints[i], (0, 1)), (joints[i + 1] + past, (1, 0))):
            share = (down - joints[i]) / (joints[i + 1] - joints[i])
            for side in sides:
                sideways, out = (edges[side][i] + (edges[side][i + 1] - edges[side][i]) * share) * self.diameter
                points.append(np.array([sideways, -down, -out]))
                uvs.append((x + wide * side, y + high * down / joints[-1]))
        return points, uvs

    def arm(self, name, azimuth, length, drift):
        """At the top the ribs of all four arms meet edge to edge and form the stalk of the mouth."""
        down = np.array(ARM_AT) * length
        side, out = drift * (down / down[-1]) ** 2, np.array(ARM_OUT) * length
        half, wide, deep = np.array(RIB_HALF), np.array(FRILL_SIDE), np.array(FRILL_IN)
        ridge = np.stack([side, out + 0.55 * half], axis=1)
        x, y, width, height = RIB
        strips = []
        for sign, box, frill in ((-1, (x, y, width / 2, height), FRILLS[0]), (1, (x + width, y, -width / 2, height), FRILLS[1])):
            edge = np.stack([side + sign * half, out], axis=1)
            seam = np.stack([side + sign * wide, out - deep], axis=1)
            strips += [dict(box=box, edges=(edge, ridge), widths=1), dict(box=frill, edges=(edge, seam), widths=1)]
        bones = self.chain(name, azimuth, ARM_RADIUS, 0.19, down, strips, far=1)
        # The joints follow the curve of the arm, so that its walls do not part where it bends.
        for bone, sideways, outwards, inwards in zip(bones[1:], side[1:], out[1:], deep[1:]):
            pivot = self.model.bones[bone].pivot
            self.model.bones[bone].pivot = np.asarray(pivot, float) + np.array([sideways, 0, -(outwards - 0.4 * inwards)]) * self.diameter


def build():
    jelly = Stinger(NAME, DIAMETER, PROFILE, (192, 192), (64, 64, 62), lobes_from=4)
    jelly.plate("gonads", 0.15, 0.40, GONADS, dome=0.30, sides=8)
    for k, (length, drift) in enumerate(((1.0, 0.10), (0.88, -0.07), (0.96, 0.12), (0.82, -0.10))):
        jelly.arm(f"arm_{k}", 45 + 90 * k, length, drift)
    for k in range(8):
        length = (4.0, 3.4, 3.8, 3.2, 3.9, 3.5, 3.7, 3.3)[k]
        jelly.chain(f"tentacle_{k}", 45 * k, 0.474, 0.055, np.array((0, 0.16, 0.42, 0.70, 1.0)) * length, [
            dict(box=TENTACLE, widths=(0.036, 0.030, 0.026, 0.022, 0.016), turn=turn, end=end) for turn, end in ((45, 1.0), (-45, 0.7))], lobe=k, far=1)
    return jelly


def warts(jelly, t, a):
    """How much of a texel is wart. They sit in staggered rows, long in the direction of the margin and denser towards it.
    Sizes are measured on the bell and not on its picture, which is wider at the margin than the bell is."""
    cover = np.zeros(t.shape)
    length = np.hypot(*np.diff(np.asarray(PROFILE), axis=0).T).sum()
    across = lambda way: np.interp(way, jelly.way, jelly.rings[:, 0] / jelly.diameter)
    for row, (way, count) in enumerate(((0.05, 4), (0.14, 9), (0.23, 14), (0.32, 20), (0.41, 26), (0.50, 32), (0.59, 32), (0.68, 32), (0.77, 32))):
        for i in range(count):
            shift, slip, size = (cell_random(i, row, seed) - 0.5 for seed in (1, 2, 3))
            at, turn = way + 0.035 * slip, (i + 0.5 * (row % 2) + 0.45 * shift) * math.tau / count
            sideways = ((a - turn + math.pi) % math.tau - math.pi) * across(at)
            reach = np.hypot(sideways / (0.0135 + 0.006 * size), (t - at) * length / (0.024 + 0.014 * size))
            cover = np.maximum(cover, reach < 1)
    # On the lappets small ones crowd into two tongues each, three abreast.
    for row, way in enumerate((0.845, 0.895, 0.945)):
        for i in range(96):
            turn = (i // 3 + 0.5 + 0.23 * (i % 3 - 1)) * math.tau / 32
            sideways = ((a - turn + math.pi) % math.tau - math.pi) * across(way)
            low = 0.018 * (i % 3 == 1)
            cover = np.maximum(cover, np.hypot(sideways / 0.0085, (t - way - low) * length / 0.017) < 1)
    return cover


def paint(jelly):
    colour, alpha = jelly.canvas()
    mask, t, a = jelly.disc_map()
    # The clefts lie at the eight tentacles and halfway between them; each of the sixteen lappets has a shallow notch.
    cleft, notch = np.abs(np.sin(8 * a)), np.abs(np.cos(8 * a))
    edge = 1.0 - 0.07 * step(0.50, 0.0, cleft) - 0.035 * step(0.40, 0.0, notch)
    body = mix(np.broadcast_to(np.array(JELLY, float), colour.shape), FLUSH, 0.8 * step(0.45, 0.95, t))
    # The jelly is redder below the tongues of warts on the lappets, and clear between them.
    tongue = step(0.35, 0.75, np.abs(np.sin(16 * a))) * step(0.76, 0.88, t)
    spots = warts(jelly, t, a)
    veil = 100 + 20 * (noise(t * 7, a * 2) - 0.5) + 30 * step(0.50, 0.85, t) + 45 * tongue
    colour[mask] = mix(mix(body, (214, 104, 146), 0.6 * tongue), WART, spots)[mask]
    alpha[mask] = np.where(t < edge, np.maximum(veil, 232 * spots), 0)[mask]

    # The stomach glows pink; the gonads lie on it as four frilled bands.
    at, u, v = jelly.box_map(GONADS)
    x, z = 2 * u - 1, 2 * v - 1
    r, angle = np.hypot(x, z), np.arctan2(x, -z)
    wave = 0.62 + 0.10 * np.sin(20 * angle) + 0.05 * np.sin(33 * angle)
    band = step(0.24, 0.15, np.abs(r - wave)) * step(0.12, 0.30, np.abs(np.sin(2 * angle)))
    folds = 0.85 + 0.3 * noise(angle * 12, r * 3, 4)
    colour[at] = mix(np.zeros((*x.shape, 3)) + (240, 160, 186), np.array((208, 62, 134))[None, None] * folds[..., None], band)
    alpha[at] = (50 + 70 * step(0.10, 0.45, r) + 95 * band) * step(1.02, 0.86, r)

    # Outside an arm is firm and warty; the ridge is the right edge of the picture's left half, and the other way round.
    at, u, v = jelly.box_map(RIB)
    across, down = np.floor(u * RIB[2]).astype(int), np.floor(v * RIB[3]).astype(int)
    column = across // 2
    row = down + (3 * cell_random(column, 0, 6)).astype(int) + 3 * (column % 2)
    dots = (row % 6 < 2 + (cell_random(column, row // 6, 8) < 0.4)) & (cell_random(column, row // 6, 9) < 0.72) & ((across % 2 == 0) | (cell_random(column, row // 6, 10) < 0.45))
    skin = mix(np.zeros((*u.shape, 3)) + (226, 150, 178), (206, 112, 172), v)
    colour[at] = mix(skin, (146, 46, 70), dots * 0.9)
    alpha[at] = np.where(dots, 235, 190)

    # The frills are thin and ruffled: folds run across them to a pale seam.
    for number, box in enumerate(FRILLS):
        at, u, v = jelly.box_map(box)
        row = np.floor(v * box[3])
        ruffle = lambda across: 0.5 + 0.5 * np.sin(0.72 * row + 1.8 * np.sin(0.19 * row + number) - 3.0 * across)
        fold, reach = ruffle(u), 0.70 + 0.30 * ruffle(1.0)
        seam = step(reach - 0.22, reach - 0.12, u)
        colour[at] = mix(mix(np.zeros((*u.shape, 3)) + (196, 92, 168), (234, 158, 208), fold), (252, 220, 242), 0.85 * seam)
        alpha[at] = np.where(u < reach, 135 + 40 * fold + 45 * seam, 0)

    at, u, v = jelly.box_map(TENTACLE)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (186, 62, 112), (214, 130, 190), v)
    alpha[at] = 225 - 60 * v
    return colour, alpha


def animations(jelly):
    clips = jelly.animations(period=1.0, squeeze=0.26, inwards=46, flare=8, sway=6, trail=12, shown=1.7)
    for k in range(4):
        # The arms are stout and bend less than the tentacles.
        for key in ("idle", "swim", "dart", "book"):
            for joint in range(4):
                bend = clips[key].bones[f"arm_{k}_{joint}"]["rotation"]
                bend.update({time: [round(0.65 * angle, 3) for angle in angles] for time, angles in bend.items()})
        # On land the curve of an arm would point upwards; it lies as flat as the rest of the heap.
        clips["flop"].hold(f"arm_{k}_0", "scale", (1, 0.42, 0.35))
        for joint, down in ((1, 14), (2, 10), (3, 6)):
            clips["flop"].hold(f"arm_{k}_{joint}", "rotation", (down, 0, 16 * math.sin(1.7 * k + 2.1 * joint)))
    return clips


if __name__ == "__main__":
    stinger = build()
    stinger.write(*paint(stinger), animations(stinger))
