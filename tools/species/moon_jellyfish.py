"""Moon jellyfish (Aurelia aurita), a bell of 25 cm: a flat, nearly clear saucer with fine canals, four horseshoes of gonads that
shine through, a fringe of short tentacles and four frilled arms.

    python tools/species/moon_jellyfish.py
"""
import numpy as np

from jellykit import Jelly
from paintkit import cell_random, mix, noise, step

NAME, DIAMETER = "moon_jellyfish", 4.0
PROFILE = [(0.0, 0.33), (0.17, 0.315), (0.32, 0.26), (0.43, 0.17), (0.49, 0.07), (0.50, 0.0)]
GONADS, ARM, FRINGE = (194, 2, 90), (194, 100, 24, 84), (222, 100, 60, 56)


def build():
    jelly = Jelly(NAME, DIAMETER, PROFILE, (288, 192), (96, 96, 94), lobes_from=4, sectors=24)
    jelly.close_hinges()
    jelly.plate("gonads", 0.13, 0.24, GONADS)
    for k in range(4):
        jelly.chain(f"arm_{k}", 45 + 90 * k, 0.045, 0.10, (0, 0.2, 0.42, 0.62), [
            dict(box=ARM, widths=(0.07, 0.15, 0.13, 0.03), spread=0.12, turn=90),
            dict(box=ARM, widths=(0.05, 0.10, 0.09, 0.03), spread=0.12)])
    for k in range(8):
        jelly.chain(f"fringe_{k}", 45 * k, 0.49, 0.0, (0, 0.11, 0.24), [
            dict(box=FRINGE, widths=0.20, side=side, turn=turn, out=-0.02) for side, turn in ((-0.095, 22.5 * -0.5), (0.095, 22.5 * 0.5))], lobe=k, far=1)
    return jelly


def paint(jelly):
    colour, alpha = jelly.canvas()
    mask, t, a = jelly.disc_map()
    # Sixteen canals branch towards the margin; between them the bell is clear.
    main = np.abs(np.sin(8 * a)) * t
    branch = np.abs(np.sin(24 * a + 1.2 * np.sin(9 * t))) * t
    lines = np.maximum(step(0.10, 0.0, main) * 0.8, step(0.22, 0.05, branch) * 0.6 * step(0.45, 0.7, t)) * step(0.32, 0.45, t)
    body = mix(np.broadcast_to((198.0, 216.0, 232.0), colour.shape), (232, 240, 250), step(0.75, 1.0, t))
    colour[mask] = mix(body, (246, 250, 255), lines * 0.8)[mask]
    veil = 74 + 34 * step(0.55, 0.0, t) + 40 * step(0.80, 0.97, t) + 64 * lines + 14 * (noise(t * 9, a * 3) - 0.5)
    alpha[mask] = (veil + 60 * step(0.955, 0.975, t))[mask]

    # The horseshoes are open towards the middle, and lie in the clear jelly of the stomach.
    at, u, v = jelly.box_map(GONADS)
    x, z = 2 * u - 1, 2 * v - 1
    r, angle = np.hypot(x, z), np.arctan2(x, -z)
    shade, cover = np.zeros((*x.shape, 3)) + (206, 200, 224), 44.0 * step(1.0, 0.8, r)
    for k in range(4):
        middle = k * np.pi / 2 + np.pi / 4
        px, pz = x - 0.56 * np.sin(middle), z + 0.56 * np.cos(middle)
        outwards, sideways = px * np.sin(middle) - pz * np.cos(middle), px * np.cos(middle) + pz * np.sin(middle)
        ring = np.abs(np.hypot(outwards, sideways * 0.92) - 0.265)
        horseshoe = step(0.10, 0.05, ring) * ((outwards > -0.10) | (np.abs(sideways) > 0.18))
        frilled = 0.8 + 0.4 * noise(x * 14, z * 14, k)
        shade = mix(shade, np.array((206, 132, 190))[None, None] * frilled[..., None], horseshoe)
        cover = np.maximum(cover, 215 * horseshoe)
    colour[at], alpha[at] = shade, cover

    # Arms: a clear rib with frilled seams.
    at, u, v = jelly.box_map(ARM)
    off = np.abs(2 * u - 1)
    frill = 0.72 + 0.28 * cell_random((v * 20).astype(int), (u > 0.5).astype(int), 3)
    colour[at] = mix(np.zeros((*u.shape, 3)) + (214, 214, 232), (248, 244, 252), step(0.4, 0.8, off))
    alpha[at] = np.where(off < frill, 110 + 80 * step(0.35, 0.75, off) + 40 * step(0.25, 0.0, off), 0) * step(1.05, 0.8, v)

    # Hundreds of tentacles, fine as hair.
    at, u, v = jelly.box_map(FRINGE)
    column = (u * FRINGE[2]).astype(int)
    length = 0.55 + 0.45 * cell_random(column, 0, 7)
    colour[at] = (226, 234, 246)
    alpha[at] = np.where((column % 2 == 0) & (v < length), 150 - 80 * v, 0)
    return colour, alpha


if __name__ == "__main__":
    moon = build()
    moon.write(*paint(moon), moon.animations(period=1.6, squeeze=0.18, inwards=40, sway=5, trail=8))
