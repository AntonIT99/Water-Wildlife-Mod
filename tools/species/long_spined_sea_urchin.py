"""Long-spined sea urchin of the Indo-Pacific (Diadema setosum): model, texture and animation.

    python tools/species/long_spined_sea_urchin.py            writes the three asset files
    python tools/species/long_spined_sea_urchin.py --layout   writes a texture that shows the layout instead

An adult whose shell is 7 cm wide without the spines, 16 units to the block, so 1.12 units, and 0.64 high. The middle of
the shell is over x = 0, z = 0, and the short spines beneath it stand on the ground, y = 0.

The long needles are single faces: a quad from the tip over three corners at the foot, folded along the edge from the tip
to the middle one. The game draws a quad as the two triangles on both sides of just this edge, which gives two walls of a
three-sided needle; the third would never be missed. So the order of the corners matters, and `needle` adds its face
itself. Between their feet stand tufts, sheets on which the texture cuts out several of the short fine spines, each
turned another way. They leave five gaps on the back, in which the white spots lie.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Face, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "long_spined_sea_urchin"
WIDTH, HEIGHT = 256, 256
SIDES = 10
#        radius, height: the outline of the shell from below the vent to the middle of its mouth
OUTLINE = [(0.09, 0.755), (0.35, 0.685), (0.56, 0.425), (0.34, 0.135), (0.0, 0.115)]
HEART = np.array([0, 0.40, 0])
GROUPS = 5
SPOT = 0.27                 # distance of the white spots from the axis
LONG, FAR_LONG = 200, 74    # needles
LOWEST, HIGHEST = -9, 74    # degrees above the horizon in which they point
THICK = 0.058               # side of a needle's triangle at its foot

SHELL_DENSITY = 58          # texels to the unit
BACK, SOLE = (48, 48), (144, 48)
#        radius, height above the shell: the swollen cone round the vent
CONE = [(0.095, -0.03), (0.125, 0.045), (0.105, 0.115), (0.058, 0.150)]
CONE_SIDES = 8
CONE_DENSITY, CONE_MIDDLE = 84, (28, 226)
STRIPS = 14                 # colours of needles, each a strip of its own
STRIP_WIDE, STRIP_HIGH = 8, 92
TUFTS, TUFT_WIDE, TUFT_HIGH, TUFT_DENSITY = 6, 30, 84, 64


def way(elevation, azimuth):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    e, a = np.radians(elevation), np.radians(azimuth)
    return np.array([np.cos(e) * np.sin(a), np.sin(e), -np.cos(e) * np.cos(a)])


def chance(i, seed):
    """-1 to 1, the same every time."""
    return 2 * float(cell_random(i, 5 * seed + 1, seed)) - 1


def surface(direction):
    """Where a line from the heart leaves the shell."""
    flat, up = np.hypot(direction[0], direction[2]), direction[1]
    for (r0, y0), (r1, y1) in zip([(0, 0.765)] + OUTLINE, OUTLINE):
        m = np.array([[flat, r0 - r1], [up, y0 - y1]])
        if abs(np.linalg.det(m)) < 1e-9:
            continue
        far, share = np.linalg.solve(m, (r0, y0 - HEART[1]))
        if far > 0 and -1e-6 <= share <= 1 + 1e-6:
            return HEART + far * direction
    raise ValueError(direction)


def parted(azimuth, amount):
    """Moves a heading away from the nearest of the five gaps, which lie at 0, 72, ... degrees."""
    return azimuth + 11 * amount * np.sin(np.radians(azimuth * GROUPS))


def clear_of_gap(elevation, azimuth):
    """On the back no spine stands within the bare strip that runs out from each white spot."""
    foot = surface(way(elevation, azimuth))
    r, beside = np.hypot(foot[0], foot[2]), (azimuth + 36) % 72 - 36
    if elevation < 30 or r < 0.12:
        return azimuth
    least = np.degrees(np.arcsin(min(0.55, 0.085 / r)))
    return azimuth - beside + np.copysign(max(abs(beside), least), beside)


def corner_of_strip(kind):
    return 194 + STRIP_WIDE * (kind % 7), 2 + (STRIP_HIGH + 4) * (kind // 7)


def corner_of_tuft(kind):
    return 2 + 32 * kind, 100


class Spine:
    def __init__(self, number, elevation, azimuth, length, seed=0):
        self.number, self.seed = number, seed
        azimuth = clear_of_gap(elevation, azimuth)
        self.foot = surface(way(elevation, azimuth))
        self.elevation = float(np.clip(elevation + 9 * step(45, 74, elevation) + 7 * chance(number, seed + 1), -14, 87))
        self.azimuth = azimuth + 7 * chance(number, seed + 2) / max(0.4, np.cos(np.radians(elevation)))
        self.way = way(self.elevation, self.azimuth)
        self.foot = self.foot - 0.06 * self.way
        self.length = length
        if self.way[1] < 0:    # clear of the ground, also when it sways
            self.length = min(length, (self.foot[1] - 0.13) / -self.way[1])
        self.sector = int(((azimuth + 36) % 360) // 72) + 1

    @property
    def tip(self):
        return self.foot + self.length * self.way

    def bone(self):
        # Every third one belongs to a set of its own, which sways against its neighbours.
        if self.number % 3 == 1:
            return f"loose_{self.sector}"
        return f"{'upper' if self.elevation > 34 else 'lower'}_{self.sector}"

    def needle(self, mesh, thick=THICK, mirrored=False):
        up = np.array([0, 1.0, 0]) if self.elevation < 70 else -way(0, self.azimuth)
        ridge = up - (up @ self.way) * self.way
        ridge /= np.linalg.norm(ridge)
        across = np.cross(self.way, ridge)
        feet = [self.foot + thick / np.sqrt(3) * (np.cos(a) * ridge + np.sin(a) * across) for a in np.radians((-120, 0, 120))]
        points = [self.tip, *feet]
        x, y = corner_of_strip(int(cell_random(self.number, 7, self.seed + 3) * 0.999 * STRIPS))
        bottom = y + STRIP_HIGH - 1
        uvs = [(x + 4, y + 0.5), (x + 1, bottom), (x + 4, bottom), (x + 7, bottom)]
        if newell(points) @ ridge < 0:  # turned round by swapping the outer corners, so that the fold stays
            points, uvs = [points[i] for i in (0, 3, 2, 1)], [uvs[i] for i in (0, 3, 2, 1)]
        mesh.faces.append(Face(points, uvs, island="needles", mirrored=mirrored))

    def tuft(self, mesh, wide=1.0):
        along = np.cross((0, 1.0, 0), self.way)
        along /= np.linalg.norm(along)
        roll = np.radians((-1) ** self.number * 45 + 40 * chance(self.number, self.seed + 4))
        side = np.cos(roll) * along + np.sin(roll) * np.cross(self.way, along)
        half = wide * TUFT_WIDE / 2 / TUFT_DENSITY
        x, y = corner_of_tuft(self.number % TUFTS)
        if self.way[1] < 0:    # nor do the sheet's corners reach into it
            self.length = max(0.3, min(self.length, (self.foot[1] - 0.05 - abs(half * side[1])) / -self.way[1]))
        corners = [(self.foot - half * side, (x, y + TUFT_HIGH)), (self.foot + half * side, (x + TUFT_WIDE, y + TUFT_HIGH)),
                   (self.tip + half * side, (x + TUFT_WIDE, y)), (self.tip - half * side, (x, y))]
        mesh.add([p for p, _ in corners], [uv for _, uv in corners], outward=(0.01, 1, 0.02), island="tufts", mirrored=True)


def needles(count, seed):
    """Spread as evenly as seeds in a sunflower, a little loosened, and parted by the five gaps on the back."""
    every = []
    low, high = np.sin(np.radians((LOWEST, HIGHEST)))
    for i in range(count):
        elevation = np.degrees(np.arcsin(low + (high - low) * (i + 0.5) / count))
        azimuth = parted(i * 137.508 % 360 + 6 * chance(i, seed + 5), 0.3 + 0.5 * step(10, 50, elevation))
        reach = np.interp(elevation, [-9, 5, 30, 60, 74], [1.55, 2.05, 2.5, 2.7, 2.6])
        short = cell_random(i, 3, seed + 6)
        length = reach * (1.0 - 0.52 * short ** 1.7)
        every.append(Spine(i, elevation, azimuth, length, seed))
    return every


def tufts():
    every = []
    for elevation, count, turn, length in ((-8, 12, 0, 0.80), (4, 15, 12, 0.98), (22, 15, 0, 1.05), (41, 15, 12, 0.98), (57, 10, 18, 0.86)):
        for k in range(count):
            n = len(every)
            azimuth = parted(turn + 360 * k / count, 0.6 * step(10, 50, elevation))
            every.append(Spine(n, elevation, azimuth, length * (1 + 0.15 * chance(n, 48)), 40))
    return every


def beneath():
    """The short spines on which it stands."""
    every = []
    for k in range(10):
        spine = Spine(k, -36 - 14 * (k % 2), 36 * k + 18, 0.1, 60)
        spine.way = way(-52 - 8 * (k % 2), spine.azimuth)
        spine.length = spine.foot[1] / -spine.way[1]
        every.append(spine)
    for k in range(20):    # and a splayed row, which hides the edge of the shell
        spine = Spine(k, -14 - 8 * (k % 2), 18 * k + 9, 0.1, 70)
        spine.way = way(-19 - 13 * cell_random(k, 2, 71), spine.azimuth)
        spine.length = (spine.foot[1] - 0.01) / -spine.way[1]
        every.append(spine)
    return every


def ring_point(ring, k):
    r, y = OUTLINE[ring]
    return r * way(0, 36 * k) + (0, y, 0)


def add_shell(mesh, every=1, far=False):
    """The back and the underside are each spread out flat from their middle, as far as the way over the shell."""
    def reach(ring, sole):
        ends = OUTLINE[ring:] if sole else [(0, 0.765)] + OUTLINE[:ring + 1]
        return sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(ends, ends[1:])) * SHELL_DENSITY

    def face(corners, sole):
        points = [ring_point(r, k) for r, k in corners]
        uvs = [np.array(SOLE if sole else BACK) + reach(r, sole) * way(0, 36 * k)[[0, 2]] for r, k in corners]
        mesh.add(points, uvs, inside=HEART, island="sole" if sole else "back", attrs=[tuple(p) for p in points], mirrored=far)

    for a, b in ((0, 2), (2, 3)) if far else ((0, 1), (1, 2), (2, 3)):
        for k in range(0, SIDES, every):
            face([(a, k), (b, k), (b, k + every), (a, k + every)], a == 2)
    if far:
        face([(3, 0), (3, 2), (3, 4), (3, 6)], True)
        face([(3, 0), (3, 6), (3, 8)], True)
    else:
        for ks in ((0, 1, 2, 3), (0, 3, 4, 9), (4, 5, 8, 9), (5, 6, 7, 8)):
            face([(3, k) for k in ks], True)


def add_cone(mesh, far=False):
    rings = [CONE[0], CONE[3]] if far else CONE
    foot, each = OUTLINE[0][1], 2 if far else 1
    whole = [(0, CONE[-1][1])] + CONE[::-1]

    def corner(r, y, k):
        a = whole.index((r, y))
        out = sum(np.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(whole[:a], whole[1:a + 1])) * CONE_DENSITY
        turned = way(0, 360 / CONE_SIDES * k)
        return r * turned + (0, foot + y, 0), np.array(CONE_MIDDLE) + out * turned[[0, 2]]

    def face(corners):
        mesh.add([p for p, _ in corners], [uv for _, uv in corners], inside=(0, foot, 0), island="cone", attrs=[tuple(p) for p, _ in corners], mirrored=far)
    for low, high in zip(rings, rings[1:]):
        for k in range(0, CONE_SIDES, each):
            face([corner(*low, k), corner(*low, k + each), corner(*high, k + each), corner(*high, k)])
    lids = ((0, 2, 4, 6),) if far else ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))
    for ks in lids:
        face([corner(*rings[-1], k) for k in ks])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", tuple(HEART))
    for tier in ("lower", "upper", "loose"):
        for i in range(GROUPS):
            model.bone(f"{tier}_{i + 1}", "body", tuple(HEART))
    model.far = {name: Mesh() for name in model.bones if name != "root"}
    add_shell(body)
    add_cone(body)
    add_shell(model.far["body"], 2, far=True)
    add_cone(model.far["body"], far=True)
    for spine in beneath():
        spine.needle(body, 0.8 * THICK)
    long = needles(LONG, 1)
    for spine in long:
        spine.needle(model.mesh(spine.bone()))
    for spine in needles(FAR_LONG, 1):
        spine.needle(model.far[spine.bone()], 0.125, mirrored=True)
    for i, spine in enumerate(tufts()):
        spine.tuft(model.mesh(spine.bone()))
        if i % 5 in (0, 2, 3):
            spine.tuft(model.far[spine.bone()], 1.25)
    return model, long


# ---------------------------------------------------------------------------------------------
# Texture

#         foot,         shaft,        towards the tip: black, with a sheen of blue, violet or green in the light
BLUE = [(16, 16, 26), (28, 29, 46), (20, 19, 29)]
VIOLET = [(18, 14, 25), (31, 26, 42), (25, 19, 29)]
GREEN = [(14, 18, 26), (22, 35, 42), (19, 21, 28)]
SHEEN = [BLUE, VIOLET, BLUE, GREEN, VIOLET, BLUE, VIOLET]
DEPTH = (13, 11, 20)


def paint_needles(colour, painted):
    """Each wall is darker towards its edge. Two of the strips have the faint grey bands that some spines keep from youth."""
    for kind in range(STRIPS):
        x0, y0 = corner_of_strip(kind)
        ys, xs = np.mgrid[0:STRIP_HIGH, 0:STRIP_WIDE]
        s = 1 - (ys + 0.5) / STRIP_HIGH                 # 0 at the foot, 1 at the tip
        q = np.abs(xs + 0.5 - 4) / (0.5 + 3 * (1 - s))  # 0 on the ridge, 1 on the edges
        strip = ramp(s, [0.03, 0.40, 1.0], SHEEN[kind % len(SHEEN)])
        if kind in (4, 9):
            strip = mix(strip, (88, 80, 92), 0.40 * ((s * 7.5 + 0.13 * kind) % 1 < 0.36) * step(0.12, 0.25, s))
        light = 1.06 - 0.26 * np.minimum(q, 1.2) + 0.24 * (cell_random(kind, 5, 12) - 0.5)
        colour[y0:y0 + STRIP_HIGH, x0:x0 + STRIP_WIDE], painted[y0:y0 + STRIP_HIGH, x0:x0 + STRIP_WIDE] = strip * light[..., None], True


def paint_tufts(colour, painted):
    """Five fine spines each, two texels thick and one at the tip."""
    for kind in range(TUFTS):
        left, top = corner_of_tuft(kind)
        for i in range(5):
            r = [cell_random(kind, i, seed) for seed in (41, 42, 43, 44)]
            foot, end = 4 + (i + 0.5) / 5 * (TUFT_WIDE - 8), 0.8 + (i + 0.2 + 0.6 * r[0]) / 5 * (TUFT_WIDE - 1.6)
            high = 0 if i == kind % 5 else int(4 + 26 * r[1])
            shade = SHEEN[int(r[2] * 6.99)]
            for y in range(high, TUFT_HIGH):
                s = 1 - (y - high) / (TUFT_HIGH - high)
                first = int(np.floor(foot + (end - foot) * s - (0.5 if s < 0.55 else 0)))
                for px in range(max(first, 0), min(first + (2 if s < 0.55 else 1), TUFT_WIDE)):
                    colour[top + y, left + px] = ramp(s, [0.05, 0.5, 1.0], shade) * (0.90 + 0.2 * r[3])
                    painted[top + y, left + px] = True


def spread(middle, density):
    """Distance from the middle in units along the surface, and the heading, of every texel."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    x, y = (xs + 0.5 - middle[0]) / density, (ys + 0.5 - middle[1]) / density
    return x, y, np.hypot(x, y), np.degrees(np.arctan2(x, -y))


def stubble(colour, x, y, seed, first, last, tint):
    """The feet of the many small spines, painted as short strokes that run outwards."""
    n = 330
    for i in range(n):
        out = np.sqrt(first ** 2 + (last ** 2 - first ** 2) * (i + 0.5) / n)
        a = np.radians(i * 137.508)
        foot = out * np.array([np.sin(a), -np.cos(a)])
        a += 0.35 * chance(i, seed)
        tip = foot + 0.075 * np.array([np.sin(a), -np.cos(a)])
        distance, along = paintkit.segment_distance(x, y, foot, tip)
        colour = np.where((distance < 0.012)[..., None], ramp(along, [0, 1], tint) * (1 + 0.15 * chance(i, seed + 1)), colour)
    return colour


def paint_back():
    x, y, out, around = spread(BACK, SHELL_DENSITY)
    colour = mix(np.full((HEIGHT, WIDTH, 3), DEPTH, float), (22, 18, 34), noise(x * 14, y * 14, 51))
    colour = stubble(colour, x, y, 52, 0.12, 0.72, [(18, 17, 30), (38, 36, 58)])
    sector = (around + 36) % 72 - 36
    beside, ahead = out * np.sin(np.radians(sector)), out * np.cos(np.radians(sector))
    # The gaps are bare and black, each with a white spot and beside it lines of iridescent blue dots.
    bare = step(0.075, 0.05, np.abs(beside)) * (out < 0.56) * (out > 0.1)
    colour = mix(colour, DEPTH, 0.85 * bare)
    dots = (np.abs(np.abs(beside) - 0.014 - 0.16 * np.abs(ahead - 0.12)) < 0.0095) & ((ahead * SHELL_DENSITY).astype(int) % 4 < 2) & (ahead > SPOT + 0.05) & (ahead < 0.55)
    colour = mix(colour, (44, 92, 214), 0.92 * dots)
    ring = (np.abs(out - 0.19) < 0.011) & (np.abs(sector) > 9) & ((np.abs(sector) / 6).astype(int) % 2 == 0)
    colour = mix(colour, (44, 84, 200), 0.85 * ring)
    white = np.hypot(beside, (ahead - SPOT) * 0.85) < 0.040
    return mix(colour, (240, 244, 250), white)


def paint_sole():
    """Dark violet, with five double rows of tube feet, and the mouth with its five teeth."""
    x, y, out, around = spread(SOLE, SHELL_DENSITY)
    colour = mix(np.full((HEIGHT, WIDTH, 3), (24, 18, 32.0)), (32, 24, 42), noise(x * 14, y * 14, 61))
    colour = stubble(colour, x, y, 62, 0.22, 0.68, [(24, 20, 34), (42, 36, 58)])
    sector = np.abs(around % 72 - 36)
    side = out * np.sin(np.radians(sector))
    feet = (out > 0.20) & (out < 0.5) & (np.abs(side - 0.028) < 0.010) & ((out * SHELL_DENSITY).astype(int) % 3 == 0)
    colour = mix(colour, (112, 84, 104), 0.8 * feet)
    colour = mix(colour, (46, 34, 46), step(0.175, 0.155, out))
    colour = mix(colour, (20, 14, 22), step(0.095, 0.080, out))
    tooth = out * np.sin(np.radians(np.abs((around + 36) % 72 - 36)))
    return mix(colour, (220, 214, 200), (out < 0.072) & (out > 0.012) & (tooth < 0.011))


def paint_cone():
    """Violet black and finely frosted, with the bright orange ring round the opening."""
    x, y, out, _ = spread(CONE_MIDDLE, CONE_DENSITY)
    colour = ramp(out, [0.05, 0.10, 0.17, 0.25], [(96, 62, 92), (62, 44, 76), (40, 32, 58), (18, 15, 28)])
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = colour * (0.92 + 0.16 * cell_random(xs, ys, 71))[..., None]
    colour = mix(colour, (244, 124, 26), step(0.071, 0.058, out))
    colour = mix(colour, (255, 178, 62), step(0.046, 0.038, out))
    return mix(colour, (16, 8, 10), out < 0.029)


def paint(model):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("back", paint_back), ("sole", paint_sole), ("cone", paint_cone)):
        mask, _ = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter()[mask]
        painted |= mask
    colour, painted = paintkit.bleed(colour, painted, 2)
    paint_needles(colour, painted)
    paint_tufts(colour, painted)
    return colour, painted


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def leaned(azimuth, lift, sweep):
    """Spines that stand towards `azimuth`, raised and turned to the right by so many degrees, in the angles of an animation file."""
    axis, a, y = np.cross(way(0, azimuth), (0, 1, 0)), np.radians(lift), np.radians(-sweep)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    raised = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    m = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ raised
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def animations():
    """Slow waves run round the coat. The loose set between them moves twice as often and the other way round. All turn
    about the middle of the shell, so the feet glide a little along it and never leave it."""
    clip = animkit.Clip(8.0, 32)
    for i in range(GROUPS):
        azimuth, lag = 72 * i, 144 * i
        clip.rotate(f"lower_{i + 1}", lambda p, z=azimuth, g=lag: leaned(z, 0.9 + 1.7 * sine(p, 1, g), 3.2 * sine(p, 1, g + 80)))
        clip.rotate(f"upper_{i + 1}", lambda p, z=azimuth, g=lag: leaned(z, 4.0 * sine(p, 1, g + 50), 3.2 * sine(p, 1, g + 130)))
        clip.rotate(f"loose_{i + 1}", lambda p, z=azimuth, g=lag: leaned(z, 1.0 + 1.8 * sine(p, 2, 200 - g), 3.0 * sine(p, 1, 260 - g)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    urchin, coat = build()
    tips = np.array([spine.tip for spine in coat])
    print(f"{len(urchin.faces())} faces, {urchin.far_faces()} from afar; tips from {tips.min(axis=0).round(2)} to {tips.max(axis=0).round(2)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", urchin.json(bounds=(0.45, 0.3, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(urchin) if args.layout else paint(urchin)))
    clash = int((paintkit.coverage(urchin.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
