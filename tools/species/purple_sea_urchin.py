"""Purple sea urchin of the Mediterranean (Paracentrotus lividus): model, texture and animation.

    python tools/species/purple_sea_urchin.py            writes the three asset files
    python tools/species/purple_sea_urchin.py --layout   writes a texture that shows the layout instead

An adult with a shell 5 cm wide without its spines, 16 units to the block, so 0.8 units; with them it is about
10 cm across. It stands on the short spines beneath, y = 0, with its middle at x = 0, z = 0.

The coat has two layers. The strong spines are slim pyramids with three sides, in staggered rows whose numbers are
multiples of five. Between them stand tufts: thin sheets on which three or four finer spines are cut out by the
texture, turned in different ways, so that some show their broad side from everywhere. The shell between has short
spines painted on.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "purple_sea_urchin"
WIDTH, HEIGHT = 256, 256
DENSITY = 60                # texels to the unit on the strong spines, which have no pattern
FINE = 120                  # on the shell and on the tufts, whose spines end in a single texel
RADIUS = 0.40               # of the shell
SIDES = 10

#        radius, height: the outline of the shell from the middle of its back to the middle of its mouth
OUTLINE = [(0.0, 0.485), (0.245, 0.435), (0.40, 0.275), (0.265, 0.115), (0.0, 0.105)]
HEART = np.array([0, 0.225, 0])  # the point from which the spines seem to spread

#        elevation, how many, length, turn: strong spines
SPIKES = [(-15, 10, 0.37, 0), (5, 10, 0.43, 18), (25, 10, 0.42, 0), (45, 10, 0.39, 18), (64, 5, 0.37, 0), (84, 2, 0.36, 40)]
#        elevation, how many, length, turn, roll: 0 a sheet that lies along the row, 90 one that stands across it
TUFTS = [(-24, 10, 0.30, 0, 12), (-6, 10, 0.37, 18, 50), (14, 10, 0.39, 0, 50), (36, 10, 0.37, 18, 40),
         (55, 10, 0.35, 9, 40), (75, 5, 0.34, 30, 20), (24, 5, 0.38, 36, 30)]
BENEATH = [(-38, 5, 18), (-30, 5, 54)]
THICK = 0.056               # the side of a spike's triangle at its foot
TUFT_WIDE = 26              # texels
SINK = 0.035                # how deep spines begin below the shell, so that no gap opens when they lean
GROUPS = 5

BACK, SOLE = (64, 64), (64, 192)  # the middle of the shell's back and underside in the texture
KINDS = 12                  # colours of strong spines, each a strip of its own
TUFT_KINDS = 8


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
    for (r0, y0), (r1, y1) in zip(OUTLINE, OUTLINE[1:]):
        m = np.array([[flat, r0 - r1], [up, y0 - y1]])
        if abs(np.linalg.det(m)) < 1e-9:
            continue
        far, share = np.linalg.solve(m, (r0, y0 - HEART[1]))
        if far > 0 and -1e-6 <= share <= 1 + 1e-6:
            return HEART + far * direction
    raise ValueError(direction)


def frame(direction):
    """Two directions across a spine: along its row, and up the shell."""
    along = np.cross((0, 1.0, 0), direction)
    along /= np.linalg.norm(along)
    return along, np.cross(direction, along)


class Spine:
    """A strong spine, or a tuft of fine ones if `roll` is given."""

    def __init__(self, number, row, elevation, azimuth, length, roll=None):
        seed = 1 if roll is None else 11
        self.number, self.row, self.roll = number, row, roll
        elevation = elevation + 4.5 * chance(number, seed)
        azimuth = azimuth + 5.5 * chance(number, seed + 1) / max(0.35, np.cos(np.radians(elevation)))
        self.azimuth = azimuth % 360
        self.way = way(elevation, azimuth)
        self.length = length * (1 + 0.15 * chance(number, seed + 2)) + SINK
        self.foot = surface(self.way) - SINK * self.way
        loose = 7 if roll is None else 14 if elevation < 62 else 9   # none points exactly away from the middle
        self.way = way(max(elevation + loose * chance(number, seed + 4), -28), azimuth + loose * chance(number, seed + 5) / max(0.35, np.cos(np.radians(elevation))))
        if self.way[1] < 0:   # clear of the ground, also when it leans
            self.length = min(self.length, (self.foot[1] - (0.045 if roll is None else 0.090)) / -self.way[1])
        self.tip = self.foot + self.length * self.way
        self.kind = int(cell_random(number, 3, seed + 3) * (KINDS if roll is None else TUFT_KINDS))
        self.bone = f"spines_{'upper' if elevation > 35 else 'lower'}_{int(((self.azimuth + 180 / GROUPS) % 360) // (360 / GROUPS)) + 1}"

    def spike(self, mesh, thick=THICK):
        along, up = frame(self.way)
        turn = np.radians(120 * cell_random(self.number, 9, 5))
        wide = thick / np.sqrt(3) * (1 + 0.12 * chance(self.number, 6))
        feet = [self.foot + wide * (np.cos(turn + k * 2 * np.pi / 3) * along + np.sin(turn + k * 2 * np.pi / 3) * up) for k in range(3)]
        left, top = strip(self.kind)
        long = self.length * DENSITY
        uvs = [(left + 0.6, top + long), (left + 4.4, top + long), (left + 2.5, top)]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            mesh.add([feet[a], feet[b], self.tip], uvs, inside=(self.foot + self.tip) / 2, island="spikes", mirrored=True)

    def tuft(self, mesh):
        along, up = frame(self.way)
        roll = np.radians(self.roll * (-1) ** self.number + 14 * chance(self.number, 17))
        side = np.cos(roll) * along + np.sin(roll) * up
        half = TUFT_WIDE / 2 / FINE
        left, top = tuft_corner(self.kind)
        long = self.length * FINE
        points = [self.foot - half * side, self.foot + half * side, self.tip + half * side, self.tip - half * side]
        uvs = [(left, top + long), (left + TUFT_WIDE, top + long), (left + TUFT_WIDE, top), (left, top)]
        mesh.add(points, uvs, outward=(0.01, 1, 0.02), island="tufts", mirrored=True)

    def blade(self, mesh):
        """From afar: one triangle, turned so that it is seen from above and from the side."""
        along, up = frame(self.way)
        roll = np.radians(55 * chance(self.number, 23))
        side = 0.042 * (np.cos(roll) * along + np.sin(roll) * up)
        left, top = strip(self.kind)
        long = self.length * DENSITY
        mesh.add([self.foot - side, self.foot + side, self.tip], [(left + 0.6, top + long), (left + 4.4, top + long), (left + 2.5, top)],
                 outward=(0.01, 1, 0.02), island="spikes", mirrored=True)


def strip(kind):
    return 130 + 5 * kind, 1


def tuft_corner(kind):
    return 130 + 30 * (kind % 4), 40 + 63 * (kind // 4)


def spines():
    strong, fine, below = [], [], []
    for row, (elevation, count, length, turn) in enumerate(SPIKES):
        strong += [Spine(len(strong) + k, row, elevation, turn + 360 * k / count, length) for k in range(count)]
    for row, (elevation, count, length, turn, roll) in enumerate(TUFTS):
        fine += [Spine(len(fine) + k, row, elevation, turn + 360 * k / count, length, roll) for k in range(count)]
    for elevation, count, turn in BENEATH:
        for k in range(count):
            spine = Spine(200 + len(below), 9, elevation, turn + 360 * k / count, 0.1)
            spine.way = way(-64, spine.azimuth)
            spine.length = spine.foot[1] / -spine.way[1]   # it ends on the ground
            spine.tip = spine.foot + spine.length * spine.way
            below.append(spine)
    return strong, fine, below


def shell_point(ring, k):
    r, y = OUTLINE[ring]
    a = 2 * np.pi * k / SIDES
    return np.array([r * np.sin(a), y, -r * np.cos(a)])


def shell_uv(ring, k):
    """The back and the underside are each spread out flat from their middle, as far as the way over the shell."""
    ends = OUTLINE[:ring + 1] if ring <= 2 else OUTLINE[ring:][::-1]
    if ring == 2 and k < 0:   # the edge as part of the underside
        ends, k = OUTLINE[2:][::-1], -k - 1
    way_there = sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(ends, ends[1:]))
    a, middle = 2 * np.pi * k / SIDES, BACK if ends[0] == OUTLINE[0] else SOLE
    return middle[0] + way_there * FINE * np.sin(a), middle[1] - way_there * FINE * np.cos(a)


def add_shell(mesh, far=False):
    middle = (0, 0.28, 0)

    def face(corners, island):
        points = [shell_point(r, k) for r, k in corners]
        uvs = [shell_uv(r, -k - 1) if island == "sole" and r == 2 else shell_uv(r, k) for r, k in corners]
        mesh.add(points, uvs, inside=middle, island=island, attrs=[tuple(p) for p in points], mirrored=far)

    each = 2 if far else 1
    for k in range(0, SIDES, each):
        m = k + each
        if far:
            face([(0, 0), (2, k), (2, m)], "back")
            face([(2, k), (3, k), (3, m), (2, m)], "sole")
            continue
        face([(0, 0), (1, k), (1, m)], "back")
        face([(1, k), (2, k), (2, m), (1, m)], "back")
        face([(2, k), (3, k), (3, m), (2, m)], "sole")
    if far:
        face([(3, 0), (3, 2), (3, 4), (3, 6)], "sole")
        face([(3, 0), (3, 6), (3, 8)], "sole")
        return
    for a in (1, 3, 5, 7):   # the underside is nearly flat
        face([(3, 0), (3, a), (3, a + 1), (3, (a + 2) % SIDES)], "sole")


def build():
    strong, fine, below = spines()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0.27, 0))
    model.far["body"] = Mesh()
    add_shell(body)
    add_shell(model.far["body"], far=True)
    for tier, elevation in (("lower", 5), ("upper", 57)):
        for i in range(GROUPS):
            name = f"spines_{tier}_{i + 1}"
            model.bone(name, "body", surface(way(elevation, 360 * i / GROUPS)))
            model.far[name] = Mesh()
    for spine in below:
        spine.spike(body, 0.6 * THICK)
    for spine in strong:
        spine.spike(model.mesh(spine.bone))
        spine.blade(model.far[spine.bone])
    for i, spine in enumerate(fine):
        spine.tuft(model.mesh(spine.bone))
        if i % 5 in (0, 2, 3):
            spine.tuft(model.far[spine.bone])
    return model


# ---------------------------------------------------------------------------------------------
# Texture

#          foot, lower half, upper half, tip
VIOLET = [(68, 20, 64), (116, 36, 112), (142, 52, 138), (188, 118, 184)]
BROWN = [(64, 20, 44), (108, 34, 72), (132, 50, 92), (178, 112, 146)]
DEPTH = (44, 17, 45)


def spine_colour(along, tone, brown):
    """`along` 0 at the foot, 1 at the tip."""
    stops = [0.0, 0.35, 0.78, 1.0]
    return mix(ramp(along, stops, VIOLET), ramp(along, stops, BROWN), brown) * tone


def paint_spikes(colour, painted):
    for kind in range(KINDS):
        left, top = strip(kind)
        tone, brown = 0.84 + 0.32 * cell_random(kind, 0, 31), cell_random(kind, 0, 38) * 0.9
        ys, xs = np.mgrid[0:36, 0:5]
        along = np.clip(1 - ys / 27.0, 0, 1)
        groove = np.where((xs + kind) % 2 == 0, 0.95, 1.04)   # the fine ribs along a spine
        colour[top:top + 36, left:left + 5] = spine_colour(along, tone, brown) * groove[..., None]
        painted[top:top + 36, left:left + 5] = True


def paint_tufts(colour, painted):
    """Three or four spines, spread a little, four texels thick at the foot and one at the tip."""
    for kind in range(TUFT_KINDS):
        left, top = tuft_corner(kind)
        count = 4 if kind % 4 else 3
        for i in range(count):
            r = [cell_random(kind, i, seed) for seed in (41, 42, 43, 44)]
            foot = (i + 0.5) / count * (TUFT_WIDE - 8) + 4
            end = 1 + (i + 0.5 + 0.6 * (r[0] - 0.5)) / count * (TUFT_WIDE - 2)
            high = 0 if i == kind % count else int(2 + 15 * r[1])
            tone, brown = 0.74 + 0.34 * r[2], 0.9 * r[3]
            for y in range(high, 61):
                along = 1 - (y - high) / (54 - high)
                x = foot + (end - foot) * along
                wide = 4.2 - 3.2 * max(along, 0)
                first = min(int(np.floor(x - wide / 2 + 0.5)), int(np.floor(x)))
                for px in range(max(first, 0), min(max(int(np.floor(x + wide / 2 + 0.5)), first + 1), TUFT_WIDE)):
                    colour[top + y, left + px] = spine_colour(max(along, 0), tone * (0.94 if px == first and wide > 1.6 else 1.02), brown)
                    painted[top + y, left + px] = True


def spread(middle):
    """Distance from the middle and direction of every texel, 60 steps of distance to the unit."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    x, y = (xs + 0.5 - middle[0]) * DENSITY / FINE, (ys + 0.5 - middle[1]) * DENSITY / FINE
    return x, y, np.hypot(x, y), np.degrees(np.arctan2(x, -y))


def draw_spines(colour, x, y, rings, seed, tint):
    """Short spines as strokes that run outwards and become thinner, in rows of (distance, how many, length).
    `tint` gives the colour from how far along a spine a texel is, a random number for each spine, and its row."""
    todo = [(cell_random(row, k, seed), row, k) for row in range(len(rings)) for k in range(rings[row][1])]
    for _, row, k in sorted(todo):
        near, count, long = rings[row]
        r = [2 * float(cell_random(row, k, seed + i)) - 1 for i in range(1, 6)]
        a = np.radians(360 * (k + 0.5 * (row % 2) + 0.22 * r[0]) / count)
        foot = (near + 0.8 * r[1]) * np.array([np.sin(a), -np.cos(a)])
        a += np.radians(22 * r[2])
        tip = foot + long * (1 + 0.25 * r[3]) * np.array([np.sin(a), -np.cos(a)])
        distance, along = paintkit.segment_distance(x, y, foot, tip)
        shadow = paintkit.segment_distance(x, y, foot, foot + 0.9 * (tip - foot))[0]
        colour = mix(colour, DEPTH, 0.55 * (shadow < 1.45 - 0.6 * along))
        colour = np.where((distance < 0.95 - 0.60 * along)[..., None], tint(along, r[4], row), colour)
    return colour


def paint_back():
    """Dark between the spines."""
    x, y, *_ = spread(BACK)
    colour = mix(np.full((HEIGHT, WIDTH, 3), DEPTH, float), (66, 26, 64), noise(x / 4, y / 4, 51))
    rings = [(1.5, 5, 4), (4.5, 10, 4), (8, 15, 5), (11.5, 20, 5), (15, 25, 6), (18.5, 25, 6), (22, 30, 6), (25.5, 30, 6), (29, 35, 6)]
    return draw_spines(colour, x, y, rings, 52, lambda along, r, row: spine_colour(0.10 + 0.86 * along, 0.95 + 0.16 * r, 0.45 + 0.45 * np.sin(40 * r)))


def paint_sole():
    """Redder and lighter than the back, with short spines, five double rows of tube feet, and the mouth with its five teeth."""
    x, y, out, around = spread(SOLE)
    edge = step(14, 20, out)   # the lower side, which gets little light
    colour = mix(np.full((HEIGHT, WIDTH, 3), (86, 38, 62.0)), (84, 34, 82), edge)
    colour = colour * (0.92 + 0.16 * noise(x / 3, y / 3, 61))[..., None]
    sector = np.abs((around + 36) % 72 - 36)
    side = out * np.sin(np.radians(sector))
    feet = (out > 9) & (out < 24) & (np.abs(side - 1.3) < 0.55) & (sector < 30) & (out % 2.4 < 1.2)
    colour = mix(colour, (184, 126, 134), 0.8 * feet)
    rings = [(9.5, 10, 3), (12.5, 15, 4), (16, 25, 5), (19.5, 30, 5.5), (23, 35, 5.5), (26, 35, 5)]

    def tint(along, r, row):
        beneath = ramp(along, [0, 0.35, 1], [(176, 146, 162), (124, 62, 118), (154, 88, 152)])
        return mix(beneath, ramp(along, [0, 0.4, 1], [(110, 42, 106), (182, 74, 176), (232, 160, 226)]), edge) * (0.95 + 0.14 * r)

    colour = draw_spines(colour, x, y, rings, 62, tint)
    colour = mix(colour, (30, 26, 28), 0.9 * step(8.4, 7.4, out))          # the dark skin round the mouth
    colour = mix(colour, (112, 38, 44), step(5.6, 5.0, out))
    tooth = np.abs(around % 72 - 36)
    return mix(colour, (232, 222, 200), 0.9 * ((out < 3.4) & (out > 0.6) & (out * np.sin(np.radians(tooth)) < 0.75 * step(-0.5, 3.4, out) + 0.1)))


def paint(model):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("back", paint_back), ("sole", paint_sole)):
        mask, _ = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter()[mask]
        painted |= mask
    colour, painted = paintkit.bleed(colour, painted, 2)
    paint_spikes(colour, painted)
    paint_tufts(colour, painted)
    return colour, painted


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def leaned(azimuth, raise_, sweep):
    """Spines that stand towards `azimuth`, raised and turned to the right by so many degrees, in the angles of an animation file."""
    axis, a, y = np.cross(way(0, azimuth), (0, 1, 0)), np.radians(raise_), np.radians(-sweep)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    raised = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    m = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ raised
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def animations():
    """Slow waves run round the coat, the upper spines a little behind the lower ones."""
    clip = animkit.Clip(8.0, 32)
    for i in range(GROUPS):
        azimuth, lag = 360 * i / GROUPS, 144 * i
        clip.rotate(f"spines_lower_{i + 1}", lambda p, z=azimuth, g=lag: leaned(z, 1.2 + 2.2 * sine(p, 1, g), 3.5 * sine(p, 1, g + 80)))
        clip.rotate(f"spines_upper_{i + 1}", lambda p, z=azimuth, g=lag: leaned(z, 4.5 * sine(p, 1, g + 50), 3.5 * sine(p, 1, g + 130)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    urchin = build()
    print(f"{len(urchin.faces())} faces, {urchin.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", urchin.json(bounds=(0.25, 0.2, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(urchin) if args.layout else paint(urchin)))
