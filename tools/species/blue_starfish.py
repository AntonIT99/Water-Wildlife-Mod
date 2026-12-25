"""Blue starfish (Linckia laevigata): model, texture and animation.

    python tools/species/blue_starfish.py            writes the three asset files
    python tools/species/blue_starfish.py --layout   writes a texture that shows the layout instead

An adult 28 cm from arm tip to the farthest other arm tip, 16 units to the block, so 4.48 units. It lies on the
ground, y = 0, with the middle of its disc at x = 0, z = 0 and its first arm towards -Z.

The arms are what marks this starfish: long sausages, as thick in the middle as at the disc or a little thicker, with
a blunt round end, and hardly any disc between them. Each is a tube of eight sides over a middle line that turns in
its own way. It consists of three stiff pieces, each of which begins with a narrower end inside the piece before it,
so that no gap opens when they bend. The texture has a field of its own for every arm: the skin unrolled from the
back to both lower edges, and beside it the underside.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "blue_starfish"
WIDTH, HEIGHT = 256, 256
SPAN = 4.48                 # between the two arm tips that are farthest apart
DENSITY = 48                # texels to the unit
LENGTH = 2.1                # of an arm of size 1, from the disc to the tip; build() fits it to the span

#        heading, how far it has turned at each of BENDS (degrees), size, how far the tip turns up
BENDS = (0.0, 0.35, 0.70, 1.0)
ARMS = [(0, (0, 7, 1, -20), 0.97, 0.10),
        (77, (0, -9, -24, -10), 1.02, 0.04),
        (136, (0, -8, 8, 36), 0.98, 0.16),
        (207, (0, 11, -3, -16), 1.04, 0.05),
        (285, (0, -13, 12, 58), 0.94, 0.13)]

#         along, half width, height, how far its underside is off the ground
STATIONS = [(0.00, 0.205, 0.400, 0.00), (0.20, 0.233, 0.428, 0.00), (0.41, 0.250, 0.440, 0.00), (0.66, 0.230, 0.405, 0.00),
            (0.86, 0.184, 0.330, 0.00), (0.955, 0.134, 0.245, 0.03), (1.00, 0.066, 0.125, 0.10)]
PIECES = {"": (0, 2), "_mid": (2, 3), "_tip": (3, 6)}   # first and last station of each bone
SLEEVE, NARROWER = 0.055, 0.975

# One side of a cross-section, from the foot to the back: shares of the half width and of the height.
SIDE = [(0.52, 0.0), (1.0, 0.36), (0.78, 0.76), (0.31, 1.0)]
SECTION = [(-a, b) for a, b in SIDE] + SIDE[::-1]
WALL = (1, 6)               # its widest corners, where neighbouring arms meet

FIELDS = [(0, 0), (0, 84), (0, 168), (128, 0), (128, 84)]    # upper left corner of each arm's part of the texture
BACK_LINE, SOLE_LINE = 32.0, 73.0                            # where the middle of the back and of the underside lie in it
DISC_TOP, DISC_BELOW = (162, 212), (224, 212)
DISC_HIGH = 0.405


def heading(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


def notch(i):
    """The point between arm i and the next one. The closer the two are, the farther out they part."""
    a, b = ARMS[i % 5][0], ARMS[(i + 1) % 5][0]
    b += 360 * (b < a)
    out = 0.92 * STATIONS[0][1] / np.sin(np.radians((b - a) / 2))
    return out * heading((a + b) / 2) + (0, SIDE[1][1] * STATIONS[0][2], 0)


class Ring:
    """Eight corners from the lower left edge over the back to the lower right one; left as seen along the arm."""

    def __init__(self, s, middle, right, wide, high):
        self.s = s
        self.corners = np.array([middle + a * wide * right + (0, b * high, 0) for a, b in SECTION])
        self.centre = middle + (0, 0.5 * high, 0)
        flat = np.array(SECTION) * (wide, high)
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))])
        self.across = way - way[-1] / 2
        self.sole = SIDE[0][0] * wide


class Arm:
    def __init__(self, i):
        self.i, self.name = i, f"arm_{i + 1}"
        _, self.turns, self.size, self.rise = ARMS[i]
        left, right = notch(i - 1), notch(i)
        self.foot = (left + right) / 2 * (1, 0, 1)
        side = right - left
        self.start = np.degrees(np.arctan2(side[2], side[0]))
        self.rings = [self.ring(k) for k in range(len(STATIONS))]
        self.rings[0].corners[list(WALL)] = left, right

    def course(self, s):
        return self.start + np.interp(s, BENDS, self.turns)

    def at(self, s):
        steps = np.linspace(0, s, 41)
        way = sum(heading(self.course((a + b) / 2)) * (b - a) for a, b in zip(steps, steps[1:])) if s else 0
        return self.foot + LENGTH * self.size * way + (0, self.rise * max(0, (s - 0.60) / 0.40) ** 1.6, 0)

    def ring(self, k, back=0.0, shrink=1.0):
        s, wide, high, low = STATIONS[k]
        ahead = heading(self.course(s))
        middle = self.at(s) - back * ahead + (0, low + (1 - shrink) * high * 0.5, 0)
        return Ring(s * LENGTH * self.size - back, middle, np.array([-ahead[2], 0, ahead[0]]), wide * shrink, high * shrink)

    def sleeve(self, k):
        """Where a piece begins, inside the one before: halfway between straight back and the line of its own
        sides, so that neither a step nor an edge shows at the joint."""
        here, following = self.rings[k], self.rings[k + 1]
        back, shrink = (SLEEVE, NARROWER) if k else (0.02, 0.992)   # at the disc an arm hardly turns, and a step would show
        ring = self.ring(k, back, shrink)
        line = here.corners - (following.corners - here.corners) * back / (following.s - here.s)
        middle = line.mean(axis=0)
        line = middle + shrink * (line - middle)
        ring.corners = (ring.corners + line) / 2 if k else line
        return ring

    def far_end(self):
        """From afar one ring stands for the rounding of the tip."""
        ahead = heading(self.course(1.0))
        ring = Ring(LENGTH * self.size, self.at(1.0) + (0, 0.05, 0), np.array([-ahead[2], 0, ahead[0]]), 0.110, 0.21)
        for wall, foot, shoulder in ((1, 0, 2), (6, 7, 5)):   # straight walls, so that one face closes the end
            ring.corners[wall] = (ring.corners[foot] + self.corner(ring, shoulder, True)) / 2
        return ring

    def pivot(self, piece):
        return self.rings[PIECES[piece][0]].centre

    def uv(self, ring, k):
        u, v = FIELDS[self.i]
        return u + 3.5 + (ring.s + SLEEVE) * DENSITY, v + BACK_LINE + ring.across[k] * DENSITY

    def sole_uv(self, ring, side):
        u, v = FIELDS[self.i]
        return u + 3.5 + (ring.s + SLEEVE) * DENSITY, v + SOLE_LINE + side * ring.sole * DENSITY

    def attrs(self, ring, k):
        """Share of the arm's length, corner counted from the back, texels along and across."""
        return ring.s / (LENGTH * self.size), k - 3.5, ring.s * DENSITY, ring.across[k] * DENSITY

    def add_tube(self, mesh, rings, far=False):
        columns = (0, 1, 2, 5, 6, 7) if far else range(8)
        for a, b in zip(rings, rings[1:]):
            inside = (a.centre + b.centre) / 2
            for k, m in zip(columns, list(columns)[1:]):
                ends = ((a, k), (b, k), (b, m), (a, m))
                mesh.add([self.corner(r, c, far) for r, c in ends], [self.uv(r, c) for r, c in ends], inside=inside,
                         island=f"back_{self.i}", attrs=[self.attrs(r, c) for r, c in ends], mirrored=far)
            ends = ((a, -1), (b, -1), (b, 1), (a, 1))
            mesh.add([r.corners[0 if c < 0 else 7] for r, c in ends], [self.sole_uv(r, c) for r, c in ends], inside=inside,
                     island=f"sole_{self.i}", attrs=[(self.attrs(r, 0)[0], c * r.sole, r.s * DENSITY) for r, c in ends], mirrored=far)

    @staticmethod
    def corner(ring, k, far):
        """From afar the back is one flat face; it lies a little lower than the real one and higher than its edges."""
        if far and k in (2, 5):
            return ring.corners[k] + 0.6 * (ring.corners[3 if k == 2 else 4] - ring.corners[k]) * (0.3, 1, 0.3)
        return ring.corners[k]

    def add_to(self, model):
        last = self.rings[-1]
        for piece, (first, end) in PIECES.items():
            name = self.name + piece
            parent = {"": "body", "_mid": self.name, "_tip": f"{self.name}_mid"}[piece]
            mesh = model.bone(name, parent, self.pivot(piece))
            self.add_tube(mesh, [self.sleeve(first)] + self.rings[first + 1:end + 1])
            far = model.far[name] = Mesh()
            self.add_tube(far, [self.ring(first, 0.26 if piece == "" else 0.04, 0.97)] + ([self.rings[4], self.far_end()] if piece == "_tip" else [self.rings[end]]), far=True)
            if piece == "_tip":
                ahead = heading(self.course(1.0))
                for ks in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
                    mesh.add([last.corners[k] for k in ks], [self.uv(last, k) for k in ks], outward=ahead, island=f"back_{self.i}",
                             attrs=[self.attrs(last, k) for k in ks])
                blunt = self.far_end()
                far.add([self.corner(blunt, k, True) for k in (0, 2, 5, 7)], [self.uv(last, k) for k in (0, 2, 5, 7)], outward=ahead, island=f"back_{self.i}", mirrored=True)


def disc_uv(point, top):
    x, y, z = point
    wider = 1 + 1.3 * max(0.0, DISC_HIGH - y) if top else 1  # the slopes get the texels their steepness needs
    u, v = DISC_TOP if top else DISC_BELOW
    return u + x * wider * DENSITY, v + z * wider * DENSITY


def add_disc(mesh, arms, far=False):
    def face(points, top):
        mesh.add(points, [disc_uv(p, top) for p in points], outward=(0, 1 if top else -1, 0), island="disc_top" if top else "disc_below",
                 attrs=[tuple(p) for p in points], mirrored=far)
    centre = np.array([0, DISC_HIGH, 0])
    if far:
        rim = [notch(i) * (0.85, 0, 0.85) + (0, 0.365, 0) for i in range(5)]
        for i in range(5):
            face([centre, rim[i - 1], rim[i]], True)
        return
    rings = [arm.rings[0].corners for arm in arms]
    furrow = [notch(i) * (0.55, 0, 0.55) + (0, 0.350, 0) for i in range(5)]
    for i in range(5):
        here, following = rings[i], rings[(i + 1) % 5]
        face([centre, here[3], here[4]], True)
        face([centre, here[4], furrow[i]], True)
        face([centre, furrow[i], following[3]], True)
        for a, b in ((here[4], here[5]), (here[5], here[6]), (following[1], following[2]), (following[2], following[3])):
            face([furrow[i], a, b], True)
        face([here[6], here[7], following[0]], False)
    sole = [corner for ring in rings for corner in (ring[0], ring[7])]
    for a in (1, 3, 5, 7):
        face([sole[0], sole[a], sole[a + 1], sole[(a + 2) % 10]], False)


def build():
    global LENGTH
    LENGTH = 2.1
    for _ in range(8):  # until the span is right
        arms = [Arm(i) for i in range(5)]
        ends = [np.concatenate([ring.corners for ring in arm.rings[4:]]) for arm in arms]
        span = max(np.linalg.norm(a[:, None] - b[None], axis=2).max() for a in ends for b in ends)
        LENGTH += (SPAN - span) / 1.9
    arms = [Arm(i) for i in range(5)]
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    add_disc(model.bone("body", "root", (0, 0.2, 0)), arms)
    model.far["body"] = Mesh()
    add_disc(model.far["body"], arms, far=True)
    for arm in arms:
        arm.add_to(model)
    return model, arms


# ---------------------------------------------------------------------------------------------
# Texture
#
# Three things keep the blue from looking like plastic: it changes its hue and not only its brightness, from violet in
# the shade to azure where it is light; the granules of the skin; and the pale patches of pores through which it breathes.

BLUES = [(32, 40, 126), (34, 64, 164), (45, 93, 199), (76, 134, 220)]
PORES = (140, 184, 240)
TIP = (28, 42, 140)
PALE = (128, 160, 206)      # of the underside
CREAM = (220, 207, 162)

YS, XS = np.mgrid[0:HEIGHT, 0:WIDTH]


def skin(tone):
    """Blue with soft clouds, some of them violet, and granules of a texel each."""
    clouds = 0.6 * noise(XS / 13, YS / 13, 3) + 0.4 * noise(XS / 5, YS / 5, 5) - 0.5
    grain = cell_random(XS, YS, 4) - 0.5
    colour = ramp(tone + 0.50 * clouds + 0.17 * grain, [0.0, 0.35, 0.7, 1.0], BLUES)
    return mix(colour, (78, 76, 186), 0.20 * step(0.55, 0.85, noise(XS / 17 + 40, YS / 17, 6)))


def pores(along, across, i):
    """How much each texel belongs to a patch of pores. They lie in loose rows along the arm, are oval, and of
    different size; the middle of the back has few."""
    amount = np.zeros(along.shape)
    for row, line in enumerate((-22.5, -16.5, -10.5, -4.0, 3.5, 10.0, 16.0, 22.0)):
        seed = 20 * i + row
        for n in range(24):
            chance, a, b, size, strength = (float(cell_random(n, seed, k)) for k in range(30, 35))
            if chance < (0.42 if abs(line) < 5 else 0.16):
                continue
            x, y = 4.6 * n + 2.3 * (row % 2) + 2.6 * (a - 0.5), line + 2.8 * (b - 0.5)
            r = 0.85 + 0.65 * size
            far = np.hypot((along - x) / (1.25 * r), (across - y) / r)
            amount = np.maximum(amount, (0.55 + 0.45 * strength) * step(1.25, 0.65, far))
    return amount


def paint_back(attrs, i):
    s, q, along, across = np.moveaxis(attrs, -1, 0)
    q = np.abs(q)
    wrinkles = 0.10 * step(0.20, 0.0, s) * np.cos(along * 2 * np.pi / 4.0)    # across the arm where it leaves the disc
    colour = skin(0.78 - 0.30 * step(0.4, 2.6, q) - 0.12 * step(0.10, 0.0, s) + wrinkles)
    spots = pores(along, across, i) * step(0.04, 0.22, s) * step(0.93, 0.80, s) * step(3.4, 3.0, q)
    colour = mix(colour, PORES, 0.62 * spots)
    ribs = 0.5 + 0.5 * np.cos(along * 2 * np.pi / 6.0)
    colour = mix(colour, PALE, step(2.65, 3.5, q) * (0.45 + 0.30 * ribs))
    return mix(colour, TIP, 0.60 * step(0.84, 0.985, s))


def sole(side, along):
    """The colour so many texels beside the furrow: ribs, a row of round plates, the dark edge, and in it the feet."""
    ribs = 0.5 + 0.5 * np.cos(along * 2 * np.pi / 6.0)
    colour = mix(np.full((HEIGHT, WIDTH, 3), (104, 138, 192.0)), (146, 178, 216), ribs)
    colour = colour * (1 + 0.10 * (cell_random(XS, YS, 21) - 0.5))[..., None]
    colour = mix(colour, (60, 84, 142), 0.70 * ((side >= 1.0) & (side < 2.0)))
    colour = mix(colour, (164, 192, 226), 0.70 * ((side >= 2.0) & (side < 3.0) & (np.floor(along) % 3 == 0)))
    feet = mix(np.full((HEIGHT, WIDTH, 3), (200, 188, 150.0)), CREAM, 0.6 * (np.floor(along) % 2) + 0.4 * cell_random(XS, YS, 22))
    return np.where((side < 1.0)[..., None], feet, colour)


def paint_sole(attrs):
    s, side, along = attrs[..., 0], np.abs(attrs[..., 1]) * DENSITY, attrs[..., 2]
    return mix(sole(side, along), (62, 88, 168), 0.75 * step(0.90, 1.0, s))


def paint_disc_top(attrs):
    """As the arms, with the shade of the creases between them and the sieve plate, a small pale button."""
    x, y, z = np.moveaxis(attrs, -1, 0)
    colour = skin(0.64 - 0.42 * step(0.36, 0.17, y))
    return mix(colour, (126, 156, 214), 0.65 * step(0.040, 0.022, np.hypot(x - 0.10, z - 0.085)))


def paint_disc_below(attrs):
    """As the underside of the arms, whose furrows run together in the mouth."""
    x, y, z = np.moveaxis(attrs, -1, 0)
    side, along = np.full(x.shape, 99.0), np.zeros(x.shape)
    for i in range(5):
        end = Arm(i).foot * 1.05
        distance, share = paintkit.segment_distance(x, z, (0, 0), (end[0], end[2]))
        nearer = distance * DENSITY < side
        side, along = np.where(nearer, distance * DENSITY, side), np.where(nearer, share * np.hypot(end[0], end[2]) * DENSITY, along)
    colour = mix(sole(side, along), (70, 62, 84), 0.85 * step(0.060, 0.035, np.hypot(x, z)))
    return mix(colour, (54, 78, 168), 0.8 * step(0.01, 0.08, y))


def paint(model):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"disc_top": paint_disc_top, "disc_below": paint_disc_below}
    for i in range(5):
        painters[f"back_{i}"], painters[f"sole_{i}"] = lambda a, i=i: paint_back(a, i), paint_sole
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        painted |= mask
    return paintkit.bleed(colour, painted, 2)


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def turned(ahead, lift, yaw):
    """A bone that lies towards `ahead`, its end raised and turned to the arm's right, in the angles of an animation file."""
    axis, a, y = np.cross(ahead, (0, 1, 0)), np.radians(lift), np.radians(-yaw)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    raised = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    m = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ raised
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def animations(arms):
    """The arms bend a little to the side, one after another round the disc, and their tips feel about."""
    clip = animkit.Clip(16.0, 48)
    for arm in arms:
        lag = 144 * arm.i   # not the neighbour next, but the one after it
        ways = [heading(arm.course(STATIONS[first][0])) for first, _ in PIECES.values()]
        clip.rotate(arm.name, lambda p, w=ways[0], g=lag: turned(w, 0, 2.0 * sine(p, 1, g)))
        clip.rotate(f"{arm.name}_mid", lambda p, w=ways[1], g=lag: turned(w, 0.7 + 0.7 * sine(p, 1, g + 80), 5.0 * sine(p, 1, g + 45)))
        clip.rotate(f"{arm.name}_tip", lambda p, w=ways[2], g=lag: turned(w, 6 + 5 * sine(p, 1, g + 100) + 1.0 * sine(p, 2, g), 7.0 * sine(p, 1, g + 95) + 2.0 * sine(p, 2, 40 + g)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    starfish, limbs = build()
    print(f"{len(starfish.faces())} faces, {starfish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", starfish.json(bounds=(0.6, 0.25, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(limbs))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(starfish) if args.layout else paint(starfish)))
    clash = int((paintkit.coverage(starfish.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
