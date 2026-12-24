"""Mediterranean red starfish (Echinaster sepositus): model, texture and animation.

    python tools/species/red_starfish.py            writes the three asset files
    python tools/species/red_starfish.py --layout   writes a texture that shows the layout instead

An adult 18 cm from arm tip to the farthest other arm tip, 16 units to the block, so 2.88 units. It lies on the
ground, y = 0, with the middle of its disc at x = 0, z = 0 and its first arm towards -Z.

An arm is a tube of six sides, flat below, over a middle line that bends in its own way: no two arms are alike.
It consists of three stiff pieces. Each begins with a narrower end inside the piece before it, so that no gap opens
when they bend. The texture has a strip of its own for every arm, unrolled from the back to both lower edges, and
one for its underside.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "red_starfish"
WIDTH, HEIGHT = 128, 256
SPAN = 2.88                 # between the two arm tips that are farthest apart
DENSITY = 50                # texels to the unit
LENGTH = 1.33               # of an arm of size 1, from the disc to the tip

#        heading, bend of the inner and of the outer half (degrees), size, how far the tip turns up
ARMS = [(0, 7, 12, 0.98, 0.050),
        (75, -12, -20, 1.02, 0.015),
        (141, 14, -9, 0.96, 0.075),
        (214, -5, 24, 1.03, 0.030),
        (290, 16, -26, 0.89, 0.060)]
NOTCH = 0.248               # from the middle to the notch between two arms

#         along, half width, height
STATIONS = [(0.00, 0.146, 0.236), (0.19, 0.155, 0.246), (0.40, 0.136, 0.222), (0.67, 0.108, 0.180), (0.92, 0.077, 0.134), (1.00, 0.040, 0.068)]
PIECES = {"": (0, 2), "_mid": (2, 3), "_tip": (3, 5)}   # first and last station of each bone
SLEEVE, NARROWER = 0.050, 0.975
FLAT_TOP, WIDEST, FLAT_BELOW = 0.50, 0.41, 0.64  # shares of the half width, of the height, of the half width

STRIP = 51                  # texels from one arm's strip to the next
BACK_LINE, SOLE_LINE = 19.5, 45.1  # where the middle of the back and of the underside lie in it
DISC_TOP, DISC_BELOW = (105.5, 20), (105.5, 61)


def heading(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


def notch(i):
    """The point between arm i and the next one, at half the height of the disc."""
    a, b = ARMS[i % 5][0], ARMS[(i + 1) % 5][0]
    b += 360 * (b < a)
    return NOTCH * heading((a + b) / 2) + (0, WIDEST * STATIONS[0][2], 0)


class Ring:
    """Six corners from the lower left edge over the back to the lower right one; left as seen along the arm."""

    def __init__(self, s, middle, right, wide, high):
        self.s, self.middle = s, middle
        up = np.array([0, 1.0, 0])
        self.corners = np.array([middle + a * wide * right + b * high * up for a, b in
                                 ((-FLAT_BELOW, 0), (-1, WIDEST), (-FLAT_TOP, 1), (FLAT_TOP, 1), (1, WIDEST), (FLAT_BELOW, 0))])
        self.centre = middle + 0.5 * high * up
        slope, wall = np.hypot((1 - FLAT_TOP) * wide, (1 - WIDEST) * high), np.hypot((1 - FLAT_BELOW) * wide, WIDEST * high)
        half = np.cumsum([FLAT_TOP * wide, slope, wall])
        self.across = np.array([-half[2], -half[1], -half[0], half[0], half[1], half[2]])
        self.sole = FLAT_BELOW * wide


class Arm:
    def __init__(self, i):
        self.i, self.name = i, f"arm_{i + 1}"
        _, bend_in, bend_out, self.size, self.rise = ARMS[i]
        left, right = notch(i - 1), notch(i)
        self.foot = (left + right) / 2 * (1, 0, 1)
        side = right - left
        self.start = np.degrees(np.arctan2(side[2], side[0]))
        self.bends = bend_in, bend_out
        self.rings = [self.ring(k) for k in range(len(STATIONS))]
        self.rings[0].corners[[1, 4]] = left, right   # neighbours meet here

    def course(self, s):
        """Turns by the first bend up to half its length, then by the second."""
        return self.start + self.bends[0] * min(s, 0.5) * 2 + self.bends[1] * max(s - 0.5, 0) * 2

    def at(self, s):
        steps = np.linspace(0, s, 41)
        way = sum(heading(self.course((a + b) / 2)) * (b - a) for a, b in zip(steps, steps[1:])) if s else 0
        lift = self.rise * max(0, (s - 0.60) / 0.40) ** 1.6
        return self.foot + LENGTH * self.size * way + (0, lift, 0)

    def ring(self, k, back=0.0, shrink=1.0):
        s, wide, high = STATIONS[k]
        ahead = heading(self.course(s))
        middle = self.at(s) - back * ahead
        if k == len(STATIONS) - 1:
            middle = middle + (0, 0.36 * STATIONS[k - 1][2] - 0.3 * high, 0)  # the end is round below too
        return Ring(s * LENGTH * self.size - back, middle + (0, (1 - shrink) * high * 0.5, 0), np.array([-ahead[2], 0, ahead[0]]), wide * shrink, high * shrink)

    def sleeve(self, k):
        """Where a piece begins, inside the one before: halfway between straight back and the line of its own
        sides, so that neither a step nor an edge shows at the joint."""
        ring, here, following = self.ring(k, SLEEVE, NARROWER), self.rings[k], self.rings[k + 1]
        line = here.corners - (following.corners - here.corners) * SLEEVE / (following.s - here.s)
        middle = line.mean(axis=0)
        ring.corners = (ring.corners + middle + NARROWER * (line - middle)) / 2
        return ring

    def far_end(self):
        """From afar one ring stands for the rounding of the tip."""
        s, wide, high = STATIONS[-1][0], 0.060, 0.115
        ahead = heading(self.course(s))
        return Ring(s * LENGTH * self.size, self.at(s), np.array([-ahead[2], 0, ahead[0]]), wide, high)

    def pivot(self, piece):
        return self.rings[PIECES[piece][0]].centre

    def uv(self, ring, k):
        return 3.5 + (ring.s + SLEEVE) * DENSITY, self.i * STRIP + BACK_LINE + ring.across[k] * DENSITY

    def sole_uv(self, ring, side):
        return 3.5 + (ring.s + SLEEVE) * DENSITY, self.i * STRIP + SOLE_LINE + side * ring.sole * DENSITY

    def add_tube(self, mesh, rings, far=False):
        whole = LENGTH * self.size
        columns = (0, 2, 3, 5) if far else range(6)
        for a, b in zip(rings, rings[1:]):
            inside = (a.centre + b.centre) / 2
            for k, m in zip(columns, list(columns)[1:]):
                ends = ((a, k), (b, k), (b, m), (a, m))
                mesh.add([self.corner(r, c, far) for r, c in ends], [self.uv(r, c) for r, c in ends], inside=inside, island=f"back_{self.i}",
                         attrs=[(r.s / whole, (-3, -2, -1, 1, 2, 3)[c]) for r, c in ends], mirrored=far)
            ends = ((a, -1), (b, -1), (b, 1), (a, 1))
            mesh.add([self.corner(r, 0 if c < 0 else 5, far) for r, c in ends], [self.sole_uv(r, c) for r, c in ends], inside=inside, island=f"sole_{self.i}",
                     attrs=[(r.s / whole, c * r.sole) for r, c in ends], mirrored=far)

    @staticmethod
    def corner(ring, k, far):
        """From afar one wall goes from the back to the ground, a little further out to keep the arm as wide as it is."""
        if far and k in (0, 5):
            foot, wall = ring.corners[k], ring.corners[1 if k == 0 else 4]
            return foot + 1.2 * (wall - foot) * (1, 0, 1)
        return ring.corners[k]

    def add_to(self, model):
        last = self.rings[-1]
        for piece, (first, end) in PIECES.items():
            name = self.name + piece
            parent = {"": "body", "_mid": self.name, "_tip": f"{self.name}_mid"}[piece]
            mesh = model.bone(name, parent, self.pivot(piece))
            rings = [self.sleeve(first)] + self.rings[first + 1:end + 1]
            self.add_tube(mesh, rings)
            far = model.far[name] = Mesh()
            self.add_tube(far, [self.ring(first, 0.13 if piece == "" else 0.03, 0.97), self.far_end() if piece == "_tip" else self.rings[end]], far=True)
            if piece == "_tip":
                ahead = heading(self.course(1.0))
                for ks in ((0, 1, 4, 5), (1, 2, 3, 4)):
                    mesh.add([last.corners[k] for k in ks], [self.uv(last, k) for k in ks], outward=ahead, island=f"back_{self.i}",
                             attrs=[(1.0, (-3, -2, -1, 1, 2, 3)[k]) for k in ks])
                blunt = self.far_end()
                far.add([self.corner(blunt, k, True) for k in (0, 2, 3, 5)], [self.uv(last, k) for k in (0, 2, 3, 5)], outward=ahead, island=f"back_{self.i}", mirrored=True)


def disc_uv(point, top):
    x, y, z = point
    if top:
        wider = 1 + 1.3 * max(0.0, 0.236 - y)  # the slopes get the texels their steepness needs
        return DISC_TOP[0] + x * wider * DENSITY, DISC_TOP[1] + z * wider * DENSITY
    return DISC_BELOW[0] + x * DENSITY, DISC_BELOW[1] + z * DENSITY


def add_disc(mesh, arms, far=False):
    def face(points, top):
        mesh.add(points, [disc_uv(p, top) for p in points], outward=(0, 1 if top else -1, 0), island="disc_top" if top else "disc_below",
                 attrs=[tuple(p) for p in points], mirrored=far)
    centre = np.array([0, 0.222, 0])
    if far:
        rim = [notch(i) * (0.8, 0, 0.8) + (0, 0.215, 0) for i in range(5)]
        centre[1] = 0.240
        for i in range(5):
            face([centre, rim[i - 1], rim[i]], True)
        return
    rings = [arm.rings[0].corners for arm in arms]
    furrow = [notch(i) * (0.50, 0, 0.50) + (0, 0.206, 0) for i in range(5)]
    for i in range(5):
        following = rings[(i + 1) % 5]
        face([centre, rings[i][2], rings[i][3]], True)
        face([centre, rings[i][3], furrow[i]], True)
        face([centre, furrow[i], following[2]], True)
        face([furrow[i], rings[i][3], rings[i][4]], True)
        face([furrow[i], rings[i][4], following[2]], True)
        face([rings[i][4], rings[i][5], following[0]], False)
    sole = [corner for ring in rings for corner in (ring[0], ring[5])]
    for a in (1, 3, 5, 7):
        face([sole[0], sole[a], sole[a + 1], sole[(a + 2) % 10]], False)


def build():
    global LENGTH
    LENGTH = 1.33
    for _ in range(6):  # until the span is right
        arms = [Arm(i) for i in range(5)]
        ends = [np.concatenate([ring.corners for ring in arm.rings[4:]]) for arm in arms]
        span = max(np.linalg.norm(a[:, None] - b[None], axis=2).max() for a in ends for b in ends)
        LENGTH += (SPAN - span) / 1.9
    arms = [Arm(i) for i in range(5)]
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    add_disc(model.bone("body", "root", (0, 0.12, 0)), arms)
    model.far["body"] = Mesh()
    add_disc(model.far["body"], arms, far=True)
    for arm in arms:
        arm.add_to(model)
    return model, arms


# ---------------------------------------------------------------------------------------------
# Texture

SCARLET = [(170, 32, 18), (202, 46, 20), (222, 61, 24), (233, 77, 32)]
PIT = (150, 24, 18)


def pits():
    """How much each texel of the picture belongs to a dark pit. The pits lie as evenly as seeds in a sunflower,
    never in rows: of many random places, each that is far enough from all others gets one."""
    amount, taken = np.zeros((HEIGHT, WIDTH)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    order = np.argsort(cell_random(xs, ys, 7).ravel(), kind="stable")
    for at in order:
        y, x = divmod(int(at), WIDTH)
        if taken[y, x]:
            continue
        taken |= np.hypot(xs - x, ys - y) < 2.5
        kind, strength = cell_random(x, y, 8), 0.75 + 0.25 * cell_random(x, y, 9)
        amount[y, x] = strength
        if kind < 0.62:   # most are longer than one texel
            dy, dx = ((0, 1), (1, 0), (0, -1), (-1, 0))[int(kind / 0.62 * 4) % 4]
            y, x = min(max(y + dy, 0), HEIGHT - 1), min(max(x + dx, 0), WIDTH - 1)
            amount[y, x] = max(amount[y, x], 0.6 * strength)
    return amount


def skin(tone, dots):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tone = tone + 0.22 * (noise(xs / 9, ys / 9, 3) - 0.5) + 0.05 * (cell_random(xs, ys, 4) - 0.5)
    return mix(ramp(tone, [0.0, 0.35, 0.7, 1.0], SCARLET), PIT, 0.60 * dots)


def paint_back(attrs, dots):
    """Scarlet with pits, lighter along the back, orange towards the underside, the very tip dark."""
    s, q = attrs[..., 0], np.abs(attrs[..., 1])
    colour = skin(0.86 - 0.17 * step(0.8, 2.6, q) - 0.10 * step(0.75, 1.0, s), dots * step(1.0, 0.93, s) * step(3.0, 2.5, q))
    colour = mix(colour, (222, 104, 38), 0.55 * step(2.45, 3.0, q))
    return mix(colour, (138, 24, 20), 0.75 * step(0.945, 0.985, s))


def sole(side):
    """The colour so many texels beside a furrow."""
    colour = mix(np.full((HEIGHT, WIDTH, 3), (232, 146, 56.0)), (220, 112, 40), step(1.8, 5.0, side))
    return mix(colour, (150, 72, 28), 0.75 * step(1.0, 0.5, side))


def paint_sole(attrs):
    """Orange-yellow, with the furrow and beside it the feet, a texel every other one."""
    s, side = attrs[..., 0], np.abs(attrs[..., 1]) * DENSITY
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = mix(sole(side), (244, 188, 104), 0.75 * ((side > 1.0) & (side < 2.0) & (xs % 2 == 0)))
    colour = colour * (1 + 0.05 * (cell_random(xs, ys, 21) - 0.5))[..., None]
    return mix(colour, (168, 60, 26), 0.6 * step(0.93, 1.0, s))


def paint_disc_top(attrs, dots):
    x, y, z = np.moveaxis(attrs, -1, 0)
    depth = step(0.215, 0.12, y)
    colour = skin(0.86 - 0.34 * depth, dots * 0.9)
    plate = np.hypot(x - 0.055, z - 0.05)  # the sieve plate, a pale button beside the middle
    return mix(colour, (240, 132, 70), 0.7 * step(0.026, 0.014, plate))


def paint_disc_below(attrs):
    """As the underside of the arms, whose furrows run together in the mouth; scarlet where it rises to a notch."""
    x, y, z = np.moveaxis(attrs, -1, 0)
    side = np.full(x.shape, 9.0)
    for i in range(5):
        end = Arm(i).foot * 1.05
        side = np.minimum(side, paintkit.segment_distance(x, z, (0, 0), (end[0], end[2]))[0] * DENSITY)
    colour = sole(side)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = mix(colour, (244, 188, 104), 0.75 * ((side > 1.0) & (side < 2.0) & ((xs + ys) % 2 == 0)))
    colour = mix(colour, (112, 48, 24), 0.85 * step(0.045, 0.025, np.hypot(x, z)))
    return mix(colour, (208, 62, 26), step(0.005, 0.03, y))


def paint(model):
    faces, dots = model.faces(), pits()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"disc_top": lambda a: paint_disc_top(a, dots), "disc_below": paint_disc_below}
    for i in range(5):
        painters[f"back_{i}"], painters[f"sole_{i}"] = lambda a: paint_back(a, dots), paint_sole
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
    clip = animkit.Clip(12.0, 48)
    for arm in arms:
        lag = 144 * arm.i   # not the neighbour next, but the one after it
        ways = [heading(arm.course(STATIONS[first][0])) for first, _ in PIECES.values()]
        clip.rotate(arm.name, lambda p, w=ways[0], g=lag: turned(w, 0, 3.0 * sine(p, 1, g)))
        clip.rotate(f"{arm.name}_mid", lambda p, w=ways[1], g=lag: turned(w, 0.8 + 0.8 * sine(p, 1, g + 80), 6.0 * sine(p, 1, g + 45)))
        clip.rotate(f"{arm.name}_tip", lambda p, w=ways[2], g=lag: turned(w, 7 + 5 * sine(p, 1, g + 100) + 2 * sine(p, 2, g), 7.0 * sine(p, 1, g + 95) + 2.5 * sine(p, 2, 40 + g)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    starfish, limbs = build()
    print(f"{len(starfish.faces())} faces, {starfish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", starfish.json(bounds=(0.4, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(limbs))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(starfish) if args.layout else paint(starfish)))
    clash = int((paintkit.coverage(starfish.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
