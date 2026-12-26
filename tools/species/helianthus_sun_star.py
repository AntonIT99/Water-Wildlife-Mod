"""South American sun star (Heliaster helianthus): model, texture and animation.

    python tools/species/helianthus_sun_star.py            writes the three asset files
    python tools/species/helianthus_sun_star.py --layout   writes a texture that shows the layout instead

An adult 24 cm from ray tip to the farthest other ray tip, 16 units to the block, so 3.84 units. It lies on the ground,
y = 0, with the middle of its disc at x = 0, z = 0 and its first ray towards -Z.

The disc takes three fifths of the span. 32 rays begin on it as low ridges and part only at its margin. Neighbours sweep the
same way, as in living animals, so that they lie close together in some places and open a gap in others. The inner half
of a free ray belongs to the body. The outer halves of two neighbours share a bone, which keeps the animal cheap to draw;
their narrower ends begin inside the inner ones. The flanks of two neighbours cross each other where the rays part, so the
bay between them is closed without faces of its own. The spines are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "helianthus_sun_star"
WIDTH, HEIGHT = 256, 256
SPAN = 3.84                 # between the two ray tips that are farthest apart
DENSITY = 52                # texels to the unit
COUNT = 32
SHORT = {5: 0.74, 13: 0.87, 22: 0.66, 27: 0.88}    # rays that are still growing: there are some in most animals

PEAK = 0.54                 # height of the middle of the disc
CROWN = 0.60, 0.500         # radius and height at which the ridges begin
EDGE = 1.15                 # radius at which the rays part
FURROW = 0.27               # height of the furrow there
#            along the free ray, half the width of the back and of the sole, height
STATIONS = [(0.00, 0.066, 0.196, 0.415),
            (0.37, 0.074, 0.138, 0.310),
            (0.70, 0.037, 0.070, 0.145)]
LEAD = 0.055                # how far the sole reaches beyond the back at the tip
SLEEVE, NARROWER = 0.055, 0.96

DISC_TOP, DISC_BELOW = (62, 62), (190, 62)      # where the middle of the disc lies in the two pictures of it
COLUMNS, STRIPS, STRIP_WIDTH, STRIP_LINES = 6, 12, 42.6, (151, 205)    # the backs of the rays, unrolled, in two rows
SOLES = [(4 + 46 * n, 243) for n in range(4)]   # beginning and middle line of the pictures of a sole


def heading(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


def chance(i, n):
    return 2 * float(cell_random(i, n, 41)) - 1


def course_of(i):
    """The direction of a ray where it leaves the disc; beyond both ends of the list it goes on round the circle."""
    return 360 / COUNT * i + 1.3 * chance(i % COUNT, 1)


def between(i, place):
    """The point of the furrow between ray i and the next one at a radius and height."""
    radius, y = place
    return radius * heading((course_of(i) + course_of(i + 1)) / 2) + (0, y, 0)


class Ray:
    def __init__(self, i, stretch):
        self.i, self.strip = i, (i * 5 + i // 12) % STRIPS
        turn = np.radians(360 / COUNT * i)
        self.bend = 17 * np.sin(turn - 0.5) + 13 * np.sin(2 * turn + 1.1) + 6 * np.sin(5 * turn) + 4 * chance(i, 2)
        self.size = SHORT.get(i, 1 + 0.05 * chance(i, 3)) * stretch
        self.rise = 0.10 * max(0.0, chance(i, 4)) ** 2
        self.slim = 0.88 if i in SHORT else 1.0
        self.rings = [self.ring(k) for k in range(3)]
        # Both flanks pass just outside the end of the furrow beside them, so that no hole opens there.
        top, high = STATIONS[0][1], STATIONS[0][3]
        for side, corner, bay in ((-1, 0, between(i - 1, (EDGE, 0))), (1, 3, between(i, (EDGE, 0)))):
            out = np.dot(bay - self.at(0), side * self.right(0)) + 0.006
            self.rings[0][corner] = self.at(0) + side * (top + (out - top) / (1 - FURROW / high)) * self.right(0) - 0.03 * self.ahead(0)
        self.start = (between(i - 1, CROWN) + between(i, CROWN)) / 2

    def ahead(self, s):
        return heading(course_of(self.i) + self.bend * 1.2 * min(1.0, max(0.0, s) / 0.7) ** 0.6)

    def right(self, s):
        ahead = self.ahead(s)
        return np.array([-ahead[2], 0, ahead[0]])

    def at(self, s):
        """The middle line on the ground."""
        steps = np.linspace(0, s, 9)
        return EDGE * heading(course_of(self.i)) + self.size * sum(self.ahead((a + b) / 2) * (b - a) for a, b in zip(steps, steps[1:]))

    def ring(self, k):
        """Four corners: left foot, left and right edge of the back, right foot; left as seen along the ray."""
        s, back, sole, high = STATIONS[k]
        if k:
            back, sole, high = back * self.slim, sole * self.slim, high * self.slim
        lift = self.rise * (k == 2)
        middle, foot, right, up = self.at(s), self.at(s + LEAD * (k == 2)), self.right(s), np.array([0, 1.0, 0])
        return np.array([foot - sole * right + lift * up, middle - back * right + (high + lift) * up,
                         middle + back * right + (high + lift) * up, foot + sole * right + lift * up])

    def sleeve(self):
        """Where the outer half begins, inside the inner one."""
        here, following = self.rings[1], self.rings[2]
        line = here - (following - here) * SLEEVE / 0.33
        inner = here + (self.rings[0] - here) * SLEEVE / 0.37
        ring = np.where(np.array([1, 0, 1], bool), (line + inner) / 2, np.minimum(line, inner))
        middle = ring.mean(axis=0)
        ring = middle + NARROWER * (ring - middle)
        ring[[0, 3], 1] = 0.012     # so that it stays above the ground when the tip rises
        return ring

    @staticmethod
    def flat(k, c, back=0.0):
        """Place of a corner on the unrolled skin of a ray of size 1: along it and across, the left side negative."""
        s, top, sole, high = STATIONS[k]
        side = top + (np.hypot(sole - top, high) if c in (0, 3) else 0)
        return s - back + (LEAD if k == 2 and c in (0, 3) else 0), -side if c < 2 else side

    def uv(self, place):
        return self.strip % COLUMNS * STRIP_WIDTH + 1.5 + place[0] * DENSITY, STRIP_LINES[self.strip // COLUMNS] + place[1] * DENSITY

    def add_skin(self, mesh, k, rings, owner, back=0.0):
        """The back and both flanks between two rings."""
        a, b = rings
        inside = (a.mean(axis=0) + b.mean(axis=0)) / 2
        for c in range(3):
            ends = ((0, c), (1, c), (1, c + 1), (0, c + 1))
            place = [self.flat(k[r], j, back * (r == 0)) for r, j in ends]
            mesh.add([rings[r][j] for r, j in ends], [self.uv(p) for p in place], inside=inside, island=f"back_{self.strip}", attrs=place, mirrored=not owner)

    def add_end(self, mesh, owner):
        ring, (s, top) = self.rings[2], self.flat(2, 2)
        place = [(s, -top), (s, top), (s + 0.065, 0.075), (s + 0.065, -0.075)]
        mesh.add([ring[1], ring[2], ring[3], ring[0]], [self.uv(p) for p in place], outward=self.ahead(1.0), island=f"back_{self.strip}",
                 attrs=place, mirrored=not owner)

    def add_sole(self, mesh, ends, shares):
        """`ends` are four corners, two near and two far; the inner ones meet the disc's underside."""
        x, y = SOLES[self.i % len(SOLES)]
        place = [(shares[0], -0.125), (shares[1], -0.115), (shares[1], 0.115), (shares[0], 0.125)]
        mesh.add(ends, [(x + s * DENSITY, y + q * DENSITY) for s, q in place], outward=(0, -1, 0), island=f"sole_{self.i % len(SOLES)}",
                 attrs=place, mirrored=self.i >= len(SOLES))


# ---------------------------------------------------------------------------------------------
# Body

def add_flat(mesh, points, middle, outward, island, mirrored=False):
    mesh.add(points, [(middle[0] + p[0] * DENSITY, middle[1] + p[2] * DENSITY) for p in points], outward=(0, outward, 0), island=island,
             attrs=[tuple(p) for p in points], mirrored=mirrored)


def add_disc(mesh, rays):
    centre, crown = np.array([0, PEAK, 0]), [between(i, CROWN) for i in range(COUNT)]
    foot = [between(i, (EDGE, 0)) for i in range(COUNT)]
    for i in range(0, COUNT, 2):
        add_flat(mesh, [centre, crown[i], crown[i + 1], crown[(i + 2) % COUNT]], DISC_TOP, 1, "disc_top")
        add_flat(mesh, [np.zeros(3), foot[i], foot[i + 1], foot[(i + 2) % COUNT]], DISC_BELOW, -1, "disc_below")
    for i, ray in enumerate(rays):
        following, bay = rays[(i + 1) % COUNT], between(i, (EDGE, FURROW))
        add_flat(mesh, [ray.start, ray.rings[0][1], ray.rings[0][2]], DISC_TOP, 1, "disc_top")
        add_flat(mesh, [ray.start, ray.rings[0][2], bay, crown[i]], DISC_TOP, 1, "disc_top")
        add_flat(mesh, [following.start, crown[i], bay, following.rings[0][1]], DISC_TOP, 1, "disc_top")


def add_far_disc(mesh):
    centre, rim = np.array([0, PEAK, 0]), [between(i, (EDGE, 0.385)) for i in range(COUNT)]
    foot = [between(i, (EDGE, 0)) for i in range(0, COUNT, 2)]
    for i in range(0, COUNT, 2):
        add_flat(mesh, [centre, rim[i], rim[i + 1], rim[(i + 2) % COUNT]], DISC_TOP, 1, "disc_top", True)
    for i in range(0, COUNT // 2, 2):
        add_flat(mesh, [np.zeros(3), foot[i], foot[i + 1], foot[(i + 2) % (COUNT // 2)]], DISC_BELOW, -1, "disc_below", True)


def far_ray(ray, mesh):
    """From afar the free ray is one piece, which begins inside the disc."""
    a, b = ray.rings[0].copy(), ray.rings[2].copy()
    a[1:3] += -0.12 * ray.ahead(0)
    a[[0, 3]] += -0.02 * ray.ahead(0)
    b[1:3] = b[1:3] * (1, 0.45, 1) + LEAD * ray.ahead(1)    # low, because it has no face at its end
    b[0], b[3] = b[1] * (1, 0, 1) - 0.035 * ray.right(1), b[2] * (1, 0, 1) + 0.035 * ray.right(1)
    ray.add_skin(mesh, (0, 2), (a, b), False)


def build():
    stretch = 1.0
    for _ in range(8):  # until the span is right
        rays = [Ray(i, stretch) for i in range(COUNT)]
        ends = np.array([ray.rings[2][[0, 3]].mean(axis=0) for ray in rays]) * (1, 0, 1)
        stretch += (SPAN - np.linalg.norm(ends[:, None] - ends[None], axis=2).max()) / 1.5
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0.25, 0))
    add_disc(body, rays)
    model.far["body"] = Mesh()
    add_far_disc(model.far["body"])
    owners = set()
    for pair in range(COUNT // 2):
        name, members = f"arm_{pair + 1}", rays[2 * pair:2 * pair + 2]
        pivot = np.mean([ray.rings[1].mean(axis=0) for ray in members], axis=0)
        outer = model.bone(name, "body", (pivot[0], 0.14, pivot[2]))
        far = model.far[name] = Mesh()
        for ray in members:
            owner = ray.strip not in owners
            owners.add(ray.strip)
            ray.add_skin(body, (0, 1), ray.rings[:2], owner)
            ray.add_skin(outer, (1, 2), (ray.sleeve(), ray.rings[2]), owner, SLEEVE)
            ray.add_end(outer, owner)
            left, right = between(ray.i - 1, (EDGE, 0)), between(ray.i, (EDGE, 0))
            ray.add_sole(body, [left, ray.rings[1][0], ray.rings[1][3], right], (0, 0.37))
            ray.add_sole(outer, [ray.rings[1][0], ray.rings[2][0], ray.rings[2][3], ray.rings[1][3]], (0.37, 0.755))
            far_ray(ray, far)
    return model, rays


# ---------------------------------------------------------------------------------------------
# Texture

SKIN = [(20, 18, 17), (36, 32, 28), (56, 49, 40), (82, 73, 56)]
SPINE = [(116, 88, 50), (178, 136, 72), (220, 184, 112), (238, 214, 152)]
FRINGE = [(92, 86, 62), (152, 140, 100), (206, 190, 140)]


def grid():
    return np.mgrid[0:HEIGHT, 0:WIDTH]


def skin(tone):
    """Blackish olive-brown between the spines, rough with small gills."""
    ys, xs = grid()
    return ramp(tone + 0.34 * (noise(xs / 2.4, ys / 2.4, 3) - 0.5) + 0.26 * (noise(xs / 11, ys / 11, 5) - 0.5), [0.0, 0.35, 0.7, 1.0], SKIN)


def beads(along, off, pitch, wide, seed):
    """How much of a row of blunt spines a texel shows: 1 on a spine, a little between two of them. In texels."""
    number = np.floor(along / pitch + 0.35 * seed)
    place = (along / pitch + 0.35 * seed - number - 0.5) * pitch + 0.5 * (cell_random(number, seed, 13) - 0.5)
    size = wide * (0.82 + 0.36 * cell_random(number, seed, 17))
    return step(size + 0.45, size - 0.45, np.hypot(off + 0.5 * (cell_random(number, seed, 19) - 0.5), 0.80 * place))


def spine_colour(tone):
    ys, xs = grid()
    return ramp(tone + 0.20 * (noise(xs / 7, ys / 7, 23) - 0.5), [0.0, 0.35, 0.7, 1.0], SPINE)


def warts(count, inner, outer, size):
    """Spines of the middle of the disc, as evenly spread as seeds in a sunflower."""
    ys, xs = grid()
    amount = np.zeros(xs.shape)
    for n in range(count):
        radius = np.sqrt(inner ** 2 + (outer ** 2 - inner ** 2) * (n + 0.5) / count)
        way = heading(137.508 * n + 16 * chance(n, 6))
        x, y = DISC_TOP[0] + radius * way[0] * DENSITY - 0.5, DISC_TOP[1] + radius * way[2] * DENSITY - 0.5
        own = size * (0.75 + 0.5 * float(cell_random(n, 7, 3)))
        amount = np.maximum(amount, step(own + 0.5, own - 0.45, np.hypot(xs - x, ys - y)) * (0.72 + 0.28 * float(cell_random(n, 8, 3))))
    return amount


def paint_top(attrs, mask):
    x, _, z = np.moveaxis(attrs, -1, 0)
    radius = np.hypot(x, z)
    ridge, side, furrow = np.full(x.shape, 9.0), np.zeros(x.shape), np.full(x.shape, 9.0)
    which = np.zeros(x.shape, int)
    for i in range(COUNT):
        way = heading(course_of(i))
        off = np.where(x * way[0] + z * way[2] > 0, np.abs(-x * way[2] + z * way[0]), 9.0)
        which, ridge = np.where(off < ridge, i, which), np.minimum(ridge, off)
        way = heading((course_of(i) + course_of(i + 1)) / 2)
        furrow = np.where(x * way[0] + z * way[2] > 0, np.minimum(furrow, np.abs(-x * way[2] + z * way[0])), furrow)
    outwards = step(0.55, 1.05, radius)
    colour = skin(0.52 - 0.40 * step(0.060, 0.008, furrow) * outwards + 0.10 * step(0.5, 0.1, radius))
    along = radius * DENSITY
    # three rows on every ridge: the middle one of large spines, the others begin farther out, where there is room
    row = np.zeros(x.shape)
    for i in range(COUNT):
        begin = 0.40 + 0.17 * float(cell_random(i, 9, 3))
        row = np.where(which == i, beads(along, ridge * DENSITY, 3.3, 1.12, i) * (radius > begin), row)
        fine = beads(along, np.abs(ridge * DENSITY - 3.4), 2.9, 0.62, i + 50) * (radius > 0.74 + 0.12 * float(cell_random(i, 10, 3)))
        side = np.where(which == i, fine, side)
    colour = mix(colour, ramp(0.70 * np.ones(x.shape), [0, 0.5, 1], FRINGE), 0.80 * side)
    row = np.maximum(row, warts(150, 0.0, 0.50, 1.12))
    return mix(colour, spine_colour(0.62 + 0.10 * outwards), 0.90 * row)


def paint_back(attrs, strip):
    s, q = np.moveaxis(attrs, -1, 0)
    side, along = np.abs(q) * DENSITY, (s + EDGE) * DENSITY
    top = np.interp(s, [station[0] for station in STATIONS], [station[1] for station in STATIONS]) * DENSITY
    edge = top + np.interp(s, [station[0] for station in STATIONS], [np.hypot(b - a, h) for _, a, b, h in STATIONS]) * DENSITY
    low = step(top, edge, side)     # 0 on the back, 1 at the foot
    tip = step(0.45, 0.74, s)
    colour = skin(0.52 + 0.16 * tip - 0.20 * step(0.5, 0.0, s) * low)
    # The flanks are paler, because their small spines stand close together, but dark where the rays still touch.
    ys, xs = grid()
    fringe = ramp(0.62 + 0.25 * tip + 0.30 * (noise(xs / 3, ys / 3, 29) - 0.5), [0.0, 0.5, 1.0], FRINGE)
    amount = np.zeros(s.shape)
    for n, share in enumerate((0.26, 0.55, 0.86)):
        amount = np.maximum(amount, beads(along, side - (top + share * (edge - top)), 2.7, 0.85, strip + 70 + 20 * n) * (0.75 + 0.1 * n))
    clear = 1 - 0.70 * step(0.34, 0.05, s) * step(0.15, 0.6, low)
    colour = mix(colour, fringe, np.clip(0.12 * step(0.1, 0.5, low) + 0.85 * amount, 0, 1) * clear)
    colour = mix(colour, fringe, 0.82 * beads(along, side - np.minimum(3.4, 0.92 * top), 2.9, 0.62, strip + 50) * (s < 0.66))
    sway = 0.5 * (noise(s * 9, np.full(s.shape, strip * 7.0), 31) - 0.5) * step(0, 0.15, s)
    colour = mix(colour, spine_colour(0.70 + 0.14 * tip), 0.92 * beads(along, np.abs(q * DENSITY - 2 * sway), 3.3, 1.18, strip + 5))
    return mix(colour, (206, 176, 108), 0.50 * step(0.66, 0.73, s))


def paint_sole(side, along, end):
    """Pale yellow with a furrow full of orange feet; blunt white spines at the margin. In texels."""
    ys, xs = grid()
    colour = np.full((HEIGHT, WIDTH, 3), (208, 184, 126.0)) * (1 + 0.10 * (noise(xs / 2.5, ys / 2.5, 61) - 0.5))[..., None]
    colour = mix(colour, (168, 134, 84), 0.55 * step(1.6, 2.4, side) * step(4.4, 3.6, side))
    colour = mix(colour, (214, 122, 48), 0.85 * step(2.5, 1.7, side))
    colour = mix(colour, (236, 158, 78), 0.75 * ((side > 0.7) & (side < 2.0) & (np.floor(along) % 3 == 0)))
    colour = mix(colour, (150, 78, 36), 0.55 * step(0.8, 0.2, side))
    return mix(colour, (226, 206, 152), 0.6 * end)


def paint_below(attrs):
    x, _, z = np.moveaxis(attrs, -1, 0)
    side, radius = np.full(x.shape, 99.0), np.hypot(x, z)
    for i in range(COUNT):
        way = heading(course_of(i))
        side = np.where(x * way[0] + z * way[2] > 0, np.minimum(side, np.abs(-x * way[2] + z * way[0]) * DENSITY), side)
    narrow = np.interp(radius, [0.25, EDGE], [0.35, 1.0])     # the furrows run together towards the mouth
    colour = paint_sole(side / narrow, radius * DENSITY, np.zeros(x.shape))
    colour = mix(colour, (212, 176, 112), 0.85 * step(0.34, 0.24, radius))
    colour = mix(colour, (176, 116, 70), 0.8 * step(0.20, 0.14, radius))
    return mix(colour, (74, 40, 30), step(0.12, 0.07, radius))


def paint(model):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"disc_top": paint_top, "disc_below": lambda a, m: paint_below(a)}
    for n in range(len(SOLES)):
        painters[f"sole_{n}"] = lambda a, m: paint_sole(np.abs(a[..., 1]) * DENSITY, a[..., 0] * DENSITY, step(0.68, 0.75, a[..., 0]))
    for strip in range(STRIPS):
        painters[f"back_{strip}"] = lambda a, m, n=strip: paint_back(a, n)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, mask)[mask]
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
    """A bone that lies towards `ahead`, its end raised and turned to the ray's right, in the angles of an animation file."""
    axis, a, y = np.cross(ahead, (0, 1, 0)), np.radians(lift), np.radians(-yaw)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    raised = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    m = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ raised
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def animations(rays):
    """The ends of the rays feel about: a slow ripple that runs round the animal, not quite evenly."""
    clip = animkit.Clip(6.0, 24)
    for pair in range(COUNT // 2):
        ahead = rays[2 * pair].ahead(0.5) + rays[2 * pair + 1].ahead(0.5)
        lag = 720 * pair / (COUNT // 2) + 70 * chance(pair, 11)
        clip.rotate(f"arm_{pair + 1}", lambda p, w=ahead / np.linalg.norm(ahead), g=lag: turned(w, 4.0 + 3.8 * sine(p, 1, g + 80), 4.0 * sine(p, 1, g)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    star, limbs = build()
    print(f"{len(star.faces())} faces, {star.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", star.json(bounds=(0.4, 0.15, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(limbs))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(star) if args.layout else paint(star)))
    clash = int((paintkit.coverage(star.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
