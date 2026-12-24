"""Antarctic sea star (Odontaster validus): model, texture and animation.

    python tools/species/antarctic_sea_star.py            writes the three asset files
    python tools/species/antarctic_sea_star.py --layout   writes a texture that shows the layout instead

An adult 8 cm from arm tip to the farthest other arm tip, 16 units to the block, so 1.28 units. It lies on the
ground, y = 0, with the middle of its disc at x = 0, z = 0 and its first arm towards -Z.

The shape is a cushion: the bases of the arms are so broad that they make up the disc. So the disc and the flared base of
every arm are one piece, the bone body, and only the free arms move, in three stiff pieces. Each piece begins a little
inside the one before it, on the straight line of its own sides, so that neither a gap nor a step shows at the joint.

The texture is two pictures of the whole animal, one from above and one from below. The steep flanks are pushed outwards
in them, which gives them the texels they need, so that no seam crosses the back.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "antarctic_sea_star"
WIDTH, HEIGHT = 256, 128
SPAN = 1.28                 # between the two arm tips that are farthest apart
DENSITY = 86                # texels to the unit

# Shares of the arm's reach R, from the middle of the disc to the tip; the notch between two arms lies at 0.48 R.
#        heading, bend of the free arm (degrees), reach, how far the tip turns up
ARMS = [(-2, 9, 1.00, 0.10),
        (73, -14, 0.97, 0.20),
        (142, 12, 1.02, 0.07),
        (217, -8, 0.99, 0.15),
        (288, 16, 0.95, 0.24)]
NOTCH, NOTCH_HALF = 0.480, 0.056     # the bay between two arms is round, so two corners stand for it
#         along, half width, height, height of the margin
STATIONS = [(0.370, 0.280, 0.266, 0.082), (0.52, 0.180, 0.224, 0.078), (0.68, 0.140, 0.180, 0.070), (0.82, 0.110, 0.142, 0.060),
            (0.93, 0.082, 0.112, 0.050), (1.00, 0.044, 0.076, 0.036)]
PIECES = {"": (1, 2), "_mid": (2, 3), "_tip": (3, 5)}  # first and last station of each bone
SLEEVE = 0.032
FLAT_TOP, FLAT_BELOW = 0.48, 0.94    # shares of the half width
SHARES = (-FLAT_BELOW, -1, -FLAT_TOP, FLAT_TOP, 1, FLAT_BELOW)
PEAK, FURROW = 0.295, (0.335, 0.226)  # height of the middle; place and height of the dent between two arms

ABOVE, BELOW = (62.5, 65.5), (190.5, 65.5)       # where the middle of the disc lies in the two pictures
FLANK, WALL, END = 0.080, 0.060, 0.050  # how far the margin, the wall below it and the blunt end are pushed outwards


def heading(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


class Ring:
    """Six corners from the lower left edge over the back to the lower right one; left as seen along the arm. `above` and
    `below` are their places on the two pictures, in the same measure."""

    def __init__(self, corners, above, below, s):
        self.corners, self.above, self.below, self.s = corners, above, below, s
        self.centre = corners[[1, 2, 3, 4]].mean(axis=0)


def simple(arms):
    """The rings as they are seen from afar: neighbours meet in one point of the bay, and there is no wall, as the flanks go on to the ground."""
    rings = [[Ring(ring.corners.copy(), ring.above.copy(), ring.below.copy(), ring.s) for ring in arm.rings] for arm in arms]
    for one, other in zip(rings, rings[1:] + rings[:1]):
        for part in ("corners", "above"):
            a, b = getattr(one[0], part), getattr(other[0], part)
            a[4] = b[1] = (a[4] + b[1]) / 2
    for ring in sum(rings, []):
        ring.corners[[1, 4], 1] = 0.55 * ring.corners[[1, 4], 1] + 0.45 * ring.corners[[0, 5], 1]
        ring.corners[[0, 5]] = ring.corners[[1, 4]]
    return rings


class Arm:
    def __init__(self, i):
        self.i, self.name = i, f"arm_{i + 1}"
        self.start, self.bend, self.size, self.rise = ARMS[i]
        self.rings = [self.ring(k) for k in range(len(STATIONS))]

    def course(self, s):
        return self.start + self.bend * max(0, s - STATIONS[1][0]) / (1 - STATIONS[1][0]) * 1.6

    def flat_at(self, s):
        """The middle line on the ground: straight to the free arm, then bent."""
        first = min(s, STATIONS[1][0])
        steps = np.linspace(first, s, 21)
        return first * heading(self.start) * self.size + sum(heading(self.course((a + b) / 2)) * (b - a) for a, b in zip(steps, steps[1:])) * self.size

    def lift(self, s):
        return self.rise * max(0, (s - 0.66) / 0.34) ** 1.7

    def ring(self, k):
        s, wide, high, margin = STATIONS[k]
        ahead = heading(self.course(s))
        right = np.array([-ahead[2], 0, ahead[0]])
        pitch = np.arctan2(self.lift(s) - self.lift(s - 0.05), 0.05 * self.size)
        up = np.array([0, np.cos(pitch), 0]) - np.sin(pitch) * ahead
        flat, middle = self.flat_at(s), self.flat_at(s) + (0, self.lift(s), 0)
        low = 0.012 if k == len(STATIONS) - 1 else 0
        heights = (low, margin, high, high, margin, low)
        corners = np.array([middle + a * wide * right + h * up for a, h in zip(SHARES, heights)])
        above = np.array([flat + (a * wide + np.sign(a) * (FLANK if abs(a) == 1 else 0)) * right for a in SHARES])
        below = np.array([flat + (a * wide * (FLAT_BELOW if abs(a) == 1 else 1) + np.sign(a) * (WALL if abs(a) == 1 else 0)) * right for a in SHARES])
        if k == 0:  # neighbours meet in the bay between them
            for corner, bay in ((1, notch(self.i - 1)[1]), (4, notch(self.i)[0])):
                foot, outwards = 0 if corner == 1 else 5, bay / np.linalg.norm(bay)
                corners[corner], corners[foot] = bay + (0, margin, 0), bay - outwards * 0.012
                above[corner], below[foot], below[corner] = bay + outwards * FLANK, corners[foot], corners[foot] + outwards * WALL
        return Ring(corners, above, below, s)

    def sleeve(self, k):
        """Where a piece begins, inside the one before it: on the line of its own sides, as far as that lies within the other's skin."""
        before, here, following = self.rings[k - 1:k + 2]
        share, t = SLEEVE / (following.s - here.s), SLEEVE / (here.s - before.s)
        corners, above, below = (a - (b - a) * share for a, b in ((here.corners, following.corners), (here.above, following.above), (here.below, following.below)))
        skin = here.corners * (1 - t) + before.corners * t
        ahead, middle = heading(self.course(here.s)), skin.mean(axis=0)
        right = np.array([-ahead[2], 0, ahead[0]])
        for c, corner in enumerate(corners):
            side, limit = (corner - middle) @ right, 0.985 * ((skin[c] - middle) @ right)
            if abs(side) > abs(limit):
                corner += (limit - side) * right
            corner[1] = min(corner[1], skin[c][1] - 0.002) if c in (2, 3) else max(corner[1], skin[c][1] + 0.002)
        return Ring(corners, above, below, here.s - SLEEVE)


def notch(i):
    """The two corners of the bay between arm i and the next one, on the ground."""
    a, b = ARMS[i % 5][0], ARMS[(i + 1) % 5][0]
    b += 360 * (b < a)
    out, aside = heading((a + b) / 2), heading((a + b) / 2 + 90)
    return NOTCH * out - NOTCH_HALF * aside, NOTCH * out + NOTCH_HALF * aside


def add(mesh, points, places, picture, attrs, scale, **more):
    """A face, given in shares of the reach. `attrs`: along the arm, nearness to the margin, on the wall below it."""
    corner = ABOVE if picture == "above" else BELOW
    mesh.add([np.asarray(p) * scale for p in points], [(corner[0] + p[0] * scale * DENSITY, corner[1] + p[2] * scale * DENSITY) for p in places],
             island=picture, attrs=attrs, **more)


def add_tube(mesh, rings, scale, far=False):
    """The back and flanks show the picture from above, the walls and the sole the one from below."""
    for a, b in zip(rings, rings[1:]):
        inside = (a.corners.mean(axis=0) + b.corners.mean(axis=0)) / 2 * scale
        for k in range(5):
            wall = k in (0, 4)
            if far and wall:
                continue
            ends = ((a, k), (b, k), (b, k + 1), (a, k + 1))
            margin = [float(c in (1, 4)) for _, c in ends]
            points = [r.corners[c] for r, c in ends]
            add(mesh, points, [(r.below if wall else r.above)[c] for r, c in ends], "below" if wall else "above",
                [(r.s, m, m if wall else 0) for (r, _), m in zip(ends, margin)], scale, inside=inside, mirrored=far)
        ends = ((a, 0), (b, 0), (b, 5), (a, 5))
        add(mesh, [r.corners[c] for r, c in ends], [r.below[c] for r, c in ends], "below", [(r.s, 0, 0) for r, _ in ends], scale, inside=inside, mirrored=far)


def add_end(mesh, ring, ahead, scale, far=False):
    c, up, down = ring.corners, ring.above, ring.below
    if far:
        add(mesh, c[[1, 2, 3, 4]], [up[2] + END * ahead, up[2], up[3], up[3] + END * ahead], "above", [(1, 0, 0)] * 4, scale, outward=ahead, mirrored=True)
        return
    add(mesh, c[[1, 2, 3, 4]], [up[2] + END * ahead, up[2], up[3], up[3] + END * ahead], "above", [(1, 1, 0), (1, 0, 0), (1, 0, 0), (1, 1, 0)], scale, outward=ahead)
    add(mesh, c[[0, 1, 4, 5]], [down[0], down[0] + END * ahead, down[5] + END * ahead, down[5]], "below", [(1, 1, 1)] * 4, scale, outward=ahead)


def add_disc(mesh, first, scale, far=False):
    centre = np.array([0, PEAK, 0])

    def top(points, places, margins):
        add(mesh, points, places, "above", [(0, m, 0) for m in margins], scale, outward=(0, 1, 0), mirrored=far)

    for i, ring in enumerate(first):
        after = first[(i + 1) % 5]
        c, d = ring.corners, after.corners
        top([centre, c[2], c[3]], [centre, c[2], c[3]], (0, 0, 0))
        if far:
            top([centre, c[3], c[4], d[2]], [centre, c[3], ring.above[4], d[2]], (0, 0, 1, 0))
            continue
        out = c[4] + d[1]
        out[1] = 0
        dent = FURROW[0] * out / np.linalg.norm(out) + (0, FURROW[1], 0)
        top([centre, c[3], dent], [centre, c[3], dent], (0, 0, 0))
        top([centre, dent, d[2]], [centre, dent, d[2]], (0, 0, 0))
        top([dent, c[3], c[4]], [dent, c[3], ring.above[4]], (0, 0, 1))
        top([dent, d[1], d[2]], [dent, after.above[1], d[2]], (0, 1, 0))
        top([dent, c[4], d[1]], [dent, ring.above[4], after.above[1]], (0, 1, 1))
        add(mesh, [c[5], c[4], d[1], d[0]], [ring.below[5], ring.below[4], after.below[1], after.below[0]], "below", [(0, 0, 0), (0, 1, 1), (0, 1, 1), (0, 0, 0)], scale, outward=out)
    sole = [(ring.corners[c], ring.below[c]) for ring in first for c in (0, 5)]
    if far:
        sole = [(ring.corners[5], ring.corners[5]) for ring in first]
    for a in range(1, len(sole) - 2, 2):
        part = [sole[0], sole[a], sole[a + 1], sole[a + 2]]
        add(mesh, [p for p, _ in part], [p for _, p in part], "below", [(0, 0, 0)] * 4, scale, outward=(0, -1, 0), mirrored=far)
    if far:
        part = [sole[0], sole[3], sole[4]]
        add(mesh, [p for p, _ in part], [p for _, p in part], "below", [(0, 0, 0)] * 3, scale, outward=(0, -1, 0), mirrored=True)


def build():
    arms = [Arm(i) for i in range(5)]
    ends = [np.concatenate([ring.corners for ring in arm.rings[3:]]) for arm in arms]
    scale = SPAN / max(np.linalg.norm(a[:, None] - b[None], axis=2).max() for a in ends for b in ends)
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0.4 * PEAK * scale, 0))
    far = model.far["body"] = Mesh()
    plain = simple(arms)
    add_disc(body, [arm.rings[0] for arm in arms], scale)
    add_disc(far, [rings[0] for rings in plain], scale, far=True)
    for arm, rings in zip(arms, plain):
        ahead = heading(arm.course(1.0))
        add_tube(body, arm.rings[:2], scale)
        add_tube(far, rings[:2], scale, far=True)
        for piece, (first, last) in PIECES.items():
            parent = {"": "body", "_mid": arm.name, "_tip": f"{arm.name}_mid"}[piece]
            mesh = model.bone(arm.name + piece, parent, arm.rings[first].centre * scale)
            add_tube(mesh, [arm.sleeve(first)] + arm.rings[first + 1:last + 1], scale)
            distant = model.far[arm.name + piece] = Mesh()
            if piece == "":  # from afar the inner two pieces are one
                add_tube(distant, [rings[1], rings[3]], scale, far=True)
            elif piece == "_tip":
                add_tube(distant, [rings[3], rings[5]], scale, far=True)
        add_end(mesh, arm.rings[-1], ahead, scale)
        add_end(distant, rings[-1], ahead, scale, far=True)
    return model, arms, scale


# ---------------------------------------------------------------------------------------------
# Texture

CRIMSON = [(134, 18, 34), (170, 28, 42), (199, 42, 50), (218, 66, 62)]
GRANULE, PALE = (240, 146, 140), (250, 214, 196)
CREAM = [(204, 142, 92), (228, 178, 124), (242, 204, 154), (250, 222, 182)]


def plane(corner):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return xs, ys, xs + 0.5 - corner[0], ys + 0.5 - corner[1]


def middle_lines(arms, scale):
    """The middle line of every arm on a picture, in texels from the middle of the disc."""
    return [np.array([arm.flat_at(s)[[0, 2]] for s in np.linspace(0, 1.05, 22)]) * scale * DENSITY for arm in arms]


def beside(lines, x, z):
    """Distance of every texel from the nearest middle line, and which arm that is."""
    each = np.stack([np.min([segment_distance(x, z, a, b)[0] for a, b in zip(line, line[1:])], axis=0) for line in lines])
    return each.min(axis=0), each.argmin(axis=0)


def granules(lines, near):
    """The tufts of tiny spines on the back stand in rows along each arm, every other row shifted by half a step. Each is set
    onto a texel of its own, and those that come too close to another are left out."""
    amount, taken = np.zeros((HEIGHT, WIDTH)), []
    for i, line in enumerate(lines):
        way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        for row in sorted(range(-14, 15), key=abs):
            for n in range(40):
                along = 1.5 + n * 2.9 + 1.45 * (row % 2)
                if along >= way[-1]:
                    break
                at = np.array([np.interp(along, way, line[:, c]) for c in (0, 1)])
                k = min(np.searchsorted(way, along), len(line) - 1)
                ahead = (line[k] - line[k - 1]) / np.linalg.norm(line[k] - line[k - 1])
                x, y = np.floor(at + row * 2.5 * np.array([-ahead[1], ahead[0]]) + ABOVE).astype(int)
                if not (0 <= x < WIDTH // 2 and 0 <= y < HEIGHT) or near[y, x] != i or any((x - a) ** 2 + (y - b) ** 2 < 5 for a, b in taken):
                    continue
                taken.append((x, y))
                amount[y, x] = 0.75 + 0.25 * cell_random(x, y, 5)
    return amount


def paint_above(attrs, lines, scale):
    """Crimson with rows of paler granules, dark in the dents between the arms, warm on the flanks; margin and tips pale."""
    xs, ys, x, z = plane(ABOVE)
    s, margin = attrs[..., 0], attrs[..., 1]
    unit = scale * DENSITY
    away, near = beside(lines, x, z)
    reach = np.hypot(x, z) / unit
    tone = 0.80 - 0.018 * away * step(0.50, 0.30, reach) - 0.10 * step(0.35, 0.0, reach) - 0.12 * margin
    tone = tone + 0.20 * (noise(xs / 8, ys / 8, 3) - 0.5) + 0.05 * (cell_random(xs, ys, 4) - 0.5)
    colour = ramp(tone, [0.15, 0.45, 0.75, 1.0], CRIMSON)
    colour = mix(colour, (226, 78, 50), 0.30 * step(0.2, 0.6, margin) * step(1.0, 0.7, margin))
    colour = mix(colour, GRANULE, 0.42 * granules(lines, near))
    colour = mix(colour, (244, 176, 164), 0.70 * step(0.78, 0.97, margin))
    colour = mix(colour, PALE, 0.80 * step(0.89, 1.0, s))
    plate = np.hypot(x - 0.135 * unit, z - 0.075 * unit)  # the sieve plate, a pale button beside the middle
    return mix(colour, (250, 190, 176), 0.85 * step(2.4, 1.4, plate))


def paint_below(attrs, lines, scale):
    """Yellowish cream with a furrow along every arm, its feet beside it; the short spines of the margin stand like teeth."""
    xs, ys, x, z = plane(BELOW)
    s, wall = attrs[..., 0], attrs[..., 2]
    away, _ = beside(lines, x, z)
    tone = 0.72 + 0.10 * step(3, 9, away) + 0.12 * (noise(xs / 5, ys / 5, 13) - 0.5) + 0.10 * (cell_random(xs, ys, 14) - 0.5)
    colour = ramp(tone, [0.2, 0.5, 0.75, 1.0], CREAM)
    colour = mix(colour, (252, 226, 176), 0.65 * ((away > 1.1) & (away < 2.3) & ((xs + ys) % 2 == 0)))
    colour = mix(colour, (196, 126, 74), 0.40 * step(3.6, 2.8, away) * step(2.0, 2.4, away))
    colour = mix(colour, (190, 118, 68), 0.75 * step(1.3, 0.6, away) * step(1.0, 0.94, s))
    colour = mix(colour, (150, 84, 50), 0.80 * step(2.6, 1.4, np.hypot(x, z)))
    # The wall rises from the pale spines at the ground to the margin that the back shares.
    colour = mix(colour, (250, 172, 152), step(0.05, 0.30, wall))
    colour = mix(colour, (238, 122, 112), step(0.35, 0.90, wall))
    return mix(colour, PALE, 0.80 * step(0.89, 1.0, s) * step(0.1, 0.4, wall))


def paint(model, arms, scale):
    faces, lines = model.faces(), middle_lines(arms, scale)
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("above", paint_above), ("below", paint_below)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, lines, scale)[mask]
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
    """Hardly any movement: one arm after another lifts a little, and its tip curls up and sinks again."""
    clip = animkit.Clip(16.0, 48)
    for arm in arms:
        lag = 144 * arm.i   # not the neighbour next, but the one after it
        ways = [heading(arm.course(STATIONS[first][0])) for first, _ in PIECES.values()]
        clip.rotate(arm.name, lambda p, w=ways[0], g=lag: turned(w, 0.8 + 0.8 * sine(p, 1, g), 1.2 * sine(p, 1, g + 60)))
        clip.rotate(f"{arm.name}_mid", lambda p, w=ways[1], g=lag: turned(w, 1.8 + 1.8 * sine(p, 1, g + 30), 2.2 * sine(p, 1, g + 90)))
        clip.rotate(f"{arm.name}_tip", lambda p, w=ways[2], g=lag: turned(w, 6 + 6 * sine(p, 1, g + 60), 3.5 * sine(p, 1, g + 130)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    star, limbs, reach = build()
    points = np.array([p for face in star.faces() for p in face.points])
    print(f"{len(star.faces())} faces, {star.far_faces()} from afar; reach {reach:.3f}, from {points.min(axis=0).round(3)} to {points.max(axis=0).round(3)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", star.json(bounds=(0.2, 0.1, 0.02)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(limbs))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(star) if args.layout else paint(star, limbs, reach)))
    clash = int((paintkit.coverage(star.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
