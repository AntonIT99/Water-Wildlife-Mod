"""Common dolphinfish or mahi-mahi (Coryphaena hippurus): model, two textures and animations.

    python tools/species/mahi_mahi.py            writes the four asset files
    python tools/species/mahi_mahi.py --layout   writes textures that show the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the chin to the line
through the tips of the tail. All measures below are per cent of that length: `d` behind the tip of the lower
jaw, `v` above the axis, which runs through the stalk of the tail. They are taken from a female photographed
exactly from the side, 19.5 % deep, with the end of the gill cover at 18 % and the anal fin from 46 % on, and
compared with living fish. D about 60, A 27.

Females have a sloping, rounded forehead; a bull carries a high, blunt crest of bone. The game changes only the
texture between the sexes, so the skin is the female's, and the crest is a shell over it that starts from the
skin's own corners. The female's texture leaves the shell out and cuts the dorsal fin lower, since the bull's
stands on the crest.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "mahi_mahi"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 512
LENGTH = 16.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 34            # texels per unit: a texel is 1.8 mm of fish
EYE_DENSITY = 46
AXIS = 2.39             # height of the axis: the lowest fin tips end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, -0.8, -3.0, 0.95, -1.95),
    (0.5, 0.35, -3.6, 1.35, -2.05),
    (2.4, 2.9, -5.0, 2.20, -2.75),
    (5.3, 5.4, -6.6, 3.00, -3.95),
    (9.2, 7.35, -8.2, 3.60, -2.90),
    (13.0, 8.45, -9.2, 4.00, -2.00),
    (18.0, 9.10, -9.9, 4.30, -1.40),
    (24.0, 9.35, -10.2, 4.35, -1.10),
    (32.0, 9.00, -10.15, 4.20, -0.90),
    (39.0, 8.20, -9.75, 3.90, -0.75),
    (45.0, 7.35, -9.25, 3.55, -0.60),
    (53.5, 6.15, -8.10, 3.00, -0.45),
    (61.0, 5.10, -6.70, 2.45, -0.30),
    (67.0, 4.20, -5.45, 2.00, -0.20),
    (73.5, 3.10, -3.85, 1.50, -0.10),
    (79.5, 2.20, -2.45, 1.05, 0.00),
    (83.0, 2.05, -2.20, 0.80, 0.00),
])
# The back of the bull. Its forehead rises almost straight from the upper lip.
CREST_TOP = Profile(("top",), [(0.5, 0.35), (0.95, 4.0), (1.75, 6.7), (3.1, 8.7), (5.2, 10.2), (8.0, 11.3), (12.5, 12.0), (18.0, 12.3), (24.0, 12.1), (32.0, 10.7), (39.0, 8.85), (45.0, 7.35), (100, 0)])
UPPER_TIP = 0.5                 # the lower jaw reaches this far beyond the upper one
MOUTH_CORNER = 5.3
JOINTS = (45.0, 67.0, 79.5)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER_BODY = (0, 20, 39, 57, 74, 90)
UPPER_HEAD = (0, 22, 42, 60, 84, 90)
LOWER = (90, 66, 44, 22, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0, 0.14, 0.28, 0.34, 0.34, 0.26, 0.10, 0])   # how far the gill cover stands out
GILL = (15.6, 15.7, 16.0, 16.8, 17.8, 18.2, 18.1, 17.2, 15.6, 14.4)       # its edge, point by point


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    return OUTLINE("lip", d)


def half_width(d):
    return OUTLINE("w", d)


def back(form, d):
    """Height of the back, with the crest of the bull."""
    return np.maximum(top(d), CREST_TOP("top", d)) if form == "male" else top(d)


def angles_at(i, d):
    head = min(step(0.4, 3.5, d), step(17.0, 10.5, d))
    return np.radians(UPPER_BODY[i] + (UPPER_HEAD[i] - UPPER_BODY[i]) * head)


def section(ds, wide=1.0):
    """Half ring of (x, v, d). Each point may sit at its own `d`, which lets a ring sweep backwards."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        w, middle = half_width(d) * wide, lip(d)
        if i <= WIDEST:
            points.append((w * np.sin(angles_at(i, d)), middle + (top(d) - middle) * np.cos(angles_at(i, d)), d))
        else:
            angle = np.radians(LOWER[i - WIDEST])
            points.append((w * np.sin(angle), middle + (bot(d) - middle) * np.cos(angle), d))
    return np.array(points)


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    d = ring[0, 2]
    ring[:, 2] += np.interp(d, [0.0, 3.0], [0.75, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(d)
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.75, 0.10), (0.5, 0.16), (0.25, 0.20), (0, 0.20))]
    return rounded(ring)


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def raw_rings():
    gill = section(GILL)
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP * (0.35 + 0.65 * gill[:, 0] / gill[:, 0].max()))
    shoulder[:, 2] -= 0.04 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 2] += (0.6, 0.7, 1.1, 1.8, 2.5, 2.9, 2.5, 1.6, 0.8, 0.6)
    return [snout(UPPER_TIP), snout(2.4), section(MOUTH_CORNER), section(9.2), section(12.7), gill, shoulder, section(24.0),
            section(32.0), section(39.0), section(JOINTS[0]), section(53.5), section(61.0), section(JOINTS[1]), section(73.5), section(JOINTS[2]), fork]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 10, 13, 15
EYE = dict(d=7.25, v=-0.95, radius=1.42 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

CREST_EDGE = 3                                  # the point of a half ring from which the crest rises
# It leaves the skin at the lip and is back in it at the last of these rings. Those between two rings of the
# skin round the forehead; they stand on the straight edge between the two.
CREST_RINGS = (0, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 8, 9, 10)
# The front of the crest is blunt: for each of its rings the points from the ridge down, without the one on the skin (x, v, d).
CREST_FRONT = {1: [(0, 4.0, 0.95), (1.00, 3.75, 1.20), (1.60, 2.9, 1.65), (1.95, 1.5, 2.15)],
               1.5: [(0, 6.7, 1.75), (1.15, 6.35, 1.95), (1.90, 5.0, 2.50), (2.30, 2.9, 3.20)],
               2: [(0, 8.7, 3.10), (1.25, 8.25, 3.25), (2.15, 6.5, 3.75), (2.62, 3.7, 4.60)],
               2.5: [(0, 10.2, 5.20), (1.35, 9.65, 5.30), (2.42, 7.6, 5.70), (2.92, 4.6, 6.40)],
               3: [(0, 11.3, 8.00), (1.45, 10.7, 8.10), (2.65, 8.4, 8.40), (3.16, 5.3, 8.80)]}
CREST_ANGLES = (0, 19, 36, 51)                  # behind it, the same points on an ellipse, as in `section`
CREST_FOOT = len(CREST_ANGLES)                  # the point on the skin


def crest_rings():
    """The shell of the crest: for each ring the points from the ridge down to the skin."""
    skin, shell = raw_rings(), []
    for i in CREST_RINGS:
        a, b = int(np.floor(i)), int(np.ceil(i))
        ring = (skin[a] + (skin[b] - skin[a]) * (i - a))[:CREST_EDGE + 1]
        foot = ring[CREST_EDGE]
        if i in CREST_FRONT:
            points = CREST_FRONT[i]
        elif i in (CREST_RINGS[0], CREST_RINGS[-1]):
            points = [ring[0], ring[1], ring[2], (ring[2] + foot) / 2]
        else:
            points = []
            for degrees in CREST_ANGLES:
                angle = np.radians(degrees)
                d = np.interp(degrees, [0, 57], [ring[0, 2], foot[2]])
                wide = half_width(d) * (1.0 + 0.10 * step(24, 13, d))
                points.append((wide * np.sin(angle), lip(d) + (back("male", d) - lip(d)) * np.cos(angle), d))
        shell.append(place(np.array([*points, foot])))
    return shell


# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "crest": (2, 160), "dorsal": (2, 246), "anal": (262, 160), "caudal": (396, 246), "pectoral": (2, 364), "pelvic": (2, 404),
          "eye": (90, 364), "jaw": (124, 364), "mouth": (180, 364), "gills": (190, 364), "lip": (200, 364)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


class Blade(Fin):
    """A sickle-shaped fin. Its stations run from the root to the tip, each a pair of points on the leading
    and on the trailing edge; so `along` leads across the blade, and lines of the same `along` run as its
    rays do, nearly parallel to the leading edge. The first station is left as it is, for the root."""

    def __init__(self, stations, columns, pad):
        self.rays = np.asarray(stations, float)
        self.columns = list(columns)
        lead, trail = self.rays[:, 0], self.rays[:, 1]
        across = trail - lead
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        inner, outer = lead - pad * across, trail + pad * across
        inner[0], outer[0] = lead[0], trail[0]
        end = self._unit(self.rays[-1].mean(axis=0) - self.rays[-2].mean(axis=0))
        inner[-1] += pad * end
        outer[-1] += pad * end
        for edge, points, way in ((inner, lead, -across), (outer, trail, across)):
            for _ in range(8):
                for a, b in zip(self.columns, self.columns[1:]):
                    line = edge[b] - edge[a]
                    normal = np.array([-line[1], line[0]]) / np.linalg.norm(line)
                    normal *= np.sign(normal @ (way[a] + way[b])) or 1.0
                    over = max((normal @ (points[i] - edge[a]) + pad for i in range(a + 1, b)), default=0)
                    if over > 0:
                        for i in (a, b):
                            if i > 0:
                                edge[i] += over * way[i]
        self.inner, self.outer = inner, outer
        every = np.concatenate([inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def blade(lead, trail, count, columns, pad=0.05):
    """A Blade between two edges given by a few points each; the points between them lie on smooth curves."""
    def curve(points):
        points = np.asarray(points, float) * UNIT
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        want = np.linspace(0, 1, count)
        # a cubic through the points (Catmull-Rom), sampled evenly
        slope = np.gradient(points, run, axis=0)
        i = np.clip(np.searchsorted(run, want * run[-1], side="right") - 1, 0, len(run) - 2)
        h = (run[i + 1] - run[i])[:, None]
        t = ((want * run[-1] - run[i])[:, None]) / h
        return ((2 * t**3 - 3 * t**2 + 1) * points[i] + (t**3 - 2 * t**2 + t) * h * slope[i]
                + (3 * t**2 - 2 * t**3) * points[i + 1] + (t**3 - t**2) * h * slope[i + 1])
    return Blade(np.stack([curve(lead), curve(trail)], axis=1), columns, pad)


class Ribbon:
    """A long fin on the midline that crosses the joints of the body. Its rays slope, but the sheet is cut
    upright at every joint, on the axis about which the joint turns: so no gap opens there.

    `rays` are pairs of (d, v) from the base to the tip, `cuts` the places of the columns."""

    def __init__(self, rays, cuts, base, sign, pad=0.4, embed=0.8):
        self.rays, self.cuts, self.sign = np.asarray(rays, float), np.asarray(cuts, float), sign
        base_d, base_v = self.rays[:, 0].T
        d, v = self.rays[:, 1].T
        self.root = base(self.cuts) - sign * embed
        ends = np.interp(self.cuts, d, sign * v, left=sign * base_v[0]) + pad
        for _ in range(12):
            for a in range(len(self.cuts) - 1):
                inside = (d >= self.cuts[a]) & (d <= self.cuts[a + 1])
                if inside.any():
                    over = np.max(sign * v[inside] + pad - np.interp(d[inside], self.cuts[a:a + 2], ends[a:a + 2]))
                    if over > 0:
                        ends[a:a + 2] += over
        self.edge = sign * ends
        self.high = max(self.root.max(), self.edge.max())
        self.low = min(self.root.min(), self.edge.min())

    def add_to(self, mesh, start, end, corner, island):
        for a, b in zip(range(len(self.cuts)), range(1, len(self.cuts))):
            if start <= self.cuts[a] and self.cuts[b] <= end:
                # At a joint the front piece runs on a hair under the next one: folding turns the two a little apart.
                far = self.cuts[b] + 0.4 * (self.cuts[b] == end)
                share = (far - self.cuts[a]) / (self.cuts[b] - self.cuts[a])
                corners = [(self.cuts[a], self.root[a]), (far, self.root[a] + share * (self.root[b] - self.root[a])),
                           (far, self.edge[a] + share * (self.edge[b] - self.edge[a])), (self.cuts[a], self.edge[a])]
                mesh.add([at(0, v, d) for d, v in corners], [np.array(corner) + ((d - self.cuts[0]) * UNIT * DENSITY, (self.high - v) * UNIT * DENSITY) for d, v in corners],
                         outward=(-1, 0, 0), island=island, attrs=corners)


DORSAL = (10.0, 77.0)
ANAL = (46.0, 77.0)
# Height of the dorsal fin above the back of either sex: highest in front, then a long low hem.
DORSAL_HEIGHT = Profile(("female", "male"), [
    (10.0, 0.6, 0.2), (12.0, 2.2, 1.6), (15.0, 4.6, 4.2), (19.0, 6.4, 6.6), (24.0, 7.3, 8.2), (29.0, 7.2, 8.5), (35.0, 6.0, 7.6), (42.0, 4.5, 5.9),
    (50.0, 3.4, 4.3), (59.0, 2.7, 3.2), (69.0, 2.4, 2.7), (74.5, 2.5, 2.7), (77.0, 3.0, 3.3)])
DORSAL_BASES = np.linspace(*DORSAL, 60)


def dorsal_share(form, d):
    """How much of the longer ray, the bull's, the fin of a sex reaches, and how much of it is hidden in its back."""
    full = back("male", d) + DORSAL_HEIGHT("male", d) - top(d)
    return (back(form, d) + DORSAL_HEIGHT(form, d) - top(d)) / full, (back(form, d) - top(d)) / full


def fins():
    """The fins in their own planes: the ribbons in per cent, the others in units."""
    lean = np.radians(np.interp(DORSAL_BASES, [10, 30, 60, 77], [30, 36, 46, 56]))
    reach = back("male", DORSAL_BASES) + DORSAL_HEIGHT("male", DORSAL_BASES) - top(DORSAL_BASES)
    dorsal = [((d, top(d)), (d + n * np.tan(a), top(d) + n)) for d, n, a in zip(DORSAL_BASES, reach, lean)]
    bases = np.linspace(*ANAL, 27)
    lengths = np.interp(bases, [46.0, 47.2, 48.5, 51.0, 54.0, 58.0, 64.0, 73.0, 77.0], [3.6, 4.9, 4.7, 3.5, 2.8, 2.4, 2.2, 2.1, 2.6])
    lean = np.radians(np.interp(bases, [46, 55, 77], [36, 46, 58]))
    anal = [((d, bot(d)), (d + n * np.tan(a), bot(d) - n)) for d, n, a in zip(bases, lengths, lean)]
    # One lobe of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(79.7, -0.25), (81.4, 2.8), (86.0, 6.1), (92.4, 9.9), (99.3, 13.5)], [(84.6, -0.25), (86.4, 1.3), (90.4, 4.4), (95.4, 8.7), (99.85, 13.3)], 17, [0, 3, 7, 11, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.0, 0.95), (3.0, 1.45), (7.5, 1.15), (12.6, -0.75)], [(-1.0, -0.85), (2.2, -1.75), (6.5, -1.90), (12.2, -1.25)], 13, [0, 4, 8, 12])
    pelvic = blade([(-0.8, 0.95), (5.0, 1.60), (12.8, 0.55)], [(-0.8, -0.85), (4.0, -1.95), (11.3, -1.60)], 11, [0, 5, 10])
    return {"dorsal": Ribbon(dorsal, [9.0, 13.0, 20.0, 27.0, 36.0, JOINTS[0], 55.0, JOINTS[1], 82.2], top, 1),
            "anal": Ribbon(anal, [45.4, 50.0, 55.5, JOINTS[1], 81.9], bot, -1), "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(4.05, -3.3, 19.4)
PECTORAL = axes([0.24, -0.10, 0.96], [-0.10, 1, 0])
PELVIC_ORIGIN = at(1.25, -9.5, 20.4)
PELVIC = axes([0.12, -0.30, 0.94], [0.62, -0.78, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 32))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 5.8))
    for name, parent, d, outline in (("dorsal_fin_1", "body", JOINTS[0], top), ("dorsal_fin_2", "rear", JOINTS[0], top), ("dorsal_fin_3", "tail", JOINTS[1], top),
                                     ("anal_fin", "rear", JOINTS[0], bot), ("anal_fin_2", "tail", JOINTS[1], bot)):
        model.bone(name, parent, at(0, float(outline(d)), d))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft([place(ring) for ring in raw_rings()], DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        # one more value for the painter: the way over the skin, up from the axis, in per cent
        attrs = [(*a, (-uv[1] / DENSITY - AXIS) / UNIT) for a, uv in zip(attrs, flat)]
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def middle(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, middle(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 9]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j], 0) for j in corners], mirrored=True)

    crest, crest_far = add_crest(body, loft)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.88, 0.94, 1) + centre - (0, 0, 0.05 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open. It reaches a little beyond the upper one.
    def jaw_ring(d, wide=1.0, tongue=0.35):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.012, 0.020, 0.024, 0.026], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.92, tongue=0.05), jaw_ring(2.2, 1.01), jaw_ring(MOUTH_CORNER, 1.025) - cover, jaw_ring(6.6, 1.0) - 0.2 * cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            # the foremost piece looks out beyond the upper jaw
            name = "lip" if i == 0 else "mouth"
            jaw.add(points, patch(name), outward=(0, 1, 0), island=name)
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 1.5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    for name, bones in (("dorsal", (("dorsal_fin_1", 0, JOINTS[0]), ("dorsal_fin_2", JOINTS[0], JOINTS[1]), ("dorsal_fin_3", JOINTS[1], 100))),
                        ("anal", (("anal_fin", 0, JOINTS[1]), ("anal_fin_2", JOINTS[1], 100)))):
        for bone, start, end in bones:
            parts[name].add_to(model.mesh(bone), start, end, LAYOUT[name], name)
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, corner=LAYOUT["caudal"], island="caudal", outward=(-1, 0, 0))
    parts["caudal"].add_to(caudal, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0095)
    model.far["body"].faces += crest_far
    return model, parts


def add_crest(body, loft):
    """The crest of the bull, a shell over the skin of forehead, nape and front back. It is unrolled from the
    skin upwards, each point as far from the one below it as on the fish, in the direction seen from the side;
    so the blunt front keeps its texels square. Returns also the few faces that show it from afar."""
    shell = crest_rings()
    flat, way = [], []
    for i, ring in zip(CREST_RINGS, shell):
        uv, up = [np.array([ring[-1, 2], -ring[-1, 1]])], [(-np.mean([loft.flat[n][CREST_EDGE][1] for n in (int(np.floor(i)), int(np.ceil(i)))]) / DENSITY - AXIS) / UNIT]
        for upper, lower in zip(ring[-2::-1], ring[:0:-1]):
            seen = np.array([upper[2] - lower[2], lower[1] - upper[1]])
            size = np.linalg.norm(upper - lower)
            uv.append(uv[-1] + seen / np.linalg.norm(seen) * size)
            up.append(up[-1] + size / UNIT)
        flat.append(np.array(uv[::-1]) * DENSITY)
        way.append(up[::-1])
    corner = np.array(LAYOUT["crest"]) + 1 - np.concatenate(flat).min(axis=0)

    def cover(lines, points):
        for a, b in zip(lines, lines[1:]):
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                inside = (0, np.mean([shell[i][-1, 1] for i in (a, b)]) - 0.3, np.mean([shell[i][-1, 2] for i in (a, b)]) + 0.5)
                for side in (1, -1):
                    yield ([shell[i][j] * (side, 1, 1) for i, j in corners], [flat[i][j] + corner for i, j in corners],
                           dict(inside=inside, island="crest", mirrored=side < 0, attrs=[(*shell[i][j], j, CREST_RINGS[i], 0, way[i][j]) for i, j in corners]))
    before = len(body.faces)
    for points, uvs, more in cover(range(len(shell)), range(CREST_FOOT + 1)):
        body.add(points, uvs, **more)
    near = body.faces[before:]
    del body.faces[before:]
    for points, uvs, more in cover((0, 1, 3, 5, 7, 9, 11), (0, 2, CREST_FOOT)):
        body.add(points, uvs, **{**more, "mirrored": True})
    far = body.faces[before:]
    del body.faces[before:]
    body.faces += near
    return shell, far


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(frame)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    behind = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(behind, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, rise):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * behind + b * up + rise * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim, dome = circle(SOCKET, -0.05), circle(EYE_RIM, 0.025), circle(0.66, 0.050)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.18 of these.

TEXEL = 1 / (DENSITY * UNIT)
# From the belly to the back: silver, gold, golden green, green, and a metallic green-blue. The game shows
# about half of the brightness on a flank that faces east or west, so the colours are painted light.
TONES = {
    "female": ([0.00, 0.10, 0.24, 0.44, 0.58, 0.72, 0.85, 1.00],
               [(250, 250, 236), (252, 247, 196), (254, 238, 112), (248, 232, 82), (196, 216, 82), (98, 172, 104), (40, 124, 122), (22, 80, 108)]),
    "male": ([0.00, 0.09, 0.22, 0.38, 0.52, 0.67, 0.83, 1.00],
             [(248, 249, 230), (250, 243, 170), (252, 236, 90), (222, 230, 76), (126, 198, 88), (44, 160, 122), (22, 112, 150), (16, 68, 130)]),
}
COBALT = (26, 62, 186)


def spots(d, h, cell, chance, small, large, seed):
    """Round spots, one at most in each cell of a grid whose rows are shifted: 0..1. `chance` may differ from place to place."""
    row = np.floor(h / cell)
    best = np.zeros(np.shape(d))
    for dy in (-1, 0, 1):
        line = row + dy
        shift = cell_random(line, 7, seed)
        column = np.floor(d / cell + shift)
        for dx in (-1, 0, 1):
            c = column + dx
            cd = (c + 0.2 + 0.6 * cell_random(c, line, seed + 1) - shift) * cell
            ch = (line + 0.2 + 0.6 * cell_random(c, line, seed + 2)) * cell
            radius = small + (large - small) * cell_random(c, line, seed + 3)**2
            there = cell_random(c, line, seed + 4) < chance
            best = np.maximum(best, there * np.clip((radius - np.hypot(d - cd, h - ch)) / TEXEL + 0.5, 0, 1))
    return best


def paint_body(form, d, v, h, glitter):
    """The colours of flank, back and belly, without the head. The same on the skin and on the crest."""
    inner = np.maximum(d, 4.0)      # before it the colours run straight on over the round of the snout
    belly = (v - bot(inner)) / (back(form, inner) - bot(inner))        # 0 at the belly, 1 at the back
    # golder in front, and wavering from place to place like the sheen of the living fish
    tone = belly - 0.07 * step(20, 9, d) + 0.11 * (noise(d * 0.16, h * 0.30, 21) - 0.5) + 0.05 * (noise(d * 0.55, h * 0.8, 22) - 0.5)
    colour = ramp(np.clip(tone, 0, 1), *TONES[form])
    # patches where silver blue shimmers through the gold, and a thread of turquoise along the back
    shimmer = step(0.52, 0.80, noise(d * 0.20 + 9, h * 0.42, 23)) * step(0.10, 0.22, belly) * step(0.62, 0.46, belly) * step(16, 24, d)
    colour = mix(colour, (222, 240, 232), 0.42 * shimmer)
    glow = step(0.50, 0.78, noise(d * 0.28 + 3, h * 0.55, 24)) * step(0.56, 0.68, belly) * step(0.95, 0.85, belly)
    colour = mix(colour, (70, 200, 178) if form == "female" else (48, 196, 190), 0.34 * glow)
    line = np.interp(d, [18, 23, 28, 34, 45, 60, 79], [1.6, 2.2, 1.0, -0.4, -0.7, -0.4, 0.0])
    colour = mix(colour, (150, 150, 72), 0.34 * step(18.5, 20, d) * step(1.0, 0.4, np.abs(v - line) / TEXEL))

    # Spots: cobalt above, nearly black on the gold, and some that gleam pale blue in the hind half.
    front = np.interp(d, [0, 6, 22, 40, 60, 78], [0.35, 0.9, 1.0, 0.65, 0.40, 0.2])
    many = {"female": 0.36, "male": 0.74}[form] * front * step(0.10, 0.24, belly)
    dark = spots(d, h, 1.75 if form == "female" else 1.45, many, 0.17, 0.36 if form == "female" else 0.42, 51)
    colour = mix(colour, ramp(belly, [0.30, 0.55, 0.85], [(54, 66, 84), (32, 72, 160), (18, 52, 160)] if form == "female" else [(40, 66, 130), COBALT, (24, 60, 196)]), 0.84 * dark)
    pale = spots(d, h, 2.6, 0.42 * step(24, 36, d) * step(0.16, 0.28, belly) * step(0.72, 0.60, belly), 0.18, 0.36, 61)
    colour = mix(colour, (176, 230, 246), 0.80 * pale * (1 - dark))

    # tiny scales: no net to be seen, only a fine glitter
    colour *= (1 + 0.045 * (glitter - 0.5) + 0.05 * (noise(d * 0.7, h * 0.9, 1) - 0.5))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    return colour * np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.96, 0.99, 1.0, 1.02, 1.03, 0.97])[..., None]


def paint_skin(form, attrs, glitter):
    x, y, along, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    colour = paint_body(form, d, v, h, glitter)
    # shadow behind the gill cover, and the dark root of the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING + 0.5) * (k > 2.6) * (k < 8.3))[..., None]
    root = np.hypot((d - 19.6) / 1.5, (v + 3.2) / 1.6)
    colour = mix(colour, (66, 92, 84), 0.55 * step(1.2, 0.3, root) * (ring > GILL_RING + 1))
    # the stalk turns yellow on to the tail
    colour = mix(colour, (232, 208, 62), 0.75 * step(75, 82, d) * step(2.4, 0.6, v))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, colour, d, v, h, k, ring, t), colour)


def paint_head(form, colour, d, v, h, k, ring, t):
    """Golden cheeks and gill covers under the green forehead, with blue lines round the mouth and the eye."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    # Edge of the preopercle and the seam under the gill cover.
    crease, _ = paintkit.polyline_distance(d, v, [(11.6, 2.0), (12.4, 0.0), (12.7, -2.4), (12.2, -4.8), (10.8, -6.2), (8.4, -6.7)])
    inner = sides * step(12.7, 12.5, d)
    colour = colour * (1 - 0.10 * inner * step(1.3, 0.2, crease))[..., None]
    colour = mix(colour, (88, 132, 142), 0.62 * sides * step(1.2, 0.5, crease / TEXEL))
    colour = mix(colour, (252, 246, 190), 0.42 * sides * (d > 12.3) * step(3.4, 1.4, crease / TEXEL) * step(0.9, 1.5, crease / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(12.6, -5.2), (14.3, -6.2), (16.2, -6.7)])
    colour = mix(colour, (150, 148, 70), 0.16 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    colour = mix(colour, (252, 248, 214), 0.32 * (ring > GILL_RING - 0.13) * step(2.7, 3.6, k) * step(8.6, 7.6, k))
    colour = mix(colour, (120, 136, 82), 0.38 * (np.abs(ring - GILL_RING + 0.18) < 0.04) * (k > 2.9) * (k < 8.0))
    # a dark band from the snout over the eye on to the nape
    band, along = paintkit.polyline_distance(d, v, [(0.8, -0.4), (3.0, 0.3), (6.0, 1.0), (9.0, 1.9), (12.5, 3.6)])
    colour = mix(colour, (30, 82, 96) if form == "female" else (24, 66, 150), 0.55 * step(0.75, 0.30, band) * step(1.0, 0.5, along) * step(0.0, 0.1, along))
    # blue threads below the eye, brighter on the bull
    thread, along = paintkit.polyline_distance(d, v, [(5.6, -3.1), (7.2, -3.3), (9.0, -2.6), (10.4, -1.4)])
    colour = mix(colour, (64, 138, 206), (0.50 if form == "male" else 0.30) * step(1.1, 0.5, thread / TEXEL))
    # the skin round the eye
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    colour = mix(colour, (120, 136, 72), 0.45 * step(1.60, 1.25, lid))

    # Lips: a pale blue band along the upper jaw with the plate behind the corner, and the dark cleft itself.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    plate, _ = paintkit.polyline_distance(d, v, [(0.0, -1.7), (2.4, -2.25), (MOUTH_CORNER - 0.1, -3.45)])
    wide = np.interp(d, [0, 3, 5.3], [0.35, 0.45, 0.66])
    colour = mix(colour, (74, 104, 96), 0.60 * step(wide + 0.36, wide + 0.18, plate) * (v > cleft - 0.7))
    colour = mix(colour, (146, 188, 196), 0.80 * step(wide + 0.08, wide - 0.08, plate))
    colour = mix(colour, (44, 48, 56), 0.90 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * (v < cleft + 0.26))
    return mix(colour, (26, 40, 52), 0.60 * (np.abs(d - 3.7) < 0.16) * (np.abs(v + 0.35) < 0.16))   # nostril


def paint_crest(attrs, glitter):
    x, y, along, _, _, _, h = (attrs[..., i] for i in range(7))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    colour = paint_body("male", d, v, h, glitter)
    # The band over the eye starts on the skin and runs on below the edge of the crest.
    band, along = paintkit.polyline_distance(d, v, [(0.8, -0.4), (3.0, 0.3), (6.0, 1.0), (9.0, 1.9), (12.5, 3.6)])
    return mix(colour, (24, 66, 150), 0.55 * step(0.75, 0.30, band) * step(1.0, 0.5, along) * step(0.0, 0.1, along))


def paint_jaw(form, attrs, glitter):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    colour = paint_body(form, d, v, v, glitter)
    colour = mix(colour, (118, 172, 196), 0.62 * step(1.42, 1.18, k))                                  # blue lip
    colour = mix(colour, (150, 146, 78), 0.22 * (np.abs(k - 1.75) < 0.14) * step(1.2, 2.4, d))         # fold under it
    return mix(colour, (112, 146, 142), 0.55 * step(1.8, 0.5, d))


def paint_eye(attrs):
    """A black pupil in a golden iris, dusky above, with a thin dark rim and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(250, 230, 120), (238, 208, 82), (150, 150, 84)])
    colour = np.where((radius <= 0.53)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.86)[..., None], (70, 84, 74), colour)
    colour = np.where((radius > 1.0)[..., None], ramp(high, [-1.2, 0.0, 1.0], [(214, 206, 120), (178, 184, 104), (96, 140, 104)]), colour)
    return np.where((np.maximum(np.abs(a + 0.062), np.abs(b - 0.072)) < 0.027)[..., None], (240, 246, 250), colour)


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal(form, m, p, q):
    """Deep blue, greener at the base, with fine rays, and on the bull strewn with bright blue."""
    d = DORSAL[0] + m.position * (DORSAL[1] - DORSAL[0])
    reach, hidden = dorsal_share(form, d)
    share = np.clip((m.along - hidden) / (reach - hidden), 0, 1)
    tones = [(40, 138, 126), (34, 116, 150), (38, 96, 176), (74, 134, 208)] if form == "female" else [(24, 128, 152), (22, 98, 186), (30, 80, 214), (78, 142, 240)]
    colour = ramp(share, [0.0, 0.35, 0.80, 1.0], tones)
    colour *= (1 + 0.10 * (noise(p * 0.3, q * 0.4, 71) - 0.5))[..., None]
    colour = mix(colour, (104, 178, 186) if form == "female" else (92, 170, 232), 0.30 * step(0.85, 0.35, m.ray / TEXEL))
    colour = mix(colour, (120, 206, 222), (0.62 if form == "male" else 0.30) * spots(p, q, 1.7, 0.45, 0.18, 0.36, 72) * (share < 0.85))
    dip = 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)) * (d > 40)
    return colour, m.inside & (m.along <= reach * (1 - dip))


def paint_anal(form, m):
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(238, 224, 110), (226, 226, 140), (190, 220, 214), (140, 186, 228)])
    colour = mix(colour, (150, 162, 110), 0.34 * step(0.85, 0.35, m.ray / TEXEL))
    dip = 0.10 * np.sin(np.pi * np.clip(m.across, 0, 1)) * step(0.12, 0.3, m.position)
    return colour, m.inside & (m.along <= 1 - dip)


def paint_caudal(form, m):
    """Bright yellow, greenish at the root, the edges a shade darker, the rays running out into the tips."""
    colour = ramp(m.position, [0.0, 0.18, 0.45, 1.0], [(214, 198, 70), (238, 212, 66), (252, 222, 58), (250, 214, 62)])
    colour *= (1 + 0.15 * streaks(m, 11, 43) * step(0.03, 0.2, m.position))[..., None]
    colour = mix(colour, (122, 140, 60), 0.55 * step(0.12, 0.02, m.along) + 0.30 * step(0.92, 1.0, m.along))
    return colour, cut(m)


def paint_pectoral(form, m):
    """Iridescent: blue along the leading edge, turning to a greenish yellow behind."""
    colour = ramp(m.along, [0.0, 0.15, 0.45, 0.75, 1.0], [(40, 98, 176), (72, 160, 220), (128, 206, 226), (200, 222, 146), (222, 214, 110)])
    colour *= (1 + 0.16 * streaks(m, 9, 44))[..., None]
    return mix(colour, (86, 120, 92), 0.45 * step(0.16, 0.0, m.position)), cut(m)


def paint_pelvic(form, m):
    """Blue-black skin, yellow along the leading rays."""
    lane = m.along * 5.0
    ray = np.abs(lane - np.round(lane))
    colour = ramp(m.along, [0.0, 0.18, 0.34, 1.0], [(236, 214, 92), (204, 196, 96), (48, 84, 108), (34, 62, 92)])
    colour = mix(colour, (150, 162, 104), 0.38 * step(0.26, 0.12, ray) * step(1.0, 0.75, m.position))
    return colour, cut(m)


PAINTERS = {"anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    glitter = cell_random((xs + ys // 2 % 2) // 2, ys // 2, 3)
    painters = [("skin", lambda attrs: paint_skin(form, attrs, glitter)), ("jaw", lambda attrs: paint_jaw(form, attrs, glitter)), ("eye", paint_eye)]
    if form == "male":
        painters.append(("crest", lambda attrs: paint_crest(attrs, glitter)))
    for name, painter in painters:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 104, 112)), ("gills", (112, 74, 62)), ("lip", (150, 160, 122))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name in ("dorsal", *PAINTERS):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        m = paintkit.FinMap(p, q, parts[name].rays)
        fin_colour, fin_alpha = paint_dorsal(form, m, p, q) if name == "dorsal" else PAINTERS[name](form, m)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def turn(rest, target, side):
    """Rotation, in the angles of an animation, that takes a paired fin from its place at rest to another:
    both are pairs of directions, along the fin and across it, for the right side."""
    def basis(pair):
        along, across = pair
        frame = np.stack([along, across, np.cross(along, across)], axis=1)
        return frame if side > 0 else np.diag([-1, 1, 1]) @ frame @ np.diag([1, 1, -1])
    m = basis(target) @ basis(rest).T
    angles = np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])
    return np.degrees(angles) * (-1, -1, 1)


def wings(out, dihedral=0.0, twist=0.0):
    """The pectoral fins spread to the sides: `out` degrees from the body, the leading edge in front."""
    out, dihedral, twist = np.radians((out, dihedral, twist))
    along = np.array([np.sin(out) * np.cos(dihedral), np.sin(out) * np.sin(dihedral), np.cos(out)])
    return axes(along, [np.cos(out), np.tan(twist) + 0.45, -np.sin(out)])


PRESSED = axes([0.055, -0.03, 1.0], [0.10, 1, 0])


def fold(clip, dorsal, anal):
    """Lowers dorsal and anal fin to a share of their height. The slope of each base flattens with it, so the
    piece is turned back by the difference and its base stays on the body."""
    for bones, share, outline in (((("dorsal_fin_1", None), ("dorsal_fin_2", 0), ("dorsal_fin_3", 1)), dorsal, top), ((("anal_fin", 0), ("anal_fin_2", 1)), anal, bot)):
        for bone, joint in bones:
            clip.hold(bone, "scale", (1, share, 1))
            if joint is not None:
                start, end = JOINTS[joint], JOINTS[joint + 1]
                slope = (outline(end) - outline(start)) / (end - start)
                clip.hold(bone, "rotation", (np.degrees(np.arctan(slope) - np.arctan(share * slope)), 0, 0))


def animations():
    clips = {}

    # It is hardly ever still: it drifts along with slow beats, fins spread, steering with the pectorals.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 2.2, 50), ("tail", 4.6, 100), ("caudal_fin", 6.5, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(50 + 7 * animkit.sine(phase, 1, l), -14 + 8 * animkit.sine(phase, 1, l + 80), 6 * animkit.sine(phase, 1, l)), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), s * (4 + 2 * animkit.sine(phase, 1, l)), 0))
    idle.rotate("jaw", lambda phase: (2.5 + 1.8 * animkit.sine(phase, 2), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.08 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, a body length and one and a half beats a second. The front third is stiff.
    swim = animkit.Clip(0.6667, 20)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 8.5, 100), ("caudal_fin", 10.5, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(30 + 2 * animkit.sine(phase, 1, 60), -14), s))
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 5, 0))
    fold(swim, 0.68, 0.85)
    clips["swim"] = swim

    # Fleeing: five beats a second, wider, everything that brakes laid down.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 7.5, 50), ("tail", 13.0, 100), ("caudal_fin", 15.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 8, 0))
    fold(dart, 0.42, 0.6)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 4.4 * UNIT - AXIS + 0.45 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -14 * max(0.0, curl(phase)), 0))
    flop.hold("pelvic_left", "rotation", (16, -8, 0))
    fold(flop, 0.5, 0.8)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
    clips["gape"] = gape
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(sex, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
