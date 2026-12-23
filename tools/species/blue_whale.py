"""Blue whale (Balaenoptera musculus): model, texture and animations.

    python tools/species/blue_whale.py            writes the three asset files
    python tools/species/blue_whale.py --layout   writes a texture that shows the layout instead

An animal of 2400 cm at real size: 16 units to the block, so 384 units from the tip of the snout to the
notch between the flukes. Proportions are shares of that length, `d` behind the tip of the lower jaw and
`y` above the lowest point of the belly. The plan was measured on photographs from straight above, the
head and the front half on photographs from the side under water, the tail stock on whales lifting it.

The skin is modelled and painted with the mouth shut. The part of it that is the lower jaw hangs on the
bone `jaw`; palate, baleen and the floor of the mouth only show once that bone turns. The bone `throat`
holds a second skin that lies hidden just inside the first: when the whale feeds it is scaled up and
comes out below as the filled throat pouch, without opening a gap anywhere.
"""
import copy
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "blue_whale"
WIDTH, HEIGHT = 1024, 512
DENSITY = 3.75       # texels per unit
MOUTH_DENSITY = 2.6
LENGTH = 384.0


def z(d):
    return (d - 0.5) * LENGTH


# Height of back and belly, half width. The head rises almost straight to the splash guard at 0.166.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0770, 0.0590, 0.0050),
    (0.004, 0.0785, 0.0545, 0.0125),
    (0.013, 0.0808, 0.0490, 0.0205),
    (0.030, 0.0846, 0.0420, 0.0292),
    (0.058, 0.0905, 0.0335, 0.0378),
    (0.092, 0.0978, 0.0258, 0.0447),
    (0.125, 0.1050, 0.0203, 0.0492),
    (0.150, 0.1110, 0.0172, 0.0518),
    (0.166, 0.1190, 0.0155, 0.0532),
    (0.180, 0.1188, 0.0143, 0.0545),
    (0.195, 0.1165, 0.0130, 0.0558),
    (0.222, 0.1190, 0.0108, 0.0578),
    (0.262, 0.1235, 0.0078, 0.0600),
    (0.315, 0.1278, 0.0042, 0.0622),
    (0.375, 0.1306, 0.0014, 0.0632),
    (0.440, 0.1312, 0.0005, 0.0622),
    (0.500, 0.1300, 0.0020, 0.0587),
    (0.562, 0.1274, 0.0066, 0.0526),
    (0.625, 0.1236, 0.0150, 0.0445),
    (0.700, 0.1180, 0.0288, 0.0343),
    (0.765, 0.1130, 0.0422, 0.0256),
    (0.825, 0.1086, 0.0553, 0.0180),
    (0.880, 0.1048, 0.0668, 0.0120),
    (0.925, 0.1012, 0.0752, 0.0086),
    (0.950, 0.0984, 0.0802, 0.0082),
    (0.974, 0.0950, 0.0848, 0.0080),
    (0.994, 0.0914, 0.0886, 0.0030),
])
JOINTS = (0.500, 0.700, 0.925)  # body | rear | tail | flukes
STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
HINGE = int(np.argmin(np.abs(STATIONS - 0.195)))  # the ring of the corner of the mouth
# On a ring the points 0 to 4 are the upper jaw, from the ridge to its edge, 5 is the lip of the lower jaw, 9 the chin.
POINTS, EDGE, LIP = 10, 4, 5

# The mouth line runs back almost straight and turns down sharply in front of the eye.
MOUTH = ([0.000, 0.030, 0.060, 0.100, 0.135, 0.155, 0.168, 0.180, 0.189, 0.195],
         [0.0700, 0.0727, 0.0748, 0.0765, 0.0762, 0.0745, 0.0718, 0.0670, 0.0615, 0.0557])

# Cross-sections: share of the half width and, on the head, of the height from the ridge to the lip and from the lip to the chin.
UPPER_AT = [0.000, 0.030, 0.125, 0.150, 0.166, 0.180, 0.195]
UPPER = np.array([
    [(0, 0), (0.22, 0.10), (0.55, 0.22), (0.82, 0.52), (0.92, 1.0)],
    [(0, 0), (0.11, 0.17), (0.45, 0.27), (0.79, 0.57), (0.925, 1.0)],
    [(0, 0), (0.09, 0.11), (0.44, 0.22), (0.80, 0.54), (0.935, 1.0)],
    [(0, 0), (0.12, 0.07), (0.45, 0.20), (0.81, 0.53), (0.940, 1.0)],
    [(0, 0), (0.21, 0.05), (0.47, 0.26), (0.82, 0.54), (0.950, 1.0)],
    [(0, 0.07), (0.20, 0.02), (0.50, 0.25), (0.84, 0.53), (0.960, 0.95)],
    [(0, 0), (0.29, 0.04), (0.60, 0.20), (0.87, 0.46), (0.985, 0.74)]])
LOWER = np.array([(1.0, 0.0), (1.02, 0.33), (0.86, 0.69), (0.48, 0.93), (0.0, 1.0)])
TRUNK_AT = [0.440, 0.700, 0.880, 0.974]
TRUNK = np.array([  # shares of the half width and of the whole height below the back
    [(0, 0), (0.355, 0.028), (0.665, 0.115), (0.885, 0.255), (0.990, 0.425), (0.985, 0.600), (0.865, 0.760), (0.640, 0.890), (0.345, 0.972), (0, 1)],
    [(0, 0), (0.310, 0.035), (0.600, 0.130), (0.850, 0.275), (0.985, 0.440), (0.990, 0.600), (0.855, 0.755), (0.620, 0.880), (0.330, 0.965), (0, 1)],
    [(0, 0), (0.270, 0.050), (0.540, 0.150), (0.820, 0.300), (0.990, 0.450), (0.990, 0.580), (0.810, 0.725), (0.530, 0.860), (0.265, 0.955), (0, 1)],
    [(0, 0), (0.400, 0.060), (0.700, 0.160), (0.900, 0.300), (1.000, 0.450), (1.000, 0.560), (0.900, 0.710), (0.700, 0.850), (0.400, 0.945), (0, 1)]])


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    """Height of the mouth line; behind the mouth the height at which it would go on."""
    return np.where(np.asarray(d) <= 0.195, np.interp(d, *MOUTH), top(d) - 0.587 * (top(d) - bot(d)))


def between(at, table, d):
    return np.array([[np.interp(d, at, table[:, k, c]) for c in (0, 1)] for k in range(table.shape[1])])


def half_ring(d, bent=0.0):
    """Half ring across the body, in units. `bent` sets the upper jaw back, because the lower one is a little longer."""
    points = []
    for k in range(POINTS):
        at = d + bent * (1.0 if k < EDGE else 0.5 if k == EDGE else 0.0)
        t, b, w, m = float(top(at)), float(bot(at)), float(OUTLINE("w", at)), float(lip(at))
        if k <= EDGE:
            fx, fy = between(UPPER_AT, UPPER, at)[k]
            head = np.array([fx * w, t - fy * (t - m)])
        else:
            fx, fy = LOWER[k - LIP]
            head = np.array([fx * w, m - fy * (m - b)])
        fx, fy = between(TRUNK_AT, TRUNK, at)[k]
        trunk = np.array([fx * w, t - fy * (t - b)])
        share = step(0.185, 0.290, at) if k <= LIP else step(0.150, 0.300, at)
        points.append((*(head * (1 - share) + trunk * share) * LENGTH, z(at)))
    return np.array(points)


RINGS = [half_ring(d, {0: 0.006, 1: 0.005, 2: 0.003}.get(i, 0.0)) for i, d in enumerate(STATIONS)]
GIRTHS = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])  # of the half ring
# On the blunt snout the skin runs outwards as much as backwards, so the texture advances with the way along the flank.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

LAYOUT = {"skin": (3, 4), "skin_back": (3, 446), "fluke": (838, 3), "fluke_under": (838, 137), "palate": (812, 272), "floor": (812, 336),
          "baleen": (812, 416), "dorsal": (824, 474), "eye": (930, 472), "pectoral": (3, 453), "pectoral_under": (222, 453)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Blade:
    """A flipper or half a tail fin: a flat lens, thick along a crest and sharp at both edges. A station is
    (way out from the body, leading edge, rear edge, half thickness) in shares of the length; `rows` tells how far
    from the leading to the rear edge each line of points lies, and how much of the thickness it has."""

    def __init__(self, stations, rows, far):
        self.stations, self.rows, self.far = stations, rows, far
        ps, lead, trail = (np.array(stations)[:, i] for i in range(3))
        self.low = np.array([ps.min(), min(lead.min(), trail.min())])
        self.high = np.array([ps.max(), max(lead.max(), trail.max())])
        self.outline = [(p, a) for p, a, _, _ in stations] + [(p, b) for p, a, b, _ in stations[::-1] if b > a]

    def point(self, i, row):
        p, lead, trail, h = self.stations[i]
        share, thick = self.rows[row]
        return p, lead + share * (trail - lead), h * thick

    def add_to(self, mesh, frame, corner, island, side, mirror=False, borrowed=False, far=False):
        origin, p_axis, q_axis, normal = frame
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        along = self.far if far else range(len(self.stations))
        rows = (0, len(self.rows) - 1) if far else range(len(self.rows))
        for i, j in zip(along, along[1:]):
            for a, b in zip(rows, rows[1:]):
                points, uvs, attrs = [], [], []
                for at, row in ((i, a), (j, a), (j, b), (i, b)):
                    p, q, h = self.point(at, row)
                    points.append((origin + LENGTH * (p * p_axis + q * q_axis + (0 if far else side * h) * normal)) * flip)
                    uvs.append((corner[0] + (p - self.low[0]) * LENGTH * DENSITY, corner[1] + (q - self.low[1]) * LENGTH * DENSITY))
                    attrs.append((p, q))
                mesh.add(points, uvs, outward=normal * side * flip, island=island, attrs=attrs, mirrored=mirror or borrowed)


# Out from the middle, leading edge and rear edge as `d`. The rear edge is nearly straight, with a small notch.
FLUKE = Blade([(0.0000, 0.9360, 1.0000, 0.0068), (0.0120, 0.9425, 1.0068, 0.0064), (0.0300, 0.9535, 1.0098, 0.0051), (0.0540, 0.9655, 1.0115, 0.0037),
               (0.0780, 0.9785, 1.0128, 0.0027), (0.0985, 0.9915, 1.0145, 0.0017), (0.1110, 1.0025, 1.0162, 0.0009), (0.1172, 1.0135, 1.0172, 0.0)],
              [(0.0, 0.0), (0.27, 1.0), (0.62, 0.68), (1.0, 0.0)], far=(0, 2, 4, 7))
FLUKE_FRAME = (np.array([0, 0.0900 * LENGTH, z(0)]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]))

# Out from the root, leading and rear edge measured backwards.
FLIPPER = Blade([(-0.018, -0.0125, 0.0120, 0.0056), (0.004, -0.0135, 0.0130, 0.0054), (0.030, -0.0140, 0.0185, 0.0047), (0.056, -0.0110, 0.0205, 0.0037),
                 (0.082, -0.0045, 0.0208, 0.0027), (0.106, 0.0055, 0.0212, 0.0017), (0.122, 0.0148, 0.0222, 0.0008), (0.132, 0.0232, 0.0232, 0.0)],
                [(0.0, 0.0), (0.36, 1.0), (1.0, 0.0)], far=(0, 3, 5, 7))


def flipper_frame():
    """The right flipper leaves the flank low, hanging down and swept back."""
    droop, sweep = np.radians(36), np.radians(33)
    out = np.array([np.cos(droop) * np.cos(sweep), -np.sin(droop) * np.cos(sweep), np.sin(sweep)])
    back = np.array([0, 0.0, 1.0])
    back = unit(back - out * np.dot(back, out))
    normal = np.cross(back, out)
    return np.array([0.0570, 0.0360, 0]) * LENGTH + (0, 0, z(0.318)), out, back, normal * np.sign(normal[1])


FLIPPER_FRAME = flipper_frame()

# The tiny hooked dorsal fin: d, height above the back, half thickness.
DORSAL = {"F": (0.7200, -0.0020, 0.0), "M": (0.7480, -0.0020, 0.0034), "R": (0.7690, -0.0020, 0.0008), "C": (0.7520, 0.0062, 0.0011),
          "E1": (0.7370, 0.0040, 0.0), "E2": (0.7490, 0.0104, 0.0), "E3": (0.7570, 0.0140, 0.0), "E4": (0.7640, 0.0140, 0.0), "E5": (0.7605, 0.0092, 0.0),
          "E6": (0.7615, 0.0040, 0.0)}
DORSAL_FACES = ["F E1 M", "M E1 E2 C", "C E2 E3 E4", "C E4 E5", "M C E5 E6", "M E6 R"]
DORSAL_FAR = ["F E2 E3 E4", "F E4 E5 R"]
DORSAL_OUTLINE = [DORSAL[name][:2] for name in "F E1 E2 E3 E4 E5 E6 R".split()]

EYE = dict(d=0.2030, y=0.0668, long=0.0036, high=0.0026)  # half axes


def flank(d, y):
    """The point of the right flank at this place, and the direction it looks in."""
    def x(at, height):
        i = int(np.searchsorted(STATIONS, at) - 1)
        share = (at - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
        ring = RINGS[i] * (1 - share) + RINGS[i + 1] * share
        return float(np.interp(-height * LENGTH, -ring[:, 1], ring[:, 0]))
    e = 0.004
    normal = unit([1.0, -(x(d, y + e) - x(d, y - e)) / (2 * e * LENGTH), -(x(d + e, y) - x(d - e, y)) / (2 * e * LENGTH)])
    return np.array([x(d, y), y * LENGTH, z(d)]), normal


def add_mouth(model):
    """Palate and baleen in the head, the floor of the mouth on the lower jaw, and a dark wall behind both."""
    body, jaw = model.mesh("body"), model.mesh("jaw")
    rings = RINGS[:HINGE + 1]
    along = WAY[:HINGE + 1] * MOUTH_DENSITY
    edge = [ring[EDGE] for ring in rings]
    edge[-1] = rings[-1][LIP]  # at the corner of the mouth both lips meet
    # the roof is a shallow vault, the floor a trough
    roof = [np.array([0, p[1] + 0.30 * (ring[0, 1] - p[1]), ring[0, 2]]) for p, ring in zip(edge, rings)]
    side_floor = [np.array([p[0] * 0.80, p[1] - 0.42 * (p[1] - ring[-1, 1]), p[2]]) for p, ring in zip(edge, rings)]
    mid_floor = [np.array([0, p[1] - 0.66 * (p[1] - ring[-1, 1]), p[2]]) for p, ring in zip(edge, rings)]

    def strips(mesh, lines, island, outward):
        px, py = LAYOUT[island]
        rows = [np.concatenate([[0], np.cumsum([np.linalg.norm((b - a)[:2]) for a, b in zip(points, points[1:])])]) * MOUTH_DENSITY for points in zip(*lines)]
        for i in range(HINGE):
            for a in range(len(lines) - 1):
                corners = [(i, a), (i + 1, a), (i + 1, a + 1), (i, a + 1)]
                places = [(along[n], rows[n][m]) for n, m in corners]
                for side in (1, -1):
                    mesh.add([lines[m][n] * (side, 1, 1) for n, m in corners], [(px + u, py + v) for u, v in places], outward=outward,
                             island=island, attrs=places, mirrored=side < 0)
    strips(body, [edge, roof], "palate", (0, -1, 0))
    strips(jaw, [edge, side_floor, mid_floor], "floor", (0, 1, 0))

    # Baleen: a curtain on each side, longest towards the back, a little inside the edge of the jaw.
    px, py = LAYOUT["baleen"]
    long = np.interp(STATIONS[:HINGE + 1], [0.004, 0.030, 0.092, 0.150, 0.180, 0.195], [0.007, 0.014, 0.027, 0.033, 0.026, 0.012]) * LENGTH
    for i in range(1, HINGE):
        for side in (1, -1):
            points, places = [], []
            for n, low in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1)):
                p = edge[n]
                points.append(np.array([p[0] * (0.90 - 0.13 * low), p[1] + 0.5 - low * long[n], p[2]]) * (side, 1, 1))
                places.append((along[n], low * long[n] * MOUTH_DENSITY, low))
            body.add(points, [(px + u, py + v) for u, v, _ in places], outward=(side, 0, 0), island="baleen", attrs=places, mirrored=side < 0)

    # The wall: the lower part of the ring at the corner of the mouth, dark as the gullet.
    ring, dark = rings[HINGE], np.array(LAYOUT["floor"]) + (along[-1] - 6, 12)
    for side in (1, -1):
        for names in ((5, 6, 7), (5, 7, 8, 9)):
            body.add([ring[k] * (side, 1, 1) + (0, 0, 0.3) for k in names], [dark + (n % 2 * 3, n // 2 * 3) for n in range(len(names))], outward=(0, 0, -1), island="floor", mirrored=True)
        body.add([ring[5] * (side, 1, 1) + (0, 0, 0.3), np.array([0, ring[9, 1], ring[9, 2] + 0.3]), np.array([0, ring[5, 1], ring[5, 2] + 0.3])],
                 [dark, dark + (3, 0), dark + (0, 3)], outward=(0, 0, -1), island="floor", mirrored=True)
        body.add([ring[5] * (side, 1, 1) + (0, 0, 0.3), np.array([0, ring[5, 1], ring[5, 2] + 0.3]), roof[-1] + (0, 0, 0.3)],
                 [dark, dark + (3, 0), dark + (0, 3)], outward=(0, 0, -1), island="floor", mirrored=True)


POUCH = [(0.197, 0.965), (0.235, 0.970), (0.290, 0.975), (0.350, 0.975), (0.410, 0.960), (0.465, 0.900), (0.515, 0.700)]  # d, share of the skin's depth
POUCH_TOP = 0.058


def add_pouch(model, loft, corner):
    """The hidden second skin of the throat. It shows the texels of the skin outside it."""
    mesh, rings, flats = model.mesh("throat"), [], []
    for d, share in POUCH:
        i = min(int(np.searchsorted(STATIONS, d, side="right")) - 1, FRONT - 1)
        s = min((d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i]), 1.0)
        ring = half_ring(d)[LIP:]
        ring[:, 0] *= share
        ring[:, 1] = POUCH_TOP * LENGTH + share * (ring[:, 1] - POUCH_TOP * LENGTH)
        rings.append(ring)
        flats.append((loft.flat[i] * (1 - s) + loft.flat[i + 1] * s)[LIP:] + corner)
    for i in range(len(rings) - 1):
        for k in range(len(rings[0]) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in (1, -1):
                mesh.add([rings[a][b] * (side, 1, 1) for a, b in corners], [flats[a][b] for a, b in corners],
                         inside=(0, POUCH_TOP * LENGTH, np.mean([rings[a][b][2] for a, b in corners])), island="skin", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.30))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, *RINGS[HINGE][LIP, 1:]))
    model.bone("throat", "body", (0, POUCH_TOP * LENGTH, z(0.30)))
    model.bone("dorsal_fin_2", "rear" if DORSAL["F"][0] < JOINTS[1] else "tail", (0, float(top(0.745)) * LENGTH, z(0.745)))
    model.bone("pectoral_left", "body", FLIPPER_FRAME[0] * (-1, 1, 1))
    model.bone("pectoral_right", "body", FLIPPER_FRAME[0])

    # The skin is two pieces on the texture, so the ring between them is there twice. In both the middle of the belly
    # is a straight line, which keeps the grooves of the throat crisp. The front piece stands on its head: so its
    # narrow end lies over the broad end of the other.
    split = FRONT + 1
    source = [*range(split), *range(FRONT, len(RINGS))]
    loft = Loft([RINGS[i] for i in source], DENSITY)
    for n, i in enumerate(source):
        ring = RINGS[i]
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))])
        u = WAY[i] + ring[:, 2] - z(STATIONS[i])
        up = arc[-1] - arc
        loft.flat[n] = np.stack([u, up], axis=1) * DENSITY if n < split else np.array(LAYOUT["skin_back"]) - LAYOUT["skin"] + np.stack([u - WAY[FRONT], -up], axis=1) * DENSITY
    corner = np.array(LAYOUT["skin"], float)
    joints = (0, split, REAR + 1, TAIL + 1)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        attrs = [(*a[:4], (1 - a[5]) * GIRTHS[source[int(a[4])]], a[5]) for a in attrs]  # the fifth: way from the middle of the belly
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        # the top of the lower lip belongs to the jaw, but the cheek in front of the corner to the head
        lower = i < HINGE and (k >= LIP or (k == EDGE and i < HINGE - 1))
        mesh = jaw if lower else meshes[sum(i >= first for first in joints[1:])]
        if k == EDGE and i < HINGE - 1:
            mesh.add(points, [uv + corner for uv in flat], outward=(0, 1, 0), island="skin", attrs=attrs, mirrored=side < 0)
        else:
            skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model)
    add_pouch(model, loft, corner)

    # Front of both jaws, and the bit of lip on which the shorter upper jaw comes to lie.
    tip, plain, dark = RINGS[0], loft.flat[3][2] + corner, loft.flat[4][EDGE] + corner + (0, 0.8)
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        edge, chin = np.array([0, *tip[EDGE, 1:]]), np.array([0, *tip[LIP, 1:]])
        for mesh, points, spot, outward in ((body, [tip[0], tip[1], tip[2]], plain, (0, 0, -1)), (body, [tip[0], tip[2], tip[3], tip[EDGE]], plain, (0, 0, -1)), (body, [tip[0], tip[EDGE], edge], plain, (0, 0, -1)),
                                            (jaw, [chin, tip[5], tip[6], tip[7]], plain, (0, 0, -1)), (jaw, [chin, tip[7], tip[8], tip[9]], plain, (0, 0, -1)), (jaw, [chin, tip[5], tip[EDGE], edge], dark, (0, 1, 0))):
            mesh.add([q * flip for q in points], [spot + (n % 2 * 2, n // 2 * 2 if spot is plain else 0) for n in range(len(points))], outward=outward, island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.34 * np.ptp(ring[:, 1])
        sleeve = Loft([(ring - centre) * (0.93, 0.965, 1) + centre - (0, 0, reach), ring], DENSITY)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: low domes.
    spot, normal = flank(EYE["d"], EYE["y"])
    along = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * 1.5
    eye_centre = np.array(LAYOUT["eye"]) + reach * 6 + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + 6 * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.15) for a in angles], [eye_point(0.60, a, 0.55) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # From afar the upper lip lies flush on the lower one: the ledge between them would show as a pale line. And both
    # jaws end in one plane, which a flat face closes.
    flush = copy.copy(loft)
    flush.rings = [ring.copy() for ring in loft.rings]
    for ring in flush.rings[:HINGE]:
        ring[EDGE] = ring[LIP] + (0, 0.5, 0)
    flush.rings[0][:, 2] = flush.rings[0][LIP, 2]
    flush.flat = [flat.copy() for flat in loft.flat]
    for flat in flush.flat[:HINGE]:
        flat[LIP] = flat[EDGE]
    model.add_far(flush, corner, {"body": (0, split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=[eye_point(1.0, a, 0.3)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "throat"), tolerance=0.0042)
    tip = flush.rings[0]
    for side in (1, -1):  # the face in front
        for names in ((0, 2, EDGE - 1, LIP), (0, LIP, 7, 9)):
            model.far["body"].add([tip[k] * (side, 1, 1) for k in names], [plain + (n % 2 * 2, n // 2 * 2) for n in range(4)], outward=(0, 0, -1), island="skin", mirrored=True)

    # Dorsal fin
    px, py = LAYOUT["dorsal"]

    def dorsal(name, side):
        d, height, h = DORSAL[name]
        return np.array([side * h * LENGTH, (float(top(d)) + height) * LENGTH, z(d)])
    for side in (1, -1):
        for target, faces, far in ((model.mesh("dorsal_fin_2"), DORSAL_FACES, False), (model.far.setdefault("dorsal_fin_2", Mesh()), DORSAL_FAR, True)):
            if far and side < 0:
                continue
            for names in map(str.split, faces):
                target.add([dorsal(n, 0 if far else side) for n in names],
                           [(px + (DORSAL[n][0] - 0.720) * LENGTH * DENSITY, py + (0.0142 - DORSAL[n][1]) * LENGTH * DENSITY) for n in names],
                           outward=(side, 0, 0), island="dorsal", attrs=[DORSAL[n][:2] for n in names], mirrored=far or side < 0)

    for side in (1, -1):
        for island, blade, frame, bone in (("fluke", FLUKE, FLUKE_FRAME, "caudal_fin"), ("pectoral", FLIPPER, FLIPPER_FRAME, f"pectoral_{'left' if side < 0 else 'right'}")):
            blade.add_to(model.mesh(bone), frame, LAYOUT[island], island, 1, mirror=side < 0)
            blade.add_to(model.mesh(bone), frame, LAYOUT[f"{island}_under"], f"{island}_under", -1, mirror=side < 0)
            blade.add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[island], island, 1, mirror=side < 0, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

HEAD, PALE, DEEP = (106, 120, 134), (180, 191, 198), (80, 93, 107)
GROOVE = 4 / DENSITY  # from one groove of the throat to the next, in units: four texels, some 60 grooves in all


def clouds(a, b, seed):
    """Irregular patches with ragged but soft edges, some decimetres to a metre across: noise 0..1."""
    wa, wb = 2.6 * (noise(a / 3.4, b / 3.4, seed + 1) - 0.5), 2.6 * (noise(a / 3.4, b / 3.4, seed + 2) - 0.5)
    a, b = a + wa + 0.35 * b, b + wb  # the lattice of the noise lies askew, so that no patch follows the edges of the faces
    return (0.24 * noise(a / 11, b / 7.0, seed + 3) + 0.38 * noise(a / 5.4, b / 3.6, seed + 4) + 0.25 * noise(a / 2.7, b / 2.0, seed + 5) + 0.13 * noise(a / 1.3, b / 1.1, seed + 6))


def mottle(colour, a, b, seed, strength):
    """The pattern by which researchers know each blue whale."""
    n = clouds(a, b, seed)
    crowd = 0.10 * (noise(a / 38, b / 30, seed + 8) - 0.5)  # here more pale patches, there more dark ones
    colour = mix(colour, PALE, 0.45 * strength * step(0.505, 0.600, n + crowd))
    return mix(colour, DEEP, 0.32 * strength * step(0.435, 0.345, n + crowd))


def scars(colour, a, b, seed, count, span, strength):
    """Healed oval bites, pale with a slightly darker middle."""
    r = lambda index, n: float(paintkit.cell_random(index, n, seed))
    for i in range(count):
        x, y = span[0] + r(i, 0) * (span[1] - span[0]), span[2] + r(i, 1) * (span[3] - span[2])
        size = 0.45 + 0.50 * r(i, 2)
        away = np.hypot((a - x) / (size * 1.5), (b - y) / size)
        colour = mix(colour, (196, 203, 205), strength * step(1.1, 0.7, away) * (0.6 + 0.4 * step(0.2, 0.6, away)))
    return colour


def paint_skin(attrs):
    x, y, zed, k, up, t = (attrs[..., i] for i in range(6))
    d, x, y = zed / LENGTH + 0.5, x / LENGTH, y / LENGTH
    girth = np.interp(d, STATIONS, GIRTHS)
    down = girth - up  # way from the middle of the back, as `up` from that of the belly, in units
    along = np.interp(d, STATIONS, WAY)

    colour = ramp(t, [0.0, 0.14, 0.32, 0.50, 0.66, 0.82, 1.0],
                  [(108, 122, 136), (116, 130, 144), (124, 139, 153), (131, 146, 159), (139, 153, 164), (154, 165, 172), (166, 174, 176)])
    trunk = step(0.205, 0.285, d + 0.030 * (noise(along / 9, down / 9, 5) - 0.5))
    # broad vague tones, metres across
    colour *= (1 + 0.11 * (noise(along / 34, down / 24, 7) - 0.5))[..., None]
    head = np.array(HEAD) * (1 + 0.10 * (noise(along / 16, down / 8, 9) - 0.5) + 0.05 * (noise(along / 3.5, down / 2.5, 10) - 0.5))[..., None]
    head = mix(head, (140, 150, 157), 0.55 * step(0.62, 0.95, t))
    colour = mix(head, colour, trunk)
    grooved = np.interp(d, [0.0, 0.03, 0.10, 0.20, 0.30, 0.40, 0.50, 0.575], [7.0, 12.0, 20.0, 29.0, 31.0, 27.0, 19.0, 9.0])  # up to here from the belly
    pleated = step(0.590, 0.535, d) * step(grooved + 1.5, grooved - 1.5, up)
    # Both flanks show the same texels: patches crossing the middle would make a figure like an ink blot, so they fade there.
    apart = 0.18 + 0.82 * step(1.0, 8.0, down) * step(0.0, 7.0, up)
    colour = mottle(colour, along, down, 11, trunk * apart * (1 - 0.62 * pleated) * np.interp(d, [0.85, 0.95], [1, 0.55]))
    colour *= (1 - 0.07 * trunk * step(5.0, 0.5, down))[..., None]
    # a yellowish film of diatoms on belly and lower flank
    film = step(0.55, 0.95, t) * step(0.25, 0.85, noise(along / 40, up / 18, 21)) * trunk
    colour = mix(colour, colour * (1.02, 1.00, 0.92), 0.70 * film)

    # Grooves of the throat, from the chin to the navel: a dark line, then a pleat that is lighter in its middle.
    index = np.floor(up / GROOVE + 0.5)
    within = np.abs(up / GROOVE - index)
    end = 0.555 - 0.0032 * index - 0.022 * paintkit.cell_random(index, 0, 31)
    end = np.where(index > 24, 0.47 - 0.012 * (index - 24), end)
    start = 0.004 + 0.012 * paintkit.cell_random(index, 1, 31)
    line = step(end, end - 0.012, d) * step(start, start + 0.004, d) * step(grooved + 0.6, grooved - 0.2, index * GROOVE) * (k > LIP)
    colour = mix(colour, (86, 97, 109), 0.46 * line * (within < 0.13))
    colour *= (1 + 0.045 * line * (within > 0.33))[..., None]

    # Shadow under the lip of the upper jaw, which leaves the mouth to be read from afar; the fold behind its corner.
    in_mouth = d < STATIONS[HINGE]
    colour = mix(colour, (58, 66, 76), 0.85 * in_mouth * np.maximum(step(0.30, 0.08, (4 - k) * np.interp(d, [0.150, 0.180], [1, 3])) * (k <= 4), (k > 4) * (k <= LIP + 0.05)) * (d < 0.1805))
    corner_line, _ = paintkit.polyline_distance(d, y, [(0.176, 0.0688), (0.184, 0.0648), (0.190, 0.0606), (0.1955, 0.0555), (0.1985, 0.0500), (0.2000, 0.0440)])
    colour = mix(colour, (58, 66, 76), 0.80 * step(0.0014, 0.0007, corner_line))
    colour = mix(colour, (150, 160, 167), 0.34 * in_mouth * step(0.22, 0.06, np.abs(k - 5.20)) * (d < 0.185))  # light on the lower lip
    colour *= (1 - 0.12 * in_mouth * step(3.2, 3.9, k) * (k < 4))[..., None]

    # The ridge along the head, the raised guard and the two blowholes behind it.
    ridge = (d < 0.160) * step(0.0052, 0.0022, x) * (k < 1.6)
    colour = mix(colour, (140, 151, 160), 0.26 * ridge)
    colour *= (1 - 0.075 * (d < 0.160) * (k < 2) * step(0.0030, 0.0006, np.abs(x - 0.0066)))[..., None]
    guard = np.hypot((d - 0.169) / 0.014, x / 0.0125) * np.where(k < 2.5, 1, 9)
    colour *= (1 - 0.08 * step(1.6, 1.05, guard) * step(0.75, 1.0, guard))[..., None]
    hole, _ = paintkit.polyline_distance(d, x, [(0.1765, 0.0018), (0.1840, 0.0032), (0.1915, 0.0064)])
    hole = np.where(k < 2, hole, 9)
    colour = mix(colour, (138, 150, 160), 0.30 * step(0.0042, 0.0020, hole))
    colour = mix(colour, (30, 34, 40), 0.95 * step(0.0017, 0.0010, hole))

    # Lids and folds round the eye.
    ex, ey = d - EYE["d"], y - EYE["y"]
    colour *= (1 - 0.20 * step(2.6, 1.3, np.hypot(ex / EYE["long"], ey / EYE["high"])))[..., None]
    brow, _ = paintkit.polyline_distance(ex, ey, [(-0.0088, 0.0030), (-0.0030, 0.0068), (0.0035, 0.0066), (0.0092, 0.0024)])
    bag, _ = paintkit.polyline_distance(ex, ey, [(-0.0070, -0.0040), (0.0, -0.0062), (0.0076, -0.0036)])
    colour = mix(colour, (138, 150, 160), 0.34 * step(0.0014, 0.0006, brow))
    colour *= (1 - 0.22 * step(0.0014, 0.0006, bag))[..., None]

    colour = scars(colour, along, down, 41, 46, (WAY[HINGE + 2], WAY[-4], 4, 62), 0.42)
    # Soft shadow behind and below the flippers, at the foot of the dorsal fin and along the top of the tail stock.
    root = np.hypot((d - 0.322) / 0.026, (y - 0.034) / 0.012)
    colour *= (1 - 0.20 * step(1.3, 0.6, root))[..., None]
    colour *= (1 - 0.14 * step(3.2, 0.8, down) * np.interp(d, [0.715, 0.735, 0.762, 0.782], [0, 1, 1, 0]))[..., None]
    colour *= (1 - 0.10 * step(0.90, 0.98, d))[..., None]
    grain = paintkit.cell_random(np.floor(along * DENSITY), np.floor(down * DENSITY), 61)
    return colour * (1 + 0.020 * (grain - 0.5))[..., None]


def paint_blade(name, attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    fluke, under = name.startswith("fluke"), name.endswith("_under")
    blade = FLUKE if fluke else FLIPPER
    edge, _ = paintkit.polyline_distance(p, q, blade.outline)
    lead, _ = paintkit.polyline_distance(p, q, [(s[0], s[1]) for s in blade.stations])
    trail, _ = paintkit.polyline_distance(p, q, [(s[0], s[2]) for s in blade.stations])
    base = {"fluke": (112, 126, 140), "fluke_under": (130, 143, 154), "pectoral": (106, 120, 134), "pectoral_under": (188, 194, 195)}[name]
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour *= (1 + 0.13 * (noise(a / 9, b / 7, 71) - 0.5) + 0.07 * (noise(a / 3, b / 2.4, 72) - 0.5))[..., None]
    if fluke:
        # faint streaks run out over the blade and back to its rear edge
        out, back = 0.80 * a + 0.60 * b, 0.80 * b - 0.60 * a
        colour *= (1 + 0.13 * (noise(out / 11, back / 1.9, 73) - 0.5) + 0.06 * (noise(out / 4, back / 0.9, 74) - 0.5))[..., None]
        colour = mottle(colour, a, b, 75, 0.34 if under else 0.16)
        colour *= (1 - 0.24 * step(0.0060, 0.0008, trail))[..., None]
        colour = mix(colour, (152, 162, 169), 0.30 * step(0.0050, 0.0012, lead))
    else:
        colour = mottle(colour, a, b, 77, 0.22)
        if under:
            colour *= (1 - 0.16 * step(0.0060, 0.0010, trail))[..., None]
        else:
            # pale front edge and tip
            colour = mix(colour, (190, 197, 199), 0.72 * step(0.0034, 0.0010, lead) * step(0.0, 0.03, p))
            colour = mix(colour, (184, 192, 195), 0.65 * step(0.108, 0.126, p + 0.006 * (noise(a / 2, b / 2, 79) - 0.5)))
    return colour


def paint_dorsal(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, DORSAL_OUTLINE[1:-1])
    colour = np.broadcast_to(np.array((126, 140, 153), float), (*p.shape, 3)) * (1 + 0.12 * (noise(p * 120, q * 150, 81) - 0.5))[..., None]
    return colour * (1 - 0.22 * step(0.0030, 0.0006, edge))[..., None]


def paint_eye(attrs):
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = np.broadcast_to(np.array((44, 42, 44), float), (*a.shape, 3)).copy()
    colour = mix(colour, (78, 72, 70), 0.6 * step(0.55, 0.70, rim))
    colour = mix(colour, (16, 17, 20), 1.0 * step(0.52, 0.42, np.hypot(a, b * 1.1)))
    colour = mix(colour, (214, 224, 228), 0.9 * (np.maximum(np.abs(a + 0.25), np.abs(b - 0.32)) < 0.14))
    colour = np.where((rim > 0.88)[..., None], (58, 66, 77), colour)
    return np.where((rim > 1.12)[..., None], (92, 105, 118), colour)


def paint_palate(attrs):
    """Greyish pink between the baleen, darker towards the gullet."""
    s, row = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0, 60, 150, 205], [(150, 120, 122), (142, 104, 108), (112, 76, 82), (52, 36, 42)])
    colour = mix(colour, (72, 78, 88), step(4, 1, row))
    return colour * (1 + 0.10 * (noise(s / 9, row / 5, 91) - 0.5))[..., None]


def paint_floor(attrs):
    """The lower lip is dark inside; the soft floor is pink with long folds and sinks into the dark."""
    s, row = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0, 60, 150, 190, 212], [(148, 112, 116), (150, 106, 112), (116, 76, 84), (52, 34, 40), (30, 22, 27)])
    colour = mix(colour, (78, 85, 95), step(12, 5, row) * step(200, 180, s))
    fold = np.abs((row / 7 + 0.4 * noise(s / 30, row / 20, 93)) % 1 - 0.5) < 0.12
    return colour * (1 - 0.10 * fold * (row > 12) + 0.08 * (noise(s / 12, row / 6, 95) - 0.5))[..., None]


def paint_baleen(attrs):
    """Black plates close behind one another; their frayed ends are cut out."""
    s, row, low = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    plate = np.floor(s / 3)
    colour = np.where((s % 3 < 1)[..., None], (30, 32, 38), (52, 55, 62)) * (1 + 0.25 * (paintkit.cell_random(plate, 0, 97) - 0.5))[..., None]
    colour = mix(colour, (84, 82, 80), 0.55 * step(0.55, 1.0, low))
    fringe = 0.98 - 0.16 * paintkit.cell_random(np.floor(s), 1, 99)
    return colour, low < fringe


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", paint_skin)
    show("eye", paint_eye)
    show("dorsal", paint_dorsal)
    show("palate", paint_palate)
    show("floor", paint_floor)
    for island in ("fluke", "fluke_under", "pectoral", "pectoral_under"):
        show(island, lambda attrs: paint_blade(island, attrs))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "baleen", WIDTH, HEIGHT)
    plates, solid = paint_baleen(attrs)
    colour[mask], alpha[mask] = plates[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The tail beats up and down; the wave grows from the trunk to the flukes, which lag behind.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 50
PLACES = [0, 0.25, 0.50, 0.70, 0.925, 1.0]


def undulate(clip, amplitude, wave, share=1.0, beat=None):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the swing up and down at PLACES, in shares of the length, `wave` the wavelength."""
    def swing(d, phase):
        angle = phase - d / wave
        return share * np.interp(d, PLACES, amplitude) * (beat(angle) if beat else np.sin(2 * np.pi * angle))

    def pitch(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (pitch(i, phase) - (pitch(i - 1, phase) if i else 0), 0, 0))
    # the body turns about 0.30
    clip.track("root", "position", lambda phase: (0, LENGTH * np.interp(0.30, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    cruise = [0.0060, 0.0030, 0.0130, 0.0310, 0.0600, 0.0760]

    # Gliding: the tail hardly moves, the flippers trim.
    idle = animkit.Clip(8.0, 48)
    undulate(idle, cruise, 2.0, 0.22)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 70), 0, s * 3.0 * sine(phase, 1, 20)))
    clips["idle"] = idle

    swim = animkit.Clip(5.0, 48)
    undulate(swim, cruise, 2.0)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 6, s * (2.0 + 2.5 * sine(phase, 1, 120))))
    clips["swim"] = swim

    dart = animkit.Clip(2.5, 40)
    undulate(dart, [0.0110, 0.0050, 0.0230, 0.0500, 0.0920, 0.1160], 2.0)
    for side, sign in both:
        dart.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 30, s * (4 + 2.0 * sine(phase, 1, 120))))
    clips["dart"] = dart

    # Stranded, upright on its belly: it strains, slowly lifts the tail and lets it sink, then lies still.
    flop = animkit.Clip(6.0, 60)

    def heave(phase, lag=0.0):
        """Rises slowly to 1 and falls faster; 0 in the last third."""
        at = np.clip((phase - lag) / 0.66, 0, 1)
        return np.sin(np.pi * at ** 0.80) ** 2
    for bone, degrees, lag in (("rear", 4.0, 0.03), ("tail", 7.0, 0.07), ("caudal_fin", 11.0, 0.11)):
        # the flukes hang while they are lifted and lie flat again at the end
        flop.rotate(bone, lambda phase, a=degrees, l=lag, b=bone: (a * heave(phase, l) - (9.0 * heave(phase, 0.0) if b == "caudal_fin" else 0), 0, 0))
    flop.rotate("body", lambda phase: (-1.2 * heave(phase, 0.10), 0, 0))
    flop.rotate("jaw", lambda phase: (1.0 + 4.0 * heave(phase, 0.20), 0, 0))
    for side, sign in both:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 14, s * (24 + 5 * heave(phase, 0.05))))
    flop.track("throat", "scale", lambda phase: (1.0, 1.0 + 0.02 * heave(phase, 0.15), 1.0))
    clips["flop"] = flop

    # Holds the mouth open and the throat filled; the game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    gape.hold("throat", "scale", (1.06, 1.42, 1.0))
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
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"
    own = [face for face in model.faces() if face.island == "skin" and not face.mirrored]  # nor by the two pieces of the skin
    front, back = (paintkit.coverage([f for f in own if (np.mean([a[2] for a in f.attrs]) < z(JOINTS[0])) == ahead], WIDTH, HEIGHT) for ahead in (True, False))
    assert not (front * back).any(), f"{int((front * back).sum())} texels are claimed by both pieces of the skin"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    whale = build()
    print(f"{len(whale.faces())} faces, {whale.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in whale.faces()}):
            corners = np.concatenate([face.uvs for face in whale.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(whale)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", whale.json(bounds=(28, 12, 1.5)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(whale) if args.layout else paint(whale)))
    if args.layout:
        check_layout(whale)
