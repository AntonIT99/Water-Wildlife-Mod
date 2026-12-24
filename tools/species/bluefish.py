"""Bluefish (Pomatomus saltatrix): model, texture and animations.

    python tools/species/bluefish.py            writes the three asset files
    python tools/species/bluefish.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the lower jaw to
the line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip of the
lower jaw, `v` above the axis, which runs through the middle of the tail stalk. They were taken from a photograph
of a living fish exactly from the side and compared with fish just caught: the body is 23 % deep and 13 % wide, the
gill cover ends at 26 %, the second dorsal fin begins at 49.5 %, the anal fin at 52.5 %, the stalk is 7 % deep.

It has hardly any marks. What makes it a bluefish is the deep head with a blunt keel on the crown, the projecting
lower jaw with one row of flat triangular teeth, the yellow eye, the first dorsal fin of eight feeble spines, the two
scaly long fins that nearly mirror each other, and the dark blotch at the root of the pectoral fin. Male and female
look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bluefish"
WIDTH, HEIGHT = 512, 256
LENGTH = 9.6
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 52            # texels per unit: a texel is 1.2 mm of fish
EYE_DENSITY = 76
TOOTH_DENSITY = 110
AXIS = 1.27             # height of the axis: the tips of the tail, the lowest part, end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, -0.80, -2.70, 1.55, -1.25),
    (0.7, 0.45, -3.25, 2.05, -1.50),
    (2.5, 2.05, -4.30, 2.85, -2.20),
    (5.0, 3.50, -5.50, 3.60, -3.20),
    (8.6, 5.20, -7.05, 4.35, -4.50),
    (13.0, 6.95, -8.75, 5.15, -3.50),
    (17.0, 8.20, -9.80, 5.65, -2.40),
    (21.0, 9.20, -10.45, 5.95, -1.60),
    (26.0, 10.15, -10.90, 6.30, -1.00),
    (31.0, 10.95, -11.05, 6.50, -0.70),
    (38.0, 11.65, -10.85, 6.50, -0.40),
    (43.0, 11.85, -10.40, 6.30, -0.25),
    (47.5, 11.75, -9.80, 6.00, -0.15),
    (56.5, 10.60, -8.10, 5.00, 0.00),
    (62.0, 9.25, -6.50, 4.15, 0.00),
    (67.0, 7.65, -5.05, 3.40, 0.00),
    (75.0, 4.65, -3.65, 2.35, 0.00),
    (80.0, 3.55, -3.40, 1.75, 0.00),
    (82.5, 3.40, -3.40, 1.45, 0.00),
    (88.0, 3.30, -3.30, 1.00, 0.00),
])
MOUTH_CORNER = 8.6
JOINTS = (47.5, 67.0, 82.5)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 18, 36, 52, 72, 90),
    (5.0, 0, 15, 29, 43, 77, 90),
    (12.0, 0, 16, 32, 47, 76, 90),
    (18.0, 0, 19, 38, 56, 74, 90),
])
LOWER = (90, 67, 44, 21, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0.08, 0.26, 0.42, 0.46, 0.42, 0.28, 0.10, 0])     # how far the gill cover stands out
GILL = (20.6, 20.8, 21.8, 23.9, 25.6, 26.0, 25.2, 22.6, 18.6, 15.8)      # its edge, point by point
# The rings of the head sweep, so that the eye lies above the corner of the mouth and yet on one flat.
UPPER_LIP = (2.0, 2.0, 2.1, 2.3, 2.8, 3.6, 3.6, 3.6, 3.6, 3.6)
CORNER = (4.6, 4.7, 5.2, 6.0, 6.6, 8.6, 8.6, 8.6, 8.6, 8.6)
CHEEK = (12.0, 12.1, 12.6, 13.2, 13.2, 13.4, 13.3, 13.0, 12.6, 12.2)
NAPE = (16.4, 16.5, 17.2, 18.6, 19.5, 19.8, 19.4, 18.0, 15.8, 14.2)
SNOUT = 0.7     # the lower jaw projects this far


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    return OUTLINE("lip", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, wide=1.0):
    """Half ring of (x, v, d). Each point may sit at its own `d`, which lets a ring sweep backwards."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        w, middle = half_width(d) * wide, lip(d)
        angle = np.radians(UPPER(f"a{i}", d) if i <= WIDEST else LOWER[i - WIDEST])
        end = top(d) if i <= WIDEST else bot(d)
        # The belly is a little fuller than an ellipse: the cross-section of the trunk is nearly round.
        x, rise = (np.sin(angle), np.cos(angle)) if i <= WIDEST else (np.sin(angle)**0.88, np.cos(angle)**0.94)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    # The blunt keel on the crown: the head is a little roof-shaped above the eyes.
    ring[1:3, 0] *= np.interp(ring[1:3, 2], [1, 5, 17, 30], [1.0, 0.80, 0.82, 1.0])
    return ring


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(ring[:, 2], [0.0, 3.0], [0.75, 0.0]) * ring[:, 0] / half_width(ring[:, 2])
    return ring


def snout(ds):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(ds)
    d = ring[WIDEST, 2]
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d - SNOUT), d) for share, rise in ((0.75, 0.12), (0.5, 0.20), (0.25, 0.25), (0, 0.25))]
    return rounded(ring)


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def rings():
    gill = section(GILL)
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP * (0.35 + 0.65 * gill[:, 0] / gill[:, 0].max()))
    shoulder[:, 2] -= 0.04 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] *= 1.12
    fork[:, 2] += (1.6, 1.9, 2.6, 3.6, 4.8, 5.4, 4.8, 3.6, 2.3, 1.6)
    after = section(np.array(GILL) * 0.12 + 32.0 * 0.88)
    return [place(ring) for ring in (
        snout(SNOUT), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(39.0), section(JOINTS[0]), section(56.5), section(JOINTS[1]), section(75.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 11, 13
EYE = dict(d=9.7, v=0.35, radius=2.0 * UNIT)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 149), "dorsal_2": (97, 149), "anal": (214, 149), "dorsal_1": (315, 149), "pectoral": (414, 149), "pelvic": (240, 197),
          "dorsal_low": (97, 203), "anal_low": (168, 203), "eye": (468, 2), "jaw": (456, 50), "upper_teeth": (295, 197), "lower_teeth": (295, 214), "mouth": (394, 197), "gills": (404, 197)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (31.0, 46.3)
DORSAL_2 = 48.3   # inside the flesh; the fin shows from 49.5
ANAL = 51.4       # it shows from 52.5
LONG_END = 75.2     # where both long fins end
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline there.
DORSAL_RAYS = Profile(("back", "high"), [
    (48.3, 2.4, 0.3), (49.6, 4.6, 2.0), (50.8, 6.4, 3.7), (52.0, 7.6, 5.0), (53.2, 7.3, 4.7), (55.0, 6.2, 3.55), (57.5, 5.0, 2.55), (61.0, 3.9, 1.80),
    (67.0, 2.8, 1.25), (72.0, 2.3, 1.00), (75.2, 2.7, 0.70)])
ANAL_RAYS = Profile(("back", "high"), [
    (51.4, 1.8, 0.2), (52.6, 3.4, 1.6), (53.8, 5.0, 3.3), (55.0, 6.2, 4.7), (56.2, 6.0, 4.4), (58.0, 5.1, 3.4), (60.5, 4.2, 2.5), (64.0, 3.3, 1.80),
    (67.0, 2.8, 1.50), (72.0, 2.3, 1.10), (75.2, 2.7, 0.75)])
# One row of flat triangular teeth in each jaw, a band along the edge of the lip out of which the alpha of the texture
# cuts the teeth: d and share of the width at the root, and the height of a tooth there.
TEETH = [(1.2, 0.0, 1.15), (1.7, 0.62, 1.15), (4.2, 0.88, 1.05), (7.6, 0.90, 0.70)]
PITCH = 0.090       # from one tooth to the next, in units
TOOTH_ROOM = 14     # texels a row of teeth is high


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


def long_fin(profile, outline, start, end, count, columns, down):
    """A stretch of the second dorsal or of the anal fin, by its rays."""
    rays = []
    for d in np.linspace(start, end, count):
        tip = d + profile("back", d)
        rays.append(((d * UNIT, (outline(d) - down * 1.3) * UNIT),    # rooted in the flesh, so that the simpler skin from afar covers it too
                      (tip * UNIT, (outline(tip) + down * profile("high", d)) * UNIT)))
    return Fin(rays, columns, pad=0.035, embed=0.05)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Eight feeble spines, half laid back; they fold into a groove.
    lengths, angles = np.array([2.3, 3.1, 3.4, 3.3, 3.0, 2.6, 2.1, 1.5]), np.radians(np.linspace(38, 60, 8))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(np.linspace(*DORSAL_1, 8), lengths, angles)]
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(82.4, -0.25), (84.0, 3.5), (88.0, 6.2), (92.5, 9.3), (96.6, 11.8), (99.8, 13.15)], [(91.0, -0.25), (91.7, 2.0), (93.7, 4.9), (96.4, 8.2), (98.6, 11.0), (100.0, 13.05)], 21, [0, 5, 11, 16, 20], pad=0.04)
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-0.8, 1.3), (3.0, 1.75), (7.5, 1.35), (12.6, -0.4)], [(-0.8, -1.3), (2.0, -2.5), (6.0, -2.8), (9.6, -2.0), (12.4, -0.8)], 13, [0, 4, 8, 12], pad=0.035)
    pelvic = blade([(-0.8, 0.9), (4.0, 1.1), (8.6, 0.1)], [(-0.8, -1.1), (2.6, -2.2), (5.8, -2.2), (8.5, -0.5)], 11, [0, 5, 10], pad=0.035)
    return {"dorsal_1": Fin(dorsal_1, [0, 2, 7], pad=0.035, embed=0.12), "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_2": long_fin(DORSAL_RAYS, top, DORSAL_2, JOINTS[1], 17, [0, 2, 5, 9, 16], 1),
            "dorsal_low": long_fin(DORSAL_RAYS, top, JOINTS[1], LONG_END, 9, [0, 8], 1),
            "anal": long_fin(ANAL_RAYS, bot, ANAL, JOINTS[1], 15, [0, 2, 5, 8, 14], -1),
            "anal_low": long_fin(ANAL_RAYS, bot, JOINTS[1], LONG_END, 9, [0, 8], -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.15, -1.7, 27.6)
PECTORAL = axes([0.24, 0.04, 0.96], [-0.05, 1, 0])
PELVIC_ORIGIN = at(1.5, -10.5, 29.8)
PELVIC = axes([0.16, -0.24, 0.95], [0.55, -0.80, -0.20])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 34))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.4))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1[0])), DORSAL_1[0]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2)), DORSAL_2))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL)), ANAL))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, POINTS - 1]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It is hardly narrower than the skin where the joint bends little, so that it takes the same light.
    for index, mesh, narrow, low in ((FIRST_REAR, rear, 0.945, 0.975), (FIRST_TAIL, tail, 0.90, 0.95), (FIRST_CAUDAL, caudal, 0.88, 0.94)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, low, 1) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.5):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.010, 0.016, 0.020, 0.021], [0, 1, 0])
    hind = jaw_ring(10.4, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.05), jaw_ring(3.6), jaw_ring(MOUTH_CORNER, 1.015) - cover, hind], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i == 0:                # the lip that juts out before the snout
            lipped = chin.flat[0][1] + chin_corner
            jaw.add(points, [lipped + shift for shift in ((1, 1), (3, 1), (3, 2), (1, 2))], outward=(0, 1, 0), island="jaw", mirrored=True)
        elif k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_teeth(body, jaw)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"),
                       ("dorsal_low", "tail"), ("anal_low", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_low", "anal_low"), without=("jaw",), tolerance=0.0095)
    return model, parts


def add_teeth(body, jaw):
    """The two rows of teeth, which show when the mouth opens. They stand just inside the lips."""
    for name, mesh, way, narrow in (("upper_teeth", body, -1, 1.0), ("lower_teeth", jaw, 1, 0.96)):
        roots = np.array([(half_width(d) * share * narrow, d + (0.4 if way < 0 and i < 2 else 0)) for i, (d, share, _) in enumerate(TEETH)])
        run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(roots, axis=0).T))]) * UNIT
        x0, y0 = LAYOUT[name]
        for i in range(len(TEETH) - 1):
            points, uvs, attrs = [], [], []
            for j, end in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1)):
                x, d = roots[j]
                points.append(at(x * (1 - 0.04 * end), lip(d) - way * 0.12 + way * TEETH[j][2] * end, d))
                uvs.append((x0 + 1 + run[j] * TOOTH_DENSITY, y0 + 1 + (TOOTH_ROOM - 2) * end))
                attrs.append((run[j], end))
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(side * 0.5, 1, -0.3), island=name, attrs=attrs, mirrored=side < 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(frame)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, rise):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + rise * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    rim, dome = circle(EYE_RIM, -0.01), circle(0.72, 0.05)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.19 of these.

TEXEL = 1 / (DENSITY * UNIT)
# The lateral line, nearly straight: it only sinks from the shoulder to the stalk.
LATERAL = ([24.5, 28, 35, 45, 55, 65, 75, 88], [4.4, 4.6, 4.6, 3.9, 2.7, 1.4, 0.5, 0.0])
WHITE = np.array((255.0, 255.0, 255.0))
GOLD = np.array((206.0, 198.0, 116.0))
# From the back (0) to the belly (1), by the share of the height of the body. The flank is painted lighter than it looks, because
# the game shows about half of it when it faces east or west.
SHADES = ([0.0, 0.07, 0.17, 0.29, 0.42, 0.55, 0.68, 0.82, 1.0],
          [(56, 86, 80), (70, 104, 94), (94, 130, 114), (134, 166, 144), (182, 206, 182), (216, 232, 210), (238, 246, 232), (250, 253, 246), (255, 255, 251)])


def depth(d, v):
    return np.clip((top(d) - v) / (top(d) - bot(d)), 0, 1)


def paint_skin(mask, attrs):
    """Greenish blue above, running out through green silver into the white of the belly, without any stripe."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    wander = 0.05 * (noise(d * 0.30, v * 0.40, 11) - 0.5) + 0.03 * (noise(d * 1.1, v * 1.1, 12) - 0.5)
    share = np.where(t > 0.93, 1.0, depth(d, v) + wander * step(6, 14, d))
    colour = ramp(share, *SHADES)
    # sheen: blue on the shoulder of the back, gold green and faint rose in the silver, in long soft clouds
    colour = mix(colour, (96, 148, 164), 0.42 * step(0.06, 0.16, share) * step(0.36, 0.24, share) * step(0.42, 0.78, noise(d * 0.13 + 7, v * 0.35, 15)))
    colour = mix(colour, (206, 214, 160), 0.38 * step(0.28, 0.40, share) * step(0.64, 0.50, share) * step(0.40, 0.76, noise(d * 0.12, v * 0.30, 9)))
    colour = mix(colour, (244, 234, 226), 0.30 * step(0.50, 0.62, share) * step(0.88, 0.74, share) * step(0.42, 0.78, noise(d * 0.11 + 5, v * 0.28, 10)))

    # Fine scales: rows along the body, each scale a texel or two, with a soft glitter.
    row = np.floor((ys + 0.10 * xs) / 2)
    glitter = paintkit.cell_random((xs + row) // 2, row, 3)
    strength = np.interp(share, [0.0, 0.3, 0.7, 0.9], [0.13, 0.10, 0.05, 0.02])
    colour *= (1 + strength * (glitter - 0.5) + 0.35 * strength * (row % 2 - 0.5))[..., None]

    # The lateral line: a thin seam, dark with a pale upper edge.
    line = v - np.interp(d, *LATERAL)
    there = step(25.6, 27.0, d) * step(87, 84, d)
    colour *= (1 - 0.17 * there * step(1.0, 0.4, np.abs(line) / TEXEL))[..., None]
    colour = mix(colour, (230, 238, 222), 0.22 * there * step(1.0, 0.4, np.abs(line / TEXEL - 1.4)))
    # the groove of the first dorsal fin
    colour *= (1 - 0.20 * step(0.55, 0.25, x / UNIT) * (k < 2) * step(30, 31, d) * step(48.5, 47, d))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.20 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 8.4))[..., None]
    # the dark blotch at the root of the pectoral fin, with a pale spot before it
    pit = np.hypot((d - 27.9) / 1.4, (v + 2.2) / 1.6)
    colour = mix(colour, (38, 52, 62), 0.92 * step(1.15, 0.80, pit) * (ring > GILL_RING + 1))
    # the root of the tail turns dusky
    colour = mix(colour, (112, 131, 114), 0.92 * np.maximum(step(FIRST_CAUDAL, FIRST_CAUDAL + 0.9, ring), 0.35 * step(78, 82.5, d)))
    colour *= (1 - 0.18 * step(80.5, 84, d) * (k <= WIDEST))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, glitter), colour)


def paint_head(d, v, k, ring, t, glitter):
    """A dark green crown, silver green cheeks with the seams of the bones, the big pale upper jaw."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    wander = 0.07 * (noise(d * 0.5, v * 0.6, 5) - 0.5) * step(3, 8, d)
    share = np.where(t > 0.95, 1.0, depth(d, v) + wander)
    crown = ramp(share, [0.0, 0.16, 0.30, 0.42, 0.56, 0.75, 1.0],
                 [(50, 82, 78), (62, 98, 90), (98, 130, 112), (158, 180, 156), (204, 216, 198), (236, 240, 232), (253, 254, 251)])
    head = mix(crown, ramp(share, *SHADES), step(15, 23, d))    # no seam between the crown and the back
    # gold and green glints on cheek and gill cover, blue on the opercle
    head = mix(head, (204, 206, 138), 0.42 * step(0.42, 0.76, noise(d * 0.24 + 2, v * 0.28, 4)) * step(7, 11, d) * sides * step(0.26, 0.36, share) * step(0.74, 0.58, share))
    head = mix(head, (186, 212, 214), 0.42 * step(0.45, 0.78, noise(d * 0.20 + 1, v * 0.26 + 9, 7)) * step(12, 15, d) * sides * step(0.3, 0.42, share) * step(0.85, 0.7, share))
    line = (104, 124, 112)

    # The bony ridges behind the eye, gold green on the dark temple.
    for points in ([(15.6, 5.0), (18.6, 4.6), (21.4, 3.6)], [(20.6, 5.6), (23.0, 4.4)]):
        ridge, _ = paintkit.polyline_distance(d, v, points)
        head = mix(head, GOLD, 0.26 * sides * step(2.4, 0.4, ridge / TEXEL))
    # The groove of the preopercle, bent forward below, with the pale edge of the plate before it.
    crease, _ = paintkit.polyline_distance(d, v, [(17.6, 4.2), (19.3, 2.0), (19.8, -1.2), (19.4, -4.2), (17.6, -6.6), (14.4, -7.6)])
    head *= (1 - 0.13 * sides * step(1.5, 0.2, crease))[..., None]
    head = mix(head, line, 0.50 * sides * step(4.4, 2.0, v) * step(1.4, 0.4, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(16.8, 4.2), (18.5, 1.9), (18.95, -1.2), (18.5, -4.0), (16.9, -6.1)])
    head = mix(head, (246, 250, 240), 0.36 * sides * step(4.2, 1.5, v) * step(2.0, 0.5, rise / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(20.4, -3.6), (22.4, -5.2), (23.6, -5.8)])
    head = mix(head, line, 0.38 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    rim = (ring > GILL_RING - 0.12) * (k > 2.6) * (k < 8.5)
    head = mix(head, (252, 253, 248), 0.65 * rim * step(4.4, 2.4, v))
    head = mix(head, line, 0.45 * (np.abs(ring - GILL_RING + 0.17) < 0.035) * (k > 2.2) * (k < 8.3))

    # the edge of the socket
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (84, 108, 96), 0.50 * step(1.45, 1.10, lid))

    # The upper jaw: a pale plate that widens backwards and reaches below the hind edge of the eye.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    end = 11.0 - 0.55 * (v + 4.6)**2     # a rounded end
    over = np.interp(d, [0.7, 3.0, 6.0, 9.0, 11.0], [-0.75, -1.35, -2.15, -2.95, -3.55])
    under = np.where(d < MOUTH_CORNER, cleft, np.interp(d, [MOUTH_CORNER, 11.0], [-4.95, -5.55]))
    plate = np.minimum(np.minimum(over - v, v - under), end - d)
    head = mix(head, (76, 96, 88), 0.50 * step(-0.55, -0.10, plate) * step(1.4, 2.4, d) * (d < 11.4) * (v > under - 0.4))
    head = mix(head, ramp(d, [0.7, 3.0, 6.0], [(172, 186, 166), (222, 228, 212), (242, 245, 236)]), 0.92 * step(-0.08, 0.10, plate))
    ridge, _ = paintkit.polyline_distance(d, v, [(3.0, -1.9), (6.0, -2.85), (10.2, -4.2)])
    head = mix(head, line, 0.40 * step(1.1, 0.4, ridge / TEXEL) * (plate > 0))
    # The cleft of the mouth, and in it the points of the teeth.
    rise = (v - cleft) / TEXEL
    inside = d < MOUTH_CORNER - 0.2
    head = mix(head, (74, 64, 62), 0.88 * inside * (rise < 2.0) * (k <= WIDEST + 0.01))
    place = d * UNIT / PITCH
    tooth = np.abs(place - np.floor(place) - 0.5) < 0.30
    head = mix(head, (246, 246, 232), 0.90 * inside * tooth * (rise < 2.0) * (rise > 0.8) * (d > 1.0) * (d < 7.4))
    for spot in ((5.9, 2.0), (6.7, 2.35)):    # the paired nostrils before the eye
        head = mix(head, (30, 46, 46), 0.75 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.27))
    return head * (1 + 0.05 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.2, 3.2, 5.0], [(222, 228, 214), (236, 240, 230), (246, 249, 242), (252, 253, 250), (253, 254, 251)])
    colour = mix(colour, (98, 120, 106), 0.80 * step(3.4, 0.8, d) * step(4.0, 2.2, k))
    colour = mix(colour, (142, 158, 146), 0.50 * (np.abs(k - 1.60) < 0.12) * step(1.6, 3.0, d) * step(8.8, 7.0, d))    # fold under the lower lip
    return mix(colour, (120, 104, 100), 0.45 * (k < 1.12))


def paint_teeth(attrs, shift):
    """Flat triangles that touch at the root, with sharp points; the lower ones stand in the gaps of the upper."""
    run, rise = attrs[..., 0], attrs[..., 1]
    place = run / PITCH + shift
    across = np.abs(place - np.floor(place) - 0.5)
    return ramp(rise, [0.0, 0.25, 1.0], [(224, 190, 176), (252, 248, 234), (255, 255, 250)]), (across < 0.52 * (1.02 - rise)) | (rise < 0.18)


def paint_eye(attrs):
    """A big black pupil in a clear yellow iris that turns olive above, and the edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(250, 230, 120), (232, 208, 84), (168, 156, 66)])
    colour = np.where((radius <= 0.60)[..., None], (252, 236, 150), colour)
    colour = np.where((radius <= 0.50)[..., None], (8, 10, 14), colour)
    colour = np.where((radius > 0.93)[..., None], ramp(high, [-1.0, 1.0], [(130, 140, 112), (52, 70, 62)]), colour)
    return np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.048)) < 0.022)[..., None], (246, 249, 246), colour)


def lanes(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def rayed(m, colour, pale, strength):
    return mix(colour, pale, strength * step(1.0, 0.3, m.ray / (TEXEL * UNIT)))


def ragged(m, depth):
    """The edge is cut back between the tips of the rays; the rays themselves are always whole."""
    return m.inside & (m.along <= 1 - depth * np.clip(m.across, 0, 1)) | (m.ray < 0.6 * TEXEL * UNIT)


def paint_dorsal_1(m):
    """Eight feeble spines with a pale, thin membrane, notched between them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(98, 126, 114), (134, 156, 138), (158, 174, 154)])
    dip = 0.45 * np.sin(np.pi * np.clip(m.across, 0, 1))**0.8
    return rayed(m, colour, (206, 214, 192), 0.7), m.inside & (m.along <= 1 - dip)


def paint_dorsal(m):
    """Pale green, darker at the scaly root and along the edge."""
    along = np.where(m.inside, m.along, 0.6)
    colour = ramp(along, [0.0, 0.30, 0.75, 1.0], [(84, 116, 106), (130, 156, 134), (166, 184, 154), (128, 146, 124)])
    return rayed(m, colour, (196, 208, 174), 0.45 * step(0.2, 0.45, along)), ragged(m, 0.09)


def paint_anal(m):
    """Paler than the dorsal fin, silvery at the root, with a white edge."""
    along = np.where(m.inside, m.along, 0.6)
    colour = ramp(along, [0.0, 0.30, 0.75, 1.0], [(242, 244, 236), (222, 230, 212), (204, 216, 194), (238, 244, 240)])
    return rayed(m, colour, (246, 249, 238), 0.5 * step(0.2, 0.45, along)), ragged(m, 0.09)


def paint_pelvic(m):
    """White, a little cream behind."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(250, 250, 246), (240, 240, 228), (222, 224, 204)])
    return colour * (1 + 0.10 * lanes(m, 8, 42))[..., None], cut(m)


def paint_caudal(m):
    """Dusky olive green, paler in the middle of the lobes, blackish along the hind edge."""
    colour = ramp(m.along, [0.0, 0.10, 0.45, 0.80, 1.0], [(80, 100, 90), (108, 128, 110), (134, 149, 122), (108, 122, 104), (52, 64, 62)])
    colour = mix(colour, (112, 131, 114), 0.80 * step(0.42, 0.12, m.position))
    colour = mix(colour, (70, 84, 78), 0.55 * step(0.65, 1.0, m.position))
    return colour * (1 + 0.20 * lanes(m, 14, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m):
    """Pale olive, dusky along the leading edge, with the dark blotch at its root."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(112, 130, 110), (150, 163, 132), (174, 182, 146), (188, 194, 160)])
    colour = colour * (1 + 0.16 * lanes(m, 9, 44))[..., None]
    colour = mix(colour, (108, 126, 112), 0.55 * step(0.22, 0.05, m.along))
    return mix(colour, (44, 58, 62), 0.90 * step(1.0, 0.72, np.hypot((m.position - 0.02) / 0.21, (m.along - 0.62) / 0.62))), cut(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal, "dorsal_low": paint_dorsal, "anal": paint_anal, "anal_low": paint_anal,
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 150, 146)), ("gills", (112, 118, 124))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, shift in (("upper_teeth", 0.0), ("lower_teeth", 0.5)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        teeth, there = paint_teeth(attrs, shift)
        colour[mask], alpha[mask] = teeth[mask], there[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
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


def wings(out, droop=0.0, twist=0.30):
    """The pectoral fins held out for gliding: `out` degrees from the body, the leading edge in front and raised."""
    out, droop = np.radians((out, droop))
    along = np.array([np.sin(out) * np.cos(droop), -np.sin(droop), np.cos(out) * np.cos(droop)])
    return axes(along, [np.cos(out), twist, -np.sin(out)])


PRESSED = axes([0.06, -0.03, 1.0], [0.02, 1, 0])


def fold_spines(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # It hangs in the water with slow beats of the tail, sculling with the pectoral fins, the spines half raised.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.3, 0), ("rear", 1.0, 40), ("tail", 3.4, 90), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(30 + 11 * animkit.sine(phase, 2, l), 8 + 6 * animkit.sine(phase, 2, l + 80), 2.4), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-9 + 6 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, two beats a second at 1.1 lengths a second: the hind half does the work, the pectoral fins lie nearly against the body.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.2, 40), ("tail", 7.5, 90), ("caudal_fin", 10.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(11 + 1.5 * animkit.sine(phase, 1, 40), 2, 5.0), s))
        swim.hold(f"pelvic_{side}", "rotation", (17, sign * 5, 0))
    fold_spines(swim, 30, 1.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.17, 12)
    animkit.yaw_wave(dart, [("body", -1.7, 0), ("rear", 4.8, 40), ("tail", 12.0, 90), ("caudal_fin", 16.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (25, sign * 9, 0))
    fold_spines(dart, 38, 1.5)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 6.6 * UNIT - AXIS + 0.45 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 14, 0.3)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


GAPE = 32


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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
