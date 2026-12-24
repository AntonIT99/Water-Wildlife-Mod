"""Cobia (Rachycentron canadum): model, texture and animations.

    python tools/species/cobia.py            writes the three asset files
    python tools/species/cobia.py --layout   writes a texture that shows the layout instead

An adult of 110 cm total length at real size: 16 units to the block, so 17.6 units from the tip of the lower jaw
to the tip of the upper tail lobe. All measures below are per cent of that length: `d` behind the tip of
the lower jaw, `v` above the axis, which runs through the stalk of the tail. They lie between those of a live adult
that swims slightly towards the camera and of a fresh one seen slightly from behind: the body is 16 % deep, the
gill cover ends at 21 %, the second dorsal fin begins at 42 %, the anal fin at 52 %, both end at 76 %.

What makes a cobia: a long spindle with a broad, flat-topped head, the lower jaw in front of the upper one, small eyes
low on the side of the head, eight short spines that stand alone before the long dorsal fin, pectoral fins held out level like
those of a shark, a crescent tail with the longer lobe above, and a dark band from the snout to the tail between two
pale ones. Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "cobia"
WIDTH, HEIGHT = 512, 256
LENGTH = 17.6
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 26            # texels per unit: a texel is 2.4 mm of fish
EYE_DENSITY = 48
AXIS = 1.92             # height of the axis: the tip of the anal fin, the lowest part, ends at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 0.30, -0.75, 1.90, 0.05),
    (1.3, 1.15, -1.45, 2.75, 0.15),
    (3.0, 2.05, -1.95, 3.45, 0.05),
    (6.0, 3.30, -2.70, 4.35, -0.30),
    (9.0, 4.45, -3.30, 5.00, -0.60),
    (13.0, 5.80, -4.00, 5.75, -0.20),
    (17.0, 7.05, -4.65, 6.35, 0.45),
    (21.0, 8.05, -5.15, 6.75, 0.95),
    (27.0, 9.05, -5.60, 7.05, 1.30),
    (34.0, 9.80, -5.85, 7.10, 1.40),
    (42.0, 9.95, -5.80, 6.75, 1.40),
    (48.5, 9.45, -5.50, 6.05, 1.30),
    (55.0, 8.25, -4.90, 5.10, 1.10),
    (63.0, 6.10, -3.85, 3.80, 0.70),
    (70.0, 4.05, -2.80, 2.65, 0.40),
    (75.0, 2.65, -2.10, 1.85, 0.15),
    (79.0, 1.95, -1.75, 1.40, 0.00),
    (84.0, 2.10, -1.90, 1.00, 0.00),
])
UPPER_TIP = 1.3                 # the upper jaw begins behind the tip of the lower one
MOUTH_CORNER = 7.6
JOINTS = (42.0, 63.0, 79.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 15, 29, 43, 74, 90),
    (6.0, 0, 14, 27, 40, 79, 90),
    (12.0, 0, 14, 27, 41, 79, 90),
    (19.0, 0, 18, 36, 54, 73, 90),
])
LOWER = (90, 67, 44, 21, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0.08, 0.26, 0.42, 0.46, 0.42, 0.28, 0.10, 0])     # how far the gill cover stands out
GILL = (17.6, 17.6, 18.0, 19.2, 20.5, 21.1, 20.9, 19.4, 16.8, 14.8)      # its edge, point by point
# The rings of the head sweep, so that the eye lies above the corner of the mouth and yet on one flat.
UPPER_LIP = (2.6, 2.6, 2.8, 3.2, 3.8, 4.4, 4.4, 4.4, 4.4, 4.4)
CORNER = (5.0, 5.1, 5.5, 6.4, 7.2, 7.6, 7.6, 7.6, 7.6, 7.6)
CHEEK = (11.2, 11.3, 11.6, 12.0, 11.9, 11.7, 11.7, 11.4, 10.8, 10.4)
NAPE = (14.4, 14.5, 15.0, 15.8, 16.2, 16.3, 16.0, 15.0, 13.4, 12.4)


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
        # The head is broad and flat above, with upright sides; the trunk is nearly round.
        broad, flat = np.interp(d, [8, 26], [0.60, 0.90]), np.interp(d, [8, 26], [0.86, 0.96])
        x, rise = (np.sin(angle)**broad, np.cos(angle)**flat) if i <= WIDEST else (np.sin(angle)**0.85, np.cos(angle)**0.94)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    return ring


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(ring[:, 2], [0.0, 4.5], [1.3, 0.0]) * (ring[:, 0] / half_width(ring[:, 2]))**1.8
    return ring


def snout(ds):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(ds)
    d = ring[WIDEST, 2]
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d / 3), d) for share, rise in ((0.75, 0.12), (0.5, 0.20), (0.25, 0.25), (0, 0.25))]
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
    fork[:, 1] *= 1.25
    fork[:, 2] += (1.4, 1.8, 2.6, 3.6, 4.6, 5.2, 4.6, 3.6, 2.4, 1.4)
    after = section(np.array(GILL) * 0.12 + 27.0 * 0.88)
    return [place(ring) for ring in (
        snout(UPPER_TIP), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(34.0), section(JOINTS[0]), section(48.5), section(55.0), section(JOINTS[1]), section(70.0), section(75.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 12, 15
EYE = dict(d=9.4, v=1.65, radius=1.15 * UNIT)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (400, 2), "caudal_low": (400, 62), "dorsal_2": (2, 140), "anal": (80, 140), "pectoral": (158, 140), "pelvic": (240, 140), "dorsal_1": (292, 140),
          "eye": (376, 140), "jaw": (402, 140), "anal_low": (2, 200), "dorsal_low": (90, 200), "dorsal_low_tail": (164, 200),
          "mouth": (250, 200), "gills": (262, 200), "lip": (274, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES = np.linspace(25.0, 39.4, 8)     # the short spines that stand alone
DORSAL_2 = 42.0
DORSAL_LOW = 52.0   # behind the high front lobe
ANAL = 52.0
LONG_END = 76.0     # where both long fins end
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline.
DORSAL_RAYS = Profile(("back", "high"), [
    (42.0, 10.4, 6.6), (43.4, 9.7, 6.5), (45.2, 8.0, 5.5), (48.0, 5.8, 4.1), (52.0, 4.1, 3.1), (57.0, 3.2, 2.4), (63.0, 2.6, 1.80), (70.0, 2.2, 1.25), (75.0, 2.4, 0.85), (76.0, 3.0, 0.50)])
ANAL_RAYS = Profile(("back", "high"), [
    (52.0, 8.6, 5.7), (53.2, 8.2, 5.5), (55.0, 6.6, 4.3), (57.5, 5.0, 3.1), (60.5, 3.9, 2.4), (63.0, 3.3, 2.0), (70.0, 2.4, 1.30), (75.0, 2.4, 0.85), (76.0, 3.0, 0.50)])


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
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + (profile("back", d), down * profile("high", d))) * UNIT))
    return Fin(rays, columns, pad=0.05, embed=0.17)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Eight short stout spines, each with a scrap of skin behind it: pairs of a spine and the end of its skin.
    spines = []
    for d, n in zip(SPINES, (0.8, 1.0, 1.1, 1.2, 1.2, 1.15, 1.1, 1.0)):
        spines += [((e * UNIT, top(e) * UNIT), ((e + back) * UNIT, (top(e) + n) * UNIT)) for e, back in ((d, 0.95), (d + 1.15, 0.45))]
    # The lobes of the crescent tail, from just across the axis to the tip: the upper one is longer. The lower one is measured downwards.
    caudal = blade([(79.0, -0.15), (81.6, 2.7), (86.0, 5.6), (91.0, 8.2), (95.8, 10.1), (99.6, 10.9)], [(90.2, -0.15), (90.6, 1.7), (92.1, 4.3), (94.7, 7.0), (97.6, 9.2), (99.9, 10.6)], 17, [0, 4, 9, 16])
    caudal_low = blade([(79.0, -0.15), (81.6, 2.6), (85.6, 5.1), (90.0, 7.4), (94.0, 8.9), (97.0, 9.5)], [(90.2, -0.15), (90.5, 1.6), (91.7, 3.9), (93.6, 6.2), (95.6, 8.1), (97.2, 9.2)], 17, [0, 4, 9, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.0, 1.3), (4.0, 1.9), (9.5, 1.5), (15.2, -0.9)], [(-1.0, -1.5), (2.2, -2.7), (6.0, -2.9), (10.8, -2.3), (15.0, -1.3)], 13, [0, 4, 8, 12])
    pelvic = blade([(-0.8, 1.1), (4.0, 1.3), (8.8, 0.1)], [(-0.8, -1.4), (2.6, -2.9), (5.8, -2.9), (8.6, -0.6)], 13, [0, 4, 8, 12])
    return {"dorsal_1": Fin(spines, [0, 7, 15], pad=0.04, embed=0.12), "caudal": caudal, "caudal_low": caudal_low, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_2": long_fin(DORSAL_RAYS, top, DORSAL_2, DORSAL_LOW, 9, [0, 1, 4, 8], 1),
            "dorsal_low": long_fin(DORSAL_RAYS, top, DORSAL_LOW, JOINTS[1], 13, [0, 6, 12], 1),
            "dorsal_low_tail": long_fin(DORSAL_RAYS, top, JOINTS[1], LONG_END, 15, [0, 7, 14], 1),
            "anal": long_fin(ANAL_RAYS, bot, ANAL, JOINTS[1], 6, [0, 1, 3, 5], -1),
            "anal_low": long_fin(ANAL_RAYS, bot, JOINTS[1], LONG_END, 15, [0, 7, 14], -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.25, 0.3, 22.2)
PECTORAL = axes([0.62, -0.13, 0.78], [0.78, 0.22, -0.62])      # held out level, as a shark holds them
PELVIC_ORIGIN = at(1.7, -5.0, 23.5)
PELVIC = axes([0.22, -0.42, 0.88], [0.55, -0.65, -0.45])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 33))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.4))
    model.bone("dorsal_fin_1", "body", at(0, float(top(SPINES[0])), SPINES[0]))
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
    for index, mesh, narrow, low in ((FIRST_REAR, rear, 0.945, 0.975), (FIRST_TAIL, tail, 0.94, 0.97), (FIRST_CAUDAL, caudal, 0.88, 0.94)):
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
    cover = np.outer([0, 0, 0.014, 0.024, 0.030, 0.032], [0, 1, 0])
    hind = jaw_ring(9.2, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    # In front it closes just inside the upper lip, so that no light shows between the two.
    tip, front = jaw_ring(0.0, 0.88, tongue=0.05), jaw_ring(3.6, 0.97, tongue=0.3)
    tip[:2, 1] += 0.35 * UNIT
    front[:2, 1] += 0.25 * UNIT
    lip_end = tip * 0.55 + front * 0.45
    chin = Loft([tip, lip_end, front, jaw_ring(MOUTH_CORNER, 1.04) - cover, hind], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            part = "lip" if i == 0 else "mouth"      # the lip that shows in front of the upper jaw
            jaw.add(points, patch(part), outward=(0, 1, 0), island=part)
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"),
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_low", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal_low"].add_to(caudal, corner=LAYOUT["caudal_low"], island="caudal_low", q_axis=(0, -1, 0), **midline)
    # A sheet has one normal: the level pectoral fins take the light from above, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (0, 1, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "caudal_low", "dorsal_low", "dorsal_low_tail", "anal_low"), without=("jaw",), tolerance=0.0075)
    return model, parts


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

    rim, dome = circle(EYE_RIM, -0.01), circle(0.72, 0.055)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.22 of these.

TEXEL = 1 / (DENSITY * UNIT)
# The bands of the flank, all by their height along the body: the pale line between the back and the dark band, from `PALE_TOP`
# to `BAND_TOP`; the dark band down to `BAND_LOW`; silver below it as far as the fine dusky line `DUSK`; then the pale belly.
PALE_TOP = ([1, 4, 9, 14, 21, 30, 42, 55, 63, 70, 75, 84], [1.0, 2.3, 3.85, 4.75, 5.75, 6.55, 6.65, 5.70, 4.35, 2.95, 2.0, 1.5])
BAND_TOP = ([1, 4, 9, 14, 21, 30, 42, 55, 63, 70, 75, 84], [0.8, 1.8, 3.15, 3.85, 4.60, 5.15, 5.10, 4.40, 3.40, 2.30, 1.5, 1.0])
BAND_LOW = ([1, 4, 9, 14, 21, 30, 42, 55, 63, 70, 75, 84], [0.2, 0.3, 0.1, -0.3, 0.0, 0.15, 0.10, 0.25, 0.25, 0.15, 0.05, 0.0])
DUSK = ([26, 34, 42, 52, 60, 68, 78], [-3.3, -3.0, -2.7, -2.1, -1.55, -1.15, -0.9])
# The lateral line: raised over the pectoral fin, then down to the middle of the flank.
LATERAL = ([20.5, 24, 30, 38, 46, 54, 62, 70, 80], [5.0, 5.0, 4.4, 3.3, 2.5, 1.9, 1.3, 0.7, 0.1])
WHITE = np.array((255.0, 255.0, 255.0))
BROWN = np.array((78.0, 66.0, 51.0))        # the back
BAND = np.array((78.0, 66.0, 53.0))         # the dark band
PALE = np.array((190.0, 180.0, 156.0))      # the line above it
SILVER = np.array((240.0, 241.0, 238.0))
BELLY = np.array((250.0, 248.0, 240.0))


def bands(d, v, wander):
    """Back, pale line, dark band, silver and belly, one over the other."""
    pale_top, band_top, band_low, dusk = (np.interp(d, *line) for line in (PALE_TOP, BAND_TOP, BAND_LOW, DUSK))
    soft = np.interp(d, [4, 20, 60, 80], [0.22, 0.40, 0.35, 0.22])      # half the width of the transitions
    colour = mix(BELLY, SILVER, step(dusk - 1.6, dusk, v)[..., None])
    line = np.interp(d, [26, 34, 50, 74, 80], [0.0, 0.40, 0.55, 0.45, 0.0])
    colour = mix(colour, (150, 138, 118), line * step(0.75, 0.15, np.abs(v + 0.6 * wander - dusk)))
    dark = mix(BAND, BAND * 1.22, step(band_top, band_low, v)[..., None])
    colour = mix(colour, dark, step(band_low - 0.6 * soft, band_low + 0.6 * soft, v + 0.8 * wander))
    fade = np.interp(d, [0, 5, 12, 30, 60, 78], [0.45, 0.60, 0.80, 0.92, 0.88, 0.60])
    colour = mix(colour, mix(dark, PALE, fade[..., None]), step(band_top - soft, band_top + soft, v + 0.5 * wander))
    return mix(colour, BROWN, step(pale_top - soft, pale_top + 1.3 * soft, v + 0.5 * wander))


def paint_skin(mask, attrs):
    """Dark brown bands on silver and cream. The dark is painted lighter than it looks on the living fish and the pale almost white,
    because the game shows about half of it on a flank that faces east or west."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    wander = 0.9 * (noise(d * 0.30, v * 0.5, 21) - 0.5) + 0.6 * (noise(d * 1.0, v * 1.1, 22) - 0.5)
    colour = bands(d, v, wander * step(4, 16, d))
    whole = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)
    # faint darker bars and clouds in the back and the band, and a bronze tinge between them
    cloud = noise(d * 0.22 + 3, v * 0.22, 28)
    upper = step(-0.4, 0.6, v - np.interp(d, *BAND_LOW))
    colour *= (1 - 0.12 * upper * step(20, 28, d) * step(0.50, 0.80, cloud))[..., None]
    colour = mix(colour, (128, 106, 74), 0.30 * upper * step(20, 28, d) * step(0.50, 0.80, noise(d * 0.15 + 9, v * 0.35, 25)))
    # the cool and the creamy sheen of the silver
    colour = mix(colour, (214, 226, 234), 0.40 * (1 - upper) * step(0.45, 0.80, noise(d * 0.13, v * 0.3, 29)) * step(0.12, 0.25, whole))
    # tiny scales, bedded in the skin: hardly more than a grain
    grain = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 23)
    colour *= (1 + 0.05 * (grain - 0.5))[..., None]
    seam = step(1.0, 0.4, np.abs(v - np.interp(d, *LATERAL)) / TEXEL) * step(21.0, 23, d) * step(78, 74, d)
    colour = mix(colour, (120, 104, 82), 0.40 * seam)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(whole, [0.0, 0.10, 0.30, 0.8, 1.0], [0.95, 0.98, 1.0, 1.02, 0.92])[..., None]
    # a dark groove between the spines and along the base of the fin
    colour *= (1 - 0.22 * step(0.55, 0.15, x / UNIT) * step(23.5, 25, d) * step(43, 41, d) * (whole > 0.6))[..., None]
    # shadow behind the gill cover, and in the pit of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 8.4))[..., None]
    pit = np.hypot((d - 22.6) / 1.6, (v - 0.2) / 0.9)
    colour = mix(colour, (70, 60, 50), 0.70 * step(1.15, 0.7, pit) * (ring > GILL_RING + 1))
    # the root of the tail runs into the colours of its lobes
    colour = mix(colour, ramp(v, [-1.5, -0.4, 0.3, 1.2], [(168, 156, 132), (206, 196, 174), (112, 98, 78), (84, 72, 56)]), 0.80 * step(79.0, 83.5, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, grain), colour)


def paint_head(d, v, k, ring, t, grain):
    """Smooth and bronze brown: the bands of the flank run on, the dark one through the eye, over olive cheeks and a cream throat."""
    sides = step(0.92, 0.82, t)     # on the level throat a height says nothing about the place
    wander = 0.8 * (noise(d * 0.45, v * 0.55, 35) - 0.5) * step(3, 9, d)
    head = bands(d, v, 0.6 * wander)
    bronze = step(24, 14, d) * step(0.15, 0.35, np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1))
    head = mix(head, (150, 126, 84), 0.42 * bronze * step(np.interp(d, *BAND_TOP) + 0.3, np.interp(d, *BAND_TOP) - 0.3, v))
    # the cheek: olive bronze below the band, paling to the cream throat
    low = np.interp(d, *BAND_LOW)
    down = np.clip((low - v - 0.8 * wander) / np.maximum(low - bot(d), 0.6), 0, 1)
    cheek = ramp(down, [0.0, 0.25, 0.50, 0.72, 1.0], [(156, 134, 94), (192, 172, 130), (224, 212, 182), (243, 237, 222), (250, 247, 238)])
    head = mix(head, cheek, step(0.35, -0.35, v + 0.8 * wander - low))
    head = mix(head, (146, 124, 84), 0.38 * step(0.45, 0.78, noise(d * 0.24 + 2, v * 0.3, 34)) * sides * step(3, 8, d) * step(20, 13, d))
    line = (74, 62, 48)

    # The groove of the preopercle, rounded below, and the seam of the gill cover behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(14.4, 4.2), (15.2, 2.0), (15.3, -0.6), (14.5, -2.4), (12.6, -3.2)])
    head *= (1 - 0.14 * sides * step(1.3, 0.2, crease))[..., None]
    head = mix(head, line, 0.50 * sides * step(1.1, 0.5, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(15.2, 4.0), (16.0, 2.0), (16.1, -0.7), (15.3, -2.6)])
    head = mix(head, (222, 208, 176), 0.28 * sides * step(1.4, 0.5, rise / TEXEL))
    # the free edge of the gill cover: a paler rim behind a soft line
    rim = (ring > GILL_RING - 0.13) * (k > 2.6) * (k < 8.5)
    head = mix(head, (190, 172, 136), 0.26 * rim)
    head = mix(head, line, 0.42 * (np.abs(ring - GILL_RING + 0.18) < 0.045) * (k > 2.2) * (k < 8.3))
    # the rim of the socket
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (52, 44, 36), 0.40 * step(1.55, 1.15, lid))

    # The upper jaw: a paler plate that ends below the front of the eye, a crease above it, the dark cleft below.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [1.3, 3.0, 5.0, 8.4], [0.62, 0.78, 0.60, 0.25])
    under = np.where(d < MOUTH_CORNER, cleft, -1.5)
    corner = 0.95 - np.hypot(np.maximum(d - 7.7, 0), np.maximum(np.abs(v + 0.65) - 0.1, 0))
    plate = np.where(d > 7.7, corner, np.minimum(over - v, v - under))
    head = mix(head, line, 0.62 * step(-0.50, -0.12, plate) * step(1.6, 2.6, d) * (d < 10) * (v > under))
    head = mix(head, ramp(d, [1.3, 4.0, 8.0], [(150, 134, 106), (170, 154, 122), (182, 168, 136)]), 0.85 * step(-0.10, 0.12, plate))
    head = mix(head, (58, 46, 40), 0.85 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.5) * (v < cleft + 0.22))
    for spot in ((5.2, 2.0), (6.1, 2.25)):    # the paired nostrils before the eye
        head = mix(head, (36, 30, 26), 0.75 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.27))
    return head * (1 + 0.03 * (grain - 0.5))[..., None]


def paint_jaw(attrs):
    """The jutting lower jaw: a pale lip, a bronze side and the cream chin."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.35, 1.7, 2.4, 3.2, 5.0], [(206, 192, 162), (196, 180, 148), (168, 150, 116), (206, 194, 164), (240, 235, 220), (250, 247, 238)])
    colour = mix(colour, (116, 100, 76), 0.60 * step(3.0, 0.4, d) * (k < 3.6))
    colour = mix(colour, (104, 90, 68), 0.50 * (np.abs(k - 1.62) < 0.13) * step(1.6, 3.0, d))    # fold under the lower lip
    return mix(colour, (112, 92, 78), 0.5 * (k < 1.12))


def paint_eye(attrs):
    """A small eye: black pupil, a fine bright ring, a dark bronze iris and the dusky edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(176, 146, 92), (138, 110, 68), (84, 68, 46)])
    colour = np.where((radius <= 0.68)[..., None], ramp(high, [-0.6, 0.6], [(238, 224, 186), (214, 196, 150)]), colour)
    colour = np.where((radius <= 0.53)[..., None], (8, 10, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (58, 48, 38), colour)
    return np.where((np.maximum(np.abs(a + 0.055), np.abs(b - 0.060)) < 0.026)[..., None], (244, 247, 250), colour)


def lanes(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def rayed(m, colour, pale, strength):
    return mix(colour, pale, strength * step(0.95, 0.35, m.ray / (TEXEL * UNIT)))


def ragged(m, depth):
    """The edge is cut back between the tips of the rays; the rays themselves are always whole."""
    return m.inside & (m.along <= 1 - depth * np.clip(m.across, 0, 1)) | (m.ray < 0.6 * TEXEL * UNIT)


def paint_spines(m):
    """Eight single spines, each with a little triangle of skin behind it and nothing between them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(78, 66, 52), (104, 90, 70), (150, 136, 110)])
    return colour, m.inside & (m.cell % 2 == 0) & (m.along <= 1 - 0.85 * np.clip(m.across, 0, 1)) & (m.along <= 1)


def paint_dorsal(m, front):
    """Dark brown, blackish at the tip of the lobe, with paler rays and an edge that is ragged by their tips."""
    colour = ramp(np.where(m.inside, m.along, 0.6), [0.0, 0.5, 1.0], [(92, 78, 60), (110, 94, 72), (84, 72, 57)])
    if front:
        colour = mix(colour, (66, 56, 46), 0.65 * step(0.55, 1.0, m.along))
    return rayed(m, colour, (142, 124, 96), 0.40), ragged(m, 0.06 if front else 0.17)


def paint_anal(m, front):
    """Pale at its base, dusky towards the edge and at the tip of the lobe."""
    colour = ramp(np.where(m.inside, m.along, 0.6), [0.0, 0.35, 0.70, 1.0], [(214, 206, 186), (178, 166, 142), (118, 104, 82), (78, 67, 54)])
    if front:
        colour = mix(colour, (206, 198, 178), 0.60 * step(0.22, 0.05, m.position) * step(0.9, 0.6, m.along))
    return rayed(m, colour, (206, 194, 168), 0.35 * step(0.95, 0.7, m.along)), ragged(m, 0.06 if front else 0.17)


def paint_pelvic(m):
    """Cream along its leading edge, dark brown behind."""
    colour = ramp(m.along, [0.0, 0.22, 0.45, 1.0], [(240, 234, 218), (196, 184, 158), (112, 98, 78), (84, 72, 58)])
    colour = mix(colour, (238, 232, 216), 0.80 * step(0.24, 0.08, m.position))
    return colour * (1 + 0.18 * lanes(m, 8, 42))[..., None], cut(m)


def paint_caudal(m, lower):
    """Dark brown, blackish along both edges; the silver of the flank runs out into the middle of the lower lobe."""
    colour = ramp(m.along, [0.0, 0.14, 0.50, 0.88, 1.0], [(74, 63, 51), (98, 84, 65), (112, 96, 74), (96, 82, 64), (72, 62, 50)])
    if lower:
        light = step(0.08, 0.35, m.along) * step(0.97, 0.75, m.along) * step(0.95, 0.35, m.position) * step(0.0, 0.10, m.position)
        colour = mix(colour, (214, 204, 180), 0.88 * light)
    return colour * (1 + 0.18 * lanes(m, 14, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m):
    """Long and dark, blackish along the leading edge, a little paler behind."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(66, 57, 47), (86, 74, 58), (104, 90, 70), (124, 110, 88)])
    colour = mix(colour, (68, 58, 48), 0.5 * step(0.65, 1.0, m.position))
    return colour * (1 + 0.16 * lanes(m, 9, 44))[..., None], cut(m)


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": lambda m: paint_dorsal(m, True), "dorsal_low": lambda m: paint_dorsal(m, False), "dorsal_low_tail": lambda m: paint_dorsal(m, False),
                "anal": lambda m: paint_anal(m, True), "anal_low": lambda m: paint_anal(m, False),
                "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, False), "caudal_low": lambda m: paint_caudal(m, True), "pectoral": paint_pectoral}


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
    for name, plain in (("mouth", (190, 146, 138)), ("gills", (92, 78, 66)), ("lip", (150, 130, 102))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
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


PRESSED = axes([0.05, -0.05, 1.0], [0.10, 1, 0])


def fold_spines(clip, degrees, sink):
    """Lets the spines sink into the groove of the back, leaning about the first of them."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # It hangs in the water like a small shark: slow beats of the tail, balancing on the level pectoral fins.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 40), ("tail", 4.2, 90), ("caudal_fin", 6.5, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(46 + 8 * animkit.sine(phase, 2, l), 10 + 7 * animkit.sine(phase, 2, l + 80), 0.35), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 1.5 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half beats a second: the whole hind body swings, more than in a jack.
    swim = animkit.Clip(0.7, 24)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 40), ("tail", 8.0, 90), ("caudal_fin", 10.5, 145)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(34, 8 + 2 * animkit.sine(phase, 1, 40), 0.30), s))
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 5, 0))
    fold_spines(swim, 2.0, 0.55)
    clips["swim"] = swim

    # Fleeing: a good four beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.24, 12)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.5, 40), ("tail", 12.5, 90), ("caudal_fin", 16.0, 145)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 9, 0))
    fold_spines(dart, 3.0, 1.0)
    dart.hold("dorsal_fin_2", "rotation", (-8, 0, 0)).hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.3, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 7.4 * UNIT - AXIS + 0.45 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: np.array(turn(PECTORAL, wings(24, 6, 0.6), 1)) - (0, 10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 1.0, 0.3)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
