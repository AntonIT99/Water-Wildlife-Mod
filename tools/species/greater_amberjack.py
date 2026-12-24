"""Greater amberjack (Seriola dumerili): model, texture and animations.

    python tools/species/greater_amberjack.py            writes the three asset files
    python tools/species/greater_amberjack.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs through the stalk of the tail. They are averages of two
photographs of live adults exactly from the side: the body is 24 % deep, its back is arched more than its
belly, and the mouth lies clearly below the axis. The gill cover ends at 24 %, the second dorsal fin
begins at 41 %, the anal fin at 56 %, and both end at 77 %.

What sets it apart from the Japanese amberjack: the deeper body and blunter head, the longer mouth, which
reaches below the eye with a broad, rounded end of the upper jaw, the dark band from the lip through the eye to
the nape, the higher front of the second dorsal fin, and an amber stripe that is only a tinge on the silver.
Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "greater_amberjack"
WIDTH, HEIGHT = 512, 256
LENGTH = 16.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 28            # texels per unit: a texel is 2.2 mm of fish
EYE_DENSITY = 44
AXIS = 2.64             # height of the axis: the tips of the pelvic fins, the lowest part, end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, -2.10, -3.75, 1.05, -2.90),
    (1.0, 0.05, -4.55, 1.95, -3.10),
    (2.5, 1.75, -5.35, 2.80, -3.45),
    (5.0, 3.95, -6.25, 3.85, -4.00),
    (8.8, 6.45, -7.55, 4.95, -4.80),
    (11.0, 7.60, -8.20, 5.45, -4.40),
    (13.5, 8.75, -8.85, 5.90, -3.60),
    (17.0, 9.95, -9.50, 6.40, -2.50),
    (20.5, 10.90, -9.95, 6.80, -1.60),
    (25.0, 11.85, -10.30, 7.15, -0.90),
    (30.0, 12.80, -10.55, 7.40, -0.40),
    (36.0, 13.25, -10.60, 7.45, -0.10),
    (42.0, 12.95, -10.45, 7.15, 0.10),
    (49.0, 11.95, -10.20, 6.50, 0.20),
    (56.0, 10.40, -9.75, 5.60, 0.20),
    (64.0, 7.75, -7.30, 4.25, 0.10),
    (71.0, 4.95, -4.50, 2.90, 0.00),
    (76.5, 2.65, -2.50, 1.95, 0.00),
    (81.0, 1.85, -1.75, 1.35, 0.00),
    (86.0, 2.00, -2.00, 1.00, 0.00),
])
MOUTH_CORNER = 8.8
JOINTS = (42.0, 64.0, 81.0)     # body | rear | tail | caudal fin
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
GILL = (19.6, 19.6, 20.2, 22.0, 23.7, 24.2, 23.8, 21.8, 18.6, 16.2)      # its edge, point by point
# The rings of the head sweep, so that the eye lies above the corner of the mouth and yet on one flat.
UPPER_LIP = (1.4, 1.4, 1.5, 1.8, 2.4, 3.4, 3.4, 3.4, 3.4, 3.4)
CORNER = (4.6, 4.7, 5.2, 6.2, 7.0, 8.8, 8.8, 8.8, 8.8, 8.8)
CHEEK = (12.0, 12.1, 12.6, 13.4, 13.3, 13.2, 13.2, 13.0, 12.6, 12.4)
NAPE = (15.8, 15.9, 16.6, 17.8, 18.5, 18.6, 18.3, 17.2, 15.6, 14.6)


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
    # The fleshy keel on either side of the stalk.
    for i, share in ((WIDEST - 1, 0.35), (WIDEST, 1.0), (WIDEST + 1, 0.35)):
        ring[i, 0] += share * np.interp(ring[i, 2], [70, 81, 86], [0, 0.55, 0.40])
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
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.75, 0.12), (0.5, 0.20), (0.25, 0.25), (0, 0.25))]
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
    after = section(np.array(GILL) * 0.12 + 30.5 * 0.88)
    return [place(ring) for ring in (
        snout(0.0), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(36.0), section(JOINTS[0]), section(49.0), section(56.0), section(JOINTS[1]), section(71.0), section(76.5), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 12, 15
EYE = dict(d=10.1, v=1.75, radius=1.65 * UNIT)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (396, 2), "dorsal_2": (2, 148), "anal": (78, 148), "pectoral": (142, 148), "pelvic": (206, 148), "dorsal_1": (270, 148),
          "eye": (324, 148), "jaw": (360, 148), "anal_low": (2, 204), "dorsal_low": (88, 204), "dorsal_low_tail": (172, 204), "anal_spines": (260, 204),
          "mouth": (290, 204), "gills": (302, 204)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (31.2, 38.6)
DORSAL_2 = 41.0
DORSAL_LOW = 51.0   # behind the high front lobe
ANAL = 56.0
LONG_END = 77.0     # where both long fins end
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline.
DORSAL_RAYS = Profile(("back", "high"), [
    (41.0, 7.8, 7.7), (42.0, 8.0, 7.9), (43.4, 7.4, 7.0), (45.2, 6.2, 5.3), (47.6, 5.0, 3.8), (51.0, 3.9, 2.8), (55.0, 3.2, 2.2), (60.0, 2.7, 1.80),
    (66.0, 2.3, 1.50), (73.0, 2.1, 1.10), (76.0, 2.4, 0.85), (77.0, 3.0, 0.50)])
ANAL_RAYS = Profile(("back", "high"), [
    (56.0, 6.6, 5.9), (57.0, 6.6, 5.9), (58.6, 5.4, 4.4), (60.4, 4.4, 3.1), (63.0, 3.5, 2.3), (67.0, 2.8, 1.80), (73.0, 2.2, 1.20), (76.0, 2.4, 0.85), (77.0, 3.0, 0.50)])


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
    # Seven short weak spines, which fold into a groove.
    lengths, angles = np.array([2.6, 3.5, 3.7, 3.4, 2.9, 2.2, 1.5]), np.radians(np.linspace(34, 56, 7))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(np.linspace(*DORSAL_1, 7), lengths, angles)]
    # The two loose spines before the anal fin, with a scrap of skin behind each.
    spines = [((d * UNIT, bot(d) * UNIT), ((d + n) * UNIT, (bot(d) - 0.75 * n) * UNIT)) for d, n in ((52.4, 1.0), (53.4, 0.5), (54.0, 1.2), (55.2, 0.5))]
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(81.0, -0.25), (83.6, 3.2), (87.6, 7.3), (92.0, 11.1), (96.2, 13.7), (99.7, 14.9)], [(90.3, -0.25), (90.8, 2.6), (92.2, 5.9), (94.5, 9.4), (97.4, 12.7), (99.9, 14.6)], 17, [0, 4, 9, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.0, 1.1), (3.0, 1.55), (7.2, 1.15), (11.2, -0.45)], [(-1.0, -1.2), (1.8, -2.6), (5.0, -3.2), (8.4, -2.5), (11.0, -0.95)], 13, [0, 4, 8, 12])
    pelvic = blade([(-0.8, 1.2), (5.0, 1.4), (11.8, 0.1)], [(-0.8, -1.5), (3.4, -3.4), (7.6, -3.7), (11.6, -0.7)], 13, [0, 4, 8, 12])
    return {"dorsal_1": Fin(dorsal_1, [0, 2, 6], pad=0.05, embed=0.16), "anal_spines": Fin(spines, [0, 3], pad=0.04, embed=0.12), "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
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
PECTORAL_ORIGIN = at(7.05, -1.6, 25.2)
PECTORAL = axes([0.26, -0.10, 0.96], [-0.05, 1, 0])
PELVIC_ORIGIN = at(1.6, -10.0, 27.2)
PELVIC = axes([0.18, -0.50, 0.85], [0.40, -0.80, -0.45])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 33))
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
    hind = jaw_ring(10.6, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.05), jaw_ring(3.4), jaw_ring(MOUTH_CORNER, 1.04) - cover, hind], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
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
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_spines", "rear"), ("anal_low", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_low", "dorsal_low_tail", "anal_low"), without=("jaw",), tolerance=0.0115)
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
# turned back into per cent of the length. A texel is about 0.19 of these.

TEXEL = 1 / (DENSITY * UNIT)
# A low arch over the pectoral fin, then straight along the axis from below the front of the second dorsal fin on.
LATERAL = ([23.5, 26, 31, 38, 46, 54, 62, 70, 82], [5.4, 6.2, 6.7, 6.0, 4.4, 2.7, 1.4, 0.5, 0.0])
# The middle of the amber stripe, from the eye to the root of the tail, and half its breadth.
STRIPE = ([0, 6, 10, 15, 24, 34, 44, 54, 64, 74, 86], [-2.4, 0.2, 1.7, 2.6, 3.5, 3.9, 3.6, 2.8, 1.7, 0.6, 0.0])
STRIPE_HALF = ([0, 12, 24, 40, 56, 70, 86], [0.8, 1.0, 1.35, 1.65, 1.45, 1.0, 0.7])
# The dark band from the upper lip through the eye to the nape, which it meets before the first dorsal fin.
NAPE_BAND = [(1.5, -2.0), (5.5, -0.2), (10.1, 1.9), (13.5, 4.4), (17.5, 7.6), (21.5, 10.0), (25.5, 11.5)]
WHITE = np.array((255.0, 255.0, 255.0))
AMBER = np.array((220.0, 172.0, 104.0))
ROSE = np.array((240.0, 206.0, 204.0))
BRONZE = np.array((86.0, 74.0, 50.0))
BACK = [0.0, 0.16, 0.36, 0.60, 0.82, 1.0], [(212, 214, 212), (180, 188, 192), (142, 155, 162), (106, 120, 126), (82, 95, 98), (68, 80, 81)]


def paint_skin(mask, attrs):
    """Bluish grey to olive above, silver below, a tinge of amber and rose where the two meet. The flank is painted almost
    white, because the game shows about half of it when it faces east or west; painted as seen it would turn to dull grey."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    stripe, half = np.interp(d, *STRIPE), np.interp(d, *STRIPE_HALF)
    wander = 0.9 * (noise(d * 0.35, v * 0.45, 21) - 0.5) + 0.5 * (noise(d * 1.1, v * 1.1, 22) - 0.5)
    # where between stripe and back, 0..1, and between stripe and belly, 0..1
    up = np.clip((v + wander * step(6, 14, d) - stripe) / np.maximum(top(d) - stripe, 0.8), 0, 1)
    down = np.clip((stripe - v - 0.5 * wander) / np.maximum(stripe - bot(d), 0.8), 0, 1)
    flank = ramp(down, [0.0, 0.12, 0.30, 0.60, 1.0], [(222, 224, 220), (230, 235, 238), (240, 245, 250), (248, 251, 254), (252, 252, 252)])
    colour = np.where((v > stripe)[..., None], ramp(up, *BACK), flank)
    # olive patches on the back, and the lilac, rosy and bluish sheen of the silver
    colour = mix(colour, (112, 112, 78), 0.38 * step(0.30, 0.60, up) * step(0.35, 0.75, noise(d * 0.13 + 3, v * 0.28, 28)))
    colour = mix(colour, (176, 168, 192), 0.32 * step(0.08, 0.25, up) * step(0.75, 0.5, up) * step(0.45, 0.80, noise(d * 0.14 + 7, v * 0.32, 25)))
    colour = mix(colour, (208, 226, 242), 0.42 * step(0.10, 0.25, down) * step(0.80, 0.55, down) * step(0.42, 0.78, noise(d * 0.13, v * 0.24, 29)))
    colour = mix(colour, ROSE, 0.42 * step(0.05, 0.22, down) * step(0.75, 0.45, down) * step(0.40, 0.78, noise(d * 0.11 + 5, v * 0.25, 30)))

    # The amber stripe: a soft tinge, clearest in the middle of the flank.
    off = np.abs(v + 0.5 * wander - stripe) / half
    strength = np.interp(d, [22, 30, 48, 62, 74, 82], [0.30, 0.40, 0.54, 0.46, 0.28, 0.12]) * (0.75 + 0.40 * noise(d * 0.20 + 4, v * 0.5, 38))
    colour = mix(colour, AMBER, strength * step(1.55, 0.30, off))
    band, _ = paintkit.polyline_distance(d, v, NAPE_BAND)
    colour = mix(colour, BRONZE, 0.62 * step(2.1, 0.9, band + 0.6 * wander) * step(27, 21, d))

    # Very small scales in slanting rows: a fine glitter.
    glitter = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 23)
    rows = paintkit.cell_random((xs - ys) // 3, (xs + ys) // 3, 24)
    colour *= (1 + 0.055 * (glitter - 0.5) + 0.055 * (rows - 0.5))[..., None]

    # The lateral line: a fine dark seam, without scutes.
    seam = step(1.0, 0.4, np.abs(v - np.interp(d, *LATERAL)) / TEXEL) * step(23.8, 25.5, d) * step(82, 79, d)
    colour *= (1 - 0.16 * seam)[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    whole = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)
    colour *= np.interp(whole, [0.0, 0.10, 0.30, 0.7, 1.0], [0.95, 0.98, 1.0, 1.02, 0.97])[..., None]
    # the keel: a pale ridge with a shadow below it
    keel = step(73, 79, d) * step(87, 83, d)
    colour = mix(colour, (190, 188, 178), 0.40 * keel * step(0.55, 0.25, np.abs(v)))
    colour *= (1 - 0.14 * keel * step(0.55, 0.3, np.abs(v + 0.80)))[..., None]
    # shadow behind the gill cover, and in the pit of the pectoral fin
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 8.4))[..., None]
    pit = np.hypot((d - 25.2) / 1.3, (v + 1.5) / 1.4)
    colour = mix(colour, (104, 106, 98), 0.70 * step(1.15, 0.7, pit) * (ring > GILL_RING + 1))
    # dusky along the base of the anal fin, and the dusky root of the tail
    colour *= (1 - 0.07 * step(1.1, 0.3, np.abs(v - bot(d))) * step(56, 61, d) * step(78, 72, d) * step(0.8, 0.95, down))[..., None]
    colour = mix(colour, ramp(np.abs(v), [0, 2], [(162, 154, 130), (130, 124, 104)]), 0.85 * step(81.0, 85.5, d))
    colour *= (1 - 0.28 * step(74, 80, d) * (k <= WIDEST))[..., None]       # the root of the fin faces upwards and takes much light
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, k, ring, t, glitter), colour)


def paint_head(d, v, k, ring, t, glitter):
    """Bare smooth plates: an olive grey crown, the dark band through the eye, silvery cheeks."""
    sides = step(0.90, 0.80, t)     # on the level throat a height says nothing about the place
    stripe = np.interp(d, *STRIPE)
    wander = 0.8 * (noise(d * 0.45, v * 0.55, 35) - 0.5) * step(4, 10, d)
    up = np.clip((v + wander - stripe) / np.maximum(top(d) - stripe, 0.8), 0, 1)
    down = np.clip((stripe - v - 0.6 * wander) / np.maximum(stripe - bot(d), 0.8), 0, 1)
    crown = ramp(up, [0.0, 0.25, 0.55, 1.0], [(176, 180, 172), (142, 150, 146), (108, 118, 114), (78, 88, 84)])
    crown = mix(crown, ramp(up, *BACK), step(12, 20, d))       # no seam between the crown and the back
    cheek = ramp(down, [0.0, 0.12, 0.28, 0.5, 1.0], [(200, 204, 198), (220, 226, 226), (236, 241, 245), (246, 249, 252), (252, 252, 252)])
    head = np.where((v > stripe)[..., None], crown, cheek)
    # bluish and rosy sheen on cheek and gill cover
    head = mix(head, (200, 218, 236), 0.50 * step(0.45, 0.78, noise(d * 0.22 + 2, v * 0.25, 34)) * step(10, 14, d) * sides * step(0.1, 0.25, down) * step(0.8, 0.6, down))
    head = mix(head, ROSE, 0.40 * step(0.45, 0.80, noise(d * 0.18 + 1, v * 0.28 + 9, 37)) * sides * step(0.15, 0.35, down) * step(11, 14, d))
    # the beginning of the amber stripe behind the eye
    off = np.abs(v + 0.6 * wander - stripe) / np.interp(d, *STRIPE_HALF)
    head = mix(head, AMBER, np.interp(d, [10, 14, 24], [0.0, 0.24, 0.30]) * step(1.5, 0.4, off))
    # The dark band, narrow and soft on the snout, broad behind the eye.
    band, _ = paintkit.polyline_distance(d, v, NAPE_BAND)
    broad = np.interp(d, [1, 8, 12, 18], [0.9, 1.3, 1.7, 2.1])
    head = mix(head, BRONZE, np.interp(d, [1, 6, 11, 20], [0.42, 0.55, 0.74, 0.66]) * step(1.0, 0.45, (band + 0.6 * wander) / broad))
    line = (134, 138, 144)

    # The groove of the preopercle, bent forward below, and the seam of the gill cover behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(16.6, 4.4), (17.6, 1.6), (17.9, -1.8), (17.2, -5.0), (15.2, -6.8), (12.8, -7.2)])
    head *= (1 - 0.10 * sides * step(1.4, 0.2, crease))[..., None]
    head = mix(head, line, 0.48 * sides * step(1.1, 0.5, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(17.4, 4.2), (18.5, 1.5), (18.8, -1.8), (18.1, -5.2)])
    head = mix(head, WHITE, 0.45 * sides * step(1.4, 0.5, rise / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(18.2, -5.2), (20.4, -6.6), (22.0, -7.3)])
    head = mix(head, line, 0.35 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    rim = (ring > GILL_RING - 0.13) * (k > 2.6) * (k < 8.5)
    head = mix(head, (252, 252, 250), 0.60 * rim * step(4.6, 3.2, v))
    head = mix(head, line, 0.40 * (np.abs(ring - GILL_RING + 0.18) < 0.045) * (k > 2.2) * (k < 8.3))

    # The fatty eyelid: a soft oval round the eye.
    lid = np.hypot((d - EYE["d"]) / 1.15, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (112, 108, 90), 0.45 * step(1.50, 1.15, lid))

    # The upper jaw: a pale plate that widens backwards to a broad end with ROUNDED corners, the mark of the species;
    # below it the dark cleft of the mouth.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [0.0, 2.0, 5.0, 9.0], [-2.2, -2.35, -2.55, -2.75])
    under = np.where(d < MOUTH_CORNER, cleft, -5.4)
    corner = 1.15 - np.hypot(np.maximum(d - 8.75, 0), np.maximum(np.abs(v + 4.05) - 0.15, 0))   # round behind
    plate = np.where(d > 8.75, corner, np.minimum(over - v, v - under))
    head = mix(head, (104, 108, 104), 0.50 * step(-0.55, -0.15, plate) * step(0.8, 1.6, d) * (d < 11) * (v > under))
    head = mix(head, ramp(d, [0.0, 3.0, 6.0], [(168, 166, 158), (212, 210, 206), (232, 234, 236)]), 0.90 * step(-0.10, 0.12, plate))
    ridge, _ = paintkit.polyline_distance(d, v, [(2.8, -2.85), (5.5, -3.20), (8.8, -3.55)])
    head = mix(head, line, 0.36 * step(1.1, 0.4, ridge / TEXEL) * (plate > 0))
    head = mix(head, (76, 74, 76), 0.85 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.5) * (v < cleft + 0.27))
    for spot in ((5.3, 1.9), (6.1, 2.2)):    # the paired nostrils before the eye
        head = mix(head, (46, 50, 48), 0.70 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.28))
    return head * (1 + 0.025 * (glitter - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.2, 3.2, 5.0], [(218, 220, 220), (234, 237, 240), (243, 247, 251), (250, 251, 253), (252, 252, 252)])
    colour = mix(colour, (150, 146, 138), 0.70 * step(2.6, 0.8, d) * (k < 3.8))
    colour = mix(colour, (156, 160, 168), 0.45 * (np.abs(k - 1.55) < 0.12) * step(1.6, 3.0, d) * step(8.6, 6.4, d))    # fold under the lower lip
    return mix(colour, (100, 100, 100), 0.55 * (k < 1.14))


def paint_eye(attrs):
    """A black pupil with a bright ring in a golden iris that is dark above, and the dusky edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(224, 190, 104), (196, 156, 74), (112, 90, 52)])
    colour = np.where((radius <= 0.66)[..., None], ramp(high, [-0.6, 0.6], [(248, 232, 180), (230, 206, 140)]), colour)
    colour = np.where((radius <= 0.52)[..., None], (8, 10, 14), colour)
    colour = np.where((radius > 0.93)[..., None], ramp(high, [-1.0, 1.0], [(126, 120, 104), (60, 60, 52)]), colour)
    return np.where((np.maximum(np.abs(a + 0.070), np.abs(b - 0.075)) < 0.034)[..., None], (244, 247, 250), colour)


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


def paint_dorsal_1(m):
    """Seven short spines with a dusky membrane, notched between them."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(84, 90, 82), (108, 112, 100), (134, 134, 118)])
    dip = 0.40 * np.sin(np.pi * np.clip(m.across, 0, 1))**0.8
    return rayed(m, colour, (184, 182, 164), 0.75), m.inside & (m.along <= 1 - dip)


def paint_dorsal(m, front):
    """Dusky brownish grey with paler rays; the edge is ragged by their tips."""
    colour = ramp(np.where(m.inside, m.along, 0.6), [0.0, 0.5, 1.0], [(122, 122, 106), (142, 136, 112), (126, 120, 102)])
    if front:
        colour = mix(colour, (150, 142, 118), 0.6 * (m.position < 0.06))
        colour = mix(colour, (98, 96, 84), 0.45 * step(0.70, 1.0, m.along) * step(0.05, 0.12, m.position))
    return rayed(m, colour, (178, 170, 142), 0.38), ragged(m, 0.06 if front else 0.30)


def paint_anal(m, front):
    """Dusky too, but with a white tip and a fine white edge."""
    colour = ramp(np.where(m.inside, m.along, 0.6), [0.0, 0.5, 0.80, 0.90, 1.0], [(150, 146, 124), (128, 122, 98), (122, 116, 94), (214, 216, 212), (240, 243, 244)])
    if front:
        colour = mix(colour, (238, 240, 238), 0.85 * step(0.16, 0.05, m.position))
    return rayed(m, colour, (176, 168, 138), 0.30 * step(0.9, 0.7, m.along)), ragged(m, 0.06 if front else 0.30)


def paint_spines(m):
    """Only the two loose spines and the skin just behind them."""
    colour = np.broadcast_to(np.array((206.0, 206.0, 196.0)), m.along.shape + (3,))
    return colour, m.inside & (m.cell != 1) & (m.along <= 1 - 0.9 * np.clip(m.across, 0, 1))


def paint_pelvic(m):
    """White on its leading side, dusky olive yellow behind."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(232, 230, 220), (196, 186, 144), (152, 140, 92), (124, 114, 78)])
    colour = mix(colour, (238, 238, 232), 0.85 * step(0.26, 0.08, m.position))
    return colour * (1 + 0.16 * lanes(m, 8, 42))[..., None], cut(m)


def paint_caudal(m):
    """Dusky brownish grey with a tinge of amber, darkest along the hind edge, with fine rays running out into the lobes."""
    colour = ramp(m.along, [0.0, 0.14, 0.50, 0.85, 1.0], [(128, 122, 102), (158, 148, 120), (156, 144, 114), (130, 124, 104), (112, 110, 98)])
    colour = mix(colour, (126, 120, 102), 0.55 * step(0.24, 0.05, m.position))
    colour = mix(colour, (170, 162, 140), 0.40 * step(0.80, 1.0, m.position))
    return colour * (1 + 0.16 * lanes(m, 13, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m):
    """Short, dusky olive grey, darker along the leading edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(134, 134, 118), (164, 160, 132), (184, 176, 144), (200, 194, 164)])
    colour = colour * (1 + 0.15 * lanes(m, 9, 44))[..., None]
    return mix(colour, (92, 92, 80), 0.5 * step(0.20, 0.05, m.position)), cut(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": lambda m: paint_dorsal(m, True), "dorsal_low": lambda m: paint_dorsal(m, False), "dorsal_low_tail": lambda m: paint_dorsal(m, False),
                "anal": lambda m: paint_anal(m, True), "anal_low": lambda m: paint_anal(m, False), "anal_spines": paint_spines,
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
    for name, plain in (("mouth", (186, 150, 148)), ("gills", (116, 118, 120))):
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


PRESSED = axes([0.085, -0.03, 1.0], [0.05, 1, 0])


def fold_spines(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # It hangs in the current with slow beats of the tail, balancing on the spread pectoral fins, the spines half raised.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.3, 0), ("rear", 1.0, 40), ("tail", 3.4, 90), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(38 + 9 * animkit.sine(phase, 2, l), 12 + 6 * animkit.sine(phase, 2, l + 80), 1.1), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-9 + 6 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, two beats a second at 1.2 lengths a second: head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 2.2, 40), ("tail", 7.0, 90), ("caudal_fin", 10.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(22, 8 + 1.5 * animkit.sine(phase, 1, 40), 1.6), s))
        swim.hold(f"pelvic_{side}", "rotation", (17, sign * 5, 0))
    fold_spines(swim, 30, 1.0)
    clips["swim"] = swim

    # Fleeing: five beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -1.7, 0), ("rear", 4.8, 40), ("tail", 12.0, 90), ("caudal_fin", 16.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (25, sign * 9, 0))
    fold_spines(dart, 38, 1.5)
    dart.hold("dorsal_fin_2", "rotation", (-13, 0, 0)).hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 8.0 * UNIT - AXIS + 0.45 * abs(curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
