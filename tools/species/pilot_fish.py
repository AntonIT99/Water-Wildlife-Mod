"""Pilot fish (Naucrates ductor): model, texture and animations.

    python tools/species/pilot_fish.py            writes the three asset files
    python tools/species/pilot_fish.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs through the stalk of the tail. Outline and fins are averages of a
museum specimen with spread fins and of living fish exactly from the side: 22.5 % deep, the gill cover ends at
22 %, the second dorsal fin begins at 39 %, the anal fin at 52.5 %, and both end at 75.5 %.

The bands were measured on six living fish, and agree within two per cent: a narrow one behind the eye, which runs
into the dusky crown, five broad ones on the trunk, of which the third goes on in the lobe of the dorsal fin and the
fourth in that of the anal fin, and a blotch on the root of the tail fin. Each lobe of the tail has a
dark patch of its own before the white tip. All joints of the skeleton lie in the pale gaps between them.
Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pilot_fish"
WIDTH, HEIGHT = 512, 256
LENGTH = 5.6
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 80            # texels per unit: a texel is 0.8 mm of fish
EYE_DENSITY = 120
AXIS = 0.87             # height of the axis: the tips of the pelvic fins, the lowest part, end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, -0.90, -3.45, 2.10, -2.30),
    (1.0, 1.15, -4.30, 3.05, -2.50),
    (2.5, 2.75, -5.00, 3.85, -2.85),
    (5.0, 4.50, -5.90, 4.60, -3.45),
    (8.0, 6.35, -7.00, 5.25, -3.50),
    (11.0, 7.60, -7.80, 5.65, -2.80),
    (14.0, 8.75, -8.60, 6.15, -1.90),
    (18.0, 9.90, -9.40, 6.65, -1.10),
    (22.0, 10.75, -9.90, 6.95, -0.60),
    (28.0, 11.65, -10.30, 7.25, -0.10),
    (34.0, 12.10, -10.40, 7.30, 0.20),
    (39.0, 12.10, -10.35, 7.20, 0.30),
    (46.0, 11.60, -10.10, 6.75, 0.30),
    (52.0, 10.60, -9.55, 6.10, 0.25),
    (58.0, 9.15, -8.20, 5.20, 0.20),
    (65.5, 6.75, -5.70, 3.85, 0.10),
    (71.0, 4.85, -3.95, 2.80, 0.00),
    (75.0, 3.40, -2.85, 2.10, 0.00),
    (80.0, 2.15, -2.05, 1.35, 0.00),
    (85.0, 2.20, -2.20, 0.90, 0.00),
])
MOUTH_CORNER = 5.8
JOINTS = (39.0, 65.5, 80.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 18, 36, 52, 72, 90),
    (4.0, 0, 15, 30, 45, 77, 90),
    (10.5, 0, 16, 32, 48, 76, 90),
    (16.0, 0, 19, 38, 56, 74, 90),
])
LOWER = (90, 60, 30, 0)
WIDEST = 5
POINTS = 9
STEP = np.array([0, 0, 0.08, 0.28, 0.44, 0.48, 0.40, 0.18, 0])     # how far the gill cover stands out
GILL = (17.6, 17.6, 18.2, 19.8, 21.3, 21.8, 20.9, 18.2, 15.4)      # its edge, point by point
# The rings of the head sweep, so that the eye lies behind the corner of the mouth and yet on one flat.
UPPER_LIP = (1.3, 1.3, 1.4, 1.7, 2.2, 2.9, 2.9, 2.9, 2.9)
CORNER = (3.4, 3.5, 3.9, 4.6, 5.0, 5.8, 5.8, 5.8, 5.8)
CHEEK = (10.2, 10.3, 10.7, 11.3, 11.2, 11.1, 11.0, 10.6, 10.2)
NAPE = (14.0, 14.1, 14.6, 15.6, 16.2, 16.3, 15.9, 14.6, 13.0)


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
    for i, share in ((WIDEST - 1, 0.25), (WIDEST, 1.0), (WIDEST + 1, 0.15)):
        ring[i, 0] += share * np.interp(ring[i, 2], [69, 78, 84], [0, 0.95, 0.45])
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
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.67, 0.14), (0.33, 0.24), (0, 0.25))]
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
    fork[:, 2] += (1.4, 1.8, 2.6, 3.6, 4.6, 5.0, 4.4, 2.8, 1.4)
    after = section(np.array(GILL) * 0.12 + 30.0 * 0.88)
    return [place(ring) for ring in (
        snout(0.0), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(JOINTS[0]), section(48.0), section(57.0), section(JOINTS[1]), section(73.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 8, 11, 13
EYE = dict(d=8.3, v=0.75, radius=1.80 * UNIT)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (400, 2), "dorsal_2": (2, 146), "anal": (92, 146), "pectoral": (174, 146), "pelvic": (238, 146), "dorsal_1": (294, 146),
          "eye": (350, 146), "jaw": (380, 146), "anal_low": (2, 210), "dorsal_low": (78, 210), "dorsal_low_tail": (166, 210),
          "mouth": (290, 210), "gills": (302, 210)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (28.0, 35.5)
DORSAL_2 = 39.0
DORSAL_LOW = 51.0   # behind the front lobe
ANAL = 52.5
LONG_END = 75.5     # where both long fins end
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline.
DORSAL_RAYS = Profile(("back", "high"), [
    (39.0, 5.6, 5.2), (40.0, 6.0, 6.0), (41.5, 6.0, 6.3), (43.5, 5.4, 5.9), (46.0, 4.6, 4.8), (48.5, 3.8, 3.7), (51.0, 3.2, 2.9), (55.0, 2.7, 2.3),
    (60.0, 2.4, 1.95), (68.0, 2.1, 1.55), (73.5, 2.2, 1.10), (75.5, 2.8, 0.50)])
ANAL_RAYS = Profile(("back", "high"), [
    (52.5, 5.2, 5.0), (53.5, 5.6, 5.8), (55.0, 5.2, 5.6), (57.5, 4.2, 4.2), (60.0, 3.4, 3.0), (65.5, 2.6, 2.0), (71.0, 2.2, 1.50), (73.5, 2.2, 1.05), (75.5, 2.8, 0.50)])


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


def blade(lead, trail, count, columns, pad=0.02):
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
    return Fin(rays, columns, pad=0.02, embed=0.06)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Five tiny spines, each with no more than a scrap of skin behind it: they stand alone.
    lengths, angles = np.array([1.5, 1.9, 1.9, 1.6, 1.2]), np.radians(np.linspace(38, 56, 5))
    dorsal_1 = []
    for d, n, a in zip(np.linspace(*DORSAL_1, 5), lengths, angles):
        for foot, long in ((d, n), (d + 1.3, 0.35)):
            dorsal_1.append(((foot * UNIT, top(foot) * UNIT), ((foot + long * np.sin(a)) * UNIT, (top(foot) + long * np.cos(a)) * UNIT)))
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(80.0, -0.25), (83.0, 3.4), (87.4, 7.4), (92.2, 11.0), (96.4, 13.3), (99.4, 14.0)], [(91.8, -0.25), (92.8, 1.9), (94.9, 4.7), (97.2, 7.7), (99.2, 10.6), (100.0, 13.2)], 17, [0, 4, 9, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.0, 1.2), (3.0, 1.70), (7.6, 1.30), (11.6, -0.40)], [(-1.0, -1.2), (1.8, -2.4), (5.4, -3.1), (9.0, -2.6), (11.4, -1.0)], 13, [0, 4, 8, 12])
    pelvic = blade([(-0.8, 1.1), (4.6, 1.4), (10.0, 0.1)], [(-0.8, -1.3), (2.8, -3.0), (6.6, -3.5), (9.8, -0.8)], 13, [0, 4, 8, 12])
    return {"dorsal_1": Fin(dorsal_1, [0, 4, 9], pad=0.02, embed=0.05), "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_2": long_fin(DORSAL_RAYS, top, DORSAL_2, DORSAL_LOW, 11, [0, 1, 5, 10], 1),
            "dorsal_low": long_fin(DORSAL_RAYS, top, DORSAL_LOW, JOINTS[1], 13, [0, 6, 12], 1),
            "dorsal_low_tail": long_fin(DORSAL_RAYS, top, JOINTS[1], LONG_END, 10, [0, 5, 9], 1),
            "anal": long_fin(ANAL_RAYS, bot, ANAL, JOINTS[1], 12, [0, 1, 5, 11], -1),
            "anal_low": long_fin(ANAL_RAYS, bot, JOINTS[1], LONG_END, 10, [0, 5, 9], -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.85, -1.9, 22.9)
PECTORAL = axes([0.26, -0.10, 0.96], [-0.05, 1, 0])
PELVIC_ORIGIN = at(1.5, -9.9, 25.4)
PELVIC = axes([0.18, -0.50, 0.85], [0.40, -0.80, -0.45])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 30))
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
        sleeve = Loft([(ring - centre) * (narrow, low, 1) + centre - (0, 0, 0.018 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.5):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.006, 0.010, 0.011], [0, 1, 0])
    hind = jaw_ring(7.4, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.05), jaw_ring(2.6), jaw_ring(MOUTH_CORNER, 1.04) - cover, hind], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"),
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_low", "tail")):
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

    rim, dome = circle(EYE_RIM, -0.004), circle(0.72, 0.018)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.22 of these.

TEXEL = 1 / (DENSITY * UNIT)
# Front and hind edge of each dark band, on the middle of the back, on the middle of the flank and on the middle of the belly.
BANDS = [((9.6, 13.4), (11.5, 14.6), (13.4, 16.0)),
         ((19.6, 25.4), (19.6, 25.9), (22.0, 27.4)),
         ((30.0, 36.4), (30.1, 36.6), (32.4, 38.0)),
         ((41.4, 49.6), (41.9, 49.4), (45.0, 50.8)),
         ((54.6, 62.4), (55.0, 62.6), (57.6, 63.4)),
         ((68.0, 77.0), (68.0, 77.0), (68.6, 77.2))]
# A low arch over the pectoral fin, then straight along the axis.
LATERAL = ([22, 25, 30, 36, 44, 52, 60, 68, 78], [4.6, 5.4, 5.9, 5.5, 4.0, 2.4, 1.2, 0.5, 0.0])
WHITE = np.array((250.0, 252.0, 253.0))
DARK = np.array((25.0, 25.0, 40.0))
CROWN = np.array((84.0, 104.0, 138.0))


def bands(d, t):
    """How dark the pattern is at a place, 0 or 1 but for a texel at the edges. `t` leads round the body from the back to the
    belly; the edges leave both middle lines at a right angle, so that the two sides meet without a corner."""
    wobble = 0.35 * (noise(t * 9.0, d * 0.10, 51) - 0.5)
    dark = np.zeros(np.shape(d))
    for back, flank, belly in BANDS:
        upper, lower = np.clip(t / 0.5, 0, 1), np.clip(t / 0.5 - 1, 0, 1)
        front, hind = (back[i] + (flank[i] - back[i]) * upper**2 * (3 - 2 * upper) + (belly[i] - flank[i]) * lower**2 * (3 - 2 * lower) + wobble for i in (0, 1))
        dark = np.maximum(dark, step(-0.5, 0.5, np.minimum(d - front, hind - d) / TEXEL))
    return dark


def paint_skin(mask, attrs):
    """Silver with a sheen of blue, turquoise on the back and white on the belly, under broad blue-black bands. The silver is painted
    lighter than it looks, because the game shows about half of it when a flank faces east or west."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    wander = 0.10 * (noise(d * 0.25, t * 7, 21) - 0.5)
    silver = ramp(np.clip(t + wander, 0, 1), [0.0, 0.14, 0.30, 0.48, 0.70, 1.0],
                  [(142, 172, 190), (166, 197, 212), (202, 224, 238), (228, 238, 250), (246, 249, 253), (252, 252, 251)])
    # lilac and turquoise lights in the silver
    silver = mix(silver, (216, 214, 244), 0.40 * step(0.45, 0.80, noise(d * 0.16 + 7, v * 0.30, 25)) * step(0.20, 0.35, t) * step(0.80, 0.60, t))
    silver = mix(silver, (178, 220, 226), 0.40 * step(0.45, 0.80, noise(d * 0.18, v * 0.34 + 5, 29)) * step(0.55, 0.35, t))
    head = mix(paint_head(d, v, k, ring, t), silver, step(14, 20, d) * step(0.42, 0.30, t))     # no seam between crown and back
    silver = np.where((ring <= GILL_RING)[..., None], head, silver)
    # The dusky blue of the crown runs out on the nape.
    silver = mix(silver, CROWN, 0.75 * step(0.34, 0.10, t + 0.5 * wander) * step(24, 13, d))

    ink = np.broadcast_to(DARK, silver.shape) * (1 + 0.22 * (noise(d * 0.5, v * 0.7, 31) - 0.4))[..., None]
    ink = mix(ink, (46, 50, 76), 0.45 * step(0.42, 0.10, np.abs(t - 0.30)))
    dark = bands(d, t)
    # The first band is weaker where it leaves the crown and on the throat.
    dark = dark * np.where(d < 17.5, np.interp(t, [0.0, 0.14, 0.30, 0.80, 1.0], [0.45, 0.65, 0.95, 0.95, 0.55]), 1.0)
    # The blotch on the root of the tail begins on the flesh.
    dark = np.maximum(dark, step(-0.5, 0.5, (d - 83.0 - 0.05 * v**2) / TEXEL))
    colour = mix(silver, ink, dark)

    # Small scales in slanting rows: a fine glitter, hardly any on the bands.
    glitter = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 23)
    colour = colour * (1 + 0.05 * (glitter - 0.5) * (ring > GILL_RING))[..., None]
    seam = step(1.0, 0.4, np.abs(v - np.interp(d, *LATERAL)) / TEXEL) * step(21.8, 24, d) * step(78, 74, d)
    colour = mix(colour, mix(colour * 0.86, colour + 26, dark), 0.8 * seam)
    # Form, the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.12, 0.45, 0.85, 1.0], [0.96, 1.0, 1.0, 0.99, 0.95])[..., None]
    # the fleshy keel of the stalk: a pale ridge with a shadow below it
    keel = step(71, 77, d) * step(84.5, 82, d)
    colour = mix(colour, np.where((dark > 0.5)[..., None], (84, 90, 112), WHITE), 0.75 * keel * step(0.55, 0.25, np.abs(v)))
    colour = colour * (1 - 0.18 * keel * step(0.65, 0.3, np.abs(v + 0.85)))[..., None]
    # shadow behind the gill cover, and in the pit of the pectoral fin
    colour = colour * (1 - 0.26 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(1.4, 3.0, k) * (k < 7.4))[..., None]
    pit = np.hypot((d - 22.9) / 1.2, (v + 1.9) / 1.4)
    return mix(colour, (30, 32, 46), 0.6 * step(1.15, 0.7, pit) * (ring > GILL_RING + 1))


def paint_head(d, v, k, ring, t):
    """Bare plates: silver with a blue sheen, dusky blue above the eye."""
    sides = step(0.92, 0.82, t)     # on the level throat a height says nothing about the place
    head = ramp(t, [0.0, 0.16, 0.30, 0.44, 0.62, 1.0], [CROWN, (98, 122, 156), (146, 170, 198), (202, 216, 232), (234, 240, 247), (248, 250, 252)])
    head = mix(head, (170, 214, 226), 0.45 * step(0.45, 0.78, noise(d * 0.24 + 2, v * 0.28, 34)) * step(0.65, 0.45, t))
    head = mix(head, (216, 212, 242), 0.45 * step(0.45, 0.80, noise(d * 0.20 + 1, v * 0.30 + 9, 37)) * sides * step(0.35, 0.5, t))
    line = (118, 128, 150)

    # The edge of the preopercle, hidden above in the first band.
    crease, _ = paintkit.polyline_distance(d, v, [(14.9, 3.2), (15.3, 0.0), (15.3, -3.0), (14.9, -5.0)])
    head = mix(head, line, 0.34 * sides * step(1.3, 0.5, crease / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    rim = (ring > GILL_RING - 0.14) * (k > 2.4) * (k < 6.9)
    head = mix(head, WHITE, 0.65 * rim * step(5.0, 3.4, v))
    head = mix(head, line, 0.42 * (np.abs(ring - GILL_RING + 0.20) < 0.05) * (k > 2.0) * (k < 6.9))

    # A dusky ring round the eye, and the streak from it to the snout.
    lid = np.hypot((d - EYE["d"]) / 1.10, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (66, 78, 104), 0.60 * step(1.45, 1.10, lid))
    streak, _ = paintkit.polyline_distance(d, v, [(1.2, -1.0), (3.6, -0.2), (6.4, 0.6)])
    head = mix(head, (92, 108, 140), 0.40 * step(1.1, 0.3, streak))

    # The upper jaw: a narrow pale plate that ends below the front of the eye; below it the cleft of the small mouth.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [0.0, 2.0, 4.0, 6.4], [-1.75, -1.95, -2.35, -2.75])
    under = np.where(d < MOUTH_CORNER, cleft, -4.3)
    plate = np.minimum(np.minimum(over - v, v - under), 6.5 - d)
    head = mix(head, (112, 124, 146), 0.30 * step(-0.60, -0.10, plate) * step(0.6, 1.4, d) * (d < 7.2) * (v > under))
    head = mix(head, ramp(d, [0.0, 2.0, 5.0], [(186, 192, 204), (214, 222, 232), (232, 238, 244)]), 0.90 * step(-0.08, 0.12, plate))
    head = mix(head, (84, 86, 102), 0.80 * (d < MOUTH_CORNER + 0.1) * (v > cleft - 0.4) * step(0.42, 0.20, v - cleft))
    for spot in ((3.7, 1.55), (4.5, 1.95)):    # the paired nostrils before the eye
        head = mix(head, (40, 46, 64), 0.70 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.27))
    return head


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.2, 4.0], [(206, 214, 226), (226, 233, 241), (240, 244, 249), (248, 250, 252)])
    colour = mix(colour, (150, 158, 176), 0.55 * step(2.0, 0.6, d) * (k < 3.0))
    return mix(colour, (96, 100, 114), 0.55 * (k < 1.16))


def paint_eye(attrs):
    """A black pupil with a bright ring in an iris of brass, dark above, and the dusky edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(206, 190, 130), (166, 148, 92), (86, 84, 78)])
    colour = np.where((radius <= 0.70)[..., None], ramp(high, [-0.6, 0.6], [(248, 238, 196), (226, 212, 160)]), colour)
    colour = np.where((radius <= 0.54)[..., None], (8, 9, 15), colour)
    colour = np.where((radius > 0.92)[..., None], ramp(high, [-1.0, 1.0], [(104, 112, 128), (48, 54, 72)]), colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.028)) < 0.0125)[..., None], (244, 247, 250), colour)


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


INK_FIN, CLEAR = (40, 40, 56), (196, 212, 224)


def paint_dorsal_1(m, p, q):
    colour = np.broadcast_to(np.array((64.0, 70.0, 92.0)), m.along.shape + (3,))
    return colour, m.inside & (m.cell % 2 == 0) & (m.along <= 1 - 0.3 * np.clip(m.across, 0, 1))


def paint_long(m, start, end, share, lead=0.0):
    """A stretch of a long fin: the bands of the body go on in it along its rays, between them it is clear with a white edge.
    The tip of a front lobe is white, and so is the foremost ray where `lead` says so."""
    foot = start + (end - start) * m.position + 1.0
    dark = bands(foot, np.full(foot.shape, share))
    along = np.where(m.inside, np.clip(m.along, 0, 1), 0.6)
    colour = mix(ramp(along, [0.0, 0.7, 1.0], [CLEAR, (212, 224, 234), WHITE]), ramp(along, [0.0, 1.0], [(30, 30, 46), INK_FIN]), dark)
    colour = rayed(m, colour, np.where((dark > 0.5)[..., None], (74, 76, 98), (150, 166, 186)), 0.45)
    if lead:
        colour = mix(colour, WHITE, step(-0.5, 0.5, (lead - m.position) / 0.02))
    return colour, along


def paint_dorsal(m, p, q, start, end):
    colour, along = paint_long(m, start, end, 0.0)
    lobe = start == DORSAL_2
    if lobe:    # the whole lobe is dark, as it stands on the third band
        colour = mix(colour, rayed(m, np.broadcast_to(np.array(INK_FIN, float), colour.shape), (74, 76, 98), 0.45), step(0.86, 0.80, m.position))
        colour = mix(colour, WHITE, step(-0.02, 0.02, along - np.interp(m.position, [0.0, 0.30, 0.55, 0.8], [0.74, 0.80, 0.90, 1.05])))
    return colour, ragged(m, 0.06 if lobe else 0.22)


def paint_anal(m, p, q, start, end):
    colour, along = paint_long(m, start, end, 1.0, 0.07 if start == ANAL else 0.0)
    lobe = start == ANAL
    if lobe:
        colour = mix(colour, rayed(m, np.broadcast_to(np.array(INK_FIN, float), colour.shape), (74, 76, 98), 0.45),
                     step(0.13, 0.16, m.position) * step(0.84, 0.80, m.position))
        colour = mix(colour, WHITE, step(-0.02, 0.02, along - np.interp(m.position, [0.0, 0.30, 0.60, 0.8], [0.70, 0.76, 0.86, 0.95])))
    return colour, ragged(m, 0.06 if lobe else 0.22)


def paint_pelvic(m, p, q):
    """Blue-black with a white leading edge and tip."""
    colour = ramp(m.position, [0.0, 0.3, 1.0], [(92, 100, 120), INK_FIN, (34, 34, 50)]) * (1 + 0.20 * lanes(m, 8, 42))[..., None]
    return mix(colour, WHITE, np.maximum(step(0.18, 0.12, m.along), step(0.80, 0.84, m.position))), cut(m)


def paint_caudal(m, p, q):
    """A dark blotch on the root, then a clear stretch, a dark patch across each lobe and the white tip."""
    d, v = p / UNIT, np.abs(q) / UNIT
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(204, 218, 230), (190, 206, 222), (220, 230, 238)]) * (1 + 0.12 * lanes(m, 12, 43))[..., None]
    ink = np.broadcast_to(np.array(INK_FIN, float), colour.shape) * (1 + 0.30 * lanes(m, 12, 44))[..., None]
    fray = 1.4 * (paintkit.cell_random(np.floor(m.along * 24), 0, 45) - 0.5)       # the patches end raggedly on the rays
    blotch = 4.6 * (1 - np.hypot(np.maximum(np.abs(d - 86.8) - 1.2, 0) / 4.6, v / 4.8)) + 0.5 * fray
    blotch = np.where(d < 83.0 + 0.05 * v**2, -1, blotch)
    # distance along the lobe, from the root of the tail out to the tip
    out = (d - 80) * 0.79 + v * 0.61
    patch = np.minimum(out - 13.8 - fray, 20.9 - 0.10 * (d - 95) - out)
    colour = mix(colour, ink, step(-0.5, 0.5, np.maximum(blotch, patch) / TEXEL))
    return mix(colour, WHITE, step(-0.5, 0.5, (out - 20.9 + 0.10 * (d - 95)) / TEXEL)), cut(m)


def paint_pectoral(m, p, q):
    """Short and smoky, darker along the leading edge."""
    colour = ramp(m.position, [0.0, 0.25, 0.7, 1.0], [(66, 72, 94), (98, 106, 128), (134, 144, 164), (164, 174, 190)])
    colour = colour * (1 + 0.16 * lanes(m, 9, 46))[..., None]
    return mix(colour, (48, 52, 70), 0.65 * step(0.22, 0.08, m.along)), cut(m)


def stretch(painter, start, end):
    """The painter of a stretch of a long fin between two places on the body."""
    def paint_stretch(m, p, q):
        # Just outside the outermost rays the fan has no position: such a texel belongs to the ray beside it.
        m.position = np.where(m.inside, m.position, p / UNIT > (start + end) / 2 + 2)
        return painter(m, p, q, start, end)
    return paint_stretch


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": stretch(paint_dorsal, DORSAL_2, DORSAL_LOW), "dorsal_low": stretch(paint_dorsal, DORSAL_LOW, JOINTS[1]),
                "dorsal_low_tail": stretch(paint_dorsal, JOINTS[1], LONG_END), "anal": stretch(paint_anal, ANAL, JOINTS[1]), "anal_low": stretch(paint_anal, JOINTS[1], LONG_END),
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
    for name, plain in (("mouth", (178, 150, 154)), ("gills", (84, 90, 108))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), attrs[..., 0], attrs[..., 1])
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
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, two and a half beats a second at 1.2 lengths a second: head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.4, 20)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.2, 45), ("tail", 7.5, 95), ("caudal_fin", 10.5, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(22, 8 + 1.5 * animkit.sine(phase, 1, 40), 1.6), s))
        swim.hold(f"pelvic_{side}", "rotation", (17, sign * 5, 0))
    fold_spines(swim, 20, 0.4)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.17, 12)
    animkit.yaw_wave(dart, [("body", -1.7, 0), ("rear", 4.8, 40), ("tail", 12.0, 90), ("caudal_fin", 16.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (25, sign * 9, 0))
    fold_spines(dart, 28, 0.9)
    dart.hold("dorsal_fin_2", "rotation", (-9, 0, 0)).hold("anal_fin", "rotation", (9, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 7.3 * UNIT - AXIS + 0.15 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 14, 0.3)
    clips["flop"] = flop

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
