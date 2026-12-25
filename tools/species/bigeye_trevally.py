"""Bigeye trevally (Caranx sexfasciatus): model, two textures and animations.

    python tools/species/bigeye_trevally.py            writes the four asset files
    python tools/species/bigeye_trevally.py --layout   writes a texture that shows the layout instead

An adult of 65 cm total length at real size: 16 units to the block, so 10.4 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs through the stalk of the tail and the straight part of the
lateral line. They are taken from a photograph of a living adult exactly from the side: the body is
under 30 % deep, the forehead rises evenly, the snout is rather pointed and lies well below the axis,
the mouth reaches under the rear edge of the large eye, and the scutes begin below the second dorsal fin.

One model carries two textures: silver adults, and golden young with the dark bars that gave the species
its name. Fin counts are the species' own: VIII + I,19-22 in the dorsal fins, II + I,14-17 in the anal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bigeye_trevally"
TEXTURES = {"adult": NAME, "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
LENGTH = 10.4
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 42            # texels per unit: a texel is 1.5 mm of fish
EYE_DENSITY = 56
AXIS = 1.99             # height of the axis: the pelvic fins, the lowest part, end at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, -4.90, -7.10, 1.00, -6.00),
    (1.0, -3.65, -7.95, 1.60, -6.35),
    (2.5, -2.15, -8.95, 2.25, -6.85),
    (5.0, 0.45, -10.40, 3.10, -7.70),
    (7.5, 2.75, -11.50, 3.80, -8.55),
    (10.0, 4.85, -12.40, 4.40, -9.40),
    (12.5, 6.70, -13.20, 4.90, -8.60),
    (16.0, 8.75, -14.15, 5.50, -6.60),
    (20.0, 10.45, -14.90, 6.05, -4.80),
    (25.0, 12.05, -15.40, 6.45, -3.00),
    (30.0, 13.10, -15.60, 6.60, -1.80),
    (36.0, 13.80, -15.65, 6.55, -0.80),
    (42.5, 13.95, -15.60, 6.20, -0.20),
    (49.0, 12.95, -15.25, 5.50, 0.00),
    (55.0, 11.15, -13.85, 4.60, 0.00),
    (61.0, 8.95, -10.65, 3.60, 0.00),
    (68.0, 5.70, -6.40, 2.40, 0.00),
    (74.5, 2.85, -3.00, 1.55, 0.00),
    (80.5, 1.50, -1.50, 1.05, 0.00),
    (84.0, 1.55, -1.55, 0.85, 0.00),
])
MOUTH_CORNER = 10.4
JOINTS = (49.0, 68.0, 80.5)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 20, 38, 55, 74, 90),
    (2.5, 0, 16, 28, 42, 74, 90),
    (5.6, 0, 12, 20, 29, 75, 90),
    (8.0, 0, 12, 20, 29, 76, 90),
    (13.2, 0, 17, 33, 50, 80, 90),
    (19.0, 0, 20, 39, 57, 76, 90),
    (26.0, 0, 19, 38, 56, 74, 90),
])
LOWER = (90, 67, 45, 23, 0)
WIDEST = 5
POINTS = 10
STEP = np.array([0, 0, 0.10, 0.26, 0.40, 0.46, 0.44, 0.34, 0.16, 0])   # how far the gill cover stands out
GILL = (20.0, 20.0, 19.8, 20.8, 23.0, 24.9, 24.4, 22.4, 19.6, 17.6)    # its edge, point by point
# The rings of the head sweep, so that the eye lies before the corner of the mouth and yet on one flat.
UPPER_LIP = (2.0, 2.0, 2.1, 2.3, 2.7, 3.8, 3.8, 3.8, 3.8, 3.8)
CORNER = (7.6, 7.5, 7.3, 6.7, 5.4, 10.4, 10.4, 10.4, 10.4, 10.4)
CHEEK = (13.6, 13.6, 13.4, 13.2, 13.2, 14.2, 14.2, 14.0, 13.6, 13.4)
NAPE = (16.9, 16.9, 16.8, 17.2, 18.4, 19.6, 19.4, 18.4, 16.8, 15.8)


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
        # The cheeks are flatter than an ellipse, so that the eyes look sideways.
        # Below the widest place the flank is fuller than an ellipse and stands steeper.
        x, rise = (np.sin(angle)**np.interp(d, [13, 19], [0.75, 1.0]), np.cos(angle)) if i <= WIDEST else (np.sin(angle)**0.80, np.cos(angle)**0.92)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    # Towards the tail the scutes of the lateral line stand out as a sharp ridge.
    ring[WIDEST, 0] += np.interp(ring[WIDEST, 2], [50, 62, 74, 80, 84], [0, 0.10, 0.25, 0.32, 0.20])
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
    fork[:, 1] *= 1.12
    fork[:, 2] += (2.0, 2.4, 3.2, 4.2, 5.2, 6.0, 5.0, 3.8, 2.8, 2.0)
    after = section(np.array(GILL) * 0.16 + 30.0 * 0.84)
    return [place(ring) for ring in (
        snout(0.0), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(36.0), section(42.5), section(JOINTS[0]), section(55.0), section(61.0), section(JOINTS[1]), section(74.5), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 10, 13, 15
EYE = dict(d=9.4, v=-2.55, radius=2.85 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.22    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (386, 2), "eye": (62, 212), "mouth": (478, 46), "gills": (488, 46), "pectoral": (382, 86),
          "jaw": (2, 160), "dorsal_2": (62, 160), "anal": (134, 160), "dorsal_1": (206, 160), "pelvic": (286, 160),
          "dorsal_low": (346, 160), "dorsal_low_tail": (422, 160), "anal_low": (346, 200), "anal_low_tail": (422, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (28.0, 42.0)
DORSAL_2 = (44.0, 57.0)
ANAL = (50.5, 61.0)
LOW_END = 78.0   # where both long fins end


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


def low_fin(outline, start, end, count, down):
    """A stretch of the low hind part of the second dorsal or of the anal fin: short rays that lean back."""
    rays = []
    for d in np.linspace(start, end, count):
        n = np.interp(d, [55, 61, 70, LOW_END], [3.3, 2.9, 2.3, 1.5])
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + n * np.array([0.84, 0.36 * down])) * UNIT))
    return Fin(rays, [0, count - 1], pad=0.03, embed=0.09)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Eight weak spines, the third the longest. The fin folds into a groove.
    bases = np.linspace(*DORSAL_1, 8)
    lengths = np.array([3.6, 5.8, 6.2, 5.6, 4.6, 3.5, 2.4, 1.4])
    angles = np.radians(np.linspace(26, 56, 8))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(bases, lengths, angles)]
    dorsal_2 = blade([(44.0, 13.2), (47.6, 16.2), (51.2, 18.4), (54.8, 19.7), (58.2, 20.0)], [(57.0, 10.0), (54.9, 12.9), (54.7, 15.6), (55.9, 18.0), (58.3, 19.7)], 13, [0, 4, 8, 12])
    anal = blade([(50.0, -14.7), (54.6, -16.5), (59.4, -17.7), (64.2, -18.2)], [(61.2, -9.9), (60.2, -12.8), (61.2, -15.4), (64.4, -17.9)], 13, [0, 4, 8, 12])
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(80.8, -0.25), (83.6, 2.9), (87.4, 6.7), (91.8, 10.7), (96.2, 14.2), (99.7, 16.7)], [(90.2, -0.25), (91.7, 2.2), (93.8, 5.2), (96.5, 9.6), (98.9, 13.8), (100.0, 16.3)], 17, [0, 4, 10, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.3, 1.4), (2.6, 2.7), (7.6, 3.7), (13.6, 3.7), (20.0, 2.3), (27.0, -0.8)], [(-1.3, -1.4), (2.6, -2.1), (6.4, -1.7), (12.4, 0.1), (19.2, 0.4), (26.8, -1.1)], 17, [0, 3, 7, 11, 16])
    pelvic = blade([(-0.6, 1.1), (4.8, 1.0), (10.6, 0.0)], [(-0.6, -1.0), (3.6, -2.5), (10.4, -0.4)], 9, [0, 4, 8])
    return {"dorsal_1": Fin(dorsal_1, [0, 2, 4, 7], pad=0.04, embed=0.12), "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_low": low_fin(top, 56.0, JOINTS[1], 10, 1), "dorsal_low_tail": low_fin(top, JOINTS[1], LOW_END, 8, 1),
            "anal_low": low_fin(bot, 60.0, JOINTS[1], 7, -1), "anal_low_tail": low_fin(bot, JOINTS[1], LOW_END, 8, -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(6.65, -5.4, 26.2)
PECTORAL = axes([0.16, 0.06, 0.98], [-0.10, 1, 0])
PELVIC_ORIGIN = at(1.7, -15.0, 27.0)
PELVIC = axes([0.14, -0.34, 0.93], [0.45, -0.80, -0.3])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 36))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.4))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1[0])), DORSAL_1[0]))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(DORSAL_2[0])), DORSAL_2[0]))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL[0])), ANAL[0]))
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 9]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It is hardly narrower than the skin where the joint bends little, so that it takes the same light.
    for index, mesh, narrow, low in ((FIRST_REAR, rear, 0.945, 0.975), (FIRST_TAIL, tail, 0.90, 0.95), (FIRST_CAUDAL, caudal, 0.88, 0.94)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, low, 1) + centre - (0, 0, 0.03 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, wide=1.0, tongue=0.5):
        edge, *below = section(d, wide)[WIDEST:]
        ring = rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
        return place(ring)
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.010, 0.016, 0.020, 0.022], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.04), jaw_ring(3.6), jaw_ring(MOUTH_CORNER, 1.04) - cover, jaw_ring(12.0, 0.965) - 0.5 * cover], DENSITY, anchor=1)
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
                       ("dorsal_low", "rear"), ("dorsal_low_tail", "tail"), ("anal_low", "rear"), ("anal_low_tail", "tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    # A sheet has one normal: the pectoral fins take the light from above when they are spread, the pelvic fins hang in the shade.
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (-1, 0, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (0.5, -1, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_low", "dorsal_low_tail", "anal_low", "anal_low_tail"), without=("jaw",), tolerance=0.0125)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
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

    foot, rim, dome = circle(SOCKET, -0.05), circle(EYE_RIM, 0.035), circle(0.66, 0.070)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.09)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.23 of these. `form` is "adult" or "young".

TEXEL = 1 / (DENSITY * UNIT)
# A low arch over the pectoral fin, then straight along the axis from below the second dorsal fin.
LATERAL = ([20.5, 23, 26, 30, 34, 38, 41, 44, 47, 49, 85], [2.4, 3.6, 4.6, 5.3, 5.4, 4.7, 3.6, 2.0, 0.5, 0.0, 0.0])
WHITE = np.array((255.0, 255.0, 255.0))
# The dark bars of the young: place, half width, how far they lean back towards the belly, lower end, strength.
BARS = ((28.0, 2.5, 0.05, -7.5, 0.95), (39.0, 2.7, 0.00, -8.5, 1.0), (50.0, 2.7, -0.05, -8.0, 1.0), (61.0, 2.5, -0.08, -6.5, 1.0), (71.0, 2.0, -0.10, -4.5, 0.95))


def girth_at(ring):
    """Half the girth of the body in per cent, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def scutes(d, v):
    """The bony plates along the straight part of the lateral line: how far a texel lies on the row, 0..1,
    and the dark gap between two plates, 0..1. They grow towards the stalk of the tail."""
    half = np.interp(d, [47, 52, 60, 68, 76, 84], [0.22, 0.38, 0.55, 0.74, 0.82, 0.55])
    off = np.abs(v - np.interp(d, *LATERAL))
    row = np.clip((half - off) / TEXEL + 0.6, 0, 1) * step(46.5, 50, d) * step(85.5, 83.5, d)
    share = (d / (5 * TEXEL)) % 1.0
    return row, share < 0.40, off / half


def silver(d, v, belly, s):
    """Adults: bright silver under a blue-green to olive back. The flank is painted almost white, because
    the game shows about half of it when it faces east or west; painted as seen it would turn to dull grey."""
    colour = ramp(belly, [0.0, 0.16, 0.38, 0.52, 0.64, 0.76, 0.88, 1.0],
                  [(248, 252, 255), (246, 252, 255), (242, 251, 255), (230, 243, 250), (202, 223, 231), (152, 181, 188), (100, 130, 135), (68, 92, 94)])
    # the sheen plays into blue in front, into pink low on the flank and into pale olive above
    colour = mix(colour, (204, 230, 246), 0.40 * step(0.42, 0.78, noise(d * 0.13, s * 0.20, 9)) * step(0.80, 0.55, belly))
    colour = mix(colour, (254, 240, 248), 0.28 * step(0.42, 0.78, noise(d * 0.11 + 5, s * 0.22, 10)) * step(0.50, 0.36, belly))
    return mix(colour, (178, 190, 158), 0.34 * step(18, 28, d) * step(0.45, 0.80, noise(d * 0.12 + 9, s * 0.24, 14)) * step(0.60, 0.74, belly))


def golden(d, v, belly, s):
    """Young: golden above, silver with a breath of yellow below."""
    colour = ramp(belly, [0.0, 0.18, 0.36, 0.52, 0.70, 0.86, 1.0],
                  [(254, 253, 244), (252, 251, 236), (249, 246, 214), (244, 236, 172), (228, 214, 126), (186, 174, 92), (132, 128, 70)])
    return mix(colour, (232, 244, 236), 0.35 * step(0.45, 0.80, noise(d * 0.12, s * 0.20, 9)) * step(0.62, 0.40, belly))


def bars(d, v):
    """The dark upright bars of a young one, 0..1, with edges that waver a little and a lower end that fades."""
    dark = np.zeros(d.shape)
    for place, half, lean, low, strength in BARS:
        off = np.abs(d - place - lean * (v - 4) + 0.9 * (noise(d * 0.2 + place, v * 0.35, 31) - 0.5))
        wide = half * np.interp(v, [low, 4, 12], [0.62, 1.0, 1.05])
        dark = np.maximum(dark, strength * np.clip((wide - off) / 0.8 + 0.5, 0, 1) * step(low - 1.5, low + 5.5, v))
    return np.maximum(dark, 0.80 * step(75.5, 77.5, d) * step(85.5, 83.0, d))


def paint_skin(form, mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * girth_at(ring)
    young = form == "young"
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    belly = belly + (0.05 * (noise(d * 0.35, v * 0.4, 11) - 0.5) + 0.03 * (noise(d * 1.0, v * 1.0, 12) - 0.5)) * step(10, 20, d)
    colour = golden(d, v, belly, s) if young else silver(d, v, belly, s)
    line = np.interp(d, *LATERAL)

    # Small scales in slanting rows: a fine glitter.
    glitter = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 3)
    rows = paintkit.cell_random((xs - ys) // 3, (xs + ys) // 3, 4)
    flank = step(0.22, 0.45, belly) * step(1.0, 0.85, belly)
    colour *= (1 + 0.035 * (glitter - 0.5) + 0.045 * (rows - 0.5) * flank)[..., None]
    if young:
        colour = mix(colour, (64, 60, 42), 0.80 * bars(d, v))

    # The lateral line: a fine seam in its arch, then the row of scutes to the tail.
    seam = step(1.0, 0.4, np.abs(v - line) / TEXEL) * step(21, 23, d) * step(50, 47, d)
    colour = mix(colour, (236, 230, 176) if young else (134, 156, 164), 0.50 * seam)
    row, gap, across = scutes(d, v)
    if young:
        colour = mix(colour, np.where(gap[..., None], (170, 158, 100), (232, 222, 158)), 0.40 * row * (1 - 0.9 * bars(d, v)))
    else:
        # From a distance the scutes are one dark line; close by, paler shields stand in it.
        shield = np.where((gap | (across > 0.75))[..., None], (48, 61, 71), (82, 99, 110))
        colour = mix(colour, (150, 168, 178), 0.45 * step(50, 58, d) * step(85, 83, d) * step(2.3, 1.0, across))
        colour = mix(colour, shield, 0.92 * row)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.95, 0.99, 1.0, 1.02, 1.03, 0.97])[..., None]
    # shadow behind the gill cover, and the pit of the pectoral fin
    colour *= (1 - 0.22 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 8.3))[..., None]
    pit = np.hypot((d - 26.2) / 1.4, (v + 4.9) / 1.0)
    colour = mix(colour, (120, 112, 74) if young else (92, 104, 118), 0.70 * step(1.15, 0.75, pit) * (ring > GILL_RING + 1))
    # the dark line along the base of the second dorsal fin, and a faint one along the anal fin
    colour = mix(colour, (92, 88, 48) if young else (40, 54, 58), 0.65 * step(1.3, 0.5, top(d) - v) * step(43, 47, d) * step(79, 75, d))
    colour = mix(colour, (206, 200, 150) if young else (164, 180, 190), 0.40 * step(1.1, 0.4, v - bot(d)) * step(50, 54, d) * step(79, 75, d))
    # the flesh of the stalk fades into the root of the tail fin
    colour = mix(colour, (208, 190, 100) if young else (128, 146, 150), 0.90 * step(82.0, 85.0, d))
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(form, d, v, k, ring, t, belly, glitter), colour)

    # The black spot at the upper corner of the gill cover, smaller than the pupil, lies across its edge.
    spot = np.hypot((d - 21.0) / 0.80, (v - 2.5) / 0.66)
    return mix(colour, (26, 30, 36), (0.75 if young else 0.95) * step(1.25, 0.85, spot))


def paint_head(form, d, v, k, ring, t, belly, glitter):
    """Bare smooth plates: an olive forehead over bright cheeks."""
    young = form == "young"
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    if young:
        head = ramp(belly, [0.0, 0.20, 0.42, 0.60, 0.80, 1.0], [(253, 252, 244), (250, 250, 236), (244, 243, 214), (232, 224, 160), (188, 178, 104), (136, 132, 76)])
        # the first bar runs from the nape down to the eye
        slant = np.abs(d - 13.4 - 0.55 * (v - 2.5))
        head = mix(head, (70, 66, 46), 0.62 * step(2.4, 1.5, slant) * step(-2.5, 1.0, v))
    else:
        head = ramp(belly, [0.0, 0.18, 0.40, 0.56, 0.68, 0.82, 1.0],
                    [(248, 252, 255), (246, 252, 255), (240, 250, 255), (226, 240, 248), (184, 206, 213), (120, 147, 152), (68, 92, 94)])
        head = mix(head, (204, 230, 244), 0.45 * step(0.45, 0.78, noise(d * 0.22 + 2, v * 0.24, 4)) * step(7, 11, d) * sides * step(0.80, 0.65, belly))
        head = mix(head, (252, 238, 246), 0.28 * step(0.48, 0.80, noise(d * 0.18 + 1, v * 0.28 + 9, 7)) * sides * step(0.55, 0.40, belly))
    line = (150, 142, 98) if young else (126, 146, 160)

    # The groove of the preopercle, bent forward below, and the seams of the gill cover behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(16.6, 1.6), (18.0, -1.0), (18.6, -4.4), (18.2, -7.6), (16.6, -10.2), (13.6, -11.6)])
    head *= (1 - 0.07 * sides * step(1.6, 0.2, crease))[..., None]
    head = mix(head, line, 0.55 * sides * step(1.1, 0.5, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(17.5, 1.6), (18.9, -1.0), (19.5, -4.4), (19.1, -7.6)])
    head = mix(head, WHITE, 0.45 * sides * step(1.4, 0.5, rise / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line
    head = mix(head, (254, 254, 255), 0.70 * (ring > GILL_RING - 0.15) * (v < 1.7) * (k < 8.5))
    head = mix(head, line, 0.40 * (np.abs(ring - GILL_RING + 0.20) < 0.05) * (k > 2.4) * (k < 8.0))

    # The snout is dusky before the eye.
    head = mix(head, (176, 168, 112) if young else (138, 158, 166), 0.50 * step(6.0, 3.0, d) * step(-6.4, -3.4, v))
    head = mix(head, line, 0.65 * step(1.6, 0.4, d))
    # The fatty eyelid: a glassy oval round the eye, longer before and behind it than above and below.
    lid = np.hypot((d - EYE["d"]) / 1.22, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (214, 208, 160) if young else (190, 206, 214), 0.55 * step(1.52, 1.22, lid))

    # The mouth: a pale upper lip that widens into the plate under the rear edge of the eye, and the dark cleft below it.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [0.0, 2.0, 5.0, 9.0, 11.2, 12.2], [-4.95, -5.70, -6.65, -7.60, -8.25, -9.30])     # upper edge of lip and plate
    under = np.interp(d, [0.0, MOUTH_CORNER, 11.4, 12.2], [-14.0, -14.0, -11.40, -10.40])
    under = np.where(d < MOUTH_CORNER, cleft, under)
    plate = np.where(d < 12.2, np.minimum(over - v, v - under), -9.0)
    head = mix(head, line, 0.34 * step(-0.50, -0.15, plate) * step(0.8, 1.6, d) * (d < 12.5) * (v > cleft - 2.0) * sides)
    head = mix(head, (250, 248, 226) if young else (244, 251, 255), 0.85 * step(-0.10, 0.12, plate) * sides)
    head = mix(head, (110, 100, 80) if young else (72, 82, 96), 0.85 * (d < MOUTH_CORNER + 0.2) * (v > cleft - 0.5) * (v < cleft + 0.30))
    for spot in ((4.6, -1.75), (5.3, -1.25)):    # the paired nostrils, high before the eye
        head = mix(head, (92, 86, 56) if young else (66, 82, 92), 0.70 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.30))
    return head * (1 + 0.02 * (glitter - 0.5))[..., None]


def paint_jaw(form, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    if form == "young":
        colour = ramp(k, [1.0, 2.0, 5.0], [(236, 230, 190), (248, 246, 226), (253, 252, 244)])
        fold, lip_line = (196, 186, 136), (120, 112, 86)
    else:
        colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 5.0], [(214, 226, 234), (230, 239, 245), (240, 247, 251), (246, 252, 255), (248, 252, 255)])
        fold, lip_line = (152, 170, 182), (86, 96, 110)
    colour = mix(colour, fold, 0.45 * (np.abs(k - 1.62) < 0.12) * step(1.6, 3.0, d) * step(10.0, 7.0, d))    # fold under the lower lip
    colour = mix(colour, fold, 0.60 * step(1.8, 0.4, d))
    return mix(colour, lip_line, 0.55 * (k < 1.14))


def paint_eye(form, attrs):
    """Large: a black pupil with a thin bright ring, a silver-brown iris dark above, and the glassy lid round it."""
    a, b = attrs[..., 0], attrs[..., 1]
    young = form == "young"
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = [(236, 222, 150), (214, 190, 104), (146, 126, 66)] if young else [(230, 228, 218), (190, 182, 174), (124, 118, 118)]
    colour = ramp(high, [-0.8, 0.0, 0.8], iris)
    colour = np.where((radius <= 0.66)[..., None], ramp(high, [-0.6, 0.6], [(252, 246, 214), (232, 222, 180)]), colour)
    colour = np.where((radius <= 0.55)[..., None], (8, 10, 15), colour)
    colour = np.where((radius > 0.92)[..., None], (168, 152, 96) if young else (132, 146, 158), colour)
    rim = [(246, 242, 210), (232, 224, 172), (176, 166, 104)] if young else [(248, 252, 255), (228, 240, 246), (176, 196, 204)]
    colour = np.where((radius > 1.07)[..., None], ramp(high, [-1.2, 0.0, 1.2], rim), colour)
    return np.where((np.maximum(np.abs(a + 0.062), np.abs(b - 0.066)) < 0.030)[..., None], (246, 249, 252), colour)


def lanes(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(form, m):
    """Eight weak spines with a dusky membrane, notched between them; on the young the spines are yellow."""
    young = form == "young"
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(150, 152, 84), (128, 140, 104), (92, 106, 92)] if young else [(108, 126, 132), (124, 142, 150), (98, 114, 122)])
    colour = mix(colour, (242, 232, 128) if young else (206, 218, 222), 0.70 * step(0.85, 0.35, m.ray / (TEXEL * UNIT)))
    dip = 0.16 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


def paint_sickle(form, m, below):
    """The high front lobes: that of the second dorsal fin dark with a white tip, that of the anal fin pale with a white one."""
    young = form == "young"
    if below:
        stops = [(228, 210, 96), (232, 214, 92), (240, 226, 128)] if young else [(212, 222, 226), (216, 224, 222), (228, 233, 230)]
    else:
        stops = [(150, 146, 76), (104, 106, 62), (62, 66, 50)] if young else [(122, 138, 128), (94, 108, 100), (60, 70, 70)]
    colour = ramp(m.position, [0.0, 0.40, 0.80], stops)
    if below:
        colour = mix(colour, (253, 253, 252), 0.75 * step(0.20, 0.06, m.along))
    else:
        colour = mix(colour, (44, 46, 34) if young else (30, 38, 42), 0.50 * step(0.22, 0.05, m.along))
    colour = colour * (1 + 0.14 * lanes(m, 9, 41) * step(1.0, 0.7, m.position))[..., None]
    return np.where((m.position > (0.84 if below else 0.82))[..., None], (254, 254, 255), colour), cut(m)


def paint_low(form, m, below):
    """The low hind part of the long fins, ragged by the tips of its rays."""
    young = form == "young"
    if below:
        inner, outer = ((226, 212, 122), (246, 240, 196)) if young else ((186, 202, 208), (226, 234, 238))
    else:
        inner, outer = ((104, 102, 56), (176, 168, 96)) if young else ((70, 88, 90), (134, 154, 154))
    colour = ramp(m.along, [0.15, 1.0], [inner, outer])
    colour = mix(colour, outer, 0.35 * step(0.85, 0.35, m.ray / (TEXEL * UNIT)))
    return colour, m.inside & (m.along <= 1 - 0.36 * np.clip(m.across, 0, 1))


def paint_pelvic(form, m):
    """Whitish, on the young with some yellow."""
    stops = [(250, 244, 200), (244, 232, 156), (252, 250, 236)] if form == "young" else [(252, 253, 254), (236, 241, 244), (246, 248, 250)]
    return ramp(m.position, [0.0, 0.5, 1.0], stops) * (1 + 0.10 * lanes(m, 6, 42))[..., None], cut(m)


def paint_caudal(form, m):
    """Dusky with a tinge of yellow, a blackish hind margin and darker tips, and fine rays running out into the lobes."""
    young = form == "young"
    tones = [(196, 180, 84), (236, 220, 118), (240, 228, 140), (222, 206, 108), (134, 126, 66)] if young else [(130, 148, 150), (188, 201, 190), (208, 216, 192), (178, 190, 176), (54, 64, 70)]
    colour = ramp(m.along, [0.0, 0.16, 0.50, 0.84, 0.97], tones)
    colour = mix(colour, (150, 138, 70) if young else (150, 170, 178), 0.55 * step(0.26, 0.05, m.position))
    colour = mix(colour, (150, 140, 76) if young else (62, 74, 80), 0.60 * step(0.66, 1.0, m.position))
    return colour * (1 + 0.14 * lanes(m, 12, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(form, m):
    """A long clear sickle, darker along the leading edge."""
    if form == "young":
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(206, 188, 86), (236, 222, 124), (246, 238, 168), (250, 246, 200)])
    else:
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(130, 150, 158), (184, 200, 206), (210, 221, 223), (228, 236, 237)])
        colour = mix(colour, (228, 226, 190), 0.25 * step(0.1, 0.4, m.position))     # a hint of yellow, as in life
    return colour * (1 + 0.12 * lanes(m, 8, 44))[..., None], cut(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": lambda form, m: paint_sickle(form, m, False), "anal": lambda form, m: paint_sickle(form, m, True),
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral,
                "dorsal_low": lambda form, m: paint_low(form, m, False), "dorsal_low_tail": lambda form, m: paint_low(form, m, False),
                "anal_low": lambda form, m: paint_low(form, m, True), "anal_low_tail": lambda form, m: paint_low(form, m, True)}
PLAIN = {"adult": (("mouth", (176, 142, 146)), ("gills", (112, 122, 134))),
         "young": (("mouth", (178, 144, 140)), ("gills", (120, 114, 84)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(form, skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(form, attrs)[mask]
        alpha |= mask
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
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


PRESSED = axes([0.04, -0.03, 1.0], [0.02, 1, 0])


def fold_spines(clip, degrees, sink):
    """Lays the first dorsal fin back about its front base and lets it sink into the groove of the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink * UNIT, 0))


def animations():
    clips = {}

    # Milling in the school: slow beats of the tail, balancing on the spread pectoral fins, the spines half raised.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 1.4, 45), ("tail", 4.2, 95), ("caudal_fin", 7.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(30 + 6 * animkit.sine(phase, 1, l), 14 + 5 * animkit.sine(phase, 1, l + 80), 2.0), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-7 + 5 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 1.5 beats a second: head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.67, 22)
    animkit.yaw_wave(swim, [("body", -0.7, 0), ("rear", 2.4, 45), ("tail", 7.5, 95), ("caudal_fin", 10.5, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(19, 7 + 1.5 * animkit.sine(phase, 1, 40), 3.0), s))
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 5, 0))
    fold_spines(swim, 34, 1.5)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.17, 12)
    animkit.yaw_wave(dart, [("body", -1.8, 0), ("rear", 5.5, 45), ("tail", 13.0, 95), ("caudal_fin", 16.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 8, 0))
    fold_spines(dart, 38, 2.0)
    dart.hold("dorsal_fin_2", "rotation", (-12, 0, 0)).hold("anal_fin", "rotation", (9, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 6.9 * UNIT - AXIS + 0.35 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 12, 0.3)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (27, 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
