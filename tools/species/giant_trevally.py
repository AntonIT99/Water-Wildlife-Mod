"""Giant trevally (Caranx ignobilis): model, two textures and animations.

    python tools/species/giant_trevally.py            writes the four asset files
    python tools/species/giant_trevally.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the
line through the tips of the tail. All measures below are per cent of that length: `d` behind the tip
of the snout, `v` above the axis, which runs through the stalk of the tail and the straight part of the
lateral line. They are taken from photographs of living fish exactly from the side: the body is 29 %
deep and half of that wide, the gill cover ends at 25 %, the second dorsal fin begins at 46 %, the anal
fin at 51 %. The snout lies below the axis, because the forehead is far steeper than the throat.

One model carries two textures: females and young are silver, large males charcoal to black. Fin counts
are the species' own: VIII + I,18-21 in the dorsal fins, II + I,15-17 in the anal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "giant_trevally"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 512
LENGTH = 16.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 34            # texels per unit: a texel is 1.8 mm of fish
EYE_DENSITY = 48
AXIS = 3.26             # height of the axis: the anal fin, the lowest part, ends at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, -0.80, -3.60, 1.10, -2.60),
    (1.0, 1.95, -5.00, 1.85, -2.85),
    (2.0, 4.30, -5.85, 2.50, -3.15),
    (3.6, 7.10, -6.80, 3.35, -3.60),
    (5.2, 9.15, -7.55, 4.05, -4.10),
    (7.0, 10.85, -8.20, 4.70, -4.60),
    (8.8, 12.10, -8.75, 5.20, -5.00),
    (11.2, 13.40, -9.35, 5.80, -4.40),
    (15.8, 15.05, -10.15, 6.60, -2.60),
    (20.5, 16.00, -10.70, 7.10, -0.60),
    (25.0, 16.55, -11.10, 7.35, 0.60),
    (30.5, 16.80, -11.50, 7.45, 1.20),
    (37.0, 16.55, -11.95, 7.30, 1.40),
    (43.5, 15.65, -12.40, 6.85, 1.30),
    (50.0, 13.95, -12.45, 6.05, 1.10),
    (53.5, 12.70, -11.70, 5.50, 0.95),
    (57.0, 11.25, -10.50, 4.85, 0.80),
    (63.5, 8.15, -7.85, 3.70, 0.50),
    (70.0, 5.15, -5.05, 2.55, 0.30),
    (77.0, 2.55, -2.45, 1.65, 0.05),
    (82.0, 1.40, -1.40, 1.20, 0.00),
    (85.0, 1.45, -1.45, 1.00, 0.00),
])
MOUTH_CORNER = 8.8
JOINTS = (50.0, 70.0, 82.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 3 and 4 frame the flat that carries the eye.
UPPER = Profile(("a0", "a1", "a2", "a3", "a4", "a5"), [
    (0.0, 0, 20, 39, 57, 74, 90),
    (2.0, 0, 17, 32, 47, 70, 90),
    (5.2, 0, 13, 23, 32, 68, 90),
    (11.2, 0, 19, 35, 49, 73, 90),
    (18.0, 0, 20, 39, 57, 74, 90),
])
LOWER = (90, 70, 51, 33, 16, 0)
WIDEST = 5
POINTS = 11
STEP = np.array([0, 0, 0.05, 0.24, 0.40, 0.46, 0.45, 0.38, 0.24, 0.08, 0])   # how far the gill cover stands out
GILL = (20.0, 20.0, 20.4, 21.8, 23.9, 25.0, 24.7, 23.2, 20.6, 17.8, 16.2)    # its edge, point by point
# The rings of the head sweep, so that the eye lies in front of the corner of the mouth and yet on one flat.
UPPER_LIP = (1.7, 1.7, 1.8, 2.1, 2.8, 3.6, 3.6, 3.6, 3.6, 3.6, 3.6)
CORNER = (4.0, 4.1, 4.5, 5.2, 5.5, 8.8, 8.8, 8.8, 8.8, 8.8, 8.8)
CHEEK = (8.6, 8.8, 9.8, 11.2, 11.4, 12.6, 12.8, 12.8, 12.7, 12.5, 12.4)
NAPE = (13.8, 13.9, 14.6, 16.0, 17.2, 18.2, 18.2, 17.7, 16.6, 15.2, 14.4)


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
        # Below the widest place the flank is fuller than an ellipse and stands steeper.
        x, rise = (np.sin(angle), np.cos(angle)) if i <= WIDEST else (np.sin(angle)**0.80, np.cos(angle)**0.92)
        points.append((w * x, middle + (end - middle) * rise, d))
    ring = np.array(points)
    # Towards the tail the scutes of the lateral line stand out as a sharp ridge.
    ring[WIDEST, 0] += np.interp(ring[WIDEST, 2], [54, 66, 77, 82, 85], [0, 0.25, 0.50, 0.55, 0.30])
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
    ring[WIDEST + 1:] = [(share * w, m + rise * min(1.0, 0.2 + d), d) for share, rise in ((0.8, 0.10), (0.6, 0.17), (0.4, 0.22), (0.2, 0.25), (0, 0.25))]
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
    fork[:, 2] += (2.0, 2.4, 3.2, 4.2, 5.4, 6.4, 5.6, 4.6, 3.6, 2.6, 2.0)
    after = section(np.array(GILL) * 0.16 + 30.5 * 0.84)
    return [place(ring) for ring in (
        snout(0.0), snout(UPPER_LIP), section(CORNER), section(CHEEK), section(NAPE), gill, shoulder, after,
        section(37.0), section(43.5), section(JOINTS[0]), section(53.5), section(57.0), section(63.5), section(JOINTS[1]), section(77.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 10, 14, 16
EYE = dict(d=8.35, v=3.75, radius=2.05 * UNIT)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.24    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 204), "pectoral": (106, 204), "dorsal_2": (106, 258), "anal": (200, 258), "dorsal_1": (276, 258), "pelvic": (376, 258),
          "dorsal_low": (106, 332), "dorsal_low_tail": (200, 332), "anal_low": (274, 332), "anal_low_tail": (350, 332),
          "eye": (290, 204), "jaw": (440, 188), "mouth": (420, 204), "gills": (430, 204)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = (29.0, 43.5)
DORSAL_2 = (46.2, 57.5)
ANAL = (51.2, 61.0)
LOW_END = 79.5   # where both long fins end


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
        n = np.interp(d, [57, 62, 70, 77, LOW_END], [3.1, 2.5, 2.0, 1.6, 1.3])
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + n * np.array([0.80, 0.42 * down])) * UNIT))
    return Fin(rays, [0, count - 1], pad=0.05, embed=0.14)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # Eight weak spines, the third the longest. The fin folds into a groove.
    bases = np.linspace(*DORSAL_1, 8)
    lengths = np.array([3.2, 5.2, 5.6, 5.0, 4.1, 3.1, 2.1, 1.2])
    angles = np.radians(np.linspace(30, 56, 8))
    dorsal_1 = [((d * UNIT, top(d) * UNIT), ((d + n * np.sin(a)) * UNIT, (top(d) + n * np.cos(a)) * UNIT)) for d, n, a in zip(bases, lengths, angles)]
    dorsal_2 = blade([(46.2, 14.4), (49.6, 17.4), (53.6, 19.7), (57.6, 21.0), (61.4, 21.3)], [(58.6, 10.2), (57.0, 13.4), (57.2, 16.4), (58.8, 19.0), (61.6, 20.9)], 13, [0, 3, 6, 9, 12])
    anal = blade([(51.0, -12.1), (54.6, -15.4), (58.6, -18.1), (62.9, -20.0)], [(62.4, -8.0), (60.6, -11.6), (60.8, -15.4), (63.1, -19.7)], 13, [0, 3, 6, 9, 12])
    # One lobe of the forked tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(82.6, -0.25), (85.1, 2.8), (88.4, 6.9), (92.3, 11.2), (96.3, 14.8), (99.7, 17.0)], [(91.6, -0.25), (92.8, 2.6), (94.8, 6.5), (97.0, 10.5), (99.0, 14.2), (100.0, 16.6)], 17, [0, 3, 7, 11, 16])
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.4, 1.3), (2.5, 2.0), (8.0, 2.6), (15.0, 2.2), (22.0, 0.5), (30.0, -2.9)], [(-1.4, -1.5), (2.6, -2.5), (6.6, -2.5), (13.4, -1.2), (21.0, -1.5), (29.8, -3.2)], 17, [0, 3, 7, 11, 16])
    pelvic = blade([(-0.6, 1.1), (4.5, 1.1), (10.0, 0.1)], [(-0.6, -1.0), (3.4, -2.5), (9.8, -0.4)], 9, [0, 4, 8])
    return {"dorsal_1": Fin(dorsal_1, [0, 2, 4, 7], pad=0.06, embed=0.16), "dorsal_2": dorsal_2, "anal": anal, "caudal": caudal, "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_low": low_fin(top, 57.2, JOINTS[1], 9, 1), "dorsal_low_tail": low_fin(top, JOINTS[1], LOW_END, 7, 1),
            "anal_low": low_fin(bot, 60.6, JOINTS[1], 7, -1), "anal_low_tail": low_fin(bot, JOINTS[1], LOW_END, 7, -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(7.30, -1.9, 26.2)
PECTORAL = axes([0.17, -0.02, 0.98], [-0.05, 1, 0])
PELVIC_ORIGIN = at(1.9, -10.3, 26.6)
PELVIC = axes([0.16, -0.46, 0.87], [0.45, -0.80, -0.4])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 38))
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 10]):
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
    cover = np.outer([0, 0, 0.012, 0.020, 0.026, 0.030, 0.032], [0, 1, 0])
    chin = Loft([jaw_ring(0.0, 0.94, tongue=0.05), jaw_ring(3.6), jaw_ring(MOUTH_CORNER, 1.04) - cover, jaw_ring(10.4, 0.965) - 0.5 * cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6]):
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "dorsal_low", "dorsal_low_tail", "anal_low", "anal_low_tail"), without=("jaw",), tolerance=0.0105)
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
# turned back into per cent of the length. A texel is about 0.18 of these. `form` is "female" or "male".

TEXEL = 1 / (DENSITY * UNIT)
# High arch over the pectoral fin, then straight along the axis from below the second dorsal fin.
LATERAL = ([22.0, 24.5, 28, 33, 38, 43, 47, 51, 55, 60, 85], [8.4, 9.7, 10.4, 10.3, 9.0, 6.6, 4.3, 2.3, 1.1, 0.7, 0.0])
WHITE = np.array((255.0, 255.0, 255.0))


def girth_at(ring):
    """Half the girth of the body in per cent, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def dots(d, v, density, seed):
    """Small black dots, 0..1, one at most in every cell; `density` is the chance of a cell to hold one."""
    wide, high = 1.45, 1.25
    ci, cj = np.floor(d / wide), np.floor(v / high)
    best = np.zeros(d.shape)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = ci + di, cj + dj
            x = (i + 0.15 + 0.7 * paintkit.cell_random(i, j, seed)) * wide
            y = (j + 0.15 + 0.7 * paintkit.cell_random(i, j, seed + 1)) * high
            size = 0.13 + 0.20 * paintkit.cell_random(i, j, seed + 2)
            lean = 0.5 * (d - x)
            far = np.hypot((d - x) * 1.25, (v - y - lean) * 0.85)
            best = np.maximum(best, np.clip((size - far) / TEXEL + 0.55, 0, 1) * (paintkit.cell_random(i, j, seed + 3) < density))
    return best


def streaks(d, v, seed):
    """The broken pale upright streaks on the back of a male, 0..1: thin, uneven, leaning forward at the top."""
    period = 1.75
    place = (d - 0.10 * (14 - v) + 0.5 * (noise(d * 0.3, v * 0.35, seed) - 0.5)) / period
    number = np.floor(place)
    off = np.abs(place - number - 0.5 - 0.35 * (paintkit.cell_random(number, 0, seed) - 0.5)) * period
    strength = step(0.25, 0.65, paintkit.cell_random(number, 1, seed))
    low = np.interp(d, [16, 24, 40, 52, 62], [11.5, 8.0, 7.2, 4.6, 3.2]) + 4.0 * paintkit.cell_random(number, 2, seed)
    high = top(d) - 0.9 - 1.8 * paintkit.cell_random(number, 3, seed)
    broken = step(0.30, 0.52, noise(number * 3.7, v * 0.75 + 5 * paintkit.cell_random(number, 5, seed), seed + 1))
    half = 0.15 + 0.16 * paintkit.cell_random(number, 4, seed)
    return np.clip((half - off) / TEXEL + 0.5, 0, 1) * strength * broken * step(low, low + 1.2, v) * step(high + 0.5, high - 0.4, v) * step(18, 22, d) * step(65, 60, d)


def scutes(d, v):
    """The bony plates along the straight part of the lateral line: how far a texel lies on the row, 0..1,
    and the dark gap between two plates, 0..1. They grow towards the stalk of the tail."""
    line = np.interp(d, *LATERAL)
    half = np.interp(d, [52, 58, 66, 74, 80, 85], [0.15, 0.42, 0.75, 1.05, 1.05, 0.70])
    off = np.abs(v - line)
    row = np.clip((half - off) / TEXEL + 0.6, 0, 1) * step(52, 60, d) * step(86.5, 85, d)
    period = 6 * TEXEL
    share = ((d + 0.45 * off) / period) % 1.0
    return row, (share < 0.30).astype(float), off / half


def silver(d, v, belly, s):
    """Females and young: bright silver, blue-grey only on the back. The flank is painted almost white, because
    the game shows about half of it when it faces east or west; painted as seen it would turn to dull grey."""
    colour = ramp(belly, [0.0, 0.14, 0.36, 0.52, 0.66, 0.78, 0.89, 1.0],
                  [(246, 251, 255), (243, 249, 255), (238, 247, 255), (228, 240, 252), (205, 220, 236), (152, 170, 192), (92, 111, 134), (62, 80, 100)])
    # the sheen plays into blue in front, into pink low on the flank and into pale gold above
    colour = mix(colour, (204, 226, 250), 0.42 * step(0.42, 0.78, noise(d * 0.16, s * 0.24, 9)) * step(0.80, 0.55, belly))
    colour = mix(colour, (246, 232, 250), 0.35 * step(0.45, 0.80, noise(d * 0.13 + 5, s * 0.26, 10)) * step(0.50, 0.36, belly))
    colour = mix(colour, (238, 236, 212), 0.30 * step(0.50, 0.80, noise(d * 0.15 + 9, s * 0.30, 14)) * step(0.52, 0.66, belly) * step(0.96, 0.85, belly))
    # soft lighter clouds break the edge of the back
    return mix(colour, (222, 231, 242), 0.42 * step(0.50, 0.82, noise(d * 0.32 + 3, v * 0.26, 16)) * step(0.58, 0.70, belly) * step(0.98, 0.86, belly))


def charcoal(d, v, belly, s):
    """Males: charcoal, darkest on the head; lighter than black, so that the body keeps its form in poor light."""
    colour = ramp(belly, [0.0, 0.12, 0.30, 0.48, 0.64, 0.80, 1.0],
                  [(140, 146, 156), (126, 133, 143), (98, 105, 116), (76, 83, 94), (68, 75, 87), (54, 60, 72), (38, 43, 53)])
    # silver glints from the shoulder to the stalk, brightest in a broad band above the pectoral fin
    band = step(0.34, 0.56, belly) * step(0.92, 0.70, belly) * step(25, 33, d) * step(86, 70, d)
    colour = mix(colour, (164, 175, 191), 0.62 * band * step(0.38, 0.75, noise(d * 0.17 + 2, s * 0.22, 21)))
    # a tint of bronze in it
    return mix(colour, (120, 108, 96), 0.26 * step(0.50, 0.80, noise(d * 0.15 + 7, s * 0.25, 22)))


def paint_skin(form, mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * girth_at(ring)
    male = form == "male"
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    belly = belly + (0.06 * (noise(d * 0.45, v * 0.5, 11) - 0.5) + 0.04 * (noise(d * 1.4, v * 1.3, 12) - 0.5)) * step(8, 16, d)
    colour = charcoal(d, v, belly, s) if male else silver(d, v, belly, s)
    line = np.interp(d, *LATERAL)

    # Small scales in slanting rows: a fine glitter, stronger where the light catches a male's flank.
    glitter = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 3)
    rows = paintkit.cell_random((xs - ys) // 3, (xs + ys) // 3, 4)
    flank = step(0.22, 0.45, belly) * step(1.0, 0.85, belly)
    if male:
        sparkle = step(0.60, 1.0, glitter) * flank * step(24, 32, d) * step(84, 72, d)
        colour = mix(colour, (198, 207, 219), 0.26 * sparkle * (0.5 + noise(d * 0.25, s * 0.3, 23)))
        colour *= (1 + 0.10 * (rows - 0.5))[..., None]
    else:
        colour *= (1 + 0.045 * (glitter - 0.5) + 0.045 * (rows - 0.5) * flank)[..., None]

    # The lateral line: a fine seam in its arch, then the row of scutes to the tail.
    seam = step(1.0, 0.4, np.abs(v - line) / TEXEL) * step(22.5, 25, d) * step(56, 52, d)
    colour = mix(colour, (142, 150, 162) if male else (138, 152, 172), (0.30 if male else 0.50) * seam)
    row, gap, across = scutes(d, v)
    shade = step(52, 60, d) * step(86, 84, d) * step(2.4, 1.0, across) * step(0.4, 1.0, across)
    colour = mix(colour, (28, 31, 38) if male else (128, 142, 164), (0.50 if male else 0.42) * shade)
    plate = np.array((158, 165, 176) if male else (246, 249, 253), float)
    dark = np.array((52, 57, 66) if male else (122, 134, 154), float)
    dark = mix(np.broadcast_to(dark, d.shape + (3,)), (34, 38, 46) if male else (94, 105, 124), step(66, 80, d))
    colour = mix(colour, np.where((gap > 0)[..., None], dark, plate), row * (0.75 if male else 0.80))

    # Dots: many on shoulder and mid flank, on both sides of the lateral line, few elsewhere, none on belly and tail.
    density = np.interp(d, [23, 29, 40, 52, 60], [0.0, 0.32, 0.46, 0.28, 0.0]) * step(-9.5, -5, v) * step(15.5, 11.5, v)
    density = density * step(top(d) - 0.8, top(d) - 2.2, v) * (0.55 + 0.9 * noise(d * 0.13, v * 0.16, 17))
    colour = mix(colour, (20, 22, 28) if male else (42, 48, 60), (0.75 if male else 0.80) * dots(d, v, density * (0.6 if male else 1.0), 51))
    if male:
        colour = mix(colour, (190, 198, 210), 0.80 * streaks(d, v, 61))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.95, 0.99, 1.0, 1.02, 1.04, 0.97])[..., None]
    # shadow behind the gill cover, and the black skin in the pit of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 9.3))[..., None]
    pit = np.hypot((d - 26.3) / 1.5, (v + 0.8) / 0.95)
    colour = mix(colour, (22, 24, 30) if male else (54, 60, 74), 0.90 * step(1.15, 0.75, pit) * (ring > GILL_RING + 1))
    # dusky along the bases of the long fins, and on the root of the tail
    base = step(1.5, 0.4, np.minimum(np.abs(top(d) - v), np.abs(v - bot(d)) + 0.5)) * step(47, 52, d) * step(82, 78, d)
    colour = mix(colour, (30, 33, 40) if male else (108, 122, 144), 0.42 * base)
    colour = mix(colour, (40, 44, 52) if male else (120, 132, 150), 0.75 * step(83.0, 87.5, d) * step(1.2, 0.6, np.abs(v) * 0.6))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, v, s, k, ring, t, belly, glitter), colour)


def paint_head(form, d, v, s, k, ring, t, belly, glitter):
    """Bare smooth plates: a dark steep forehead over bright cheeks; on males nearly black all over."""
    male = form == "male"
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    if male:
        head = ramp(belly, [0.0, 0.15, 0.35, 0.55, 0.75, 1.0], [(100, 105, 114), (80, 86, 95), (62, 68, 78), (56, 62, 72), (50, 55, 65), (38, 43, 52)])
        head = mix(head, (92, 100, 114), 0.45 * step(0.45, 0.78, noise(d * 0.28 + 2, v * 0.28, 4)) * step(8, 12, d) * sides * step(8, 4, v))
    else:
        head = ramp(belly, [0.0, 0.18, 0.40, 0.58, 0.72, 0.86, 1.0],
                    [(246, 251, 255), (243, 249, 255), (236, 245, 254), (224, 236, 248), (188, 204, 220), (116, 133, 154), (68, 85, 105)])
        head = mix(head, (200, 224, 244), 0.45 * step(0.45, 0.78, noise(d * 0.24 + 2, v * 0.26, 4)) * step(7, 11, d) * sides * step(0.85, 0.7, belly))
        head = mix(head, (240, 238, 214), 0.34 * step(0.48, 0.80, noise(d * 0.22 + 6, v * 0.28 + 5, 6)) * step(8, 12, d) * sides * step(0.85, 0.7, belly))
        head = mix(head, (244, 224, 236), 0.35 * step(0.50, 0.80, noise(d * 0.20 + 1, v * 0.30 + 9, 7)) * sides * step(0.55, 0.40, belly))
    line = (24, 27, 33) if male else (132, 144, 164)

    # The groove of the preopercle, bent forward below, and the seams of the gill cover behind it.
    crease, _ = paintkit.polyline_distance(d, v, [(16.2, 8.6), (17.4, 6.0), (18.0, 2.5), (18.0, -1.0), (17.2, -4.4), (15.0, -7.2), (12.0, -8.4)])
    head *= (1 - (0.16 if male else 0.09) * sides * step(1.5, 0.2, crease))[..., None]
    head = mix(head, line, 0.60 * sides * step(1.1, 0.5, crease / TEXEL))
    rise, _ = paintkit.polyline_distance(d, v, [(16.9, 8.4), (18.2, 5.8), (18.8, 2.5), (18.8, -1.0), (18.0, -4.6)])
    head = mix(head, (112, 120, 134) if male else WHITE, 0.45 * sides * step(1.4, 0.5, rise / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(18.2, -4.8), (20.6, -6.4), (22.4, -7.4)])
    head = mix(head, line, 0.38 * sides * step(1.1, 0.5, seam / TEXEL))
    # the free edge of the gill cover: a pale rim behind a soft line; on males the brightest mark of the head
    rim = (ring > GILL_RING - (0.10 if male else 0.11)) * (k > 2.0) * (k < 9.5)
    head = mix(head, (188, 194, 204) if male else (253, 254, 255), (0.70 if male else 0.75) * rim * step(9.8, 8.4, v))
    head = mix(head, line, 0.40 * (np.abs(ring - GILL_RING + 0.15) < 0.035) * (k > 2.2) * (k < 9.0) * step(9.4, 8.0, v))

    # The snout is dusky before the eye.
    head = mix(head, (46, 50, 59) if male else (152, 164, 181), 0.60 * step(7.0, 4.0, d) * step(-2.6, 0.2, v))
    # The fatty eyelid: a glassy oval round the eye, longer before and behind it than above and below.
    lid = np.hypot((d - EYE["d"]) / 1.28, v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (74, 81, 93) if male else (178, 190, 206), 0.62 * step(1.62, 1.25, lid))
    head *= (1 - 0.04 * step(0.20, 0.0, np.abs(lid - 1.55)))[..., None]

    # The mouth: a pale upper lip that widens into the plate at the corner, and the dark cleft below it.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    over = np.interp(d, [0.0, 2.0, 5.0, 8.0, 9.6, 10.6], [-1.65, -2.15, -2.75, -3.15, -3.40, -4.10])     # upper edge of lip and plate
    under = np.interp(d, [0.0, MOUTH_CORNER, 10.0, 10.6], [-9.0, -9.0, -5.85, -4.90])
    under = np.where(d < MOUTH_CORNER, cleft, under)
    plate = np.where(d < 10.65, np.minimum(over - v, v - under), -9.0)
    head = mix(head, line, 0.42 * step(-0.42, -0.12, plate) * step(0.8, 1.6, d) * (d < 10.9) * (v > cleft))
    head = mix(head, (84, 90, 101) if male else (238, 242, 248), 0.90 * step(-0.10, 0.10, plate))
    head = mix(head, line, 0.22 * step(0.55, 0.15, plate) * (plate > 0) * (d > 7.5))
    head = mix(head, (14, 15, 19) if male else (72, 74, 88), 0.88 * (d < MOUTH_CORNER + 0.15) * (v > cleft - 0.5) * (v < cleft + 0.26))
    for spot in ((4.9, 4.9), (5.45, 5.35)):    # the paired nostrils, high before the eye
        head = mix(head, (18, 20, 25) if male else (62, 70, 86), 0.75 * (np.hypot((d - spot[0]) * 1.2, v - spot[1]) < 0.26))
    return head * (1 + 0.025 * (glitter - 0.5))[..., None]


def paint_jaw(form, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    if form == "male":
        colour = ramp(k, [1.0, 1.5, 2.0, 3.2, 6.0], [(82, 88, 99), (66, 72, 82), (66, 72, 81), (82, 88, 97), (100, 105, 114)])
        fold, lip_line = (28, 31, 38), (24, 26, 32)
    else:
        colour = ramp(k, [1.0, 1.5, 2.0, 3.2, 6.0], [(220, 229, 240), (230, 239, 249), (236, 245, 254), (243, 249, 255), (246, 251, 255)])
        fold, lip_line = (150, 162, 180), (92, 96, 110)
    colour = mix(colour, fold, 0.50 * (np.abs(k - 1.62) < 0.10) * step(1.6, 3.0, d) * step(8.6, 6.0, d))    # fold under the lower lip
    colour = mix(colour, fold, 0.30 * step(2.2, 0.6, d) * (k < 3.2))
    return mix(colour, lip_line, 0.60 * (k < 1.12))


def paint_eye(form, attrs):
    """Large: a black pupil with a thin bright ring, a dark brown-grey iris, and the glassy lid round it."""
    a, b = attrs[..., 0], attrs[..., 1]
    male = form == "male"
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = [(100, 98, 96), (72, 72, 77), (48, 50, 58)] if male else [(156, 154, 150), (112, 112, 116), (72, 76, 88)]
    colour = ramp(high, [-0.8, 0.0, 0.8], iris)
    colour = np.where((radius <= 0.62)[..., None], ramp(high, [-0.6, 0.6], [(238, 234, 218), (206, 206, 200)] if not male else [(196, 190, 170), (150, 146, 136)]), colour)
    colour = np.where((radius <= 0.51)[..., None], (7, 8, 13), colour)
    colour = np.where((radius > 0.93)[..., None], (30, 33, 40) if male else (88, 96, 112), colour)
    rim = [(92, 98, 108), (78, 84, 95), (52, 57, 67)] if male else [(226, 232, 240), (200, 210, 222), (146, 158, 176)]
    colour = np.where((radius > 1.08)[..., None], ramp(high, [-1.2, 0.0, 1.2], rim), colour)
    return np.where((np.maximum(np.abs(a + 0.085), np.abs(b - 0.095)) < 0.036)[..., None], (244, 247, 250), colour)


def lanes(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    return paintkit.cell_random(np.floor(m.along * number), 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def paint_dorsal_1(form, m):
    """Eight weak spines with a dusky membrane, notched between them."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(52, 57, 66), (62, 67, 77), (78, 84, 94)] if male else [(144, 156, 174), (166, 177, 192), (188, 197, 208)])
    colour = mix(colour, (104, 110, 121) if male else (218, 224, 232), 0.65 * step(0.85, 0.35, m.ray / (TEXEL * UNIT)))
    dip = 0.14 * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= 1 - dip)


def paint_sickle(form, m, below):
    """The high front lobes of the second dorsal and of the anal fin, with a pale leading edge and tip."""
    if form == "male":
        colour = ramp(m.position, [0.0, 0.35, 0.72, 1.0], [(40, 44, 53), (56, 61, 71), (128, 135, 146), (214, 219, 227)])
        colour = mix(colour, (222, 227, 234), 0.75 * step(0.20, 0.06, m.along) * step(0.15, 0.50, m.position))
    else:
        stops = [(196, 206, 219), (208, 216, 227), (222, 228, 236), (240, 243, 247)] if below else [(158, 172, 191), (180, 193, 209), (206, 216, 227), (236, 241, 247)]
        colour = ramp(m.position, [0.0, 0.35, 0.72, 1.0], stops)
        colour = mix(colour, (246, 248, 251), 0.70 * step(0.16, 0.05, m.along))
        colour = mix(colour, (112, 124, 145), 0.30 * step(0.80, 1.0, m.along) * step(0.95, 0.6, m.position))
    return colour * (1 + 0.15 * lanes(m, 11, 41) * step(1.0, 0.7, m.position))[..., None], cut(m)


def paint_low(form, m, below):
    """The low hind part of the long fins: dark, ragged by the tips of its rays."""
    male = form == "male"
    inner, outer = ((38, 42, 50), (66, 72, 82)) if male else ((132, 146, 168), (190, 200, 213)) if below else ((86, 99, 122), (142, 155, 174))
    colour = ramp(m.along, [0.0, 1.0], [inner, outer])
    colour = mix(colour, (92, 98, 109) if male else (212, 219, 228), 0.45 * step(0.85, 0.35, m.ray / (TEXEL * UNIT)))
    return colour, m.inside & (m.along <= 1 - 0.42 * np.clip(m.across, 0, 1))


def paint_pelvic(form, m):
    """Whitish on females; dark on males, with a white leading edge and tip."""
    if form == "male":
        colour = ramp(m.position, [0.0, 0.5, 1.0], [(52, 57, 66), (82, 88, 98), (196, 202, 211)])
        colour = mix(colour, (224, 228, 234), 0.75 * step(0.26, 0.10, m.along))
    else:
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(254, 254, 255), (240, 243, 247), (222, 228, 236)])
    return colour * (1 + 0.12 * lanes(m, 7, 42))[..., None], cut(m)


def paint_caudal(form, m):
    """Dusky, darker along both edges, with fine rays running out into the slender lobes."""
    male = form == "male"
    tones = [(40, 44, 52), (62, 67, 77), (72, 78, 88), (58, 63, 72), (34, 37, 44)] if male else [(124, 138, 160), (182, 193, 208), (202, 211, 223), (174, 185, 201), (96, 107, 128)]
    colour = ramp(m.along, [0.0, 0.16, 0.50, 0.84, 1.0], tones)
    colour = mix(colour, (46, 50, 59) if male else (126, 139, 159), 0.70 * step(0.26, 0.05, m.position))
    colour = mix(colour, (44, 48, 57) if male else (110, 122, 142), 0.50 * step(0.70, 1.0, m.position))
    return colour * (1 + 0.15 * lanes(m, 13, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(form, m):
    """A long clear sickle, darker along the leading edge."""
    if form == "male":
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(36, 40, 48), (52, 57, 67), (66, 72, 82), (88, 94, 104)])
    else:
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(142, 156, 176), (178, 191, 206), (202, 212, 223), (222, 230, 238)])
        colour = mix(colour, (230, 230, 208), 0.25 * step(0.1, 0.4, m.position))     # a hint of yellow, as in life
    colour = colour * (1 + 0.13 * lanes(m, 10, 44))[..., None]
    root = step(0.11, 0.05, m.position) * step(0.62, 0.40, m.along)
    return mix(colour, (24, 26, 32) if form == "male" else (72, 80, 96), 0.75 * root), cut(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": lambda form, m: paint_sickle(form, m, False), "anal": lambda form, m: paint_sickle(form, m, True),
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral,
                "dorsal_low": lambda form, m: paint_low(form, m, False), "dorsal_low_tail": lambda form, m: paint_low(form, m, False),
                "anal_low": lambda form, m: paint_low(form, m, True), "anal_low_tail": lambda form, m: paint_low(form, m, True)}
PLAIN = {"female": (("mouth", (164, 130, 136)), ("gills", (112, 118, 134))),
         "male": (("mouth", (112, 92, 98)), ("gills", (26, 28, 34)))}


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

    # It hangs in the current with slow beats of the tail, balancing on the spread pectoral fins, the spines half raised.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.3, 0), ("rear", 1.1, 45), ("tail", 3.6, 95), ("caudal_fin", 6.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, wings(32 + 5 * animkit.sine(phase, 1, l), 13 + 4 * animkit.sine(phase, 1, l + 80), 1.2), s))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 3))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * animkit.sine(phase, 1), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-7 + 5 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.08 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 1.3 beats a second: head and trunk stay stiff, the stalk and the fork do the work.
    swim = animkit.Clip(0.77, 22)
    animkit.yaw_wave(swim, [("body", -0.6, 0), ("rear", 2.2, 45), ("tail", 7.0, 95), ("caudal_fin", 10.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: turn(PECTORAL, wings(24, 9 + 1.5 * animkit.sine(phase, 1, 40), 1.5), s))
        swim.hold(f"pelvic_{side}", "rotation", (16, sign * 5, 0))
    fold_spines(swim, 29, 1.5)
    clips["swim"] = swim

    # Fleeing: five beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -1.6, 0), ("rear", 5.0, 45), ("tail", 12.5, 95), ("caudal_fin", 16.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 9, 0))
    fold_spines(dart, 33, 2.0)
    dart.hold("dorsal_fin_2", "rotation", (-13, 0, 0)).hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 7.6 * UNIT - AXIS + 0.50 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: (0, -10 * max(0.0, curl(phase)), 0))
    fold_spines(flop, 12, 0.3)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (29, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(sex, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
