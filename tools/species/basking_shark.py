"""Basking shark (Cetorhinus maximus): model, texture and animations.

    python tools/species/basking_shark.py            writes the three asset files
    python tools/species/basking_shark.py --layout   writes a texture that shows the layout instead

An animal of 700 cm total length at real size: 16 units to the block, so 112 units from the snout to the
tip of the upper lobe of the tail. Proportions are shares of that length, `d` behind the snout and `y` above
the ground, measured on photographs of one feeding exactly from the side, of others leaping with a closed
mouth, of a stranded one for the tail, and of one from straight above for the breadth.

Closed, the mouth is a slit under the conical snout. Feeding, it is a wide white hoop: the lower jaw sinks, and
the skin of the cheeks, on the bone `cheeks`, unfolds into a funnel between the lips and the first gill. Folded
up it lies inside the head. The skin between the gill slits hangs on the bones `gill_1` to `gill_5`,
which grow wider in the same pose, the first the most, so that every slit gapes open over the next piece. Each
carries a piece of the gullet with it: pale arches with a dark gap at each slit, seen through the mouth and
through the slits.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "basking_shark"
WIDTH, HEIGHT = 512, 256
DENSITY = 4.8  # texels per unit
CAUDAL_DENSITY = 4.2
INNER_DENSITY = 3.4
LENGTH = 112.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width with the keels.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0985, 0.0870, 0.0060),
    (0.006, 0.1045, 0.0795, 0.0160),
    (0.020, 0.1090, 0.0735, 0.0235),
    (0.036, 0.1118, 0.0692, 0.0290),  # up to here all snout; the lower jaw begins
    (0.047, 0.1138, 0.0560, 0.0340),
    (0.066, 0.1172, 0.0440, 0.0410),
    (0.088, 0.1218, 0.0335, 0.0485),
    (0.115, 0.1278, 0.0235, 0.0550),  # the hinge
    (0.155, 0.1360, 0.0135, 0.0597),
    (0.172, 0.1390, 0.0105, 0.0606),
    (0.189, 0.1417, 0.0085, 0.0612),
    (0.206, 0.1440, 0.0067, 0.0616),
    (0.223, 0.1460, 0.0052, 0.0618),
    (0.260, 0.1497, 0.0030, 0.0622),
    (0.310, 0.1522, 0.0018, 0.0622),
    (0.370, 0.1528, 0.0018, 0.0610),
    (0.430, 0.1508, 0.0035, 0.0580),
    (0.490, 0.1462, 0.0085, 0.0525),
    (0.550, 0.1392, 0.0170, 0.0452),
    (0.610, 0.1303, 0.0275, 0.0370),
    (0.670, 0.1205, 0.0385, 0.0285),
    (0.735, 0.1100, 0.0490, 0.0225),
    (0.770, 0.1055, 0.0535, 0.0240),
    (0.805, 0.1050, 0.0560, 0.0240),  # the keels are broadest before the tail fin
    (0.835, 0.1165, 0.0600, 0.0130),
    (0.862, 0.1310, 0.0820, 0.0055),
    (0.895, 0.1530, 0.1390, 0.0008),
])
JOINTS = (0.490, 0.735, 0.805)  # body | rear | tail | tail fin
SLITS = (0.155, 0.172, 0.189, 0.206, 0.223)
# Cross-sections: for the eight points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Point 6 is the lip on the head and the keel on the stalk of the tail.
SNOUT_SHAPE = [(0.36, 0.035), (0.66, 0.130), (0.86, 0.270), (0.97, 0.430), (1.00, 0.600), (0.90, 0.780), (0.62, 0.910), (0.32, 0.980)]
HEAD_SHAPE = [(0.35, 0.035), (0.64, 0.125), (0.84, 0.260), (0.95, 0.410), (1.00, 0.570), (0.96, 0.740), (0.72, 0.890), (0.38, 0.975)]
BODY_SHAPE = [(0.34, 0.030), (0.645, 0.120), (0.87, 0.255), (0.985, 0.415), (0.99, 0.585), (0.87, 0.750), (0.63, 0.885), (0.33, 0.972)]
REAR_SHAPE = [(0.33, 0.035), (0.62, 0.135), (0.83, 0.265), (0.95, 0.400), (1.00, 0.540), (0.90, 0.700), (0.62, 0.860), (0.32, 0.965)]
KEEL_SHAPE = [(0.24, 0.050), (0.45, 0.150), (0.57, 0.270), (0.64, 0.380), (0.72, 0.460), (1.00, 0.535), (0.60, 0.660), (0.32, 0.910)]
FIN_SHAPE = [(0.24, 0.100), (0.48, 0.220), (0.68, 0.320), (0.88, 0.410), (0.98, 0.480), (1.00, 0.545), (0.66, 0.720), (0.28, 0.910)]
POINTS = 10
RIDGE = 6


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.020, 0.066, 0.115, 0.223, 0.550, 0.640, 0.795, 0.805, 0.862]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, KEEL_SHAPE, KEEL_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)


def ring_at(d):
    return int(np.argmin(np.abs(STATIONS - d)))


FRONT, REAR, TAIL = (ring_at(joint) for joint in JOINTS)
GILL = [ring_at(slit) for slit in SLITS]
MOUTH = 3  # the ring in front of the lower jaw
HINGE = 7  # the ring at which the jaws turn
MOUTH_END = 0.098  # the visible corner of the mouth
MOUTH_LINE = {3: 0.0706, 4: 0.0690, 5: 0.0660, 6: 0.0615, 7: 0.0555}  # height at which the jaws meet


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    height = float(top(d) - bot(d))
    points = [[0.0, 0.0], *[list(p) for p in shape_at(d)], [0.0, 1.0]]
    if i in MOUTH_LINE:
        before, line = points[RIDGE][1], (float(top(d)) - MOUTH_LINE[i]) / height
        for k in range(1, RIDGE + 1):
            points[k][1] *= line / before
        for k in (RIDGE + 1, RIDGE + 2):
            points[k][1] = 1 - (1 - points[k][1]) * (1 - line) / (1 - before)
    return np.array([(fx * OUTLINE("w", d) * LENGTH, (top(d) - fy * height) * LENGTH, z(d)) for fx, fy in points], float)


# On the blunt snout the skin runs outwards as much as backwards: the texture advances with the way along the flank.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
RINGS = [section(i) for i in range(len(STATIONS))]
SHARES = np.array([Loft.share(ring) for ring in RINGS])
GIRTHS = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])

EYE = dict(d=0.0555, y=0.0865, long=0.0034, high=0.0031)  # half axes
EYE_DENSITY = 9

LAYOUT = {"skin": (3, 3), "caudal": (3, 122), "pectoral": (155, 122), "pectoral_under": (155, 186), "pelvic": (247, 122), "pelvic_under": (247, 165), "eye": (247, 212), "nose": (262, 212),
          "dorsal_1": (284, 122), "dorsal_2": (284, 201), "anal": (322, 201), "cheek": (355, 122), "funnel": (405, 118), "roof": (460, 122), "floor": (460, 156), "wall": (485, 122), "gullet": (462, 190)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, density=DENSITY, upright=False):
        self.points = {name: np.array(point, float) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        self.density, self.upright = density, upright  # `upright` turns the picture of a long fin by a right angle
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.points[name][:2]
        if self.upright:
            return corner[0] + (self.high[1] - q) * self.density, corner[1] + (p - self.low[0]) * self.density
        return corner[0] + (p - self.low[0]) * self.density, corner[1] + (self.high[1] - q) * self.density

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + side * h * normal

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def edges(count):
    return " ".join(f"E{i}" for i in range(1, count + 1))


def fins():
    # On the middle line p is the place along the length and q the height.
    dorsal_1 = {"F": (0.368, 0.1490, 0), "M": (0.428, 0.1440, 0.0085), "R": (0.482, 0.1400, 0.0030), "C": (0.442, 0.1960, 0.0050),
                **edge_points([(0.402, 0.1950), (0.430, 0.2330), (0.450, 0.2560), (0.4635, 0.2625), (0.4760, 0.2560), (0.4810, 0.2330), (0.4795, 0.1760), (0.5050, 0.1500)])}
    dorsal_2 = {"F": (0.660, 0.1170, 0), "M": (0.684, 0.1130, 0.0040), "R": (0.706, 0.1090, 0.0018),
                **edge_points([(0.6830, 0.1350), (0.6960, 0.1455), (0.7050, 0.1450), (0.7080, 0.1340), (0.7075, 0.1200), (0.7240, 0.1165)])}
    anal = {"F": (0.690, 0.0470, 0), "M": (0.710, 0.0500, 0.0035), "R": (0.728, 0.0530, 0.0016),
            **edge_points([(0.7090, 0.0280), (0.7200, 0.0190), (0.7285, 0.0200), (0.7315, 0.0305), (0.7315, 0.0415), (0.7460, 0.0450)])}
    caudal = {"A0": (0.795, 0.0790, 0.0075), "A1": (0.848, 0.0980, 0.0055), "A2": (0.900, 0.1540, 0.0038), "A3": (0.950, 0.2200, 0.0018), "T": (0.986, 0.2650, 0.0010), "L1": (0.862, 0.0480, 0.0040), "L2": (0.889, 0.0030, 0.0018),
              **edge_points([(0.790, 0.0950), (0.833, 0.1290), (0.880, 0.1900), (0.924, 0.2430), (0.967, 0.2790), (0.9885, 0.2850), (1.000, 0.2740), (0.9925, 0.2540), (0.9800, 0.2480), (0.9560, 0.1950),
                             (0.9280, 0.1370), (0.9120, 0.0990), (0.9070, 0.0650), (0.909, 0.0180), (0.9150, -0.0190), (0.9105, -0.0320), (0.8990, -0.0310), (0.880, -0.0150), (0.851, 0.0140), (0.823, 0.0440), (0.790, 0.0630)])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.018, 0.004, 0.0030), "B1": (-0.018, -0.040, 0.0095), "B2": (-0.018, -0.084, 0.0025), "M": (0.048, -0.050, 0.0065), "N": (0.100, -0.077, 0.0030),
                **edge_points([(0.038, -0.013), (0.084, -0.035), (0.120, -0.061), (0.1405, -0.083), (0.1465, -0.0975), (0.1390, -0.1070), (0.122, -0.1050), (0.088, -0.0930), (0.052, -0.0840), (0.020, -0.0810), (0.002, -0.0950)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0015), "B1": (-0.012, -0.030, 0.0038), "B2": (-0.012, -0.060, 0.0010),
              **edge_points([(0.020, -0.015), (0.042, -0.036), (0.0485, -0.0500), (0.0410, -0.0570), (0.016, -0.0550), (0.002, -0.0700)])}
    small = ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6"]
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 C M", "E1 E2 C", "C E2 E3", "C E3 E4 E5", "C E5 E6 E7", "M C E7 R", "R E7 E8"], ["F E2 E4 R", "R E4 E6 E7", "R E7 E8"], "F " + edges(8), upright=True),
        "dorsal_2": Wedge(dorsal_2, small, ["F E2 E3 R", "R E3 E5 E6"], "F " + edges(6)),
        "anal": Wedge(anal, small, ["F E2 E3 R", "R E3 E5 E6"], "F " + edges(6)),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 A3", "A3 E4 E5", "A3 E5 E6 T", "T E6 E7", "T E7 E8", "T E8 E9", "A3 T E9", "A3 E9 E10", "A2 A3 E10", "A2 E10 E11", "A1 A2 E11 E12", "A1 E12 E13 L1", "A0 A1 L1 E20",
                                 "L1 E13 E14 L2", "L2 E14 E15", "L2 E15 E16 E17", "L2 E17 E18", "L1 L2 E18 E19", "L1 E19 E20", "A0 E20 E21"],
                        ["A0 E1 E3 E11", "E11 E3 E5 E10", "E10 E5 E7", "A0 E11 E13 E20", "E20 E13 E14 E19", "E19 E14 E15 E17"], edges(21), CAUDAL_DENSITY, upright=True),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 N M", "E2 E3 N", "N E3 E4 E5", "N E5 E6", "N E6 E7", "N E7 E8", "M N E8", "M E8 E9", "M E9 E10", "B1 M E10 B2", "B2 E10 E11"],
                          ["B0 E1 E9 B2", "E1 E3 E8 E9", "E3 E5 E6 E8"], "B0 " + edges(11)),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4", "B1 E4 E5 B2", "B2 E5 E6"], ["B0 E2 E4 B2", "B2 E4 E6"], "B0 " + edges(6)),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(0.236, 0.0530, 0.0370, 32.0, 4.0)
PELVIC = paired(0.546, 0.0330, 0.0320, 40.0, -3.0)

# ---- the mouth and the gills, wide open

SNOUT_UP, JAW_DOWN, JAW_SINK, JAW_WIDE = 8.0, 31.0, 0.0330, 1.36
FOLD = np.array([1.62, 14.0, 4.0])  # how far the scale of `cheeks` stretches them
FLARE = ((1.46, 1.28), (1.38, 1.215), (1.29, 1.155), (1.195, 1.10), (1.10, 1.05))  # breadth and depth of the pieces between the slits
SPREAD = (0.95, 0.76, 0.57, 0.38, 0.19)  # how far they move forwards, in units
PIVOT = RINGS[HINGE][RIDGE]  # height and place of the hinge, and half the breadth there
CHEEK_PIVOT = np.array([0.0, PIVOT[1], PIVOT[2]])
GILL_PIVOTS = [np.array([0.0, RINGS[ring][0, 1] - 0.15, RINGS[ring][0, 2]]) for ring in GILL]


def flared(point, piece):
    """A point of the skin between two slits when they gape."""
    pivot, (wide, deep) = GILL_PIVOTS[piece], FLARE[piece]
    return pivot + (np.asarray(point) - pivot) * (wide, deep, 1) - (0, 0, SPREAD[piece])


# The rim of the open mouth, from inside the snout round the corner to the tip of the lower jaw: x, y, d.
RIM = [(0.0, 0.1085, 0.082), (0.012, 0.1060, 0.082), (0.024, 0.0830, 0.056), (0.0400, 0.0730, 0.058), (0.0530, 0.0550, 0.066), (0.0600, 0.0330, 0.0755), (0.0580, 0.0140, 0.0800), (0.0490, 0.0020, 0.069), (0.0340, -0.0035, 0.053), (0.0, -0.0050, 0.048)]
LINED = (0, 2, 4, 6, 8, 9)  # the points of a ring the gullet follows
NARROWING = (0.92, 0.80, 0.70, 0.60, 0.51, 0.43)  # breadth of the gullet inside the skin, from the hinge to the last slit


def lining(i, share=NARROWING[0]):
    """Half ring of the gullet inside the skin at a station: fewer points."""
    ring = RINGS[i]
    centre = np.array([0, ring[[0, -1], 1].mean(), 0])
    return np.array([(ring[k] - centre) * (share, share, 1) + centre for k in LINED])


def add_mouth(model):
    body, snout, jaw, cheeks = (model.mesh(name) for name in ("body", "snout", "jaw", "cheeks"))
    lips = [RINGS[i][RIDGE] for i in range(MOUTH, HINGE + 1)]

    # Palate and floor: from the lips a shallow vault, back to the hinge.
    way = [ring[0, 2] - RINGS[MOUTH][0, 2] for ring in RINGS[MOUTH:HINGE + 1]]
    for mesh, island, sign, depths in ((snout, "roof", 1, (0.0, 0.5, 0.9, 1.3, 1.6)), (jaw, "floor", -1, (0.0, 0.5, 1.0, 1.5, 1.8))):
        rows = [(lip * (0.96, 1, 1) + (0, 0.12 * sign, 0), np.array([0.0, lip[1] + sign * (depth + 0.12), lip[2]])) for lip, depth in zip(lips, depths)]
        rows[0] = tuple(point * (0.80, 1, 1) + (0, 0.30, 0.25) for point in rows[0])  # both begin inside the snout, behind the lips
        rx, ry = LAYOUT[island]
        for side in (1, -1):
            for i in range(len(rows) - 1):
                at = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
                mesh.add([rows[a][b] * (side, 1, 1) for a, b in at], [(rx + rows[a][b][0] * INNER_DENSITY, ry + way[a] * INNER_DENSITY) for a, b in at], outward=(0, -sign, 0), island=island,
                         attrs=[(rows[a][b][0], way[a]) for a, b in at], mirrored=side < 0)

    # The gullet: a piece inside the skin between two slits, reaching into the next one, dark at its hind end.
    gx, gy = LAYOUT["gullet"]
    starts = [HINGE, *GILL[:-1]]
    for piece, (a, b) in enumerate(zip(starts, GILL)):
        # what widens less when the slits gape begins wider, so that the pieces meet then
        wider = FLARE[piece - 1][0] / FLARE[piece][0] if piece else 1.0
        ends = [lining(a, NARROWING[piece] * wider), lining(b, NARROWING[piece + 1])]
        ends[1][:, 2] += 0.9
        if piece:
            ends[0][:, 2] += 0.9  # there begins what is new; the piece before hides the rest
        mesh = model.mesh(f"gill_{piece + 1}")
        spots = [np.stack([gx + (end[:, 2] - z(STATIONS[HINGE])) * INNER_DENSITY, gy + 0.5 + Loft.share(end) * 62], axis=1) for end in ends]
        ends[0][:, 2] -= 0.9 if piece else 0
        middle = np.mean([end[[0, -1]].mean(axis=0) for end in ends], axis=0)
        for side in (1, -1):
            for k in range(5):
                at = [(0, k), (1, k), (1, k + 1), (0, k + 1)]
                mesh.add([ends[i][j] * (side, 1, 1) for i, j in at], [spots[i][j] for i, j in at], outward=middle - np.mean([ends[i][j] * (side, 1, 1) for i, j in at], axis=0), island="gullet",
                         attrs=[((spots[i][j][0] - gx) / INNER_DENSITY, Loft.share(ends[i])[j]) for i, j in at], mirrored=side < 0)
                # from the edge of the skin inwards, so that nobody looks past the gullet through an open slit
                shut = [RINGS[b][LINED[k]], RINGS[b][LINED[k + 1]], ends[1][k + 1], ends[1][k]]
                dark = [(spots[1][2][0] - u, spots[1][2][1] + v) for u, v in ((2.6, 0), (2.6, 8), (1.2, 8), (1.2, 0))]
                mesh.add([p * (side, 1, 1) for p in shut], dark, outward=(0, 0, 1), island="gullet", mirrored=True)
    wall, (wx, wy) = lining(GILL[-1], NARROWING[-1] * FLARE[-1][0]), LAYOUT["wall"]
    wall[:, 2] += 1.2
    for side in (1, -1):
        for names in ((0, 1, 2, 3), (0, 3, 4, 5)):
            body.add([wall[k] * (side, 1, 1) for k in names], [(wx + wall[k, 0] * 2.4, wy + (wall[0, 1] - wall[k, 1]) * 2.4) for k in names], outward=(0, 0, -1), island="wall",
                     attrs=[(wall[k, 0], wall[k, 1]) for k in names], mirrored=side < 0)

    # The funnel. Where its skin must be with the mouth open is known; folded up it is that, divided by the scale.
    def fold(point):
        return CHEEK_PIVOT + (np.asarray(point) - CHEEK_PIVOT) / FOLD
    rim = np.array([(x * LENGTH, y * LENGTH, z(d)) for x, y, d in RIM])
    hind = np.array([flared(point, 0) for point in RINGS[HINGE]])
    waist = 0.5 * rim + 0.5 * hind
    for k, bulge in enumerate((0, 0, 0.4, 0.9, 1.2, 1.3, 1.3, 1.2, 0.9, 0.6)):
        out = unit(waist[k] - (0, hind[:, 1].mean() - 1.0, waist[k][2]))
        waist[k] += bulge * out
    inner = np.array([flared(point, 0) for point in lining(HINGE)])
    rows = [rim, waist, hind]
    cx, cy = LAYOUT["cheek"]
    along = [0.0, 0.5, 1.0]
    around = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(waist, axis=0), axis=1))]) / np.linalg.norm(np.diff(waist, axis=0), axis=1).sum()
    for side in (1, -1):
        for r in range(2):
            for k in range(9):
                at = [(r, k), (r + 1, k), (r + 1, k + 1), (r, k + 1)]
                points = [rows[a][b] for a, b in at]
                face = np.mean(points, axis=0)
                cheeks.add([fold(p) * (side, 1, 1) for p in points], [(cx + along[a] * 46, cy + around[b] * 92) for a, b in at],
                           outward=(face - (0, hind[:, 1].mean(), face[2] + 3)) * (side, 1, 1), island="cheek", attrs=[(along[a], around[b]) for a, b in at], mirrored=side < 0)
        fx, fy = LAYOUT["funnel"]
        for k, (a, b) in enumerate(((1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (6, 3), (7, 4))):
            names = [(0, a), (1, b), (1, (1, 2, 2, 3, 3, 4, 5)[k]), (0, a + 1)]
            points = [rim[j + 1] * (0.985, 1, 1) if i == 0 else inner[j] for i, j in names]
            spots = [(fx + (0 if i == 0 else 50), fy + 0.5 + 90 * (around[j + 1] if i == 0 else j / 5)) for i, j in names]
            face = np.mean(points, axis=0)
            cheeks.add([fold(p) * (side, 1, 1) for p in points], spots, outward=((0, hind[:, 1].mean(), face[2] - 3) - face) * (side, 1, 1), island="funnel",
                       attrs=[(float(i), around[j + 1] if i == 0 else j / 5) for i, j in names], mirrored=side < 0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = RINGS[4], RINGS[5]
    centre, normal, _, _ = frame_of([a[4], b[4], b[5], a[5]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.35)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    snout, jaw, _ = (model.bone(name, "body", CHEEK_PIVOT) for name in ("snout", "jaw", "cheeks"))
    gills = [model.bone(f"gill_{i + 1}", "body", pivot) for i, pivot in enumerate(GILL_PIVOTS)]
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft(RINGS, DENSITY, anchor=RIDGE)
    for i, flat in enumerate(loft.flat):
        flat[:, 0] = WAY[i] * DENSITY
        flat[:, 1] = (SHARES[i] - 0.5) * GIRTHS[i] * DENSITY  # the middle of the flank is a straight line on the picture
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat).min(axis=0)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        pair = RINGS[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        if i < HINGE:
            mesh = jaw if k >= RIDGE and i >= MOUTH else snout
        elif i < GILL[-1]:
            mesh = gills[sum(i >= ring for ring in GILL)]
        else:
            mesh = meshes[sum(i >= first for first in (FRONT, REAR, TAIL))]
        skin(mesh, points, flat, attrs, side, inside)

    # The tip of the snout.
    ring, (nx, ny) = RINGS[0], LAYOUT["nose"]
    for side in (1, -1):
        for names in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 7), (0, 7, 8, 9)):
            snout.add([ring[k] * (side, 1, 1) for k in names], [(nx + ring[k, 0] * DENSITY, ny + (ring[0, 1] - ring[k, 1]) * DENSITY) for k in names], outward=(0, 0, -1), island="nose",
                      attrs=[(ring[k, 0], ring[k, 1]) for k in names], mirrored=side < 0)
    add_mouth(model)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip((FRONT, REAR, TAIL), meshes[1:]):
        ring = RINGS[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[4, 0]
        sleeve = Loft([(ring - centre) * (0.88, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=RIDGE)
        sleeve.flat = [loft.flat[index] - (1.6, 0), loft.flat[index]]
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: tiny low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(6) * 60)
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.70, a, 0.15) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            snout.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FRONT), "rear": (FRONT, REAR), "tail": (REAR, TAIL), "caudal_fin": (TAIL, len(RINGS) - 1)},
                  mouth=0, lip=RIDGE, eye=[eye_point(1.0, a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], without=("snout", "jaw", "cheeks", *(f"gill_{i}" for i in range(1, 6))), tolerance=0.0056)
    for side in (1, -1):
        model.far["body"].add([ring[k] * (side, 1, 1) for k in (0, 3, 6, 9)], [(nx + ring[k, 0] * DENSITY, ny + (ring[0, 1] - ring[k, 1]) * DENSITY) for k in (0, 3, 6, 9)], outward=(0, 0, -1), island="nose", mirrored=True)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

DARK, PALE, WHITE = (78, 73, 65), (152, 149, 136), (214, 211, 200)


def hide(colour, a, b, seed, strength=1.0):
    """Broad soft patches, and finer ones that are hardly seen. `a`, `b` in units."""
    warp = noise(a * 0.14, b * 0.14, seed + 1) * 2
    large = 0.6 * noise(a * 0.13 + warp, b * 0.18, seed) + 0.4 * noise(a * 0.42, b * 0.50 + warp, seed + 2)
    return colour * (1 + strength * (0.24 * (large - 0.5) + 0.10 * (noise(a * 1.5, b * 1.5, seed + 3) - 0.5)))[..., None]


def torn(a, b, seed):
    """A field 0..1 whose level lines are ragged like the edges of the patches on the hide."""
    return 0.50 * noise(a * 0.22, b * 0.34, seed) + 0.32 * noise(a * 0.62, b * 0.85, seed + 1) + 0.18 * noise(a * 1.5, b * 1.8, seed + 2)


def paint_skin(attrs):
    y, d, k, t = attrs[..., 1] / LENGTH, attrs[..., 2] / LENGTH + 0.5, attrs[..., 3], attrs[..., 5]
    along, round_ = np.interp(d, STATIONS, WAY), t * np.interp(d, STATIONS, GIRTHS)
    colour = ramp(t, [0, 0.30, 0.50, 0.70, 0.86, 1.0], [(118, 113, 102), (108, 102, 91), (102, 96, 85), (110, 104, 93), (142, 137, 125), (176, 171, 159)])
    colour = hide(colour, along, round_, 11)

    # The back is washed out to a pale grey with a ragged edge, through which a chain of dark patches runs.
    field = torn(along, round_, 31)
    reach = np.interp(d, [0.0, 0.03, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80], [0.25, 0.18, 0.12, 0.28, 0.37, 0.36, 0.30, 0.10])
    wash = step(-0.012, 0.012, reach + 0.34 * (field - 0.5) - t)
    strength = np.interp(d, [0, 0.10, 0.20, 0.30, 0.55, 0.75, 0.82], [0.30, 0.30, 0.55, 0.72, 0.62, 0.40, 0.0])
    colour = mix(colour, hide(np.broadcast_to(np.array(PALE, float), colour.shape), along, round_, 17, 0.8), strength * wash)
    chain = torn(along + 40, round_ * 1.3, 53) - 1.9 * np.abs(t - np.interp(d, [0.15, 0.30, 0.55, 0.80], [0.13, 0.20, 0.21, 0.24]))
    colour = mix(colour, DARK, 0.72 * step(0.41, 0.45, chain) * np.interp(d, [0.20, 0.27, 0.70, 0.78], [0, 1, 1, 0]))
    # Below, on the dark flank, single pale patches.
    spot = torn(along * 1.15 + 90, round_ * 1.15, 71)
    colour = mix(colour, (140, 136, 123), 0.55 * step(0.665, 0.695, spot) * (t > 0.3) * step(0.17, 0.24, d) * step(0.80, 0.72, d))
    # Whitish patches under throat and belly.
    under = torn(along + 11, round_ * 0.8, 97) + 0.9 * (t - np.interp(d, [0.0, 0.05, 0.12, 0.30, 0.60, 0.80], [0.84, 0.86, 0.93, 0.97, 0.98, 1.10]))
    colour = mix(colour, hide(np.broadcast_to(np.array(WHITE, float), colour.shape), along, round_, 23, 0.4), np.interp(d, [0.05, 0.14], [0.34, 0.68]) * step(0.50, 0.54, under) * (t > 0.6))

    # The snout: its sides dark, pores over it.
    pores = noise(along * 2.6, round_ * 2.6, 131)
    colour = mix(colour, (70, 66, 60), 0.34 * step(0.74, 0.86, pores) * step(0.050, 0.030, d))
    # Fine creases across the skin of the head and the gills, seen as soft shading.
    crease = np.sin(along * 3.3 + 2.2 * noise(along * 0.3, round_ * 0.35, 141))
    colour *= (1 + 0.022 * crease * np.interp(d, [0.09, 0.12, 0.24, 0.32], [0, 1, 1, 0]))[..., None]
    # Form: the back a little darker along its middle, the foot of the flank in shadow.
    colour *= (1 - 0.09 * step(0.05, 0.0, t) * (d > 0.1) - 0.05 * np.exp(-((t - 0.68) / 0.12) ** 2) * (d > 0.12) * (d < 0.75))[..., None]

    # Eye socket and brow, the tiny spiracle behind.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (142, 137, 124), 0.55 * step(2.5, 1.7, lid))
    colour = mix(colour, (54, 50, 46), 0.70 * step(1.7, 1.15, lid))
    # Nostril, low on the side of the snout.
    nostril = np.hypot((d - 0.0265) / 0.0036, (y - 0.0800 - 0.35 * (d - 0.0265)) / 0.0016)
    colour = mix(colour, (36, 33, 31), 0.9 * step(1.25, 0.8, nostril))

    # The slit of the mouth between pale lips, up to its corner.
    line = np.interp(d, STATIONS[MOUTH:HINGE + 1], [MOUTH_LINE[i] for i in range(MOUTH, HINGE + 1)])
    ahead = d < STATIONS[MOUTH] + 0.0005
    shut = np.hypot(np.maximum(d - MOUTH_END, 0), y - line)
    lower = k >= RIDGE
    colour = mix(colour, (178, 174, 161), (0.22 + 0.30 * lower) * step(0.0062, 0.0030, shut) * ~ahead)
    colour = mix(colour, (36, 33, 31), 0.93 * ~lower * step(0.0026, 0.0014, shut) * ~ahead)
    fold, _ = paintkit.polyline_distance(d, y, [(MOUTH_END, 0.0625), (0.1035, 0.0570), (0.1050, 0.0490)])
    colour *= (1 - 0.25 * step(0.0026, 0.0010, fold))[..., None]

    # Five gill slits, nearly right round: a pale edge in front, the dark gap, a shadow behind.
    for i, at in enumerate(SLITS):
        start, end = (0.075, 0.070, 0.070, 0.080, 0.100)[i], (0.965, 0.955, 0.940, 0.915, 0.880)[i]
        inside = step(start, start + 0.05, t) * step(end, end - 0.04, t)
        bow = d - at + 0.0004
        colour = mix(colour, (150, 145, 131), 0.50 * inside * step(-0.0062, -0.0042, bow) * step(-0.0016, -0.0024, bow))
        colour = mix(colour, (34, 31, 29), 0.88 * inside * step(-0.0023, -0.0015, bow) * step(0.0011, 0.0005, bow))
        colour *= (1 - 0.20 * inside * (bow > 0.0008) * step(0.0065, 0.0020, bow))[..., None]

    # The keel: its upper side catches the light, below it lies a shadow.
    keel = step(0.705, 0.765, d) * step(0.858, 0.830, d)
    colour *= (1 + 0.06 * keel * step(1.0, 0.1, np.abs(k - 5.5) * 1.6) - 0.16 * keel * step(1.0, 0.1, np.abs(k - 6.6) * 1.5))[..., None]
    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.280) / 0.056, (y - 0.0360) / 0.0110)
    pelvic = np.hypot((d - 0.578) / 0.040, (y - 0.0320) / 0.0080)
    on_back = np.interp(d, [0.360, 0.400, 0.470, 0.505, 0.655, 0.680, 0.700, 0.722], [0, 1, 1, 0, 0, 1, 1, 0])
    colour *= (1 - 0.20 * step(1.2, 0.6, pectoral) - 0.15 * step(1.2, 0.6, pelvic) - 0.20 * step(2.0, 0.6, round_) * on_back)[..., None]
    return mix(colour * np.interp(d, [0.66, 0.78], [1.06, 0.95])[..., None], tail_ground(d, y), step(0.790, 0.825, d))


def tail_ground(p, q):
    """The tail fin: dark grey-brown, a little paler near its root."""
    colour = ramp(q, [-0.04, 0.02, 0.08, 0.14, 0.27], [(100, 95, 86), (110, 104, 94), (108, 102, 91), (98, 92, 83), (82, 78, 71)])
    return hide(colour, p * LENGTH, q * LENGTH, 71, 1.2)


def paint_eye(attrs):
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = np.broadcast_to(np.array((24, 23, 24), float), (*a.shape, 3)).copy()
    colour = mix(colour, (92, 84, 72), step(0.62, 0.80, rim))
    return mix(colour, (206, 208, 204), 0.9 * (np.hypot(a + 0.25, b - 0.30) < 0.22))


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    ground = lambda colour: np.broadcast_to(np.array(colour, float), (*p.shape, 3)).copy()
    patches = torn(a * 1.1 + 13, b * 0.8, sum(map(ord, name)))
    if name == "caudal":
        colour = tail_ground(p, q)
        colour = mix(colour, (132, 128, 116), 0.42 * step(0.58, 0.62, patches))
        return colour * (1 - 0.20 * step(0.0060, 0.0010, edge))[..., None]
    if name in ("pectoral", "pelvic"):
        colour = hide(ground((112, 107, 96)), a, b, 79)
        colour = mix(colour, (160, 157, 144), 0.62 * step(0.47, 0.51, patches))
        colour = mix(colour, (84, 79, 71), 0.55 * step(0.0075, 0.0015, edge) * (p > 0.01))
        return colour * (1 - 0.15 * step(0.02, -0.005, p))[..., None]
    if name.endswith("_under"):
        colour = hide(ground((190, 187, 176)), a, b, 83, 0.6)
        colour = mix(colour, (140, 135, 123), 0.55 * step(0.60, 0.64, patches))
        return mix(colour, (104, 99, 89), 0.60 * step(0.0085, 0.0015, edge + 0.004 * (patches - 0.5)) * (p > 0.0))
    colour = hide(ground((92, 87, 78)), a, b, 61, 1.2)
    colour = mix(colour, (140, 136, 123), 0.50 * step(0.55, 0.59, patches))
    if name == "dorsal_1":
        colour = mix(colour, (66, 62, 56), 0.45 * step(0.205, 0.262, q))
    return colour * (1 - 0.22 * step(0.0060, 0.0010, edge))[..., None]


def paint_nose(attrs):
    colour = ramp(attrs[..., 1] / LENGTH, [0.085, 0.092, 0.100], [(132, 127, 115), (112, 106, 95), (112, 107, 96)])
    return hide(colour, attrs[..., 0] * 2, attrs[..., 1] * 2, 151)


def paint_vault(attrs):
    """Palate and floor of the mouth: white, a dark band of tiny teeth behind the lip."""
    x, way = attrs[..., 0], attrs[..., 1]
    colour = ramp(way, [0, 4, 9], [(226, 224, 218), (222, 219, 213), (206, 202, 196)])
    edge = np.minimum(way, np.interp(way, [0, 9], [RINGS[MOUTH][RIDGE, 0], RINGS[HINGE][RIDGE, 0]]) - x)
    colour = mix(colour, (120, 112, 104), 0.55 * step(0.35, 0.60, edge) * step(1.15, 0.90, edge))
    return hide(colour, x, way, 97, 0.35)


def paint_gullet(attrs):
    """Pale gill arches from above to below, between them the black gaps with their rakers."""
    a, t = attrs[..., 0], attrs[..., 1]
    ends = [(slit - STATIONS[HINGE]) * LENGTH + 0.9 for slit in SLITS]
    starts = [-1.0, *ends[:-1]]
    colour = np.broadcast_to(np.array((212, 207, 200), float), (*a.shape, 3)).copy()
    colour = hide(colour, a, t * 16, 171, 0.35)
    for i, (first, last) in enumerate(zip(starts, ends)):
        dark = max(last - 2.15 if i == 0 else first + 0.62, first)
        inside = (a >= first - 0.01) & (a <= last + 0.01)
        high = step(0.10, 0.15, t) * step(0.93, 0.88, t)
        gap = inside * high * step(dark - 0.12, dark + 0.12, a)
        colour = mix(colour, (30, 26, 27), 0.95 * gap)
        colour = mix(colour, (74, 60, 56), 0.50 * gap * (np.floor(t * 62 / 2) % 2 == 0) * step(last - 0.3, last - 0.7, a))
    return colour


def paint_wall(attrs):
    return ramp(attrs[..., 1] / LENGTH, [0.0, 0.07, 0.14], [(70, 61, 58), (24, 21, 22), (52, 45, 43)])


def paint_funnel(attrs):
    """Inside of the wide open mouth: white, folded, the rim dotted dark."""
    a, t = attrs[..., 0], attrs[..., 1]
    colour = ramp(a, [0, 0.12, 0.6, 1], [(240, 238, 232), (234, 232, 226), (222, 218, 211), (196, 191, 184)])
    colour = mix(colour, (112, 102, 96), 0.60 * step(0.60, 0.66, torn(a * 13, t * 22, 181)) * step(0.02, 0.08, a) * step(0.55, 0.30, a))
    return hide(colour, a * 7, t * 18, 187, 0.4)


def paint_cheek(attrs):
    """Outside of the funnel: a thin white lip, a pale band, then the brown hide of the head."""
    a, t = attrs[..., 0], attrs[..., 1]
    colour = hide(ramp(t, [0, 0.35, 0.7, 1.0], [(110, 104, 93), (102, 96, 85), (110, 104, 93), (166, 161, 149)]), a * 8, t * 18, 191)
    colour = mix(colour, (164, 160, 147), 0.65 * step(-0.03, 0.03, 0.30 + 0.45 * (torn(a * 8, t * 18, 193) - 0.5) - a))
    crease = np.sin(a * 27 + 2 * noise(a * 3, t * 7, 195))
    colour *= (1 + 0.04 * crease)[..., None]
    return mix(colour, (232, 229, 221), 0.9 * step(0.075, 0.035, a))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    for island, painter in (("skin", paint_skin), ("eye", paint_eye), ("nose", paint_nose), ("roof", paint_vault), ("floor", paint_vault), ("gullet", paint_gullet), ("wall", paint_wall),
                            ("funnel", paint_funnel), ("cheek", paint_cheek)):
        show(island, painter)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. Seven metres of shark cruise at walking pace, one slow beat after the other.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
PLACES = [0, 0.20, 0.49, 0.735, 0.805, 1.0]
CALM = (PLACES, [0.014, 0.006, 0.020, 0.060, 0.076, 0.128])


def undulate(clip, amplitude, wave, share=1.0):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round; the body turns about 0.25
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(0.25, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    idle = animkit.Clip(5.0, 40)
    undulate(idle, CALM, 1.30, 0.30)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.8 * sine(phase, 1, 60), 0, s * 3.0 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 1.5 * sine(phase, 1, 90)))
    clips["idle"] = idle

    swim = animkit.Clip(2.5, 40)
    undulate(swim, CALM, 1.30)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (1 + 2.0 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 2))
    clips["swim"] = swim

    dart = animkit.Clip(1.0, 32)
    undulate(dart, (PLACES, [0.022, 0.009, 0.030, 0.082, 0.102, 0.168]), 1.25)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: a few heavy beats that lift the tail and let it fall, then a pause.
    flop = animkit.Clip(4.0, 60)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.25) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    ground = LENGTH * (OUTLINE("w", 0.30) - float(top(0.35) + bot(0.35)) / 2)  # from the axis of the roll down to the ground
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 1.2 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("rear", -11), ("tail", -11), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 5 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 10 * max(0.0, curl(phase)), -10))
    clips["flop"] = flop

    # Straining plankton: the mouth a wide hoop, the throat ballooned, every gill slit open. The game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("snout", "rotation", (-SNOUT_UP, 0, 0))
    gape.hold("jaw", "rotation", (JAW_DOWN, 0, 0))
    gape.hold("jaw", "position", (0, -JAW_SINK * LENGTH, 0))
    gape.hold("jaw", "scale", (JAW_WIDE, 1, 1))
    gape.hold("cheeks", "scale", tuple(FOLD))
    for i, ((wide, deep), ahead) in enumerate(zip(FLARE, SPREAD), 1):
        gape.hold(f"gill_{i}", "scale", (wide, deep, 1))
        gape.hold(f"gill_{i}", "position", (0, 0, -ahead))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shark, fin_parts = build()
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in shark.faces()}):
            corners = np.concatenate([face.uvs for face in shark.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(10, 6, 1.0)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
