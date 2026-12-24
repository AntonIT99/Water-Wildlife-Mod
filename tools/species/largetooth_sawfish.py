"""Largetooth sawfish (Pristis pristis): model, texture and animations.

    python tools/species/largetooth_sawfish.py            writes the three asset files
    python tools/species/largetooth_sawfish.py --layout   writes a texture that shows the layout instead

An animal of 300 cm total length at real size, the saw included: 16 units to the block, so 48 units from the
tip of the saw to the tip of the tail. Proportions are shares of that length, `d` behind the tip of the saw and
`y` above the ground, measured on photographs of whole animals from the side, from above and from below.

A ray built like a shark: flat below, with a sharp edge along the head that runs on into the pectoral fins and
as a low keel along the tail. What tells it from the other sawfishes is the first dorsal fin, which begins well
ahead of the pelvic fins, the few large teeth of the saw that reach almost to its base, and the lower lobe of
the tail fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "largetooth_sawfish"
WIDTH, HEIGHT = 512, 512
DENSITY = 16  # texels per unit
SAW_DENSITY = 20
EYE_DENSITY = 28
LENGTH = 48.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.2270, 0.0252, 0.0120, 0.0200),  # inside the saw, so that no gap opens between the two
    (0.2380, 0.0320, 0.0070, 0.0300),
    (0.2530, 0.0390, 0.0045, 0.0370),
    (0.2720, 0.0475, 0.0035, 0.0440),
    (0.2970, 0.0560, 0.0030, 0.0525),
    (0.3340, 0.0665, 0.0030, 0.0625),
    (0.3700, 0.0755, 0.0030, 0.0710),
    (0.4100, 0.0855, 0.0030, 0.0785),
    (0.4500, 0.0940, 0.0030, 0.0810),
    (0.4950, 0.1005, 0.0030, 0.0780),
    (0.5450, 0.1040, 0.0030, 0.0735),
    (0.6000, 0.1020, 0.0040, 0.0670),
    (0.6500, 0.0960, 0.0070, 0.0590),
    (0.7000, 0.0880, 0.0140, 0.0490),
    (0.7400, 0.0818, 0.0207, 0.0407),
    (0.7920, 0.0745, 0.0300, 0.0305),
    (0.8320, 0.0705, 0.0365, 0.0235),
    (0.8620, 0.0690, 0.0410, 0.0180),
    (0.8850, 0.0745, 0.0465, 0.0120),
    (0.9150, 0.0930, 0.0640, 0.0060),
    (0.9450, 0.1130, 0.0990, 0.0010),
])
JOINTS = (0.545, 0.740, 0.885)  # body | rear | tail with the second dorsal fin | tail fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The fourth is the edge between the dark and the white side.
SNOUT_SHAPE = [(0.36, 0.02), (0.68, 0.11), (0.90, 0.36), (1.00, 0.68), (0.88, 0.92), (0.60, 1.00)]
HEAD_SHAPE = [(0.33, 0.03), (0.62, 0.17), (0.85, 0.43), (1.00, 0.76), (0.90, 0.95), (0.66, 1.00)]
BODY_SHAPE = [(0.32, 0.04), (0.61, 0.18), (0.85, 0.43), (1.00, 0.72), (0.90, 0.92), (0.58, 1.00)]
REAR_SHAPE = [(0.34, 0.05), (0.62, 0.20), (0.84, 0.45), (1.00, 0.72), (0.88, 0.90), (0.55, 0.99)]
KEEL_SHAPE = [(0.34, 0.06), (0.60, 0.22), (0.78, 0.47), (1.00, 0.74), (0.84, 0.90), (0.50, 0.98)]
FIN_SHAPE = [(0.40, 0.12), (0.72, 0.27), (0.94, 0.42), (1.00, 0.56), (0.80, 0.74), (0.42, 0.92)]
POINTS = 8
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from the front of the head to trunk, stalk and tail fin."""
    stops = [0.227, 0.272, 0.370, 0.495, 0.600, 0.700, 0.792, 0.862, 0.915]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, KEEL_SHAPE, KEEL_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth is a straight cross slit on the flat underside: the lower jaw is the skin between these two rings, as far out as CORNER.
LIP, HINGE, CORNER = 4, 5, 6


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    return np.array([(fx * OUTLINE("w", d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in points])


# The head widens as fast as it lengthens. The texture advances with the way along the edge, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.2690, share=0.52, long=0.0066, high=0.0046)  # half axes; `share` across the face of the head it lies on
EYE_RIM = 1.30

# The saw: a flat blade that hardly tapers, with rounded edges and a blunt round tip.
SAW = Profile(("top", "bot", "w"), [
    (0.0000, 0.0205, 0.0160, 0.0070),
    (0.0050, 0.0215, 0.0150, 0.0122),
    (0.0140, 0.0220, 0.0145, 0.0142),
    (0.1300, 0.0240, 0.0125, 0.0180),
    (0.2280, 0.0260, 0.0110, 0.0218),
    (0.2420, 0.0265, 0.0110, 0.0225),
])
SAW_SHAPE = [(0.0, 0.0), (0.70, 0.08), (1.0, 0.50), (0.70, 0.92), (0.0, 1.0)]
TEETH = 18  # on each side
TEETH_AT = np.linspace(0.0060, 0.2190, TEETH)
TOOTH = 0.0148  # length of the longest


class Wedge:
    """A stiff fin: a sheet with an outline of its own geometry, thick in the middle of its base and running out
    sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def size(self):
        return (self.high - self.low) * DENSITY

    def uv(self, name, corner):
        p, q = self.points[name][:2]
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + side * h * normal

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                if index and not any(self.points[n][2] for n in names):
                    continue  # a flat piece at the edge is there once, for both sides
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points, thick=0.0):
    return {f"E{i}": (*point, thick) for i, point in enumerate(points, 1)}


# The paired fins are dark above and white below: a hair between the two sides keeps them from showing through each other.
RIM_THICK = 0.0006


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    dorsal_1 = {"F": back(0.550, 0.0), "M": back(0.606, 0.0052), "R": back(0.652, 0.0020),
                **edge_points(over((0.584, 0.0180), (0.616, 0.0450), (0.637, 0.0620), (0.648, 0.0680), (0.655, 0.0665), (0.656, 0.0560), (0.652, 0.0360), (0.655, 0.0180), (0.674, 0.0060), (0.668, 0.0020)))}
    dorsal_2 = {"F": back(0.745, 0.0), "M": back(0.786, 0.0042), "R": back(0.818, 0.0018),
                **edge_points(over((0.771, 0.0170), (0.796, 0.0420), (0.812, 0.0575), (0.821, 0.0625), (0.828, 0.0605), (0.827, 0.0500), (0.822, 0.0320), (0.824, 0.0165), (0.840, 0.0060), (0.834, 0.0020)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.872), "A1": middle(0.915), "A2": (0.955, 0.1140, 0.0)}
    caudal.update(edge_points([(0.866, 0.0665), (0.905, 0.0930), (0.945, 0.1270), (0.974, 0.1500), (0.989, 0.1580), (0.998, 0.1570), (1.000, 0.1470), (0.990, 0.1180), (0.978, 0.0900),
                               (0.968, 0.0680), (0.963, 0.0510), (0.961, 0.0330), (0.955, 0.0170), (0.945, 0.0105), (0.930, 0.0170), (0.906, 0.0340), (0.876, 0.0450)]))
    # Paired fins lie flat: p runs outwards from the plane of symmetry, q forwards.
    plan = lambda points: [(x, -d) for x, d in points]
    pectoral = {"B0": (0.050, -0.362, 0.0020), "B1": (0.050, -0.450, 0.0125), "B2": (0.050, -0.548, 0.0030), "M": (0.108, -0.478, 0.0060),
                **edge_points(plan([(0.0745, 0.378), (0.094, 0.405), (0.130, 0.450), (0.164, 0.489), (0.179, 0.509), (0.182, 0.519), (0.176, 0.526), (0.148, 0.541), (0.120, 0.558), (0.100, 0.573), (0.090, 0.584), (0.081, 0.584), (0.0725, 0.566)]), RIM_THICK)}
    pelvic = {"B0": (0.040, -0.618, 0.0010), "B1": (0.036, -0.660, 0.0060), "B2": (0.030, -0.708, 0.0010),
              **edge_points(plan([(0.0650, 0.628), (0.082, 0.658), (0.091, 0.677), (0.091, 0.684), (0.084, 0.688), (0.064, 0.697), (0.050, 0.712), (0.043, 0.712)]), RIM_THICK)}
    dorsal_faces = ["F E1 M", "M E1 E2 E7", "E2 E3 E6 E7", "E3 E4 E5 E6", "M E7 E8 R", "R E8 E9 E10"]
    dorsal_far = ["F E2 E7 R", "E2 E4 E5 E7", "R E8 E9"]
    order = lambda first, count: " ".join([first, *(f"E{i}" for i in range(1, count + 1))])
    return {
        "dorsal_1": Wedge(dorsal_1, dorsal_faces, dorsal_far, order("F", 10)),
        "dorsal_2": Wedge(dorsal_2, dorsal_faces, dorsal_far, order("F", 10)),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4", "A2 E4 E7 E8", "E4 E5 E6 E7", "A2 E8 E9", "A1 A2 E9 E10", "A1 E10 E11 E16", "E11 E12 E15 E16", "E12 E13 E14 E15", "A0 A1 E16 E17"],
                        ["A0 E1 E3 A2", "A2 E3 E5 E7", "A2 E7 E9", "A0 A2 E9 E11", "A0 E11 E16 E17", "E11 E13 E14 E16"], order("A0", 17)),
        "pectoral": Wedge(pectoral, ["B0 E1 E2 B1", "B1 E2 E3 M", "M E3 E4 E5", "M E5 E6 E7", "M E7 E8 E9", "B1 M E9 B2", "B2 E9 E10 E13", "E10 E11 E12 E13"],
                          ["B0 E1 E3 B2", "B2 E3 E5 E7", "B2 E7 E9", "B2 E9 E11 E13"], order("B0", 13)),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E6", "E2 E3 E4 E5", "E2 E5 E6", "B1 E6 E7 B2", "B2 E7 E8"], ["B0 E1 E3 E5", "B0 E5 E7 B2"], order("B0", 8)),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def level(x, y, droop):
    """Frame of a right fin that lies flat: it sinks outwards by `droop` degrees and is at height y at the distance x."""
    out = np.array([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    up = np.array([-out[1], out[0], 0])
    return np.array([0, (y + x * np.tan(np.radians(droop))) * LENGTH, z(0)]), out, np.array([0, 0, -1.0]), up


PECTORAL, PECTORAL_ROOT = level(0.072, 0.0235, 4.0), (0.066, 0.0235, 0.455)
PELVIC, PELVIC_ROOT = level(0.050, 0.0250, 9.0), (0.050, 0.0250, 0.655)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    i = int(np.searchsorted(STATIONS, EYE["d"])) - 1
    a, b = section(i), section(i + 1)
    _, normal, _, _ = frame_of([a[WIDEST - 2], b[WIDEST - 2], b[WIDEST - 1], a[WIDEST - 1]])
    normal = normal if normal[0] > 0 else -normal
    s = (EYE["d"] - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
    ring = a + (b - a) * s
    spot = ring[WIDEST - 2] + (ring[WIDEST - 1] - ring[WIDEST - 2]) * EYE["share"]
    along = unit(b[WIDEST - 1] - a[WIDEST - 1])  # parallel to the edge of the head
    along = unit(along - normal * np.dot(along, normal))
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


class Packer:
    """Lays the parts of the texture out in rows, the highest first, with room between them."""

    def __init__(self, sizes, gap=5):
        self.corner, x, y, row = {}, gap, gap, 0
        for name, (w, h) in sorted(sizes.items(), key=lambda item: -item[1][1]):
            w, h = int(np.ceil(w)), int(np.ceil(h))
            if x + w + gap > WIDTH:
                x, y, row = gap, y + row + gap, 0
            self.corner[name] = np.array([x, y], float)
            x, row = x + w + gap, max(row, h)
        self.used = y + row


def saw_loft():
    rings = [np.array([(fx * SAW("w", d) * LENGTH, (SAW("top", d) - fy * (SAW("top", d) - SAW("bot", d))) * LENGTH, z(d)) for fx, fy in SAW_SHAPE]) for d in SAW.at]
    return Loft(rings, SAW_DENSITY, anchor=2)


def tooth_length(d):
    return TOOTH * np.interp(d, [0.0, 0.02, 0.05, 0.12, 0.19, 0.225], [0.82, 0.95, 1.0, 0.97, 0.82, 0.62])


def add_saw(model, at):
    mesh, far = model.mesh("saw"), model.far.setdefault("saw", Mesh())
    loft = saw_loft()
    corner = at["saw"] - loft.bounds()[0]
    for i, k, side, points, flat, attrs in loft.quads():
        inside = (0, (SAW("top", 0.1) + SAW("bot", 0.1)) / 2 * LENGTH, np.mean([p[2] for p in points]))
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="saw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):  # the blunt tip
        for corners in ((0, 1, 3, 4), (1, 2, 3)):
            mesh.add([loft.rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="saw", mirrored=True)
    # From afar the blade is a flat slab.
    first, last = 1, len(loft.rings) - 1
    for side in (1, -1):
        for a, b in ((0, 2), (2, 4)):
            corners = [(first, a), (last, a), (last, b), (first, b)]
            far.add([loft.rings[i][k] * (side, 1, 1) for i, k in corners], [loft.flat[i][k] + corner for i, k in corners], outward=(0, 1 if a == 0 else -1, 0), island="saw", mirrored=True)
    # The teeth: low roofs of two faces, a ridge above and sharp at the side. Those at the tip point forwards.
    middle = lambda d: float(SAW("top", d) + SAW("bot", d)) / 2
    u, v = at["tooth"]
    owner = True
    for n, d in enumerate(TEETH_AT):
        root, reach = float(SAW("w", d)) - 0.0012, float(tooth_length(d))
        lean = np.interp(n, [0, 1, 3, TEETH - 1], [-0.0060, -0.0022, -0.0008, 0.0004])
        half, ridge = 0.0026, 0.0026
        place = lambda x, y, at_d: np.array([x, y, 0]) * LENGTH + (0, 0, z(at_d))
        front, back_, high = place(root, middle(d), d - half), place(root, middle(d), d + half), place(root - 0.0008, middle(d) + ridge, d)
        point = place(root + reach, middle(d) - 0.0004, d + lean)
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for low, facing, row in ((front, -1, 0), (back_, 1, 5)):
                uvs = [(u, v + row), (u, v + row + 4), (u + 14, v + row + 2)]
                mesh.add([low * flip, high * flip, point * flip], uvs, outward=(0, 0.6, facing), island="tooth", attrs=[(a - u, b - v) for a, b in uvs], mirrored=not owner)
            owner = False
    # From afar both rows of teeth are cut out of one flat strip each.
    u, v = at["teeth_far"]
    ends = TEETH_AT[0] - 0.009, TEETH_AT[-1] + 0.005
    for side in (1, -1):
        corners = [(ends[0], 0), (ends[1], 0), (ends[1], TOOTH + 0.001), (ends[0], TOOTH + 0.001)]
        root = lambda d: float(np.interp(d, [0.0, 0.0140, 0.2280], [0.0130, 0.0142, 0.0218])) - 0.0012
        points = [np.array([(root(d) + x) * side * LENGTH, middle(d) * LENGTH, z(d)]) for d, x in corners]
        uvs = [(u + (d - ends[0]) * LENGTH * SAW_DENSITY, v + x * LENGTH * SAW_DENSITY) for d, x in corners]
        far.add(points, uvs, outward=(0, 1, 0), island="teeth_far", attrs=corners, mirrored=side < 0)


def add_mouth(model, rings, at):
    """Palate and throat in the head, the floor of the mouth and the bands of flat teeth. All of it lies hidden while the mouth is shut."""
    body, jaw = model.mesh("body"), model.mesh("jaw")
    lip, hinge = rings[LIP][[7, 6]], rings[HINGE][[7, 6]]
    u, v = at["mouth"]
    wide, long = lip[1][0], hinge[0][2] - lip[0][2]
    roof = 0.95

    def add(mesh, points, places, outward, side):
        flip = np.array([side, 1, 1])
        uvs = [(u + a * DENSITY, v + b * DENSITY) for a, b in places]
        mesh.add([np.asarray(p) * flip for p in points], uvs, outward=np.asarray(outward) * flip, island="mouth", attrs=[(a - u, b - v) for a, b in uvs], mirrored=side < 0 or places[0][1] > 5)
    up = lambda p, rise, aft=0.0, narrow=1.0: np.array([p[0] * narrow, p[1] + rise, p[2] + aft])
    for side in (1, -1):
        # In the head: the wall behind the upper lip with its teeth, the palate and the wall at the corner.
        add(body, [lip[0], lip[1], up(lip[1], roof, 0.25, 0.92), up(lip[0], roof, 0.25)], [(0, 0), (wide, 0), (wide, 0.95), (0, 0.95)], (0, 0, 1), side)
        add(body, [up(lip[0], roof, 0.25), up(lip[1], roof, 0.25, 0.92), up(hinge[1], 0.35, 0.3, 0.92), up(hinge[0], 0.35, 0.3)], [(0, 0.95), (wide, 0.95), (wide, 0.95 + long), (0, 0.95 + long)], (0, -1, 0), side)
        add(body, [lip[1], hinge[1], up(hinge[1], 0.35, 0.3, 0.92), up(lip[1], roof, 0.25, 0.92)], [(0.2, 1.4), (0.2, 1.4 + long * 0.6), (0.6, 1.4 + long * 0.6), (0.9, 1.4)], (-1, 0, 0), side)
        # On the lower jaw: a low rim with the lower teeth, the floor and the side.
        shift = 1.1 + long
        for points, places, outward in (
                ([lip[0], lip[1], up(lip[1], 0.26, 0.05, 0.96), up(lip[0], 0.30, 0.05)], [(0, 0), (wide, 0), (wide, 0.3), (0, 0.3)], (0, 0, -1)),
                ([up(lip[0], 0.30, 0.05), up(lip[1], 0.26, 0.05, 0.96), up(hinge[1], 0.12, 0, 0.96), up(hinge[0], 0.12)], [(0, 0.3), (wide, 0.3), (wide, 0.3 + long), (0, 0.3 + long)], (0, 1, 0)),
                ([lip[1], hinge[1], up(hinge[1], 0.12, 0, 0.96), up(lip[1], 0.26, 0.05, 0.96)], [(0.2, 0.8), (0.2, 0.7 + long * 0.6), (0.5, 0.7 + long * 0.6), (0.5, 0.8)], (1, 0, 0))):
            flip = np.array([side, 1, 1])
            uvs = [(u + a * DENSITY, v + (shift + b) * DENSITY) for a, b in places]
            jaw.add([np.asarray(p) * flip for p in points], uvs, outward=np.asarray(outward) * flip, island="mouth", attrs=[(a - u, b - v) for a, b in uvs], mirrored=side < 0)


def mouth_size():
    a, b = section(LIP), section(HINGE)
    return a[CORNER, 0] * DENSITY, 2 * (1.25 + b[0, 2] - a[0, 2]) * DENSITY


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.45)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.42))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    rings = [section(i) for i in range(len(STATIONS))]
    model.bone("saw", "body", (0, float(SAW("top", 0.23) + SAW("bot", 0.23)) / 2 * LENGTH, z(0.23)))
    jaw = model.bone("jaw", "body", (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "rear", "dorsal_1"), ("dorsal_fin_2", "tail", "dorsal_2")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, (x, y, d) in (("pectoral", "body", PECTORAL_ROOT), ("pelvic", "rear", PELVIC_ROOT)):
        model.bone(f"{name}_left", parent, (-x * LENGTH, y * LENGTH, z(d)))
        model.bone(f"{name}_right", parent, (x * LENGTH, y * LENGTH, z(d)))

    # The skin is two pieces on the texture, so the ring between them is there twice.
    split = FRONT + 1
    source = [*range(split), *range(FRONT, len(rings))]
    loft = Loft([rings[i] for i in source], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = WAY[i] * DENSITY
    front, back = np.concatenate(loft.flat[:split]), np.concatenate(loft.flat[split:])
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    sizes = {"skin": np.ptp(front, axis=0), "skin_back": np.ptp(back, axis=0), "saw": np.subtract(*saw_loft().bounds()[::-1]), "eye": reach * EYE_DENSITY * 2 + 2,
             "tooth": (15, 10), "teeth_far": ((TEETH_AT[-1] - TEETH_AT[0] + 0.014) * LENGTH * SAW_DENSITY, (TOOTH + 0.001) * LENGTH * SAW_DENSITY), "mouth": mouth_size()}
    for name, part in parts.items():
        sizes[name] = part.size()
        if name in ("pectoral", "pelvic"):
            sizes[f"{name}_under"] = part.size()
    pack = Packer(sizes)
    assert pack.used <= HEIGHT, f"the texture would have to be {pack.used} high"
    at = pack.corner
    corner = at["skin"] - front.min(axis=0)
    shift = at["skin_back"] - back.min(axis=0) - corner
    loft.flat = [flat + shift if n >= split else flat for n, flat in enumerate(loft.flat)]
    joints = (0, split, REAR + 1, TAIL + 1)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = jaw if LIP <= i < HINGE and k >= CORNER else meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model, rings, at)
    add_saw(model, at)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        deep = 0.42 * ring[WIDEST, 0]
        sleeve = Loft([(ring - centre) * (0.86, 0.90, 1) + centre - (0, 0, deep), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * deep, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small domes on top of the head, looking up and sideways.
    spot, normal, along, up = eye_frame()
    eye_centre = at["eye"] + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.68, a, 0.17) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0071)

    upright = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright, at[name], name, sides=(1,) if name == "caudal" else (1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright, at[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, at[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, at[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, at[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
            if name == "pectoral":  # broad enough for its white side to count from afar
                parts[name].add_to(model.far[bone], (frame[0] - (0, 0.05, 0), *frame[1:]), at[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

SPINE, BACK, FLANK, RIM = (99, 89, 65), (116, 104, 74), (144, 127, 86), (164, 145, 98)
FIN, FIN_EDGE = (156, 134, 82), (194, 167, 106)
BELLY, BELLY_SHADE, PALE = (221, 213, 193), (197, 186, 162), (206, 192, 156)


def scratches(along, round_, seed, count, reach, breadth):
    """Old scratches: long thin slightly bent lines, most of them running with the body. Strength 0..1."""
    result = np.zeros(np.shape(along))
    r = lambda index, n: float(paintkit.cell_random(index, n, seed))
    for i in range(count):
        x, y = r(i, 0) * WAY[-1], 0.3 + r(i, 1) * 4.5
        length, turn = reach[0] + (reach[1] - reach[0]) * r(i, 2) ** 2, (r(i, 3) - 0.5) * 1.3
        points = [(x + s * length * np.cos(turn), y + s * length * np.sin(turn) + 0.4 * length * (r(i, 4) - 0.5) * s * (1 - s)) for s in (0, 0.33, 0.66, 1)]
        distance, where = paintkit.polyline_distance(along, round_, points)
        worn = step(0.25, 0.55, noise(along * 2.2, round_ * 2.2, seed + i))  # broken in places
        result = np.maximum(result, step(breadth, breadth * 0.5, distance) * np.sin(np.pi * np.clip(where, 0.05, 0.95)) ** 0.5 * worn * (0.5 + 0.5 * r(i, 5)))
    return result


def hide(colour, a, b, seed, strength=1.0):
    """Fine rough skin: soft mottling in two sizes and a faint grain. `a`, `b` in units."""
    warp = noise(a * 0.35, b * 0.35, seed + 1) * 3
    large = 0.6 * noise(a * 0.30 + warp, b * 0.45, seed) + 0.4 * noise(a * 0.9, b * 1.1 + warp, seed + 2)
    grain = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed + 4)
    return colour * (1 + strength * (0.26 * (large - 0.5) + 0.08 * (noise(a * 3.0, b * 3.0, seed + 3) - 0.5) + 0.040 * (grain - 0.5)))[..., None]


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)

    upper = ramp(k, [0.0, 0.8, 2.0, 3.2, 4.2], [SPINE, BACK, (126, 112, 78), FLANK, RIM])
    # the tail is yellower than the trunk, the head a little greyer
    upper = mix(upper, (142, 122, 74), 0.40 * step(0.66, 0.90, d))
    upper = mix(upper, (118, 111, 88), 0.35 * step(0.40, 0.25, d))
    upper = hide(upper, along, round_, 11)
    cloud = noise(along * 0.17 + 3, round_ * 0.26, 7)
    upper *= (1 + 0.20 * (cloud - 0.5))[..., None]
    lower = ramp(k, [4.0, 5.0, 6.0, 7.0], [BELLY_SHADE, (212, 203, 180), BELLY, (226, 219, 200)])
    lower = hide(lower, along, round_, 23, 0.45)
    lower = mix(lower, (205, 188, 146), 0.35 * step(0.70, 0.88, d))

    # The dark side ends in a slightly ragged line just below the edge of the body.
    border = 4.16 + 0.30 * (noise(along * 1.1, 0 * along, 31) - 0.5) + 0.12 * (noise(along * 4.0, 0 * along, 32) - 0.5) + 0.25 * step(0.62, 0.80, d)
    fused = step(0.885, 0.915, d)  # in the tail fin there is no white side
    colour = np.where(((k < border) | (d > 0.890))[..., None], upper, lower)
    colour = mix(colour, (178, 154, 100), 0.75 * fused)
    # The edge itself is worn pale along head and flanks, and shows as a light seam from the side.
    seam = np.interp(d, [0.227, 0.26, 0.38, 0.40, 0.56, 0.60, 0.80, 0.88], [0.7, 0.75, 0.55, 0.0, 0.0, 0.35, 0.45, 0])
    colour = mix(colour, PALE, seam * step(0.42, 0.10, np.abs(k - 3.98)))

    colour = mix(colour, (176, 163, 126), 0.34 * (k < 3.9) * step(0.25, 0.30, d) * scratches(along, round_, 41, 20, (0.8, 4.0), 0.085))
    colour = mix(colour, (78, 70, 52), 0.30 * (k < 3.9) * scratches(along, round_, 57, 10, (0.8, 3.0), 0.095))

    # A low ridge along the middle of the back, and the muscles of trunk and shoulder beside it.
    colour *= (1 + 0.07 * step(0.16, 0.06, round_) - 0.09 * step(0.14, 0.22, round_) * step(0.55, 0.30, round_))[..., None]
    shoulder, _ = paintkit.polyline_distance(d, x, [(0.335, 0.034), (0.375, 0.045), (0.430, 0.051), (0.490, 0.049), (0.560, 0.040)])
    colour *= (1 - 0.11 * step(0.0075, 0.0010, shoulder) * (k < 3.6))[..., None]
    fold, _ = paintkit.polyline_distance(d, x, [(0.340, 0.040), (0.380, 0.052), (0.430, 0.058), (0.480, 0.057)])
    colour *= (1 + 0.08 * step(0.0060, 0.0010, fold) * (k < 3.6))[..., None]
    # Upper side of the head: the furrow where the saw begins, the pale pit in its middle, folds round eye and spiracle.
    above = k < 3.95
    root = np.hypot((d - 0.243) / 0.0085, x / 0.0045)
    colour = mix(colour, PALE, 0.55 * step(1.0, 0.45, root) * above)
    colour *= (1 - 0.12 * step(1.8, 1.0, root) * (root > 1) * above)[..., None]
    side = np.interp(d, [0.227, 0.300], [0.0155, 0.024])
    colour *= (1 - 0.10 * above * step(0.0040, 0.0008, np.abs(x - side)) * step(0.300, 0.265, d))[..., None]
    spot, _, along_eye, _ = eye_frame()
    ex, ez = spot[0] / LENGTH, EYE["d"]
    c, s = unit([along_eye[2], along_eye[0]])
    a, b = (d - ez) * c + (x - ex) * s, -(d - ez) * s + (x - ex) * c
    lid = np.hypot(a / EYE["long"], b / (EYE["high"] * 0.85))
    colour = mix(colour, (164, 149, 110), 0.50 * above * step(2.5, 1.9, lid))
    colour = mix(colour, (72, 64, 48), 0.55 * above * step(1.85, 1.3, lid))
    # Spiracle: a large slanting hole behind the eye and nearer to the middle, its hind rim raised and pale.
    sd, sx = 0.2985, 0.0300
    turn = np.radians(-24)
    a, b = (d - sd) * np.cos(turn) + (x - sx) * np.sin(turn), -(d - sd) * np.sin(turn) + (x - sx) * np.cos(turn)
    hole = np.hypot(a / 0.0088, b / (0.0042 - 0.10 * a))
    colour = mix(colour, (170, 155, 115), 0.55 * above * step(1.95, 1.45, hole))
    colour = mix(colour, (88, 78, 58), 0.7 * above * step(1.30, 1.05, hole))
    colour = np.where((above & (hole < 1.0))[..., None], (36, 31, 29), colour)
    colour = np.where((above & (hole < 0.95) & (b > 0.0010))[..., None], (62, 52, 46), colour)

    # Underside: nostrils, mouth and gill slits.
    below = k > 4.75
    nostril, _ = paintkit.polyline_distance(d, x, [(0.2520, 0.0280), (0.2550, 0.0250), (0.2570, 0.0210), (0.2575, 0.0165)])
    colour = mix(colour, (178, 158, 132), 0.60 * below * step(0.0060, 0.0034, nostril))
    colour = mix(colour, (66, 50, 44), 0.90 * below * step(0.0026, 0.0014, nostril))
    flap, _ = paintkit.polyline_distance(d, x, [(0.2625, 0.0240), (0.2640, 0.0165)])
    colour = mix(colour, (232, 224, 204), 0.6 * below * step(0.0026, 0.0010, flap))
    lip = STATIONS[LIP]
    corner = np.interp(d, STATIONS, [section(i)[CORNER, 0] / LENGTH for i in range(len(STATIONS))])
    front = np.abs(d - lip) + 9 * (x > corner + 0.001)
    slit = np.where((d > lip) & (d < STATIONS[HINGE]), np.abs(x - corner), 9)
    colour = mix(colour, (186, 164, 142), 0.55 * below * step(0.0090, 0.0040, front))
    colour = mix(colour, (70, 50, 46), 0.92 * below * step(0.0026, 0.0014, front))
    colour = mix(colour, (150, 126, 106), 0.45 * below * step(0.0020, 0.0008, slit) * step(0.030, 0.0, d - lip))
    chin = np.abs(d - 0.3110 + 0.30 * np.maximum(x - 0.022, 0))
    colour *= (1 - 0.09 * below * step(0.0024, 0.0008, chin) * (x < corner - 0.002))[..., None]
    for i in range(5):
        at, mid = 0.3985 + 0.0135 * i, 0.0610 - 0.0022 * i
        rise = (x - mid) / (0.0098 - 0.0006 * i)
        curve = at - 0.0022 * rise + 0.0016 * rise ** 2
        inside = (np.abs(rise) < 1) & (k > 4.8)
        ends = np.sqrt(np.clip(1 - rise ** 2, 0, 1))
        colour = mix(colour, (232, 224, 206), 0.55 * inside * (d > curve - 0.0052 * ends) * (d < curve))
        colour = mix(colour, (134, 88, 76), 0.85 * inside * step(0.0022, 0.0010, np.abs(d - curve) / np.maximum(ends, 0.3)))
        colour *= (1 - 0.10 * inside * (d > curve + 0.0014) * (d < curve + 0.0048))[..., None]
    vent = np.hypot((d - 0.690) / 0.011, x / 0.0032)
    colour = mix(colour, (176, 146, 122), 0.55 * (k > 6) * step(1.2, 0.7, vent))

    # Soft shadow at the foot of the dorsal fins.
    on_back = np.interp(d, [0.545, 0.585, 0.640, 0.680, 0.742, 0.770, 0.810, 0.845], [0, 1, 1, 0, 0, 1, 1, 0])
    colour *= (1 - 0.13 * step(0.55, 0.15, round_) * on_back)[..., None]
    return colour


def paint_saw(attrs):
    """The blade: grey-brown skin, a shallow groove on both sides of the middle, a pale edge scalloped between the sockets of the teeth."""
    x, y, d, k = (attrs[..., i] for i in range(4))
    d, share = d / LENGTH + 0.5, x / LENGTH / SAW("w", attrs[..., 2] / LENGTH + 0.5)
    a, b = d * LENGTH, x
    above = k < 2.0
    colour = np.where(above[..., None], ramp(share, [0, 0.45, 0.80, 1.0], [(112, 102, 78), (122, 110, 82), (130, 116, 84), (160, 142, 102)]),
                      ramp(share, [0, 0.6, 1.0], [(220, 211, 190), (212, 201, 177), (190, 174, 140)]))
    colour = mix(colour, (138, 121, 82), 0.30 * above * step(0.10, 0.0, d))
    colour = hide(colour, a, np.where(above, b, b + 7), 61, 0.8)
    colour *= (1 - np.where(above, 0.14, 0.09) * step(0.075, 0.03, np.abs(share - 0.34)) * step(0.004, 0.02, d))[..., None]
    colour *= (1 + 0.06 * above * step(0.10, 0.03, share))[..., None]
    nearest = np.min(np.abs(d[..., None] - TEETH_AT), axis=-1)
    colour = mix(colour, (196, 178, 132), 0.62 * step(0.80 + 0.10 * step(0.0030, 0.0062, nearest), 0.96, share))
    colour = mix(colour, (112, 92, 64), np.where(above, 0.42, 0.32) * step(1.0, 0.35, np.hypot(nearest / 0.0036, (1 - share) / 0.20)))
    colour = mix(colour, (196, 180, 140), 0.45 * step(0.006, 0.0, d))
    return colour


def paint_tooth(attrs):
    """Ivory, brownish in the socket; the hind face is a little darker for its groove."""
    s, row = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0, 2, 5, 14], [(170, 146, 106), (212, 197, 160), (233, 224, 198), (244, 238, 220)])
    return colour * (1 - 0.10 * (row > 4.5))[..., None]


def paint_teeth_far(attrs):
    d, x = attrs[..., 0], attrs[..., 1]
    solid = x < 0.0012
    for n, at in enumerate(TEETH_AT):
        reach = tooth_length(at)
        lean = np.interp(n, [0, 1, 3, TEETH - 1], [-0.0060, -0.0022, -0.0008, 0.0004])
        s = x / reach
        solid |= (s < 1) & (np.abs(d - at - lean * s) < 0.0030 * (1 - 0.70 * s))
    return ramp(x, [0, 0.0020, 0.0050, 0.014], [(168, 148, 106), (205, 189, 150), (228, 218, 190), (240, 233, 212)]), solid


def paint_eye(attrs):
    """A pale golden eye with a dark slanting pupil under a heavy lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-1, 0, 1], [(214, 200, 150), (190, 170, 112), (140, 120, 76)])
    colour = np.where((np.hypot(a / 0.58, (b + 0.05) / 0.50) < 1)[..., None], (24, 21, 20), colour)
    colour = np.where(((np.abs(a + 0.26) < 0.15) & (np.abs(b - 0.24) < 0.17))[..., None], (226, 228, 214), colour)
    colour = np.where((rim > 0.88)[..., None], (58, 51, 40), colour)
    return np.where((rim > 1.10)[..., None], (128, 116, 86), colour)


def paint_fin(name, attrs, part):
    """The upper side runs from the brown of the back at the base to yellow, the underside is white with a dusky edge."""
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    a, b = p * LENGTH, q * LENGTH
    under = name.endswith("_under")
    seed = {"dorsal_1": 71, "dorsal_2": 75, "caudal": 79}.get(name, 83 if "pectoral" in name else 87)
    if name.startswith("dorsal"):
        away = step(0.0, 0.055, q - part.points["F"][1] / LENGTH - 0.004)
    elif name == "caudal":
        spine, _ = paintkit.polyline_distance(p, q, [(0.866, 0.055), (0.905, 0.075), (0.945, 0.110), (0.985, 0.152)])
        away = step(0.004, 0.026, spine)
    else:
        first, last = (0.072, 0.160) if name.startswith("pectoral") else (0.048, 0.086)
        away = step(first, last, p)
    if under:
        colour = ramp(away, [0, 0.4, 1], [(214, 205, 182), BELLY, (216, 204, 174)])
    else:
        colour = ramp(away, [0, 0.45, 1], [(158, 140, 94), (188, 164, 106), (208, 180, 114)] if name.startswith("dorsal") else [(168, 147, 96), (186, 162, 104), (206, 178, 112)] if name == "caudal" else [(134, 119, 82), (146, 128, 82), FIN])
    colour = hide(colour, a, b, seed, 0.45 if under else 0.85)
    # the horny rays inside show as faint streaks towards the edge
    if name.startswith("pectoral"):
        streak = np.arctan2(q + 0.455, p + 0.01) * 24
    elif name.startswith("pelvic"):
        streak = np.arctan2(q + 0.630, p + 0.01) * 18
    elif name == "caudal":
        streak = 1.6 * (b - 0.8 * a)
    else:
        streak = (a - 0.55 * b) * 1.9
    colour *= (1 + (0.022 if under else 0.045) * np.sin(streak * 2) * step(0.003, 0.018, edge))[..., None]
    if name == "caudal":  # flesh runs on into the upper lobe
        colour *= (1 + 0.07 * step(0.012, 0.003, spine) - 0.07 * step(0.010, 0.015, spine) * step(0.026, 0.018, spine))[..., None]
    if under:
        return mix(colour, (170, 148, 104), 0.60 * step(0.0060, 0.0015, edge + 0.003 * (noise(a * 1.4, b * 1.4, 89) - 0.5)))
    return mix(colour, (222, 196, 134) if name in ("dorsal_1", "dorsal_2", "caudal") else FIN_EDGE, 0.65 * step(0.0075, 0.0015, edge + 0.003 * (noise(a * 1.4, b * 1.4, 89) - 0.5)))


def paint_mouth(attrs):
    """Pale flesh with a band of small flat teeth behind the lip, dark towards the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % ((1.1 + (STATIONS[HINGE] - STATIONS[LIP]) * LENGTH) * DENSITY)
    colour = ramp(row, [0, 2, 6, 14, 28, 44], [(196, 172, 152), (190, 160, 144), (172, 132, 122), (138, 96, 92), (84, 56, 56), (48, 33, 34)])
    teeth = (row > 1.5) & (row < 5.5)
    colour = np.where(teeth[..., None], np.where(((np.floor(s / 2) + np.floor(row / 2)) % 2 < 1)[..., None], (224, 214, 192), (198, 184, 160)), colour)
    return colour * (1 + 0.08 * (noise(s * 0.3, row * 0.3, 98) - 0.5))[..., None]


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(i)[:, :2], axis=0).T).sum() for i in range(len(STATIONS))]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("saw", paint_saw)
    show("tooth", paint_tooth)
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    for island in ("dorsal_1", "dorsal_2", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(model.far["saw"].faces, "teeth_far", WIDTH, HEIGHT)
    teeth, solid = paint_teeth_far(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It swims like a shark, with rear and tail; the pectoral fins stay level and the saw in line with the head.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 32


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
    # animated positions count X the other way round; the body turns about 0.42
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(0.42, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    along = [0, 0.25, 0.545, 0.70, 0.832, 0.885, 1.0]

    # Lying on the ground: the mouth and the spiracles pump water over the gills, the tail hardly stirs.
    idle = animkit.Clip(4.0, 40)
    for bone, degrees, lag in (("rear", 0.5, 0), ("tail", 0.9, 50), ("caudal_fin", 1.8, 90)):
        idle.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * sine(phase, 1, l), 0))
    idle.rotate("jaw", lambda phase: (1.8 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, -s * 0.8 * max(0.0, sine(phase, 2, 40))))
    clips["idle"] = idle

    swim = animkit.Clip(1.6, 32)
    undulate(swim, (along, [0.016, 0.008, 0.017, 0.040, 0.066, 0.079, 0.112]), 1.25)
    clips["swim"] = swim

    dart = animkit.Clip(0.7, 28)
    undulate(dart, (along, [0.026, 0.012, 0.028, 0.062, 0.096, 0.112, 0.155]), 1.25)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, -sign * 5))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    for fin in ("dorsal_fin_1", "dorsal_fin_2"):
        dart.hold(fin, "scale", (1, 0.86, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a pause.
    flop = animkit.Clip(2.4, 48)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.30) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 1.45 + 0.9 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("rear", -13), ("tail", -12), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 14 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.12, 1, 1))
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 0, 10 + 12 * max(0.0, curl(phase))))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


def painted_faces(model):
    """All that own a place on the texture: the near model and the strip of teeth that is only seen from afar."""
    return model.faces() + [face for face in model.far["saw"].faces if face.island == "teeth_far"]


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = painted_faces(model)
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
    count = paintkit.coverage(painted_faces(model), WIDTH, HEIGHT)
    for face in painted_faces(model):
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(5, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
