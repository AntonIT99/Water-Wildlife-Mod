"""Rabbit fish (Chimaera monstrosa): model, texture and animations of female and male.

    python tools/species/rabbit_fish.py            writes the asset files
    python tools/species/rabbit_fish.py --layout   writes a texture that shows the layout instead

An adult of 90 cm with the thread at the end of the tail, at real size: 16 units to the block, so 14.4 units.
Proportions are shares of that length, `d` behind the tip of the snout and `y` above the ground, measured on
photographs of living animals from the side and on one beside a ruler, breadths on views from the front.

The male has the same shape and colours and, on bones without faces in the female (`Model.male`), a hooked clasper
on the forehead and a pair of long forked ones behind the pelvic fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, polyline_distance, step

NAME = "rabbit_fish"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a pale line of the marbling is three texels wide
UNDER_DENSITY = 36  # the plain undersides of the pectoral fins need less
LENGTH = 14.4


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk, tail and thread: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0560, 0.0390, 0.0120),
    (0.004, 0.0640, 0.0325, 0.0205),
    (0.013, 0.0735, 0.0265, 0.0285),
    (0.029, 0.0860, 0.0190, 0.0345),
    (0.047, 0.0965, 0.0155, 0.0385),
    (0.066, 0.1045, 0.0150, 0.0400),
    (0.086, 0.1105, 0.0160, 0.0405),
    (0.108, 0.1155, 0.0170, 0.0400),
    (0.135, 0.1190, 0.0165, 0.0395),
    (0.172, 0.1200, 0.0145, 0.0385),
    (0.210, 0.1190, 0.0140, 0.0370),
    (0.250, 0.1170, 0.0145, 0.0350),
    (0.295, 0.1145, 0.0175, 0.0315),
    (0.335, 0.1120, 0.0245, 0.0275),
    (0.375, 0.1095, 0.0350, 0.0230),
    (0.420, 0.1060, 0.0455, 0.0190),
    (0.485, 0.1015, 0.0570, 0.0145),
    (0.550, 0.0970, 0.0650, 0.0108),
    (0.618, 0.0925, 0.0705, 0.0078),
    (0.700, 0.0880, 0.0745, 0.0052),
    (0.800, 0.0843, 0.0772, 0.0032),
    (0.900, 0.0822, 0.0780, 0.0020),
    (1.000, 0.0808, 0.0786, 0.0011),
])
STATIONS = OUTLINE.at
JOINTS = (0.210, 0.420, 0.618, 0.800)  # body | rear | tail | tail fin | thread
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
SNOUT_SHAPE = [(0.42, 0.05), (0.76, 0.17), (0.95, 0.35), (1.00, 0.55), (0.91, 0.75), (0.68, 0.92), (0.35, 1.00)]
HEAD_SHAPE = [(0.40, 0.02), (0.72, 0.10), (0.93, 0.25), (1.00, 0.47), (0.94, 0.70), (0.72, 0.89), (0.37, 0.985)]
BODY_SHAPE = [(0.27, 0.02), (0.56, 0.12), (0.85, 0.30), (1.00, 0.54), (0.93, 0.77), (0.69, 0.93), (0.35, 0.99)]
TAIL_SHAPE = [(0.40, 0.045), (0.74, 0.16), (0.94, 0.32), (1.00, 0.50), (0.93, 0.68), (0.72, 0.84), (0.38, 0.96)]
POINTS, WIDEST = 9, 4
SLIM = (0, 2, 4, 6, 8)    # points of a ring that the slender hind part uses
THREAD = (0, 4, 8)


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d):
    """Half ring across the body, in units. The cross-section passes gradually from snout to head, trunk and tail."""
    stops, shapes = [0.012, 0.050, 0.095, 0.170, 0.330, 0.480], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    shape = [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]
    return np.array([(fx * OUTLINE("w", d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


RINGS = np.array([section(d) for d in STATIONS])
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE.columns["w"])))]) * LENGTH
ARCS = np.concatenate([np.zeros((len(RINGS), 1)), np.cumsum(np.hypot(*np.moveaxis(np.diff(RINGS[..., :2], axis=1), 2, 0)), axis=1)], axis=1)
GIRTH = ARCS[:, -1]
SPLIT = int(np.flatnonzero(STATIONS == JOINTS[1])[0]) + 1  # the skin is two pieces on the texture; the ring between them is there twice


def ring_at(d):
    """The skin between two rings, as the mesh has it."""
    return np.array([[np.interp(d, STATIONS, RINGS[:, k, c]) for c in range(3)] for k in range(POINTS)])


def k_at(d, y):
    """Which place of the ring at `d` lies at the height `y`."""
    return float(np.interp(-y * LENGTH, -ring_at(d)[:, 1], np.arange(POINTS)))


def on_skin(d, k):
    ring = ring_at(d)
    return np.array([np.interp(k, np.arange(POINTS), ring[:, c]) for c in range(3)])


def round_at(d, k):
    """Way over the skin from the middle of the back to a place, in units."""
    return float(np.interp(k, np.arange(POINTS), [np.interp(d, STATIONS, ARCS[:, j]) for j in range(POINTS)]))


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = ring_at(d)[WIDEST:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


EYE = dict(d=0.0670, y=0.0755, radius=0.0208 * LENGTH)
SLIT = 0.1135       # the one gill opening, behind its flap
MOUTH = dict(front=0.0340, corner=0.0560, half=0.0205)

LAYOUT = {"skin": (2, 2), "skin_back": (2, 128), "dorsal_1": (377, 2), "spine": (449, -2), "pectoral": (299, 165), "eye": (0, 0),
          "dorsal_2": (327, 101), "dorsal_2_rear": (119, 178), "pectoral_under": (415, 164), "pelvic": (63, 186), "caudal_upper": (131, 206), "caudal_lower": (126, 229),
          "anal": (448, 70), "jaw": (426, 2), "rods": (280, 2), "hook": (460, 2), "teeth": (35, 2)}


class Sheet:
    """A fin with corners (p, q, half thickness) in shares of the length; without thickness it is one sheet seen from both sides.
    The painter may cut the outline finer than the corners do."""

    def __init__(self, points, faces, far):
        self.points = {name: np.array((*point, 0.0)[:3]) for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, density, corner):
        p, q = self.points[name][:2]
        return corner[0] + (p - self.low[0]) * LENGTH * density, corner[1] + (self.high[1] - q) * LENGTH * density

    def add_to(self, mesh, place, outward, density, corner, island, faces=None, side=0, mirror=False, borrowed=False):
        """`place` gives the position of a corner (p, q, height over the plane of the fin)."""
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for names in faces or self.faces:
            corners = [self.points[n] for n in names]
            mesh.add([place(p, q, side * h) * flip for p, q, h in corners], [self.uv(n, density, corner) for n in names],
                     outward=np.asarray(outward) * flip * (side or 1), island=island, attrs=[(p, q) for p, q, _ in corners], mirrored=mirror or borrowed)


# The fins on the midline: height of their edge over the back, or under the belly.
SPINE = [(0.1300, 0.0000), (0.1440, 0.0420), (0.1650, 0.0880)]
FIRST_EDGE = [(0.1650, 0.0880), (0.1685, 0.0800), (0.1735, 0.0745), (0.1765, 0.0600), (0.1800, 0.0420), (0.1850, 0.0250), (0.1935, 0.0120), (0.2095, 0.0050)]
EDGES = {
    "dorsal_2": ([0.2100, 0.2160, 0.2260, 0.2400, 0.2700, 0.3400, 0.4200], [0.0050, 0.0130, 0.0215, 0.0260, 0.0270, 0.0245, 0.0225]),
    "dorsal_2_rear": ([0.4200, 0.5000, 0.5700, 0.5980, 0.6120, 0.6180], [0.0225, 0.0205, 0.0180, 0.0150, 0.0085, 0.0010]),
    "caudal_upper": ([0.6180, 0.6240, 0.6400, 0.6700, 0.7100, 0.7500, 0.7900], [0.0000, 0.0060, 0.0125, 0.0155, 0.0130, 0.0070, 0.0000]),
    "caudal_lower": ([0.6180, 0.6260, 0.6450, 0.6800, 0.7200, 0.7650, 0.8000], [0.0000, 0.0060, 0.0130, 0.0165, 0.0135, 0.0065, 0.0000]),
    "anal": ([0.5450, 0.5650, 0.5880, 0.6040, 0.6120], [0.0000, 0.0070, 0.0125, 0.0105, 0.0000]),
}
SINK = 0.0045


def strip(name, stations):
    """A long low fin as a row of quads that leaves room for its painted edge."""
    at, height = EDGES[name]
    points, columns = {}, []
    edge = np.interp(stations, at, height)
    for i, d in enumerate(stations):
        # high enough for the bulge of the edge between this station and the next ones
        room = 0.0012
        for j in (i - 1, i):
            if 0 <= j < len(stations) - 1:
                between = np.linspace(stations[j], stations[j + 1], 20)
                room = max(room, (np.interp(between, at, height) - np.interp(between, stations, edge)).max() + 0.0012)
        points[f"B{i}"], points[f"E{i}"] = (d, -SINK), (d, edge[i] + room)
        columns.append(i)
    row = lambda kept: [f"B{a} E{a} E{b} B{b}" for a, b in zip(kept, kept[1:])]
    return Sheet(points, row(columns), row([0, *range(2, len(columns) - 1, 2), len(columns) - 1] if len(columns) > 3 else columns))


def sheets():
    dorsal_1 = {"F": (0.1310, -0.006), "S1": (0.1450, 0.0420), "S2": (0.1650, 0.0880), "A": (0.1775, 0.0770), "T1": (0.1870, 0.0300), "T2": (0.2100, 0.0085),
                "R": (0.2100, -0.006), "M": (0.1700, -0.006)}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.012, 0.000, 0.0025), "B1": (-0.012, -0.026, 0.0045), "B2": (-0.012, -0.050, 0.0015),
                "E1": (0.034, 0.0030, 0.0), "M": (0.032, -0.033, 0.0030), "R": (0.020, -0.0720, 0.0),
                "H1": (0.078, -0.0080, 0.0), "H": (0.078, -0.0380, 0.0), "H2": (0.078, -0.0790, 0.0), "T": (0.112, -0.0550, 0.0018),
                "E2": (0.118, -0.0290, 0.0), "E3": (0.148, -0.0560, 0.0), "E4": (0.158, -0.0760, 0.0), "E5": (0.150, -0.0850, 0.0), "E6": (0.116, -0.0830, 0.0)}
    pelvic = {"B0": (-0.010, 0.002), "B1": (-0.010, -0.034), "E1": (0.026, -0.004), "E2": (0.054, -0.026), "E3": (0.068, -0.050), "E4": (0.060, -0.060), "E5": (0.026, -0.058), "E6": (0.002, -0.050)}
    return {
        "dorsal_1": Sheet(dorsal_1, ["F S1 T1 M", "S1 S2 A T1", "M T1 T2 R"], ["F S2 A M", "M A T1 R"]),
        "dorsal_2": strip("dorsal_2", (0.210, 0.236, 0.300, 0.360, 0.420)),
        "dorsal_2_rear": strip("dorsal_2_rear", (0.420, 0.500, 0.585, 0.618)),
        "caudal_upper": strip("caudal_upper", (0.618, 0.645, 0.690, 0.735, 0.795)),
        "caudal_lower": strip("caudal_lower", (0.618, 0.648, 0.695, 0.740, 0.803)),
        "anal": strip("anal", (0.543, 0.588, 0.614)),
        "pectoral": Sheet(pectoral, ["B0 E1 M B1", "E1 H1 H M", "M H H2 R", "B1 M R B2"], ["B0 H1 H2 B2"]),
        "pelvic": Sheet(pelvic, ["B0 E1 E5 B1", "E1 E2 E3 E5", "E3 E4 E5", "B1 E5 E6"], ["B0 E2 E4 B1"]),
    }


TIP = ["H1 E2 T H", "E2 E3 E4 T", "T E4 E5 E6", "H T E6 H2"]
TIP_FAR = ["H1 E2 E4 H2"]


def paired(d, x, y, droop):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, up."""
    droop = np.radians(droop)
    return np.array([x * LENGTH, y * LENGTH, z(d)]), np.array([np.cos(droop), -np.sin(droop), 0]), np.array([np.sin(droop), np.cos(droop), 0])


PECTORAL = paired(0.1180, 0.0350, 0.0370, 11.0)
PELVIC = paired(0.3050, 0.0235, 0.0300, 20.0)


def place_paired(frame):
    origin, out, up = frame
    return lambda p, q, h: origin + LENGTH * (p * out + h * up + q * np.array([0, 0, -1.0]))


def place_upright(d, q, h):
    return np.array([0, (top(d) + q) * LENGTH, z(d)])


def place_hanging(d, q, h):
    return np.array([0, (bot(d) + q) * LENGTH, z(d)])


def tube(mesh, line, radii, corners, corner, island, density, close=False, turn=0.0, flat=1.0):
    """A thin rod along a line of points; every side shows the same strip of texture."""
    line = np.asarray(line, float)
    rings, way = [], np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    for i, (at, radius) in enumerate(zip(line, radii)):
        ahead = unit(line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)])
        side = unit(np.cross([0, 1, 0.01], ahead))
        up = np.cross(ahead, side)
        angles = np.radians(turn + np.arange(corners) * 360 / corners)
        rings.append([at + radius * (np.cos(a) * side + flat * np.sin(a) * up) for a in angles])
    thick = 2 * max(radii)
    for i in range(len(line) - 1):
        for j in range(corners):
            m = (j + 1) % corners
            u0, u1 = (corner[0] + w * density for w in way[i:i + 2])
            mesh.add([rings[i][j], rings[i + 1][j], rings[i + 1][m], rings[i][m]], [(u0, corner[1]), (u1, corner[1]), (u1, corner[1] + thick * density), (u0, corner[1] + thick * density)],
                     inside=(line[i] + line[i + 1]) / 2, island=island, attrs=[(way[i], 0), (way[i + 1], 0), (way[i + 1], thick), (way[i], thick)], mirrored=j > 0)
    if close:
        u = corner[0] + way[-1] * density - 1.0
        mesh.add(rings[-1], [(u + 0.8 * (j in (1, 2)), corner[1] + 0.3 + thick * density * 0.6 * (j > 1)) for j in range(corners)], outward=line[-1] - line[-2], island=island, mirrored=True)
    return way


def build_male(model):
    """What a male has more: the hook on the forehead with its knob, and the claspers, forked at their ends."""
    hook = model.male["frontal_clasper"] = Mesh()
    ridge = lambda d, up: (0, (top(d) + up) * LENGTH, z(d))
    tube(hook, [ridge(0.0560, -0.004), ridge(0.0520, 0.0070), ridge(0.0445, 0.0105), ridge(0.0370, 0.0100), ridge(0.0325, 0.0055)], [0.060, 0.045, 0.044, 0.078, 0.050], 4,
         LAYOUT["hook"], "hook", DENSITY, close=True, turn=45)
    rods = model.male["claspers"] = Mesh()
    fork = np.array([0.0170, 0.0330, 0.392])

    def at(x, y, d):
        return np.array([x * LENGTH, y * LENGTH, z(d)])
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        part = Mesh()
        tube(part, [at(0.0125, 0.0290, 0.322), at(0.0160, 0.0265, 0.352), at(*fork)], [0.075, 0.062, 0.060], 4, LAYOUT["rods"], "rods", DENSITY, turn=45)
        far_end = LAYOUT["rods"][0] + 1.10 * DENSITY
        for tip, spread in ((at(0.0235, 0.0345, 0.428), 0.055), (at(0.0145, 0.0405, 0.424), 0.050)):
            tube(part, [at(*fork) - (0, 0, 0.05), tip], [spread, 0.018], 3, (far_end, LAYOUT["rods"][1]), "rod_ends", DENSITY, close=False, turn=90)
        for face in part.faces:
            rods.add([np.array(p) * flip for p in (face.points if side > 0 else face.points[::-1])], face.uvs if side > 0 else face.uvs[::-1], island=face.island,
                     attrs=face.attrs if side > 0 or face.attrs is None else face.attrs[::-1], mirrored=face.mirrored or side < 0 or (face.island == "rod_ends" and face is not part.faces[8]))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.2)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.14))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin", "tail_thread"), ("body", "rear", "tail", "caudal_fin"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    parts = sheets()
    model.bone("dorsal_fin_1", "body", (0, float(top(0.133)) * LENGTH, z(0.133)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.42)) * LENGTH, z(JOINTS[0])))
    model.bone("dorsal_fin_2_rear", "tail", (0, float(top(0.42)) * LENGTH, z(JOINTS[1])))
    model.bone("anal_fin", "tail", (0, float(bot(0.58)) * LENGTH, z(0.546)))
    hinge = place_paired(PECTORAL)(*parts["pectoral"].points["H"][:2], 0)
    for side, flip in (("left", (-1, 1, 1)), ("right", (1, 1, 1))):
        model.bone(f"pectoral_{side}", "body", place_paired(PECTORAL)(0, -0.012, 0) * flip)
        model.bone(f"pectoral_{side}_tip", f"pectoral_{side}", hinge * flip)
        model.bone(f"pelvic_{side}", "rear", PELVIC[0] * flip)
    model.bone("frontal_clasper", "body", (0, float(top(0.054)) * LENGTH, z(0.054)))
    model.bone("claspers", "rear", (0, 0.030 * LENGTH, z(0.322)))

    order = [*range(SPLIT), *range(SPLIT - 1, len(STATIONS))]
    loft = Loft(RINGS[order], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, order):
        flat[:, 0] = WAY[i] * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    station = lambda d: int(np.flatnonzero(STATIONS == d)[0])
    first_rear, first_tail, first_caudal, first_thread = station(JOINTS[0]), SPLIT, station(JOINTS[2]) + 1, station(JOINTS[3]) + 1
    joints = (0, first_rear, first_tail, first_caudal, first_thread)

    def skin(mesh, segments, points, scale=None, borrowed=False):
        for i, j in segments:
            for k, m in zip(points, points[1:]):
                corners = [(i, k), (j, k), (j, m), (i, m)]
                inside = (0, np.mean([loft.rings[a][[0, -1], 1].mean() for a in (i, j)]), np.mean([loft.rings[a][0, 2] for a in (i, j)]))
                for side in (1, -1):
                    mesh.add([loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] + corner for a, b in corners], inside=inside, island="skin",
                             attrs=[(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners], mirrored=side < 0 or borrowed)

    for i in range(len(loft.rings) - 1):
        if i != SPLIT - 1:
            skin(meshes[sum(i >= first for first in joints[1:])], [(i, i + 1)], THREAD if i >= first_thread else SLIM if i >= first_caudal else range(POINTS))

    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]  # front of the snout
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*ring[j], j, 0, girth[j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, points in zip(joints[1:], meshes[1:], (SLIM, SLIM, SLIM, THREAD)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[WIDEST, 0]
        inner = (ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, reach)
        for k, m in zip(points, points[1:]):
            for side in (1, -1):
                flats = [loft.flat[index][b] + corner for b in (k, m)]
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], [flats[0] + (DENSITY * reach, 0), flats[0], flats[1], flats[1] + (DENSITY * reach, 0)],
                         inside=centre, island="skin", mirrored=True)

    def skin_uv(d, k):
        """Where a place on head or trunk lies on the texture."""
        flats = np.array(loft.flat[:SPLIT])
        ring = [[np.interp(d, STATIONS[:SPLIT], flats[:, j, c]) for j in range(POINTS)] for c in (0, 1)]
        return np.array([np.interp(k, np.arange(POINTS), line) for line in ring]) + corner

    # The flap over the gill opening stands off the flank and ends in a dark gap.
    rows = (4.75, 5.25, 5.80, 6.45)
    ahead, behind = 0.0940, SLIT - 0.0004
    lift = {4.75: 0.010, 5.25: 0.075, 5.80: 0.075, 6.45: 0.010}
    outwards = {k: unit([1, -0.32 * (k - 4.1), 0]) for k in rows}
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rows, rows[1:]):
            front, back = [on_skin(ahead, k) + 0.004 * outwards[k] for k in (a, b)], [on_skin(behind, k) + lift[k] * outwards[k] for k in (a, b)]
            foot = [on_skin(behind, k) - 0.02 * outwards[k] for k in (a, b)]
            body.add([p * flip for p in (front[0], back[0], back[1], front[1])], [skin_uv(ahead, a), skin_uv(behind, a), skin_uv(behind, b), skin_uv(ahead, b)], outward=(side, 0, 0), island="skin", mirrored=True)
            body.add([p * flip for p in (back[0], foot[0], foot[1], back[1])], [skin_uv(SLIT + shift_, k) for shift_, k in ((0.0003, a), (0.0012, a), (0.0012, b), (0.0003, b))], outward=(0, 0, 1), island="skin", mirrored=True)

    # The small mouth below the snout: a lower jaw that stands out a little, and the two tooth plates of the upper one before it.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.0115, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 0.95, 0.076) for x in shares]
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, (0.055, 0.050, 0.012))]
    high = [p + (0, 0.085, 0.02) for p in low]
    back = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.02, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(2):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            body.add([p * flip for p in (low[a], low[a + 1], back[a + 1], back[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            body.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(*lips[j]) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)
        d, wide = MOUTH["front"] - 0.0014, 0.0078
        y = underside(0, d)
        u, v = LAYOUT["teeth"]
        body.add([np.array(p) * flip for p in ((0.010, y + 0.05, z(d)), (wide * LENGTH, y + 0.06, z(d + 0.0016)), (wide * LENGTH * 0.92, y - 0.030, z(d + 0.0026)), (0.010, y - 0.030, z(d + 0.0010)))],
                 [(u, v), (u + 7, v), (u + 7, v + 6), (u, v + 6)], outward=(0, 0, -1), island="teeth", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=side < 0)

    # Eyes: large domes in the flank of the head. The rim follows the skin, the eyeball a plane beside it.
    angles = np.radians(np.arange(8) * 45 + 22.5)
    reach = EYE["radius"] / LENGTH
    eye_centre = np.array(LAYOUT["eye"]) + EYE["radius"] * DENSITY + 1

    def on_flank(share, angle):
        d, y = EYE["d"] + share * reach * np.cos(angle), EYE["y"] + share * reach * np.sin(angle)
        return on_skin(d, k_at(d, y))
    # the plane that stands off the skin a little even where the head is most curved
    seat = np.array([on_flank(share, a) for share in (0.0, 0.4, 0.78) for a in angles])
    slope = np.linalg.lstsq(np.column_stack([np.ones(len(seat)), seat[:, 1:]]), seat[:, 0], rcond=None)[0]
    slope[0] += (seat[:, 0] - np.column_stack([np.ones(len(seat)), seat[:, 1:]]) @ slope).max()

    def eye_point(share, angle, height):
        a, b = EYE["radius"] * share * np.cos(angle), EYE["radius"] * share * np.sin(angle)
        point = on_flank(share, angle)
        if height:
            point[0] = slope @ (1, *point[1:]) + height
        return point, eye_centre + DENSITY * np.array([a, -b]), (a, b)
    outer, inner = [eye_point(1.0, a, 0) for a in angles], [eye_point(0.78, a, 0.016) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=(side, 0, 0), island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, first_rear), "rear": (first_rear, SPLIT - 1), "tail": (first_tail, first_caudal), "caudal_fin": (first_caudal, first_thread),
                                 "tail_thread": (first_thread, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.030)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=0.0040)

    for name, bone, place in (("dorsal_1", "dorsal_fin_1", place_upright), ("dorsal_2", "dorsal_fin_2", place_upright), ("dorsal_2_rear", "dorsal_fin_2_rear", place_upright),
                              ("anal", "anal_fin", place_hanging), ("caudal_upper", "caudal_fin", place_upright), ("caudal_lower", "caudal_fin", place_hanging)):
        part = parts[name]
        spot = (lambda d, q, h: place_hanging(d, -q, h)) if place is place_hanging else place
        part.add_to(model.mesh(bone), spot, (1, 0, 0), DENSITY, LAYOUT[name], name)
        part.add_to(model.far.setdefault(bone, Mesh()), spot, (1, 0, 0), DENSITY, LAYOUT[name], name, faces=part.far_faces, borrowed=True)
    # The strong spine at the front of the first fin.
    mesh, (u, v) = model.mesh("dorsal_fin_1"), LAYOUT["spine"]
    sizes = (0.060, 0.042, 0.0)
    edge = [place_upright(d, q if i else -0.004, 0) for i, (d, q) in enumerate(SPINE)]
    for i in range(2):
        for side in (1, -1):
            behind = [edge[j] + (side * sizes[j], 0, 0.13 * (1 - 0.35 * j) if j < 2 else 0.0) for j in (i, i + 1)]
            front = [edge[j] - (0, 0, 0.035) for j in (i, i + 1)]
            rise = [SPINE[j][1] * LENGTH * DENSITY for j in (i, i + 1)]
            mesh.add([front[0], front[1], behind[1], behind[0]], [(u, v + 80 - rise[0]), (u, v + 80 - rise[1]), (u + 7, v + 80 - rise[1]), (u + 7, v + 80 - rise[0])],
                     outward=(side, 0, 0), island="spine", attrs=[(0, SPINE[i][1]), (0, SPINE[i + 1][1]), (1, SPINE[i + 1][1]), (1, SPINE[i][1])], mirrored=side < 0)

    pectoral, up = parts["pectoral"], PECTORAL[2]
    for side in ("right", "left"):
        mirror = side == "left"
        for bone, faces, far in ((f"pectoral_{side}", pectoral.faces, pectoral.far_faces), (f"pectoral_{side}_tip", [f.split() for f in TIP], [f.split() for f in TIP_FAR])):
            pectoral.add_to(model.mesh(bone), place_paired(PECTORAL), up, DENSITY, LAYOUT["pectoral"], "pectoral", faces=faces, side=1, mirror=mirror)
            pectoral.add_to(model.mesh(bone), place_paired(PECTORAL), up, UNDER_DENSITY, LAYOUT["pectoral_under"], "pectoral_under", faces=faces, side=-1, mirror=mirror)
            pectoral.add_to(model.far.setdefault(bone, Mesh()), place_paired(PECTORAL), up, DENSITY, LAYOUT["pectoral"], "pectoral", faces=far, mirror=mirror, borrowed=True)
        bone = f"pelvic_{side}"
        parts["pelvic"].add_to(model.mesh(bone), place_paired(PELVIC), PELVIC[2], DENSITY, LAYOUT["pelvic"], "pelvic", mirror=mirror)
        parts["pelvic"].add_to(model.far.setdefault(bone, Mesh()), place_paired(PELVIC), PELVIC[2], DENSITY, LAYOUT["pelvic"], "pelvic", faces=parts["pelvic"].far_faces, mirror=mirror, borrowed=True)
    build_male(model)
    return model, parts


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.0


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

PALE, BROWN, BACK = (221, 205, 176), (128, 84, 62), (92, 56, 44)
SILVER, WHITE, SNOUT = (206, 206, 186), (238, 235, 228), (138, 108, 104)

# How deep the dark band along the back reaches, and the height of the lateral line.
BAND = ([0.10, 0.13, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0], [0.0060, 0.0070, 0.0090, 0.0110, 0.0110, 0.0090, 0.0062, 0.0030, 0.0000])


def on_photo(x, y):
    """A point of a photograph from the side that shows head and trunk, as length and height."""
    return (738 - x) / 2812, 0.014 + (475 - y) / 2812


LATERAL = [on_photo(*p) for p in ((432, 268), (415, 276), (395, 268), (370, 256), (330, 258), (270, 272), (200, 284), (100, 291))] + [
    (0.262, 0.0775), (0.330, 0.0790), (0.420, 0.0815), (0.520, 0.0825), (0.618, 0.0820), (0.740, 0.0812)]
CANALS = [[on_photo(*p) for p in line] for line in (
    [(462, 196), (446, 232), (431, 268), (441, 300), (462, 335), (482, 364)],                                                     # behind the eye
    [(482, 364), (520, 374), (560, 376), (598, 366), (628, 350), (654, 346), (666, 372), (648, 398), (622, 404)],                 # below it to the snout
    [(482, 364), (505, 388), (494, 425), (518, 454), (556, 462)],                                                                 # over the cheek
)]
BROW = [(0.104, 0.13), (0.085, 0.145), (0.066, 0.150), (0.050, 0.135), (0.038, 0.140), (0.022, 0.160), (0.010, 0.190)]            # above it; the second value is the share of the girth


def flat_line(places):
    """A line on the side of the animal in the coordinates of the unrolled skin."""
    return [(float(np.interp(d, STATIONS, WAY)), round_at(d, k_at(d, y))) for d, y in places]


def marbling():
    """Reddish-brown patches between pale lines, as they grow in an animal's skin: neighbouring cells of a colour support
    each other, those further off suppress each other. The band on the back and the lateral line are given beforehand.
    Returns values from -1, pale, to 1, dark, over the unrolled skin in texels."""
    width, height = int(WAY[-1] * DENSITY) + 1, int(GIRTH.max() * DENSITY) + 2
    ys, xs = np.mgrid[0:height, 0:width]
    d = np.interp(xs / DENSITY, WAY, STATIONS)
    # the way round of the lower edge of the band and of the lateral line at each column
    columns = np.linspace(0, 1, 160)
    band = np.interp(d[0], columns, [round_at(c, k_at(c, top(c) - np.interp(c, *BAND))) for c in columns])[None] * DENSITY
    off, _ = polyline_distance(xs, ys, np.array(flat_line(LATERAL)) * DENSITY)
    fixed = np.zeros(d.shape)
    fixed[(ys < band) & (d > 0.09)] = 1
    fixed[(ys >= band) & (ys < band + 2.6) & (d > 0.09)] = -1
    fixed[off < 3.4] = 1
    fixed[off < 1.0] = -1
    fy, fx = np.fft.fftfreq(height * 2)[:, None], np.fft.rfftfreq(width * 2)[None]
    gauss = lambda sx, sy: np.exp(-2 * np.pi ** 2 * ((fx * sx) ** 2 + (fy * sy) ** 2))
    round_kernel, long_kernel = gauss(1.8, 2.0) - gauss(3.2, 3.6), gauss(2.6, 1.65) - gauss(4.6, 2.95)
    lateral = np.interp(xs[0], *np.array(flat_line(LATERAL)).T * DENSITY)[None]
    longer = np.clip(np.where(ys < lateral, 0.70, 0.0) + step(0.24, 0.50, d), 0, 1)  # lengthwise above the line and towards the tail
    bias = 0.30 + 0.9 * (noise(xs / 9, ys / 7, 23) - 0.5)  # uneven, so that the lines break up and branch
    state = 1.6 * (paintkit.cell_random(xs, ys, 5) - 0.5)
    for _ in range(34):
        state = np.where(fixed != 0, fixed, state)
        padded = np.zeros((height * 2, width * 2))
        padded[:height, :width] = state
        wave = np.fft.rfft2(padded)
        a, b = (np.fft.irfft2(wave * kernel, padded.shape)[:height, :width] for kernel in (round_kernel, long_kernel))
        state = np.tanh(5.0 * (a * (1 - longer) + b * longer) + bias)
    return state


def paint_skin(mask, attrs):
    x, y, d, k, _, t = (attrs[..., i] for i in range(6))
    d, dy, dx = d / LENGTH + 0.5, y / LENGTH, x / LENGTH
    along, girth = np.interp(d, STATIONS, WAY), np.interp(d, STATIONS, GIRTH)
    round_ = t * girth
    state = marbling()
    field = state[np.clip((round_ * DENSITY).astype(int), 0, state.shape[0] - 1), np.clip((along * DENSITY).astype(int), 0, state.shape[1] - 1)]
    broad = noise(along * 1.6, round_ * 2.2, 1)

    # ground: silvery cream, paler downwards; the patches fade out above the white belly
    depth = (top(d) - dy) / (top(d) - bot(d))
    lowest = np.interp(d, [0.10, 0.16, 0.33, 0.45, 0.70], [0.66, 0.74, 0.76, 0.64, 0.56]) + 0.10 * (broad - 0.5)
    ground = paintkit.ramp(depth, [0.0, 0.30, 0.60, 0.80, 1.0], [(204, 180, 146), PALE, (218, 203, 182), (228, 220, 208), WHITE])
    dark = paintkit.ramp(depth, [0.0, 0.20, 0.55, 0.80], [BACK, (116, 74, 56), BROWN, (152, 112, 90)])
    strength = step(-0.55, 0.55, field) * step(lowest + 0.05, lowest - 0.16, depth) * np.interp(depth, [0, 0.4, 0.75], [1.0, 0.94, 0.80])
    colour = mix(ground, dark, strength)
    colour = mix(colour, BACK, 0.75 * step(0.0, 0.0030, np.interp(d, *BAND) - (top(d) - dy)) * step(0.085, 0.115, d))
    colour *= (0.94 + 0.12 * broad)[..., None]

    # Head: dark brown above, the cheeks silvery, the soft snout mauve, everything below white.
    head = step(0.128, 0.098, d + 0.10 * (depth - 0.4))
    face = paintkit.ramp(depth + 0.10 * (broad - 0.5), [0.0, 0.16, 0.34, 0.56, 0.70, 0.80, 1.0], [BACK, (106, 68, 54), (142, 106, 86), (168, 140, 122), (206, 194, 184), WHITE, WHITE])
    fleck = noise(along * 9, round_ * 9, 7)
    face = mix(face, (196, 170, 140), 0.38 * step(0.55, 0.85, noise(along * 8.5, round_ * 9.5, 6)) * step(0.62, 0.45, depth) * step(0.030, 0.05, d))
    snout = step(0.044, 0.018, d + 0.008 * (fleck - 0.5))
    face = mix(face, paintkit.ramp(dy, [0.030, 0.038, 0.046, 0.075], [WHITE, (206, 190, 188), SNOUT, (112, 82, 78)]), 0.85 * snout)
    patches = [(0.0945, 0.0860, 0.0115, 0.0085, 0.50), (0.0440, 0.0830, 0.0060, 0.0050, 0.40), (0.0600, 0.0470, 0.0200, 0.0050, 0.45)]
    for at, height, long, high, much in patches:
        near = np.hypot((d - at) / long, (dy - height) / high) + 0.9 * (fleck - 0.5)
        face = mix(face, SILVER, much * step(1.15, 0.55, near) * (k > 1.2))
    colour = mix(colour, face, head)

    # The lateral line and the canals of the head: pale threads with dark edges.
    def canal(line, much, core=0.0100, edge=0.030):
        nonlocal colour
        off, _ = polyline_distance(along, round_, line)
        colour = mix(colour, (78, 48, 40), 0.62 * much * step(edge + 0.008, edge - 0.008, off))
        colour = mix(colour, (226, 212, 184), 0.85 * much * step(core + 0.008, core - 0.004, off))
    fade = step(0.74, 0.60, d)
    canal(flat_line(LATERAL), 0.75 * fade)
    for line in CANALS:
        canal(flat_line(line), 0.62)
    canal([(float(np.interp(at, STATIONS, WAY)), share * float(np.interp(at, STATIONS, GIRTH))) for at, share in BROW], 0.62)
    # rows of pores along them, on the snout too
    for at, height in ((0.026, 0.0560), (0.0215, 0.0535), (0.0170, 0.0505), (0.0280, 0.0510), (0.0230, 0.0480), (0.0530, 0.0400), (0.0590, 0.0405), (0.0650, 0.0410), (0.0710, 0.0405)):
        colour = mix(colour, (222, 208, 198), 0.6 * (np.maximum(np.abs(d - at), np.abs(dy - height)) < 0.0008))

    # Under the snout: the nostrils close before the mouth, and its arc.
    below = k > 5.0
    nostril = np.hypot((dx - 0.0065) / 0.0030, (d - 0.0270) / 0.0028)
    colour = np.where((below & (nostril < 1))[..., None], (112, 82, 80), colour)
    gape = (k > 5.6) & (dx < MOUTH["half"] + 0.0012) & (np.abs(d - mouth_at(np.minimum(dx, MOUTH["half"])) + 0.0010) < 0.0021)
    colour = np.where(gape[..., None], (96, 56, 54), colour)

    # A shadow round the eye, the gill opening with its flap, the shade behind the root of the pectoral fin.
    lid = np.hypot(d - EYE["d"], dy - EYE["y"]) * LENGTH / EYE["radius"]
    colour *= (1 - 0.22 * step(1.28, 1.02, lid) * (k > 1))[..., None]
    beside = step(4.75, 4.95, k) * step(6.75, 6.45, k)
    colour *= (1 - 0.10 * beside * step(SLIT - 0.0060, SLIT - 0.0015, d) * (d < SLIT))[..., None]
    colour = mix(colour, WHITE, 0.35 * beside * (d > SLIT - 0.0024) * (d < SLIT))
    colour = np.where(((beside > 0.3) & (d >= SLIT) & (d < SLIT + 0.0030))[..., None], (88, 56, 50), colour)
    root = np.hypot((d - 0.142) / 0.034, (dy - PECTORAL[0][1] / LENGTH + 0.002) / 0.0085)
    colour *= (1 - 0.16 * step(1.0, 0.5, root))[..., None]

    # form: a turn into shadow over the edge of the belly, light on the shoulder
    shade = np.interp(t, [0.0, 0.08, 0.20, 0.34, 0.55, 0.72, 0.84, 1.0], [0.94, 0.98, 1.05, 1.04, 1.00, 0.96, 0.95, 0.98])
    colour *= shade[..., None]
    # the thread: horn-coloured, darker towards its end
    return mix(colour, paintkit.ramp(d, [0.74, 0.84, 1.0], [(196, 176, 150), (168, 142, 116), (128, 100, 82)]), 0.85 * step(0.70, 0.82, d))


def paint_jaw(attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    behind = d - mouth_at(x)
    colour = np.broadcast_to(np.array(WHITE, float), (*d.shape, 3)).copy()
    colour = mix(colour, (214, 186, 178), 0.7 * step(0.0065, 0.0020, behind))
    return mix(colour, (120, 76, 72), 0.85 * step(0.0020, 0.0006, behind))


def paint_teeth(attrs):
    """A pair of ivory plates, ridged and with a dark gap between them, under the gum."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((232, 220, 190), float), (*a.shape, 3)), (186, 164, 134), 0.45 * (np.sin(a * 16) > 0.45))
    return np.where((b < 0.34)[..., None], (150, 104, 100), np.where((a < 0.10)[..., None], (112, 74, 66), colour))


def paint_eye(attrs):
    """Silvery iris, the wide pupil shining blue-green in the light, a dark lid round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    rim = np.hypot(a, b)
    angle = np.arctan2(b, a)
    colour = paintkit.ramp(b, [-0.8, -0.2, 0.3, 0.8], [(190, 180, 138), (222, 216, 178), (214, 212, 184), (150, 144, 122)])
    colour *= (1 - 0.16 * (noise(angle * 5 + 20, rim * 4, 3) > 0.62))[..., None]
    colour = mix(colour, (96, 74, 58), 0.8 * step(0.70, 0.77, rim))
    colour = mix(colour, (70, 48, 42), step(0.77, 0.84, rim))
    pupil = np.hypot(a, b * 0.98)
    shine = paintkit.ramp(np.hypot(a + 0.10, b - 0.12), [0.0, 0.25, 0.50, 0.62], [(74, 206, 196), (34, 156, 168), (14, 100, 122), (10, 62, 82)])
    colour = np.where((pupil < 0.535)[..., None], (20, 30, 38), colour)
    colour = np.where((pupil < 0.485)[..., None], shine, colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.062)[..., None], (226, 246, 240), colour)


def paint_upright(name, attrs):
    """The fins on the midline. Returns the colour and where the fin is."""
    d, q = attrs[..., 0], attrs[..., 1]
    if name == "dorsal_1":
        front, _ = polyline_distance(d, q, SPINE)
        behind = np.interp(q, [p[1] for p in FIRST_EDGE][::-1], [p[0] for p in FIRST_EDGE][::-1])
        lean = np.interp(q, [p[1] for p in SPINE], [p[0] for p in SPINE])
        share = np.clip((d - lean) / np.maximum(behind - lean, 1e-4), 0, 1.3)
        fray = 0.0011 * (paintkit.cell_random((q * 700).astype(int), 0, 4) - 0.5)
        shown = (d > lean - 0.002) & (d < np.where(q < 0.0050, 0.2100, behind + fray))
        rays = np.sin(np.arctan2(q + 0.012, d - 0.118) * 74)
        colour = paintkit.ramp(q, [0.0, 0.012, 0.030, 0.060, 0.088], [(134, 90, 70), (176, 150, 128), (146, 130, 128), (112, 104, 112), (78, 68, 76)])
        blot = noise(d * 260, q * 190, 12)
        colour = mix(colour, (206, 194, 178), 0.45 * step(0.55, 0.75, blot) * step(0.070, 0.045, q))
        colour = mix(colour, (112, 74, 60), 0.45 * step(0.42, 0.25, blot) * step(0.050, 0.025, q))
        colour *= (1 + 0.07 * rays)[..., None]
        colour = mix(colour, (52, 42, 50), 0.80 * step(0.66, 0.92, share) * step(0.004, 0.014, q))
        return mix(colour, (104, 66, 52), 0.5 * step(0.004, 0.001, front)), shown
    at, height = EDGES[name]
    edge = np.interp(d, at, height)
    share = q / np.maximum(edge, 1e-4)
    rays = np.sin((d * LENGTH + q * LENGTH * 0.7) * 2 * np.pi * 7.0)
    if name.startswith("dorsal"):
        colour = paintkit.ramp(share, [0.0, 0.16, 0.34, 0.62, 0.82, 1.0], [(108, 68, 54), (156, 126, 108), (160, 146, 144), (128, 120, 130), (76, 66, 78), (50, 42, 50)])
        shown = q < edge + 0.0004
    else:
        colour = paintkit.ramp(share, [0.0, 0.25, 0.6, 1.0], [(168, 144, 124), (120, 104, 104), (72, 62, 70), (48, 40, 48)])
        shown = (q < edge + 0.0002) & (edge > 0.0006)
    return colour * (1 + 0.07 * rays * step(0.05, 0.3, share))[..., None], shown | (q < 0)


def paint_paired(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    names = ("B0 E1 H1 E2 E3 E4 E5 E6 H2 R B2" if name.startswith("pectoral") else "B0 E1 E2 E3 E4 E5 E6 B1").split()
    outline = [part.points[n][:2] for n in names]
    lead, _ = polyline_distance(p, q, outline[:names.index("E3") + 1])
    trail, _ = polyline_distance(p, q, outline[names.index("E4"):])
    out = p / part.high[0]
    rays = np.sin(np.arctan2(q - 0.020, p + 0.045) * (88 if name.startswith("pectoral") else 70))
    speckle = noise(p * 330, q * 330, 15)
    if name.endswith("_under"):
        colour = paintkit.ramp(out, [0, 0.35, 1.0], [(224, 214, 204), (186, 174, 170), (138, 126, 130)])
        colour *= (1 + 0.05 * rays * step(0.3, 0.5, out))[..., None]
        return mix(colour, (112, 98, 104), 0.5 * step(0.006, 0.002, trail) * (p > 0.02))
    if name == "pectoral":
        colour = paintkit.ramp(out, [0, 0.30, 0.65, 1.0], [(128, 102, 92), (124, 106, 102), (108, 97, 101), (82, 73, 83)])
        flesh = np.hypot((p + 0.004) / 0.044, (q + 0.022) / 0.027)  # the fleshy lobe at the root
        colour *= (1 + 0.075 * rays * step(0.85, 1.1, flesh))[..., None]
        colour = mix(colour, (206, 192, 184), 0.40 * step(0.66, 0.80, speckle) * (rays > 0.1) * step(1.0, 1.2, flesh))
        colour = mix(colour, (102, 78, 70), 0.70 * step(1.06, 0.84, flesh))
        colour = mix(colour, (190, 168, 152), 0.28 * step(0.10, 0.03, np.abs(flesh - 1.08)))
    else:
        colour = paintkit.ramp(out, [0, 0.25, 0.6, 1.0], [(136, 114, 104), (140, 128, 125), (120, 112, 120), (90, 84, 98)])
        colour *= (1 + 0.07 * rays * step(0.1, 0.3, out))[..., None]
    colour = mix(colour, (170, 142, 124), 0.55 * step(0.0040, 0.0010, lead))
    return mix(colour, (62, 54, 64), 0.65 * step(0.0065, 0.0015, trail) * (p > 0.012))


def paint(model, parts):
    faces = model.faces() + [face for mesh in model.male.values() for face in mesh.faces]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter, bleed=2):
        nonlocal colour, alpha
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        result = painter(mask, attrs)
        painted, shown = result if isinstance(result, tuple) else (result, mask)
        own = np.zeros_like(colour)
        own[mask] = painted[mask]
        wide = mask & shown
        if isinstance(result, tuple):  # only the ends grow, or the cut outline would fill up again
            for shift in (1, -1):
                more = np.roll(wide, shift, 1) & ~mask & ~wide
                own[more], wide = np.roll(own, shift, 1)[more], wide | more
        else:
            own, wide = paintkit.bleed(own, wide, bleed)
        fresh = wide & ~alpha
        colour[fresh], alpha = own[fresh], alpha | wide
    for name in EDGES:
        show(name, lambda mask, attrs, n=name: paint_upright(n, attrs))
    show("dorsal_1", lambda mask, attrs: paint_upright("dorsal_1", attrs))
    show("skin", paint_skin)
    show("eye", lambda mask, attrs: paint_eye(attrs))
    show("jaw", lambda mask, attrs: paint_jaw(attrs))
    show("teeth", lambda mask, attrs: paint_teeth(attrs), 1)
    for name in ("pectoral", "pectoral_under", "pelvic"):
        show(name, lambda mask, attrs, n=name: paint_paired(n, attrs, parts[n.removesuffix("_under")]))
    show("spine", lambda mask, attrs: mix(paintkit.ramp(attrs[..., 1], [0, 0.05, 0.088], [(132, 82, 62), (118, 74, 58), (164, 132, 112)]), (74, 46, 40), 0.55 * step(0.55, 0.95, attrs[..., 0])), 1)
    show("hook", lambda mask, attrs: paintkit.ramp(attrs[..., 0], [0.0, 0.18, 0.36, 0.44, 0.60], [(122, 86, 74), (170, 134, 122), (206, 172, 158), (236, 216, 202), (222, 190, 176)])
         * (1 - 0.18 * ((attrs[..., 0] > 0.40) & (paintkit.cell_random((attrs[..., 0] * DENSITY).astype(int), (attrs[..., 1] * DENSITY).astype(int), 2) > 0.6)))[..., None], 1)
    show("rods", lambda mask, attrs: paintkit.ramp(attrs[..., 0], [0.0, 0.35, 1.05], [(226, 214, 204), (210, 180, 170), (176, 124, 114)]), 1)
    show("rod_ends", lambda mask, attrs: paintkit.ramp(attrs[..., 0], [0.0, 0.30, 0.60], [(172, 130, 120), (152, 108, 100), (122, 84, 80)]), 1)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It flies: the pectoral fins beat like wings, the body hangs nearly straight between them.

CHAIN = ("body", "rear", "tail", "caudal_fin", "tail_thread")
ENDS = (0.0, *JOINTS, 1.0)


def undulate(clip, amplitude, wave, cycles=1):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return np.interp(d, *amplitude) * np.sin(2 * np.pi * (cycles * phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))


def fly(clip, cycles, lift, beat, lag, bend, twist, sweep=0.0):
    """Wing beats: the fin rises and falls about `lift`, its tip follows `lag` degrees later, and its front edge
    leads on the way down."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign: (-twist * animkit.sine(phase, cycles, -90), s * sweep, s * (lift + beat * animkit.sine(phase, cycles))))
        clip.rotate(f"pectoral_{side}_tip", lambda phase, s=sign: (0, 0, s * (bend * animkit.sine(phase, cycles, lag) - 0.25 * lift)))


def animations():
    clips = {}

    # At rest it hovers close above the ground, sculling slowly.
    idle = animkit.Clip(4.0, 40)
    undulate(idle, ([0, 0.2, 0.6, 1.0], [0.002, 0.001, 0.008, 0.026]), 1.2)
    fly(idle, 2, 5, 9, 75, 11, 4)
    idle.track("root", "position", lambda phase: (0, 0.22 + 0.05 * animkit.sine(phase, 1, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * (4 + 4 * animkit.sine(phase, 1, 90))))
    clips["idle"] = idle

    swim = animkit.Clip(1.0, 24)
    undulate(swim, ([0, 0.2, 0.45, 0.7, 1.0], [0.004, 0.003, 0.010, 0.022, 0.034]), 1.2)
    fly(swim, 1, 10, 27, 80, 27, 11)
    swim.track("root", "position", lambda phase: (0, 0.30 - 0.13 * animkit.sine(phase, 1, 20), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 6, s * (8 + 5 * animkit.sine(phase, 1, 120))))
    clips["swim"] = swim

    # Fleeing: quick strokes of swept-back wings, and now the tail beats too. The spine lies down in its groove.
    dart = animkit.Clip(0.45, 18)
    undulate(dart, ([0, 0.2, 0.45, 0.7, 1.0], [0.016, 0.012, 0.036, 0.066, 0.086]), 1.25)
    fly(dart, 1, 4, 32, 75, 24, 12, sweep=34)
    dart.hold("dorsal_fin_1", "rotation", (-34, 0, 0))
    for bone in ("dorsal_fin_2", "dorsal_fin_2_rear", "anal_fin"):
        dart.hold(bone, "scale", (1, 0.78, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 24, sign * 12))
    clips["dart"] = dart

    # On land it lies on its side, the lower wing flat against the belly, and throws its tail up again and again.
    flop = animkit.Clip(1.2, 30)
    curl = lambda phase: animkit.sine(phase, 2) * (0.75 + 0.25 * animkit.sine(phase, 1, 40))
    for bone, degrees, lag in (("body", 8, 0), ("rear", -11, 0.03), ("tail", -12, 0.06), ("caudal_fin", -10, 0.09), ("tail_thread", -7, 0.12)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.65 + 0.85 * curl(phase - l)), 0))
    flop.hold("root", "rotation", (0, 0, 90))
    ground = LENGTH * (float(top(0.2) + bot(0.2)) / 2 - 0.041)
    flop.track("root", "position", lambda phase: (0, 0.16 + 0.22 * abs(curl(phase)) - ground, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 0, 24 + 16 * animkit.sine(phase, 2, 60)))
    flop.rotate("pectoral_right_tip", lambda phase: (0, 0, 14 * animkit.sine(phase, 2, 130)))
    flop.hold("pectoral_left", "rotation", (0, -14, 72))
    flop.hold("pelvic_left", "rotation", (0, -10, 48))
    clips["flop"] = flop
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fins = build()
    his = [face for mesh in fish.male.values() for face in mesh.faces]
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, {len(his)} more on a male")
    every = fish.faces() + his
    if args.layout:
        for part in sorted({face.island for face in every}):
            corners = np.concatenate([face.uvs for face in every if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(every)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2.0, 1.2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    picture = layout_picture(every) if args.layout else paint(fish, fins)
    for file in (NAME, f"{NAME}_male"):  # his colours are hers, but the game looks for a texture of his own
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
