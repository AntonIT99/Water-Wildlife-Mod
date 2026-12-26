"""Plownose chimaera or elephantfish (Callorhinchus callorynchus): model, texture and animations.

    python tools/species/plownose_chimaera.py            writes the asset files
    python tools/species/plownose_chimaera.py --layout   writes a texture that shows the layout instead

An adult of 75 cm from the snout to the tip of the tail, at real size: 16 units to the block, so 12 units.
Proportions are shares of that length, `d` behind the tip of the snout and `y` above the ground, measured on two
photographs of whole adults from the side; breadths, colours and the spread of the fins come from living ones.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, polyline_distance, step

NAME = "plownose_chimaera"
WIDTH, HEIGHT = 512, 256
DENSITY = 53        # texels per unit
UNDER_DENSITY = 32  # the plain undersides of the pectoral fins need less
LENGTH = 12.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline from the thin rod of the snout to the fleshy upper lobe of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0640, 0.0510, 0.0060),
    (0.008, 0.0700, 0.0470, 0.0090),
    (0.028, 0.0755, 0.0465, 0.0100),
    (0.043, 0.0840, 0.0455, 0.0145),
    (0.053, 0.0980, 0.0430, 0.0215),
    (0.063, 0.1170, 0.0380, 0.0290),
    (0.076, 0.1350, 0.0310, 0.0365),
    (0.090, 0.1480, 0.0225, 0.0425),
    (0.112, 0.1610, 0.0180, 0.0490),
    (0.140, 0.1740, 0.0167, 0.0545),
    (0.172, 0.1870, 0.0167, 0.0585),
    (0.205, 0.1960, 0.0167, 0.0600),
    (0.265, 0.1980, 0.0167, 0.0595),
    (0.340, 0.1940, 0.0172, 0.0565),
    (0.430, 0.1865, 0.0200, 0.0510),
    (0.530, 0.1780, 0.0300, 0.0425),
    (0.590, 0.1725, 0.0510, 0.0345),
    (0.655, 0.1675, 0.0790, 0.0250),
    (0.715, 0.1630, 0.1030, 0.0175),
    (0.755, 0.1620, 0.1130, 0.0135),
    (0.800, 0.1650, 0.1230, 0.0105),
    (0.860, 0.1780, 0.1480, 0.0070),
    (0.930, 0.1980, 0.1810, 0.0036),
    (1.000, 0.2200, 0.2140, 0.0012),
])
STATIONS = OUTLINE.at
JOINTS = (0.340, 0.530, 0.755)  # body | rear | tail | tail fin
SPLIT = int(np.flatnonzero(STATIONS == JOINTS[1])[0]) + 1  # the skin is two pieces on the texture; the ring between them is there twice
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
SNOUT_SHAPE = [(0.40, 0.04), (0.76, 0.15), (0.96, 0.32), (1.00, 0.50), (0.94, 0.70), (0.74, 0.87), (0.38, 0.97)]
HEAD_SHAPE = [(0.32, 0.02), (0.62, 0.10), (0.87, 0.27), (1.00, 0.50), (0.97, 0.72), (0.76, 0.90), (0.40, 0.985)]
BODY_SHAPE = [(0.26, 0.02), (0.56, 0.10), (0.86, 0.27), (1.00, 0.50), (0.94, 0.74), (0.72, 0.91), (0.38, 0.985)]
TAIL_SHAPE = [(0.40, 0.045), (0.74, 0.16), (0.94, 0.32), (1.00, 0.50), (0.93, 0.68), (0.72, 0.84), (0.38, 0.96)]
POINTS, WIDEST = 9, 4
SLIM = (0, 2, 4, 6, 8)    # points of a ring that snout and tail fin use
ROD_END = 3               # up to this ring the snout is a slim rod


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d):
    """Half ring across the body, in units. The cross-section passes gradually from snout to head, trunk and tail."""
    stops, shapes = [0.040, 0.076, 0.140, 0.230, 0.530, 0.700], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    shape = [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]
    ring = np.array([(fx * OUTLINE("w", d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if d in (STATIONS[ROD_END], JOINTS[2]):  # where fewer points take over, the others lie on the straight lines between them
        ring[1:-1:2] = (ring[:-2:2] + ring[2::2]) / 2
    return ring


RINGS = np.array([section(d) for d in STATIONS])
# On the blunt head the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE.columns["w"])))]) * LENGTH
ARCS = np.concatenate([np.zeros((len(RINGS), 1)), np.cumsum(np.hypot(*np.moveaxis(np.diff(RINGS[..., :2], axis=1), 2, 0)), axis=1)], axis=1)
GIRTH = ARCS[:, -1]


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


EYE = dict(d=0.0990, y=0.1270, radius=0.0185 * LENGTH)
SLIT = 0.1930       # the one gill opening, just before the pectoral fin


def slit(k):
    """The gill opening is a shallow arc, `k` being the place round the body."""
    return SLIT - 0.0060 * (np.asarray(k) - 5.2) ** 2


MOUTH = dict(front=0.0800, corner=0.0960, half=0.0190)

LAYOUT = {"skin": (2, 100), "skin_back": (2, 21), "pectoral": (352, 2), "dorsal_2": (340, 186), "pelvic": (306, 22), "dorsal_1": (415, 127),
          "pectoral_under": (350, 103), "caudal_lower": (183, 52), "anal": (21, 2), "caudal_upper": (65, 31), "spine": (503, 8), "flap": (62, 2),
          "flap_under": (462, 237), "jaw": (487, 2), "eye": (0, 0)}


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
SPINE = [(0.1900, 0.0000), (0.2480, 0.0720), (0.3150, 0.1330)]
FIRST_EDGE = [(0.3150, 0.1330), (0.3230, 0.1180), (0.3120, 0.0900), (0.3080, 0.0600), (0.3130, 0.0300), (0.3240, 0.0120), (0.3350, 0.0040)]
EDGES = {
    "dorsal_2": ([0.5180, 0.5450, 0.5700, 0.5900, 0.6020, 0.6120, 0.6180, 0.6280, 0.6450, 0.6700, 0.7000, 0.7200],
                 [0.0000, 0.0330, 0.0620, 0.0820, 0.0900, 0.0850, 0.0660, 0.0450, 0.0290, 0.0170, 0.0090, 0.0000]),
    "caudal_upper": ([0.7600, 0.7900, 0.8400, 0.9000, 0.9700], [0.0000, 0.0060, 0.0075, 0.0055, 0.0000]),
    "caudal_lower": ([0.7500, 0.7850, 0.8250, 0.8620, 0.8690, 0.8740, 0.8830, 0.9000, 0.9250, 0.9550, 0.9850],
                     [0.0000, 0.0210, 0.0420, 0.0600, 0.0590, 0.0470, 0.0370, 0.0300, 0.0200, 0.0090, 0.0000]),
    "anal": ([0.6860, 0.7050, 0.7260, 0.7400, 0.7460, 0.7480, 0.7500], [0.0000, 0.0140, 0.0290, 0.0360, 0.0330, 0.0160, 0.0000]),
}
SINK = 0.0050


def strip(name, stations, far):
    """A fin as a row of quads that leaves room for its painted edge."""
    at, height = EDGES[name]
    points = {}
    edge = np.interp(stations, at, height)
    for i, d in enumerate(stations):
        # high enough for the bulge of the edge between this station and the next ones
        room = 0.0012
        for j in (i - 1, i):
            if 0 <= j < len(stations) - 1:
                between = np.linspace(stations[j], stations[j + 1], 20)
                room = max(room, (np.interp(between, at, height) - np.interp(between, stations, edge)).max() + 0.0012)
        points[f"B{i}"], points[f"E{i}"] = (d, -SINK), (d, edge[i] + room)
    row = lambda kept: [f"B{a} E{a} E{b} B{b}" for a, b in zip(kept, kept[1:])]
    return Sheet(points, row(range(len(stations))), row(far))


def swept(points, tangent, short):
    """The corners of a paired fin, given as if it stood straight out, swept back."""
    return {name: (p * short, q - max(p, 0) * tangent, *rest) for name, (p, q, *rest) in points.items()}


def sheets():
    dorsal_1 = {"F": (0.1890, -0.006), "S1": SPINE[1], "S2": SPINE[2], "A": (0.3260, 0.1180), "T1": (0.3180, 0.0640), "T2": (0.3380, 0.0110), "R": (0.3380, -0.006), "M": (0.2700, -0.006)}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = swept({"B0": (-0.016, 0.000, 0.0030), "B1": (-0.016, -0.026, 0.0050), "B2": (-0.016, -0.056, 0.0015),
                      "L1": (0.060, 0.0080, 0.0), "M": (0.058, -0.045, 0.0032), "R": (0.028, -0.1080, 0.0), "R2": (0.085, -0.1310, 0.0),
                      "H1": (0.130, 0.0070, 0.0), "H": (0.130, -0.0450, 0.0014), "H2": (0.130, -0.1230, 0.0), "C": (0.190, -0.0480, 0.0014),
                      "E1": (0.190, -0.0050, 0.0), "E2": (0.238, -0.0230, 0.0), "T": (0.264, -0.0500, 0.0), "E4": (0.244, -0.0690, 0.0), "E5": (0.190, -0.0950, 0.0)}, 0.46, 0.89)
    pelvic = swept({"B0": (-0.014, 0.002), "B1": (-0.014, -0.052), "E1": (0.050, 0.004), "E2": (0.098, -0.012), "E3": (0.124, -0.036), "E4": (0.114, -0.056), "E5": (0.060, -0.080), "E6": (0.018, -0.074)}, 0.62, 0.86)
    return {
        "dorsal_1": Sheet(dorsal_1, ["F S1 T1 M", "S1 S2 A T1", "M T1 T2 R"], ["F S2 A M", "M A T2 R"]),
        "dorsal_2": strip("dorsal_2", (0.518, 0.560, 0.602, 0.622, 0.655, 0.720), (0, 2, 3, 5)),
        "caudal_upper": strip("caudal_upper", (0.760, 0.840, 0.970), (0, 1, 2)),
        "caudal_lower": strip("caudal_lower", (0.750, 0.805, 0.866, 0.884, 0.925, 0.985), (0, 2, 3, 5)),
        "anal": strip("anal", (0.686, 0.742, 0.751), (0, 1, 2)),
        "pectoral": Sheet(pectoral, ["B0 L1 M B1", "B1 M R B2", "L1 H1 H M", "M H H2 R2", "M R2 R"], ["B0 H1 H2 B2", "B2 H2 R2 R"]),
        "pelvic": Sheet(pelvic, ["B0 E1 E5 B1", "E1 E2 E3 E5", "E3 E4 E5", "B1 E5 E6"], ["B0 E2 E4 B1", "B1 E4 E5 E6"]),
    }


TIP = ["H1 E1 C H", "H C E5 H2", "E1 E2 C", "C E2 T E4", "C E4 E5"]
TIP_FAR = ["H1 E1 E5 H2", "E1 E2 E4 E5", "E2 T E4"]


def paired(d, x, y, droop):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, up."""
    droop = np.radians(droop)
    return np.array([x * LENGTH, y * LENGTH, z(d)]), np.array([np.cos(droop), -np.sin(droop), 0]), np.array([np.sin(droop), np.cos(droop), 0])


PECTORAL = paired(0.2040, 0.0510, 0.0520, 12.0)
PELVIC = paired(0.4980, 0.0340, 0.0440, 24.0)


def place_paired(frame):
    origin, out, up = frame
    return lambda p, q, h: origin + LENGTH * (p * out + h * up + q * np.array([0, 0, -1.0]))


def place_upright(d, q, h):
    return np.array([0, (top(d) + q) * LENGTH, z(d)])


def place_hanging(d, q, h):
    return np.array([0, (bot(d) - q) * LENGTH, z(d)])


# The flap that hangs from the tip of the snout like the blade of a hoe: along its middle from the root to the free
# end d, y, half width, how far its sides hang below the middle.
FLAP = [(0.0010, 0.0545, 0.0060, 0.0010), (0.0120, 0.0465, 0.0165, 0.0070), (0.0320, 0.0375, 0.0225, 0.0120), (0.0520, 0.0265, 0.0190, 0.0100), (0.0650, 0.0150, 0.0080, 0.0020)]
FLAP_THICK = 0.0024


def flap(mesh, kept=None, borrowed=False):
    rows = [FLAP[i] for i in kept or range(len(FLAP))]
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(FLAP)[:, :2], axis=0).T))])
    way = way[list(kept)] if kept else way
    for (a, u0), (b, u1) in zip(zip(rows, way), zip(rows[1:], way[1:])):
        for upper, island in ((1, "flap"), (-1, "flap_under")):
            lift = upper * FLAP_THICK
            corner = LAYOUT[island]
            spots = [(0, a, u0), (0, b, u1), (1, b, u1), (1, a, u0)]
            points = [(edge * w * LENGTH, (y - edge * sag + (1 - edge) * lift) * LENGTH, z(d)) for edge, (d, y, w, sag), _ in spots]
            uvs = [(corner[0] + u * LENGTH * DENSITY, corner[1] + edge * w * LENGTH * DENSITY) for edge, (_, _, w, _), u in spots]
            attrs = [(u / way[-1], edge, w) for edge, (_, _, w, _), u in spots]
            for side in (1, -1):
                mesh.add([np.array(p) * (side, 1, 1) for p in points], uvs, outward=(0, upper, 0.4 * upper), island=island, attrs=attrs, mirrored=side < 0 or borrowed)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.3)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.20))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    parts = sheets()
    model.bone("dorsal_fin_1", "body", (0, float(top(0.195)) * LENGTH, z(0.195)))
    model.bone("dorsal_fin_2", "tail", (0, float(top(0.53)) * LENGTH, z(0.530)))
    model.bone("anal_fin", "tail", (0, float(bot(0.69)) * LENGTH, z(0.690)))
    hinge = place_paired(PECTORAL)(*parts["pectoral"].points["H"][:2], 0)
    for side, flip in (("left", (-1, 1, 1)), ("right", (1, 1, 1))):
        model.bone(f"pectoral_{side}", "body", place_paired(PECTORAL)(0, -0.012, 0) * flip)
        model.bone(f"pectoral_{side}_tip", f"pectoral_{side}", hinge * flip)
        model.bone(f"pelvic_{side}", "rear", PELVIC[0] * flip)

    order = [*range(SPLIT), *range(SPLIT - 1, len(STATIONS))]
    loft = Loft(RINGS[order], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, order):
        flat[:, 0] = WAY[i] * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    station = lambda d: int(np.flatnonzero(STATIONS == d)[0])
    joints = (0, station(JOINTS[0]), SPLIT, station(JOINTS[2]) + 1)

    for i in range(len(loft.rings) - 1):
        if i == SPLIT - 1:
            continue
        points = SLIM if i < ROD_END or i >= joints[3] else range(POINTS)
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            inside = (0, np.mean([loft.rings[a][[0, -1], 1].mean() for a in (i, i + 1)]), np.mean([loft.rings[a][0, 2] for a in (i, i + 1)]))
            for side in (1, -1):
                meshes[sum(i >= first for first in joints[1:])].add(
                    [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] + corner for a, b in corners], inside=inside,
                    island="skin" if i < SPLIT else "skin_back", attrs=[(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners], mirrored=side < 0)

    ring, flat = loft.rings[0], loft.flat[0]  # tip of the snout
    for side in (1, -1):
        body.add([ring[j] * (side, 1, 1) for j in (0, 2, 6, 8)], [flat[j] + corner + (0.6, 0) for j in (0, 2, 6, 8)], outward=(0, 0, -1), island="skin", mirrored=True)
    flap(body)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, points in zip(joints[1:], meshes[1:], (range(POINTS), range(POINTS), SLIM)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[WIDEST, 0]
        inner = (ring - centre) * (0.92, 0.96, 1) + centre - (0, 0, reach)
        for k, m in zip(points, points[1:]):
            for side in (1, -1):
                flats = [loft.flat[index][b] + corner for b in (k, m)]
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], [flats[0] + (DENSITY * reach, 0), flats[0], flats[1], flats[1] + (DENSITY * reach, 0)],
                         inside=centre, island="skin" if index < SPLIT else "skin_back", mirrored=True)

    def skin_uv(d, k):
        """Where a place on head or trunk lies on the texture."""
        flats = np.array(loft.flat[:SPLIT])
        ring = [[np.interp(d, STATIONS[:SPLIT], flats[:, j, c]) for j in range(POINTS)] for c in (0, 1)]
        return np.array([np.interp(k, np.arange(POINTS), line) for line in ring]) + corner

    # The flap over the gill opening stands off the flank and ends in a dark gap.
    rows = (4.30, 4.90, 5.50, 6.20)
    ahead, behind = {4.30: 0.1780, 4.90: 0.1620, 5.50: 0.1620, 6.20: 0.1780}, lambda k: float(slit(k)) - 0.0004
    lift = {4.30: 0.006, 4.90: 0.045, 5.50: 0.050, 6.20: 0.006}
    outwards = {k: unit([1, -0.32 * (k - 4.1), 0]) for k in rows}
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rows, rows[1:]):
            front, back = [on_skin(ahead[k], k) + 0.004 * outwards[k] for k in (a, b)], [on_skin(behind(k), k) + lift[k] * outwards[k] for k in (a, b)]
            foot = [on_skin(behind(k), k) - 0.02 * outwards[k] for k in (a, b)]
            body.add([p * flip for p in (front[0], back[0], back[1], front[1])], [skin_uv(ahead[a], a), skin_uv(behind(a), a), skin_uv(behind(b), b), skin_uv(ahead[b], b)], outward=(side, 0, 0), island="skin", mirrored=True)
            body.add([p * flip for p in (back[0], foot[0], foot[1], back[1])], [skin_uv(slit(k) + more, k) for more, k in ((0.0003, a), (0.0014, a), (0.0014, b), (0.0003, b))], outward=(0, 0, 1), island="skin", mirrored=True)

    # The small mouth under the head, behind the snout: a lower jaw that stands out a little.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.0110, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 0.95, 0.1180) for x in shares]
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, (0.060, 0.054, 0.012))]
    high = [p + (0, 0.090, 0.03) for p in low]
    back = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.02, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(2):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            body.add([p * flip for p in (low[a], low[a + 1], back[a + 1], back[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            body.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(lips[j][0], lips[j][1] + more) for j, more in ((a, 0.0045), (a + 1, 0.0045), (a + 1, 0.0010), (a, 0.0010))], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: domes high in the flank of the head. The rim follows the skin, the eyeball a plane beside it.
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

    model.add_far(loft, corner, {"body": (0, joints[1]), "rear": (joints[1], SPLIT - 1), "tail": (SPLIT, joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.030)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=0.0060)
    flap(model.far["body"], kept=(0, 2, 4), borrowed=True)

    for name, bone, place in (("dorsal_1", "dorsal_fin_1", place_upright), ("dorsal_2", "dorsal_fin_2", place_upright), ("anal", "anal_fin", place_hanging),
                              ("caudal_upper", "caudal_fin", place_upright), ("caudal_lower", "caudal_fin", place_hanging)):
        part = parts[name]
        part.add_to(model.mesh(bone), place, (1, 0, 0), DENSITY, LAYOUT[name], name)
        part.add_to(model.far.setdefault(bone, Mesh()), place, (1, 0, 0), DENSITY, LAYOUT[name], name, faces=part.far_faces, borrowed=True)
    # The strong spine at the front of the first fin.
    mesh, (u, v) = model.mesh("dorsal_fin_1"), LAYOUT["spine"]
    sizes, full = (0.075, 0.052, 0.0), SPINE[2][1] * LENGTH * DENSITY
    edge = [place_upright(d, q if i else -0.004, 0) for i, (d, q) in enumerate(SPINE)]
    for i in range(2):
        for side in (1, -1):
            behind = [edge[j] + (side * sizes[j], 0, 0.17 * (1 - 0.35 * j) if j < 2 else 0.0) for j in (i, i + 1)]
            front = [edge[j] - (0, -0.02, 0.045) for j in (i, i + 1)]
            rise = [SPINE[j][1] * LENGTH * DENSITY for j in (i, i + 1)]
            mesh.add([front[0], front[1], behind[1], behind[0]], [(u, v + full - rise[0]), (u, v + full - rise[1]), (u + 7, v + full - rise[1]), (u + 7, v + full - rise[0])],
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
    return model, parts


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 2.5


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK, DARK, WHITE = (92, 78, 62), (58, 46, 41), (238, 238, 230)
SILVER, EDGE = (206, 208, 192), (232, 234, 230)

# The dark blotches: place along the body and depth below the back (0 to 1), half length and half height in the same
# measures, strength. One row over the lateral line, one under it, the round one on the cheek, bars on the tail.
BLOTCHES = [
    (0.153, 0.360, 0.0280, 0.115, 1.00), (0.116, 0.740, 0.0130, 0.080, 0.50),
    (0.182, 0.070, 0.0300, 0.090, 0.90), (0.250, 0.140, 0.0250, 0.100, 1.00), (0.312, 0.080, 0.0260, 0.070, 0.80), (0.340, 0.165, 0.0270, 0.085, 1.00),
    (0.411, 0.130, 0.0330, 0.105, 0.95), (0.470, 0.060, 0.0200, 0.090, 0.80), (0.527, 0.180, 0.0350, 0.110, 1.00), (0.602, 0.120, 0.0230, 0.120, 0.85), (0.652, 0.280, 0.0290, 0.150, 0.95),
    (0.258, 0.440, 0.0270, 0.060, 0.90), (0.306, 0.420, 0.0330, 0.080, 1.00), (0.383, 0.440, 0.0170, 0.055, 0.70), (0.440, 0.430, 0.0330, 0.080, 1.00),
    (0.500, 0.500, 0.0170, 0.060, 0.65), (0.568, 0.530, 0.0320, 0.090, 0.90), (0.622, 0.640, 0.0150, 0.080, 0.50),
    (0.715, 0.300, 0.0260, 0.230, 0.85),
]
LATERAL = [(0.140, 0.206), (0.165, 0.220), (0.205, 0.265), (0.300, 0.280), (0.420, 0.285), (0.530, 0.320), (0.655, 0.420), (0.755, 0.480), (0.860, 0.40), (0.980, 0.40)]
# The canals of the head, as length and height.
CANALS = [
    [(0.140, 0.140), (0.128, 0.122), (0.121, 0.103), (0.104, 0.098), (0.088, 0.103), (0.076, 0.112), (0.066, 0.100), (0.056, 0.072)],
    [(0.104, 0.098), (0.101, 0.076), (0.090, 0.050), (0.086, 0.036)],
    [(0.121, 0.103), (0.140, 0.082), (0.146, 0.060)],
    [(0.140, 0.140), (0.131, 0.158), (0.127, 0.167)],
]


def flat_line(places):
    """A line on the side of the animal in the coordinates of the unrolled skin."""
    return [(float(np.interp(d, STATIONS, WAY)), round_at(d, k_at(d, y))) for d, y in places]


def paint_skin(mask, attrs):
    x, y, d, k, _, t = (attrs[..., i] for i in range(6))
    d, dy, dx = d / LENGTH + 0.5, y / LENGTH, x / LENGTH
    along, girth = np.interp(d, STATIONS, WAY), np.interp(d, STATIONS, GIRTH)
    round_ = t * girth
    broad, fine = noise(along * 1.5, round_ * 2.0, 1), noise(along * 9, round_ * 9, 7)
    depth = (top(d) - dy) / (top(d) - bot(d))

    # ground: olive brown on the back, then silver with a greenish and a rosy sheen, white below
    colour = paintkit.ramp(depth + 0.06 * (broad - 0.5), [0.0, 0.10, 0.24, 0.45, 0.68, 0.84, 1.0], [BACK, (132, 120, 96), (190, 184, 156), (214, 214, 194), (232, 234, 226), (244, 244, 238), (240, 240, 234)])
    sheen = noise(along * 0.9 + 7, round_ * 1.6, 11)
    middle = step(0.12, 0.35, depth) * step(0.95, 0.70, depth)
    colour = mix(colour, (184, 204, 200), 0.30 * middle * step(0.55, 0.85, sheen))
    colour = mix(colour, (222, 200, 192), 0.28 * middle * step(0.45, 0.15, sheen))

    # the blotches, uneven at their edges and running into each other here and there
    warp_d, warp_y = 0.024 * (noise(along * 2.0, round_ * 2.6, 21) - 0.5), 0.15 * (noise(along * 2.2, round_ * 2.2, 22) - 0.5)
    dark = np.zeros(d.shape)
    for at, deep, long, high, much in BLOTCHES:
        near = np.sqrt(np.abs((d + warp_d - at) / long) ** 2.3 + np.abs((depth + warp_y - deep) / high) ** 2.3)
        dark = np.maximum(dark, much * step(1.22, 0.72, near))
    ridge = step(0.085, 0.035, depth + 0.05 * (broad - 0.5)) * step(0.115, 0.150, d)
    dark = np.maximum(dark, 0.62 * ridge)
    colour = mix(colour, paintkit.ramp(depth, [0.0, 0.3, 0.7], [(60, 47, 41), (66, 53, 47), (92, 78, 72)]), 0.90 * dark)

    # Head: smooth, brown on the crown, the cheeks silver green, a rosy grey snout.
    head = step(0.150, 0.115, d)
    face = paintkit.ramp(depth + 0.10 * (broad - 0.5), [0.0, 0.14, 0.34, 0.60, 0.80, 1.0], [(88, 72, 58), (112, 96, 76), (178, 170, 140), (212, 212, 188), (234, 236, 226), WHITE])
    rod = step(0.066, 0.040, d)
    face = mix(face, paintkit.ramp(depth, [0.0, 0.35, 0.8, 1.0], [(134, 116, 108), (164, 146, 138), (196, 180, 172), (206, 188, 180)]), rod)
    colour = mix(colour, face, head * (1 - 0.9 * dark))
    dots = (paintkit.cell_random((along * DENSITY / 2).astype(int), (round_ * DENSITY / 2).astype(int), 3) > 0.80) & (k < 4.5)
    colour = mix(colour, (108, 90, 80), 0.28 * dots * step(0.100, 0.070, d))

    # the lateral line and the canals of the head: fine dark threads with a pale side
    def canal(line, much):
        nonlocal colour
        off, _ = polyline_distance(along, round_, line)
        colour = mix(colour, (228, 226, 208), 0.30 * much * step(0.050, 0.030, off))
        colour = mix(colour, (66, 54, 48), 0.72 * much * step(0.018, 0.008, off))
    side_line = np.array(LATERAL)
    places = [(at, float(top(at) - (np.interp(at, *side_line.T) + 0.012 * np.sin(at * 130)) * (top(at) - bot(at)))) for at in np.linspace(LATERAL[0][0], LATERAL[-1][0], 60)]
    canal(flat_line(places), 0.80)
    for line in CANALS:
        canal(flat_line(line), 0.70)

    # Under the head: the nostrils close before the mouth, and its arc.
    below = k > 5.0
    nostril = np.hypot((dx - 0.0075) / 0.0032, (d - 0.0730) / 0.0028)
    colour = np.where((below & (nostril < 1))[..., None], (112, 82, 80), colour)
    gape = (k > 5.2) & (dx < MOUTH["half"] + 0.0015) & (np.abs(d - mouth_at(np.minimum(dx, MOUTH["half"])) + 0.0015) < 0.0028)
    colour = np.where(gape[..., None], (104, 62, 62), colour)

    # A shadow round the eye, the gill opening with its flap, the shade behind the root of the pectoral fin.
    lid = np.hypot(d - EYE["d"], dy - EYE["y"]) * LENGTH / EYE["radius"]
    colour *= (1 - 0.20 * step(1.35, 1.02, lid) * (k > 1))[..., None]
    beside = step(4.30, 4.50, k) * step(6.50, 6.20, k)
    colour *= (1 - 0.10 * beside * step(slit(k) - 0.0090, slit(k) - 0.0025, d) * (d < slit(k)))[..., None]
    colour = mix(colour, WHITE, 0.45 * beside * (d > slit(k) - 0.0030) * (d < slit(k)))
    colour = np.where(((beside > 0.3) & (d >= slit(k)) & (d < slit(k) + 0.0034))[..., None], (132, 104, 96), colour)
    root = np.hypot((d - 0.235) / 0.045, (dy - PECTORAL[0][1] / LENGTH + 0.002) / 0.012)
    colour *= (1 - 0.16 * step(1.0, 0.5, root))[..., None]

    # the upper lobe of the tail: pale along its middle, dark above
    lobe = step(0.745, 0.80, d)
    colour = mix(colour, paintkit.ramp(depth, [0.0, 0.25, 0.45, 0.75, 1.0], [(66, 54, 50), (104, 92, 82), (182, 178, 162), (190, 186, 172), (120, 108, 100)]), 0.88 * lobe)
    # form: light on the shoulder, a turn into shadow over the edge of the belly
    shade = np.interp(t, [0.0, 0.08, 0.20, 0.34, 0.55, 0.72, 0.84, 1.0], [0.96, 1.00, 1.05, 1.03, 1.00, 0.96, 0.95, 0.98])
    return colour * (shade * (0.965 + 0.07 * broad))[..., None]


def paint_jaw(attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    behind = d - mouth_at(x)
    colour = np.broadcast_to(np.array(WHITE, float), (*d.shape, 3)).copy()
    colour = mix(colour, (186, 146, 142), 0.8 * step(0.0090, 0.0045, behind))
    return mix(colour, (140, 94, 92), 0.75 * step(0.0024, 0.0008, behind))


def paint_flap(attrs, under):
    """The blade of the hoe: soft skin, grey above, rosy violet and full of pores below."""
    u, edge = attrs[..., 0], attrs[..., 1]
    if under:
        colour = paintkit.ramp(u, [0, 0.4, 1.0], [(196, 170, 168), (176, 138, 146), (158, 120, 132)])
    else:
        colour = paintkit.ramp(u, [0, 0.3, 1.0], [(164, 146, 138), (150, 128, 124), (134, 110, 112)])
    colour = mix(colour, (208, 188, 184), 0.55 * step(0.72, 0.92, edge))
    pores = paintkit.cell_random((u * 24).astype(int), (edge * 7).astype(int), 5) > 0.78
    return mix(colour, (104, 80, 88), 0.32 * pores * (edge < 0.75))


def paint_eye(attrs):
    """Silver iris with a touch of green, a wide dark pupil that shines green, a dark lid round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    rim = np.hypot(a, b)
    colour = paintkit.ramp(b, [-0.8, -0.2, 0.3, 0.8], [(164, 170, 138), (206, 208, 176), (196, 198, 170), (132, 132, 110)])
    colour = mix(colour, (112, 96, 80), 0.8 * step(0.66, 0.74, rim))
    colour = mix(colour, (72, 58, 50), step(0.72, 0.80, rim))
    colour = np.where((rim < 0.53)[..., None], (30, 40, 38), colour)
    colour = np.where((rim < 0.44)[..., None], paintkit.ramp(np.hypot(a + 0.08, b - 0.10), [0.0, 0.25, 0.5], [(58, 92, 74), (30, 56, 48), (16, 28, 28)]), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (228, 240, 234), colour)


def paint_upright(name, attrs):
    """The fins on the midline. Returns the colour and where the fin is."""
    d, q = attrs[..., 0], attrs[..., 1]
    if name == "dorsal_1":
        behind = np.interp(q, [p[1] for p in FIRST_EDGE][::-1], [p[0] for p in FIRST_EDGE][::-1])
        lean = np.interp(q, [p[1] for p in SPINE], [p[0] for p in SPINE])
        share = np.clip((d - lean) / np.maximum(behind - lean, 1e-4), 0, 1.3)
        shown = (d > lean - 0.002) & (d < np.where(q < 0.004, 0.3350, behind))
        rays = np.sin(np.arctan2(q + 0.030, d - 0.150) * 62)
        blot = noise(d * 60, q * 60, 12)
        colour = paintkit.ramp(q + 0.030 * (blot - 0.5), [0.0, 0.020, 0.045, 0.080, 0.110], [(112, 96, 80), (184, 172, 148), (200, 190, 170), (158, 144, 130), (80, 66, 60)])
        colour *= (1 + 0.06 * rays)[..., None]
        return mix(colour, (46, 38, 38), 0.80 * step(0.62, 0.95, share) * step(0.004, 0.030, q)), shown
    at, height = EDGES[name]
    edge = np.interp(d, at, height)
    share = q / np.maximum(edge, 1e-4)
    rays = np.sin((d + q * 0.7) * LENGTH * 2 * np.pi * 4.6)
    shown = (q < edge + 0.0003) & (edge > 0.0008)
    if name == "dorsal_2":
        blot = noise(d * 55, q * 55, 14)
        colour = paintkit.ramp(q + 0.022 * (blot - 0.5), [0.0, 0.016, 0.036, 0.060, 0.085], [(108, 92, 76), (178, 166, 142), (196, 186, 166), (140, 126, 114), (62, 50, 47)])
        hind = np.interp(q, [0.0, 0.009, 0.029, 0.045, 0.066, 0.085], [0.715, 0.700, 0.645, 0.628, 0.618, 0.612])
        colour = mix(colour, (52, 42, 41), 0.60 * step(0.024, 0.010, hind - d))
        colour = mix(colour, EDGE, 0.70 * step(0.0042, 0.0022, hind - d) * step(0.075, 0.060, q))
    elif name == "anal":
        colour = paintkit.ramp(share, [0.0, 0.3, 0.7, 1.0], [(196, 192, 178), (170, 162, 152), (206, 204, 198), EDGE])
    elif name == "caudal_upper":
        colour = paintkit.ramp(share, [0.0, 0.5, 1.0], [(66, 54, 50), (56, 46, 44), (46, 38, 38)])
    else:
        colour = paintkit.ramp(share, [0.0, 0.18, 0.45, 1.0], [(140, 128, 118), (108, 95, 88), (72, 60, 58), (58, 48, 48)])
        colour = mix(colour, (170, 164, 152), 0.55 * step(0.030, 0.0, d - 0.752) * step(0.9, 0.3, share))
        colour = mix(colour, EDGE, 0.62 * step(0.0040, 0.0020, edge - q) * step(0.872, 0.862, d))  # pale lower margin of the lobe
    return colour * (1 + 0.06 * rays * step(0.05, 0.3, share))[..., None], shown | ((q < 0) & (d > at[0]) & (d < at[-1]))


def paint_paired(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    big = name.startswith("pectoral")
    names = ("B0 L1 H1 E1 E2 T E4 E5 H2 R2 R B2" if big else "B0 E1 E2 E3 E4 E5 E6 B1").split()
    outline = [part.points[n][:2] for n in names]
    lead, _ = polyline_distance(p, q, outline[:names.index("T" if big else "E3") + 1])
    trail, _ = polyline_distance(p, q, outline[names.index("T" if big else "E3"):])
    straight = q + np.maximum(p, 0) * (0.52 if big else 0.72)  # as if the fin were not swept back
    out = np.clip(p / part.high[0], 0, 1)
    rays = np.sin(np.arctan2(straight + 0.028, p + 0.060) * (64 if big else 46))
    uneven = noise(p * 48, q * 48, 15)
    if name.endswith("_under"):
        flesh = np.hypot((p + 0.010) / 0.130, (straight + 0.035) / 0.088) + 0.18 * (uneven - 0.5)
        colour = mix(np.broadcast_to(np.array((122, 106, 114), float), (*p.shape, 3)), (226, 222, 214), step(1.12, 0.92, flesh))
        colour *= (1 + 0.05 * rays * step(0.9, 1.1, flesh))[..., None]
        return mix(colour, EDGE, 0.70 * step(0.0045, 0.0022, trail) * (p > 0.02))
    if big:
        # pale round the fleshy root with its dark spot, a dark wing, a white hind margin
        flesh = np.hypot((p + 0.006) / 0.078, (straight + 0.034) / 0.064) + 0.30 * (uneven - 0.5)
        colour = paintkit.ramp(out, [0, 0.35, 0.65, 1.0], [(84, 70, 62), (74, 61, 56), (82, 69, 65), (66, 55, 54)])
        colour *= (1 + 0.08 * rays * step(0.9, 1.15, flesh))[..., None]
        colour = mix(colour, (176, 168, 148), 0.80 * step(1.30, 0.95, flesh))
        spot = np.hypot((p - 0.030) / 0.036, (straight + 0.030) / 0.026) + 0.25 * (uneven - 0.5)
        colour = mix(colour, DARK, 0.90 * step(1.08, 0.80, spot))
        window = np.hypot((p - 0.150) / 0.050, (straight + 0.050) / 0.030) + 0.5 * (uneven - 0.5)
        colour = mix(colour, (128, 114, 104), 0.50 * step(1.05, 0.55, window))
    else:
        colour = paintkit.ramp(out + 0.25 * (uneven - 0.5), [0, 0.22, 0.45, 1.0], [(182, 176, 158), (150, 138, 122), (76, 63, 58), (64, 53, 52)])
        colour *= (1 + 0.07 * rays * step(0.2, 0.4, out))[..., None]
    colour = mix(colour, (168, 150, 134), 0.45 * step(0.0042, 0.0018, lead) * (p > 0.005))
    return mix(colour, EDGE, 0.85 * step(0.0046, 0.0026, trail) * (p > 0.004))


def paint(model, parts):
    faces = model.faces()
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
    for name in ("dorsal_1", *EDGES):
        show(name, lambda mask, attrs, n=name: paint_upright(n, attrs))
    show("skin", paint_skin)
    show("skin_back", paint_skin)
    show("eye", lambda mask, attrs: paint_eye(attrs))
    show("jaw", lambda mask, attrs: paint_jaw(attrs))
    show("flap", lambda mask, attrs: paint_flap(attrs, False), 1)
    show("flap_under", lambda mask, attrs: paint_flap(attrs, True), 1)
    for name in ("pectoral", "pectoral_under", "pelvic"):
        show(name, lambda mask, attrs, n=name: paint_paired(n, attrs, parts[n.removesuffix("_under")]), 1)
    show("spine", lambda mask, attrs: mix(paintkit.ramp(attrs[..., 1], [0, 0.03, 0.09, 0.133], [(112, 94, 78), (158, 140, 120), (150, 130, 112), (92, 74, 64)]), (72, 58, 52), 0.6 * step(0.50, 0.95, attrs[..., 0])), 1)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It flies: the pectoral fins beat like wings, the body hangs nearly straight between them.

CHAIN = ("body", "rear", "tail", "caudal_fin")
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
    idle = animkit.Clip(3.0, 36)
    undulate(idle, ([0, 0.3, 0.6, 1.0], [0.002, 0.001, 0.007, 0.022]), 1.3)
    fly(idle, 1, 9, 10, 75, 10, 4)
    idle.track("root", "position", lambda phase: (0, 0.22 + 0.05 * animkit.sine(phase, 1, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * (4 + 4 * animkit.sine(phase, 1, 90))))
    clips["idle"] = idle

    # Cruising: slow beats of the wings, tail and tail fin only follow.
    swim = animkit.Clip(1.2, 28)
    undulate(swim, ([0, 0.25, 0.53, 0.755, 1.0], [0.004, 0.003, 0.010, 0.022, 0.042]), 1.2)
    fly(swim, 1, 15, 27, 75, 21, 11)
    swim.track("root", "position", lambda phase: (0, 0.34 - 0.13 * animkit.sine(phase, 1, 20), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 6, s * (8 + 5 * animkit.sine(phase, 1, 120))))
    clips["swim"] = swim

    # Fleeing: the wings swept back and pressed close, now the tail drives it like a shark's. The spine lies down in its groove.
    dart = animkit.Clip(0.3, 14)
    undulate(dart, ([0, 0.2, 0.53, 0.755, 1.0], [0.018, 0.012, 0.042, 0.080, 0.125]), 1.15)
    fly(dart, 1, 4, 6, 75, 6, 4, sweep=42)
    dart.hold("dorsal_fin_1", "rotation", (-30, 0, 0))
    for bone in ("dorsal_fin_2", "anal_fin"):
        dart.hold(bone, "scale", (1, 0.80, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 24, sign * 12))
    clips["dart"] = dart

    # On land it lies on its side, the lower wing flat against the belly, and throws its tail up again and again.
    flop = animkit.Clip(1.0, 28)
    curl = lambda phase: animkit.sine(phase, 2) * (0.75 + 0.25 * animkit.sine(phase, 1, 40))
    for bone, degrees, lag in (("body", 8, 0), ("rear", -12, 0.03), ("tail", -13, 0.06), ("caudal_fin", -12, 0.09)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.65 + 0.85 * curl(phase - l)), 0))
    flop.hold("root", "rotation", (0, 0, 90))
    ground = LENGTH * (float(top(0.3) + bot(0.3)) / 2 - 0.060)
    flop.track("root", "position", lambda phase: (0, 0.12 + 0.22 * abs(curl(phase)) - ground, 0))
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
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish.faces())
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2.0, 1.2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish.faces()) if args.layout else paint(fish, fins)))
