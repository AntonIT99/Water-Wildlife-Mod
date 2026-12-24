"""Spotted wobbegong (Orectolobus maculatus): model, texture and animations.

    python tools/species/spotted_wobbegong.py            writes the three asset files
    python tools/species/spotted_wobbegong.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the snout to the tip of
the tail. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the ground.
Outline and places of the fins are measured on an engraving in pure side view, breadths on photographs from
above and from the front. The shark lies on its flat belly, its paired fins spread on the ground.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "spotted_wobbegong"
WIDTH, HEIGHT = 512, 512
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of shark
UNDER_DENSITY = 18  # the plain undersides of the paired fins and the inside of the mouth need less
EYE_DENSITY = 60
LENGTH = 24.0


def z(d):
    return (d - 0.5) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Height of the middle of the back and of the underside, half width. In front of the hinge of the jaw the underside
# is the roof of the mouth; the lower jaw is a part of its own.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0500, 0.0330, 0.0230),
    (0.006, 0.0590, 0.0325, 0.0440),
    (0.018, 0.0680, 0.0315, 0.0610),
    (0.036, 0.0750, 0.0305, 0.0735),
    (0.060, 0.0800, 0.0305, 0.0810),
    (0.078, 0.0830, 0.0050, 0.0845),
    (0.096, 0.0855, 0.0025, 0.0870),
    (0.116, 0.0880, 0.0020, 0.0890),
    (0.145, 0.0925, 0.0020, 0.0905),
    (0.190, 0.0985, 0.0020, 0.0890),
    (0.250, 0.1040, 0.0020, 0.0845),
    (0.320, 0.1045, 0.0020, 0.0770),
    (0.385, 0.1000, 0.0020, 0.0675),
    (0.440, 0.0935, 0.0025, 0.0570),
    (0.500, 0.0840, 0.0045, 0.0435),
    (0.560, 0.0740, 0.0075, 0.0345),
    (0.625, 0.0645, 0.0110, 0.0270),
    (0.710, 0.0550, 0.0150, 0.0200),
    (0.800, 0.0490, 0.0185, 0.0140),
    (0.885, 0.0590, 0.0350, 0.0080),
    (0.965, 0.0795, 0.0680, 0.0018),
])
JOINTS = (0.440, 0.625, 0.800)  # body | rear | tail | tail fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. The head is a flat box with ridges that carry the eyes, the trunk a dome.
SHAPES = {
    0.000: [(0.28, 0.00), (0.56, 0.05), (0.80, 0.22), (0.95, 0.50), (1.00, 0.80), (0.93, 1.00), (0.55, 1.00)],
    0.036: [(0.27, -0.02), (0.52, -0.01), (0.76, 0.17), (0.93, 0.47), (1.00, 0.80), (0.95, 1.00), (0.55, 1.00)],
    0.060: [(0.27, -0.01), (0.52, -0.02), (0.75, 0.18), (0.93, 0.47), (1.00, 0.80), (0.95, 1.00), (0.55, 1.00)],
    0.078: [(0.27, -0.01), (0.51, -0.055), (0.73, 0.15), (0.90, 0.35), (1.00, 0.68), (0.95, 0.91), (0.60, 1.00)],
    0.096: [(0.26, -0.01), (0.51, -0.120), (0.74, 0.14), (0.90, 0.35), (1.00, 0.70), (0.95, 0.92), (0.60, 1.00)],
    0.116: [(0.26, -0.01), (0.52, -0.030), (0.74, 0.15), (0.90, 0.36), (1.00, 0.71), (0.95, 0.92), (0.60, 1.00)],
    0.145: [(0.26, 0.00), (0.53, 0.050), (0.77, 0.17), (0.92, 0.39), (1.00, 0.72), (0.95, 0.92), (0.60, 1.00)],
    0.190: [(0.26, 0.015), (0.53, 0.080), (0.77, 0.21), (0.92, 0.43), (1.00, 0.74), (0.95, 0.93), (0.60, 1.00)],
    0.320: [(0.26, 0.020), (0.52, 0.100), (0.76, 0.24), (0.91, 0.45), (1.00, 0.75), (0.95, 0.93), (0.60, 1.00)],
    0.500: [(0.30, 0.030), (0.58, 0.120), (0.81, 0.27), (0.94, 0.47), (1.00, 0.73), (0.92, 0.91), (0.55, 1.00)],
    0.710: [(0.36, 0.045), (0.68, 0.160), (0.89, 0.33), (0.99, 0.53), (1.00, 0.74), (0.80, 0.91), (0.42, 1.00)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
POINTS = 9
WIDEST = 5


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d):
    """Half ring across the body, in units. Where the tail is thin, two of its points lie on their neighbours,
    which saves the faces between them."""
    shape = [tuple(np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)) for k in range(SHAPE.shape[1])]
    width, high, low = OUTLINE("w", d), top(d), bot(d)
    ring = np.array([(fx * width * LENGTH, (high - fy * (high - low)) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if d > JOINTS[1] + 0.001:
        ring[1], ring[7] = ring[0], ring[8]
    return ring


FRONT = (0.000, 0.006, 0.018, 0.036, 0.060, 0.078, 0.096, 0.116, 0.145, 0.190, 0.250, 0.320, 0.385, 0.440)
BACK = (0.440, 0.500, 0.560, 0.625, 0.710, 0.800, 0.885, 0.965)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.where(STATIONS[1:] < 0.07, np.diff(OUTLINE("w", STATIONS)), 0)))]) * LENGTH
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])

EYE = dict(d=0.0965, y=0.0855, long=0.185, high=0.115)  # half axes in units
EYE_RIM = 1.45


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def size(self, density):
        return (self.high - self.low) * density

    def uv(self, name, density, corner):
        p, q = self.points[name][:2]
        return corner[0] + (p - self.low[0]) * density, corner[1] + (self.high[1] - q) * density

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + side * h * normal

    def add_to(self, mesh, frame, density, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, density, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


SINK = 0.007  # how deep the fins on the midline stand in the body


def on_back(d, height, thick=0.0):
    return d, float(top(d)) + height, thick


def under_belly(d, depth, thick=0.0):
    return d, float(bot(d)) - depth, thick


def fins():
    dorsal_1 = {"F": on_back(0.500, -SINK), "M": on_back(0.555, -SINK, 0.0065), "R": on_back(0.600, -SINK, 0.0030),
                "E1": on_back(0.531, 0.017, 0.0022), "E2": on_back(0.558, 0.050), "E3": on_back(0.578, 0.068), "E4": on_back(0.594, 0.073), "E5": on_back(0.606, 0.066),
                "E6": on_back(0.606, 0.043), "E7": on_back(0.609, 0.020), "E8": on_back(0.621, 0.006), "E9": on_back(0.612, 0.001)}
    dorsal_2 = {"F": on_back(0.629, -SINK), "M": on_back(0.670, -SINK, 0.0050), "R": on_back(0.708, -SINK, 0.0022),
                "E1": on_back(0.655, 0.016, 0.0018), "E2": on_back(0.680, 0.046), "E3": on_back(0.698, 0.061), "E4": on_back(0.713, 0.065), "E5": on_back(0.723, 0.058),
                "E6": on_back(0.721, 0.036), "E7": on_back(0.724, 0.016), "E8": on_back(0.735, 0.005), "E9": on_back(0.722, 0.001)}
    anal = {"F": under_belly(0.728, -SINK), "M": under_belly(0.756, -SINK, 0.0030), "R": under_belly(0.782, -SINK, 0.0012),
            "E1": under_belly(0.752, 0.007), "E2": under_belly(0.784, 0.015), "E3": under_belly(0.806, 0.0155), "E4": under_belly(0.814, 0.010), "E5": under_belly(0.797, 0.000)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    caudal = {"A0": axis(0.798), "A1": axis(0.880), "A2": axis(0.955)}
    # measured on the engraving: along the low lower lobe, up to the notch, round the end, back along the upper edge
    edge = [(0.812, 0.0230), (0.842, 0.0110), (0.885, 0.0050), (0.922, 0.0055), (0.946, 0.0160), (0.960, 0.0420), (0.975, 0.0310), (0.990, 0.0320),
            (0.999, 0.0520), (1.000, 0.0740), (0.986, 0.0860), (0.955, 0.0835), (0.880, 0.0610), (0.798, 0.0500)]
    caudal.update({f"E{i}": (*at, 0.0) for i, at in enumerate(edge, 1)})
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.020, 0.004, 0.0035), "B1": (-0.020, -0.045, 0.0085), "B2": (-0.020, -0.098, 0.0030), "M": (0.058, -0.070, 0.0045),
                "E1": (0.036, -0.003, 0), "E2": (0.080, -0.026, 0), "E3": (0.114, -0.060, 0), "E4": (0.129, -0.094, 0), "E5": (0.124, -0.118, 0),
                "E6": (0.098, -0.131, 0), "E7": (0.052, -0.134, 0), "E8": (0.012, -0.133, 0), "E9": (-0.004, -0.112, 0)}
    pelvic = {"B0": (-0.016, 0.004, 0.0020), "B1": (-0.016, -0.040, 0.0050), "B2": (-0.016, -0.086, 0.0015),
              "E1": (0.024, -0.014, 0), "E2": (0.050, -0.043, 0), "E3": (0.064, -0.070, 0), "E4": (0.058, -0.091, 0), "E5": (0.022, -0.108, 0), "E6": (-0.002, -0.098, 0)}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R", "R E7 E8 E9"], ["F E2 E4 E5", "F E5 E7 R"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R", "R E7 E8 E9"], ["F E2 E4 E5", "F E5 E7 R"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5"], ["F E1 E3 E5"], "F E1 E2 E3 E4 E5"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 E4", "A1 E4 E5 E6", "A1 E6 A2", "A2 E6 E7 E8", "A2 E8 E9 E10", "A2 E10 E11 E12", "A1 A2 E12 E13", "A0 A1 E13 E14"],
                        ["A0 E1 E3 E4", "A0 E4 E6 E12", "E6 E7 E9 E10", "E6 E10 E11 E12", "A0 E12 E13 E14"], " ".join(f"E{i}" for i in range(1, 15))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 E3 M", "M E3 E4 E5", "M E5 E6 E7", "M E7 E8 E9", "B1 M E9 B2"], ["B0 E1 E2 E3", "B0 E3 E4 E5", "B0 E5 E6 E8", "B0 E8 E9 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 E5", "B1 E5 E6 B2"], ["B0 E2 E3 E4", "B0 E4 E5 B2"], "B0 E1 E2 E3 E4 E5 E6"),
    }


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(0.182, 0.0790, 0.0210, 7.0, 1.0)
PELVIC = paired(0.446, 0.0465, 0.0165, 9.0, 0.0)

# The lower jaw is a scoop of its own: rows from the lip to the throat, each from the middle outwards, as (x, y, d).
# The arc of the lip is the line of the mouth, at the very front of the snout.
JAW = [[(0.0, 0.0310, 0.0020), (0.026, 0.0305, 0.0050), (0.0480, 0.0300, 0.0130), (0.0670, 0.0300, 0.0330), (0.0780, 0.0300, 0.0800)],
       [(0.0, 0.0200, 0.0025), (0.026, 0.0200, 0.0055), (0.0500, 0.0200, 0.0150), (0.0690, 0.0205, 0.0350), (0.0800, 0.0220, 0.0820)],
       [(0.0, 0.0050, 0.0200), (0.026, 0.0050, 0.0225), (0.0480, 0.0055, 0.0310), (0.0630, 0.0075, 0.0480), (0.0750, 0.0110, 0.0850)],
       [(0.0, 0.0030, 0.0860), (0.026, 0.0030, 0.0860), (0.0460, 0.0032, 0.0860), (0.0580, 0.0045, 0.0860), (0.0700, 0.0090, 0.0870)]]
FLOOR = (0.0120, 0.0130, 0.0160, 0.0210, 0.0270)  # height of the floor of the mouth at its hind end, from the middle outwards
HINGE = (0.0280, 0.0810)  # y, d

# The fringe of skin round the head, along the edge of the upper lip and on to the root of the pectoral fin: foot (x, y, d)
# and hem of the sheet it is cut from. In front of it, by the nostrils, stand two longer barbels.
FRINGE = [((0.0400, 0.0365, 0.0070), (0.0540, 0.0080, -0.0040)), ((0.0580, 0.0355, 0.0190), (0.0760, 0.0060, 0.0080)), ((0.0715, 0.0350, 0.0370), (0.0930, 0.0050, 0.0300)),
          ((0.0795, 0.0350, 0.0600), (0.1030, 0.0045, 0.0590)), ((0.0835, 0.0330, 0.0880), (0.1070, 0.0040, 0.0900)), ((0.0870, 0.0310, 0.1160), (0.1090, 0.0040, 0.1210)),
          ((0.0880, 0.0295, 0.1450), (0.1090, 0.0040, 0.1510)), ((0.0860, 0.0280, 0.1800), (0.1050, 0.0050, 0.1870))]
BARBEL = [(0.0230, 0.0430, 0.0060), (0.0310, 0.0330, -0.0070), (0.0390, 0.0060, -0.0100)]  # x, y, d along it
BARBEL_WIDE = 0.0150
# Tassels: middle along the fringe (0..1), length (share of the sheet), width in texels, twigs.
TASSELS = [(0.045, 0.84, 5, 1), (0.120, 0.66, 4, 0), (0.185, 0.98, 6, 2), (0.262, 0.74, 4, 1), (0.330, 1.00, 6, 2), (0.400, 0.82, 5, 1), (0.462, 0.96, 6, 2),
           (0.560, 0.70, 5, 0), (0.625, 0.90, 7, 2), (0.770, 0.76, 7, 1), (0.925, 0.74, 8, 2)]


def pack(outlines, sizes):
    """Places the parts on the texture: each at the highest spot with room. `outlines` gives, for the pieces of skin, the upper and
    the lower edge of every column, so that the space beside the narrow tail is used too; `sizes` are plain boxes, the largest first."""
    taken, places = np.zeros((HEIGHT, WIDTH), bool), {}

    def free(shape):
        """First corner where the texels of `shape` are all free."""
        h, w = shape.shape
        columns = [(int(np.argmax(column)), h - int(np.argmax(column[::-1]))) for column in shape.T]
        above = np.concatenate([np.zeros((1, WIDTH), int), np.cumsum(taken, axis=0)])
        for y in range(HEIGHT - h + 1):
            for x in range(WIDTH - w + 1):
                if all(above[y + b, x + i] == above[y + a, x + i] for i, (a, b) in enumerate(columns)):
                    return x, y
        raise ValueError("the texture is too small")
    shapes = {}
    for name, (upper, lower) in outlines.items():
        rows = np.arange(int(np.ceil(lower.max())) + 4)[:, None]
        shapes[name] = (rows >= np.floor(upper)) & (rows <= np.ceil(lower) + 3)
    for name, size in sorted(sizes.items(), key=lambda item: -item[1][0] * item[1][1]):
        w, h = (int(np.ceil(side)) + 3 for side in size)
        shapes[name] = np.ones((h, w), bool)
    for name, shape in shapes.items():
        x, y = free(shape)
        taken[y:y + shape.shape[0], x:x + shape.shape[1]] |= shape
        places[name] = (x + 1.5, y + 1.5)
    return places


def edges(flat):
    """Upper and lower edge of a piece of skin in each column of texels, from its upper left corner."""
    rings = np.array(flat) - np.concatenate(flat).min(axis=0)
    columns = np.arange(int(np.ceil(rings[..., 0].max())) + 3) - 1.0
    reach = [np.stack([np.interp(columns + shift, rings[:, 0, 0], side) for shift in (-2, -1, 0, 1, 2)]) for side in (rings[..., 1].min(axis=1), rings[..., 1].max(axis=1))]
    return reach[0].min(axis=0), reach[1].max(axis=0)


def fringe_way():
    feet = np.array([[x, y, d] for (x, y, d), _ in FRINGE])
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(feet, axis=0), axis=1))]) * LENGTH


def fringe_high():
    return max(np.linalg.norm(np.subtract(a, b)) for a, b in FRINGE) * LENGTH


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    at = lambda x, y, d: np.array([x * LENGTH, y * LENGTH, z(d)])
    model.bone("root", None, (0, 1.0, 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", at(0, *HINGE))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "rear", "dorsal_1"), ("dorsal_fin_2", "tail", "dorsal_2"), ("anal_fin", "tail", "anal")):
        d, y = parts[part].points["M"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin.
    loft = Loft([section(d) for d in STATIONS], DENSITY, anchor=WIDEST)
    for flat, way in zip(loft.flat, WAY):
        flat[:, 0] = way * DENSITY
    pieces = [np.concatenate(loft.flat[:SPLIT]), np.concatenate(loft.flat[SPLIT:])]
    rows = [[np.array(point) for point in row] for row in JAW]
    down = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b[1] - a[1]) for a, b in zip(rows, rows[1:])])]) * LENGTH
    across = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(rows[1], rows[1][1:])])]) * LENGTH
    way, high = fringe_way(), fringe_high()
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    sizes = {"eye": 2 * reach * EYE_DENSITY, "jaw": (across[-1] * DENSITY, down[-1] * DENSITY),
             "floor": (0.088 * LENGTH * UNDER_DENSITY, 0.077 * LENGTH * UNDER_DENSITY), "fringe": (way[-1] * DENSITY, high * DENSITY), "barbel": (16, 40), "snout": (0.025 * LENGTH * DENSITY, 0.022 * LENGTH * DENSITY)}
    sizes |= {name: part.size(DENSITY) for name, part in parts.items()}
    sizes |= {f"{name}_under": parts[name].size(UNDER_DENSITY) for name in ("pectoral", "pelvic")}
    layout = {name: np.array(corner) for name, corner in pack({"skin": edges(loft.flat[:SPLIT]), "skin_back": edges(loft.flat[SPLIT:])}, sizes).items()}
    corner = layout["skin"] - pieces[0].min(axis=0)
    shift = layout["skin_back"] - pieces[1].min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        skin(meshes[sum(i >= first for first in joints[1:])], points, flat, attrs, side, inside)

    ring = loft.rings[0]  # front of the snout
    cap = Mesh()
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            for mesh, borrowed in ((body, False), (cap, True)):
                mesh.add([ring[j] * (side, 1, 1) for j in corners], [layout["snout"] + np.array([ring[j][0], 0.052 * LENGTH - ring[j][1]]) * DENSITY for j in corners], outward=(0, 0, -1), island="snout",
                         attrs=[(ring[j][0], ring[j][1] / LENGTH) for j in corners], mirrored=borrowed or side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        chosen = list(range(POINTS)) if index == FIRST_REAR else [0, 2, 4, 6, 8]
        ring = loft.rings[index][chosen]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        far = 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.89, 0.93, 1) + centre - (0, 0, far), ring], DENSITY, anchor=len(chosen) // 2)
        painted, behind = loft.flat[index][chosen], loft.flat[index + 1][chosen]
        sleeve.flat = [mix(painted, behind, DENSITY * far / (behind[0, 0] - painted[0, 0])), painted]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: the scoop, on the texture unrolled along the lip, and the floor of the mouth.
    def scoop(columns, along, borrowed=False):
        mesh = Mesh()
        for side in (1, -1):
            for j, k in zip(columns, columns[1:]):
                for a, b in zip(along, along[1:]):
                    corners = [(a, j), (a, k), (b, k), (b, j)]
                    mesh.add([at(*rows[r][c]) * (side, 1, 1) for r, c in corners], [layout["jaw"] + np.array([across[c], down[r]]) * DENSITY for r, c in corners],
                             inside=at(0, 0.040, 0.075), island="jaw", attrs=[(*rows[r][c], r) for r, c in corners], mirrored=borrowed or side < 0)
                corners = [rows[0][j], rows[0][k], *(np.array([rows[0][c][0], FLOOR[c], 0.0870]) for c in (k, j))]
                if not borrowed:
                    mesh.add([at(*c) * (side, 1, 1) for c in corners], [layout["floor"] + np.array([c[2], c[0]]) * LENGTH * UNDER_DENSITY for c in corners], outward=(0, 1, 0),
                             island="floor", attrs=[(c[0], c[2]) for c in corners], mirrored=side < 0)
        return mesh
    jaw.faces += scoop(range(5), range(4)).faces

    # The fringe, and the two barbels, whose flat side looks forwards and outwards.
    def tassels(kept, borrowed=False):
        mesh = Mesh()
        for a, b in zip(kept, kept[1:]):
            corners = [(a, 0), (b, 0), (b, 1), (a, 1)]
            points = [at(*FRINGE[i][k]) for i, k in corners]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in points], [layout["fringe"] + np.array([way[i], high * k]) * DENSITY for i, k in corners], outward=(side, 0.6, -0.2), island="fringe",
                         attrs=[(way[i] / way[-1], k) for i, k in corners], mirrored=borrowed or side < 0)
        return mesh
    body.faces += tassels(range(len(FRINGE))).faces
    for a, b in ((0, 1), (1, 2)):
        for side in (1, -1):
            half = unit((0.78, 0.05, 0.62)) * BARBEL_WIDE * LENGTH / 2
            points = [at(*BARBEL[a]) - half, at(*BARBEL[a]) + half, at(*BARBEL[b]) + half, at(*BARBEL[b]) - half]
            uvs = [layout["barbel"] + np.array([u * 16, v * 20]) for u, v in ((0, a), (1, a), (1, b), (0, b))]
            for mesh, borrowed in ((body, side < 0), (cap, True)):
                mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(side, 0.2, -0.8), island="barbel", attrs=[(-1, a / 2), (1, a / 2), (1, b / 2), (-1, b / 2)], mirrored=borrowed)

    # Eyes: low domes on the outer wall of the ridges, looking up and outwards.
    ring_a, ring_b = section(0.080), section(0.113)
    centre, normal, _, _ = frame_of([ring_a[2], ring_b[2], ring_b[3], ring_a[3]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    eye_centre = layout["eye"] + reach * EYE_DENSITY

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.030) for a in angles], [eye_point(0.70, a, 0.115) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.07)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=FAR_TOLERANCE)
    model.far["jaw"] = scoop((0, 2, 4), (0, 1, 3), True)
    model.far["body"].faces += cap.faces + tassels((0, 2, 4, 7), True).faces

    upright = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright, DENSITY, layout[name], name, sides=(1,) if name == "caudal" else (1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright, DENSITY, layout[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, DENSITY, layout[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, UNDER_DENSITY, layout[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, DENSITY, layout[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


FAR_TOLERANCE = 0.0085

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. On the skin that is `a`, the
# way behind the snout, and `r`, the way from the middle of the back round the flank, both in units.

SAND, GOLD, PALE = (182, 160, 110), (160, 135, 82), (206, 190, 146)
SADDLE, DARK = (106, 84, 54), (80, 62, 41)
WHITE, BELLY = (236, 230, 204), (226, 214, 186)
GIRTHS = np.array([np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS])
GILLS = (0.1600, 0.1730, 0.1860, 0.1985, 0.2100)

# Dark saddles across the back: middle and half length, both in shares of the length, and how far down the flank they reach (share of the girth).
SADDLES = [(0.156, 0.021, 0.36), (0.232, 0.026, 0.40), (0.318, 0.030, 0.42), (0.408, 0.026, 0.42), (0.486, 0.021, 0.44), (0.558, 0.024, 0.46), (0.630, 0.019, 0.46), (0.690, 0.020, 0.52),
           (0.765, 0.022, 0.55), (0.845, 0.020, 0.60), (0.920, 0.018, 0.70)]
# Dark patches of the head: d, share of the girth, half length and half breadth in units.
PATCHES = [(0.020, 0.00, 0.30, 0.55), (0.058, 0.00, 0.42, 0.42), (0.050, 0.21, 0.34, 0.30), (0.092, 0.335, 0.36, 0.26), (0.130, 0.330, 0.36, 0.30), (0.100, 0.00, 0.34, 0.62), (0.028, 0.34, 0.24, 0.22),
           (0.275, 0.52, 0.42, 0.30), (0.365, 0.54, 0.45, 0.28), (0.195, 0.47, 0.30, 0.26), (0.450, 0.56, 0.34, 0.22)]


def rings_on_skin():
    """Places of the light rings: a, r, half axes, turn, how closed. Drawn by lot, but never touching, and either on the
    middle of the back or clear of it, because the left side mirrors the right one."""
    lot = np.random.default_rng(29)
    result = []
    for _ in range(4000):
        a, share = lot.uniform(1.0, 22.6), lot.uniform(0, 0.60)
        girth = np.interp(a / LENGTH, STATIONS, GIRTHS)
        r = share * girth
        size = np.interp(a, [1, 4, 10, 16, 23], [0.20, 0.29, 0.34, 0.24, 0.15]) * lot.choice([0.62, 0.85, 1.05, 1.35]) * (1.0 if share < 0.42 else 0.80)
        if r < size * 0.8 and lot.uniform() < 0.07:
            r = 0.0
        elif r < size + 0.16:
            continue
        slim = size * lot.uniform(0.48, 0.92)
        near_eye = np.hypot(a / LENGTH - 0.105, r / LENGTH - 0.058) < 0.026
        if near_eye or any(np.hypot(a - b[0], r - b[1]) < size + b[2] + 0.15 for b in result):
            continue
        result.append((a, r, size, slim, 0.0 if r == 0 else lot.uniform(-0.9, 0.9), lot.uniform(0, 1)))
    return result


def dots(a, b, seed, cell, radius, chance):
    """Small round spots, one at the most in every cell of a grid."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    lot = lambda n: paintkit.cell_random(ix, iy, seed + n)
    away = np.hypot(a / cell - ix - 0.30 - 0.40 * lot(1), b / cell - iy - 0.30 - 0.40 * lot(2)) * cell
    return (away < radius * (0.75 + 0.5 * lot(3))) & (np.broadcast_to(lot(4), np.shape(a)) < chance)


def ground(a, b, seed=0):
    """Yellowish brown, clouded and finely grained."""
    colour = mix(np.broadcast_to(np.array(SAND, float), (*np.shape(a), 3)), GOLD, 0.75 * step(0.38, 0.66, noise(a * 0.9 + 3, b * 0.9 + 5, 11 + seed)))
    colour = mix(colour, PALE, 0.35 * step(0.60, 0.78, noise(a * 1.7 + 30, b * 1.7, 12 + seed)))
    return colour * (0.955 + 0.09 * noise(a * 9, b * 9, 13 + seed))[..., None]


def hem(mask, steps):
    return paintkit.grow(mask, steps) & ~mask


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    girth = np.interp(ring, np.arange(len(GIRTHS)), GIRTHS)
    r, a = t * girth, d * LENGTH
    rough = 1.05 * (noise(a * 1.15 + 9, r * 1.15, 21) - 0.5) + 0.50 * (noise(a * 3.6, r * 3.6 + 7, 22) - 0.5)

    colour = ground(a, r)
    # Saddles and patches with lobed edges.
    dark = np.zeros(d.shape, bool)
    for at, half, low in SADDLES:
        reach = low * girth
        narrow = half * LENGTH * (1 - 0.35 * np.clip(r / reach, 0, 1))
        dark |= np.maximum(np.abs(a - at * LENGTH) - narrow, r - reach) < rough * 0.85
    for at, share, long, broad in PATCHES:
        middle = share * np.interp(at, STATIONS, GIRTHS)
        dark |= (np.hypot((a - at * LENGTH) / long, (r - middle) / broad) - 1) * min(long, broad) < rough * 0.45
    fill = mix(np.broadcast_to(np.array(SADDLE, float), colour.shape), DARK, 0.75 * step(0.45, 0.75, noise(a * 1.3, r * 1.3 + 40, 23)))
    fill = mix(fill, GOLD, 0.35 * step(0.58, 0.75, noise(a * 2.2 + 11, r * 2.2, 24)))
    fill = fill * (0.94 + 0.12 * noise(a * 8, r * 8, 25))[..., None]
    fade = step(0.70, 0.56, t)
    colour = mix(colour, fill, 0.90 * dark * fade)
    colour = mix(colour, DARK, 0.30 * (dark & (hem(~dark, 1) > 0)) * fade)
    # Along their edges pale spots stand in rows, close enough to read as a light seam.
    seam = hem(dark, 3) & (noise(a * 5.5 + 5, r * 5.5, 26) > 0.40)
    colour = mix(colour, WHITE, 0.50 * seam * fade)

    # Rings, blotches and curls.
    inside, line = np.zeros(d.shape, bool), np.zeros(d.shape)
    ragged = 0.20 * (noise(a * 3.4, r * 3.4, 27) - 0.5)
    for ca, cr, long, slim, turn, closed in rings_on_skin():
        u, v = a - ca, r - cr
        p, q = u * np.cos(turn) + v * np.sin(turn), v * np.cos(turn) - u * np.sin(turn)
        away = (np.hypot(p / long, q / slim) - 1) * (long * slim) ** 0.5 + ragged
        inside |= away < 0
        rim = step(0.046, 0.026, np.abs(away))
        if closed < 0.30:  # a blotch without a ring, only its edge frayed
            rim = 0.55 * rim * (noise(a * 6, r * 6, 28) > 0.45)
        if closed > 0.70:  # a curl: the ring stays open on one side
            rim = rim * (np.cos(np.arctan2(q, p) - closed * 40) < 0.72)
        line = np.maximum(line, rim)
    colour = mix(colour, np.where(dark[..., None], (146, 120, 78), PALE), 0.62 * inside * fade)
    colour = mix(colour, WHITE, 0.88 * line * step(0.72, 0.60, t))
    # small spots on flanks and head
    spots = dots(a, r, 31, 0.30, 0.058, 0.62) & ~inside & (line < 0.1) & (~dark | (noise(a * 2, r * 2, 33) > 0.62))
    colour = mix(colour, WHITE, 0.62 * spots * np.interp(t, [0, 0.25, 0.42, 0.62, 0.70], [0.45, 0.6, 1.0, 1.0, 0]))

    # The belly, its edge clouded.
    pale = step(0.60, 0.72, t + 0.05 * (noise(a * 1.6, r * 1.6, 34) - 0.5)) * np.interp(d, [0.0, 0.80, 0.88], [1, 1, 0.25])
    colour = mix(colour, np.array(BELLY, float) * (0.96 + 0.07 * noise(a * 1.4, r * 1.4, 35))[..., None], pale)
    # Form: a darker fold where the flank turns under, light on the shoulders of the back.
    colour *= np.interp(t, [0, 0.12, 0.30, 0.44, 0.56, 0.64, 0.72, 1], [0.98, 1.04, 1.05, 1.05, 1.06, 1.02, 1.0, 1.0])[..., None]

    # Head: the hollow between the ridges, the crest over the eye, the furrow along the snout.
    head = step(0.150, 0.115, d)
    colour *= (1 - 0.13 * head * step(0.030, 0.012, x) * step(0.03, 0.06, d) * (y > 0.055))[..., None]
    crest, _ = paintkit.polyline_distance(d, x, [(0.064, 0.040), (0.092, 0.0455), (0.122, 0.047)])
    colour = mix(colour, PALE, 0.45 * step(0.0062, 0.0025, crest) * (y > 0.06))
    # The spiracle, a long slanting hole behind and below the eye, larger than the eye, with a raised pale rim.
    p, q = (d - 0.1200) * LENGTH, (x - 0.0610) * LENGTH
    p, q = p * 0.86 + q * 0.50, q * 0.86 - p * 0.50
    hole = np.hypot(p / 0.290, (q + 0.30 * p * p) / 0.110)
    upper = y > 0.055
    colour = mix(colour, (214, 194, 146), 0.75 * upper * step(1.75, 1.45, hole))
    colour = np.where((upper & (hole < 1.0))[..., None], (38, 28, 24), colour)

    # Five gill slits above the root of the pectoral fin, crowded towards the last.
    for i, at in enumerate(GILLS):
        low, high = (0.020, 0.024, 0.029, 0.033, 0.036)[i], (0.063, 0.066, 0.067, 0.066, 0.063)[i]
        up = (y - low) / (high - low)
        slit = at + 0.0065 * np.sin(np.pi * np.clip(up, 0, 1) * 0.8)
        inner = (up > 0) & (up < 1) & (k > 2)
        colour = mix(colour, (212, 192, 148), 0.40 * inner * (d < slit) * (d > slit - 0.0040))
        colour = mix(colour, (58, 43, 33), 0.70 * inner * step(0.0021, 0.0011, np.abs(d - slit - 0.0010)))
        colour *= (1 - 0.13 * inner * (d >= slit + 0.0020) * (d < slit + 0.0050))[..., None]

    # Lip and mouth: a pale rolled lip along the front, the roof with bands of small teeth, dark towards the throat.
    front = d < 0.0785
    lip = front * step(WIDEST + 0.1, WIDEST + 0.45, k) * (k <= 6.0) * step(0.078, 0.066, d)
    colour = mix(colour, (208, 184, 142), 0.70 * lip)
    furrow = step(0.10, 0.03, np.abs(k - WIDEST + 0.20)) * step(0.072, 0.056, d) * front
    colour = mix(colour, (112, 84, 58), 0.50 * furrow)
    roof = front & (k > 6.0)
    edge = np.interp(d, STATIONS, OUTLINE("w", STATIONS)) - x
    gum = mix(np.broadcast_to(np.array((206, 160, 146), float), colour.shape), (62, 36, 36), step(0.018, 0.062, d))
    teeth = (np.minimum(edge, d) < 0.013) & (noise(a * 9, x * LENGTH * 9, 36) > 0.42)
    colour = np.where(roof[..., None], np.where(teeth[..., None], (236, 228, 206), gum), colour)
    colour = np.where((roof & (d > 0.0615))[..., None], np.where((x < 0.071)[..., None], (46, 28, 29), (150, 124, 84)), colour)
    # soft shadow above the root of the pectoral fin and along the foot of the dorsal fins
    root = np.hypot((d - 0.235) / 0.055, (y - 0.0290) / 0.0080)
    colour *= (1 - 0.18 * step(1.0, 0.5, root) * (k > 3) * (k < 7))[..., None]
    foot = ((d > 0.505) & (d < 0.603)) | ((d > 0.633) & (d < 0.712))
    return colour * (1 - 0.18 * step(0.40, 0.16, r) * foot)[..., None]


def paint_snout(attrs):
    """The blunt front of the snout: nostrils outside, by the barbels, and the edge of the upper lip."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = ground(x + 3, y * LENGTH)
    colour = mix(colour, SADDLE, 0.45 * step(0.36, 0.16, np.hypot(x, (y - 0.050) * LENGTH)))
    colour = mix(colour, (208, 184, 142), 0.60 * step(0.0385, 0.0365, y))
    return mix(colour, (58, 40, 32), 0.80 * step(0.10, 0.06, np.hypot((x - 0.44) * 0.8, (y - 0.0415) * LENGTH)))


def paint_jaw(attrs):
    x, y, d, row = (attrs[..., i] for i in range(4))
    a, b = d * LENGTH, x * LENGTH + 40
    skin = mix(ground(a + 50, b), BELLY, 0.35)
    skin = mix(skin, SADDLE, 0.50 * step(0.56, 0.62, noise(b * 1.3, a * 1.3, 41)) * step(1.9, 1.2, row))
    skin = mix(skin, WHITE, 0.55 * dots(a, b, 42, 0.30, 0.058, 0.6) * step(2.0, 1.4, row))
    colour = mix(skin, BELLY, step(1.3, 2.1, row))
    colour = mix(colour, (214, 184, 152), 0.75 * step(0.50, 0.25, row))
    colour = mix(colour, (96, 64, 54), 0.80 * step(0.13, 0.03, row))
    return colour * (1 - 0.14 * step(0.30, 0.1, np.abs(row - 0.85)))[..., None]


def paint_floor(attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    lip = np.interp(x, [0, 0.026, 0.048, 0.065, 0.077], [0.003, 0.005, 0.013, 0.033, 0.080])
    colour = mix(np.broadcast_to(np.array((204, 158, 144), float), (*x.shape, 3)), (50, 30, 31), step(0.030, 0.078, d))
    teeth = (d - lip < 0.013) & (d - lip > 0.002) & (noise(d * LENGTH * 9, x * LENGTH * 9, 43) > 0.42)
    return np.where(teeth[..., None], (238, 230, 208), colour)


def paint_eye(attrs):
    """A small eye with a dark level slit in a bronze iris, under a heavy lid of the colour of the skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, 0, 1], [(176, 146, 88), (140, 110, 66), (92, 68, 44)])
    slit = np.hypot(a / (0.78 * EYE["long"]), b / (0.42 * EYE["high"])) < 1
    colour = np.where(slit[..., None], (16, 14, 15), colour)
    colour = np.where((rim > 0.92)[..., None], (48, 36, 28), colour)
    lid = mix(np.broadcast_to(np.array(PALE, float), colour.shape), GOLD, 0.8 * step(1.15, 1.45, rim))
    colour = np.where((rim > 1.10)[..., None], lid, colour)
    return np.where((np.maximum(np.abs(a + 0.060), np.abs(b - 0.045)) < 0.017)[..., None], (214, 220, 210), colour)


def paint_fin(name, attrs, part):
    """Brown as the back, with light spots and rings, darker towards the rim and with a pale hem."""
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    a, b, away = p * LENGTH, q * LENGTH, edge * LENGTH
    if name.endswith("_under"):
        colour = np.array(BELLY, float) * (0.95 + 0.09 * noise(a * 1.4, b * 1.4, 51))[..., None]
        return mix(colour, SAND, 0.55 * step(0.75, 0.15, away) * step(0.004, 0.030, p))
    seed = sum(map(ord, name))
    free = {"pectoral": p > 0.004, "pelvic": p > 0.002, "caudal": p > 0.810, "anal": q < 0.013}.get(name, q > top(p) + 0.002)
    colour = ground(a, b, seed)
    shape = noise(a * 1.05 + seed, b * 1.05, seed) + 0.28 * (noise(a * 3.2, b * 3.2, seed + 1) - 0.5)
    dark = shape > (0.53 if name in ("pectoral", "pelvic") else 0.62)
    colour = mix(colour, SADDLE, 0.72 * dark)
    colour = mix(colour, WHITE, 0.42 * (hem(dark, 2) & (noise(a * 5.5, b * 5.5, seed + 2) > 0.42)))
    if name == "caudal":  # the flesh of the tail runs through the fin; its saddles go on over the sheet
        for at, half, _ in SADDLES[-2:]:
            colour = mix(colour, SADDLE, 0.60 * (np.abs(p - at) < half * 0.9))
    # rings, some of them only blots
    cell = 0.95 if name in ("pectoral", "pelvic") else 0.80
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    lot = lambda n: np.broadcast_to(paintkit.cell_random(ix, iy, seed + n), p.shape)
    distance = np.hypot((a / cell - ix - 0.36 - 0.28 * lot(3)) * cell, (b / cell - iy - 0.36 - 0.28 * lot(4)) * cell * (0.8 + 0.5 * lot(5)))
    radius, there = 0.15 + 0.09 * lot(6), (lot(7) < 0.72) & (away > 0.10)
    colour = mix(colour, PALE, 0.55 * (there & (distance < radius)))
    colour = mix(colour, WHITE, 0.80 * there * step(0.052, 0.030, np.abs(distance - radius)))
    colour = mix(colour, WHITE, 0.62 * (dots(a, b, seed + 8, 0.30, 0.058, 0.50) & ~(there & (distance < radius + 0.10))))
    colour *= (1 - 0.12 * step(0.55, 0.20, away) * free)[..., None]
    colour = mix(colour, (222, 206, 164), 0.70 * step(0.11, 0.05, away) * free)
    if name not in ("pectoral", "pelvic"):  # upright sheets get little light in the game
        colour = colour * 1.22
    if name in ("pectoral", "pelvic"):  # the fleshy root is lighter and stands higher
        colour = mix(colour, SAND, 0.35 * step(0.030, 0.0, p))
    return colour


def paint_fringe(share, down, wide, high):
    """Flat tassels, forked like little antlers, pale at their tips; a narrow hem joins them."""
    u, v = share * wide * DENSITY, down * high * DENSITY
    alpha, colour = np.zeros(u.shape, bool), paintkit.ramp(down, [0, 0.25, 0.7, 1], [(158, 130, 82), (190, 164, 112), (222, 206, 160), (238, 228, 194)])
    for index, (at, long, broad, twigs) in enumerate(TASSELS):
        middle, size = at * wide * DENSITY, long * high * DENSITY
        lean = (1.5 if index % 2 else -1.5) * (v / size) ** 2
        off, h = u - middle - lean, v / size
        alpha |= (np.abs(off) < broad / 2 * (1.25 - 0.85 * h)) & (h < 1)
        for start, way in ((0.40, 1), (0.58, -1))[:twigs]:
            out = (h - start) * size * 0.75
            alpha |= (np.abs(off * way - out) < 1.2) & (out > 0) & (out < broad / 2 + 3)
    return colour, alpha


def paint_barbel(a, b):
    """A tapering barbel with a side branch near its root."""
    alpha = np.abs(a - 0.10 * np.sin(b * 3)) < np.interp(b, [0, 0.4, 1], [0.52, 0.34, 0.17])
    out = (b - 0.34) * 3.2
    alpha |= (np.abs(-a - out) < 0.24) & (b > 0.34) & (out < 0.90)
    return paintkit.ramp(b, [0, 0.4, 1], [(170, 142, 92), (206, 182, 130), (238, 226, 190)]), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha[mask] = True
    show("skin", paint_skin)
    show("snout", paint_snout)
    show("jaw", paint_jaw)
    show("floor", paint_floor)
    show("eye", paint_eye)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    way, high = fringe_way()[-1], fringe_high()
    for island, painter in (("fringe", lambda s, v: paint_fringe(s, v, way, high)), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        sheet, solid = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = sheet[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
GAPE, REAR_UP = 36, 9  # degrees the jaw drops in a strike, and the front lifts to make room for it above the ground


def undulate(clip, amplitude, wave):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round; the body turns about a point between its ends
    share = 0.25 / JOINTS[0]
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * (1 - share) + swing(JOINTS[0], phase) * share), 0.35, 0))


def animations():
    clips, both = {}, (("right", 1), ("left", -1))

    # In wait on the ground, the tail laid in a bend: slow breaths, and once in a while the end of the tail stirs.
    idle = animkit.Clip(6.0, 60)
    stir = lambda phase, start, end: np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2
    idle.hold("body", "rotation", (0, -3, 0))
    idle.hold("rear", "rotation", (0, 9, 0))
    idle.rotate("tail", lambda phase: (0, 12 + 2 * stir(phase, 0.52, 0.86), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 13 + 9 * stir(phase, 0.56, 0.92), 0))
    idle.rotate("jaw", lambda phase: (1.0 - 1.0 * np.cos(4 * np.pi * phase), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.006 - 0.006 * np.cos(4 * np.pi * phase), 1, 1))
    clips["idle"] = idle

    # A slow, sinuous swimmer just above the ground: one beat in 1.3 s, the whole hind body swings.
    swim = animkit.Clip(1.3, 26)
    undulate(swim, ([0, 0.2, 0.44, 0.625, 0.8, 1.0], [0.020, 0.012, 0.034, 0.062, 0.088, 0.116]), 1.0)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (9 + 3 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 8))
    clips["swim"] = swim

    # Fleeing: three beats a second, the broad fins laid back.
    dart = animkit.Clip(0.34, 14)
    undulate(dart, ([0, 0.2, 0.44, 0.625, 0.8, 1.0], [0.030, 0.018, 0.044, 0.080, 0.110, 0.140]), 1.05)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 18, sign * 6))
    clips["dart"] = dart

    # Out of the water the flat shark stays on its belly: head and tail are thrown up and round to one side, then to the
    # other, and slap down; then it lies and gasps.
    flop = animkit.Clip(1.8, 36)

    def beat(phase):
        return np.sin(np.pi * ((phase * 3) % 1.0)) ** 1.5 * (phase < 2 / 3)
    swing = lambda phase: beat(phase) * (1 if phase < 1 / 3 else -1)
    flop.rotate("body", lambda phase: (-7 * beat(phase), -9 * swing(phase), 7 * swing(phase)))
    flop.rotate("rear", lambda phase: (13 * beat(phase), 22 * swing(phase), 0))
    flop.rotate("tail", lambda phase: (9 * beat(phase), 26 * swing(phase), 0))
    flop.rotate("caudal_fin", lambda phase: (6 * beat(phase), 24 * swing(phase), 0))
    flop.track("root", "position", lambda phase: (0, 0.75 * beat(phase), 0))
    flop.rotate("jaw", lambda phase: (1 + 9 * beat(phase) + 4 * max(0.0, animkit.sine(phase, 3)) * (phase >= 2 / 3), 0, 0))
    for side, sign in both:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 6 * beat(phase), s * 16 * beat(phase)))
        flop.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 10 * beat(phase)))
    clips["flop"] = flop

    # The strike: the jaw drops and the whole front rears up over it. The game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    gape.hold("body", "rotation", (-REAR_UP, 0, 0))
    gape.hold("rear", "rotation", (REAR_UP, 0, 0))
    gape.hold("root", "position", (0, 0.68, 0))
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
    points = np.array([p for bone in shark.bones.values() for face in bone.mesh.faces for p in face.points])
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar, from {points.min(axis=0).round(3)} to {points.max(axis=0).round(3)}")
    if not args.layout:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2.5, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
