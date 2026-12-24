"""Sand tiger shark (Carcharias taurus): model, texture and animations.

    python tools/species/sand_tiger_shark.py            writes the three asset files
    python tools/species/sand_tiger_shark.py --layout   writes a texture that shows the layout instead

An adult of 240 cm total length at real size: 16 units to the block, so 38.4 units from the snout to the tip of the
upper tail lobe. Outline, fins, mouth, gill slits and the borders of the colours are measured on a photograph of a living
animal that swims past exactly level. Its places are kept here as they were read, in pixels of that photograph, `X`
from the tip of the tail (42) to the snout (957) and `Y` downwards; `place` and `height` turn them into shares of the
length. The tail swings away from the camera there and looks too short, which `place` sets right. Breadths come
from photographs from the front and from below.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "sand_tiger_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 18.8  # texels per unit
EYE_DENSITY = 40
TOOTH_DENSITY = 40
LENGTH = 38.4
AXIS = 0.1061  # height of the axis of the body above the ground
AXIS_SEEN = 355.0  # and where it lies in the photograph
PIXEL = 1.08 / 977  # share of the length; grown animals are a little deeper than the one in the photograph
# From places in the photograph to places along the shark. The tail fin is set to a quarter of the length, an estimate from
# photographs from above and below, where it is not foreshortened.
SEEN_AT = [42, 140, 222, 308, 460, 535, 710, 850, 957]
TRUE_AT = [1.000, 0.862, 0.752, 0.668, 0.512, 0.436, 0.254, 0.110, 0.000]


def place(x):
    return np.interp(x, SEEN_AT, TRUE_AT)


def seen_x(d):
    return np.interp(d, TRUE_AT[::-1], SEEN_AT[::-1])


def height(y):
    return AXIS + (AXIS_SEEN - y) * PIXEL


def seen_y(share):
    return AXIS_SEEN - (share - AXIS) / PIXEL


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: X, back, belly, half width. The snout is a flattened cone, the back
# rises in one long line to its hump before the first dorsal fin, and the stalk of the tail is stout, without keels.
STATIONS_SEEN = [
    (957, 348.0, 354.5, 0.0060),
    (950, 343.0, 361.5, 0.0175),
    (935, 339.0, 368.0, 0.0260),
    (918, 336.0, 372.0, 0.0320),
    (908, 335.0, 383.0, 0.0350),
    (880, 331.0, 390.5, 0.0415),
    (849, 324.0, 396.0, 0.0470),
    (805, 310.5, 401.5, 0.0540),
    (760, 295.0, 406.0, 0.0590),
    (705, 280.0, 408.5, 0.0630),
    (650, 270.5, 406.5, 0.0660),
    (585, 263.5, 404.0, 0.0660),
    (525, 265.5, 402.0, 0.0620),
    (460, 284.0, 400.0, 0.0530),
    (395, 301.0, 394.5, 0.0410),
    (325, 316.0, 391.0, 0.0290),
    (255, 330.0, 379.5, 0.0195),
    (212, 328.0, 371.5, 0.0140),
    (165, 307.0, 341.0, 0.0075),
    (100, 277.0, 292.0, 0.0006),
]
OUTLINE = Profile(("top", "bot", "w"), [(place(x), height(back), height(belly), w) for x, back, belly, w in STATIONS_SEEN])
STATIONS = np.array(OUTLINE.at)
LIP, HINGE, NECK, FRONT, REAR, TAIL = 4, 6, 8, 13, 16, 17
JOINTS = tuple(STATIONS[i] for i in (NECK, FRONT, REAR, TAIL))  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The head is flattened, the trunk has a narrow, humped back.
SNOUT_SHAPE = [(0.47, 0.040), (0.81, 0.170), (0.97, 0.37), (1.00, 0.62), (0.87, 0.81), (0.61, 0.935), (0.31, 0.985)]
HEAD_SHAPE = [(0.40, 0.030), (0.75, 0.150), (0.95, 0.36), (1.00, 0.60), (0.92, 0.79), (0.69, 0.915), (0.36, 0.982)]
BODY_SHAPE = [(0.34, 0.030), (0.67, 0.140), (0.91, 0.33), (1.00, 0.56), (0.94, 0.75), (0.72, 0.895), (0.39, 0.975)]
REAR_SHAPE = [(0.38, 0.040), (0.71, 0.160), (0.93, 0.34), (1.00, 0.52), (0.92, 0.70), (0.70, 0.865), (0.37, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
SHAPES = [(930, SNOUT_SHAPE), (880, HEAD_SHAPE), (790, HEAD_SHAPE), (690, BODY_SHAPE), (460, BODY_SHAPE), (325, REAR_SHAPE), (212, REAR_SHAPE), (165, FIN_SHAPE)]
POINTS = 9
WIDEST = 4
CORNER = 5
# The edges of the long mouth from the middle of its front to the corner, which lies well behind the eye: half width, Y
# and X. The lower jaw always hangs a little, so that the teeth can be seen.
UPPER_LIP = [(0.0, 370.5, 909), (0.0125, 370.5, 907), (0.0240, 370.0, 900), (0.0325, 369.5, 888), (0.0400, 372.0, 870), (0.0445, 381.0, 849)]
LOWER_LIP = [(0.0, 381.5, 903), (0.0120, 381.5, 901), (0.0228, 381.0, 894), (0.0310, 380.0, 883), (0.0390, 380.0, 867), (0.0445, 381.0, 849)]
# How far points of the rings beside the mouth lie behind their station.
BENT = {LIP - 1: (0, 0, 0, 0, 0.004, 0.0105, 0.0050, 0.0010, 0), LIP: (0, 0, 0.001, 0.004, 0.012, 0, 0, 0, 0), LIP + 1: (0, 0, 0, 0.001, 0.005, 0, 0.004, 0.0010, 0)}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [place(x) for x, _ in SHAPES]
    shapes = np.array([shape for _, shape in SHAPES])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def lip(points):
    return [np.array([w * LENGTH, height(y) * LENGTH, z(place(x))]) for w, y, x in points]


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    ring = np.array([(fx * OUTLINE("w", d + b), top(d + b) - fy * (top(d + b) - bot(d + b)), d + b) for (fx, fy), b in zip(points, bent)])
    ring = ring * LENGTH - (0, 0, LENGTH / 2)
    upper = lip(UPPER_LIP)
    if i == LIP:
        ring[CORNER:] = upper[3::-1]
    elif i == LIP + 1:
        ring[CORNER] = upper[4]
    elif i == HINGE:
        ring[CORNER] = upper[5]
    return ring


# On the snout the skin runs outwards as much as backwards. The texture advances with the way along the flank instead of
# with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=float(place(894)), y=float(height(346.0)), long=0.0052, high=0.0049)  # half axes
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 3), "skin_back": (3, 212), "caudal": (3, 358), "dorsal_1": (394, 172), "dorsal_2": (394, 232), "anal": (394, 288), "eye": (470, 172),
          "pectoral": (394, 3), "pectoral_under": (394, 87), "pelvic": (196, 358), "pelvic_under": (196, 424), "mouth": (262, 358), "teeth": (336, 358)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point, float) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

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
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def fins():
    at = lambda x, y, h=0.0: (float(place(x)), float(height(y)), h)
    edge = lambda *points: edge_points([at(*point)[:2] for point in points])
    # Two dorsal fins and an anal fin of nearly the same size, triangular on broad bases, with rounded tips. The first
    # stands far back, nearer to the pelvic than to the pectoral fins.
    dorsal_1 = {"F": at(538, 270), "M": at(498, 279, 0.0085), "R": at(462, 290, 0.0030), "T": at(474, 249, 0.0032),
                **edge((512, 254), (491, 238), (472, 227), (459, 224), (452.5, 229), (453, 250), (450, 272), (443, 291), (458, 294))}
    dorsal_2 = {"F": at(333, 319), "M": at(306, 326, 0.0060), "R": at(279, 334, 0.0022), "T": at(290, 293, 0.0026),
                **edge((314, 298), (300, 283), (287, 272.5), (279.5, 271), (274, 277), (276, 297), (273, 314), (265, 331.5), (276, 336))}
    anal = {"F": at(311, 387), "M": at(280, 379, 0.0055), "R": at(245, 372, 0.0020), "T": at(259, 413, 0.0024),
            **edge((298, 404), (281, 417), (263, 428), (250, 432.5), (243, 429), (241.5, 413), (237, 396), (227, 378), (241, 369))}
    # A long upper lobe, bent only a little upwards, with a notch below its tip; the lower lobe is short.
    caudal = {"A0": at(236, 353), "A1": at(180, 337), "A2": at(110, 303),
              **edge((228, 337), (200, 319.5), (150, 296), (105, 272), (70, 248), (51, 237), (42, 238), (45, 252), (53, 268), (63, 275), (68, 270), (69, 288), (85, 316),
                     (110, 344), (138, 369), (142, 386), (138.5, 412), (145, 419), (160, 416), (182, 402), (205, 378), (228, 369))}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture. The
    # pectoral fins are rather short and very broad, with blunt tips; the pelvic fins are large.
    pectoral = {"B0": (-0.022, 0.006, 0.0036), "B1": (-0.022, -0.030, 0.0080), "B2": (-0.022, -0.066, 0.0028), "M": (0.048, -0.044, 0.0042), "T": (0.092, -0.056, 0.0022),
                **edge_points([(0.038, -0.0060), (0.076, -0.0190), (0.106, -0.0380), (0.125, -0.0590), (0.1300, -0.0730), (0.1220, -0.0800), (0.096, -0.0800), (0.068, -0.0850),
                               (0.044, -0.0960), (0.028, -0.1060), (0.014, -0.1020), (0.002, -0.0780)])}
    pelvic = {"B0": (-0.016, 0.004, 0.0014), "B1": (-0.016, -0.028, 0.0034), "B2": (-0.016, -0.060, 0.0012), "M": (0.022, -0.040, 0.0018),
              **edge_points([(0.024, -0.0100), (0.048, -0.0290), (0.0580, -0.0480), (0.0510, -0.0580), (0.026, -0.0640), (0.010, -0.0830), (0.001, -0.0790)])}
    upright = (["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8 E9"], ["F E1 E7 R", "E1 E3 E6 E7", "E3 E4 E5 E6", "R E7 E8"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9")
    return {
        "dorsal_1": Wedge(dorsal_1, *upright), "dorsal_2": Wedge(dorsal_2, *upright), "anal": Wedge(anal, *upright),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E12", "E4 E5 E11 E12", "E5 E6 E10 E11", "E6 E7 E8", "E6 E8 E9 E10", "A2 E12 E13", "A1 A2 E13 E14", "A1 E14 E15",
                                 "A0 A1 E15 E21", "A0 E21 E22", "E15 E16 E20 E21", "E16 E17 E18 E19", "E16 E19 E20"],
                        ["E1 E3 E12 E14", "E3 E5 E11 E12", "E5 E7 E9 E11", "E1 E14 E15 E21", "E15 E17 E19 E21"], " ".join(f"E{i}" for i in range(1, 23))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "T E6 E7", "M T E7 E8", "M E8 E9", "B1 M E9 B2", "B2 E9 E10 E11", "B2 E11 E12"],
                          ["B0 E2 E8 B2", "E2 E3 E7 E8", "E3 E5 E6 E7", "B2 E8 E10 E12"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12"),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7"),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(x, y, w, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([w * LENGTH, height(y) * LENGTH, z(place(x))]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(712, 393.0, 0.0510, 27.0, 5.0)
PELVIC = paired(456, 389.0, 0.0340, 42.0, -4.0)


def eye_frame():
    """Centre of the right eye on the skin of the head, the normal there, and the directions along and up in it."""
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    rings = [section(i) for i in range(HINGE + 1)]
    for i in range(HINGE):
        for k in range(1, CORNER):
            a, b, c, e = rings[i][k], rings[i + 1][k], rings[i + 1][k + 1], rings[i][k + 1]
            for corners in ((a, b, c), (a, c, e)):
                normal = unit(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
                weights = np.linalg.solve(np.array([[*p[1:], 1.0] for p in corners]).T, [spot[1], spot[2], 1.0])
                if weights.min() >= 0 and abs(normal[0]) > 0.2:
                    spot[0] = weights @ [p[0] for p in corners]
                    normal = normal * np.sign(normal[0])
                    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
                    up = np.cross(along, normal)
                    return spot, normal, along, up if up[1] > 0 else -up
    raise ValueError("the eye lies beside the head")


def mouth_way(points):
    return np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(points, points[1:])])])


# The strips of teeth, two rows in each jaw. Foot and point of a strip as (share of the breadth of the lip, rise, way
# inwards), in units. The front row leans out of the mouth, the one behind it stands more upright.
TOOTH_ROWS = [
    ("head", (0.955, 0.16, 0.10), (0.985, -0.42, -0.02)),
    ("head", (0.860, 0.14, 0.30), (0.880, -0.38, 0.24)),
    ("jaw", (0.960, -0.05, 0.08), (0.995, 0.45, -0.05)),
    ("jaw", (0.860, -0.02, 0.30), (0.870, 0.43, 0.22)),
]
ROW = 24         # texels from one strip of teeth to the next
TOOTH_HIGH = 20  # height of a strip in texels


def add_mouth(model, rings):
    """Palate, throat and upper teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    head, jaw = model.mesh("head"), model.mesh("jaw")
    upper, lower = lip(UPPER_LIP), lip(LOWER_LIP)
    way = mouth_way(upper)
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    back = z(STATIONS[HINGE]) + 0.35
    roof_y = upper[-1][1] + 0.85
    floor_y = height(383.0) * LENGTH
    tongue = height(372.5) * LENGTH  # so high that one cannot look through the mouth from the side
    # rows of points from the lip into the mouth
    roof = [p * (0.80, 1, 1) + (0, rise, deep) for p, rise, deep in zip(upper, (0.22, 0.22, 0.24, 0.30, 0.38, 0.42), (0.42, 0.40, 0.34, 0.26, 0.16, 0.06))]
    floor = [p * (0.82, 1, 1) + (0, rise, deep) for p, rise, deep in zip(lower, (0.36, 0.36, 0.32, 0.20, 0.04, -0.05), (0.36, 0.34, 0.30, 0.24, 0.16, 0.06))]
    wide = 0.80 * upper[-1][0]
    shares = (0, 0.30, 0.58, 0.80, 0.93, 1.0)
    roof_back = [np.array([wide * share, roof_y, back]) for share in shares]
    floor_back = [np.array([wide * share, tongue + (floor_y - tongue) * share ** 2, back]) for share in shares]
    deep = 32

    def uv(j, row, below):
        return px + 0.5 + way[j] * DENSITY, py + (36 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for mesh, line, near, far, below in ((head, upper, roof, roof_back, False), (jaw, lower, floor, floor_back, True)):
            for a in range(5):
                for one, two, r1, r2 in ((line, near, 0, 7), (near, far, 7, deep)):
                    uvs = [uv(a, r1, below), uv(a + 1, r1, below), uv(a + 1, r2, below), uv(a, r2, below)]
                    mesh.add([p * flip for p in (one[a], one[a + 1], two[a + 1], two[a])], uvs, outward=(0, 1 if below else -1, 0), island="mouth",
                             attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0)
        throat = [(0, roof_y + 0.1, back), (wide * 1.24, roof_y + 0.1, back), (wide * 1.02, floor_y - 0.15, back), (0, floor_y - 0.20, back)]
        head.add([np.asarray(p, float) * flip for p in throat], [uv(j, r, False) for j, r in ((0, deep - 2), (2, deep - 2), (2, deep), (0, deep))], outward=(0, 0, -1), island="mouth", mirrored=True)
        for row, (bone, foot, point) in enumerate(TOOTH_ROWS):
            line = upper if bone == "head" else lower
            for a in range(5):
                points = []
                for j, (share, rise, inwards) in ((a, foot), (a + 1, foot), (a + 1, point), (a, point)):
                    small = (1, 1, 1, 0.95, 0.75, 0.25)[j]
                    points.append((line[j] * (share, 1, 1) + (0, rise * small, inwards * small)) * flip)
                places = [(tx + 0.5 + way[j] * TOOTH_DENSITY, ty + row * ROW + r) for j, r in ((a, 0), (a + 1, 0), (a + 1, TOOTH_HIGH), (a, TOOTH_HIGH))]
                model.mesh(bone).add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty - row * ROW, row) for u, v in places], mirrored=side < 0)
    return lower


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(BODY_PIVOT))
    head = model.bone("head", "body", middle_of(JOINTS[0]))
    meshes = [head, body]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS[1:]):
        meshes.append(model.bone(name, parent, middle_of(d)))
    rings = [section(i) for i in range(len(STATIONS))]
    jaw = model.bone("jaw", "head", (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin is two pieces on the texture, so the ring between them is there twice.
    split = FRONT + 1
    source = [*range(split), *range(FRONT, len(rings))]
    loft = Loft([rings[i] for i in source], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = (WAY[i] + rings[i][:, 2] - z(STATIONS[i])) * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:split]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[split:]).min(axis=0) - corner
    loft.flat = [flat + shift if n >= split else flat for n, flat in enumerate(loft.flat)]
    joints = (0, NECK, split, REAR + 1, TAIL + 1)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    lower = add_mouth(model, rings)
    chin = {(LIP, k): lower[8 - k] for k in range(CORNER, POINTS)} | {(LIP + 1, CORNER): lower[4]}
    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = meshes[sum(i >= first for first in joints[1:])]
        if LIP <= i < HINGE and k >= CORNER:  # the lower jaw, whose edge hangs away from the upper one
            mesh = jaw
            points = [chin.get(at, loft.rings[at[0]][at[1]]) * np.array([side, 1, 1]) for at in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))]
        skin(mesh, points, flat, attrs, side, inside)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            head.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It is
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front.
    for index, mesh, breadth, high in zip(joints[1:], meshes[1:], (0.88, 0.92, 0.88, 0.86), (0.80, 0.95, 0.90, 0.90)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * (ring[0, 1] - centre[1])
        front = (ring - centre) * (breadth, 1, 1)
        front[:, 1] *= np.where(front[:, 1] > 0, high, 0.90)
        sleeve = Loft([front + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, rise):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + rise * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.02) for a in angles], [eye_point(0.68, a, 0.08) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0080)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1,) if name == "caudal" else (1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it, turned into the
# pixels of the photograph where something was measured on it.

BACK, UPPER, FLANK, LOWER, BELLY = (118, 105, 88), (143, 127, 106), (178, 159, 134), (204, 184, 158), (240, 235, 225)
DUSK, RUST = (66, 57, 52), (118, 74, 44)
# Where the brown gives way to the white of the belly.
BORDER = [(957, 357), (948, 359), (930, 363), (912, 367.5), (890, 368.5), (866, 373), (849, 379), (825, 386), (795, 393), (770, 398), (735, 399), (700, 398), (660, 394), (600, 390), (540, 390),
          (460, 389), (400, 386), (330, 383), (280, 378), (240, 374), (212, 371), (150, 345), (90, 300)]
# Gill slits, which stand close together before the pectoral fin: upper end, middle, lower end.
GILLS = [((757, 341), (757, 372), (761, 402)), ((743, 340), (742, 370), (747, 404)), ((729, 339), (729, 370), (733, 403)), ((717, 340), (718, 368), (720, 400)), ((706, 343), (709, 366), (712, 389))]


def hide(colour, a, b, seed, strength=1.0):
    """Clouds of two sizes and the finest grain. `a`, `b` in units."""
    cloud = 0.55 * noise(a * 0.32, b * 0.55, seed) + 0.45 * noise(a * 1.0, b * 1.30, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.16 * (cloud - 0.5) + 0.035 * (grain - 0.5)))[..., None]


def blotches(a, b, seed, chance, size=1.0, cell=1.25):
    """Scattered spots with ragged edges, 0..1: one in some cells of a grid, off its middle. `chance` is how many cells
    have one, `a` and `b` are in units."""
    ragged = 0.42 * (noise(a * 5, b * 5, seed + 9) - 0.5)
    best = np.zeros(a.shape)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = np.floor(a / cell) + di, np.floor(b / cell) + dj
            r = lambda n: paintkit.cell_random(i, j, seed + n)
            radius = size * (0.13 + 0.19 * r(3) ** 2.0)
            away = np.hypot((a / cell - i - 0.15 - 0.7 * r(1)) * cell, (b / cell - j - 0.15 - 0.7 * r(2)) * cell * (0.85 + 0.4 * r(5)))
            best = np.maximum(best, (r(4) < chance) * (0.65 + 0.35 * r(6)) * step(1.12, 0.72, (away + ragged * 0.35) / radius))
    return best


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly
    X, Y = seen_x(d), seen_y(y)

    brown = ramp(low, [0.0, 0.12, 0.32, 0.55, 0.85], [BACK, (123, 110, 92), UPPER, FLANK, LOWER])
    # a warmer, paler field on the flank, as in living animals in good light
    warm = step(0.30, 0.55, low) * step(0.95, 0.70, low) * noise(along * 0.35, round_ * 0.5, 17)
    brown = mix(brown, brown * (1.06, 0.99, 0.92), warm)
    brown = hide(brown, along, round_, 11)
    white = hide(ramp(low, [0.5, 0.8, 1.0], [(222, 213, 200), BELLY, (240, 235, 226)]), along, round_, 21, 0.5)
    # The border: soft, a little ragged, sharper on the head.
    line = np.interp(X, [p[0] for p in BORDER][::-1], [p[1] for p in BORDER][::-1])
    waver = 6.0 * (noise(along * 0.8, round_ * 0.8, 5) - 0.5) + 5.0 * (noise(along * 2.6, round_ * 2.6, 6) - 0.5)
    soft = np.interp(X, [300, 700, 800, 957], [7.0, 6.0, 3.5, 3.0])
    pale = step(-1, 1, (Y - line + waver * np.interp(X, [780, 900], [1.0, 0.4])) / soft)
    colour = mix(brown, white, pale * pale * (3 - 2 * pale))

    # Rusty blotches, mostly on the hind half and the tail, none on the head and the belly.
    chance = np.interp(X, [150, 250, 420, 560, 640, 700], [0.62, 0.62, 0.52, 0.40, 0.20, 0.0]) * step(0.02, 0.10, low) * (pale < 0.5)
    spots = blotches(along, round_, 131, chance)
    small = blotches(along + 3.3, round_ + 1.7, 171, 0.7 * chance, size=0.55, cell=0.95)
    colour = mix(colour, mix(np.broadcast_to(np.array(RUST, float), colour.shape), colour * 0.62, 0.45), 0.72 * np.maximum(spots, 0.8 * small))

    # Head: a dusky shade over the snout and before the eye, pores on the snout.
    colour = mix(colour, (120, 105, 93), 0.40 * step(890, 945, X) * step(0.62, 0.35, low))
    cells = np.floor(along * 3.6), np.floor(round_ * 3.6)
    pores = (paintkit.cell_random(*cells, 31) > 0.55) * (X > 868) * (X < 950)
    shift = [0.25 + 0.5 * paintkit.cell_random(*cells, n) for n in (32, 33)]
    dot = np.hypot(along * 3.6 - cells[0] - shift[0], round_ * 3.6 - cells[1] - shift[1]) < 0.18
    colour *= (1 - 0.13 * pores * dot)[..., None]
    colour = mix(colour, (104, 92, 80), 0.85 * step(951, 956, X))
    # Socket of the eye, and the small spiracle behind it.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (92, 80, 70), 0.60 * step(2.3, 1.3, lid))
    colour = mix(colour, (72, 62, 56), 0.7 * step(1.6, 0.8, np.hypot(X - 877, Y - 347)))
    # Nostril: a dark slanting slit with a pale flap, right before the mouth.
    nostril, _ = paintkit.polyline_distance(X, Y, [(928, 359.5), (925, 361.5), (922.5, 364.5)])
    colour = mix(colour, (214, 203, 190), 0.55 * step(4.6, 2.6, nostril))
    colour = mix(colour, (60, 48, 45), 0.85 * step(1.7, 0.8, nostril))

    # Lips: dark flesh along the edge of the upper jaw, pinkish gum along the lower one, and a deep furrow at the corner.
    edge = np.array([(px, w) for w, _, px in UPPER_LIP])
    seam, _ = paintkit.polyline_distance(X, x * 1000, [(px, w * 1000) for px, w in edge])
    before = (k <= CORNER) | (X > np.interp(x, edge[:, 1], edge[:, 0]))
    in_mouth = (X > 846) & (X < 914) & (k > 4.55)
    colour = mix(colour, (120, 98, 90), 0.70 * step(2.6, 1.0, np.where(k < CORNER, np.abs(k - CORNER) * 8 * (X < 890) + seam * (X >= 890), seam)) * in_mouth * before)
    colour = mix(colour, (190, 140, 132), 0.75 * step(3.6, 1.4, np.where(X < 888, np.maximum(k - CORNER, 0) * 9, seam)) * in_mouth * ~before)
    crease, _ = paintkit.polyline_distance(X, Y, [(858, 377.5), (849, 382), (844, 386)])
    colour = mix(colour, (92, 74, 66), 0.70 * step(2.2, 0.9, crease))
    labial, _ = paintkit.polyline_distance(X, Y, [(868, 367), (853, 372), (843, 379)])
    colour = mix(colour, (120, 104, 90), 0.40 * step(1.8, 0.8, labial))

    # Five gill slits: a dark line, behind it the pale edge of the next flap.
    for slit in GILLS:
        distance, where = paintkit.polyline_distance(X, Y, slit)
        at = np.interp(Y, [p[1] for p in slit], [p[0] for p in slit])
        inside = (Y > slit[0][1]) & (Y < slit[-1][1])
        ends = np.clip(np.sin(np.pi * np.clip(where, 0, 1)) * 3, 0.45, 1)
        colour = mix(colour, (188, 172, 152), 0.50 * inside * (X > at + 1.0) * (X < at + 6.0 * ends))
        colour *= (1 - 0.15 * inside * (X < at - 1.0) * (X > at - 5.0))[..., None]
        colour = mix(colour, (62, 50, 45), 0.88 * step(1.9, 1.0, distance / ends))

    # Faint scars: bites of mating are common on both sexes.
    for scar in (((690, 316), (672, 312), (655, 313)), ((640, 340), (628, 337)), ((636, 346), (622, 344)), ((420, 330), (406, 335))):
        colour = mix(colour, (186, 171, 152), 0.35 * step(1.4, 0.6, paintkit.polyline_distance(X, Y, scar)[0]))

    # Soft shadow at the foot of the fins.
    foot = lambda X0, Y0, a, b: step(1.4, 0.6, np.hypot((X - X0) / a, (Y - Y0) / b))
    colour *= (1 - 0.18 * foot(678, 393, 40, 9))[..., None]
    colour *= (1 - 0.14 * foot(425, 389, 36, 8))[..., None]
    on_back = np.maximum(np.interp(X, [440, 465, 520, 545], [0, 1, 1, 0]), np.interp(X, [262, 280, 320, 340], [0, 1, 1, 0]))
    colour *= (1 - 0.13 * step(0.9, 0.1, round_) * on_back)[..., None]
    # The shallow pit on the stalk before the tail fin, which only the back has.
    colour *= (1 - 0.22 * step(5, 1, np.abs(X - 226)) * step(0.30, 0.12, low))[..., None]
    # In the tail fin the flesh takes the colours of the fin; its upper facets catch more light than the flat fin.
    tail = tail_colour(d, y) * np.interp(low, [0.15, 0.30, 0.50], [0.66, 0.84, 1.0])[..., None]
    return mix(colour, tail, step(228, 200, X))


def paint_eye(attrs):
    """A small pale eye: a yellowish iris with a tiny dark pupil."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(226, 219, 190), (212, 204, 170), (170, 161, 132)])
    colour = np.where((np.hypot(a / 0.34, b / 0.40) < 1)[..., None], (20, 19, 21), colour)
    colour = mix(colour, (248, 247, 240), 0.85 * (np.maximum(np.abs(a + 0.36), np.abs(b - 0.38)) < 0.13))
    colour = np.where((rim > 0.84)[..., None], (74, 63, 56), colour)
    return np.where((rim > 1.04)[..., None], (150, 134, 116), colour)


def tail_colour(d, y):
    """Brown with rusty spots, paler on the lower lobe, a dark seam behind and dark tips."""
    a, b = d * LENGTH, y * LENGTH
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[6:19])
    front, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[0:7])
    X, Y = seen_x(d), seen_y(y)
    below = (Y - np.interp(X, [42, 140, 228], [245, 312, 353])) / 30  # how far below the line of the backbone
    colour = ramp(below, [-1.0, -0.2, 0.6, 1.8], [(134, 120, 102), (162, 145, 122), (190, 172, 149), (172, 154, 133)])
    colour = hide(colour, a, b, 71)
    spots = np.maximum(blotches(a, b, 231, 0.55), 0.8 * blotches(a + 2.1, b + 0.7, 251, 0.35, size=0.6, cell=0.95)) * step(0.004, 0.012, rear)
    colour = mix(colour, mix(np.broadcast_to(np.array(RUST, float), colour.shape), colour * 0.62, 0.45), 0.66 * spots)
    waver = 0.006 * (noise(a * 0.9, b * 0.9, 73) - 0.5)
    colour = mix(colour, (92, 80, 70), 0.45 * step(0.010, 0.002, front + waver))
    colour = mix(colour, DUSK, 0.70 * step(0.0085, 0.0020, rear + waver))
    tips = np.minimum(np.hypot(X - 46, Y - 244), np.hypot(X - 143, Y - 416) + 6)
    return mix(colour, DUSK, 0.72 * step(38, 12, tips + 900 * waver))


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    line_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    ragged = 0.008 * (noise(a * 1.0, b * 1.0, 89) - 0.5)
    if name in ("dorsal_1", "dorsal_2", "anal"):
        out = np.clip((q - points["F"][1]) / (points["E4"][1] - points["F"][1]), 0, 1)
        edge = line_from("E3", "E4", "E5", "E6", "E7", "E8")
        front = line_from("F", "E1", "E2", "E3", "E4")
        tip = np.hypot(p - points["E4"][0], q - points["E4"][1])
        if name == "anal":
            colour = ramp(out, [0.0, 0.35, 0.75, 1.0], [(200, 182, 159), (226, 214, 198), (212, 199, 182), (160, 143, 126)])
            colour = mix(colour, DUSK, 0.62 * step(0.016, 0.004, tip + ragged))
        else:
            colour = ramp(out, [0.0, 0.3, 0.8, 1.0], [(142, 126, 106), (170, 151, 128), (158, 139, 118), (118, 102, 88)])
            # a reddish tinge at the foot of the free rear corner
            colour = mix(colour, (150, 112, 88), 0.45 * step(0.034, 0.008, np.hypot(p - points["E7"][0], q - points["E7"][1])))
            colour = mix(colour, DUSK, (0.72 if name == "dorsal_2" else 0.55) * step(0.020, 0.005, tip + ragged))
            spots = blotches(a, b, 311 if name == "dorsal_1" else 331, 0.45, size=0.8) * (out > 0.08)
            colour = mix(colour, RUST, 0.45 * spots)
        colour = mix(colour, DUSK, 0.62 * step(0.0060, 0.0018, edge + 0.4 * ragged))
        colour = mix(colour, (96, 84, 73), 0.40 * step(0.0060, 0.0018, front) * (name != "anal"))
        return hide(colour, a, b, 61)
    under = name.endswith("_under")
    pectoral = "pectoral" in name
    last = "E5" if pectoral else "E3"
    outwards = np.clip(p / points[last][0], 0, 1)
    rear = line_from(*(("E5", "E6", "E7", "E8", "E9", "E10") if pectoral else ("E3", "E4", "E5", "E6")))
    front = line_from(*(("B0", "E1", "E2", "E3", "E4", "E5") if pectoral else ("B0", "E1", "E2", "E3")))
    tip = np.hypot(p - points[last][0], q - points[last][1])
    if under:  # white, with a broad mottled dark hem
        colour = ramp(outwards, [0.0, 0.6, 1.0], [(236, 230, 220), (228, 221, 210), (206, 196, 183)])
        colour = mix(colour, (112, 98, 87), 0.80 * step(0.018, 0.004, rear + 1.6 * ragged))
        colour = mix(colour, (112, 98, 87), 0.70 * step(0.034, 0.008, tip + ragged))
        colour = mix(colour, (140, 124, 109), 0.60 * step(0.006, 0.002, front))
    else:
        colour = ramp(outwards, [0.0, 0.5, 1.0], [(120, 106, 89), (112, 99, 84), (95, 84, 73)])
        colour = mix(colour, DUSK, 0.45 * step(0.030, 0.006, tip + ragged))
        colour = mix(colour, DUSK, 0.45 * step(0.0090, 0.0020, rear + 0.5 * ragged))
        colour = mix(colour, (150, 136, 118), 0.45 * step(0.0050, 0.0015, front))
        colour = mix(colour, RUST, 0.42 * blotches(a, b, 351 if pectoral else 371, 0.18 if pectoral else 0.40, size=0.8))
    fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 44)
    colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
    return hide(colour, a, b, 79 if pectoral else 83)


def paint_mouth(attrs):
    """Pink gums behind the lip and a dark throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 36
    colour = ramp(row, [0, 1.5, 6, 12, 22, 32], [(150, 112, 106), (182, 122, 116), (142, 84, 82), (102, 60, 60), (62, 38, 41), (30, 21, 25)])
    fold = np.sin(row * 1.0 + 1.0 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Long thin fangs on their gum, no two alike: each has its own length, lean and place."""
    s, v, row = attrs[..., 0], attrs[..., 1], np.rint(attrs[..., 2])
    pitch = 7.5
    colour = np.broadcast_to(np.array((186, 122, 116), float), (*s.shape, 3)).copy()
    gum = np.where(row < 2, 7.0, 4.0) + 1.2 * np.sin(s * 2 * np.pi / pitch)
    solid = v < gum
    colour *= (0.88 + 0.22 * noise(s * 0.5, v * 0.5, 91))[..., None]
    for step_ in (-1, 0, 1):
        n = np.floor(s / pitch) + step_
        r = lambda m: paintkit.cell_random(n, row, 400 + m)
        foot = (n + 0.5 + 0.30 * (r(1) - 0.5)) * pitch
        length = (0.50 + 0.50 * r(2)) * TOOTH_HIGH
        rise = np.clip(v / length, 0, 1)
        middle = foot + 7.0 * (r(3) - 0.5) * rise ** 1.6
        thick = 1.9 * (1 - rise) ** 0.65 + 0.35
        tooth = (np.abs(s - middle) < thick) & (v < length) & (v >= gum - 1.5) & (r(4) > 0.06)
        shine = ramp(rise, [0.2, 0.5, 1.0], [(222, 208, 190), (243, 238, 226), (252, 250, 244)])
        shine = shine * np.where(s > middle + 0.4 * thick, 0.86, 1.0)[..., None]
        colour[tooth] = shine[tooth]
        solid |= tooth
    return colour * np.where(np.isin(row, (1, 3)), 0.88, 1.0)[..., None], solid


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
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It gulps air at the surface and hangs almost weightless in the water: a very slow cruise with a lazy tail.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
BODY_PIVOT = 0.36
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 38
PLACES = [0, *JOINTS, 1.0]
SWAY = (PLACES, [0.020, 0.010, 0.022, 0.056, 0.070, 0.118])


def undulate(clip, amplitude, wave, share=1.0):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(SPINE):
        carrier = {0: 1, 1: None}.get(index, index - 1)  # the bone it hangs on: head and rear both on the body
        clip.rotate(bone, lambda phase, i=index, c=carrier: (0, heading(i, phase) - (0 if c is None else heading(c, phase)), 0))
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(BODY_PIVOT, JOINTS[:2], [swing(JOINTS[0], phase), swing(JOINTS[1], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    idle = animkit.Clip(2.857, 40)  # 0.35 beats per second
    undulate(idle, SWAY, 1.25, 0.60)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * (1.0 + 2.2 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (0.6 + 1.0 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.429, 36)  # 0.7 beats per second
    undulate(swim, SWAY, 1.2)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 3, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.5, 20)
    undulate(dart, (PLACES, [0.032, 0.016, 0.034, 0.078, 0.096, 0.155]), 1.15)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.4, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    ground = LENGTH * (OUTLINE("w", 0.35) - float(top(0.40) + bot(0.40)) / 2)  # from the axis of the roll down to the ground
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 1.0 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("head", 8), ("rear", -13), ("tail", -10), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(4, 3, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
