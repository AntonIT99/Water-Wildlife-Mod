"""Whitetip reef shark (Triaenodon obesus): model, texture and animations.

    python tools/species/whitetip_reef_shark.py            writes the three asset files
    python tools/species/whitetip_reef_shark.py --layout   writes a texture that shows the layout instead

An adult of 140 cm total length at real size: 16 units to the block, so 22.4 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout. Heights were
measured from the tip of the snout, on four photographs of living animals from the side; it lies AXIS above
the ground. By day this shark rests on the bottom, so its flat belly lies on y = 0 and the pectoral fins stay above it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "whitetip_reef_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 28  # texels per unit
EYE_DENSITY = 50
LENGTH = 22.4
AXIS = 0.0418  # height of the tip of the snout


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly from the tip of the snout, half width.
# The snout is short, flat and cut off broadly.
OUTLINE = Profile(("top", "bot", "w"), [(d, top + AXIS, bot + AXIS, w) for d, top, bot, w in [
    (0.000, 0.0025, -0.0055, 0.0185),
    (0.005, 0.0076, -0.0088, 0.0295),
    (0.012, 0.0108, -0.0112, 0.0360),
    (0.020, 0.0132, -0.0144, 0.0410),
    (0.032, 0.0162, -0.0208, 0.0455),
    (0.060, 0.0222, -0.0285, 0.0525),
    (0.095, 0.0315, -0.0350, 0.0575),
    (0.148, 0.0445, -0.0398, 0.0610),
    (0.200, 0.0550, -0.0412, 0.0628),
    (0.265, 0.0635, -0.0417, 0.0632),
    (0.340, 0.0685, -0.0418, 0.0615),
    (0.420, 0.0668, -0.0408, 0.0560),
    (0.480, 0.0612, -0.0370, 0.0490),
    (0.560, 0.0530, -0.0290, 0.0385),
    (0.640, 0.0425, -0.0225, 0.0285),
    (0.710, 0.0275, -0.0185, 0.0200),
    (0.765, 0.0180, -0.0172, 0.0145),  # the pit before the tail fin
    (0.820, 0.0325, -0.0080, 0.0070),
    (0.880, 0.0600, 0.0270, 0.0034),
    (0.945, 0.0925, 0.0740, 0.0008),
]])
JOINTS = (0.148, 0.480, 0.710, 0.765)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is flat above, with an edge over the
# eye, and the belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.44, 0.040), (0.78, 0.140), (0.95, 0.30), (1.00, 0.58), (0.93, 0.78), (0.64, 0.940), (0.32, 0.990)]
HEAD_SHAPE = [(0.42, 0.030), (0.78, 0.095), (0.955, 0.21), (1.00, 0.60), (0.95, 0.76), (0.70, 0.940), (0.36, 0.995)]
BODY_SHAPE = [(0.38, 0.030), (0.70, 0.135), (0.92, 0.30), (1.00, 0.53), (0.94, 0.75), (0.71, 0.925), (0.37, 0.995)]
REAR_SHAPE = [(0.39, 0.040), (0.72, 0.160), (0.93, 0.33), (1.00, 0.51), (0.92, 0.69), (0.70, 0.860), (0.37, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.014, 0.034, 0.080, 0.200, 0.480, 0.640, 0.765, 0.820]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 3, 5, 5
BLADE = TAIL + 1  # from this station on the tail is so thin that half as many faces go round it
BENT = {LIP - 1: (0, 0, 0, 0, 0.0015, 0.0035, 0.0015, 0, 0), LIP: (0, 0, 0, 0, 0.0035, 0.0085, 0.0040, 0.0010, 0), LIP + 1: (0, 0, 0, 0, 0.0005, 0.0015, 0.0005, 0, 0)}


# Heights of the line of the mouth, which sinks a little towards its corner below the eye.
MOUTH_LINE = {(LIP, 7): AXIS - 0.0128, (LIP, 6): AXIS - 0.0114, (LIP, 5): AXIS - 0.0112, (LIP + 1, 5): AXIS - 0.0118, (HINGE, 5): AXIS - 0.0148}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    ring = np.array([(fx * OUTLINE("w", d + b), top(d + b) - fy * (top(d + b) - bot(d + b)), d + b) for (fx, fy), b in zip(points, bent)])
    for (at, k), height in MOUTH_LINE.items():
        if at == i:
            ring[k, 1] = height
            if k == CORNER:  # the cheek above it stays full
                ring[k, 0] *= 1.03
    if i >= BLADE:  # every other point lies between its neighbours, so that wider faces fit without a gap
        ring[1::2] = (ring[:-1:2] + ring[2::2]) / 2
    return ring * LENGTH - (0, 0, LENGTH / 2)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0440, y=AXIS + 0.0010, long=0.0072, high=0.0062)  # half axes
EYE_RIM = 1.22

LAYOUT = {"skin": (3, 3), "skin_back": (3, 158), "caudal": (330, 3), "dorsal_1": (330, 158), "dorsal_2": (410, 158), "anal": (410, 210), "eye": (410, 256),
          "pectoral": (3, 316), "pectoral_under": (142, 316), "pelvic": (282, 316), "pelvic_under": (346, 316), "mouth": (3, 420), "teeth": (80, 420), "flap": (160, 420)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, under=None):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.under_faces = [f.split() for f in under or faces]  # a paired fin is flat below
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
            for names in self.far_faces if far else self.under_faces if side < 0 else self.faces:
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def fins():
    sink = 0.007
    at = lambda d, height, h=0.0: (d, height + AXIS, h)
    back = lambda d, h: (d, float(top(d)) - sink, h)
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    outline = lambda *points: edge_points([(d, height + AXIS) for d, height in points])
    # Set far back, with a steep, almost straight rear edge above a free tip.
    dorsal_1 = {"F": back(0.350, 0.0), "M": back(0.400, 0.0062), "R": back(0.438, 0.0025), "T": at(0.418, 0.118, 0.0022),
                **outline((0.372, 0.0960), (0.391, 0.1230), (0.408, 0.1430), (0.422, 0.1525), (0.4320, 0.1500), (0.4350, 0.1240), (0.4370, 0.0960), (0.4430, 0.0800), (0.4640, 0.0660), (0.4520, 0.0620))}
    dorsal_2 = {"F": back(0.626, 0.0), "M": back(0.662, 0.0034), "R": back(0.694, 0.0014),
                **outline((0.655, 0.0690), (0.680, 0.0905), (0.6925, 0.0915), (0.6955, 0.0640), (0.7020, 0.0460), (0.7220, 0.0325), (0.7080, 0.0290))}
    anal = {"F": belly(0.632, 0.0), "M": belly(0.664, 0.0034), "R": belly(0.694, 0.0014),
            **outline((0.660, -0.0560), (0.685, -0.0750), (0.6980, -0.0770), (0.6985, -0.0560), (0.7040, -0.0400), (0.7220, -0.0290), (0.7080, -0.0225))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    # A long upper lobe with a deep notch before its tip, and a strong lower one.
    caudal = {"A0": middle(0.785), "A1": middle(0.850), "A2": at(0.930, 0.0690),
              **outline((0.764, 0.0130), (0.805, 0.0310), (0.850, 0.0530), (0.905, 0.0805), (0.955, 0.1060), (0.988, 0.1230), (1.000, 0.1260), (0.9985, 0.1080), (0.9830, 0.0690), (0.953, 0.0660),
                        (0.915, 0.0290), (0.872, -0.0070), (0.846, -0.0280), (0.8425, -0.0500), (0.8490, -0.0760), (0.8610, -0.0960), (0.8570, -0.1010), (0.8420, -0.0940), (0.806, -0.0650), (0.764, -0.0150))}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.024, 0.004, 0.0030), "B1": (-0.024, -0.024, 0.0062), "B2": (-0.024, -0.058, 0.0025), "M": (0.046, -0.044, 0.0034), "T": (0.096, -0.068, 0.0016),
                **edge_points([(0.042, -0.0050), (0.082, -0.0220), (0.110, -0.0430), (0.127, -0.0650), (0.1330, -0.0800), (0.126, -0.0890), (0.099, -0.0900), (0.066, -0.0880),
                               (0.042, -0.0880), (0.026, -0.0960), (0.012, -0.0930), (0.002, -0.0680)])}
    pelvic = {"B0": (-0.016, 0.002, 0.0012), "B1": (-0.016, -0.026, 0.0030), "B2": (-0.016, -0.054, 0.0010), "M": (0.022, -0.038, 0.0016),
              **edge_points([(0.022, -0.0150), (0.048, -0.0380), (0.057, -0.0530), (0.051, -0.0620), (0.028, -0.0670), (0.012, -0.0810), (0.002, -0.0780)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8", "R E8 E9 E10"], ["F E2 E6 R", "E2 E4 E5 E6", "R E6 E8 E9"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3", "A1 E3 E4 A2", "A2 E4 E5 E10", "E5 E6 E8 E9", "E6 E7 E8", "E5 E9 E10", "A2 E10 E11", "A1 A2 E11 E12", "A1 E12 E13", "A0 A1 E13 E14", "A0 E14 E19 E20", "E14 E15 E18 E19", "E15 E16 E17 E18"],
                        ["A0 E1 E3 E12", "E3 E5 E10 E11", "E3 E11 E12", "E5 E7 E8 E10", "A0 E12 E14 E20", "E14 E16 E17 E19", "E14 E19 E20"], " ".join(f"E{i}" for i in range(1, 21))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "T E6 E7", "M T E7 E8", "M E8 E9", "B1 M E9 B2", "B2 E9 E10 E11", "B2 E11 E12"],
                          ["B0 E2 E8 B2", "E2 E3 E7 E8", "E3 E5 E6 E7", "B2 E8 E10 E12"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12",
                          under=["B0 E1 E9 B2", "E1 E2 E8 E9", "E2 E3 E7 E8", "E3 E4 E6 E7", "E4 E5 E6", "B2 E9 E10 E11", "B2 E11 E12"]),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7",
                        under=["B0 E1 E5 B2", "E1 E2 E4 E5", "E2 E3 E4", "B2 E5 E6 E7"]),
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


PECTORAL = paired(0.1640, 0.0510, 0.0215, 6.0, 2.0)  # almost level, so that the tips stay above the ground
PELVIC = paired(0.4920, 0.0300, 0.0205, 15.0, -2.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP + 1), section(HINGE)
    centre, normal, _, _ = frame_of([a[WIDEST - 1], b[WIDEST - 1], b[WIDEST], a[WIDEST]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def add_mouth(model, rings):
    """Palate, throat and upper teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    head, jaw = model.mesh("head"), model.mesh("jaw")
    order = list(range(POINTS - 1, CORNER - 1, -1))  # from the middle to the corner
    lip = [rings[LIP][k] for k in order]
    hinge = [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    roof_y = float(lip[-1][1]) + 0.10
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.82, roof_y, p[2] + 0.15]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.03, z(0.0585)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.13]) for p, rise in zip(lip, (0.08, 0.08, 0.07, 0.04))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(0.0572)]) for p, rise in zip(hinge, (0.22, 0.21, 0.17, 0.03))]
    middle = rings[LIP + 1][CORNER]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * DENSITY, py + (38 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, below, **more):
            facing = (0, 1, 0) if below else (0, -1, 0)
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0, **more)
        for mesh, near, far, below in ((head, roof, roof_back, False), (jaw, floor, floor_back, True)):
            for a in range(3):
                add(mesh, [lip[a], lip[a + 1], near[a + 1], near[a]], [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 10, below), uv(a, 10, below)], below)
                add(mesh, [near[a], near[a + 1], far[a + 1], far[a]], [uv(a, 10, below), uv(a + 1, 10, below), uv(a + 1, 34, below), uv(a, 34, below)], below)
            for points in ([lip[3], middle, far[3], near[3]], [middle, hinge[3], far[3]]):  # beside the slit
                mesh.add([p * flip for p in points], [uv(2 + n / 4, 6 + 6 * n, below) for n in range(len(points))], outward=(0, 1 if below else -1, 0), island="mouth", mirrored=True)
        # The throat reaches from skin to skin, or one would see out past it when the mouth is open.
        wall = z(0.0592)
        belly = float(rings[HINGE][-1][1])
        throat = [(0, roof_y, wall), (rings[HINGE][CORNER - 1][0] * 0.97, roof_y, wall), (rings[HINGE][CORNER + 1][0] * 0.98, belly + 0.13, wall), (0, belly + 0.07, wall)]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.97, 0.15, 0.06), (0.95, -0.02, 0.085), 0), (jaw, (0.97, 0.00, 0.035), (0.94, 0.10, 0.11), 10)):
            for a in range(3 if mesh is head else 2):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                if a == 2 and mesh is head:  # shorter towards the corner, where the lip would not hide them
                    points[2][1] += 0.06
                places = [(tx + 0.5 + way[a + m] * DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 6), (0, 6))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty) for u, v in places], mirrored=side < 0)


def add_flaps(head):
    """The flaps of the nostrils: a short tube that hangs down on each side before the mouth."""
    px, py = LAYOUT["flap"]
    rim = [(0.0125, 0.0255), (0.0150, 0.0305), (0.0172, 0.0262)]  # d and x of the corners, around the tube
    for side in (1, -1):
        for a in range(3):
            pair = rim[a], rim[(a + 1) % 3]
            points = [np.array([x * LENGTH * side, (AXIS + h) * LENGTH, z(d)]) for (d, x), h in ((pair[0], -0.0050), (pair[1], -0.0050), (pair[1], -0.0150), (pair[0], -0.0150))]
            for p in points[2:]:  # narrower at its lower end
                p[0] = p[0] * 0.6 + 0.0275 * LENGTH * side * 0.4
            places = [(px + 0.5 + 4 * (a + m), py + r) for m, r in ((0, 0), (1, 0), (1, 8), (0, 8))]
            centre = np.array([0.0274 * LENGTH * side, points[0][1] - 0.1, z(0.0149)])
            head.add(points, places, inside=centre, island="flap", attrs=[(u - px, v - py) for u, v in places], mirrored=side < 0)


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

    def halved(sheet, segments):
        """The quads of a loft with two sectors in one."""
        for i in segments:
            for k in range(0, POINTS - 1, 2):
                corners = [(i, k), (i + 1, k), (i + 1, k + 2), (i, k + 2)]
                for side in (1, -1):
                    yield (i, k, side, [sheet.rings[a][b] * (side, 1, 1) for a, b in corners], [sheet.flat[a][b] for a, b in corners],
                           [(*sheet.rings[a][b], b, a, sheet.girth[a][b]) for a, b in corners])

    segments, blade = [i for i in range(len(loft.rings) - 1) if i != split - 1], BLADE + 1
    for i, k, side, points, flat, attrs in [*loft.quads([i for i in segments if i < blade]), *halved(loft, [i for i in segments if i >= blade])]:
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = jaw if LIP <= i < HINGE and k >= CORNER else meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model, rings)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 7), (0, 7, 8)):
            head.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It is
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front.
    for index, mesh, height in zip(joints[1:], meshes[1:], (0.86, 0.90, 0.90, 0.90)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * (ring[0, 1] - centre[1])
        front = (ring - centre) * (0.86, 1, 1)
        front[:, 1] *= np.where(front[:, 1] > 0, height, 0.90)
        sleeve = Loft([front + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in halved(sleeve, [0]) if index > split else sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.012) for a in angles], [eye_point(0.68, a, 0.060) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    add_flaps(head)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0062)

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
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK, FLANK, PALE = (128, 119, 108), (168, 158, 144), (240, 236, 226)
WHITE = (250, 250, 246)
FIN, FIN_EDGE = (100, 92, 84), (70, 64, 59)
GILLS = (0.1180, 0.1300, 0.1420, 0.1535, 0.1645)
# Dark spots of irregular shape, a few on each flank: place, height above the tip of the snout, half axes.
SPOTS = [(0.238, 0.034, 0.0034, 0.0028), (0.300, 0.017, 0.0040, 0.0085), (0.308, 0.027, 0.0036, 0.0022), (0.348, -0.004, 0.0060, 0.0030),
         (0.391, 0.013, 0.0024, 0.0040), (0.446, 0.005, 0.0030, 0.0062), (0.452, 0.010, 0.0034, 0.0020), (0.592, 0.029, 0.0060, 0.0034), (0.585, 0.024, 0.0022, 0.0030)]


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.6, b * 0.9, seed) + 0.4 * noise(a * 1.8, b * 2.1, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.09 * (cloud - 0.5) + 0.030 * (grain - 0.5)))[..., None]


def soft(edge0, edge1, x):
    t = step(edge0, edge1, x)
    return t * t * (3 - 2 * t)


# Where the grey brown has faded halfway into the pale belly, as heights above the tip of the snout.
BELLY_LINE = ([0.000, 0.010, 0.020, 0.040, 0.060, 0.090, 0.120, 0.160, 0.220, 0.340, 0.440, 0.500, 0.560, 0.640, 0.710, 0.770],
              [-0.0010, -0.0020, -0.0040, -0.0080, -0.0095, -0.0130, -0.0160, -0.0180, -0.0170, -0.0150, -0.0140, -0.0130, -0.0100, -0.0070, -0.0060, -0.0080])


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    high = y - AXIS
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # Grey brown above, a little lighter down the flank, and without a border into the pale belly.
    colour = ramp(low, [0.0, 0.14, 0.38, 0.62, 0.85], [BACK, (134, 125, 114), (151, 142, 129), FLANK, (182, 173, 159)])
    white = ramp(low, [0.45, 0.70, 0.90, 1.0], [(226, 221, 209), (234, 230, 219), PALE, (244, 241, 233)])
    waver = 0.0060 * (noise(along * 0.9, 0 * along, 5) - 0.5) + 0.0040 * (noise(along * 1.2 + 4, round_ * 1.8, 6) - 0.5)
    blur = np.interp(d, [0, 0.02, 0.06, 0.12, 0.30, 0.55, 0.77], [0.0022, 0.0034, 0.0060, 0.0130, 0.0160, 0.0100, 0.0070])
    pale = soft(-1, 1, (np.interp(d, *BELLY_LINE) + waver - high) / blur)
    colour = hide(mix(colour, white, pale), along, round_, 11)

    # The finest dark freckles on the back, and the few larger spots.
    freckle = paintkit.cell_random(np.floor(along * DENSITY / 1.5), np.floor(round_ * DENSITY / 1.5), 23) > 0.975
    colour = colour * (1 - 0.055 * freckle * (1 - pale))[..., None]
    for i, (at, height, long, tall) in enumerate(SPOTS):
        ragged_ = 1.1 * (noise(along * 7, round_ * 7, 31 + i) - 0.5)
        colour = mix(colour, (80, 73, 67), 0.70 * step(1.15, 0.80, np.hypot((d - at) / long, (high - height) / tall) + ragged_))

    # Head: a shade round the eye and below it, darkest under the ridge above it.
    colour = mix(colour, (84, 77, 72), 0.50 * step(0.030, 0.006, np.hypot((d - 0.049) / 1.5, high + 0.0010)) * (1 - pale))
    colour = mix(colour, (76, 70, 66), 0.45 * step(0.0032, 0.0008, np.abs(high - 0.0088)) * np.interp(d, [0.026, 0.034, 0.056, 0.070], [0, 1, 1, 0]))

    # Socket of the eye: a dark ring round the pale lid.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (62, 57, 54), 0.60 * step(1.65, 1.20, lid))

    # Nostrils: a dark slit at the root of the flap.
    nostril, _ = paintkit.polyline_distance(d, high, [(0.0110, -0.0066), (0.0145, -0.0074)])
    nostril = nostril + (k > 6.2)
    colour = mix(colour, (48, 42, 42), 0.80 * step(0.0020, 0.0010, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > STATIONS[LIP] + BENT[LIP][5]) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.025, 9)
    slit = np.where(k < 5, slit, np.where((d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.025, 9))
    shut = np.minimum(front, slit)
    colour = mix(colour, (244, 241, 233), 0.75 * step(0.0100, 0.0030, shut) * (k >= 5))
    colour = mix(colour, (204, 196, 184), 0.55 * step(0.0060, 0.0025, shut) * (k < 5))
    colour = mix(colour, (66, 56, 54), 0.88 * step(0.0026, 0.0011, shut))
    furrow, _ = paintkit.polyline_distance(d, k * 0.022, [(0.060, 0.110), (0.064, 0.112), (0.067, 0.118)])
    colour = colour * (1 - 0.30 * step(0.0034, 0.0010, furrow))[..., None]

    # Five gill slits, the last above the base of the pectoral fin; the hind ones lean back at the top.
    for i, at in enumerate(GILLS):
        foot, height = (-0.0215, -0.0220, -0.0210, -0.0180, -0.0135)[i], (0.0270, 0.0300, 0.0305, 0.0285, 0.0235)[i]
        rise = (high - foot) / height
        share = np.clip(rise, 0, 1)
        curve = at + (0.0010, 0.0, -0.0005, 0.0020, 0.0060)[i] * share + 0.0030 * share * (1 - share)
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * share) ** 0.5
        colour = mix(colour, (178, 169, 156), 0.45 * inside * (d < curve - 0.0010) * (d > curve - 0.0048 * ends))
        colour = mix(colour, (74, 66, 60), 0.80 * inside * step(0.0022, 0.0012, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))
        colour = colour * (1 - 0.12 * inside * (d > curve + 0.0014) * (d < curve + 0.0046))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.196) / 0.046, (high + 0.0230) / 0.0095)
    pelvic = np.hypot((d - 0.522) / 0.040, (high + 0.0215) / 0.0065)
    colour = colour * (1 - 0.18 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour = colour * (1 - 0.14 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.340, 0.370, 0.440, 0.470], [0, 1, 1, 0]), np.interp(d, [0.615, 0.645, 0.700, 0.725], [0, 1, 1, 0]))
    colour = colour * (1 - 0.14 * step(0.50, 0.10, round_) * on_back)[..., None]
    # The pit before the tail fin: a dark crescent on the stalk.
    colour = colour * (1 - 0.16 * step(0.0060, 0.0015, np.abs(d - 0.765)) * step(0.34, 0.16, low))[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    return mix(colour, tail_colour(d, y), step(0.768, 0.825, d))


def paint_eye(attrs):
    """A large oval eye like a cat's: a pale greenish iris, an upright slit of a pupil and a dark lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(224, 224, 196), (206, 206, 172), (168, 167, 138)])
    colour = mix(colour, (150, 150, 122), 0.5 * step(0.55, 0.40, np.hypot(a / 0.9, b)))
    colour = np.where((np.hypot(a / 0.23, b / 0.68) < 1)[..., None], (18, 18, 22), colour)
    colour = mix(colour, (246, 248, 240), 0.9 * (np.maximum(np.abs(a + 0.34), np.abs(b - 0.36)) < 0.13))
    colour = np.where((rim > 0.80)[..., None], (50, 45, 43), colour)
    return np.where((rim > 1.02)[..., None], (150, 141, 129), colour)


def beyond(p, q, a, b):
    """How far a point lies to the left of the line from a to b, in shares of the length."""
    way = np.subtract(b, a) / np.hypot(*np.subtract(b, a))
    return way[0] * (q - a[1]) - way[1] * (p - a[0])


def ragged(a, b, seed, size=0.0045):
    """The border of a black tip is a little uneven, but crisp."""
    return size * (noise(a * 2.2, b * 2.2, seed) - 0.5)


def tail_colour(d, y):
    """As the back along the front, darker behind and below, with a brilliant white tip on the upper lobe."""
    high = y - AXIS
    a, b = d * LENGTH, y * LENGTH
    front, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[:7])
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[6:16])
    colour = ramp(front, [0.0, 0.012, 0.030, 0.050], [BACK, (124, 115, 105), (116, 107, 98), FIN])
    colour = mix(colour, FIN, step(-0.015, -0.050, high))
    colour = mix(colour, FIN_EDGE, 0.75 * step(0.0125, 0.0020, rear))
    colour = mix(colour, FIN_EDGE, 0.55 * step(0.920, 0.965, d))
    colour = hide(colour, a, b, 71)
    tip = beyond(d, high, (0.9995, 0.0930), (0.9640, 0.1180)) + ragged(a, b, 74, 0.004)
    return mix(colour, WHITE, 0.98 * step(0.0010, -0.0010, tip) * (d > 0.94))


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    rear_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    tip_from = lambda key: np.hypot(p - points[key][0], q - points[key][1])
    crisp = lambda x: step(-0.0010, 0.0010, x)
    high = q - AXIS
    if name == "dorsal_1":
        # The tip is brilliant white, and the white runs down the rear edge a little.
        cap = beyond(p, high, (0.4000, 0.1390), (0.4360, 0.1250)) + ragged(a, b, 89)
        colour = ramp(high, [0.060, 0.080, 0.115, 0.140], [(114, 106, 97), (106, 98, 89), (94, 86, 79), (82, 75, 69)])
        colour = mix(colour, FIN_EDGE, 0.60 * step(0.0075, 0.0020, rear_from("E6", "E7", "E8", "E9")))
        return mix(hide(colour, a, b, 61), WHITE, 0.99 * crisp(cap))
    if name == "dorsal_2":
        colour = ramp(high, [0.040, 0.060, 0.090], [(112, 104, 95), (100, 92, 84), (84, 77, 71)])
        colour = mix(colour, FIN_EDGE, 0.65 * step(0.0070, 0.0020, rear_from("E3", "E4", "E5", "E6")))
        # Often a touch of white here as well, far smaller than on the first.
        cap = beyond(p, high, (0.6840, 0.0885), (0.6940, 0.0850))
        return mix(hide(colour, a, b, 67), (206, 202, 194), 0.80 * crisp(cap))
    if name == "anal":
        colour = ramp(high, [-0.070, -0.045, -0.020], [(80, 73, 67), (100, 92, 84), (128, 119, 108)])
        colour = mix(colour, FIN_EDGE, 0.60 * step(0.0070, 0.0020, rear_from("E3", "E4", "E5", "E6")))
        return hide(colour, a, b, 69)
    under = name.endswith("_under")
    if "pectoral" in name:
        colour = ramp(p, [0.0, 0.05, 0.12], [(226, 221, 210), (190, 183, 171), (128, 119, 109)] if under else [(122, 113, 103), (106, 98, 90), (90, 83, 76)])
        colour = mix(colour, FIN_EDGE, 0.60 * step(0.0090, 0.0020, rear_from("E5", "E6", "E7", "E8", "E9")) * step(0.02, 0.06, p))
        # the rays inside show as faint streaks towards the edge
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 58)
        colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
    else:
        colour = ramp(p, [0.0, 0.05], [(222, 217, 206), (146, 137, 126)] if under else [(130, 121, 110), (96, 88, 81)])
        colour = mix(colour, FIN_EDGE, 0.55 * step(0.0080, 0.0020, rear_from("E3", "E4", "E5", "E6")))
    return hide(colour, a, b, 79 if "pectoral" in name else 83)


def paint_flap(attrs):
    return ramp(attrs[..., 1], [0, 3, 8], [(150, 141, 130), (206, 200, 189), (244, 242, 235)])


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(196, 178, 172), (202, 170, 163), (188, 144, 138), (138, 92, 91), (66, 42, 46), (34, 24, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Triangular and close together above, more slender below."""
    s, row = attrs[..., 0], attrs[..., 1]
    upper = row < 8
    spike = np.abs(s % 4 - 2)
    solid = np.where(upper, (row < 2) | (spike < np.interp(row, [2, 6], [2.0, 0.6])), (row < 11.5) | (spike < 1.05))
    colour = ramp(np.where(upper, row, row - 10), [0, 1.5, 6], [(196, 160, 154), (232, 228, 216), (246, 244, 236)])
    return colour, solid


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
    show("flap", paint_flap)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Unlike its relatives it need not swim to breathe: it pumps water over its gills while it lies still.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.33
GAPE = 34
SWING = ([0, 0.24, 0.48, 0.71, 0.765, 1.0], [0.028, 0.014, 0.030, 0.068, 0.082, 0.140])  # slender, so it bends more than a grey reef shark


def undulate(clip, amplitude, wave, share=1.0, bend=None, pitch=None):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength.
    `bend` adds degrees of a steady bend and `pitch` degrees of tilt to single bones."""
    bend, pitch = bend or {}, pitch or {}

    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(SPINE):
        carrier = {0: 1, 1: None}.get(index, index - 1)  # the bone it hangs on: head and rear both on the body
        clip.rotate(bone, lambda phase, i=index, c=carrier, name=bone: (
            pitch.get(name, 0), bend.get(name, 0) + heading(i, phase) - (0 if c is None else heading(c, phase)), 0))
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(BODY_PIVOT, JOINTS[:2], [swing(JOINTS[0], phase), swing(JOINTS[1], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    # At rest, on the bottom or just above it: the hind body raised so far that the lower fins clear the ground,
    # the tail fin leaning over, a slight bend. The jaw pumps, and only the tail and the pectoral fins scull a little.
    idle = animkit.Clip(3.2, 48)
    for bone, raised, bend, sway, lag in (("head", 0, 1.0, 0.5, 200), ("body", 0, -1.0, 0.0, 0), ("rear", 5.0, 2.5, 1.0, 0), ("tail", 4.0, 3.0, 1.8, 50), ("caudal_fin", 3.0, 3.0, 2.8, 95)):
        lean = 16 if bone == "caudal_fin" else 0
        idle.rotate(bone, lambda phase, r=raised, b=bend, s=sway, l=lag, t=lean: (r, b + s * sine(phase, 1, l), t))
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.2 * sine(phase, 1, 60), 0, s * (1.5 + 1.5 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (0.5 + 4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.0, 32)
    undulate(swim, SWING, 1.05)
    for side, sign in both:  # held lower than at rest
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 3, -s * 9 + 1.5 * sine(phase, 1, 90)))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, -sign * 14))
    clips["swim"] = swim

    dart = animkit.Clip(0.333, 20)
    undulate(dart, ([0, 0.24, 0.48, 0.71, 0.765, 1.0], [0.030, 0.015, 0.042, 0.092, 0.110, 0.180]), 1.05)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, -sign * 14))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, -sign * 6))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.0, 50)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.17 + 0.6 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("head", 9), ("rear", -14), ("tail", -11), ("caudal_fin", -13)):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(3, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
