"""Spiny dogfish (Squalus acanthias): model, texture and animations.

    python tools/species/spiny_dogfish.py            writes the three asset files
    python tools/species/spiny_dogfish.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of whole animals. Like all its family it has no anal fin, so there is no
bone for one either.

The skin is modelled and painted with the mouth shut. The part of it that is the lower jaw hangs on the
bone `jaw`, and palate and throat behind it only show once that bone turns.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "spiny_dogfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 40  # texels per unit
EYE_DENSITY = 64
LENGTH = 16.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0590, 0.0500, 0.0085),
    (0.006, 0.0640, 0.0455, 0.0150),
    (0.022, 0.0710, 0.0395, 0.0238),
    (0.046, 0.0785, 0.0335, 0.0332),
    (0.088, 0.0905, 0.0270, 0.0450),
    (0.128, 0.1010, 0.0220, 0.0500),
    (0.170, 0.1110, 0.0178, 0.0525),
    (0.220, 0.1210, 0.0145, 0.0545),
    (0.290, 0.1295, 0.0125, 0.0560),
    (0.375, 0.1325, 0.0125, 0.0550),
    (0.470, 0.1270, 0.0150, 0.0500),
    (0.535, 0.1190, 0.0210, 0.0420),
    (0.600, 0.1090, 0.0300, 0.0330),
    (0.660, 0.0995, 0.0395, 0.0250),
    (0.715, 0.0915, 0.0465, 0.0190),
    (0.765, 0.0850, 0.0520, 0.0165),
    (0.795, 0.0855, 0.0535, 0.0135),
    (0.835, 0.0960, 0.0640, 0.0065),
    (0.885, 0.1150, 0.0920, 0.0030),
    (0.930, 0.1310, 0.1210, 0.0008),
])
JOINTS = (0.470, 0.715, 0.795)  # body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The snout is a little flattened, the belly flatter than the back.
SNOUT_SHAPE = [(0.42, 0.045), (0.77, 0.180), (0.96, 0.37), (1.00, 0.59), (0.88, 0.79), (0.63, 0.935), (0.32, 0.988)]
HEAD_SHAPE = [(0.40, 0.035), (0.74, 0.150), (0.945, 0.34), (1.00, 0.60), (0.92, 0.77), (0.73, 0.905), (0.37, 0.985)]
BODY_SHAPE = [(0.38, 0.030), (0.71, 0.140), (0.93, 0.315), (1.00, 0.53), (0.93, 0.74), (0.72, 0.905), (0.38, 0.985)]
REAR_SHAPE = [(0.39, 0.040), (0.71, 0.160), (0.91, 0.33), (1.00, 0.53), (0.91, 0.71), (0.71, 0.870), (0.38, 0.975)]
KEEL_SHAPE = [(0.38, 0.050), (0.67, 0.175), (0.875, 0.34), (1.00, 0.54), (0.86, 0.70), (0.67, 0.86), (0.36, 0.970)]
FIN_SHAPE = [(0.26, 0.100), (0.54, 0.240), (0.82, 0.38), (1.00, 0.52), (0.82, 0.66), (0.54, 0.80), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, keeled stalk and tail fin."""
    stops = [0.022, 0.088, 0.170, 0.290, 0.470, 0.660, 0.715, 0.765, 0.795, 0.835]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, KEEL_SHAPE, KEEL_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, nearly straight across, only the corner lies further back; from
# there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 4, 5, 6
BENT = {LIP: (0, 0, 0, 0, 0.001, 0.0035, 0.0110, 0.0030, 0)}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    return np.array([(fx * OUTLINE("w", d + b) * LENGTH, (top(d + b) - fy * (top(d + b) - bot(d + b))) * LENGTH, z(d + b)) for (fx, fy), b in zip(points, bent)])


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0710, y=0.0590, long=0.0160, high=0.0100)  # half axes
EYE_RIM = 1.16

LAYOUT = {"skin": (3, 2), "skin_back": (3, 126), "caudal": (366, 3), "pectoral": (320, 100), "pectoral_under": (414, 100), "dorsal_1": (320, 170),
          "dorsal_2": (396, 170), "pelvic": (326, 3), "pelvic_under": (459, 198), "eye": (464, 170), "mouth": (410, 214), "spine": (496, 205)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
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


# The spines before the dorsal fins: foot in front, foot behind, free tip; length and height above the back.
SPINES = {"dorsal_1": ((0.3465, -0.003), (0.3590, -0.003), (0.3785, 0.0440)), "dorsal_2": ((0.6320, -0.003), (0.6430, -0.003), (0.6625, 0.0395))}


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    # The first stands behind the pectorals; both have a rounded tip, a hollow rear edge and a long free rear corner.
    dorsal_1 = {"F": back(0.352, 0.0), "M": back(0.396, 0.0050), "R": back(0.436, 0.0020),
                **edge_points(over((0.372, 0.0240), (0.391, 0.0510), (0.407, 0.0670), (0.420, 0.0720), (0.430, 0.0670), (0.4285, 0.0420), (0.437, 0.0180), (0.465, 0.0070), (0.455, 0.0015)))}
    dorsal_2 = {"F": back(0.637, 0.0), "M": back(0.664, 0.0030), "R": back(0.698, 0.0010),
                **edge_points(over((0.656, 0.0190), (0.672, 0.0370), (0.686, 0.0430), (0.694, 0.0380), (0.693, 0.0190), (0.701, 0.0095), (0.730, 0.0055), (0.720, 0.0010)))}
    # No notch near the tip of the upper lobe.
    caudal = {"A0": (0.797, 0.0695, 0.0), "A1": (0.865, 0.0900, 0.0), "A2": (0.930, 0.1220, 0.0)}
    edge = [(0.780, 0.0800), (0.830, 0.1000), (0.885, 0.1250), (0.940, 0.1500), (0.974, 0.1635), (0.992, 0.1665), (1.000, 0.1580), (0.993, 0.1390), (0.972, 0.1130),
            (0.941, 0.0890), (0.916, 0.0730), (0.908, 0.0570), (0.904, 0.0360), (0.895, 0.0230), (0.880, 0.0250), (0.845, 0.0430), (0.790, 0.0580)]
    caudal.update(edge_points(edge))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.018, 0.004, 0.0020), "B1": (-0.018, -0.022, 0.0050), "B2": (-0.018, -0.054, 0.0020), "M": (0.042, -0.046, 0.0028),
                **edge_points([(0.032, -0.0110), (0.076, -0.0370), (0.109, -0.0650), (0.121, -0.0820), (0.121, -0.0940), (0.108, -0.0990), (0.064, -0.0880), (0.032, -0.0900), (0.011, -0.0970), (0.001, -0.0880)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0010), "B1": (-0.012, -0.022, 0.0028), "B2": (-0.012, -0.050, 0.0010),
              **edge_points([(0.019, -0.0150), (0.036, -0.0360), (0.037, -0.0490), (0.017, -0.0640), (0.004, -0.0820), (-0.001, -0.0770)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 R", "R E6 E7", "R E7 E8 E9"], ["F E2 E4 M", "M E4 E5 E6", "M E6 E8 R"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6", "R E6 E7 E8"], ["F E2 E4 M", "M E4 E5 R", "R E5 E7"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E9", "E4 E5 E8 E9", "E5 E6 E7 E8", "A2 E9 E10", "A1 A2 E10 E11", "A1 E11 E12", "A1 E12 E15 E16", "E12 E13 E14 E15", "A0 A1 E16 E17"],
                        ["E1 E3 E9 E11", "E3 E5 E7 E9", "E1 E11 E16 E17", "E11 E13 E14 E16"], " ".join(f"E{i}" for i in range(1, 18))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7", "M E7 E8", "B1 M E8 B2", "B2 E8 E9 E10"], ["B0 E2 E4 E6", "B0 E6 E8 B2", "B2 E8 E9"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 B2", "B2 E4 E5 E6"], ["B0 E2 E3 B2", "B2 E3 E5"], "B0 E1 E2 E3 E4 E5 E6"),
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


PECTORAL = paired(0.214, 0.0460, 0.0360, 14.0, 5.0)
PELVIC = paired(0.522, 0.0290, 0.0310, 32.0, -6.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP - 1), section(LIP)
    centre, normal, _, _ = frame_of([a[WIDEST - 1], b[WIDEST - 1], b[WIDEST], a[WIDEST]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def add_mouth(model, rings):
    """Palate and throat in the head, the floor of the mouth on the lower jaw."""
    body, jaw = model.mesh("body"), model.mesh("jaw")
    order = list(range(POINTS - 1, CORNER - 1, -1))  # from the middle to the corner
    lip, hinge = [rings[LIP][k] for k in order], [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    roof_y = float(lip[-1][1]) + 0.16
    roof = [np.array([p[0] * 0.86, roof_y, z(0.126)]) for p in hinge]
    floor = [np.array([p[0] * 0.86, p[1] + rise, z(0.125)]) for p, rise in zip(hinge, (0.16, 0.14, 0.03))]

    def uv(j, row, below):
        return px + 0.5 + way[j] * DENSITY, py + (21 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for mesh, far, below in ((body, roof, False), (jaw, floor, True)):
            outward = (0, 1 if below else -1, 0)
            for a in range(len(lip) - 1):
                places = [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 18, below), uv(a, 18, below)]
                mesh.add([p * flip for p in (lip[a], lip[a + 1], far[a + 1], far[a])], places, outward=outward, island="mouth",
                         attrs=[(u - px, v - py) for u, v in places], mirrored=side < 0)
            mesh.add([p * flip for p in (lip[-1], hinge[-1], far[-1])], [uv(2, 1, below), uv(1, 8, below), uv(1, 16, below)], outward=outward, island="mouth", mirrored=True)
        throat = [(0, roof_y + 0.02, z(0.127)), roof[-1] * (1.13, 1, 1) + (0, 0.02, 0.01), floor[-1] * (1.13, 1, 1) + (0, 0, 0.03), (0, floor[0][1] - 0.05, z(0.127))]
        body.add([np.asarray(p) * flip for p in throat], [uv(0, 16, False), uv(1, 16, False), uv(1, 18, False), uv(0, 18, False)], outward=(0, 0, -1), island="mouth", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.38)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.30))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    rings = [section(i) for i in range(len(STATIONS))]
    jaw = model.bone("jaw", "body", (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2")):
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
    add_mouth(model, rings)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. Its
    # front is drawn in all round, so that it stays below the skin of the part in front.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * (ring[0, 1] - centre[1])
        sleeve = Loft([(ring - centre) * (0.86, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: large low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.015) for a in angles], [eye_point(0.70, a, 0.065) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0048)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1,) if name == "caudal" else (1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2")):
        fore, hind, tip = (np.array([0, (float(top(d)) + h) * LENGTH, z(d)]) for d, h in SPINES[name])
        x0, y0 = LAYOUT["spine"]
        places = [(x0, y0 + 32), (x0 + 7, y0 + 32), (x0 + 3.5, y0)]
        for side in (1, -1):
            model.mesh(bone).add([fore, hind + (side * 0.055, 0, 0), tip], places, outward=(side, 0, -0.3), island="spine",
                                 attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=side < 0 or name == "dorsal_2")
        model.far[bone].add([fore, hind, tip], places, outward=(1, 0, 0), island="spine", mirrored=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

# The game lights the back fully, a flank that faces east or west at half that and the belly less still. So the passage
# from slate to white follows the points of the section and climbs where the light falls, or the edges would show as bands.
SLATE = ([0.0, 1.0, 2.0, 2.8, 3.15, 4.0, 5.0, 6.0, 8.0],
         [(78, 78, 86), (84, 84, 92), (98, 97, 104), (116, 114, 120), (152, 149, 153), (198, 195, 195), (234, 232, 228), (246, 245, 241), (246, 245, 241)])
DARK, WHITE = (74, 74, 82), (234, 234, 231)
GILLS = (0.1600, 0.1705, 0.1805, 0.1905, 0.2000)
# None lies where the sleeve of the first joint would show it twice. White spots of a flank: place, way from the middle of the back as a share of the half girth, radius in units. One
# uneven row from the pectoral to the second dorsal fin, and a few above it.
SPOTS = [(0.186, 0.300, 0.050), (0.232, 0.335, 0.066), (0.266, 0.305, 0.054), (0.305, 0.345, 0.072), (0.337, 0.315, 0.050), (0.379, 0.340, 0.070), (0.421, 0.322, 0.060),
         (0.455, 0.350, 0.068), (0.506, 0.325, 0.058), (0.541, 0.350, 0.066), (0.574, 0.330, 0.050), (0.612, 0.360, 0.058), (0.655, 0.345, 0.046),
         (0.214, 0.150, 0.046), (0.288, 0.170, 0.060), (0.325, 0.135, 0.044), (0.402, 0.185, 0.054), (0.511, 0.160, 0.060), (0.560, 0.180, 0.050), (0.594, 0.150, 0.042)]


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 1.3, b * 1.7, seed) + 0.4 * noise(a * 3.6, b * 4.2, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.10 * (cloud - 0.5) + 0.030 * (grain - 0.5)))[..., None]


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # Slate above, white below, with a long soft passage; on the head the grey reaches just below the eye.
    waver = 0.40 * (noise(along * 1.1, round_ * 1.4, 5) - 0.5) * step(0.5, 1.5, np.abs(k - 3))
    shift = np.interp(d, [0.0, 0.05, 0.10, 0.20, 0.45, 0.70, 0.80], [0.70, 0.35, 0.00, 0.00, 0.00, 0.20, 0.60])
    colour = ramp(k - shift * step(3.0, 4.5, k) + waver, *SLATE)
    colour = hide(colour, along, round_, 21)
    # the muscles show through as faint angled bands, the lateral line as a thin pale one
    bands = np.sin(2 * np.pi * (d * 62 + 2.6 * np.abs(low - 0.46)))
    colour *= (1 + 0.022 * bands * np.interp(d, [0.24, 0.32, 0.66, 0.74], [0, 1, 1, 0]) * step(0.18, 0.30, low) * step(0.78, 0.66, low))[..., None]
    lateral = np.interp(d, [0.15, 0.22, 0.47, 0.72, 0.79], [0.27, 0.30, 0.36, 0.44, 0.50])
    colour = mix(colour, (176, 173, 176), 0.24 * step(0.022, 0.008, np.abs(low - lateral)) * np.interp(d, [0.16, 0.22, 0.74, 0.79], [0, 1, 1, 0]))

    share = np.interp(d, STATIONS, girths)
    for at, down, radius in SPOTS:
        distance = np.hypot((d - at) * LENGTH, round_ - down * share) + 0.018 * (noise(along * 9, round_ * 9, 31) - 0.5)
        colour = mix(colour, (232, 231, 228), 0.92 * step(radius + 0.018, radius - 0.018, distance))

    # Head: a pale lid round the eye, the spiracle behind and above it, five short gill slits before the pectoral fin.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    beside = (k > 1.5) & (k < 6)
    colour = mix(colour, (178, 176, 176), 0.30 * step(1.62, 1.28, lid) * beside)
    spiracle = np.hypot((d - 0.1010) / 0.0045, (y - 0.0760 + 0.25 * (d - 0.1010)) / 0.0034)
    colour = mix(colour, (164, 161, 163), 0.40 * step(2.1, 1.4, spiracle) * beside)
    colour = np.where(((spiracle < 1.0) & beside)[..., None], (38, 34, 38), colour)
    for i, at in enumerate(GILLS):
        base, height = 0.0290 + 0.0006 * i, 0.0195 - 0.0005 * i
        up = (y - base) / height
        line = at + 0.0030 * np.clip(up, 0, 1) ** 2
        inside = (up > 0) & (up < 1) & (k > 3)
        colour = mix(colour, (226, 222, 220), 0.45 * inside * (d < line) * (d > line - 0.0040))
        colour = mix(colour, (84, 70, 74), 0.78 * inside * step(0.0021, 0.0010, np.abs(d - line - 0.0010)))
    # Underside of the head: nostrils as short oblique slits, the shaded edge of the mouth, a furrow beside its corner.
    below = k > 4.6
    nostril, _ = paintkit.polyline_distance(x, d, [(0.0225, 0.0400), (0.0140, 0.0440)])
    colour = mix(colour, (92, 78, 80), 0.85 * below * step(0.0030, 0.0014, nostril))
    lip_line = STATIONS[LIP] + np.interp(k, range(POINTS), BENT[LIP])
    mouth = (k > CORNER - 0.08)
    colour = mix(colour, (96, 74, 76), 0.75 * mouth * step(0.0024, 0.0008, np.abs(d - lip_line)))
    colour = mix(colour, (222, 200, 196), 0.55 * mouth * (d > lip_line + 0.002) * step(0.0085, 0.0040, d - lip_line))
    furrow, _ = paintkit.polyline_distance(k, (d - STATIONS[LIP]) * 60, [(5.95, 0.66), (5.60, 0.95)])
    colour = mix(colour, (104, 88, 90), 0.70 * step(0.13, 0.05, furrow))

    # Soft shadows at the roots of the fins, and the keel of the stalk: a light edge over a shadow.
    pectoral = np.hypot((d - 0.242) / 0.034, (y - 0.0360) / 0.0080)
    pelvic = np.hypot((d - 0.546) / 0.030, (y - 0.0310) / 0.0060)
    colour *= (1 - 0.17 * step(1.3, 0.5, pectoral) * (k > 3) - 0.14 * step(1.3, 0.5, pelvic) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.345, 0.37, 0.43, 0.45], [0, 1, 1, 0]), np.interp(d, [0.63, 0.65, 0.69, 0.71], [0, 1, 1, 0]))
    colour *= (1 - 0.14 * step(0.30, 0.06, round_) * on_back)[..., None]
    keel = np.interp(d, [0.72, 0.75, 0.79, 0.815], [0, 1, 1, 0])
    colour *= (1 + 0.10 * keel * step(0.5, 0.1, np.abs(k - 3.8)) - 0.14 * keel * step(0.5, 0.1, np.abs(k - 4.6)))[..., None]
    colour *= (1 - 0.22 * step(0.5, 0.0, ring))[..., None]  # the tip faces the light
    # In the tail fin the flesh takes the colours of the fin.
    colour = mix(colour, tail_colour(d, y), step(0.790, 0.830, d))
    # above the keel and in the upper lobe its faces look upwards into the light, the sheet of the fin does not
    return colour * (1 - np.interp(d, [0.70, 0.76, 0.84, 0.93], [0, 0.12, 0.26, 0.20]) * step(4.3, 3.7, k))[..., None]


def paint_eye(attrs):
    """A large oval eye: pale green, with a black upright slit of a pupil that widens in the middle, in a dark rim."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(206, 222, 178), (178, 202, 158), (134, 158, 126)])
    colour = np.where((np.hypot(a / 0.27, b / 0.70) < 1)[..., None], (12, 14, 16), colour)
    colour = mix(colour, (244, 250, 246), 0.92 * (np.maximum(np.abs(a + 0.36), np.abs(b - 0.42) * 0.7) < 0.12))
    colour = np.where((rim > 0.88)[..., None], (44, 46, 50), colour)
    return np.where((rim > 1.03)[..., None], (190, 188, 186), colour)


def tail_colour(d, y):
    """Grey, a little darker along the front edge, with a pale border behind that is broadest on the lower lobe."""
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[6:14])
    front, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[:6])
    height = y - np.interp(d, [0.79, 0.835, 0.885, 0.93, 1.0], [0.069, 0.080, 0.104, 0.126, 0.158])
    colour = ramp(height, [-0.060, -0.025, 0.0, 0.020], [(172, 169, 171), (152, 150, 154), (142, 140, 145), (122, 121, 128)])
    colour = mix(colour, DARK, 0.35 * step(0.007, 0.002, front))
    colour = hide(colour, d * LENGTH, y * LENGTH, 71)
    width = 0.0070 + 0.0050 * step(-0.02, -0.05, height) + 0.003 * (noise(d * LENGTH * 2, y * LENGTH * 2, 73) - 0.5)
    return mix(colour, (222, 220, 218), 0.75 * step(width + 0.003, width - 0.003, rear))


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    line = lambda names: paintkit.polyline_distance(p, q, [points[n] for n in names.split()])[0]
    ragged = 0.003 * (noise(a * 2.5, b * 2.5, 89) - 0.5)
    if name.startswith("dorsal"):
        first = name == "dorsal_1"
        height = (q - points["F"][1]) / (points["E4" if first else "E3"][1] - points["F"][1])
        colour = ramp(height, [0.1, 0.5, 1.0], [(128, 126, 132), (146, 144, 149), (118, 117, 124)])
        colour = mix(colour, DARK, 0.45 * step(0.007, 0.002, line("F E1 E2 E3 E4")))
        rear = line("E5 E6 E7 E8 E9" if first else "E4 E5 E6 E7 E8")
        colour = mix(colour, (222, 220, 219), 0.70 * step(0.0095, 0.0035, rear + ragged))
        return hide(colour, a, b, 61)
    under = name.endswith("_under")
    if "pectoral" in name:
        outwards = np.clip(p / 0.121, 0, 1)
        colour = ramp(outwards, [0.0, 0.4, 1.0], [(226, 225, 222), (190, 188, 188), (158, 155, 158)] if under else [(106, 104, 110), (100, 99, 105), (88, 87, 94)])
        front, rear = line("B0 E1 E2 E3 E4"), line("E5 E6 E7 E8 E9 E10")
        colour = mix(colour, (128, 126, 131) if under else DARK, 0.45 * step(0.009, 0.002, front))
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 46)
        colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
    else:
        colour = ramp(np.clip(p / 0.037, 0, 1), [0.0, 1.0], [WHITE, (214, 212, 210)] if under else [(116, 114, 119), (106, 104, 110)])
        rear = line("E3 E4 E5 E6")
    edge = (226, 224, 222) if under else (172, 170, 171)
    return hide(mix(colour, edge, 0.80 * step(0.0080, 0.0030, rear + ragged)), a, b, 79)


def paint_mouth(attrs):
    """Pale flesh behind the lip, a hint of the low cutting teeth, and a dark throat."""
    s, row = attrs[..., 0], attrs[..., 1] % 21
    colour = ramp(row, [0, 3, 8, 14, 20], [(214, 196, 190), (206, 170, 164), (176, 126, 122), (112, 70, 72), (48, 32, 36)])
    return mix(colour, (238, 236, 228), 0.8 * ((row > 1.6) & (row < 3.4)) * (np.floor(s) % 4 > 0))


def paint_spine(attrs):
    """Bare horn: brownish at its foot, ivory towards the tip."""
    colour = ramp(attrs[..., 1], [0.0, 0.25, 0.6, 1.0], [(168, 156, 138), (204, 194, 174), (228, 221, 204), (240, 236, 224)])
    return colour * np.interp(attrs[..., 0], [0, 0.5, 1], [0.95, 1.0, 0.88])[..., None]


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(i)[:, :2], axis=0).T).sum() for i in range(len(STATIONS))]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    show("spine", paint_spine)
    for island in ("dorsal_1", "dorsal_2", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.30
GAPE = 30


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
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(BODY_PIVOT, ENDS[:2], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


SINUOUS = ([0, 0.20, 0.47, 0.715, 0.795, 1.0], [0.026, 0.012, 0.030, 0.072, 0.090, 0.135])


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    # It hardly ever stands still: at rest it cruises slowly. The pectoral fins are stiff wings and never scull.
    idle = animkit.Clip(2.4, 32)
    undulate(idle, SINUOUS, 1.05, 0.55)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (1.0 + 1.5 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (0.3 + 0.3 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.0, 24)
    undulate(swim, SINUOUS, 1.0)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2, s * 1.2 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.25, 16)
    undulate(dart, ([0, 0.20, 0.47, 0.715, 0.795, 1.0], [0.036, 0.016, 0.038, 0.088, 0.108, 0.165]), 1.05)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: it curls up and throws itself straight, then lies still for a moment.
    flop = animkit.Clip(1.8, 54)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.24 + 0.50 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -18), ("tail", -15), ("caudal_fin", -15)):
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
    skin = [face for face in model.faces() if face.island == "skin" and not face.mirrored]
    split = FRONT + 0.5  # the skin lies there in two pieces, which must not touch either
    halves = [paintkit.coverage([face for face in skin if (np.mean([a[4] for a in face.attrs]) > split) == hind], WIDTH, HEIGHT) for hind in (False, True)]
    assert (sum(halves) <= 1).all(), "the two pieces of the skin overlap"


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
